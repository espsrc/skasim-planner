"""Unit and API round-trip tests for moving sky models to the phase centre."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.models import (
    CatalogSource,
    InlineSourceInput,
    SkyModelDescriptor,
    build_inline_catalogue,
    demo_catalogue,
    demo_frii,
    demo_hi,
    generate_background_catalogue,
    load_continuum_i_alpha,
    load_spectral_cube,
    load_stokes_i_fits,
    model_intrinsic_geometry,
    move_celestial_wcs,
    move_model_to_center,
    rotate_spherical_coords,
)
from skasim_planner.models.loaders import _matching_celestial_wcs
from skasim_planner.models.writers import model_fits_bytes


def _pairwise_separations_rad(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    coords = SkyCoord(ra_deg, dec_deg, unit="deg", frame="icrs")
    n = len(coords)
    seps = []
    for i in range(n):
        for j in range(i + 1, n):
            seps.append(float(coords[i].separation(coords[j]).rad))
    return np.asarray(seps, dtype=np.float64)


def _make_fits_2d(
    path: Path,
    *,
    ra_deg: float,
    dec_deg: float,
    ny: int = 32,
    nx: int = 32,
    cell_arcsec: float = 2.0,
    bunit: str = "Jy/pixel",
    value: float = 1.0,
) -> Path:
    data = np.zeros((ny, nx), dtype=np.float32)
    data[ny // 2, nx // 2] = value
    w = WCS(naxis=2)
    w.wcs.ctype = ("RA---SIN", "DEC--SIN")
    w.wcs.cunit = ("deg", "deg")
    w.wcs.crval = (ra_deg, dec_deg)
    w.wcs.crpix = (nx / 2 + 0.5, ny / 2 + 0.5)
    w.wcs.cdelt = (-cell_arcsec / 3600.0, cell_arcsec / 3600.0)
    hdr = w.to_header()
    if bunit:
        hdr["BUNIT"] = bunit
    fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)
    return path


def _make_fits_cube(
    path: Path,
    *,
    ra_deg: float,
    dec_deg: float,
    n_chan: int = 8,
    ny: int = 64,
    nx: int = 64,
    freq0_hz: float = 1392.0e6,
    df_hz: float = 250e3,
) -> Path:
    data = np.zeros((n_chan, ny, nx), dtype=np.float32)
    data[n_chan // 2, ny // 2, nx // 2] = 0.5
    w = WCS(naxis=2)
    w.wcs.ctype = ("RA---SIN", "DEC--SIN")
    w.wcs.cunit = ("deg", "deg")
    w.wcs.crval = (ra_deg, dec_deg)
    w.wcs.crpix = (nx / 2 + 0.5, ny / 2 + 0.5)
    w.wcs.cdelt = (-3.0 / 3600.0, 3.0 / 3600.0)
    hdr = w.to_header()
    hdr["WCSAXES"] = 3
    hdr["CTYPE3"] = "FREQ"
    hdr["CUNIT3"] = "Hz"
    hdr["CRPIX3"] = 1.0
    hdr["CRVAL3"] = freq0_hz
    hdr["CDELT3"] = df_hz
    hdr["BUNIT"] = "Jy/pixel"
    fits.PrimaryHDU(data=data, header=hdr).writeto(path, overwrite=True)
    return path


# ---------------------------------------------------------------------------
# Unit tests: spherical rotation for catalogues
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("from_ra", "from_dec", "to_ra", "to_dec"),
    [
        (150.0, 45.0, 210.0, -60.0),  # northern -> southern sky
        (359.8, 10.0, 0.2, -30.0),  # RA wrap across 0/360
        (45.0, 89.5, 180.0, -25.0),  # near north pole -> southern sky
        (120.0, -30.0, 0.0, -90.0),  # directly onto south celestial pole
        (25.0, 20.0, 0.0, 90.0),  # directly onto north celestial pole
        (0.0, 90.0, 275.5, -42.0),  # starting at north celestial pole
        (180.0, -90.0, 12.5, 15.0),  # starting at south celestial pole
    ],
)
def test_rotate_spherical_coords_preserves_separations_and_lands_on_target(
    from_ra: float, from_dec: float, to_ra: float, to_dec: float
):
    rng = np.random.default_rng(42)
    origin = SkyCoord(from_ra, from_dec, unit="deg", frame="icrs")
    offsets_pa = rng.uniform(0, 2 * np.pi, 16) * u.rad
    offsets_sep = rng.uniform(0.02, 2.5, 16) * u.deg
    pts = origin.directional_offset_by(offsets_pa, offsets_sep)

    # Include the centre itself as index 0 so we verify exact centre landing.
    ra_in = np.concatenate([[from_ra], pts.ra.deg])
    dec_in = np.concatenate([[from_dec], pts.dec.deg])
    pa_in = rng.uniform(0.0, 180.0, len(ra_in))

    ra_out, dec_out, pa_out = rotate_spherical_coords(
        ra_in, dec_in, from_ra, from_dec, to_ra, to_dec, pa_deg=pa_in
    )
    assert pa_out is not None
    assert np.all(np.isfinite(ra_out))
    assert np.all(np.isfinite(dec_out))
    assert np.all(np.isfinite(pa_out))
    assert np.all((ra_out >= 0.0) & (ra_out < 360.0))
    assert np.all((dec_out >= -90.0) & (dec_out <= 90.0))
    assert np.all((pa_out >= 0.0) & (pa_out < 180.0))

    # Centre lands on target.
    target = SkyCoord(to_ra, to_dec, unit="deg", frame="icrs")
    landed = SkyCoord(ra_out[0], dec_out[0], unit="deg", frame="icrs")
    assert landed.separation(target).rad < 1e-12

    # All pairwise angular separations preserved well within 1e-9 rad.
    sep_in = _pairwise_separations_rad(ra_in, dec_in)
    sep_out = _pairwise_separations_rad(ra_out, dec_out)
    assert np.max(np.abs(sep_out - sep_in)) < 1e-9


def test_rotate_avoids_high_declination_distortion_and_handles_ra_wrap():
    # Two sources at Dec=+75 deg separated by 2 deg in RA have true separation ~0.5176 deg.
    # A naive RA/Dec addition to Dec=0 deg would stretch them to 2.0 deg!
    sources = tuple(
        CatalogSource(
            ra=ra,
            dec=75.0,
            I=1.0,
            Q=0,
            U=0,
            V=0,
            ref_freq=1.4e9,
            spec_index=-0.7,
            rot_meas=0,
            major_axis=10.0,
            minor_axis=4.0,
            pa=35.0,
            true_redshift=0,
            obs_redshift=0,
        )
        for ra in (359.0, 1.0)
    )
    cat = build_inline_catalogue(
        [
            InlineSourceInput(
                ra_deg=s.ra,
                dec_deg=s.dec,
                flux_jy=1.0,
                major_axis_arcsec=10.0,
                minor_axis_arcsec=4.0,
                pa_deg=35.0,
            )
            for s in sources
        ],
        center_ra_deg=0.0,
        center_dec_deg=75.0,
        name="high_dec_pair",
    )
    orig_c0 = SkyCoord(cat.sources[0].ra, cat.sources[0].dec, unit="deg")
    orig_c1 = SkyCoord(cat.sources[1].ra, cat.sources[1].dec, unit="deg")
    orig_sep_rad = orig_c0.separation(orig_c1).rad

    moved = move_model_to_center(cat, 180.0, 0.0)
    new_c0 = SkyCoord(moved.sources[0].ra, moved.sources[0].dec, unit="deg")
    new_c1 = SkyCoord(moved.sources[1].ra, moved.sources[1].dec, unit="deg")
    new_sep_rad = new_c0.separation(new_c1).rad
    assert abs(new_sep_rad - orig_sep_rad) < 1e-12
    # Centre of moved catalogue is at (180, 0).
    m_ra, m_dec, _, _ = model_intrinsic_geometry(moved)
    assert m_ra is not None and m_dec is not None
    assert (
        SkyCoord(m_ra, m_dec, unit="deg").separation(SkyCoord(180.0, 0.0, unit="deg")).arcsec < 1e-6
    )


def test_pa_rotation_matches_physical_major_axis_on_sphere():
    """Verify PA rotates by the exact local change of North (testable strongly near a pole)."""
    from_ra, from_dec = 10.0, 88.0  # near north pole -> large meridian convergence across offsets
    to_ra, to_dec = 200.0, -30.0
    # Place a component 1.5 deg East of the model centre so local North differs significantly.
    origin = SkyCoord(from_ra, from_dec, unit="deg", frame="icrs")
    comp = origin.directional_offset_by(90.0 * u.deg, 1.5 * u.deg)
    pa_deg = 40.0
    eps_arcsec = 1.0
    # A point displaced along the component's major axis defines the physical orientation.
    tip = comp.directional_offset_by(pa_deg * u.deg, eps_arcsec * u.arcsec)

    ra_out, dec_out, pa_out = rotate_spherical_coords(
        np.array([comp.ra.deg, tip.ra.deg]),
        np.array([comp.dec.deg, tip.dec.deg]),
        from_ra,
        from_dec,
        to_ra,
        to_dec,
        pa_deg=np.array([pa_deg, 0.0]),
    )
    assert pa_out is not None
    comp_new = SkyCoord(ra_out[0], dec_out[0], unit="deg", frame="icrs")
    tip_new = SkyCoord(ra_out[1], dec_out[1], unit="deg", frame="icrs")
    expected_pa = float(comp_new.position_angle(tip_new).deg) % 180.0
    diff = abs(((pa_out[0] - expected_pa + 90.0) % 180.0) - 90.0)
    assert diff < 1e-4  # sub-millidegree agreement with physical major axis
    # Verify there was a non-trivial meridian convergence near the pole (> 10 deg).
    assert abs(((pa_out[0] - pa_deg + 90.0) % 180.0) - 90.0) > 10.0


# ---------------------------------------------------------------------------
# Unit tests: FITS WCS move
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ctype", "radesys", "target_ra", "target_dec"),
    [
        (("RA---SIN", "DEC--SIN"), "ICRS", 240.0, -55.0),
        (("RA---TAN", "DEC--TAN"), "ICRS", 0.0, -90.0),
        (("RA---SIN", "DEC--SIN"), "", 359.95, 89.5),
        (("RA---CAR", "DEC--CAR"), "ICRS", 120.0, -40.0),
        (("RA---TAN", "DEC--TAN"), "FK5", 85.0, -25.0),
        (("GLON-SIN", "GLAT-SIN"), "", 266.4, -29.0),
    ],
)
def test_move_celestial_wcs_center_and_separations(
    ctype: tuple[str, str], radesys: str, target_ra: float, target_dec: float
):
    ny, nx = 64, 80
    w = WCS(naxis=2)
    w.wcs.ctype = ctype
    if radesys:
        w.wcs.radesys = radesys
    w.wcs.crval = (150.0, 35.0)
    w.wcs.crpix = (nx / 2.0 + 0.5, ny / 2.0 + 0.5)
    w.wcs.cdelt = (-2.0 / 3600.0, 2.0 / 3600.0)
    w.wcs.set()

    cx0, cy0 = (nx - 1) / 2.0, (ny - 1) / 2.0
    xs = np.array([cx0, cx0 + 10.0, cx0 - 8.0, cx0 + 12.0])
    ys = np.array([cy0, cy0, cy0 + 15.0, cy0 - 9.0])
    p_orig = w.pixel_to_world(xs, ys).icrs
    sep_orig = _pairwise_separations_rad(p_orig.ra.deg, p_orig.dec.deg)

    w_moved = move_celestial_wcs(w, (ny, nx), target_ra, target_dec)
    # Original WCS must not be mutated.
    assert np.allclose(w.wcs.crval, [150.0, 35.0])

    # Reference pixel is at the model centre pixel and maps to target.
    assert np.allclose(w_moved.wcs.crpix, [nx / 2.0 + 0.5, ny / 2.0 + 0.5])
    target = SkyCoord(target_ra, target_dec, unit="deg", frame="icrs")
    centre_world = w_moved.pixel_to_world(cx0, cy0).icrs
    assert centre_world.separation(target).rad < 1e-9

    # Separations preserved to < 1e-9 rad.
    p_new = w_moved.pixel_to_world(xs, ys).icrs
    sep_new = _pairwise_separations_rad(p_new.ra.deg, p_new.dec.deg)
    assert np.max(np.abs(sep_new - sep_orig)) < 1e-9


def test_move_wcs_with_cd_matrix_and_offcenter_crpix():
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = 60
    hdr["NAXIS2"] = 48
    hdr["CTYPE1"] = "RA---SIN"
    hdr["CTYPE2"] = "DEC--SIN"
    hdr["CRPIX1"] = 12.0
    hdr["CRPIX2"] = 10.0
    hdr["CRVAL1"] = 20.0
    hdr["CRVAL2"] = 40.0
    ang = np.deg2rad(30.0)
    s = 1.5 / 3600.0
    hdr["CD1_1"] = -s * np.cos(ang)
    hdr["CD1_2"] = -s * np.sin(ang)
    hdr["CD2_1"] = -s * np.sin(ang)
    hdr["CD2_2"] = s * np.cos(ang)
    w = WCS(hdr).celestial

    ny, nx = 48, 60
    cx0, cy0 = (nx - 1) / 2.0, (ny - 1) / 2.0
    w_moved = move_celestial_wcs(w, (ny, nx), 310.5, -62.25)
    target = SkyCoord(310.5, -62.25, unit="deg", frame="icrs")
    assert w_moved.pixel_to_world(cx0, cy0).icrs.separation(target).arcsec < 1e-6

    # Round-trip through FITS header bytes preserves target centre.
    w_rt = WCS(w_moved.to_header()).celestial
    assert w_rt.pixel_to_world(cx0, cy0).icrs.separation(target).arcsec < 1e-6


def _assert_local_geometry_preserved(
    w: WCS, w_moved: WCS, shape: tuple[int, int], target_ra: float, target_dec: float
) -> None:
    """Moved pixels near the centre sit where a North-preserving sky rotation puts them.

    Checks centre-on-target, pairwise separations and the PA (relative to local ICRS North)
    of pixel offsets, all to < 0.5% of the smallest local pixel scale.
    """
    ny, nx = shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    dx, dy = np.meshgrid(np.arange(-10.0, 11.0, 5.0), np.arange(-10.0, 11.0, 5.0))
    xs, ys = cx + dx.ravel(), cy + dy.ravel()
    p_orig = w.celestial.pixel_to_world(xs, ys).icrs
    p_new = w_moved.celestial.pixel_to_world(xs, ys).icrs
    centre_orig = w.celestial.pixel_to_world(cx, cy).icrs
    centre_new = w_moved.celestial.pixel_to_world(cx, cy).icrs
    target = SkyCoord(target_ra, target_dec, unit="deg", frame="icrs")
    assert centre_new.separation(target).arcsec < 1e-6

    c = w.celestial.pixel_to_world([cx, cx + 1.0, cx], [cy, cy, cy + 1.0]).icrs
    pix_scale_rad = min(c[0].separation(c[1]).rad, c[0].separation(c[2]).rad)
    tol = 0.005 * pix_scale_rad

    sep_orig = _pairwise_separations_rad(p_orig.ra.deg, p_orig.dec.deg)
    sep_new = _pairwise_separations_rad(p_new.ra.deg, p_new.dec.deg)
    assert np.max(np.abs(sep_new - sep_orig)) < tol

    # PA of each pixel offset from the centre, relative to local North, is unchanged.
    off = np.hypot(dx.ravel(), dy.ravel()) > 0
    pa_orig = centre_orig.position_angle(p_orig[off]).rad
    pa_new = centre_new.position_angle(p_new[off]).rad
    dist = centre_orig.separation(p_orig[off]).rad
    dpa = np.angle(np.exp(1j * (pa_new - pa_orig)))
    assert np.max(np.abs(dpa) * dist) < tol

    # Same positions as moving a catalogue of those pixels (image and catalogue stay aligned).
    ra_rot, dec_rot, _ = rotate_spherical_coords(
        p_orig.ra.deg,
        p_orig.dec.deg,
        centre_orig.ra.deg,
        centre_orig.dec.deg,
        target_ra,
        target_dec,
    )
    assert np.max(SkyCoord(ra_rot, dec_rot, unit="deg").separation(p_new).rad) < tol


def test_move_offaxis_tan_cutout_keeps_local_geometry():
    """A TAN cutout whose CRPIX is 2 deg off the image centre (mosaic cutout) at Dec +60."""
    ny, nx = 160, 200
    s = 2.0 / 3600.0
    w = WCS(naxis=2)
    w.wcs.ctype = ("RA---TAN", "DEC--TAN")
    w.wcs.crval = (150.0, 60.0)
    # Image centre 2 deg East of the tangent point (East is -x for CDELT1 < 0).
    w.wcs.crpix = ((nx - 1) / 2.0 + 1.0 + 2.0 / (s * np.cos(np.deg2rad(60.0))), ny / 2.0 + 0.5)
    w.wcs.cdelt = (-s, s)
    w.wcs.set()
    for target_ra, target_dec in ((20.0, -30.0), (210.0, 75.0), (0.0, 90.0)):
        w_moved = move_celestial_wcs(w, (ny, nx), target_ra, target_dec)
        assert np.allclose(w.wcs.crval, [150.0, 60.0])  # original untouched
        _assert_local_geometry_preserved(w, w_moved, (ny, nx), target_ra, target_dec)


def test_move_paper2_car_map_with_crval2_zero_keeps_local_geometry():
    """A standard plate carrée map (CRVAL2 = 0, CRPIX2 on the equator) of a field at Dec +60."""
    ny, nx = 120, 150
    s = 2.0 / 3600.0
    w = WCS(naxis=2)
    w.wcs.ctype = ("RA---CAR", "DEC--CAR")
    w.wcs.crval = (150.0, 0.0)
    w.wcs.crpix = (nx / 2.0 + 0.5, (ny - 1) / 2.0 + 1.0 - 60.0 / s)
    w.wcs.cdelt = (-s, s)
    w.wcs.set()
    centre = w.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0).icrs
    assert abs(centre.dec.deg - 60.0) < 1e-9
    for target_ra, target_dec in ((240.0, -55.0), (10.0, 60.0)):
        w_moved = move_celestial_wcs(w, (ny, nx), target_ra, target_dec)
        _assert_local_geometry_preserved(w, w_moved, (ny, nx), target_ra, target_dec)
        # East-West sky scale stays |CDELT1| cos(60 deg), not |CDELT1| (no 2x stretch).
        cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
        a, b = w_moved.pixel_to_world([cx - 5.0, cx + 5.0], [cy, cy])
        assert abs(a.separation(b).arcsec - 10.0 * 2.0 * 0.5) < 1e-3


@pytest.mark.parametrize(
    ("ctype", "radesys"),
    [
        (("RA---SIN", "DEC--SIN"), "ICRS"),
        (("RA---CAR", "DEC--CAR"), "ICRS"),
        (("GLON-TAN", "GLAT-TAN"), ""),
        (("RA---TAN", "DEC--TAN"), "FK5"),
    ],
)
def test_move_rotated_offcenter_wcs_matches_catalogue_rotation(
    ctype: tuple[str, str], radesys: str
):
    """Skewed/rotated CD matrix, CRPIX off the image, non-ICRS frames: local geometry kept."""
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = 60
    hdr["NAXIS2"] = 48
    hdr["CTYPE1"], hdr["CTYPE2"] = ctype
    if radesys:
        hdr["RADESYS"] = radesys
    hdr["CRPIX1"] = -900.0
    hdr["CRPIX2"] = 700.0
    hdr["CRVAL1"] = 20.0
    hdr["CRVAL2"] = 55.0
    ang = np.deg2rad(30.0)
    s = 1.5 / 3600.0
    hdr["CD1_1"] = -s * np.cos(ang)
    hdr["CD1_2"] = -1.2 * s * np.sin(ang)
    hdr["CD2_1"] = -s * np.sin(ang)
    hdr["CD2_2"] = 1.1 * s * np.cos(ang)
    w = WCS(hdr).celestial
    w_moved = move_celestial_wcs(w, (48, 60), 310.5, -62.25)
    _assert_local_geometry_preserved(w, w_moved, (48, 60), 310.5, -62.25)
    # The moved header round-trips through FITS.
    w_rt = WCS(w_moved.to_header()).celestial
    _assert_local_geometry_preserved(w, w_rt, (48, 60), 310.5, -62.25)


def test_move_cube_wcs_keeps_spectral_and_stokes_axes():
    ny, nx = 40, 50
    w = WCS(naxis=4)
    w.wcs.ctype = ("RA---CAR", "DEC--CAR", "FREQ", "STOKES")
    w.wcs.crval = (150.0, 0.0, 1.4e9, 1.0)
    w.wcs.crpix = (nx / 2.0 + 0.5, ny / 2.0 + 0.5 - 45.0 * 3600.0 / 3.0, 3.0, 1.0)
    w.wcs.cdelt = (-3.0 / 3600.0, 3.0 / 3600.0, 1.0e6, 1.0)
    w.wcs.cunit = ("deg", "deg", "Hz", "")
    w.wcs.specsys = "LSRK"
    w.wcs.set()
    w_moved = move_celestial_wcs(w, (ny, nx), 60.0, -70.0)
    assert w_moved.naxis == 4
    assert list(w_moved.wcs.ctype)[2:] == ["FREQ", "STOKES"]
    chans = np.arange(8, dtype=float)
    f_orig = w.sub([3]).pixel_to_world_values(chans)
    f_new = w_moved.sub([3]).pixel_to_world_values(chans)
    assert np.allclose(f_new, f_orig, rtol=0, atol=1e-3)
    assert w_moved.wcs.specsys == "LSRK"
    assert w_moved.sub([4]).pixel_to_world_values(0.0) == 1.0
    _assert_local_geometry_preserved(w, w_moved, (ny, nx), 60.0, -70.0)


def test_moved_catalogue_rotates_linear_polarisation_with_pa():
    q0, u0 = 0.3, 0.4
    ra_c, dec_c = 10.0, 88.0
    comp = SkyCoord(ra_c, dec_c, unit="deg").directional_offset_by(90.0 * u.deg, 1.5 * u.deg)
    src = CatalogSource(
        ra=float(comp.ra.deg),
        dec=float(comp.dec.deg),
        I=1.0,
        Q=q0,
        U=u0,
        V=0.0,
        ref_freq=1.4e9,
        spec_index=0.0,
        rot_meas=0.0,
        major_axis=20.0,
        minor_axis=10.0,
        pa=40.0,
        true_redshift=0.0,
        obs_redshift=0.0,
    )
    anchor = src.model_copy(update={"ra": ra_c, "dec": dec_c, "Q": 0.0, "U": 0.0})
    cat = SkyModelDescriptor(kind="component_sky_model", name="pol", sources=(src, anchor))
    moved = move_model_to_center(cat, 200.0, -30.0)
    m = moved.sources[0]
    dpa = ((m.pa - src.pa + 90.0) % 180.0) - 90.0
    assert abs(dpa) > 10.0  # non-trivial convergence near the pole
    chi0 = 0.5 * np.degrees(np.arctan2(u0, q0))
    chi1 = 0.5 * np.degrees(np.arctan2(m.U, m.Q))
    assert abs((((chi1 - chi0) - dpa) + 90.0) % 180.0 - 90.0) < 1e-9
    assert np.hypot(m.Q, m.U) == pytest.approx(np.hypot(q0, u0), rel=1e-12)
    assert m.I == src.I and m.V == src.V


def test_move_demo_and_background_models_keep_alpha_and_cube_alignment():
    frii = demo_frii(150.0, 30.0)
    frii_moved = move_model_to_center(frii, 210.0, -55.0)
    assert (
        frii_moved.wcs is not None
        and frii_moved.alpha is not None
        and frii_moved.alpha.wcs is not None
    )
    assert _matching_celestial_wcs(frii_moved.wcs, frii_moved.alpha.wcs)
    ra, dec, _, _ = model_intrinsic_geometry(frii_moved)
    assert ra is not None and dec is not None
    assert (
        SkyCoord(ra, dec, unit="deg").separation(SkyCoord(210.0, -55.0, unit="deg")).arcsec < 1e-6
    )
    # Round-trip Stokes I + alpha through model_fits_bytes and loader.
    rt = load_continuum_i_alpha(
        model_fits_bytes(frii_moved),
        model_fits_bytes(frii_moved.alpha),
        reference_frequency_hz=1.4e9,
    )
    assert not any(c.code == "alpha_wcs" for c in rt.checks)

    hi = demo_hi(150.0, 30.0)
    hi_moved = move_model_to_center(hi, 60.0, -70.0)
    hi_rt = load_spectral_cube(model_fits_bytes(hi_moved))
    ra_hi, dec_hi, _, _ = model_intrinsic_geometry(hi_rt)
    assert ra_hi is not None and dec_hi is not None
    assert (
        SkyCoord(ra_hi, dec_hi, unit="deg").separation(SkyCoord(60.0, -70.0, unit="deg")).arcsec
        < 1e-6
    )
    assert hi_rt.frequencies_hz is not None and hi.frequencies_hz is not None
    assert np.allclose(hi_rt.frequencies_hz, hi.frequencies_hz, rtol=1e-9)

    cat = demo_catalogue(150.0, 30.0)
    orig_cols = cat.source_columns
    assert orig_cols is not None
    orig_seps = _pairwise_separations_rad(orig_cols.ra[:20], orig_cols.dec[:20])
    cat_moved = move_model_to_center(cat, 300.0, -45.0)
    moved_cols = cat_moved.source_columns
    assert moved_cols is not None
    moved_seps = _pairwise_separations_rad(moved_cols.ra[:20], moved_cols.dec[:20])
    assert np.max(np.abs(moved_seps - orig_seps)) < 1e-12
    ra_c, dec_c, _, _ = model_intrinsic_geometry(cat_moved)
    assert ra_c is not None and dec_c is not None
    # Bounding-box midpoint around spherical mean of a 3.7 deg cloud is within a few arcsec.
    assert (
        SkyCoord(ra_c, dec_c, unit="deg").separation(SkyCoord(300.0, -45.0, unit="deg")).arcsec
        < 5.0
    )

    bg = generate_background_catalogue(
        center_ra_deg=150.0,
        center_dec_deg=-30.0,
        frequency_mhz=1400.0,
        pb_fwhm_deg=1.0,
        pb_fraction=0.2,
        n_sources=40,
        seed=1,
    ).descriptor
    bg_moved = move_model_to_center(bg, 45.0, -65.0)
    ra_b, dec_b, _, _ = model_intrinsic_geometry(bg_moved)
    assert ra_b is not None and dec_b is not None
    assert (
        SkyCoord(ra_b, dec_b, unit="deg").separation(SkyCoord(45.0, -65.0, unit="deg")).arcsec < 5.0
    )


# ---------------------------------------------------------------------------
# API round-trip tests
# ---------------------------------------------------------------------------


def _short_default_config(client: TestClient, center: str = "10h00m00.00s -30d00m00.0s") -> dict:
    presets = client.get("/api/presets").json()
    default = presets["default_state"]
    default["config"]["observation"]["observation_time_s"] = 1800
    default["config"]["center"] = center
    return default


def test_api_move_preview_estimate_bundle_and_restore(tmp_path: Path):
    # Create local disk models far in the northern sky (>100 deg away from target Dec=-45 deg).
    fits_i = _make_fits_2d(tmp_path / "snr.fits", ra_deg=30.0, dec_deg=60.0, value=0.25)
    fits_a = _make_fits_2d(
        tmp_path / "snr_alpha.fits", ra_deg=30.0, dec_deg=60.0, bunit="", value=-0.7
    )
    cube_p = _make_fits_cube(tmp_path / "line.fits", ra_deg=45.0, dec_deg=55.0)
    cat_p = tmp_path / "north_cat.json"
    cat_rows = [
        {
            "ra": 20.0,
            "dec": 65.0,
            "I": 0.5,
            "Q": 0.0,
            "U": 0.0,
            "V": 0.0,
            "ref_freq": 1.4e9,
            "spec_index": -0.7,
            "rot_meas": 0.0,
            "major_axis": 6.0,
            "minor_axis": 3.0,
            "pa": 25.0,
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        },
        {
            "ra": 20.2,
            "dec": 65.05,
            "I": 0.3,
            "Q": 0.0,
            "U": 0.0,
            "V": 0.0,
            "ref_freq": 1.4e9,
            "spec_index": -0.5,
            "rot_meas": 0.0,
            "major_axis": 0.0,
            "minor_axis": 0.0,
            "pa": 0.0,
            "true_redshift": 0.0,
            "obs_redshift": 0.0,
        },
    ]
    cat_p.write_text(json.dumps(cat_rows), encoding="utf-8")

    # Record original file bytes so we prove user files are never modified.
    orig_bytes = {p: p.read_bytes() for p in (fits_i, fits_a, cube_p, cat_p)}

    app = create_app(allow_local_paths=True)
    with TestClient(app) as client:
        target_ra, target_dec = 150.0, -45.0
        target_str = "10h00m00.00s -45d00m00.0s"
        default = _short_default_config(client, center=target_str)

        # Attach local models from disk.
        r1 = client.post("/api/models/local", json={"path": str(fits_i)})
        assert r1.status_code == 200
        sid = r1.json()["session_id"]
        snr_id = r1.json()["model"]["model_id"]
        assert r1.json()["model"]["moved"] is False

        r1a = client.post(
            "/api/models/local",
            json={"session_id": sid, "path": str(fits_a), "attach_to_model_id": snr_id},
        )
        assert r1a.status_code == 200
        assert r1a.json()["model"]["kind"] == "continuum_i_alpha"

        r2 = client.post("/api/models/local", json={"session_id": sid, "path": str(cube_p)})
        assert r2.status_code == 200
        cube_id = r2.json()["model"]["model_id"]

        r3 = client.post("/api/models/local", json={"session_id": sid, "path": str(cat_p)})
        assert r3.status_code == 200
        cat_id = r3.json()["model"]["model_id"]

        # Before move: estimate sees models far away (0 apparent flux and footprint errors).
        req = {
            "config": default["config"],
            "active_tag": "cont",
            "session_id": sid,
            "extra_flags": default["extra_flags"],
        }
        est_before = client.post("/api/estimate", json=req).json()
        assert any(c["code"] == "model_footprint" for c in est_before["checks"])
        det_before = {d["model_id"]: d for d in est_before["detectability"]}
        assert det_before[snr_id]["apparent_flux_jy"] == 0.0
        assert det_before[cat_id]["apparent_flux_jy"] == 0.0

        # Before move: preview has zero sky signal at the phase centre.
        pr_before = client.post(
            "/api/preview",
            json={**req, "view": "model", "size": 64, "noise": False},
        )
        assert pr_before.status_code == 200
        assert float(np.max(np.frombuffer(pr_before.content, dtype="<f4"))) == 0.0

        # Move all three models to the southern phase centre (via center string and RA/Dec).
        m_snr = client.post(
            f"/api/models/{snr_id}/move",
            json={"session_id": sid, "center": target_str},
        )
        assert m_snr.status_code == 200
        snr_meta = m_snr.json()["model"]
        assert snr_meta["moved"] is True
        assert abs(snr_meta["center_ra_deg"] - target_ra) < 1e-5
        assert abs(snr_meta["center_dec_deg"] - target_dec) < 1e-5
        assert abs(snr_meta["original_center_ra_deg"] - 30.0) < 1e-3
        assert abs(snr_meta["original_center_dec_deg"] - 60.0) < 1e-3

        m_cube = client.post(
            f"/api/models/{cube_id}/move",
            json={"session_id": sid, "target_ra_deg": target_ra, "target_dec_deg": target_dec},
        )
        assert m_cube.status_code == 200
        assert m_cube.json()["model"]["moved"] is True

        m_cat = client.post(
            f"/api/models/{cat_id}/move",
            json={"session_id": sid, "target_ra_deg": target_ra, "target_dec_deg": target_dec},
        )
        assert m_cat.status_code == 200
        cat_meta = m_cat.json()["model"]
        assert cat_meta["moved"] is True
        assert abs(cat_meta["center_ra_deg"] - target_ra) < 1e-4
        assert abs(cat_meta["center_dec_deg"] - target_dec) < 1e-4

        # After move: estimate detects all moved models with zero footprint errors!
        est_after = client.post("/api/estimate", json=req).json()
        assert not any(c["code"] == "model_footprint" for c in est_after["checks"])
        det_after = {d["model_id"]: d for d in est_after["detectability"]}
        assert det_after[snr_id]["apparent_flux_jy"] > 0.2
        assert det_after[cat_id]["apparent_flux_jy"] > 0.5
        spectra = {s["model_id"]: s for s in est_after["model_spectra"]}
        assert max(spectra[snr_id]["flux_jy"]) > 0.1
        assert max(spectra[cat_id]["flux_jy"]) > 0.4

        # Preview (all 4 views) uses moved positions and shows footprints centred near (0, 0).
        for view in ("model", "apparent", "restored", "dirty"):
            pr = client.post(
                "/api/preview",
                json={**req, "view": view, "size": 64, "noise": False},
            )
            assert pr.status_code == 200
            meta = json.loads(pr.headers["X-Preview-Meta"])
            arr = np.frombuffer(pr.content, dtype="<f4").reshape(64, 64)
            min_peak = 0.05 if view in ("model", "apparent") else 1e-4
            assert float(np.max(arr)) > min_peak
            fps = {fp["model_id"]: fp for fp in meta["footprints"]}
            assert snr_id in fps and cat_id in fps
            assert abs(0.5 * (fps[snr_id]["min_l_deg"] + fps[snr_id]["max_l_deg"])) < 0.01
            assert abs(0.5 * (fps[snr_id]["min_m_deg"] + fps[snr_id]["max_m_deg"])) < 0.01

        # Preview FITS export reflects moved sky too.
        pf = client.post(
            "/api/preview/fits",
            json={**req, "view": "model", "size": 64, "noise": False},
        )
        assert pf.status_code == 200
        with fits.open(io.BytesIO(pf.content)) as hdul:
            assert float(np.max(hdul[0].data)) > 0.05

        # Catalogue download endpoint returns moved coordinates.
        dl = client.get(f"/api/models/{cat_id}/catalogue", params={"session_id": sid})
        assert dl.status_code == 200
        dl_rows = dl.json()
        assert len(dl_rows) == 2
        assert abs(dl_rows[0]["dec"] - target_dec) < 0.2

        # Export config + bundle: MUST NOT reference original paths and MUST write moved copies.
        exp = client.post(
            "/api/config/export",
            json={
                "session_id": sid,
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert exp.status_code == 200
        exp_body = exp.json()
        assert exp_body["external_files"] == []
        for orig_p in (fits_i, fits_a, cube_p, cat_p):
            assert str(orig_p) not in exp_body["json"]

        bundle = client.post(
            "/api/config/bundle",
            json={
                "session_id": sid,
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert bundle.status_code == 200
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
            names = set(zf.namelist())
            cfg_in_zip = json.loads(zf.read("skasim-plan/skasim-plan.json"))
            assert len(cfg_in_zip["models"]) == 3
            for m_entry in cfg_in_zip["models"]:
                if m_entry["type"] == "component_sky_model":
                    rel = m_entry["path"]
                    assert not Path(rel).is_absolute()
                    assert f"skasim-plan/{rel}" in names
                    bundled_rows = json.loads(zf.read(f"skasim-plan/{rel}"))
                    assert abs(bundled_rows[0]["dec"] - target_dec) < 0.2
                elif m_entry["type"] == "continuum_i_alpha":
                    si_rel, al_rel = m_entry["stokes_i"], m_entry["alpha"]
                    assert f"skasim-plan/{si_rel}" in names
                    assert f"skasim-plan/{al_rel}" in names
                    rt_i_alpha = load_continuum_i_alpha(
                        zf.read(f"skasim-plan/{si_rel}"),
                        zf.read(f"skasim-plan/{al_rel}"),
                        reference_frequency_hz=m_entry["reference_frequency_hz"],
                    )
                    assert not any(c.code == "alpha_wcs" for c in rt_i_alpha.checks)
                    ra_z, dec_z, _, _ = model_intrinsic_geometry(rt_i_alpha)
                    assert ra_z is not None and dec_z is not None
                    assert abs(ra_z - target_ra) < 1e-4
                    assert abs(dec_z - target_dec) < 1e-4
                elif m_entry["type"] == "spectral_cube":
                    cube_rel = m_entry["cube"]
                    assert f"skasim-plan/{cube_rel}" in names
                    rt_cube = load_spectral_cube(zf.read(f"skasim-plan/{cube_rel}"))
                    ra_z, dec_z, _, _ = model_intrinsic_geometry(rt_cube)
                    assert ra_z is not None and dec_z is not None
                    assert abs(ra_z - target_ra) < 1e-4
                    assert abs(dec_z - target_dec) < 1e-4

        # Original files on disk must be untouched byte-for-byte.
        for p, expected_bytes in orig_bytes.items():
            assert p.read_bytes() == expected_bytes

        # Restore returns exact original position and restores external path behavior on export.
        rest = client.post(
            f"/api/models/{snr_id}/move",
            json={"session_id": sid, "restore": True},
        )
        assert rest.status_code == 200
        rest_meta = rest.json()["model"]
        assert rest_meta["moved"] is False
        assert rest_meta["original_center_str"] is None
        assert abs(rest_meta["center_ra_deg"] - 30.0) < 1e-4
        assert abs(rest_meta["center_dec_deg"] - 60.0) < 1e-4

        exp_rest = client.post(
            "/api/config/export",
            json={
                "session_id": sid,
                "model_ids": [snr_id],
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert exp_rest.status_code == 200
        assert str(fits_i) in exp_rest.json()["external_files"]


def test_api_move_inline_builder_demo_and_background_and_companion_attach(tmp_path: Path):
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        # 1. Demos + move + restore
        demos = client.post(
            "/api/models/demos",
            json={"center_ra_deg": 150.0, "center_dec_deg": 30.0},
        ).json()
        sid = demos["session_id"]
        frii_orig = next(m for m in demos["models"] if m["model_id"] == "demo_frii")

        m_res = client.post(
            "/api/models/demo_frii/move",
            json={"session_id": sid, "target_ra_deg": 200.0, "target_dec_deg": -50.0},
        )
        assert m_res.status_code == 200
        assert m_res.json()["model"]["moved"] is True
        assert abs(m_res.json()["model"]["center_dec_deg"] - (-50.0)) < 1e-5

        # Repeated move to a second target rotates from original (no drift on restore).
        m_res2 = client.post(
            "/api/models/demo_frii/move",
            json={"session_id": sid, "target_ra_deg": 10.0, "target_dec_deg": -75.0},
        )
        assert m_res2.status_code == 200
        assert (
            abs(m_res2.json()["model"]["original_center_dec_deg"] - frii_orig["center_dec_deg"])
            < 1e-5
        )

        # 2. Inline builder model
        inl = client.post(
            "/api/models/builder",
            json={
                "session_id": sid,
                "name": "Builder double",
                "center_ra_deg": 120.0,
                "center_dec_deg": 40.0,
                "sources": [
                    {"east_offset_arcsec": -10.0, "north_offset_arcsec": 0.0, "flux_jy": 0.2},
                    {"east_offset_arcsec": 10.0, "north_offset_arcsec": 0.0, "flux_jy": 0.2},
                ],
            },
        )
        assert inl.status_code == 200
        inl_id = inl.json()["model"]["model_id"]
        m_inl = client.post(
            f"/api/models/{inl_id}/move",
            json={"session_id": sid, "target_ra_deg": 150.0, "target_dec_deg": -35.0},
        )
        assert m_inl.status_code == 200
        assert m_inl.json()["model"]["moved"] is True
        assert abs(m_inl.json()["model"]["center_dec_deg"] - (-35.0)) < 1e-4

        # 3. Synthetic background model
        bg = client.post(
            "/api/models/background",
            json={
                "session_id": sid,
                "center_ra_deg": 150.0,
                "center_dec_deg": -30.0,
                "frequency_mhz": 1400.0,
                "pb_fwhm_deg": 1.0,
                "pb_fraction": 0.2,
                "n_sources": 50,
                "seed": 1,
            },
        )
        assert bg.status_code == 200
        bg_id = bg.json()["model"]["model_id"]
        m_bg = client.post(
            f"/api/models/{bg_id}/move",
            json={"session_id": sid, "target_ra_deg": 60.0, "target_dec_deg": -60.0},
        )
        assert m_bg.status_code == 200
        assert m_bg.json()["model"]["moved"] is True
        assert abs(m_bg.json()["model"]["center_dec_deg"] - (-60.0)) < 1e-3

        # 4. Upload Stokes I -> move -> attach companion alpha FITS -> stays moved & aligned!
        stokes_path = _make_fits_2d(tmp_path / "up_i.fits", ra_deg=80.0, dec_deg=25.0, value=0.4)
        alpha_path = _make_fits_2d(
            tmp_path / "up_a.fits", ra_deg=80.0, dec_deg=25.0, bunit="", value=-0.8
        )
        up_i = client.post(
            "/api/models",
            data={"session_id": sid},
            files={"file": ("up_i.fits", stokes_path.read_bytes(), "application/fits")},
        )
        assert up_i.status_code == 200
        up_id = up_i.json()["model"]["model_id"]
        m_up = client.post(
            f"/api/models/{up_id}/move",
            json={"session_id": sid, "target_ra_deg": 250.0, "target_dec_deg": -40.0},
        )
        assert m_up.status_code == 200
        up_a = client.post(
            "/api/models",
            data={"session_id": sid, "attach_to_model_id": up_id},
            files={"file": ("up_a.fits", alpha_path.read_bytes(), "application/fits")},
        )
        assert up_a.status_code == 200
        attached = up_a.json()["model"]
        assert attached["kind"] == "continuum_i_alpha"
        assert attached["moved"] is True
        assert abs(attached["center_ra_deg"] - 250.0) < 1e-4
        assert abs(attached["center_dec_deg"] - (-40.0)) < 1e-4
        assert not any(c["code"] == "alpha_wcs" for c in attached["checks"])

        # 5. Error handling
        assert (
            client.post(
                "/api/models/nonexistent/move",
                json={"session_id": sid, "target_ra_deg": 10.0, "target_dec_deg": -20.0},
            ).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/models/{up_id}/move",
                json={"session_id": sid},
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/models/{up_id}/move",
                json={"session_id": sid, "target_ra_deg": 10.0},
            ).status_code
            == 422
        )


def test_moved_uploaded_fits_bundle_writes_updated_wcs(tmp_path: Path):
    """Uploading a FITS file and moving it must bundle the moved WCS, not the raw uploaded file."""
    f1 = _make_fits_2d(tmp_path / "sky.fits", ra_deg=15.0, dec_deg=50.0, value=0.5)
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        default = _short_default_config(client, center="14h00m00.00s -50d00m00.0s")
        up = client.post(
            "/api/models",
            files={"file": ("sky.fits", f1.read_bytes(), "application/fits")},
        )
        assert up.status_code == 200
        sid = up.json()["session_id"]
        mid = up.json()["model"]["model_id"]

        mv = client.post(
            f"/api/models/{mid}/move",
            json={"session_id": sid, "target_ra_deg": 210.0, "target_dec_deg": -50.0},
        )
        assert mv.status_code == 200

        bundle = client.post(
            "/api/config/bundle",
            json={
                "session_id": sid,
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert bundle.status_code == 200
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
            cfg = json.loads(zf.read("skasim-plan/skasim-plan.json"))
            rel = cfg["models"][0]["stokes_i"]
            loaded = load_stokes_i_fits(zf.read(f"skasim-plan/{rel}"))
            ra, dec, _, _ = model_intrinsic_geometry(loaded)
            assert ra is not None and dec is not None
            assert abs(ra - 210.0) < 1e-4
            assert abs(dec - (-50.0)) < 1e-4


def test_moved_duplicate_filenames_disambiguate_in_bundle(tmp_path: Path):
    """Two moved models with the same filename must not overwrite each other in the bundle."""
    d1, d2 = tmp_path / "a", tmp_path / "b"
    d1.mkdir()
    d2.mkdir()
    f1 = _make_fits_2d(d1 / "sky.fits", ra_deg=10.0, dec_deg=40.0, value=0.2)
    f2 = _make_fits_2d(d2 / "sky.fits", ra_deg=20.0, dec_deg=50.0, value=0.8)

    app = create_app(allow_local_paths=True)
    with TestClient(app) as client:
        default = _short_default_config(client, center="10h00m00.00s -30d00m00.0s")
        r1 = client.post("/api/models/local", json={"path": str(f1)})
        sid = r1.json()["session_id"]
        id1 = r1.json()["model"]["model_id"]
        r2 = client.post("/api/models/local", json={"session_id": sid, "path": str(f2)})
        id2 = r2.json()["model"]["model_id"]

        for mid in (id1, id2):
            mv = client.post(
                f"/api/models/{mid}/move",
                json={"session_id": sid, "target_ra_deg": 150.0, "target_dec_deg": -30.0},
            )
            assert mv.status_code == 200

        bundle = client.post(
            "/api/config/bundle",
            json={
                "session_id": sid,
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert bundle.status_code == 200
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
            cfg = json.loads(zf.read("skasim-plan/skasim-plan.json"))
            paths = [m["stokes_i"] for m in cfg["models"]]
            assert len(paths) == 2 and len(set(paths)) == 2
            peaks = sorted(
                float(np.max(load_stokes_i_fits(zf.read(f"skasim-plan/{p}")).data)) for p in paths
            )
            assert np.allclose(peaks, [0.2, 0.8], atol=1e-5)


def test_moved_copy_never_collides_with_unmoved_file_of_same_name(tmp_path: Path):
    """A moved ``sky.fits`` and an unmoved upload literally named ``sky_moved.fits``."""
    f_moved = _make_fits_2d(tmp_path / "sky.fits", ra_deg=10.0, dec_deg=40.0, value=0.2)
    f_plain = _make_fits_2d(tmp_path / "sky_moved.fits", ra_deg=150.0, dec_deg=-30.0, value=0.8)
    app = create_app()
    with TestClient(app) as client:
        default = _short_default_config(client, center="10h00m00.00s -30d00m00.0s")
        r1 = client.post(
            "/api/models",
            files={"file": ("sky.fits", f_moved.read_bytes(), "application/fits")},
        )
        assert r1.status_code == 200
        sid = r1.json()["session_id"]
        id1 = r1.json()["model"]["model_id"]
        mv = client.post(
            f"/api/models/{id1}/move",
            json={"session_id": sid, "target_ra_deg": 150.0, "target_dec_deg": -30.0},
        )
        assert mv.status_code == 200
        r2 = client.post(
            "/api/models",
            data={"session_id": sid},
            files={"file": ("sky_moved.fits", f_plain.read_bytes(), "application/fits")},
        )
        assert r2.status_code == 200 and r2.json()["model"]["moved"] is False
        bundle = client.post(
            "/api/config/bundle",
            json={
                "session_id": sid,
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert bundle.status_code == 200
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
            cfg = json.loads(zf.read("skasim-plan/skasim-plan.json"))
            paths = [m["stokes_i"] for m in cfg["models"]]
            assert len(paths) == 2 and len(set(paths)) == 2
            peaks = [
                float(np.max(load_stokes_i_fits(zf.read(f"skasim-plan/{p}")).data)) for p in paths
            ]
            assert np.allclose(sorted(peaks), [0.2, 0.8], atol=1e-5)


def test_moved_casa_taylor_terms_exports_moved_fits_without_original_path(tmp_path: Path):
    """A moved CASA .tt0/.tt1 model must export moved FITS copies and never reference disk dirs."""
    from tests.test_casa_image import write_synthetic_casa_image

    img_tt0 = np.zeros((16, 16), dtype=np.float32)
    img_tt0[8, 8] = 1.0
    img_tt1 = np.zeros((16, 16), dtype=np.float32)
    img_tt1[8, 8] = -0.7
    tt0_dir = write_synthetic_casa_image(tmp_path / "src.tt0", img_tt0, crval_deg=(25.0, 55.0))
    tt1_dir = write_synthetic_casa_image(tmp_path / "src.tt1", img_tt1, crval_deg=(25.0, 55.0))

    app = create_app(allow_local_paths=True)
    with TestClient(app) as client:
        default = _short_default_config(client, center="12h00m00.00s -40d00m00.0s")
        r0 = client.post("/api/models/local", json={"path": str(tt0_dir)})
        assert r0.status_code == 200
        sid = r0.json()["session_id"]
        mid = r0.json()["model"]["model_id"]
        r1 = client.post(
            "/api/models/local",
            json={"session_id": sid, "path": str(tt1_dir), "attach_to_model_id": mid},
        )
        assert r1.status_code == 200

        mv = client.post(
            f"/api/models/{mid}/move",
            json={"session_id": sid, "target_ra_deg": 180.0, "target_dec_deg": -40.0},
        )
        assert mv.status_code == 200

        exp = client.post(
            "/api/config/export",
            json={
                "session_id": sid,
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert exp.status_code == 200
        assert exp.json()["external_files"] == []
        assert str(tt0_dir) not in exp.json()["json"]
        assert str(tt1_dir) not in exp.json()["json"]

        bundle = client.post(
            "/api/config/bundle",
            json={
                "session_id": sid,
                "config": default["config"],
                "extra_flags": default["extra_flags"],
            },
        )
        assert bundle.status_code == 200
        with zipfile.ZipFile(io.BytesIO(bundle.content)) as zf:
            cfg = json.loads(zf.read("skasim-plan/skasim-plan.json"))
            entry = cfg["models"][0]
            assert entry["type"] == "continuum_i_alpha"
            rt = load_continuum_i_alpha(
                zf.read(f"skasim-plan/{entry['stokes_i']}"),
                zf.read(f"skasim-plan/{entry['alpha']}"),
                reference_frequency_hz=entry["reference_frequency_hz"],
            )
            assert not any(c.code == "alpha_wcs" for c in rt.checks)
            ra, dec, _, _ = model_intrinsic_geometry(rt)
            assert ra is not None and dec is not None
            assert abs(ra - 180.0) < 1e-4
            assert abs(dec - (-40.0)) < 1e-4
