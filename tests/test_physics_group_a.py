"""Regression tests for Group A physics fixes (F-02, F-10, F-11, H5, M3, M1, F-12)."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from test_estimate_physics import reference
from test_preview_and_reviews import point

from skasim_planner.estimate import _details, _sensitivity
from skasim_planner.estimate.preview import (
    _cached_fits_bilerp,
    _convolve_restored_wide,
    _wide_restoring_params,
    model_plane,
    render_sky_preview,
    render_sky_preview_fits,
)
from skasim_planner.estimate.residuals import (
    CleanSettings,
    SplitContext,
    clean_depth,
    clean_settings,
    prepare_split,
)
from skasim_planner.estimate.smearing import SmearingModel, exact_boxcar_retention
from skasim_planner.flags import extra_checks
from skasim_planner.models.casa_image import _extract_casa_wcs_and_axes
from skasim_planner.models.loaders import (
    _check_stokes_header_card,
    load_spectral_cube,
    load_stokes_i_fits,
    validate_models,
)
from skasim_planner.models.schemas import CatalogSource, SkyModelDescriptor
from skasim_planner.provenance import CheckSeverity, Provenance
from skasim_planner.skasim_adapter import resolve_run


def _tan_model(ra_deg: float, dec_deg: float, cdelt1: float, cdelt2: float, n: int = 9):
    wcs = WCS(naxis=2)
    wcs.wcs.crval = [ra_deg, dec_deg]
    wcs.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    wcs.wcs.cdelt = [cdelt1, cdelt2]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    data = np.zeros((n, n), dtype=np.float32)
    data[n // 2, n // 2] = 1.0
    return SkyModelDescriptor(
        kind="static_stokes_maps",
        name="tan_src",
        data=data,
        wcs=wcs,
        bunit="Jy/pixel",
    )


# ---------------------------------------------------------------------------------------------
# F-02: FITS reprojection cos(theta) solid-angle Jacobian and non-square FITS pixels
# ---------------------------------------------------------------------------------------------


def test_f02_fits_reprojection_conserves_flux_at_wide_offset_and_nonsquare_pixels():
    run = resolve_run(
        {
            "telescope": "SKA-MID-AAstar",
            "center": "10h00m00s +00d00m00s",
            "observation": {"frequency_mhz": 1400.0, "bandwidth_mhz": 25.0, "n_channels": 1},
            "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 0.7}],
        }
    )
    # 1 Jy TAN source at Dec = +60 deg (60 deg from phase centre Dec = 0 deg)
    # where SIN cos(theta) = 0.5, reprojected onto fine cs = 0.002 deg pixels.
    m_off = _tan_model(150.0, 60.0, -0.02, 0.02, n=9)
    cm = math.degrees(math.sin(math.radians(60.0)))
    plane_off = model_plane(
        run, (m_off,), np.array([1400.0]), np.array([1.0]), 64, 0.002, 0.0, cm, pb=False
    )
    assert float(plane_off.sum()) == pytest.approx(1.0, rel=1e-2)

    # Non-square (200:1) rectangular TAN pixels (0.02 deg x 0.0001 deg) onto cs = 0.0008 deg.
    m_rect = _tan_model(150.0, 0.0, -0.02, 0.0001, n=9)
    plane_rect = model_plane(
        run, (m_rect,), np.array([1400.0]), np.array([1.0]), 64, 0.0008, 0.0, 0.0, pb=False
    )
    assert float(plane_rect.sum()) == pytest.approx(1.0, rel=1e-2)


# ---------------------------------------------------------------------------------------------
# F-10: LONPOLE = 180.0 at Dec = +90 deg and non-I STOKES card rejection on re-import
# ---------------------------------------------------------------------------------------------


def test_f10_fits_export_lonpole_at_north_pole_and_stokes_roundtrip():
    cfg = {
        "telescope": "SKA-MID-AAstar",
        "center": "10h00m00s +90d00m00s",
        "observation": {
            "frequency_mhz": 1400.0,
            "bandwidth_mhz": 25.0,
            "n_channels": 1,
            "observation_time_s": 60,
        },
        "noise_injection": {"enabled": False},
        "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 0.5, "pixels": 1024}],
    }
    run, _, wt, psf = _details(cfg, "cont", "kaiser_bessel", False, {})
    # Source at (l=+0.03 deg, m=-0.04 deg) from the North Celestial Pole.
    l_rad, m_rad = math.radians(0.03), math.radians(-0.04)
    src_dec = math.degrees(math.asin(math.sqrt(1.0 - l_rad**2 - m_rad**2)))
    # At dec0 = +90 deg: l = cos(dec)*sin(dRA), m = -cos(dec)*cos(dRA)
    d_ra = math.degrees(math.atan2(l_rad, -m_rad))
    src_ra = (150.0 + d_ra) % 360.0
    src_coord = SkyCoord(src_ra, src_dec, unit="deg")
    src = CatalogSource(
        ra=src_ra,
        dec=src_dec,
        I=10.0,
        Q=-2.5,
        U=1.2,
        V=0.5,
        ref_freq=1.4e9,
        spec_index=0.0,
        rot_meas=0.0,
        major_axis=0.0,
        minor_axis=0.0,
        pa=0.0,
        true_redshift=0.0,
        obs_redshift=0.0,
    )
    cat = SkyModelDescriptor(kind="component_sky_model", name="pole_src", sources=(src,))

    fits_i, is_cube, _ = render_sky_preview_fits(
        run, "cont", psf, wt, 0.0, size=64, zoom=1.0, view="model", noise=False, models=(cat,)
    )
    assert not is_cube
    with fits.open(io.BytesIO(fits_i)) as hdul:
        hdr = hdul[0].header
        data = hdul[0].data
        assert hdr.get("LONPOLE") == pytest.approx(180.0)
        yp, xp = np.unravel_index(int(np.argmax(data)), data.shape)
        sky = WCS(hdr).celestial.pixel_to_world(float(xp), float(yp))
        cell_as = abs(float(hdr["CDELT2"])) * 3600.0
        assert sky.separation(src_coord).arcsec < cell_as

    # Stokes Q export must be rejected by load_stokes_i_fits (not silently loaded as Stokes I).
    run_q = resolve_run(cfg, extra_flags={"cont": "-pol Q"})
    fits_q, _, _ = render_sky_preview_fits(
        run_q, "cont", psf, wt, 0.0, size=64, zoom=1.0, view="model", noise=False, models=(cat,)
    )
    with pytest.raises(ValueError, match="Stokes"):
        load_stokes_i_fits(fits_q)

    # Also verify 3D Stokes Q cube export is rejected by load_spectral_cube.
    cfg_cube = {
        **cfg,
        "center": "10h00m00s -30d00m00s",
        "observation": {
            "frequency_mhz": 1400.0,
            "bandwidth_mhz": 25.0,
            "n_channels": 4,
            "observation_time_s": 60,
        },
        "imaging": [
            {
                "tag": "hi",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "fov_deg": 0.5,
                "pixels": 512,
            }
        ],
    }
    run_cq, _, wt_cq, psf_cq = _details(
        cfg_cube, "hi", "kaiser_bessel", False, {"extra_flags": {"hi": "-pol Q"}}
    )
    fits_cq, is_cube_q, _ = render_sky_preview_fits(
        run_cq,
        "hi",
        psf_cq,
        wt_cq,
        0.0,
        size=32,
        zoom=1.0,
        view="model",
        noise=False,
        models=(cat,),
    )
    assert is_cube_q
    with pytest.raises(ValueError, match="Stokes"):
        load_spectral_cube(fits_cq)


# ---------------------------------------------------------------------------------------------
# F-11: clean_settings SKASim defaults (-auto-threshold 0.3, -auto-mask 3.0, continuum -multiscale)
#       and -gain 1.0 loss fix
# ---------------------------------------------------------------------------------------------


def test_f11_clean_settings_skasim_defaults_and_gain_one():
    base_cfg = {
        "telescope": "SKA-MID-AAstar",
        "center": "10h -30d",
        "observation": {
            "frequency_mhz": 1400.0,
            "bandwidth_mhz": 25.0,
            "n_channels": 8,
            "observation_time_s": 600,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.7,
                "clean_iterations": 20000,
            },
            {"tag": "hi", "imager": "wsclean", "spectral_mode": "cube", "fov_deg": 0.07},
            {
                "tag": "no_ms",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.7,
                "multiscale": False,
                "auto_threshold": 0.0,
                "auto_mask": 0.0,
            },
        ],
    }
    run = resolve_run(base_cfg)

    # Continuum default: SKASim adds -auto-threshold 0.3, -auto-mask 3.0, -multiscale.
    s_cont = clean_settings(run, "cont")
    assert s_cont.auto_threshold == pytest.approx(0.3)
    assert s_cont.auto_mask == pytest.approx(3.0)
    assert s_cont.multiscale is True
    assert s_cont.defaults_provenance == Provenance.SKASIM_RULE

    # Cube default: SKASim disables multiscale, keeps -auto-threshold 0.3 and -auto-mask 3.0.
    s_hi = clean_settings(run, "hi")
    assert s_hi.auto_threshold == pytest.approx(0.3)
    assert s_hi.auto_mask == pytest.approx(3.0)
    assert s_hi.multiscale is False

    # Explicit 0 / False overrides are honoured (not replaced by defaults).
    s_no_ms = clean_settings(run, "no_ms")
    assert s_no_ms.auto_threshold == pytest.approx(0.0)
    assert s_no_ms.auto_mask == pytest.approx(0.0)
    assert s_no_ms.multiscale is False

    # CleanDepth records -auto-mask as unmodelled when active.
    d_cont = clean_depth(s_cont, np.array([1e-3]), np.array([1.0]), 5e-6, 1000.0)
    assert d_cont.auto_mask == pytest.approx(3.0)
    assert d_cont.auto_mask_unmodelled is True
    assert d_cont.defaults_provenance == Provenance.SKASIM_RULE
    assert d_cont.limited_by == "auto-threshold"
    assert d_cont.threshold_jy == pytest.approx(0.3 * 5e-6)

    # -gain 1.0 removes an isolated 1 Jy point source in 1 iteration (not 1 - 1/e = 0.368).
    d_gain1 = clean_depth(
        CleanSettings(True, 1, 1.0, 0.0, 0.0), np.array([1.0]), np.array([1.0]), 0.0, 0.0
    )
    assert d_gain1.threshold_jy < 1e-9


# ---------------------------------------------------------------------------------------------
# H5: restoring-halo clipping and off-centre wrap at extreme zoom (>= 512)
# ---------------------------------------------------------------------------------------------


def test_h5_restoring_beam_no_wrap_or_clip_at_extreme_zoom():
    cfg = reference(duration=8).config.model_dump(mode="json")
    cfg["imaging"] = [
        {
            "tag": "hi",
            "imager": "wsclean",
            "fov_deg": 0.7,
            "spectral_mode": "cube",
            "wsclean_command": "wsclean -taper-gaussian 10asec",
        }
    ]
    run, _, wt, psf = _details(cfg, "hi", "kaiser_bessel", False, {})
    size = 128
    zoom = 512.0
    view_fov_as = run.geometries["hi"].effective_fov_deg * 3600.0 / zoom

    # 1) Centred 1 Jy point source stays 1.000 Jy/beam.
    p_cen = render_sky_preview(
        run,
        "hi",
        psf,
        wt,
        0.0,
        size=size,
        zoom=zoom,
        view="restored",
        noise=False,
        models=[point()],
    )
    assert float(p_cen.image.max()) == pytest.approx(1.0, rel=1e-2)

    # 2) Off-centre 1 Jy point source just East of the viewport (0.6 * view_fov) must NOT wrap
    #    onto the West edge: compare West edge pixel against exact analytical Gaussian value.
    p_off = render_sky_preview(
        run,
        "hi",
        psf,
        wt,
        0.0,
        size=size,
        zoom=zoom,
        view="restored",
        noise=False,
        models=[point(0.6 * view_fov_as)],
    )
    cs_as = p_off.cell_arcsec
    # Pixel (row=size//2, col=size-1) is at east = -(size//2 - 1) * cs_as, north = 0.
    east_west_edge = -(size // 2 - 1) * cs_as
    dl = east_west_edge - 0.6 * view_fov_as
    pa = math.radians(psf.pa_deg)
    a_as = psf.maj_arcsec / math.sqrt(8.0 * math.log(2.0))
    b_as = psf.min_arcsec / math.sqrt(8.0 * math.log(2.0))
    maj_d = dl * math.sin(pa)
    min_d = dl * math.cos(pa)
    expected_west = math.exp(-0.5 * ((maj_d / a_as) ** 2 + (min_d / b_as) ** 2))
    assert float(p_off.image[size // 2, -1]) == pytest.approx(expected_west, rel=0.02, abs=1e-3)

    # 3) Uniform extended sheet of 1 Jy/deg^2 must read Omega_beam (in deg^2) Jy/beam, not clipped.
    wcs_sheet = WCS(naxis=2)
    wcs_sheet.wcs.crval = [150.0, -30.0]
    wcs_sheet.wcs.crpix = [33.0, 33.0]
    sheet_cell = 0.002  # deg (covers 0.13 deg >> 10" beam)
    wcs_sheet.wcs.cdelt = [-sheet_cell, sheet_cell]
    wcs_sheet.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    sheet = SkyModelDescriptor(
        kind="static_stokes_maps",
        name="sheet",
        data=np.full((65, 65), sheet_cell**2, dtype=np.float32),  # 1 Jy / deg^2
        wcs=wcs_sheet,
        bunit="Jy/pixel",
    )
    p_sheet = render_sky_preview(
        run, "hi", psf, wt, 0.0, size=size, zoom=zoom, view="restored", noise=False, models=[sheet]
    )
    omega_beam_deg2 = (math.pi * psf.maj_arcsec * psf.min_arcsec / (4.0 * math.log(2.0))) / (
        3600.0**2
    )
    assert float(p_sheet.image[size // 2, size // 2]) == pytest.approx(omega_beam_deg2, rel=0.03)


# ---------------------------------------------------------------------------------------------
# M3: clean_depth n_beams uses dirty beam (psf_beam), invariant to -beam-size
# ---------------------------------------------------------------------------------------------


def test_m3_clean_depth_n_beams_uses_dirty_beam():
    cfg = reference(duration=14400).config.model_dump(mode="json")
    r_def = resolve_run(cfg, extra_flags={"cont": ""})
    r_big = resolve_run(cfg, extra_flags={"cont": "-beam-size 30asec"})
    _, _, wt, psf = _details(r_def, "cont", "kaiser_bessel", False, {})
    _, cont_rms, _ = _sensitivity(r_def, wt)
    dirty_beam = (psf.maj_arcsec, psf.min_arcsec, psf.pa_deg)

    ctx_def = SplitContext(r_def, "cont", wt, (1393.24,), (1.0,), "I", dirty_beam, dirty_beam)
    ctx_big = SplitContext(
        r_big, "cont", wt, (1393.24,), (1.0,), "I", (30.0, 30.0, 0.0), dirty_beam
    )

    sp_def = prepare_split(ctx_def, (point(),), cont_rms)
    sp_big = prepare_split(ctx_big, (point(),), cont_rms)
    assert sp_big.depth.threshold_jy == pytest.approx(sp_def.depth.threshold_jy, rel=1e-6)


# ---------------------------------------------------------------------------------------------
# M1: joint 2-D smearing retention when bandwidth and time streaks are collinear
# ---------------------------------------------------------------------------------------------


def test_m1_joint_2d_retention_collinear_vs_orthogonal():
    # Construct a SmearingModel where at (east=1 deg, north=0), bandwidth streak is purely
    # along east (dl_bw = frac_bw * l, dm_bw = 0) and time streak is purely collinear along east
    # (dl_t = d_ha * a_uu * l, dm_t = 0) with equal length beta = 2.0 beam FWHMs.
    beam_as = 36.0  # 0.01 deg
    beam_rad = math.radians(beam_as / 3600.0)
    l_deg = 1.0
    l_rad = math.radians(l_deg)
    beta = 2.0
    frac_bw = beta * beam_rad / l_rad
    d_ha = frac_bw

    mod_collinear = SmearingModel(
        frac_bw=frac_bw,
        d_ha_rad=d_ha,
        sin_dec=0.0,
        a_uu=1.0,
        a_uv=0.0,
        channel_width_mhz=1.0,
        eff_freq_mhz=100.0,
        dump_time_s=8.0,
    )
    ret_col = float(mod_collinear.retention_at(np.array([l_deg]), np.array([0.0]), beam_as)[0])
    # Exact 2-D collinear boxcar integral for beta1 = beta2 = 2.0 is 0.44207 (vs 0.27287 product).
    x = np.linspace(-0.5, 0.5, 400, endpoint=False) + 0.5 / 400
    exact_col = float(np.mean(np.exp(-4.0 * math.log(2.0) * (beta * x[:, None] + beta * x) ** 2)))
    assert ret_col == pytest.approx(exact_col, rel=1e-3)

    # Orthogonal streaks (a_uu=0, a_uv=1 -> dm_t = d_ha * l) must match product R_box(beta)^2.
    mod_orth = SmearingModel(
        frac_bw=frac_bw,
        d_ha_rad=d_ha,
        sin_dec=0.0,
        a_uu=0.0,
        a_uv=1.0,
        channel_width_mhz=1.0,
        eff_freq_mhz=100.0,
        dump_time_s=8.0,
    )
    ret_orth = float(mod_orth.retention_at(np.array([l_deg]), np.array([0.0]), beam_as)[0])
    expected_orth = float(exact_boxcar_retention(beta) ** 2)
    assert ret_orth == pytest.approx(expected_orth, rel=1e-3)

    # view_meta.min_retention must also reflect the joint 2-D retention (not p_bw * p_t).
    meta_col = mod_collinear.view_meta(l_deg, 0.0, 0.0, beam_as)
    assert meta_col.min_retention == pytest.approx(exact_col, rel=1e-3)

    # Elliptical beam PA support: a streak along East (PA=90) sees beam_maj when PA=90
    # and beam_min when PA=0.
    ret_along_maj = float(
        mod_collinear.retention_at(
            np.array([l_deg]),
            np.array([0.0]),
            beam_as * 2.0,
            beam_min_arcsec=beam_as,
            beam_pa_deg=90.0,
        )[0]
    )
    ret_along_min = float(
        mod_collinear.retention_at(
            np.array([l_deg]),
            np.array([0.0]),
            beam_as * 2.0,
            beam_min_arcsec=beam_as,
            beam_pa_deg=0.0,
        )[0]
    )
    assert ret_along_maj > ret_along_min
    assert ret_along_min == pytest.approx(exact_col, rel=1e-3)


# ---------------------------------------------------------------------------------------------
# F-12: non-TOPOCENT specsys warning check and honest TOPOCENT FITS export with HISTORY
# ---------------------------------------------------------------------------------------------


def test_f12_specsys_warning_and_fits_history():
    wcs = WCS(naxis=2)
    wcs.wcs.crval = [150.0, -30.0]
    wcs.wcs.crpix = [33.0, 33.0]
    wcs.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    freqs = np.linspace(1390e6, 1396e6, 4)
    df = freqs[1] - freqs[0]
    edges = np.r_[freqs - df / 2, freqs[-1] + df / 2]
    cube_bary = SkyModelDescriptor(
        kind="spectral_cube",
        name="bary_cube",
        data=np.zeros((4, 64, 64), dtype=np.float32),
        wcs=wcs,
        bunit="Jy/pixel",
        frequencies_hz=freqs,
        frequency_edges_hz=edges,
        specsys="BARYCENT",
    )
    cube_topo = SkyModelDescriptor(
        kind="spectral_cube",
        name="topo_cube",
        data=np.zeros((4, 64, 64), dtype=np.float32),
        wcs=wcs,
        bunit="Jy/pixel",
        frequencies_hz=freqs,
        frequency_edges_hz=edges,
        specsys="TOPOCENT",
    )

    checks_bary = validate_models([cube_bary])
    spec_checks = [c for c in checks_bary if c.code == "cube_specsys_topocentric"]
    assert len(spec_checks) == 1
    assert spec_checks[0].severity == CheckSeverity.WARNING
    assert "BARYCENT" in spec_checks[0].message

    checks_topo = validate_models([cube_topo])
    assert not any(c.code == "cube_specsys_topocentric" for c in checks_topo)

    cfg = {
        "telescope": "SKA-MID-AAstar",
        "center": "10h00m00s -30d00m00s",
        "observation": {
            "frequency_mhz": 1393.0,
            "bandwidth_mhz": 8.0,
            "n_channels": 4,
            "observation_time_s": 60,
        },
        "noise_injection": {"enabled": False},
        "imaging": [
            {
                "tag": "hi",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "fov_deg": 0.1,
                "pixels": 256,
            }
        ],
    }
    run, _, wt, psf = _details(cfg, "hi", "kaiser_bessel", False, {})
    run_with_cube = resolve_run(cfg, models=(cube_bary,))
    assert any(c.code == "cube_specsys_topocentric" for c in run_with_cube.checks)

    fits_bytes, is_cube, _ = render_sky_preview_fits(
        run_with_cube, "hi", psf, wt, 0.0, size=32, zoom=1.0, view="model", noise=False
    )
    assert is_cube
    with fits.open(io.BytesIO(fits_bytes)) as hdul:
        hdr = hdul[0].header
        assert hdr["SPECSYS"] == "TOPOCENT"
        history = " ".join(str(line) for line in hdr.get("HISTORY", []))
        assert "BARYCENT" in history and "TOPOCENT" in history


# ---------------------------------------------------------------------------------------------
# Follow-up S1: F-02 inverse-bilinear gate must account for cos(theta) foreshortening
# ---------------------------------------------------------------------------------------------


def test_s1_f02_bilerp_gate_accounts_for_cos_theta_foreshortening():
    run = resolve_run(
        {
            "telescope": "SKA-MID-AAstar",
            "center": "10h00m00s +00d00m00s",
            "observation": {"frequency_mhz": 1400.0, "bandwidth_mhz": 25.0, "n_channels": 1},
            "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 0.7}],
        }
    )
    cm60 = math.degrees(math.sin(math.radians(60.0)))

    # 1) Single-pixel 1 Jy TAN source at Delta-dec = 60 deg (cos(theta) = 0.5):
    #    both sides of the old 1.5 threshold (1.49 and 1.51) and just below the foreshortened
    #    3.0 threshold (2.95) must stay in forward-splat and conserve flux to 1e-3 across pans.
    m_delta = _tan_model(150.0, 60.0, -0.02, 0.02, n=9)
    for factor in (1.49, 1.51, 2.95):
        cs = 0.02 / factor
        for sh in (0.0, 0.25, 0.5):
            plane = model_plane(
                run,
                (m_delta,),
                np.array([1400.0]),
                np.array([1.0]),
                64,
                cs,
                0.0,
                cm60 + sh * cs,
                pb=False,
            )
            assert float(plane.sum()) == pytest.approx(1.0, rel=1e-3)

    # 2) Resolved 1 Jy TAN Gaussian (sigma = 3 px) at Delta-dec = 60 deg on both sides of the
    #    foreshortened threshold (2.95 -> forward splat fallback; 3.10 -> inverse bilerp):
    #    flux must be conserved to 1e-3 on both sides across sub-pixel pans.
    yy, xx = np.mgrid[-12:13, -12:13]
    gauss = np.exp(-0.5 * (xx**2 + yy**2) / 3.0**2)
    gauss = (gauss / gauss.sum()).astype(np.float32)
    wcs_g = WCS(naxis=2)
    wcs_g.wcs.crval = [150.0, 60.0]
    wcs_g.wcs.crpix = [13.0, 13.0]
    wcs_g.wcs.cdelt = [-0.02, 0.02]
    wcs_g.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    m_gauss = SkyModelDescriptor(
        kind="static_stokes_maps", name="tan_gauss", data=gauss, wcs=wcs_g, bunit="Jy/pixel"
    )
    assert _cached_fits_bilerp(wcs_g, 25, 25, 160, 0.02 / 1.51, 0.0, cm60, 150.0, 0.0) == "fallback"
    assert _cached_fits_bilerp(wcs_g, 25, 25, 160, 0.02 / 2.95, 0.0, cm60, 150.0, 0.0) == "fallback"
    assert isinstance(
        _cached_fits_bilerp(wcs_g, 25, 25, 160, 0.02 / 3.10, 0.0, cm60, 150.0, 0.0), tuple
    )
    for factor in (1.51, 2.95, 3.10):
        cs = 0.02 / factor
        for sh in (0.0, 0.25, 0.5):
            plane = model_plane(
                run,
                (m_gauss,),
                np.array([1400.0]),
                np.array([1.0]),
                160,
                cs,
                0.0,
                cm60 + sh * cs,
                pb=False,
            )
            assert float(plane.sum()) == pytest.approx(1.0, rel=1e-3)


# ---------------------------------------------------------------------------------------------
# Follow-up S2: F-02 CAR all-sky wrap seam must not produce a Jacobian spike
# ---------------------------------------------------------------------------------------------


def test_s2_f02_car_allsky_wrap_seam_no_jacobian_spike():
    wcs_car = WCS(naxis=2)
    wcs_car.wcs.crval = [0.0, 0.0]
    wcs_car.wcs.crpix = [180.5, 90.5]
    wcs_car.wcs.cdelt = [-1.0, 1.0]
    wcs_car.wcs.ctype = ["RA---CAR", "DEC--CAR"]
    m_car = SkyModelDescriptor(
        kind="static_stokes_maps",
        name="allsky_car",
        data=np.ones((180, 360), dtype=np.float32),
        wcs=wcs_car,
        bunit="Jy/pixel",
    )
    run_seam = resolve_run(
        {
            "telescope": "SKA-MID-AAstar",
            "center": "180.0d +0.0d",
            "observation": {"frequency_mhz": 1400.0, "bandwidth_mhz": 25.0, "n_channels": 1},
            "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 0.7}],
        }
    )
    for n in (64, 128):
        plane = model_plane(
            run_seam, (m_car,), np.array([1400.0]), np.array([1.0]), n, 0.1, 0.0, 0.0, pb=False
        )
        assert float(plane.max()) < 0.011
        assert float(np.median(plane)) == pytest.approx(0.01, rel=1e-2)


# ---------------------------------------------------------------------------------------------
# Follow-up S3: H5 extreme (> 9:1) fan beam must have no wrap ghost and match 2*pi*a*b sheet
# ---------------------------------------------------------------------------------------------


def test_s3_h5_extreme_fan_beam_no_wrap_or_sheet_clip():
    size, a, b, pa = 256, 300.0, 10.0, math.pi / 2.0
    params = _wide_restoring_params(size, a, b)
    assert params is not None
    s, n_c, n_fft = params

    # 1) Off-centre 1 Jy point source at +492 fine px East of centre: check left edge (k=0)
    #    matches the exact unwrapped Gaussian with no periodic wrap ghost.
    dx_c = round(492.0 / s)
    src_x = n_c // 2 + dx_c
    plane = np.zeros((n_c, n_c), dtype=np.float32)
    plane[n_c // 2, src_x] = 1.0
    conv = _convolve_restored_wide(plane, size, s, n_fft, a, b, pa)
    dx_fine = (n_c // 2 - (size // 2) / s - src_x) * s
    true_left = math.exp(-0.5 * (dx_fine / a) ** 2)
    assert float(conv[size // 2, 0]) == pytest.approx(true_left, rel=0.02, abs=1e-4)

    # 2) Uniform 1 Jy / fine-pixel sheet (s^2 Jy / coarse-pixel) must integrate to 2*pi*a*b.
    sheet = np.full((n_c, n_c), float(s * s), dtype=np.float32)
    conv_sheet = _convolve_restored_wide(sheet, size, s, n_fft, a, b, pa)
    assert float(conv_sheet[size // 2, size // 2]) == pytest.approx(2.0 * math.pi * a * b, rel=1e-3)

    # 3) Razor beam where minor axis prevents coarsening (b = 2 px, a = 120 px) still sizes
    #    n_fft from the unclipped radius so the kernel is unclipped and wrap-free.
    params_r = _wide_restoring_params(size, 120.0, 2.0)
    assert params_r is not None
    s_r, nc_r, nfft_r = params_r
    r_c_r = int(np.ceil(5.5 * 120.0 / s_r)) + 1
    assert nfft_r // 2 - 1 >= r_c_r
    plane_r = np.zeros((nc_r, nc_r), dtype=np.float32)
    src_xr = nc_r - 20
    plane_r[nc_r // 2, src_xr] = 1.0
    conv_r = _convolve_restored_wide(plane_r, size, s_r, nfft_r, 120.0, 2.0, pa)
    dx_r = (nc_r // 2 - (size // 2) / s_r - src_xr) * s_r
    true_r = math.exp(-0.5 * (dx_r / 120.0) ** 2)
    assert float(conv_r[size // 2, 0]) == pytest.approx(true_r, rel=0.02, abs=1e-5)


# ---------------------------------------------------------------------------------------------
# Follow-up N3 & N4: empty FITS STOKES card (Undefined) and unmapped CASA Stokes labels
# ---------------------------------------------------------------------------------------------


def test_n3_n4_empty_fits_stokes_card_and_casa_unmapped_stokes():
    # N3: Empty FITS STOKES card (both astropy.io.fits.card.Undefined and serialized empty card).
    hdr_undef = fits.Header.fromstring(
        "SIMPLE  =                    T /                                                "
        "BITPIX  =                  -32 /                                                "
        "NAXIS   =                    2 /                                                "
        "NAXIS1  =                   16 /                                                "
        "NAXIS2  =                   16 /                                                "
        "CTYPE1  = 'RA---SIN'           /                                                "
        "CTYPE2  = 'DEC--SIN'           /                                                "
        "CRVAL1  =                150.0 /                                                "
        "CRVAL2  =                -30.0 /                                                "
        "CRPIX1  =                  8.0 /                                                "
        "CRPIX2  =                  8.0 /                                                "
        "CDELT1  =               -0.001 /                                                "
        "CDELT2  =                0.001 /                                                "
        "BUNIT   = 'Jy/pixel'           /                                                "
        "STOKES  =                      / empty stokes card                              "
        "END                                                                             "
    )
    h_direct = fits.Header()
    h_direct["STOKES"] = fits.card.Undefined()
    _check_stokes_header_card(h_direct)
    buf = io.BytesIO()
    fits.PrimaryHDU(np.zeros((16, 16), dtype=np.float32), header=hdr_undef).writeto(buf)
    loaded = load_stokes_i_fits(buf.getvalue())
    assert loaded.spatial_shape == (16, 16)

    # N4: CASA image with world-only Stokes coordinate (pixelmap = [-1]) must still reject non-I.
    rad_per_deg = math.pi / 180.0
    step_rad = (1.0 / 3600.0) * rad_per_deg
    base_coords = {
        "direction0": {
            "system": "J2000",
            "projection": "SIN",
            "crval": np.array([150.0 * rad_per_deg, -30.0 * rad_per_deg]),
            "cdelt": np.array([-step_rad, step_rad]),
            "crpix": np.array([7.5, 7.5]),
            "pc": np.eye(2),
            "units": ["rad", "rad"],
        },
        "pixelmap0": np.array([0, 1], dtype=np.int32),
        "pixelmap1": np.array([-1], dtype=np.int32),
    }
    with pytest.raises(ValueError, match="Stokes"):
        _extract_casa_wcs_and_axes({**base_coords, "stokes1": {"stokes": ["Q"]}}, (16, 16))
    # World-only Stokes I with pixelmap = [-1] is accepted.
    wcs_i, _, _, stokes_ax, _, _, _ = _extract_casa_wcs_and_axes(
        {**base_coords, "stokes1": {"stokes": ["I"]}}, (16, 16)
    )
    assert wcs_i is not None
    assert stokes_ax is None


# ---------------------------------------------------------------------------------------------
# Follow-up N5: wsclean_defaults diagnostic lists all SKASim implicit defaults
# ---------------------------------------------------------------------------------------------


def test_n5_wsclean_defaults_diagnostic_lists_all_skasim_defaults():
    checks = extra_checks([{"tag": "cont", "imager": "wsclean"}])
    default_checks = [c for c in checks if c.code == "wsclean_defaults"]
    assert len(default_checks) == 1
    msg = default_checks[0].message
    for token in (
        "-local-rms",
        "-join-channels",
        "-multiscale",
        "-auto-threshold 0.3",
        "-auto-mask 3.0",
    ):
        assert token in msg

    # Cube pass omits -multiscale and -join-channels, keeps -local-rms and auto thresholds.
    run_cube = resolve_run(
        {
            "telescope": "SKA-MID-AAstar",
            "center": "10h -30d",
            "observation": {"frequency_mhz": 1400.0, "bandwidth_mhz": 25.0, "n_channels": 8},
            "imaging": [
                {"tag": "hi", "imager": "wsclean", "spectral_mode": "cube", "fov_deg": 0.1}
            ],
        }
    )
    cube_defaults = [c for c in run_cube.checks if c.code == "wsclean_defaults"]
    assert len(cube_defaults) == 1
    cube_msg = cube_defaults[0].message
    assert "-local-rms" in cube_msg
    assert "-auto-threshold 0.3" in cube_msg
    assert "-auto-mask 3.0" in cube_msg
    assert "-multiscale" not in cube_msg
    assert "-join-channels" not in cube_msg

    # Explicitly disabling/overriding all five suppresses wsclean_defaults.
    suppressed = extra_checks(
        [
            {
                "tag": "clean",
                "imager": "wsclean",
                "local_rms": False,
                "join_channels": False,
                "multiscale": False,
                "auto_threshold": 0.0,
                "auto_mask": 0.0,
            }
        ]
    )
    assert not any(c.code == "wsclean_defaults" for c in suppressed)
