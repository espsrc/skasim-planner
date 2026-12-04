"""Image-domain validation against point sources, direct Fourier sums and sky noise."""

import time
from dataclasses import replace

import numpy as np
import pytest
from test_estimate_physics import reference

from skasim_planner.estimate import estimate_observation, render_preview
from skasim_planner.estimate.preview import model_plane, render_sky_preview, white_noise
from skasim_planner.estimate.projection import off_deg, pix_sky, sky_pix
from skasim_planner.estimate.psf import VisibilityGrid, compute_psf, gridding_response
from skasim_planner.estimate.smearing import apparent_spectrum, spectral_plane
from skasim_planner.estimate.uv import compute_uv_samples, enu_to_xyz, uvw
from skasim_planner.estimate.weighting import compute_weights
from skasim_planner.models import build_inline_catalogue, demo_frii, demo_hi


@pytest.fixture(scope="module")
def field():
    run = reference(duration=600)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, weights)
    return run, "cont", psf, weights, 4.66e-6


def point(east=0):
    return build_inline_catalogue(
        [dict(flux_jy=1, spectral_index=0, east_offset_arcsec=east)], 150, -30, "point"
    )


@pytest.mark.parametrize("view", ["dirty", "restored"])
@pytest.mark.parametrize("gridding", ["nearest", "kaiser_bessel"])
def test_point_response(field, view, gridding):
    peaks = []
    for zoom in (32, 64):
        p = render_sky_preview(
            *field, zoom=zoom, models=[point()], noise=False, gridding=gridding, view=view
        )
        assert np.unravel_index(p.image.argmax(), p.image.shape) == (128, 128)
        peaks.append(p.image.max())
        assert p.image.dtype == np.float32
        assert p.sigma_jy == 0
    assert 0.95 < peaks[0] < peaks[1] <= 1.0001


def test_noise_and_pixel_averaging():
    run = reference()
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")
    field = run, "cont", compute_psf(run, uv, weights), weights, 4.66e-6
    views = [render_sky_preview(*field, zoom=z, models=[], seed=31) for z in (1, 4, 32)]
    for p in views:
        assert p.sigma_jy == pytest.approx(p.image.std(), rel=0.03)
        assert p.expected_sigma_jy == pytest.approx(p.image.std(), rel=0.03)
    assert views[0].pixel_averaged and not views[-1].pixel_averaged
    assert views[-1].sigma_jy == pytest.approx(field[-1], rel=0.08)
    assert views[0].sigma_jy < views[1].sigma_jy < views[-1].sigma_jy
    centre = views[0].image[96:160, 96:160]
    block = views[1].image.reshape(64, 4, 64, 4).mean(axis=(1, 3))
    assert np.corrcoef(centre.ravel(), block.ravel())[0, 1] > 0.7


def test_noise_seed_pan_and_quadtree():
    coarse = white_noise(32, 1 / 32, 1, 0, 0, 7)
    # First four pixels of ui.js whiteNoise, evaluated with the same seed.
    assert coarse[0, :4] == pytest.approx(
        [-9.286276304464934, -10.744255621947314, -4.098769735279964, -3.8695953310834525],
        abs=1e-12,
    )
    fine = white_noise(32, 1 / 64, 1, 0, 0, 7)
    assert fine.reshape(32, 2, 32, 2).sum(axis=(1, 3)) == pytest.approx(coarse[16:48, 16:48])
    pan = white_noise(32, 1 / 32, 1, 5 / 32, 0, 7)
    assert pan[:, 5:] == pytest.approx(coarse[:, :-5])


def test_positions_across_zoom(field):
    for zoom in (1, 4):
        cs = 0.7 * 3600 / 256
        p = render_sky_preview(
            *field, zoom=zoom, models=[point(3 * cs)], view="model", center_l_deg=cs / 3600
        )
        assert np.unravel_index(p.image.argmax(), p.image.shape) == (128, 128 - 2 * zoom)
        assert p.image.sum() == pytest.approx(1)


def test_geometry_and_pa():
    lat = np.deg2rad(-30.0)
    xyz = enu_to_xyz(*np.eye(3), np.rad2deg(lat))
    # At zenith and transit the east, north and up axes map to u, v and w.
    np.testing.assert_allclose(uvw(xyz, 0, lat), np.eye(3), atol=1e-14)
    # A uv ellipse extended along PA 30 degrees gives a beam along PA -60.
    run = reference(duration=8)
    rng = np.random.default_rng(42)
    short, long = rng.normal(size=(2, 100)) * np.array([[200.0], [1000.0]])
    pa = np.deg2rad(30)
    e, n = long * np.sin(pa) + short * np.cos(pa), long * np.cos(pa) - short * np.sin(pa)
    array = replace(run.array, e=e, n=n, u=np.zeros(100), n_stations=100, lat_deg=-30)
    run = replace(run, array=array, sefd=run.sefd.model_copy(update={"value": np.ones(100)}))
    uv = compute_uv_samples(run)
    psf = compute_psf(run, uv, compute_weights(run, uv, "cont"))
    assert psf.pa_deg == pytest.approx(-60, abs=5)
    assert psf.maj_arcsec > 2 * psf.min_arcsec


def test_kaiser_gridding_against_direct_sums():
    rng = np.random.default_rng(18)
    u, v = rng.uniform(-20, 20, (2, 100))
    k = np.arange(25) / 64
    truth = np.cos(2 * np.pi * u[:, None] * k).mean(axis=0)
    errors = []
    for mode in ("nearest", "kaiser_bessel"):
        g = VisibilityGrid(64, mode)
        g.add(u, v, np.ones_like(u))
        psf = np.fft.fft2(g.finish()).real[0, :25] / (2 * len(u)) / gridding_response(k, mode)
        assert psf[0] == pytest.approx(1)
        errors.append(np.linalg.norm(psf - truth))
    assert errors[1] < 0.3 * errors[0]


@pytest.mark.parametrize("proj", ["SIN", "TAN"])
def test_projection(proj):
    w = dict(
        crpix1=3.0, crpix2=7.0, cdelt1=-0.1, cdelt2=0.2, crval1=359.0, crval2=65.0, ctype1=proj
    )
    x, y = np.array([2, 10, -10]), np.array([6, 3, -8])
    ra, dec = pix_sky(w, x, y)
    assert (ra[0], dec[0]) == pytest.approx((359, 65))
    np.testing.assert_allclose(sky_pix(w, ra, dec), [x, y], atol=1e-12)


def test_fits_flux_conservation(field):
    run = field[0]
    m = demo_frii()
    east, north = off_deg(*m.wcs.wcs.crval, 150, -30)
    for cs in (0.25 / 3600, 1 / 3600):
        plane = model_plane(run, [m], [1400], [1], 512, cs, east, north, False)
        assert plane.sum() == pytest.approx(0.085, rel=0.002)
    static = replace(m, kind="static_stokes_maps")
    spec = apparent_spectrum(static, run, [1200, 1500])
    assert 0 < spec[1] < spec[0] < 0.085
    cube = demo_hi()
    k = 20
    f = cube.frequency_edges_hz[k + 1]
    expected = (cube.data[k].astype(float) + cube.data[k + 1]) / 2
    np.testing.assert_allclose(spectral_plane(cube, f, 25000), expected, rtol=1e-6)


def test_default_mid_runtime():
    run = reference()
    start = time.perf_counter()
    e = estimate_observation(run)
    assert time.perf_counter() - start < 3
    assert e.psf_timesteps == e.density_timesteps == e.n_timesteps


def test_public_preview(field):
    p = render_preview(field[0], models=[point()], size=64, view="apparent", channel=0)
    assert p.image.sum() == pytest.approx(1)
    assert len(p.frequencies_mhz) == 1


def test_mfs_shares_and_gaussian_flux(field):
    from skasim_planner.estimate.preview import spec_freqs

    run = reference(low=True, duration=8)
    weights = replace(
        field[3],
        frequencies_mhz=np.linspace(80, 320, 5),
        subband_shares=np.array([0.1, 0.2, 0.3, 0.25, 0.15]),
    )
    frequencies, shares = spec_freqs(run, weights)
    groups = abs(frequencies[:, None] - weights.frequencies_mhz).argmin(axis=1)
    assert np.bincount(groups, shares) == pytest.approx(weights.subband_shares)
    model = build_inline_catalogue(
        [
            dict(
                flux_jy=1,
                spectral_index=-1,
                major_axis_arcsec=8,
                minor_axis_arcsec=3,
                pa_deg=45,
                reference_frequency_hz=200e6,
            )
        ],
        150,
        -30,
        "gaussian",
    )
    plane = model_plane(run, [model], frequencies, shares, 128, 1 / 3600, 0, 0, True)
    assert plane.sum() == pytest.approx(np.sum(shares * 200 / frequencies))
    y, x = np.indices(plane.shape) - 64
    assert np.sum((x + y) ** 2 * plane) / np.sum((x - y) ** 2 * plane) == pytest.approx(
        (8 / 3) ** 2, rel=0.01
    )


@pytest.mark.parametrize("zoom", [1.5, 2.25, 3.38])
def test_fractional_zoom_noise(field, zoom):
    cell = 0.7 / (256 * zoom)
    white = white_noise(256, cell, 0.7, 0, 0, 31) * zoom
    assert white.std() == pytest.approx(1, rel=0.01)
    assert abs(np.corrcoef(white[1:].ravel(), white[:-1].ravel())[0, 1]) < 0.01
    pan = white_noise(256, cell, 0.7, cell, 0, 31) * zoom
    np.testing.assert_allclose(pan[:, 1:], white[:, :-1], atol=1e-8)
    view = render_sky_preview(*field, zoom=zoom, models=[], seed=31)
    assert view.sigma_jy == pytest.approx(view.expected_sigma_jy, rel=0.02)


def test_back_hemisphere(field):
    from astropy.coordinates import SkyCoord

    from skasim_planner.api.routes import _model_footprint
    from skasim_planner.estimate.smearing import model_detectability

    run, tag, psf, _, _ = field
    run = replace(run, center=SkyCoord("22h +30d"))
    assert np.isnan(off_deg(150, -30, 330, 30)).all()
    for model in [point(), demo_frii(), demo_hi()]:
        assert _model_footprint(model, 330, 30) is None
        assert not apparent_spectrum(model, run, [1393.24]).any()
        detection = model_detectability(model, run, tag, psf, 100, 0.01, 0.1)
        assert detection.peak_jy_per_beam == detection.apparent_flux_jy == 0
        assert not model_plane(run, [model], [1393.24], [1], 64, 0.01, 0, 0, False).any()


def test_wide_low_station_beam():
    from skasim_planner.skasim_adapter import GaussianStationBeam, ImgConfig

    beam = GaussianStationBeam(30, 300e6)
    assert beam.sigma_rad(50e6) == pytest.approx(1 / np.sqrt(8 * np.log(2)))
    assert beam.power_fwhm_deg(50e6) > 0
    with pytest.raises(ValueError):
        ImgConfig(fov_deg=181)


def test_rotated_gaussian_cube_pass(field):
    from skasim_planner.estimate.smearing import model_detectability

    run, tag, psf, _, _ = field
    run = replace(run, spectral_modes={tag: "cube"})
    psf = replace(psf, maj_arcsec=8, min_arcsec=2, pa_deg=35)
    for angle, expected in [(35, 0.5), (125, 16 / 68)]:
        model = build_inline_catalogue(
            [
                dict(
                    flux_jy=1,
                    spectral_index=0,
                    major_axis_arcsec=8,
                    minor_axis_arcsec=2,
                    pa_deg=angle,
                )
            ],
            150,
            -30,
            "ellipse",
        )
        det = model_detectability(model, run, tag, psf, 100, 0.01, 0.1)
        assert det.peak_jy_per_beam == pytest.approx(expected)
        assert det.peak_snr == pytest.approx(expected / 0.1)


def test_channel_preview_uv_and_beam(monkeypatch):
    from skasim_planner.estimate import preview, residuals

    run = reference(low=True, duration=8)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, weights, gridding="nearest")
    sampled = []
    original = preview.grid_visibilities

    def grid(*args, **kwargs):
        sampled.append(kwargs["frequencies_mhz"])
        return original(*args, **kwargs)

    monkeypatch.setattr(preview, "grid_visibilities", grid)
    monkeypatch.setattr(residuals, "grid_visibilities", grid)
    widths = []
    for ch in [0, -1 + run.grid.n_channels]:
        opts = dict(
            channel=ch, size=128, zoom=32, models=[point()], noise=False, gridding="nearest"
        )
        preview.render_sky_preview(run, "cont", psf, weights, 1, view="dirty", **opts)
        p = preview.render_sky_preview(run, "cont", psf, weights, 1, view="restored", **opts)
        # Compare beam solid angles measured from the restored unit point.
        widths.append(np.sqrt(p.image.sum()) * p.cell_arcsec)
    # The dirty view's sidelobe grids sample the shown channel (to 0.1% slabs), not the band.
    assert {len(f) for f in sampled} == {1}
    got = sorted({round(float(f[0]), 3) for f in sampled})
    want = [run.channel_frequencies_mhz[0], run.channel_frequencies_mhz[-1]]
    np.testing.assert_allclose(got, want, rtol=1e-3)
    assert widths[0] / widths[1] == pytest.approx(
        run.channel_frequencies_mhz[-1] / run.channel_frequencies_mhz[0], rel=0.02
    )


@pytest.mark.parametrize("zoom", [1, 4, 32, 64])
def test_restored_point_flux_and_axis_ringing(field, zoom):
    model = build_inline_catalogue([dict(flux_jy=0.040, spectral_index=0)], 150, -30, "point")
    p = render_sky_preview(*field, zoom=zoom, models=[model], noise=False)
    psf = field[2]
    beam_area = np.pi * psf.maj_arcsec * psf.min_arcsec / (4 * np.log(2) * p.cell_arcsec**2)
    assert p.image.sum() == pytest.approx(0.040 * beam_area)
    if zoom == 1:
        assert p.pixel_averaged
        c = len(p.image) // 2
        far = abs(np.arange(len(p.image)) - c) >= 4
        axes = np.r_[p.image[c, far], p.image[far, c]]
        assert np.max(abs(axes)) < 1e-6 * p.image.max()


@pytest.mark.parametrize("a,b", [(0.095, 0.075), (0.65, 0.3), (3.0, 1.2)])
def test_pixel_integrated_beam(a, b):
    from math import erf

    from skasim_planner.estimate.preview import _restoring_kernel

    kernel = _restoring_kernel(128, a, b, 0)
    area = 2 * np.pi * a * b
    assert np.min(kernel) >= 0
    assert kernel.sum() == pytest.approx(area)
    expected_peak = area * erf(0.5 / (np.sqrt(2) * a)) * erf(0.5 / (np.sqrt(2) * b))
    assert kernel[0, 0] == pytest.approx(expected_peak, rel=1e-6)


def test_large_catalogue_and_fits_preview_throughput(field):
    import time

    from astropy.wcs import WCS

    from skasim_planner.estimate.smearing import apparent_spectrum, model_detectability
    from skasim_planner.models.schemas import CatalogSource, SkyModelDescriptor

    run, tag, psf, weights, rms = field
    rng = np.random.default_rng(7)
    sources = tuple(
        CatalogSource(
            ra=float(r),
            dec=float(d),
            I=float(fl),
            Q=0,
            U=0,
            V=0,
            ref_freq=1.4e9,
            spec_index=float(al),
            rot_meas=0,
            major_axis=0.0,
            minor_axis=0.0,
            pa=0.0,
            true_redshift=0,
            obs_redshift=0,
        )
        for r, d, fl, al in zip(
            150.0 + rng.uniform(-0.4, 0.4, 20_000),
            -30.0 + rng.uniform(-0.4, 0.4, 20_000),
            10 ** rng.uniform(-5, -2, 20_000),
            rng.normal(-0.7, 0.2, 20_000),
            strict=True,
        )
    )
    cat = SkyModelDescriptor(kind="component_sky_model", name="cat20k", sources=sources)

    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    wcs.wcs.crval = [150.0, -30.0]
    wcs.wcs.crpix = [1024.5, 1024.5]
    wcs.wcs.cdelt = [-0.6 / 2048, 0.6 / 2048]
    img = np.zeros((2048, 2048), dtype=np.float32)
    img[1024, 1024] = 0.05
    fits_model = SkyModelDescriptor(
        kind="static_stokes_maps", name="img2k", data=img, wcs=wcs, bunit="Jy/pixel"
    )

    t0 = time.perf_counter()
    spec_cat = apparent_spectrum(cat, run, np.geomspace(400, 2000, 64))
    spec_img = apparent_spectrum(fits_model, run, np.geomspace(400, 2000, 64))
    det_cat = model_detectability(cat, run, tag, psf, 60.0, rms, rms)
    det_img = model_detectability(fits_model, run, tag, psf, 60.0, rms, rms)
    prev = render_sky_preview(
        run, tag, psf, weights, rms, size=256, zoom=1.0, models=[cat, fits_model], noise=False
    )
    elapsed = time.perf_counter() - t0
    assert spec_cat.shape == (64,) and np.all(spec_cat > 0)
    assert spec_img.shape == (64,) and np.all(spec_img == pytest.approx(0.05, rel=1e-3))
    assert det_cat.peak_jy_per_beam > 0 and det_img.peak_jy_per_beam > 0
    assert np.isfinite(prev.image).all() and prev.image.max() > 0
    assert elapsed < 3.0


def test_empty_session_models_has_no_phantom_center_source():
    from fastapi.testclient import TestClient

    from skasim_planner.api import create_app

    cfg = {
        "telescope": "SKA-MID-AAstar",
        "center": "10h00m00s -30d00m00s",
        "observation": {
            "frequency_mhz": 1393.24,
            "bandwidth_mhz": 25.0,
            "channel_width_mhz": 0.05,
            "observation_time_s": 3600,
        },
        "noise_injection": {"enabled": False},
        "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 0.7, "pixels": 512}],
    }
    with TestClient(create_app()) as client:
        session_id = client.post("/api/models/demos", json={}).json()["session_id"]
        resp = client.post(
            "/api/preview",
            json={"config": cfg, "session_id": session_id, "model_ids": [], "size": 64},
        )
        assert resp.status_code == 200
        img = np.frombuffer(resp.content, dtype=np.float32)
        assert float(np.max(np.abs(img))) == 0.0


def test_restored_point_peak_at_extreme_zoom():
    from skasim_planner.estimate import _details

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
    run, _, weights, psf = _details(cfg, "hi", "kaiser_bessel", False, {})
    src = point()
    for zoom in (16.0, 64.0, 256.0):
        prev = render_sky_preview(
            run,
            "hi",
            psf,
            weights,
            0.0,
            size=128,
            zoom=zoom,
            view="restored",
            noise=False,
            models=[src],
        )
        assert float(prev.image.max()) == pytest.approx(1.0, rel=1e-2)


def test_mfs_spectral_cube_slab_integration(field):
    from astropy.wcs import WCS

    from skasim_planner.estimate.preview import spec_freqs
    from skasim_planner.models.schemas import SkyModelDescriptor

    run, _, _, weights, _ = field
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    wcs.wcs.crval = [150.0, -30.0]
    wcs.wcs.crpix = [32.5, 32.5]
    wcs.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]

    n_ch = 500
    edges = np.linspace(run.band_edges_mhz[0] * 1e6, run.band_edges_mhz[1] * 1e6, n_ch + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    freqs, shares = spec_freqs(run, weights)

    # Test both a narrow line between MFS comb samples (ch 210) and right on a sample (ch 250).
    for ch_line in (210, 250):
        cube_data = np.zeros((n_ch, 64, 64), dtype=np.float32)
        cube_data[ch_line, 32, 32] = 50.0  # 50 Jy in 1 channel -> 50 / 500 = 0.1 Jy band average
        cube = SkyModelDescriptor(
            kind="spectral_cube",
            name=f"line_{ch_line}",
            data=cube_data,
            wcs=wcs,
            bunit="Jy/pixel",
            frequencies_hz=centers,
            frequency_edges_hz=edges,
        )
        plane = model_plane(run, [cube], freqs, shares, 64, 1.0 / 3600.0, 0.0, 0.0, False)
        assert float(plane.sum()) == pytest.approx(50.0 / n_ch, rel=1e-3)


def test_galactic_fits_and_casa_wcs_rendering(tmp_path):
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    from test_casa_image import write_synthetic_casa_image

    from skasim_planner.models import load_casa_image, load_stokes_i_fits

    target_icrs = SkyCoord(150.0, -30.0, unit="deg", frame="icrs")
    gal = target_icrs.galactic

    wcs_gal = WCS(naxis=2)
    wcs_gal.wcs.ctype = ["GLON-SIN", "GLAT-SIN"]
    wcs_gal.wcs.crval = [float(gal.l.deg), float(gal.b.deg)]
    wcs_gal.wcs.crpix = [17.0, 17.0]
    wcs_gal.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
    arr = np.zeros((33, 33), dtype=np.float32)
    arr[16, 16] = 2.5
    buf = __import__("io").BytesIO()
    hdr = wcs_gal.to_header()
    hdr["BUNIT"] = "Jy/pixel"
    __import__("astropy.io.fits", fromlist=["PrimaryHDU"]).PrimaryHDU(arr, hdr).writeto(buf)
    fits_gal = load_stokes_i_fits(buf.getvalue(), name="gal_fits")

    run = reference(duration=8)
    prev_fits = render_preview(
        run, models=[fits_gal], view="model", size=64, zoom=16.0, noise=False
    )
    assert float(prev_fits.image.sum()) == pytest.approx(2.5, rel=2e-2)

    casa_gal_dir = write_synthetic_casa_image(
        tmp_path / "gal.model",
        arr,
        crval_deg=(float(gal.l.deg), float(gal.b.deg)),
        cdelt_arcsec=1.0,
    )
    # Patch system string in table.dat from J2000 to GALACTIC
    tdat = (casa_gal_dir / "table.dat").read_bytes()
    assert b"\x00\x00\x00\x05J2000" in tdat
    # Verify B1950 (5-byte string replacement) loads cleanly as FK4 without crashing
    b1950_coords = target_icrs.transform_to("fk4")
    casa_b1950_dir = write_synthetic_casa_image(
        tmp_path / "b1950.model",
        arr,
        crval_deg=(float(b1950_coords.ra.deg), float(b1950_coords.dec.deg)),
        cdelt_arcsec=1.0,
    )
    (casa_b1950_dir / "table.dat").write_bytes(
        (casa_b1950_dir / "table.dat").read_bytes().replace(b"J2000", b"B1950")
    )
    casa_b1950 = load_casa_image(casa_b1950_dir)
    assert casa_b1950.wcs.wcs.radesys == "FK4"
    prev_b1950 = render_preview(
        run, models=[casa_b1950], view="model", size=64, zoom=16.0, noise=False
    )
    assert float(prev_b1950.image.sum()) == pytest.approx(2.5, rel=2e-2)


def test_cube_fits_export_low_per_channel_rms_and_beams_table():
    import io

    from astropy.io import fits

    from skasim_planner.estimate import _details, _sensitivity
    from skasim_planner.estimate.preview import render_sky_preview_fits

    cfg = {
        "telescope": "SKA-LOW-AAstar",
        "center": "10h00m00s -30d00m00s",
        "observation": {
            "frequency_mhz": 200.0,
            "bandwidth_mhz": 288.0,
            "n_channels": 12,
            "observation_time_s": 60.0,
        },
        "noise_injection": {"enabled": True, "sefd_file": "ska1_low_sefd.json"},
        "imaging": [{"tag": "cube", "imager": "wsclean", "spectral_mode": "cube", "fov_deg": 2.0}],
    }
    run, tag, weights, psf = _details(cfg, "cube", "nearest", False, {})
    _, cont_rms, chan_rms = _sensitivity(run, weights)
    fits_bytes, is_cube, n_chan = render_sky_preview_fits(
        run,
        tag,
        psf,
        weights,
        cont_rms,
        channel_rms_jy=chan_rms,
        size=64,
        zoom=32.0,
        view="restored",
        noise=True,
        seed=9,
        models=[],
        gridding="nearest",
    )
    assert is_cube and n_chan == 12
    with fits.open(io.BytesIO(fits_bytes)) as hdul:
        cube = hdul[0].data
        assert cube.shape == (12, 64, 64)
        assert hdul[0].header["CASAMBM"] is True
        assert "BEAMS" in hdul
        beams = hdul["BEAMS"].data
        assert len(beams) == 12
        assert float(beams["BMAJ"][0]) > float(beams["BMAJ"][-1]) * 3.0
        # 68 MHz channel has >3x higher sky-noise SEFD than 332 MHz channel on SKA-LOW
        std_low_freq = float(np.std(cube[0]))
        std_high_freq = float(np.std(cube[-1]))
        assert std_low_freq > 2.5 * std_high_freq


def test_dirty_channel_scrub_reuses_narrowband_grid(monkeypatch):
    from unittest.mock import Mock

    from fastapi.testclient import TestClient

    from skasim_planner.api import create_app
    from skasim_planner.estimate import preview as preview_mod
    from skasim_planner.estimate import residuals as residuals_mod

    spy = Mock(wraps=preview_mod.grid_visibilities)
    monkeypatch.setattr(preview_mod, "grid_visibilities", spy)
    sidelobes = Mock(wraps=residuals_mod.grid_visibilities)
    monkeypatch.setattr(residuals_mod, "grid_visibilities", sidelobes)

    with TestClient(create_app()) as client:
        default = client.get("/api/presets").json()["default_state"]
        cfg = default["config"]
        cfg["observation"]["observation_time_s"] = 64
        base = {
            "config": cfg,
            "active_tag": "hi",
            "extra_flags": default["extra_flags"],
            "view": "dirty",
            "size": 128,
            "zoom": 1.0,
        }
        r1 = client.post("/api/preview", json={**base, "channel": 249})
        assert r1.status_code == 200
        assert spy.call_count == 1  # the noise grid; the dirty image uses sidelobe grids
        n_sidelobe = sidelobes.call_count
        assert n_sidelobe >= 1
        t0 = time.perf_counter()
        r2 = client.post("/api/preview", json={**base, "channel": 250})
        elapsed = time.perf_counter() - t0
        assert r2.status_code == 200
        # Narrowband (25 MHz / 1393 MHz < 5%) dirty channel scrub reuses the cached UV grids!
        assert spy.call_count == 1 and sidelobes.call_count == n_sidelobe
        assert elapsed < 0.25


def test_pol_and_beam_size_flags_reuse_psf_and_uv_caches(monkeypatch):
    from unittest.mock import Mock

    from fastapi.testclient import TestClient

    from skasim_planner.api import create_app, routes
    from skasim_planner.estimate import preview as preview_mod

    routes._PSF_CACHE.clear()
    routes._PREVIEW_GRIDS.clear()
    psf_spy = Mock(wraps=routes.compute_psf)
    grid_spy = Mock(wraps=preview_mod.grid_visibilities)
    monkeypatch.setattr(routes, "compute_psf", psf_spy)
    monkeypatch.setattr(preview_mod, "grid_visibilities", grid_spy)

    with TestClient(create_app()) as client:
        cfg = reference(duration=64).config.model_dump(mode="json")
        r_i = client.post(
            "/api/preview",
            json={
                "config": cfg,
                "extra_flags": {"cont": "-pol I -beam-size 8 -niter 5000"},
                "view": "restored",
                "size": 128,
            },
        )
        assert r_i.status_code == 200
        assert psf_spy.call_count == 1
        assert grid_spy.call_count == 1

        # Changing -pol, -beam-size, -niter, or -mgain must NOT recompute PSF or UV noise grid
        r_v = client.post(
            "/api/preview",
            json={
                "config": cfg,
                "extra_flags": {"cont": "-pol V -beam-size 15 -niter 20000 -mgain 0.7"},
                "view": "restored",
                "size": 128,
            },
        )
        assert r_v.status_code == 200
        assert psf_spy.call_count == 1
        assert grid_spy.call_count == 1


def test_dirty_transfer_no_gc_id_collision_and_oskar_dirty_flags():
    import gc

    from skasim_planner.api import routes
    from skasim_planner.estimate import preview as preview_mod
    from skasim_planner.estimate.uv import baseline_vectors, compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights
    from skasim_planner.skasim_adapter import resolve_run

    # 1. Dirty transfer cache must never collide across evicted/freed UV grids sharing sw
    routes._PREVIEW_GRIDS.clear()
    routes._PREVIEW_GRIDS_BYTES = 0
    preview_mod._DIRTY_TRANSFER_CACHE.clear()
    run = reference(duration=64)
    uv = compute_uv_samples(run)
    w = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, w)
    src = point()

    gkey = routes._geometry_key(run, "cont", "kaiser_bessel", False)
    render_sky_preview(
        run,
        "cont",
        psf,
        w,
        1e-4,
        size=128,
        zoom=1.0,
        view="dirty",
        noise=False,
        models=[src],
        uv_grid_cache=lambda sk, fn: routes._cached_preview_grid(gkey, sk, fn),
    )
    # Evict zoom=1.0 dirty grid from _PREVIEW_GRIDS and force GC
    routes._PREVIEW_GRIDS.clear()
    routes._PREVIEW_GRIDS_BYTES = 0
    gc.collect()

    got_z4 = render_sky_preview(
        run,
        "cont",
        psf,
        w,
        1e-4,
        size=128,
        zoom=4.0,
        view="dirty",
        noise=False,
        models=[src],
        uv_grid_cache=lambda sk, fn: routes._cached_preview_grid(gkey, sk, fn),
    )
    preview_mod._DIRTY_TRANSFER_CACHE.clear()
    ref_z4 = render_sky_preview(
        run, "cont", psf, w, 1e-4, size=128, zoom=4.0, view="dirty", noise=False, models=[src]
    )
    np.testing.assert_allclose(got_z4.image, ref_z4.image, rtol=1e-6, atol=1e-7)

    # 2. oskar-dirty passes must include -minuv-l / -maxuv-l in _geometry_key (no cache collision),
    # while ignoring WSClean-only -taper-gaussian
    cfg_oskar = reference(duration=64).config.model_dump(mode="json")
    cfg_oskar["imaging"] = [
        {"tag": "dirty0", "imager": "oskar-dirty", "spectral_mode": "continuum", "fov_deg": 0.7}
    ]
    run_clean = resolve_run(cfg_oskar, extra_flags={})
    run_taper = resolve_run(cfg_oskar, extra_flags={"dirty0": "-taper-gaussian 15asec"})
    run_uvcut = resolve_run(cfg_oskar, extra_flags={"dirty0": "-minuv-l 3000 -maxuv-l 8000"})
    assert routes._geometry_key(run_clean, "dirty0", "nearest", False) == routes._geometry_key(
        run_taper, "dirty0", "nearest", False
    )
    assert routes._geometry_key(run_clean, "dirty0", "nearest", False) != routes._geometry_key(
        run_uvcut, "dirty0", "nearest", False
    )

    # 3. baseline_vectors cache hits on band-excluded / flagged arrays
    baseline_vectors.cache_clear()
    cfg_b5 = reference(duration=64).config.model_dump(mode="json")
    cfg_b5["observation"]["frequency_mhz"] = 6500.0
    for _ in range(3):
        r_b5 = resolve_run(cfg_b5, flagged_stations=[0, 1])
        baseline_vectors(r_b5.array)
    info = baseline_vectors.cache_info()
    assert info.hits >= 2 and info.misses == 1
