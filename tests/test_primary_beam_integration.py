"""Physical-beam integration and byte-level SKASim 0.5 compatibility."""

import hashlib
import json
from dataclasses import asdict
from io import BytesIO
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from fastapi.testclient import TestClient
from test_estimate_physics import reference

from skasim_planner.api import create_app
from skasim_planner.estimate import estimate_observation
from skasim_planner.estimate.calerrors import CalibrationErrors
from skasim_planner.estimate.preview import render_sky_preview, render_sky_preview_fits
from skasim_planner.estimate.primary_beam import resolve_primary_beam
from skasim_planner.estimate.projection import lm_to_radec
from skasim_planner.estimate.psf import compute_psf
from skasim_planner.estimate.smearing import model_offsets
from skasim_planner.estimate.uv import compute_uv_samples
from skasim_planner.estimate.weighting import compute_weights
from skasim_planner.models import demo_frii
from skasim_planner.models.schemas import InlineSourceInput, build_inline_catalogue
from skasim_planner.skasim_adapter import export_skasim_config, resolve_run

# SHA-256 digests from the source archived at b25293a45c9f49210a79acfa737f15ac009b0d4a
# with beam_model="skasim".
HASH_FILE = Path(__file__).parent / "data" / "primary_beam_phase2_parity.json"
LEGACY_ESTIMATE_FIELDS = (
    "tag maj_arcsec min_arcsec pa_deg max_sidelobe weighting_factor natural_rms_jy "
    "continuum_rms_jy channel_rms_jy brightness_temp_k pb_fwhm_deg las_arcsec shadow_fraction "
    "ms_size_bytes n_timesteps density_timesteps psf_timesteps super_weight dropped_fraction "
    "track smearing detectability checks sensitivity_provenance provenance"
).split()


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _estimate_hash(est):
    fields = asdict(est)
    legacy = {key: fields[key] for key in LEGACY_ESTIMATE_FIELDS}
    return _hash(
        json.dumps(
            legacy,
            sort_keys=True,
            default=lambda obj: (
                obj.tolist() if isinstance(obj, (np.ndarray, np.generic)) else obj.model_dump()
            ),
        ).encode()
    )


def _catalogue(f_hz, offsets):
    sources = []
    for east, north, flux in offsets:
        ra, dec = lm_to_radec(east, north, 150.0, -30.0)
        sources.append(
            InlineSourceInput(
                ra_deg=float(ra),
                dec_deg=float(dec),
                flux_jy=flux,
                reference_frequency_hz=f_hz,
                spectral_index=0.0,
            )
        )
    return build_inline_catalogue(sources, 150.0, -30.0, "Off-axis points")


def _parity_run(low, cube=False):
    freq = 200.0 if low else 1393.24
    fov = 2.4 if low else 0.6
    config = dict(
        telescope=f"SKA-{'LOW' if low else 'MID'}-AA0.5",
        center="10h -30d",
        observation=dict(
            frequency_mhz=freq,
            bandwidth_mhz=20,
            n_channels=3,
            observation_time_s=32,
        ),
        noise_injection=dict(enabled=True, eta_c=0.88, sefd_file="injected.json"),
        imaging=[
            dict(
                tag="test",
                imager="wsclean",
                pixels=512,
                fov_deg=fov,
                robust=0,
                clean_iterations=100,
                spectral_mode="cube" if cube else "continuum",
            )
        ],
    )
    sky = _catalogue(freq * 1e6, [(fov * 0.22, fov * 0.08, 0.3), (fov * 0.57, 0, 0.05)])
    run = resolve_run(config, models=[sky, demo_frii()], beam_model="skasim")
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "test")
    psf = compute_psf(run, uv, weights)
    return run, uv, weights, psf


def _parity_hashes(low, cube=False):
    run, uv, weights, psf = _parity_run(low, cube)
    est = estimate_observation(run, precomputed=(uv, weights, psf))
    args = run, "test", psf, weights, est.continuum_rms_jy
    hashes = {"estimate": _estimate_hash(est), "config": _hash(export_skasim_config(run).encode())}
    options = product(
        ("restored", "dirty"), (False, True), (False, True), (1, 4, 16), (False, True)
    )
    for view, residuals, smearing, zoom, cal_on in options:
        kw = dict(size=64, view=view, residuals=residuals, smearing=smearing, zoom=zoom)
        key = f"{view}/{int(residuals)}/{int(smearing)}/{zoom}/{int(cal_on)}"
        preview = render_sky_preview(
            *args,
            **kw,
            channel=1 if cube else None,
            channel_rms_jy=est.channel_rms_jy,
            calibration=CalibrationErrors() if cal_on else None,
        )
        hashes[f"preview/{key}"] = _hash(preview.image.tobytes())
        if not cal_on and zoom in (1, 4):
            fits_bytes, _, _ = render_sky_preview_fits(*args, **kw)
            hashes[f"fits/{key}"] = _hash(fits_bytes)
    return hashes


@pytest.mark.parametrize("low,cube", tuple(product((False, True), repeat=2)))
def test_skasim_phase2_matches_base_bytes(require_parity_env, low, cube):
    name = f"{'low' if low else 'mid'}_{'cube' if cube else 'continuum'}"
    reference = json.loads(HASH_FILE.read_text(encoding="utf-8"))
    require_parity_env(reference.get("environment"))
    assert _parity_hashes(low, cube) == reference["hashes"][name]


def test_parity_env_mismatch_skips_with_regenerate_command(require_parity_env, monkeypatch):
    import conftest

    # Exercise the mismatch message even if numpy happened to be imported before conftest.
    monkeypatch.setattr(conftest, "_NUMPY_IMPORTED_BEFORE_CONFTEST", False)
    with pytest.raises(pytest.skip.Exception, match=r"tests/tools/regenerate_parity\.py"):
        require_parity_env({"numpy_version": "0.0.0", "openblas_configuration": "other"})


@pytest.mark.parametrize(
    "low, expected",
    [
        # Index 4 is headline time_peak (SmearingModel mean; was 0.9514 / 0.9892 under B&S)
        (False, (0.9236, 0.6810, 0.08259, 0.9999, 0.9830, 0.6565)),
        (True, (2.3427, 1.7116, 0.08461, 0.1223, 0.9971, 0.5704)),
    ],
)
def test_physical_matches_phase1_reference(low, expected):
    frii = demo_frii()
    run = reference(low, models=[frii])
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, weights, gridding="nearest")
    est = estimate_observation(run, gridding="nearest", precomputed=(uv, weights, psf))
    beam = resolve_primary_beam(run, weights=weights)
    assert beam is resolve_primary_beam(run, weights=weights, uv=uv)
    f_hz = run.config.observation.frequency_mhz * 1e6
    y, x = np.indices(frii.spatial_shape)
    east, north = model_offsets(frii, run, x, y)
    flux = np.sum(frii.data * beam.power_2d(east, north, f_hz))
    old_hwhm = np.deg2rad(run.beam.power_fwhm_deg(f_hz) / 2)
    got = (
        est.pb_fwhm_deg,
        est.pb_cutoff_radius_deg,
        flux,
        *est.smearing["primary_beam_half_power"],
        beam.power(old_hwhm, f_hz),
    )
    # Phase 1 used natural weights for the FR II flux and unweighted elevation for LOW.
    assert got == pytest.approx(expected, rel=0.001)
    assert est.pb_provenance == "estimate"
    assert sum(est.class_weights.values()) == pytest.approx(1.0)
    if low:
        assert est.pb_axes_deg == pytest.approx((2.307, 2.379), rel=0.002)
    else:
        assert est.pb_axes_deg is None
        assert beam.fwhm_deg(f_hz) < resolve_primary_beam(run).fwhm_deg(f_hz)


@pytest.fixture(scope="module")
def half_power_point():
    legacy, _, _, _ = _parity_run(False)
    cfg = legacy.config.model_copy(deep=True)
    cfg.observation.bandwidth_mhz = 0.001
    cfg.observation.n_channels = 1
    cfg.observation.channel_width_mhz = None
    run = resolve_run(cfg, dump_time_s=0.5)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "test")
    psf = compute_psf(run, uv, weights)
    beam = resolve_primary_beam(run, weights=weights)
    f_hz = run.config.observation.frequency_mhz * 1e6
    radius = np.rad2deg(np.sin(beam.radius_at_power_rad(0.5, f_hz)))
    cutoff_radius = np.rad2deg(np.sin(beam.radius_at_power_rad(0.2, f_hz)))
    assert beam.power_2d(radius, 0.0, f_hz) == pytest.approx(0.5, abs=1e-8)
    models = [_catalogue(f_hz, [(radius, 0.0, 1.0)])]
    return run, weights, psf, models, radius, cutoff_radius


@pytest.mark.parametrize("view", ["restored", "dirty"])
def test_corrected_preview_recovers_half_power_point_and_masks(view, half_power_point):
    run, weights, psf, models, radius, cutoff_radius = half_power_point
    size, sigma0 = 64, 2e-5
    zoom = run.geometries["test"].effective_fov_deg * 8192 / (size * radius)
    common = dict(
        size=size,
        zoom=zoom,
        center_l_deg=radius,
        view=view,
        noise=False,
        models=models,
    )
    args = run, "test", psf, weights, sigma0
    apparent = render_sky_preview(*args, **common)
    corrected = render_sky_preview(*args, pb_corrected=True, **common)
    center = (size // 2, size // 2)
    assert corrected.image[center] == pytest.approx(1.0, rel=0.01)
    assert corrected.image[center] == pytest.approx(2 * apparent.image[center], rel=1e-6)
    assert corrected.pb_noise_jy[center] == pytest.approx(2 * sigma0, rel=1e-6)

    # Put the cutoff through the viewport and check both sides of the mask.
    common["center_l_deg"] = cutoff_radius
    cropped = render_sky_preview(*args, pb_corrected=True, **common)
    assert np.isnan(cropped.image[center[0], 0])
    assert np.isnan(cropped.pb_noise_jy[center[0], 0])
    assert np.isfinite(cropped.image[center[0], -1])
    payload, is_cube, _ = render_sky_preview_fits(*args, pb_corrected=True, **common)
    assert not is_cube
    with fits.open(BytesIO(payload)) as hdul:
        hdu = hdul[0]
        np.testing.assert_array_equal(hdu.data[::-1, :], cropped.image)
        assert hdu.header["PBMODEL"] == "physical"
        assert hdu.header["PBCOR"]
        assert hdu.header["PBCUTOFF"] == 0.2
        assert any("effective primary beam" in h for h in hdu.header["HISTORY"])


def test_primary_beam_api_and_corrected_cube():
    run, _, _, _ = _parity_run(False, cube=True)
    payload = dict(config=run.config.model_dump(mode="json"), size=64, noise=False)
    with TestClient(create_app()) as client:
        physics = client.post("/api/estimate", json=payload).json()
        parity = client.post("/api/estimate", json={**payload, "beam_model": "skasim"}).json()
        assert physics["beam_model"] == "physical"
        assert physics["pb_provenance"] == "estimate"
        assert physics["pb_model_citations"]
        assert parity["pb_provenance"] == "skasim_rule"
        assert parity["primary_beam_curve"]["power"] == parity["primary_beam_curve"]["skasim_power"]
        curve = physics["primary_beam_curve"]
        assert curve["power"] == curve["physical_power"]
        assert curve["power"] != curve["skasim_power"]
        assert physics["pb_cutoff_radius_deg"] > 0
        assert sum(physics["class_weights"].values()) == pytest.approx(1.0)

        request = {**payload, "center_l_deg": physics["pb_cutoff_radius_deg"], "pb_corrected": True}
        response = client.post("/api/preview", json={**request, "channel": 1})
        assert response.status_code == 200
        header = json.loads(response.headers["X-Preview-Meta"])
        assert header["pb_corrected"]
        assert header["pb_profile"]["cutoff"] == 0.2
        plane = np.frombuffer(response.content, dtype="<f4").reshape((64, 64))
        assert np.isfinite(plane).any() and np.isnan(plane).any()
        assert header["vmax"] == float(np.nanmax(plane))
        assert header["vmin"] == float(np.nanmin(plane))
        response = client.post("/api/preview/fits", json=request)
        assert response.status_code == 200
        with fits.open(BytesIO(response.content)) as hdul:
            assert hdul[0].header["PBCOR"]
            masks = np.isnan(hdul[0].data)
            assert masks.shape == (3, 64, 64)
            assert masks[-1].sum() > masks[0].sum()
        assert client.post("/api/preview", json={**request, "pb_cutoff": 1.0}).status_code == 422
        assert client.post("/api/preview", json={**request, "view": "model"}).status_code == 422


def test_continuum_beam_profile_reaches_a_low_cutoff():
    from skasim_planner.estimate.preview import preview_beam_profile

    run, _, weights, _ = _parity_run(False)
    beam = resolve_primary_beam(run, weights=weights)
    freqs, shares, cutoff = (1385.0, 1400.0), (0.25, 0.75), 1e-6
    profile = preview_beam_profile(beam, freqs, shares, cutoff)
    radius = np.deg2rad(profile["cutoff_radius_deg"])
    gain = sum(s * beam.power(radius, f * 1e6) for f, s in zip(freqs, shares, strict=True))
    widest = max(beam.fwhm_deg(f * 1e6) for f in freqs)
    assert gain == pytest.approx(cutoff, rel=1e-7)
    assert profile["cutoff_radius_deg"] > 2 * widest
    assert profile["max_radius_deg"] == pytest.approx(1.05 * profile["cutoff_radius_deg"])


def test_primary_beam_limit_flag_and_zoom_out_preview():
    from skasim_planner.skasim_adapter import export_skasim_config

    run, _, _, _ = _parity_run(False)
    tag = run.config.imaging[0].tag
    extra_flags = {tag: "-primary-beam-limit 0.1"}
    exported = json.loads(export_skasim_config(run, extra_flags=extra_flags))
    assert "-primary-beam-limit 0.1" in exported["imaging"][0]["wsclean_command"]

    payload = dict(
        config=run.config.model_dump(mode="json"),
        extra_flags=extra_flags,
        size=64,
        noise=False,
    )
    with TestClient(create_app()) as client:
        resolved = client.post("/api/resolve", json=payload).json()
        assert resolved["geometries"][tag]["pb_cutoff"] == pytest.approx(0.1)

        est = client.post("/api/estimate", json=payload).json()
        assert est["pb_cutoff"] == pytest.approx(0.1)
        est_default = client.post(
            "/api/estimate", json={**payload, "extra_flags": {tag: ""}}
        ).json()
        assert est_default["pb_cutoff"] == pytest.approx(0.2)
        assert est["pb_cutoff_radius_deg"] > est_default["pb_cutoff_radius_deg"]

        for view, pb_cor in (("model", False), ("restored", True)):
            resp = client.post(
                "/api/preview",
                json={**payload, "view": view, "zoom": 0.25, "pb_corrected": pb_cor},
            )
            assert resp.status_code == 200
            meta = json.loads(resp.headers["X-Preview-Meta"])
            assert meta["pb_cutoff"] == pytest.approx(0.1)
            assert meta["pb_profile"]["cutoff"] == pytest.approx(0.1)
            assert meta["fov_deg"] == pytest.approx(meta["active_fov_deg"] * 4.0, rel=1e-5)
            plane = np.frombuffer(resp.content, dtype="<f4").reshape((64, 64))
            assert np.isfinite(plane).any()
            if pb_cor:
                assert np.isnan(plane).any()


def test_pb_cutoff_zero_unblanked_preview_and_fits():
    run, _, _, _ = _parity_run(False)
    base_payload = dict(
        config=run.config.model_dump(mode="json"),
        size=64,
        zoom=0.25,
        view="restored",
        pb_corrected=True,
        noise=True,
    )
    with TestClient(create_app()) as client:
        assert (
            client.post("/api/preview", json={**base_payload, "pb_cutoff": -0.05}).status_code
            == 422
        )
        assert (
            client.post("/api/preview", json={**base_payload, "pb_cutoff": 1.0}).status_code == 422
        )

        r_cut = client.post("/api/preview", json={**base_payload, "pb_cutoff": 0.2})
        assert r_cut.status_code == 200
        plane_cut = np.frombuffer(r_cut.content, dtype="<f4").reshape((64, 64))

        for beam_model in ("physical", "skasim"):
            for chan in (None, 0):
                resp = client.post(
                    "/api/preview",
                    json={
                        **base_payload,
                        "beam_model": beam_model,
                        "channel": chan,
                        "pb_cutoff": 0.0,
                    },
                )
                assert resp.status_code == 200
                meta = json.loads(resp.headers["X-Preview-Meta"])
                assert meta["pb_cutoff"] == 0.0
                assert meta["pb_profile"]["cutoff"] == 0.0
                assert meta["pb_profile"]["cutoff_radius_deg"] is None
                plane = np.frombuffer(resp.content, dtype="<f4").reshape((64, 64))
                assert not np.isinf(plane).any()
                assert int(np.isfinite(plane).sum()) > int(np.isfinite(plane_cut).sum())
                finite_vals = plane[np.isfinite(plane)]
                assert np.all(np.abs(finite_vals) < 1e30)

        # FITS export with pb_cutoff=0.0 succeeds with PBCUTOFF=0.0 and no +-inf
        r_fits = client.post(
            "/api/preview/fits",
            json={**base_payload, "pb_cutoff": 0.0},
        )
        assert r_fits.status_code == 200
        with fits.open(BytesIO(r_fits.content)) as hdul:
            assert hdul[0].header["PBCOR"]
            assert hdul[0].header["PBCUTOFF"] == 0.0
            assert not np.isinf(hdul[0].data).any()
            assert np.isfinite(hdul[0].data).any()


def test_pb_cutoff_zero_skasim_zoom_out_blanks_tiny_gain():
    """Cutoff 0 ('None') blanks P < 1e-6 in preview and FITS so wide skasim zoom stays bounded."""
    from skasim_planner.estimate.primary_beam import pb_correct

    corr = pb_correct(np.ones(3), np.array([1e-6, 9e-7, 1e-40]), cutoff=0.0)
    assert corr[0] == pytest.approx(1e6)
    assert np.isnan(corr[1]) and np.isnan(corr[2])

    run, _, _, _ = _parity_run(False)
    req = dict(
        config=run.config.model_dump(mode="json"),
        size=64,
        zoom=0.0625,
        view="restored",
        beam_model="skasim",
        pb_corrected=True,
        pb_cutoff=0.0,
        noise=True,
    )
    with TestClient(create_app()) as client:
        r_prev = client.post("/api/preview", json=req)
        assert r_prev.status_code == 200
        plane = np.frombuffer(r_prev.content, dtype="<f4").reshape((64, 64))
        assert not np.isinf(plane).any()
        assert np.isfinite(plane).any() and np.isnan(plane).any()
        assert float(np.nanmax(np.abs(plane))) < 1e30

        r_fits = client.post("/api/preview/fits", json=req)
        assert r_fits.status_code == 200
        with fits.open(BytesIO(r_fits.content)) as hdul:
            data = hdul[0].data
            assert hdul[0].header["PBCOR"]
            assert hdul[0].header["PBCUTOFF"] == 0.0
            assert not np.isinf(data).any()
            assert np.isfinite(data).any() and np.isnan(data).any()
            assert float(np.nanmax(np.abs(data))) < 1e30
