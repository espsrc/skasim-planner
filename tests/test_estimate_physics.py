"""PoC reference observations and independent physical limits."""

from dataclasses import replace

import numpy as np
import pytest

from skasim_planner.estimate import estimate_observation
from skasim_planner.estimate.sensitivity import (
    brightness_temp_k,
    range_rms_jy,
    sigma_natural_jy,
    solve_time_for_rms,
)
from skasim_planner.estimate.smearing import fidelity_checks, ms_size_bytes, smearing
from skasim_planner.estimate.track import compute_elevation_track
from skasim_planner.estimate.uv import dump_count, uv_subband_freqs
from skasim_planner.models import demo_frii
from skasim_planner.skasim_adapter import resolve_run


def reference(low=False, robust=0, hi=False, duration=14400, **options):
    f, bw, n = (200, 300, 64) if low else (1393.24, 25, 500)
    fov, px = (0.07, 512) if hi else ((3, 4096) if low else (0.7, 8192))
    cfg = dict(
        telescope=f"SKA-{'LOW' if low else 'MID'}-AAstar",
        center="10h -30d",
        observation=dict(
            frequency_mhz=f, bandwidth_mhz=bw, n_channels=n, observation_time_s=duration
        ),
        noise_injection=dict(enabled=True, sefd_file="injected.json"),
        imaging=[
            dict(
                tag="hi" if hi else "cont",
                imager="wsclean",
                robust=robust,
                pixels=px,
                fov_deg=fov,
                wsclean_command="wsclean -taper-gaussian 6asec" if hi else "wsclean",
            )
        ],
    )
    return resolve_run(cfg, **options)


@pytest.mark.parametrize(
    "low,robust,hi,axes,pen,cont,chan",
    [
        # The PoC built the Briggs density from one frequency on a 2,048-cell grid. These axes and
        # penalties come from WSClean's own grid instead (see test_wsclean_weights.py).
        (False, 0, False, (2.24, 1.99), 1.397, 4.67, 104.5),
        (False, -1, False, (1.32, 1.18), 3.11, 10.4, 232.5),
        (False, 1, False, (5.69, 5.36), 1.02, 3.42, 76.48),
        (False, 0.5, True, (10.0, 9.42), 1.32, 98.7 / np.sqrt(500), 98.7),
        (True, 0, False, (13.35, 11.8), 1.358, 9.05, 72.4),
    ],
)
def test_reference(low, robust, hi, axes, pen, cont, chan):
    run = reference(
        low,
        robust,
        hi,
        legacy_half_channel_offset=True,
        low_model="poc_v21",
        models=[demo_frii()],
        beam_model="skasim",
    )
    e = estimate_observation(run, gridding="nearest")
    assert (e.maj_arcsec, e.min_arcsec) == pytest.approx(axes, rel=0.02)
    assert e.weighting_factor == pytest.approx(pen, rel=0.02)
    assert np.array(
        [e.natural_rms_jy, e.continuum_rms_jy, e.channel_rms_jy]
    ) * 1e6 == pytest.approx([6.66 if low else 3.34, cont, chan], rel=0.02)
    assert e.las_arcsec / 60 == pytest.approx(41.1 if low else 3.27, rel=0.05)
    assert e.pb_fwhm_deg == pytest.approx(2.12 if low else 43.6 / 60, rel=0.02)
    assert e.ms_size_bytes / 1e9 == pytest.approx(440 if low else 740, rel=0.02)
    assert e.n_timesteps == 1800
    if not low and robust == 0:
        assert e.pa_deg == pytest.approx(82, rel=0.05)
    assert any(c.code == "large_measurement_set" for c in e.checks)


def test_frequency_and_adaptive_sampling():
    run = reference(True)
    assert uv_subband_freqs(run) == pytest.approx([80, 140, 200, 260, 320])
    assert uv_subband_freqs(run, True) == pytest.approx(uv_subband_freqs(run) - 300 / 128)
    assert "Braun" in run.sefd.source
    assert dump_count(run, False, 3_000_000) < run.n_timesteps
    assert dump_count(run, True, 3_000_000) == run.n_timesteps
    assert dump_count(reference(), False, 3_000_000) == 1800


def test_thermal_noise_limits():
    assert sigma_natural_jy([100, 400], 10, 1000, 1) == pytest.approx(1)
    # OSKAR discrete ramp r[j] = 1 + j*(3-1)/4 = [1.0, 1.5, 2.0, 2.5]; mean(r^2) = 13.5/4.
    assert range_rms_jy(1, 3, 10, 5, 4) == pytest.approx(np.sqrt(13.5 / 1600))
    assert brightness_temp_k(1, 1e9, 1, 1) == pytest.approx(1.222e6, rel=0.001)
    assert solve_time_for_rms(100, 2, 1) == 400
    assert solve_time_for_rms(100, 2, 1e-8) == 30 * 86400
    assert solve_time_for_rms(100, 2, 1e5) == 1
    assert ms_size_bytes(5, 2, 3, True) == 3600


def test_track_smearing_and_fidelity():
    t = compute_elevation_track(-30, -30, 14400)
    assert t.transit_deg == 90
    assert t.elevation_deg == pytest.approx(t.elevation_deg[::-1])
    assert t.fraction_below_limit == 0
    assert compute_elevation_track(-30, 75, 60).checks[0].severity == "error"
    assert compute_elevation_track(-30, 50, 60).checks[0].severity == "warning"
    bw, time = smearing([0, 100, 10000], 2, 10, 1000)
    assert bw[0] == time[0] == 1
    assert bw[1] == pytest.approx(0.945, abs=0.002)
    assert time[-1] == 0
    run = reference(True)
    cfg = run.config.model_copy(deep=True)
    cfg.observation.frequency_mhz = 95
    cfg.observation.bandwidth_mhz = 40
    cfg.observation.channel_width_mhz = None
    run = resolve_run(cfg)
    checks = fidelity_checks(run, "cont")
    assert {c.code for c in checks} == {"low_ionosphere", "wideband_mfs"}
    assert "severely" in checks[0].message
    assert len(fidelity_checks(replace(run, spectral_modes={"cont": "cube"}), "cont")) == 1


def test_exact_and_adaptive_on_same_low_track():
    run = reference(True, duration=872)
    exact = estimate_observation(run, exact=True, gridding="nearest")
    adaptive = estimate_observation(run, gridding="nearest")
    assert adaptive.density_timesteps < run.n_timesteps
    assert exact.psf_timesteps == exact.density_timesteps == run.n_timesteps
    assert adaptive.super_weight > exact.super_weight
    assert adaptive.maj_arcsec == pytest.approx(exact.maj_arcsec, rel=0.02)
    assert adaptive.min_arcsec == pytest.approx(exact.min_arcsec, rel=0.02)
    assert adaptive.weighting_factor == pytest.approx(exact.weighting_factor, rel=0.02)
    assert exact.sensitivity_provenance == "placeholder"


def test_injected_weights_uv_cuts_and_natural_limit():
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights, visibility_natural_weights

    run = reference(duration=40)
    natural = visibility_natural_weights(run.array, run.sefd, "inject")
    assert natural.min() / natural.max() == pytest.approx((303.8493 / 461.2323) ** 2)
    assert np.all(visibility_natural_weights(run.array, run.sefd, "range") == 1)
    cfg = run.config.model_copy(deep=True)
    cfg.imaging[0].robust = 5
    cfg.imaging[0].wsclean_command = "wsclean -minuv-l 1000 -maxuv-l 9000"
    run = resolve_run(cfg)
    uv = compute_uv_samples(run)
    wt = compute_weights(run, uv, "cont")
    uncut = compute_weights(reference(duration=40, robust=5), uv, "cont")
    assert uncut.penalty == pytest.approx(1.0 / np.sqrt(1.0 - uncut.density.dropped_fraction))
    kept_sum = float(np.sum(wt.density.grid * (wt.gain > 0)))
    assert wt.penalty / uncut.penalty == pytest.approx(np.sqrt(uncut.density.grid.sum() / kept_sum))
    gain = wt.sample_gain(uv.u, uv.v)
    q = np.hypot(uv.u, uv.v)
    assert not gain[(q < 1000) | (q > 9000)].any()
    assert gain[(q > 1000 + wt.density.du) & (q < 9000 - wt.density.du)].mean() > 0.999
    assert gain[(q > 1001) & (q < 8999)].mean() > 0.98
    assert wt.subband_shares.sum() == pytest.approx(1)


def test_range_noise_in_observation_summary():
    run = reference(duration=40)
    cfg = run.config.model_dump()
    cfg.update(noise_rms_start=1.0, noise_rms_end=3.0, noise_injection={"enabled": False})
    est = estimate_observation(cfg, gridding="nearest")
    nb = run.array.n_stations * (run.array.n_stations - 1) // 2
    r = 1.0 + np.arange(run.grid.n_channels) * (2.0 / run.grid.n_channels)
    expected = np.sqrt(np.mean(r * r) / (2 * nb * run.n_timesteps * run.grid.n_channels))
    assert est.natural_rms_jy == pytest.approx(expected)
    assert est.channel_rms_jy == pytest.approx(expected * est.weighting_factor * np.sqrt(500))


def test_low_channel_uses_channel_sefd():
    from skasim_planner.registry import station_sefds

    run = reference(low=True, duration=8)
    result = estimate_observation(run, channel=0, gridding="nearest")
    width = run.grid.channel_width_mhz
    sefd = station_sefds(run.array, run.channel_frequencies_mhz[0], width).value[0]
    stations = run.array.n_stations
    expected = sefd / (0.88 * np.sqrt(2 * stations * (stations - 1) * 8 * width * 1e6))
    assert result.channel_rms_jy == pytest.approx(expected * result.weighting_factor)
    assert result.channel_rms_jy > result.continuum_rms_jy * np.sqrt(run.grid.n_channels)


def test_foreshortened_baselines_count_in_first_bin():
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    run = reference(duration=8)
    uv = compute_uv_samples(run)
    uv.u[..., 0] = uv.v[..., 0] = 0
    wt = compute_weights(run, uv, "cont")
    natural = np.broadcast_to(wt.density.natural, uv.u.shape)
    below = np.hypot(uv.u, uv.v) < wt.uv_edges[1]
    assert wt.natural_weight_histogram[0] == pytest.approx(natural[below].sum())
    assert wt.natural_weight_histogram.sum() == pytest.approx(natural.sum())


def test_large_low_nearest_uv_limit():
    from skasim_planner.estimate.psf import compute_psf
    from skasim_planner.estimate.uv import ARCSEC, compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    cfg = reference(low=True, duration=8).config.model_dump(exclude_unset=True)
    cfg["telescope"] = "SKA-LOW-AA4"
    run = resolve_run(cfg)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, weights, gridding="nearest")
    highest = run.channel_frequencies_mhz.max()
    assert psf.cell_arcsec == pytest.approx(
        ARCSEC / (2.2 * uv.umax * highest / uv.frequencies_mhz.max())
    )
    np.testing.assert_array_equal(psf.natural_weight_histogram, weights.natural_weight_histogram)


def test_cube_batch_reductions_match_scalar_planes():
    from types import SimpleNamespace

    from skasim_planner.estimate.smearing import (
        apparent_spectrum,
        model_detectability,
        model_offsets,
        primary_beam,
        spectral_plane,
    )
    from skasim_planner.models import demo_hi

    run = reference(duration=8)
    cube = demo_hi()
    y, x = np.indices(cube.spatial_shape)
    east, north = model_offsets(cube, run, x, y)
    freqs = run.channel_frequencies_mhz * 1e6
    width = run.grid.channel_width_mhz * 1e6
    bounds = cube.frequency_range_hz
    subset = freqs[(freqs + width / 2 > bounds[0]) & (freqs - width / 2 < bounds[1])]
    psf = SimpleNamespace(maj_arcsec=1, min_arcsec=1)
    for model in [
        cube,
        replace(cube, data=cube.data[::-1], frequency_edges_hz=cube.frequency_edges_hz[::-1]),
    ]:
        planes = [
            spectral_plane(model, f, width) * primary_beam(run, east, north, f) for f in subset
        ]
        assert apparent_spectrum(model, run, subset / 1e6) == pytest.approx(
            [plane.sum() for plane in planes], rel=1e-6
        )
        # H4(a)+(c): continuum pass averages cube over n_channels and converts Jy/px -> Jy/beam.
        cell_area = abs(np.linalg.det(model.wcs.pixel_scale_matrix)) * 3600**2
        beam_solid_px = np.pi * psf.maj_arcsec * psf.min_arcsec / (4.0 * np.log(2.0) * cell_area)
        det_cont = model_detectability(model, run, "cont", psf, 1, 1, 1)
        mfs_peak = float(np.max(np.abs(np.sum(planes, axis=0) / run.grid.n_channels)))
        assert det_cont.peak_jy_per_beam == pytest.approx(mfs_peak * beam_solid_px, rel=1e-6)
        run_cube = replace(run, spectral_modes={"cont": "cube"})
        det_cube = model_detectability(model, run_cube, "cont", psf, 1, 1, 1)
        assert det_cube.peak_jy_per_beam == pytest.approx(
            float(np.max(np.abs(planes))) * beam_solid_px, rel=1e-6
        )


@pytest.mark.parametrize(
    "flag,minimum_beam",
    [(v, 90) for v in ("-taper-gaussian 100", "-taper-gaussian 100asec", '-taper-gaussian 100"')]
    + [("-taper-gaussian 5amin", 250), ("-taper-gaussian 5'", 250), ("-maxuv-l 1000", 60)],
)
def test_mid_broad_psf_and_solve_time(flag, minimum_beam):
    from fastapi.testclient import TestClient

    from skasim_planner.api import create_app

    cfg = reference(duration=40).config.model_dump(mode="json")
    payload = dict(config=cfg, extra_flags={"cont": flag}, target_rms_jy=1e-4)
    with TestClient(create_app()) as client:
        response = client.post("/api/psf", json=payload)
        assert response.status_code == 200, response.text
        beam = response.json()
        assert minimum_beam < beam["min_arcsec"] <= beam["maj_arcsec"] < 512 * beam["cell_arcsec"]
        solved = client.post("/api/solve-time", json=payload)
        assert solved.status_code == 200, solved.text
        assert solved.json()["duration_s"] > 0


def test_flagged_station_layout_and_sensitivity():
    run = reference(duration=40)
    flagged = list(range(0, run.array.n_stations, 2))
    active = resolve_run(run.config, flagged_stations=flagged)
    arr = active.array
    assert arr.station_types == run.array.station_types[1::2]
    assert arr.n_stations == run.array.n_stations // 2
    for axis in ("e", "n", "u"):
        np.testing.assert_array_equal(getattr(arr, axis), getattr(run.array, axis)[1::2])
    xyz = np.column_stack((arr.e, arr.n, arr.u))
    distances = np.linalg.norm(xyz[:, None] - xyz, axis=2)
    assert arr.bmin_m == pytest.approx(distances[distances > 0].min())
    assert arr.bmax_m == pytest.approx(distances.max())
    check = next(c for c in active.checks if c.code == "flagged_stations")
    assert check.severity == "info" and str(len(flagged)) in check.message
    full, subset = [estimate_observation(r, gridding="nearest") for r in (run, active)]
    assert subset.continuum_rms_jy > full.continuum_rms_jy
    assert subset.maj_arcsec != pytest.approx(full.maj_arcsec)


def test_psf_regrids_when_one_axis_has_no_crossing(monkeypatch):
    from skasim_planner.estimate import psf
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    run = reference(duration=8)
    uv = compute_uv_samples(run)
    weights = replace(compute_weights(run, uv, "cont"), beam_cells=None)  # use the uv tracks
    calls = 0
    original = psf.grid_visibilities

    def grid(run, weights, n, cell, gridding, exact, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            # A single north-south baseline never reaches half power on the east-west cut.
            g = np.zeros((n, n))
            g[[10, -10], 0] = 1
            return g, 2, None, 0, 1
        return original(run, weights, n, cell, gridding, exact, **kwargs)

    monkeypatch.setattr(psf, "grid_visibilities", grid)
    detail = psf.compute_psf(run, uv, weights, gridding="nearest")
    # Step 0 failed to find an E-W crossing and fell back to the unaliased 1-D projection path.
    assert calls >= 2
    assert detail.maj_arcsec >= detail.min_arcsec > 0
    assert detail.image.shape == (512, 512)


@pytest.mark.parametrize("imager", ["wsclean", "oskar-dirty"])
def test_uv_cuts_change_sensitivity_and_angular_scales(imager):
    cfg = reference(duration=40, robust=5).config
    cfg.imaging[0].imager = imager

    def estimate(extra):
        run = resolve_run(cfg, extra_flags={"cont": extra})
        return estimate_observation(run, gridding="nearest")

    full = estimate("")
    long = estimate("-minuv-l 10000")
    short = estimate("-maxuv-l 5000")
    assert long.las_arcsec < full.las_arcsec
    assert short.maj_arcsec > full.maj_arcsec
    assert short.min_arcsec > full.min_arcsec
    for cut in (long, short):
        assert cut.continuum_rms_jy > full.continuum_rms_jy
        assert cut.channel_rms_jy > full.channel_rms_jy


@pytest.mark.parametrize("frequency", [6550, 11850])
def test_band5_array_and_baselines(frequency):
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.registry import get_array

    cfg = reference(duration=8).config
    cfg.observation.frequency_mhz = frequency
    raw = get_array(cfg.telescope)
    excluded = tuple(i for i, t in enumerate(raw.station_types) if t == "M")
    run = resolve_run(cfg)
    assert run.band_excluded_stations == excluded
    assert len(excluded) == 64
    assert run.array.station_types == "S" * 80
    assert run.array.n_stations == 80
    assert compute_uv_samples(run).u.shape[-1] == 3160
    assert "band_excludes_meerkat" in {check.code for check in run.checks}
    flagged = resolve_run(cfg, flagged_stations=(excluded[0], raw.station_types.index("S")))
    assert flagged.array.n_stations == 79


def test_psf_display_patch_is_exact_fourier_resampling():
    from skasim_planner.estimate.psf import compute_psf, display_psf_patch
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    run = reference(robust=-1)
    uv = compute_uv_samples(run)
    psf = compute_psf(run, uv, compute_weights(run, uv, "cont"))
    crop = 64
    s0 = (psf.image.shape[0] - crop) // 2
    original = psf.image[s0 : s0 + crop, s0 : s0 + crop]
    fine, k = display_psf_patch(
        psf, crop, "kaiser_bessel", target_px=4 * psf.min_arcsec / psf.cell_arcsec
    )
    assert k == 4 and fine.shape == (crop * k, crop * k)
    # Every k-th fine sample is an original measurement sample; the peak stays at the centre.
    np.testing.assert_allclose(fine[::k, ::k], original, atol=1e-5)
    assert np.unravel_index(fine.argmax(), fine.shape) == (crop * k // 2, crop * k // 2)
    assert fine.max() == pytest.approx(1.0, abs=1e-4)
    # Memoised per crop size; a beam already spanning enough pixels is not resampled.
    assert (
        display_psf_patch(psf, crop, "kaiser_bessel")[0]
        is display_psf_patch(psf, crop, "kaiser_bessel")[0]
    )
    assert display_psf_patch(psf, 32, "kaiser_bessel", target_px=1) == (None, 1)


def test_smearing_reports_the_edge_of_the_estimated_pass():
    """Smearing depends on the beam: the edge of another pass needs that pass's own beam."""
    image = dict(imager="wsclean", fov_deg=1.0, pixels=1024)
    taper = dict(image, tag="wide", wsclean_command="wsclean -taper-gaussian 30asec")
    cfg = reference(duration=3600).config.model_dump(exclude_unset=True)
    cfg["imaging"] = [dict(image, tag="cont"), taper]
    cont, wide = (estimate_observation(cfg, tag=t).smearing for t in ("cont", "wide"))
    assert list(cont) == ["primary_beam_half_power", "image_edge_cont"]
    assert list(wide) == ["primary_beam_half_power", "image_edge_wide"]
    assert cont["image_edge_cont"][1] < wide["image_edge_wide"][1]


def test_sampling_check_names_both_beams():
    """SKASim's check uses λ/Bmax; the note adds the fitted beam, which decides the severity."""
    config = {
        "telescope": "SKA-MID-AAstar",
        "telescope_version": "ska-ost-array-config-2.3.1",
        "center": "10h00m00s -30d00m00s",
        "observation": {"frequency_mhz": 1355, "bandwidth_mhz": 810, "n_channels": 8},
        "imaging": [{"tag": "a", "imager": "wsclean", "pixels": 8192, "fov_deg": 0.7}],
    }
    for pixels, severity in ((8192, "info"), (1024, "warning")):
        config["imaging"][0]["pixels"] = pixels
        est = estimate_observation(config)
        (check,) = [c for c in est.checks if c.code == "image_geometry"]
        assert check.severity == severity
        assert "λ/Bmax (0.42" in check.message
        spans = est.min_arcsec / (0.7 * 3600 / pixels)
        assert f"weighting spans {spans:.1f} px" in check.message
