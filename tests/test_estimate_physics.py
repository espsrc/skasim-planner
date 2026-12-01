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
        (False, 0, False, (2.23, 1.99), 1.39, 4.66, 104),
        (False, -1, False, (1.41, 1.31), 2.75, 9.18, 205.3),
        (False, 1, False, (5.69, 5.36), 1.02, 3.42, 76.48),
        (False, 0.5, True, (10.0, 9.42), 1.32, 98.7 / np.sqrt(500), 98.7),
        (True, 0, False, (12.2, 10.8), 1.37, 9.16, 73.28),
    ],
)
def test_reference(low, robust, hi, axes, pen, cont, chan):
    run = reference(
        low, robust, hi, legacy_half_channel_offset=True, low_model="poc_v21", models=[demo_frii()]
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
    assert range_rms_jy(1, 3, 10, 5, 4) == pytest.approx(np.sqrt(13 / 1200))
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
    assert adaptive.psf_timesteps < adaptive.density_timesteps < run.n_timesteps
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
    assert wt.penalty == pytest.approx(1)
    gain = wt.sample_gain(uv.u, uv.v)
    q = np.hypot(uv.u, uv.v)
    assert not gain[(q < 1000) | (q > 9000)].any()
    assert gain[(q > 1001) & (q < 8999)].mean() > 0.99
    assert wt.subband_shares.sum() == pytest.approx(1)


def test_range_noise_in_observation_summary():
    run = reference(duration=40)
    cfg = run.config.model_dump()
    cfg.update(noise_rms_start=1.0, noise_rms_end=3.0, noise_injection={"enabled": False})
    est = estimate_observation(cfg, gridding="nearest")
    nb = run.array.n_stations * (run.array.n_stations - 1) // 2
    expected = np.sqrt((1 + 3 + 9) / 3 / (2 * nb * run.n_timesteps * run.grid.n_channels))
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
    assert psf.cell_arcsec == pytest.approx(ARCSEC / (2.2 * uv.umax * 320 / 200))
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
        det = model_detectability(model, run, "cont", psf, 1, 1, 1)
        assert det.peak_jy_per_beam == pytest.approx(np.max(planes), rel=1e-6)
