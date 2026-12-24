"""Elevation mask: estimates integrate only the track time above the minimum elevation."""

import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.estimate import estimate_observation
from skasim_planner.estimate.calerrors import _interval_overlaps, _step_overlaps
from skasim_planner.estimate.primary_beam import mean_track_elevation_deg
from skasim_planner.estimate.uv import compute_uv_samples, dump_count
from skasim_planner.skasim_adapter import (
    DEFAULT_MIN_ELEVATION_DEG,
    SIDEREAL_DAY_S,
    max_up_time_s,
    observation_time_for_on_source,
    resolve_run,
    up_hour_angle_segments,
)

MID_LAT = -30.7128  # SKA-MID AA* site latitude used by the registry


def _cfg(dec_deg, duration_s, telescope="SKA-MID-AAstar"):
    low = "LOW" in telescope
    return dict(
        telescope=telescope,
        center=f"10h00m00s {dec_deg:+.4f}d",
        observation=dict(
            frequency_mhz=200.0 if low else 1400.0,
            bandwidth_mhz=50.0 if low else 100.0,
            n_channels=50 if low else 100,
            observation_time_s=int(duration_s),
        ),
        noise_injection=dict(enabled=True, sefd_file="injected.json"),
        imaging=[
            dict(
                tag="cont",
                imager="wsclean",
                robust=0,
                pixels=1024 if low else 2048,
                fov_deg=3.0 if low else 0.5,
            )
        ],
    )


def _elevation_deg(run, ha):
    lat, dec = np.deg2rad([run.array.lat_deg, run.center.dec.deg])
    sin_el = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    return np.rad2deg(np.arcsin(np.clip(sin_el, -1, 1)))


def _up_time_s(lat, dec, lim):
    lat, dec, lim = map(math.radians, (lat, dec, lim))
    x = (math.sin(lim) - math.sin(lat) * math.sin(dec)) / (math.cos(lat) * math.cos(dec))
    return 2 * math.acos(x) / math.tau * SIDEREAL_DAY_S


def test_segments_geometry():
    # Always above the limit: the exact input end points, so sampling stays bit-identical.
    assert up_hour_angle_segments(-0.3, 0.4, MID_LAT, -80, 15) == ((-0.3, 0.4),)
    # Never reaches the limit.
    assert up_hour_angle_segments(-1, 1, MID_LAT, 70, 0) == ()
    assert up_hour_angle_segments(-1, 1, MID_LAT, 50, 15) == ()  # transit 9.3 deg
    # A 24 h centred track at Dec -30 is clipped to |H| <= H0.
    sweep = math.tau * 86400 / SIDEREAL_DAY_S
    (seg,) = up_hour_angle_segments(-sweep / 2, sweep / 2, MID_LAT, -30, 15)
    h0 = seg[1]
    assert seg[0] == pytest.approx(-h0)
    lat, dec = np.deg2rad([MID_LAT, -30])
    sin_el = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(h0)
    el_h0 = np.rad2deg(np.arcsin(sin_el))
    assert el_h0 == pytest.approx(15.0, abs=1e-9)
    # Starting at culmination, a 24 h track sets and rises again: two segments.
    segs = up_hour_angle_segments(0.0, sweep, MID_LAT, -30, 15)
    assert len(segs) == 2
    assert segs[0] == (0.0, pytest.approx(h0))
    assert segs[1] == (pytest.approx(math.tau - h0), sweep)
    assert max_up_time_s(MID_LAT, -30, 15) == pytest.approx(_up_time_s(MID_LAT, -30, 15))
    assert max_up_time_s(MID_LAT, -80, 15) is None
    assert max_up_time_s(MID_LAT, 70, 0) == 0.0


def test_default_limit_and_validation():
    run = resolve_run(_cfg(-30, 600))
    assert run.min_el_deg == DEFAULT_MIN_ELEVATION_DEG == 15.0
    for bad in (-1.0, 90.0):
        with pytest.raises(ValueError, match="min_el_deg"):
            resolve_run(_cfg(-30, 600), min_el_deg=bad)


def test_24h_counts_and_uv_samples_above_limit():
    run = resolve_run(_cfg(-30, 86400))
    up_s = _up_time_s(run.array.lat_deg, -30, 15)
    assert not run.track_fully_up
    assert run.n_timesteps == 10800
    assert run.on_source_time_s == pytest.approx(up_s, rel=1e-9)
    assert abs(run.n_timesteps_up - up_s / 8.0) <= 1
    # The up dumps are exactly the full-track dump centres at or above the limit.
    centres = run.hour_angle_start_rad + (np.arange(run.n_timesteps) + 0.5) * (
        (run.hour_angle_end_rad - run.hour_angle_start_rad) / run.n_timesteps
    )
    expected = np.flatnonzero(_elevation_deg(run, centres) >= 15.0 - 1e-9)
    np.testing.assert_array_equal(run.up_dump_indices, expected)
    assert dump_count(run, True, 0) == run.n_timesteps_up
    # Every displayed/gridded sample lies above the limit (none below the horizon).
    uv = compute_uv_samples(run)
    ha = run.sample_hour_angles(np.arange(uv.n_timesteps), uv.n_timesteps)
    assert _elevation_deg(run, ha).min() >= 15.0 - 1e-6
    # The checks report the excluded time and the SKASim behaviour.
    codes = {c.code: c for c in run.checks}
    assert codes["low_elevation"].severity == "warning"
    assert "on-source time 11.9 h" in codes["low_elevation"].message
    assert codes["skasim_low_elevation_dumps"].source == "SKASim runtime"


def test_24h_equals_up_time_track_and_noise_scales_with_up_time():
    full = estimate_observation(resolve_run(_cfg(-30, 86400)))
    up_s = _up_time_s(MID_LAT, -30, 15)
    clipped = estimate_observation(resolve_run(_cfg(-30, up_s)))
    assert clipped.n_timesteps == clipped.n_timesteps_up  # fully above the limit
    assert full.maj_arcsec == pytest.approx(clipped.maj_arcsec, rel=1e-3)
    assert full.min_arcsec == pytest.approx(clipped.min_arcsec, rel=1e-3)
    assert full.pa_deg == pytest.approx(clipped.pa_deg, abs=0.1)
    assert full.weighting_factor == pytest.approx(clipped.weighting_factor, rel=1e-3)
    assert full.natural_rms_jy == pytest.approx(clipped.natural_rms_jy, rel=1e-4)
    assert full.continuum_rms_jy == pytest.approx(clipped.continuum_rms_jy, rel=1e-3)
    # The measurement set that SKASim writes still holds all 24 h of dumps.
    assert full.ms_size_bytes == pytest.approx(clipped.ms_size_bytes * 86400 / up_s, rel=1e-3)
    # Radiometer scaling uses the on-source time, not the requested duration.
    four = estimate_observation(resolve_run(_cfg(-30, 14400)))
    ratio = full.natural_rms_jy / four.natural_rms_jy
    assert ratio == pytest.approx(math.sqrt(14400 / full.on_source_time_s), rel=1e-9)


def test_northern_source_up_a_few_hours():
    run = resolve_run(_cfg(40, 86400))
    up_s = _up_time_s(run.array.lat_deg, 40, 15)
    assert up_s / 3600 == pytest.approx(3.58, abs=0.01)
    assert run.on_source_time_s == pytest.approx(up_s)
    full = estimate_observation(run)
    short = estimate_observation(resolve_run(_cfg(40, up_s)))
    assert full.maj_arcsec == pytest.approx(short.maj_arcsec, rel=1e-3)
    assert full.natural_rms_jy == pytest.approx(short.natural_rms_jy, rel=1e-4)
    # Lowering the limit to the horizon adds the low-elevation time back.
    horizon = resolve_run(_cfg(40, 86400), min_el_deg=0)
    assert horizon.on_source_time_s > run.on_source_time_s
    assert horizon.on_source_time_s == pytest.approx(_up_time_s(run.array.lat_deg, 40, 0))


def test_circumpolar_and_fully_up_tracks_unchanged():
    run = resolve_run(_cfg(-80, 86400))
    assert run.track_fully_up
    assert run.n_timesteps_up == run.n_timesteps
    assert run.on_source_time_s == 86400
    assert [c.code for c in run.checks if "elevation" in c.code] == []
    # Fully visible tracks keep the unmasked sampling rule bit for bit.
    sweep = run.hour_angle_end_rad - run.hour_angle_start_rad
    t = np.arange(37)[:, None]
    legacy = run.hour_angle_start_rad + (t + 0.5) * sweep / 37
    np.testing.assert_array_equal(run.sample_hour_angles(t, 37), legacy)
    four = resolve_run(_cfg(-30, 14400))
    assert four.track_fully_up and four.up_segments_rad == (
        (four.hour_angle_start_rad, four.hour_angle_end_rad),
    )


@pytest.mark.parametrize(
    ("dec", "min_el", "code", "text"),
    [
        (70, 15, "never_rises", "never rises"),
        (50, 15, "track_below_min_elevation", "lower the minimum elevation below 9.3°"),
    ],
)
def test_track_entirely_below_limit_is_a_clear_error(dec, min_el, code, text):
    run = resolve_run(_cfg(dec, 3600), min_el_deg=min_el)
    check = next(c for c in run.checks if c.code == code)
    assert check.severity == "error"
    assert run.n_timesteps_up == 0 and run.on_source_time_s == 0
    with pytest.raises(ValueError, match=text):
        estimate_observation(run)
    with pytest.raises(ValueError, match=text):
        compute_uv_samples(run)


def test_culmination_start_24h_two_segments():
    run = resolve_run(_cfg(-30, 86400), track_mode="skasim_culmination_start")
    assert len(run.up_segments_rad) == 2
    nt = 200
    ha = run.sample_hour_angles(np.arange(nt), nt)
    assert np.all(np.diff(ha) > 0)
    assert _elevation_deg(run, ha).min() >= 15.0 - 1e-6
    # Same sky positions as the centred track, plus the 0.27% of a turn a solar day overlaps.
    centred = resolve_run(_cfg(-30, 86400))
    extra_s = run.on_source_time_s - centred.on_source_time_s
    assert extra_s == pytest.approx(86400 - SIDEREAL_DAY_S, rel=1e-6)
    a, b = estimate_observation(run), estimate_observation(centred)
    assert a.maj_arcsec == pytest.approx(b.maj_arcsec, rel=5e-3)
    assert a.min_arcsec == pytest.approx(b.min_arcsec, rel=5e-3)


def test_calibration_steps_skip_dumps_below_the_limit():
    up = np.array([0, 1, 2, 3, 10, 11, 12, 13], dtype=np.int64)
    first, fr = _step_overlaps(up, 0, 4, 8.0, 16.0)
    ref_first, ref_fr = _interval_overlaps(up[0], up[3] + 1, 8.0, 16.0)
    assert first == ref_first
    np.testing.assert_array_equal(fr, ref_fr)
    # A step straddling the gap averages the gains of the two runs only.
    first, fr = _step_overlaps(up, 2, 6, 8.0, 16.0)
    assert first == 1 and len(fr) == 5
    np.testing.assert_allclose(fr, [0.5, 0.0, 0.0, 0.0, 0.5])
    assert fr.sum() == pytest.approx(1.0)


def test_aperture_array_beam_uses_elevation_above_limit():
    run = resolve_run(_cfg(20, 43200, telescope="SKA-LOW-AAstar"))
    assert not run.track_fully_up
    assert mean_track_elevation_deg(run) >= run.min_el_deg


def test_solve_time_accounts_for_time_below_limit():
    run = resolve_run(_cfg(-30, 14400))
    # A track that stays up keeps the plain t ∝ rms⁻² answer.
    assert observation_time_for_on_source(run, 20000.0) == 20000.0
    # 11.93 h is all the Dec -30 target gives per day above 15 deg: 13 h on source needs a
    # longer (multi-day) centred track whose up time reaches 13 h.
    t = observation_time_for_on_source(run, 13 * 3600.0)
    assert t > 86400
    longer = resolve_run(_cfg(-30, math.ceil(t)))
    assert longer.on_source_time_s == pytest.approx(13 * 3600.0, abs=2.0)


def test_api_limit_changes_results_and_errors_cleanly():
    with TestClient(create_app(allow_local_paths=False)) as client:
        base = dict(config=_cfg(-30, 86400))
        r15 = client.post("/api/estimate", json={**base, "min_el_deg": 15})
        r0 = client.post("/api/estimate", json={**base, "min_el_deg": 0})
        assert r15.status_code == 200 and r0.status_code == 200, r15.text
        s15, s0 = r15.json()["sampling"], r0.json()["sampling"]
        assert s15["n_timesteps"] == s0["n_timesteps"] == 10800
        assert s15["n_timesteps_up"] < s0["n_timesteps_up"] < 10800
        assert s15["on_source_time_s"] == pytest.approx(_up_time_s(MID_LAT, -30, 15), rel=1e-3)
        track = r15.json()["track"]
        assert track["min_el_deg"] == 15
        assert len(track["up_segments_ha_hours"]) == 1
        # The uv cache key includes the limit.
        uv15 = client.post("/api/uv", json={**base, "min_el_deg": 15}).json()
        uv0 = client.post("/api/uv", json={**base, "min_el_deg": 0}).json()
        assert uv15["u"] != uv0["u"]
        solved = client.post(
            "/api/solve-time", json={**base, "min_el_deg": 15, "target_rms_jy": 1e-6}
        )
        assert solved.status_code == 200, solved.text
        assert solved.json()["on_source_time_s"] > 0
        bad = dict(config=_cfg(70, 3600))
        resolved = client.post("/api/resolve", json=bad)
        assert resolved.status_code == 200
        assert any(c["code"] == "never_rises" for c in resolved.json()["checks"])
        for endpoint in ("estimate", "uv", "psf", "preview"):
            response = client.post(f"/api/{endpoint}", json=bad)
            assert response.status_code == 422, endpoint
            assert "never rises" in response.json()["detail"]


def test_estimate_rejects_conflicting_limit():
    run = resolve_run(_cfg(-30, 600))
    with pytest.raises(ValueError, match="min_el_deg"):
        estimate_observation(run, min_el_deg=5)
    est = estimate_observation(_cfg(-30, 86400), min_el_deg=0)
    assert est.min_el_deg == 0


def test_background_sources_follow_min_elevation():
    """The background field is sized from the same (elevation-limited) beam as the estimate."""
    from fastapi.testclient import TestClient

    from skasim_planner.api.app import create_app

    client = TestClient(create_app())
    cfg = dict(client.get("/api/presets").json()["default_state"]["config"])
    cfg["telescope"] = "SKA1LOW"
    cfg.pop("telescope_version", None)
    cfg["center"] = "10h00m00s +10d00m00s"
    cfg["observation"] = {
        "frequency_mhz": 150.0,
        "bandwidth_mhz": 50.0,
        "n_channels": 64,
        "observation_time_s": 36000,
    }
    pb = {}
    for el in (15.0, 30.0):
        res = client.post(
            "/api/models/background",
            json={
                "session_id": None,
                "seed": 1,
                "density_per_deg2": 10,
                "config": cfg,
                "min_el_deg": el,
            },
        )
        assert res.status_code == 200, res.text
        pb[el] = res.json()["summary"]["pb_fwhm_deg"]
    assert pb[30.0] < pb[15.0] * 0.95


@pytest.mark.parametrize("case", ["VLA-A", "MID, sets", "cube"])
def test_solved_duration_gives_the_target_rms(case):
    """The solved plan has the target rms, although its weighting differs from the first plan's."""
    vla = case == "VLA-A"
    cfg = _cfg(40 if vla else -30, 3600)
    if vla:
        cfg |= {"telescope": "VLA", "telescope_version": "a"}
    cfg["imaging"] = [
        {"tag": "a", "imager": "wsclean", "fov_deg": 0.3, "pixels": 2048, "robust": -0.5}
        | {"spectral_mode": "cube" if case == "cube" else "continuum"}
    ]
    kpi = "channel_rms_jy" if case == "cube" else "continuum_rms_jy"
    with TestClient(create_app()) as client:

        def rms(config):
            response = client.post("/api/estimate", json={"config": config})
            assert response.status_code == 200, response.text
            return response.json()["kpis"][kpi]["value"]

        first = rms(cfg)
        for factor in (0.3, 1.7):
            body = {"config": cfg, "target_rms_jy": first * factor}
            solved = client.post("/api/solve-time", json=body).json()
            again = json.loads(json.dumps(cfg))
            again["observation"]["observation_time_s"] = solved["duration_s"]
            assert solved["reached"]
            assert rms(again) == pytest.approx(solved["reached_rms_jy"], rel=1e-9)
            assert solved["reached_rms_jy"] == pytest.approx(first * factor, rel=0.01)

        # 30 days are not enough: the answer says what they give.
        body["target_rms_jy"] = first / 1000
        solved = client.post("/api/solve-time", json=body).json()
        assert solved["duration_s"] == 30 * 86400 and not solved["reached"]
        assert solved["reached_rms_jy"] > 10 * body["target_rms_jy"]
