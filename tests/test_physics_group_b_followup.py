"""Tests for Group B physics follow-up fixes."""

from __future__ import annotations

import pytest

from skasim_planner.estimate import estimate_observation
from skasim_planner.skasim_adapter import resolve_run


def _mid_config(**overrides):
    cfg = {
        "telescope": "SKA-MID-AAstar",
        "telescope_version": "ska-ost-array-config-2.3.1",
        "center": "10h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 1393.24,
            "bandwidth_mhz": 25.0,
            "n_channels": 8,
            "observation_time_s": 64,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/ska-mid-aastar-band2-sefd.json",
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "cube",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "channels_out": 2,
                "fov_deg": 0.7,
                "pixels": 1024,
                "robust": 5.0,
            }
        ],
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg


def test_h7_followup_warning_post_taper_maxuv_and_5pct_threshold():
    """H7 follow-up: nyquist warning uses post-taper/maxuv drop > 5%; penalty unchanged."""
    import math

    from skasim_planner.api.routes import _default_worked_example
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    # 1. Three default plans (mid_cont 1.24%, mid_hi 1.64% tapered, low_cont 3.08%): none warn
    mid_state = _default_worked_example()
    e_mid_cont = estimate_observation(
        mid_state["config"], tag="cont", extra_flags=mid_state["extra_flags"]
    )
    e_mid_hi = estimate_observation(
        mid_state["config"], tag="hi", extra_flags=mid_state["extra_flags"]
    )
    assert "nyquist_dropped_visibilities" not in [c.code for c in e_mid_cont.checks]
    assert "nyquist_dropped_visibilities" not in [c.code for c in e_mid_hi.checks]

    low_cfg = {
        "telescope": "SKA-LOW-AAstar",
        "telescope_version": "ska-ost-array-config-2.3.1",
        "center": "10h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 200.0,
            "bandwidth_mhz": 300.0,
            "n_channels": 60,
            "observation_time_s": 14400,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json",
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 4.0,
                "pixels": 4096,
                "robust": 0.0,
            }
        ],
    }
    e_low_cont = estimate_observation(low_cfg, tag="cont")
    assert e_low_cont.dropped_fraction > 0.01
    assert "nyquist_dropped_visibilities" not in [c.code for c in e_low_cont.checks]

    # 2. Review's 512 px coarse-pixel case (raw drop 32.4%): still warns and keeps 1/sqrt(1-f_drop)
    cfg_512 = _mid_config(
        observation={"observation_time_s": 48},
        imaging=[
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.7,
                "pixels": 512,
                "robust": 5.0,
            }
        ],
    )
    e_512 = estimate_observation(cfg_512, tag="cont")
    assert e_512.dropped_fraction > 0.30
    assert e_512.weighting_factor == pytest.approx(
        1.0 / math.sqrt(1.0 - e_512.dropped_fraction), rel=1e-4
    )
    assert "nyquist_dropped_visibilities" in [c.code for c in e_512.checks]

    # 3. Same 512 px case with -maxuv-l 5000 (u_nyq=13560 lam > 5000): post-cut drop = 0 -> no warn
    e_512_maxuv = estimate_observation(cfg_512, tag="cont", extra_flags={"cont": "-maxuv-l 5000"})
    assert e_512_maxuv.dropped_fraction > 0.30
    assert "nyquist_dropped_visibilities" not in [c.code for c in e_512_maxuv.checks]

    # 4. Same 512 px case with -taper-gaussian 60asec (u_nyq=13560 lam): taper zeroes outer -> quiet
    e_512_taper = estimate_observation(
        cfg_512, tag="cont", extra_flags={"cont": "-taper-gaussian 60asec"}
    )
    assert e_512_taper.dropped_fraction > 0.30
    assert "nyquist_dropped_visibilities" not in [c.code for c in e_512_taper.checks]
    run_t = resolve_run(cfg_512, extra_flags={"cont": "-taper-gaussian 60asec"})
    wt_t = compute_weights(run_t, compute_uv_samples(run_t), "cont")
    assert wt_t.density.effective_dropped_fraction < 1e-6


def test_m5_followup_later_unsupported_weight_resets_earlier_weight():
    """M5 follow-up: a later unsupported -weight clears an earlier -weight override."""
    from skasim_planner.flags import parse_extra

    parsed = parse_extra("-weight briggs -1 -weight briggsabs -0.5")
    assert parsed.weight_mode is None
    assert parsed.weight_robust is None
    assert "robust" not in parsed.managed_fields
    assert parsed.unsupported_weight == ["-weight briggsabs -0.5"]

    cfg = _mid_config(
        observation={"observation_time_s": 60},
        imaging=[
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.7,
                "pixels": 8192,
                "robust": 0.0,
            }
        ],
    )
    est_r0 = estimate_observation(cfg, tag="cont")
    est_seq = estimate_observation(
        cfg, tag="cont", extra_flags={"cont": "-weight briggs -1 -weight briggsabs -0.5"}
    )
    assert "unsupported_wsclean_weight" in [c.code for c in est_seq.checks]
    assert est_seq.weighting_factor == pytest.approx(est_r0.weighting_factor, rel=1e-9)
