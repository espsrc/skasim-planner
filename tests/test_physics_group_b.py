"""Regression tests for Physics Group B audit fixes (one test group per item)."""

from __future__ import annotations

import math

import pytest

from skasim_planner.estimate import estimate_observation


def _mid_config(**overrides):
    cfg = {
        "telescope": "SKA-MID-AAstar",
        "telescope_version": "ska-ost-array-config-2.3.1",
        "center": "10h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 1393.24,
            "bandwidth_mhz": 25.0,
            "n_channels": 8,
            "observation_time_s": 14400,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/ska-mid-aastar-band2-sefd.json",
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.7,
                "pixels": 8192,
                "robust": 0.0,
                "clean_iterations": 5000,
            }
        ],
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k] = {**cfg[k], **v}
        else:
            cfg[k] = v
    return cfg


def test_h7_nyquist_dropped_visibilities_penalty_and_diagnostic():
    """H7: visibilities beyond pixel Nyquist raise natural RMS by 1/sqrt(1-f_drop) and warn."""
    cfg_coarse = _mid_config(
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
    est = estimate_observation(cfg_coarse, tag="cont")
    assert est.dropped_fraction > 0.2
    expected_penalty = 1.0 / math.sqrt(1.0 - est.dropped_fraction)
    assert est.weighting_factor == pytest.approx(expected_penalty, rel=1e-4)
    assert est.continuum_rms_jy == pytest.approx(est.natural_rms_jy * expected_penalty, rel=1e-4)
    codes = [c.code for c in est.checks]
    assert "nyquist_dropped_visibilities" in codes

    # Fine pixels (no significant drop) should not emit the diagnostic.
    cfg_fine = _mid_config(
        observation={"observation_time_s": 48},
        imaging=[
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.2,
                "pixels": 8192,
                "robust": 5.0,
            }
        ],
    )
    est_fine = estimate_observation(cfg_fine, tag="cont")
    assert est_fine.dropped_fraction <= 0.01
    assert "nyquist_dropped_visibilities" not in [c.code for c in est_fine.checks]


def test_m5_weight_flags_python_api_and_diagnostics():
    """M5: -weight briggs/natural/uniform and |R|>2 apply in Python API; unsupported values warn."""
    cfg = _mid_config(
        observation={"observation_time_s": 600},
        imaging=[
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.7,
                "pixels": 1024,
                "robust": 0.0,
            }
        ],
    )
    est_r0 = estimate_observation(cfg, tag="cont")

    # -weight briggs -1 via Python extra_flags must match robust=-1.0
    cfg_rm1 = _mid_config(
        observation={"observation_time_s": 600}, imaging=[{**cfg["imaging"][0], "robust": -1.0}]
    )
    est_rm1_direct = estimate_observation(cfg_rm1, tag="cont")
    est_rm1_flag = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight briggs -1"})
    assert est_rm1_flag.weighting_factor != pytest.approx(est_r0.weighting_factor, rel=1e-2)
    assert est_rm1_flag.weighting_factor == pytest.approx(est_rm1_direct.weighting_factor, rel=1e-6)
    assert est_rm1_flag.maj_arcsec == pytest.approx(est_rm1_direct.maj_arcsec, rel=1e-6)

    # |R| > 2: -weight briggs -3 and -weight briggs 3 must apply
    est_rm3 = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight briggs -3"})
    est_rp3 = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight briggs 3"})
    assert est_rm3.weighting_factor > est_rm1_direct.weighting_factor
    assert est_rp3.weighting_factor < est_r0.weighting_factor

    # -weight natural matches exact natural weighting
    est_nat = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight natural"})
    expected_nat_pen = 1.0 / math.sqrt(1.0 - est_nat.dropped_fraction)
    assert est_nat.weighting_factor == pytest.approx(expected_nat_pen, rel=1e-6)

    # -weight uniform matches g = 1/W (higher penalty than briggs -1, >= briggs -3)
    est_uni = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight uniform"})
    assert est_uni.weighting_factor > est_rm1_direct.weighting_factor
    assert est_uni.weighting_factor == pytest.approx(est_rm3.weighting_factor, rel=5e-3)

    # Unsupported / malformed -weight values must produce a diagnostic, never silence
    est_unsup = estimate_observation(
        cfg, tag="cont", extra_flags={"cont": "-weight briggsabs -0.5"}
    )
    assert "unsupported_wsclean_weight" in [c.code for c in est_unsup.checks]

    est_bad = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight briggs nope"})
    assert "invalid_wsclean_flag" in [c.code for c in est_bad.checks]
