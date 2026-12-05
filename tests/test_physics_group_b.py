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
