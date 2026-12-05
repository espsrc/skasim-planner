"""Tests for Group B physics follow-up fixes."""

from __future__ import annotations

import numpy as np
import pytest

from skasim_planner.estimate import _details, _sensitivity, estimate_observation
from skasim_planner.estimate.preview import render_sky_preview
from skasim_planner.models.schemas import SkyModelDescriptor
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


def test_m2_followup_out_of_ref_fallback_all_weight_modes():
    """M2 follow-up: ~in_ref fallback uses mode-consistent gain (uniform, briggs -2, natural)."""
    from skasim_planner.estimate.uv import ARCSEC, compute_uv_samples, uv_chunks
    from skasim_planner.estimate.weighting import compute_weights
    from skasim_planner.models.schemas import CatalogSource
    from skasim_planner.registry import C_M_S

    c_low = {
        "telescope": "SKA-LOW-AAstar",
        "center": "10h00m00s -30d00m00s",
        "observation": {
            "frequency_mhz": 200.0,
            "bandwidth_mhz": 300.0,
            "n_channels": 30,
            "observation_time_s": 600,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json",
        },
        "imaging": [
            {
                "tag": "cube",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "fov_deg": 4.0,
                "pixels": 512,
                "robust": 0.0,
            }
        ],
    }
    c_1ch = {
        **c_low,
        "observation": {
            "frequency_mhz": 55.0,
            "bandwidth_mhz": 10.0,
            "n_channels": 1,
            "observation_time_s": 600,
        },
    }
    src0 = CatalogSource(
        ra=150.0,
        dec=-30.0,
        I=1.0,
        Q=0.0,
        U=0.0,
        V=0.0,
        ref_freq=55e6,
        spec_index=0.0,
        rot_meas=0.0,
        major_axis=0.0,
        minor_axis=0.0,
        pa=0.0,
        true_redshift=0.0,
        obs_redshift=0.0,
    )
    mod0 = SkyModelDescriptor("component_sky_model", "pt1jy", sources=(src0,))

    # Natural weighting keeps exact fallback_gain = 1.0
    r_nat = resolve_run(c_low, extra_flags={"cube": "-weight natural"})
    wt_nat = compute_weights(r_nat, compute_uv_samples(r_nat), "cube")
    f_ch0 = float(r_nat.channel_frequencies_mhz[0])
    f_sub0 = float(wt_nat.frequencies_mhz[0])
    ratio0 = f_sub0 / f_ch0
    _, u0, v0 = next(uv_chunks(r_nat, r_nat.n_timesteps, [f_ch0]))
    lim_u = ARCSEC / (2.0 * r_nat.geometries["cube"].effective_cell_size_arcsec)
    keep_true = (np.abs(u0) < lim_u) & (np.abs(v0) < lim_u)
    in_ref = (np.abs(u0 * ratio0) < lim_u) & (np.abs(v0 * ratio0) < lim_u)
    out_ring = keep_true & ~in_ref
    assert np.any(out_ring)
    assert np.allclose(wt_nat.sample_gain(u0, v0, density_scale=ratio0)[out_ring], 1.0)

    # Uniform and Briggs -2 must not hardcode 1.0 on ~in_ref, and dirty preview avoids Bessel bowl
    uv_scale = f_ch0 * 1e6 / C_M_S
    ref_scale = f_sub0 * 1e6 / C_M_S
    um0, vm0 = u0 / uv_scale, v0 / uv_scale
    for extra, max_fb in [("-weight uniform", 0.05), ("-weight briggs -2", 1e-3)]:
        r, _, wt, psf = _details(
            c_low, "cube", "kaiser_bessel", False, {"extra_flags": {"cube": extra}}
        )
        g_sg = wt.sample_gain(u0, v0, density_scale=ratio0)
        g_sgs = wt._sample_gain_scaled(um0, vm0, uv_scale, density_scale=ref_scale)
        np.testing.assert_allclose(g_sg, g_sgs, rtol=1e-6, atol=1e-12)
        out_med = float(np.median(g_sg[out_ring]))
        assert 0.0 < out_med < max_fb

        r1, _, wt1, psf1 = _details(
            c_1ch, "cube", "kaiser_bessel", False, {"extra_flags": {"cube": extra}}
        )
        _, cont, ch0 = _sensitivity(r, wt, channel=0)
        _, cont1, ch1 = _sensitivity(r1, wt1)
        p_cube = render_sky_preview(
            r,
            "cube",
            psf,
            wt,
            cont,
            channel_rms_jy=ch0,
            size=128,
            zoom=8.0,
            view="dirty",
            channel=0,
            noise=False,
            models=(mod0,),
        )
        p_true = render_sky_preview(
            r1,
            "cube",
            psf1,
            wt1,
            cont1,
            channel_rms_jy=ch1,
            size=128,
            zoom=8.0,
            view="dirty",
            noise=False,
            models=(mod0,),
        )
        l2_err = float(np.linalg.norm(p_cube.image - p_true.image) / np.linalg.norm(p_true.image))
        assert float(p_cube.image.min()) > -0.35
        assert l2_err < 1.0


def test_f05_followup_matching_band_preserves_per_dish_sefd_note():
    """F-05 follow-up: matching bundled SEFD table keeps the per-dish SEFD note."""
    from skasim_planner.api.routes import _default_worked_example

    mid_state = _default_worked_example()
    run_match = resolve_run(mid_state["config"], extra_flags=mid_state["extra_flags"])
    assert run_match.sefd is not None
    assert "Band 2 uses" in run_match.sefd.note
    assert "MeerKAT dishes use" in run_match.sefd.note

    # Mismatched Band 1 table on Band 2 still honours the bundled table
    cfg_mismatch = _mid_config(
        noise_injection={
            "enabled": True,
            "sefd_file": "data/sefd/ska-mid-aastar-band1-sefd.json",
            "eta_c": 0.88,
        }
    )
    run_mis = resolve_run(cfg_mismatch)
    assert run_mis.sefd is not None
    assert float(run_mis.sefd.value.min()) == pytest.approx(538.2269, rel=1e-4)
    assert "bundled SKASim table" in run_mis.sefd.note
