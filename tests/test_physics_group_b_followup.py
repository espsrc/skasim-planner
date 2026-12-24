"""Tests for Group B physics follow-up fixes."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.estimate import _details, _sensitivity, estimate_observation
from skasim_planner.estimate.preview import render_sky_preview, render_sky_preview_fits, spec_freqs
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

    from skasim_planner.api.routes import _hi_worked_example
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    # 1. Three default plans (mid_cont 1.24%, mid_hi 1.64% tapered, low_cont 3.08%): none warn
    mid_state = _hi_worked_example()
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
    r_nat = resolve_run(c_low, extra_flags={"cube": "-weight briggs 5"})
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
    for extra, max_fb in [("-weight briggs -150", 0.05), ("-weight briggs -2", 1e-3)]:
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
        assert float(p_cube.image.min()) > -0.25
        # The channel takes the weights of the band centre, at almost four times its frequency.
        assert l2_err < 1.1


def test_f05_followup_matching_band_preserves_per_dish_sefd_note():
    """F-05 follow-up: matching bundled SEFD table keeps the per-dish SEFD note."""
    from skasim_planner.api.routes import _hi_worked_example

    mid_state = _hi_worked_example()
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


def test_f07_followup_cube_slabs_everywhere():
    """F-07 follow-up: channels_out=K < n_channels uses K slabs in detectability, preview & API."""
    cfg_k2 = _mid_config()
    cfg_k8 = _mid_config(
        imaging=[
            {
                "tag": "cube",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "channels_out": 8,
                "fov_deg": 0.7,
                "pixels": 1024,
                "robust": 5.0,
            }
        ]
    )
    run_base = resolve_run(cfg_k2)
    wcs_f = WCS(naxis=2)
    wcs_f.wcs.crval = [150.0, -30.0]
    wcs_f.wcs.crpix = [33.0, 33.0]
    wcs_f.wcs.cdelt = [-0.1 / 3600.0, 0.1 / 3600.0]
    wcs_f.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    f_ms = run_base.channel_frequencies_mhz * 1e6
    df_ms = float(f_ms[1] - f_ms[0])
    edges_ms = np.r_[f_ms - df_ms / 2.0, f_ms[-1] + df_ms / 2.0]
    # 1 Jy line in MS channel 1 (one of the 4 MS channels inside output slab 0)
    data_ch1 = np.zeros((8, 65, 65), dtype=np.float32)
    data_ch1[1, 32, 32] = 1.0
    line_mod = SkyModelDescriptor(
        "spectral_cube",
        "line_ms1",
        data=data_ch1,
        wcs=wcs_f,
        bunit="Jy/pixel",
        frequencies_hz=f_ms,
        frequency_edges_hz=edges_ms,
    )

    run_k2 = resolve_run(cfg_k2, models=(line_mod,))
    run_k8 = resolve_run(cfg_k8, models=(line_mod,))
    est_k2 = estimate_observation(run_k2, tag="cube")
    est_k8 = estimate_observation(run_k8, tag="cube")

    # 1. model_detectability: 1 Jy in 1 of 4 MS channels -> 0.25 Jy/b and half the unbinned S/N
    det_k2 = est_k2.detectability[0]
    det_k8 = est_k8.detectability[0]
    assert det_k2.peak_jy_per_beam == pytest.approx(0.25 * det_k8.peak_jy_per_beam, rel=1e-2)
    assert det_k2.peak_jy_per_beam == pytest.approx(0.25, rel=1e-2)
    assert det_k2.apparent_flux_jy == pytest.approx(0.25, rel=1e-2)
    assert det_k2.peak_snr == pytest.approx(0.5 * det_k8.peak_snr, rel=1e-2)

    # 2. Bandwidth smearing still uses native MS channel width (unchanged between K=2 and K=8)
    assert est_k2.smearing == est_k8.smearing

    # 3. 2-D single-channel preview & spec_freqs use output slab k (matches 3-D FITS plane k)
    _, _, wt, psf = _details(run_k2, "cube", "nearest", False, {})
    _, cont_rms, ch0_rms = _sensitivity(run_k2, wt, channel=0, tag="cube")
    f_slab0, sh_slab0 = spec_freqs(run_k2, wt, channel=0, tag="cube")
    expected_slab0_mhz = float(run_k2.channel_frequencies_mhz.mean()) - 0.25 * 25.0
    assert float(f_slab0[0]) == pytest.approx(expected_slab0_mhz, abs=1e-6)
    assert float(sh_slab0[0]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Channel outside"):
        spec_freqs(run_k2, wt, channel=2, tag="cube")

    prev_2d = render_sky_preview(
        run_k2,
        "cube",
        psf,
        wt,
        cont_rms,
        channel_rms_jy=ch0_rms,
        size=64,
        zoom=16.0,
        view="restored",
        channel=0,
        noise=True,
        seed=1,
    )
    raw_3d, is_cube, n_out = render_sky_preview_fits(
        run_k2,
        "cube",
        psf,
        wt,
        cont_rms,
        channel_rms_jy=ch0_rms,
        size=64,
        zoom=16.0,
        view="restored",
        noise=True,
        seed=1,
    )
    assert is_cube is True
    assert n_out == 2
    with fits.open(io.BytesIO(raw_3d)) as hdul:
        plane0 = hdul[0].data[0][::-1, :]
        crval3_mhz = float(hdul[0].header["CRVAL3"]) / 1e6
    assert float(prev_2d.frequencies_mhz[0]) == pytest.approx(crval3_mhz, abs=1e-6)
    assert float(prev_2d.image.max()) > 0.20
    np.testing.assert_allclose(prev_2d.image, plane0, rtol=1e-5, atol=1e-6)

    # Dirty 2-D channel preview also uses slab width via SplitContext
    prev_dirty = render_sky_preview(
        run_k2,
        "cube",
        psf,
        wt,
        cont_rms,
        channel_rms_jy=ch0_rms,
        size=64,
        zoom=16.0,
        view="dirty",
        channel=0,
        noise=False,
    )
    assert float(prev_dirty.image.max()) > 0.20

    # 4. API /api/estimate & /api/preview report K output channels and slab centre frequency
    with TestClient(create_app(allow_local_paths=False)) as client:
        r_est = client.post("/api/estimate", json={"config": cfg_k2, "active_tag": "cube"})
        assert r_est.status_code == 200
        body = r_est.json()
        grid = body["grid"]
        assert grid["n_channels"] == 8
        assert grid["n_output_channels"] == 2
        assert grid["output_channel_width_mhz"] == pytest.approx(12.5, rel=1e-6)
        assert "n_output_channels=2" in body["kpis"]["channel_rms_jy"]["formula"]

        r_est8 = client.post("/api/estimate", json={"config": cfg_k8, "active_tag": "cube"})
        assert r_est8.status_code == 200
        assert "sqrt(n_channels)" in r_est8.json()["kpis"]["channel_rms_jy"]["formula"]

        r_p0 = client.post(
            "/api/preview",
            json={"config": cfg_k2, "active_tag": "cube", "channel": 0, "size": 64, "noise": False},
        )
        assert r_p0.status_code == 200
        meta0 = json.loads(r_p0.headers["X-Preview-Meta"])
        assert meta0["channel_freq_mhz"] == pytest.approx(expected_slab0_mhz, abs=1e-4)
        assert meta0["n_output_channels"] == 2

        r_p2 = client.post(
            "/api/preview",
            json={"config": cfg_k2, "active_tag": "cube", "channel": 2, "size": 64, "noise": False},
        )
        assert r_p2.status_code == 422


def test_f07_nit3_binned_cube_slab_bw_frac_in_off_view_rms():
    """NIT-3: off-view variance extrapolation bw_frac uses ctx.chan_width_mhz on binned cubes."""
    from dataclasses import replace

    from skasim_planner.estimate.calerrors import CalibrationErrors, calibration_layer
    from skasim_planner.estimate.projection import lm_to_radec
    from skasim_planner.estimate.residuals import (
        SplitContext,
        _dirty_rms_factor_bw,
        prepare_split,
        render_sidelobe_image,
    )
    from skasim_planner.models.schemas import InlineSourceInput, build_inline_catalogue
    from skasim_planner.registry import filter_array

    cfg = {
        "telescope": "SKA-LOW-AAstar",
        "center": "10h00m00s -30d00m00s",
        "observation": {
            "frequency_mhz": 200.0,
            "bandwidth_mhz": 200.0,
            "n_channels": 200,
            "observation_time_s": 300,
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
                "channels_out": 2,
                "fov_deg": 4.0,
                "pixels": 4096,
                "robust": 0.0,
            }
        ],
    }
    ra_s, dec_s = lm_to_radec(2.0, 0.3, 150.0, -30.0)
    sky = [
        build_inline_catalogue(
            [
                InlineSourceInput(
                    ra_deg=float(ra_s),
                    dec_deg=float(dec_s),
                    flux_jy=5.0,
                    reference_frequency_hz=200e6,
                    spectral_index=0.0,
                )
            ],
            150.0,
            -30.0,
            "offview",
        )
    ]
    run_full = resolve_run(cfg, models=sky)
    keep = np.sort(np.random.default_rng(7).choice(run_full.array.n_stations, 24, replace=False))
    flagged = tuple(np.setdiff1d(np.arange(run_full.array.n_stations), keep))
    arr = filter_array(run_full.array, flagged)
    sefd = run_full.sefd.model_copy(update={"value": np.asarray(run_full.sefd.value)[keep]})
    run = replace(run_full, array=arr, sefd=sefd)
    _, _, wt, psf = _details(run, "cube", "kaiser_bessel", False, {})
    freqs, shares = spec_freqs(run, wt, channel=0, tag="cube")
    size = 64
    zoom = 4.0
    cs = run.geometries["cube"].effective_fov_deg / (size * zoom)
    base_kw = dict(
        run=run,
        tag="cube",
        weights=wt,
        freqs=freqs,
        shares=shares,
        stokes="I",
        beam=(psf.maj_arcsec, psf.min_arcsec, psf.pa_deg),
        psf_beam=(psf.maj_arcsec, psf.min_arcsec, psf.pa_deg),
        gridding="kaiser_bessel",
        exact=False,
        channel_freq_mhz=float(freqs[0]),
    )
    # Slab width = 100 MHz (channels_out=2) vs native MS width = 1 MHz (channels_out=200)
    ctx_slab = SplitContext(**base_kw, chan_width_mhz=100.0)
    ctx_native = SplitContext(**base_kw, chan_width_mhz=1.0)
    split_slab = prepare_split(ctx_slab, sky, 1e-5, dirty=True)
    split_native = prepare_split(ctx_native, sky, 1e-5, dirty=True)

    _, _, _, contribs_slab = render_sidelobe_image(
        ctx_slab, split_slab, size=size, cs=cs, cl=0.0, cm=0.0, return_level_vars=True
    )
    _, _, _, contribs_native = render_sidelobe_image(
        ctx_native, split_native, size=size, cs=cs, cl=0.0, cm=0.0, return_level_vars=True
    )
    # Pick the coarse off-view level (contains the 0.8 deg off-axis source outside the zoom=4 view)
    off_slab = next(c for c in contribs_slab if c.excluded is not None)
    off_native = next(c for c in contribs_native if c.excluded is not None)
    f_res_slab = _dirty_rms_factor_bw(
        ctx_slab, split_slab, off_slab, size=size, cs=cs, cl=0.0, cm=0.0
    )
    f_res_native = _dirty_rms_factor_bw(
        ctx_native, split_native, off_native, size=size, cs=cs, cl=0.0, cm=0.0
    )
    # Wider 100 MHz slab decorrelates off-view sidelobes much more strongly -> smaller f_k
    assert 1.0 <= f_res_slab < f_res_native

    cal = CalibrationErrors(2.0, 5.0, 60.0, 1)
    _, meta_slab = calibration_layer(
        ctx_slab, split_slab, sky, cal, size=size, cs=cs, cl=0.0, cm=0.0
    )
    _, meta_native = calibration_layer(
        ctx_native, split_native, sky, cal, size=size, cs=cs, cl=0.0, cm=0.0
    )
    assert meta_slab.layer_rms_jy < meta_native.layer_rms_jy


def test_f13_followup_residuals_smearing_uses_effective_dump():
    """F-13 follow-up: residuals._smearing_sigma_arcsec uses effective_dump_time_s(run)."""
    from skasim_planner.estimate.preview import FWHM_TO_SIGMA
    from skasim_planner.estimate.residuals import _smearing_sigma_arcsec
    from skasim_planner.estimate.smearing import smearing

    # T = 2 s < nominal 8 s -> N_t = 1 -> effective dump interval is 2 s, not 8 s
    cfg_2s = _mid_config(observation={"observation_time_s": 2, "n_channels": 8})
    run_2s = resolve_run(cfg_2s)
    r_arcsec = 1800.0
    freq_mhz = 1393.24
    beam_arcsec = 2.5

    got = float(_smearing_sigma_arcsec(run_2s, r_arcsec, freq_mhz, beam_arcsec))
    bw, tm_2s = smearing(r_arcsec, beam_arcsec, 25.0 / 8.0, freq_mhz, dump_s=2.0)
    expected_2s = beam_arcsec * float(np.sqrt(1.0 / (bw * tm_2s) - 1.0)) * FWHM_TO_SIGMA
    assert got == pytest.approx(expected_2s, rel=1e-9)
