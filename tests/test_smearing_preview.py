"""Tests for realistic anisotropic bandwidth and time-average smearing in sky previews."""

from __future__ import annotations

import gc
import io
import json
import math
import weakref
from dataclasses import replace

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from fastapi.testclient import TestClient
from test_estimate_physics import reference

from skasim_planner.api import create_app
from skasim_planner.estimate.preview import render_sky_preview, render_sky_preview_fits
from skasim_planner.estimate.projection import lm_to_radec, off_deg, wcs_pixel_to_icrs_deg
from skasim_planner.estimate.psf import compute_psf
from skasim_planner.estimate.residuals import (
    MAX_SAMPLES,
    SplitContext,
    prepare_split,
    sidelobe_sampling,
)
from skasim_planner.estimate.smearing import (
    _SMEAR_MODEL_CACHE,
    OMEGA_E,
    _cap_splat_pair,
    _splat_box_rule,
    build_smearing_model,
    exact_boxcar_retention,
    smear_plane_batched,
    stokes_flux_columns,
)
from skasim_planner.estimate.smearing import (
    smearing as bridle_schwab_smearing,
)
from skasim_planner.estimate.uv import baseline_vectors, compute_uv_samples
from skasim_planner.estimate.weighting import compute_weights
from skasim_planner.models.demos import demo_catalogue
from skasim_planner.models.schemas import CatalogSource, SkyModelDescriptor
from skasim_planner.registry import C_M_S
from skasim_planner.skasim_adapter import resolve_run


def _point_model(run, l_deg: float, m_deg: float, flux_jy: float = 1.0) -> SkyModelDescriptor:
    ra, dec = lm_to_radec(
        np.array([l_deg]),
        np.array([m_deg]),
        float(run.center.ra.deg),
        float(run.center.dec.deg),
    )
    src = CatalogSource(
        ra=float(ra[0]),
        dec=float(dec[0]),
        I=flux_jy,
        Q=0.0,
        U=0.0,
        V=0.0,
        ref_freq=float(run.config.observation.frequency_mhz) * 1e6,
        spec_index=0.0,
        rot_meas=0.0,
        major_axis=0.0,
        minor_axis=0.0,
        pa=0.0,
        true_redshift=0.0,
        obs_redshift=0.0,
    )
    return SkyModelDescriptor(kind="component_sky_model", name="pt", sources=(src,))


def _direct_oversampled_dirty_patch(
    run,
    weights,
    f0_hz: float,
    l0_deg: float,
    m0_deg: float,
    cl_deg: float,
    cm_deg: float,
    cs_deg: float,
    patch_n: int = 36,
    n_sub: int = 8,
) -> np.ndarray:
    """Direct 8x8 sub-channel x sub-dump DFT around `(cl_deg, cm_deg)` for source at `(l0, m0)`."""
    df_hz = float(run.grid.channel_width_mhz) * 1e6
    tau_s = float(run.dump_time_s)
    dec = float(run.center.dec.rad)
    sd, cd = math.sin(dec), math.cos(dec)
    cs_rad = math.radians(cs_deg)
    uv_lim = 0.5 / cs_rad

    x, y, z = baseline_vectors(run.array)
    xb, yb, zb = x, y, z
    nat = weights.density.natural

    nt = min(8, max(1, run.n_timesteps))
    sweep = run.hour_angle_end_rad - run.hour_angle_start_rad
    h_centers = run.hour_angle_start_rad + (np.arange(nt) + 0.5) * (sweep / nt)

    sub_s = (np.arange(n_sub, dtype=np.float64) + 0.5) / n_sub - 0.5
    sub_freqs = f0_hz + sub_s * df_hz
    sub_dhs = sub_s * (OMEGA_E * tau_s)

    offs_deg = (np.arange(patch_n) - patch_n // 2) * cs_deg
    dl_1d = np.deg2rad((cl_deg - l0_deg) - offs_deg)
    dm_1d = np.deg2rad((cm_deg - m0_deg) - offs_deg)
    l0_rad, m0_rad = math.radians(l0_deg), math.radians(m0_deg)

    ref_mhz = np.asarray(weights.frequencies_mhz, dtype=float)
    f0_mhz = f0_hz / 1e6
    r_f = float(ref_mhz[int(np.abs(ref_mhz - f0_mhz).argmin())] / f0_mhz)
    acc = np.zeros((patch_n, patch_n), dtype=np.float64)
    w_sum = 0.0
    for hc in h_centers:
        sh0, ch0 = math.sin(hc), math.cos(hc)
        u0 = (sh0 * xb + ch0 * yb) * (f0_hz / C_M_S)
        v0 = (-sd * (ch0 * xb - sh0 * yb) + cd * zb) * (f0_hz / C_M_S)
        wt = nat * weights.sample_gain(u0 * r_f, v0 * r_f)
        w_sum += float(np.sum(wt)) * (n_sub * n_sub)
        keep = (np.abs(u0) < uv_lim) & (np.abs(v0) < uv_lim)
        box = np.sinc(u0 * cs_rad) * np.sinc(v0 * cs_rad)
        wt_eff = np.where(keep, wt * box, 0.0)
        ex = np.exp((2j * math.pi) * np.outer(u0, dl_1d))
        ey = np.exp((2j * math.pi) * np.outer(v0, dm_1d))
        vis_avg = np.zeros(len(xb), dtype=np.complex128)
        for dh in sub_dhs:
            sh, ch = math.sin(hc + dh), math.cos(hc + dh)
            bx = sh * xb + ch * yb
            by = -sd * (ch * xb - sh * yb) + cd * zb
            for f_hz in sub_freqs:
                sc = f_hz / C_M_S
                du = bx * sc - u0
                dv = by * sc - v0
                vis_avg += np.exp((-2j * math.pi) * (du * l0_rad + dv * m0_rad))
        acc += np.real((ey.T * (wt_eff * vis_avg)) @ ex)
    return acc / max(w_sum, 1e-30)


def test_boxcar_retention_matches_bridle_schwab_and_stays_positive():
    base = reference(low=False, duration=4)
    theta = 1.5
    # Small beta: exact_boxcar_retention agrees closely with Bridle & Schwab smearing()
    r_small = np.array([10.0, 50.0, 150.0])
    df_mhz = 0.5
    f_mhz = 1400.0
    bw_bs, tm_bs = bridle_schwab_smearing(r_small, theta, df_mhz, f_mhz, dump_s=8.0)
    beta_bw = (r_small / theta) * (df_mhz / f_mhz)
    bw_exact = exact_boxcar_retention(beta_bw)
    np.testing.assert_allclose(bw_exact, bw_bs, rtol=1e-3)

    # Polar time smearing at small tau: exact boxcar matches 1 - 1.22e-9 (r/theta)^2 tau^2
    beta_t = (r_small / theta) * OMEGA_E * 8.0
    tm_exact = exact_boxcar_retention(beta_t)
    np.testing.assert_allclose(tm_exact, tm_bs, rtol=2e-3)

    # Large beta (where quadratic Bridle & Schwab hits 0): exact retention stays > 0 (~ 1/beta)
    _bw_hi, tm_hi = bridle_schwab_smearing(np.array([1800.0]), theta, 20.0, f_mhz, dump_s=300.0)
    assert float(tm_hi[0]) == 0.0
    ret_hi = float(exact_boxcar_retention(np.array([(1800.0 / theta) * OMEGA_E * 300.0]))[0])
    assert 0.0 < ret_hi < 0.25
    del base


def test_anisotropic_dirty_smearing_matches_direct_8x8_visibility_sum():
    base = reference(low=False, duration=1800)
    # Pure diagonal bandwidth smearing (df = 12 MHz, tau -> 0) at PA = 45 deg
    obs_bw = base.config.observation.model_copy(
        update={"bandwidth_mhz": 48.0, "n_channels": 4, "channel_width_mhz": None}
    )
    run_bw_base = resolve_run(
        base.config.model_copy(update={"observation": obs_bw}),
        dump_time_s=base.dump_time_s,
        track_mode=base.track_mode,
        beam_model="skasim",
    )
    run_bw = replace(run_bw_base, dump_time_s=1e-4)
    tag = run_bw.config.imaging[0].tag
    uv = compute_uv_samples(run_bw)
    weights = compute_weights(run_bw, uv, tag)
    psf = compute_psf(run_bw, uv, weights)

    l0, m0 = 0.12, 0.12
    pt = _point_model(run_bw, l0, m0, flux_jy=1.0)
    # Render zoomed single-channel dirty preview centred on (l0, m0)
    prev = render_sky_preview(
        run_bw,
        tag,
        psf,
        weights,
        1e-5,
        size=128,
        zoom=32.0,
        center_l_deg=l0,
        center_m_deg=m0,
        view="dirty",
        channel=0,
        noise=False,
        models=(pt,),
        smearing=True,
    )
    f_ch_hz = float(prev.frequencies_mhz[0]) * 1e6
    cs_deg = prev.cell_arcsec / 3600.0
    cl_s, cm_s = prev.center_l_deg, prev.center_m_deg
    pb = math.exp(
        -(math.radians(l0) ** 2 + math.radians(m0) ** 2) / run_bw.beam.sigma_rad(f_ch_hz) ** 2
    )
    gt = pb * _direct_oversampled_dirty_patch(
        run_bw, weights, f_ch_hz, l0, m0, cl_s, cm_s, cs_deg, patch_n=36, n_sub=8
    )

    c = 64
    sub_prev = prev.image[c - 18 : c + 18, c - 18 : c + 18]
    # Peak and L2 agreement within a few percent against 8x8 direct visibility integration
    assert prev.image.max() == pytest.approx(gt.max(), rel=0.04)
    rel_l2 = np.linalg.norm(sub_prev - gt) / np.linalg.norm(gt)
    assert rel_l2 < 0.08

    # Verify anisotropy above half-max around the true peak pixel `(py, px)`:
    py, px = np.unravel_index(np.argmax(sub_prev), sub_prev.shape)
    thr = 0.5 * float(sub_prev[py, px])
    rad = np.array([sub_prev[py - k, px - k] for k in range(-12, 13)]) > thr
    tan = np.array([sub_prev[py - k, px + k] for k in range(-12, 13)]) > thr
    assert int(rad.sum()) >= int(tan.sum()) + 2


def test_time_and_combined_dirty_smearing_matches_direct_8x8_visibility_sum():
    """Validate pure time-average and combined BW+time dirty smearing against direct 8x8 DFT."""
    base = reference(low=False, duration=1800)
    tag = base.config.imaging[0].tag

    # 1. Pure time smearing (narrow channel df = 0.01 MHz, long dump tau = 90 s)
    obs_t = base.config.observation.model_copy(
        update={"bandwidth_mhz": 0.04, "n_channels": 4, "channel_width_mhz": None}
    )
    run_t = resolve_run(
        base.config.model_copy(update={"observation": obs_t}),
        dump_time_s=90.0,
        track_mode=base.track_mode,
        beam_model="skasim",
    )
    uv_t = compute_uv_samples(run_t)
    w_t = compute_weights(run_t, uv_t, tag)
    psf_t = compute_psf(run_t, uv_t, w_t)

    l0, m0 = 0.14, 0.08
    pt_t = _point_model(run_t, l0, m0, flux_jy=1.0)
    # Compare smeared dirty peak against a tiny-dump unsmeared reference and 8x8 direct DFT
    run_nosm = replace(run_t, dump_time_s=1e-4)
    prev_nosm = render_sky_preview(
        run_nosm,
        tag,
        psf_t,
        w_t,
        1e-5,
        size=128,
        zoom=32.0,
        center_l_deg=l0,
        center_m_deg=m0,
        view="dirty",
        channel=0,
        noise=False,
        models=(pt_t,),
        smearing=True,
    )
    prev_t = render_sky_preview(
        run_t,
        tag,
        psf_t,
        w_t,
        1e-5,
        size=128,
        zoom=32.0,
        center_l_deg=l0,
        center_m_deg=m0,
        view="dirty",
        channel=0,
        noise=False,
        models=(pt_t,),
        smearing=True,
    )
    assert float(prev_t.image.max()) < float(prev_nosm.image.max()) * 0.92
    f_ch_hz = float(prev_t.frequencies_mhz[0]) * 1e6
    pb_t = math.exp(
        -(math.radians(l0) ** 2 + math.radians(m0) ** 2) / run_t.beam.sigma_rad(f_ch_hz) ** 2
    )
    gt_t = pb_t * _direct_oversampled_dirty_patch(
        run_t,
        w_t,
        f_ch_hz,
        l0,
        m0,
        prev_t.center_l_deg,
        prev_t.center_m_deg,
        prev_t.cell_arcsec / 3600.0,
        patch_n=36,
        n_sub=8,
    )
    c = 64
    sub_t = prev_t.image[c - 18 : c + 18, c - 18 : c + 18]
    assert float(prev_t.image.max()) == pytest.approx(float(gt_t.max()), rel=0.05)
    assert float(np.linalg.norm(sub_t - gt_t) / np.linalg.norm(gt_t)) < 0.08

    # 2. Combined BW + time smearing (df = 12 MHz, tau = 90 s)
    obs_c = base.config.observation.model_copy(
        update={"bandwidth_mhz": 48.0, "n_channels": 4, "channel_width_mhz": None}
    )
    run_c = resolve_run(
        base.config.model_copy(update={"observation": obs_c}),
        dump_time_s=90.0,
        track_mode=base.track_mode,
        beam_model="skasim",
    )
    uv_c = compute_uv_samples(run_c)
    w_c = compute_weights(run_c, uv_c, tag)
    psf_c = compute_psf(run_c, uv_c, w_c)
    lc, mc = 0.12, 0.12
    pt_c = _point_model(run_c, lc, mc, flux_jy=1.0)
    prev_c = render_sky_preview(
        run_c,
        tag,
        psf_c,
        w_c,
        1e-5,
        size=128,
        zoom=32.0,
        center_l_deg=lc,
        center_m_deg=mc,
        view="dirty",
        channel=0,
        noise=False,
        models=(pt_c,),
        smearing=True,
    )
    f_c_hz = float(prev_c.frequencies_mhz[0]) * 1e6
    pb_c = math.exp(
        -(math.radians(lc) ** 2 + math.radians(mc) ** 2) / run_c.beam.sigma_rad(f_c_hz) ** 2
    )
    gt_c = pb_c * _direct_oversampled_dirty_patch(
        run_c,
        w_c,
        f_c_hz,
        lc,
        mc,
        prev_c.center_l_deg,
        prev_c.center_m_deg,
        prev_c.cell_arcsec / 3600.0,
        patch_n=36,
        n_sub=8,
    )
    sub_c = prev_c.image[c - 18 : c + 18, c - 18 : c + 18]
    assert float(prev_c.image.max()) == pytest.approx(float(gt_c.max()), rel=0.05)
    assert float(np.linalg.norm(sub_c - gt_c) / np.linalg.norm(gt_c)) < 0.08


def test_restored_smearing_has_zero_crosses_at_full_field_and_zoom_invariance():
    base = reference(low=False, duration=1800)
    obs_w = base.config.observation.model_copy(
        update={"bandwidth_mhz": 160.0, "n_channels": 4, "channel_width_mhz": None}
    )
    run = resolve_run(
        base.config.model_copy(update={"observation": obs_w}),
        dump_time_s=120.0,
        track_mode=base.track_mode,
    )
    tag = run.config.imaging[0].tag
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, tag)
    psf = compute_psf(run, uv, weights)

    cat = demo_catalogue(float(run.center.ra.deg), float(run.center.dec.deg))
    p_full_off = render_sky_preview(
        run,
        tag,
        psf,
        weights,
        1e-5,
        size=256,
        zoom=1.0,
        view="restored",
        noise=False,
        models=(cat,),
        smearing=False,
    )
    p_full_on = render_sky_preview(
        run,
        tag,
        psf,
        weights,
        1e-5,
        size=256,
        zoom=1.0,
        view="restored",
        noise=False,
        models=(cat,),
        smearing=True,
    )
    # Strictly non-negative (no Nyquist Dirichlet cross undershoots) & flux-conserving
    assert float(p_full_on.image.min()) >= -1e-7
    assert float(p_full_on.image.max()) < float(p_full_off.image.max())
    assert float(p_full_on.image.sum()) == pytest.approx(float(p_full_off.image.sum()), rel=5e-3)

    # Check isolated off-axis point source at fractional pixel coords at zoom=1 for cross spikes
    pt = _point_model(run, 0.173, -0.141, flux_jy=1.0)
    p_pt1 = render_sky_preview(
        run,
        tag,
        psf,
        weights,
        1e-5,
        size=256,
        zoom=1.0,
        view="restored",
        noise=False,
        models=(pt,),
        smearing=True,
    )
    assert float(p_pt1.image.min()) >= -1e-8
    iy, ix = np.unravel_index(np.argmax(p_pt1.image), p_pt1.image.shape)
    # Beyond 6 pixels along row/col, brightness must be zero (no horizontal/vertical cross!)
    assert float(np.max(np.abs(p_pt1.image[iy, : max(0, ix - 6)]))) < 1e-6 * float(
        p_pt1.image[iy, ix]
    )
    assert float(np.max(np.abs(p_pt1.image[: max(0, iy - 6), ix]))) < 1e-6 * float(
        p_pt1.image[iy, ix]
    )

    # Zoom invariance once beam and smearing streak exceed Nyquist (zoom=16 vs zoom=32)
    p_z16 = render_sky_preview(
        run,
        tag,
        psf,
        weights,
        1e-5,
        size=256,
        zoom=16.0,
        center_l_deg=0.173,
        center_m_deg=-0.141,
        view="restored",
        noise=False,
        models=(pt,),
        smearing=True,
    )
    p_z32 = render_sky_preview(
        run,
        tag,
        psf,
        weights,
        1e-5,
        size=256,
        zoom=32.0,
        center_l_deg=0.173,
        center_m_deg=-0.141,
        view="restored",
        noise=False,
        models=(pt,),
        smearing=True,
    )
    assert float(p_z16.image.max()) == pytest.approx(float(p_z32.image.max()), rel=0.025)
    # Integrated flux in Jy = sum(Jy/beam) * (cell_area / beam_solid_angle)
    beam_area = (math.pi / (4.0 * math.log(2.0))) * psf.maj_arcsec * psf.min_arcsec
    flux_z16 = float(p_z16.image.sum()) * (p_z16.cell_arcsec**2 / beam_area)
    flux_z32 = float(p_z32.image.sum()) * (p_z32.cell_arcsec**2 / beam_area)
    assert flux_z16 == pytest.approx(flux_z32, rel=0.01)


def test_smearing_off_preserves_exact_default_and_api_roundtrip():
    base = reference(low=False, duration=1800)
    tag = base.config.imaging[0].tag
    uv = compute_uv_samples(base)
    weights = compute_weights(base, uv, tag)
    psf = compute_psf(base, uv, weights)
    cat = demo_catalogue(float(base.center.ra.deg), float(base.center.dec.deg))

    for view, res in (("restored", False), ("restored", True), ("dirty", False)):
        p_def = render_sky_preview(
            base, tag, psf, weights, 1e-5, view=view, noise=False, models=(cat,), residuals=res
        )
        p_false = render_sky_preview(
            base,
            tag,
            psf,
            weights,
            1e-5,
            view=view,
            noise=False,
            models=(cat,),
            residuals=res,
            smearing=False,
        )
        assert p_false.smearing is None
        np.testing.assert_array_equal(p_def.image, p_false.image)

    # Also check smear_plane_batched conserves flux and stays non-negative
    sm_mod = build_smearing_model(base, weights)
    plane = np.zeros((128, 128), dtype=np.float32)
    plane[20, 100] = 3.5
    plane[95, 25] = 1.2
    smeared = smear_plane_batched(plane, sm_mod, cs_deg=0.01, cl_deg=0.0, cm_deg=0.0)
    assert float(smeared.min()) >= 0.0
    assert float(smeared.sum()) == pytest.approx(float(plane.sum()), rel=1e-4)

    with TestClient(create_app()) as client:
        default = client.get("/api/presets").json()["default_state"]
        r_off = client.post("/api/preview", json={**default, "view": "restored", "smearing": False})
        assert r_off.status_code == 200
        assert json.loads(r_off.headers["x-preview-meta"])["smearing"] is None

        r_on = client.post("/api/preview", json={**default, "view": "restored", "smearing": True})
        assert r_on.status_code == 200
        s_meta = json.loads(r_on.headers["x-preview-meta"])["smearing"]
        assert s_meta is not None
        assert 0.0 < s_meta["min_retention"] <= 1.0
        assert s_meta["max_smear_arcsec"] > 0.0

        r_fits = client.post(
            "/api/preview/fits", json={**default, "view": "restored", "smearing": True}
        )
        assert r_fits.status_code == 200
        with fits.open(io.BytesIO(r_fits.content)) as hdul:
            hist = " ".join(str(x) for x in hdul[0].header.get("HISTORY", []))
            assert "smearing" in hist.lower()


def test_multi_segment_4h_time_smearing_and_faraday_ref_freq():
    """Regression checks for Astra 6.2 audit findings H1, H2, H6, and fast GL cgemm."""
    from skasim_planner.estimate.smearing import (
        SmearingModel,
        _stokes_flux_scalar,
        compact_spectrum_anisotropic,
    )
    from skasim_planner.skasim_adapter import SimConfig

    # H2: Faraday rotation at f == ref_freq returns (Q, U) unrotated; ref_freq == 0 doesn't rotate
    src_rm = CatalogSource(
        ra=150.0,
        dec=-30.0,
        I=2.0,
        Q=1.0,
        U=0.0,
        V=0.0,
        ref_freq=1.4e9,
        spec_index=0.0,
        rot_meas=25.0,
        major_axis=0.0,
        minor_axis=0.0,
        pa=0.0,
        true_redshift=0.0,
        obs_redshift=0.0,
    )
    assert _stokes_flux_scalar(src_rm, 1.4e9, "Q") == pytest.approx(1.0, abs=1e-12)
    assert _stokes_flux_scalar(src_rm, 1.4e9, "U") == pytest.approx(0.0, abs=1e-12)
    src_noref = src_rm.model_copy(update={"ref_freq": 0.0})
    assert _stokes_flux_scalar(src_noref, 1.0e9, "Q") == pytest.approx(1.0, abs=1e-12)
    assert _stokes_flux_scalar(src_noref, 1.0e9, "U") == pytest.approx(0.0, abs=1e-12)

    # Vectorized stokes_flux_columns matches scalar H2 behaviour at f == ref_freq, f != ref_freq,
    # and ref_freq == 0
    rm_desc = SkyModelDescriptor(
        kind="component_sky_model", name="rm_vec", sources=(src_rm, src_noref)
    )
    cols = rm_desc.source_columns
    idx_rm = np.array([0, 1], dtype=np.intp)
    f_vec = np.array([1.4e9, 1.0e9], dtype=np.float64)
    q_col = stokes_flux_columns(cols, idx_rm, f_vec, "Q")
    u_col = stokes_flux_columns(cols, idx_rm, f_vec, "U")
    # At f == ref_freq (row 0, col 0): unrotated (1, 0)
    assert float(q_col[0, 0]) == pytest.approx(1.0, abs=1e-12)
    assert float(u_col[0, 0]) == pytest.approx(0.0, abs=1e-12)
    # At f != ref_freq (row 1, col 0): rotated by 2 * RM * (lam^2 - lam_ref^2)
    d_ang = 2.0 * 25.0 * ((C_M_S / 1.0e9) ** 2 - (C_M_S / 1.4e9) ** 2)
    assert float(q_col[1, 0]) == pytest.approx(math.cos(d_ang), abs=1e-12)
    assert float(u_col[1, 0]) == pytest.approx(math.sin(d_ang), abs=1e-12)
    # With ref_freq == 0 (col 1): unrotated at all frequencies
    np.testing.assert_allclose(q_col[:, 1], [1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(u_col[:, 1], [0.0, 0.0], atol=1e-12)

    # H1: 4-hour track at -45 deg with 120 s dumps uses multi-segment UV velocity fit
    cfg = SimConfig.model_validate(
        {
            "telescope": "SKA-MID-AAstar",
            "telescope_version": "ska-ost-array-config-2.3.1",
            "center": "10h00m00s -45d00m00s",
            "observation": {
                "frequency_mhz": 1400.0,
                "bandwidth_mhz": 0.01,
                "n_channels": 1,
                "observation_time_s": 14400.0,
            },
            "noise_injection": {
                "enabled": True,
                "sefd_file": "data/sefd/ska-mid-aastar-sefd.json",
                "eta_c": 0.88,
            },
            "imaging": [
                {
                    "tag": "cont",
                    "imager": "wsclean",
                    "spectral_mode": "continuum",
                    "fov_deg": 0.7,
                    "pixels": 4096,
                    "robust": 0.0,
                    "clean_iterations": 1000,
                }
            ],
        }
    )
    rr = resolve_run(cfg, dump_time_s=120.0)
    uv = compute_uv_samples(rr)
    w = compute_weights(rr, uv, "cont")
    sm = build_smearing_model(rr, w)
    assert len(sm.segments) == 2
    l_r, m_r = np.deg2rad([0.25, 0.04])
    xb, yb, zb = (a * 1400e6 / C_M_S for a in baseline_vectors(rr.array))
    sd, cd = math.sin(rr.center.dec.rad), math.cos(rr.center.dec.rad)
    has = (
        rr.hour_angle_start_rad
        + (np.arange(16) + 0.5) * (rr.hour_angle_end_rad - rr.hour_angle_start_rad) / 16
    )
    sh, ch = np.sin(has[:, None]), np.cos(has[:, None])
    u_all = sh * xb + ch * yb
    mer_all = ch * xb - sh * yb
    v_all = -sd * mer_all + cd * zb
    wt_all = w.density.natural[None, :] * w.sample_gain(u_all, v_all)
    w_tot = float(wt_all.sum())
    for e_deg, n_deg in ((0.25, 0.04), (0.177, 0.177), (0.125, 0.217), (0.0, 0.25), (0.25, 0.0)):
        l_r, m_r = math.radians(e_deg), math.radians(n_deg)
        gt = (
            float(np.sum(wt_all * np.sinc(sm.d_ha_rad * (mer_all * l_r + sd * u_all * m_r))))
            / w_tot
        )
        pred = sum(
            wk * float(np.sum(wt_all * np.sinc(u_all * dlk + v_all * dmk))) / w_tot
            for wk, dlk, dmk in sm.time_segments_rad(l_r, m_r)
        )
        assert pred == pytest.approx(gt, rel=0.05)

    # H6: Long streak (> plane width) physically clips without FFT wrap-around
    imp = np.zeros((128, 128), dtype=np.float32)
    imp[64, 64] = 1.0
    sm_long = SmearingModel(
        frac_bw=0.02,
        d_ha_rad=0.0,
        sin_dec=0.0,
        a_uu=0.0,
        a_uv=0.0,
        channel_width_mhz=20.0,
        eff_freq_mhz=1000.0,
        dump_time_s=0.0,
    )
    out_long = smear_plane_batched(imp, sm_long, cs_deg=1e-4, cl_deg=2.56, cm_deg=0.0)
    # A 512-px uniform boxcar centred on a 128-px window leaves ~128/512 = 0.25 Jy inside
    assert float(out_long.sum()) == pytest.approx(0.25, abs=0.03)

    # Fast Gauss-Legendre + Gauss-Hermite + Type-1 NUFFT matches exact 2D formula (< 5e-4)
    rng = np.random.default_rng(7)
    x_t = rng.uniform(20, 200, 16)
    y_t = rng.uniform(20, 200, 16)
    fl_t = rng.uniform(-1.0, 1.0, 16)
    maj_t = np.concatenate([np.zeros(8), rng.uniform(0.3, 2.8, 8)])
    min_t = maj_t * rng.uniform(0.0, 1.0, 16)
    pa_t = rng.uniform(0.0, 180.0, 16)
    xbw_t = rng.uniform(-2.5, 2.5, 16)
    ybw_t = rng.uniform(-2.5, 2.5, 16)
    xt_t = rng.uniform(-2.0, 2.0, 16)
    yt_t = rng.uniform(-2.0, 2.0, 16)
    s_fast = compact_spectrum_anisotropic(
        256, x_t, y_t, fl_t, maj_t, min_t, pa_t, xbw_t, ybw_t, xt_t, yt_t
    )
    ky_r = np.fft.fftfreq(256)[:, None]
    kx_r = np.fft.rfftfreq(256)[None, :]
    s_ref = np.zeros((256, 129), dtype=np.complex128)
    f2s = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    for i in range(16):
        a_i, b_i = maj_t[i] * f2s, min_t[i] * f2s
        sp_i, cp_i = math.sin(math.radians(pa_t[i])), math.cos(math.radians(pa_t[i]))
        sxx = (a_i * sp_i) ** 2 + (b_i * cp_i) ** 2
        syy = (a_i * cp_i) ** 2 + (b_i * sp_i) ** 2
        sxy = (a_i * a_i - b_i * b_i) * sp_i * cp_i
        env = np.sinc(kx_r * xbw_t[i] + ky_r * ybw_t[i]) * np.sinc(kx_r * xt_t[i] + ky_r * yt_t[i])
        env *= np.exp(-2.0 * math.pi**2 * (sxx * kx_r**2 + 2.0 * sxy * kx_r * ky_r + syy * ky_r**2))
        s_ref += fl_t[i] * env * np.exp(-2j * math.pi * (kx_r * x_t[i] + ky_r * y_t[i]))
    assert np.linalg.norm(s_fast - s_ref) / np.linalg.norm(s_ref) < 1e-4

    # Also exercise the large-grid Type-1 NUFFT path (n >= 1024 and > 1200 point sub-points)
    x_n = rng.uniform(50, 950, 60)
    y_n = rng.uniform(50, 950, 60)
    fl_n = rng.uniform(-1.0, 1.0, 60)
    z60 = np.zeros(60)
    xbw_n = rng.uniform(-4.0, 4.0, 60)
    ybw_n = rng.uniform(-4.0, 4.0, 60)
    xt_n = rng.uniform(-3.0, 3.0, 60)
    yt_n = rng.uniform(-3.0, 3.0, 60)
    s_nufft = compact_spectrum_anisotropic(
        1024, x_n, y_n, fl_n, z60, z60, z60, xbw_n, ybw_n, xt_n, yt_n
    )
    ky_n = np.fft.fftfreq(1024)[:, None]
    kx_n = np.fft.rfftfreq(1024)[None, :]
    s_nref = np.zeros((1024, 513), dtype=np.complex128)
    for i in range(60):
        env = np.sinc(kx_n * xbw_n[i] + ky_n * ybw_n[i]) * np.sinc(kx_n * xt_n[i] + ky_n * yt_n[i])
        s_nref += fl_n[i] * env * np.exp(-2j * math.pi * (kx_n * x_n[i] + ky_n * y_n[i]))
    assert np.linalg.norm(s_nufft - s_nref) / np.linalg.norm(s_nref) < 5e-4

    # B1 regression: large streaks (dx_bw = 600, dx_t = 600) and large elliptical Gaussian (6 px)
    # on n = 1024 must bypass quadrature overflow and match exact Fourier spectrum (< 1e-4)
    x1 = np.array([512.3])
    y1 = np.array([512.7])
    f1 = np.array([1.0])
    z1 = np.zeros(1)
    phase1 = np.exp(-2j * math.pi * (kx_n * x1[0] + ky_n * y1[0]))
    for dxbw, dxt in ((600.0, 0.0), (0.0, 600.0)):
        s_big = compact_spectrum_anisotropic(
            1024, x1, y1, f1, z1, z1, z1, np.array([dxbw]), z1, np.array([dxt]), z1
        )
        s_ex = np.sinc(kx_n * dxbw) * np.sinc(kx_n * dxt) * phase1
        assert np.linalg.norm(s_big - s_ex) / np.linalg.norm(s_ex) < 1e-4
    s_ell = compact_spectrum_anisotropic(
        1024, x1, y1, f1, np.array([6.0]), z1, np.array([45.0]), z1, z1, z1, z1
    )
    sig6 = 6.0 / math.sqrt(8.0 * math.log(2.0))
    s_ell_ex = np.exp(-(math.pi**2) * (sig6**2) * (kx_n + ky_n) ** 2) * phase1
    assert np.linalg.norm(s_ell - s_ell_ex) / np.linalg.norm(s_ell_ex) < 1e-4


def test_residuals_with_smearing_and_3d_fits_cube_smearing():
    """Verify CLEAN residuals + smearing together and per-channel 3-D FITS cube smearing."""
    from skasim_planner.skasim_adapter import SimConfig

    cfg = SimConfig.model_validate(
        {
            "telescope": "SKA-MID-AAstar",
            "telescope_version": "ska-ost-array-config-2.3.1",
            "center": "10h00m00s -30d00m00s",
            "observation": {
                "frequency_mhz": 1400.0,
                "bandwidth_mhz": 64.0,
                "n_channels": 4,
                "observation_time_s": 1800.0,
            },
            "noise_injection": {
                "enabled": True,
                "sefd_file": "data/sefd/ska-mid-aastar-sefd.json",
                "eta_c": 0.88,
            },
            "imaging": [
                {
                    "tag": "cont",
                    "imager": "wsclean",
                    "spectral_mode": "continuum",
                    "fov_deg": 0.4,
                    "pixels": 2048,
                    "robust": 0.0,
                    "clean_iterations": 10000,
                },
                {
                    "tag": "cube",
                    "imager": "wsclean",
                    "spectral_mode": "cube",
                    "fov_deg": 0.4,
                    "pixels": 512,
                    "robust": 0.0,
                    "clean_iterations": 1000,
                },
            ],
        }
    )
    run = resolve_run(cfg, dump_time_s=60.0)
    uv = compute_uv_samples(run)
    wt = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, wt)
    cat = demo_catalogue(150.0, -30.0)

    # Restored view with residuals=True and smearing=True
    p_res_off = render_sky_preview(
        run,
        "cont",
        psf,
        wt,
        1e-5,
        size=128,
        zoom=1.0,
        view="restored",
        noise=False,
        models=(cat,),
        residuals=True,
        smearing=False,
    )
    p_res_on = render_sky_preview(
        run,
        "cont",
        psf,
        wt,
        1e-5,
        size=128,
        zoom=1.0,
        view="restored",
        noise=False,
        models=(cat,),
        residuals=True,
        smearing=True,
    )
    assert p_res_on.smearing is not None
    assert p_res_on.residuals is not None
    assert np.isfinite(p_res_on.image).all()
    assert float(p_res_on.image.max()) < float(p_res_off.image.max())

    # Dirty view with smearing=True must remain bit-identical regardless of residuals flag
    d_r0 = render_sky_preview(
        run,
        "cont",
        psf,
        wt,
        1e-5,
        size=128,
        zoom=1.0,
        view="dirty",
        noise=False,
        models=(cat,),
        residuals=False,
        smearing=True,
    )
    d_r1 = render_sky_preview(
        run,
        "cont",
        psf,
        wt,
        1e-5,
        size=128,
        zoom=1.0,
        view="dirty",
        noise=False,
        models=(cat,),
        residuals=True,
        smearing=True,
    )
    np.testing.assert_array_equal(d_r0.image, d_r1.image)

    # 3-D FITS cube with smearing=True: lower-frequency channel smears more than high-frequency
    wt_c = compute_weights(run, uv, "cube")
    psf_c = compute_psf(run, uv, wt_c)
    pt = _point_model(run, 0.15, -0.12, flux_jy=1.0)
    fb_off, is_c0, _ = render_sky_preview_fits(
        run,
        "cube",
        psf_c,
        wt_c,
        1e-4,
        size=64,
        zoom=8.0,
        center_l_deg=0.15,
        center_m_deg=-0.12,
        view="restored",
        noise=False,
        models=(pt,),
        smearing=False,
    )
    fb_on, is_c1, _ = render_sky_preview_fits(
        run,
        "cube",
        psf_c,
        wt_c,
        1e-4,
        size=64,
        zoom=8.0,
        center_l_deg=0.15,
        center_m_deg=-0.12,
        view="restored",
        noise=False,
        models=(pt,),
        smearing=True,
    )
    assert is_c0 and is_c1
    with fits.open(io.BytesIO(fb_off)) as h0, fits.open(io.BytesIO(fb_on)) as h1:
        c_off = h0[0].data.copy()
        c_on = h1[0].data.copy()
        hist_on = " ".join(str(x) for x in h1[0].header.get("HISTORY", []))
    assert c_on.shape == (4, 64, 64)
    assert "smearing" in hist_on.lower()
    ret_lo = float(c_on[0].max() / c_off[0].max())
    ret_hi = float(c_on[-1].max() / c_off[-1].max())
    assert 0.1 < ret_lo < 0.85
    assert 0.1 < ret_hi < 0.85
    # Verify per-channel smearing width varies across channels (low-freq channel has larger Δℓ_bw)
    assert float(np.max(np.abs(c_on[0] - c_on[-1]))) > 1e-4
    assert float(c_on.sum()) == pytest.approx(float(c_off.sum()), rel=5e-3)


def test_med4_med6_med10_and_cache_splat_regressions():
    """Regression coverage for Med#4, Med#6, Med#10, S2 weakref cache, and S3 splat rules."""
    from skasim_planner.skasim_adapter import SimConfig

    cfg = SimConfig.model_validate(
        {
            "telescope": "SKA-MID-AAstar",
            "telescope_version": "ska-ost-array-config-2.3.1",
            "center": "10h00m00s -30d00m00s",
            "observation": {
                "frequency_mhz": 1400.0,
                "bandwidth_mhz": 64.0,
                "n_channels": 4,
                "observation_time_s": 1800.0,
            },
            "noise_injection": {"enabled": False},
            "imaging": [
                {
                    "tag": "cont",
                    "imager": "wsclean",
                    "spectral_mode": "continuum",
                    "fov_deg": 0.4,
                    "pixels": 2048,
                    "robust": 0.0,
                    "clean_iterations": 10000,
                }
            ],
        }
    )
    run = resolve_run(cfg, dump_time_s=60.0)
    uv = compute_uv_samples(run)
    wt = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, wt)

    # Med#4: static_stokes_maps straddling half_fov_deg must not leak cleaned flux outside
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [32.5, 32.5]
    wcs.wcs.cdelt = [-0.004, 0.004]
    ra_c, dec_c = lm_to_radec(np.array([0.20]), np.array([0.0]), 150.0, -30.0)
    wcs.wcs.crval = [float(ra_c[0]), float(dec_c[0])]
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    img_mod = SkyModelDescriptor(
        kind="static_stokes_maps",
        name="edge_sheet",
        data=np.ones((64, 64), dtype=np.float32),
        wcs=wcs,
        bunit="JY/PIXEL",
    )
    ctx = SplitContext(
        run,
        "cont",
        wt,
        (1400.0,),
        (1.0,),
        "I",
        (psf.maj_arcsec, psf.min_arcsec, psf.pa_deg),
        (psf.maj_arcsec, psf.min_arcsec, psf.pa_deg),
    )
    sp = prepare_split(ctx, (img_mod,), sigma_jy=1e-5, dirty=False)
    cleaned_arr = np.asarray(sp.cleaned_images[0].data)
    yy, xx = np.mgrid[:64, :64]
    ra_p, dec_p = wcs_pixel_to_icrs_deg(wcs, xx, yy)
    ep, np_ = off_deg(ra_p, dec_p, 150.0, -30.0)
    outside = np.maximum(np.abs(ep), np.abs(np_)) > 0.20
    assert float(np.max(np.abs(cleaned_arr[outside]))) == 0.0
    assert float(np.max(np.abs(cleaned_arr[~outside]))) > 0.1

    # Med#6: >4000 compact sources in zone0 preserve dirty-map linearity across zone1
    rng = np.random.default_rng(123)
    e_all = np.concatenate([rng.uniform(-0.18, -0.10, 4000), rng.uniform(0.08, 0.12, 10)])
    n_all = np.concatenate([rng.uniform(-0.18, -0.10, 4000), rng.uniform(0.08, 0.12, 10)])
    f_all = np.concatenate([np.full(4000, 2.0), np.full(10, 0.5)])
    ra_all, dec_all = lm_to_radec(e_all, n_all, 150.0, -30.0)
    srcs = tuple(
        CatalogSource(
            ra=float(ra_all[i]),
            dec=float(dec_all[i]),
            I=float(f_all[i]),
            Q=0.0,
            U=0.0,
            V=0.0,
            ref_freq=1.4e9,
            spec_index=0.0,
            rot_meas=0.0,
            major_axis=0.0,
            minor_axis=0.0,
            pa=0.0,
            true_redshift=0.0,
            obs_redshift=0.0,
        )
        for i in range(len(f_all))
    )
    memo: dict = {}

    def gcache(k, fn):
        if k not in memo:
            memo[k] = fn()
        return memo[k]

    p_both = render_sky_preview(
        run,
        "cont",
        psf,
        wt,
        1e-5,
        size=128,
        zoom=8.0,
        center_l_deg=0.10,
        center_m_deg=0.10,
        view="dirty",
        noise=False,
        models=(SkyModelDescriptor(kind="component_sky_model", name="c4010", sources=srcs),),
        uv_grid_cache=gcache,
    ).image
    p_4000 = render_sky_preview(
        run,
        "cont",
        psf,
        wt,
        1e-5,
        size=128,
        zoom=8.0,
        center_l_deg=0.10,
        center_m_deg=0.10,
        view="dirty",
        noise=False,
        models=(SkyModelDescriptor(kind="component_sky_model", name="c4000", sources=srcs[:4000]),),
        uv_grid_cache=gcache,
    ).image
    p_10 = render_sky_preview(
        run,
        "cont",
        psf,
        wt,
        1e-5,
        size=128,
        zoom=8.0,
        center_l_deg=0.10,
        center_m_deg=0.10,
        view="dirty",
        noise=False,
        models=(SkyModelDescriptor(kind="component_sky_model", name="c10", sources=srcs[4000:]),),
        uv_grid_cache=gcache,
    ).image
    rel_lin = float(np.max(np.abs(p_both - (p_4000 + p_10))) / np.max(np.abs(p_both)))
    assert rel_lin < 1e-5

    # Med#10: 12 h single-channel SKA-LOW stays within MAX_SAMPLES
    low_12h = SimConfig.model_validate(
        {
            "telescope": "SKA-LOW-AAstar",
            "telescope_version": "ska-ost-array-config-2.3.1",
            "center": "10h00m00s -30d00m00s",
            "observation": {
                "frequency_mhz": 200.0,
                "bandwidth_mhz": 0.1,
                "n_channels": 1,
                "observation_time_s": 43200.0,
            },
            "noise_injection": {"enabled": False},
            "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 3.0, "pixels": 4096}],
        }
    )
    rr_low = resolve_run(low_12h, dump_time_s=2.0)
    nb_low = len(rr_low.array.e) * (len(rr_low.array.e) - 1) // 2
    nt_b, freqs_b = sidelobe_sampling(rr_low, 2560, channel_freq_mhz=None)
    assert nt_b * len(freqs_b) * nb_low <= MAX_SAMPLES
    nt_c, freqs_c = sidelobe_sampling(rr_low, 2560, channel_freq_mhz=200.0)
    assert nt_c * len(freqs_c) * nb_low <= MAX_SAMPLES

    # S2: _SMEAR_MODEL_CACHE holds weakrefs and does not pin evicted Weights objects
    wt_tmp = compute_weights(run, uv, "cont")
    wt_ref = weakref.ref(wt_tmp)
    m_first = build_smearing_model(run, wt_tmp)
    assert build_smearing_model(run, wt_tmp) is m_first
    del wt_tmp
    gc.collect()
    assert wt_ref() is None
    _ = build_smearing_model(run, wt)
    assert all(ref() is not None for ref, _ in _SMEAR_MODEL_CACHE.values())

    # S3: GL rules match exact 1/12 boxcar variance and product cap allows > 256 on one axis
    for m_q in (2, 3, 4, 5):
        nodes_q, weights_q = _splat_box_rule(m_q)
        assert float(np.sum(weights_q * nodes_q * nodes_q)) == pytest.approx(1.0 / 12.0, abs=1e-6)
    assert _cap_splat_pair(1280, 1) == (1280, 1)
    assert _cap_splat_pair(1000, 1000) == (256, 256)


def test_headline_time_smearing_matches_direct_sum_and_exact_2d():
    """Headline time_peak matches direct visibility sum and exact_2d_boxcar_retention."""
    from skasim_planner.estimate import estimate_observation
    from skasim_planner.estimate.smearing import (
        azimuthal_time_retention,
        effective_dump_time_s,
        exact_2d_boxcar_retention,
        headline_time_smearing,
    )

    cfg = {
        "telescope": "VLA",
        "telescope_version": "a",
        "center": "10h00m00.00s +30d00m00.0s",
        "observation": {
            "frequency_mhz": 1500.0,
            "bandwidth_mhz": 25.0,
            "n_channels": 16,
            "observation_time_s": 3600,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/vla-sefd-Lband.json",
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.5,
                "pixels": 8192,
                "robust": 0.0,
            }
        ],
    }
    run = resolve_run(cfg, dump_time_s=10.0)
    uv = compute_uv_samples(run)
    wt = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, wt)
    est = estimate_observation(run, tag="cont", precomputed=(uv, wt, psf))
    r_edge = run.geometries["cont"].effective_fov_deg * 1800.0

    # Independent direct visibility sum over all baselines and dumps
    tau_eff = effective_dump_time_s(run)
    x_m, y_m, z_m = baseline_vectors(run.array)
    nat = wt.density.natural
    sd, cd = math.sin(run.center.dec.rad), math.cos(run.center.dec.rad)
    nt = run.n_timesteps
    sweep = run.hour_angle_end_rad - run.hour_angle_start_rad
    h = run.hour_angle_start_rad + (np.arange(nt)[:, None] + 0.5) * (sweep / nt)
    sh, ch = np.sin(h), np.cos(h)
    sc = 1500.0e6 / C_M_S
    u = (sh * x_m + ch * y_m) * sc
    meridian = (ch * x_m - sh * y_m) * sc
    v = -sd * meridian + cd * (z_m * sc)
    w_img = (nat[None, :] * wt.sample_gain(u, v)).ravel()
    nz = w_img > 0.0
    w_nz = w_img[nz]
    u_dot_tau = (OMEGA_E * tau_eff) * meridian.ravel()[nz]
    v_dot_tau = (OMEGA_E * tau_eff * sd) * u.ravel()[nz]
    pa = np.linspace(0.0, math.pi, 36, endpoint=False)
    r_rad = math.radians(r_edge / 3600.0)
    l_pa = r_rad * np.sin(pa)
    m_pa = r_rad * np.cos(pa)
    direct = float(
        np.mean(
            (
                w_nz
                @ np.sinc(u_dot_tau[:, None] * l_pa[None, :] + v_dot_tau[:, None] * m_pa[None, :])
            )
            / np.sum(w_nz)
        )
    )

    got = headline_time_smearing(run, wt, r_edge, psf.maj_arcsec, psf.min_arcsec, psf.pa_deg)
    assert est.smearing["image_edge_cont"][1] == pytest.approx(got, rel=1e-12)
    # Well-filled VLA-A matches direct visibility sum within 1% (validated ~0.15%)
    assert got == pytest.approx(direct, rel=0.01)

    # PA convergence: 36 vs 72 full-circle angles agree to < 1e-9
    model = build_smearing_model(run, wt)
    r_36 = azimuthal_time_retention(
        model, r_edge, psf.maj_arcsec, psf.min_arcsec, psf.pa_deg, n_pa=36
    )
    r_72 = azimuthal_time_retention(
        model, r_edge, psf.maj_arcsec, psf.min_arcsec, psf.pa_deg, n_pa=72
    )
    assert r_36 == pytest.approx(r_72, abs=1e-9)

    # time_retention_at matches exact_2d_boxcar_retention with bandwidth vector set to zero
    east_deg = (r_edge / 3600.0) * np.sin(pa)
    north_deg = (r_edge / 3600.0) * np.cos(pa)
    got_pa = model.time_retention_at(
        east_deg, north_deg, psf.maj_arcsec, beam_min_arcsec=psf.min_arcsec, beam_pa_deg=psf.pa_deg
    )
    ref_pa = np.zeros_like(got_pa)
    for w_k, dl_k, dm_k in model.time_segments_rad(np.deg2rad(east_deg), np.deg2rad(north_deg)):
        u2x, u2y = model._whiten(dl_k, dm_k, psf.maj_arcsec, psf.min_arcsec, psf.pa_deg)
        ref_pa += w_k * exact_2d_boxcar_retention(0.0, 0.0, u2x, u2y)
    np.testing.assert_allclose(got_pa, ref_pa, rtol=1e-12, atol=1e-12)


def test_headline_time_smearing_positive_where_bridle_schwab_clamps_to_zero():
    """e-MERLIN 1420 MHz Dec +50 deg 8 s: new time_peak stays positive where old quadratic hit 0."""
    from skasim_planner.estimate import estimate_observation

    cfg = {
        "telescope": "e-MERLIN",
        "center": "12h00m00.00s +50d00m00.0s",
        "observation": {
            "frequency_mhz": 1420.0,
            "bandwidth_mhz": 25.0,
            "n_channels": 16,
            "observation_time_s": 14400,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/emerlin-sefd.json",
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.36,
                "pixels": 16384,
                "robust": 0.0,
            }
        ],
    }
    est_ska = estimate_observation(cfg, tag="cont", beam_model="skasim", dump_time_s=8.0)
    beam = math.sqrt(est_ska.maj_arcsec * est_ska.min_arcsec)
    r_pb = est_ska.pb_fwhm_deg * 1800.0
    r_edge = 0.36 * 1800.0
    _, old_pb = bridle_schwab_smearing(r_pb, beam, 25.0 / 16.0, 1420.0, dump_s=8.0)
    _, old_edge = bridle_schwab_smearing(r_edge, beam, 25.0 / 16.0, 1420.0, dump_s=8.0)
    assert float(old_pb) == 0.0
    assert float(old_edge) == 0.0
    # New headline model gives ~0.45 at SKASim PB HWHM and ~0.52 at image edge
    assert 0.35 < est_ska.smearing["primary_beam_half_power"][1] < 0.60
    assert 0.40 < est_ska.smearing["image_edge_cont"][1] < 0.65


def test_headline_time_smearing_circumpolar_small_loss_matches_bridle_schwab():
    """In the circumpolar small-loss limit, azimuthal_time_retention agrees with Bridle & Schwab."""
    from skasim_planner.estimate.smearing import (
        SmearingModel,
        azimuthal_time_retention,
        headline_time_smearing,
    )

    # 1. Exact circumpolar model (|sin dec| = 1, a_uu = 0, a_uv = -1, res2 = 0) with circular PSF
    theta = 2.0
    tau_s = 2.0
    r_arcsec = 300.0
    circ_model = SmearingModel(
        frac_bw=0.0,
        d_ha_rad=OMEGA_E * tau_s,
        sin_dec=1.0,
        a_uu=0.0,
        a_uv=-1.0,
        channel_width_mhz=0.1,
        eff_freq_mhz=1400.0,
        dump_time_s=tau_s,
    )
    got_exact = azimuthal_time_retention(circ_model, r_arcsec, theta, theta, 0.0)
    _, bs_quad = bridle_schwab_smearing(r_arcsec, theta, 0.1, 1400.0, dump_s=tau_s)
    # 1 - (ln 2 / 3) * OMEGA_E^2 = 1 - 1.2286e-9 vs Bridle & Schwab's rounded 1.22e-9
    assert got_exact == pytest.approx(float(bs_quad), abs=5e-5)
    assert (1.0 - got_exact) == pytest.approx(1.0 - float(bs_quad), rel=0.02)

    # 2. Real SKA-MID array at the South Celestial Pole (Dec = -89.95 deg): a 12 h track gives a
    # round PSF, and the radius is chosen for a 2% Bridle & Schwab loss (a non-vacuous check).
    cfg_scp = {
        "telescope": "SKA-MID-AA0.5",
        "center": "00h00m00.00s -89d57m00.0s",
        "observation": {
            "frequency_mhz": 1400.0,
            "bandwidth_mhz": 20.0,
            "n_channels": 8,
            "observation_time_s": 43200,
        },
        "noise_injection": {"enabled": False},
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.5,
                "pixels": 1024,
                "robust": 0.0,
            }
        ],
    }
    tau_scp = 8.0
    run_scp = resolve_run(cfg_scp, dump_time_s=tau_scp)
    uv_scp = compute_uv_samples(run_scp)
    wt_scp = compute_weights(run_scp, uv_scp, "cont")
    psf_scp = compute_psf(run_scp, uv_scp, wt_scp)
    assert psf_scp.maj_arcsec / psf_scp.min_arcsec < 1.05
    beam_scp = math.sqrt(psf_scp.maj_arcsec * psf_scp.min_arcsec)
    r_loss = math.sqrt(0.02 / 1.22e-9) * beam_scp / tau_scp
    got_scp = headline_time_smearing(
        run_scp, wt_scp, r_loss, psf_scp.maj_arcsec, psf_scp.min_arcsec, psf_scp.pa_deg
    )
    _, bs_scp = bridle_schwab_smearing(r_loss, beam_scp, 2.5, 1400.0, dump_s=tau_scp)
    assert 0.01 < 1.0 - float(bs_scp) < 0.03
    assert (1.0 - got_scp) == pytest.approx(1.0 - float(bs_scp), rel=0.05)


@pytest.mark.parametrize("sigmas", [(0.26, 0.26), (0.0, 0.55), (0.0, 1.27)])
def test_blurred_points_nufft_matches_the_direct_sum(sigmas):
    """Resolved sources: a few transforms at fixed widths instead of one sum per sub-point."""
    from skasim_planner.estimate.smearing import _gaussian_nufft_rfft

    rng = np.random.default_rng(3)
    n, size = 256, 2000
    x, y = rng.uniform(0, n, (2, size)).astype(np.float32)
    flux = rng.exponential(1.0, size).astype(np.float32)
    sigma = rng.uniform(*sigmas, size)
    ky, kx = np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[:, None]
    blur = 2 * np.pi**2 * sigma**2
    direct = (np.exp(-2j * np.pi * ky * y - blur * ky**2) * flux) @ (
        np.exp(-2j * np.pi * kx * x - blur * kx**2).T
    )
    fast = _gaussian_nufft_rfft(n, x, y, flux, sigma)
    assert np.linalg.norm(fast - direct) < 4e-4 * np.linalg.norm(direct)
    assert np.abs(fast - direct).max() < 1e-4 * flux.sum()


def test_smeared_sources_are_transformed_once(monkeypatch):
    from skasim_planner.estimate import residuals

    calls = []

    def count(n, *args, **kwargs):
        calls.append(n)
        return np.zeros((n, n // 2 + 1), np.complex64)

    monkeypatch.setattr(residuals, "compact_spectrum_anisotropic", count)
    monkeypatch.setattr(residuals, "_COMPACT_CACHE", residuals._BoundedCache(2**20))
    arrays = [np.full(3, float(i)) for i in range(10)]
    segments = [(1.0, np.zeros(3), np.zeros(3))]
    residuals._cached_compact_spectrum(16, *arrays, segments)
    residuals._cached_compact_spectrum(16, *arrays, segments)
    assert calls == [16]
    residuals._cached_compact_spectrum(32, *arrays, segments)
    arrays[2] = arrays[2] * 1.5
    residuals._cached_compact_spectrum(16, *arrays, segments)
    assert calls == [16, 32, 16]
