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
    """M5: -weight briggs R (also |R| > 2) applies; what SKASim does not run is refused aloud."""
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

    # -weight briggs 5 is natural weighting
    est_nat = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight briggs 5"})
    expected_nat_pen = 1.0 / math.sqrt(1.0 - est_nat.dropped_fraction)
    assert est_nat.weighting_factor == pytest.approx(expected_nat_pen, rel=1e-6)

    # -weight briggs -5 is uniform weighting, g = 1/W
    est_uni = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight briggs -5"})
    est_limit = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight briggs -150"})
    assert est_uni.weighting_factor == pytest.approx(est_limit.weighting_factor, rel=1e-6)
    assert est_uni.weighting_factor > est_rm1_direct.weighting_factor
    assert est_uni.weighting_factor == pytest.approx(est_rm3.weighting_factor, rel=5e-3)

    # SKASim always runs -weight briggs <robust>: other weightings change nothing, and say so
    for spec in ("natural", "uniform", "briggsabs -0.5"):
        est = estimate_observation(cfg, tag="cont", extra_flags={"cont": f"-weight {spec}"})
        assert "unsupported_wsclean_weight" in [c.code for c in est.checks]
        assert est.weighting_factor == pytest.approx(est_r0.weighting_factor, rel=1e-9)

    est_bad = estimate_observation(cfg, tag="cont", extra_flags={"cont": "-weight briggs nope"})
    assert "invalid_wsclean_flag" in [c.code for c in est_bad.checks]


def test_m2_uv_cuts_and_taper_in_true_channel_wavelengths():
    """M2: uv cuts and Gaussian taper apply at true channel wavelengths, not rescaled density uv."""
    import numpy as np

    from skasim_planner.estimate.psf import grid_visibilities
    from skasim_planner.estimate.uv import ARCSEC, compute_uv_samples, uv_chunks
    from skasim_planner.estimate.weighting import compute_weights
    from skasim_planner.skasim_adapter import resolve_run

    # 1. UV cuts at 55 MHz (nearest density subband 80 MHz, ratio = 1.4545)
    cfg_cut = {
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
                "pixels": 2048,
                "robust": 5.0,
                "wsclean_command": "wsclean -minuv-l 1000 -maxuv-l 10000",
            }
        ],
    }
    run_cut = resolve_run(cfg_cut)
    wt_cut = compute_weights(run_cut, compute_uv_samples(run_cut), "cube")
    f_ch0 = float(run_cut.channel_frequencies_mhz[0])
    f_sub0 = float(wt_cut.density.frequencies_mhz[0])  # the frequency of the gain table
    ratio0 = f_sub0 / f_ch0
    lim = ARCSEC / (2.0 * run_cut.geometries["cube"].effective_cell_size_arcsec)
    expected_sw = 0.0
    for _, u0, v0 in uv_chunks(run_cut, run_cut.n_timesteps, [f_ch0]):
        q0 = np.hypot(u0, v0)
        valid = (np.abs(u0) < lim) & (np.abs(v0) < lim) & (q0 >= 1000.0) & (q0 <= 10000.0)
        nat = np.broadcast_to(wt_cut.density.natural, q0.shape)
        expected_sw += float(2.0 * nat[valid].sum())
    _, u_first, v_first = next(uv_chunks(run_cut, run_cut.n_timesteps, [f_ch0]))
    q_first = np.hypot(u_first, v_first)
    g_first = wt_cut.sample_gain(u_first, v_first, density_scale=ratio0)
    assert int(np.count_nonzero((q_first < 1000.0) & (g_first > 0))) == 0
    assert int(np.count_nonzero((q_first > 10000.0) & (g_first > 0))) == 0
    in_first = (
        (np.abs(u_first) < lim)
        & (np.abs(v_first) < lim)
        & (q_first >= 1000.0)
        & (q_first <= 10000.0)
    )
    assert int(np.count_nonzero(in_first & (g_first == 0))) == 0
    _, sw, _, _, _ = grid_visibilities(
        run_cut,
        wt_cut,
        256,
        np.deg2rad(4.0 / 256),
        "nearest",
        False,
        frequencies_mhz=[f_ch0],
        n_dumps=run_cut.n_timesteps,
        rescale_gain=True,
    )
    assert sw == pytest.approx(expected_sw, rel=1e-3)

    # 2. Gaussian taper at 55 MHz (natural R=5): total weighted sum matches true 55 MHz taper
    cfg_tap = {
        **cfg_cut,
        "imaging": [
            {
                "tag": "cube",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "fov_deg": 4.0,
                "pixels": 2048,
                "robust": 5.0,
                "wsclean_command": "wsclean -taper-gaussian 60asec",
            }
        ],
    }
    run_tap = resolve_run(cfg_tap)
    wt_tap = compute_weights(run_tap, compute_uv_samples(run_tap), "cube")
    alpha = (np.pi * 60.0 / ARCSEC) ** 2 / (4.0 * np.log(2.0))
    expected_sw_tap = 0.0
    for _, u0, v0 in uv_chunks(run_tap, run_tap.n_timesteps, [f_ch0]):
        q0 = np.hypot(u0, v0)
        inside_tap = (np.abs(u0) < lim) & (np.abs(v0) < lim)
        nat = np.broadcast_to(wt_tap.density.natural, q0.shape)
        expected_sw_tap += float(
            2.0 * np.sum(nat[inside_tap] * np.exp(-alpha * (q0[inside_tap] ** 2)))
        )
    _, sw_tap, _, _, _ = grid_visibilities(
        run_tap,
        wt_tap,
        256,
        np.deg2rad(4.0 / 256),
        "nearest",
        False,
        frequencies_mhz=[f_ch0],
        n_dumps=run_tap.n_timesteps,
        rescale_gain=True,
    )
    assert sw_tap == pytest.approx(expected_sw_tap, rel=2e-3)


def test_f08_briggs_uv_cut_order_and_snapshot_subbands():
    """F-08: UV cuts apply after FinishGridding; narrowband snapshots use multiple subbands."""
    import numpy as np

    from skasim_planner.estimate.uv import ARCSEC, compute_uv_samples, uv_chunks, uv_subband_freqs
    from skasim_planner.estimate.weighting import compute_weights, visibility_natural_weights
    from skasim_planner.skasim_adapter import resolve_run

    # (a) WSClean FinishGridding() then SetMinUVRange(3000) reference comparison
    cfg_cut = _mid_config(
        observation={"observation_time_s": 900},
        imaging=[
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.7,
                "pixels": 2048,
                "robust": 0.0,
                "wsclean_command": "wsclean -minuv-l 3000",
            }
        ],
    )
    run_cut = resolve_run(cfg_cut)
    uv_cut = compute_uv_samples(run_cut)
    wt_cut = compute_weights(run_cut, uv_cut, "cont", exact=True)

    # Independent WSClean-order reference on the same density grid
    n = len(wt_cut.density.grid)
    du = wt_cut.density.du
    nat = visibility_natural_weights(run_cut.array, run_cut.sefd, "inject")
    fr = uv_subband_freqs(run_cut)
    ref_grid = np.zeros((n, n), dtype=np.float64)
    for _, u, v in uv_chunks(run_cut, wt_cut.density.n_timesteps, fr):
        x = (u / du + (n // 2 + 0.5)).astype(np.intp)
        y = (v / du + (n // 2 + 0.5)).astype(np.intp)
        ins = (x > 0) & (x < n) & (y > 0) & (y < n)
        w = np.broadcast_to(nat, u.shape)
        np.add.at(ref_grid.ravel(), y[ins] * n + x[ins], w[ins])
    ref_grid[1:, 1:] += ref_grid[:0:-1, :0:-1].copy()
    ry, rx = np.nonzero(ref_grid)
    rw = ref_grid[ry, rx]
    # FinishGridding() BEFORE SetMinUVRange(3000)
    f2_ref = (5.0**2) * rw.sum() / np.sum(rw * rw)
    g_ref = 1.0 / (1.0 + rw * f2_ref)
    half = n // 2
    r2_cell = ((rx - half) ** 2 + (ry - half) ** 2) * (du * du)
    g_ref = np.where(r2_cell >= 3000.0**2, g_ref, 0.0)
    tot_all = 2.0 * nat.sum() * wt_cut.density.n_timesteps * len(fr)
    pen_ref = float(np.sqrt(tot_all * np.sum(rw * g_ref * g_ref)) / np.sum(rw * g_ref))
    assert wt_cut.penalty == pytest.approx(pen_ref, rel=1e-2)

    # (b) Narrowband (B/nu = 1.79% <= 2%) 48 s snapshot must not collapse to nf=1 in density grid
    cfg_snap = _mid_config(observation={"observation_time_s": 48, "n_channels": 500})
    run_snap = resolve_run(cfg_snap)
    wt_snap = compute_weights(run_snap, compute_uv_samples(run_snap), "cont")
    assert wt_snap.density.frequencies_mhz is not None
    assert len(wt_snap.density.frequencies_mhz) == 5
    assert wt_snap.penalty > 1.38

    # 4 h narrowband track still stays nf=1
    run_4h = resolve_run(_mid_config(observation={"observation_time_s": 14400, "n_channels": 500}))
    wt_4h = compute_weights(run_4h, compute_uv_samples(run_4h), "cont")
    assert wt_4h.density.frequencies_mhz is not None
    assert len(wt_4h.density.frequencies_mhz) == 1
    _ = ARCSEC


def test_f01_elongated_ew_psf_no_aliasing():
    """F-01: ATCA:6a 60 s E-W PSF must not alias long baselines into a bloated minor axis."""
    import numpy as np

    from skasim_planner.estimate.psf import compute_psf
    from skasim_planner.estimate.uv import ARCSEC, compute_uv_samples, uv_chunks
    from skasim_planner.estimate.weighting import compute_weights
    from skasim_planner.skasim_adapter import resolve_run

    cfg = {
        "telescope": "ATCA",
        "telescope_version": "6a",
        "center": "12h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 1400.0,
            "bandwidth_mhz": 8.0,
            "n_channels": 4,
            "observation_time_s": 60,
        },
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
    run = resolve_run(cfg)
    uv = compute_uv_samples(run)
    wt = compute_weights(run, uv, "cont", exact=True)
    psf = compute_psf(run, uv, wt, exact=True)

    # Compute exact unaliased 1-D E-W (phi = 90 deg) half-power width directly from visibilities
    us, ws = [], []
    for _, u, v in uv_chunks(run, run.n_timesteps, wt.density.frequencies_mhz):
        w = wt.density.natural * wt.sample_gain(u, v)
        m = w > 0
        us.append(np.abs(u[m]))
        ws.append(w[m])
    u_ew = np.concatenate(us)
    w_ew = np.concatenate(ws)
    sw = float(w_ew.sum())
    # Bisect P_EW(r) = 0.5 on [0, 1 / u_ew.max()]
    lo, hi = 0.0, 1.0 / float(u_ew.max())
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if float(np.dot(np.cos(2.0 * np.pi * mid * u_ew), w_ew) / sw) > 0.5:
            lo = mid
        else:
            hi = mid
    exact_ew_fwhm = 2.0 * 0.5 * (lo + hi) * ARCSEC

    assert psf.min_arcsec < 20.0
    assert psf.min_arcsec == pytest.approx(exact_ew_fwhm, rel=0.05)
    assert psf.maj_arcsec > 1000.0
    assert psf.image.shape == (512, 512)
    # Display PSF grid must not alias E-W baselines modulo grid Nyquist
    assert ARCSEC / (2.0 * psf.cell_arcsec) >= float(u_ew.max())


def test_f03_oskar_noise_rms_ramp_discrete_and_per_channel():
    """F-03: OSKAR noise_rms_start..end uses r[j]=a+j(b-a)/n and channel j in channel_rms."""
    # n_channels=1: OSKAR sets r[0] = start regardless of end
    cfg1 = _mid_config(
        observation={"n_channels": 1, "observation_time_s": 48},
        noise_injection={"enabled": False},
        noise_rms_start=1.0,
        noise_rms_end=3.0,
    )
    est1_ramp = estimate_observation(cfg1, tag="cont")
    est1_flat = estimate_observation({**cfg1, "noise_rms_end": 1.0}, tag="cont")
    assert est1_ramp.natural_rms_jy == pytest.approx(est1_flat.natural_rms_jy, rel=1e-12)

    # n_channels=2, start=1, end=3 -> r = [1.0, 2.0]
    cfg2 = _mid_config(
        observation={"n_channels": 2, "observation_time_s": 48},
        noise_injection={"enabled": False},
        noise_rms_start=1.0,
        noise_rms_end=3.0,
    )
    est2_ch0 = estimate_observation(cfg2, tag="cont", channel=0)
    est2_ch1 = estimate_observation(cfg2, tag="cont", channel=1)
    assert est2_ch1.channel_rms_jy / est2_ch0.channel_rms_jy == pytest.approx(2.0, rel=1e-6)
    # Continuum natural RMS matches sqrt(mean([1^2, 2^2]) / (2 * nb * nt * 2))
    nb = 144 * 143 // 2
    nt = est2_ch0.n_timesteps
    expected_nat = math.sqrt(2.5 / (2 * nb * nt * 2))
    assert est2_ch0.natural_rms_jy == pytest.approx(expected_nat, rel=1e-6)

    # n_channels=10: channel 9 / channel 0 scales as r[9]/r[0] = (1 + 9*0.2) / 1.0 = 2.8
    cfg10 = _mid_config(
        observation={"n_channels": 10, "observation_time_s": 48},
        noise_injection={"enabled": False},
        noise_rms_start=1.0,
        noise_rms_end=3.0,
    )
    e0 = estimate_observation(cfg10, tag="cont", channel=0)
    e9 = estimate_observation(cfg10, tag="cont", channel=9)
    assert e9.channel_rms_jy / e0.channel_rms_jy == pytest.approx(2.8, rel=1e-6)


def test_f04_heterogeneous_oskar_dirty_unweighted():
    """F-04: heterogeneous oskar-dirty passes are unweighted in noise and PSF."""
    import numpy as np

    from skasim_planner.registry import get_array, station_sefds

    # 1. e-MERLIN 1500 MHz (Lovell 40 Jy + outstations 175-450 Jy), zero Nyquist drop
    cfg_em = {
        "telescope": "e-MERLIN",
        "center": "10h00m00.00s +40d00m00.0s",
        "observation": {
            "frequency_mhz": 1500.0,
            "bandwidth_mhz": 100.0,
            "n_channels": 8,
            "observation_time_s": 3600,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/emerlin-sefd.json",
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "dirty",
                "imager": "oskar-dirty",
                "spectral_mode": "continuum",
                "fov_deg": 0.01,
                "pixels": 2048,
                "robust": 0.0,
            }
        ],
    }
    est_em = estimate_observation(cfg_em, tag="dirty")
    assert est_em.dropped_fraction == 0.0
    sefds = station_sefds(get_array("e-MERLIN"), 1500.0).value
    i, j = np.triu_indices(len(sefds), 1)
    sij = sefds[i] * sefds[j]
    expected_ratio = float(np.sqrt(np.mean(sij) * np.mean(1.0 / sij)))
    assert expected_ratio == pytest.approx(1.6532, rel=1e-3)
    assert est_em.continuum_rms_jy / est_em.natural_rms_jy == pytest.approx(
        expected_ratio, rel=1e-3
    )

    # PSF must match unweighted (homogeneous noise_rms_start) oskar-dirty, not 1/(Si*Sj)-weighted
    cfg_em_unw = {
        **cfg_em,
        "noise_injection": {"enabled": False},
        "noise_rms_start": 1.0,
    }
    est_em_unw = estimate_observation(cfg_em_unw, tag="dirty")
    assert est_em.maj_arcsec == pytest.approx(est_em_unw.maj_arcsec, rel=1e-4)
    assert est_em.min_arcsec == pytest.approx(est_em_unw.min_arcsec, rel=1e-4)

    # 2. SKA-MID AA* Band 2 oskar-dirty (303.85 Jy SKA + 461.23 Jy MeerKAT -> ~1.0433x)
    cfg_mid = _mid_config(
        observation={"observation_time_s": 3600, "bandwidth_mhz": 100.0},
        imaging=[
            {
                "tag": "dirty",
                "imager": "oskar-dirty",
                "spectral_mode": "continuum",
                "fov_deg": 0.1,
                "pixels": 4096,
                "robust": 0.0,
            }
        ],
    )
    est_mid = estimate_observation(cfg_mid, tag="dirty")
    assert est_mid.dropped_fraction == 0.0
    assert est_mid.continuum_rms_jy / est_mid.natural_rms_jy == pytest.approx(1.0433, rel=2e-3)


def test_f05_resolve_sefds_honours_bundled_sefd_file():
    """F-05: _resolve_sefds honours bundled noise_injection.sefd_file when station counts match."""
    from skasim_planner.skasim_adapter import resolve_run

    cfg_mismatch = _mid_config(
        observation={"observation_time_s": 48},
        noise_injection={
            "enabled": True,
            "sefd_file": "data/sefd/ska-mid-aastar-band1-sefd.json",
            "eta_c": 0.88,
        },
    )
    run = resolve_run(cfg_mismatch)
    assert run.sefd is not None
    assert float(run.sefd.value.min()) == pytest.approx(538.2269, rel=1e-4)
    assert "sefd_band_mismatch" in [c.code for c in run.checks]
    est = estimate_observation(run, tag="cont")
    assert est.natural_rms_jy == pytest.approx(92.36e-6, rel=2e-3)

    # SKA-LOW with braun2019_anchored still intentionally overrides flat LOW_SEFD_FILE
    cfg_low = {
        "telescope": "SKA-LOW-AAstar",
        "telescope_version": "ska-ost-array-config-2.3.1",
        "center": "10h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 200.0,
            "bandwidth_mhz": 300.0,
            "n_channels": 8,
            "observation_time_s": 14400,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json",
            "eta_c": 0.88,
        },
        "imaging": [{"tag": "cont", "imager": "wsclean", "fov_deg": 4.0, "pixels": 4096}],
    }
    run_low = resolve_run(cfg_low, low_model="braun2019_anchored")
    assert run_low.sefd is not None
    assert float(run_low.sefd.value[0]) == pytest.approx(5790.88, rel=1e-3)
    assert "low_flat_noise" in [c.code for c in run_low.checks]


def test_f07_explicit_channels_out_in_cube_mode():
    """F-07: explicit channels_out < n_channels in cube mode scales channel_rms and FITS cube."""
    import io

    from astropy.io import fits

    from skasim_planner.estimate import _details, _sensitivity
    from skasim_planner.estimate.preview import render_sky_preview_fits

    cfg = _mid_config(
        imaging=[
            {
                "tag": "cube",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "channels_out": 2,
                "fov_deg": 0.7,
                "pixels": 1024,
                "robust": 5.0,
            }
        ]
    )
    est = estimate_observation(cfg, tag="cube")
    assert est.channel_rms_jy == pytest.approx(est.continuum_rms_jy * math.sqrt(2.0), rel=1e-6)

    # Also via -channels-out in extra_flags
    cfg_ef = _mid_config(
        imaging=[
            {
                "tag": "cube",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "fov_deg": 0.7,
                "pixels": 1024,
                "robust": 5.0,
            }
        ]
    )
    est_ef = estimate_observation(cfg_ef, tag="cube", extra_flags={"cube": "-channels-out 2"})
    assert est_ef.channel_rms_jy == pytest.approx(est.channel_rms_jy, rel=1e-6)

    # 3-D FITS export has 2 planes, CDELT3 = 12.5 MHz, and BEAMS with NCHAN = 2
    run, tag, wt, psf = _details(cfg, "cube", "nearest", False, {})
    _, cont_rms, chan_rms = _sensitivity(run, wt, tag=tag)
    raw, is_cube, n_out = render_sky_preview_fits(
        run, tag, psf, wt, cont_rms, channel_rms_jy=chan_rms, size=64, view="restored", seed=1
    )
    assert is_cube is True
    assert n_out == 2
    with fits.open(io.BytesIO(raw)) as hdul:
        assert hdul[0].data.shape == (2, 64, 64)
        assert hdul[0].header["CDELT3"] == pytest.approx(12.5e6, rel=1e-6)
        assert hdul["BEAMS"].header["NCHAN"] == 2
        assert len(hdul["BEAMS"].data) == 2


def test_f13_oskar_effective_dump_interval_in_smearing():
    """F-13: OSKAR dump interval is T / N_t in headline and realistic smearing."""
    from dataclasses import replace

    from skasim_planner.estimate.psf import compute_psf
    from skasim_planner.estimate.smearing import (
        azimuthal_time_retention,
        build_smearing_model,
        headline_time_smearing,
    )
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights
    from skasim_planner.skasim_adapter import resolve_run

    # Case 1: T = 2 s < dump_time_s = 8 s -> N_t = 1 -> effective dump interval is 2 s, not 8 s
    cfg_2s = _mid_config(observation={"observation_time_s": 2})
    run_2s = resolve_run(cfg_2s)
    uv_2s = compute_uv_samples(run_2s)
    wt_2s = compute_weights(run_2s, uv_2s, "cont")
    psf_2s = compute_psf(run_2s, uv_2s, wt_2s)
    est_2s = estimate_observation(run_2s, tag="cont", precomputed=(uv_2s, wt_2s, psf_2s))
    r_edge = 0.7 * 1800.0
    exp_2s = headline_time_smearing(
        run_2s, wt_2s, r_edge, psf_2s.maj_arcsec, psf_2s.min_arcsec, psf_2s.pa_deg
    )
    sm_2s = build_smearing_model(run_2s, wt_2s)
    assert sm_2s.dump_time_s == pytest.approx(2.0)
    wrong_8s = azimuthal_time_retention(
        replace(sm_2s, d_ha_rad=sm_2s.d_ha_rad * 4.0, dump_time_s=8.0),
        r_edge,
        psf_2s.maj_arcsec,
        psf_2s.min_arcsec,
        psf_2s.pa_deg,
    )
    got_t = est_2s.smearing["image_edge_cont"][1]
    assert got_t == pytest.approx(exp_2s, rel=1e-9)
    assert abs(1.0 - got_t) < abs(1.0 - wrong_8s) / 10.0

    # Case 2: non-multiple T = 600 s, dump_time_s = 400 s -> N_t = 1 -> tau_eff = 600 s
    run_600 = resolve_run(_mid_config(observation={"observation_time_s": 600}), dump_time_s=400.0)
    wt_600 = compute_weights(run_600, compute_uv_samples(run_600), "cont")
    sm_600 = build_smearing_model(run_600, wt_600)
    assert sm_600.dump_time_s == pytest.approx(600.0)


def test_h4_model_detectability_edge_cases():
    """H4(a-d): cube on continuum pass, non-I Stokes, Jy/pixel vs Jy/beam, negative-only cube."""
    from dataclasses import replace
    from types import SimpleNamespace

    import numpy as np
    from astropy.wcs import WCS

    from skasim_planner.estimate import _details
    from skasim_planner.estimate.smearing import model_detectability
    from skasim_planner.models.schemas import CatalogSource, SkyModelDescriptor

    cfg = _mid_config(observation={"observation_time_s": 64, "n_channels": 8})
    run, _, _, psf = _details(cfg, "cont", "nearest", False, {})

    wcs_f = WCS(naxis=2)
    wcs_f.wcs.crval = [150.0, -30.0]
    wcs_f.wcs.crpix = [33.0, 33.0]
    wcs_f.wcs.cdelt = [-0.1 / 3600.0, 0.1 / 3600.0]
    wcs_f.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    f_arr = run.channel_frequencies_mhz * 1e6
    df_hz = float(f_arr[1] - f_arr[0])
    edges_hz = np.r_[f_arr - df_hz / 2.0, f_arr[-1] + df_hz / 2.0]
    im_cube = np.zeros((8, 65, 65), dtype=np.float32)
    im_cube[0, 32, 32] = 1.0  # 1 Jy in channel 0 only -> MFS continuum average = 0.125 Jy
    cube_mod = SkyModelDescriptor(
        "spectral_cube",
        "line",
        data=im_cube,
        wcs=wcs_f,
        bunit="Jy/pixel",
        frequencies_hz=f_arr,
        frequency_edges_hz=edges_hz,
    )

    # (a) Cube on continuum pass uses continuum_rms and band-averaged MFS peak
    det_a = model_detectability(cube_mod, run, "cont", psf, 100.0, 0.01, 0.01 * math.sqrt(8.0))
    assert det_a.apparent_flux_jy == pytest.approx(0.125, rel=1e-3)
    assert det_a.peak_jy_per_beam == pytest.approx(0.125, rel=1e-2)
    assert det_a.peak_snr == pytest.approx(12.5, rel=1e-2)

    # (b) Non-I Stokes (-pol Q): Stokes-I map -> 0 flux; polarised catalogue -> Q flux
    map_i = SkyModelDescriptor("static_stokes_maps", "stokes_i", data=im_cube[0], wcs=wcs_f)
    run_q = replace(run, extra_flags={"cont": "-pol Q"})
    det_b_map = model_detectability(map_i, run_q, "cont", psf, 100.0, 0.01, 0.028)
    assert det_b_map.apparent_flux_jy == 0.0
    assert det_b_map.peak_jy_per_beam == 0.0

    src_pol = CatalogSource(
        ra=150.0,
        dec=-30.0,
        I=10.0,
        Q=0.5,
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
    cat_pol = SkyModelDescriptor("component_sky_model", "pol_cat", sources=(src_pol,))
    det_b_cat = model_detectability(cat_pol, run_q, "cont", psf, 100.0, 0.01, 0.028)
    assert det_b_cat.apparent_flux_jy == pytest.approx(0.5, rel=1e-4)
    assert det_b_cat.peak_jy_per_beam == pytest.approx(0.5, rel=1e-4)

    # (c) Jy/pixel vs Jy/beam when beam_solid_px <= 1 (10" sheet with 1" beam; continuous at 1.0)
    psf_1as = SimpleNamespace(maj_arcsec=1.0, min_arcsec=1.0, pa_deg=0.0)
    peaks_c = {}
    for cell_as in (1.06, 1.07, 10.0):
        wc = WCS(naxis=2)
        wc.wcs.crval = [150.0, -30.0]
        wc.wcs.crpix = [33.0, 33.0]
        wc.wcs.cdelt = [-cell_as / 3600.0, cell_as / 3600.0]
        wc.wcs.ctype = ["RA---SIN", "DEC--SIN"]
        sheet = SkyModelDescriptor(
            "static_stokes_maps", "sheet", data=np.ones((65, 65), dtype=np.float32), wcs=wc
        )
        peaks_c[cell_as] = model_detectability(
            sheet, run, "cont", psf_1as, 1e4, 1.0, 1.0
        ).peak_jy_per_beam
    true_10 = math.pi / (4.0 * math.log(2.0) * 100.0)
    assert peaks_c[10.0] == pytest.approx(true_10, rel=1e-3)
    assert abs(peaks_c[1.06] - peaks_c[1.07]) / peaks_c[1.06] < 0.03

    # (d) Negative-only (absorption) cube detects peak magnitude & non-zero apparent flux
    cube_neg = replace(cube_mod, data=-im_cube)
    run_cube = replace(run, spectral_modes={"cont": "cube"})
    det_d = model_detectability(cube_neg, run_cube, "cont", psf, 100.0, 0.01, 0.028)
    assert det_d.apparent_flux_jy == pytest.approx(-1.0, rel=1e-3)
    assert det_d.peak_jy_per_beam == pytest.approx(1.0, rel=1e-2)
    assert det_d.peak_snr == pytest.approx(1.0 / 0.028, rel=1e-2)


def test_m4_consistent_noise_f_grid_between_2d_preview_and_fits_cube():
    """M4: wideband single-channel restored preview and FITS cube plane use consistent f_grid."""
    import io

    import numpy as np
    from astropy.io import fits

    from skasim_planner.estimate import _details, _sensitivity
    from skasim_planner.estimate.preview import render_sky_preview, render_sky_preview_fits

    cfg = {
        "telescope": "SKA-LOW-AAstar",
        "telescope_version": "ska-ost-array-config-2.3.1",
        "center": "10h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 200.0,
            "bandwidth_mhz": 300.0,
            "n_channels": 12,
            "observation_time_s": 600,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json",
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "cube",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "fov_deg": 4.0,
                "pixels": 1024,
                "robust": 0.0,
            }
        ],
    }
    run, tag, wt, psf = _details(cfg, "cube", "nearest", False, {})
    _, cont_rms, ch0_rms = _sensitivity(run, wt, channel=0, tag=tag)
    # Channel 0 is at 62.5 MHz (far from 80 MHz subband). Both use seed=1 (same white noise).
    prev_2d = render_sky_preview(
        run,
        tag,
        psf,
        wt,
        cont_rms,
        channel_rms_jy=ch0_rms,
        size=64,
        view="restored",
        channel=0,
        noise=True,
        seed=1,
        models=(),
    )
    raw, is_cube, _ = render_sky_preview_fits(
        run,
        tag,
        psf,
        wt,
        cont_rms,
        size=64,
        view="restored",
        noise=True,
        seed=1,
        models=(),
    )
    assert is_cube is True
    with fits.open(io.BytesIO(raw)) as hdul:
        plane0 = hdul[0].data[0][::-1, :]
    img_2d = np.asarray(prev_2d.image, dtype=np.float64)
    img_3d = np.asarray(plane0, dtype=np.float64)
    rel_diff = float(np.linalg.norm(img_2d - img_3d) / np.linalg.norm(img_2d))
    assert rel_diff < 1e-4


def test_h3_tapered_channel_psf_and_beams_scaling():
    """H3: tapered single-channel preview/BEAMS refit per channel; untapered keeps nu_bar/nu."""
    import io

    from astropy.io import fits

    from skasim_planner.estimate import _details, _sensitivity
    from skasim_planner.estimate.preview import render_sky_preview, render_sky_preview_fits

    cfg = {
        "telescope": "SKA-LOW-AAstar",
        "telescope_version": "ska-ost-array-config-2.3.1",
        "center": "10h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 200.0,
            "bandwidth_mhz": 288.0,
            "n_channels": 12,
            "observation_time_s": 600,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json",
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "cube",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "fov_deg": 4.0,
                "pixels": 1024,
                "robust": 0.0,
            }
        ],
    }
    extra = {"cube": "-taper-gaussian 60asec"}
    run, tag, wt, psf = _details(cfg, "cube", "kaiser_bessel", False, {"extra_flags": extra})
    _, cont_rms, _ = _sensitivity(run, wt, tag=tag)

    # Reference single-channel tapered PSFs at ch 0 (68 MHz), ch 6 (212 MHz), ch 11 (332 MHz)
    ref_beams = {}
    for ch in (0, 6, 11):
        fc = float(run.channel_frequencies_mhz[ch])
        cfg_1 = {
            **cfg,
            "observation": {
                **cfg["observation"],
                "frequency_mhz": fc,
                "bandwidth_mhz": 24.0,
                "n_channels": 1,
            },
        }
        _, _, _, p1 = _details(cfg_1, "cube", "kaiser_bessel", False, {"extra_flags": extra})
        ref_beams[ch] = (p1.maj_arcsec, p1.min_arcsec, p1.pa_deg)

    p0 = render_sky_preview(
        run, tag, psf, wt, cont_rms, size=32, view="restored", channel=0, noise=False, models=()
    )
    p11 = render_sky_preview(
        run, tag, psf, wt, cont_rms, size=32, view="restored", channel=11, noise=False, models=()
    )
    assert p0.beam_maj_arcsec == pytest.approx(ref_beams[0][0], rel=0.05)
    assert p0.beam_min_arcsec == pytest.approx(ref_beams[0][1], rel=0.05)
    assert p11.beam_maj_arcsec == pytest.approx(ref_beams[11][0], rel=0.05)
    assert p11.beam_min_arcsec == pytest.approx(ref_beams[11][1], rel=0.05)
    assert p11.beam_min_arcsec > 60.0  # must never shrink below the 60" taper

    raw, is_cube, _ = render_sky_preview_fits(
        run, tag, psf, wt, cont_rms, size=32, view="restored", noise=False, models=()
    )
    assert is_cube is True
    with fits.open(io.BytesIO(raw)) as hdul:
        beams = hdul["BEAMS"].data
        assert float(beams["BMAJ"][0]) == pytest.approx(p0.beam_maj_arcsec, rel=1e-3)
        assert float(beams["BMIN"][0]) == pytest.approx(p0.beam_min_arcsec, rel=1e-3)
        assert float(beams["BMAJ"][11]) == pytest.approx(p11.beam_maj_arcsec, rel=1e-3)
        assert float(beams["BMIN"][11]) == pytest.approx(p11.beam_min_arcsec, rel=1e-3)
        assert float(beams["BMAJ"][6]) == pytest.approx(ref_beams[6][0], rel=0.05)
        assert float(beams["BMIN"][6]) == pytest.approx(ref_beams[6][1], rel=0.05)

    # Untapered cube MUST retain exact mean_freq / f_ch scaling and fixed PA.
    run_u, tag_u, wt_u, psf_u = _details(cfg, "cube", "kaiser_bessel", False, {})
    _, cont_u, _ = _sensitivity(run_u, wt_u, tag=tag_u)
    pu0 = render_sky_preview(
        run_u,
        tag_u,
        psf_u,
        wt_u,
        cont_u,
        size=32,
        view="restored",
        channel=0,
        noise=False,
        models=(),
    )
    scale0 = float(run_u.channel_frequencies_mhz.mean() / run_u.channel_frequencies_mhz[0])
    assert pu0.beam_maj_arcsec == pytest.approx(psf_u.maj_arcsec * scale0, rel=1e-6)
    assert pu0.beam_min_arcsec == pytest.approx(psf_u.min_arcsec * scale0, rel=1e-6)
    assert pu0.beam_pa_deg == pytest.approx(psf_u.pa_deg, abs=1e-6)
