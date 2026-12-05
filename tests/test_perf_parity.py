"""Numerical parity tests for Part A numpy speed-ups (FFTs, weighting, gridding, previews)."""

from __future__ import annotations

import numpy as np
import pytest

from skasim_planner.estimate import fft as fft_mod
from skasim_planner.estimate.preview import (
    _cached_dirty_transfer_r32,
    _grid_box_and_response,
    render_sky_preview,
)
from skasim_planner.estimate.psf import VisibilityGrid, compute_psf, grid_visibilities
from skasim_planner.estimate.residuals import _LEVEL0_CACHE, _SPLIT_CACHE, sidelobe_sampling
from skasim_planner.estimate.uv import compute_uv_samples, dump_count, uv_chunks, uv_subband_freqs
from skasim_planner.estimate.weighting import (
    DensityGrid,
    compute_density_grid,
    compute_weights,
    visibility_natural_weights,
)
from skasim_planner.models.demos import demo_catalogue, demo_frii
from skasim_planner.skasim_adapter import SimConfig, resolve_run


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return float(np.max(np.abs(a - b)))
    return float(np.linalg.norm(a - b) / denom)


def _make_test_run(
    *,
    telescope: str = "SKA-MID-AAstar",
    freq_mhz: float = 1393.0,
    bw_mhz: float = 250.0,
    n_channels: int = 16,
    fov_deg: float = 0.8,
    pixels: int = 2048,
    noise_enabled: bool = True,
    extra_flags: str = "",
    with_models: bool = True,
):
    cfg = SimConfig.model_validate(
        {
            "telescope": telescope,
            "telescope_version": "ska-ost-array-config-2.3.1",
            "center": "10h00m00s -30d00m00s",
            "observation": {
                "frequency_mhz": freq_mhz,
                "bandwidth_mhz": bw_mhz,
                "n_channels": n_channels,
                "observation_time_s": 3600.0,
            },
            "noise_injection": {
                "enabled": noise_enabled,
                "sefd_file": "data/sefd/mid-sefd.json",
                "eta_c": 0.88,
            },
            "imaging": [
                {
                    "tag": "cont",
                    "imager": "wsclean",
                    "spectral_mode": "continuum",
                    "fov_deg": fov_deg,
                    "pixels": pixels,
                    "robust": 0.0,
                    "clean_iterations": 5000,
                }
            ],
        }
    )
    models = (demo_catalogue(150.0, -30.0), demo_frii(150.0, -30.0)) if with_models else ()
    run = resolve_run(cfg, models=models)
    if extra_flags:
        run.extra_flags["cont"] = extra_flags
    return run


# --------------------------------------------------------------------------------------------
# 1. Shared threaded FFT parity vs raw np.fft
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape",
    [(255, 257), (256, 256), (512, 512), (1024, 1024), (1025, 1027), (1280, 1280)],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_threaded_fft_2d_parity(shape, dtype, monkeypatch):
    monkeypatch.setenv("SKASIM_FFT_THREADS", "4")
    rng = np.random.default_rng(42)
    arr = rng.standard_normal(shape).astype(dtype)

    ref_spec = np.fft.rfft2(arr)
    got_spec = fft_mod.rfft2(arr)
    assert got_spec.dtype == ref_spec.dtype
    assert got_spec.shape == ref_spec.shape
    if shape[0] * shape[1] < fft_mod.THREADED_FFT_MIN_PIXELS:
        assert np.array_equal(got_spec, ref_spec)
    else:
        assert _rel_err(got_spec, ref_spec) <= 1e-6

    ref_img = np.fft.irfft2(ref_spec, s=shape)
    got_img = fft_mod.irfft2(got_spec, s=shape)
    assert got_img.dtype == ref_img.dtype
    if shape[0] * shape[1] < fft_mod.THREADED_FFT_MIN_PIXELS:
        assert np.array_equal(got_img, ref_img)
    else:
        assert _rel_err(got_img, ref_img) <= 1e-6


def test_threaded_fft_padded_batched_and_crop_parity(monkeypatch):
    monkeypatch.setenv("SKASIM_FFT_THREADS", "4")
    rng = np.random.default_rng(7)

    # Zero-padded 2D rfft2 / irfft2 (even and odd shapes)
    for src_shape, pad in (((600, 700), (1024, 1024)), ((601, 703), (1025, 1027))):
        small = rng.standard_normal(src_shape).astype(np.float32)
        ref_pad = np.fft.rfft2(small, s=pad)
        got_pad = fft_mod.rfft2(small, s=pad)
        assert got_pad.dtype == ref_pad.dtype
        assert _rel_err(got_pad, ref_pad) <= 1e-6

    # irfft2_crop on even and odd sizes above threaded threshold
    for n, crop in (
        (1024, slice(256, 768)),
        (1025, slice(256, 768)),
        (1280, slice(512, 768)),
    ):
        plane = rng.standard_normal((n, n)).astype(np.float32)
        spec = fft_mod.rfft2(plane)
        ref_crop = np.fft.irfft2(spec, s=(n, n))[crop, crop]
        got_crop = fft_mod.irfft2_crop(spec, n, crop)
        assert got_crop.dtype == ref_crop.dtype
        assert got_crop.shape == ref_crop.shape
        assert _rel_err(got_crop, ref_crop) <= 1e-6

    # Real float64 inputs to irfft2 / irfft2_crop preserve float64 precision (N3)
    for n in (32, 1024):
        real_spec = rng.standard_normal((n, n // 2 + 1)).astype(np.float64)
        ref_f64 = np.fft.irfft2(real_spec, s=(n, n))
        got_f64 = fft_mod.irfft2(real_spec, s=(n, n))
        assert got_f64.dtype == np.float64
        assert _rel_err(got_f64, ref_f64) <= 1e-12
        crop = slice(4, 20)
        got_crop_f64 = fft_mod.irfft2_crop(real_spec, n, crop)
        assert got_crop_f64.dtype == np.float64
        assert _rel_err(got_crop_f64, ref_f64[crop, crop]) <= 1e-12

    # Batched 3D rfft2 / irfft2
    batch = rng.standard_normal((4, 512, 512)).astype(np.float32)
    ref_b = np.fft.rfft2(batch, axes=(-2, -1))
    got_b = fft_mod.rfft2(batch)
    assert np.array_equal(got_b, ref_b)
    ref_bi = np.fft.irfft2(ref_b, s=(512, 512), axes=(-2, -1))
    got_bi = fft_mod.irfft2(got_b, s=(512, 512))
    assert np.array_equal(got_bi, ref_bi)


# --------------------------------------------------------------------------------------------
# 2. Weighting / DensityGrid.cells / compute_density_grid parity vs reference
# --------------------------------------------------------------------------------------------


def _ref_density_cells(d: DensityGrid, u: np.ndarray, v: np.ndarray):
    n = len(d.grid)
    x = (u / d.du + (n // 2 + 0.5)).astype(np.intp)
    y = (v / d.du + (n // 2 + 0.5)).astype(np.intp)
    inside = (x > 0) & (x < n) & (y > 0) & (y < n)
    keep = inside
    if d.minuv or d.maxuv:
        r2 = u * u + v * v
        keep = inside & (r2 >= d.minuv**2)
        if d.maxuv:
            keep &= r2 <= d.maxuv**2
    return y * n + x, keep, inside


def _ref_compute_density_grid(run, uv, tag, *, exact=False):
    geo = run.geometries[tag]
    d_opt = compute_density_grid(run, uv, tag, exact=exact)
    n = len(d_opt.grid)
    nt = d_opt.n_timesteps
    grid = np.zeros((n, n), dtype=np.float64)
    natural = visibility_natural_weights(
        run.array, run.sefd, "inject" if run.config.noise_injection.enabled else "none"
    )
    ref_d = DensityGrid(
        grid, d_opt.du, natural, d_opt.minuv, d_opt.maxuv, nt, 0.0, geo.effective_pixels / n, []
    )
    drop = 0.0
    fr = d_opt.frequencies_mhz if d_opt.frequencies_mhz is not None else uv_subband_freqs(run)
    bands = np.zeros((len(fr), n, n), dtype=np.float64)
    for k, u, v in uv_chunks(run, nt, fr):
        idx, _, inside = _ref_density_cells(ref_d, u, v)
        w = np.broadcast_to(natural, u.shape)
        target = bands[k].ravel() if len(fr) > 1 else grid.ravel()
        if inside.all():
            np.add.at(target, idx.ravel(), w.ravel())
        else:
            drop += w[~inside].sum()
            np.add.at(target, idx[inside], w[inside])
    if len(fr) > 1:
        for k in range(len(fr)):
            grid += bands[k]
    grid[1:, 1:] += grid[:0:-1, :0:-1].copy()
    total_weight = natural.sum() * nt * len(fr)
    ref_d.dropped_fraction = drop / total_weight
    ref_d.total_inside_weight = 2 * (total_weight - drop)
    return ref_d, d_opt


@pytest.mark.parametrize(
    "extra_flags,noise_enabled,bw_mhz,n_channels,exact,expect_nf1,expect_large_n",
    [
        ("", True, 250.0, 16, False, False, False),
        ("-minuv-l 200 -maxuv-l 12000", True, 250.0, 16, False, False, False),
        # unit_weights=True (noise_enabled=False) and nf == 1 (narrowband), bincount path (n <= 512)
        ("", False, 1.0, 1, False, True, False),
        ("-minuv-l 200 -maxuv-l 12000", False, 1.0, 1, False, True, False),
        # unit_weights=True and nf == 1 on the n > 512 add.at path
        ("", False, 1.0, 1, True, True, True),
    ],
)
def test_density_grid_and_cells_parity(
    extra_flags, noise_enabled, bw_mhz, n_channels, exact, expect_nf1, expect_large_n
):
    run = _make_test_run(
        extra_flags=extra_flags,
        noise_enabled=noise_enabled,
        bw_mhz=bw_mhz,
        n_channels=n_channels,
        with_models=False,
    )
    if expect_nf1:
        assert len(uv_subband_freqs(run)) == 1
    uv = compute_uv_samples(run)
    ref_d, opt_d = _ref_compute_density_grid(run, uv, "cont", exact=exact)
    if not noise_enabled:
        assert np.all(opt_d.natural == 1.0)
    if expect_large_n:
        assert len(opt_d.grid) > 512

    # DensityGrid.cells bit-identical on float32 uv samples and float64 uv chunks
    for u_in, v_in in ((uv.u, uv.v), (uv.u.astype(np.float64), uv.v.astype(np.float64))):
        idx_ref, keep_ref, in_ref = _ref_density_cells(ref_d, u_in, v_in)
        idx_opt, keep_opt, in_opt = opt_d.cells(u_in, v_in)
        assert np.array_equal(in_opt, in_ref)
        assert np.array_equal(keep_opt, keep_ref)
        assert np.array_equal(idx_opt[in_ref], idx_ref[in_ref])

    # Full density grid matches reference to <= 1e-6 relative
    assert _rel_err(opt_d.grid, ref_d.grid) <= 1e-6
    assert abs(opt_d.dropped_fraction - ref_d.dropped_fraction) <= 1e-9
    assert (
        abs(opt_d.total_inside_weight - ref_d.total_inside_weight) / ref_d.total_inside_weight
        <= 1e-9
    )


def test_density_grid_cells_xy_scaled_zero_uv_scale():
    """uv_scale == 0 must not raise ZeroDivisionError when minuv/maxuv are active (N4)."""
    um = np.array([[0.0, 100.0], [-50.0, 250.0]], dtype=np.float64)
    vm = np.array([[10.0, -20.0], [30.0, 0.0]], dtype=np.float64)
    zeros = np.zeros_like(um)

    for minuv, maxuv in ((100.0, 0.0), (0.0, 5000.0), (100.0, 5000.0)):
        dg = DensityGrid(np.zeros((16, 16)), 10.0, np.ones(4), minuv, maxuv, 1, 0.0, 1.0, [])
        x, y, keep, inside = dg._cells_xy_scaled(um, vm, 0.0)
        idx_ref, keep_ref, in_ref = dg.cells(zeros, zeros)
        assert np.array_equal(inside, in_ref)
        assert np.array_equal(keep, keep_ref)
        assert np.array_equal(y * 16 + x, idx_ref)


# --------------------------------------------------------------------------------------------
# 3. Reference grid_visibilities parity (all flags & gridding modes)
# --------------------------------------------------------------------------------------------


def _ref_grid_visibilities(
    run,
    weights,
    n,
    cell_rad,
    gridding,
    exact,
    *,
    noise=False,
    clip=False,
    imaging=True,
    frequencies_mhz=None,
    n_dumps=None,
    rescale_gain=False,
):
    grid = VisibilityGrid(n, gridding) if imaging else None
    noise_grid = VisibilityGrid(n, "nearest") if noise else None
    sw = sn = 0.0
    nt = dump_count(run, exact, 3_000_000) if n_dumps is None else int(n_dumps)
    ref_freqs = (
        weights.density.frequencies_mhz
        if weights.density.frequencies_mhz is not None
        else uv_subband_freqs(run)
    )
    freqs = ref_freqs if frequencies_mhz is None else frequencies_mhz
    ratio = np.ones(len(freqs))
    if rescale_gain:
        ref = np.asarray(ref_freqs, dtype=np.float64)
        f = np.asarray(freqs, dtype=np.float64)
        sub_idx = np.abs(f[:, None] - ref[None, :]).argmin(axis=1)
        ratio = ref[sub_idx] / f
    for k, u, v in uv_chunks(run, nt, freqs):
        gain = (
            weights.sample_gain(u, v)
            if ratio[k] == 1
            else weights.sample_gain(u, v, density_scale=ratio[k])
        )
        wt = weights.density.natural * gain
        sw += float(2 * wt.sum())
        power = wt * gain if noise else None
        if noise:
            sn += float(2 * power.sum())
        x, y = u * (n * cell_rad), v * (n * cell_rad)
        keep = (
            (abs(np.floor(x + 0.5)) < n / 2) & (abs(np.floor(y + 0.5)) < n / 2)
            if clip
            else slice(None)
        )
        xk, yk = x[keep], y[keep]
        if imaging:
            grid.add(xk, yk, wt[keep])
        if noise:
            noise_grid.add(xk, yk, power[keep])
    return grid.finish() if imaging else None, sw, noise_grid.finish() if noise else None, sn, nt


@pytest.mark.parametrize(
    "n,gridding,clip,imaging,noise,rescale_gain,n_freqs",
    [
        (256, "kaiser_bessel", True, True, False, True, 9),
        (256, "kaiser_bessel", True, True, True, True, 1),
        (256, "kaiser_bessel", False, True, False, False, 5),
        (256, "nearest", True, True, True, True, 9),
        (256, "kaiser_bessel", True, False, True, True, 5),
        # Odd and non-power-of-two grid sizes exercising modulo wrap & odd clipping bounds
        (255, "kaiser_bessel", False, True, True, True, 5),
        (255, "nearest", True, True, True, True, 5),
        (300, "kaiser_bessel", False, True, False, False, 5),
        (300, "kaiser_bessel", True, True, True, True, 5),
    ],
)
def test_grid_visibilities_parity(n, gridding, clip, imaging, noise, rescale_gain, n_freqs):
    run = _make_test_run(with_models=False)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")

    cell_rad = np.deg2rad(0.8 / 128.0)
    freqs = np.linspace(1280.0, 1500.0, n_freqs) if n_freqs > 1 else (1393.0,)
    nt = 24

    g_ref, sw_ref, n_ref, sn_ref, nt_ref = _ref_grid_visibilities(
        run,
        weights,
        n,
        cell_rad,
        gridding,
        False,
        noise=noise,
        clip=clip,
        imaging=imaging,
        frequencies_mhz=freqs,
        n_dumps=nt,
        rescale_gain=rescale_gain,
    )
    g_opt, sw_opt, n_opt, sn_opt, nt_opt = grid_visibilities(
        run,
        weights,
        n,
        cell_rad,
        gridding,
        False,
        noise=noise,
        clip=clip,
        imaging=imaging,
        frequencies_mhz=freqs,
        n_dumps=nt,
        rescale_gain=rescale_gain,
    )

    assert nt_opt == nt_ref
    assert abs(sw_opt - sw_ref) / sw_ref <= 1e-6
    if imaging:
        assert _rel_err(g_opt, g_ref) <= 1e-6
    else:
        assert g_opt is None
    if noise:
        assert abs(sn_opt - sn_ref) / sn_ref <= 1e-6
        assert _rel_err(n_opt, n_ref) <= 1e-6
    else:
        assert n_opt is None


def test_grid_visibilities_degenerate_ndumps_zero_and_n_one():
    """S3: n_dumps=0 raises the intended ValueError; ng=1 clipped _add_scaled never overflows."""
    run = _make_test_run(with_models=False)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")
    cell_rad = np.deg2rad(0.8 / 128.0)

    with pytest.raises(ValueError, match="No weighted visibilities"):
        grid_visibilities(run, weights, 64, cell_rad, "kaiser_bessel", False, n_dumps=0)

    # Direct 1-ULP clip boundary on ng=1 (um * scale_factor == +0.5)
    vg = VisibilityGrid(1, "nearest")
    buf = np.empty(4, dtype=np.float64)
    u = np.array([0.5, -0.5, 0.0, 0.5], dtype=np.float64)
    v = np.array([0.5, 0.5, -0.5, 0.0], dtype=np.float64)
    w = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    vg._add_scaled(u, v, 1.0, w, buf, clipped=True)
    assert vg.data.shape == (1, 1)
    assert float(vg.data[0, 0]) == pytest.approx(10.0, rel=1e-6)

    # End-to-end n=1 nearest clip=True with noise=True
    g_opt, sw_opt, n_opt, sn_opt, _ = grid_visibilities(
        run, weights, 1, cell_rad, "nearest", False, clip=True, noise=True, n_dumps=4
    )
    g_ref, sw_ref, n_ref, sn_ref, _ = _ref_grid_visibilities(
        run, weights, 1, cell_rad, "nearest", False, clip=True, noise=True, n_dumps=4
    )
    assert g_opt.shape == (1, 1)
    assert n_opt.shape == (1, 1)
    assert abs(sw_opt - sw_ref) / sw_ref <= 1e-6
    assert abs(sn_opt - sn_ref) / sn_ref <= 1e-6
    assert _rel_err(g_opt, g_ref) <= 1e-4
    assert _rel_err(n_opt, n_ref) <= 1e-4


def test_dirty_transfer_and_psf_beam_parity(monkeypatch):
    run = _make_test_run(with_models=False)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")

    # Dirty transfer parity on 1024^2 (above threaded FFT threshold)
    n = 1024
    cell_rad = np.deg2rad(0.8 / 512.0)
    g, sw, _, _, _ = grid_visibilities(
        run, weights, n, cell_rad, "kaiser_bessel", False, clip=True, n_dumps=16
    )
    box_r32, _, inv_resp32 = _grid_box_and_response(n, "kaiser_bessel")
    scale = np.float32((n * n) / sw)
    imp_ref = np.fft.irfft2((g[:, : n // 2 + 1] * scale).astype(np.complex64), s=(n, n))
    tr_ref = np.ascontiguousarray(np.fft.rfft2(imp_ref * inv_resp32) * box_r32, dtype=np.complex64)

    monkeypatch.setenv("SKASIM_FFT_THREADS", "4")
    tr_opt = _cached_dirty_transfer_r32(g, float(sw), "kaiser_bessel", cache=False)
    assert _rel_err(tr_opt, tr_ref) <= 1e-6

    # PSF beam parameters: compare optimized compute_psf vs serial reference grid
    psf_opt = compute_psf(run, uv, weights, gridding="kaiser_bessel")
    monkeypatch.setattr("skasim_planner.estimate.psf.grid_visibilities", _ref_grid_visibilities)
    psf_ref = compute_psf(run, uv, weights, gridding="kaiser_bessel")

    assert abs(psf_opt.maj_arcsec - psf_ref.maj_arcsec) / psf_ref.maj_arcsec <= 1e-6
    assert abs(psf_opt.min_arcsec - psf_ref.min_arcsec) / psf_ref.min_arcsec <= 1e-6
    assert abs(psf_opt.pa_deg - psf_ref.pa_deg) <= 1e-4
    assert _rel_err(psf_opt.image, psf_ref.image) <= 1e-6
    if psf_ref.max_sidelobe is not None:
        assert abs(psf_opt.max_sidelobe - psf_ref.max_sidelobe) <= 1e-6


# --------------------------------------------------------------------------------------------
# 4. End-to-end preview parity: restored & dirty, +/- residuals, +/- smearing
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("view", ["restored", "dirty"])
@pytest.mark.parametrize("residuals", [False, True])
@pytest.mark.parametrize("smearing", [False, True])
def test_preview_end_to_end_parity(view, residuals, smearing, monkeypatch):
    """Compare optimized (threaded FFT + Morton gridding) against serial reference path."""
    run = _make_test_run(with_models=True)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, weights)

    # Use a compact sidelobe sample cap in this test so all 8 combinations run quickly.
    def _small_sidelobe(r, n, channel_freq_mhz=None):
        nt, freqs = sidelobe_sampling(r, n, channel_freq_mhz=channel_freq_mhz)
        return min(nt, 12), freqs[:3]

    monkeypatch.setattr("skasim_planner.estimate.residuals.sidelobe_sampling", _small_sidelobe)

    # 1. Optimized run (threaded FFT + Morton gridding)
    _SPLIT_CACHE.clear()
    _LEVEL0_CACHE.clear()
    monkeypatch.setenv("SKASIM_FFT_THREADS", "4")
    prev_opt = render_sky_preview(
        run,
        "cont",
        psf,
        weights,
        1e-5,
        size=128,
        zoom=2.0,
        center_l_deg=0.02,
        view=view,
        noise=True,
        seed=7,
        residuals=residuals,
        smearing=smearing,
    )

    # 2. Reference run (1-thread FFT + original reference grid_visibilities)
    _SPLIT_CACHE.clear()
    _LEVEL0_CACHE.clear()
    monkeypatch.setenv("SKASIM_FFT_THREADS", "1")
    monkeypatch.setattr("skasim_planner.estimate.psf.grid_visibilities", _ref_grid_visibilities)
    monkeypatch.setattr("skasim_planner.estimate.preview.grid_visibilities", _ref_grid_visibilities)
    monkeypatch.setattr(
        "skasim_planner.estimate.residuals.grid_visibilities", _ref_grid_visibilities
    )
    prev_ref = render_sky_preview(
        run,
        "cont",
        psf,
        weights,
        1e-5,
        size=128,
        zoom=2.0,
        center_l_deg=0.02,
        view=view,
        noise=True,
        seed=7,
        residuals=residuals,
        smearing=smearing,
    )

    assert _rel_err(prev_opt.image, prev_ref.image) <= 1e-6
    assert abs(prev_opt.sigma_jy - prev_ref.sigma_jy) / max(prev_ref.sigma_jy, 1e-30) <= 1e-6
    assert (
        abs(prev_opt.expected_sigma_jy - prev_ref.expected_sigma_jy)
        / max(prev_ref.expected_sigma_jy, 1e-30)
        <= 1e-6
    )


def test_preview_end_to_end_parity_threaded_size_256(monkeypatch):
    """S4: size=256 with residuals=True uses n=1280 (> 1024^2), exercising threaded FFTs."""
    run = _make_test_run(with_models=True)
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "cont")
    psf = compute_psf(run, uv, weights)

    def _small_sidelobe(r, n, channel_freq_mhz=None):
        nt, freqs = sidelobe_sampling(r, n, channel_freq_mhz=channel_freq_mhz)
        return min(nt, 8), freqs[:2]

    monkeypatch.setattr("skasim_planner.estimate.residuals.sidelobe_sampling", _small_sidelobe)

    # Track calls to fft_mod._parallel_map with n == 1280 or 641 (rfft half-width)
    parallel_ns: list[int] = []
    orig_parallel_map = fft_mod._parallel_map

    def _spy_parallel_map(fn, n: int, n_threads: int) -> None:
        parallel_ns.append(n)
        return orig_parallel_map(fn, n, n_threads)

    monkeypatch.setattr(fft_mod, "_parallel_map", _spy_parallel_map)

    _SPLIT_CACHE.clear()
    _LEVEL0_CACHE.clear()
    monkeypatch.setenv("SKASIM_FFT_THREADS", "4")
    prev_opt = render_sky_preview(
        run,
        "cont",
        psf,
        weights,
        1e-5,
        size=256,
        zoom=2.0,
        center_l_deg=0.02,
        view="dirty",
        noise=True,
        seed=7,
        residuals=True,
        smearing=False,
    )
    assert any(n in (1280, 641) for n in parallel_ns), (
        f"Expected threaded 1280^2 preview/residual FFTs, saw _parallel_map sizes: {parallel_ns}"
    )

    _SPLIT_CACHE.clear()
    _LEVEL0_CACHE.clear()
    monkeypatch.setenv("SKASIM_FFT_THREADS", "1")
    monkeypatch.setattr("skasim_planner.estimate.psf.grid_visibilities", _ref_grid_visibilities)
    monkeypatch.setattr("skasim_planner.estimate.preview.grid_visibilities", _ref_grid_visibilities)
    monkeypatch.setattr(
        "skasim_planner.estimate.residuals.grid_visibilities", _ref_grid_visibilities
    )
    prev_ref = render_sky_preview(
        run,
        "cont",
        psf,
        weights,
        1e-5,
        size=256,
        zoom=2.0,
        center_l_deg=0.02,
        view="dirty",
        noise=True,
        seed=7,
        residuals=True,
        smearing=False,
    )

    assert _rel_err(prev_opt.image, prev_ref.image) <= 1e-6
    assert abs(prev_opt.sigma_jy - prev_ref.sigma_jy) / max(prev_ref.sigma_jy, 1e-30) <= 1e-6
    assert (
        abs(prev_opt.expected_sigma_jy - prev_ref.expected_sigma_jy)
        / max(prev_ref.expected_sigma_jy, 1e-30)
        <= 1e-6
    )


def test_benchmark_metadata_git_archive_and_override(tmp_path, monkeypatch):
    """S1: benchmarks/run.py does not stamp REPO_ROOT git info on external archive trees."""
    import importlib.util
    from pathlib import Path

    import skasim_planner

    bench_path = Path(__file__).resolve().parent.parent / "benchmarks" / "run.py"
    spec = importlib.util.spec_from_file_location("skasim_bench_run_test", bench_path)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    # Simulate skasim_planner imported from a git-archive directory outside REPO_ROOT
    fake_pkg = tmp_path / "archive_src" / "skasim_planner" / "__init__.py"
    fake_pkg.parent.mkdir(parents=True)
    fake_pkg.write_text("", encoding="utf-8")
    monkeypatch.setattr(skasim_planner, "__file__", str(fake_pkg))
    monkeypatch.delenv("SKASIM_BENCH_COMMIT", raising=False)

    meta_none = bench._collect_metadata(
        label=None, quick=True, modes=["ops"], calibration_errors=False
    )
    assert meta_none["git_commit"] is None
    assert meta_none["git_commit_short"] is None
    assert meta_none["git_dirty"] is None
    # No local absolute paths or host names in committed results
    assert meta_none["skasim_planner_file"] == "<external>/archive_src/skasim_planner/__init__.py"
    assert "hostname" not in meta_none
    repo_init = bench.REPO_ROOT / "src" / "skasim_planner" / "__init__.py"
    assert bench._package_path_label(repo_init) == "src/skasim_planner/__init__.py"

    # Explicit --git-commit override
    meta_flag = bench._collect_metadata(
        label=None,
        quick=True,
        modes=["ops"],
        calibration_errors=False,
        git_commit_override="deadbeef1234567890",
    )
    assert meta_flag["git_commit"] == "deadbeef1234567890"
    assert meta_flag["git_commit_short"] == "deadbee"
    assert meta_flag["git_dirty"] is None
    assert meta_flag["label"] == "deadbee"

    # SKASIM_BENCH_COMMIT env var override
    monkeypatch.setenv("SKASIM_BENCH_COMMIT", "cafebabe9876543210")
    meta_env = bench._collect_metadata(
        label=None, quick=True, modes=["ops"], calibration_errors=False
    )
    assert meta_env["git_commit"] == "cafebabe9876543210"
    assert meta_env["git_commit_short"] == "cafebab"
    assert meta_env["git_dirty"] is None

    # Parser accepts --git-commit
    parsed = bench._parse_args(["--quick", "--git-commit", "1234567abcdef"])
    assert parsed.git_commit == "1234567abcdef"
