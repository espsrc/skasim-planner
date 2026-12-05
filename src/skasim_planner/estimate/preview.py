"""Sky-anchored noise and flux-conserving previews in the phase-centre SIN plane."""

import io
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from astropy.io import fits

from ..flags import pass_imaging_flags
from ..provenance import Provenance
from ..registry import station_sefds
from .fft import irfft2, irfft2_crop, rfft2
from .primary_beam import (
    DEFAULT_PB_CUTOFF,
    _first_crossing_radius,
    pb_correct,
    pb_noise_map,
    resolve_primary_beam,
)
from .projection import lm_to_radec, off_deg, wcs_icrs_deg_to_pixel, wcs_pixel_to_icrs_deg
from .psf import channel_psf_axes, channel_psf_table, grid_visibilities, gridding_response
from .sensitivity import (
    effective_cube_channels,
    output_channel_frequencies_mhz,
    range_slab_rms_jy,
    sigma_natural_jy,
)
from .smearing import (
    _block_reduce,
    _cap_splat_pair,
    _next_smooth_even,
    _splat_axis_count,
    _splat_box_rule,
    build_smearing_model,
    catalogue_flux,
    smear_plane_batched,
    stokes_flux_columns,
)
from .uv import ARCSEC, uv_subband_freqs

FWHM_TO_SIGMA = 1 / np.sqrt(8 * np.log(2))


def _mix(h):
    h = np.asarray(h, dtype=np.uint32)
    h = (h ^ (h >> np.uint32(16))) * np.uint32(0x85EBCA6B)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(0xC2B2AE35)
    return h ^ (h >> np.uint32(16))


def _mix_inplace(h: np.ndarray) -> np.ndarray:
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x85EBCA6B)
    h ^= h >> np.uint32(13)
    h *= np.uint32(0xC2B2AE35)
    h ^= h >> np.uint32(16)
    return h


def _hash(level, x, y, seed):
    h0 = _mix(np.uint32((seed ^ 0x9E3779B9) & 0xFFFFFFFF))
    h1 = _mix(h0 ^ np.uint32(level))
    hx = _mix_inplace(np.array(h1 + x.astype(np.uint32) * np.uint32(0x27D4EB2F), dtype=np.uint32))
    hy = y.astype(np.uint32) * np.uint32(0x165667B1)
    h2d = _mix_inplace(np.bitwise_xor(hx, hy))
    return (h2d.astype(np.float64) + 0.5) * (1.0 / 4294967296.0)


def _gaussian(level, x, y, seed):
    u = _hash(level, x, y, seed)
    v = _hash(level + 977, y, x, seed ^ 0x5BD1E995)
    return np.sqrt(-2 * np.log(u)) * np.cos(2 * np.pi * v)


def white_noise(size, cell_deg, fov_deg, east_deg, north_deg, seed):
    """Integrals of one Gaussian field. Four dyadic children sum to their parent."""
    depth = max(0, int(np.ceil(np.log2(16 * fov_deg / cell_deg) - 1e-12)))
    units = 16 * fov_deg / 2**depth
    n = 2 * size
    edges = [
        (c + 8 * fov_deg + (np.arange(n + 1) - size) * cell_deg) / units
        for c in (east_deg, north_deg)
    ]
    # Snap roundoff at dyadic edges to avoid allocating a spurious row.
    edges = [np.where(abs(e - np.rint(e)) < 1e-8, np.rint(e), e) for e in edges]
    bounds = [(int(np.floor(e[0])), int(np.ceil(e[-1])) - 1) for e in edges]
    (xmin, xmax), (ymin, ymax) = bounds
    x0, y0 = xmin >> depth, ymin >> depth
    with np.errstate(over="ignore"):
        vals = _gaussian(
            0,
            np.arange(x0, (xmax >> depth) + 1)[None, :],
            np.arange(y0, (ymax >> depth) + 1)[:, None],
            seed,
        )
        for level in range(1, depth + 1):
            shift = depth - level
            xs = np.arange(2 * x0, 2 * (x0 + vals.shape[1]))
            ys = np.arange(2 * y0, 2 * (y0 + vals.shape[0]))
            innovations = _gaussian(level, xs[None, :], ys[:, None], seed) * 2.0**-level
            children = innovations.reshape(len(ys) // 2, 2, len(xs) // 2, 2)
            children += (vals / 4 - children.mean(axis=(1, 3)))[:, None, :, None]
            nx, ny = xmin >> shift, ymin >> shift
            vals = innovations[
                ny - 2 * y0 : (ymax >> shift) - 2 * y0 + 1,
                nx - 2 * x0 : (xmax >> shift) - 2 * x0 + 1,
            ]
            x0, y0 = nx, ny
    for axis, (edge, start) in enumerate(zip(edges, (xmin, ymin), strict=True)):
        if vals.shape[1] != n or not np.allclose(np.diff(edge), 1):
            # Piecewise-linear integral at pixel boundaries for non-dyadic zoom.
            integral = np.pad(np.cumsum(vals, axis=1), ((0, 0), (1, 0)))
            p = edge - start
            i = np.clip(np.floor(p).astype(int), 0, vals.shape[1] - 1)
            fraction = np.clip(p - i, 0, 1)
            boundary = integral[:, i] + fraction * vals[:, i]
            # Split the cell integral conditionally. The two parts have independent
            # Gaussian increments with variances proportional to their widths.
            if axis == 0:
                rows = ymin + np.arange(vals.shape[0])
                scale = 2.0**-depth
            else:
                rows = round(east_deg / cell_deg) - size + np.arange(n)
                scale = 2.0**-depth * np.sqrt(cell_deg / units)
            with np.errstate(over="ignore"):
                bridge = _gaussian(depth + 2000 + axis, i[None, :] + start, rows[:, None], seed)
            boundary += bridge * (scale * np.sqrt(fraction * (1 - fraction)))
            vals = np.diff(boundary, axis=1)
        vals = vals.T
    return vals[::-1, ::-1] * 4096


def spec_freqs(run, weights, channel=None, *, tag=None):
    if channel is not None:
        f, _ = output_channel_frequencies_mhz(run, tag)
        if not 0 <= channel < len(f):
            raise ValueError("Channel outside the observed band")
        return f[channel : channel + 1], np.ones(1)
    f = run.channel_frequencies_mhz
    n = min(9, len(f))
    freq = f[np.floor((np.arange(n) + 0.5) * len(f) / n).astype(int)]
    groups = abs(freq[:, None] - weights.frequencies_mhz).argmin(axis=1)
    shares = weights.subband_shares[groups] / np.bincount(groups)[groups]
    return freq, shares / shares.sum()


def _neighbors(x, y, nx, ny):
    valid = np.isfinite(x) & np.isfinite(y)
    i, j = np.floor(np.where(valid, x, 0)).astype(int), np.floor(np.where(valid, y, 0)).astype(int)
    a, b = x - i, y - j
    for dx, wx in ((0, 1 - a), (1, a)):
        for dy, wy in ((0, 1 - b), (1, b)):
            xx, yy = i + dx, j + dy
            keep = valid & (xx >= 0) & (xx < nx) & (yy >= 0) & (yy < ny)
            yield xx[keep], yy[keep], keep, (wx * wy)[keep]


def _splat(out, x, y, flux):
    x, y, flux = np.broadcast_arrays(x, y, flux)
    nz = (flux != 0) & np.isfinite(x) & np.isfinite(y)
    if not nz.any():
        return
    x, y, flux = x[nz], y[nz], flux[nz]
    ny, nx = out.shape
    flat = out.ravel()
    for i, j, keep, w in _neighbors(x, y, nx, ny):
        if not len(i):
            continue
        idx = j * nx + i
        weights = flux[keep] * w
        if len(idx) > 256:
            flat += np.bincount(idx, weights=weights, minlength=ny * nx)
        else:
            np.add.at(flat, idx, weights)


def _bilerp_grid(g, ux, uy):
    ix = np.clip(ux.astype(int), 0, g.shape[1] - 2)
    iy = np.clip(uy.astype(int), 0, g.shape[0] - 2)
    fx = (ux - ix)[None, :]
    fy = (uy - iy)[:, None]
    r0 = g[:, ix] * (1.0 - fx) + g[:, ix + 1] * fx
    return r0[iy, :] * (1.0 - fy) + r0[iy + 1, :] * fy


def _fast_primary_beam(beam, east, north, f_hz):
    ny, nx = east.shape
    if ny > 65 and nx > 65:
        gy = np.linspace(0, ny - 1, 65).astype(int)
        gx = np.linspace(0, nx - 1, 65).astype(int)
        eg = east[np.ix_(gy, gx)]
        ng = north[np.ix_(gy, gx)]
        if np.all(np.isfinite(eg)) and np.all(np.isfinite(ng)):
            pbg = beam.power_2d(eg, ng, f_hz)
            ux = np.arange(nx, dtype=np.float64) * (64.0 / (nx - 1))
            uy = np.arange(ny, dtype=np.float64) * (64.0 / (ny - 1))
            return _bilerp_grid(pbg, ux, uy)
    return beam.power_2d(east, north, f_hz)


@lru_cache(maxsize=2)
def _fits_preview_pixels(wcs, n, cs, cl, cm, ra_deg, dec_deg, nx_m: int = 0, ny_m: int = 0):
    """Reuse the inverse sky projection across channels of a loaded FITS model."""
    offsets = (np.arange(n) - n // 2) * cs
    east = cl - offsets[None, :]
    north = cm - offsets[:, None]
    if n > 65:
        t = np.linspace(0, n - 1, 65)
        off_t = (t - n // 2) * cs
        eg = cl - off_t[None, :]
        ng = cm - off_t[:, None]
        ra_g, dec_g = lm_to_radec(eg, ng, ra_deg, dec_deg)
        xg, yg = wcs_icrs_deg_to_pixel(wcs, ra_g, dec_g)
        if np.all(np.isfinite(xg)) and np.all(np.isfinite(yg)):
            wrap_x = nx_m > 8 and (
                float(np.abs(np.diff(xg, axis=0)).max()) > 0.25 * nx_m
                or float(np.abs(np.diff(xg, axis=1)).max()) > 0.25 * nx_m
            )
            wrap_y = ny_m > 8 and (
                float(np.abs(np.diff(yg, axis=0)).max()) > 0.25 * ny_m
                or float(np.abs(np.diff(yg, axis=1)).max()) > 0.25 * ny_m
            )
            if not (wrap_x or wrap_y):
                u = np.arange(n, dtype=np.float64) * (64.0 / (n - 1))
                return (
                    np.broadcast_to(east, (n, n)),
                    np.broadcast_to(north, (n, n)),
                    _bilerp_grid(xg, u, u),
                    _bilerp_grid(yg, u, u),
                )
    ra, dec = lm_to_radec(east, north, ra_deg, dec_deg)
    return (
        np.broadcast_to(east, (n, n)),
        np.broadcast_to(north, (n, n)),
        *wcs_icrs_deg_to_pixel(wcs, ra, dec),
    )


@lru_cache(maxsize=2)
def _cached_fits_bilerp(
    wcs, ny_m: int, nx_m: int, n: int, cs: float, cl: float, cm: float, ra0: float, dec0: float
):
    """Cache flat bilinear indices & weights for projecting `(ny_m, nx_m)` onto `(n, n)`."""
    east, north, x, y = _fits_preview_pixels(wcs, n, cs, cl, cm, ra0, dec0, nx_m, ny_m)
    neighbors = list(_neighbors(x, y, nx_m, ny_m))
    if not any(len(i) for i, _, _, _ in neighbors):
        return None
    overlap = np.zeros((n, n), dtype=bool)
    for _, _, keep, _ in neighbors:
        overlap |= keep
    area = abs(float(np.linalg.det(wcs.pixel_scale_matrix)))
    l_rad = np.deg2rad(east)
    m_rad = np.deg2rad(north)
    cos_theta = np.sqrt(np.maximum(1.0 - l_rad * l_rad - m_rad * m_rad, 0.0))
    fallback_jac = (cs * cs / max(area, 1e-30)) / np.maximum(cos_theta, 1e-6)
    if n >= 2:
        dx_dr, dx_dc = np.gradient(x)
        dy_dr, dy_dc = np.gradient(y)
        wrap = np.zeros((n, n), dtype=bool)
        if nx_m > 8:
            wrap |= (np.abs(dx_dr) > 0.25 * nx_m) | (np.abs(dx_dc) > 0.25 * nx_m)
        if ny_m > 8:
            wrap |= (np.abs(dy_dr) > 0.25 * ny_m) | (np.abs(dy_dc) > 0.25 * ny_m)
        step = np.maximum(np.hypot(dx_dr, dy_dr), np.hypot(dx_dc, dy_dc))
        valid_step = overlap & ~wrap & np.isfinite(step)
        if valid_step.any() and float(step[valid_step].max()) > 1.0 / 1.5:
            return "fallback"
        jac = np.abs(dx_dr * dy_dc - dx_dc * dy_dr)
        jac = np.where(np.isfinite(jac) & ~wrap, jac, fallback_jac)
    else:
        jac = fallback_jac
    imin = min(int(i.min()) for i, _, _, _ in neighbors if len(i))
    imax = max(int(i.max()) for i, _, _, _ in neighbors if len(i)) + 1
    jmin = min(int(j.min()) for _, j, _, _ in neighbors if len(j))
    jmax = max(int(j.max()) for _, j, _, _ in neighbors if len(j)) + 1
    sub_nx = imax - imin
    dst_parts = []
    src_parts = []
    w_parts = []
    for i, j, keep, coeff in neighbors:
        if len(i):
            dst_parts.append(np.flatnonzero(keep).astype(np.int32))
            src_parts.append(((j - jmin) * sub_nx + (i - imin)).astype(np.int32))
            w_parts.append(np.asarray(coeff, dtype=np.float32))
    return (
        east,
        north,
        slice(jmin, jmax),
        slice(imin, imax),
        np.concatenate(dst_parts),
        np.concatenate(src_parts),
        np.concatenate(w_parts),
        jac,
    )


@lru_cache(maxsize=8)
def _cached_subgrid_base(wcs, x0, x1, y0, y1, stride, ra_deg, dec_deg):
    cols = (
        np.arange(x0, x1, dtype=np.float64)
        if stride == 1
        else np.minimum(x1 - 1.0, np.arange(x0, x1, stride, dtype=np.float64) + (stride - 1) / 2.0)
    )
    rows = (
        np.arange(y0, y1, dtype=np.float64)
        if stride == 1
        else np.minimum(y1 - 1.0, np.arange(y0, y1, stride, dtype=np.float64) + (stride - 1) / 2.0)
    )
    if len(cols) > 65 and len(rows) > 65:
        gx = np.linspace(cols[0] - 0.5, cols[-1] + 0.5, 65)
        gy = np.linspace(rows[0] - 0.5, rows[-1] + 0.5, 65)
        ra_g, dec_g = wcs_pixel_to_icrs_deg(wcs, gx[None, :], gy[:, None])
        eg, ng = off_deg(ra_g, dec_g, ra_deg, dec_deg)
        if np.all(np.isfinite(eg)) and np.all(np.isfinite(ng)):
            return ("grid", gx[0], gx[-1] - gx[0], gy[0], gy[-1] - gy[0], cols, rows, eg, ng)
    ra, dec = wcs_pixel_to_icrs_deg(wcs, cols[None, :], rows[:, None])
    e, n = off_deg(ra, dec, ra_deg, dec_deg)
    return ("exact", cols, rows, e, n)


@lru_cache(maxsize=8)
def _subgrid_offsets_cached(wcs, x0, x1, y0, y1, stride, dx_q, dy_q, ra_deg, dec_deg):
    base = _cached_subgrid_base(wcs, x0, x1, y0, y1, stride, ra_deg, dec_deg)
    if base[0] == "grid":
        _, x_min, x_span, y_min, y_span, cols, rows, eg, ng = base
        ux = (cols + dx_q - x_min) * (64.0 / max(x_span, 1e-12))
        uy = (rows + dy_q - y_min) * (64.0 / max(y_span, 1e-12))
        return _bilerp_grid(eg, ux, uy), _bilerp_grid(ng, ux, uy)
    if dx_q == 0.0 and dy_q == 0.0:
        return base[3], base[4]
    _, cols, rows, _, _ = base
    ra, dec = wcs_pixel_to_icrs_deg(wcs, (cols + dx_q)[None, :], (rows + dy_q)[:, None])
    return off_deg(ra, dec, ra_deg, dec_deg)


def _subgrid_offsets(wcs, x0, x1, y0, y1, stride, dx, dy, ra_deg, dec_deg):
    return _subgrid_offsets_cached(
        wcs,
        x0,
        x1,
        y0,
        y1,
        stride,
        round(float(dx), 9),
        round(float(dy), 9),
        float(ra_deg),
        float(dec_deg),
    )


def _spectral_plane_slice(model, f_hz, width_hz, ys, xs):
    if model.kind == "spectral_cube":
        edges = model.frequency_edges_hz
        lo, hi = np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])
        overlap = np.maximum(
            0, np.minimum(hi, f_hz + width_hz / 2) - np.maximum(lo, f_hz - width_hz / 2)
        )
        ny = ys.stop - ys.start
        nx = xs.stop - xs.start
        plane = np.zeros((ny, nx), dtype=np.float64)
        for k in np.flatnonzero(overlap):
            plane += model.data[k, ys, xs] * (overlap[k] / width_hz)
        return plane
    if model.kind == "casa_taylor_terms" and getattr(model, "tt1_data", None) is not None:
        f0 = model.reference_frequency_hz
        return model.data[ys, xs] + model.tt1_data[ys, xs] * ((f_hz - f0) / f0)
    if model.kind == "continuum_i_alpha" or (
        model.kind == "casa_taylor_terms" and model.alpha is not None
    ):
        with np.errstate(over="ignore", invalid="ignore"):
            base = model.data[ys, xs]
            alpha = np.where(base != 0, model.alpha.data[ys, xs], 0.0)
            out = base * (f_hz / model.reference_frequency_hz) ** alpha
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if model.kind in ("static_stokes_maps", "casa_taylor_terms"):
        return model.data[ys, xs]
    raise ValueError(f"No preview for model kind {model.kind!r}")


@lru_cache(maxsize=16)
def _cached_visible_fits_window(wcs, ny, nx, n, cs, cl, cm, ra_deg, dec_deg):
    if max(ny, nx) <= 512:
        return 0, nx, 0, ny
    t = np.linspace(-32.0, n + 32.0, 9)
    e_grid = cl - (t - n // 2) * cs
    n_grid = cm - (t[:, None] - n // 2) * cs
    ra, dec = lm_to_radec(e_grid, n_grid, ra_deg, dec_deg)
    fx, fy = wcs_icrs_deg_to_pixel(wcs, ra, dec)
    if not (np.all(np.isfinite(fx)) and np.all(np.isfinite(fy))):
        return 0, nx, 0, ny
    pad = max(16, int(np.ceil(0.05 * max(ny, nx))))
    x0 = max(0, int(np.floor(fx.min())) - pad)
    x1 = min(nx, int(np.ceil(fx.max())) + pad + 1)
    y0 = max(0, int(np.floor(fy.min())) - pad)
    y1 = min(ny, int(np.ceil(fy.max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return 0, 0, 0, 0
    return x0, x1, y0, y1


def _visible_fits_window(model, n, cs, cl, cm, ra_deg, dec_deg):
    ny, nx = model.spatial_shape
    if max(ny, nx) <= 512:
        return 0, nx, 0, ny
    return _cached_visible_fits_window(
        model.wcs, ny, nx, int(n), float(cs), float(cl), float(cm), float(ra_deg), float(dec_deg)
    )


def model_plane(
    run,
    models,
    freqs,
    shares,
    n,
    cs,
    cl,
    cm,
    pb,
    stokes: str = "I",
    *,
    effective_beam=None,
    chan_width_mhz: float | None = None,
):
    beam = (effective_beam or resolve_primary_beam(run)) if pb else None
    out = np.zeros((n, n))
    ra0 = float(run.center.ra.deg)
    dec0 = float(run.center.dec.deg)

    def pixel(east, north):
        return n // 2 - (east - cl) / cs, n // 2 - (north - cm) / cs

    for m in models:
        if m.kind == "component_sky_model":
            cols = getattr(m, "source_columns", None)
            if cols is None:
                for s in m.sources:
                    east, north = off_deg(s.ra, s.dec, ra0, dec0)
                    x, y = pixel(east, north)
                    if not np.isfinite(east) or min(x, y) < -30 or max(x, y) > n + 30:
                        continue
                    flux = sum(
                        w
                        * catalogue_flux(
                            s, run, east, north, f * 1e6, pb, stokes=stokes, effective_beam=beam
                        )
                        for f, w in zip(freqs, shares, strict=True)
                    )
                    if flux:
                        _splat(out, x, y, flux)
                continue
            east_all, north_all = off_deg(cols.ra, cols.dec, ra0, dec0)
            x_all, y_all = pixel(east_all, north_all)
            keep = (
                np.isfinite(east_all)
                & np.isfinite(north_all)
                & (np.minimum(x_all, y_all) >= -30)
                & (np.maximum(x_all, y_all) <= n + 30)
            )
            if stokes == "V":
                keep &= cols.flux_v != 0
            elif stokes in ("Q", "U"):
                keep &= (cols.flux_q != 0) | (cols.flux_u != 0)
            if not keep.any():
                continue
            keep_idx = np.flatnonzero(keep)
            xk, yk = x_all[keep_idx], y_all[keep_idx]
            ek, nk = east_all[keep_idx], north_all[keep_idx]
            rfk = cols.ref_freq[keep_idx]
            alk = cols.spec_index[keep_idx]
            majk = cols.major_axis[keep_idx]
            mink = cols.minor_axis[keep_idx]
            pak = cols.pa[keep_idx]

            f_hz = np.asarray(freqs, dtype=np.float64) * 1e6
            sh = np.asarray(shares, dtype=np.float64)
            flux_vis = np.zeros(len(xk), dtype=np.float64)
            step = 8192
            for s0 in range(0, len(xk), step):
                sl = slice(s0, s0 + step)
                sub_idx = keep_idx[sl]
                ref_b = rfk[sl]
                safe_ref = np.where(ref_b > 0, ref_b, 1.0)
                ratio = np.where(ref_b > 0, f_hz[:, None] / safe_ref, 1.0)
                base_stokes = stokes_flux_columns(cols, sub_idx, f_hz, stokes)
                spec = base_stokes * (ratio ** alk[sl])
                if beam is not None:
                    spec *= beam.power_2d(ek[sl], nk[sl], f_hz[:, None])
                flux_vis[sl] = sh @ spec

            major_px = majk / (3600 * cs)
            compact = major_px < 1.2
            if compact.any():
                _splat(out, xk[compact], yk[compact], flux_vis[compact])
            for idx in np.flatnonzero(~compact):
                x, y, flux = float(xk[idx]), float(yk[idx]), float(flux_vis[idx])
                a = float(major_px[idx]) * FWHM_TO_SIGMA
                b = max(0.5, float(mink[idx]) / (3600 * cs)) * FWHM_TO_SIGMA
                radius = int(np.ceil(4 * a))
                ix, iy = round(x), round(y)
                xs = np.arange(max(0, ix - radius), min(n, ix + radius + 1))
                ys = np.arange(max(0, iy - radius), min(n, iy + radius + 1))
                if not (len(xs) and len(ys)):
                    continue
                dx, dy = xs[None, :] - x, ys[:, None] - y
                pa = np.deg2rad(float(pak[idx]))
                p = dx * np.sin(pa) + dy * np.cos(pa)
                q = dx * np.cos(pa) - dy * np.sin(pa)
                g = np.exp(-0.5 * ((p / a) ** 2 + (q / b) ** 2))
                norm = (
                    g.sum() if min(ix, iy, n - 1 - ix, n - 1 - iy) >= radius else 2 * np.pi * a * b
                )
                if norm:
                    out[np.ix_(ys, xs)] += flux * g / norm
            continue

        if stokes != "I":
            # Image/cube models currently carry Stokes I only.
            continue

        psm = m.wcs.pixel_scale_matrix
        axis_scales = np.hypot(psm[0, :], psm[1, :])
        sx, sy = float(axis_scales[0]), float(axis_scales[1])
        min_scale, max_scale = min(sx, sy), max(sx, sy)
        width = (run.grid.channel_width_mhz if chan_width_mhz is None else chan_width_mhz) * 1e6
        if m.kind == "spectral_cube" and len(freqs) > 1:
            sub_f = uv_subband_freqs(run)
            n_sub = len(sub_f)
            f_arr = np.asarray(freqs, dtype=np.float64)
            sh_arr = np.asarray(shares, dtype=np.float64)
            groups = np.abs(f_arr[:, None] - sub_f[None, :]).argmin(axis=1)
            sub_shares = np.bincount(groups, weights=sh_arr, minlength=n_sub)
            sub_tot = float(sub_shares.sum())
            sample_shares = sub_shares / sub_tot if sub_tot > 0 else np.full(n_sub, 1.0 / n_sub)
            band_lo_hz = float(run.band_edges_mhz[0]) * 1e6
            band_hi_hz = float(run.band_edges_mhz[1]) * 1e6
            slab_edges = np.linspace(band_lo_hz, band_hi_hz, n_sub + 1)
            sample_freqs_mhz = 0.5 * (slab_edges[:-1] + slab_edges[1:]) / 1e6
            sample_widths_hz = np.diff(slab_edges)
        else:
            sample_freqs_mhz = np.asarray(freqs, dtype=np.float64)
            sample_widths_hz = np.full(len(freqs), width, dtype=np.float64)
            sample_shares = np.asarray(shares, dtype=np.float64)
        is_flat = m.kind == "static_stokes_maps" or (
            m.kind == "casa_taylor_terms"
            and m.alpha is None
            and getattr(m, "tt1_data", None) is None
        )
        use_bilerp = min_scale > 1.5 * cs
        bilerp = None
        if use_bilerp:
            ny_m, nx_m = m.spatial_shape
            bilerp = _cached_fits_bilerp(
                m.wcs, ny_m, nx_m, n, float(cs), float(cl), float(cm), ra0, dec0
            )
            if bilerp is None:
                continue
            if bilerp == "fallback":
                use_bilerp = False
        if use_bilerp:
            east, north, ys, xs, flat_dst, flat_src, flat_w, jac = bilerp
            if is_flat:
                plane = np.ascontiguousarray(
                    _spectral_plane_slice(m, sample_freqs_mhz[0] * 1e6, sample_widths_hz[0], ys, xs)
                )
                values = np.bincount(
                    flat_dst, weights=plane.ravel()[flat_src] * flat_w, minlength=n * n
                ).reshape(n, n)
                pb_eff = (
                    sum(
                        w * _fast_primary_beam(beam, east, north, f * 1e6)
                        for f, w in zip(sample_freqs_mhz, sample_shares, strict=True)
                    )
                    if pb
                    else 1.0
                )
                out += values * jac * pb_eff
            else:
                for f, w, w_hz in zip(
                    sample_freqs_mhz, sample_shares, sample_widths_hz, strict=True
                ):
                    plane = np.ascontiguousarray(_spectral_plane_slice(m, f * 1e6, w_hz, ys, xs))
                    values = np.bincount(
                        flat_dst, weights=plane.ravel()[flat_src] * flat_w, minlength=n * n
                    ).reshape(n, n)
                    out += (
                        w
                        * values
                        * jac
                        * (_fast_primary_beam(beam, east, north, f * 1e6) if pb else 1)
                    )
        else:
            x0, x1, y0, y1 = _visible_fits_window(m, n, float(cs), float(cl), float(cm), ra0, dec0)
            if x1 <= x0 or y1 <= y0:
                continue
            ys, xs = slice(y0, y1), slice(x0, x1)
            sub_max = max(y1 - y0, x1 - x0)
            stride = (
                min(max(1, sub_max // 512), max(1, int(cs / (2 * max_scale))))
                if sub_max > 512 and cs >= 2 * max_scale
                else 1
            )
            if stride > 1:
                east, north = _subgrid_offsets(m.wcs, x0, x1, y0, y1, stride, 0.0, 0.0, ra0, dec0)
                if is_flat:
                    binned = _block_reduce(
                        _spectral_plane_slice(
                            m, sample_freqs_mhz[0] * 1e6, sample_widths_hz[0], ys, xs
                        ),
                        stride,
                        np.add,
                    )
                    if binned.any():
                        pb_eff = (
                            sum(
                                w * _fast_primary_beam(beam, east, north, f * 1e6)
                                for f, w in zip(sample_freqs_mhz, sample_shares, strict=True)
                            )
                            if pb
                            else 1.0
                        )
                        _splat(out, *pixel(east, north), binned * pb_eff)
                else:
                    acc = np.zeros(east.shape, dtype=np.float64)
                    for f, w, w_hz in zip(
                        sample_freqs_mhz, sample_shares, sample_widths_hz, strict=True
                    ):
                        plane = _spectral_plane_slice(m, f * 1e6, w_hz, ys, xs)
                        if not plane.any():
                            continue
                        binned = _block_reduce(plane, stride, np.add)
                        acc += (
                            w
                            * binned
                            * (_fast_primary_beam(beam, east, north, f * 1e6) if pb else 1)
                        )
                    if acc.any():
                        _splat(out, *pixel(east, north), acc)
            else:
                kx = 1 if sx <= cs else min(32, max(1, int(np.ceil(1.5 * sx / cs))))
                ky = 1 if sy <= cs else min(32, max(1, int(np.ceil(1.5 * sy / cs))))
                while kx * ky > 36:
                    if kx >= ky:
                        kx -= 1
                    else:
                        ky -= 1
                shifts_x = (np.arange(kx) + 0.5) / kx - 0.5
                shifts_y = (np.arange(ky) + 0.5) / ky - 0.5
                sub_norm = float(kx * ky)
                if max(y1 - y0, x1 - x0) > 65:
                    east0, north0 = _subgrid_offsets(m.wcs, x0, x1, y0, y1, 1, 0.0, 0.0, ra0, dec0)
                    if is_flat:
                        plane0 = _spectral_plane_slice(
                            m, sample_freqs_mhz[0] * 1e6, sample_widths_hz[0], ys, xs
                        )
                        if not plane0.any():
                            continue
                        pb_eff = (
                            sum(
                                w * _fast_primary_beam(beam, east0, north0, f * 1e6)
                                for f, w in zip(sample_freqs_mhz, sample_shares, strict=True)
                            )
                            if pb
                            else 1.0
                        )
                        acc_base = (plane0 * pb_eff) / sub_norm
                    else:
                        acc_base = np.zeros((y1 - y0, x1 - x0), dtype=np.float64)
                        for f, w, w_hz in zip(
                            sample_freqs_mhz, sample_shares, sample_widths_hz, strict=True
                        ):
                            plane = _spectral_plane_slice(m, f * 1e6, w_hz, ys, xs)
                            if plane.any():
                                acc_base += (
                                    (w / sub_norm)
                                    * plane
                                    * (
                                        _fast_primary_beam(beam, east0, north0, f * 1e6)
                                        if pb
                                        else 1
                                    )
                                )
                        if not acc_base.any():
                            continue
                    for dy in shifts_y:
                        for dx in shifts_x:
                            east, north = _subgrid_offsets(
                                m.wcs, x0, x1, y0, y1, 1, float(dx), float(dy), ra0, dec0
                            )
                            _splat(out, *pixel(east, north), acc_base)
                else:
                    planes = []
                    for f, w, w_hz in zip(
                        sample_freqs_mhz, sample_shares, sample_widths_hz, strict=True
                    ):
                        plane = _spectral_plane_slice(m, f * 1e6, w_hz, ys, xs)
                        if plane.any():
                            planes.append((w / sub_norm, plane, f * 1e6))
                    if not planes:
                        continue
                    for dy in shifts_y:
                        for dx in shifts_x:
                            east, north = _subgrid_offsets(
                                m.wcs, x0, x1, y0, y1, 1, float(dx), float(dy), ra0, dec0
                            )
                            acc = np.zeros((y1 - y0, x1 - x0), dtype=np.float64)
                            for w_sub, plane, f_hz in planes:
                                acc += (
                                    w_sub * plane * (beam.power_2d(east, north, f_hz) if pb else 1)
                                )
                            _splat(out, *pixel(east, north), acc)
    return out


def _restoring_kernel(n, a, b, pa):
    """Integrate the unit-peak restoring beam over each pixel, in FFT order."""
    unclipped = max(3, int(np.ceil(5.5 * max(a, b))) + 1)
    radius = min(n // 2 - 1, unclipped)
    offsets = np.arange(-radius, radius + 1)
    sub = min(a, b)
    n_quad = 25 if sub < 0.25 else (13 if sub < 0.8 else 5)
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    patch = np.zeros((len(offsets), len(offsets)))
    sin_pa, cos_pa = np.sin(pa), np.cos(pa)
    for dy, wy in zip(nodes / 2, weights / 2, strict=True):
        y = offsets[:, None] + dy
        for dx, wx in zip(nodes / 2, weights / 2, strict=True):
            x = offsets + dx
            major = (x * sin_pa + y * cos_pa) / a
            minor = (x * cos_pa - y * sin_pa) / b
            patch += wx * wy * np.exp(-0.5 * (major**2 + minor**2))
    kernel = np.zeros((n, n))
    region = slice(n // 2 - radius, n // 2 + radius + 1)
    if unclipped <= n // 2 - 1:
        kernel[region, region] = patch * (2 * np.pi * a * b / patch.sum())
    else:
        kernel[region, region] = patch
    return np.fft.ifftshift(kernel)


@lru_cache(maxsize=32)
def _restoring_transfer_r32(n: int, a_q: float, b_q: float, pa_q: float) -> np.ndarray:
    return rfft2(_restoring_kernel(n, a_q, b_q, pa_q)).real.astype(np.float32)


def _wide_restoring_params(size: int, a: float, b: float) -> tuple[int, int, int] | None:
    """When a wide restoring halo would clip or wrap on `2*size`, return `(stride, n_c, n_fft)`."""
    max_ab = max(a, b)
    unclipped = max(3, int(np.ceil(5.5 * max_ab)) + 1)
    if unclipped <= size // 2:
        return None
    min_ab = min(a, b)
    w_need = size + 2 * unclipped
    n_target = max(size, 256)
    s_want = max(1, int(np.ceil(w_need / n_target)))
    s_safe = max(1, int(min_ab // 12.0))
    s = min(s_want, s_safe)
    size_c = int(np.ceil(size / s))
    r_c = max(3, int(np.ceil(5.5 * max_ab / s)) + 1)
    n_c = size_c + 2 * r_c
    n_c += n_c % 2
    if n_c > 1024:
        # Relax coarsening up to the Gaussian Nyquist limit (b_c >= 2.5 px) before clamping n_c.
        s_nyq = max(1, int(min_ab // 2.5))
        s_cap = max(1, int(np.ceil(w_need / 1016.0)))
        s_relaxed = min(s_want, s_nyq, s_cap)
        if s_relaxed > s:
            s = s_relaxed
            size_c = int(np.ceil(size / s))
            r_c = max(3, int(np.ceil(5.5 * max_ab / s)) + 1)
            n_c = size_c + 2 * r_c
            n_c += n_c % 2
        if n_c > 1024:
            n_c = 1024
    max_dist = (n_c + size_c) // 2
    r_fft = min(r_c, 2048)
    n_fft = _next_smooth_even(max(2 * r_fft + 2, max_dist + r_fft + 2, n_c))
    return s, n_c, n_fft


def _convolve_restored_wide(
    plane_c: np.ndarray, size: int, s: int, n_fft: int, a: float, b: float, pa: float
) -> np.ndarray:
    """Linear (wrap-free) restoring convolution on an unclipped wide grid, resampled to `size`."""
    n_c = plane_c.shape[0]
    a_c, b_c = a / s, b / s
    transfer_r = _restoring_transfer_r32(
        n_fft, float(f"{float(a_c):.10g}"), float(f"{float(b_c):.10g}"), round(pa, 9)
    )
    padded = np.zeros((n_fft, n_fft), dtype=np.float32)
    padded[:n_c, :n_c] = plane_c.astype(np.float32, copy=False)
    spec = np.fft.rfft2(padded) * transfer_r
    if s == 1:
        start = n_c // 2 - size // 2
        crop_c = slice(start, start + size)
        return np.fft.irfft2(spec, s=(n_fft, n_fft))[crop_c, crop_c]
    coords = n_c // 2 + (np.arange(size, dtype=np.float64) - size // 2) / s
    ky = np.fft.fftfreq(n_fft)
    kx = np.fft.rfftfreq(n_fft)
    twice = np.full(len(kx), 2.0)
    twice[0] = 1.0
    if n_fft % 2 == 0:
        twice[-1] = 1.0
    ey = np.exp(2j * np.pi * np.outer(coords, ky)).astype(np.complex64)
    ex = (np.exp(2j * np.pi * np.outer(kx, coords)) * twice[:, None]).astype(np.complex64)
    return (ey @ spec.astype(np.complex64) @ ex).real / (n_fft * n_fft)


@lru_cache(maxsize=16)
def _grid_box_and_response(
    n: int, gridding: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    k = np.fft.fftfreq(n)
    box = np.outer(np.sinc(k), np.sinc(k))
    half = n // 2 + 1
    box_r32 = np.ascontiguousarray(box[:, :half], dtype=np.float32)
    box_sq32 = np.ascontiguousarray(box**2, dtype=np.float32)
    if gridding == "nearest":
        return box_r32, box_sq32, None
    resp = gridding_response(k, gridding)
    inv_resp32 = np.ascontiguousarray(1.0 / np.outer(resp, resp), dtype=np.float32)
    return box_r32, box_sq32, inv_resp32


_DIRTY_TRANSFER_LOCK = threading.Lock()
_DIRTY_TRANSFER_CACHE: OrderedDict[tuple[int, int, float, str], tuple[np.ndarray, np.ndarray]] = (
    OrderedDict()
)
_WHITE_RFFT_LOCK = threading.Lock()
_WHITE_RFFT_CACHE: OrderedDict[tuple[int, float, float, float, float, int], np.ndarray] = (
    OrderedDict()
)


def _dirty_channel_grid_freq(f_ch: float, mean_freq: float, step: float = 0.005) -> float:
    """Quantize dirty-beam UV frequency into logarithmic slabs (default 0.5%, +/-0.25%)."""
    bucket = round(float(np.log(f_ch / mean_freq)) / step)
    if bucket == 0:
        return float(mean_freq)
    return round(float(mean_freq * np.exp(bucket * step)), 6)


def _channel_noise_grid_freq(f_ch: float, mean_freq: float, narrow: bool, view: str) -> float:
    """Return the UV-grid frequency for single-channel noise/dirty rendering (M4).

    Shared by 2-D single-channel previews and 3-D FITS cube exports so wideband
    restored cubes grid noise at exact ``f_ch`` (matching 2-D single-channel
    previews) instead of snapping to 5 coarse sub-bands, narrowband restored
    cubes reuse ``mean_freq``, and dirty views share 0.5% logarithmic slabs.
    """
    if view == "restored":
        return float(mean_freq) if narrow else float(f_ch)
    return _dirty_channel_grid_freq(float(f_ch), float(mean_freq))


def _uv_grid_key(imaging, n, cs, noise, freqs):
    """Cache key of a preview uv grid: imaging (dirty-beam) and/or noise-power grids."""
    return ("imaging" if imaging else "noise", n, cs, bool(noise), freqs)


def _cached_dirty_transfer_r32(
    g: np.ndarray, sw: float, gridding: str, *, cache: bool = True
) -> np.ndarray:
    n = g.shape[0]
    key = (id(g), n, float(sw), gridding)
    if cache:
        with _DIRTY_TRANSFER_LOCK:
            hit = _DIRTY_TRANSFER_CACHE.get(key)
            if hit is not None and hit[0] is g:
                _DIRTY_TRANSFER_CACHE.move_to_end(key)
                return hit[1]
    box_r32, _, inv_resp32 = _grid_box_and_response(n, gridding)
    scale = np.float32((n * n) / sw)
    if inv_resp32 is None:
        transfer_r32 = np.ascontiguousarray(g[:, : n // 2 + 1] * scale * box_r32, dtype=np.float32)
    else:
        # Deapodize the impulse response in float32 via rfft2/irfft2.
        imp = irfft2((g[:, : n // 2 + 1] * scale).astype(np.complex64), s=(n, n))
        transfer_r32 = np.ascontiguousarray(rfft2(imp * inv_resp32) * box_r32, dtype=np.complex64)
    if cache:
        # Store `g` alongside `transfer_r32` so CPython/NumPy can never recycle `id(g)`
        # while this cache entry is live.
        with _DIRTY_TRANSFER_LOCK:
            _DIRTY_TRANSFER_CACHE[key] = (g, transfer_r32)
            _DIRTY_TRANSFER_CACHE.move_to_end(key)
            while len(_DIRTY_TRANSFER_CACHE) > 8:
                _DIRTY_TRANSFER_CACHE.popitem(last=False)
    return transfer_r32


def _cached_white_rfft_c64(
    size: int, cs: float, ef: float, cl: float, cm: float, seed: int
) -> np.ndarray:
    key = (
        size,
        round(float(cs), 11),
        round(float(ef), 9),
        round(float(cl), 11),
        round(float(cm), 11),
        int(seed),
    )
    with _WHITE_RFFT_LOCK:
        hit = _WHITE_RFFT_CACHE.get(key)
        if hit is not None:
            _WHITE_RFFT_CACHE.move_to_end(key)
            return hit
    w_f32 = white_noise(size, cs, ef, cl, cm, seed).astype(np.float32, copy=False)
    w_rfft = rfft2(w_f32).astype(np.complex64, copy=False)
    with _WHITE_RFFT_LOCK:
        _WHITE_RFFT_CACHE[key] = w_rfft
        _WHITE_RFFT_CACHE.move_to_end(key)
        while len(_WHITE_RFFT_CACHE) > 8:
            _WHITE_RFFT_CACHE.popitem(last=False)
    return w_rfft


@dataclass
class SkyPreview:
    image: np.ndarray
    sigma_jy: float
    expected_sigma_jy: float
    pixel_averaged: bool
    cell_arcsec: float
    center_l_deg: float
    center_m_deg: float
    frequencies_mhz: np.ndarray
    frequency_shares: np.ndarray
    unit: str
    view: str
    fov_deg: float
    channel: int | None
    gridding: str
    provenance: Provenance = Provenance.ESTIMATE
    stokes: str = "I"
    beam_maj_arcsec: float | None = None
    beam_min_arcsec: float | None = None
    beam_pa_deg: float | None = None
    residuals: object | None = None  # residuals.ResidualLayer when CLEAN residuals are drawn
    smearing: object | None = None  # smearing.SmearingMeta when realistic smearing is enabled
    calibration: object | None = None  # calerrors.CalibrationMeta in the observed views
    pb_corrected: bool = False
    pb_cutoff: float = DEFAULT_PB_CUTOFF
    pb_noise_jy: np.ndarray | None = None


_STOKES_SEED_OFFSET = {"I": 0, "Q": 100_000, "U": 200_000, "V": 300_000}


def _smeared_restored_plane(
    run,
    models,
    singleton_flux: float,
    freqs,
    shares,
    n: int,
    cs: float,
    cl: float,
    cm: float,
    stokes: str,
    smear_mod,
    *,
    effective_beam=None,
    chan_width_mhz: float | None = None,
) -> np.ndarray:
    """Build a strictly non-negative Jy/pixel plane with per-source & tiled parallelogram smearing.

    Unlike unwindowed Fourier Dirac-delta placement (which aliases against an under-sampled
    restoring beam into Dirichlet crosses when zoomed out), midpoint quadrature along each
    source's bandwidth and time segments deposits strictly positive weights onto the pixel grid,
    guaranteeing zero crosses or negative undershoots at every zoom while conserving flux.
    """
    from dataclasses import replace as dc_replace

    ra0, dec0 = float(run.center.ra.deg), float(run.center.dec.deg)
    f_hz = np.asarray(freqs, dtype=np.float64) * 1e6
    sh = np.asarray(shares, dtype=np.float64)
    beam = effective_beam or resolve_primary_beam(run)

    half_deg = 0.5 * n * cs
    ce = np.array([cl - half_deg, cl + half_deg, cl - half_deg, cl + half_deg])
    cn = np.array([cm - half_deg, cm - half_deg, cm + half_deg, cm + half_deg])
    (cxbw, cybw), _ = smear_mod.vectors_px(ce, cn, cs)
    c_segs = smear_mod.time_segments_px(ce, cn, cs)
    max_ct = float(np.max([np.hypot(cxt, cyt) for _, cxt, cyt in c_segs]))
    margin = max(32.0, float(0.5 * (np.max(np.hypot(cxbw, cybw)) + max_ct)) + 16.0)

    cat_plane = np.zeros((n, n), dtype=np.float64)
    ext_and_img_models = []

    for m in models:
        cols = getattr(m, "source_columns", None) if m.kind == "component_sky_model" else None
        if cols is None:
            ext_and_img_models.append(m)
            continue
        east_all, north_all = off_deg(cols.ra, cols.dec, ra0, dec0)
        x_all = n // 2 - (east_all - cl) / cs
        y_all = n // 2 - (north_all - cm) / cs
        keep = (
            np.isfinite(east_all)
            & np.isfinite(north_all)
            & (np.minimum(x_all, y_all) >= -margin)
            & (np.maximum(x_all, y_all) <= n + margin)
        )
        if stokes == "V":
            keep &= cols.flux_v != 0
        elif stokes in ("Q", "U"):
            keep &= (cols.flux_q != 0) | (cols.flux_u != 0)
        if not keep.any():
            continue
        keep_idx = np.flatnonzero(keep)
        rfk = cols.ref_freq[keep_idx]
        safe_ref = np.where(rfk > 0, rfk, 1.0)
        ratio = np.where(rfk > 0, f_hz[:, None] / safe_ref, 1.0)
        spec_f = stokes_flux_columns(cols, keep_idx, f_hz, stokes) * (
            ratio ** cols.spec_index[keep_idx]
        )
        spec_f *= beam.power_2d(east_all[keep_idx], north_all[keep_idx], f_hz[:, None])
        flux_vis = sh @ spec_f

        maj_px = cols.major_axis[keep_idx] / (3600.0 * cs)
        is_comp = maj_px < 1.2
        comp_local = np.flatnonzero(is_comp)
        if len(comp_local):
            ec = east_all[keep_idx[comp_local]]
            nc = north_all[keep_idx[comp_local]]
            xc = x_all[keep_idx[comp_local]]
            yc = y_all[keep_idx[comp_local]]
            fc = flux_vis[comp_local]
            (xbw, ybw), _ = smear_mod.vectors_px(ec, nc, cs)
            l1 = np.hypot(xbw, ybw)
            m1_raw = _splat_axis_count(l1)
            radix = 131072
            for w_seg, xt, yt in smear_mod.time_segments_px(ec, nc, cs):
                fc_seg = fc * w_seg
                l2 = np.hypot(xt, yt)
                m2_raw = _splat_axis_count(l2)
                m1_arr, m2_arr = _cap_splat_pair(m1_raw, m2_raw)
                unsm = (m1_arr == 1) & (m2_arr == 1)
                if unsm.any():
                    _splat(cat_plane, xc[unsm], yc[unsm], fc_seg[unsm])
                sm_idx = np.flatnonzero(~unsm)
                if len(sm_idx):
                    pairs = m1_arr[sm_idx] * radix + m2_arr[sm_idx]
                    for code in np.unique(pairs):
                        m1_v, m2_v = int(code // radix), int(code % radix)
                        sel_all = sm_idx[pairs == code]
                        s1, w1 = _splat_box_rule(m1_v)
                        s2, w2 = _splat_box_rule(m2_v)
                        w12 = w1[None, :, None] * w2[None, None, :]
                        chunk_src = max(1, 65536 // max(1, m1_v * m2_v))
                        for c0 in range(0, len(sel_all), chunk_src):
                            sel = sel_all[c0 : c0 + chunk_src]
                            sx = (
                                xc[sel, None, None]
                                + xbw[sel, None, None] * s1[None, :, None]
                                + xt[sel, None, None] * s2[None, None, :]
                            )
                            sy = (
                                yc[sel, None, None]
                                + ybw[sel, None, None] * s1[None, :, None]
                                + yt[sel, None, None] * s2[None, None, :]
                            )
                            sf = fc_seg[sel, None, None] * w12
                            _splat(cat_plane, sx.ravel(), sy.ravel(), sf.ravel())

        ext_local = np.flatnonzero(~is_comp)
        if len(ext_local):
            scale = np.zeros(len(cols.flux_i), dtype=np.float64)
            scale[keep_idx[ext_local]] = 1.0
            new_cols = dc_replace(
                cols,
                flux_i=cols.flux_i * scale,
                flux_q=cols.flux_q * scale,
                flux_u=cols.flux_u * scale,
                flux_v=cols.flux_v * scale,
            )
            m_ext = dc_replace(m)
            object.__setattr__(m_ext, "_source_columns", new_cols)
            ext_and_img_models.append(m_ext)

    if singleton_flux:
        _splat(cat_plane, n // 2 + cl / cs, n // 2 + cm / cs, singleton_flux)

    if ext_and_img_models:
        img_plane = model_plane(
            run,
            ext_and_img_models,
            freqs,
            shares,
            n,
            cs,
            cl,
            cm,
            True,
            stokes=stokes,
            effective_beam=beam,
            chan_width_mhz=chan_width_mhz,
        )
        if img_plane.any():
            cat_plane += smear_plane_batched(img_plane, smear_mod, cs, cl, cm)
    return cat_plane.astype(np.float32, copy=False)


def _preview_pb_map(beam, freqs, shares, size, cs, cl, cm):
    offset = (np.arange(size) - size // 2) * cs
    east, north = cl - offset[None, :], cm - offset[:, None]
    return sum(
        share * beam.power_2d(east, north, freq * 1e6)
        for freq, share in zip(freqs, shares, strict=True)
    )


def preview_beam_profile(beam, freqs, shares, cutoff):
    """Sample azimuth out to twice its widest FWHM or beyond the cutoff."""
    frequencies_hz = tuple(float(freq) * 1e6 for freq in freqs)
    horizon = np.pi / 2

    def power(theta):
        return sum(
            share * beam.power(theta, freq, axis="az")
            for freq, share in zip(frequencies_hz, shares, strict=True)
        )

    if len(frequencies_hz) == 1:
        if cutoff > 0.0:
            circles = beam.circles_deg(frequencies_hz[0], cutoff=cutoff, axis="az")
        else:
            circles = {
                "fwhm_radius_deg": 0.5 * beam.fwhm_deg(frequencies_hz[0], axis="az"),
                "cutoff_radius_deg": None,
                "cutoff": 0.0,
            }
        extent = min(horizon, np.deg2rad(4 * circles["fwhm_radius_deg"]))
    else:
        widest = max(beam.fwhm_deg(f, axis="az") for f in frequencies_hz)
        extent = min(horizon, np.deg2rad(2 * widest))
        if cutoff > 0.0:
            # Find the main-lobe crossing before sizing the sampled profile. A small
            # API cutoff may extend beyond twice the broadest beam's FWHM.
            search_extent = extent
            cutoff_radius = _first_crossing_radius(power, cutoff, search_extent)
            while cutoff_radius == search_extent and search_extent < horizon:
                search_extent = min(horizon, 2 * search_extent)
                cutoff_radius = _first_crossing_radius(power, cutoff, search_extent)
            cutoff_radius_deg: float | None = float(np.rad2deg(cutoff_radius))
        else:
            cutoff_radius_deg = None
        circles = {
            "fwhm_radius_deg": float(np.rad2deg(_first_crossing_radius(power, 0.5, extent))),
            "cutoff_radius_deg": cutoff_radius_deg,
            "cutoff": float(cutoff),
        }
    if circles["cutoff_radius_deg"] is not None:
        extent = min(horizon, max(extent, np.deg2rad(1.05 * circles["cutoff_radius_deg"])))
    theta = np.linspace(0.0, extent, 97)
    return {
        **circles,
        "max_radius_deg": float(np.rad2deg(extent)),
        "valid_down_to_power": beam.valid_down_to_power,
        "power": power(theta).round(6).tolist(),
        "pa_deg": beam.parallactic_angle_deg,
        "sin_elevation": (
            float(np.sin(np.deg2rad(beam.default_elevation_deg)))
            if beam.projection == "planar" and beam.default_elevation_deg is not None
            else 1.0
        ),
    }


def render_sky_preview(
    run,
    tag,
    psf,
    weights,
    continuum_rms_jy,
    *,
    channel_rms_jy=None,
    size=256,
    zoom=1.0,
    center_l_deg=0.0,
    center_m_deg=0.0,
    view="restored",
    channel=None,
    noise=None,
    seed=1,
    models=None,
    gridding="kaiser_bessel",
    exact=False,
    uv_grid_cache=None,
    residuals=False,
    smearing=False,
    calibration=None,
    pb_corrected: bool = False,
    pb_cutoff: float | None = None,
    effective_beam=None,
):
    """Render a preview. An optional geometry-scoped cache accepts (sampling_key, build_grid).

    The dirty view always renders the whole sky through the dirty beam on padded grids (see
    `residuals.py`): every source out to 1.5 image widths, compact sources placed exactly. It
    does not depend on `residuals`. With `residuals`, the restored view restores only the flux
    CLEAN removes and adds what it leaves behind (flux outside the imaged field and inside flux
    below the estimated CLEAN depth) convolved with the dirty beam.
    """
    if not 2 <= size <= 1024 or zoom <= 0 or view not in ("model", "apparent", "restored", "dirty"):
        raise ValueError("Invalid preview size, zoom or view")
    pflags = pass_imaging_flags(run, tag)
    stokes = pflags.pol
    resolved_pb_cutoff = (
        float(pb_cutoff)
        if pb_cutoff is not None
        else (pflags.pb_limit if pflags.pb_limit is not None else DEFAULT_PB_CUTOFF)
    )
    ef = run.geometries[tag].effective_fov_deg
    cs = ef / (size * zoom)
    cl, cm = (np.floor(c / cs + 0.5) * cs for c in (center_l_deg, center_m_deg))
    freqs, shares = spec_freqs(run, weights, channel, tag=tag)
    n_out = effective_cube_channels(run, tag)
    df_out_mhz = float(run.grid.bandwidth_mhz) / n_out if channel is not None else None
    if channel is not None:
        ch_maj, ch_min, ch_pa = channel_psf_axes(
            run, tag, weights, psf, float(freqs[0]), gridding=gridding, exact=exact
        )
    else:
        ch_maj, ch_min, ch_pa = float(psf.maj_arcsec), float(psf.min_arcsec), float(psf.pa_deg)
    if view == "restored" and pflags.beam_size > 0:
        eff_maj = eff_min = float(pflags.beam_size)
        eff_pa = 0.0
    else:
        eff_maj, eff_min, eff_pa = ch_maj, ch_min, ch_pa
    observed = view in ("restored", "dirty")
    if pb_corrected and not observed:
        raise ValueError("Primary-beam correction requires a restored or dirty view")
    beam = effective_beam or resolve_primary_beam(run, weights=weights)
    n = size * 2 if observed else size
    sky = run.models if models is None else models
    split = ctx = None
    draw_cal = observed and calibration is not None and calibration.active
    do_split = view == "dirty" or (residuals and view == "restored")
    if do_split or draw_cal:
        from .residuals import SplitContext, generated_singleton, prepare_split

        if do_split and models is None and not run.models:
            single = generated_singleton(run, stokes)
            sky = tuple(sky) + ((single,) if single is not None else ())
        sim_noise = run.config.noise_injection.enabled or run.config.noise_rms_start is not None
        rms_sim = 0.0
        if sim_noise and continuum_rms_jy is not None:
            per_channel = np.sqrt(n_out) if channel is not None else 1
            rms_sim = continuum_rms_jy * per_channel
            if channel is not None and channel_rms_jy is not None:
                rms_sim = channel_rms_jy
        ctx = SplitContext(
            run,
            tag,
            weights,
            tuple(float(f) for f in freqs),
            tuple(float(s) for s in shares),
            stokes,
            (eff_maj, eff_min, eff_pa),
            (ch_maj, ch_min, ch_pa),
            gridding=gridding,
            exact=exact,
            channel_freq_mhz=float(freqs[0]) if channel is not None else None,
            grid_cache=uv_grid_cache,
            smearing=bool(smearing),
            effective_beam=beam,
            chan_width_mhz=df_out_mhz,
        )
        if do_split:
            split = prepare_split(ctx, tuple(sky), rms_sim, dirty=view == "dirty")
    smear_mod = smear_meta = None
    if smearing and observed:
        f_eff = float(np.dot(freqs, shares))
        smear_mod = build_smearing_model(run, weights, eff_freq_mhz=f_eff)
        smear_meta = smear_mod.view_meta(
            float(cl),
            float(cm),
            0.5 * size * cs,
            eff_maj,
            beam_min_arcsec=eff_min,
            beam_pa_deg=eff_pa,
        )
    singleton = models is None and not run.models and len(run.config.source_flux_jy or ()) == 1
    singleton_flux = 0.0
    if singleton and split is None:
        gen_flux = {
            "I": run.config.source_flux_jy,
            "Q": run.config.stokes_q_jy,
            "U": run.config.stokes_u_jy,
            "V": run.config.stokes_v_jy,
        }.get(stokes)
        if gen_flux and len(gen_flux) == 1 and gen_flux[0]:
            singleton_flux = float(gen_flux[0])
    wide_params = None
    if view == "restored":
        a_rest, b_rest = np.array([eff_maj, eff_min]) * FWHM_TO_SIGMA / (cs * 3600)
        pa_rest = float(np.deg2rad(eff_pa))
        wide_params = _wide_restoring_params(size, float(a_rest), float(b_rest))
    plane_n = wide_params[1] if wide_params is not None else n
    plane_cs = wide_params[0] * cs if wide_params is not None else cs
    if smear_mod is not None and view == "restored":
        restored_models = (
            split.component_models(1.0 - split.fraction) + split.cleaned_images
            if split is not None
            else tuple(sky)
        )
        plane = _smeared_restored_plane(
            run,
            restored_models,
            singleton_flux,
            freqs,
            shares,
            plane_n,
            plane_cs,
            cl,
            cm,
            stokes,
            smear_mod,
            effective_beam=beam,
            chan_width_mhz=df_out_mhz,
        )
    elif split is not None and view == "restored":
        from .residuals import cleaned_plane

        plane = cleaned_plane(
            run,
            split,
            freqs,
            shares,
            plane_n,
            plane_cs,
            cl,
            cm,
            stokes,
            effective_beam=beam,
            chan_width_mhz=df_out_mhz,
        )
    elif split is not None:
        plane = None  # the dirty view is drawn entirely by the residual layer
    else:
        plane = model_plane(
            run,
            sky,
            freqs,
            shares,
            plane_n,
            plane_cs,
            cl,
            cm,
            view != "model",
            stokes=stokes,
            effective_beam=beam,
            chan_width_mhz=df_out_mhz,
        )
        if singleton_flux:
            # A generated singleton is represented at the resolved phase centre.
            _splat(
                plane, plane_n // 2 + cl / plane_cs, plane_n // 2 + cm / plane_cs, singleton_flux
            )
    sigma = expected_sigma = 0.0
    layer = cal_meta = None
    if observed:
        if noise is None:
            cfg = run.config
            noise = cfg.noise_injection.enabled or cfg.noise_rms_start is not None
        if noise and continuum_rms_jy is None:
            raise ValueError("OSKAR telescope-model noise requires a simulation")
        box_r32, box_sq32, _ = _grid_box_and_response(n, gridding)
        crop = slice(n // 2 - size // 2, n // 2 - size // 2 + size)
        if noise:
            grid_freqs = None
            if channel is not None:
                mean_f = float(run.channel_frequencies_mhz.mean())
                narrow = run.grid.bandwidth_mhz <= 0.05 * run.config.observation.frequency_mhz
                grid_freqs = (_channel_noise_grid_freq(float(freqs[0]), mean_f, narrow, view),)

            def build_grid():
                return grid_visibilities(
                    run,
                    weights,
                    n,
                    cs * 3600 / ARCSEC,
                    gridding,
                    exact,
                    noise=True,
                    clip=True,
                    imaging=False,
                    frequencies_mhz=grid_freqs,
                    rescale_gain=True,
                )[:4]

            key = _uv_grid_key(False, n, cs, True, grid_freqs)
            _, _, g2, sn = build_grid() if uv_grid_cache is None else uv_grid_cache(key, build_grid)
        if view == "restored":
            if wide_params is not None:
                s_w, _, n_fft_w = wide_params
                plane = _convolve_restored_wide(
                    plane, size, s_w, n_fft_w, float(a_rest), float(b_rest), pa_rest
                )
            else:
                transfer_r = _restoring_transfer_r32(
                    n,
                    float(f"{float(a_rest):.10g}"),
                    float(f"{float(b_rest):.10g}"),
                    round(pa_rest, 9),
                )
                plane_rfft = rfft2(plane.astype(np.float32, copy=False))
                plane = irfft2_crop(plane_rfft * transfer_r, n, crop)
        if split is not None:
            from .residuals import residual_layer

            layer = residual_layer(ctx, split, size=size, cs=cs, cl=cl, cm=cm)
            plane = layer.image if plane is None else plane + layer.image
        if calibration is not None:
            from .calerrors import calibration_layer, zero_meta

            if draw_cal:
                cal_sky = tuple(sky)
                if singleton and split is None:
                    single = generated_singleton(run, stokes)
                    if single is not None:
                        cal_sky += (single,)
                scatter, cal_meta = calibration_layer(
                    ctx, split, cal_sky, calibration, size=size, cs=cs, cl=cl, cm=cm
                )
                plane = plane * np.float32(calibration.coherence) + scatter
                if layer is not None and view == "restored":
                    layer.image = layer.image * np.float32(calibration.coherence)
            else:
                cal_meta = zero_meta(run, calibration)
        if noise:
            rms = continuum_rms_jy * (np.sqrt(n_out) if channel is not None else 1)
            if channel is not None and channel_rms_jy is not None:
                rms = channel_rms_jy
            pol_seed = seed + _STOKES_SEED_OFFSET.get(stokes, 0)
            actual_seed = pol_seed + (1000 + channel if channel is not None else 0)
            white_rfft = _cached_white_rfft_c64(size, cs, ef, cl, cm, actual_seed)
            half = n // 2 + 1
            tn_r32 = (np.sqrt(g2[:, :half]) * box_r32 * (n / (cs / (ef / 256)))).astype(
                np.float32, copy=False
            )
            residual = irfft2_crop(white_rfft * tn_r32, n, crop) * np.float32(rms / np.sqrt(sn))
            expected_sigma = float(rms * np.sqrt(np.sum(g2 * box_sq32, dtype=np.float64) / sn))
            sigma = float(residual.std(dtype=np.float64))
            plane = plane + residual
    corrected_noise = None
    if pb_corrected:
        pb_map = _preview_pb_map(beam, freqs, shares, size, cs, cl, cm)
        plane = pb_correct(plane, pb_map, cutoff=resolved_pb_cutoff)
        nominal_rms = channel_rms_jy if channel is not None else continuum_rms_jy
        if nominal_rms is None and channel is not None and continuum_rms_jy is not None:
            nominal_rms = continuum_rms_jy * np.sqrt(n_out)
        if nominal_rms is not None:
            corrected_noise = pb_noise_map(nominal_rms, pb_map, cutoff=resolved_pb_cutoff)
    with np.errstate(over="ignore"):
        img_f4 = plane.astype("f4")
    if pb_corrected:
        img_f4 = np.where(np.isfinite(img_f4), img_f4, np.nan).astype("f4", copy=False)
    return SkyPreview(
        img_f4,
        sigma,
        expected_sigma,
        observed and eff_min < 2 * cs * 3600,
        cs * 3600,
        cl,
        cm,
        freqs,
        shares,
        "Jy/beam" if observed else "Jy/pixel",
        view,
        cs * size,
        channel,
        gridding,
        stokes=stokes,
        beam_maj_arcsec=eff_maj,
        beam_min_arcsec=eff_min,
        beam_pa_deg=eff_pa,
        residuals=layer,
        smearing=smear_meta,
        calibration=cal_meta,
        pb_corrected=pb_corrected,
        pb_cutoff=resolved_pb_cutoff,
        pb_noise_jy=corrected_noise,
    )


MAX_FITS_CUBE_VOXELS = 64_000_000  # 256 MB float32 ceiling


def render_sky_preview_fits(
    run,
    tag,
    psf,
    weights,
    continuum_rms_jy,
    channel_rms_jy=None,
    size=256,
    zoom=1.0,
    center_l_deg=0.0,
    center_m_deg=0.0,
    view="restored",
    channel=None,
    noise=None,
    seed=1,
    models=None,
    gridding="kaiser_bessel",
    exact=False,
    uv_grid_cache=None,
    residuals=False,
    smearing=False,
    calibration=None,
    pb_corrected: bool = False,
    pb_cutoff: float | None = None,
    effective_beam=None,
) -> tuple[bytes, bool, int]:
    """Render the displayed sky preview viewport as a FITS image (2D) or spectral cube (3D).

    Automatically exports a 3D `(n_channels, size, size)` spectral cube whenever the
    active imaging pass uses `spectral_mode == "cube"` and `n_channels > 1`; otherwise
    exports the exact 2D image shown on screen (`render_sky_preview`, including the full-sky
    dirty view and enabled CLEAN residual and calibration layers). Returns
    `(fits_bytes, is_cube, n_channels)`.

    Cubes use the per-channel plain path: the model plane on the 2x padded preview grid
    convolved with one dirty (or restoring) transfer per channel. A per-channel full-sky
    rendering would cost one padded sidelobe grid per channel, so a dirty cube omits sources
    beyond the padded preview grid, places point sources with the bilinear splat, and never
    includes CLEAN residuals or calibration errors. The header records the omissions.
    """
    beam = effective_beam or resolve_primary_beam(run, weights=weights)
    observed = view in ("restored", "dirty")
    if pb_corrected and not observed:
        raise ValueError("Primary-beam correction requires a restored or dirty view")
    n_cube_chan = effective_cube_channels(run, tag)
    is_cube = run.spectral_modes.get(tag) == "cube" and n_cube_chan > 1
    pflags = pass_imaging_flags(run, tag)
    stokes = pflags.pol
    pb_cutoff = (
        float(pb_cutoff)
        if pb_cutoff is not None
        else (pflags.pb_limit if pflags.pb_limit is not None else DEFAULT_PB_CUTOFF)
    )
    ra0 = float(run.center.ra.deg)
    dec0 = float(run.center.dec.deg)
    active_models = run.models if models is None else models

    beams_hdu = None
    if not is_cube:
        prev = render_sky_preview(
            run,
            tag,
            psf,
            weights,
            continuum_rms_jy,
            channel_rms_jy=channel_rms_jy,
            size=size,
            zoom=zoom,
            center_l_deg=center_l_deg,
            center_m_deg=center_m_deg,
            view=view,
            channel=channel,
            noise=noise,
            seed=seed,
            models=models,
            gridding=gridding,
            exact=exact,
            uv_grid_cache=uv_grid_cache,
            residuals=residuals,
            smearing=smearing,
            calibration=calibration,
            pb_corrected=pb_corrected,
            pb_cutoff=pb_cutoff,
            effective_beam=beam,
        )
        cs = prev.cell_arcsec / 3600.0
        cl, cm = prev.center_l_deg, prev.center_m_deg
        data = np.ascontiguousarray(prev.image[::-1, :], dtype=np.float32)
        freq_hz = (
            float(prev.frequencies_mhz[0]) * 1e6
            if channel is not None
            else float(run.config.observation.frequency_mhz) * 1e6
        )
        unit = prev.unit
        eff_maj = prev.beam_maj_arcsec
        eff_min = prev.beam_min_arcsec
        eff_pa = prev.beam_pa_deg
        n_out_chan = 1
    else:
        n_chan = n_cube_chan
        if n_chan * size * size > MAX_FITS_CUBE_VOXELS:
            mb = (n_chan * size * size * 4) / (1024**2)
            raise ValueError(
                f"FITS cube would be {mb:.0f} MB ({n_chan} × {size} × {size}); "
                "switch preview resolution to 256 px or reduce the channel count."
            )
        valid_views = ("model", "apparent", "restored", "dirty")
        if not 2 <= size <= 1024 or zoom <= 0 or view not in valid_views:
            raise ValueError("Invalid preview size, zoom or view")
        ef = run.geometries[tag].effective_fov_deg
        cs = ef / (size * zoom)
        cl, cm = (float(np.floor(c / cs + 0.5) * cs) for c in (center_l_deg, center_m_deg))
        n = size * 2 if observed else size
        crop = slice(n // 2 - size // 2, n // 2 - size // 2 + size)
        mean_freq = float(run.channel_frequencies_mhz.mean())
        all_freqs, df_out_mhz = output_channel_frequencies_mhz(run, tag)
        narrow = run.grid.bandwidth_mhz <= 0.05 * run.config.observation.frequency_mhz

        if noise is None:
            cfg = run.config
            use_noise = cfg.noise_injection.enabled or cfg.noise_rms_start is not None
        else:
            use_noise = bool(noise)
        if observed and use_noise and continuum_rms_jy is None:
            raise ValueError("OSKAR telescope-model noise requires a simulation")

        unit = "Jy/beam" if observed else "Jy/pixel"
        fixed_beam = view == "restored" and pflags.beam_size > 0
        eff_maj = float(pflags.beam_size) if fixed_beam else float(psf.maj_arcsec)
        eff_min = float(pflags.beam_size) if fixed_beam else float(psf.min_arcsec)
        eff_pa = 0.0 if fixed_beam else float(psf.pa_deg)

        box_r32, _, _ = _grid_box_and_response(n, gridding)
        half = n // 2 + 1
        pol_seed = seed + _STOKES_SEED_OFFSET.get(stokes, 0)
        base_chan_rms = (
            channel_rms_jy
            if channel_rms_jy is not None
            else (continuum_rms_jy * np.sqrt(n_chan) if continuum_rms_jy is not None else 0.0)
        )
        if (
            use_noise
            and run.array.instrument == "LOW"
            and run.sefd is not None
            and run.sefd.formula
            and run.config.noise_rms_start is None
        ):
            obs_cfg = run.config.observation
            chan_rms_arr = np.array(
                [
                    weights.penalty
                    * sigma_natural_jy(
                        station_sefds(run.array, float(fc), df_out_mhz, run.low_model),
                        obs_cfg.observation_time_s,
                        df_out_mhz * 1e6,
                        run.config.noise_injection.eta_c,
                    )
                    for fc in all_freqs
                ],
                dtype=np.float64,
            )
        elif use_noise and run.config.noise_rms_start is not None:
            start = run.config.noise_rms_start
            end = run.config.noise_rms_end if run.config.noise_rms_end is not None else start
            nb = len(weights.density.natural)
            chan_rms_arr = np.array(
                [
                    weights.penalty
                    * range_slab_rms_jy(
                        start, end, nb, run.n_timesteps, run.grid.n_channels, n_chan, ch_i
                    )
                    for ch_i in range(n_chan)
                ],
                dtype=np.float64,
            )
        else:
            chan_rms_arr = np.full(n_chan, float(base_chan_rms or 0.0), dtype=np.float64)

        local_uv: OrderedDict[tuple, tuple] = OrderedDict()
        local_kernel: OrderedDict[tuple[float, float, float], np.ndarray] = OrderedDict()

        def _get_uv(f_key_mhz: float):
            key = _uv_grid_key(view == "dirty", n, cs, use_noise, (f_key_mhz,))
            if key in local_uv:
                local_uv.move_to_end(key)
                return local_uv[key]

            def build_grid():
                return grid_visibilities(
                    run,
                    weights,
                    n,
                    cs * 3600 / ARCSEC,
                    gridding,
                    exact,
                    noise=use_noise,
                    clip=True,
                    imaging=view == "dirty",
                    frequencies_mhz=(f_key_mhz,),
                    rescale_gain=True,
                )[:4]

            val = build_grid() if uv_grid_cache is None else uv_grid_cache(key, build_grid)
            local_uv[key] = val
            while len(local_uv) > 6:
                local_uv.popitem(last=False)
            return val

        def _get_restoring(maj: float, mn: float, pa_deg: float) -> np.ndarray:
            key_r = (round(maj, 5), round(mn, 5), round(pa_deg, 4))
            if key_r in local_kernel:
                local_kernel.move_to_end(key_r)
                return local_kernel[key_r]
            a, b = np.array([maj, mn]) * FWHM_TO_SIGMA / (cs * 3600)
            pa_q = round(float(np.deg2rad(pa_deg)), 9)
            kern_r32 = _restoring_transfer_r32(
                n, float(f"{float(a):.10g}"), float(f"{float(b):.10g}"), pa_q
            )
            local_kernel[key_r] = kern_r32
            while len(local_kernel) > 8:
                local_kernel.popitem(last=False)
            return kern_r32

        if observed and not fixed_beam:
            maj_arr, min_arr, pa_arr = channel_psf_table(
                run, tag, weights, psf, all_freqs, gridding=gridding, exact=exact
            )
        else:
            maj_arr = np.full(n_chan, eff_maj, dtype=np.float64)
            min_arr = np.full(n_chan, eff_min, dtype=np.float64)
            pa_arr = np.full(n_chan, eff_pa, dtype=np.float64)

        local_tn: OrderedDict[float, np.ndarray] = OrderedDict()
        cube = np.empty((n_chan, size, size), dtype=np.float32)
        gen_flux = {
            "I": run.config.source_flux_jy,
            "Q": run.config.stokes_q_jy,
            "U": run.config.stokes_u_jy,
            "V": run.config.stokes_v_jy,
        }.get(stokes)
        has_singleton = (
            models is None and not run.models and gen_flux and len(gen_flux) == 1 and gen_flux[0]
        )
        singleton_val = gen_flux[0] if has_singleton else 0.0
        noise_scale_geom = n / (cs / (ef / 256))

        for ch in range(n_chan):
            f_ch = float(all_freqs[ch])
            wide_ch = None
            a_ch = b_ch = pa_ch = 0.0
            if view == "restored":
                maj_ch = float(maj_arr[ch])
                min_ch = float(min_arr[ch])
                pa_ch_deg = float(pa_arr[ch])
                a_ch = float(maj_ch * FWHM_TO_SIGMA / (cs * 3600))
                b_ch = float(min_ch * FWHM_TO_SIGMA / (cs * 3600))
                pa_ch = float(np.deg2rad(pa_ch_deg))
                wide_ch = _wide_restoring_params(size, a_ch, b_ch)
            ch_n = wide_ch[1] if wide_ch is not None else n
            ch_cs = wide_ch[0] * cs if wide_ch is not None else cs
            if observed and smearing:
                smear_ch = build_smearing_model(run, weights, eff_freq_mhz=f_ch)
                plane = _smeared_restored_plane(
                    run,
                    active_models,
                    singleton_val,
                    np.array([f_ch]),
                    np.array([1.0]),
                    ch_n,
                    ch_cs,
                    cl,
                    cm,
                    stokes,
                    smear_ch,
                    effective_beam=beam,
                    chan_width_mhz=df_out_mhz,
                )
            else:
                plane = model_plane(
                    run,
                    active_models,
                    np.array([f_ch]),
                    np.array([1.0]),
                    ch_n,
                    ch_cs,
                    cl,
                    cm,
                    view != "model",
                    stokes=stokes,
                    effective_beam=beam,
                    chan_width_mhz=df_out_mhz,
                )
                if singleton_val:
                    _splat(plane, ch_n // 2 + cl / ch_cs, ch_n // 2 + cm / ch_cs, singleton_val)
            if observed:
                f_grid = _channel_noise_grid_freq(f_ch, mean_freq, narrow, view)
                if view == "dirty" or use_noise:
                    g, sw, g2, sn = _get_uv(f_grid)
                if wide_ch is not None:
                    plane = _convolve_restored_wide(
                        plane, size, wide_ch[0], wide_ch[2], a_ch, b_ch, pa_ch
                    )
                    if use_noise:
                        tn_base = local_tn.get(f_grid)
                        if tn_base is None:
                            tn_base = (
                                np.sqrt(g2[:, :half]) * box_r32 * (noise_scale_geom / np.sqrt(sn))
                            ).astype(np.float32, copy=False)
                            local_tn[f_grid] = tn_base
                            while len(local_tn) > 6:
                                local_tn.popitem(last=False)
                        else:
                            local_tn.move_to_end(f_grid)
                        white_f32 = white_noise(size, cs, ef, cl, cm, pol_seed + 1000 + ch).astype(
                            np.float32, copy=False
                        )
                        noise_spec = np.fft.rfft2(white_f32) * (
                            tn_base * np.float32(chan_rms_arr[ch])
                        )
                        plane = plane + np.fft.irfft2(noise_spec, s=(n, n))[crop, crop]
                else:
                    if view == "dirty":
                        transfer_r = _cached_dirty_transfer_r32(g, sw, gridding, cache=True)
                    else:
                        transfer_r = _get_restoring(maj_ch, min_ch, pa_ch_deg)
                    plane_rfft = rfft2(plane.astype(np.float32, copy=False))
                    spec_c64 = plane_rfft * transfer_r
                    if use_noise:
                        tn_base = local_tn.get(f_grid)
                        if tn_base is None:
                            tn_base = (
                                np.sqrt(g2[:, :half]) * box_r32 * (noise_scale_geom / np.sqrt(sn))
                            ).astype(np.float32, copy=False)
                            local_tn[f_grid] = tn_base
                            while len(local_tn) > 6:
                                local_tn.popitem(last=False)
                        else:
                            local_tn.move_to_end(f_grid)
                        white_f32 = white_noise(size, cs, ef, cl, cm, pol_seed + 1000 + ch).astype(
                            np.float32, copy=False
                        )
                        spec_c64 = spec_c64 + rfft2(white_f32) * (
                            tn_base * np.float32(chan_rms_arr[ch])
                        )
                    plane = irfft2_crop(spec_c64, n, crop)
            if pb_corrected:
                pb_map = _preview_pb_map(beam, (f_ch,), (1.0,), size, cs, cl, cm)
                plane = pb_correct(plane, pb_map, cutoff=pb_cutoff)
            with np.errstate(over="ignore"):
                ch_f4 = plane[::-1, :].astype(np.float32, copy=False)
            if pb_corrected:
                ch_f4 = np.where(np.isfinite(ch_f4), ch_f4, np.nan).astype(np.float32, copy=False)
            cube[ch] = ch_f4

        if observed and not fixed_beam:
            beams_hdu = fits.BinTableHDU.from_columns(
                [
                    fits.Column(
                        name="BMAJ",
                        format="E",
                        unit="arcsec",
                        array=maj_arr.astype(np.float32),
                    ),
                    fits.Column(
                        name="BMIN",
                        format="E",
                        unit="arcsec",
                        array=min_arr.astype(np.float32),
                    ),
                    fits.Column(
                        name="BPA",
                        format="E",
                        unit="deg",
                        array=pa_arr.astype(np.float32),
                    ),
                    fits.Column(
                        name="CHAN",
                        format="J",
                        array=np.arange(n_chan, dtype=np.int32),
                    ),
                    fits.Column(
                        name="POL",
                        format="J",
                        array=np.zeros(n_chan, dtype=np.int32),
                    ),
                ],
                name="BEAMS",
            )
            beams_hdu.header["NCHAN"] = n_chan
            beams_hdu.header["NPOL"] = 1

        data = cube
        freq_hz = float(all_freqs[0]) * 1e6
        n_out_chan = n_chan

    hdu = fits.PrimaryHDU(data=data)
    hdr = hdu.header
    hdr["BUNIT"] = (unit, "Brightness unit")
    hdr["CTYPE1"] = ("RA---SIN", "Right Ascension (orthographic SIN)")
    hdr["CUNIT1"] = "deg"
    hdr["CRVAL1"] = (ra0, "[deg] Phase centre RA")
    hdr["CRPIX1"] = (float(size // 2) + cl / cs + 1.0, "Reference pixel on axis 1")
    hdr["CDELT1"] = (-float(cs), "[deg] Pixel scale on axis 1")
    hdr["CTYPE2"] = ("DEC--SIN", "Declination (orthographic SIN)")
    hdr["CUNIT2"] = "deg"
    hdr["CRVAL2"] = (dec0, "[deg] Phase centre Dec")
    hdr["CRPIX2"] = (float(size - size // 2) - cm / cs, "Reference pixel on axis 2")
    hdr["CDELT2"] = (float(cs), "[deg] Pixel scale on axis 2")
    hdr["LONPOLE"] = (180.0, "[deg] Native longitude of celestial pole")
    hdr["RADESYS"] = "ICRS"
    hdr["SPECSYS"] = ("TOPOCENT", "Topocentric correlator frequency frame")
    if is_cube:
        df_hz = float(df_out_mhz) * 1e6
        hdr["CTYPE3"] = ("FREQ", "Observed frequency")
        hdr["CUNIT3"] = "Hz"
        hdr["CRPIX3"] = 1.0
        hdr["CRVAL3"] = (freq_hz, "[Hz] Frequency of channel 1")
        hdr["CDELT3"] = (df_hz, "[Hz] Channel width")
    else:
        hdr["FREQ"] = (freq_hz, "[Hz] Observing frequency")
    if view in ("restored", "dirty") and eff_maj is not None and eff_min is not None:
        hdr["BMAJ"] = (float(eff_maj) / 3600.0, "[deg] Beam major FWHM")
        hdr["BMIN"] = (float(eff_min) / 3600.0, "[deg] Beam minor FWHM")
        hdr["BPA"] = (float(eff_pa or 0.0), "[deg] Beam position angle")
    if beams_hdu is not None:
        hdr["CASAMBM"] = (True, "Per-channel beams in BEAMS extension")
    hdr["TELESCOP"] = run.array.name
    hdr["STOKES"] = (stokes, "Stokes parameter")
    hdr["ORIGIN"] = "skasim-planner"
    hdr["COMMENT"] = (
        f"skasim-planner preview export: tag={tag}, view={view}, "
        f"stokes={stokes}, zoom={zoom:g}, gridding={gridding}"
    )
    if is_cube and view == "dirty":
        hdr["HISTORY"] = "Dirty cube: per-channel preview path. Sources beyond the 2x padded"
        hdr["HISTORY"] = "preview grid are omitted (the 2D dirty view draws them)."
    elif is_cube and residuals and view == "restored":
        hdr["HISTORY"] = "Cube export does not include the CLEAN residual layer."
    elif residuals and view == "restored":
        hdr["HISTORY"] = "Includes the estimated CLEAN residual layer (experimental)."
    if smearing and view in ("restored", "dirty"):
        hdr["HISTORY"] = "Includes realistic anisotropic bandwidth and time-average smearing."
    non_topo = sorted(
        {
            m.specsys.strip()
            for m in active_models
            if m.specsys and m.specsys.strip().upper() not in ("TOPOCENT", "TOPO")
        }
    )
    if non_topo:
        frames = ", ".join(non_topo)
        hdr["HISTORY"] = (
            f"SPECSYS is TOPOCENT; input model frame ({frames}) was used "
            "without Doppler conversion."
        )
    else:
        hdr["HISTORY"] = "SPECSYS is TOPOCENT (correlator frame; no Doppler conversion)."
    include_calibration = observed and calibration is not None and calibration.active
    if include_calibration:
        if is_cube:
            hdr["HISTORY"] = "Cube export omits the experimental calibration errors."
        else:
            cal = prev.calibration
            hdr["HISTORY"] = "Includes experimental scalar antenna calibration errors."
            hdr["CALAMP"] = (cal.amp_rms_pct, "Per-antenna amplitude RMS [%]")
            hdr["CALPHASE"] = (cal.phase_rms_deg, "Per-antenna phase RMS [deg]")
            hdr["CALINT"] = (cal.interval_s, "Calibration solution interval [s]")
            hdr["CALSEED"] = (cal.seed, "Calibration random seed")
    # Uncorrected, uncalibrated parity exports preserve the legacy FITS header.
    if beam.beam_model != "skasim" or pb_corrected or (include_calibration and not is_cube):
        hdr["PBMODEL"] = (beam.beam_model, "Planner primary beam model")
        hdr["PBCOR"] = (pb_corrected, "Primary beam correction applied")
        hdr["PBCUTOFF"] = (pb_cutoff, "Minimum primary beam power for correction")
        hdr["HISTORY"] = (
            "Divided by the effective primary beam. Pixels below PBCUTOFF are NaN."
            if pb_corrected
            else "Primary beam applied to the apparent sky before imaging."
            if view != "model"
            else "Intrinsic model view. The primary beam is not applied."
        )
    buf = io.BytesIO()
    hdul = fits.HDUList([hdu, beams_hdu]) if beams_hdu is not None else fits.HDUList([hdu])
    hdul.writeto(buf)
    return buf.getvalue(), is_cube, n_out_chan
