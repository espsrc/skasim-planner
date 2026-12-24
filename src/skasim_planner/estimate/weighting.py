"""Briggs visibility density, Gaussian uv taper, and projected baseline statistics."""

import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..flags import extra_from_import, parse_extra
from ..registry import C_M_S
from .primary_beam import station_beams_for_array
from .sensitivity import effective_cube_channels
from .uv import (
    ARCSEC,
    baseline_vectors,
    baseline_vectors_ordered,
    density_subband_freqs,
    dump_count,
    uv_chunks,
    uv_subband_freqs,
)


def visibility_natural_weights(array, sefds, noise_mode):
    i, j = np.triu_indices(array.n_stations, 1)
    if noise_mode != "inject":
        return np.ones(len(i))
    values = np.asarray(getattr(sefds, "value", sefds), dtype=float)
    w = 1 / (values[i] * values[j])
    return w / w.max()


@dataclass
class DensityGrid:
    grid: np.ndarray
    du: float
    natural: np.ndarray
    minuv: float
    maxuv: float
    n_timesteps: int
    dropped_fraction: float
    super_weight: float
    subband_cells: list[tuple[np.ndarray, np.ndarray]]

    effective_dropped_fraction: float = 0.0
    total_inside_weight: float = 0.0
    total_weight: float = 0.0
    frequencies_mhz: np.ndarray | None = None
    var_grid: np.ndarray | None = None
    noise_var: np.ndarray | None = None
    total_inv_var_weight: float = 0.0

    def cells(self, u, v):
        n = len(self.grid)
        idx_dtype = np.int32 if n <= 32768 else np.intp
        off = n // 2 + 0.5
        x = (u / self.du + off).astype(idx_dtype)
        y = (v / self.du + off).astype(idx_dtype)
        inside = (x > 0) & (x < n) & (y > 0) & (y < n)
        keep = inside
        if self.minuv or self.maxuv:
            r2 = u * u + v * v
            keep = inside & (r2 >= self.minuv**2)
            if self.maxuv:
                keep &= r2 <= self.maxuv**2
        y *= idx_dtype(n)
        y += x
        return y, keep, inside

    def _cells_xy_scaled(self, um, vm, uv_scale: float, *, apply_uv_cuts: bool = True):
        """Compute ``(x, y, keep, inside)`` directly from baseline-meter arrays `(um, vm)`."""
        n = len(self.grid)
        idx_dtype = np.int32 if n <= 32768 else np.intp
        s = uv_scale / self.du
        off = n // 2 + 0.5
        x = (um * s + off).astype(idx_dtype)
        y = (vm * s + off).astype(idx_dtype)
        inside = (x > 0) & (x < n) & (y > 0) & (y < n)
        keep = inside
        if apply_uv_cuts and (self.minuv or self.maxuv):
            if uv_scale == 0.0:
                keep = inside if not self.minuv else np.zeros_like(inside)
            else:
                r2_m = um * um + vm * vm
                inv_s2 = 1.0 / (uv_scale * uv_scale)
                keep = inside & (r2_m >= (self.minuv**2) * inv_s2)
                if self.maxuv:
                    keep &= r2_m <= (self.maxuv**2) * inv_s2
        return x, y, keep, inside


def _weighting_flags(run, block):
    imported = extra_from_import(block).extra
    return parse_extra(f"{imported} {run.extra_flags.get(block.tag, '')}")


def compute_density_grid(run, uv, tag, *, exact=False, frequencies_mhz=None):
    geo = run.geometries[tag]
    block = next(b for b in run.config.imaging if b.tag == tag)
    flags = _weighting_flags(run, block)
    nt = dump_count(run, exact, 16_000_000)
    lim = ARCSEC / (2 * geo.effective_cell_size_arcsec)
    fr_override = (
        np.asarray(frequencies_mhz, dtype=np.float64) if frequencies_mhz is not None else None
    )
    umax = (
        uv.umax
        if uv is not None
        else float(run.array.bmax_m * float(fr_override.max()) * 1e6 / C_M_S)
    )
    step = umax * run.up_sweep_rad / nt
    n = min(geo.effective_pixels, 2048)
    if nt < run.n_timesteps_up:
        n = min(n, max(128, int(3 * lim / max(step, 1e-9))))
    n = max(2, n - n % 2)
    grid = np.zeros((n, n))
    inv_var = visibility_natural_weights(
        run.array, run.sefd, "inject" if run.config.noise_injection.enabled else "none"
    )
    # Karabo OskarDirtyImager forms an unweighted sum (w_img = 1), ignoring the post-simulation
    # WEIGHT column written by inject_noise (ref-imaging.py:86-108).
    if block.imager == "oskar-dirty":
        natural = np.ones(len(inv_var), dtype=float)
        hetero_dirty = bool(
            run.config.noise_injection.enabled and len(inv_var) > 0 and np.ptp(inv_var) > 0
        )
    else:
        natural = inv_var
        hetero_dirty = False
    d = DensityGrid(
        grid, 2 * lim / n, natural, flags.minuv, flags.maxuv, nt, 0, geo.effective_pixels / n, []
    )
    drop = 0.0
    taper_alpha = (
        (np.pi * flags.taper / ARCSEC) ** 2 / (4.0 * np.log(2.0))
        if (block.imager == "wsclean" and flags.taper)
        else 0.0
    )
    has_eff_filter = bool(taper_alpha > 0.0 or d.maxuv > 0.0 or d.minuv > 0.0)
    eff_drop = 0.0
    fr = fr_override if fr_override is not None else density_subband_freqs(run, d.du)
    d.frequencies_mhz = fr
    nf = len(fr)
    track_subbands = fr_override is None and len(uv_subband_freqs(run)) > 1
    f_scales = np.asarray(fr, dtype=np.float64) * (1e6 / C_M_S)
    bx, by, bz, perm = baseline_vectors_ordered(run.array)
    nat_ordered = natural[perm]
    unit_weights = bool(np.all(nat_ordered == 1.0))
    noise_var = (1.0 / inv_var) if hetero_dirty else None
    var_ordered = noise_var[perm] if noise_var is not None else None
    var_grid = np.zeros((n, n), dtype=np.float64) if hetero_dirty else None
    var_target = var_grid.ravel() if var_grid is not None else None
    use_bincount = n <= 512
    n_cells = n * n
    n_idx = np.int32(n) if n <= 32768 else np.intp(n)

    sd, cd = np.sin(run.center.dec.rad), np.cos(run.center.dec.rad)
    nb = len(bx)
    block_t = max(1, min(nt, 512))
    block_b = max(1, min(nb, 65536 // block_t))

    if nf == 1 or not track_subbands:
        targets = [grid.ravel()] * nf
    else:
        bands = np.zeros((nf, n, n), dtype=np.float64)
        targets = [bands[k].ravel() for k in range(nf)]

    for t0 in range(0, nt, block_t):
        t1 = min(nt, t0 + block_t)
        h = run.sample_hour_angles(np.arange(t0, t1), nt)
        sh = np.sin(h)
        ch = np.cos(h)
        for b0 in range(0, nb, block_b):
            b1 = min(nb, b0 + block_b)
            bxb = bx[b0:b1, None]
            byb = by[b0:b1, None]
            bzb = bz[b0:b1, None]
            um = bxb * sh + byb * ch
            vm = (-sd) * (bxb * ch - byb * sh) + cd * bzb
            w_tile = None if unit_weights else np.broadcast_to(nat_ordered[b0:b1, None], um.shape)
            v_tile = (
                None if var_ordered is None else np.broadcast_to(var_ordered[b0:b1, None], um.shape)
            )
            for k in range(nf):
                # WSClean grids all inside-Nyquist visibilities before FinishGridding();
                # minuv/maxuv cuts are applied afterwards to the finished weight grid.
                x, y, _, inside = d._cells_xy_scaled(
                    um, vm, float(f_scales[k]), apply_uv_cuts=False
                )
                target = targets[k]
                if inside.all():
                    y *= n_idx
                    y += x
                    flat = y.ravel()
                    if use_bincount:
                        if unit_weights:
                            target += np.bincount(flat, minlength=n_cells)
                        else:
                            target += np.bincount(flat, weights=w_tile.ravel(), minlength=n_cells)
                    elif unit_weights:
                        np.add.at(target, flat, 1.0)
                    else:
                        np.add.at(target, flat, w_tile.ravel())
                    if var_target is not None:
                        if use_bincount:
                            var_target += np.bincount(
                                flat, weights=v_tile.ravel(), minlength=n_cells
                            )
                        else:
                            np.add.at(var_target, flat, v_tile.ravel())
                else:
                    if unit_weights:
                        drop += float(inside.size - int(np.count_nonzero(inside)))
                    else:
                        drop += float(w_tile[~inside].sum())
                    if has_eff_filter:
                        out_mask = ~inside
                        fs_k = float(f_scales[k])
                        r2_out = (um[out_mask] ** 2 + vm[out_mask] ** 2) * (fs_k * fs_k)
                        w_out = (
                            np.ones(r2_out.shape, dtype=np.float64)
                            if unit_weights
                            else w_tile[out_mask].astype(np.float64, copy=True)
                        )
                        if d.maxuv:
                            w_out = np.where(r2_out <= d.maxuv * d.maxuv, w_out, 0.0)
                        if d.minuv:
                            w_out = np.where(r2_out >= d.minuv * d.minuv, w_out, 0.0)
                        if taper_alpha > 0.0:
                            w_out = w_out * np.exp(-taper_alpha * r2_out)
                        eff_drop += float(w_out.sum())
                    if inside.any():
                        flat = y[inside] * n_idx + x[inside]
                        if use_bincount:
                            if unit_weights:
                                target += np.bincount(flat, minlength=n_cells)
                            else:
                                target += np.bincount(
                                    flat, weights=w_tile[inside], minlength=n_cells
                                )
                        elif unit_weights:
                            np.add.at(target, flat, 1.0)
                        else:
                            np.add.at(target, flat, w_tile[inside])
                        if var_target is not None:
                            if use_bincount:
                                var_target += np.bincount(
                                    flat, weights=v_tile[inside], minlength=n_cells
                                )
                            else:
                                np.add.at(var_target, flat, v_tile[inside])

    if nf > 1 and track_subbands:
        for k in range(nf):
            band_flat = bands[k].ravel()
            occupied = np.flatnonzero(band_flat)
            d.subband_cells.append((occupied, band_flat[occupied]))
            grid += bands[k]
    grid[1:, 1:] += grid[:0:-1, :0:-1].copy()
    if var_grid is not None:
        var_grid[1:, 1:] += var_grid[:0:-1, :0:-1].copy()
        d.var_grid = var_grid
        d.noise_var = noise_var
        d.total_inv_var_weight = 2 * float(inv_var.sum()) * nt * len(fr)
    total_weight = natural.sum() * nt * len(fr)
    d.dropped_fraction = drop / total_weight
    if not has_eff_filter:
        d.effective_dropped_fraction = d.dropped_fraction
    else:
        yy, xx = np.nonzero(grid)
        half = n // 2
        r2_in = ((xx - half) ** 2 + (yy - half) ** 2) * (d.du * d.du)
        w_in = grid[yy, xx].astype(np.float64, copy=True)
        if d.maxuv:
            w_in = np.where(r2_in <= d.maxuv * d.maxuv, w_in, 0.0)
        if d.minuv:
            w_in = np.where(r2_in >= d.minuv * d.minuv, w_in, 0.0)
        if taper_alpha > 0.0:
            w_in = w_in * np.exp(-taper_alpha * r2_in)
        eff_inside = float(w_in.sum())
        eff_drop_2 = 2.0 * eff_drop
        eff_tot = eff_inside + eff_drop_2
        d.effective_dropped_fraction = eff_drop_2 / eff_tot if eff_tot > 0.0 else 0.0
    d.total_weight = 2 * total_weight  # Include Hermitian conjugates (all visibilities).
    d.total_inside_weight = 2 * (total_weight - drop)  # Include Hermitian conjugates.
    return d


@dataclass(eq=False)
class Weights:
    density: DensityGrid
    gain: np.ndarray
    penalty: float
    las_arcsec: float
    shadow_fraction: float
    frequencies_mhz: np.ndarray
    subband_shares: np.ndarray
    uv_edges: np.ndarray
    natural_weight_histogram: np.ndarray
    weight_histogram: np.ndarray

    taper_arcsec: float = 0.0
    briggs_gain: np.ndarray | None = None
    fallback_gain: float = 1.0
    sample_baseline_weights: np.ndarray | None = None
    sample_time_weights: np.ndarray | None = None
    sample_uv: object = field(default=None, repr=False)
    #: Weighted visibilities as (u, v, weight, cell size), or None: use the uv tracks.
    beam_cells: Callable[[], tuple] | None = field(default=None, repr=False)
    #: Channels in ``beam_cells``.
    beam_frequencies_mhz: np.ndarray | None = field(default=None, repr=False)
    #: The gains are those of one output channel; others take them at the same baselines.
    per_channel: bool = False
    _channel_psf_cache: dict = field(default_factory=dict, repr=False, compare=False)

    def gain_on(self, uv):
        """Gain of the display samples ``uv`` (dump, sub-band, baseline)."""
        if not self.per_channel:
            return self.sample_gain(uv.u, uv.v)
        reference = float(self.density.frequencies_mhz[0])
        return np.stack(
            [
                self.sample_gain(uv.u[:, k], uv.v[:, k], density_scale=reference / float(f))
                for k, f in enumerate(uv.frequencies_mhz)
            ],
            axis=1,
        )

    def sample_gain(self, u, v, *, density_scale: float = 1.0):
        if density_scale == 1.0:
            idx, keep, _ = self.density.cells(u, v)
            if keep.all():
                return self.gain.ravel()[idx]
            out = np.zeros(u.shape, dtype=self.gain.dtype)
            if keep.any():
                out[keep] = self.gain.ravel()[idx[keep]]
            return out
        _, keep_true, _ = self.density.cells(u, v)
        out = np.zeros(u.shape, dtype=self.gain.dtype)
        if not keep_true.any():
            return out
        uk = np.asarray(u, dtype=np.float64)[keep_true]
        vk = np.asarray(v, dtype=np.float64)[keep_true]
        n = len(self.density.grid)
        idx_dtype = np.int32 if n <= 32768 else np.intp
        n_idx = idx_dtype(n)
        off = n // 2 + 0.5
        s_ref = density_scale / self.density.du
        xr = (uk * s_ref + off).astype(idx_dtype)
        yr = (vk * s_ref + off).astype(idx_dtype)
        in_ref = (xr > 0) & (xr < n) & (yr > 0) & (yr < n)
        bg_flat = (self.briggs_gain if self.briggs_gain is not None else self.gain).ravel()
        g_val = np.full(uk.shape, self.fallback_gain, dtype=np.float64)
        if in_ref.any():
            g_ref = bg_flat[yr[in_ref] * n_idx + xr[in_ref]].astype(np.float64, copy=True)
            if (self.density.minuv or self.density.maxuv) and np.any(g_ref == 0.0):
                r2_ref = (uk[in_ref] ** 2 + vk[in_ref] ** 2) * (density_scale * density_scale)
                outside_cut = np.zeros(r2_ref.shape, dtype=bool)
                if self.density.minuv:
                    outside_cut |= r2_ref < self.density.minuv**2
                if self.density.maxuv:
                    outside_cut |= r2_ref > self.density.maxuv**2
                g_ref[(g_ref == 0.0) & outside_cut] = self.fallback_gain
            g_val[in_ref] = g_ref
        if self.taper_arcsec > 0.0:
            alpha = (np.pi * self.taper_arcsec / ARCSEC) ** 2 / (4.0 * np.log(2.0))
            g_val *= np.exp(-alpha * (uk * uk + vk * vk))
        out[keep_true] = g_val.astype(self.gain.dtype, copy=False)
        return out

    def _sample_gain_scaled(self, um, vm, uv_scale: float, *, density_scale: float | None = None):
        """Sample robust/taper gain directly from baseline-meter coordinates `(um, vm)`.

        When ``density_scale`` differs from ``uv_scale``, look up the untapered Briggs gain at
        ``density_scale`` while applying image Nyquist bounds, UV cuts, and Gaussian taper at the
        true channel scale ``uv_scale``.
        """
        n = len(self.density.grid)
        idx_dtype = np.int32 if n <= 32768 else np.intp
        n_idx = idx_dtype(n)
        if density_scale is None or density_scale == uv_scale:
            x, y, keep, _ = self.density._cells_xy_scaled(um, vm, uv_scale)
            gain_flat = self.gain.ravel()
            if keep.all():
                y *= n_idx
                y += x
                return gain_flat[y]
            out = np.zeros(um.shape, dtype=self.gain.dtype)
            if keep.any():
                out[keep] = gain_flat[y[keep] * n_idx + x[keep]]
            return out
        _, _, keep_true, _ = self.density._cells_xy_scaled(um, vm, uv_scale)
        out = np.zeros(um.shape, dtype=self.gain.dtype)
        if not keep_true.any():
            return out
        umk = um[keep_true]
        vmk = vm[keep_true]
        off = n // 2 + 0.5
        s_ref = density_scale / self.density.du
        xr = (umk * s_ref + off).astype(idx_dtype)
        yr = (vmk * s_ref + off).astype(idx_dtype)
        in_ref = (xr > 0) & (xr < n) & (yr > 0) & (yr < n)
        bg_flat = (self.briggs_gain if self.briggs_gain is not None else self.gain).ravel()
        g_val = np.full(umk.shape, self.fallback_gain, dtype=np.float64)
        if in_ref.any():
            g_ref = bg_flat[yr[in_ref] * n_idx + xr[in_ref]].astype(np.float64, copy=True)
            if (self.density.minuv or self.density.maxuv) and np.any(g_ref == 0.0):
                r2_ref = (umk[in_ref] ** 2 + vmk[in_ref] ** 2) * (density_scale * density_scale)
                outside_cut = np.zeros(r2_ref.shape, dtype=bool)
                if self.density.minuv:
                    outside_cut |= r2_ref < self.density.minuv**2
                if self.density.maxuv:
                    outside_cut |= r2_ref > self.density.maxuv**2
                g_ref[(g_ref == 0.0) & outside_cut] = self.fallback_gain
            g_val[in_ref] = g_ref
        if self.taper_arcsec > 0.0:
            alpha = (np.pi * self.taper_arcsec / ARCSEC) ** 2 / (4.0 * np.log(2.0))
            g_val *= np.exp(-(alpha * uv_scale * uv_scale) * (umk * umk + vmk * vmk))
        out[keep_true] = g_val.astype(self.gain.dtype, copy=False)
        return out


# WSClean's default -padding: its weight grid is this much wider than the image.
_WSCLEAN_PADDING = 1.2
# Its default weight rank filter: no gain above this multiple of the mean in the window around it.
_RANK_LEVEL = 3.0
_RANK_WINDOW = 16  # cells
_FINE_DEPOSITS_MIN = 5_000_000
_FINE_DEPOSITS = 150_000_000
_FINE_MIN_SAMPLES = 256  # per baseline
_FINE_DEPOSITS_EXACT = 1_000_000_000
_FINE_CELLS_PER_STRIP = 64_000_000
# The density does not depend on the robust value, so moving that slider can reuse it.
_FINE_CACHE_SIZE = 2
_FINE_CACHE_MAX_CELLS = 20_000_000  # 320 MB with the gains
_FINE_CACHE: OrderedDict[tuple, "_FineCells"] = OrderedDict()
_FINE_CACHE_LOCK = threading.Lock()


@dataclass
class _FineCells:
    """Occupied cells of WSClean's own weight grid (upper half-plane)."""

    n: int  # width of the grid in cells
    du: float  # wavelengths
    cell: np.ndarray  # flat index, row * n + column
    weight: np.ndarray  # natural weight in each cell
    coarse: np.ndarray  # flat index of the DensityGrid cell that contains it
    total: float  # natural weight of all visibilities, also those outside the grid
    last_gain: tuple | None = None  # (weighting, gain per cell) of the latest request

    def uv(self):
        """Cell centres in wavelengths."""
        row, column = np.divmod(self.cell, self.n)
        return (column - self.n // 2 + 0.5) * self.du, (row + 0.5) * self.du


def _fine_density(run, d, geo, padding, robust, *, exact, frequencies_mhz=None) -> _FineCells:
    """Grid every channel the way WSClean's ImageWeights does.

    The cell is 1 / (padded width x pixel scale) and all channels share one grid. Consecutive
    dumps or channels of a baseline that stay within half a cell are counted once with their
    summed weight. Only plans that still exceed the budget skip further dumps.
    """
    n = math.ceil(geo.effective_pixels * padding)
    n += -n % 4
    half = n // 2
    du = ARCSEC / (n * geo.effective_cell_size_arcsec)
    channels = run.channel_frequencies_mhz if frequencies_mhz is None else frequencies_mhz
    channels = np.asarray(channels, dtype=np.float64)
    nc = len(channels)
    nt = run.n_timesteps_up
    n_coarse = len(d.grid)
    bx, by, bz = baseline_vectors(run.array)
    length = np.sqrt(bx * bx + by * by + bz * bz)
    order = np.argsort(length)
    bx, by, bz, length = (a[order] for a in (bx, by, bz, length))
    natural = d.natural[order]
    unit = bool(np.all(natural == 1.0))

    # Strides per block of similar baseline length.
    nb = len(bx)
    block_b = max(1, min(nb, 65536 // nt))
    longest = length[np.minimum(np.arange(0, nb, block_b) + block_b, nb) - 1]
    per_dump = longest * (channels.max() * 1e6 / C_M_S / du) * run.up_sweep_rad / nt
    per_channel = longest * ((np.ptp(channels) / max(1, nc - 1)) * 1e6 / C_M_S / du)
    with np.errstate(divide="ignore"):
        dump_steps = np.clip(np.floor(0.5 / per_dump), 1, max(1, nt // 4)).astype(int)
        channel_steps = np.clip(np.floor(0.5 / per_channel), 1, nc).astype(int)
    deposits = block_b * np.sum(nt / dump_steps * (nc / channel_steps))
    if exact:
        excess = math.ceil(deposits / _FINE_DEPOSITS_EXACT)
    else:
        # Visibilities in a cell where the gain is one half, from the stored grid. Skipping
        # dumps is harmless while enough of them remain in such cells.
        mean = np.sum(d.grid * d.grid) / d.grid.sum() * (du / d.du) ** 2
        mean *= 2.0 * natural.sum() * nt * nc / d.grid.sum()
        half_gain = mean / (5.0 * 10.0 ** (-robust)) ** 2
        excess = math.ceil(max(1.0, min(deposits / _FINE_DEPOSITS_MIN, half_gain / 30.0)))
        excess = max(excess, math.ceil(deposits / _FINE_DEPOSITS))
    # Short baselines have few channel groups; too few dumps would pile their weight in a few cells.
    groups = np.ceil(nc / channel_steps)
    most = np.maximum(dump_steps, (nt * groups / _FINE_MIN_SAMPLES).astype(int))
    dump_steps = np.minimum(np.minimum(dump_steps * excess, most), nt)

    h = run.sample_hour_angles(np.arange(nt), nt)
    arrays = (channels, bx, by, bz, natural, h)
    key = (n, n_coarse, d.du, du, excess, float(run.center.dec.rad))
    key += tuple(a.tobytes() for a in arrays)
    with _FINE_CACHE_LOCK:
        if key in _FINE_CACHE:
            _FINE_CACHE.move_to_end(key)
            return _FINE_CACHE[key]

    sh, ch = np.sin(h).astype(np.float32), np.cos(h).astype(np.float32)
    sd, cd = np.float32(np.sin(run.center.dec.rad)), np.float32(np.cos(run.center.dec.rad))
    c_sum = np.concatenate([[0.0], np.cumsum(channels)])
    rows = max(1, min(half, _FINE_CELLS_PER_STRIP // n))
    # Single precision counts exactly up to 2^24; small grids can hold more than that per cell.
    dtype = np.float64 if n * rows <= _FINE_CELLS_PER_STRIP // 2 else np.float32
    grid = np.zeros(n * rows, dtype=dtype)
    cells, weights, coarse = [], [], []
    for row0 in range(0, half, rows):
        if row0:
            grid[:] = 0
        for block, b0 in enumerate(range(0, nb, block_b)):
            ts, cs = int(dump_steps[block]), int(channel_steps[block])
            x, y, z = (a[b0 : b0 + block_b, None].astype(np.float32) for a in (bx, by, bz))
            um = x * sh + y * ch
            vm = -sd * (x * ch - y * sh) + cd * z
            flip = np.where(vm < 0, np.float32(-1), np.float32(1))
            um *= flip
            vm *= flip
            for k, c0 in enumerate(range(0, nc, cs)):
                c1 = min(nc, c0 + cs)
                scale = np.float32((c_sum[c1] - c_sum[c0]) / (c1 - c0) * 1e6 / C_M_S / du)
                # Each channel starts at another dump, so that skipped dumps are not aligned.
                start = int((k * 0.6180339887498949) % 1.0 * ts)
                uk, vk = um[:, start::ts], vm[:, start::ts]
                xf = uk * scale + np.float32(half)
                iy = (vk * scale).astype(np.int32) - row0
                whole = rows == half and longest[block] * scale < half - 1
                if not whole:
                    # Truncation rounds towards zero, so u is tested before the cast.
                    ok = (xf >= 0) & (xf < n) & (iy >= 0) & (iy < rows) & (iy < half - row0)
                iy *= n
                iy += xf.astype(np.int32)
                index = iy.ravel() if whole else iy[ok]
                share = (c1 - c0) * nt / uk.shape[1]
                if unit:
                    np.add.at(grid, index, dtype(share))
                else:
                    w = (share * natural[b0 : b0 + block_b, None]).astype(dtype)
                    w = np.broadcast_to(w, uk.shape)
                    np.add.at(grid, index, w.ravel() if whole else w[ok])
        occupied = np.flatnonzero(grid)
        iy, ix = np.divmod(occupied, n)
        cx = np.floor((ix - half + 0.5) * (du / d.du) + n_coarse // 2 + 0.5).astype(np.int32)
        cy = np.floor((iy + row0 + 0.5) * (du / d.du) + n_coarse // 2 + 0.5).astype(np.int32)
        flat = cy * n_coarse + cx
        flat[(cx < 1) | (cx >= n_coarse) | (cy >= n_coarse)] = 0  # row 0 is never sampled
        cells.append(occupied + row0 * n)
        weights.append(grid[occupied].astype(np.float32))
        coarse.append(flat)
    fine = _FineCells(
        n,
        du,
        np.concatenate(cells),
        np.concatenate(weights),
        np.concatenate(coarse),
        float(natural.sum()) * nt * nc,
    )
    if n * half < 2**31:
        fine.cell = fine.cell.astype(np.int32)
    if len(fine.weight) <= _FINE_CACHE_MAX_CELLS:
        with _FINE_CACHE_LOCK:
            _FINE_CACHE[key] = fine
            while len(_FINE_CACHE) > _FINE_CACHE_SIZE:
                _FINE_CACHE.popitem(last=False)
    return fine


def _rank_filter(g, fine):
    """WSClean's ImageWeights::RankFilter, which stops isolated visibilities from dominating.

    The window is summed in blocks of cells and centred on the cell's block, not on the cell.
    """
    blocks = 4 if fine.n <= 5000 else 2  # per window
    block = _RANK_WINDOW // blocks
    reach = blocks // 2
    row, column = np.divmod(fine.cell, fine.n)
    rows, cols = -(-(fine.n // 2) // block), -(-fine.n // block)
    index = (row // block) * cols + column // block
    size = rows * cols
    total = np.bincount(index, g, minlength=size).reshape(rows, cols)
    count = np.bincount(index, minlength=size).reshape(rows, cols).astype(np.float64)

    def window(a):
        for axis in (0, 1):
            c = np.cumsum(np.insert(a, 0, 0.0, axis=axis), axis=axis)
            m = a.shape[axis]
            centre = np.arange(m)
            # Blocks -reach..reach, the outermost two at half weight: the window's width.
            wide = np.take(c, np.minimum(centre + reach + 1, m), axis=axis)
            wide -= np.take(c, np.maximum(centre - reach, 0), axis=axis)
            narrow = np.take(c, np.minimum(centre + reach, m), axis=axis)
            narrow -= np.take(c, np.maximum(centre - reach + 1, 0), axis=axis)
            a = 0.5 * (wide + narrow)
        return a

    total, count = window(total).ravel(), window(count).ravel()
    limit = np.divide(total, count, out=np.zeros(size), where=count > 0) * _RANK_LEVEL
    return np.minimum(g, limit[index])


def _fine_gains(fine, robust, taper, minuv, maxuv):
    """Gain per fine cell, before and after the taper and the uv cuts."""
    w = fine.weight.astype(np.float64)
    if robust <= -150.0:  # uniform weighting
        g = 1.0 / w
    else:
        f2 = (5.0 * 10.0 ** (-robust)) ** 2 * w.sum() / np.sum(w * w)
        g = 1.0 / (1.0 + w * f2)
    briggs = g = _rank_filter(g, fine)
    if taper or minuv or maxuv:
        u, v = fine.uv()
        r2 = u * u + v * v
        if taper:
            g = g * np.exp(-((np.pi * taper / ARCSEC) ** 2) * r2 / (4 * np.log(2)))
        if minuv:
            g = np.where(r2 >= minuv**2, g, 0.0)
        if maxuv:
            g = np.where(r2 <= maxuv**2, g, 0.0)
    fine.last_gain = ((robust, taper, minuv, maxuv), g.astype(np.float32))
    return briggs, g


def _coarse_mean(d, fine, g):
    """Mean gain of the visibilities in each DensityGrid cell; 0 where there are none."""
    shape, size = d.grid.shape, d.grid.size
    mass = np.bincount(fine.coarse, fine.weight, minlength=size)
    gained = np.bincount(fine.coarse, fine.weight * g, minlength=size)
    mass[0] = gained[0] = 0.0
    mass, gained = mass.reshape(shape), gained.reshape(shape)
    # The other half-plane holds the conjugates; the row through the centre holds both.
    mass[1:, 1:] += mass[:0:-1, :0:-1].copy()
    gained[1:, 1:] += gained[:0:-1, :0:-1].copy()
    return np.divide(gained, mass, out=np.zeros(shape), where=mass > 0)


def _padding(flags, block):
    return max(1.0, flags.fields.get("padding") or block.padding or _WSCLEAN_PADDING)


def _compute_gain_grid(run, d, block, flags, tag, *, exact=False, frequencies_mhz=None):
    """Apply WSClean FinishGridding() weight mode, Gaussian taper, and UV cuts.

    The Briggs gain depends on the visibility density in the cells of WSClean's own grid, so it
    is computed there (:func:`_fine_density`). The stored grid keeps the mean gain of each of its
    larger cells. The returned penalty is ``None`` when the weighting does not depend on density.
    """
    y, x = np.nonzero(d.grid)
    w = d.grid[y, x]
    if not len(w):
        raise ValueError(f"No visibilities inside the image uv limits for {tag!r}")
    penalty = beam_cells = None
    briggs_gain = np.zeros(d.grid.shape, dtype=np.float32)
    robust = float(block.robust if flags.weight_robust is None else flags.weight_robust)
    if block.imager != "wsclean" or robust >= 5.0:  # natural weighting
        g = np.ones_like(w)
        briggs_gain[y, x] = g
        fallback_gain = 1.0
    else:
        geo = run.geometries[tag]
        padding = _padding(flags, block)

        def density():
            return _fine_density(
                run, d, geo, padding, robust, exact=exact, frequencies_mhz=frequencies_mhz
            )

        weighting = (robust, flags.taper, d.minuv, d.maxuv)
        fine = density()
        briggs, final = _fine_gains(fine, *weighting)
        w = fine.weight.astype(np.float64)
        fallback_gain = float(np.sum(w * briggs) / w.sum())
        kept = float(np.sum(w * final))
        if kept > 0:
            penalty = math.sqrt(fine.total * float(np.sum(w * final * final))) / kept
        mean = _coarse_mean(d, fine, briggs)

        def beam_cells():
            fine = density()
            last = fine.last_gain  # another request may replace it at any time
            if last is not None and last[0] == weighting:
                gain = last[1]
            else:
                gain = _fine_gains(fine, *weighting)[1].astype(np.float32)
            return *fine.uv(), fine.weight * gain, fine.du

        # Cells that only the sub-band samples reach take the average gain.
        briggs_gain[y, x] = fallback_gain
        np.copyto(briggs_gain, mean, where=mean > 0, casting="same_kind")
        y, x = np.nonzero(briggs_gain)
        w = d.grid[y, x]
        g = briggs_gain[y, x].astype(np.float64)
    half = len(d.grid) // 2
    tapered = bool(block.imager == "wsclean" and flags.taper)
    if tapered:
        g = g * np.exp(
            -((np.pi * flags.taper * d.du / ARCSEC) ** 2)
            * ((x - half) ** 2 + (y - half) ** 2)
            / (4 * np.log(2))
        )
    if d.minuv or d.maxuv:
        r2_uv = ((x - half) ** 2 + (y - half) ** 2) * (d.du * d.du)
        uv_keep = np.ones(len(w), dtype=bool)
        if d.minuv:
            uv_keep &= r2_uv >= d.minuv * d.minuv
        if d.maxuv:
            uv_keep &= r2_uv <= d.maxuv * d.maxuv
        if not uv_keep.any():
            raise ValueError(f"No visibilities inside the image uv limits for {tag!r}")
        g = np.where(uv_keep, g, 0.0)
    if tapered or d.minuv or d.maxuv:
        gain = np.zeros(d.grid.shape, dtype=np.float32)
        gain[y, x] = g
    else:
        gain = briggs_gain
    return briggs_gain, gain, g, w, y, x, fallback_gain, penalty, beam_cells


def compute_channel_weights(run, tag, freq_mhz: float, *, exact=False) -> Weights:
    """Compute single-channel weights at ``freq_mhz`` (ImageWeightCache::recalculateWeights)."""
    f_arr = np.array([float(freq_mhz)], dtype=np.float64)
    d = compute_density_grid(run, None, tag, exact=exact, frequencies_mhz=f_arr)
    block = next(b for b in run.config.imaging if b.tag == tag)
    flags = _weighting_flags(run, block)
    briggs_gain, gain, g, w, _, _, fallback_gain, _, beam_cells = _compute_gain_grid(
        run, d, block, flags, tag, exact=exact, frequencies_mhz=f_arr
    )
    if float(np.sum(w * g)) <= 0.0:
        raise ValueError("The taper removed all visibility weight")
    return Weights(
        d,
        gain,
        1.0,
        0.0,
        0.0,
        f_arr,
        np.ones(1),
        np.empty(0),
        np.empty(0),
        np.empty(0),
        taper_arcsec=flags.taper if block.imager == "wsclean" else 0.0,
        briggs_gain=briggs_gain,
        fallback_gain=fallback_gain,
        beam_cells=beam_cells,
        beam_frequencies_mhz=f_arr,
        per_channel=True,
    )


def _shadowed_fraction(run, uv, natural, q):
    """Share of the natural weight on baselines shorter in projection than the mean of their two
    dish diameters. Aperture arrays lie flat on the ground and do not shadow each other."""
    beams = station_beams_for_array(
        run.array,
        freq_mhz=run.config.observation.frequency_mhz,
        prefiltered_excluded=(*run.flagged_stations, *run.band_excluded_stations),
    )
    diameters = np.array([0.0 if b.projection == "planar" else b.diameter_m for b in beams])
    i, j = np.triu_indices(len(diameters), 1)
    spacing_m = 0.5 * (diameters[i] + diameters[j])
    limit = spacing_m[None, None, :] * (uv.frequencies_mhz[None, :, None] * 1e6 / C_M_S)
    return np.sum(natural * (q < limit)) / natural.sum()


def _reference_channel(run, tag, block, flags):
    """Channel frequencies behind one output image of a cube, moved to the band centre.

    WSClean computes the weights of every output channel from that channel alone. All of them
    have nearly the same penalty and, scaled by frequency, the same beam. None for images whose
    weights use the whole band: continuum passes, ``-join-channels`` and ``-mf-weighting``.
    """
    if run.spectral_modes.get(tag) != "cube" or block.imager != "wsclean":
        return None
    if {"-join-channels", "-mf-weighting"} & set(flags.passthrough):
        return None
    channels = run.channel_frequencies_mhz
    count = max(1, len(channels) // effective_cube_channels(run, tag))
    offsets = (np.arange(count) - (count - 1) / 2) * run.grid.channel_width_mhz
    return channels.mean() + offsets


def weighting_key(run, tag):
    """Every setting of the pass, besides its image size, that changes its weights."""
    block = next(b for b in run.config.imaging if b.tag == tag)
    flags = _weighting_flags(run, block)
    cuts = (block.imager, float(flags.minuv), float(flags.maxuv))
    if block.imager != "wsclean":
        return cuts
    robust = block.robust if flags.weight_robust is None else flags.weight_robust
    reference = _reference_channel(run, tag, block, flags)
    return (
        *cuts,
        float(robust),
        float(flags.taper),
        _padding(flags, block),
        None if reference is None else reference.tobytes(),
    )


def compute_weights(run, uv, tag, *, exact=False):
    block = next(b for b in run.config.imaging if b.tag == tag)
    flags = _weighting_flags(run, block)
    reference = _reference_channel(run, tag, block, flags)
    centre = None if reference is None else np.array([reference.mean()])
    d = compute_density_grid(run, uv, tag, exact=exact, frequencies_mhz=centre)
    briggs_gain, gain, g, w, y, x, fallback_gain, fine_penalty, beam_cells = _compute_gain_grid(
        run, d, block, flags, tag, exact=exact, frequencies_mhz=reference
    )
    sg = np.sum(w * g)
    if sg <= 0:
        raise ValueError("The taper removed all visibility weight")
    if fine_penalty is not None:
        pen = fine_penalty
    elif d.var_grid is not None:
        var_kept = float(np.sum(d.var_grid[y, x] * g * g))
        pen = float(np.sqrt(d.total_inv_var_weight * var_kept) / sg)
    else:
        total_ref = max(w.sum(), d.total_weight or d.total_inside_weight)
        pen = np.sqrt(total_ref * np.sum(w * g * g)) / sg
    freq = run.config.observation.frequency_mhz
    edges = np.geomspace(max(1, run.array.bmin_m * freq * 1e6 / C_M_S * 0.05), uv.umax * 1.5, 201)
    q = np.hypot(uv.u, uv.v)
    natural = np.broadcast_to(d.natural, q.shape)
    # The bins are uniform in log(length), so counting needs no sort.
    bins = np.floor(
        np.log(np.maximum(q, 1) / edges[0]) / np.log(edges[-1] / edges[0]) * 200
    ).astype(int)
    bins = np.maximum(0, bins)
    valid = bins < 200
    hist = np.bincount(bins[valid], natural[valid], minlength=200)
    las_hist = hist
    if d.minuv or d.maxuv:
        kept = valid & (q >= d.minuv)
        if d.maxuv:
            kept &= q <= d.maxuv
        if kept.any():
            las_hist = np.bincount(bins[kept], natural[kept], minlength=200)
    k = np.searchsorted(np.cumsum(las_hist), las_hist.sum() * 0.05)
    q05 = np.sqrt(edges[k] * edges[k + 1])
    if las_hist is not hist:
        q05 = np.clip(q05, d.minuv, d.maxuv or np.inf)
    las = 0.983 * ARCSEC / q05
    shadow = _shadowed_fraction(run, uv, natural, q)
    result = Weights(
        d,
        gain,
        pen,
        las,
        shadow,
        uv.frequencies_mhz,
        np.empty(0),
        edges,
        hist,
        np.empty(0),
        taper_arcsec=flags.taper if block.imager == "wsclean" else 0.0,
        briggs_gain=briggs_gain,
        fallback_gain=fallback_gain,
        beam_cells=beam_cells,
        beam_frequencies_mhz=run.channel_frequencies_mhz if reference is None else reference,
        per_channel=reference is not None,
    )
    wt = natural * result.gain_on(uv)
    result.weight_histogram = np.bincount(bins[valid], wt[valid], minlength=200)
    result.frequencies_mhz = uv_subband_freqs(run)
    result.sample_uv = uv
    by_baseline = wt.sum(axis=(0, 1))
    by_time = wt.sum(axis=(1, 2))
    if not by_time.any():
        # A narrow UV cut can miss every display sample. Use the sampling that
        # built the density grid in that case, still respecting the imaging gain.
        by_time = np.zeros(d.n_timesteps, dtype=np.float64)
        offsets = np.zeros(len(result.frequencies_mhz), dtype=np.intp)
        for k, u, v in uv_chunks(run, d.n_timesteps, result.frequencies_mhz):
            scale = 1.0 if centre is None else float(centre[0] / result.frequencies_mhz[k])
            tile = d.natural * result.sample_gain(u, v, density_scale=scale)
            by_baseline += tile.sum(axis=0)
            end = offsets[k] + len(u)
            by_time[offsets[k] : end] += tile.sum(axis=1)
            offsets[k] = end
    by_baseline.setflags(write=False)
    by_time.setflags(write=False)
    result.sample_baseline_weights = by_baseline
    result.sample_time_weights = by_time
    shares = np.array([np.sum(mass * gain.ravel()[cells]) for cells, mass in d.subband_cells])
    if reference is not None:  # every channel image has the same weight
        shares = np.ones(len(result.frequencies_mhz))
    result.subband_shares = shares / shares.sum() if shares.size else np.ones(1)
    return result
