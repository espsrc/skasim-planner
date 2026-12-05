"""Direction-independent antenna gain errors for the Fourier sky preview."""

import math
import threading
from dataclasses import dataclass

import numpy as np

from ..registry import C_M_S
from .fft import irfft2, rfft2
from .preview import (
    FWHM_TO_SIGMA,
    _dirty_channel_grid_freq,
    _grid_box_and_response,
    _restoring_transfer_r32,
    model_plane,
)
from .psf import _OVERSAMPLE, _kb_polyphase
from .residuals import (
    MAX_SAMPLES,
    PAD,
    SIDELOBE_FREQ_STEP,
    SPLIT_GRID,
    _BoundedCache,
    _footprint,
    _run_key,
    _split_cell,
    component_peaks,
    level_source_weights,
    prepare_split,
    render_sidelobe_image,
    sidelobe_ladder,
    sidelobe_sampling,
    weighted_quantiles,
)
from .uv import baseline_vectors, uv_chunks, uv_subband_freqs

CAL_LADDER_STEP = 2
_N_UV_BINS = 64
_ORTH_N_ANGLES = 32
_ORTH_N_QUANTILES = 16
_ORTH_THETA = (np.arange(_ORTH_N_ANGLES, dtype=np.float64) + 0.5) * (0.5 * np.pi / _ORTH_N_ANGLES)
_ORTH_COS = np.cos(_ORTH_THETA)[None, None, :]
_ORTH_SIN = np.sin(_ORTH_THETA)[None, None, :]


@dataclass(frozen=True)
class CalibrationErrors:
    amp_rms_pct: float = 2.0
    phase_rms_deg: float = 5.0
    interval_s: float | None = 60.0  # None selects the full track.
    seed: int = 1

    @property
    def active(self):
        return bool(self.amp_rms_pct or self.phase_rms_deg)

    @property
    def coherence(self):
        return math.exp(-(math.radians(self.phase_rms_deg) ** 2))

    @property
    def variance(self):
        a = (self.amp_rms_pct / 100) ** 2
        p = math.radians(self.phase_rms_deg) ** 2
        return a * (2 + a) - math.expm1(-2 * p)


@dataclass(frozen=True)
class CalibrationMeta:
    amp_rms_pct: float
    phase_rms_deg: float
    interval_s: float
    seed: int
    solution_intervals: int
    coherence: float
    layer_rms_jy: float
    layer_rms_display_jy: float
    layer_peak_jy: float
    predicted_dr: float | None
    measured_dr: float | None
    brightest_apparent_peak_jy: float | None
    provenance: str = "estimate"


def _interval(run, params):
    track = run.n_timesteps * run.dump_time_s
    return min(track, max(run.dump_time_s, params.interval_s or track))


def _solution_at_dump(dump, dump_time, interval):
    return np.floor((np.asarray(dump) + 0.5) * (dump_time / interval)).astype(np.int64)


def _solution_count(run, interval):
    return int(_solution_at_dump(run.n_timesteps - 1, run.dump_time_s, interval)) + 1


def zero_meta(run, params):
    interval = _interval(run, params)
    return CalibrationMeta(
        0, 0, interval, params.seed, _solution_count(run, interval), 1, 0, 0, 0, None, None, None
    )


def _gains(params, count, stations):
    """Draw independent Gaussian amplitude and phase offsets for each antenna and interval."""
    rng = np.random.default_rng(params.seed)
    if count * stations > 16_000_000:
        raise ValueError("Too many calibration solutions. Increase the solution interval.")
    offsets = rng.standard_normal((count, stations, 2), dtype=np.float32)
    amplitude = 1 + np.float32(params.amp_rms_pct / 100) * offsets[..., 0]
    phase = np.float32(math.radians(params.phase_rms_deg)) * offsets[..., 1]
    return amplitude * np.exp(np.complex64(1j) * phase)


def _interval_overlaps(first_dump, end_dump, dump_time, interval):
    first, last = _solution_at_dump([first_dump, end_dump - 1], dump_time, interval)
    edges = np.ceil(np.arange(first + 1, last + 1) * (interval / dump_time) - 0.5)
    fractions = np.diff(np.r_[first_dump, edges, end_dump]) / (end_dump - first_dump)
    return first, fractions


class _IntervalPower:
    """Accumulate the squared weight per physical interval and baseline."""

    def __init__(self, baselines):
        self.pending = np.zeros(baselines)
        self.last = -1
        self.power = 0.0

    def add(self, first, fractions, wt):
        if first != self.last:
            self.power += self._square(self.pending)
            self.pending = fractions[0] * wt
        else:
            self.pending += fractions[0] * wt
        if len(fractions) > 1:
            interior = fractions[1:-1]
            self.power += self._square(self.pending) + self._square(interior) * self._square(wt)
            self.pending = fractions[-1] * wt
        self.last = first + len(fractions) - 1

    def total(self):
        return self.power + self._square(self.pending)

    @staticmethod
    def _square(vector):
        return np.einsum("i,i->", vector, vector)


@dataclass(frozen=True)
class _CalRadialHist:
    """Compact 64-bin radial `|u|` histograms of interval-coherent UV weight power."""

    u_centers: np.ndarray  # (64,) radial |u| bin centres in wavelengths
    rate_per_bin: np.ndarray  # (64,) weighted mean |du/dH| / |u| per bin
    hist_full: np.ndarray  # (64,) binned U_full^2
    hist_disp: dict[float, np.ndarray]  # round(clip_cs, 12) -> (64,) binned U_disp^2


class _RadialIntervalHist:
    """Stream per-(interval, baseline) squared weights into 64 log-|u| bins in O(nb) memory."""

    def __init__(self, baselines: int, n_pairs: int, u_lo: float, u_hi: float, n_bins: int = 64):
        self.n_bins = n_bins
        self.u_lo = max(float(u_lo), 0.5)
        self.u_hi = max(float(u_hi), self.u_lo * 10.0)
        self.log_lo = math.log(self.u_lo)
        self.inv_step = n_bins / (math.log(self.u_hi) - self.log_lo)
        edges = np.geomspace(self.u_lo, self.u_hi, n_bins + 1)
        self.u_centers = np.sqrt(edges[:-1] * edges[1:])
        self.last = -1
        self.pending_full = np.zeros(baselines, dtype=np.float64)
        self.pending_u = np.zeros(baselines, dtype=np.float64)
        self.pending_du = np.zeros(baselines, dtype=np.float64)
        self.pending_disp = [np.zeros(baselines, dtype=np.float64) for _ in range(n_pairs)]
        self.hist_full = np.zeros(n_bins, dtype=np.float64)
        self.hist_rate = np.zeros(n_bins, dtype=np.float64)
        self.hist_disp = [np.zeros(n_bins, dtype=np.float64) for _ in range(n_pairs)]
        self.total_power = 0.0

    def _accumulate(
        self,
        uf: np.ndarray,
        u_disps: list[np.ndarray],
        ur: np.ndarray,
        dur: np.ndarray,
        mask: np.ndarray,
        scale: float = 1.0,
    ) -> None:
        pf = uf * uf
        self.total_power += scale * float(np.einsum("i,i->", uf, uf))
        bins = np.clip(
            ((np.log(np.maximum(ur, self.u_lo)) - self.log_lo) * self.inv_step).astype(np.intp),
            0,
            self.n_bins - 1,
        )
        pf_s = pf if scale == 1.0 else pf * scale
        self.hist_full += np.bincount(bins, weights=pf_s, minlength=self.n_bins)
        self.hist_rate += np.bincount(
            bins, weights=pf_s * (dur / np.maximum(ur, 1e-9)), minlength=self.n_bins
        )
        for pi, ud in enumerate(u_disps):
            ud_m = ud[mask]
            pd = ud_m * ud_m
            self.hist_disp[pi] += np.bincount(
                bins, weights=pd if scale == 1.0 else pd * scale, minlength=self.n_bins
            )

    def _flush_pending(self) -> None:
        mask = self.pending_full > 0
        if not mask.any():
            return
        uf = self.pending_full[mask]
        self._accumulate(
            uf, self.pending_disp, self.pending_u[mask] / uf, self.pending_du[mask] / uf, mask
        )

    def _flush_instant(
        self,
        wt: np.ndarray,
        dw_rows: list[np.ndarray],
        u_rad: np.ndarray,
        du_rad: np.ndarray,
        scale: float,
    ) -> None:
        mask = wt > 0
        if not mask.any():
            return
        self._accumulate(wt[mask], dw_rows, u_rad[mask], du_rad[mask], mask, scale)

    def add(
        self,
        first: int,
        fractions: np.ndarray,
        wt: np.ndarray,
        dw_rows: list[np.ndarray],
        u_rad: np.ndarray,
        du_rad: np.ndarray,
    ) -> None:
        f0 = float(fractions[0])
        wf0 = f0 * wt
        if first != self.last:
            if self.last >= 0:
                self._flush_pending()
            self.pending_full = wf0
            self.pending_u = wf0 * u_rad
            self.pending_du = wf0 * du_rad
            self.pending_disp = [f0 * dw for dw in dw_rows]
        else:
            self.pending_full += wf0
            self.pending_u += wf0 * u_rad
            self.pending_du += wf0 * du_rad
            for pi, dw in enumerate(dw_rows):
                self.pending_disp[pi] += f0 * dw
        if len(fractions) > 1:
            self._flush_pending()
            if len(fractions) > 2:
                interior = fractions[1:-1]
                scale = float(np.einsum("i,i->", interior, interior))
                if scale > 0:
                    self._flush_instant(wt, dw_rows, u_rad, du_rad, scale)
            fl = float(fractions[-1])
            wfl = fl * wt
            self.pending_full = wfl
            self.pending_u = wfl * u_rad
            self.pending_du = wfl * du_rad
            self.pending_disp = [fl * dw for dw in dw_rows]
        self.last = first + len(fractions) - 1

    def finish(self) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
        if self.last >= 0:
            self._flush_pending()
            self.last = -1
        rate = np.where(self.hist_full > 0, self.hist_rate / np.maximum(self.hist_full, 1e-30), 0.8)
        return self.total_power, self.u_centers, rate, self.hist_full, self.hist_disp


def _cell_clip_cells(
    ef: float, size: int, cell: float, step: int = CAL_LADDER_STEP
) -> tuple[float, ...]:
    """All sidelobe-ladder clip cells paired with display pixel box `cell`."""
    cs0 = ef / size
    zoom = cs0 / cell
    clips = [cell]
    mid = []
    z = 4
    while zoom >= 2 * z - 1e-9:
        mid.append(cs0 / z)
        z *= step
    clips.extend(reversed(mid))
    if abs(cs0 - cell) > 1e-9 * cs0:
        clips.append(cs0)
    return tuple(dict.fromkeys(clips))


class _ErrorGrid:
    """Grid one orientation, then add its reversed, conjugate counterpart."""

    def __init__(self, n, gridding):
        self.n = n
        self.scale = 1 if gridding == "nearest" else max(2, min(_OVERSAMPLE, 4096 // n))
        width = n * self.scale
        self.data = np.zeros((width, width), dtype=np.complex64)

    def add(self, u, v, value, uv_to_cell):
        width = self.data.shape[0]
        # Equivalent to keeping abs(floor(uv * uv_to_cell + 0.5)) < n / 2.
        limit = ((self.n - 1) // 2 + 0.5) / uv_to_cell
        keep = (u >= -limit) & (u < limit) & (v >= -limit) & (v < limit)
        if not keep.any():
            return
        scale = uv_to_cell * self.scale
        # Array columns run west and rows run south. The positive visibility phase in
        # (east, north) is the negative Fourier-grid index in array coordinates.
        a = -np.floor(u[keep] * scale + 0.5).astype(np.int32)
        b = -np.floor(v[keep] * scale + 0.5).astype(np.int32)
        a += np.where(a < 0, np.int32(width), np.int32(0))
        b += np.where(b < 0, np.int32(width), np.int32(0))
        np.add.at(self.data.ravel(), b * width + a, value[keep])

    def finish(self):
        grid = self.data
        n, s = self.n, self.scale
        if s > 1:
            shifts, taps = _kb_polyphase(s)
            wrap_k = [(-shift) % n for shift in shifts]
            for _ in range(2):
                out = np.zeros((grid.shape[0], n), dtype=np.complex64)
                for start in range(0, grid.shape[0], 32):
                    rows = grid[start : start + 32]
                    polyphase = rows.reshape(-1, s)
                    prod = (polyphase @ taps).reshape(len(rows), n, len(shifts))
                    target = out[start : start + len(rows)]
                    for col, k in enumerate(wrap_k):
                        if k == 0:
                            target += prod[:, :, col]
                        else:
                            target[:, k:] += prod[:, :-k, col]
                            target[:, :k] += prod[:, -k:, col]
                grid = np.ascontiguousarray(out.T)
        reverse = -np.arange(n) % n
        half = n // 2 + 1
        return grid[:, :half] + grid[np.ix_(reverse, reverse[:half])].conj()


def _sample_rule(ctx, n):
    run = ctx.run
    chan = ctx.channel_freq_mhz
    if chan is not None:
        chan = _dirty_channel_grid_freq(
            chan, float(run.channel_frequencies_mhz.mean()), SIDELOBE_FREQ_STEP
        )
    nt, freqs = sidelobe_sampling(run, n, chan)
    if ctx.exact:
        stations = run.array.n_stations
        nb = stations * (stations - 1) // 2
        nt = min(run.n_timesteps, max(1, MAX_SAMPLES // (len(freqs) * nb)))
    return nt, freqs


def _build_transfers(ctx, params, n, cells, nt, freqs):
    run = ctx.run
    stations = run.array.n_stations
    i, j = np.triu_indices(stations, 1)
    interval = _interval(run, params)
    gains = _gains(params, _solution_count(run, interval), stations)
    coherence = params.coherence
    # Assign every physical dump to one of the retained UV steps. This leaves the UV
    # quadrature unchanged, while gains are averaged over the actual dumps in the step.
    edges = (np.arange(nt + 1, dtype=np.int64) * run.n_timesteps + nt // 2) // nt
    refs = np.asarray(uv_subband_freqs(run))
    freqs_arr = np.asarray(freqs)
    sub_idx = np.abs(freqs_arr[:, None] - refs[None, :]).argmin(axis=1)
    ratio = refs[sub_idx] / freqs_arr
    grids = [_ErrorGrid(n, ctx.gridding) for _ in cells]
    uv_to_cell = n * np.deg2rad(cells)
    ef = run.geometries[ctx.tag].effective_fov_deg
    size = max(1, n // PAD)
    cell_clips = {cell: _cell_clip_cells(ef, size, cell) for cell in cells}
    pairs: list[tuple[float, float]] = []
    for cell in cells:
        for clip_cs in cell_clips[cell]:
            pairs.append((clip_cs, cell))
    pairs = list(dict.fromkeys(pairs))
    pair_index = {pair: idx for idx, pair in enumerate(pairs)}
    # Group pairs by box_cs so sinc(u * box) * sinc(v * box) is evaluated once per unique box_cs.
    box_groups: list[tuple[np.float32, float, list[tuple[float, int]]]] = []
    for box_cs in dict.fromkeys(cells):
        box_rad = np.float32(np.deg2rad(box_cs))
        lim_outer = ((n - 1) // 2 + 0.5) / (n * np.deg2rad(box_cs))
        sub = [
            (((n - 1) // 2 + 0.5) / (n * np.deg2rad(clip_cs)), pair_index[(clip_cs, box_cs)])
            for clip_cs in cell_clips[box_cs]
        ]
        box_groups.append((box_rad, lim_outer, sub))
    bx, by, bz = baseline_vectors(run.array)
    sweep = run.hour_angle_end_rad - run.hour_angle_start_rad
    sd = math.sin(run.center.dec.rad)
    f_mid = (
        float(ctx.channel_freq_mhz)
        if ctx.channel_freq_mhz is not None
        else float(run.channel_frequencies_mhz.mean())
    )
    scale_mid = f_mid * 1e6 / C_M_S
    f_to_mid = f_mid / float(freqs[0])
    b_max = float(np.sqrt(np.max(bx * bx + by * by + bz * bz))) if len(bx) else 1.0
    d = ctx.weights.density
    u_hi = max(10.0, d.du * len(d.grid) * 0.72, b_max * scale_mid * 1.01)
    u_lo = max(0.5, min(d.du * 0.5, u_hi * 1e-4))
    radial_hist = _RadialIntervalHist(len(i), len(pairs), u_lo, u_hi, _N_UV_BINS)
    sw = 0.0
    row = 0
    for k, u, v in uv_chunks(run, nt, freqs):
        if k == 0:
            t_rows = np.arange(row, row + len(u))
            overlaps = [
                _interval_overlaps(edges[t], edges[t + 1], run.dump_time_s, interval)
                for t in t_rows
            ]
            h = run.hour_angle_start_rad + (t_rows[:, None] + 0.5) * sweep / nt
            u_mid = u * f_to_mid
            v_mid = v * f_to_mid
            mer = (np.cos(h) * bx[None, :] - np.sin(h) * by[None, :]) * scale_mid
            u_rad = np.hypot(u_mid, v_mid)
            du_rad = np.hypot(mer, sd * u_mid)
            row += len(u)
            eta = np.empty(u.shape, dtype=np.complex64)
            for t, (first, fractions) in enumerate(overlaps):
                g = gains[first : first + len(fractions)]
                if len(fractions) == 1:
                    eta[t] = g[0, i] * g[0, j].conj() - coherence
                else:
                    product = (g.T * fractions.astype(np.float32)) @ g.conj()
                    eta[t] = product[i, j] - coherence
            interval_weights = np.zeros(u.shape)
            disp_weights = [np.zeros(u.shape) for _ in pairs]
            band_cache = {}
        band = sub_idx[k]
        if band not in band_cache:
            gain = (
                ctx.weights.sample_gain(u, v)
                if ratio[k] == 1
                else ctx.weights.sample_gain(u * ratio[k], v * ratio[k])
            )
            band_cache[band] = ctx.weights.density.natural * gain
        wt = band_cache[band]
        interval_weights += wt
        for box_rad, lim_outer, sub in box_groups:
            keep0 = (u >= -lim_outer) & (u < lim_outer) & (v >= -lim_outer) & (v < lim_outer)
            if not keep0.any():
                continue
            uk = u[keep0]
            vk = v[keep0]
            wb = (
                wt[keep0]
                * np.sinc(uk.astype(np.float32) * box_rad)
                * np.sinc(vk.astype(np.float32) * box_rad)
            )
            disp_weights[sub[0][1]][keep0] += wb
            if len(sub) > 1:
                idx0 = np.flatnonzero(keep0)
                for lim_sub, pi in sub[1:]:
                    sub_keep = (uk >= -lim_sub) & (uk < lim_sub) & (vk >= -lim_sub) & (vk < lim_sub)
                    if sub_keep.any():
                        disp_weights[pi].ravel()[idx0[sub_keep]] += wb[sub_keep]
        if k == len(freqs) - 1:
            for ti, (first, fractions) in enumerate(overlaps):
                radial_hist.add(
                    first,
                    fractions,
                    interval_weights[ti],
                    [dw[ti] for dw in disp_weights],
                    u_rad[ti],
                    du_rad[ti],
                )
            sw += interval_weights.sum()
        values = np.multiply(wt, eta, dtype=np.complex64)
        for grid, scale in zip(grids, uv_to_cell, strict=True):
            grid.add(u, v, values, scale)
    if not sw:
        raise ValueError("No weighted visibilities on the calibration track")
    # Fringe-diagonal prediction at unit PSF peak, before the viewport clips or averages UV.
    # See algorithms.md for the shared-antenna covariances in the pointwise prediction.
    total_power, u_centers, rate_per_bin, hist_full, hist_disp_list = radial_hist.finish()
    variance = 0.5 * params.variance * total_power
    dr = sw / math.sqrt(variance) if variance > 0 else None
    box, _, inverse_response = _grid_box_and_response(n, ctx.gridding)
    out = {}
    del grid
    for cell in reversed(cells):
        transfer = grids.pop().finish() * np.float32(n * n / (2 * sw))
        if inverse_response is not None:
            image = irfft2(transfer, s=(n, n))
            transfer = rfft2(image * inverse_response).astype(np.complex64, copy=False)
        disp_map = {
            round(float(clip_cs), 12): hist_disp_list[pair_index[(clip_cs, cell)]]
            for clip_cs in cell_clips[cell]
        }
        hist = _CalRadialHist(u_centers, rate_per_bin, hist_full, disp_map)
        out[cell] = (transfer * box, dr, hist)
    return out


_TRANSFER_CACHE = _BoundedCache(160 * 2**20)
_PEAK_CACHE = _BoundedCache(64 * 1024)
# Lock only the cache miss path, including the large gridding allocation.
_BUILD_LOCK = threading.Lock()


def _transfers(ctx, params, n, cells):
    nt, freqs = _sample_rule(ctx, n)
    cs0 = round(float(ctx.run.geometries[ctx.tag].effective_fov_deg / max(1, n // PAD)), 12)
    base = (params, id(ctx.weights), _run_key(ctx.run), ctx.gridding, n, nt, freqs, cs0)
    with _BUILD_LOCK:
        found = {cs: _TRANSFER_CACHE.get((*base, cs), ctx.weights) for cs in cells}
        missing = tuple(cs for cs, hit in found.items() if hit is None)
        if missing:
            built = _build_transfers(ctx, params, n, missing, nt, freqs)
            for cs, entry in built.items():
                _TRANSFER_CACHE.put((*base, cs), ctx.weights, entry, entry[0].nbytes)
            found.update(built)
    return found


def _apparent_peak(ctx, split):
    """Peak apparent brightness in an unaveraged restoring beam, before calibration."""
    key = split.key
    peak = _PEAK_CACHE.get(key, ctx.weights)
    if peak is not None:
        return peak
    peak = float(component_peaks(split.comps, ctx.beam).max(initial=0))
    if ctx.stokes == "I":
        run = ctx.run
        n = SPLIT_GRID
        for model in split.uncleaned_images:
            e0, e1, n0, n1 = _footprint(model, run.center.ra.deg, run.center.dec.deg)
            if not np.all(np.isfinite([e0, e1, n0, n1])):
                continue
            cs = max(_split_cell(ctx), 2 * max(e1 - e0, n1 - n0) / n)
            plane = model_plane(
                run,
                (model,),
                ctx.freqs,
                ctx.shares,
                n,
                cs,
                (e0 + e1) / 2,
                (n0 + n1) / 2,
                True,
            )
            a, b = np.array(ctx.beam[:2]) * FWHM_TO_SIGMA / (cs * 3600)
            beam = _restoring_transfer_r32(n, a, b, np.deg2rad(ctx.beam[2]))
            apparent = irfft2(rfft2(plane.astype(np.float32)) * beam, s=(n, n))
            peak = max(peak, float(np.max(np.abs(apparent), initial=0)))
    _PEAK_CACHE.put(key, ctx.weights, peak, 1024)
    return peak


def _cal_level_factor(
    hist: _CalRadialHist,
    clip_cs: float,
    sources: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    size: int,
    cs: float,
    cl: float,
    cm: float,
    bw_frac: float,
    dh_sol: float,
) -> float:
    """Full-res / display rms factor weighted by orthogonal bandwidth x time decorrelation."""
    h_disp = hist.hist_disp.get(round(float(clip_cs), 12))
    if h_disp is None:
        return 1.0
    ee, nn, w2 = sources
    if len(ee) == 0 or (bw_frac <= 0 and dh_sol <= 0):
        p_full = float(hist.hist_full.sum())
        p_disp = float(h_disp.sum())
        return max(1.0, math.sqrt(p_full / p_disp)) if p_disp > 0 else 1.0
    offs = (np.arange(8, dtype=np.float64) + 0.5) / 8.0 - 0.5
    gx, gy = np.meshgrid(cl + offs * (size * cs), cm + offs * (size * cs))
    vx, vy = gx.ravel(), gy.ravel()
    r_rad = np.deg2rad(np.hypot(vx[None, :] - ee[:, None], vy[None, :] - nn[:, None]))
    r_w = np.broadcast_to(w2[:, None], r_rad.shape)
    r_q = weighted_quantiles(r_rad.ravel(), r_w.ravel(), _ORTH_N_QUANTILES)
    ur = hist.u_centers[:, None] * r_q[None, :]
    a_bw = (bw_frac * ur)[:, :, None]
    a_t = (dh_sol * hist.rate_per_bin[:, None] * ur)[:, :, None]
    k_orth = np.mean((np.sinc(a_bw * _ORTH_COS) * np.sinc(a_t * _ORTH_SIN)) ** 2, axis=(1, 2))
    p_full = float(np.dot(hist.hist_full, k_orth))
    p_disp = float(np.dot(h_disp, k_orth))
    return max(1.0, math.sqrt(p_full / p_disp)) if p_disp > 0 else 1.0


def calibration_layer(ctx, split, sky, params, *, size, cs, cl, cm):
    """Scatter the whole apparent sky, independent of how the coherent sky was split."""
    if split is None or not split.everything:
        split = prepare_split(ctx, sky, 0, dirty=True)
    ef = ctx.run.geometries[ctx.tag].effective_fov_deg
    ladder = sidelobe_ladder(ef, size, cs, cl, cm, step=CAL_LADDER_STEP)
    cells = tuple(dict.fromkeys(lv.cs for lv in ladder))
    transfers = _transfers(ctx, params, PAD * size, cells)
    image, _, _, contribs = render_sidelobe_image(
        ctx,
        split,
        size=size,
        cs=cs,
        cl=cl,
        cm=cm,
        transfer=lambda cell: transfers[cell][0],
        transfer_key=params,
        ladder_step=CAL_LADDER_STEP,
        return_level_vars=True,
    )
    var_disp = float(image.var(dtype=np.float64))
    disp_rms = math.sqrt(var_disp)
    _, pred_dr, hist = transfers[cs]
    run = ctx.run
    interval = _interval(run, params)
    bw_frac = (
        float(run.grid.channel_width_mhz) / float(ctx.channel_freq_mhz)
        if ctx.channel_freq_mhz is not None
        else float(run.grid.bandwidth_mhz) / float(run.channel_frequencies_mhz.mean())
    )
    track = run.n_timesteps * run.dump_time_s
    sweep = abs(run.hour_angle_end_rad - run.hour_angle_start_rad)
    dh_sol = sweep * (interval / track) if track > 0 else 0.0
    var_full = var_disp
    for contrib in contribs:
        if contrib.variance <= 0:
            continue
        sources = level_source_weights(ctx, split, contrib.level.zone, contrib.excluded)
        fk = _cal_level_factor(
            hist,
            contrib.level.cs,
            sources,
            size=size,
            cs=cs,
            cl=cl,
            cm=cm,
            bw_frac=bw_frac,
            dh_sol=dh_sol,
        )
        var_full += (fk * fk - 1.0) * contrib.variance
    full_rms = math.sqrt(max(var_full, 0.0))
    brightest = _apparent_peak(ctx, split)
    return image, CalibrationMeta(
        params.amp_rms_pct,
        params.phase_rms_deg,
        interval,
        params.seed,
        _solution_count(run, interval),
        params.coherence,
        full_rms,
        disp_rms,
        float(np.max(np.abs(image), initial=0)),
        pred_dr,
        brightest / full_rms if brightest > 0 and full_rms > 0 else None,
        brightest,
    )
