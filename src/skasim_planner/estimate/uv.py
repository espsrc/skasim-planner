"""Streaming Earth-rotation synthesis. Baselines are ordered by station pair i < j."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..provenance import Provenance
from ..registry import C_M_S
from ..skasim_adapter import ResolvedRun

ARCSEC = 3600 * 180 / np.pi
EXACT_LIMIT = 25_000_000
MAX_EXACT_VISIBILITIES = 2_500_000_000


def enu_to_xyz(e, n, u, lat_deg):
    n, u = np.asarray(n), np.asarray(u)
    lat = np.deg2rad(lat_deg)
    return (-np.sin(lat) * n + np.cos(lat) * u, np.asarray(e), np.cos(lat) * n + np.sin(lat) * u)


@lru_cache(maxsize=24)
def _baseline_vectors_cached(
    key: str,
    lat_deg: float,
    n_stations: int,
    e_bytes: bytes,
    n_bytes: bytes,
    u_bytes: bytes,
):
    e = np.frombuffer(e_bytes, dtype=np.float64)
    n = np.frombuffer(n_bytes, dtype=np.float64)
    u = np.frombuffer(u_bytes, dtype=np.float64)
    i, j = np.triu_indices(n_stations, 1)
    return tuple(axis[j] - axis[i] for axis in enu_to_xyz(e, n, u, lat_deg))


def baseline_vectors(array):
    e = np.ascontiguousarray(array.e, dtype=np.float64)
    n = np.ascontiguousarray(array.n, dtype=np.float64)
    u = np.ascontiguousarray(array.u, dtype=np.float64)
    return _baseline_vectors_cached(
        getattr(array, "key", ""),
        float(array.lat_deg),
        int(array.n_stations),
        e.tobytes(),
        n.tobytes(),
        u.tobytes(),
    )


def _morton_order_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Order 3D baseline vectors along a 10-bit Morton Z-curve for UV gridding cache locality."""
    if len(x) <= 1:
        return np.arange(len(x), dtype=np.intp)

    def _norm10(a: np.ndarray) -> np.ndarray:
        lo, hi = float(a.min()), float(a.max())
        span = hi - lo
        if span <= 0.0:
            return np.zeros(len(a), dtype=np.uint32)
        return np.clip(((a - lo) * (1023.0 / span)).astype(np.uint32), 0, 1023)

    def _part1by2(n: np.ndarray) -> np.ndarray:
        n = (n ^ (n << np.uint32(16))) & np.uint32(0x030000FF)
        n = (n ^ (n << np.uint32(8))) & np.uint32(0x0300F00F)
        n = (n ^ (n << np.uint32(4))) & np.uint32(0x030C30C3)
        n = (n ^ (n << np.uint32(2))) & np.uint32(0x09249249)
        return n

    code = (
        _part1by2(_norm10(x))
        | (_part1by2(_norm10(y)) << np.uint32(1))
        | (_part1by2(_norm10(z)) << np.uint32(2))
    )
    return np.argsort(code, kind="mergesort")


@lru_cache(maxsize=24)
def _baseline_vectors_ordered_cached(
    key: str,
    lat_deg: float,
    n_stations: int,
    e_bytes: bytes,
    n_bytes: bytes,
    u_bytes: bytes,
):
    x, y, z = _baseline_vectors_cached(key, lat_deg, n_stations, e_bytes, n_bytes, u_bytes)
    perm = _morton_order_3d(x, y, z)
    return (
        np.ascontiguousarray(x[perm]),
        np.ascontiguousarray(y[perm]),
        np.ascontiguousarray(z[perm]),
        perm,
    )


def baseline_vectors_ordered(array):
    """Return Morton-ordered ``(bx, by, bz, perm)`` for cache-friendly UV gridding."""
    e = np.ascontiguousarray(array.e, dtype=np.float64)
    n = np.ascontiguousarray(array.n, dtype=np.float64)
    u = np.ascontiguousarray(array.u, dtype=np.float64)
    return _baseline_vectors_ordered_cached(
        getattr(array, "key", ""),
        float(array.lat_deg),
        int(array.n_stations),
        e.tobytes(),
        n.tobytes(),
        u.tobytes(),
    )


def _clear_baseline_caches() -> None:
    _baseline_vectors_cached.cache_clear()
    _baseline_vectors_ordered_cached.cache_clear()


baseline_vectors.cache_info = _baseline_vectors_cached.cache_info  # type: ignore[attr-defined]
baseline_vectors.cache_clear = _clear_baseline_caches  # type: ignore[attr-defined]


def uv_subband_freqs(resolved_grid: ResolvedRun, legacy_half_channel_offset=False):
    """Sub-band centres in MHz. Preserve an already resolved legacy grid."""
    run = resolved_grid
    freq = run.config.observation.frequency_mhz
    bw, n, df = run.grid
    nf = min(5, n) if bw / freq > 0.02 else 1
    mean = freq - df / 2 if legacy_half_channel_offset else run.channel_frequencies_mhz.mean()
    return mean + ((np.arange(nf) + 0.5) / nf - 0.5) * bw


def density_subband_freqs(run: ResolvedRun, du: float):
    """Sub-band centres in MHz for Briggs density gridding.

    Uses multiple sub-bands on wideband observations (B/nu > 2%) and also on short narrowband
    snapshots where radial frequency spread exceeds one density cell, preventing single-frequency
    channel pile-up from under-predicting the Briggs penalty.
    """
    freq = run.config.observation.frequency_mhz
    bw, n, _ = run.grid
    nf = min(5, n) if bw / freq > 0.02 else 1
    if nf == 1 and n > 1:
        sweep = run.up_sweep_rad
        u_max_est = run.array.bmax_m * (freq * 1e6 / C_M_S)
        if sweep < 0.05 and du > 0 and (bw / freq) * u_max_est > du:
            nf = min(5, n)
    mean = run.channel_frequencies_mhz.mean()
    return mean + ((np.arange(nf) + 0.5) / nf - 0.5) * bw


def dump_count(run, exact, budget):
    """Time samples for a synthesis: every dump above the elevation limit, or fewer."""
    run.check_track()
    n_up = run.n_timesteps_up
    width = len(baseline_vectors(run.array)[0]) * len(uv_subband_freqs(run))
    if exact:
        total_vis = n_up * width
        if total_vis > MAX_EXACT_VISIBILITIES:
            raise ValueError(
                f"Exact synthesis requires {total_vis:,} visibility samples "
                f"(limit {MAX_EXACT_VISIBILITIES:,}); use Fast mode or increase dump_time_s."
            )
        return n_up
    if n_up * width <= EXACT_LIMIT:
        return n_up
    return max(1, min(n_up, budget // width))


def uvw(baselines, ha_rad, dec_rad):
    x, y, z = baselines
    sh, ch = np.sin(ha_rad), np.cos(ha_rad)
    sd, cd = np.sin(dec_rad), np.cos(dec_rad)
    meridian = ch * x - sh * y
    return sh * x + ch * y, -sd * meridian + cd * z, cd * meridian + sd * z


def uv_chunks(run, nt, frequencies, *, cancel_event=None):
    """Yield (frequency index, u, v) arrays shaped (time, baseline), in wavelengths.

    The ``nt`` samples cover only the time above the run's elevation limit.
    """
    x, y, z = baseline_vectors(run.array)
    step = max(1, 131072 // len(x))
    sd, cd = np.sin(run.center.dec.rad), np.cos(run.center.dec.rad)
    for start in range(0, nt, step):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Synthesis cancelled by newer request")
        h = run.sample_hour_angles(np.arange(start, min(start + step, nt))[:, None], nt)
        sh, ch = np.sin(h), np.cos(h)
        u, v = sh * x + ch * y, -sd * (ch * x - sh * y) + cd * z
        for k, f in enumerate(frequencies):
            scale = f * 1e6 / C_M_S
            yield k, u * scale, v * scale


@dataclass
class UVSamples:
    u: np.ndarray
    v: np.ndarray
    frequencies_mhz: np.ndarray
    umax: float
    n_timesteps: int
    provenance: Provenance = Provenance.ESTIMATE


def compute_uv_samples(run):
    """Display uv samples over the time above the run's elevation limit."""
    run.check_track()
    nb = len(baseline_vectors(run.array)[0])
    frequencies = uv_subband_freqs(run)
    nf = max(1, min(len(frequencies), 1_200_000 // (8 * nb)))
    nt = max(1, min(96, run.n_timesteps_up, 1_200_000 // (nb * nf)))
    frequencies = frequencies.mean() + ((np.arange(nf) + 0.5) / nf - 0.5) * run.grid.bandwidth_mhz
    u, v = (np.empty((nt, nf, nb), np.float32) for _ in range(2))
    offsets = np.zeros(nf, int)
    for k, a, b in uv_chunks(run, nt, frequencies):
        rows = slice(offsets[k], offsets[k] + len(a))
        u[rows, k], v[rows, k] = a, b
        offsets[k] += len(a)
    return UVSamples(u, v, frequencies, float(max(abs(u).max(), abs(v).max())), nt)
