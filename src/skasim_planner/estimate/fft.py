"""Shared threaded 2D real FFT helpers built on NumPy's GIL-releasing pocketfft.

NumPy's 2D ``rfft2`` / ``irfft2`` are single-threaded, but 1D ``rfft`` / ``fft`` / ``ifft`` /
``irfft`` release the GIL. Splitting large grids (>= 1024^2) across row and column blocks on a
shared thread pool yields 2.4-6.8x speed-ups on multi-core CPUs with no extra dependencies.
"""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Below 1024x1024 (1M pixels), thread-dispatch overhead matches or exceeds serial pocketfft.
THREADED_FFT_MIN_PIXELS = 1 << 20
_THREADED_BATCH_MIN_PIXELS = 1 << 19
_MAX_DEFAULT_FFT_THREADS = 8

_POOL_LOCK = threading.Lock()
_POOL: ThreadPoolExecutor | None = None
_POOL_THREADS: int = 0


def fft_num_threads() -> int:
    """Return the active worker count for threaded FFTs.

    Precedence:
    1. ``SKASIM_FFT_THREADS`` (set by the user or via ``skasim-planner serve --threads``).
    2. ``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS``, or ``MKL_NUM_THREADS`` (capped at 8 to
       avoid oversubscription on 1024^2 grids).
    3. Default ``min(8, os.cpu_count())``.
    """
    explicit = os.environ.get("SKASIM_FFT_THREADS")
    if explicit:
        try:
            return max(1, int(explicit))
        except ValueError:
            pass
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        val = os.environ.get(var)
        if val:
            try:
                return max(1, min(_MAX_DEFAULT_FFT_THREADS, int(val)))
            except ValueError:
                pass
    return max(1, min(_MAX_DEFAULT_FFT_THREADS, os.cpu_count() or 1))


def _get_pool(n_threads: int) -> ThreadPoolExecutor:
    global _POOL, _POOL_THREADS
    with _POOL_LOCK:
        if _POOL is None or _POOL_THREADS != n_threads:
            old = _POOL
            _POOL = ThreadPoolExecutor(max_workers=n_threads, thread_name_prefix="skasim-fft")
            _POOL_THREADS = n_threads
            if old is not None:
                old.shutdown(wait=False)
        return _POOL


def _axis_slices(n: int, n_threads: int) -> list[slice]:
    edges = np.linspace(0, n, min(n, n_threads) + 1).astype(int)
    return [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]


def _parallel_map(fn, n: int, n_threads: int) -> None:
    pool = _get_pool(n_threads)
    list(pool.map(fn, _axis_slices(n, n_threads)))


def _rfft2_2d(a: np.ndarray, s: tuple[int, int] | None, n_threads: int) -> np.ndarray:
    ny, nx = a.shape
    sy, sx = (ny, nx) if s is None else (int(s[0]), int(s[1]))
    if n_threads <= 1 or sy * sx < THREADED_FFT_MIN_PIXELS:
        return np.fft.rfft2(a, s=s)
    cdtype = np.complex64 if a.dtype == np.float32 else np.complex128
    hx = sx // 2 + 1
    out = np.empty((sy, hx), dtype=cdtype) if sy <= ny else np.zeros((sy, hx), dtype=cdtype)
    ny_copy = min(ny, sy)

    def rows(sl: slice) -> None:
        out[sl] = np.fft.rfft(a[sl], n=sx, axis=1)

    def cols(sl: slice) -> None:
        out[:, sl] = np.fft.fft(out[:, sl], axis=0)

    _parallel_map(rows, ny_copy, n_threads)
    _parallel_map(cols, hx, n_threads)
    return out


def _irfft2_2d(spec: np.ndarray, s: tuple[int, int] | None, n_threads: int) -> np.ndarray:
    ky, kx = spec.shape
    ny, nx = (ky, 2 * (kx - 1)) if s is None else (int(s[0]), int(s[1]))
    if n_threads <= 1 or ny * nx < THREADED_FFT_MIN_PIXELS:
        return np.fft.irfft2(spec, s=(ny, nx))
    cdtype = np.complex64 if spec.dtype == np.complex64 else np.complex128
    rdtype = np.float32 if cdtype == np.complex64 else np.float64
    tmp = np.empty((ny, kx), dtype=cdtype)

    def cols(sl: slice) -> None:
        tmp[:, sl] = np.fft.ifft(spec[:, sl], n=ny, axis=0)

    _parallel_map(cols, kx, n_threads)
    out = np.empty((ny, nx), dtype=rdtype)

    def rows(sl: slice) -> None:
        out[sl] = np.fft.irfft(tmp[sl], n=nx, axis=1)

    _parallel_map(rows, ny, n_threads)
    return out


def rfft2(a: np.ndarray, *, s: tuple[int, int] | None = None) -> np.ndarray:
    """Drop-in threaded replacement for ``np.fft.rfft2`` on 2D or batched 3D real arrays."""
    arr = np.asarray(a)
    if arr.dtype not in (np.float32, np.float64):
        arr = arr.astype(np.float32, copy=False)
    n_threads = fft_num_threads()
    if arr.ndim == 2:
        return _rfft2_2d(arr, s, n_threads)
    if arr.ndim == 3:
        batch, ny, nx = arr.shape
        sy, sx = (ny, nx) if s is None else (int(s[0]), int(s[1]))
        if batch == 1:
            return _rfft2_2d(arr[0], s, n_threads)[None, :, :]
        if n_threads <= 1 or batch * sy * sx < _THREADED_BATCH_MIN_PIXELS:
            return np.fft.rfft2(arr, s=s, axes=(-2, -1))
        cdtype = np.complex64 if arr.dtype == np.float32 else np.complex128
        out = np.empty((batch, sy, sx // 2 + 1), dtype=cdtype)

        def run_batch(sl: slice) -> None:
            out[sl] = np.fft.rfft2(arr[sl], s=s, axes=(-2, -1))

        _parallel_map(run_batch, batch, n_threads)
        return out
    return np.fft.rfft2(arr, s=s)


def _as_complex_spec(spec: np.ndarray) -> np.ndarray:
    arr = np.asarray(spec)
    if arr.dtype in (np.complex64, np.complex128):
        return arr
    if arr.dtype in (np.float32, np.float16):
        return arr.astype(np.complex64, copy=False)
    return arr.astype(np.complex128, copy=False)


def irfft2(spec: np.ndarray, *, s: tuple[int, int] | None = None) -> np.ndarray:
    """Drop-in threaded replacement for ``np.fft.irfft2`` on 2D or batched 3D spectra."""
    arr = _as_complex_spec(spec)
    n_threads = fft_num_threads()
    if arr.ndim == 2:
        return _irfft2_2d(arr, s, n_threads)
    if arr.ndim == 3:
        batch, ky, kx = arr.shape
        ny, nx = (ky, 2 * (kx - 1)) if s is None else (int(s[0]), int(s[1]))
        if batch == 1:
            return _irfft2_2d(arr[0], (ny, nx), n_threads)[None, :, :]
        if n_threads <= 1 or batch * ny * nx < _THREADED_BATCH_MIN_PIXELS:
            return np.fft.irfft2(arr, s=(ny, nx), axes=(-2, -1))
        rdtype = np.float32 if arr.dtype == np.complex64 else np.float64
        out = np.empty((batch, ny, nx), dtype=rdtype)

        def run_batch(sl: slice) -> None:
            out[sl] = np.fft.irfft2(arr[sl], s=(ny, nx), axes=(-2, -1))

        _parallel_map(run_batch, batch, n_threads)
        return out
    return np.fft.irfft2(arr, s=s)


def irfft2_crop(spec: np.ndarray, n: int, crop: slice) -> np.ndarray:
    """Compute ``np.fft.irfft2(spec, s=(n, n))[crop, crop]``, transforming only kept rows."""
    arr = _as_complex_spec(spec)
    n_threads = fft_num_threads()
    if n_threads <= 1 or n * n < THREADED_FFT_MIN_PIXELS:
        return np.fft.irfft2(arr, s=(n, n))[crop, crop]
    cdtype = np.complex64 if arr.dtype == np.complex64 else np.complex128
    rdtype = np.float32 if cdtype == np.complex64 else np.float64
    tmp = np.empty((n, arr.shape[1]), dtype=cdtype)

    def cols(sl: slice) -> None:
        tmp[:, sl] = np.fft.ifft(arr[:, sl], n=n, axis=0)

    _parallel_map(cols, arr.shape[1], n_threads)
    kept = tmp[crop]
    out = np.empty((kept.shape[0], n), dtype=rdtype)

    def rows(sl: slice) -> None:
        out[sl] = np.fft.irfft(kept[sl], n=n, axis=1)

    _parallel_map(rows, kept.shape[0], n_threads)
    return out[:, crop]
