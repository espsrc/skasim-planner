"""Convolution gridding and first-half-power ellipse measurements."""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np

from ..provenance import Provenance
from .uv import ARCSEC, dump_count, uv_chunks, uv_subband_freqs

Gridding = Literal["kaiser_bessel", "nearest"]
# Tabulate fractional cell offsets on an eightfold grid. Accumulate each visibility
# once, then apply the two separable four-cell convolutions on the summed grid.
_OVERSAMPLE = 8
_BETA = 8.6
_WIDTH = 4


@lru_cache(maxsize=8)
def _kb_polyphase(s: int) -> tuple[tuple[int, ...], np.ndarray]:
    offsets = np.arange(-_WIDTH * s // 2, _WIDTH * s // 2 + 1)
    kernel = np.i0(_BETA * np.sqrt(1 - (2 * offsets / (_WIDTH * s)) ** 2))
    # Unit integral for every fractional phase, including integer cells.
    kernel /= np.bincount(offsets % s, kernel)[offsets % s]
    shifts = tuple(int(v) for v in np.unique(offsets // s))
    tap_mat = np.zeros((s, len(shifts)), dtype=np.float32)
    for col, shift in enumerate(shifts):
        group = offsets // s == shift
        tap_mat[offsets[group] % s, col] = kernel[group].astype(np.float32)
    return shifts, tap_mat


class VisibilityGrid:
    def __init__(self, n, mode: Gridding):
        if mode not in ("nearest", "kaiser_bessel"):
            raise ValueError(f"Unknown gridding kernel {mode!r}")
        # Kaiser-Bessel gridding needs at least two phases per cell: the deapodization
        # (gridding_response) assumes the convolution was applied, which finish() skips at s=1.
        self.scale = 1 if mode == "nearest" else max(2, min(_OVERSAMPLE, 4096 // n))
        self.n = n
        self.data = np.zeros((n * self.scale, n * self.scale), dtype=np.float32)

    def add(self, x, y, weights):
        n = len(self.data)
        a = np.floor(x * self.scale + 0.5).astype(np.int32)
        b = np.floor(y * self.scale + 0.5).astype(np.int32)
        if n & (n - 1):
            a %= n
            b %= n
        else:
            mask = np.int32(n - 1)
            a &= mask
            b &= mask
        w32 = np.asarray(weights, dtype=np.float32).ravel()
        np.add.at(self.data.ravel(), (b * np.int32(n) + a).ravel(), w32)

    def finish(self):
        grid = self.data
        s = self.scale
        if s > 1:
            shifts, tap_mat = _kb_polyphase(s)
            n_out = self.n
            n_taps = len(shifts)
            wrap_k = [(-shift) % n_out for shift in shifts]
            for _ in range(2):
                rows = grid.shape[0]
                out = np.zeros((rows, n_out), dtype=np.float32)
                for r0 in range(0, rows, 32):
                    r1 = min(rows, r0 + 32)
                    br = r1 - r0
                    prod = (grid[r0:r1].reshape(-1, s) @ tap_mat).reshape(br, n_out, n_taps)
                    sub = out[r0:r1]
                    for col, k in enumerate(wrap_k):
                        if k == 0:
                            sub += prod[:, :, col]
                        else:
                            sub[:, k:] += prod[:, :-k, col]
                            sub[:, :k] += prod[:, -k:, col]
                grid = np.ascontiguousarray(out.T)
                del out
        out_herm = grid.copy()
        out_herm[0, 0] += grid[0, 0]
        out_herm[0, 1:] += grid[0, :0:-1]
        out_herm[1:, 0] += grid[:0:-1, 0]
        out_herm[1:, 1:] += grid[:0:-1, :0:-1]
        return out_herm


def gridding_response(k, mode):
    if mode == "nearest":
        return np.ones_like(k)
    # Fourier transform of I0(beta sqrt(1-(2x/W)^2)), normalized at DC.
    z2 = _BETA**2 - (np.pi * _WIDTH * k) ** 2
    z = np.sqrt(abs(z2))
    return (
        np.where(z2 >= 0, np.sinh(z) / np.maximum(z, 1e-15), np.sinc(z / np.pi))
        * _BETA
        / np.sinh(_BETA)
    )


def grid_visibilities(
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
    """Grid imaging weights (and noise power). `n_dumps` overrides the adaptive time sampling.

    The robust gain is tabulated on the density grid of the weights' own sub-band frequencies.
    With `rescale_gain`, a sample at another frequency takes the gain at its uv position scaled
    to the nearest of those frequencies, so frequency sampling finer than the density grid's
    does not fall into cells it never filled (which have zero gain).
    """
    grid = VisibilityGrid(n, gridding) if imaging else None
    noise_grid = VisibilityGrid(n, "nearest") if noise else None
    sw = sn = 0.0
    nt = dump_count(run, exact, 3_000_000) if n_dumps is None else int(n_dumps)
    freqs = uv_subband_freqs(run) if frequencies_mhz is None else frequencies_mhz
    ratio = np.ones(len(freqs))
    sub_idx = None
    if rescale_gain:
        ref = np.asarray(uv_subband_freqs(run), dtype=np.float64)
        f = np.asarray(freqs, dtype=np.float64)
        sub_idx = np.abs(f[:, None] - ref[None, :]).argmin(axis=1)
        ratio = ref[sub_idx] / f
    reuse_band = sub_idx is not None and len(freqs) > len(ref)
    band_cache: dict[int, tuple] = {}
    for k, u, v in uv_chunks(run, nt, freqs):
        if k == 0 and band_cache:
            band_cache.clear()
        b_key = int(sub_idx[k]) if reuse_band else -1
        cached = band_cache.get(b_key) if b_key >= 0 else None
        if cached is not None:
            wt, sw_inc, power, sn_inc = cached
        else:
            gain = (
                weights.sample_gain(u, v)
                if ratio[k] == 1
                else weights.sample_gain(u * ratio[k], v * ratio[k])
            )
            wt = weights.density.natural * gain
            sw_inc = float(2 * wt.sum())
            if noise:
                power = wt * gain
                sn_inc = float(2 * power.sum())
            else:
                power = None
                sn_inc = 0.0
            if b_key >= 0:
                band_cache[b_key] = (wt, sw_inc, power, sn_inc)
        sw += sw_inc
        x, y = u * (n * cell_rad), v * (n * cell_rad)
        keep = (
            (abs(np.floor(x + 0.5)) < n / 2) & (abs(np.floor(y + 0.5)) < n / 2)
            if clip
            else slice(None)
        )
        x, y = x[keep], y[keep]
        if imaging:
            grid.add(x, y, wt[keep])
        if noise:
            sn += sn_inc
            noise_grid.add(x, y, power[keep])
    if not sw:
        raise ValueError("No weighted visibilities on the PSF track")
    return grid.finish() if imaging else None, sw, noise_grid.finish() if noise else None, sn, nt


@dataclass
class PSFDetail:
    image: np.ndarray
    cell_arcsec: float
    maj_arcsec: float
    min_arcsec: float
    pa_deg: float
    max_sidelobe: float | None
    major_cut: np.ndarray
    minor_cut: np.ndarray
    n_timesteps: int
    uv_edges: np.ndarray
    natural_weight_histogram: np.ndarray
    weight_histogram: np.ndarray
    provenance: Provenance = Provenance.ESTIMATE
    # Display patch memo: (crop size, patch, resampling factor), filled by display_psf_patch.
    display: tuple[int, np.ndarray | None, int] | None = field(
        default=None, repr=False, compare=False
    )


def display_psf_patch(psf, crop_n, gridding, *, target_px=12.0, max_size=256):
    """Central ``crop_n``² of the PSF resampled so the minor-axis FWHM spans ~``target_px`` pixels.

    The measurement grid samples the PSF just above Nyquist for the longest baseline, which can
    leave only 3-4 pixels across the main lobe. The PSF is the gridding-corrected Fourier transform
    of the gridded uv weights, so it is band-limited: recover that spectrum from the image and
    evaluate the transform at fractional pixel offsets. This gives the exact PSF between the
    samples (not an interpolation) and reproduces every original sample. Returns ``(patch, k)``
    with ``k`` the resampling factor, or ``(None, 1)`` when the crop is already fine enough.
    """
    if psf.display is not None and psf.display[0] == crop_n:
        return psf.display[1], psf.display[2]
    fwhm_px = psf.min_arcsec / psf.cell_arcsec
    k = int(np.clip(np.ceil(target_px / max(fwhm_px, 1e-9)), 1, max(1, max_size // crop_n)))
    patch = None
    if k > 1:
        n = psf.image.shape[0]
        resp = gridding_response(np.arange(-(n // 2), n - n // 2) / n, gridding)
        img = psf.image.astype(np.float64) * np.outer(resp, resp)
        spec = np.fft.ifft2(np.fft.ifftshift(img)).real  # Hermitian part of the weight grid
        freq = np.fft.fftfreq(n) * n  # signed uv cell index
        p = -(crop_n // 2) + np.arange(crop_n * k) / k  # pixel offsets of the fine samples
        a = np.exp(-2j * np.pi * np.outer(p, freq) / n)
        r = gridding_response(p / n, gridding)
        patch = ((a @ spec @ a.T).real / np.outer(r, r)).astype(np.float32)
    psf.display = (crop_n, patch, k)
    return patch, k


def compute_psf(run, uv, weights, *, gridding: Gridding = "kaiser_bessel", exact=False):
    umax = uv.umax
    # The display sample can omit the outer sub-bands on large arrays.
    umax *= uv_subband_freqs(run).max() / uv.frequencies_mhz.max()
    u_active = umax
    wy, wx = np.nonzero(weights.gain)
    if len(wx):
        half = len(weights.gain) // 2
        u_active = float(np.hypot(wx - half, wy - half).max() + 1.0) * weights.density.du
    if 0 < weights.density.maxuv < np.inf:
        umax = min(umax, weights.density.maxuv)
    taper_rad = weights.taper_arcsec / ARCSEC
    if taper_rad > 0:
        umax = min(umax, 2.2 / taper_rad)
    cell = max(1 / (2.2 * umax), taper_rad / 48)
    if u_active > 0 and umax > 2 * u_active:
        cell *= 2 ** int(np.floor(np.log2(umax / u_active)))
    for step in range(8):
        detail = _measure_psf(run, weights, cell, gridding, exact, allow_wide=(step == 7))
        if detail is not None:
            return detail
        cell *= 2
    raise ValueError("Half-power crossing outside the PSF grid")


def _measure_psf(run, weights, cell, gridding, exact, *, allow_wide=False):
    n = 512
    h = n // 2
    inner = h // 2
    rmax = h if allow_wide else inner
    grid, sw, _, _, nt = grid_visibilities(run, weights, n, cell, gridding, exact)
    coords = np.arange(-h, h)
    response = gridding_response(coords / n, gridding)
    img = np.fft.fftshift(np.fft.fft2(grid).real) / sw / np.outer(response, response)
    # Fold Hermitian-symmetric `grid` onto the `rfft` half-plane (cuts cosine count in half).
    half_g = grid[:, : h + 1].copy()
    half_g[:, 1:h] *= 2.0
    y, x = np.nonzero(half_g)
    mass = np.asarray(half_g[y, x], dtype=np.float64) / sw
    mass32 = mass.astype(np.float32)
    u = np.fft.rfftfreq(n)[x] * (2.0 * np.pi)
    v = np.fft.fftfreq(n)[y] * (2.0 * np.pi)
    u32 = u.astype(np.float32)
    v32 = v.astype(np.float32)

    def profile(phi, radii):
        dx, dy = np.sin(phi), np.cos(phi)
        xp, yp = np.clip(h - radii * dx, 0, n - 1.001), np.clip(h - radii * dy, 0, n - 1.001)
        i, j = xp.astype(int), yp.astype(int)
        a, b = xp - i, yp - j
        return (
            (1 - a) * (1 - b) * img[j, i]
            + a * (1 - b) * img[j, i + 1]
            + (1 - a) * b * img[j + 1, i]
            + a * b * img[j + 1, i + 1]
        )

    def direct(phi):
        dx, dy = np.sin(phi), np.cos(phi)
        phase32 = (np.float32(dx) * u32 + np.float32(dy) * v32).astype(np.float32, copy=False)

        def value(r_val):
            r_arr = np.asarray(r_val, dtype=np.float64)
            correction = gridding_response(r_arr * dx / n, gridding) * gridding_response(
                r_arr * dy / n, gridding
            )
            if r_arr.ndim == 0:
                val = float(np.dot(np.cos(phase32 * np.float32(r_arr)), mass32))
                return val / correction
            r32 = r_arr.astype(np.float32)[:, None]
            return (np.cos(r32 * phase32[None, :]) @ mass32).astype(np.float64) / correction

        return value

    angles = np.arange(12) * np.pi / 12
    scan = np.arange(0.25, rmax, 0.25)

    def half_power_radius(phi):
        crossings = np.flatnonzero(profile(phi, scan) <= 0.5)
        if not len(crossings):
            return None
        r = scan[crossings[0]]
        lo, hi = max(0, r - 2), min(rmax, r + 2)
        ev = direct(phi)
        if ev(lo) < 0.5:
            lo = 0.0
        while hi < rmax and ev(hi) > 0.5:
            hi = min(rmax, hi + 1)
        if hi == rmax and ev(hi) > 0.5:
            return None
        for _ in range(9):
            mid = (lo + hi) / 2
            if ev(mid) > 0.5:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    # Fast vectorized 12-angle bracket + bisection (falls back per-angle only if walk-out needed).
    sin_a = np.sin(angles)
    cos_a = np.cos(angles)
    xp_all = np.clip(h - scan[None, :] * sin_a[:, None], 0, n - 1.001)
    yp_all = np.clip(h - scan[None, :] * cos_a[:, None], 0, n - 1.001)
    ia, ja = xp_all.astype(int), yp_all.astype(int)
    fa, fb = xp_all - ia, yp_all - ja
    prof_all = (
        (1 - fa) * (1 - fb) * img[ja, ia]
        + fa * (1 - fb) * img[ja, ia + 1]
        + (1 - fa) * fb * img[ja + 1, ia]
        + fa * fb * img[ja + 1, ia + 1]
    )
    le_half = prof_all <= 0.5
    if not np.all(np.any(le_half, axis=1)):
        return None
    r_init = scan[np.argmax(le_half, axis=1)]
    lo_v = np.maximum(0.0, r_init - 2.0)
    hi_v = np.minimum(float(rmax), r_init + 2.0)
    phases12 = (
        sin_a.astype(np.float32)[:, None] * u32[None, :]
        + cos_a.astype(np.float32)[:, None] * v32[None, :]
    )

    def _eval12(rv: np.ndarray) -> np.ndarray:
        corr = gridding_response(rv * sin_a / n, gridding) * gridding_response(
            rv * cos_a / n, gridding
        )
        return (np.cos(phases12 * rv.astype(np.float32)[:, None]) @ mass32).astype(
            np.float64
        ) / corr

    lo_v = np.where(_eval12(lo_v) < 0.5, 0.0, lo_v)
    if np.any(_eval12(hi_v) > 0.5):
        radii = [half_power_radius(phi) for phi in angles]
        if None in radii:
            return None
    else:
        for _ in range(9):
            mid_v = 0.5 * (lo_v + hi_v)
            gt_h = _eval12(mid_v) > 0.5
            lo_v = np.where(gt_h, mid_v, lo_v)
            hi_v = np.where(gt_h, hi_v, mid_v)
        radii = 0.5 * (lo_v + hi_v)
    inv = 1 / np.square(radii)
    a, b, c = (
        inv.mean(),
        2 * np.mean(inv * np.cos(2 * angles)),
        2 * np.mean(inv * np.sin(2 * angles)),
    )
    amp = np.hypot(b, c)
    major_angle = (np.arctan2(c, b) + np.pi) / 2
    if amp >= a:
        # Sparse, elongated arrays can have a non-elliptical half-power contour.
        # Measure the widths along the fitted directions directly in that case.
        major_radius = half_power_radius(major_angle)
        minor_radius = half_power_radius(major_angle + np.pi / 2)
        if major_radius is None or minor_radius is None:
            return None
        maj, mn = 2 * major_radius, 2 * minor_radius
        if maj < mn:
            maj, mn = mn, maj
            major_angle += np.pi / 2
    else:
        maj, mn = 2 / np.sqrt([a - amp, a + amp])
    if not allow_wide and 2.5 * maj > inner:
        return None
    pa = np.rad2deg(major_angle)
    if pa > 90:
        pa -= 180
    r = np.linspace(0, min(2.5 * maj, h - 2), 61)

    def cut(phi):
        values = direct(phi)(r) if maj < 10 else profile(phi, r)
        return np.column_stack((r * cell * ARCSEC, values))

    outside = (np.hypot(coords[:, None], coords) > 1.5 * maj) & (
        np.maximum(np.abs(coords[:, None]), np.abs(coords)) <= int(h * 0.75)
    )
    side = img[outside].max() if outside.any() else None
    return PSFDetail(
        img.astype("f4"),
        cell * ARCSEC,
        maj * cell * ARCSEC,
        mn * cell * ARCSEC,
        pa,
        side,
        cut(np.deg2rad(pa)),
        cut(np.deg2rad(pa + 90)),
        nt,
        weights.uv_edges,
        weights.natural_weight_histogram,
        weights.weight_histogram,
    )
