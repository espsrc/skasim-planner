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
            for _ in range(2):
                rows = grid.shape[0]
                phases = grid.reshape(rows, n_out, s)
                out = np.zeros((rows, n_out), dtype=np.float32)
                # One tap at a time: the transient stays one output grid, not len(shifts).
                for col, shift in enumerate(shifts):
                    part = phases @ tap_mat[:, col]
                    k = (-shift) % n_out
                    if k == 0:
                        out += part
                    else:
                        out[:, k:] += part[:, :-k]
                        out[:, :k] += part[:, -k:]
                    del part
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
    if rescale_gain:
        ref = np.asarray(uv_subband_freqs(run), dtype=np.float64)
        f = np.asarray(freqs, dtype=np.float64)
        ratio = ref[np.abs(f[:, None] - ref[None, :]).argmin(axis=1)] / f
    for k, u, v in uv_chunks(run, nt, freqs):
        gain = (
            weights.sample_gain(u, v)
            if ratio[k] == 1
            else weights.sample_gain(u * ratio[k], v * ratio[k])
        )
        wt = weights.density.natural * gain
        sw += 2 * wt.sum()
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
            power = wt * gain
            sn += 2 * power.sum()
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
    y, x = np.nonzero(grid)
    mass = np.asarray(grid[y, x], dtype=np.float64) / sw
    u, v = (np.fft.fftfreq(n)[a] * 2 * np.pi for a in (x, y))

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
        phase = dx * u + dy * v

        def value(r_val):
            r_arr = np.asarray(r_val, dtype=np.float64)
            correction = gridding_response(r_arr * dx / n, gridding) * gridding_response(
                r_arr * dy / n, gridding
            )
            if r_arr.ndim == 0:
                return float(np.dot(np.cos(phase * float(r_arr)), mass) / correction)
            return (np.cos(np.outer(r_arr, phase)) @ mass) / correction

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

    radii = [half_power_radius(phi) for phi in angles]
    if None in radii:
        return None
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
