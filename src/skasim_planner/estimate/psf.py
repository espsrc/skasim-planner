"""Convolution gridding and first-half-power ellipse measurements."""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np

from ..provenance import Provenance
from ..registry import C_M_S
from .uv import ARCSEC, baseline_vectors_ordered, dump_count, uv_subband_freqs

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
        n32 = np.int32(n)
        a = np.floor(x * self.scale + 0.5).astype(np.int32)
        b = np.floor(y * self.scale + 0.5).astype(np.int32)
        if n & (n - 1):
            a %= n32
            b %= n32
        else:
            mask = np.int32(n - 1)
            a &= mask
            b &= mask
        b *= n32
        b += a
        w32 = np.asarray(weights, dtype=np.float32).ravel()
        np.add.at(self.data.ravel(), b.ravel(), w32)

    def _add_scaled(
        self,
        u: np.ndarray,
        v: np.ndarray,
        scale_factor: float,
        weights: np.ndarray,
        buf: np.ndarray,
        *,
        clipped: bool,
    ) -> None:
        """Accumulate weights at ``(u * scale_factor / self.scale, v * scale_factor / self.scale)``.

        When ``clipped`` is True, coordinates lie strictly inside ``[-n/2, n/2)`` so shifting by
        ``ng + 0.5`` keeps all values positive (``astype(int32)`` matches ``floor``) and a single
        conditional subtraction replaces integer modulo.
        """
        m_sz = u.size
        if m_sz == 0:
            return
        ng = len(self.data)
        if ng == 1:
            self.data[0, 0] += float(np.asarray(weights).sum(dtype=np.float64))
            return
        ng32 = np.int32(ng)
        tmp = buf[:m_sz]
        if clipped:
            off_pos = ng + 0.5
            np.multiply(u, scale_factor, out=tmp)
            tmp += off_pos
            a = tmp.astype(np.int32)
            np.subtract(a, ng32, out=a, where=(a >= ng32))

            np.multiply(v, scale_factor, out=tmp)
            tmp += off_pos
            b = tmp.astype(np.int32)
            np.subtract(b, ng32, out=b, where=(b >= ng32))
        else:
            np.multiply(u, scale_factor, out=tmp)
            tmp += 0.5
            np.floor(tmp, out=tmp)
            a = tmp.astype(np.int32)

            np.multiply(v, scale_factor, out=tmp)
            tmp += 0.5
            np.floor(tmp, out=tmp)
            b = tmp.astype(np.int32)

            if ng & (ng - 1):
                a %= ng32
                b %= ng32
            else:
                mask = np.int32(ng - 1)
                a &= mask
                b &= mask
        b *= ng32
        b += a
        np.add.at(self.data.ravel(), b, weights)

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
    density_freqs = (
        weights.density.frequencies_mhz
        if weights.density.frequencies_mhz is not None
        else uv_subband_freqs(run)
    )
    freqs = density_freqs if frequencies_mhz is None else frequencies_mhz
    f_arr = np.asarray(freqs, dtype=np.float64)
    nf = len(f_arr)
    f_scales = f_arr * (1e6 / C_M_S)

    ratio = np.ones(nf, dtype=np.float64)
    sub_idx = None
    ref_scales = None
    if rescale_gain and nf:
        ref = np.asarray(density_freqs, dtype=np.float64)
        sub_idx = np.abs(f_arr[:, None] - ref[None, :]).argmin(axis=1)
        ratio = ref[sub_idx] / f_arr
        ref_scales = ref * (1e6 / C_M_S)
    has_uv_mod = bool(weights.density.minuv or weights.density.maxuv or weights.taper_arcsec)
    reuse_band = (
        sub_idx is not None
        and nf > len(ref_scales)
        and not has_uv_mod
        and weights.density.dropped_fraction == 0.0
    )
    used_bands = np.unique(sub_idx) if reuse_band else ()

    bx, by, bz, perm = baseline_vectors_ordered(run.array)
    nat32 = np.ascontiguousarray(weights.density.natural[perm], dtype=np.float32)
    nb = len(bx)
    sweep = run.hour_angle_end_rad - run.hour_angle_start_rad
    sd, cd = np.sin(run.center.dec.rad), np.cos(run.center.dec.rad)

    c_cell = n * cell_rad
    c_img = c_cell * grid.scale if imaging else 0.0
    lim = ((n - 1) // 2) + 0.5
    # When clipping, walk frequencies from lowest to highest so the in-bounds subset only shrinks.
    f_order = np.argsort(f_scales) if (clip and nf > 1) else np.arange(nf)

    block_t = max(1, min(nt, 512))
    block_b = max(1, min(nb, 65536 // block_t))
    buf_f = np.empty(block_b * block_t, dtype=np.float64)

    for t0 in range(0, nt, block_t):
        t1 = min(nt, t0 + block_t)
        h = run.hour_angle_start_rad + (np.arange(t0, t1) + 0.5) * sweep / nt
        sh = np.sin(h)
        ch = np.cos(h)
        for b0 in range(0, nb, block_b):
            b1 = min(nb, b0 + block_b)
            bxb = bx[b0:b1, None]
            byb = by[b0:b1, None]
            bzb = bz[b0:b1, None]
            natb = nat32[b0:b1, None]
            um = bxb * sh + byb * ch
            vm = (-sd) * (bxb * ch - byb * sh) + cd * bzb

            band_wt: dict[int, tuple] = {}
            if reuse_band:
                for b_key_raw in used_bands:
                    b_key = int(b_key_raw)
                    gain = weights._sample_gain_scaled(um, vm, float(ref_scales[b_key]))
                    wt = (natb * gain).astype(np.float32, copy=False)
                    sw_inc = float(2.0 * wt.sum(dtype=np.float64))
                    if noise:
                        power = (wt * gain).astype(np.float32, copy=False)
                        sn_inc = float(2.0 * power.sum(dtype=np.float64))
                    else:
                        power = None
                        sn_inc = 0.0
                    band_wt[b_key] = (wt, sw_inc, power, sn_inc)

            if clip:
                um_cur = um.ravel()
                vm_cur = vm.ravel()
                if reuse_band:
                    wt_cur = {bk: entry[0].ravel() for bk, entry in band_wt.items()}
                    pw_cur = (
                        {bk: entry[2].ravel() for bk, entry in band_wt.items()} if noise else {}
                    )
                else:
                    tile_idx: np.ndarray | None = None

                for k in f_order:
                    f_sc = float(f_scales[k])
                    if reuse_band:
                        b_key = int(sub_idx[k])
                        _, sw_inc, _, sn_inc = band_wt[b_key]
                        sw += sw_inc
                        if noise:
                            sn += sn_inc
                    else:
                        d_sc = f_sc * float(ratio[k]) if rescale_gain else f_sc
                        gain = weights._sample_gain_scaled(um, vm, f_sc, density_scale=d_sc)
                        wt_full = (natb * gain).astype(np.float32, copy=False)
                        sw += float(2.0 * wt_full.sum(dtype=np.float64))
                        if noise:
                            pw_full = (wt_full * gain).astype(np.float32, copy=False)
                            sn += float(2.0 * pw_full.sum(dtype=np.float64))
                        else:
                            pw_full = None

                    if um_cur.size == 0:
                        continue
                    lim_m = lim / (f_sc * c_cell) if f_sc > 0.0 else np.inf
                    mk = (
                        (um_cur >= -lim_m)
                        & (um_cur < lim_m)
                        & (vm_cur >= -lim_m)
                        & (vm_cur < lim_m)
                    )
                    if not mk.all():
                        if not mk.any():
                            um_cur = um_cur[:0]
                            continue
                        um_cur = um_cur[mk]
                        vm_cur = vm_cur[mk]
                        if reuse_band:
                            wt_cur = {bk: arr[mk] for bk, arr in wt_cur.items()}
                            if noise:
                                pw_cur = {bk: arr[mk] for bk, arr in pw_cur.items()}
                        else:
                            tile_idx = np.flatnonzero(mk) if tile_idx is None else tile_idx[mk]

                    if imaging:
                        w_use = (
                            wt_cur[int(sub_idx[k])]
                            if reuse_band
                            else (
                                wt_full.ravel() if tile_idx is None else wt_full.ravel()[tile_idx]
                            )
                        )
                        grid._add_scaled(um_cur, vm_cur, f_sc * c_img, w_use, buf_f, clipped=True)
                    if noise:
                        p_use = (
                            pw_cur[int(sub_idx[k])]
                            if reuse_band
                            else (
                                pw_full.ravel() if tile_idx is None else pw_full.ravel()[tile_idx]
                            )
                        )
                        noise_grid._add_scaled(
                            um_cur, vm_cur, f_sc * c_cell, p_use, buf_f, clipped=True
                        )
            else:
                um_r = um.ravel()
                vm_r = vm.ravel()
                for k in range(nf):
                    f_sc = float(f_scales[k])
                    if reuse_band:
                        b_key = int(sub_idx[k])
                        wt_tile, sw_inc, pw_tile, sn_inc = band_wt[b_key]
                        sw += sw_inc
                        if noise:
                            sn += sn_inc
                    else:
                        d_sc = f_sc * float(ratio[k]) if rescale_gain else f_sc
                        gain = weights._sample_gain_scaled(um, vm, f_sc, density_scale=d_sc)
                        wt_tile = (natb * gain).astype(np.float32, copy=False)
                        sw += float(2.0 * wt_tile.sum(dtype=np.float64))
                        if noise:
                            pw_tile = (wt_tile * gain).astype(np.float32, copy=False)
                            sn += float(2.0 * pw_tile.sum(dtype=np.float64))
                        else:
                            pw_tile = None
                    if imaging:
                        grid._add_scaled(
                            um_r, vm_r, f_sc * c_img, wt_tile.ravel(), buf_f, clipped=False
                        )
                    if noise:
                        noise_grid._add_scaled(
                            um_r, vm_r, f_sc * c_cell, pw_tile.ravel(), buf_f, clipped=False
                        )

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
    density_freqs = (
        weights.density.frequencies_mhz
        if weights.density.frequencies_mhz is not None
        else uv_subband_freqs(run)
    )
    umax *= np.asarray(density_freqs, dtype=np.float64).max() / uv.frequencies_mhz.max()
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
