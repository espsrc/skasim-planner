"""Convolution gridding and first-half-power ellipse measurements."""

from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace
from typing import Literal

import numpy as np

from ..provenance import Provenance
from ..registry import C_M_S
from .uv import ARCSEC, baseline_vectors_ordered, dump_count, uv_chunks, uv_subband_freqs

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
    var32 = (
        np.ascontiguousarray(weights.density.noise_var[perm], dtype=np.float32)
        if (noise and weights.density.noise_var is not None)
        else None
    )
    nb = len(bx)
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
        h = run.sample_hour_angles(np.arange(t0, t1), nt)
        sh = np.sin(h)
        ch = np.cos(h)
        for b0 in range(0, nb, block_b):
            b1 = min(nb, b0 + block_b)
            bxb = bx[b0:b1, None]
            byb = by[b0:b1, None]
            bzb = bz[b0:b1, None]
            natb = nat32[b0:b1, None]
            varb = var32[b0:b1, None] if var32 is not None else None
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
                        power = (
                            (wt * gain * varb).astype(np.float32, copy=False)
                            if varb is not None
                            else (wt * gain).astype(np.float32, copy=False)
                        )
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
                            pw_full = (
                                (wt_full * gain * varb).astype(np.float32, copy=False)
                                if varb is not None
                                else (wt_full * gain).astype(np.float32, copy=False)
                            )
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
                            pw_tile = (
                                (wt_tile * gain * varb).astype(np.float32, copy=False)
                                if varb is not None
                                else (wt_tile * gain).astype(np.float32, copy=False)
                            )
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


def _beam_grid(run, weights, n, cell_rad, gridding, exact, *, clip=False):
    """``(uv grid, sum, n_dumps, image response)`` for a beam image of ``n`` pixels.

    Weights with ``beam_cells`` hold every channel and dump at the centres of WSClean's weight
    cells; averaging over a cell multiplies the beam by a sinc, which the response takes out. A
    beam image wider than the padded image would show replicas, so it uses the uv tracks.
    """
    coords = np.arange(-(n // 2), n - n // 2)
    response = gridding_response(coords / n, gridding)
    if weights.beam_cells is not None:
        u, v, w, du = weights.beam_cells()
        if n * cell_rad * du <= 1.0:
            grid = VisibilityGrid(n, gridding)
            size = n * cell_rad
            total = 2.0 * float(w.sum(dtype=np.float64))
            if clip:
                keep = np.maximum(np.abs(u), np.abs(v)) * size < (n - 1) // 2 + 0.5
                u, v, w = u[keep], v[keep], w[keep]
            if total <= 0.0:
                raise ValueError("No weighted visibilities on the PSF track")
            grid.add(u * size, v * size, w)
            response = response * np.sinc(coords * cell_rad * du)
            return grid.finish(), total, run.n_timesteps_up, response
    grid, sw, _, _, nt = grid_visibilities(run, weights, n, cell_rad, gridding, exact, clip=clip)
    return grid, sw, nt, response


def compute_psf(run, uv, weights, *, gridding: Gridding = "kaiser_bessel", exact=False):
    umax = uv.umax
    # The display sample can omit the outer sub-bands on large arrays.
    density_freqs = (
        weights.density.frequencies_mhz
        if weights.density.frequencies_mhz is not None
        else uv_subband_freqs(run)
    )
    if weights.beam_cells is not None and not weights.per_channel:
        density_freqs = run.channel_frequencies_mhz  # the cells hold every channel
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
    # Step 0 has Nyquist = 1/(2*cell) >= umax (unaliased). If the beam is too wide for
    # inner=128 px at this cell, fall back to the unaliased 1-D projection measurement
    # rather than doubling cell with clip=False (which aliases long baselines modulo 1/cell).
    detail = _measure_psf(run, weights, cell, gridding, exact, allow_wide=False)
    if detail is not None:
        return detail
    return _measure_psf_unaliased(run, weights, cell, gridding, exact)


def _tapered_psf_anchors(run, tag: str, weights, *, gridding: Gridding, exact: bool):
    """Build and cache single-channel tapered PSF anchors across the band on ``weights``."""
    cache = getattr(weights, "_channel_psf_cache", None)
    key = (tag, gridding, bool(exact))
    if cache is not None and key in cache:
        return cache[key]
    all_f = np.asarray(run.channel_frequencies_mhz, dtype=np.float64)
    f_lo, f_hi = float(all_f.min()), float(all_f.max())
    if f_hi <= f_lo * (1.0 + 1e-9):
        a_freqs = np.array([f_lo], dtype=np.float64)
    elif f_hi / f_lo <= 1.05:
        a_freqs = np.array([f_lo, f_hi], dtype=np.float64)
    elif len(all_f) <= 7:
        a_freqs = np.sort(all_f)
    else:
        a_freqs = np.geomspace(f_lo, f_hi, 7)
    from .weighting import compute_channel_weights

    a_maj = np.empty(len(a_freqs), dtype=np.float64)
    a_min = np.empty(len(a_freqs), dtype=np.float64)
    a_pa = np.empty(len(a_freqs), dtype=np.float64)
    for i, fc in enumerate(a_freqs):
        ch_wt = compute_channel_weights(run, tag, float(fc), exact=exact)
        uv_1ch = SimpleNamespace(
            umax=float(run.array.bmax_m * float(fc) * 1e6 / C_M_S),
            frequencies_mhz=np.array([float(fc)], dtype=np.float64),
        )
        ch_psf = compute_psf(run, uv_1ch, ch_wt, gridding=gridding, exact=exact)
        a_maj[i] = float(ch_psf.maj_arcsec)
        a_min[i] = float(ch_psf.min_arcsec)
        a_pa[i] = float(ch_psf.pa_deg)
    ang2 = np.deg2rad(2.0 * a_pa)
    anchors = (np.log(a_freqs), np.log(a_maj), np.log(a_min), np.cos(ang2), np.sin(ang2))
    if cache is not None:
        cache[key] = anchors
    return anchors


def channel_psf_table(
    run,
    tag: str,
    weights,
    psf: PSFDetail,
    freqs_mhz: np.ndarray,
    *,
    gridding: Gridding = "kaiser_bessel",
    exact: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-channel ``(maj, min, pa)`` arrays for a spectral cube (H3).

    Untapered passes retain exact ``mean_freq / freq_mhz`` scaling with fixed PA.
    Passes with ``-taper-gaussian`` refit single-channel weights and PSF at band
    anchor frequencies (matching WSClean's ``ImageWeightCache::recalculateWeights``
    + ``SetGaussianTaper``) and log-interpolate across the band, cached on ``weights``.
    """
    f_arr = np.asarray(freqs_mhz, dtype=np.float64)
    n_ch = len(f_arr)
    if getattr(weights, "taper_arcsec", 0.0) <= 0.0:
        scales = float(run.channel_frequencies_mhz.mean()) / f_arr
        return (
            psf.maj_arcsec * scales,
            psf.min_arcsec * scales,
            np.full(n_ch, float(psf.pa_deg), dtype=np.float64),
        )
    log_af, log_maj, log_min, cos2, sin2 = _tapered_psf_anchors(
        run, tag, weights, gridding=gridding, exact=exact
    )
    log_f = np.log(f_arr)
    maj_out = np.exp(np.interp(log_f, log_af, log_maj))
    min_out = np.exp(np.interp(log_f, log_af, log_min))
    c_pa = np.interp(log_f, log_af, cos2)
    s_pa = np.interp(log_f, log_af, sin2)
    pa_out = np.rad2deg(0.5 * np.arctan2(s_pa, c_pa))
    pa_out = np.where(pa_out <= -90.0, pa_out + 180.0, pa_out)
    return maj_out, min_out, pa_out


def channel_psf_axes(
    run,
    tag: str,
    weights,
    psf: PSFDetail,
    freq_mhz: float,
    *,
    gridding: Gridding = "kaiser_bessel",
    exact: bool = False,
) -> tuple[float, float, float]:
    """Return per-channel ``(maj_arcsec, min_arcsec, pa_deg)`` at ``freq_mhz`` (H3)."""
    maj, mn, pa = channel_psf_table(
        run,
        tag,
        weights,
        psf,
        np.array([float(freq_mhz)], dtype=np.float64),
        gridding=gridding,
        exact=exact,
    )
    return float(maj[0]), float(mn[0]), float(pa[0])


def _measure_psf_unaliased(run, weights, cell_init, gridding, exact):
    """Measure wide or strongly elongated PSFs without UV aliasing.

    Evaluates 1-D radial profiles directly along each azimuth using per-angle unaliased UV
    projections, and builds the 512x512 display PSF without modulo-Nyquist wrap.
    """
    nt = dump_count(run, exact, 3_000_000)
    freqs = (
        weights.density.frequencies_mhz
        if weights.density.frequencies_mhz is not None
        else uv_subband_freqs(run)
    )
    f_arr = np.asarray(freqs, dtype=np.float64)
    nb = len(weights.density.natural)
    direct_mode = nt * len(f_arr) * nb <= 100_000

    if weights.beam_cells is not None:
        u_c, v_c, w_c, _ = weights.beam_cells()
        step = 1_000_000
        direct_mode = len(w_c) <= 100_000

        def samples():
            for i in range(0, len(w_c), step):
                yield u_c[i : i + step], v_c[i : i + step], w_c[i : i + step]

    else:

        def samples():
            for _, u_b, v_b in uv_chunks(run, nt, f_arr):
                yield u_b, v_b, weights.density.natural * weights.sample_gain(u_b, v_b)

    u_all = v_all = w_all = None
    sw_total = 0.0
    if direct_mode:
        us: list[np.ndarray] = []
        vs: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        for u_b, v_b, w_b in samples():
            m = w_b > 0
            if m.any():
                us.append(np.asarray(u_b[m], dtype=np.float64))
                vs.append(np.asarray(v_b[m], dtype=np.float64))
                ws.append(np.asarray(w_b[m], dtype=np.float64))
        if not ws:
            raise ValueError("No weighted visibilities on the PSF track")
        u_all = np.concatenate(us)
        v_all = np.concatenate(vs)
        w_all = np.concatenate(ws)
        sw_total = float(w_all.sum())

    def _project_angles(
        angles_rad: np.ndarray,
    ) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Return (q_max, [(q_bins, w_norm), ...]) for each angle in ``angles_rad``."""
        sin_a = np.sin(angles_rad)
        cos_a = np.cos(angles_rad)
        n_ang = len(angles_rad)
        if direct_mode:
            assert u_all is not None and v_all is not None and w_all is not None
            q_max = np.zeros(n_ang, dtype=np.float64)
            w_norm = w_all / sw_total
            out: list[tuple[np.ndarray, np.ndarray]] = []
            for i in range(n_ang):
                q = np.abs(u_all * sin_a[i] + v_all * cos_a[i])
                q_max[i] = float(q.max())
                out.append((q, w_norm))
            return q_max, out

        # Large-visibility streaming path: 2-pass 2048-bin 1-D projection per angle.
        q_max = np.zeros(n_ang, dtype=np.float64)
        sw_loc = 0.0
        for u_b, v_b, w_b in samples():
            m = w_b > 0
            if not m.any():
                continue
            um, vm = u_b[m], v_b[m]
            sw_loc += float(w_b[m].sum(dtype=np.float64))
            for i in range(n_ang):
                qm = float(np.abs(um * sin_a[i] + vm * cos_a[i]).max())
                if qm > q_max[i]:
                    q_max[i] = qm
        if sw_loc <= 0.0:
            raise ValueError("No weighted visibilities on the PSF track")
        n_bins = 2048
        hists = np.zeros((n_ang, n_bins), dtype=np.float64)
        for u_b, v_b, w_b in samples():
            m = w_b > 0
            if not m.any():
                continue
            um = np.asarray(u_b[m], dtype=np.float64)
            vm = np.asarray(v_b[m], dtype=np.float64)
            wm = np.asarray(w_b[m], dtype=np.float64)
            for i in range(n_ang):
                if q_max[i] <= 0.0:
                    continue
                q = np.abs(um * sin_a[i] + vm * cos_a[i])
                idx = np.minimum(n_bins - 1, (q * (n_bins / q_max[i])).astype(np.intp))
                hists[i] += np.bincount(idx, weights=wm, minlength=n_bins)
        out = []
        centers = (np.arange(n_bins, dtype=np.float64) + 0.5) / n_bins
        for i in range(n_ang):
            nz = hists[i] > 0
            out.append((centers[nz] * q_max[i], hists[i, nz] / sw_loc))
        return q_max, out

    def _hwhm_from_proj(qm: float, q_arr: np.ndarray, w_arr: np.ndarray) -> float:
        if qm <= 0.0 or len(q_arr) == 0:
            return float("inf")
        dr = 0.025 / qm
        two_pi = 2.0 * np.pi
        r_cross = None
        for block_start in range(1, 4001, 200):
            r_scan = np.arange(block_start, block_start + 200, dtype=np.float64) * dr
            r_scan = r_scan[r_scan <= np.pi]
            if not len(r_scan):
                break
            vals = np.cos(np.outer(two_pi * r_scan, q_arr)) @ w_arr
            hits = np.flatnonzero(vals <= 0.5)
            if len(hits):
                r_cross = float(r_scan[hits[0]])
                break
        if r_cross is None:
            return float("inf")
        lo = max(0.0, r_cross - dr)
        hi = r_cross
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if float(np.dot(np.cos(two_pi * mid * q_arr), w_arr)) > 0.5:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    angles = np.arange(12, dtype=np.float64) * (np.pi / 12.0)
    q_max12, proj12 = _project_angles(angles)
    rads = np.array(
        [_hwhm_from_proj(float(q_max12[i]), proj12[i][0], proj12[i][1]) for i in range(12)],
        dtype=np.float64,
    )
    inv = np.where(np.isfinite(rads) & (rads > 0), 1.0 / np.square(rads), 0.0)
    a = float(inv.mean())
    b = float(2.0 * np.mean(inv * np.cos(2.0 * angles)))
    c = float(2.0 * np.mean(inv * np.sin(2.0 * angles)))
    amp = float(np.hypot(b, c))
    major_angle = float((np.arctan2(c, b) + np.pi) / 2.0)

    pa_angles = np.array([major_angle, major_angle + np.pi / 2.0], dtype=np.float64)
    q_max_pa, proj_pa = _project_angles(pa_angles)
    if amp >= 0.99 * a or a <= 0.0:
        major_radius = _hwhm_from_proj(float(q_max_pa[0]), proj_pa[0][0], proj_pa[0][1])
        minor_radius = _hwhm_from_proj(float(q_max_pa[1]), proj_pa[1][0], proj_pa[1][1])
        if not np.isfinite(major_radius) or not np.isfinite(minor_radius):
            raise ValueError("Half-power crossing outside the PSF grid")
        maj_rad, min_rad = 2.0 * major_radius, 2.0 * minor_radius
        if maj_rad < min_rad:
            maj_rad, min_rad = min_rad, maj_rad
            major_angle += np.pi / 2.0
            proj_pa = [proj_pa[1], proj_pa[0]]
    else:
        maj_rad, min_rad = (2.0 / np.sqrt(a - amp), 2.0 / np.sqrt(a + amp))

    pa = float(np.rad2deg(major_angle))
    while pa > 90.0:
        pa -= 180.0
    while pa <= -90.0:
        pa += 180.0

    # Build the 512x512 display PSF without aliasing: only widen cell while the minor axis
    # remains Nyquist-sampled and clipped gridding retains at least 95% of visibility weight.
    n = 512
    h = n // 2
    inner = h // 2
    disp_cell = float(cell_init)
    for _ in range(7):
        if 2.5 * maj_rad <= inner * disp_cell:
            break
        if 2.0 * disp_cell > min_rad / 2.2:
            break
        disp_cell *= 2.0
    use_clip = disp_cell > cell_init
    try:
        grid, sw, nt_grid, response = _beam_grid(
            run, weights, n, disp_cell, gridding, exact, clip=use_clip
        )
    except ValueError:
        disp_cell = float(cell_init)
        grid, sw, nt_grid, response = _beam_grid(run, weights, n, disp_cell, gridding, exact)
    else:
        if use_clip:
            kept_mass = float(grid.sum(dtype=np.float64))
            if kept_mass < 0.20 * sw:
                disp_cell = float(cell_init)
                grid, sw, nt_grid, response = _beam_grid(
                    run, weights, n, disp_cell, gridding, exact
                )
    coords = np.arange(-h, h)
    img = np.fft.fftshift(np.fft.fft2(grid).real) / sw / np.outer(response, response)
    peak = float(img[h, h])
    if peak > 0.0 and abs(peak - 1.0) > 1e-6:
        img = img / peak

    r_rad = np.linspace(0.0, min(2.5 * maj_rad, (h - 2) * disp_cell), 61)
    two_pi = 2.0 * np.pi
    major_vals = np.cos(np.outer(two_pi * r_rad, proj_pa[0][0])) @ proj_pa[0][1]
    minor_vals = np.cos(np.outer(two_pi * r_rad, proj_pa[1][0])) @ proj_pa[1][1]
    major_cut = np.column_stack((r_rad * ARCSEC, major_vals))
    minor_cut = np.column_stack((r_rad * ARCSEC, minor_vals))

    maj_px = maj_rad / disp_cell
    outside = (np.hypot(coords[:, None], coords) > 1.5 * maj_px) & (
        np.maximum(np.abs(coords[:, None]), np.abs(coords)) <= int(h * 0.75)
    )
    side = float(img[outside].max()) if outside.any() else None
    return PSFDetail(
        img.astype("f4"),
        disp_cell * ARCSEC,
        maj_rad * ARCSEC,
        min_rad * ARCSEC,
        pa,
        side,
        major_cut,
        minor_cut,
        nt_grid,
        weights.uv_edges,
        weights.natural_weight_histogram,
        weights.weight_histogram,
    )


def _measure_psf(run, weights, cell, gridding, exact, *, allow_wide=False):
    n = 512
    h = n // 2
    inner = h // 2
    rmax = h if allow_wide else inner
    grid, sw, nt, response = _beam_grid(run, weights, n, cell, gridding, exact)
    coords = np.arange(-h, h)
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
