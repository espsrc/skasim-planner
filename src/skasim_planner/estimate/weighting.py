"""Briggs visibility density, Gaussian uv taper, and projected baseline statistics."""

from dataclasses import dataclass

import numpy as np

from ..flags import extra_from_import, parse_extra
from ..registry import C_M_S
from .uv import ARCSEC, dump_count, uv_chunks, uv_subband_freqs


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

    total_inside_weight: float = 0.0

    def cells(self, u, v):
        n = len(self.grid)
        x = (u / self.du + (n // 2 + 0.5)).astype(np.intp)
        y = (v / self.du + (n // 2 + 0.5)).astype(np.intp)
        inside = (x > 0) & (x < n) & (y > 0) & (y < n)
        keep = inside
        if self.minuv or self.maxuv:
            r2 = u * u + v * v
            keep = inside & (r2 >= self.minuv**2)
            if self.maxuv:
                keep &= r2 <= self.maxuv**2
        return y * n + x, keep, inside


def _weighting_flags(run, block):
    imported = extra_from_import(block).extra
    return parse_extra(f"{imported} {run.extra_flags.get(block.tag, '')}")


def compute_density_grid(run, uv, tag, *, exact=False):
    geo = run.geometries[tag]
    block = next(b for b in run.config.imaging if b.tag == tag)
    flags = _weighting_flags(run, block)
    nt = dump_count(run, exact, 16_000_000)
    lim = ARCSEC / (2 * geo.effective_cell_size_arcsec)
    step = uv.umax * (run.hour_angle_end_rad - run.hour_angle_start_rad) / nt
    n = min(geo.effective_pixels, 2048)
    if nt < run.n_timesteps:
        n = min(n, max(128, int(3 * lim / max(step, 1e-9))))
    n = max(2, n - n % 2)
    grid = np.zeros((n, n))
    natural = visibility_natural_weights(
        run.array, run.sefd, "inject" if run.config.noise_injection.enabled else "none"
    )
    d = DensityGrid(
        grid, 2 * lim / n, natural, flags.minuv, flags.maxuv, nt, 0, geo.effective_pixels / n, []
    )
    drop = 0.0
    fr = uv_subband_freqs(run)
    # Stream Earth-rotation baseline projection once across all sub-bands simultaneously.
    if len(fr) == 1:
        for _, u, v in uv_chunks(run, nt, fr):
            idx, keep, inside = d.cells(u, v)
            w = np.broadcast_to(natural, u.shape)
            if keep.all():
                np.add.at(grid.ravel(), idx.ravel(), w.ravel())
            else:
                drop += w[~inside].sum()
                np.add.at(grid.ravel(), idx[keep], w[keep])
    else:
        bands = np.zeros((len(fr), n, n), dtype=np.float64)
        for k, u, v in uv_chunks(run, nt, fr):
            idx, keep, inside = d.cells(u, v)
            w = np.broadcast_to(natural, u.shape)
            target = bands[k].ravel()
            if keep.all():
                np.add.at(target, idx.ravel(), w.ravel())
            else:
                drop += w[~inside].sum()
                np.add.at(target, idx[keep], w[keep])
        for k in range(len(fr)):
            band_flat = bands[k].ravel()
            occupied = np.flatnonzero(band_flat)
            d.subband_cells.append((occupied, band_flat[occupied]))
            grid += bands[k]
    grid[1:, 1:] += grid[:0:-1, :0:-1].copy()
    total_weight = natural.sum() * nt * len(fr)
    d.dropped_fraction = drop / total_weight
    d.total_inside_weight = 2 * (total_weight - drop)  # Include Hermitian conjugates.
    return d


@dataclass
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

    def sample_gain(self, u, v):
        idx, keep, _ = self.density.cells(u, v)
        if keep.all():
            return self.gain.ravel()[idx]
        out = np.zeros(u.shape)
        out[keep] = self.gain.ravel()[idx[keep]]
        return out


def compute_weights(run, uv, tag, *, exact=False):
    d = compute_density_grid(run, uv, tag, exact=exact)
    block = next(b for b in run.config.imaging if b.tag == tag)
    flags = _weighting_flags(run, block)
    y, x = np.nonzero(d.grid)
    w = d.grid[y, x]
    if not len(w):
        raise ValueError(f"No visibilities inside the image uv limits for {tag!r}")
    f2 = (
        (5 * 10 ** (-block.robust)) ** 2 * w.sum() / np.sum(w * w)
        if block.imager == "wsclean" and block.robust < 5
        else 0
    )
    g = 1 / (1 + w * f2)
    if block.imager == "wsclean" and flags.taper:
        half = len(d.grid) // 2
        g *= np.exp(
            -((np.pi * flags.taper * d.du / ARCSEC) ** 2)
            * ((x - half) ** 2 + (y - half) ** 2)
            / (4 * np.log(2))
        )
    gain = np.zeros(d.grid.shape, dtype=np.float32)
    gain[y, x] = g
    sg = np.sum(w * g)
    if sg <= 0:
        raise ValueError("The taper removed all visibility weight")
    pen = np.sqrt(max(w.sum(), d.total_inside_weight) * np.sum(w * g * g)) / sg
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
    shadow = (
        np.sum(
            natural
            * (q < (run.array.dish_diameter_m * 1e6 / C_M_S * uv.frequencies_mhz[None, :, None]))
        )
        / natural.sum()
    )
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
    )
    wt = natural * result.sample_gain(uv.u, uv.v)
    result.weight_histogram = np.bincount(bins[valid], wt[valid], minlength=200)
    result.frequencies_mhz = uv_subband_freqs(run)
    shares = np.array([np.sum(mass * gain.ravel()[cells]) for cells, mass in d.subband_cells])
    result.subband_shares = shares / shares.sum() if shares.size else np.ones(1)
    return result
