"""Sky-anchored noise and flux-conserving previews in the phase-centre SIN plane."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..provenance import Provenance
from .projection import lm_to_radec, off_deg
from .psf import grid_visibilities, gridding_response
from .smearing import catalogue_flux, model_offsets, primary_beam, spectral_plane
from .uv import ARCSEC

FWHM_TO_SIGMA = 1 / np.sqrt(8 * np.log(2))


def _mix(h):
    h = np.asarray(h, dtype=np.uint32)
    h = (h ^ (h >> 16)) * np.uint32(0x85EBCA6B)
    h = (h ^ (h >> 13)) * np.uint32(0xC2B2AE35)
    return h ^ (h >> 16)


def _hash(level, x, y, seed):
    h = _mix(np.uint32((seed ^ 0x9E3779B9) & 0xFFFFFFFF))
    h = _mix(h ^ np.uint32(level))
    h = _mix(h + x.astype(np.uint32) * np.uint32(0x27D4EB2F))
    h = _mix(h ^ y.astype(np.uint32) * np.uint32(0x165667B1))
    return (h.astype(float) + 0.5) / 2**32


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


def spec_freqs(run, weights, channel=None):
    f = run.channel_frequencies_mhz
    if channel is not None:
        if not 0 <= channel < len(f):
            raise ValueError("Channel outside the observed band")
        return f[channel : channel + 1], np.ones(1)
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
    for i, j, keep, w in _neighbors(x, y, out.shape[1], out.shape[0]):
        np.add.at(out, (j, i), flux[keep] * w)


@lru_cache(maxsize=4)
def _fits_preview_pixels(wcs, n, cs, cl, cm, ra_deg, dec_deg):
    """Reuse the inverse sky projection across channels of a loaded FITS model."""
    offsets = (np.arange(n) - n // 2) * cs
    east, north = cl - offsets, cm - offsets[:, None]
    ra, dec = lm_to_radec(east, north, ra_deg, dec_deg)
    return east, north, *wcs.world_to_pixel_values(ra, dec)


def model_plane(run, models, freqs, shares, n, cs, cl, cm, pb):
    out = np.zeros((n, n))

    def pixel(east, north):
        return n // 2 - (east - cl) / cs, n // 2 - (north - cm) / cs

    for m in models:
        if m.kind == "component_sky_model":
            for s in m.sources:
                east, north = off_deg(s.ra, s.dec, run.center.ra.deg, run.center.dec.deg)
                x, y = pixel(east, north)
                if not np.isfinite(east) or min(x, y) < -30 or max(x, y) > n + 30:
                    continue
                flux = sum(
                    w * catalogue_flux(s, run, east, north, f * 1e6, pb)
                    for f, w in zip(freqs, shares, strict=True)
                )
                major = s.major_axis / (3600 * cs)
                if major < 1.2:
                    _splat(out, x, y, flux)
                    continue
                a, b = major * FWHM_TO_SIGMA, max(0.5, s.minor_axis / (3600 * cs)) * FWHM_TO_SIGMA
                radius = int(np.ceil(4 * a))
                ix, iy = round(x), round(y)
                xs = np.arange(max(0, ix - radius), min(n, ix + radius + 1))
                ys = np.arange(max(0, iy - radius), min(n, iy + radius + 1))
                dx, dy = xs[None, :] - x, ys[:, None] - y
                pa = np.deg2rad(s.pa)
                p = dx * np.sin(pa) + dy * np.cos(pa)
                q = dx * np.cos(pa) - dy * np.sin(pa)
                g = np.exp(-0.5 * ((p / a) ** 2 + (q / b) ** 2))
                norm = (
                    g.sum() if min(ix, iy, n - 1 - ix, n - 1 - iy) >= radius else 2 * np.pi * a * b
                )
                if norm:
                    out[np.ix_(ys, xs)] += flux * g / norm
            continue
        area = abs(np.linalg.det(m.wcs.pixel_scale_matrix))
        width = run.grid.channel_width_mhz * 1e6
        if np.sqrt(area) > 1.5 * cs:
            east, north, x, y = _fits_preview_pixels(
                m.wcs, n, float(cs), float(cl), float(cm), run.center.ra.deg, run.center.dec.deg
            )
            neighbors = list(_neighbors(x, y, *m.spatial_shape[::-1]))
            for f, w in zip(freqs, shares, strict=True):
                plane = spectral_plane(m, f * 1e6, width)
                values = np.zeros_like(out)
                for i, j, keep, coeff in neighbors:
                    values[keep] += plane[j, i] * coeff
                out += (
                    w
                    * values
                    * (cs**2 / area)
                    * (primary_beam(run, east, north, f * 1e6) if pb else 1)
                )
        else:
            k = min(6, max(1, int(np.ceil(1.5 * np.sqrt(area) / cs))))
            y, x = np.indices(m.spatial_shape)
            for f, w in zip(freqs, shares, strict=True):
                plane = spectral_plane(m, f * 1e6, width)
                if not plane.any():
                    continue
                for dy in (np.arange(k) + 0.5) / k - 0.5:
                    for dx in (np.arange(k) + 0.5) / k - 0.5:
                        east, north = model_offsets(m, run, x + dx, y + dy)
                        flux = plane * (primary_beam(run, east, north, f * 1e6) if pb else 1)
                        _splat(out, *pixel(east, north), flux * (w / k**2))
    return out


def _restoring_kernel(n, a, b, pa):
    """Integrate the unit-peak restoring beam over each pixel, in FFT order."""
    radius = min(n // 2 - 1, max(3, int(np.ceil(5.5 * max(a, b))) + 1))
    offsets = np.arange(-radius, radius + 1)
    nodes, weights = np.polynomial.legendre.leggauss(9 if max(a, b) < 0.8 else 5)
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
    kernel[region, region] = patch * (2 * np.pi * a * b / patch.sum())
    return np.fft.ifftshift(kernel)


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
):
    """Render a preview. An optional geometry-scoped cache accepts (sampling_key, build_grid)."""
    if not 2 <= size <= 512 or zoom <= 0 or view not in ("model", "apparent", "restored", "dirty"):
        raise ValueError("Invalid preview size, zoom or view")
    ef = run.geometries[tag].effective_fov_deg
    cs = ef / (size * zoom)
    cl, cm = (np.floor(c / cs + 0.5) * cs for c in (center_l_deg, center_m_deg))
    freqs, shares = spec_freqs(run, weights, channel)
    beam_scale = run.channel_frequencies_mhz.mean() / freqs[0] if channel is not None else 1.0
    observed = view in ("restored", "dirty")
    n = size * 2 if observed else size
    plane = model_plane(
        run, run.models if models is None else models, freqs, shares, n, cs, cl, cm, view != "model"
    )
    if models is None and not run.models and len(run.config.source_flux_jy or ()) == 1:
        # A generated singleton is represented at the resolved phase centre.
        _splat(plane, n // 2 + cl / cs, n // 2 + cm / cs, run.config.source_flux_jy[0])
    sigma = expected_sigma = 0.0
    if observed:
        if noise is None:
            cfg = run.config
            noise = cfg.noise_injection.enabled or cfg.noise_rms_start is not None
        if noise and continuum_rms_jy is None:
            raise ValueError("OSKAR telescope-model noise requires a simulation")
        k = np.fft.fftfreq(n)
        box = np.outer(np.sinc(k), np.sinc(k))
        if view == "dirty" or noise:
            grid_freqs = None
            if channel is not None:
                if (
                    view == "restored"
                    and run.grid.bandwidth_mhz <= 0.05 * run.config.observation.frequency_mhz
                ):
                    grid_freqs = (run.channel_frequencies_mhz.mean(),)
                else:
                    grid_freqs = tuple(freqs)

            def build_grid():
                return grid_visibilities(
                    run,
                    weights,
                    n,
                    cs * 3600 / ARCSEC,
                    gridding,
                    exact,
                    noise=noise,
                    clip=True,
                    imaging=view == "dirty",
                    frequencies_mhz=grid_freqs,
                )[:4]

            if uv_grid_cache is None:
                g, sw, g2, sn = build_grid()
            else:
                g, sw, g2, sn = uv_grid_cache((view, n, cs, noise, grid_freqs), build_grid)
        if view == "dirty":
            transfer = g * (n * n / sw)
            if gridding != "nearest":
                # Deapodize the impulse response before convolution so every source
                # receives the same corrected beam, including off-centre sources.
                response = gridding_response(k, gridding)
                transfer = np.fft.fft2(np.fft.ifft2(transfer).real / np.outer(response, response))
            transfer *= box
        else:
            a, b = (
                np.array([psf.maj_arcsec, psf.min_arcsec])
                * FWHM_TO_SIGMA
                * beam_scale
                / (cs * 3600)
            )
            pa = np.deg2rad(psf.pa_deg)
            transfer = np.fft.fft2(_restoring_kernel(n, a, b, pa)).real
        crop = slice(n // 2 - size // 2, n // 2 - size // 2 + size)
        plane = np.fft.ifft2(np.fft.fft2(plane) * transfer).real[crop, crop]
        if noise:
            rms = continuum_rms_jy * (np.sqrt(run.grid.n_channels) if channel is not None else 1)
            if channel is not None and channel_rms_jy is not None:
                rms = channel_rms_jy
            white = white_noise(
                size, cs, ef, cl, cm, seed + (1000 + channel if channel is not None else 0)
            )
            tn = np.sqrt(g2) * box * n / (cs / (ef / 256))
            residual = np.fft.ifft2(np.fft.fft2(white) * tn).real[crop, crop] * (rms / np.sqrt(sn))
            expected_sigma = rms * np.sqrt(np.sum(g2 * box**2) / sn)
            sigma = float(residual.std())
            plane = plane + residual
    return SkyPreview(
        plane.astype("f4"),
        sigma,
        expected_sigma,
        observed and psf.min_arcsec * beam_scale < 2 * cs * 3600,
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
    )
