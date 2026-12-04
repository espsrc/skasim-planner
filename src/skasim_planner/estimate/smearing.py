"""Off-axis attenuation, apparent model spectra and image detectability."""

from dataclasses import dataclass
from functools import lru_cache
from math import erf

import numpy as np

from ..flags import pass_imaging_flags
from ..provenance import DiagnosticCheck
from ..registry import C_M_S
from ..skasim_adapter import DUMP_TIME_S
from .projection import off_deg, wcs_pixel_to_icrs_deg


def smearing(radius_arcsec, beam_arcsec, channel_width_mhz, freq_mhz, dump_s=DUMP_TIME_S):
    ratio = np.asarray(radius_arcsec) / beam_arcsec
    beta = ratio * channel_width_mhz / freq_mhz
    bw = np.divide(
        1.0645 * np.vectorize(erf, otypes=[float])(0.8326 * beta),
        beta,
        out=np.ones_like(beta),
        where=beta > 1e-6,
    )
    return np.minimum(bw, 1), np.maximum(0, 1 - 1.22e-9 * ratio**2 * dump_s**2)


def ms_size_bytes(n_baselines, n_timesteps, n_channels, has_image_models=False):
    return n_baselines * n_timesteps * (120 + n_channels * (48 + 32 * has_image_models))


def fidelity_checks(run, tag):
    a = run.array
    f = run.config.observation.frequency_mhz
    checks = []

    def warn(code, message):
        checks.append(
            DiagnosticCheck(code=code, severity="warning", source="Planner", message=message)
        )

    if a.instrument == "LOW" and f < 200 and a.bmax_m > 10_000:
        strong = "severely " if f < 100 or a.bmax_m > 20_000 else ""
        warn(
            "low_ionosphere",
            f"Ionospheric phase calibration can {strong}limit image fidelity "
            f"at {f:g} MHz on {a.bmax_m / 1000:.1f} km baselines.",
        )
    if run.spectral_modes[tag] == "continuum" and run.grid.bandwidth_mhz / f > 0.25:
        spectral = any(
            m.kind == "continuum_i_alpha"
            or (m.kind == "casa_taylor_terms" and m.alpha is not None)
            or (
                m.source_columns.has_spectral_index
                if getattr(m, "source_columns", None) is not None
                else any(s.spec_index for s in m.sources)
            )
            for m in run.models
        ) or any(
            m.type == "continuum_i_alpha"
            or (m.type == "casa_taylor_terms" and getattr(m, "tt1", None) is not None)
            for m in run.config.models
        )
        warn(
            "wideband_mfs",
            "Wide-band MFS can produce spectral PSF and Taylor-term artefacts."
            + (" The model contains spectral-index structure." if spectral else ""),
        )
    return checks


def spectral_plane(model, f_hz, width_hz):
    if model.kind == "spectral_cube":
        edges = model.frequency_edges_hz
        lo, hi = np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])
        overlap = np.maximum(
            0, np.minimum(hi, f_hz + width_hz / 2) - np.maximum(lo, f_hz - width_hz / 2)
        )
        plane = np.zeros(model.spatial_shape)
        for k in np.flatnonzero(overlap):
            plane += model.data[k] * (overlap[k] / width_hz)
        return plane
    if model.kind == "casa_taylor_terms" and getattr(model, "tt1_data", None) is not None:
        f0 = model.reference_frequency_hz
        return model.data + model.tt1_data * ((f_hz - f0) / f0)
    if model.kind == "continuum_i_alpha" or (
        model.kind == "casa_taylor_terms" and model.alpha is not None
    ):
        with np.errstate(over="ignore", invalid="ignore"):
            base = model.data
            alpha = np.where(base != 0, model.alpha.data, 0.0)
            out = base * (f_hz / model.reference_frequency_hz) ** alpha
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if model.kind in ("static_stokes_maps", "casa_taylor_terms"):
        return model.data
    raise ValueError(f"No preview for model kind {model.kind!r}")


def primary_beam(run, east, north, f_hz):
    # SIN offsets are direction cosines expressed in degrees.
    radius2 = np.deg2rad(east) ** 2 + np.deg2rad(north) ** 2
    return np.exp(-np.where(np.isfinite(radius2), radius2, np.inf) / run.beam.sigma_rad(f_hz) ** 2)


def _stokes_flux_scalar(source, f_hz: float, stokes: str = "I") -> float:
    if stokes == "I":
        return float(source.I)
    if stokes == "V":
        return float(source.V)
    q0, u0 = float(source.Q), float(source.U)
    if source.rot_meas and f_hz > 0:
        lam2 = (C_M_S / f_hz) ** 2
        ang = 2.0 * float(source.rot_meas) * lam2
        c, s = float(np.cos(ang)), float(np.sin(ang))
        return q0 * c - u0 * s if stokes == "Q" else q0 * s + u0 * c
    return q0 if stokes == "Q" else u0


def stokes_flux_columns(cols, keep, f_hz: np.ndarray, stokes: str = "I") -> np.ndarray:
    """Return `(n_freq, n_src)` unscaled Stokes flux matrix for `cols[keep]`."""
    if stokes == "I":
        return cols.flux_i[keep][None, :]
    if stokes == "V":
        return cols.flux_v[keep][None, :]
    q0 = cols.flux_q[keep][None, :]
    u0 = cols.flux_u[keep][None, :]
    rm = cols.rot_meas[keep]
    if np.any(rm != 0):
        lam2 = (C_M_S / np.maximum(f_hz, 1.0)) ** 2
        ang = 2.0 * lam2[:, None] * rm[None, :]
        c, s = np.cos(ang), np.sin(ang)
        return q0 * c - u0 * s if stokes == "Q" else q0 * s + u0 * c
    return q0 if stokes == "Q" else u0


def catalogue_flux(source, run, east, north, f_hz, pb=True, stokes: str = "I"):
    ref = source.ref_freq or f_hz
    return (
        _stokes_flux_scalar(source, f_hz, stokes)
        * (f_hz / ref) ** source.spec_index
        * (primary_beam(run, east, north, f_hz) if pb else 1)
    )


def model_offsets(model, run, x, y):
    ra, dec = wcs_pixel_to_icrs_deg(model.wcs, x, y)
    return off_deg(ra, dec, run.center.ra.deg, run.center.dec.deg)


@lru_cache(maxsize=16)
def _cached_strided_offsets(wcs, shape, stride, ra_deg, dec_deg):
    ny, nx = shape
    rows = (
        np.arange(ny, dtype=np.float64)
        if stride == 1
        else np.minimum(ny - 1.0, np.arange(0, ny, stride, dtype=np.float64) + (stride - 1) / 2.0)
    )
    cols = (
        np.arange(nx, dtype=np.float64)
        if stride == 1
        else np.minimum(nx - 1.0, np.arange(0, nx, stride, dtype=np.float64) + (stride - 1) / 2.0)
    )
    if len(rows) > 65 and len(cols) > 65:
        gx = np.linspace(cols[0], cols[-1], 65)
        gy = np.linspace(rows[0], rows[-1], 65)
        ra_g, dec_g = wcs_pixel_to_icrs_deg(wcs, gx[None, :], gy[:, None])
        eg, ng = off_deg(ra_g, dec_g, ra_deg, dec_deg)
        if np.all(np.isfinite(eg)) and np.all(np.isfinite(ng)):
            ux = (cols - cols[0]) * (64.0 / max(cols[-1] - cols[0], 1e-12))
            uy = (rows - rows[0]) * (64.0 / max(rows[-1] - rows[0], 1e-12))
            ix = np.clip(ux.astype(int), 0, 63)
            iy = np.clip(uy.astype(int), 0, 63)
            fx = (ux - ix).astype(np.float32)[None, :]
            fy = (uy - iy).astype(np.float32)[:, None]

            def _bilerp(g):
                g32 = g.astype(np.float32)
                r0 = g32[:, ix] * (1.0 - fx) + g32[:, ix + 1] * fx
                return r0[iy, :] * (1.0 - fy) + r0[iy + 1, :] * fy

            return _bilerp(eg), _bilerp(ng)
    ra, dec = wcs_pixel_to_icrs_deg(wcs, cols[None, :], rows[:, None])
    return off_deg(ra, dec, ra_deg, dec_deg)


def _block_reduce(arr, stride, ufunc):
    if stride <= 1:
        return arr
    is_sum = ufunc is np.add
    *lead, ny, nx = arr.shape
    ny0 = (ny // stride) * stride
    nx0 = (nx // stride) * stride
    nb_y = (ny + stride - 1) // stride
    nb_x = (nx + stride - 1) // stride
    if ny0 == ny and nx0 == nx:
        reshaped = arr.reshape(*lead, nb_y, stride, nb_x, stride)
        return reshaped.sum(axis=(-3, -1)) if is_sum else reshaped.max(axis=(-3, -1))
    fill = 0.0 if is_sum else -np.inf
    out = np.full((*lead, nb_y, nb_x), fill, dtype=np.float64 if is_sum else arr.dtype)
    if ny0 and nx0:
        core = arr[..., :ny0, :nx0].reshape(*lead, ny0 // stride, stride, nx0 // stride, stride)
        out[..., : ny0 // stride, : nx0 // stride] = (
            core.sum(axis=(-3, -1)) if is_sum else core.max(axis=(-3, -1))
        )
    if ny > ny0 and nx0:
        bot = arr[..., ny0:, :nx0].reshape(*lead, ny - ny0, nx0 // stride, stride)
        out[..., -1, : nx0 // stride] = bot.sum(axis=(-3, -1)) if is_sum else bot.max(axis=(-3, -1))
    if nx > nx0 and ny0:
        right = arr[..., :ny0, nx0:].reshape(*lead, ny0 // stride, stride, nx - nx0)
        out[..., : ny0 // stride, -1] = (
            right.sum(axis=(-2, -1)) if is_sum else right.max(axis=(-2, -1))
        )
    if ny > ny0 and nx > nx0:
        corner = arr[..., ny0:, nx0:]
        out[..., -1, -1] = corner.sum(axis=(-2, -1)) if is_sum else corner.max(axis=(-2, -1))
    return out


def _apparent_cube_batches(model, run, frequencies, east, north, *, data=None):
    """Average overlapping native planes, then apply the beam at each output frequency."""
    cube_data = model.data if data is None else data
    edges = model.frequency_edges_hz
    lo, hi = np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])
    width = run.grid.channel_width_mhz * 1e6
    radius2 = np.deg2rad(east) ** 2 + np.deg2rad(north) ** 2
    radius2 = np.where(np.isfinite(radius2), radius2, np.inf)
    batch_size = max(1, min(64, 1_000_000 // east.size))
    for start in range(0, len(frequencies), batch_size):
        f = frequencies[start : start + batch_size]
        overlap = (
            np.maximum(
                0, np.minimum(hi, f[:, None] + width / 2) - np.maximum(lo, f[:, None] - width / 2)
            )
            / width
        )
        planes = np.zeros((len(f), *east.shape))
        # Group by overlap ordinal so aligned channels use a single gather.
        rows, native = np.nonzero(overlap)
        counts = np.bincount(rows, minlength=len(f))
        offsets = np.cumsum(counts) - counts
        for k in range(counts.max(initial=0)):
            out = np.flatnonzero(counts > k)
            idx = native[offsets[out] + k]
            planes[out] += cube_data[idx] * overlap[out, idx, None, None]
        sigma2 = np.array([run.beam.sigma_rad(freq) ** 2 for freq in f])
        planes *= np.exp(-radius2 / sigma2[:, None, None])
        yield planes


def apparent_spectrum(model, run, frequencies_mhz):
    freqs = np.atleast_1d(frequencies_mhz) * 1e6
    if model.kind == "component_sky_model":
        cols = getattr(model, "source_columns", None)
        if cols is None:
            if not model.sources:
                return np.zeros(len(freqs))
            total = np.zeros(len(freqs))
            for source in model.sources:
                east, north = off_deg(source.ra, source.dec, run.center.ra.deg, run.center.dec.deg)
                total += [catalogue_flux(source, run, east, north, f) for f in freqs]
            return total
        east, north = off_deg(cols.ra, cols.dec, run.center.ra.deg, run.center.dec.deg)
        radius2 = np.deg2rad(east) ** 2 + np.deg2rad(north) ** 2
        valid = np.isfinite(radius2)
        if not valid.any():
            return np.zeros(len(freqs))
        r2 = radius2[valid]
        flux_i = cols.flux_i[valid]
        ref = cols.ref_freq[valid]
        alpha = cols.spec_index[valid]
        sigma2 = np.array([run.beam.sigma_rad(f) ** 2 for f in freqs], dtype=np.float64)
        total = np.zeros(len(freqs), dtype=np.float64)
        step = 8192
        for s0 in range(0, len(r2), step):
            sl = slice(s0, s0 + step)
            ref_b = ref[sl]
            safe_ref = np.where(ref_b > 0, ref_b, 1.0)
            ratio = np.where(ref_b > 0, freqs[:, None] / safe_ref, 1.0)
            spec = flux_i[sl] * (ratio ** alpha[sl])
            pb = np.exp(-r2[sl][None, :] / sigma2[:, None])
            total += np.sum(spec * pb, axis=1)
        return total

    shape = model.spatial_shape
    stride = max(1, (max(shape) + 511) // 512)
    east, north = _cached_strided_offsets(
        model.wcs, shape, stride, float(run.center.ra.deg), float(run.center.dec.deg)
    )
    if model.kind == "spectral_cube":
        reduced = _block_reduce(model.data, stride, np.add)
        return np.fromiter(
            (
                value
                for batch in _apparent_cube_batches(model, run, freqs, east, north, data=reduced)
                for value in batch.sum(axis=(1, 2))
            ),
            dtype=float,
            count=len(freqs),
        )
    radius2 = np.deg2rad(east) ** 2 + np.deg2rad(north) ** 2
    radius2 = np.where(np.isfinite(radius2), radius2, np.inf)
    if stride == 1:
        width_hz = run.grid.channel_width_mhz * 1e6
        return np.array(
            [
                np.sum(
                    spectral_plane(model, f, width_hz)
                    * np.exp(-radius2 / run.beam.sigma_rad(f) ** 2)
                )
                for f in freqs
            ]
        )
    i_sum = _block_reduce(model.data, stride, np.add)
    if model.kind == "casa_taylor_terms" and getattr(model, "tt1_data", None) is not None:
        tt1_sum = _block_reduce(model.tt1_data, stride, np.add)
        f0 = model.reference_frequency_hz
        return np.array(
            [
                float(
                    np.sum(
                        (i_sum + tt1_sum * ((f - f0) / f0))
                        * np.exp(-radius2 / run.beam.sigma_rad(f) ** 2)
                    )
                )
                for f in freqs
            ]
        )
    if model.kind == "static_stokes_maps" or (
        model.kind == "casa_taylor_terms" and model.alpha is None
    ):
        return np.array(
            [float(np.sum(i_sum * np.exp(-radius2 / run.beam.sigma_rad(f) ** 2))) for f in freqs]
        )
    alpha_eff = np.divide(
        _block_reduce(model.data * model.alpha.data, stride, np.add),
        i_sum,
        out=np.zeros_like(i_sum, dtype=np.float64),
        where=i_sum != 0,
    )
    f0 = model.reference_frequency_hz
    with np.errstate(over="ignore", invalid="ignore"):
        return np.array(
            [
                float(
                    np.sum(
                        np.nan_to_num(
                            i_sum * ((f / f0) ** alpha_eff),
                            copy=False,
                            nan=0.0,
                            posinf=0.0,
                            neginf=0.0,
                        )
                        * np.exp(-radius2 / run.beam.sigma_rad(f) ** 2)
                    )
                )
                for f in freqs
            ]
        )


def _next_smooth_even(n: int) -> int:
    m = max(2, n + (n % 2))
    while True:
        x = m
        for p in (2, 3, 5):
            while x % p == 0:
                x //= p
        if x == 1:
            return m
        m += 2


def _sky_jacobian_arcsec(wcs, shape, stride: int, ra0: float, dec0: float):
    cy, cx = (shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0
    step = 0.5 * stride
    px = np.array([cx + step, cx - step, cx, cx], dtype=np.float64)
    py = np.array([cy, cy, cy + step, cy - step], dtype=np.float64)
    ra, dec = wcs_pixel_to_icrs_deg(wcs, px, py)
    e, n = off_deg(ra, dec, ra0, dec0)
    if np.all(np.isfinite(e)) and np.all(np.isfinite(n)):
        return (
            float((e[0] - e[1]) * 3600.0),
            float((e[2] - e[3]) * 3600.0),
            float((n[0] - n[1]) * 3600.0),
            float((n[2] - n[3]) * 3600.0),
        )
    psm = wcs.pixel_scale_matrix * (3600.0 * stride)
    return float(psm[0, 0]), float(psm[0, 1]), float(psm[1, 0]), float(psm[1, 1])


@lru_cache(maxsize=8)
def _beam_kernel_rfft(
    py: int,
    px: int,
    rad: int,
    j_ex: float,
    j_ey: float,
    j_nx: float,
    j_ny: float,
    beam_maj_arcsec: float,
    beam_min_arcsec: float,
    beam_pa_deg: float,
) -> np.ndarray:
    fwhm_to_sigma = 1.0 / np.sqrt(8.0 * np.log(2.0))
    a_arc = max(beam_maj_arcsec * fwhm_to_sigma, 1e-9)
    b_arc = max(beam_min_arcsec * fwhm_to_sigma, 1e-9)
    pix_step = max(np.hypot(j_ex, j_nx), np.hypot(j_ey, j_ny), 1e-9)
    min_sig_px = min(a_arc, b_arc) / pix_step
    n_quad = (
        25 if min_sig_px < 0.25 else (13 if min_sig_px < 0.8 else (5 if min_sig_px < 2.5 else 1))
    )
    ry = min(rad, (py - 1) // 2)
    rx = min(rad, (px - 1) // 2)
    oy = np.arange(-ry, ry + 1, dtype=np.float64)
    ox = np.arange(-rx, rx + 1, dtype=np.float64)
    pa = np.deg2rad(beam_pa_deg)
    sin_pa, cos_pa = np.sin(pa), np.cos(pa)
    if n_quad == 1:
        de = j_ex * ox[None, :] + j_ey * oy[:, None]
        dn = j_nx * ox[None, :] + j_ny * oy[:, None]
        major = (de * sin_pa + dn * cos_pa) / a_arc
        minor = (de * cos_pa - dn * sin_pa) / b_arc
        patch = np.exp(-0.5 * (major**2 + minor**2))
    else:
        nodes, weights = np.polynomial.legendre.leggauss(n_quad)
        half_nodes = 0.5 * nodes
        half_weights = 0.5 * weights
        patch = np.zeros((len(oy), len(ox)), dtype=np.float64)
        for dy, wy in zip(half_nodes, half_weights, strict=True):
            ky = oy[:, None] + dy
            for dx, wx in zip(half_nodes, half_weights, strict=True):
                kx = ox[None, :] + dx
                de = j_ex * kx + j_ey * ky
                dn = j_nx * kx + j_ny * ky
                major = (de * sin_pa + dn * cos_pa) / a_arc
                minor = (de * cos_pa - dn * sin_pa) / b_arc
                patch += (wx * wy) * np.exp(-0.5 * (major**2 + minor**2))
    kern = np.zeros((py, px), dtype=np.float32)
    kern[np.ix_((oy.astype(np.intp)) % py, (ox.astype(np.intp)) % px)] = patch.astype(np.float32)
    return np.fft.rfft2(kern)


def _convolved_map_and_peak(
    planes: np.ndarray,
    jac_arcsec: tuple[float, float, float, float],
    cell_area_arcsec2: float,
    beam_maj_arcsec: float,
    beam_min_arcsec: float,
    beam_pa_deg: float,
    *,
    return_envelope: bool = False,
) -> tuple[float, np.ndarray | None]:
    """Return `(peak_jy_per_beam, conv_envelope)` for `(ny, nx)` or `(k, ny, nx)` planes."""
    arr = planes[None, :, :] if planes.ndim == 2 else planes
    if arr.size == 0:
        return 0.0, None
    max_raw = float(np.max(arr))
    if max_raw <= 0.0:
        return max(0.0, max_raw), None
    beam_solid_px = (
        np.pi
        * beam_maj_arcsec
        * beam_min_arcsec
        / (4.0 * np.log(2.0) * max(cell_area_arcsec2, 1e-30))
    )
    if beam_solid_px <= 1.0:
        env = np.max(arr, axis=0) if return_envelope else None
        return max_raw, env
    j_ex, j_ey, j_nx, j_ny = jac_arcsec
    step_min = max(min(np.hypot(j_ex, j_nx), np.hypot(j_ey, j_ny)), 1e-9)
    fwhm_to_sigma = 1.0 / np.sqrt(8.0 * np.log(2.0))
    max_sigma_px = (beam_maj_arcsec * fwhm_to_sigma) / step_min
    ny, nx = arr.shape[-2], arr.shape[-1]
    rad = min(max(ny, nx), max(3, int(np.ceil(4.5 * max_sigma_px)) + 1))
    py = _next_smooth_even(ny + 2 * rad)
    px = _next_smooth_even(nx + 2 * rad)
    kern_rfft = _beam_kernel_rfft(
        py,
        px,
        rad,
        round(j_ex, 7),
        round(j_ey, 7),
        round(j_nx, 7),
        round(j_ny, 7),
        round(beam_maj_arcsec, 6),
        round(beam_min_arcsec, 6),
        round(beam_pa_deg, 5),
    )
    peak_val = 0.0
    conv_env = np.zeros((ny, nx), dtype=np.float32) if return_envelope else None
    chunk_k = max(1, min(arr.shape[0], 4_000_000 // max(py * px, 1)))
    for k0 in range(0, arr.shape[0], chunk_k):
        f32 = np.asarray(arr[k0 : k0 + chunk_k], dtype=np.float32)
        conv = np.fft.irfft2(
            np.fft.rfft2(f32, s=(py, px), axes=(-2, -1)) * kern_rfft,
            s=(py, px),
            axes=(-2, -1),
        )[:, :ny, :nx]
        peak_val = max(peak_val, float(np.max(conv)))
        if conv_env is not None:
            np.maximum(conv_env, np.max(conv, axis=0), out=conv_env)
    return peak_val, conv_env


def _convolved_peak_jy_per_beam(
    planes: np.ndarray,
    jac_arcsec: tuple[float, float, float, float],
    cell_area_arcsec2: float,
    beam_maj_arcsec: float,
    beam_min_arcsec: float,
    beam_pa_deg: float,
) -> float:
    """Return peak Jy/beam for `(ny, nx)` or `(k, ny, nx)` apparent Jy/super-pixel plane(s)."""
    peak_val, _ = _convolved_map_and_peak(
        planes,
        jac_arcsec,
        cell_area_arcsec2,
        beam_maj_arcsec,
        beam_min_arcsec,
        beam_pa_deg,
    )
    return peak_val


def _emission_extent_arcsec(
    em_plane: np.ndarray, east: np.ndarray, north: np.ndarray, inside_fov: np.ndarray
) -> float:
    mag = np.abs(em_plane) * inside_fov
    peak_mag = float(np.max(mag)) if mag.size else 0.0
    if peak_mag <= 0.0:
        return 0.0
    active = inside_fov & (mag > 1e-4 * peak_mag)
    if int(np.count_nonzero(active)) <= 1:
        return 0.0
    return float(max(np.ptp(east[active]), np.ptp(north[active])) * 3600.0)


@dataclass
class Detectability:
    name: str
    apparent_flux_jy: float
    peak_jy_per_beam: float
    peak_snr: float | None
    above_5sigma: int | None
    larger_than_las: bool


def model_detectability(model, run, tag, psf, las_arcsec, continuum_rms, channel_rms):
    f = run.channel_frequencies_mhz.mean() * 1e6
    pflags = pass_imaging_flags(run, tag)
    stokes = pflags.pol
    beam_maj = pflags.beam_size if pflags.beam_size > 0 else psf.maj_arcsec
    beam_min = pflags.beam_size if pflags.beam_size > 0 else psf.min_arcsec
    beam_pa = 0.0 if pflags.beam_size > 0 else float(getattr(psf, "pa_deg", 0.0))
    area = beam_maj * beam_min
    peak = extent = 0.0
    count = None
    apparent_flux_override: float | None = None
    rms = channel_rms if run.spectral_modes[tag] == "cube" else continuum_rms
    if model.kind == "component_sky_model":
        count = 0
        cols = getattr(model, "source_columns", None)
        if cols is not None:
            east, north = off_deg(cols.ra, cols.dec, run.center.ra.deg, run.center.dec.deg)
            half_fov = run.geometries[tag].effective_fov_deg / 2
            keep = (
                np.isfinite(east)
                & np.isfinite(north)
                & (np.maximum(np.abs(east), np.abs(north)) <= half_fov)
            )
            if keep.any():
                ek, nk = east[keep], north[keep]
                maj = cols.major_axis[keep]
                mn = cols.minor_axis[keep]
                angle = np.deg2rad(cols.pa[keep] - beam_pa)
                major2, minor2 = maj**2, mn**2
                c2, s2 = np.cos(angle) ** 2, np.sin(angle) ** 2
                det = (
                    area**2
                    + major2 * minor2
                    + beam_maj**2 * (major2 * s2 + minor2 * c2)
                    + beam_min**2 * (major2 * c2 + minor2 * s2)
                )
                ref = cols.ref_freq[keep]
                safe_ref = np.where(ref > 0, ref, f)
                r2 = np.deg2rad(ek) ** 2 + np.deg2rad(nk) ** 2
                pb = np.exp(-r2 / run.beam.sigma_rad(f) ** 2)
                base_flux = stokes_flux_columns(cols, keep, np.array([f]), stokes)[0]
                values = (
                    base_flux
                    * ((f / safe_ref) ** cols.spec_index[keep])
                    * pb
                    * (area / np.sqrt(det))
                )
                if stokes == "I":
                    peak = float(np.max(values))
                    if rms:
                        count = int(np.count_nonzero(values >= 5 * rms))
                else:
                    abs_v = np.abs(values)
                    peak = float(abs_v.max())
                    if rms:
                        count = int(np.count_nonzero(abs_v >= 5 * rms))
                extent = float(np.max(maj))
        else:
            for s in model.sources:
                east, north = off_deg(s.ra, s.dec, run.center.ra.deg, run.center.dec.deg)
                if (
                    not np.isfinite(east)
                    or max(abs(east), abs(north)) > run.geometries[tag].effective_fov_deg / 2
                ):
                    continue
                angle = np.deg2rad(s.pa - beam_pa)
                major2, minor2 = s.major_axis**2, s.minor_axis**2
                c2, s2 = np.cos(angle) ** 2, np.sin(angle) ** 2
                det = (
                    area**2
                    + major2 * minor2
                    + beam_maj**2 * (major2 * s2 + minor2 * c2)
                    + beam_min**2 * (major2 * c2 + minor2 * s2)
                )
                value = catalogue_flux(s, run, east, north, f, stokes=stokes) * area / np.sqrt(det)
                mag = value if stokes == "I" else abs(value)
                peak = max(peak, mag)
                if rms:
                    count += int(mag >= 5 * rms)
                extent = max(extent, s.major_axis)
    elif stokes != "I":
        # Image/cube models currently carry Stokes I only.
        peak = 0.0
    else:
        shape = model.spatial_shape
        ny_full, nx_full = shape
        psm = model.wcs.pixel_scale_matrix
        pixel_area = abs(np.linalg.det(psm)) * 3600**2
        cell_min = float(np.min(np.hypot(psm[:, 0], psm[:, 1])) * 3600.0)
        max_safe_stride = max(1, int(np.floor(beam_min / max(2.5 * cell_min, 1e-12))))
        coarse_stride = max(1, (max(shape) + 1023) // 1024)
        stride = min(coarse_stride, max_safe_stride) if max(shape) <= 1024 else coarse_stride
        ra0 = float(run.center.ra.deg)
        dec0 = float(run.center.dec.deg)
        east, north = _cached_strided_offsets(model.wcs, shape, stride, ra0, dec0)
        cell_area_eff = float(pixel_area * (stride**2))
        jac = _sky_jacobian_arcsec(model.wcs, shape, stride, ra0, dec0)
        half_fov = run.geometries[tag].effective_fov_deg / 2
        inside_fov = (
            np.isfinite(east)
            & np.isfinite(north)
            & (np.maximum(np.abs(east), np.abs(north)) <= half_fov)
        )

        def _top_superpixels(
            raw_map: np.ndarray, conv_map: np.ndarray | None
        ) -> list[tuple[int, int]]:
            cands: list[tuple[int, int]] = []
            seen: set[tuple[int, int]] = set()
            for arr_m in (raw_map, conv_map):
                if arr_m is None or arr_m.size == 0:
                    continue
                flat = arr_m.ravel()
                k = min(4, len(flat))
                top_idx = np.argpartition(flat, -k)[-k:]
                top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
                for idx_f in top_idx:
                    if flat[idx_f] <= 0:
                        continue
                    pt = (int(idx_f // arr_m.shape[1]), int(idx_f % arr_m.shape[1]))
                    if pt not in seen:
                        seen.add(pt)
                        cands.append(pt)
            return cands[:6]

        def _eval_2d_slice(ys: slice, xs: slice, s_step: int, pb_patch: np.ndarray) -> np.ndarray:
            if model.kind == "casa_taylor_terms" and getattr(model, "tt1_data", None) is not None:
                f0 = model.reference_frequency_hz
                raw_p = model.data[ys, xs] + model.tt1_data[ys, xs] * ((f - f0) / f0)
            elif model.kind == "static_stokes_maps" or (
                model.kind == "casa_taylor_terms" and model.alpha is None
            ):
                raw_p = model.data[ys, xs]
            else:
                ratio = f / model.reference_frequency_hz
                with np.errstate(over="ignore", invalid="ignore"):
                    base = model.data[ys, xs]
                    alp = np.where(base != 0, model.alpha.data[ys, xs], 0.0)
                    raw_p = np.nan_to_num(
                        base * (ratio**alp), copy=False, nan=0.0, posinf=0.0, neginf=0.0
                    )
            reduced_p = (
                _block_reduce(raw_p, s_step, np.add)
                if s_step > 1
                else np.asarray(raw_p, dtype=np.float64)
            )
            return reduced_p * pb_patch

        if inside_fov.any():
            if model.kind == "spectral_cube":
                rms = channel_rms
                lo, hi = model.frequency_range_hz
                width = run.grid.channel_width_mhz * 1e6
                channels = run.channel_frequencies_mhz * 1e6
                freqs = channels[(channels + width / 2 > lo) & (channels - width / 2 < hi)]
                if len(freqs):
                    nb_y = (ny_full + stride - 1) // stride
                    nb_x = (nx_full + stride - 1) // stride
                    if stride == 1:
                        reduced_sum = model.data
                    else:
                        n_mchan = model.data.shape[0]
                        reduced_sum = np.empty((n_mchan, nb_y, nb_x), dtype=np.float32)
                        step_rows = max(stride, (512 // stride) * stride)
                        for y0 in range(0, ny_full, step_rows):
                            y1 = min(ny_full, y0 + step_rows)
                            by0 = y0 // stride
                            blk = _block_reduce(model.data[:, y0:y1, :], stride, np.add)
                            reduced_sum[:, by0 : by0 + blk.shape[1], :] = blk
                    env = np.zeros_like(east, dtype=np.float64)
                    conv_env_all = (
                        np.zeros_like(east, dtype=np.float32) if stride > max_safe_stride else None
                    )
                    best_freq_hz = float(freqs[0])
                    best_batch_peak = -1.0
                    chan_sums: list[float] = []
                    f_offset = 0
                    for batch in _apparent_cube_batches(
                        model, run, freqs, east, north, data=reduced_sum
                    ):
                        batch_fov = batch * inside_fov
                        chan_sums.extend(float(v) for v in batch.sum(axis=(1, 2)))
                        env = np.maximum(env, np.max(batch_fov, axis=0))
                        b_peak, b_conv = _convolved_map_and_peak(
                            batch_fov,
                            jac,
                            cell_area_eff,
                            beam_maj,
                            beam_min,
                            beam_pa,
                            return_envelope=conv_env_all is not None,
                        )
                        if b_peak > best_batch_peak:
                            best_batch_peak = b_peak
                            ch_peaks = batch_fov.reshape(batch_fov.shape[0], -1).max(axis=1)
                            best_freq_hz = float(freqs[f_offset + int(np.argmax(ch_peaks))])
                        peak = max(peak, b_peak)
                        if conv_env_all is not None and b_conv is not None:
                            np.maximum(conv_env_all, b_conv, out=conv_env_all)
                        f_offset += batch.shape[0]
                    extent = _emission_extent_arcsec(env, east, north, inside_fov)
                    if stride > max_safe_stride and peak > 0:
                        fine_s = max_safe_stride
                        fine_jac = _sky_jacobian_arcsec(model.wcs, shape, fine_s, ra0, dec0)
                        fine_area = float(pixel_area * (fine_s**2))
                        win_rad = min(
                            256 * fine_s,
                            max(
                                2 * stride,
                                int(np.ceil(4.5 * beam_maj / max(cell_min, 1e-9))) + stride,
                            ),
                        )
                        fine_peak = 0.0
                        for by, bx in _top_superpixels(env, conv_env_all):
                            cy = by * stride + stride // 2
                            cx = bx * stride + stride // 2
                            y0 = max(0, ((cy - win_rad) // fine_s) * fine_s)
                            y1 = min(ny_full, ((cy + win_rad + fine_s) // fine_s) * fine_s)
                            x0 = max(0, ((cx - win_rad) // fine_s) * fine_s)
                            x1 = min(nx_full, ((cx + win_rad + fine_s) // fine_s) * fine_s)
                            if y1 <= y0 or x1 <= x0:
                                continue
                            cols_f = np.minimum(
                                x1 - 1.0,
                                np.arange(x0, x1, fine_s, dtype=np.float64) + (fine_s - 1) / 2.0,
                            )
                            rows_f = np.minimum(
                                y1 - 1.0,
                                np.arange(y0, y1, fine_s, dtype=np.float64) + (fine_s - 1) / 2.0,
                            )
                            ra_p, dec_p = wcs_pixel_to_icrs_deg(
                                model.wcs, cols_f[None, :], rows_f[:, None]
                            )
                            ep, np_ = off_deg(ra_p, dec_p, ra0, dec0)
                            in_p = (
                                np.isfinite(ep)
                                & np.isfinite(np_)
                                & (np.maximum(np.abs(ep), np.abs(np_)) <= half_fov)
                            )
                            if not in_p.any():
                                continue
                            sub_cube = model.data[:, y0:y1, x0:x1]
                            if fine_s > 1:
                                sub_cube = _block_reduce(sub_cube, fine_s, np.add)
                            for b_sub in _apparent_cube_batches(
                                model, run, np.array([best_freq_hz]), ep, np_, data=sub_cube
                            ):
                                fine_peak = max(
                                    fine_peak,
                                    _convolved_peak_jy_per_beam(
                                        b_sub * in_p,
                                        fine_jac,
                                        fine_area,
                                        beam_maj,
                                        beam_min,
                                        beam_pa,
                                    ),
                                )
                        if fine_peak > 0:
                            peak = fine_peak
                    if run.spectral_modes[tag] == "cube":
                        apparent_flux_override = max(chan_sums, default=0.0)
                    else:
                        apparent_flux_override = float(np.sum(chan_sums) / run.grid.n_channels)
                else:
                    apparent_flux_override = 0.0
            else:
                pb = primary_beam(run, east, north, f)
                if stride == 1 and max(shape) <= 1024:
                    plane = spectral_plane(model, f, run.grid.channel_width_mhz * 1e6) * pb
                else:
                    nb_y = (ny_full + stride - 1) // stride
                    nb_x = (nx_full + stride - 1) // stride
                    plane = np.zeros((nb_y, nb_x), dtype=np.float64)
                    step_rows = max(stride, min(512, max(64, 2048 // stride)) * stride)
                    for y0 in range(0, ny_full, step_rows):
                        y1 = min(ny_full, y0 + step_rows)
                        by0 = y0 // stride
                        by1 = (y1 + stride - 1) // stride
                        plane[by0:by1] = _eval_2d_slice(
                            slice(y0, y1), slice(0, nx_full), stride, pb[by0:by1]
                        )
                extent = _emission_extent_arcsec(plane, east, north, inside_fov)
                plane_fov = plane * inside_fov
                peak, conv_coarse = _convolved_map_and_peak(
                    plane_fov,
                    jac,
                    cell_area_eff,
                    beam_maj,
                    beam_min,
                    beam_pa,
                    return_envelope=stride > max_safe_stride,
                )
                if stride > max_safe_stride and peak > 0:
                    fine_s = max_safe_stride
                    fine_jac = _sky_jacobian_arcsec(model.wcs, shape, fine_s, ra0, dec0)
                    fine_area = float(pixel_area * (fine_s**2))
                    win_rad = min(
                        256 * fine_s,
                        max(
                            2 * stride,
                            int(np.ceil(4.5 * beam_maj / max(cell_min, 1e-9))) + stride,
                        ),
                    )
                    fine_peak = 0.0
                    for by, bx in _top_superpixels(plane_fov, conv_coarse):
                        cy = by * stride + stride // 2
                        cx = bx * stride + stride // 2
                        y0 = max(0, ((cy - win_rad) // fine_s) * fine_s)
                        y1 = min(ny_full, ((cy + win_rad + fine_s) // fine_s) * fine_s)
                        x0 = max(0, ((cx - win_rad) // fine_s) * fine_s)
                        x1 = min(nx_full, ((cx + win_rad + fine_s) // fine_s) * fine_s)
                        if y1 <= y0 or x1 <= x0:
                            continue
                        cols_f = np.minimum(
                            x1 - 1.0,
                            np.arange(x0, x1, fine_s, dtype=np.float64) + (fine_s - 1) / 2.0,
                        )
                        rows_f = np.minimum(
                            y1 - 1.0,
                            np.arange(y0, y1, fine_s, dtype=np.float64) + (fine_s - 1) / 2.0,
                        )
                        ra_p, dec_p = wcs_pixel_to_icrs_deg(
                            model.wcs, cols_f[None, :], rows_f[:, None]
                        )
                        ep, np_ = off_deg(ra_p, dec_p, ra0, dec0)
                        in_p = (
                            np.isfinite(ep)
                            & np.isfinite(np_)
                            & (np.maximum(np.abs(ep), np.abs(np_)) <= half_fov)
                        )
                        if not in_p.any():
                            continue
                        pb_p = primary_beam(run, ep, np_, f)
                        patch_fov = (
                            _eval_2d_slice(slice(y0, y1), slice(x0, x1), fine_s, pb_p) * in_p
                        )
                        fine_peak = max(
                            fine_peak,
                            _convolved_peak_jy_per_beam(
                                patch_fov, fine_jac, fine_area, beam_maj, beam_min, beam_pa
                            ),
                        )
                    if fine_peak > 0:
                        peak = fine_peak
        elif model.kind == "spectral_cube":
            apparent_flux_override = 0.0
    has_noise = (
        run.config.noise_injection.enabled
        or run.config.rms
        or run.config.noise_rms_start is not None
    )
    if not has_noise or rms is None:
        rms, count = 0, None
    app_flux = (
        apparent_flux_override
        if apparent_flux_override is not None
        else float(apparent_spectrum(model, run, [f / 1e6])[0])
    )
    return Detectability(
        model.name,
        app_flux,
        peak,
        peak / rms if rms else None,
        count,
        extent > las_arcsec,
    )
