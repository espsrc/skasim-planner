"""Off-axis attenuation, apparent model spectra and image detectability."""

import math
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from math import erf

import numpy as np

from ..cancel import check_cancelled
from ..flags import pass_imaging_flags
from ..projection import off_deg, wcs_pixel_to_icrs_deg
from ..provenance import DiagnosticCheck
from ..registry import C_M_S
from ..skasim_adapter import DUMP_TIME_S, SIDEREAL_DAY_S
from .fft import irfft2, rfft2
from .primary_beam import resolve_primary_beam
from .sensitivity import output_channel_frequencies_mhz
from .uv import baseline_vectors


def smearing(radius_arcsec, beam_arcsec, channel_width_mhz, freq_mhz, dump_s=DUMP_TIME_S):
    """Closed-form Bridle & Schwab (1999) bandwidth and circumpolar time smearing rule of thumb.

    The time term is now only the closed-form rule of thumb used for the far-sidelobe blur
    (:func:`residuals._smearing_sigma_arcsec`). Headline time smearing in
    :func:`estimate_observation` uses :func:`headline_time_smearing` (the azimuthal mean of
    :class:`SmearingModel`'s time-only peak retention); headline bandwidth smearing keeps the
    erf term from this function.
    """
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


def primary_beam(run, east, north, f_hz, *, effective_beam=None):
    beam = effective_beam or resolve_primary_beam(run)
    return beam.power_2d(east, north, f_hz)


def _stokes_flux_scalar(source, f_hz: float, stokes: str = "I") -> float:
    if stokes == "I":
        return float(source.I)
    if stokes == "V":
        return float(source.V)
    q0, u0 = float(source.Q), float(source.U)
    ref = float(source.ref_freq)
    if source.rot_meas and f_hz > 0 and ref > 0:
        lam2 = (C_M_S / f_hz) ** 2
        lam_ref2 = (C_M_S / ref) ** 2
        ang = 2.0 * float(source.rot_meas) * (lam2 - lam_ref2)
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
    ref = cols.ref_freq[keep]
    active = (rm != 0) & (ref > 0)
    if np.any(active):
        lam2 = (C_M_S / np.maximum(f_hz, 1.0)) ** 2
        safe_ref = np.where(ref > 0, ref, 1.0)
        d_lam2 = np.where(active[None, :], lam2[:, None] - (C_M_S / safe_ref)[None, :] ** 2, 0.0)
        ang = 2.0 * d_lam2 * rm[None, :]
        c, s = np.cos(ang), np.sin(ang)
        return q0 * c - u0 * s if stokes == "Q" else q0 * s + u0 * c
    return q0 if stokes == "Q" else u0


def catalogue_flux(
    source, run, east, north, f_hz, pb=True, stokes: str = "I", *, effective_beam=None
):
    ref = source.ref_freq or f_hz
    return (
        _stokes_flux_scalar(source, f_hz, stokes)
        * (f_hz / ref) ** source.spec_index
        * (primary_beam(run, east, north, f_hz, effective_beam=effective_beam) if pb else 1)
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


def _apparent_cube_batches(
    model, run, frequencies, east, north, *, data=None, effective_beam=None, width_hz=None
):
    """Average overlapping native planes, then apply the beam at each output frequency."""
    cube_data = model.data if data is None else data
    edges = model.frequency_edges_hz
    lo, hi = np.minimum(edges[:-1], edges[1:]), np.maximum(edges[:-1], edges[1:])
    width = run.grid.channel_width_mhz * 1e6 if width_hz is None else float(width_hz)
    beam = effective_beam or resolve_primary_beam(run)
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
        planes *= beam.power_2d(east, north, f[:, None, None])
        yield planes


def apparent_spectrum(model, run, frequencies_mhz, *, stokes: str = "I", effective_beam=None):
    beam = effective_beam or resolve_primary_beam(run)
    freqs = np.atleast_1d(frequencies_mhz) * 1e6
    if model.kind == "component_sky_model":
        cols = getattr(model, "source_columns", None)
        if cols is None:
            if not model.sources:
                return np.zeros(len(freqs))
            total = np.zeros(len(freqs))
            for source in model.sources:
                east, north = off_deg(source.ra, source.dec, run.center.ra.deg, run.center.dec.deg)
                total += [
                    catalogue_flux(source, run, east, north, f, stokes=stokes, effective_beam=beam)
                    for f in freqs
                ]
            return total
        east, north = off_deg(cols.ra, cols.dec, run.center.ra.deg, run.center.dec.deg)
        radius2 = np.deg2rad(east) ** 2 + np.deg2rad(north) ** 2
        valid = np.isfinite(radius2)
        if not valid.any():
            return np.zeros(len(freqs))
        valid_idx = np.flatnonzero(valid)
        east, north = east[valid_idx], north[valid_idx]
        ref = cols.ref_freq[valid_idx]
        alpha = cols.spec_index[valid_idx]
        total = np.zeros(len(freqs), dtype=np.float64)
        step = 8192
        for s0 in range(0, len(east), step):
            sl = slice(s0, s0 + step)
            ref_b = ref[sl]
            safe_ref = np.where(ref_b > 0, ref_b, 1.0)
            ratio = np.where(ref_b > 0, freqs[:, None] / safe_ref, 1.0)
            base_stokes = stokes_flux_columns(cols, valid_idx[sl], freqs, stokes)
            spec = base_stokes * (ratio ** alpha[sl])
            pb = beam.power_2d(east[sl], north[sl], freqs[:, None])
            total += np.sum(spec * pb, axis=1)
        return total
    if stokes != "I":
        return np.zeros(len(freqs), dtype=np.float64)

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
                for batch in _apparent_cube_batches(
                    model, run, freqs, east, north, data=reduced, effective_beam=beam
                )
                for value in batch.sum(axis=(1, 2))
            ),
            dtype=float,
            count=len(freqs),
        )
    if stride == 1:
        width_hz = run.grid.channel_width_mhz * 1e6
        return np.array(
            [
                np.sum(spectral_plane(model, f, width_hz) * beam.power_2d(east, north, f))
                for f in freqs
            ]
        )
    i_sum = _block_reduce(model.data, stride, np.add)
    if model.kind == "casa_taylor_terms" and getattr(model, "tt1_data", None) is not None:
        tt1_sum = _block_reduce(model.tt1_data, stride, np.add)
        f0 = model.reference_frequency_hz
        return np.array(
            [
                float(np.sum((i_sum + tt1_sum * ((f - f0) / f0)) * beam.power_2d(east, north, f)))
                for f in freqs
            ]
        )
    if model.kind == "static_stokes_maps" or (
        model.kind == "casa_taylor_terms" and model.alpha is None
    ):
        if beam.beam_model == "physical":
            # Avoid evaluating every station pattern across blank sky at every frequency.
            active = i_sum != 0
            if np.count_nonzero(active) < i_sum.size // 4:
                i_sum, east, north = i_sum[active], east[active], north[active]
        return np.array([float(np.sum(i_sum * beam.power_2d(east, north, f))) for f in freqs])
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
                        * beam.power_2d(east, north, f)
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
    return rfft2(kern)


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
    max_abs = float(np.max(np.abs(arr)))
    if max_abs <= 0.0:
        return 0.0, None
    beam_solid_px = (
        np.pi
        * beam_maj_arcsec
        * beam_min_arcsec
        / (4.0 * np.log(2.0) * max(cell_area_arcsec2, 1e-30))
    )
    if beam_solid_px <= 1.0:
        # Surface-brightness conversion I_nu * Omega_beam (continuous across beam_solid_px = 1).
        env = (np.max(np.abs(arr), axis=0) * beam_solid_px) if return_envelope else None
        return max_abs * beam_solid_px, env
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
        conv = irfft2(rfft2(f32, s=(py, px)) * kern_rfft, s=(py, px))[:, :ny, :nx]
        abs_conv = np.abs(conv)
        peak_val = max(peak_val, float(np.max(abs_conv)))
        if conv_env is not None:
            np.maximum(conv_env, np.max(abs_conv, axis=0), out=conv_env)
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


def model_detectability(
    model, run, tag, psf, las_arcsec, continuum_rms, channel_rms, *, effective_beam=None
):
    beam = effective_beam or resolve_primary_beam(run)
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
                pb = beam.power_2d(ek, nk, f)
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
                value = (
                    catalogue_flux(s, run, east, north, f, stokes=stokes, effective_beam=beam)
                    * area
                    / np.sqrt(det)
                )
                mag = value if stokes == "I" else abs(value)
                peak = max(peak, mag)
                if rms:
                    count += int(mag >= 5 * rms)
                extent = max(extent, s.major_axis)
    elif stokes != "I":
        # Image/cube models currently carry Stokes I only.
        peak = 0.0
        apparent_flux_override = 0.0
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
                flat = np.abs(arr_m).ravel()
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
                is_cube_pass = run.spectral_modes[tag] == "cube"
                if is_cube_pass:
                    rms = channel_rms
                    slab_freqs_mhz, slab_width_mhz = output_channel_frequencies_mhz(run, tag)
                    width = slab_width_mhz * 1e6
                    channels = slab_freqs_mhz * 1e6
                else:
                    width = run.grid.channel_width_mhz * 1e6
                    channels = run.channel_frequencies_mhz * 1e6
                lo, hi = model.frequency_range_hz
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
                    if is_cube_pass:
                        for batch in _apparent_cube_batches(
                            model,
                            run,
                            freqs,
                            east,
                            north,
                            data=reduced_sum,
                            effective_beam=beam,
                            width_hz=width,
                        ):
                            batch_fov = batch * inside_fov
                            chan_sums.extend(float(v) for v in batch.sum(axis=(1, 2)))
                            env = np.maximum(env, np.max(np.abs(batch_fov), axis=0))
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
                                ch_peaks = (
                                    np.abs(batch_fov).reshape(batch_fov.shape[0], -1).max(axis=1)
                                )
                                best_freq_hz = float(freqs[f_offset + int(np.argmax(ch_peaks))])
                            peak = max(peak, b_peak)
                            if conv_env_all is not None and b_conv is not None:
                                np.maximum(conv_env_all, b_conv, out=conv_env_all)
                            f_offset += batch.shape[0]
                        extent = _emission_extent_arcsec(env, east, north, inside_fov)
                    else:
                        # Continuum MFS pass: band-average all in-band cube channels before
                        # measuring the beam-convolved peak against continuum_rms.
                        mfs_plane = np.zeros_like(east, dtype=np.float64)
                        for batch in _apparent_cube_batches(
                            model, run, freqs, east, north, data=reduced_sum, effective_beam=beam
                        ):
                            chan_sums.extend(float(v) for v in batch.sum(axis=(1, 2)))
                            mfs_plane += batch.sum(axis=0)
                        mfs_plane /= float(run.grid.n_channels)
                        mfs_fov = mfs_plane * inside_fov
                        env = np.abs(mfs_fov)
                        extent = _emission_extent_arcsec(mfs_plane, east, north, inside_fov)
                        peak, conv_env_all = _convolved_map_and_peak(
                            mfs_fov,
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
                            if is_cube_pass:
                                for b_sub in _apparent_cube_batches(
                                    model,
                                    run,
                                    np.array([best_freq_hz]),
                                    ep,
                                    np_,
                                    data=sub_cube,
                                    effective_beam=beam,
                                    width_hz=width,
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
                            else:
                                fine_mfs = np.zeros_like(ep, dtype=np.float64)
                                for b_sub in _apparent_cube_batches(
                                    model,
                                    run,
                                    freqs,
                                    ep,
                                    np_,
                                    data=sub_cube,
                                    effective_beam=beam,
                                ):
                                    fine_mfs += b_sub.sum(axis=0)
                                fine_mfs /= float(run.grid.n_channels)
                                fine_peak = max(
                                    fine_peak,
                                    _convolved_peak_jy_per_beam(
                                        fine_mfs * in_p,
                                        fine_jac,
                                        fine_area,
                                        beam_maj,
                                        beam_min,
                                        beam_pa,
                                    ),
                                )
                        if fine_peak > 0:
                            peak = fine_peak
                    if is_cube_pass:
                        apparent_flux_override = max(chan_sums, key=abs, default=0.0)
                    else:
                        apparent_flux_override = float(np.sum(chan_sums) / run.grid.n_channels)
                else:
                    apparent_flux_override = 0.0
            else:
                pb = beam.power_2d(east, north, f)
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
                        pb_p = beam.power_2d(ep, np_, f)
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
        else float(apparent_spectrum(model, run, [f / 1e6], stokes=stokes, effective_beam=beam)[0])
    )
    return Detectability(
        model.name,
        app_flux,
        peak,
        peak / rms if rms else None,
        count,
        extent > las_arcsec,
    )


# --------------------------------------------------------------------------------------------
# Anisotropic Fourier smearing kernel (shared by plain sky preview and CLEAN residuals)
# --------------------------------------------------------------------------------------------

OMEGA_E = math.tau / SIDEREAL_DAY_S
_FWHM_TO_SIGMA = 1.0 / math.sqrt(8.0 * math.log(2.0))
_SMEAR_MODEL_LOCK = threading.Lock()
_SMEAR_MODEL_CACHE: OrderedDict[tuple, tuple[weakref.ref[object], "SmearingModel"]] = OrderedDict()


_VEC_ERF = np.vectorize(erf, otypes=[float])
_GL16_X, _GL16_W = np.polynomial.legendre.leggauss(16)
_GL16_U = 0.5 * (_GL16_X + 1.0)  # [0, 1]
_GL16_WU = _GL16_W  # integrates f(u) on [0, 1] with factor 2 for [-s_max, s_max]


def exact_boxcar_retention(beta):
    """Exact peak retention of a circular Gaussian (FWHM theta) convolved with L = beta * theta."""
    b = np.asarray(beta, dtype=np.float64)
    c_erf = math.sqrt(math.log(2.0))
    c_pre = 0.5 * math.sqrt(math.pi / math.log(2.0))
    out = np.divide(c_pre * _VEC_ERF(c_erf * b), b, out=np.ones_like(b), where=b > 1e-7)
    return np.minimum(out, 1.0)


def exact_2d_boxcar_retention(u1x, u1y, u2x, u2y):
    """Exact 2-D peak retention of a unit-covariance Gaussian convolved with boxcars `u1`, `u2`.

    `u1 = (u1x, u1y)` and `u2 = (u2x, u2y)` are the streak vectors in beam-whitened sigma units
    (`||u|| = sqrt(8 ln 2) * beta`). Integrates the inner 1-D Gaussian analytically via `erf` and
    the outer boxcar with 16-point Gauss-Legendre quadrature (exact to `< 1e-6` for all angles
    between `u1` and `u2`, reducing identically to `R_box(beta1) * R_box(beta2)` when orthogonal).
    """
    u1x, u1y, u2x, u2y = np.broadcast_arrays(
        np.asarray(u1x, dtype=np.float64),
        np.asarray(u1y, dtype=np.float64),
        np.asarray(u2x, dtype=np.float64),
        np.asarray(u2y, dtype=np.float64),
    )
    a1 = u1x * u1x + u1y * u1y
    a2 = u2x * u2x + u2y * u2y
    swap = a2 > a1
    a_hi = np.where(swap, a2, a1)
    a_lo = np.where(swap, a1, a2)
    b = u1x * u2x + u1y * u2y
    out = np.ones_like(a_hi, dtype=np.float64)
    nz = a_hi > 1e-14
    if not np.any(nz):
        return out
    ah = a_hi[nz]
    al = a_lo[nz]
    bv = b[nz]
    perp2 = np.maximum(0.0, al - (bv * bv) / ah)
    s2_max = np.where(perp2 > 256.0, np.minimum(0.5, 8.0 / np.sqrt(np.maximum(perp2, 1.0))), 0.5)
    s2 = s2_max[:, None] * _GL16_U[None, :]
    w2 = s2_max[:, None] * _GL16_WU[None, :]
    rt = np.sqrt(0.5 * ah)[:, None]
    ba = (bv / ah)[:, None]
    pref = np.sqrt(math.pi / (2.0 * ah))
    inner = _VEC_ERF(rt * (0.5 + ba * s2)) + _VEC_ERF(rt * (0.5 - ba * s2))
    out[nz] = pref * np.sum(w2 * np.exp(-0.5 * perp2[:, None] * (s2 * s2)) * inner, axis=1)
    return np.minimum(out, 1.0)


def _sinc32(x: np.ndarray) -> np.ndarray:
    """Pure float32 normalized sinc(x) = sin(pi x) / (pi x) without float64 promotion."""
    ax = np.abs(x)
    px = (np.float32(math.pi) * x).astype(np.float32, copy=False)
    safe = np.where(ax > np.float32(1e-3), px, np.float32(1.0))
    return np.where(
        ax > np.float32(1e-3),
        np.sin(safe) / safe,
        np.float32(1.0) - px * px * np.float32(1.0 / 6.0),
    )


@lru_cache(maxsize=256)
def _gl_unit_box(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes & weights on `[-0.5, +0.5]` (`float32`)."""
    if q <= 1:
        return np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32)
    nodes, weights = np.polynomial.legendre.leggauss(q)
    return (0.5 * nodes).astype(np.float32), (0.5 * weights).astype(np.float32)


def _splat_axis_count(length):
    """Sub-sample count along one smearing axis (uses GL for `0.05 < l <= 2 px`)."""
    arr = np.asarray(length, dtype=np.float64)
    m = np.where(
        arr <= 0.05,
        1,
        np.maximum(2, np.ceil(np.minimum(arr, 1e7) / 0.4).astype(np.int64)),
    )
    return int(m) if np.ndim(length) == 0 else m


def _cap_splat_pair(m1, m2, max_nodes: int = 65536):
    """Cap the product `m1 * m2 <= max_nodes` proportionally rather than each axis independently."""
    is_scalar = np.ndim(m1) == 0 and np.ndim(m2) == 0
    a = np.asarray(m1, dtype=np.int64).copy()
    b = np.asarray(m2, dtype=np.int64).copy()
    prod = a * b
    over = prod > max_nodes
    if np.any(over):
        sc = np.sqrt(max_nodes / np.maximum(prod, 1))
        a_le_b = a <= b
        a_min_floor = np.where(a >= 2, 2, 1)
        b_min_floor = np.where(b >= 2, 2, 1)
        a_scaled = np.minimum(a, np.maximum(a_min_floor, np.floor(a * sc).astype(np.int64)))
        b_scaled = np.minimum(b, np.maximum(b_min_floor, np.floor(b * sc).astype(np.int64)))
        new_a = np.where(a_le_b, a_scaled, np.minimum(a, np.maximum(1, max_nodes // b_scaled)))
        new_b = np.where(a_le_b, np.minimum(b, np.maximum(1, max_nodes // a_scaled)), b_scaled)
        a = np.where(over, new_a, a)
        b = np.where(over, new_b, b)
    if is_scalar:
        return int(a), int(b)
    return a, b


def _splat_box_rule(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Positive quadrature rule on `[-0.5, +0.5]`: GL for `2 <= m <= 5`, midpoint for `m > 5`."""
    if m <= 1:
        return np.zeros(1, dtype=np.float64), np.ones(1, dtype=np.float64)
    if m <= 5:
        nodes, weights = _gl_unit_box(m)
        return nodes.astype(np.float64), weights.astype(np.float64)
    return (
        (np.arange(m, dtype=np.float64) + 0.5) / m - 0.5,
        np.full(m, 1.0 / m, dtype=np.float64),
    )


@lru_cache(maxsize=64)
def _gh_std_normal(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes & weights for standard normal `z ~ N(0, 1)` (`float32`)."""
    if q <= 1:
        return np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32)
    t, v = np.polynomial.hermite.hermgauss(q)
    return (math.sqrt(2.0) * t).astype(np.float32), (v / math.sqrt(math.pi)).astype(np.float32)


_NUFFT_W = 6
_NUFFT_BETA = 11.4
_NUFFT_SCALE = 2048


@lru_cache(maxsize=1)
def _nufft_kb_table() -> np.ndarray:
    fracs = (np.arange(_NUFFT_SCALE, dtype=np.float64) + 0.5) / _NUFFT_SCALE
    offs = np.arange(_NUFFT_W, dtype=np.float64) - (_NUFFT_W // 2 - 1)
    u = (offs[None, :] - fracs[:, None]) / (_NUFFT_W / 2.0)
    return np.where(
        np.abs(u) <= 1.0,
        np.i0(_NUFFT_BETA * np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0))),
        0.0,
    ).astype(np.float32)


@lru_cache(maxsize=16)
def _nufft_deapod(n: int) -> tuple[int, np.ndarray, np.ndarray]:
    m = _next_smooth_even((3 * n + 1) // 2)
    ratio = m / float(n)

    def _kb_hat(freqs_m: np.ndarray) -> np.ndarray:
        z2 = _NUFFT_BETA**2 - (math.pi * _NUFFT_W * freqs_m) ** 2
        z = np.sqrt(np.abs(z2))
        sinh_over_z = np.where(
            z > 1e-6,
            np.sinh(z) / np.where(z > 1e-6, z, 1.0),
            1.0 + z * z / 6.0,
        )
        return (_NUFFT_W * np.where(z2 >= 0.0, sinh_over_z, np.sinc(z / math.pi))).astype(
            np.float32
        )

    dy_hat = _kb_hat(np.fft.fftfreq(n) / ratio)
    dx_hat = _kb_hat(np.fft.rfftfreq(n) / ratio)
    return m, dy_hat, dx_hat


@lru_cache(maxsize=16)
def _gauss_nodes(span: float) -> int:
    """Chebyshev nodes that interpolate ``exp(-c s)`` in ``s`` over ``span`` px² to 1e-4.

    ``c = 2 pi² |k|²`` is at most ``pi²`` on the grid (``|k|² <= 0.5`` cycles²/px²).
    """
    decay = np.exp(-np.linspace(0, math.pi**2, 40)[:, None] * np.linspace(0, span, 101)[None, :])
    for m in range(1, 33):
        at, weights = _gauss_interpolation(np.linspace(0, span, 101), 0.0, span, m)
        nodes = np.exp(-np.linspace(0, math.pi**2, 40)[:, None] * at[None, :])
        if np.max(np.abs(nodes @ weights - decay)) < 1e-4:
            return m
    raise AssertionError("the span of the compact sources is limited to a few px²")


def _gauss_interpolation(s: np.ndarray, lo: float, hi: float, m: int):
    """``m`` Chebyshev nodes on ``[lo, hi]`` and the Lagrange weights ``(m, len(s))`` of ``s``."""
    at = lo + (hi - lo) * (0.5 - 0.5 * np.cos(math.pi * (np.arange(m) + 0.5) / m))
    if m == 1:
        return at, np.ones((1, len(s)))
    diff = s[None, :] - at[:, None]
    weights = np.array(
        [
            np.prod(np.delete(diff, j, 0) / np.delete(at[j] - at, j)[:, None], axis=0)
            for j in range(m)
        ]
    )
    return at, weights


def _gaussian_nufft_rfft(n: int, x, y, w, sigma) -> np.ndarray:
    """Spectrum of points blurred with circular Gaussians of different ``sigma`` (px).

    The blur is a factor ``exp(-2 pi² sigma² |k|²)``, smooth in ``sigma²``, so a few transforms
    at fixed widths give all of them. Points of the same width need a single one.
    """
    s = np.asarray(sigma, dtype=np.float64) ** 2
    lo, hi = float(s.min()), float(s.max())
    m = _gauss_nodes(float(np.ceil((hi - lo) * 50) / 50)) if hi - lo > 1e-6 else 1
    at, weights = _gauss_interpolation(s, lo, max(hi, lo + 1e-12), m)
    ky2 = (np.fft.fftfreq(n) ** 2).astype(np.float32)[:, None]
    kx2 = (np.fft.rfftfreq(n) ** 2).astype(np.float32)[:, None]
    out = np.zeros((n, n // 2 + 1), dtype=np.complex64)
    for node, weight in zip(at, weights, strict=True):
        check_cancelled()
        spec = _nufft1_2d_rfft(n, x, y, (w * weight).astype(np.float32))
        c = np.float32(2.0 * math.pi**2 * node)
        spec *= np.exp(-c * ky2)
        spec *= np.exp(-c * kx2).T
        out += spec
    return out


def _nufft1_2d_rfft(n: int, xp: np.ndarray, yp: np.ndarray, wp: np.ndarray) -> np.ndarray:
    """1.5x oversampled 6-tap Kaiser-Bessel Type-1 real NUFFT (`~2e-4` rel L2 error)."""
    m, dy_hat, dx_hat = _nufft_deapod(n)
    tbl = _nufft_kb_table()
    ratio = np.float32(m / float(n))
    grid = np.zeros(m * m, dtype=np.float32)
    d_offs = np.arange(_NUFFT_W, dtype=np.int32) - (_NUFFT_W // 2 - 1)

    for s0 in range(0, len(wp), 65536):
        sl = slice(s0, s0 + 65536)
        xm = (xp[sl] * ratio) % m
        ym = (yp[sl] * ratio) % m
        ix0 = np.floor(xm).astype(np.int32)
        iy0 = np.floor(ym).astype(np.int32)
        fx = np.minimum(((xm - ix0) * _NUFFT_SCALE).astype(np.int32), _NUFFT_SCALE - 1)
        fy = np.minimum(((ym - iy0) * _NUFFT_SCALE).astype(np.int32), _NUFFT_SCALE - 1)
        kx_w = tbl[fx]
        ky_w = tbl[fy] * wp[sl, None]
        ry = ((iy0[:, None] + d_offs[None, :]) % m) * m
        rx = (ix0[:, None] + d_offs[None, :]) % m
        np.add.at(
            grid,
            (ry[:, :, None] + rx[:, None, :]).ravel(),
            (ky_w[:, :, None] * kx_w[:, None, :]).ravel(),
        )

    spec_m = rfft2(grid.reshape(m, m))
    h = n // 2
    out = np.empty((n, h + 1), dtype=np.complex64)
    out[:h, :] = spec_m[:h, : h + 1]
    out[h:, :] = spec_m[m - (n - h) :, : h + 1]
    out /= dy_hat[:, None] * dx_hat[None, :]
    return out


@dataclass(frozen=True)
class SmearingMeta:
    min_retention: float
    bw_min_retention: float
    time_min_retention: float
    channel_width_mhz: float
    dump_time_s: float
    max_smear_arcsec: float


@dataclass(frozen=True)
class SmearingModel:
    """Anisotropic radial bandwidth and multi-segment UV-track time-average smearing model."""

    frac_bw: float
    d_ha_rad: float
    sin_dec: float
    a_uu: float
    a_uv: float
    channel_width_mhz: float
    eff_freq_mhz: float
    dump_time_s: float
    segments: tuple[tuple[float, float, float], ...] = ()  # (weight_share, a_uu_k, a_uv_k)
    # Trace-normalized UV covariance (suu + svv = 1) and residual du/dH variance (S1 2-branch split)
    suu: float = 0.0
    suv: float = 0.0
    svv: float = 0.0
    res2: float = 0.0

    @property
    def active_segments(self) -> tuple[tuple[float, float, float], ...]:
        return self.segments if self.segments else ((1.0, self.a_uu, self.a_uv),)

    def vectors_rad(self, l_rad, m_rad):
        dl_bw = self.frac_bw * l_rad
        dm_bw = self.frac_bw * m_rad
        dl_t = self.d_ha_rad * (self.a_uu * l_rad + self.sin_dec * m_rad)
        dm_t = self.d_ha_rad * (self.a_uv * l_rad)
        return (dl_bw, dm_bw), (dl_t, dm_t)

    def time_segments_rad(self, l_rad, m_rad):
        if self.res2 > 0.0:
            du0 = self.a_uu * l_rad + self.sin_dec * m_rad
            dv0 = self.a_uv * l_rad
            px = self.svv * dv0 + self.suv * du0
            py = -(self.suv * dv0 + self.suu * du0)
            small = (px * px + py * py) < 1e-30
            if np.ndim(small) == 0:
                if small:
                    px, py = 1.0, 0.0
            else:
                px = np.where(small, 1.0, px)
                py = np.where(small, 0.0, py)
            q_norm = px * px * self.suu + 2.0 * px * py * self.suv + py * py * self.svv
            sc = np.sqrt((l_rad * l_rad * self.res2) / np.maximum(q_norm, 1e-30))
            dl0 = self.d_ha_rad * du0
            dm0 = self.d_ha_rad * dv0
            cdl = self.d_ha_rad * px * sc
            cdm = self.d_ha_rad * py * sc
            return [(0.5, dl0 + cdl, dm0 + cdm), (0.5, dl0 - cdl, dm0 - cdm)]
        return [
            (
                w_k,
                self.d_ha_rad * (auu_k * l_rad + self.sin_dec * m_rad),
                self.d_ha_rad * (auv_k * l_rad),
            )
            for w_k, auu_k, auv_k in self.active_segments
        ]

    def vectors_px(self, east_deg, north_deg, cs_deg: float):
        l_rad = np.deg2rad(east_deg)
        m_rad = np.deg2rad(north_deg)
        (dl_bw, dm_bw), (dl_t, dm_t) = self.vectors_rad(l_rad, m_rad)
        cell_rad = math.radians(cs_deg)
        return (-dl_bw / cell_rad, -dm_bw / cell_rad), (-dl_t / cell_rad, -dm_t / cell_rad)

    def time_segments_px(self, east_deg, north_deg, cs_deg: float):
        l_rad = np.deg2rad(east_deg)
        m_rad = np.deg2rad(north_deg)
        cell_rad = math.radians(cs_deg)
        return [
            (w_k, -dl_k / cell_rad, -dm_k / cell_rad)
            for w_k, dl_k, dm_k in self.time_segments_rad(l_rad, m_rad)
        ]

    @staticmethod
    def _whiten(dl, dm, beam_maj_arcsec, beam_min_arcsec=None, beam_pa_deg: float = 0.0):
        sig_maj = (
            np.deg2rad(np.maximum(np.asarray(beam_maj_arcsec, dtype=np.float64), 1e-9) / 3600.0)
            * _FWHM_TO_SIGMA
        )
        if beam_min_arcsec is None:
            return dl / sig_maj, dm / sig_maj
        sig_min = (
            np.deg2rad(np.maximum(np.asarray(beam_min_arcsec, dtype=np.float64), 1e-9) / 3600.0)
            * _FWHM_TO_SIGMA
        )
        pa = math.radians(float(beam_pa_deg))
        sp, cp = math.sin(pa), math.cos(pa)
        return (dl * sp + dm * cp) / sig_maj, (dl * cp - dm * sp) / sig_min

    def retention_at(
        self,
        east_deg,
        north_deg,
        beam_arcsec,
        *,
        beam_min_arcsec=None,
        beam_pa_deg: float = 0.0,
    ) -> np.ndarray:
        """Combined 2-D bandwidth x multi-segment time peak retention at `(east_deg, north_deg)`."""
        beam_arr = np.asarray(beam_arcsec, dtype=np.float64)
        if np.all(beam_arr <= 0):
            return np.ones_like(np.asarray(east_deg, dtype=np.float64))
        l_rad = np.deg2rad(east_deg)
        m_rad = np.deg2rad(north_deg)
        (dl_bw, dm_bw), _ = self.vectors_rad(l_rad, m_rad)
        u1x, u1y = self._whiten(dl_bw, dm_bw, beam_arr, beam_min_arcsec, beam_pa_deg)
        p_joint = np.zeros_like(u1x, dtype=np.float64)
        for w_k, dl_k, dm_k in self.time_segments_rad(l_rad, m_rad):
            u2x, u2y = self._whiten(dl_k, dm_k, beam_arr, beam_min_arcsec, beam_pa_deg)
            p_joint += w_k * exact_2d_boxcar_retention(u1x, u1y, u2x, u2y)
        return np.clip(p_joint, 1e-4, 1.0)

    def time_retention_at(
        self,
        east_deg,
        north_deg,
        beam_arcsec,
        *,
        beam_min_arcsec=None,
        beam_pa_deg: float = 0.0,
    ) -> np.ndarray:
        """Time-only peak retention at `(east_deg, north_deg)` (joint retention with BW = 0).

        Whitens each time-smearing branch by the elliptical PSF ``(beam_arcsec,
        beam_min_arcsec, beam_pa_deg)`` identically to :meth:`retention_at` and evaluates the
        exact 1-D boxcar retention (algebraically identical to
        ``exact_2d_boxcar_retention(0, 0, u2x, u2y)``).
        """
        e_arr = np.asarray(east_deg, dtype=np.float64)
        n_arr = np.asarray(north_deg, dtype=np.float64)
        beam_arr = np.asarray(beam_arcsec, dtype=np.float64)
        if np.all(beam_arr <= 0) or (
            beam_min_arcsec is not None
            and np.all(np.asarray(beam_min_arcsec, dtype=np.float64) <= 0)
        ):
            return np.ones(np.broadcast_shapes(e_arr.shape, n_arr.shape), dtype=np.float64)
        l_rad = np.deg2rad(e_arr)
        m_rad = np.deg2rad(n_arr)
        p_t = np.zeros(np.broadcast_shapes(l_rad.shape, m_rad.shape), dtype=np.float64)
        for w_k, dl_k, dm_k in self.time_segments_rad(l_rad, m_rad):
            u2x, u2y = self._whiten(dl_k, dm_k, beam_arr, beam_min_arcsec, beam_pa_deg)
            p_t += w_k * exact_boxcar_retention(np.hypot(u2x, u2y) * _FWHM_TO_SIGMA)
        return p_t

    def view_meta(
        self,
        cl_deg: float,
        cm_deg: float,
        half_deg: float,
        beam_arcsec: float,
        *,
        beam_min_arcsec: float | None = None,
        beam_pa_deg: float = 0.0,
    ) -> SmearingMeta:
        corners_e = np.array(
            [cl_deg - half_deg, cl_deg + half_deg, cl_deg - half_deg, cl_deg + half_deg, cl_deg]
        )
        corners_n = np.array(
            [cm_deg - half_deg, cm_deg - half_deg, cm_deg + half_deg, cm_deg + half_deg, cm_deg]
        )
        l_rad = np.deg2rad(corners_e)
        m_rad = np.deg2rad(corners_n)
        (dl_bw, dm_bw), _ = self.vectors_rad(l_rad, m_rad)
        len_bw = np.hypot(dl_bw, dm_bw)
        segs = self.time_segments_rad(l_rad, m_rad)
        max_len_t = np.max([np.hypot(dl_k, dm_k) for _, dl_k, dm_k in segs], axis=0)
        max_arcsec = float(np.rad2deg(np.max(len_bw + max_len_t)) * 3600.0)
        if beam_arcsec <= 0 or (beam_min_arcsec is not None and beam_min_arcsec <= 0):
            return SmearingMeta(1.0, 1.0, 1.0, self.channel_width_mhz, self.dump_time_s, max_arcsec)
        u1x, u1y = self._whiten(dl_bw, dm_bw, beam_arcsec, beam_min_arcsec, beam_pa_deg)
        p_bw = exact_boxcar_retention(np.hypot(u1x, u1y) * _FWHM_TO_SIGMA)
        p_t = np.zeros_like(p_bw, dtype=np.float64)
        p_joint = np.zeros_like(p_bw, dtype=np.float64)
        for w_k, dl_k, dm_k in segs:
            u2x, u2y = self._whiten(dl_k, dm_k, beam_arcsec, beam_min_arcsec, beam_pa_deg)
            p_t += w_k * exact_boxcar_retention(np.hypot(u2x, u2y) * _FWHM_TO_SIGMA)
            p_joint += w_k * exact_2d_boxcar_retention(u1x, u1y, u2x, u2y)
        return SmearingMeta(
            min_retention=float(np.min(p_joint)),
            bw_min_retention=float(np.min(p_bw)),
            time_min_retention=float(np.min(p_t)),
            channel_width_mhz=self.channel_width_mhz,
            dump_time_s=self.dump_time_s,
            max_smear_arcsec=max_arcsec,
        )


def _fit_uv_velocity_2x2(
    wt: np.ndarray, u: np.ndarray, v: np.ndarray, meridian: np.ndarray, sd: float
):
    suu = float(np.sum(wt * u * u))
    suv = float(np.sum(wt * u * v))
    svv = float(np.sum(wt * v * v))
    smu = float(np.sum(wt * meridian * u))
    smv = float(np.sum(wt * meridian * v))
    trace = suu + svv
    det = suu * svv - suv * suv
    if det > 1e-12 * max(trace * trace, 1e-30):
        return (smu * svv - smv * suv) / det, (smv * suu - smu * suv) / det
    if trace > 1e-30:
        # Rank-1 minimum-norm pseudoinverse for degenerate single-dump snapshots
        denom = suu * suu + 2.0 * suv * suv + svv * svv
        if denom > 1e-30:
            num = (smu * suu + smv * suv) if suu >= svv else (smu * suv + smv * svv)
            scale = num / denom
            if suu >= svv:
                return scale, scale * (suv / max(suu, 1e-30))
            return scale * (suv / max(svv, 1e-30)), scale
    if abs(sd) > 1e-4:
        return 0.0, -1.0 / sd
    return 0.0, 0.0


def effective_dump_time_s(run) -> float:
    """Return OSKAR's actual integration interval ``T / N_t`` (ref-pipeline.py:859-866).

    Honours synthetic ``replace(run, dump_time_s=...)`` overrides in tests where
    ``run.n_timesteps`` was not recomputed for a tiny ``dump_time_s``.
    """
    t_obs = float(run.config.observation.observation_time_s)
    nom = float(run.dump_time_s)
    if nom <= 0.0:
        return 0.0
    expected_nt = max(1, int(t_obs / nom))
    if run.n_timesteps == expected_nt:
        return t_obs / run.n_timesteps
    return min(nom, t_obs / max(1, run.n_timesteps))


def build_smearing_model(run, weights, eff_freq_mhz: float | None = None) -> SmearingModel:
    """Fit variance-preserving 2-branch UV velocity `(du/dH, dv/dH)` (cached per weights & freq)."""
    f_mhz = float(eff_freq_mhz if eff_freq_mhz is not None else run.channel_frequencies_mhz.mean())
    df_mhz = float(run.grid.channel_width_mhz)
    tau_s = effective_dump_time_s(run)
    dec_rad = float(run.center.dec.rad)
    cache_key = (
        id(weights),
        round(f_mhz, 5),
        round(df_mhz, 8),
        round(tau_s, 5),
        round(dec_rad, 8),
        round(float(run.hour_angle_start_rad), 7),
        round(float(run.hour_angle_end_rad), 7),
        int(run.n_timesteps),
        tuple(round(float(ha), 7) for segment in run.up_segments_rad for ha in segment),
    )
    with _SMEAR_MODEL_LOCK:
        hit = _SMEAR_MODEL_CACHE.get(cache_key)
        if hit is not None:
            owner = hit[0]()
            if owner is weights:
                _SMEAR_MODEL_CACHE.move_to_end(cache_key)
                return hit[1]
            if owner is None:
                _SMEAR_MODEL_CACHE.pop(cache_key, None)

    d_ha = OMEGA_E * tau_s
    sd, cd = math.sin(dec_rad), math.cos(dec_rad)
    x, y, z = baseline_vectors(run.array)
    b_step = max(1, len(x) // 4096)
    xb, yb, zb = x[::b_step], y[::b_step], z[::b_step]
    nt = min(16, max(1, run.n_timesteps_up))
    if run.track_fully_up:
        sweep = run.hour_angle_end_rad - run.hour_angle_start_rad
        h = run.hour_angle_start_rad + (np.arange(nt)[:, None] + 0.5) * (sweep / nt)
    else:  # sample only the time above the elevation limit
        h = run.sample_hour_angles(np.arange(nt)[:, None], nt)
    sh, ch = np.sin(h), np.cos(h)

    scale = f_mhz * 1e6 / C_M_S
    u = (sh * xb + ch * yb) * scale
    meridian = (ch * xb - sh * yb) * scale
    v = -sd * meridian + cd * (zb * scale)

    ref_arr = np.asarray(
        weights.density.frequencies_mhz
        if weights.density.frequencies_mhz is not None
        else weights.frequencies_mhz,
        dtype=float,
    )
    ref_f = float(ref_arr[int(np.abs(ref_arr - f_mhz).argmin())])
    r_f = ref_f / f_mhz
    nat = weights.density.natural[::b_step]
    wt = nat[None, :] * weights.sample_gain(u, v, density_scale=r_f)

    a_uu, a_uv = _fit_uv_velocity_2x2(wt, u, v, meridian, sd)
    w_tot = float(np.sum(wt))
    segments: list[tuple[float, float, float]] = [(1.0, a_uu, a_uv)]
    suu_n = suv_n = svv_n = res2_n = 0.0
    if w_tot > 0:
        suu = float(np.sum(wt * u * u)) / w_tot
        suv = float(np.sum(wt * u * v)) / w_tot
        svv = float(np.sum(wt * v * v)) / w_tot
        smu = float(np.sum(wt * meridian * u)) / w_tot
        smv = float(np.sum(wt * meridian * v)) / w_tot
        smm = float(np.sum(wt * meridian * meridian)) / w_tot
        trace = suu + svv
        det = suu * svv - suv * suv
        res2 = max(0.0, smm - (a_uu * smu + a_uv * smv))
        # Exact 2nd-moment closure: store trace-normalized (suu, suv, svv, res2) so
        # time_segments_rad picks c(l, m) Sigma_uv-orthogonal to the full mean drift
        # (a_uu * l + sin_dec * m, a_uv * l) with c^T Sigma_uv c = l^2 * res2.
        if res2 > 1e-4 * max(smm, 1e-30) and det > 1e-12 * trace * trace:
            suu_n = suu / trace
            suv_n = suv / trace
            svv_n = svv / trace
            res2_n = res2 / trace
            px = svv_n * a_uv + suv_n * a_uu
            py = -(suv_n * a_uv + suu_n * a_uu)
            if px * px + py * py < 1e-30:
                px, py = 1.0, 0.0
            q_norm = px * px * suu_n + 2.0 * px * py * suv_n + py * py * svv_n
            scale_c = math.sqrt(res2_n / max(q_norm, 1e-30))
            cu, cv = px * scale_c, py * scale_c
            segments = [(0.5, a_uu + cu, a_uv + cv), (0.5, a_uu - cu, a_uv - cv)]

    model = SmearingModel(
        frac_bw=df_mhz / f_mhz,
        d_ha_rad=d_ha,
        sin_dec=sd,
        a_uu=a_uu,
        a_uv=a_uv,
        channel_width_mhz=df_mhz,
        eff_freq_mhz=f_mhz,
        dump_time_s=tau_s,
        segments=tuple(segments),
        suu=suu_n,
        suv=suv_n,
        svv=svv_n,
        res2=res2_n,
    )
    try:
        w_ref: weakref.ref[object] | None = weakref.ref(weights)
    except TypeError:
        w_ref = None
    if w_ref is not None:
        with _SMEAR_MODEL_LOCK:
            dead = [k for k, (ref, _) in _SMEAR_MODEL_CACHE.items() if ref() is None]
            for k in dead:
                _SMEAR_MODEL_CACHE.pop(k, None)
            _SMEAR_MODEL_CACHE[cache_key] = (w_ref, model)
            _SMEAR_MODEL_CACHE.move_to_end(cache_key)
            while len(_SMEAR_MODEL_CACHE) > 32:
                _SMEAR_MODEL_CACHE.popitem(last=False)
    return model


HEADLINE_SMEARING_N_PA = 72


def azimuthal_time_retention(
    model: SmearingModel,
    radius_arcsec: float,
    beam_maj_arcsec: float,
    beam_min_arcsec: float,
    beam_pa_deg: float = 0.0,
    *,
    n_pa: int = HEADLINE_SMEARING_N_PA,
) -> float:
    """Azimuthal mean of ``model``'s time-only peak retention at ``radius_arcsec``.

    Averages :meth:`SmearingModel.time_retention_at` over ``n_pa`` uniformly spaced
    position angles around the circle of radius ``radius_arcsec`` using the elliptical PSF
    ``(beam_maj_arcsec, beam_min_arcsec, beam_pa_deg)``.
    """
    r_arcsec = float(radius_arcsec)
    if r_arcsec <= 0.0 or beam_maj_arcsec <= 0.0 or beam_min_arcsec <= 0.0 or model.d_ha_rad <= 0.0:
        return 1.0
    n_angles = max(1, int(n_pa))
    # Antipodal symmetry: (l, m) and (-l, -m) produce identical streak lengths.
    if n_angles % 2 == 0:
        pa = np.linspace(0.0, math.pi, n_angles // 2, endpoint=False)
    else:
        pa = np.linspace(0.0, math.tau, n_angles, endpoint=False)
    r_deg = r_arcsec / 3600.0
    east_deg = r_deg * np.sin(pa)
    north_deg = r_deg * np.cos(pa)
    return float(
        np.mean(
            model.time_retention_at(
                east_deg,
                north_deg,
                beam_maj_arcsec,
                beam_min_arcsec=beam_min_arcsec,
                beam_pa_deg=beam_pa_deg,
            )
        )
    )


def headline_time_smearing(
    run,
    weights,
    radius_arcsec: float,
    beam_maj_arcsec: float,
    beam_min_arcsec: float,
    beam_pa_deg: float = 0.0,
    *,
    eff_freq_mhz: float | None = None,
    n_pa: int = HEADLINE_SMEARING_N_PA,
) -> float:
    """Headline time-averaging peak retention: azimuthal mean of :class:`SmearingModel`.

    Builds or reuses the cached :class:`SmearingModel` for ``(run, weights)`` (which uses
    OSKAR's effective dump interval ``tau_eff = effective_dump_time_s(run)``) and averages
    its time-only peak retention over ``n_pa`` uniformly spaced position angles at
    ``radius_arcsec``, whitened by the elliptical PSF ``(beam_maj_arcsec, beam_min_arcsec,
    beam_pa_deg)``.
    """
    model = build_smearing_model(run, weights, eff_freq_mhz=eff_freq_mhz)
    return azimuthal_time_retention(
        model,
        radius_arcsec,
        beam_maj_arcsec,
        beam_min_arcsec,
        beam_pa_deg,
        n_pa=n_pa,
    )


def _splat_parallelogram_kernel(
    fft_n: int,
    xbw: float,
    ybw: float,
    time_segs: list[tuple[float, float, float]] | tuple[tuple[float, float, float], ...],
) -> np.ndarray:
    """Non-negative kernel in FFT wrap-around order, physically clipped without aliasing."""
    kern = np.zeros((fft_n, fft_n), dtype=np.float32)
    flat = kern.ravel()
    half_lim = fft_n // 2 - 2
    l1 = math.hypot(xbw, ybw)
    m1_raw = _splat_axis_count(l1)

    for w_seg, xt, yt in time_segs:
        l2 = math.hypot(xt, yt)
        m2_raw = _splat_axis_count(l2)
        m1, m2 = _cap_splat_pair(m1_raw, m2_raw)
        s1, w1 = _splat_box_rule(m1)
        s2, w2 = _splat_box_rule(m2)
        dx = (s1[:, None] * xbw + s2[None, :] * xt).ravel()
        dy = (s1[:, None] * ybw + s2[None, :] * yt).ravel()
        w_pts = (w_seg * (w1[:, None] * w2[None, :]).ravel()).astype(np.float32)
        keep = (np.abs(dx) <= half_lim) & (np.abs(dy) <= half_lim)
        if not keep.all():
            if not keep.any():
                continue
            dx, dy, w_pts = dx[keep], dy[keep], w_pts[keep]
        ix = np.floor(dx).astype(np.int64)
        iy = np.floor(dy).astype(np.int64)
        fx = (dx - ix).astype(np.float32)
        fy = (dy - iy).astype(np.float32)
        for ox, wx in ((0, 1.0 - fx), (1, fx)):
            cx = (ix + ox) % fft_n
            for oy, wy in ((0, 1.0 - fy), (1, fy)):
                cy = (iy + oy) % fft_n
                np.add.at(flat, cy * fft_n + cx, w_pts * wx * wy)
    return kern


def smear_plane_batched(
    plane: np.ndarray,
    smear: SmearingModel,
    cs_deg: float,
    cl_deg: float,
    cm_deg: float,
    *,
    stride: int | None = None,
) -> np.ndarray:
    """Streaming Hann-overlap-add position-dependent smearing of an `(n, n)` plane."""
    n = plane.shape[0]
    if not plane.any():
        return plane
    half_plane_deg = 0.5 * n * cs_deg
    ce = np.array(
        [
            cl_deg - half_plane_deg,
            cl_deg + half_plane_deg,
            cl_deg - half_plane_deg,
            cl_deg + half_plane_deg,
        ]
    )
    cn = np.array(
        [
            cm_deg - half_plane_deg,
            cm_deg - half_plane_deg,
            cm_deg + half_plane_deg,
            cm_deg + half_plane_deg,
        ]
    )
    (c_xbw, c_ybw), _ = smear.vectors_px(ce, cn, cs_deg)
    c_segs = smear.time_segments_px(ce, cn, cs_deg)
    max_t_corner = float(np.max([np.hypot(xt_k, yt_k) for _, xt_k, yt_k in c_segs]))
    max_span = float(0.5 * (np.max(np.hypot(c_xbw, c_ybw)) + max_t_corner))
    if max_span < 0.025:
        return plane

    if stride is None:
        base_s = 96 if n >= 768 else 64
        # Shrink tile stride when smearing length varies rapidly across one tile
        if smear.res2 > 0.0:
            lam_min = 0.5 * (
                (smear.suu + smear.svv) - math.hypot(smear.suu - smear.svv, 2.0 * smear.suv)
            )
            c_max = math.sqrt(smear.res2 / max(lam_min, 1e-30))
            time_rate = math.hypot(smear.a_uu, smear.a_uv) + c_max + abs(smear.sin_dec)
        else:
            time_rate = max(
                math.hypot(auu, auv) + abs(smear.sin_dec) for _, auu, auv in smear.active_segments
            )
        max_rate = smear.frac_bw + smear.d_ha_rad * time_rate
        while base_s > 16 and base_s * max_rate > 2.0:
            base_s //= 2
        stride = base_s
    win_w = 2 * stride
    t = np.arange(win_w, dtype=np.float32)
    w1d = (np.sin(np.float32(math.pi) * (t + np.float32(0.5)) / np.float32(win_w)) ** 2).astype(
        np.float32
    )

    pad = min(n, int(math.ceil(max_span)) + 3)
    fft_n = _next_smooth_even(max(8, win_w + 2 * pad))
    max_batch = max(1, min(8, (16 * 1024 * 1024) // max(1, 8 * fft_n * fft_n)))
    starts = list(range(-stride, n, stride))
    out = np.zeros((n, n), dtype=np.float32)

    patches: list[np.ndarray] = []
    kernels: list[np.ndarray] = []
    meta: list[tuple[int, int, int, int]] = []
    plane32 = np.asarray(plane, dtype=np.float32)

    def _flush() -> None:
        if not patches:
            return
        check_cancelled()
        batch = np.stack(patches, axis=0)
        k_batch = np.stack(kernels, axis=0)
        smeared_batch = irfft2(rfft2(batch) * rfft2(k_batch), s=(fft_n, fft_n))
        for k_idx, (sy0_b, sx0_b, py_b, px_b) in enumerate(meta):
            dy0 = sy0_b - py_b
            dx0 = sx0_b - px_b
            oy0, oy1 = max(0, dy0), min(n, dy0 + fft_n)
            ox0, ox1 = max(0, dx0), min(n, dx0 + fft_n)
            out[oy0:oy1, ox0:ox1] += smeared_batch[
                k_idx, oy0 - dy0 : oy1 - dy0, ox0 - dx0 : ox1 - dx0
            ]
        patches.clear()
        kernels.clear()
        meta.clear()

    for y0 in starts:
        sy0, sy1 = max(0, y0), min(n, y0 + win_w)
        if sy1 <= sy0:
            continue
        wy = w1d[sy0 - y0 : sy1 - y0]
        yc_px = 0.5 * (sy0 + sy1 - 1)
        north_c = cm_deg - (yc_px - n // 2) * cs_deg
        for x0 in starts:
            sx0, sx1 = max(0, x0), min(n, x0 + win_w)
            if sx1 <= sx0:
                continue
            sub = plane32[sy0:sy1, sx0:sx1]
            if not sub.any():
                continue
            wx = w1d[sx0 - x0 : sx1 - x0]
            w_patch = sub * wy[:, None] * wx[None, :]
            xc_px = 0.5 * (sx0 + sx1 - 1)
            east_c = cl_deg - (xc_px - n // 2) * cs_deg
            (xbw, ybw), _ = smear.vectors_px(east_c, north_c, cs_deg)
            t_segs = [
                (float(wk), float(xtk), float(ytk))
                for wk, xtk, ytk in smear.time_segments_px(east_c, north_c, cs_deg)
            ]
            max_tk = max(math.hypot(xtk, ytk) for _, xtk, ytk in t_segs)
            if 0.5 * (math.hypot(xbw, ybw) + max_tk) < 0.025:
                out[sy0:sy1, sx0:sx1] += w_patch
                continue
            buf = np.zeros((fft_n, fft_n), dtype=np.float32)
            h_p, w_p = sy1 - sy0, sx1 - sx0
            py = (fft_n - h_p) // 2
            px = (fft_n - w_p) // 2
            buf[py : py + h_p, px : px + w_p] = w_patch
            patches.append(buf)
            kernels.append(_splat_parallelogram_kernel(fft_n, float(xbw), float(ybw), t_segs))
            meta.append((sy0, sx0, py, px))
            if len(patches) >= max_batch:
                _flush()

    _flush()
    return out


def compact_spectrum_anisotropic(
    n: int,
    x: np.ndarray,
    y: np.ndarray,
    flux: np.ndarray,
    maj_px: np.ndarray,
    min_px: np.ndarray,
    pa_deg: np.ndarray,
    dx_bw: np.ndarray,
    dy_bw: np.ndarray,
    dx_t: np.ndarray,
    dy_t: np.ndarray,
    *,
    time_segments: list[tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """Fast `rfft2` of compact/Gaussian sources with radial BW and multi-segment time smearing.

    Decomposes elliptical Gaussians into an exact isotropic minor-axis factor plus 1D
    Gauss-Hermite quadrature along the major-axis excess `sqrt(a^2 - b^2)`, combined with
    Gauss-Legendre nodes along the BW and time smearing vectors. The sub-points use a 1.5x
    Kaiser-Bessel Type-1 NUFFT on large grids (`_gaussian_nufft_rfft` for the blurred ones) or
    `float32` `cgemm` on smaller batches; extreme sources fall back to 32-row-blocked Fourier
    strips.
    """
    ky_64 = np.fft.fftfreq(n)
    kx_64 = np.fft.rfftfreq(n)
    ky_1d = ky_64.astype(np.float32)
    kx_1d = kx_64.astype(np.float32)
    out = np.zeros((n, n // 2 + 1), dtype=np.complex64)
    if not len(flux):
        return out

    segs = time_segments if time_segments is not None else [(1.0, dx_t, dy_t)]
    n_seg = len(segs)
    l_bw = np.abs(dx_bw) + np.abs(dy_bw)
    max_lt = np.max([np.abs(xt_k) + np.abs(yt_k) for _, xt_k, yt_k in segs], axis=0)
    q1_arr = np.where(l_bw < 0.01, 1, np.ceil(0.95 * np.minimum(l_bw, 1e6)).astype(np.int64) + 3)
    q2_max = np.where(
        max_lt < 0.01, 1, np.ceil(0.95 * np.minimum(max_lt, 1e6)).astype(np.int64) + 3
    )

    a_raw = np.asarray(maj_px, dtype=np.float64) * _FWHM_TO_SIGMA
    b_raw = np.asarray(min_px, dtype=np.float64) * _FWHM_TO_SIGMA
    swap = b_raw > a_raw
    a_sig = np.where(swap, b_raw, a_raw)
    b_sig = np.where(swap, a_raw, b_raw)
    ang = np.deg2rad(np.where(swap, pa_deg + 90.0, pa_deg))
    s_del = np.sqrt(np.maximum(a_sig * a_sig - b_sig * b_sig, 0.0))
    dgx_all = s_del * np.sin(ang)
    dgy_all = s_del * np.cos(ang)
    l_g = np.abs(dgx_all) + np.abs(dgy_all)
    qg_arr = np.where(l_g < 0.005, 1, np.ceil(10.0 * np.minimum(l_g, 1e6)).astype(np.int64) + 3)

    is_point = (b_sig < 1e-4) & (qg_arr == 1)
    n_nodes = q1_arr * q2_max * qg_arr * n_seg
    bounded = (q1_arr <= 128) & (q2_max <= 128) & (s_del <= 1.35)
    large = n >= 1024  # sub-points are cheap there: they go through the NUFFT
    use_sub = bounded & (n_nodes <= np.where(is_point | large, 4096, 600))

    sub_idx = np.flatnonzero(use_sub)
    if len(sub_idx):
        sig_iso = np.where(b_sig[sub_idx] < 1e-4, 0.0, b_sig[sub_idx]).astype(np.float32)
        xp_parts: list[np.ndarray] = []
        yp_parts: list[np.ndarray] = []
        wp_parts: list[np.ndarray] = []
        sp_parts: list[np.ndarray] = []

        xg, yg, fg = x[sub_idx], y[sub_idx], flux[sub_idx]
        xbwg, ybwg = dx_bw[sub_idx], dy_bw[sub_idx]
        dgxg, dgyg = dgx_all[sub_idx], dgy_all[sub_idx]
        q1g = q1_arr[sub_idx]
        qgg = qg_arr[sub_idx]

        radix = 8192
        for w_seg, xt_all, yt_all in segs:
            xtg, ytg = xt_all[sub_idx], yt_all[sub_idx]
            ltg = np.abs(xtg) + np.abs(ytg)
            q2g = np.where(ltg < 0.01, 1, np.ceil(0.95 * np.minimum(ltg, 1e6)).astype(np.int64) + 3)
            triples = (qgg * radix + q1g) * radix + q2g
            for code in np.unique(triples):
                q2 = int(code % radix)
                rem = int(code // radix)
                q1 = int(rem % radix)
                qg = int(rem // radix)
                sel = triples == code
                n1, w1 = _gl_unit_box(q1)
                n2, w2 = _gl_unit_box(q2)
                ng, wg = _gh_std_normal(qg)
                sx = (
                    xg[sel, None, None, None]
                    + xbwg[sel, None, None, None] * n1[None, :, None, None]
                    + xtg[sel, None, None, None] * n2[None, None, :, None]
                    + dgxg[sel, None, None, None] * ng[None, None, None, :]
                )
                sy = (
                    yg[sel, None, None, None]
                    + ybwg[sel, None, None, None] * n1[None, :, None, None]
                    + ytg[sel, None, None, None] * n2[None, None, :, None]
                    + dgyg[sel, None, None, None] * ng[None, None, None, :]
                )
                sw = (fg[sel, None, None, None] * w_seg) * (
                    w1[None, :, None, None] * w2[None, None, :, None] * wg[None, None, None, :]
                )
                ss = np.broadcast_to(sig_iso[sel, None, None, None], sx.shape)
                xp_parts.append(sx.ravel().astype(np.float32))
                yp_parts.append(sy.ravel().astype(np.float32))
                wp_parts.append(sw.ravel().astype(np.float32))
                sp_parts.append(ss.ravel())

        xp = np.concatenate(xp_parts)
        yp = np.concatenate(yp_parts)
        wp = np.concatenate(wp_parts)
        sp = np.concatenate(sp_parts)

        zero_m = sp == 0.0
        if large and int(np.count_nonzero(zero_m)) > 1200:
            out += _nufft1_2d_rfft(n, xp[zero_m], yp[zero_m], wp[zero_m])
            rem_m = ~zero_m
            xp, yp, wp, sp = xp[rem_m], yp[rem_m], wp[rem_m], sp[rem_m]
        if large and len(wp) > 1200:
            out += _gaussian_nufft_rfft(n, xp, yp, wp, sp)
            wp = wp[:0]

        if len(wp):
            ky_tau = (np.float32(-2.0 * math.pi) * ky_1d)[:, None]
            kx_tau = (np.float32(-2.0 * math.pi) * kx_1d)[:, None]
            has_sig = bool(np.any(sp > 0.0))
            ky2 = (ky_1d * ky_1d)[:, None] if has_sig else None
            kx2 = (kx_1d * kx_1d)[:, None] if has_sig else None
            for s0 in range(0, len(wp), 1024):
                check_cancelled()
                sl = slice(s0, s0 + 1024)
                py = ky_tau * yp[sl][None, :]
                px = kx_tau * xp[sl][None, :]
                ay = np.cos(py) + np.complex64(1j) * np.sin(py)
                ax = np.cos(px) + np.complex64(1j) * np.sin(px)
                if has_sig and np.any(sp[sl] > 0.0):
                    c = (np.float32(2.0 * math.pi**2) * sp[sl] * sp[sl])[None, :]
                    ay *= np.exp(-ky2 * c)
                    ax *= np.exp(-kx2 * c)
                out += (ay * wp[sl][None, :]) @ ax.T

    ani_idx = np.flatnonzero(~use_sub)
    if len(ani_idx):
        kx = kx_1d[None, None, :]
        for s0 in range(0, len(ani_idx), 16):
            check_cancelled()
            sl = ani_idx[s0 : s0 + 16]
            fl = flux[sl].astype(np.float32)[:, None, None]
            ey_full = np.exp(
                (-2j * np.pi) * np.asarray(y[sl], dtype=np.float64)[:, None] * ky_64[None, :]
            ).astype(np.complex64)
            ex_full = np.exp(
                (-2j * np.pi) * np.asarray(x[sl], dtype=np.float64)[:, None] * kx_64[None, :]
            ).astype(np.complex64)
            a = (maj_px[sl] * _FWHM_TO_SIGMA).astype(np.float32)[:, None, None]
            b = (min_px[sl] * _FWHM_TO_SIGMA).astype(np.float32)[:, None, None]
            pa = np.deg2rad(pa_deg[sl]).astype(np.float32)[:, None, None]
            sp_a, cp_a = np.sin(pa), np.cos(pa)
            s_xx = (a * sp_a) ** 2 + (b * cp_a) ** 2
            s_yy = (a * cp_a) ** 2 + (b * sp_a) ** 2
            s_xy = (a * a - b * b) * sp_a * cp_a
            has_g = bool(np.any(s_xx + s_yy > 0))
            xbw = dx_bw[sl].astype(np.float32)[:, None, None]
            ybw = dy_bw[sl].astype(np.float32)[:, None, None]
            seg_sl = [
                (
                    np.float32(wk),
                    xtk[sl].astype(np.float32)[:, None, None],
                    ytk[sl].astype(np.float32)[:, None, None],
                )
                for wk, xtk, ytk in segs
            ]
            for r0 in range(0, n, 32):
                r1 = min(n, r0 + 32)
                ky = ky_1d[None, r0:r1, None]
                env_bw = _sinc32(kx * xbw + ky * ybw)
                env_t = np.zeros_like(env_bw)
                for wk32, xts, yts in seg_sl:
                    env_t += wk32 * _sinc32(kx * xts + ky * yts)
                env = env_bw * env_t
                if has_g:
                    q = np.float32(2.0 * math.pi**2) * (
                        s_xx * kx * kx + np.float32(2.0) * s_xy * ky * kx + s_yy * ky * ky
                    )
                    env = env * np.exp(-q).astype(np.float32, copy=False)
                phase = ey_full[:, r0:r1, None] * ex_full[:, None, :]
                out[r0:r1] += np.sum(phase * (fl * env), axis=0)

    return out
