"""Off-axis attenuation, apparent model spectra and image detectability."""

from dataclasses import dataclass
from functools import lru_cache
from math import erf

import numpy as np

from ..flags import pass_imaging_flags
from ..provenance import DiagnosticCheck
from ..registry import C_M_S
from ..skasim_adapter import DUMP_TIME_S
from .projection import off_deg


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
    if model.kind == "continuum_i_alpha" or (
        model.kind == "casa_taylor_terms" and model.alpha is not None
    ):
        return model.data * (f_hz / model.reference_frequency_hz) ** model.alpha.data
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
    ra, dec = model.wcs.pixel_to_world_values(x, y)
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
        ra_g, dec_g = wcs.pixel_to_world_values(gx[None, :], gy[:, None])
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
    ra, dec = wcs.pixel_to_world_values(cols[None, :], rows[:, None])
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
    return np.array(
        [
            float(
                np.sum(
                    i_sum * ((f / f0) ** alpha_eff) * np.exp(-radius2 / run.beam.sigma_rad(f) ** 2)
                )
            )
            for f in freqs
        ]
    )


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
        stride = max(1, (max(shape) + 511) // 512)
        east, north = _cached_strided_offsets(
            model.wcs, shape, stride, float(run.center.ra.deg), float(run.center.dec.deg)
        )
        pixel_area = abs(np.linalg.det(model.wcs.pixel_scale_matrix)) * 3600**2
        visible = np.isfinite(east) & np.isfinite(north)
        if visible.any():
            extent = float(max(np.ptp(east[visible]), np.ptp(north[visible])) * 3600)
        factor = max(1, np.pi * area / (4 * np.log(2) * pixel_area))
        if model.kind == "spectral_cube":
            rms = channel_rms
            lo, hi = model.frequency_range_hz
            width = run.grid.channel_width_mhz * 1e6
            channels = run.channel_frequencies_mhz * 1e6
            freqs = channels[(channels + width / 2 > lo) & (channels - width / 2 < hi)]
            reduced_max = _block_reduce(model.data, stride, np.maximum)
            for batch in _apparent_cube_batches(model, run, freqs, east, north, data=reduced_max):
                peak = max(peak, float(batch.max()) * factor)
        else:
            pb = primary_beam(run, east, north, f)
            if stride == 1:
                plane = spectral_plane(model, f, run.grid.channel_width_mhz * 1e6)
                peak = max(peak, float(np.max(plane * pb)) * factor)
            elif model.kind == "static_stokes_maps" or (
                model.kind == "casa_taylor_terms" and model.alpha is None
            ):
                peak = max(
                    peak, float(np.max(_block_reduce(model.data, stride, np.maximum) * pb)) * factor
                )
            else:
                # Tile in 512-row strips so peak is exact without full-image allocation.
                ny, nx = shape
                ratio = f / model.reference_frequency_hz
                for y0 in range(0, ny, 512):
                    y1 = min(ny, y0 + 512)
                    strip = model.data[y0:y1] * (ratio ** model.alpha.data[y0:y1])
                    b_rows = np.arange(0, y1 - y0, stride)
                    b_cols = np.arange(0, nx, stride)
                    strip_max = np.maximum.reduceat(
                        np.maximum.reduceat(strip, b_rows, axis=0), b_cols, axis=1
                    )
                    pb_strip = pb[y0 // stride : y0 // stride + strip_max.shape[0]]
                    peak = max(peak, float(np.max(strip_max * pb_strip)) * factor)
    has_noise = (
        run.config.noise_injection.enabled
        or run.config.rms
        or run.config.noise_rms_start is not None
    )
    if not has_noise or rms is None:
        rms, count = 0, None
    return Detectability(
        model.name,
        apparent_spectrum(model, run, [f / 1e6])[0],
        peak,
        peak / rms if rms else None,
        count,
        extent > las_arcsec,
    )
