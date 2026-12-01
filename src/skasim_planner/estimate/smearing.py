"""Off-axis attenuation, apparent model spectra and image detectability."""

from dataclasses import dataclass
from math import erf

import numpy as np

from ..provenance import DiagnosticCheck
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
            m.kind == "continuum_i_alpha" or any(s.spec_index for s in m.sources)
            for m in run.models
        ) or any(m.type == "continuum_i_alpha" for m in run.config.models)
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
    if model.kind == "continuum_i_alpha":
        return model.data * (f_hz / model.reference_frequency_hz) ** model.alpha.data
    if model.kind == "static_stokes_maps":
        return model.data
    raise ValueError(f"No preview for model kind {model.kind!r}")


def primary_beam(run, east, north, f_hz):
    # SIN offsets are direction cosines expressed in degrees.
    radius2 = np.deg2rad(east) ** 2 + np.deg2rad(north) ** 2
    return np.exp(-np.where(np.isfinite(radius2), radius2, np.inf) / run.beam.sigma_rad(f_hz) ** 2)


def catalogue_flux(source, run, east, north, f_hz, pb=True):
    ref = source.ref_freq or f_hz
    return (
        source.I
        * (f_hz / ref) ** source.spec_index
        * (primary_beam(run, east, north, f_hz) if pb else 1)
    )


def model_offsets(model, run, x, y):
    ra, dec = model.wcs.pixel_to_world_values(x, y)
    return off_deg(ra, dec, run.center.ra.deg, run.center.dec.deg)


def _apparent_cube_batches(model, run, frequencies, east, north):
    """Average overlapping native planes, then apply the beam at each output frequency."""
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
            planes[out] += model.data[idx] * overlap[out, idx, None, None]
        sigma2 = np.array([run.beam.sigma_rad(freq) ** 2 for freq in f])
        planes *= np.exp(-radius2 / sigma2[:, None, None])
        yield planes


def apparent_spectrum(model, run, frequencies_mhz):
    freqs = np.atleast_1d(frequencies_mhz) * 1e6
    if model.kind == "component_sky_model":
        total = np.zeros(len(freqs))
        for source in model.sources:
            east, north = off_deg(source.ra, source.dec, run.center.ra.deg, run.center.dec.deg)
            total += [catalogue_flux(source, run, east, north, f) for f in freqs]
        return total
    y, x = np.indices(model.spatial_shape)
    east, north = model_offsets(model, run, x, y)
    if model.kind == "spectral_cube":
        return np.fromiter(
            (
                value
                for batch in _apparent_cube_batches(model, run, freqs, east, north)
                for value in batch.sum(axis=(1, 2))
            ),
            dtype=float,
            count=len(freqs),
        )
    return np.array(
        [
            np.sum(
                spectral_plane(model, f, run.grid.channel_width_mhz * 1e6)
                * primary_beam(run, east, north, f)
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
    area = psf.maj_arcsec * psf.min_arcsec
    peak = extent = 0.0
    count = None
    rms = channel_rms if run.spectral_modes[tag] == "cube" else continuum_rms
    if model.kind == "component_sky_model":
        count = 0
        for s in model.sources:
            east, north = off_deg(s.ra, s.dec, run.center.ra.deg, run.center.dec.deg)
            if (
                not np.isfinite(east)
                or max(abs(east), abs(north)) > run.geometries[tag].effective_fov_deg / 2
            ):
                continue
            # In beam principal axes, common FWHM-to-sigma factors cancel.
            angle = np.deg2rad(s.pa - psf.pa_deg)
            major2, minor2 = s.major_axis**2, s.minor_axis**2
            c2, s2 = np.cos(angle) ** 2, np.sin(angle) ** 2
            det = (
                area**2
                + major2 * minor2
                + psf.maj_arcsec**2 * (major2 * s2 + minor2 * c2)
                + psf.min_arcsec**2 * (major2 * c2 + minor2 * s2)
            )
            value = catalogue_flux(s, run, east, north, f) * area / np.sqrt(det)
            peak = max(peak, value)
            if rms:
                count += int(value >= 5 * rms)
            extent = max(extent, s.major_axis)
    else:
        y, x = np.indices(model.spatial_shape)
        east, north = model_offsets(model, run, x, y)
        pixel_area = abs(np.linalg.det(model.wcs.pixel_scale_matrix)) * 3600**2
        visible = np.isfinite(east) & np.isfinite(north)
        if visible.any():
            extent = max(np.ptp(east[visible]), np.ptp(north[visible])) * 3600
        factor = max(1, np.pi * area / (4 * np.log(2) * pixel_area))
        if model.kind == "spectral_cube":
            rms = channel_rms
            lo, hi = model.frequency_range_hz
            width = run.grid.channel_width_mhz * 1e6
            channels = run.channel_frequencies_mhz * 1e6
            freqs = channels[(channels + width / 2 > lo) & (channels - width / 2 < hi)]
            for batch in _apparent_cube_batches(model, run, freqs, east, north):
                peak = max(peak, batch.max() * factor)
        else:
            plane = spectral_plane(model, f, run.grid.channel_width_mhz * 1e6)
            peak = max(peak, np.max(plane * primary_beam(run, east, north, f)) * factor)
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
