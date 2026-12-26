"""Public observation estimates. Pass a SKASim config, mapping, or resolved run."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..flags import pass_imaging_flags
from ..provenance import CheckSeverity, DiagnosticCheck, Provenance
from ..registry import get_array, has_literature_sefd, station_sefds
from ..skasim_adapter import (
    DUMP_TIME_S,
    BeamModel,
    ResolvedRun,
    SimConfig,
    model_validation_checks,
    resolve_run,
)
from .preview import SkyPreview, render_sky_preview
from .primary_beam import DEFAULT_PB_CUTOFF, resolve_primary_beam
from .psf import Gridding, PSFDetail, compute_psf
from .residuals import outside_source_check
from .sensitivity import (
    brightness_temp_k,
    effective_cube_channels,
    output_channel_frequencies_mhz,
    range_rms_jy,
    range_slab_rms_jy,
    sigma_natural_jy,
    weighted_rms,
)
from .smearing import (
    Detectability,
    effective_dump_time_s,
    fidelity_checks,
    headline_time_smearing,
    model_detectability,
    ms_size_bytes,
    smearing,
)
from .track import ElevationTrack, compute_elevation_track
from .uv import UVSamples, compute_uv_samples
from .weighting import compute_weights

ObservationInput = ResolvedRun | SimConfig | Mapping[str, Any]


@dataclass
class ObservationEstimate:
    tag: str
    maj_arcsec: float
    min_arcsec: float
    pa_deg: float
    max_sidelobe: float | None
    weighting_factor: float
    natural_rms_jy: float | None
    continuum_rms_jy: float | None
    channel_rms_jy: float | None
    brightness_temp_k: float | None
    pb_fwhm_deg: float
    las_arcsec: float
    shadow_fraction: float
    ms_size_bytes: int
    n_timesteps: int
    n_timesteps_up: int
    on_source_time_s: float
    min_el_deg: float
    density_timesteps: int
    psf_timesteps: int
    super_weight: float
    dropped_fraction: float
    track: ElevationTrack
    smearing: dict[str, tuple[float, float]]
    detectability: tuple[Detectability, ...]
    checks: tuple[DiagnosticCheck, ...]
    sensitivity_provenance: Provenance
    provenance: Provenance = Provenance.ESTIMATE
    pb_provenance: Provenance = Provenance.ESTIMATE
    pb_model_citations: tuple[str, ...] = ()
    pb_axes_deg: tuple[float, float] | None = None
    pb_cutoff: float = DEFAULT_PB_CUTOFF
    pb_cutoff_radius_deg: float | None = None
    class_weights: dict[str, float] | None = None
    pb_extrapolated: bool = False


def _resolve(config, options):
    if isinstance(config, ResolvedRun):
        if options:
            raise ValueError("Apply resolution options when constructing the ResolvedRun")
        return config
    return resolve_run(config, **options)


def _details(config, tag, gridding, exact, options, precomputed=None):
    run = _resolve(config, options)
    tag = tag or run.config.imaging[0].tag
    run.imaging_geometry(tag)
    run.check_sensitivity()
    run.check_track()
    if precomputed is not None:
        _, weights, psf = precomputed
        return run, tag, weights, psf
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, tag, exact=exact)
    psf = compute_psf(run, uv, weights, gridding=gridding, exact=exact)
    return run, tag, weights, psf


def _sensitivity(run, weights, channel=None, tag=None):
    cfg = run.config
    n_out = effective_cube_channels(run, tag)
    if channel is not None and not 0 <= channel < n_out:
        raise ValueError("Channel outside the observed band")
    if not cfg.noise_injection.enabled and cfg.noise_rms_start is None:
        if cfg.rms:
            return None, None, None
        return 0.0, 0.0, 0.0
    if cfg.noise_rms_start is not None:
        end = cfg.noise_rms_end if cfg.noise_rms_end is not None else cfg.noise_rms_start
        natural = range_rms_jy(
            cfg.noise_rms_start,
            end,
            len(weights.density.natural),
            run.n_timesteps_up,
            run.grid.n_channels,
        )
    else:
        # Only the time above the elevation limit integrates (Estimate).
        natural = sigma_natural_jy(
            run.sefd,
            run.on_source_time_s,
            run.grid.bandwidth_mhz * 1e6,
            cfg.noise_injection.eta_c,
        )
    continuum, channel_rms = weighted_rms(natural, weights.penalty, n_out)
    if cfg.noise_rms_start is not None and channel is not None:
        end = cfg.noise_rms_end if cfg.noise_rms_end is not None else cfg.noise_rms_start
        channel_rms = weights.penalty * range_slab_rms_jy(
            cfg.noise_rms_start,
            end,
            len(weights.density.natural),
            run.n_timesteps_up,
            run.grid.n_channels,
            n_out,
            channel,
        )
    if (
        run.sefd
        and run.sefd.formula
        and cfg.noise_rms_start is None
        and (run.array.instrument == "LOW" or has_literature_sefd(run.array.name))
    ):
        # The registry's inverse-square band mean applies only to the continuum.
        out_freqs_mhz, df_out_mhz = output_channel_frequencies_mhz(run, tag)
        frequency = (
            cfg.observation.frequency_mhz if channel is None else float(out_freqs_mhz[channel])
        )
        if run.array.instrument == "LOW":
            chan_sefd = station_sefds(run.array, frequency, df_out_mhz, run.low_model)
        else:
            raw_arr = get_array(run.array.name, run.array.telescope_version)
            band_ref = station_sefds(
                raw_arr, cfg.observation.frequency_mhz, run.grid.bandwidth_mhz, run.low_model
            )
            chan_ref = station_sefds(raw_arr, frequency, df_out_mhz, run.low_model)
            scale = float(chan_ref.value[0] / band_ref.value[0])
            chan_sefd = run.sefd.model_copy(update={"value": run.sefd.value * scale})
        channel_rms = weights.penalty * sigma_natural_jy(
            chan_sefd,
            run.on_source_time_s,
            df_out_mhz * 1e6,
            cfg.noise_injection.eta_c,
        )
    return natural, continuum, channel_rms


def compute_uv_detail(config: ObservationInput, **resolve_options) -> UVSamples:
    """Return display uv samples in wavelengths, ordered by dump, sub-band and baseline."""
    return compute_uv_samples(_resolve(config, resolve_options))


def compute_psf_detail(
    config: ObservationInput,
    tag=None,
    *,
    gridding: Gridding = "kaiser_bessel",
    exact=False,
    **resolve_options,
) -> PSFDetail:
    """Return the unit-peak beam, fitted ellipse, principal-axis cuts and weight histogram."""
    return _details(config, tag, gridding, exact, resolve_options)[3]


def estimate_observation(
    config: ObservationInput,
    tag=None,
    *,
    gridding: Gridding = "kaiser_bessel",
    exact=False,
    min_el_deg=None,
    channel=None,
    precomputed=None,
    effective_beam=None,
    **resolve_options,
) -> ObservationEstimate:
    """Estimate the selected imaging pass (the first pass by default).

    ``min_el_deg`` is a resolution option (the elevation limit of the estimates); a
    ``ResolvedRun`` already carries it.
    """
    if min_el_deg is not None:
        if isinstance(config, ResolvedRun):
            if float(min_el_deg) != config.min_el_deg:
                raise ValueError(
                    f"min_el_deg={min_el_deg:g} differs from the run's "
                    f"{config.min_el_deg:g}; apply it when constructing the ResolvedRun"
                )
        else:
            resolve_options = {**resolve_options, "min_el_deg": min_el_deg}
    run, tag, wt, psf = _details(config, tag, gridding, exact, resolve_options, precomputed)
    nat, cont, chan = _sensitivity(run, wt, channel, tag=tag)
    obs = run.config.observation
    f = obs.frequency_mhz
    primary = effective_beam or resolve_primary_beam(run, weights=wt)
    f_hz = f * 1e6
    pb = primary.fwhm_deg(f_hz)
    pflags = pass_imaging_flags(run, tag)
    pb_cutoff = pflags.pb_limit if pflags.pb_limit is not None else DEFAULT_PB_CUTOFF
    extrapolated = primary.is_extrapolated(run.channel_frequencies_mhz * 1e6)
    track = compute_elevation_track(
        run.array.lat_deg,
        run.center.dec.deg,
        obs.observation_time_s,
        run.track_mode,
        run.min_el_deg,
        ha_start_rad=run.hour_angle_start_rad,
    )
    run_checks = run.checks
    if run.models and primary.beam_model == "physical":
        # Resolution can validate without an imaging pass. Replace its half-power
        # checks with the checks for this pass's effective beam.
        run_checks = tuple(c for c in run_checks if c.code != "model_beyond_half_power") + tuple(
            c for c in model_validation_checks(run, primary) if c.code == "model_beyond_half_power"
        )
    # SKASim's sampling check uses λ/Bmax. Add what the beam of this pass gives, and keep it as
    # a note when that beam is well sampled.
    geometry = run.geometries[tag]
    fitted = psf.min_arcsec / geometry.effective_cell_size_arcsec
    run_checks = tuple(
        c.model_copy(
            update={
                "message": f"{c.message} The beam fitted with this weighting spans "
                f"{fitted:.1f} px.",
                "severity": CheckSeverity.INFO
                if geometry.pixels_per_beam < 3 <= fitted
                else c.severity,
            }
        )
        if c.code == "image_geometry" and c.message.startswith(f"[{tag}] ")
        else c
        for c in run_checks
    )
    # The run carries the elevation diagnostics (low_elevation, never_rises, ...).
    checks = [*run_checks, *fidelity_checks(run, tag)]
    if extrapolated:
        checks.append(
            DiagnosticCheck(
                severity="warning",
                code="primary_beam_extrapolation",
                source="Planner",
                message="The observed band extends outside the frequency range covered by "
                "the physical primary-beam model.",
            )
        )
    if wt.shadow_fraction > 0.001:
        checks.append(
            DiagnosticCheck(
                severity="warning",
                code="shadowing",
                source="Planner",
                message=f"{wt.shadow_fraction:.2%} of natural weight has projected spacing "
                "below one dish or station diameter.",
            )
        )
    eff_drop = wt.density.effective_dropped_fraction
    if eff_drop > 0.05:
        checks.append(
            DiagnosticCheck(
                severity="warning",
                code="nyquist_dropped_visibilities",
                source="Planner",
                message=f"{eff_drop:.1%} of natural weight lies beyond the "
                "image pixel Nyquist limit (1 / 2 cell) and is dropped by the imager, "
                "increasing thermal noise; reduce cell_size_arcsec or increase pixels.",
            )
        )
    # Smearing depends on the beam, so only the edge of the pass being estimated is reported.
    radii = {
        "primary_beam_half_power": pb * 1800,
        f"image_edge_{tag}": run.geometries[tag].effective_fov_deg * 1800,
    }
    beam = np.sqrt(psf.maj_arcsec * psf.min_arcsec)
    eff_dump_s = effective_dump_time_s(run)
    smear = {
        k: (
            float(smearing(r, beam, run.grid.channel_width_mhz, f, dump_s=eff_dump_s)[0]),
            headline_time_smearing(run, wt, r, psf.maj_arcsec, psf.min_arcsec, psf.pa_deg),
        )
        for k, r in radii.items()
    }
    places = ("At the primary-beam half-power radius", f'At the edge of image "{tag}"')
    for place, (bw_peak, time_peak) in zip(places, smear.values(), strict=True):
        if min(bw_peak, time_peak) < 0.95:
            checks.append(
                DiagnosticCheck(
                    severity="warning",
                    code="smearing",
                    source="Planner",
                    message=f"{place}, bandwidth and time averaging keep {bw_peak:.1%} and "
                    f"{time_peak:.1%} of the peak of a point source, respectively.",
                )
            )
    models = tuple(
        model_detectability(m, run, tag, psf, wt.las_arcsec, cont, chan, effective_beam=primary)
        for m in run.models
    )
    image_rms = chan if run.spectral_modes[tag] == "cube" else cont
    checks.extend(outside_source_check(run, tag, image_rms, effective_beam=primary))
    images = any(m.kind != "component_sky_model" for m in run.models) or any(
        m.type != "component_sky_model" for m in run.config.models
    )
    size = ms_size_bytes(len(wt.density.natural), run.n_timesteps, run.grid.n_channels, images)
    provenance = Provenance.ESTIMATE
    if cont is None:
        provenance = Provenance.FULL_SIM_NEEDED
    elif cont == 0:
        provenance = Provenance.SKASIM_RULE
    elif (
        run.sefd
        and run.sefd.provenance == Provenance.PLACEHOLDER
        and run.config.noise_rms_start is None
    ):
        provenance = Provenance.PLACEHOLDER
    return ObservationEstimate(
        tag,
        psf.maj_arcsec,
        psf.min_arcsec,
        psf.pa_deg,
        psf.max_sidelobe,
        wt.penalty,
        nat,
        cont,
        chan,
        None
        if cont is None
        else brightness_temp_k(
            chan if run.spectral_modes[tag] == "cube" else cont,
            f * 1e6,
            psf.maj_arcsec,
            psf.min_arcsec,
        ),
        pb,
        wt.las_arcsec,
        wt.shadow_fraction,
        size,
        run.n_timesteps,
        run.n_timesteps_up,
        run.on_source_time_s,
        run.min_el_deg,
        wt.density.n_timesteps,
        psf.n_timesteps,
        wt.density.super_weight,
        wt.density.dropped_fraction,
        track,
        smear,
        models,
        tuple(checks),
        provenance,
        pb_provenance=primary.provenance,
        pb_model_citations=primary.citations,
        pb_axes_deg=primary.fwhm_axes_deg(f_hz) if primary.projection == "planar" else None,
        pb_cutoff=pb_cutoff,
        pb_cutoff_radius_deg=primary.radius_at_power_deg(pb_cutoff, f_hz),
        class_weights={"/".join(pair): weight for pair, weight in primary.class_weights.items()},
        pb_extrapolated=extrapolated,
    )


def render_preview(
    config: ObservationInput,
    tag=None,
    *,
    gridding: Gridding = "kaiser_bessel",
    exact=False,
    legacy_half_channel_offset=False,
    low_model="braun2019_anchored",
    beam_model: BeamModel = "physical",
    track_mode="centred",
    dump_time_s=DUMP_TIME_S,
    models=None,
    base_dir=".",
    **view_options,
) -> SkyPreview:
    """Render a float32 sky image. View offsets are SIN offsets in degrees.

    Resolution keywords (legacy_half_channel_offset, low_model, beam_model,
    track_mode, dump_time_s, models and base_dir) apply to an unresolved config.
    A ResolvedRun already supplies these settings.
    """
    options = (
        {}
        if isinstance(config, ResolvedRun)
        else dict(
            legacy_half_channel_offset=legacy_half_channel_offset,
            low_model=low_model,
            beam_model=beam_model,
            track_mode=track_mode,
            dump_time_s=dump_time_s,
            models=models or (),
            base_dir=base_dir,
        )
    )
    run, tag, wt, psf = _details(config, tag, gridding, exact, options)
    _, rms, channel_rms = _sensitivity(run, wt, view_options.get("channel"), tag=tag)
    return render_sky_preview(
        run,
        tag,
        psf,
        wt,
        rms,
        exact=exact,
        gridding=gridding,
        channel_rms_jy=channel_rms,
        models=models
        if isinstance(config, ResolvedRun) or models is not None and not run.models
        else None,
        **view_options,
    )
