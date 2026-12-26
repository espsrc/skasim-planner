"""Standalone observation summary and planner session export/import."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from . import __version__
from .estimate import ObservationEstimate
from .provenance import Provenance
from .skasim_adapter import ResolvedRun

SESSION_FORMAT_VERSION = 2
#: Session versions the importer reads. Version 1 holds only the plan state and station flags.
SUPPORTED_SESSION_VERSIONS = (1, 2)
#: Most sky-model entries a session file may list (the planner rebuilds each one on import).
MAX_SESSION_SKY_MODELS = 256


def _fmt_rms(val: float | None) -> str:
    """Image noise per beam. A plan without thermal noise has no sensitivity to report."""
    if val is None:
        return "Requires OSKAR simulation"
    return f"{_fmt_jy(val)}/beam" if val else "None (no thermal noise in this plan)"


def _fmt_jy(val: float) -> str:
    if val < 1e-6:
        return f"{val * 1e9:.3g} nJy"
    if val < 1e-3:
        return f"{val * 1e6:.3g} µJy"
    if val < 1.0:
        return f"{val * 1e3:.3g} mJy"
    return f"{val:.4g} Jy"


def _fmt_angle_arcsec(arcsec: float) -> str:
    if arcsec >= 3600:
        return f"{arcsec / 3600:.3g}°"
    if arcsec >= 60:
        return f"{arcsec / 60:.3g}′"
    return f"{arcsec:.3g}″"


def _fmt_bytes(nbytes: int) -> str:
    if nbytes >= 1e12:
        return f"{nbytes / 1e12:.3g} TB"
    if nbytes >= 1e9:
        return f"{nbytes / 1e9:.3g} GB"
    if nbytes >= 1e6:
        return f"{nbytes / 1e6:.3g} MB"
    return f"{nbytes / 1e3:.3g} KB"


def build_summary_dict(
    run: ResolvedRun,
    est: ObservationEstimate,
    *,
    title: str = "SKA Observation Plan",
    exact: bool = False,
    gridding: str = "kaiser_bessel",
) -> dict[str, Any]:
    """Build a structured JSON-serialisable observation summary with provenance."""
    obs = run.config.observation
    geo = run.geometries[est.tag]
    return {
        "title": title,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "planner_version": __version__,
        "telescope": {
            "name": run.array.name,
            "label": run.array.label,
            "instrument": run.array.instrument,
            "n_stations": run.array.n_stations,
            "bmin_m": run.array.bmin_m,
            "bmax_m": run.array.bmax_m,
            "provenance": Provenance.SKASIM_RULE.value,
        },
        "observation": {
            "center_ra_deg": round(float(run.center.ra.deg), 6),
            "center_dec_deg": round(float(run.center.dec.deg), 6),
            "frequency_mhz": obs.frequency_mhz,
            "bandwidth_mhz": run.grid.bandwidth_mhz,
            "n_channels": run.grid.n_channels,
            "channel_width_mhz": run.grid.channel_width_mhz,
            "duration_s": obs.observation_time_s,
            "dump_time_s": run.dump_time_s,
            "n_timesteps": run.n_timesteps,
            "track_mode": run.track_mode,
            "provenance": Provenance.SKASIM_RULE.value,
        },
        "active_pass": {
            "tag": est.tag,
            "spectral_mode": run.spectral_modes[est.tag],
            "fov_deg": geo.effective_fov_deg,
            "pixels": geo.effective_pixels,
            "cell_arcsec": geo.effective_cell_size_arcsec,
            "exact_dumps": exact,
            "gridding": gridding,
        },
        "kpis": {
            "continuum_rms_jy": {
                "value": est.continuum_rms_jy,
                "unit": "Jy/beam",
                "provenance": est.sensitivity_provenance.value,
            },
            "channel_rms_jy": {
                "value": est.channel_rms_jy,
                "unit": "Jy/beam",
                "provenance": est.sensitivity_provenance.value,
            },
            "natural_rms_jy": {
                "value": est.natural_rms_jy,
                "unit": "Jy/beam",
                "provenance": est.sensitivity_provenance.value,
            },
            "weighting_factor": {
                "value": est.weighting_factor,
                "unit": None,
                "provenance": Provenance.ESTIMATE.value,
            },
            "psf": {
                "maj_arcsec": est.maj_arcsec,
                "min_arcsec": est.min_arcsec,
                "pa_deg": est.pa_deg,
                "max_sidelobe": est.max_sidelobe,
                "provenance": Provenance.ESTIMATE.value,
            },
            "brightness_temp_k": {
                "value": est.brightness_temp_k,
                "unit": "K",
                "provenance": est.sensitivity_provenance.value,
            },
            "primary_beam_fwhm_deg": {
                "value": est.pb_fwhm_deg,
                "unit": "deg",
                "provenance": est.pb_provenance.value,
            },
            "las_arcsec": {
                "value": est.las_arcsec,
                "unit": "arcsec",
                "provenance": Provenance.ESTIMATE.value,
            },
            "shadow_fraction": {
                "value": est.shadow_fraction,
                "unit": None,
                "provenance": Provenance.ESTIMATE.value,
            },
            "ms_size_bytes": {
                "value": est.ms_size_bytes,
                "unit": "bytes",
                "provenance": Provenance.ESTIMATE.value,
            },
        },
        "track": {
            "transit_elevation_deg": est.track.transit_deg,
            "fraction_below_limit": est.track.fraction_below_limit,
            "min_elevation_deg": est.min_el_deg,
            "on_source_time_s": est.on_source_time_s,
            "n_timesteps_up": est.n_timesteps_up,
            "provenance": Provenance.ESTIMATE.value,
        },
        "sefd": None
        if run.sefd is None
        else {
            "band": run.sefd.band.id,
            "median_jy": float(run.sefd.value[run.sefd.value < 1e11].mean())
            if (run.sefd.value < 1e11).any() and len(run.sefd.value) <= 2
            else float(
                sorted(run.sefd.value[run.sefd.value < 1e11])[
                    len(run.sefd.value[run.sefd.value < 1e11]) // 2
                ]
            )
            if (run.sefd.value < 1e11).any()
            else float(run.sefd.value[0]),
            "source": run.sefd.source,
            "note": run.sefd.note,
            "assumptions": run.sefd.assumptions,
            "citations": list(run.sefd.citations),
            "skasim_file": run.sefd.skasim_file,
            "provenance": run.sefd.provenance.value,
        },
        "smearing": {
            loc: {"bandwidth_peak": float(bw), "time_peak": float(tm)}
            for loc, (bw, tm) in est.smearing.items()
        },
        "detectability": [
            {
                "name": d.name,
                "apparent_flux_jy": float(d.apparent_flux_jy),
                "peak_jy_per_beam": float(d.peak_jy_per_beam),
                "peak_snr": None if d.peak_snr is None else float(d.peak_snr),
                "above_5sigma": d.above_5sigma,
                "larger_than_las": bool(d.larger_than_las),
            }
            for d in est.detectability
        ],
        "checks": [
            {
                "severity": str(c.severity.value if hasattr(c.severity, "value") else c.severity),
                "source": c.source,
                "code": c.code,
                "field": c.field,
                "message": c.message,
            }
            for c in est.checks
        ],
    }


def render_summary_markdown(
    run: ResolvedRun,
    est: ObservationEstimate,
    *,
    title: str = "SKA Observation Plan",
    exact: bool = False,
    gridding: str = "kaiser_bessel",
) -> str:
    """Render a concise human-readable Markdown observation report."""
    s = build_summary_dict(run, est, title=title, exact=exact, gridding=gridding)
    obs = s["observation"]
    tel = s["telescope"]
    ap = s["active_pass"]
    kpi = s["kpis"]
    t_b = est.brightness_temp_k
    temperature = f"{t_b:.3g} K" if t_b else _fmt_rms(t_b)
    provenance_label = {
        Provenance.SKASIM_RULE: "SKASim rule",
        Provenance.ESTIMATE: "Estimate",
        Provenance.PLACEHOLDER: "Placeholder",
        Provenance.FULL_SIM_NEEDED: "Full simulation needed",
    }
    pb_provenance = provenance_label[est.pb_provenance]
    sensitivity_provenance = provenance_label[est.sensitivity_provenance]
    temperature_provenance = provenance_label[kpi["brightness_temp_k"]["provenance"]]
    lines = [
        f"# {title}",
        "",
        f"*Generated by `skasim-planner` v{__version__} ({s['generated_at_utc']})*",
        "",
        "## Observation Setup",
        "",
        "| Parameter | Value | Provenance |",
        "|---|---|---|",
        f"| Telescope | {tel['name']} ({tel['n_stations']} stations, "
        f"B_max = {tel['bmax_m'] / 1000:.2f} km) | SKASim rule |",
        f"| Phase centre | RA {obs['center_ra_deg']:.5f}°, Dec {obs['center_dec_deg']:.5f}° "
        "| SKASim rule |",
        f"| Spectral grid | {obs['frequency_mhz']:g} MHz, BW {obs['bandwidth_mhz']:g} MHz, "
        f"{obs['n_channels']} ch × {obs['channel_width_mhz'] * 1000:g} kHz | SKASim rule |",
        f"| Integration | {obs['duration_s']} s ({obs['duration_s'] / 3600:.2f} h, "
        f"dump {obs['dump_time_s']:g} s, {obs['n_timesteps']} dumps, "
        f"track: {obs['track_mode']}) | SKASim rule |",
        f"| Active imaging pass | `{ap['tag']}` ({ap['spectral_mode']}, "
        f"FoV {ap['fov_deg']:.4g}°, {ap['pixels']} px, cell {ap['cell_arcsec']:.3g}″) "
        "| SKASim rule |",
        "",
        "## Key Performance Estimates",
        "",
        "| Metric | Value | Provenance |",
        "|---|---|---|",
        f"| Continuum rms | {_fmt_rms(kpi['continuum_rms_jy']['value'])} | "
        f"{sensitivity_provenance} |",
        f"| Channel rms | {_fmt_rms(kpi['channel_rms_jy']['value'])} | {sensitivity_provenance} |",
        f"| Natural rms | {_fmt_rms(kpi['natural_rms_jy']['value'])} "
        f"(weighting ×{kpi['weighting_factor']['value']:.2f}) | "
        f"{sensitivity_provenance} |",
        f"| Synthesised PSF | {est.maj_arcsec:.2f}″ × {est.min_arcsec:.2f}″ "
        f"(PA {est.pa_deg:.1f}°) | Estimate |",
        f"| Brightness temp. rms | {temperature} | {temperature_provenance} |",
        f"| Primary beam FWHM | {_fmt_angle_arcsec(est.pb_fwhm_deg * 3600)} | {pb_provenance} |",
        f"| Largest angular scale | {_fmt_angle_arcsec(est.las_arcsec)} | Estimate |",
        f"| Transit elevation | {est.track.transit_deg:.1f}° "
        f"({est.track.fraction_below_limit:.1%} below the {est.min_el_deg:g}° limit) "
        "| Estimate |",
        f"| On-source time above {est.min_el_deg:g}° | "
        f"{est.on_source_time_s / 3600:.3g} h ({est.n_timesteps_up} of "
        f"{est.n_timesteps} dumps; noise, uv coverage and PSF use only these) | Estimate |",
        f"| Shadowed weight | {est.shadow_fraction:.2%} | Estimate |",
        f"| Estimated MS size | {_fmt_bytes(est.ms_size_bytes)} | Estimate |",
    ]
    if s["sefd"]:
        sefd = s["sefd"]
        lines += [
            "",
            "## SEFD & Sensitivity Provenance",
            "",
            f"- **Band:** `{sefd['band']}`",
            f"- **Source:** {sefd['source']}",
            f"- **Note:** {sefd['note']}",
        ]
        if sefd.get("assumptions"):
            lines.append(f"- **Assumptions & caveats:** {sefd['assumptions']}")
        if sefd.get("citations"):
            lines.append("- **References:**")
            for cit in sefd["citations"]:
                doi_part = f" (DOI: `{cit['doi']}`)" if cit.get("doi") else ""
                url_part = f" — {cit['url']}" if cit.get("url") else ""
                lines.append(f"  - {cit['text']}{doi_part}{url_part}")
    if s["smearing"]:
        lines += [
            "",
            "## Smearing Peak Retention",
            "",
            "| Location | Bandwidth | Time |",
            "|---|---|---|",
        ]
        for loc, vals in s["smearing"].items():
            lines.append(f"| {loc} | {vals['bandwidth_peak']:.1%} | {vals['time_peak']:.1%} |")
    if s["detectability"]:
        lines += [
            "",
            "## Sky Model Detectability",
            "",
            "| Model | Apparent flux | Peak | Peak S/N | LAS flag |",
            "|---|---|---|---|---|",
        ]
        for item in s["detectability"]:
            snr = "—" if item["peak_snr"] is None else f"{item['peak_snr']:.1f}σ"
            las_flag = "Larger than LAS" if item["larger_than_las"] else "OK"
            lines.append(
                f"| {item['name']} | {_fmt_jy(item['apparent_flux_jy'])} | "
                f"{_fmt_jy(item['peak_jy_per_beam'])}/beam | {snr} | {las_flag} |"
            )
    if s["checks"]:
        lines += ["", "## Diagnostic Checks", ""]
        for chk in s["checks"]:
            lines.append(f"- **[{chk['severity'].upper()}]** ({chk['source']}): {chk['message']}")
    lines.append("")
    return "\n".join(lines)


#: Deepest JSON nesting a planner session may use (real files stay below ~10).
MAX_SESSION_JSON_DEPTH = 64


def _check_json_depth(value: Any, limit: int = MAX_SESSION_JSON_DEPTH) -> None:
    """Raise ``ValueError`` when ``value`` nests lists/dicts deeper than ``limit`` (iterative)."""
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, dict):
            children = item.values()
        elif isinstance(item, list):
            children = item
        else:
            continue
        if depth > limit:
            raise ValueError(f"Invalid JSON: nested too deeply (more than {limit} levels).")
        stack.extend((child, depth + 1) for child in children)


def serialize_planner_session(
    state: dict[str, Any],
    ui: dict[str, Any] | None = None,
    sky_models: list[dict[str, Any]] | None = None,
) -> str:
    """Wrap frontend/planner state in a versioned JSON envelope.

    Version 2 adds ``ui`` (display and view settings) and ``sky_models`` (how to rebuild the
    session's sky models: demos, builder catalogues, the background recipe, and references to
    uploaded or server-path models). The planner frontend owns their detailed schema.
    """
    _check_json_depth([state, ui, sky_models])
    payload = {
        "format": "skasim-planner-session",
        "format_version": SESSION_FORMAT_VERSION,
        "planner_version": __version__,
        "saved_at_utc": datetime.now(UTC).isoformat(),
        "state": state,
        "ui": ui if ui is not None else {},
        "sky_models": sky_models if sky_models is not None else [],
    }
    return json.dumps(payload, indent=2)


def deserialize_planner_session(raw: str | bytes) -> dict[str, Any]:
    """Validate and unwrap a saved planner session JSON document (version 1 or 2).

    Returns ``{"format_version", "state", "ui", "sky_models"}``. Missing or malformed optional
    parts become empty defaults; ``sky_models`` is ``None`` for version 1 files, which never
    listed models (the importer then keeps the current ones).
    """
    try:
        data = json.loads(raw)
    except RecursionError as exc:
        raise ValueError("Invalid JSON: nested too deeply.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc.msg} (line {exc.lineno}).") from exc
    _check_json_depth(data)
    if not isinstance(data, dict) or data.get("format") != "skasim-planner-session":
        raise ValueError("Not a valid skasim-planner session file.")
    version = data.get("format_version")
    if isinstance(version, bool) or version not in SUPPORTED_SESSION_VERSIONS:
        raise ValueError(f"Unsupported planner session version: {version!r}")
    state = data.get("state")
    if not isinstance(state, dict):
        raise ValueError("Planner session is missing a valid 'state' object.")
    ui = data.get("ui") if version >= 2 else None
    sky_models: list[dict[str, Any]] | None = None
    if version >= 2:
        raw_models = data.get("sky_models")
        sky_models = (
            [m for m in raw_models if isinstance(m, dict)] if isinstance(raw_models, list) else []
        )
        if len(sky_models) > MAX_SESSION_SKY_MODELS:
            raise ValueError(
                f"Planner session lists {len(sky_models)} sky models "
                f"(at most {MAX_SESSION_SKY_MODELS})."
            )
    return {
        "format_version": int(version),
        "state": state,
        "ui": ui if isinstance(ui, dict) else {},
        "sky_models": sky_models,
    }
