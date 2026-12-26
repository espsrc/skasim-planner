"""FastAPI route definitions for skasim-planner."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import tempfile
import threading
import time
import zipfile
from collections import OrderedDict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Annotated, Any
from urllib.parse import urlparse
from weakref import WeakKeyDictionary

import numpy as np
from astropy.coordinates import SkyCoord
from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from .. import __version__
from ..cancel import Cancelled, cancellable
from ..errors import error_text
from ..estimate import (
    _sensitivity,
    estimate_observation,
)
from ..estimate.calerrors import CalibrationErrors
from ..estimate.preview import preview_beam_profile, render_sky_preview, render_sky_preview_fits
from ..estimate.primary_beam import (
    DEFAULT_PB_CUTOFF,
    resolve_primary_beam,
    station_beams_for_array,
)
from ..estimate.psf import PSFDetail, compute_psf, display_psf_patch
from ..estimate.sensitivity import (
    effective_cube_channels,
    output_channel_frequencies_mhz,
    solve_time_for_rms,
)
from ..estimate.smearing import apparent_spectrum
from ..estimate.uv import UVSamples, compute_uv_samples
from ..estimate.weighting import Weights, compute_weights, weighting_key
from ..export import (
    build_summary_dict,
    deserialize_planner_session,
    render_summary_markdown,
    serialize_planner_session,
)
from ..flags import extra_from_import, parse_extra, pass_imaging_flags
from ..models import (
    SkyModelDescriptor,
    footprint_radius_deg,
    generate_background_catalogue,
    model_intrinsic_geometry,
)
from ..models.loaders import cube_misses_band
from ..models.writers import model_fits_bytes
from ..presets import CHW, CONT, LINEF, TARGETS, ZOOMW, resolve_target_name
from ..projection import off_deg, wcs_pixel_to_icrs_deg
from ..provenance import CheckSeverity, DiagnosticCheck, Provenance
from ..registry import (
    BANDS,
    array_configurations,
    get_array,
    has_literature_sefd,
    list_telescopes,
)
from ..skasim_adapter import (
    DUMP_TIME_S,
    ComponentSkyModelEntry,
    ResolvedRun,
    SimConfig,
    StaticStokesMapsModelEntry,
    _config_center,
    export_skasim_config,
    generated_sefd_json,
    generated_sefd_name,
    import_skasim_config,
    observation_time_for_on_source,
    resolve_grid,
    resolve_run,
    sefd_file_source,
)
from ..wsclean import wsclean_commands_payload
from .schemas import (
    MAX_DUMP_TIME_S,
    BackgroundSourcesRequest,
    ConfigBundleRequest,
    ConfigExportRequest,
    ConfigImportRequest,
    DemoLoadRequest,
    InlineBuilderRequest,
    LocalModelRequest,
    ModelMoveRequest,
    ModelToggleRequest,
    ObservationRequest,
    PreviewRequest,
    SEFDRequest,
    SessionExportRequest,
    SessionImportRequest,
    SolveTimeRequest,
    SummaryExportRequest,
)
from .session import SessionLimitError, SessionStore, StoredModel


@contextmanager
def model_load_errors(name: str) -> Iterator[None]:
    """Answer a sky model that cannot be loaded with an HTTP error that names the file."""

    def error(status: int, exc: Exception) -> HTTPException:
        text = error_text(exc)
        return HTTPException(status, text if name in text else f"{name}: {text}")

    try:
        yield
    except SessionLimitError as exc:
        raise error(413, exc) from exc
    except KeyError as exc:  # the model to attach a companion map to
        raise error(404, exc) from exc
    except PermissionError as exc:
        raise error(403, exc) from exc
    except FileNotFoundError as exc:
        raise error(404, exc) from exc
    except (ValueError, OSError) as exc:
        raise error(400, exc) from exc


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "[::1]", "localhost", "testserver", "testclient"})


def _host_without_port(raw_host: str) -> str:
    host = raw_host.strip().lower()
    if not host:
        return ""
    if host.startswith("["):
        end = host.find("]")
        return host[: end + 1] if end > 0 else host
    if host.count(":") == 1:
        return host.split(":", 1)[0]
    return host


def _is_trusted_loopback_request(request: Request) -> bool:
    client_host = (request.client.host if request.client else "").strip().lower()
    if client_host and client_host not in _LOOPBACK_HOSTS:
        return False
    if request.headers.get("x-forwarded-for") or request.headers.get("forwarded"):
        return False
    host_hdr = _host_without_port(request.headers.get("host", ""))
    if host_hdr and host_hdr not in _LOOPBACK_HOSTS:
        return False
    if request.headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
        return False
    origin = request.headers.get("origin")
    if origin is not None:
        parsed_host = (urlparse(origin).hostname or "").strip().lower()
        if parsed_host not in _LOOPBACK_HOSTS:
            return False
    return True


def _verify_local_request(request: Request, store: SessionStore) -> None:
    if not store.allow_local_paths:
        raise HTTPException(
            status_code=403,
            detail="Local filesystem path loading is disabled outside localhost mode.",
        )
    if not _is_trusted_loopback_request(request):
        raise HTTPException(
            status_code=403,
            detail=(
                "Local filesystem access requires a direct loopback request "
                "(rejected forwarded, non-loopback Host, or cross-origin headers)."
            ),
        )


def _verify_mutation_origin(request: Request, store: SessionStore) -> None:
    if request.headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
        raise HTTPException(status_code=403, detail="Cross-site mutating requests are blocked.")
    if store.allow_local_paths:
        origin = request.headers.get("origin")
        if origin is not None:
            parsed_host = (urlparse(origin).hostname or "").strip().lower()
            if parsed_host not in _LOOPBACK_HOSTS:
                raise HTTPException(
                    status_code=403, detail="Cross-origin request to localhost server blocked."
                )


def _bundle_bytes(path: Path | SkyModelDescriptor | str) -> int | None:
    """Size of a model file or CASA image directory (None when gone); FITS size for a demo."""
    if isinstance(path, str):
        return len(path.encode())
    if isinstance(path, SkyModelDescriptor):
        nbytes = 0 if path.data is None else int(np.asarray(path.data).size) * 4
        return (nbytes // 2880 + 2) * 2880  # header block + padded data
    try:
        if path.is_dir():
            return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return path.stat().st_size
    except OSError:
        return None


def _store(request: Request) -> SessionStore:
    return request.app.state.session_store


_PSF_CACHE_LOCK = threading.Lock()
_PSF_CACHE: OrderedDict[tuple[Any, ...], tuple[UVSamples, Weights, PSFDetail]] = OrderedDict()
_PSF_INFLIGHT: dict[tuple[Any, ...], threading.Lock] = {}
_PSF_CACHE_MAX = 16

_UV_CACHE_LOCK = threading.Lock()
_UV_CACHE: OrderedDict[tuple[Any, ...], tuple[UVSamples, float, float]] = OrderedDict()
_UV_CACHE_MAX = 16

_PREVIEW_GRIDS: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
_PREVIEW_GRIDS_BYTES = 0
# Byte-bounded cache: preview grids plus the larger sidelobe grids of the CLEAN residual layer.
_PREVIEW_GRIDS_MAX_BYTES = 192 * 1024 * 1024
_PREVIEW_INFLIGHT: dict[tuple[Any, ...], threading.Lock] = {}
_PREVIEW_GRID_LOCK = threading.Lock()

_FOOTPRINT_CACHE_LOCK = threading.Lock()
_FOOTPRINT_CACHE: WeakKeyDictionary[
    SkyModelDescriptor, dict[tuple[float, float], dict[str, Any] | None]
] = WeakKeyDictionary()
_SPECTRUM_CACHE_LOCK = threading.Lock()
_SPECTRUM_CACHE: WeakKeyDictionary[SkyModelDescriptor, dict[tuple[Any, ...], list[float]]] = (
    WeakKeyDictionary()
)


def _grid_tuple_bytes(built: Any) -> int:
    """Approximate size of a cached preview grid: a bare array or a tuple holding arrays."""
    total = 256
    if isinstance(built, np.ndarray):
        total += int(built.nbytes)
    elif isinstance(built, tuple):
        for item in built:
            if isinstance(item, np.ndarray):
                total += int(item.nbytes)
    return total


def _smearing_meta(smear: Any) -> dict[str, Any] | None:
    if smear is None:
        return None
    return {
        "min_retention": float(smear.min_retention),
        "bw_min_retention": float(smear.bw_min_retention),
        "time_min_retention": float(smear.time_min_retention),
        "channel_width_mhz": float(smear.channel_width_mhz),
        "dump_time_s": float(smear.dump_time_s),
        "max_smear_arcsec": float(smear.max_smear_arcsec),
    }


def _residual_meta(layer: Any) -> dict[str, Any] | None:
    """Summary of the full-sky dirty-beam layer for the preview header (None when not drawn).

    The restored view carries it only with CLEAN residuals on. The dirty view always renders
    the whole sky through this layer, so it always reports it, whatever the switch: the same
    numbers either way (`limited_by` "dirty view"), which keeps the outside/dropped source
    bookkeeping available. There the layer is the whole dirty image rather than something added
    to it, so its rms and peak are null (they would otherwise inflate the reference sigma).
    """
    if layer is None:
        return None

    def num(value: float) -> float | None:
        return float(value) if np.isfinite(value) else None

    img = np.asarray(layer.image, dtype=np.float64)
    depth = layer.depth
    whole = depth.limited_by == "dirty view"
    disp_rms = None if whole else (num(float(img.std())) if img.size else 0.0)
    rms_scale = float(getattr(layer, "rms_scale", 1.0))
    full_rms = None if disp_rms is None else num(disp_rms * rms_scale)
    return {
        "threshold_jy": num(depth.threshold_jy),
        "limited_by": depth.limited_by,
        "niter": int(depth.niter),
        "sigma_jy": num(depth.sigma_jy),
        "outside_count": int(layer.outside_count),
        "outside_flux_jy": num(layer.outside_flux_jy),
        "brightest_outside_jy": num(layer.brightest_outside_jy),
        "dropped_count": int(layer.dropped_count),
        "dropped_flux_jy": num(layer.dropped_flux_jy),
        "layer_rms_jy": full_rms,
        "layer_rms_display_jy": disp_rms,
        "layer_peak_jy": None if whole else num(float(np.abs(img).max())) if img.size else 0.0,
        "levels": int(layer.levels),
        "multiscale": bool(layer.multiscale),
        "auto_mask": num(depth.auto_mask),
        "auto_mask_unmodelled": bool(depth.auto_mask_unmodelled),
        "defaults_provenance": depth.defaults_provenance.value,
        "uncleaned_fraction": num(layer.uncleaned_fraction),
    }


def _natural_rms_formula(config: SimConfig) -> str:
    """How the natural-weighting rms follows from the plan's noise settings."""
    if config.noise_rms_start is not None:
        return "rms(noise per visibility) / sqrt(2 * N_baselines * N_dumps * N_channels)"
    if config.noise_injection.enabled:
        return "1 / (2 * eta_c * sqrt(T * BW * sum(1/(SEFD_i * SEFD_j))))"
    return "Set by the OSKAR telescope model" if config.rms else "No thermal noise in this plan"


def _image_sigma_jy(
    run: ResolvedRun,
    view: str,
    channel: int | None,
    cont_rms: float | None,
    chan_rms: float | None,
    tag: str | None = None,
) -> float:
    """Thermal rms of the full-resolution image the preview stands for, Jy/beam.

    Independent of zoom and of the preview's display pixel size (unlike the measured
    `sigma_jy` of the pixel-averaged view), so a colour scale anchored to it stays put when
    zooming. Mirrors the noise level `render_sky_preview` injects: the channel rms when one
    channel is shown, otherwise the continuum (band) rms. 0 when the plan simulates no noise
    and for the model/apparent views, which are in Jy/pixel and carry no noise.
    """
    if view not in ("restored", "dirty") or not cont_rms:
        return 0.0
    if channel is not None:
        n_out = effective_cube_channels(run, tag)
        rms = chan_rms if chan_rms is not None else cont_rms * np.sqrt(n_out)
    else:
        rms = cont_rms
    rms = float(rms)
    return rms if np.isfinite(rms) and rms > 0 else 0.0


def _cached_preview_grid(geometry, sampling, build):
    global _PREVIEW_GRIDS_BYTES
    key = (geometry, sampling)
    with _PREVIEW_GRID_LOCK:
        hit = _PREVIEW_GRIDS.get(key)
        if hit is not None:
            _PREVIEW_GRIDS.move_to_end(key)
            return hit[0]
        key_lock = _PREVIEW_INFLIGHT.setdefault(key, threading.Lock())
    with key_lock:
        with _PREVIEW_GRID_LOCK:
            hit = _PREVIEW_GRIDS.get(key)
            if hit is not None:
                _PREVIEW_GRIDS.move_to_end(key)
                return hit[0]
        try:
            built = build()
        except BaseException:
            with _PREVIEW_GRID_LOCK:
                _PREVIEW_INFLIGHT.pop(key, None)
            raise
        nbytes = _grid_tuple_bytes(built)
        with _PREVIEW_GRID_LOCK:
            _PREVIEW_INFLIGHT.pop(key, None)
            old = _PREVIEW_GRIDS.pop(key, None)
            if old is not None:
                _PREVIEW_GRIDS_BYTES -= old[1]
            _PREVIEW_GRIDS[key] = (built, nbytes)
            _PREVIEW_GRIDS_BYTES += nbytes
            while len(_PREVIEW_GRIDS) > 1 and (
                _PREVIEW_GRIDS_BYTES > _PREVIEW_GRIDS_MAX_BYTES or len(_PREVIEW_GRIDS) > 48
            ):
                _, (_, ev_bytes) = _PREVIEW_GRIDS.popitem(last=False)
                _PREVIEW_GRIDS_BYTES -= ev_bytes
            return built


def _uv_key(run: ResolvedRun) -> tuple[Any, ...]:
    obs = run.config.observation
    return (
        run.array.name,
        run.array.telescope_version,
        run.array.lat_deg,
        *(axis.tobytes() for axis in (run.array.e, run.array.n, run.array.u)),
        run.flagged_stations,
        run.band_excluded_stations,
        float(run.center.dec.deg),
        obs.frequency_mhz,
        run.grid.bandwidth_mhz,
        run.grid.n_channels,
        float(run.channel_frequencies_mhz[0]),
        run.legacy_half_channel_offset,
        obs.observation_time_s,
        run.dump_time_s,
        run.hour_angle_start_rad,
        run.hour_angle_end_rad,
        run.min_el_deg,
    )


def _cached_uv_samples(run: ResolvedRun) -> tuple[UVSamples, float, float]:
    ukey = _uv_key(run)
    with _UV_CACHE_LOCK:
        hit = _UV_CACHE.get(ukey)
        if hit is not None:
            _UV_CACHE.move_to_end(ukey)
            return hit
    uv = compute_uv_samples(run)
    q = np.hypot(uv.u, uv.v)
    entry = (uv, float(q.min()), float(q.max()))
    with _UV_CACHE_LOCK:
        _UV_CACHE[ukey] = entry
        _UV_CACHE.move_to_end(ukey)
        while len(_UV_CACHE) > _UV_CACHE_MAX:
            _UV_CACHE.popitem(last=False)
    return entry


def _geometry_key(run: ResolvedRun, tag: str, gridding: str, exact: bool):
    geo = run.imaging_geometry(tag)
    run.check_sensitivity()
    return (
        *_uv_key(run),
        run.low_model,
        run.config.noise_injection.enabled,
        None if run.sefd is None else run.sefd.value.tobytes(),
        weighting_key(run, tag),
        geo.effective_fov_deg,
        geo.effective_pixels,
        gridding,
        exact,
    )


def _cached_uv_weights_psf(
    run: ResolvedRun,
    tag: str,
    gridding: str,
    exact: bool,
    *,
    key: tuple[Any, ...] | None = None,
) -> tuple[UVSamples, Weights, PSFDetail]:
    """LRU cache for pure geometry/weighting/PSF results (no user sky-model state)."""
    if key is None:
        key = _geometry_key(run, tag, gridding, exact)
    with _PSF_CACHE_LOCK:
        hit = _PSF_CACHE.get(key)
        if hit is not None:
            _PSF_CACHE.move_to_end(key)
            return hit
        key_lock = _PSF_INFLIGHT.setdefault(key, threading.Lock())
    with key_lock:
        with _PSF_CACHE_LOCK:
            hit = _PSF_CACHE.get(key)
            if hit is not None:
                _PSF_CACHE.move_to_end(key)
                return hit
        try:
            uv, _, _ = _cached_uv_samples(run)
            weights = compute_weights(run, uv, tag, exact=exact)
            psf = compute_psf(run, uv, weights, gridding=gridding, exact=exact)  # type: ignore[arg-type]
        except BaseException:
            with _PSF_CACHE_LOCK:
                _PSF_INFLIGHT.pop(key, None)
            raise
        with _PSF_CACHE_LOCK:
            _PSF_INFLIGHT.pop(key, None)
            _PSF_CACHE[key] = (uv, weights, psf)
            _PSF_CACHE.move_to_end(key)
            while len(_PSF_CACHE) > _PSF_CACHE_MAX:
                _PSF_CACHE.popitem(last=False)
    return uv, weights, psf


def _check_dict(check: Any) -> dict[str, Any]:
    sev = check.severity.value if hasattr(check.severity, "value") else str(check.severity)
    return {
        "severity": sev,
        "source": check.source,
        "code": check.code,
        "field": check.field,
        "message": check.message,
    }


def _model_footprint(
    model: SkyModelDescriptor,
    center_ra_deg: float,
    center_dec_deg: float,
) -> dict[str, Any] | None:
    ckey = (round(float(center_ra_deg), 6), round(float(center_dec_deg), 6))
    with _FOOTPRINT_CACHE_LOCK:
        per_model = _FOOTPRINT_CACHE.get(model)
        if per_model is not None and ckey in per_model:
            return per_model[ckey]
    res = _compute_model_footprint(model, center_ra_deg, center_dec_deg)
    with _FOOTPRINT_CACHE_LOCK:
        bucket = _FOOTPRINT_CACHE.setdefault(model, {})
        if len(bucket) >= 16:
            bucket.clear()
        bucket[ckey] = res
    return res


def _compute_model_footprint(
    model: SkyModelDescriptor,
    center_ra_deg: float,
    center_dec_deg: float,
) -> dict[str, Any] | None:
    if model.kind == "component_sky_model":
        cols = model.source_columns
        if cols is None:
            return None
        l_deg, m_deg = off_deg(cols.ra, cols.dec, center_ra_deg, center_dec_deg)
        valid = np.isfinite(l_deg) & np.isfinite(m_deg)
        if not valid.any():
            return None
        l_deg, m_deg = l_deg[valid], m_deg[valid]
        return {
            "kind": "catalogue",
            "min_l_deg": float(np.min(l_deg)),
            "max_l_deg": float(np.max(l_deg)),
            "min_m_deg": float(np.min(m_deg)),
            "max_m_deg": float(np.max(m_deg)),
            "n_sources": len(l_deg),
        }
    if model.wcs is not None and model.spatial_shape is not None:
        ny, nx = model.spatial_shape
        cx = np.array([0, nx - 1, nx - 1, 0], dtype=float)
        cy = np.array([0, 0, ny - 1, ny - 1], dtype=float)
        ra, dec = wcs_pixel_to_icrs_deg(model.wcs, cx, cy)
        l_deg, m_deg = off_deg(ra, dec, center_ra_deg, center_dec_deg)
        valid = np.isfinite(l_deg) & np.isfinite(m_deg)
        if not valid.any():
            return None
        l_deg, m_deg = l_deg[valid], m_deg[valid]
        return {
            "kind": "image",
            "corners_lm": [[float(lv), float(mv)] for lv, mv in zip(l_deg, m_deg, strict=True)],
            "min_l_deg": float(np.min(l_deg)),
            "max_l_deg": float(np.max(l_deg)),
            "min_m_deg": float(np.min(m_deg)),
            "max_m_deg": float(np.max(m_deg)),
        }
    return None


def _model_intrinsic_geometry(
    d: SkyModelDescriptor,
) -> tuple[float | None, float | None, str | None, float | None]:
    """Return a model's intrinsic `(ra_deg, dec_deg, center_str, fov_deg)`."""
    return model_intrinsic_geometry(d)


def _serialize_stored_model(
    entry: StoredModel,
    *,
    center_ra_deg: float | None = None,
    center_dec_deg: float | None = None,
) -> dict[str, Any]:
    d = entry.descriptor
    size_token = ""
    if d.kind == "component_sky_model":
        # Only extended background hosts have zero-size (point core) rows.
        extended = entry.model_id == "synthetic_background" and any(
            s.major_axis == 0 for s in d.sources
        )
        unit = "components" if extended else "src"
        size_token = f"{len(d.sources)} {unit}"
    elif d.data is not None:
        size_token = "×".join(str(x) for x in d.data.shape)
    freq_range_mhz: list[float] | None = None
    if d.frequencies_hz is not None and len(d.frequencies_hz) > 0:
        freq_range_mhz = [
            float(np.min(d.frequencies_hz) / 1e6),
            float(np.max(d.frequencies_hz) / 1e6),
        ]
    footprint = (
        _model_footprint(d, center_ra_deg, center_dec_deg)
        if center_ra_deg is not None and center_dec_deg is not None
        else None
    )
    radius_deg = None
    if center_ra_deg is not None and center_dec_deg is not None:
        if d.wcs is not None and d.spatial_shape is not None:
            radius_deg = float(
                footprint_radius_deg(d, SkyCoord(center_ra_deg, center_dec_deg, unit="deg"))
            )
        elif d.kind == "component_sky_model" and d.source_columns is not None:
            cols = d.source_columns
            l_deg, m_deg = off_deg(cols.ra, cols.dec, center_ra_deg, center_dec_deg)
            if np.any(np.isfinite(l_deg)):
                radius_deg = float(np.nanmax(np.hypot(l_deg, m_deg)))
    m_ra, m_dec, m_center_str, m_fov_deg = _model_intrinsic_geometry(d)
    orig_ra: float | None = None
    orig_dec: float | None = None
    orig_center_str: str | None = None
    if entry.is_moved and entry.original_descriptor is not None:
        orig_ra, orig_dec, orig_center_str, _ = _model_intrinsic_geometry(entry.original_descriptor)
    origin = entry.origin
    moved = entry.moved_center_deg
    build = entry.build_center_deg
    return {
        "model_id": entry.model_id,
        "name": d.name,
        "kind": d.kind,
        "enabled": entry.enabled,
        "color_index": entry.color_index,
        "demo": d.demo,
        "description": d.description,
        "size_token": size_token,
        "bunit": d.bunit,
        "has_alpha": d.alpha is not None,
        "reference_frequency_mhz": (
            None if d.reference_frequency_hz is None else float(d.reference_frequency_hz / 1e6)
        ),
        "freq_range_mhz": freq_range_mhz,
        "n_sources": len(d.sources) if d.kind == "component_sky_model" else None,
        "center_ra_deg": m_ra,
        "center_dec_deg": m_dec,
        "center_str": m_center_str,
        "moved": entry.is_moved,
        "original_center_ra_deg": orig_ra,
        "original_center_dec_deg": orig_dec,
        "original_center_str": orig_center_str,
        "model_fov_deg": m_fov_deg,
        "footprint_radius_deg": radius_deg
        if radius_deg is not None and np.isfinite(radius_deg)
        else None,
        "footprint": footprint,
        "inline_sources": entry.inline_sources,
        "checks": [_check_dict(c) for c in d.checks],
        # What a saved planner session needs to rebuild the model.
        "origin": origin,
        "source_path": str(entry.file_path) if origin == "local" else None,
        "alpha_source_path": (
            str(entry.alpha_path) if origin == "local" and entry.alpha_path is not None else None
        ),
        "moved_center_ra_deg": None if moved is None else moved[0],
        "moved_center_dec_deg": None if moved is None else moved[1],
        "build_center_ra_deg": None if build is None else build[0],
        "build_center_dec_deg": None if build is None else build[1],
        "background_recipe": entry.background_recipe,
    }


def _apply_extra_fields(
    config: dict[str, Any], extra_flags: dict[str, str] | None
) -> dict[str, Any]:
    if not extra_flags:
        return config
    cfg = json.loads(json.dumps(config))
    imaging = cfg.get("imaging")
    if not isinstance(imaging, list):
        return cfg
    for block in imaging:
        if not isinstance(block, dict):
            continue
        tag = block.get("tag")
        extra = extra_flags.get(tag, "") if tag else ""
        if not extra or block.get("imager", "wsclean") != "wsclean":
            continue
        parsed = parse_extra(extra)
        if not parsed.bad:
            block.update(parsed.managed_fields)
            block.update(parsed.fields)
    return cfg


#: Config model types: the field with the main file, how to load it, and the field of its companion.
_CONFIG_MODEL_FILES = {
    "component_sky_model": ("path", "catalogue", None),
    "spectral_cube": ("cube", "spectral_cube", None),
    "static_stokes_maps": ("stokes_i", "static_stokes_maps", None),
    "continuum_i_alpha": ("stokes_i", "static_stokes_maps", "alpha"),
    "casa_taylor_terms": ("tt0", "casa_taylor_terms", "tt1"),
}


def _config_model_name(entry: Any) -> str:
    """The file (or built-in catalogue) that a config's model entry names."""
    return getattr(entry, _CONFIG_MODEL_FILES[entry.type][0]) or f"catalogue {entry.catalog}"


def _load_config_model(store: SessionStore, sid: str, entry: Any, base_dir: Path) -> StoredModel:
    """Load the files of one model entry of an imported config into a session."""
    if getattr(entry, "catalog", None):
        raise ValueError("the planner does not have SKASim's built-in catalogues")
    if getattr(entry, "flux_scale", 1.0) != 1.0:
        raise ValueError("the planner does not apply flux_scale")
    field, kind, companion_field = _CONFIG_MODEL_FILES[entry.type]
    companion = getattr(entry, companion_field) if companion_field else None
    frequency = entry.reference_frequency_hz if companion_field else None
    _, model = store.add_local_path(
        sid,
        path_str=str(base_dir / getattr(entry, field)),
        kind=kind,
        reference_frequency_hz=frequency,
    )
    if companion:
        _, model = store.add_local_path(
            sid,
            path_str=str(base_dir / companion),
            attach_to_model_id=model.model_id,
            reference_frequency_hz=frequency,
        )
    return model


def _without_unusable_demos(
    entries: list[StoredModel], config: dict[str, Any]
) -> tuple[list[StoredModel], list[StoredModel]]:
    """Split off the demo cubes that do not overlap the band.

    SKASim stops on such a cube. The user did not choose the demo models, so they are left out of
    the plan and of the exported config instead of being reported as errors.
    """
    obs = config.get("observation") or {}
    try:
        frequency = float(obs.get("frequency_mhz", 700.0))
        bandwidth = resolve_grid(
            obs.get("bandwidth_mhz"), obs.get("n_channels"), obs.get("channel_width_mhz")
        ).bandwidth_mhz
    except (TypeError, ValueError, AttributeError):
        return entries, []  # reported when the config is resolved
    out = [
        m
        for m in entries
        if m.descriptor.demo and cube_misses_band(m.descriptor, frequency, bandwidth)
    ]
    return [m for m in entries if m not in out], out


def _resolve_from_request(
    req: ObservationRequest, store: SessionStore, *, allow_external_paths: bool = False
) -> tuple[ResolvedRun, list[StoredModel]]:
    cfg = _apply_extra_fields(req.config, req.extra_flags)
    stored, left_out = _without_unusable_demos(
        store.selected_entries(req.session_id, req.model_ids), cfg
    )
    descriptors = tuple(m.descriptor for m in stored)
    try:
        run = resolve_run(
            cfg,
            track_mode=req.track_mode,
            flagged_stations=req.flagged_stations,
            dump_time_s=req.dump_time_s,
            low_model=req.low_model,
            beam_model=req.beam_model,
            models=descriptors,
            allow_external_paths=allow_external_paths,
            extra_flags=req.extra_flags,
            legacy_half_channel_offset=req.legacy_half_channel_offset,
            min_el_deg=req.min_el_deg,
        )
    except (ValidationError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=error_text(exc)) from exc
    if left_out:
        notes = tuple(
            DiagnosticCheck(
                severity=CheckSeverity.INFO,
                source="Planner",
                code="demo_left_out",
                field=m.descriptor.path,
                message=f"{m.descriptor.name} — This demo model has no emission in the observing "
                "band. It is left out of the estimates and of the exported config.",
            )
            for m in left_out
        )
        run = replace(run, checks=(*run.checks, *notes))
    return run, stored


def _hi_worked_example() -> dict[str, Any]:
    """HI worked example (Quick setup "MID AA* HI"): SKA-MID AA*, HI at z=0.0195, 4 h centred."""
    return {
        "title": "SKA-MID AA* — HI deep field (z = 0.0195)",
        "track_mode": "centred",
        "beam_model": "physical",
        "dump_time_s": DUMP_TIME_S,
        "low_model": "braun2019_anchored",
        "gridding": "kaiser_bessel",
        "exact": False,
        "min_el_deg": 15.0,
        "active_tag": "cont",
        "extra_flags": {"cont": "", "hi": "-taper-gaussian 6asec"},
        "config": {
            "telescope": "SKA-MID-AAstar",
            "telescope_version": "ska-ost-array-config-2.3.1",
            "center": "10h00m00.00s -30d00m00.0s",
            "observation": {
                "frequency_mhz": 1393.24,
                "bandwidth_mhz": 25.0,
                "channel_width_mhz": 0.05,
                "observation_time_s": 14400,
            },
            "noise_injection": {
                "enabled": True,
                "sefd_file": "data/sefd/ska-mid-aastar-band2-sefd.json",
                "eta_c": 0.88,
            },
            "imaging": [
                {
                    "tag": "cont",
                    "imager": "wsclean",
                    "spectral_mode": "continuum",
                    "fov_deg": 0.7,
                    "pixels": 8192,
                    "robust": 0.0,
                    "clean_iterations": 10000,
                },
                {
                    "tag": "hi",
                    "imager": "wsclean",
                    "spectral_mode": "cube",
                    "fov_deg": 0.07,
                    "pixels": 512,
                    "robust": 0.5,
                    "clean_iterations": 1000,
                },
            ],
        },
    }


def _default_worked_example() -> dict[str, Any]:
    """Default start: SKA-MID AA* Band 2 continuum (1355 MHz, 810 MHz, 64 channels), 4 h centred."""
    state = _hi_worked_example()
    state["title"] = "SKA-MID AA* — Band 2 continuum"
    state["extra_flags"] = {"cont": ""}
    config = state["config"]
    config["observation"] = {
        "frequency_mhz": 1355.0,
        "bandwidth_mhz": 810.0,
        "n_channels": 64,
        "observation_time_s": 14400,
    }
    config["imaging"] = [p for p in config["imaging"] if p["tag"] == "cont"]
    return state


_SKIP_SCAN_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "miniconda3",
        "micromamba",
        "conda",
        "anaconda3",
        "mambaforge",
        "site-packages",
        "software",
        "software_build",
        "build",
        "dist",
    }
)


def _extract_relative_model_paths(parsed: Any) -> list[str]:
    if not isinstance(parsed, dict):
        return []
    paths: list[str] = []
    for entry in parsed.get("models") or []:
        if not isinstance(entry, dict):
            continue
        for key in (
            "path",
            "cube",
            "stokes_i",
            "stokes_q",
            "stokes_u",
            "stokes_v",
            "alpha",
            "tt0",
            "tt1",
        ):
            val = entry.get(key)
            if isinstance(val, str) and val and not Path(val).expanduser().is_absolute():
                paths.append(val)
    for key in ("sky_file", "fits_image"):
        val = parsed.get(key)
        if isinstance(val, str) and val and not Path(val).expanduser().is_absolute():
            paths.append(val)
    return paths


def _locate_config_base_dir(
    *,
    filename: str | None,
    raw_text: str,
    rel_paths: list[str],
    search_roots: list[Path] | None = None,
    max_depth: int = 3,
    max_dirs: int = 600,
    timeout_s: float = 0.4,
) -> Path | None:
    """Fast bounded BFS to locate a browser-uploaded config's directory on local disk."""
    if not filename and not rel_paths:
        return None
    safe_name = Path(filename).name if filename else None
    cwd = Path.cwd().resolve()
    if rel_paths and all((cwd / rp).exists() for rp in rel_paths):
        return cwd
    if (
        safe_name
        and (cwd / safe_name).is_file()
        and (not rel_paths or all((cwd / rp).exists() for rp in rel_paths))
    ):
        return cwd

    if search_roots is None:
        roots = [cwd]
    else:
        roots = [Path(r).resolve() for r in search_roots if Path(r).is_dir()]

    deadline = time.monotonic() + timeout_s
    q: deque[tuple[Path, int]] = deque()
    seen: set[Path] = set()
    for r in roots:
        if r not in seen:
            seen.add(r)
            q.append((r, 0))

    fallback: Path | None = None
    scanned = 0
    while q and scanned < max_dirs and time.monotonic() < deadline:
        dp, depth = q.popleft()
        scanned += 1
        models_ok = bool(rel_paths) and all((dp / rp).exists() for rp in rel_paths)
        if safe_name and (dp / safe_name).is_file():
            cfg_candidate = dp / safe_name
            if models_ok:
                return dp
            try:
                if cfg_candidate.stat().st_size <= 512 * 1024:
                    if cfg_candidate.read_text(encoding="utf-8") == raw_text:
                        return dp
            except OSError:
                pass
        elif models_ok and fallback is None:
            fallback = dp
            if not safe_name:
                return dp
        if depth >= max_depth:
            continue
        try:
            with os.scandir(dp) as it:
                for entry in it:
                    if (
                        not entry.name.startswith(".")
                        and entry.name not in _SKIP_SCAN_DIRS
                        and entry.is_dir(follow_symlinks=False)
                    ):
                        ep = Path(entry.path)
                        if ep not in seen:
                            seen.add(ep)
                            q.append((ep, depth + 1))
        except OSError:
            continue
    return fallback


async def _run_while_connected(request: Request, func, *args) -> Response:
    """Run `func` in a thread and stop it when the browser drops the request.

    Moving a slider replaces the preview many times. Without this the old ones kept running and
    delayed the one on screen.
    """
    stop = threading.Event()

    async def watch() -> None:
        while not await request.is_disconnected():
            await asyncio.sleep(0.2)
        stop.set()

    watcher = asyncio.create_task(watch())
    try:
        with cancellable(stop):
            return await run_in_threadpool(func, *args)
    except Cancelled:
        return Response(status_code=499)
    finally:
        watcher.cancel()


def build_router() -> APIRouter:
    router = APIRouter(prefix="/api")

    def _compute_semaphore(request: Request) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        state = request.app.state
        if getattr(state, "_compute_sem_loop", None) is not loop:
            state._compute_sem_loop = loop
            state._compute_sem = asyncio.Semaphore(2)
        return state._compute_sem

    def _export_semaphore(request: Request) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        state = request.app.state
        if getattr(state, "_export_sem_loop", None) is not loop:
            state._export_sem_loop = loop
            state._export_sem = asyncio.Semaphore(1)
        return state._export_sem

    @router.get("/health")
    def health(request: Request) -> dict[str, Any]:
        store = _store(request)
        return {
            "status": "ok",
            "version": __version__,
            "allow_local_paths": store.allow_local_paths,
            "max_upload_mb": round(store.max_upload_bytes / (1024 * 1024), 1),
        }

    @router.get("/telescopes")
    def get_telescopes() -> dict[str, Any]:
        arrays = []
        for arr in list_telescopes():
            arrays.append(
                {
                    "key": arr.key,
                    "name": arr.name,
                    "observatory": arr.observatory,
                    "has_layout": arr.has_layout,
                    "missing_layout_reason": arr.missing_layout_reason,
                    "default_sefd_file": arr.default_sefd_file,
                    "has_literature_sefd": has_literature_sefd(arr.name),
                    "label": arr.label,
                    "instrument": arr.instrument,
                    "telescope_version": arr.telescope_version,
                    "lon_deg": arr.lon_deg,
                    "lat_deg": arr.lat_deg,
                    # Real sizes per station; SKASim uses one, not always right, per telescope.
                    "station_diameters_m": [b.diameter_m for b in station_beams_for_array(arr)],
                    "freq_range_mhz": list(arr.freq_range_mhz) if arr.freq_range_mhz else None,
                    "n_stations": arr.n_stations,
                    "bmin_m": arr.bmin_m,
                    "bmax_m": arr.bmax_m,
                    "station_types": arr.station_types,
                    "e": arr.e.tolist(),
                    "n": arr.n.tolist(),
                    "u": arr.u.tolist(),
                    "configurations": [
                        {
                            "id": cfg.id,
                            "label": cfg.label,
                            "flagged_stations": list(cfg.flagged_stations),
                        }
                        for cfg in array_configurations(arr)
                    ],
                }
            )
        bands = {
            inst: [
                {"id": b.id, "lo_mhz": b.lo_mhz, "hi_mhz": b.hi_mhz, "center_mhz": b.center_mhz}
                for b in blist
            ]
            for inst, blist in BANDS.items()
        }
        return {"telescopes": arrays, "bands": bands}

    @router.get("/presets")
    def get_presets() -> dict[str, Any]:
        return {
            "continuum": {
                inst: {k: {"freq_mhz": v[0], "bandwidth_mhz": v[1]} for k, v in table.items()}
                for inst, table in CONT.items()
            },
            "lines": [{"name": name, "freq_mhz": freq} for name, freq in LINEF.items()],
            "zoom_widths_mhz": list(ZOOMW),
            "channel_widths_khz": list(CHW),
            "targets": [
                {"name": name, "aliases": list(aliases), "center": center}
                for name, aliases, center in TARGETS
            ],
            "default_state": _default_worked_example(),
            "hi_state": _hi_worked_example(),
        }

    @router.get("/resolve-name")
    def resolve_name(
        q: str = Query(..., min_length=1),
        online: bool = Query(default=True),
    ) -> dict[str, Any]:
        res = resolve_target_name(q, allow_online=online)
        if res is None:
            return {"resolved": False, "query": q}
        from astropy.coordinates import SkyCoord

        sc = SkyCoord(res.ra_deg, res.dec_deg, unit="deg")
        formatted = sc.to_string("hmsdms", precision=2)
        return {
            "resolved": True,
            "query": q,
            "ra_deg": res.ra_deg,
            "dec_deg": res.dec_deg,
            "source": res.source,
            "name": res.name,
            "formatted": formatted,
        }

    @router.post("/models/demos")
    def load_demos(req: DemoLoadRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        _verify_mutation_origin(request, store)
        center_ra = req.center_ra_deg
        center_dec = req.center_dec_deg
        fallback_center = False
        if req.center and req.center.strip():
            try:
                sc = _config_center(req.center.strip()).icrs
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=error_text(exc)) from exc
            center_ra = float(sc.ra.deg % 360.0)
            center_dec = float(sc.dec.deg)
        elif (center_ra is None) != (center_dec is None):
            raise HTTPException(
                status_code=422,
                detail="Provide both center_ra_deg and center_dec_deg, or a center string.",
            )
        elif center_ra is None and req.config is not None:
            cfg_center = req.config.get("center")
            if isinstance(cfg_center, str) and cfg_center.strip():
                try:
                    sc = _config_center(cfg_center.strip()).icrs
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=error_text(exc)) from exc
                center_ra = float(sc.ra.deg % 360.0)
                center_dec = float(sc.dec.deg)
            else:
                trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
                # Existing demos are about to be replaced: they must not pull the centre.
                stored = [
                    m for m in store.selected_entries(req.session_id, None) if not m.descriptor.demo
                ]
                fallback_center = not stored
                try:
                    run = resolve_run(
                        req.config,
                        models=tuple(m.descriptor for m in stored),
                        allow_external_paths=trusted_local,
                    )
                    center_ra = float(run.center.ra.deg)
                    center_dec = float(run.center.dec.deg)
                except (ValidationError, ValueError, KeyError):
                    center_ra = 150.0
                    center_dec = -30.0
                    fallback_center = True
        if center_ra is None or center_dec is None:
            center_ra = 150.0
            center_dec = -30.0
            fallback_center = True
        try:
            sid, models = store.load_demos(
                req.session_id,
                center_ra_deg=float(center_ra),
                center_dec_deg=float(center_dec),
            )
        except SessionLimitError as exc:
            raise HTTPException(status_code=413, detail=error_text(exc)) from exc
        return {
            "session_id": sid,
            "center_ra_deg": float(center_ra),
            "center_dec_deg": float(center_dec),
            "fallback_center": fallback_center,
            "models": [
                _serialize_stored_model(
                    m, center_ra_deg=float(center_ra), center_dec_deg=float(center_dec)
                )
                for m in models
            ],
        }

    @router.post("/models/background")
    def generate_background_model(
        req: BackgroundSourcesRequest, request: Request
    ) -> dict[str, Any]:
        store = _store(request)
        _verify_mutation_origin(request, store)
        center_ra = req.center_ra_deg
        center_dec = req.center_dec_deg
        freq_mhz = req.frequency_mhz
        pb_fwhm_deg = req.pb_fwhm_deg
        need_pb = req.field_diameter_deg is None
        need_resolve = None in (center_ra, center_dec, freq_mhz) or (
            pb_fwhm_deg is None and (need_pb or req.config is not None)
        )
        if need_resolve:
            if req.config is None:
                if None in (center_ra, center_dec, freq_mhz) or (need_pb and pb_fwhm_deg is None):
                    raise HTTPException(
                        status_code=422,
                        detail=(
                            "Provide either config or all of center_ra_deg, center_dec_deg, "
                            "frequency_mhz, and pb_fwhm_deg (or field_diameter_deg)."
                        ),
                    )
            else:
                trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
                stored = [
                    m
                    for m in store.selected_entries(req.session_id, None)
                    if m.model_id != "synthetic_background"
                ]
                try:
                    run = resolve_run(
                        req.config,
                        track_mode=req.track_mode,
                        flagged_stations=req.flagged_stations,
                        low_model=req.low_model,
                        beam_model=req.beam_model,
                        models=tuple(m.descriptor for m in stored),
                        allow_external_paths=trusted_local,
                        min_el_deg=req.min_el_deg,
                    )
                except (ValidationError, ValueError, KeyError) as exc:
                    raise HTTPException(status_code=422, detail=error_text(exc)) from exc
                if center_ra is None:
                    center_ra = float(run.center.ra.deg)
                if center_dec is None:
                    center_dec = float(run.center.dec.deg)
                if freq_mhz is None:
                    freq_mhz = float(run.config.observation.frequency_mhz)
                if pb_fwhm_deg is None:
                    pb_fwhm_deg = float(resolve_primary_beam(run).fwhm_deg(freq_mhz * 1e6))
        assert center_ra is not None and center_dec is not None and freq_mhz is not None
        try:
            result = generate_background_catalogue(
                center_ra_deg=float(center_ra),
                center_dec_deg=float(center_dec),
                frequency_mhz=float(freq_mhz),
                pb_fwhm_deg=None if pb_fwhm_deg is None else float(pb_fwhm_deg),
                pb_fraction=req.pb_fraction,
                field_diameter_deg=req.field_diameter_deg,
                n_sources=req.n_sources,
                density_per_deg2=req.density_per_deg2,
                extended_agn=req.extended_agn,
                seed=req.seed,
            )
            # The exact generator inputs: a saved session regenerates the identical catalogue.
            recipe = {
                "center_ra_deg": float(center_ra),
                "center_dec_deg": float(center_dec),
                "frequency_mhz": float(freq_mhz),
                "pb_fwhm_deg": None if pb_fwhm_deg is None else float(pb_fwhm_deg),
                "pb_fraction": req.pb_fraction,
                "field_diameter_deg": req.field_diameter_deg,
                "n_sources": req.n_sources,
                "density_per_deg2": req.density_per_deg2,
                "extended_agn": req.extended_agn,
                "seed": req.seed,
            }
            if result.n_sources > 0:
                sid, entry = store.upsert_background_catalogue(
                    req.session_id, descriptor=result.descriptor, recipe=recipe
                )
                model_payload: dict[str, Any] | None = _serialize_stored_model(
                    entry, center_ra_deg=float(center_ra), center_dec_deg=float(center_dec)
                )
            else:
                sid = store.clear_background_catalogue(req.session_id)
                model_payload = None
        except SessionLimitError as exc:
            raise HTTPException(status_code=413, detail=error_text(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc
        return {
            "session_id": sid,
            "model": model_payload,
            "summary": {
                "center_ra_deg": float(center_ra),
                "center_dec_deg": float(center_dec),
                "field_diameter_deg": result.field_diameter_deg,
                "solid_angle_deg2": result.solid_angle_deg2,
                "pb_fwhm_deg": result.pb_fwhm_deg,
                "pb_fraction": result.pb_fraction,
                "field_size_mode": result.field_size_mode,
                "frequency_mhz": result.frequency_mhz,
                # Host galaxies. n_sources is the compatibility alias of n_galaxies;
                # model.n_sources counts catalogue rows (= n_components).
                "n_sources": result.n_sources,
                "n_galaxies": result.n_sources,
                "n_requested": result.n_requested,
                "n_extended": result.n_extended,
                "n_components": len(result.descriptor.sources),
                "density_per_deg2": result.density_per_deg2,
                "requested_density_per_deg2": result.requested_density_per_deg2,
                "seed": result.seed,
                "s_min_1400_jy": result.s_min_1400_jy,
                "s_floor_1400_jy": result.s_floor_1400_jy,
                "s_max_1400_jy": result.s_max_1400_jy,
                "floor_hit": result.floor_hit,
                "cap_hit": result.cap_hit,
                "max_hosts": result.max_hosts,
                "expected_at_floor": result.expected_at_floor,
                "message": result.message,
                "brightest_obs_jy": result.brightest_obs_jy,
                "median_major_arcsec": result.median_major_arcsec,
                "frac_below_0p5_arcsec": result.frac_below_0p5_arcsec,
                "frac_below_1p0_arcsec": result.frac_below_1p0_arcsec,
            },
        }

    @router.post("/models")
    async def upload_model(
        request: Request,
        file: Annotated[UploadFile, File(...)],
        session_id: Annotated[str | None, Form()] = None,
        kind: Annotated[str, Form()] = "auto",
        reference_frequency_hz: Annotated[float | None, Form()] = None,
        attach_to_model_id: Annotated[str | None, Form()] = None,
        center_ra_deg: Annotated[float | None, Form()] = None,
        center_dec_deg: Annotated[float | None, Form()] = None,
    ) -> dict[str, Any]:
        store = _store(request)
        _verify_mutation_origin(request, store)
        content = bytearray()
        while chunk := await file.read(min(1024 * 1024, store.max_upload_bytes - len(content) + 1)):
            if len(content) + len(chunk) > store.max_upload_bytes:
                raise HTTPException(status_code=413, detail="Upload exceeds the file size limit.")
            content.extend(chunk)
        filename = file.filename or "upload.dat"
        with model_load_errors(filename):
            sid, entry = await run_in_threadpool(
                partial(
                    store.add_uploaded_file,
                    session_id,
                    filename=filename,
                    content=content,
                    kind=kind,
                    reference_frequency_hz=reference_frequency_hz,
                    attach_to_model_id=attach_to_model_id,
                )
            )
        models_snapshot = store.list_models(sid) or [entry]
        return {
            "session_id": sid,
            "model": _serialize_stored_model(
                entry, center_ra_deg=center_ra_deg, center_dec_deg=center_dec_deg
            ),
            "models": [
                _serialize_stored_model(
                    m, center_ra_deg=center_ra_deg, center_dec_deg=center_dec_deg
                )
                for m in models_snapshot
            ],
        }

    @router.post("/models/upload-dir")
    async def upload_model_directory(
        request: Request,
        files: Annotated[list[UploadFile], File(...)],
        relpaths: Annotated[list[str], Form(...)],
        session_id: Annotated[str | None, Form()] = None,
        kind: Annotated[str, Form()] = "auto",
        reference_frequency_hz: Annotated[float | None, Form()] = None,
        attach_to_model_id: Annotated[str | None, Form()] = None,
        center_ra_deg: Annotated[float | None, Form()] = None,
        center_dec_deg: Annotated[float | None, Form()] = None,
    ) -> dict[str, Any]:
        store = _store(request)
        _verify_mutation_origin(request, store)
        if len(files) != len(relpaths) or not files:
            raise HTTPException(
                status_code=400, detail="Provide matching non-empty files and relpaths lists."
            )
        collected: list[tuple[str, bytes | bytearray]] = []
        total = 0
        for uf, rel in zip(files, relpaths, strict=True):
            buf = bytearray()
            while chunk := await uf.read(min(1024 * 1024, store.max_upload_bytes - total + 1)):
                total += len(chunk)
                if total > store.max_upload_bytes:
                    raise HTTPException(
                        status_code=413, detail="Directory upload exceeds the size limit."
                    )
                buf.extend(chunk)
            collected.append((rel, buf))
        with model_load_errors(PurePosixPath(relpaths[0].replace("\\", "/")).parts[0]):
            sid, entry = await run_in_threadpool(
                partial(
                    store.add_uploaded_directory,
                    session_id,
                    files=collected,
                    kind=kind,
                    reference_frequency_hz=reference_frequency_hz,
                    attach_to_model_id=attach_to_model_id,
                )
            )
        models_snapshot = store.list_models(sid) or [entry]
        return {
            "session_id": sid,
            "model": _serialize_stored_model(
                entry, center_ra_deg=center_ra_deg, center_dec_deg=center_dec_deg
            ),
            "models": [
                _serialize_stored_model(
                    m, center_ra_deg=center_ra_deg, center_dec_deg=center_dec_deg
                )
                for m in models_snapshot
            ],
        }

    @router.post("/models/local")
    async def attach_local_model(req: LocalModelRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        _verify_local_request(request, store)
        with model_load_errors(Path(req.path).name or req.path):
            sid, entry = await run_in_threadpool(
                partial(
                    store.add_local_path,
                    req.session_id,
                    path_str=req.path,
                    kind=req.kind,
                    reference_frequency_hz=req.reference_frequency_hz,
                    attach_to_model_id=req.attach_to_model_id,
                )
            )
        models_snapshot = store.list_models(sid) or [entry]
        return {
            "session_id": sid,
            "model": _serialize_stored_model(entry),
            "models": [_serialize_stored_model(m) for m in models_snapshot],
        }

    @router.post("/models/builder")
    def upsert_builder_model(req: InlineBuilderRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        _verify_mutation_origin(request, store)
        try:
            sid, entry = store.upsert_inline_catalogue(
                req.session_id,
                name=req.name,
                sources=req.sources,
                center_ra_deg=req.center_ra_deg,
                center_dec_deg=req.center_dec_deg,
                model_id=req.model_id,
            )
        except SessionLimitError as exc:
            raise HTTPException(status_code=413, detail=error_text(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=error_text(exc)) from exc
        return {
            "session_id": sid,
            "model": _serialize_stored_model(
                entry, center_ra_deg=req.center_ra_deg, center_dec_deg=req.center_dec_deg
            ),
        }

    @router.get("/models")
    def list_session_models(
        request: Request,
        session_id: str = Query(...),
        center_ra_deg: float | None = Query(default=None, ge=0.0, lt=360.0),
        center_dec_deg: float | None = Query(default=None, ge=-90.0, le=90.0),
    ) -> dict[str, Any]:
        """The models of a session, in load order (an unknown session has none)."""
        store = _store(request)
        return {
            "session_id": session_id,
            "models": [
                _serialize_stored_model(
                    m, center_ra_deg=center_ra_deg, center_dec_deg=center_dec_deg
                )
                for m in store.list_models(session_id)
            ],
        }

    @router.patch("/models/{model_id}")
    def toggle_model(model_id: str, req: ModelToggleRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        _verify_mutation_origin(request, store)
        try:
            entry = store.set_enabled(req.session_id, model_id, req.enabled)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=error_text(exc)) from exc
        return {"session_id": req.session_id, "model": _serialize_stored_model(entry)}

    @router.post("/models/{model_id}/move")
    def move_model(model_id: str, req: ModelMoveRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        _verify_mutation_origin(request, store)
        if req.restore:
            try:
                entry = store.restore_model(req.session_id, model_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=error_text(exc)) from exc
            return {
                "session_id": req.session_id,
                "model": _serialize_stored_model(
                    entry,
                    center_ra_deg=req.center_ra_deg,
                    center_dec_deg=req.center_dec_deg,
                ),
            }
        target_ra = req.target_ra_deg
        target_dec = req.target_dec_deg
        if (target_ra is None) != (target_dec is None):
            raise HTTPException(
                status_code=422,
                detail="Provide both target_ra_deg and target_dec_deg, or a center string.",
            )
        if target_ra is None:
            if req.center and req.center.strip():
                try:
                    sc = _config_center(req.center.strip()).icrs
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=error_text(exc)) from exc
                target_ra = float(sc.ra.deg % 360.0)
                target_dec = float(sc.dec.deg)
            else:
                raise HTTPException(
                    status_code=422,
                    detail="Provide target_ra_deg and target_dec_deg, center, or restore=true.",
                )
        assert target_ra is not None and target_dec is not None
        try:
            entry = store.move_model(
                req.session_id,
                model_id,
                target_ra_deg=target_ra,
                target_dec_deg=target_dec,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=error_text(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc
        return {
            "session_id": req.session_id,
            "model": _serialize_stored_model(
                entry,
                center_ra_deg=target_ra,
                center_dec_deg=target_dec,
            ),
        }

    @router.delete("/models/{model_id}")
    def remove_model(
        model_id: str,
        request: Request,
        session_id: str = Query(...),
    ) -> dict[str, Any]:
        store = _store(request)
        _verify_mutation_origin(request, store)
        try:
            store.delete_model(session_id, model_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=error_text(exc)) from exc
        return {"deleted": model_id, "session_id": session_id}

    @router.post("/resolve")
    def api_resolve(req: ObservationRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        run, _ = _resolve_from_request(req, store, allow_external_paths=trusted_local)
        freq = run.config.observation.frequency_mhz
        primary = resolve_primary_beam(run)
        return {
            "telescope": run.array.name,
            "instrument": run.array.instrument,
            "active_stations": run.array.n_stations,
            "bmin_m": run.array.bmin_m,
            "bmax_m": run.array.bmax_m,
            "band_excluded_stations": list(run.band_excluded_stations),
            "center_ra_deg": float(run.center.ra.deg),
            "center_dec_deg": float(run.center.dec.deg),
            "grid": {
                "bandwidth_mhz": run.grid.bandwidth_mhz,
                "n_channels": run.grid.n_channels,
                "channel_width_mhz": run.grid.channel_width_mhz,
                "band_edges_mhz": list(run.band_edges_mhz),
                "mean_freq_mhz": float(run.channel_frequencies_mhz.mean()),
                "provenance": Provenance.SKASIM_RULE.value,
            },
            "n_timesteps": run.n_timesteps,
            "n_timesteps_up": run.n_timesteps_up,
            "on_source_time_s": run.on_source_time_s,
            "min_el_deg": run.min_el_deg,
            "dump_time_s": run.dump_time_s,
            "track_mode": run.track_mode,
            "diffraction_fov_deg": run.diffraction_fov_deg,
            "simulation_fov_deg": run.simulation_fov_deg,
            "beam_model": run.beam_model,
            "pb_fwhm_deg": primary.fwhm_deg(freq * 1e6),
            "pb_provenance": primary.provenance.value,
            "geometries": {
                tag: {
                    "effective_fov_deg": g.effective_fov_deg,
                    "effective_pixels": g.effective_pixels,
                    "effective_cell_size_arcsec": g.effective_cell_size_arcsec,
                    "pixels_per_beam": g.pixels_per_beam,
                    "spectral_mode": run.spectral_modes[tag],
                    "n_output_channels": effective_cube_channels(run, tag),
                    "pb_cutoff": (
                        pbl
                        if (pbl := pass_imaging_flags(run, tag).pb_limit) is not None
                        else DEFAULT_PB_CUTOFF
                    ),
                    "provenance": Provenance.SKASIM_RULE.value,
                }
                for tag, g in run.geometries.items()
            },
            "sefd": None
            if run.sefd is None
            else {
                "band": run.sefd.band.id,
                "median_jy": float(np.median(run.sefd.value[run.sefd.value < 1e11]))
                if np.any(run.sefd.value < 1e11)
                else float(np.median(run.sefd.value)),
                "min_jy": float(np.min(run.sefd.value)),
                "max_jy": float(np.max(run.sefd.value[run.sefd.value < 1e11]))
                if np.any(run.sefd.value < 1e11)
                else float(np.max(run.sefd.value)),
                "source": run.sefd.source,
                "note": run.sefd.note,
                "assumptions": run.sefd.assumptions,
                "citations": list(run.sefd.citations),
                "skasim_file": run.sefd.skasim_file,
                "provenance": run.sefd.provenance.value,
            },
            "checks": [_check_dict(c) for c in run.checks],
        }

    def _sync_estimate(
        req: ObservationRequest, store: SessionStore, trusted_local: bool
    ) -> dict[str, Any]:
        run, stored = _resolve_from_request(req, store, allow_external_paths=trusted_local)
        tag = req.active_tag or run.config.imaging[0].tag
        try:
            precomputed = _cached_uv_weights_psf(run, tag, req.gridding, req.exact)
            primary = resolve_primary_beam(run, weights=precomputed[1])
            est = estimate_observation(
                run,
                tag=tag,
                gridding=req.gridding,
                exact=req.exact,
                precomputed=precomputed,
                channel=req.channel,
                effective_beam=primary,
            )
        except (ValueError, KeyError, StopIteration) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc

        freq_mhz = run.config.observation.frequency_mhz
        geo = run.geometries[est.tag]
        # Primary beam curve out to 1.6 * simulation_fov_deg (or at least 1.5 * pb_fwhm), <= 90 deg.
        max_theta = min(90.0, max(est.pb_fwhm_deg * 1.5, geo.effective_fov_deg * 0.75, 0.05))
        theta_grid = np.linspace(0.0, max_theta, 81)
        physical = (
            primary
            if run.beam_model == "physical"
            else resolve_primary_beam(run, beam_model="physical", weights=precomputed[1])
        )
        parity = (
            primary
            if run.beam_model == "skasim"
            else resolve_primary_beam(run, beam_model="skasim", weights=precomputed[1])
        )
        theta_rad = np.deg2rad(theta_grid)
        physical_power = physical.power(theta_rad, freq_mhz * 1e6).tolist()
        parity_power = parity.power(theta_rad, freq_mhz * 1e6).tolist()

        # Apparent model spectra across instrument coverage for Spectrum tab.
        cov_lo, cov_hi = run.array.freq_range_mhz or (
            max(10.0, min(run.band_edges_mhz[0] * 0.25, freq_mhz * 0.2)),
            max(run.band_edges_mhz[1] * 4, freq_mhz * 5),
        )
        spec_freqs = np.geomspace(cov_lo, cov_hi, 64)
        spec_freqs_list = spec_freqs.tolist()
        skey_base = (
            float(run.center.ra.deg),
            float(run.center.dec.deg),
            primary.cache_key,
        )
        model_spectra = []
        for entry in stored:
            d = entry.descriptor
            if d.kind == "spectral_cube" and d.frequencies_hz is not None:
                skey = (*skey_base, "cube", run.grid.channel_width_mhz)
                with _SPECTRUM_CACHE_LOCK:
                    cached_spec = (_SPECTRUM_CACHE.get(d) or {}).get(skey)
                if cached_spec is None:
                    cube_f = d.frequencies_hz / 1e6
                    vals_list = apparent_spectrum(d, run, cube_f, effective_beam=primary).tolist()
                    freq_list = cube_f.tolist()
                    with _SPECTRUM_CACHE_LOCK:
                        mb = _SPECTRUM_CACHE.setdefault(d, {})
                        if len(mb) >= 8:
                            mb.clear()
                        mb[skey] = (freq_list, vals_list)  # type: ignore[assignment]
                else:
                    freq_list, vals_list = cached_spec  # type: ignore[misc]
                model_spectra.append(
                    {
                        "model_id": entry.model_id,
                        "name": d.name,
                        "kind": d.kind,
                        "color_index": entry.color_index,
                        "freq_mhz": freq_list,
                        "flux_jy": vals_list,
                    }
                )
            else:
                skey = (*skey_base, "cont", float(cov_lo), float(cov_hi))
                with _SPECTRUM_CACHE_LOCK:
                    cached_vals = (_SPECTRUM_CACHE.get(d) or {}).get(skey)
                if cached_vals is None:
                    cached_vals = apparent_spectrum(
                        d, run, spec_freqs, effective_beam=primary
                    ).tolist()
                    with _SPECTRUM_CACHE_LOCK:
                        mb = _SPECTRUM_CACHE.setdefault(d, {})
                        if len(mb) >= 8:
                            mb.clear()
                        mb[skey] = cached_vals
                model_spectra.append(
                    {
                        "model_id": entry.model_id,
                        "name": d.name,
                        "kind": d.kind,
                        "color_index": entry.color_index,
                        "freq_mhz": spec_freqs_list,
                        "flux_jy": cached_vals,
                    }
                )

        n_out = effective_cube_channels(run, est.tag)
        _, out_width_mhz = output_channel_frequencies_mhz(run, est.tag)
        return {
            "active_tag": est.tag,
            "beam_model": run.beam_model,
            "pb_provenance": est.pb_provenance.value,
            "pb_model_citations": primary.model_citations,
            "pb_axes_deg": est.pb_axes_deg,
            "pb_cutoff": est.pb_cutoff,
            "pb_cutoff_radius_deg": est.pb_cutoff_radius_deg,
            "class_weights": est.class_weights,
            "pb_extrapolated": est.pb_extrapolated,
            "active_stations": run.array.n_stations,
            "bmin_m": run.array.bmin_m,
            "bmax_m": run.array.bmax_m,
            "band_excluded_stations": list(run.band_excluded_stations),
            "spectral_mode": run.spectral_modes[est.tag],
            "center_ra_deg": float(run.center.ra.deg),
            "center_dec_deg": float(run.center.dec.deg),
            "grid": {
                "bandwidth_mhz": run.grid.bandwidth_mhz,
                "n_channels": run.grid.n_channels,
                "channel_width_mhz": run.grid.channel_width_mhz,
                "n_output_channels": n_out,
                "output_channel_width_mhz": out_width_mhz,
                "band_edges_mhz": list(run.band_edges_mhz),
                "mean_freq_mhz": float(run.channel_frequencies_mhz.mean()),
            },
            "geometry": {
                "effective_fov_deg": geo.effective_fov_deg,
                "effective_pixels": geo.effective_pixels,
                "effective_cell_size_arcsec": geo.effective_cell_size_arcsec,
                "pixels_per_beam": geo.pixels_per_beam,
                "diffraction_fov_deg": run.diffraction_fov_deg,
                "simulation_fov_deg": run.simulation_fov_deg,
            },
            "kpis": {
                "continuum_rms_jy": {
                    "value": est.continuum_rms_jy,
                    "unit": "Jy/beam",
                    "provenance": est.sensitivity_provenance.value,
                    "formula": "sigma_nat * weighting_factor",
                },
                "channel_rms_jy": {
                    "value": est.channel_rms_jy,
                    "unit": "Jy/beam",
                    "provenance": est.sensitivity_provenance.value,
                    "formula": (
                        f"sigma_nat * sqrt(n_output_channels={n_out}) * weighting_factor "
                        "(per-channel SEFD on LOW)"
                        if n_out < run.grid.n_channels
                        else "sigma_nat * sqrt(n_channels) * weighting_factor "
                        "(per-channel SEFD on LOW)"
                    ),
                },
                "natural_rms_jy": {
                    "value": est.natural_rms_jy,
                    "unit": "Jy/beam",
                    "provenance": est.sensitivity_provenance.value,
                    "formula": _natural_rms_formula(run.config),
                },
                "weighting_factor": {
                    "value": est.weighting_factor,
                    "unit": None,
                    "provenance": Provenance.ESTIMATE.value,
                    "formula": "sqrt(sum(W) * sum(g^2 * W)) / sum(g * W)",
                },
                "psf_maj_arcsec": {
                    "value": est.maj_arcsec,
                    "unit": "arcsec",
                    "provenance": Provenance.ESTIMATE.value,
                    "formula": "12-PA first half-power crossing ellipse fit",
                },
                "psf_min_arcsec": {
                    "value": est.min_arcsec,
                    "unit": "arcsec",
                    "provenance": Provenance.ESTIMATE.value,
                    "formula": "12-PA first half-power crossing ellipse fit",
                },
                "psf_pa_deg": {
                    "value": est.pa_deg,
                    "unit": "deg",
                    "provenance": Provenance.ESTIMATE.value,
                    "formula": "Position angle north through east in (-90, 90]",
                },
                "max_sidelobe": {
                    "value": None if est.max_sidelobe is None else float(est.max_sidelobe),
                    "unit": None,
                    "provenance": Provenance.ESTIMATE.value,
                    "formula": "Max PSF value outside 1.5 * theta_maj",
                },
                "brightness_temp_k": {
                    "value": est.brightness_temp_k,
                    "unit": "K",
                    "provenance": est.sensitivity_provenance.value,
                    "formula": "sigma * 1e-26 * lambda^2 / (2 * k_B * Omega_b)",
                },
                "pb_fwhm_deg": {
                    "value": est.pb_fwhm_deg,
                    "unit": "deg",
                    "provenance": est.pb_provenance.value,
                    "formula": (
                        "OSKAR Gaussian station beam power FWHM = 2*asin(sigma*sqrt(ln 2))"
                        if run.beam_model == "skasim"
                        else "Half-power width of the imaging-weighted station-pair beam"
                    ),
                },
                "las_arcsec": {
                    "value": est.las_arcsec,
                    "unit": "arcsec",
                    "provenance": Provenance.ESTIMATE.value,
                    "formula": "0.983 / L5 (5th percentile projected baseline)",
                },
                "shadow_fraction": {
                    "value": est.shadow_fraction,
                    "unit": None,
                    "provenance": Provenance.ESTIMATE.value,
                    "formula": "Natural weight fraction with projected baseline < D",
                },
                "ms_size_bytes": {
                    "value": est.ms_size_bytes,
                    "unit": "bytes",
                    "provenance": Provenance.ESTIMATE.value,
                    "formula": "N_b * N_t * (N_ch * (48 + 32*has_images) + 120)",
                },
            },
            "sampling": {
                "n_timesteps": est.n_timesteps,
                "n_timesteps_up": est.n_timesteps_up,
                "on_source_time_s": est.on_source_time_s,
                "dump_time_s": run.dump_time_s,
                "density_timesteps": est.density_timesteps,
                "psf_timesteps": est.psf_timesteps,
                "super_weight": est.super_weight,
                "dropped_fraction": est.dropped_fraction,
                "exact": req.exact,
                "gridding": req.gridding,
            },
            "sefd": None
            if run.sefd is None
            else {
                "band": run.sefd.band.id,
                "median_jy": float(np.median(run.sefd.value[run.sefd.value < 1e11]))
                if np.any(run.sefd.value < 1e11)
                else float(np.median(run.sefd.value)),
                "min_jy": float(np.min(run.sefd.value)),
                "max_jy": float(np.max(run.sefd.value[run.sefd.value < 1e11]))
                if np.any(run.sefd.value < 1e11)
                else float(np.max(run.sefd.value)),
                "source": run.sefd.source,
                "note": run.sefd.note,
                "assumptions": run.sefd.assumptions,
                "citations": list(run.sefd.citations),
                "skasim_file": run.sefd.skasim_file,
                "provenance": run.sefd.provenance.value,
            },
            "track": {
                "ha_hours": (est.track.ha_rad * 12.0 / np.pi).tolist(),
                "elevation_deg": est.track.elevation_deg.tolist(),
                "transit_deg": est.track.transit_deg,
                "fraction_below_limit": est.track.fraction_below_limit,
                "min_el_deg": run.min_el_deg,
                "on_source_time_s": est.on_source_time_s,
                "up_segments_ha_hours": [
                    [lo * 12.0 / np.pi, hi * 12.0 / np.pi] for lo, hi in run.up_segments_rad
                ],
                "track_mode": run.track_mode,
            },
            "primary_beam_curve": {
                "theta_deg": theta_grid.tolist(),
                "power": physical_power if run.beam_model == "physical" else parity_power,
                "physical_power": physical_power,
                "skasim_power": parity_power,
                "provenance": primary.provenance.value,
                "valid_down_to_power": primary.valid_down_to_power,
            },
            "smearing": {
                loc: {"bandwidth_peak": float(bw), "time_peak": float(tm)}
                for loc, (bw, tm) in est.smearing.items()
            },
            "detectability": [
                {
                    **(
                        {"model_id": stored[idx].model_id}
                        if idx < len(stored) and stored[idx].descriptor is run.models[idx]
                        else {}
                    ),
                    "name": d.name,
                    "apparent_flux_jy": float(d.apparent_flux_jy),
                    "peak_jy_per_beam": float(d.peak_jy_per_beam),
                    "peak_snr": None if d.peak_snr is None else float(d.peak_snr),
                    "above_5sigma": d.above_5sigma,
                    "larger_than_las": bool(d.larger_than_las),
                }
                for idx, d in enumerate(est.detectability)
            ],
            "model_spectra": model_spectra,
            "checks": [_check_dict(c) for c in est.checks],
            "full_sim_needed": [
                "Iterative CLEAN deconvolution residuals & dynamic range limits",
                "Direction-dependent primary-beam rotation & ionospheric/tropospheric corruption",
                "Exact baseline-dependent calibration & self-calibration convergence",
                "Full visibility-level wide-field w-projection & spectral Taylor imaging",
            ],
        }

    @router.post("/estimate")
    async def api_estimate(req: ObservationRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        async with _compute_semaphore(request):
            if await request.is_disconnected():
                return {}
            return await run_in_threadpool(_sync_estimate, req, store, trusted_local)

    def _sync_solve_time(
        req: SolveTimeRequest, store: SessionStore, trusted_local: bool
    ) -> dict[str, Any]:
        run, _ = _resolve_from_request(req, store, allow_external_paths=trusted_local)
        tag = req.active_tag or run.config.imaging[0].tag
        try:
            est = estimate_observation(
                run,
                tag=tag,
                gridding=req.gridding,
                exact=req.exact,
                precomputed=_cached_uv_weights_psf(run, tag, req.gridding, req.exact),
                channel=req.channel,
            )
        except (ValueError, KeyError, StopIteration) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc
        effective_mode = (
            ("channel" if run.spectral_modes[est.tag] == "cube" else "continuum")
            if req.mode == "auto"
            else req.mode
        )
        current_rms = est.channel_rms_jy if effective_mode == "channel" else est.continuum_rms_jy
        if not current_rms:
            raise HTTPException(
                422, "Solving integration time requires a known positive noise level."
            )

        def at(duration_s: int) -> tuple[float, float]:
            """On-source time and rms of the plan with this duration."""
            observation = {
                **(req.config.get("observation") or {}),
                "observation_time_s": duration_s,
            }
            config = {**req.config, "observation": observation}
            trial, _ = _resolve_from_request(
                req.model_copy(update={"config": config}), store, allow_external_paths=trusted_local
            )
            weights = compute_weights(trial, compute_uv_samples(trial), tag, exact=req.exact)
            _, continuum, channel = _sensitivity(trial, weights, req.channel, tag=tag)
            return trial.on_source_time_s, channel if effective_mode == "channel" else continuum

        # Only the time above the elevation limit integrates: scale it as 1/rms^2, then take the
        # shortest track (same start rule) that contains it. A longer track also changes the uv
        # coverage and so the weighting, so repeat with its own rms.
        on_source_s, rms = run.on_source_time_s, current_rms
        try:
            for _ in range(5):
                wanted_s = solve_time_for_rms(on_source_s, rms, req.target_rms_jy)
                duration_s = max(1, round(observation_time_for_on_source(run, wanted_s)))
                on_source_s, rms = at(duration_s)
                if abs(rms / req.target_rms_jy - 1) < 0.005:
                    break
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc
        return {
            "duration_s": duration_s,
            "on_source_time_s": on_source_s,
            "current_rms_jy": current_rms,
            "target_rms_jy": req.target_rms_jy,
            # The longest track (30 d) may not be enough; a few seconds may be more than enough.
            "reached_rms_jy": rms,
            "reached": bool(rms <= req.target_rms_jy * 1.01),
            "mode": effective_mode,
            "provenance": est.sensitivity_provenance.value,
        }

    @router.post("/solve-time")
    async def api_solve_time(req: SolveTimeRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        async with _compute_semaphore(request):
            if await request.is_disconnected():
                return {}
            return await run_in_threadpool(_sync_solve_time, req, store, trusted_local)

    def _sync_psf(
        req: ObservationRequest, store: SessionStore, trusted_local: bool
    ) -> dict[str, Any]:
        run, _ = _resolve_from_request(req, store, allow_external_paths=trusted_local)
        tag = req.active_tag or run.config.imaging[0].tag
        try:
            _, weights, psf = _cached_uv_weights_psf(run, tag, req.gridding, req.exact)
        except (ValueError, KeyError, StopIteration) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc
        # Keep five major-axis beamwidths on either side of the peak.
        full_n = psf.image.shape[0]
        crop_n = min(
            2 * int(np.clip(np.ceil(5 * psf.maj_arcsec / psf.cell_arcsec), 32, 128)), full_n
        )
        s0 = (full_n - crop_n) // 2
        patch = np.ascontiguousarray(
            psf.image[s0 : s0 + crop_n, s0 : s0 + crop_n], dtype=np.float32
        )
        # Finer, exactly resampled copy of the same field for display when the main lobe
        # spans only a few measurement pixels.
        fine, k = display_psf_patch(psf, crop_n, req.gridding)
        display = (
            {
                "display_size": int(fine.shape[0]),
                "display_cell_arcsec": float(psf.cell_arcsec) / k,
                "display_image_b64": base64.b64encode(np.ascontiguousarray(fine).tobytes()).decode(
                    "ascii"
                ),
            }
            if fine is not None
            else {}
        )
        return {
            **display,
            "size": crop_n,
            "minuv_lambda": float(weights.density.minuv),
            "maxuv_lambda": float(weights.density.maxuv),
            "cell_arcsec": float(psf.cell_arcsec),
            "maj_arcsec": float(psf.maj_arcsec),
            "min_arcsec": float(psf.min_arcsec),
            "pa_deg": float(psf.pa_deg),
            "max_sidelobe": None if psf.max_sidelobe is None else float(psf.max_sidelobe),
            "n_timesteps": int(psf.n_timesteps),
            "cut_maj": psf.major_cut.tolist(),
            "cut_min": psf.minor_cut.tolist(),
            "uv_edges": psf.uv_edges.tolist(),
            "natural_weight_histogram": psf.natural_weight_histogram.tolist(),
            "weight_histogram": psf.weight_histogram.tolist(),
            "image_b64": base64.b64encode(patch.tobytes()).decode("ascii"),
            "provenance": Provenance.ESTIMATE.value,
        }

    @router.post("/psf")
    async def api_psf(req: ObservationRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        async with _compute_semaphore(request):
            if await request.is_disconnected():
                return {}
            return await run_in_threadpool(_sync_psf, req, store, trusted_local)

    def _sync_uv(
        req: ObservationRequest, store: SessionStore, trusted_local: bool
    ) -> dict[str, Any]:
        run, _ = _resolve_from_request(req, store, allow_external_paths=trusted_local)
        tag = req.active_tag or run.config.imaging[0].tag
        try:
            run.imaging_geometry(tag)
            run.check_sensitivity()
            uv, qmin, qmax = _cached_uv_samples(run)
        except (ValueError, KeyError, StopIteration) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc
        u_flat = np.asarray(uv.u, dtype=np.float32).ravel()
        v_flat = np.asarray(uv.v, dtype=np.float32).ravel()
        n_total = len(u_flat)
        max_points = 36_000
        if n_total > max_points:
            idx = np.linspace(0, n_total - 1, max_points, dtype=int)
            u_pts = u_flat[idx]
            v_pts = v_flat[idx]
        else:
            u_pts = u_flat
            v_pts = v_flat
        return {
            "bmin_m": run.array.bmin_m,
            "bmax_m": run.array.bmax_m,
            "u": u_pts.tolist(),
            "v": v_pts.tolist(),
            "n_total": int(n_total),
            "n_returned": int(len(u_pts)),
            "n_timesteps": int(uv.n_timesteps),
            "subband_freqs_mhz": uv.frequencies_mhz.tolist(),
            "umax_lambda": float(uv.umax),
            "umin_lambda": qmin,
            "qmin_lambda": qmin,
            "qmax_lambda": qmax,
            "provenance": Provenance.ESTIMATE.value,
        }

    @router.post("/uv")
    async def api_uv(req: ObservationRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        async with _compute_semaphore(request):
            if await request.is_disconnected():
                return {}
            return await run_in_threadpool(_sync_uv, req, store, trusted_local)

    def _sync_preview(req: PreviewRequest, store: SessionStore, trusted_local: bool) -> Response:
        run, stored = _resolve_from_request(req, store, allow_external_paths=trusted_local)
        tag = req.active_tag or run.config.imaging[0].tag
        explicit_flux = req.config.get("source_flux_jy") is not None
        session_managed = req.session_id is not None or req.model_ids is not None
        try:
            gkey = _geometry_key(run, tag, req.gridding, req.exact)
            _, weights, psf = _cached_uv_weights_psf(run, tag, req.gridding, req.exact, key=gkey)
            _, cont_rms, chan_rms = _sensitivity(run, weights, req.channel, tag=tag)
            primary = resolve_primary_beam(run, weights=weights)
            prev = render_sky_preview(
                run,
                tag,
                psf,
                weights,
                cont_rms,
                channel_rms_jy=chan_rms,
                gridding=req.gridding,
                exact=req.exact,
                size=req.size,
                zoom=req.zoom,
                center_l_deg=req.center_l_deg,
                center_m_deg=req.center_m_deg,
                view=req.view,
                channel=req.channel,
                noise=req.noise,
                seed=req.seed,
                models=run.models if (session_managed and not explicit_flux) else None,
                uv_grid_cache=partial(_cached_preview_grid, gkey),
                residuals=req.residuals,
                smearing=req.smearing,
                calibration=CalibrationErrors(**req.calibration.model_dump())
                if req.calibration
                else None,
                pb_corrected=req.pb_corrected,
                pb_cutoff=req.pb_cutoff,
                effective_beam=primary,
            )
        except (ValueError, KeyError, StopIteration) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc

        arr = np.ascontiguousarray(prev.image, dtype=np.float32)
        plan_noise = run.config.noise_injection.enabled or run.config.noise_rms_start is not None
        noise_drawn = (
            req.view in ("restored", "dirty")
            and (plan_noise if req.noise is None else req.noise)
            and bool(cont_rms)
        )
        chan_freq = float(prev.frequencies_mhz[0]) if req.channel is not None else None
        freq_hz = (chan_freq or run.config.observation.frequency_mhz) * 1e6
        scale = run.channel_frequencies_mhz.mean() / chan_freq if chan_freq else 1.0
        geo = run.geometries[tag]
        footprints = []
        for entry in stored:
            fp = _model_footprint(
                entry.descriptor, float(run.center.ra.deg), float(run.center.dec.deg)
            )
            if fp is not None and len(footprints) < 24:
                compact_fp = dict(fp)
                for k_fp in ("min_l_deg", "max_l_deg", "min_m_deg", "max_m_deg"):
                    if k_fp in compact_fp and compact_fp[k_fp] is not None:
                        compact_fp[k_fp] = round(float(compact_fp[k_fp]), 5)
                if "corners_lm" in compact_fp and compact_fp["corners_lm"] is not None:
                    compact_fp["corners_lm"] = [
                        [round(float(lv), 5), round(float(mv), 5)]
                        for lv, mv in compact_fp["corners_lm"]
                    ]
                footprints.append(
                    {
                        "model_id": entry.model_id,
                        "name": entry.descriptor.name,
                        "color_index": entry.color_index,
                        **compact_fp,
                    }
                )
        if not prev.pb_corrected and not np.isfinite(arr).all():
            arr = np.nan_to_num(arr.copy(), copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        def _f(val: float) -> float:
            v = float(val)
            return v if np.isfinite(v) else 0.0

        finite = arr[np.isfinite(arr)] if prev.pb_corrected else arr
        meta = {
            "size": int(arr.shape[0]),
            "sigma_jy": _f(prev.sigma_jy),
            "expected_sigma_jy": _f(prev.expected_sigma_jy),
            # Full-resolution image noise (zoom-independent), whether or not it is drawn.
            "image_sigma_jy": _image_sigma_jy(run, req.view, req.channel, cont_rms, chan_rms, tag),
            "noise_drawn": bool(noise_drawn),
            "pixel_averaged": bool(prev.pixel_averaged),
            "cell_arcsec": _f(prev.cell_arcsec),
            "center_l_deg": _f(prev.center_l_deg),
            "center_m_deg": _f(prev.center_m_deg),
            "fov_deg": _f(prev.fov_deg),
            "active_fov_deg": _f(geo.effective_fov_deg),
            "active_tag": tag,
            "stokes": prev.stokes,
            "pb_fwhm_deg": _f(primary.fwhm_deg(freq_hz)),
            "beam_model": run.beam_model,
            "pb_corrected": prev.pb_corrected,
            "pb_cutoff": prev.pb_cutoff,
            "pb_profile": preview_beam_profile(
                primary, prev.frequencies_mhz, prev.frequency_shares, prev.pb_cutoff
            ),
            "simulation_fov_deg": _f(run.simulation_fov_deg),
            "center_ra_deg": _f(run.center.ra.deg),
            "center_dec_deg": _f(run.center.dec.deg),
            "psf_maj_arcsec": _f(
                prev.beam_maj_arcsec if prev.beam_maj_arcsec is not None else psf.maj_arcsec * scale
            ),
            "psf_min_arcsec": _f(
                prev.beam_min_arcsec if prev.beam_min_arcsec is not None else psf.min_arcsec * scale
            ),
            "psf_pa_deg": _f(prev.beam_pa_deg if prev.beam_pa_deg is not None else psf.pa_deg),
            "unit": prev.unit,
            "view": prev.view,
            "gridding": prev.gridding,
            "channel": prev.channel,
            "channel_freq_mhz": _f(chan_freq) if chan_freq is not None else None,
            "n_output_channels": effective_cube_channels(run, tag),
            "vmin": float(np.min(finite)) if finite.size else 0.0,
            "vmax": float(np.max(finite)) if finite.size else 0.0,
            "footprints": footprints,
            "provenance": Provenance.ESTIMATE.value,
            "residuals": _residual_meta(prev.residuals),
            "smearing": _smearing_meta(prev.smearing),
            "calibration": asdict(prev.calibration) if prev.calibration is not None else None,
        }
        return Response(
            content=np.asarray(arr, dtype="<f4").tobytes(),
            media_type="application/octet-stream",
            headers={
                "X-Preview-Meta": json.dumps(meta, allow_nan=False, separators=(",", ":")),
                "Access-Control-Expose-Headers": "X-Preview-Meta",
            },
        )

    @router.post("/preview")
    async def api_preview(req: PreviewRequest, request: Request) -> Response:
        store = _store(request)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        async with _compute_semaphore(request):
            if await request.is_disconnected():
                return Response(status_code=499)
            return await _run_while_connected(request, _sync_preview, req, store, trusted_local)

    def _sync_preview_fits(
        req: PreviewRequest, store: SessionStore, trusted_local: bool
    ) -> Response:
        run, _ = _resolve_from_request(req, store, allow_external_paths=trusted_local)
        tag = req.active_tag or run.config.imaging[0].tag
        explicit_flux = req.config.get("source_flux_jy") is not None
        session_managed = req.session_id is not None or req.model_ids is not None
        try:
            gkey = _geometry_key(run, tag, req.gridding, req.exact)
            _, weights, psf = _cached_uv_weights_psf(run, tag, req.gridding, req.exact, key=gkey)
            _, cont_rms, chan_rms = _sensitivity(run, weights, req.channel, tag=tag)
            fits_bytes, is_cube, n_chan = render_sky_preview_fits(
                run,
                tag,
                psf,
                weights,
                cont_rms,
                channel_rms_jy=chan_rms,
                gridding=req.gridding,
                exact=req.exact,
                size=req.size,
                zoom=req.zoom,
                center_l_deg=req.center_l_deg,
                center_m_deg=req.center_m_deg,
                view=req.view,
                channel=req.channel,
                noise=req.noise,
                seed=req.seed,
                models=run.models if (session_managed and not explicit_flux) else None,
                uv_grid_cache=partial(_cached_preview_grid, gkey),
                residuals=req.residuals,
                smearing=req.smearing,
                calibration=CalibrationErrors(**req.calibration.model_dump())
                if req.calibration
                else None,
                pb_corrected=req.pb_corrected,
                pb_cutoff=req.pb_cutoff,
            )
        except (ValueError, KeyError, StopIteration) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc

        safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag).strip("_") or "pass"
        kind = "cube" if is_cube else (f"ch{req.channel + 1}" if req.channel is not None else "2d")
        filename = f"skasim-{safe_tag}-{req.view}-{kind}.fits"
        return Response(
            content=fits_bytes,
            media_type="application/fits",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Fits-Cube": "1" if is_cube else "0",
                "X-Fits-Channels": str(n_chan),
                "Access-Control-Expose-Headers": (
                    "Content-Disposition, X-Fits-Cube, X-Fits-Channels"
                ),
            },
        )

    @router.post("/preview/fits")
    async def api_preview_fits(req: PreviewRequest, request: Request) -> Response:
        store = _store(request)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        async with _export_semaphore(request):
            if await request.is_disconnected():
                return Response(status_code=499)
            return await run_in_threadpool(_sync_preview_fits, req, store, trusted_local)

    @router.get("/models/{model_id}/catalogue")
    def catalogue(model_id: str, session_id: str, request: Request):
        store = _store(request)
        if store.allow_local_paths and not _is_trusted_loopback_request(request):
            raise HTTPException(
                403, "Localhost catalogue access requires a direct loopback request."
            )
        entries = store.list_models(session_id)
        entry = next((m for m in entries if m.model_id == model_id), None)
        if entry is None:
            raise HTTPException(404, "This sky model is no longer on the server. Load it again.")
        if entry.descriptor.kind != "component_sky_model":
            raise HTTPException(422, "Only component sky models have a catalogue")
        return entry.descriptor.catalogue_json()

    @router.post("/sefd/generate")
    def generate_sefd(req: SEFDRequest):
        try:
            array = get_array(req.telescope, req.telescope_version)
            table, text = generated_sefd_json(
                array, req.frequency_mhz, req.bandwidth_mhz, req.low_model
            )
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, error_text(exc)) from exc
        filename = (
            table.skasim_file.rsplit("/", 1)[-1]
            if table.skasim_file
            else generated_sefd_name(array, req.frequency_mhz)
        )
        return {
            "filename": filename,
            "json": text,
            "n_stations": len(table.value),
            "band": table.band.id,
            "provenance": table.provenance.value,
        }

    def _export_config(req: ConfigExportRequest, request: Request) -> dict[str, Any]:
        """SKASim config for the plan, plus every file it references.

        Catalogues the planner generates go to ``catalogues``. ``files`` maps every other
        relative path in the config to its source: a file or CASA directory in the session
        store, an in-memory model (the demos) that is written as FITS on demand, or the text of
        an SEFD table. Paths
        outside the session (attached from the server's disk) stay absolute in the config and
        are listed under ``external``.
        """
        config = dict(req.config)
        catalogues: dict[str, list[dict[str, Any]]] = {}
        files: dict[str, Path | SkyModelDescriptor | str] = {}
        external: list[str] = []
        component_catalogue_count = 0

        used_paths: set[str] = set()

        def claim(path: str) -> str:
            """Reserve a bundle path, appending ``_2``, ``_3``, ... before the suffix on clashes.

            Every relative path written to the bundle (moved copies, session files, generated
            catalogues) goes through here, so no two models can share a name in any order.
            """
            pure = PurePosixPath(path)
            head, suffix = str(pure.with_suffix("")), pure.suffix
            candidate, n = path, 2
            while candidate in used_paths or candidate in files or candidate in catalogues:
                candidate = f"{head}_{n}{suffix}"
                n += 1
            used_paths.add(candidate)
            return candidate

        def ref(entry: StoredModel, value: str, model: SkyModelDescriptor) -> str:
            path = entry.export_path(value)
            if Path(path).is_absolute():
                external.append(path)
                return path
            source: Path | SkyModelDescriptor = model if entry.file_path is None else Path(value)
            existing = files.get(path)
            if existing is source or (isinstance(existing, Path) and existing == source):
                return path
            path = claim(path)
            files[path] = source
            return path

        def new_path(
            entry: StoredModel, value: str | None, *, suffix: str, extra_tag: str = ""
        ) -> str:
            raw_name = Path(value).name if value else entry.descriptor.name
            if value and entry.session_dir is not None and Path(value).parent == entry.session_dir:
                raw_name = raw_name.split("_", 1)[-1]
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(raw_name).stem).strip("._-") or "model"
            if extra_tag and not stem.lower().endswith(extra_tag.lower()):
                stem = f"{stem}{extra_tag}"
            moved = entry.is_moved and not stem.endswith("_moved")
            base = f"models/{stem}_moved" if moved else f"models/{stem}"
            return claim(f"{base}{suffix}")

        if not config.get("models") and req.session_id:
            entries, _ = _without_unusable_demos(
                _store(request).selected_entries(req.session_id, req.model_ids), config
            )
            models = []
            components = []
            for entry in entries:
                d = entry.descriptor

                if d.kind == "alpha":
                    raise HTTPException(
                        422, "Attach the spectral-index map to a Stokes I image before export."
                    )
                if d.kind == "component_sky_model":
                    path = (
                        new_path(entry, d.path, suffix=".json")
                        if entry.is_moved
                        else entry.export_path(d.path)
                    )
                    components.append((path, d, entry))
                elif entry.is_moved or d.converted or (d.alpha is not None and d.alpha.converted):
                    # The original file has the old position, or is one SKASim cannot read: write a
                    # new FITS file into the run bundle instead of referring to it.
                    path = new_path(entry, d.path, suffix=".fits")
                    files[path] = d
                    if d.kind == "spectral_cube":
                        models.append({"type": "spectral_cube", "cube": path})
                    elif d.kind == "continuum_i_alpha":
                        assert d.alpha is not None
                        alpha_path = new_path(
                            entry, d.alpha.path, suffix=".fits", extra_tag="_alpha"
                        )
                        files[alpha_path] = d.alpha
                        models.append(
                            {
                                "type": "continuum_i_alpha",
                                "stokes_i": path,
                                "alpha": alpha_path,
                                "reference_frequency_hz": d.reference_frequency_hz,
                            }
                        )
                    elif d.kind == "casa_taylor_terms" and d.alpha is not None:
                        alpha_path = new_path(
                            entry, d.alpha.path, suffix=".fits", extra_tag="_alpha"
                        )
                        files[alpha_path] = d.alpha
                        models.append(
                            {
                                "type": "continuum_i_alpha",
                                "stokes_i": path,
                                "alpha": alpha_path,
                                "reference_frequency_hz": d.reference_frequency_hz or 1.4e9,
                            }
                        )
                    else:
                        models.append({"type": "static_stokes_maps", "stokes_i": path})
                else:
                    path = ref(entry, d.path, d)
                    if d.kind == "spectral_cube":
                        models.append({"type": d.kind, "cube": path})
                    elif d.kind == "continuum_i_alpha":
                        models.append(
                            {
                                "type": d.kind,
                                "stokes_i": path,
                                "alpha": ref(entry, d.alpha.path, d.alpha),
                                "reference_frequency_hz": d.reference_frequency_hz,
                            }
                        )
                    elif d.kind == "casa_taylor_terms":
                        casa_entry: dict[str, Any] = {
                            "type": "casa_taylor_terms",
                            "tt0": path,
                            "reference_frequency_hz": d.reference_frequency_hz or 1.4e9,
                        }
                        if d.alpha is not None and d.alpha.path:
                            casa_entry["tt1"] = ref(entry, d.alpha.path, d.alpha)
                        models.append(casa_entry)
                    else:
                        models.append({"type": d.kind, "stokes_i": path})
            component_catalogue_count = len(components)
            if components:
                if len(components) > 1 and not req.merge_catalogues:
                    raise HTTPException(
                        422,
                        f"SKASim allows at most one component_sky_model entry "
                        f"({len(components)} enabled). Enable 'Merge component catalogues' "
                        "or disable extra catalogues before export.",
                    )
                if len(components) > 1:
                    path = claim("models/combined_catalogue.json")
                    catalogues[path] = [row for _, d, _ in components for row in d.catalogue_json()]
                else:
                    path, d_single, entry_single = components[0]
                    if entry_single.is_moved:
                        catalogues[path] = d_single.catalogue_json()  # claimed by moved_path
                    elif entry_single.file_path is None or d_single.converted:
                        # No file on disk that SKASim can read: write the catalogue here.
                        name = Path(path).name
                        path = claim(f"models/{name}" if Path(path).is_absolute() else path)
                        catalogues[path] = d_single.catalogue_json()
                    else:
                        path = ref(entry_single, d_single.path, d_single)
                models.insert(0, {"type": "component_sky_model", "path": path})
            if models:
                for key in (
                    "source_flux_jy",
                    "stokes_q_jy",
                    "stokes_u_jy",
                    "stokes_v_jy",
                    "fits_image",
                    "sky_file",
                    "catalog",
                ):
                    config.pop(key, None)
                config["models"] = models
        noise = config.get("noise_injection")
        if isinstance(noise, dict) and isinstance(table := noise.get("sefd_file"), str) and table:
            trusted = _store(request).allow_local_paths and _is_trusted_loopback_request(request)
            try:
                source = sefd_file_source(
                    SimConfig.model_validate(config),
                    low_model=req.low_model,
                    base_dir=".",
                    allow_external_paths=trusted,
                )
            except (ValidationError, ValueError, KeyError) as exc:
                raise HTTPException(status_code=422, detail=error_text(exc)) from exc
            if source is None:
                external.append(table)
            else:
                pure = PurePosixPath(table)
                if pure.is_absolute() or pure.parts[:1] == ("~",) or ".." in pure.parts:
                    table = f"data/sefd/{pure.name}"
                table = claim(table)
                files[table] = source
                config["noise_injection"] = {**noise, "sefd_file": table}
        try:
            text = export_skasim_config(config, extra_flags=req.extra_flags)
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc
        return {
            "json": text,
            "catalogues": catalogues,
            "component_catalogue_count": component_catalogue_count,
            "files": files,
            "external": external,
        }

    @router.post("/config/export")
    def api_config_export(req: ConfigExportRequest, request: Request) -> dict[str, Any]:
        out = _export_config(req, request)
        parsed = json.loads(out["json"])
        sefd_path = (parsed.get("noise_injection") or {}).get("sefd_file")
        manifest = [
            {
                "path": p,
                "source": "generated",
                "sources": len(rows),
                # The bundle writes the catalogue exactly like this.
                "bytes": len(json.dumps(rows, indent=2).encode()),
            }
            for p, rows in out["catalogues"].items()
        ] + [
            {
                "path": p,
                "source": "sefd" if p == sefd_path else "session",
                "sources": None,
                "bytes": _bundle_bytes(src),
            }
            for p, src in out["files"].items()
        ]
        return {
            "json": out["json"],
            "parsed": parsed,
            "catalogues": out["catalogues"],
            "component_catalogue_count": out["component_catalogue_count"],
            "files": manifest,
            "external_files": out["external"],
        }

    @router.post("/config/bundle")
    def api_config_bundle(req: ConfigBundleRequest, request: Request) -> Response:
        """Zip of the config and every relative file it references, ready to run."""
        out = _export_config(req, request)
        text = out["json"]
        if req.config_text is not None:
            try:
                json.loads(req.config_text)
            except json.JSONDecodeError as exc:
                raise HTTPException(422, f"Invalid config JSON: {exc}") from exc
            text = req.config_text
        root = req.folder or "skasim-plan"
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", root) or root in (".", ".."):
            raise HTTPException(422, "Invalid bundle folder name.")
        missing = [
            p for p, src in out["files"].items() if isinstance(src, Path) and not src.exists()
        ]
        if missing:
            raise HTTPException(
                410, f"Sky-model files are no longer on the server: {', '.join(missing)}"
            )
        spool = tempfile.SpooledTemporaryFile(max_size=64 * 1024 * 1024)
        with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            zf.writestr(f"{root}/skasim-plan.json", text)
            for path, rows in out["catalogues"].items():
                zf.writestr(f"{root}/{path}", json.dumps(rows, indent=2))
            for path, src in out["files"].items():
                if isinstance(src, SkyModelDescriptor):  # in-memory demo model
                    try:
                        zf.writestr(f"{root}/{path}", model_fits_bytes(src))
                    except ValueError as exc:
                        raise HTTPException(422, error_text(exc)) from exc
                elif isinstance(src, str):
                    zf.writestr(f"{root}/{path}", src)
                elif src.is_dir():  # CASA image directories
                    for f in sorted(src.rglob("*")):
                        if f.is_file():
                            zf.write(f, f"{root}/{path}/{f.relative_to(src).as_posix()}")
                else:
                    zf.write(src, f"{root}/{path}")
        size = spool.tell()
        spool.seek(0)

        def chunks():
            try:
                while block := spool.read(1024 * 1024):
                    yield block
            finally:
                spool.close()

        return StreamingResponse(
            chunks(),
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{root}.zip"',
                "Content-Length": str(size),
            },
        )

    @router.post("/config/import")
    def api_config_import(req: ConfigImportRequest, request: Request) -> dict[str, Any]:
        store = _store(request)
        _verify_mutation_origin(request, store)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        base_dir = Path(".")
        raw_text = req.raw_json
        if req.config_path:
            _verify_local_request(request, store)
            try:
                cfg_file = Path(req.config_path).expanduser().resolve()
                if not cfg_file.is_file():
                    raise HTTPException(
                        status_code=404, detail="Requested SKASim config file not found."
                    )
                raw_text = cfg_file.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise HTTPException(422, f"{cfg_file.name} is not UTF-8 text.") from exc
            except (OSError, ValueError) as exc:
                name = Path(req.config_path).name
                raise HTTPException(422, f"Cannot read {name}: {error_text(exc)}") from exc
            base_dir = cfg_file.parent
        if not raw_text:
            raise HTTPException(status_code=422, detail="Provide raw_json or config_path.")

        dump_time_s: float | None = None
        extra_checks: list[DiagnosticCheck] = []
        try:
            parsed_raw = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid JSON: {exc}") from exc
        except RecursionError as exc:
            raise HTTPException(status_code=422, detail="Invalid JSON: nested too deeply.") from exc

        sanitized_text = raw_text
        if isinstance(parsed_raw, dict) and isinstance(parsed_raw.get("observation"), dict):
            obs_dict = parsed_raw["observation"]
            if "integration_time_s" in obs_dict:
                integ = obs_dict.pop("integration_time_s")
                note = ""
                if isinstance(integ, (int, float)) and not isinstance(integ, bool) and integ > 0:
                    dump_time_s = float(min(integ, MAX_DUMP_TIME_S))
                    if integ > MAX_DUMP_TIME_S:
                        note = f", the planner's maximum instead of {integ:g} s,"
                extra_checks.append(
                    DiagnosticCheck(
                        severity=CheckSeverity.WARNING,
                        source="SKASim config",
                        message=(
                            "observation.integration_time_s is not accepted by SKASim's ObsConfig; "
                            f"mapped to planner dump time ({dump_time_s or DUMP_TIME_S:g} s{note}) "
                            "and omitted from SKASim export."
                        ),
                        field="observation.integration_time_s",
                        code="ignored_integration_time",
                    )
                )
                sanitized_text = json.dumps(parsed_raw)

        # In localhost mode, if the browser uploaded a config JSON without its parent path,
        # look for the matching directory under cwd so relative sky models resolve automatically.
        if not req.config_path and trusted_local:
            rel_paths = _extract_relative_model_paths(parsed_raw)
            located = _locate_config_base_dir(
                filename=req.filename, raw_text=raw_text, rel_paths=rel_paths
            )
            if located is not None:
                base_dir = located

        try:
            cfg, checks = import_skasim_config(
                sanitized_text,
                base_dir=base_dir,
                allow_external_paths=trusted_local,
            )
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc
        try:
            get_array(cfg.telescope, cfg.telescope_version)
        except KeyError as exc:
            raise HTTPException(422, f"Unknown telescope {cfg.telescope!r}.") from exc
        except ValueError as exc:
            raise HTTPException(422, error_text(exc)) from exc
        checks = [*extra_checks, *checks]
        config = cfg.model_dump(mode="json", exclude_none=True, exclude_unset=True)
        # Resolve a relative SEFD file on disk if it exists under base_dir.
        ni = config.get("noise_injection")
        if isinstance(ni, dict) and isinstance(ni.get("sefd_file"), str) and trusted_local:
            sf = Path(ni["sefd_file"]).expanduser()
            if not sf.is_absolute() and (base_dir / sf).is_file():
                ni["sefd_file"] = str((base_dir / sf).resolve())
        flags = {}
        for block, imaging in zip(config.get("imaging", []), cfg.imaging, strict=False):
            if imaging.imager == "wsclean":
                imported = extra_from_import(block)
                flags[imaging.tag] = imported.extra
                if "wsclean_command" in block:
                    block["wsclean_command"] = imported.cmd

        out: dict[str, Any] = {
            "config": config,
            "extra_flags": flags,
            "checks": [_check_dict(c) for c in checks],
        }
        if dump_time_s is not None:
            out["dump_time_s"] = dump_time_s
        if req.parse_only:
            return out

        # The new models go into a new session, so a failure leaves the current one as it was.
        sid = store.get_or_create().session_id
        loaded: list[StoredModel] = []
        problems: list[dict[str, str]] = []
        entries: list[Any] = [*cfg.models]
        for value in (cfg.sky_file, cfg.catalog):
            if value:
                key = "path" if value == cfg.sky_file else "catalog"
                entries.append(ComponentSkyModelEntry(type="component_sky_model", **{key: value}))
        if cfg.fits_image:
            image = {"type": "static_stokes_maps", "stokes_i": cfg.fits_image}
            entries.append(StaticStokesMapsModelEntry(**image))
        for entry in entries:
            name = _config_model_name(entry)
            try:
                if not trusted_local:
                    raise ValueError("this server does not read files by path")
                loaded.append(_load_config_model(store, sid, entry, base_dir))
            except FileNotFoundError:
                problems.append({"name": name, "reason": "not found on the server"})
            except (OSError, ValueError, KeyError) as exc:
                problems.append({"name": name, "reason": error_text(exc)})
        if problems:
            # Keep the config's own list, so that exporting the plan does not change it.
            for model in loaded:
                store.delete_model(sid, model.model_id)
            loaded = []
        elif entries:
            for key in ("models", "sky_file", "fits_image"):
                config.pop(key, None)
        store.drop(req.session_id)
        out["session_id"] = sid
        out["models"] = [_serialize_stored_model(m) for m in loaded]
        out["models_not_loaded"] = problems
        return out

    def _sync_export_summary(
        req: SummaryExportRequest, store: SessionStore, trusted_local: bool
    ) -> Response:
        run, _ = _resolve_from_request(req, store, allow_external_paths=trusted_local)
        tag = req.active_tag or run.config.imaging[0].tag
        try:
            est = estimate_observation(
                run,
                tag=tag,
                gridding=req.gridding,
                exact=req.exact,
                precomputed=_cached_uv_weights_psf(run, tag, req.gridding, req.exact),
                channel=req.channel,
            )
        except (ValueError, KeyError, StopIteration) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc
        if req.format == "json":
            data = build_summary_dict(
                run, est, title=req.title, exact=req.exact, gridding=req.gridding
            )
            return Response(
                content=json.dumps(data, indent=2),
                media_type="application/json",
            )
        md = render_summary_markdown(
            run, est, title=req.title, exact=req.exact, gridding=req.gridding
        )
        return Response(content=md, media_type="text/markdown; charset=utf-8")

    @router.post("/export/summary")
    async def api_export_summary(req: SummaryExportRequest, request: Request) -> Response:
        store = _store(request)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        async with _compute_semaphore(request):
            if await request.is_disconnected():
                return Response(status_code=499)
            return await run_in_threadpool(_sync_export_summary, req, store, trusted_local)

    @router.post("/session/export")
    def api_session_export(req: SessionExportRequest) -> dict[str, Any]:
        try:
            return {"json": serialize_planner_session(req.state, req.ui, req.sky_models)}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc

    @router.post("/session/import")
    def api_session_import(req: SessionImportRequest) -> dict[str, Any]:
        try:
            return deserialize_planner_session(req.raw_json)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc

    @router.post("/wsclean-commands")
    def api_wsclean_commands(req: ObservationRequest, request: Request) -> dict[str, Any]:
        """The WSClean command SKASim runs for each imaging pass (SKASim rule), and a script."""
        store = _store(request)
        trusted_local = store.allow_local_paths and _is_trusted_loopback_request(request)
        run, _ = _resolve_from_request(req, store, allow_external_paths=trusted_local)
        try:
            return wsclean_commands_payload(run, title=req.title)
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=error_text(exc)) from exc

    return router
