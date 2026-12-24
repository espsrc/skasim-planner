"""Pydantic request and response schemas for the skasim-planner REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..models import MAX_BACKGROUND_HOSTS, InlineSourceInput
from ..skasim_adapter import DUMP_TIME_S, BeamModel

#: Longest integration per visibility the planner accepts.
MAX_DUMP_TIME_S = 3600.0


class ObservationRequest(BaseModel):
    """Common planner payload shared by /resolve, /estimate, /psf, /uv, /preview."""

    model_config = ConfigDict(extra="ignore")

    config: dict[str, Any]
    beam_model: BeamModel = "physical"
    flagged_stations: list[int] = Field(default_factory=list)
    dump_time_s: float = Field(default=DUMP_TIME_S, gt=0.0, le=MAX_DUMP_TIME_S, allow_inf_nan=False)
    active_tag: str | None = None
    track_mode: Literal["centred", "skasim_culmination_start"] = "centred"
    low_model: Literal["braun2019_anchored", "skasim_flat", "poc_v21"] = "braun2019_anchored"
    gridding: Literal["kaiser_bessel", "nearest"] = "kaiser_bessel"
    exact: bool = False
    min_el_deg: float = Field(default=15.0, ge=0.0, lt=90.0, allow_inf_nan=False)
    legacy_half_channel_offset: bool = False
    channel: int | None = None
    session_id: str | None = None
    model_ids: list[str] | None = None
    extra_flags: dict[str, str] | None = None
    title: str = "SKA Observation Plan"


class CalibrationRequest(BaseModel):
    amp_rms_pct: float = Field(default=2.0, ge=0.0, le=100.0)
    phase_rms_deg: float = Field(default=5.0, ge=0.0, le=180.0)
    interval_s: float | None = Field(default=60.0, gt=0.0, allow_inf_nan=False)
    seed: int = Field(default=1, ge=0, le=2**32 - 1)


class PreviewRequest(ObservationRequest):
    view: Literal["restored", "dirty", "apparent", "model"] = "restored"
    size: int = Field(default=256, ge=64, le=1024)
    zoom: float = Field(default=1.0, gt=0.0, le=1024.0, allow_inf_nan=False)
    center_l_deg: float = Field(default=0.0, ge=-180.0, le=180.0, allow_inf_nan=False)
    center_m_deg: float = Field(default=0.0, ge=-180.0, le=180.0, allow_inf_nan=False)
    seed: int = 1
    pb_corrected: bool = False
    pb_cutoff: float | None = Field(default=None, ge=0.0, lt=1.0, allow_inf_nan=False)
    noise: bool | None = None
    # Restored view: draw what CLEAN leaves behind (flux outside the image and below the CLEAN
    # depth). The dirty view always draws every source and ignores it.
    residuals: bool = False
    # Observed views: include realistic anisotropic bandwidth and time-average smearing.
    smearing: bool = False
    calibration: CalibrationRequest | None = None


class SolveTimeRequest(ObservationRequest):
    target_rms_jy: float = Field(gt=0.0, allow_inf_nan=False)
    mode: Literal["auto", "continuum", "channel"] = "auto"


class LocalModelRequest(BaseModel):
    session_id: str | None = None
    path: str
    kind: Literal[
        "auto", "catalogue", "static_stokes_maps", "casa_taylor_terms", "spectral_cube", "alpha"
    ] = "auto"
    reference_frequency_hz: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    attach_to_model_id: str | None = None


class InlineBuilderRequest(BaseModel):
    session_id: str | None = None
    model_id: str | None = None
    name: str = "Custom sources"
    center_ra_deg: float = Field(ge=0.0, lt=360.0, allow_inf_nan=False)
    center_dec_deg: float = Field(ge=-90.0, le=90.0, allow_inf_nan=False)
    sources: list[InlineSourceInput] = Field(min_length=1)


class DemoLoadRequest(BaseModel):
    session_id: str | None = None
    center: str | None = None
    center_ra_deg: float | None = Field(default=None, ge=0.0, lt=360.0, allow_inf_nan=False)
    center_dec_deg: float | None = Field(default=None, ge=-90.0, le=90.0, allow_inf_nan=False)
    config: dict[str, Any] | None = None


class BackgroundSourcesRequest(BaseModel):
    extended_agn: bool = True
    session_id: str | None = None
    pb_fraction: float | None = Field(default=None, gt=0.0, le=2.0, allow_inf_nan=False)
    field_diameter_deg: float | None = Field(default=None, gt=0.0, le=179.0, allow_inf_nan=False)
    n_sources: int | None = Field(default=None, ge=1, le=MAX_BACKGROUND_HOSTS)
    density_per_deg2: float | None = Field(default=None, gt=0.0, le=1e7, allow_inf_nan=False)
    seed: int = Field(default=1, ge=1, le=1_000_000)
    center_ra_deg: float | None = Field(default=None, ge=0.0, lt=360.0, allow_inf_nan=False)
    center_dec_deg: float | None = Field(default=None, ge=-90.0, le=90.0, allow_inf_nan=False)
    frequency_mhz: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    pb_fwhm_deg: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    config: dict[str, Any] | None = None
    track_mode: Literal["centred", "skasim_culmination_start"] = "centred"
    beam_model: BeamModel = "physical"
    flagged_stations: list[int] = Field(default_factory=list)
    low_model: Literal["braun2019_anchored", "skasim_flat", "poc_v21"] = "braun2019_anchored"
    min_el_deg: float = Field(default=15.0, ge=0.0, lt=90.0, allow_inf_nan=False)


class ModelToggleRequest(BaseModel):
    session_id: str
    enabled: bool


class ModelMoveRequest(BaseModel):
    session_id: str
    target_ra_deg: float | None = Field(default=None, allow_inf_nan=False)
    target_dec_deg: float | None = Field(default=None, ge=-90.0, le=90.0, allow_inf_nan=False)
    center: str | None = None
    restore: bool = False
    center_ra_deg: float | None = Field(default=None, ge=0.0, lt=360.0, allow_inf_nan=False)
    center_dec_deg: float | None = Field(default=None, ge=-90.0, le=90.0, allow_inf_nan=False)


class SEFDRequest(BaseModel):
    telescope_version: str | None = None
    telescope: str
    frequency_mhz: float = Field(gt=0, allow_inf_nan=False)
    bandwidth_mhz: float = Field(default=0, ge=0, allow_inf_nan=False)
    low_model: Literal["braun2019_anchored", "skasim_flat", "poc_v21"] = "braun2019_anchored"


class ConfigExportRequest(BaseModel):
    session_id: str | None = None
    model_ids: list[str] | None = None
    config: dict[str, Any]
    extra_flags: dict[str, str] | None = None
    merge_catalogues: bool = True
    # For the SEFD table the planner writes where SKASim ships none.
    low_model: Literal["braun2019_anchored", "skasim_flat", "poc_v21"] = "braun2019_anchored"


class ConfigBundleRequest(ConfigExportRequest):
    # Config file text to put in the bundle instead of the generated one (edited in the UI).
    config_text: str | None = None
    # Top-level folder inside the zip.
    folder: str | None = None


# Config and session JSON documents are small; uploads have their own byte limit.
MAX_IMPORT_JSON_CHARS = 16 * 1024 * 1024


class ConfigImportRequest(BaseModel):
    raw_json: str | None = Field(default=None, max_length=MAX_IMPORT_JSON_CHARS)
    filename: str | None = None
    config_path: str | None = None
    session_id: str | None = None
    # Validate and convert only (config editor): no session is created or cleared.
    parse_only: bool = False


class SummaryExportRequest(ObservationRequest):
    format: Literal["markdown", "json"] = "markdown"


class SessionExportRequest(BaseModel):
    state: dict[str, Any]
    #: Display and view settings (format version 2; the frontend owns the schema).
    ui: dict[str, Any] | None = None
    #: How to rebuild the session's sky models (format version 2).
    sky_models: list[dict[str, Any]] | None = Field(default=None, max_length=256)


class SessionImportRequest(BaseModel):
    raw_json: str = Field(max_length=MAX_IMPORT_JSON_CHARS)
