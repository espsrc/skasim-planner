"""Planning subset of the SKASim config and runtime rules at commit 3c829e9 (0.5.0).

Temporary: these rules belong to SKASim. tests/test_skasim_parity.py compares them with its code.
"""

from __future__ import annotations

import json
import math
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Self

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.utils import iers
from astropy.wcs import WcsError
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .flags import extra_checks, extra_from_import, flag_groups, parse_extra, split_wsclean_command
from .models import (
    SkyModelDescriptor,
    load_casa_image,
    load_catalogue,
    load_continuum_i_alpha,
    load_spectral_cube,
    load_stokes_i_fits,
    validate_models,
)
from .provenance import CheckSeverity as Severity
from .provenance import DiagnosticCheck, Provenance
from .registry import (
    BANDS,
    C_M_S,
    DEFAULT_SEFD_FILES,
    LOW_SEFD_FILE,
    MID_SEFD,
    STATION_SUBSETS,
    LowModel,
    ReceiverBand,
    StationSEFDs,
    TelescopeArray,
    _nearest_band,
    band_includes_meerkat,
    emerlin_out_of_band_sefd_note,
    filter_array,
    get_array,
    has_literature_sefd,
    pick_band,
    skasim_metadata,
    station_index,
    station_sefds,
)

DUMP_TIME_S = 8.0
MAX_DUMP_TIME_S = 3600.0
SKASIM_PIPELINE_DUMP_S = 7.997
SKASIM_WSCLEAN_MGAIN = 0.8
SKASIM_WSCLEAN_AUTO_THRESHOLD = 0.3
SKASIM_WSCLEAN_AUTO_MASK = 3.0
SIDEREAL_DAY_S = 86164.0905
MIN_IMAGE_PIXELS = 64
MAX_IMAGE_PIXELS = 16384
MAX_N_CHANNELS = 65_536
MAX_N_TIMESTEPS = 1_000_000
MAX_OBSERVATION_TIME_S = 30 * 86400
TOLERANCE = 1e-6
# Planner (Estimate) elevation limit: the PoC and interface default. Neither SKASim 0.5 nor the
# registry defines a per-telescope limit; OSKAR only clips sources below 0 deg (see
# up_hour_angle_segments).
DEFAULT_MIN_ELEVATION_DEG = 15.0

CatalogName = Literal["MIGHTEE", "GLEAM", "SKAMid"]
SkyFormat = Literal["auto", "fits", "json", "pickle", "random"]
SpectralMode = Literal["continuum", "cube"]
TrackMode = Literal["centred", "skasim_culmination_start", "explicit_start"]
BeamModel = Literal["physical", "skasim"]
_COLUMN_MAPPING = "0,1,2,3,4,5,6,7,8,9,10,11,12"
_GENERATED_FIELDS = ("source_flux_jy", "stokes_q_jy", "stokes_u_jy", "stokes_v_jy")
_LEGACY_SKY_FIELDS = ("sky_file", "catalog", "fits_image")


class SpectralGrid(NamedTuple):
    bandwidth_mhz: float
    n_channels: int
    channel_width_mhz: float


def _positive(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")


def resolve_grid(
    bandwidth_mhz: float | None = None,
    n_channels: int | None = None,
    channel_width_mhz: float | None = None,
) -> SpectralGrid:
    """Resolve the three spectral fields with SKASim's half-even rounding."""
    bw, n, df = bandwidth_mhz, n_channels, channel_width_mhz
    if bw is not None:
        _positive("bandwidth_mhz", bw)
    if df is not None:
        _positive("channel_width_mhz", df)
    if n is not None and (isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1):
        raise ValueError("n_channels must be a positive integer.")
    count = sum(value is not None for value in (bw, n, df))
    if count == 0:
        return SpectralGrid(100.0, 8, 12.5)
    if count == 1:
        raise ValueError("Supply at least two of bandwidth_mhz, n_channels, channel_width_mhz.")
    if bw is None:
        assert n is not None and df is not None
        bw = n * df
    elif n is None:
        assert df is not None
        ratio = bw / df
        _positive("bandwidth_mhz / channel_width_mhz", ratio)
        n = max(1, round(ratio))
        bw = n * df
    elif df is None:
        df = bw / n
    elif abs(bw - n * df) > TOLERANCE:
        raise ValueError(f"Inconsistent grid. {bw=:g}, but {n} × {df:g} = {n * df:g} MHz.")
    _positive("resolved bandwidth_mhz", bw)
    _positive("resolved channel_width_mhz", df)
    if int(n) > MAX_N_CHANNELS:
        raise ValueError(f"n_channels ({int(n)}) exceeds the maximum of {MAX_N_CHANNELS}.")
    return SpectralGrid(bw, int(n), df)


def channel_frequencies(
    freq_mhz: float,
    n_channels: int,
    channel_width_mhz: float,
    *,
    legacy_half_channel_offset: bool = False,
) -> NDArray[np.float64]:
    """Return channel centres in MHz in OSKAR order."""
    _positive("freq_mhz", freq_mhz)
    _, n, width = resolve_grid(None, n_channels, channel_width_mhz)
    offsets = np.arange(n, dtype=np.float64) - n / 2
    if not legacy_half_channel_offset:
        offsets += 0.5
    return freq_mhz + offsets * width


@dataclass(frozen=True)
class ImageGeometry:
    requested_fov_deg: float | None
    requested_pixels: int | None
    requested_cell_size_arcsec: float | None
    effective_fov_deg: float
    effective_pixels: int
    effective_cell_size_arcsec: float
    theoretical_beam_arcsec: float
    reference_frequency_hz: float
    pixels_per_beam: float
    pixels_rounded_up: bool
    legacy_fallback: bool
    warnings: tuple[str, ...]


def derive_px(required_pixels: float) -> int:
    """Round a derived dimension up to a power of two."""
    if not math.isfinite(required_pixels):
        raise ValueError("The required image dimension must be finite.")
    dimension = 1 << (max(MIN_IMAGE_PIXELS, math.ceil(required_pixels)) - 1).bit_length()
    if dimension > MAX_IMAGE_PIXELS:
        raise ValueError(f"Image dimension {dimension} exceeds the maximum of {MAX_IMAGE_PIXELS}.")
    return dimension


def _diffraction_fov(freq_mhz: float, dish_diam_m: float) -> float:
    return math.degrees(1.25 * C_M_S / (freq_mhz * 1e6 * dish_diam_m))


def _validate_geometry_triplet(fov: float, pixels: int, cell: float) -> None:
    if not math.isclose(fov, pixels * cell / 3600, rel_tol=TOLERANCE):
        raise ValueError(
            "Inconsistent image geometry. fov_deg must equal pixels * cell_size_arcsec / 3600 "
            "within a relative tolerance of 1e-6."
        )


def resolve_image_geometry(
    fov_deg: float | None,
    pixels: int | None,
    cell_size_arcsec: float | None,
    freq_mhz: float,
    bmax_m: float,
    dish_diam_m: float,
) -> ImageGeometry:
    for name, value in (("freq_mhz", freq_mhz), ("bmax_m", bmax_m), ("dish_diam_m", dish_diam_m)):
        _positive(name, value)
    if fov_deg is not None:
        _positive("fov_deg", fov_deg)
    if cell_size_arcsec is not None:
        _positive("cell_size_arcsec", cell_size_arcsec)
    if pixels is not None and (
        isinstance(pixels, bool)
        or not isinstance(pixels, (int, np.integer))
        or not 1 <= pixels <= MAX_IMAGE_PIXELS
    ):
        raise ValueError(f"pixels must be an integer between 1 and {MAX_IMAGE_PIXELS}.")
    diffraction = _diffraction_fov(freq_mhz, dish_diam_m)
    beam = math.degrees(C_M_S / (freq_mhz * 1e6 * bmax_m)) * 3600
    fov, px, cell = fov_deg, pixels, cell_size_arcsec
    legacy = fov is None and px is None and cell is None
    rounded = False
    warnings = []
    if fov is not None and px is not None and cell is not None:
        _validate_geometry_triplet(fov, px, cell)
    elif legacy:
        fov, px = diffraction, 512
        warnings.append(
            "Legacy image geometry is in use. Set fov_deg, pixels, or cell_size_arcsec."
        )
    elif px is None and cell is not None:
        required = (fov if fov is not None else diffraction) * 3600 / cell
        px = derive_px(required)
        rounded = px != required
        fov = px * cell / 3600
    elif px is None:
        assert fov is not None
        required = fov * 3600 / (beam / 5)
        if required > MAX_IMAGE_PIXELS:
            px = MAX_IMAGE_PIXELS
            warnings.append(
                f"Five pixels per beam would require {required:.5g} pixels. "
                f"Using the maximum dimension of {MAX_IMAGE_PIXELS}."
            )
        else:
            px = derive_px(required)
            rounded = px != required
    elif fov is None:
        fov = px * cell / 3600 if cell is not None else diffraction

    assert fov is not None and px is not None
    if cell is None:
        cell = fov * 3600 / px
    sampling = beam / cell
    if sampling < 3:
        warnings.append(f"Image geometry under-samples the theoretical beam ({sampling:.3g} px).")
    elif sampling > 10:
        warnings.append(f"Image geometry over-samples the theoretical beam ({sampling:.3g} px).")
    return ImageGeometry(
        fov_deg,
        pixels,
        cell_size_arcsec,
        fov,
        int(px),
        cell,
        beam,
        freq_mhz * 1e6,
        sampling,
        rounded,
        legacy,
        tuple(warnings),
    )


@dataclass(frozen=True)
class GaussianStationBeam:
    """The OSKAR Gaussian beam with voltage FWHM specified at ref_freq_hz."""

    field_fwhm_deg: float
    ref_freq_hz: float

    def __post_init__(self) -> None:
        _positive("field_fwhm_deg", self.field_fwhm_deg)
        _positive("ref_freq_hz", self.ref_freq_hz)

    def sigma_rad(self, freq_hz: float) -> float:
        _positive("freq_hz", freq_hz)
        field = math.radians(min(90.0, self.field_fwhm_deg * self.ref_freq_hz / freq_hz))
        return math.sin(field) / (2 * math.sqrt(2 * math.log(2)))

    def power_response(self, theta_rad: ArrayLike, freq_hz: float) -> NDArray[np.float64]:
        theta = np.asarray(theta_rad, dtype=np.float64)
        resp = np.exp(-np.square(np.sin(theta) / self.sigma_rad(freq_hz)))
        return np.where(np.abs(theta) <= np.pi / 2, resp, 0.0)

    def power_fwhm_deg(self, freq_hz: float) -> float:
        return math.degrees(2 * math.asin(self.sigma_rad(freq_hz) * math.sqrt(math.log(2))))


def simulation_fov_deg(diffraction_fov_deg: float, pass_fovs: Iterable[float]) -> float:
    return max(diffraction_fov_deg, max(pass_fovs, default=diffraction_fov_deg))


def _normalise_catalog(value: Any) -> Any:
    if value is None or value == "":
        return None
    if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
        raise ValueError("Numeric catalog IDs were removed. Use MIGHTEE, GLEAM, or SKAMid.")
    if isinstance(value, str):
        return {"MIGHTEE": "MIGHTEE", "GLEAM": "GLEAM", "SKAMID": "SKAMid"}.get(
            value.upper(),
            value,
        )
    return value


class _ConfigModel(BaseModel):
    # File availability is checked separately so a plan can be imported on another host.
    model_config = ConfigDict(extra="forbid")


class ComponentSkyModelEntry(_ConfigModel):
    type: Literal["component_sky_model"]
    path: str | None = Field(default=None, min_length=1)
    catalog: CatalogName | None = None
    sky_format: SkyFormat = "auto"
    column_mapping: str | None = _COLUMN_MAPPING
    flux_scale: float = 1.0

    _catalog_name = field_validator("catalog", mode="before")(_normalise_catalog)

    @model_validator(mode="after")
    def _require_one_source(self) -> Self:
        if (self.path is None) == (self.catalog is None):
            raise ValueError("component_sky_model requires exactly one of path or catalog.")
        return self


class ContinuumIAlphaModelEntry(_ConfigModel):
    type: Literal["continuum_i_alpha"]
    stokes_i: str = Field(min_length=1)
    alpha: str = Field(min_length=1)
    reference_frequency_hz: float = Field(gt=0, allow_inf_nan=False)
    injection_backend: Literal["wsclean_predict", "casa_ft"] = "wsclean_predict"


class CasaTaylorTermsModelEntry(_ConfigModel):
    type: Literal["casa_taylor_terms"]
    tt0: str = Field(min_length=1)
    tt1: str | None = Field(default=None, min_length=1)
    reference_frequency_hz: float = Field(gt=0, allow_inf_nan=False)
    injection_backend: Literal["casa_ft"] = "casa_ft"


class SpectralCubeModelEntry(_ConfigModel):
    type: Literal["spectral_cube"]
    cube: str = Field(min_length=1)
    reference_frequency_hz: float | None = None
    channel_width_hz: float | None = Field(default=None, gt=0)
    n_channels: int | None = Field(default=None, ge=1)


class StaticStokesMapsModelEntry(_ConfigModel):
    type: Literal["static_stokes_maps"]
    stokes_i: str = Field(min_length=1)
    stokes_q: str | None = Field(default=None, min_length=1)
    stokes_u: str | None = Field(default=None, min_length=1)
    stokes_v: str | None = Field(default=None, min_length=1)


ModelEntry = Annotated[
    ComponentSkyModelEntry
    | ContinuumIAlphaModelEntry
    | CasaTaylorTermsModelEntry
    | SpectralCubeModelEntry
    | StaticStokesMapsModelEntry,
    Field(discriminator="type"),
]


class NoiseInjectionConfig(_ConfigModel):
    enabled: bool = False
    sefd_file: str | None = Field(default=None, min_length=1)
    eta_c: float = Field(default=0.88, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _require_sefd_file(self) -> Self:
        if self.enabled and self.sefd_file is None:
            raise ValueError("noise_injection.sefd_file is required when enabled=true.")
        return self


class ObsConfig(_ConfigModel):
    frequency_mhz: float = Field(default=700, gt=0, allow_inf_nan=False)
    bandwidth_mhz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    n_channels: int | None = Field(default=None, ge=1, le=MAX_N_CHANNELS)
    channel_width_mhz: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    observation_time_s: int = Field(default=600, gt=0, le=MAX_OBSERVATION_TIME_S)
    start_time: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_phase_center_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        removed = ("phase_center_ra_deg", "phase_center_dec_deg")
        for key in removed:
            if data.get(key) is not None:
                raise ValueError(
                    f'{key} is no longer supported. Set the top-level "center" field '
                    'to a coordinate such as "10h01m35s 2d41m41s".'
                )
        return {key: value for key, value in data.items() if key not in removed}

    @field_validator("start_time")
    @classmethod
    def _normalise_start_time(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is not None:
            return value.astimezone(UTC).replace(tzinfo=None)
        return value

    @model_validator(mode="after")
    def _resolve_grid(self) -> Self:
        grid = resolve_grid(self.bandwidth_mhz, self.n_channels, self.channel_width_mhz)
        lower_edge = self.frequency_mhz - grid.bandwidth_mhz / 2
        if lower_edge <= 0:
            raise ValueError(f"The lower band edge must be above 0 MHz. Got {lower_edge:g} MHz.")
        for key, value in zip(
            ("bandwidth_mhz", "n_channels", "channel_width_mhz"), grid, strict=True
        ):
            object.__setattr__(self, key, value)
        return self


class ImgConfig(_ConfigModel):
    tag: str = "default"
    pixels: int = Field(default=512, ge=MIN_IMAGE_PIXELS, le=MAX_IMAGE_PIXELS)
    fov_deg: float | None = Field(default=None, gt=0, le=180, allow_inf_nan=False)
    cell_size_arcsec: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    robust: float = Field(default=0.0, allow_inf_nan=False)
    imager: Literal["oskar-dirty", "wsclean"] = "oskar-dirty"
    wsclean_command: str = "wsclean"
    wsclean_predict_command: str | None = None
    clean_iterations: int = 5000
    mgain: float | None = None
    multiscale: bool | None = None
    multiscale_scales: list[int] | None = None
    auto_threshold: float | None = None
    auto_mask: float | None = None
    local_rms: bool | None = None
    join_channels: bool | None = None
    channels_out: int | None = None
    spectral_mode: Literal["auto", "cube", "continuum"] = "auto"
    padding: float | None = None
    threads: int | None = None

    @field_validator("tag")
    @classmethod
    def _validate_tag(cls, value: str) -> str:
        value = value.strip()
        if not value or re.search(r'[\s/\\:*?"<>|]', value):
            raise ValueError("tag must be nonempty and contain no whitespace or path separators.")
        return value

    @property
    def requested_pixels(self) -> int | None:
        return self.pixels if "pixels" in self.model_fields_set else None

    @model_validator(mode="after")
    def _validate_imaging(self) -> Self:
        if self.spectral_mode == "cube" and self.imager != "wsclean":
            raise ValueError("spectral_mode='cube' requires imager='wsclean'.")
        if (
            self.requested_pixels is not None
            and self.fov_deg is not None
            and self.cell_size_arcsec is not None
        ):
            _validate_geometry_triplet(self.fov_deg, self.pixels, self.cell_size_arcsec)
        return self


def _config_center(value: str) -> SkyCoord:
    # SKASim treats a plain numeric RA as hours, unlike the planner's target search.
    try:
        return SkyCoord(value.replace(",", " ").replace(":", " "), unit=(u.hourangle, u.deg))
    except ValueError as exc:
        raise ValueError("SKASim center requires RA in hours and Dec in degrees.") from exc


class SimConfig(_ConfigModel):
    telescope: str = "SKA1MID"
    telescope_version: str | None = None
    models: list[ModelEntry] = Field(default_factory=list)
    sky_file: str | None = None
    sky_format: SkyFormat = "auto"
    catalog: CatalogName | None = None
    fits_image: str | None = None
    column_mapping: str | None = _COLUMN_MAPPING
    flux_scale: float = 1.0
    source_flux_jy: list[float] | None = None
    stokes_q_jy: list[float] | None = None
    stokes_u_jy: list[float] | None = None
    stokes_v_jy: list[float] | None = None
    center: str | None = None
    seed: int | None = Field(default=None, ge=0)
    rms: bool = False
    rms_value: float = 0.0
    rms_sigma: float = 3.0
    noise_rms_start: float | None = None
    noise_rms_end: float | None = None
    noise_injection: NoiseInjectionConfig = Field(default_factory=NoiseInjectionConfig)
    observation: ObsConfig = Field(default_factory=ObsConfig)
    imaging: list[ImgConfig] = Field(default_factory=lambda: [ImgConfig()])
    uv_coverage: bool = True
    shadems_command: str = "shadems"
    uv_coverage_canvas_size: int = Field(default=600, ge=1)
    output_dir: str | None = None
    overwrite: bool = False
    title: str | None = None
    description: str | None = None

    _catalog_name = field_validator("catalog", mode="before")(_normalise_catalog)

    @field_validator("center")
    @classmethod
    def _validate_center(cls, value: str | None) -> str | None:
        if value is not None:
            _config_center(value)
        return value

    @field_validator("imaging", mode="before")
    @classmethod
    def _wrap_single_pass(cls, value: Any) -> Any:
        return [value] if isinstance(value, Mapping) else value

    @model_validator(mode="after")
    def _validate_sky(self) -> Self:
        legacy_sources = sum(getattr(self, key) is not None for key in _LEGACY_SKY_FIELDS)
        has_intensities = any(getattr(self, key) not in (None, []) for key in _GENERATED_FIELDS)
        if self.models and (legacy_sources or has_intensities):
            raise ValueError("Use typed models without legacy sky fields or generated sources.")
        if legacy_sources > 1 or (legacy_sources and has_intensities):
            raise ValueError(
                "Choose one file-backed model, named catalog, FITS image, or generated-source mode."
            )
        if self.models:
            if sum(model.type == "component_sky_model" for model in self.models) > 1:
                raise ValueError("Provide at most one component_sky_model entry.")
            if len(self.models) > 1 and any(
                getattr(model, "injection_backend", None) == "casa_ft" for model in self.models
            ):
                raise ValueError("A model using the deprecated casa_ft backend must be used alone.")
        if self.models or legacy_sources:
            object.__setattr__(self, "source_flux_jy", [])
            for name in _GENERATED_FIELDS[1:]:
                object.__setattr__(self, name, None)
        elif self.source_flux_jy is None:
            object.__setattr__(self, "source_flux_jy", [10.0])
        elif not self.source_flux_jy:
            raise ValueError("Generated source mode requires at least one flux density.")
        else:
            for name in _GENERATED_FIELDS[1:]:
                stokes = getattr(self, name)
                if stokes is not None and len(stokes) != len(self.source_flux_jy):
                    raise ValueError(f"{name} must have as many values as source_flux_jy.")
        return self

    @model_validator(mode="after")
    def _validate_passes_and_noise(self) -> Self:
        if not self.imaging:
            raise ValueError("At least one imaging block is required.")
        if len({block.tag for block in self.imaging}) != len(self.imaging):
            raise ValueError("Duplicate imaging tags are not allowed.")
        if self.noise_injection.enabled and (self.rms or self.noise_rms_start is not None):
            raise ValueError("Use either noise injection or OSKAR noise (rms or noise_rms_start).")
        return self


def up_hour_angle_segments(
    ha_start_rad: float,
    ha_end_rad: float,
    lat_deg: float,
    dec_deg: float,
    min_el_deg: float,
) -> tuple[tuple[float, float], ...]:
    """Hour-angle intervals of ``[ha_start_rad, ha_end_rad]`` where the target is at or above
    ``min_el_deg`` (Estimate).

    ``el >= L`` is ``sin(lat) sin(dec) + cos(lat) cos(dec) cos(H) >= sin(L)``, i.e. ``|H| <= H0``
    modulo one sidereal turn. A target that stays above the limit returns the whole track as one
    segment with the exact input end points, so every consumer reproduces the unmasked sampling
    bit for bit. Tracks longer than a day can give several segments.

    SKASim 0.5 does not flag low elevations: OSKAR 2.8.3 (``sky/advanced/apply_horizon_clip``,
    default true) zeroes sources below 0 deg at each time step but writes every dump.
    """
    lat, dec, lim = (math.radians(float(x)) for x in (lat_deg, dec_deg, min_el_deg))
    offset = math.sin(lat) * math.sin(dec)
    amplitude = math.cos(lat) * math.cos(dec)
    threshold = math.sin(lim)
    full = ((float(ha_start_rad), float(ha_end_rad)),)
    if amplitude <= 1e-15:  # target at the celestial pole: constant elevation
        return full if offset >= threshold else ()
    x = (threshold - offset) / amplitude
    if x <= -1.0:
        return full
    if x >= 1.0:
        return ()
    h0 = math.acos(x)
    segments: list[tuple[float, float]] = []
    k = math.floor((ha_start_rad - h0) / math.tau)
    while k * math.tau - h0 < ha_end_rad:
        lo = max(float(ha_start_rad), k * math.tau - h0)
        hi = min(float(ha_end_rad), k * math.tau + h0)
        if hi - lo > 1e-12:
            segments.append((lo, hi))
        k += 1
    return tuple(segments)


def max_up_time_s(lat_deg: float, dec_deg: float, min_el_deg: float) -> float | None:
    """Longest continuous time (s) above ``min_el_deg`` per sidereal day; ``None`` if always up."""
    segments = up_hour_angle_segments(-math.tau, math.tau, lat_deg, dec_deg, min_el_deg)
    if segments == ((-math.tau, math.tau),):
        return None
    if not segments:
        return 0.0
    return max(hi - lo for lo, hi in segments) / math.tau * SIDEREAL_DAY_S


def observation_time_for_on_source(run: ResolvedRun, on_source_s: float) -> float:
    """Shortest observation duration (s) of ``run``'s track rule with ``on_source_s`` seconds
    above its elevation limit, capped at ``MAX_OBSERVATION_TIME_S`` (Estimate).

    The rule is the run's: centred on transit, or a fixed start hour angle (culmination or an
    explicit UTC start). A duration whose whole track stays up is returned unchanged.
    """
    lat, dec = run.array.lat_deg, float(run.center.dec.deg)

    def up_time(t_s: float) -> float:
        sweep = math.tau * t_s / SIDEREAL_DAY_S
        start = -sweep / 2 if run.track_mode == "centred" else run.hour_angle_start_rad
        segments = up_hour_angle_segments(start, start + sweep, lat, dec, run.min_el_deg)
        if segments == ((start, start + sweep),):
            return t_s
        return sum(hi - lo for lo, hi in segments) / sweep * t_s

    target = float(on_source_s)
    if up_time(target) >= target:
        return target
    hi = float(MAX_OBSERVATION_TIME_S)
    if up_time(hi) < target:
        return hi
    lo = target
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if up_time(mid) >= target:
            hi = mid
        else:
            lo = mid
        if hi - lo < 0.5:
            break
    return hi


@dataclass(frozen=True, eq=False)
class ResolvedRun:
    config: SimConfig
    array: TelescopeArray
    grid: SpectralGrid
    channel_frequencies_mhz: NDArray[np.float64]
    band_edges_mhz: tuple[float, float]
    n_timesteps: int
    track_mode: TrackMode
    start_time: datetime | None
    hour_angle_start_rad: float
    hour_angle_end_rad: float
    center: SkyCoord
    geometries: dict[str, ImageGeometry]
    spectral_modes: dict[str, SpectralMode]
    diffraction_fov_deg: float
    simulation_fov_deg: float
    beam: GaussianStationBeam
    sefd: StationSEFDs | None
    models: tuple[SkyModelDescriptor, ...]
    checks: tuple[DiagnosticCheck, ...]
    low_model: LowModel
    legacy_half_channel_offset: bool
    flagged_stations: tuple[int, ...] = ()
    dump_time_s: float = DUMP_TIME_S
    band_excluded_stations: tuple[int, ...] = ()
    extra_flags: dict[str, str] = field(default_factory=dict)
    beam_model: BeamModel = "physical"
    min_el_deg: float = DEFAULT_MIN_ELEVATION_DEG

    # Elevation mask (Estimate). ``n_timesteps`` stays the full track that SKASim simulates and
    # writes to the measurement set; the estimates integrate only the time above ``min_el_deg``.

    @cached_property
    def up_segments_rad(self) -> tuple[tuple[float, float], ...]:
        """Hour-angle intervals of the track at or above ``min_el_deg``."""
        return up_hour_angle_segments(
            self.hour_angle_start_rad,
            self.hour_angle_end_rad,
            self.array.lat_deg,
            float(self.center.dec.deg),
            self.min_el_deg,
        )

    @property
    def track_fully_up(self) -> bool:
        return self.up_segments_rad == ((self.hour_angle_start_rad, self.hour_angle_end_rad),)

    @property
    def up_sweep_rad(self) -> float:
        """Hour angle covered above the limit (equals the full sweep when fully up)."""
        total = 0.0
        for lo, hi in self.up_segments_rad:
            total += hi - lo
        return total

    @property
    def up_fraction(self) -> float:
        if self.track_fully_up:
            return 1.0
        sweep = self.hour_angle_end_rad - self.hour_angle_start_rad
        return self.up_sweep_rad / sweep if sweep > 0 else float(bool(self.up_segments_rad))

    @property
    def on_source_time_s(self) -> float:
        """Integration time above the elevation limit (the full duration when fully up)."""
        t_obs = self.config.observation.observation_time_s
        return t_obs if self.track_fully_up else t_obs * self.up_fraction

    @cached_property
    def up_dump_indices(self) -> NDArray[np.int64]:
        """Indices of the full-track dumps whose centres are at or above the limit."""
        n = self.n_timesteps
        if self.track_fully_up:
            return np.arange(n, dtype=np.int64)
        start = self.hour_angle_start_rad
        sweep = self.hour_angle_end_rad - start
        parts = []
        for lo, hi in self.up_segments_rad:
            k_lo = max(0, math.ceil((lo - start) * n / sweep - 0.5))
            k_hi = min(n - 1, math.floor((hi - start) * n / sweep - 0.5))
            if k_hi >= k_lo:
                parts.append(np.arange(k_lo, k_hi + 1, dtype=np.int64))
        if not parts and self.up_segments_rad:
            # A short visible stretch between dump centres still yields one sample.
            lo, hi = self.up_segments_rad[0]
            mid = ((lo + hi) / 2 - start) * n / sweep - 0.5
            parts.append(np.array([min(n - 1, max(0, round(mid)))], dtype=np.int64))
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)

    @property
    def n_timesteps_up(self) -> int:
        """Dumps above the elevation limit: the time samples every estimate integrates."""
        return self.n_timesteps if self.track_fully_up else int(len(self.up_dump_indices))

    def check_track(self) -> None:
        """Raise ``ValueError`` when no part of the track is above the elevation limit."""
        if not self.up_segments_rad:
            transit = 90.0 - abs(self.array.lat_deg - float(self.center.dec.deg))
            if transit <= 0:
                why = f"The target never rises at this site (transit elevation {transit:.1f}°)"
                fix = "choose another target or telescope."
            else:
                why = (
                    f"The whole track is below the {self.min_el_deg:g}° minimum elevation "
                    f"(transit elevation {transit:.1f}°)"
                )
                fix = (
                    f"lower the minimum elevation below {transit:.1f}°."
                    if transit < self.min_el_deg
                    else "centre the track on transit or choose a start time when the target is up."
                )
            raise ValueError(f"{why}, so nothing is observed: {fix}")

    def sample_hour_angles(self, t: ArrayLike, nt: int) -> NDArray[np.float64]:
        """Hour angles of samples ``t`` (indices, any shape) of ``nt`` spread uniformly over
        the time above the elevation limit.

        A fully visible track gives ``start + (t + 0.5) * sweep / nt``, the unmasked rule.
        """
        segments = self.up_segments_rad
        if len(segments) == 1:
            lo, hi = segments[0]
            return lo + (np.asarray(t) + 0.5) * (hi - lo) / nt
        self.check_track()
        lengths = np.array([hi - lo for lo, hi in segments])
        ends = np.cumsum(lengths)
        x = (np.asarray(t) + 0.5) * ends[-1] / nt
        idx = np.minimum(np.searchsorted(ends, x, side="right"), len(segments) - 1)
        starts = np.array([lo for lo, _ in segments])
        return starts[idx] + (x - (ends - lengths)[idx])

    def imaging_geometry(self, tag: str) -> ImageGeometry:
        if tag not in self.geometries:
            errors = [
                c.message
                for c in self.checks
                if c.code == "image_geometry" and c.severity == Severity.ERROR
            ]
            if errors:
                msg = next((m for m in errors if m.startswith(f"[{tag}]")), errors[0])
                raise ValueError(f"{msg} Reduce FoV (e.g. FoV = PB) or increase cell size.")
            raise ValueError(f"No resolved geometry for imaging pass {tag!r}")
        return self.geometries[tag]

    def check_sensitivity(self) -> None:
        if self.sefd is None:
            if self.array.freq_range_mhz:
                raise ValueError("Sensitivity unavailable outside receiver coverage")
            if self.config.noise_injection.enabled:
                raise ValueError(
                    "No SEFD table available for thermal noise injection "
                    "on this telescope/frequency."
                )


def _diagnostic(
    severity: Severity,
    source: str,
    code: str,
    field: str,
    message: str,
) -> DiagnosticCheck:
    return DiagnosticCheck(
        severity=severity, source=source, message=message, field=field, code=code
    )


def _path_in(path: str, base_dir: Path) -> Path:
    return base_dir / Path(path).expanduser()


_ENTRY_PATH_FIELDS = {
    "component_sky_model": ("path",),
    "continuum_i_alpha": ("stokes_i", "alpha"),
    "casa_taylor_terms": ("tt0", "tt1"),
    "spectral_cube": ("cube",),
    "static_stokes_maps": ("stokes_i", "stokes_q", "stokes_u", "stokes_v"),
}


def _entry_paths(entry: ModelEntry) -> dict[str, str]:
    return {
        key: path
        for key in _ENTRY_PATH_FIELDS[entry.type]
        if (path := getattr(entry, key)) is not None
    }


def _infer_telescope_version(
    config: SimConfig,
    base_dir: Path,
    allow_external_paths: bool,
) -> str | None:
    """Infer omitted telescope_version for exported LOFAR:ilt configs from their SEFD table."""
    if config.telescope_version is not None:
        return config.telescope_version
    if config.telescope.upper() == "LOFAR":
        sefd_path = config.noise_injection.sefd_file or ""
        if re.search(r"(?:^|[\\/])lofar-ilt-band[a-z0-9-]+-sefd\.json$", sefd_path, re.I):
            return "ilt"
        if (
            allow_external_paths
            and sefd_path
            and (local_path := _path_in(sefd_path, base_dir)).is_file()
        ):
            try:
                table = _ExternalSEFD.model_validate_json(local_path.read_bytes())
            except Exception:
                pass
            else:
                if len(table.antennas) == 76:
                    return "ilt"
    return None


def _atca_3mm_excludes_ca06(
    config: SimConfig,
    raw_array: TelescopeArray,
    base_dir: Path,
    allow_external_paths: bool,
) -> bool:
    """Return True when ATCA operates at 3mm without a custom SEFD activating CA06."""
    if raw_array.name != "ATCA" or raw_array.n_stations < 6:
        return False
    atca_band = pick_band("ATCA", config.observation.frequency_mhz) or _nearest_band(
        "ATCA", config.observation.frequency_mhz
    )
    if atca_band is None or atca_band.id != "3mm":
        return False
    sefd_path = config.noise_injection.sefd_file
    if (
        config.noise_injection.enabled
        and allow_external_paths
        and sefd_path
        and sefd_path not in skasim_metadata()["sefd_tables"]
        and (local_path := _path_in(sefd_path, base_dir)).is_file()
    ):
        try:
            table = _ExternalSEFD.model_validate_json(local_path.read_bytes())
        except Exception:
            pass
        else:
            if len(table.antennas) == raw_array.n_stations and table.antennas[5].sefd_jy < 1e11:
                return False
    return True


def _config_checks(
    config: SimConfig,
    base_dir: Path,
    attached: Sequence[SkyModelDescriptor] = (),
    allow_external_paths: bool = True,
) -> list[DiagnosticCheck]:
    checks = []

    def add(severity: Severity, code: str, field: str, message: str) -> None:
        checks.append(_diagnostic(severity, "SKASim config", code, field, message))

    array = None
    inferred_version = _infer_telescope_version(config, base_dir, allow_external_paths)
    try:
        array = get_array(config.telescope, inferred_version)
    except KeyError:
        add(
            Severity.ERROR,
            "unsupported_telescope",
            "telescope",
            f"{config.telescope!r} is outside the planner's telescope registry.",
        )
    except ValueError as exc:
        add(Severity.ERROR, "unexpected_telescope_version", "telescope_version", str(exc))
    else:
        if (
            array.instrument in ("MID", "LOW")
            and array.telescope_version
            and config.telescope_version
            not in (
                array.telescope_version,
                "SKA_OST_ARRAY_CONFIG_2_3_1",
            )
        ):
            add(
                Severity.WARNING,
                "incorrect_telescope_version",
                "telescope_version",
                f"Use telescope_version={array.telescope_version!r} for {array.name}.",
            )

    if not allow_external_paths and (
        any(_entry_paths(entry) for entry in config.models)
        or config.sky_file
        or config.fits_image
        or config.noise_injection.sefd_file
    ):
        add(
            Severity.INFO,
            "external_paths_unchecked",
            "models",
            "Remote mode leaves external file paths unchecked and loads only attached models.",
        )
    paths = {model.path for model in attached}
    paths.update(model.alpha.path for model in attached if model.alpha is not None)
    for index, entry in enumerate(config.models):
        field = f"models[{index}]"
        for key, path in _entry_paths(entry).items():
            if allow_external_paths and path not in paths and not _path_in(path, base_dir).exists():
                add(
                    Severity.ERROR,
                    "missing_model_file",
                    f"{field}.{key}",
                    f"Model file {path!r} is missing. Attach the file to preview it.",
                )
        if isinstance(entry, SpectralCubeModelEntry):
            for key in ("reference_frequency_hz", "channel_width_hz", "n_channels"):
                if getattr(entry, key) is not None:
                    add(
                        Severity.INFO,
                        "ignored_cube_field",
                        f"{field}.{key}",
                        f"SKASim reads {key} from the spectral cube FITS header.",
                    )
        if getattr(entry, "injection_backend", None) == "casa_ft":
            add(
                Severity.WARNING,
                "deprecated_casa_ft",
                field,
                "The CASA ft injection backend is deprecated in SKASim.",
            )
        if isinstance(entry, StaticStokesMapsModelEntry) and any(
            (entry.stokes_q, entry.stokes_u, entry.stokes_v)
        ):
            add(
                Severity.WARNING,
                "unsupported_stokes",
                field,
                "Static Stokes map prediction in SKASim supports Stokes I only.",
            )

    for field in _LEGACY_SKY_FIELDS:
        value = getattr(config, field)
        if value is not None:
            replacement = "static_stokes_maps" if field == "fits_image" else "component_sky_model"
            add(
                Severity.INFO,
                "legacy_sky_field",
                field,
                f"{field} is a legacy sky field. The typed equivalent is {replacement}.",
            )
            if (
                allow_external_paths
                and field != "catalog"
                and not _path_in(value, base_dir).is_file()
            ):
                add(
                    Severity.ERROR, "missing_model_file", field, f"Model file {value!r} is missing."
                )
    if config.noise_injection.sefd_file is not None:
        path = config.noise_injection.sefd_file
        known_tables = skasim_metadata()["sefd_tables"]
        readable = allow_external_paths and _path_in(path, base_dir).is_file()
        if path not in known_tables and not readable:
            fallback = "The sensitivity uses the planner's own table for this telescope, if any."
            if array and _is_generated_sefd_path(path, array, config.observation.frequency_mhz):
                add(
                    Severity.INFO,
                    "generated_sefd_file",
                    "noise_injection.sefd_file",
                    f"SKASim has no SEFD table for this setup. The planner's own estimate goes "
                    f"into the run bundle as {path}.",
                )
            elif allow_external_paths:
                add(
                    Severity.ERROR,
                    "missing_sefd_file",
                    "noise_injection.sefd_file",
                    f"SEFD file {path!r} is missing. {fallback}",
                )
            else:
                add(
                    Severity.WARNING,
                    "sefd_file_not_read",
                    "noise_injection.sefd_file",
                    f"This server does not read SEFD files by path, so {path!r} is not used and "
                    f"is not in the run bundle. {fallback}",
                )
        if array and path in known_tables and config.noise_injection.enabled:
            expected = next(
                (name for name, file in DEFAULT_SEFD_FILES.items() if file == path),
                "SKA-MID-AAstar",
            )
            if array.name != expected or array.n_stations != known_tables[path]["n_stations"]:
                add(
                    Severity.ERROR,
                    "sefd_layout_mismatch",
                    "noise_injection.sefd_file",
                    f"The bundled table lists {known_tables[path]['n_stations']} stations "
                    f"for {expected}. Use a table for the {array.n_stations} stations "
                    f"in {array.key} layout order.",
                )
    if config.center is not None:
        parts = config.center.replace(",", " ").split()
        if len(parts) == 2:
            try:
                float(parts[0])
                float(parts[1])
            except ValueError:
                pass
            else:
                add(
                    Severity.INFO,
                    "numeric_center_ra_hours",
                    "center",
                    "SKASim interprets the first numeric center coordinate as hours of RA.",
                )
    return checks


@lru_cache(maxsize=16)
def _cached_external_model(
    kind: str,
    primary_path: str,
    primary_mtime_ns: int,
    primary_size: int,
    secondary_path: str = "",
    secondary_mtime_ns: int = 0,
    secondary_size: int = 0,
    reference_frequency_hz: float = 0.0,
) -> SkyModelDescriptor:
    del primary_mtime_ns, primary_size, secondary_mtime_ns, secondary_size
    if kind == "component_sky_model":
        return load_catalogue(primary_path)
    if kind == "continuum_i_alpha":
        return load_continuum_i_alpha(primary_path, secondary_path, reference_frequency_hz)
    if kind == "casa_taylor_terms":
        return load_casa_image(
            primary_path,
            tt1_dir=secondary_path or None,
            reference_frequency_hz=reference_frequency_hz,
        )
    if kind == "spectral_cube":
        return load_spectral_cube(primary_path)
    if kind == "static_stokes_maps":
        return load_stokes_i_fits(primary_path)
    raise ValueError(f"Unsupported cached model kind {kind!r}")


def _stat_signature(path: Path) -> tuple[str, int, int]:
    resolved = str(path.resolve())
    if path.is_dir() and (path / "table.dat").is_file():
        candidates = [path / "table.dat", path / "table.f0", *sorted(path.glob("table.f0_TSM*"))]
        stats = [f.stat() for f in candidates if f.is_file()]
        return (
            resolved,
            max((s.st_mtime_ns for s in stats), default=0),
            sum((s.st_size for s in stats), 0),
        )
    st = path.stat()
    return resolved, st.st_mtime_ns, st.st_size


def _load_external_models(
    config: SimConfig,
    base_dir: Path,
    attached: Sequence[SkyModelDescriptor],
    checks: list[DiagnosticCheck],
) -> tuple[SkyModelDescriptor, ...]:
    models = list(attached)
    n_attached = len(attached)
    attached_paths = {model.path for model in attached if model.path is not None}
    for index, entry in enumerate(config.models):
        paths = _entry_paths(entry)
        if not paths or next(iter(paths.values())) in attached_paths:
            continue
        local = {key: _path_in(path, base_dir) for key, path in paths.items()}
        if not all(path.exists() for path in local.values()):
            continue
        try:
            if isinstance(entry, ComponentSkyModelEntry):
                path = local["path"]
                if entry.sky_format == "json" or path.suffix.lower() in {
                    ".json",
                    ".csv",
                    ".txt",
                    ".tsv",
                    ".vot",
                    ".votable",
                    ".xml",
                }:
                    models.append(
                        _cached_external_model("component_sky_model", *_stat_signature(path))
                    )
            elif isinstance(entry, ContinuumIAlphaModelEntry):
                models.append(
                    _cached_external_model(
                        "continuum_i_alpha",
                        *_stat_signature(local["stokes_i"]),
                        *_stat_signature(local["alpha"]),
                        float(entry.reference_frequency_hz),
                    )
                )
            elif isinstance(entry, CasaTaylorTermsModelEntry):
                sec_sig = _stat_signature(local["tt1"]) if "tt1" in local else ("", 0, 0)
                models.append(
                    _cached_external_model(
                        "casa_taylor_terms",
                        *_stat_signature(local["tt0"]),
                        *sec_sig,
                        float(entry.reference_frequency_hz),
                    )
                )
            elif isinstance(entry, SpectralCubeModelEntry):
                models.append(
                    _cached_external_model("spectral_cube", *_stat_signature(local["cube"]))
                )
            elif isinstance(entry, StaticStokesMapsModelEntry):
                models.append(
                    _cached_external_model(
                        "static_stokes_maps", *_stat_signature(local["stokes_i"])
                    )
                )
        except (OSError, ValueError, WcsError) as exc:
            checks.append(
                _diagnostic(
                    Severity.ERROR,
                    "Sky model",
                    "model_load_error",
                    f"models[{index}]",
                    str(exc),
                )
            )
    checks.extend(
        _diagnostic(
            Severity.ERROR,
            "SKASim runtime",
            "skasim_cannot_read",
            "models",
            f"SKASim cannot read {model.name} as it is. Load the file as a sky model in the "
            "planner: exports then contain a version that SKASim reads.",
        )
        for model in models[n_attached:]
        if model.converted or (model.alpha is not None and model.alpha.converted)
    )
    return tuple(models)


def _phase_center(config: SimConfig, models: Sequence[SkyModelDescriptor]) -> SkyCoord | None:
    if config.center is not None:
        return _config_center(config.center)
    for model in models:
        cols = model.source_columns
        if cols is not None and len(cols.ra) > 0:
            ra_rad = np.deg2rad(cols.ra % 360.0)
            dec_rad = np.deg2rad(cols.dec)
            cd = np.cos(dec_rad)
            mx = float(np.mean(cd * np.cos(ra_rad)))
            my = float(np.mean(cd * np.sin(ra_rad)))
            mz = float(np.mean(np.sin(dec_rad)))
            xy = math.hypot(mx, my)
            norm = math.hypot(xy, mz)
            if norm > 1e-12:
                ra_deg = math.degrees(math.atan2(my, mx)) % 360.0
                dec_deg = math.degrees(math.atan2(mz, xy))
            else:
                ra_deg = float(cols.ra[0] % 360.0)
                dec_deg = float(cols.dec[0])
            return SkyCoord(ra_deg, dec_deg, unit="deg")
    for model in models:
        if model.wcs is not None and model.spatial_shape is not None:
            ny, nx = model.spatial_shape
            center = model.wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2).icrs
            if np.isfinite(center.ra.deg) and np.isfinite(center.dec.deg):
                return center
    return None


def _skasim_catalogue_center(
    config: SimConfig, models: Sequence[SkyModelDescriptor]
) -> SkyCoord | None:
    """Port of ``SkyModel.get_center`` (SKASim 0.5), which averages RA as a plain number: wrong
    for a catalogue on both sides of RA 0h. Only used to warn about the difference."""
    if config.center is not None:
        return None
    for model in models:
        cols = model.source_columns
        if cols is not None and len(cols.ra) > 0:
            return SkyCoord(float(np.mean(cols.ra)), float(np.mean(cols.dec)), unit="deg")
    return None


def _hour_angle(
    start_time: datetime | None,
    track_mode: TrackMode,
    sweep: float,
    center: SkyCoord,
    longitude_deg: float,
) -> float:
    if start_time is None:
        return -sweep / 2 if track_mode == "centred" else 0.0
    # Use the packaged Earth rotation data without a network request during planning, whatever its
    # age: astropy otherwise rejects every date more than a few weeks after that package's release
    # (SKASim sets the same two options in SkyModel, sky.py).
    # Matches SKASim/OSKAR un-precessed interferometer coordinates (GMST(UTC) - alpha_ICRS;
    # ref-pipeline.py:850-870 passes ICRS RA/Dec directly to Karabo/OSKAR without TETE precession).
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        lst = Time(start_time, scale="utc").sidereal_time("mean", longitude=longitude_deg * u.deg)
    return float((lst - center.icrs.ra).wrap_at(180 * u.deg).rad)


class _AntennaSEFD(BaseModel):
    name: str = Field(min_length=1)
    sefd_jy: float = Field(gt=0, allow_inf_nan=False)


class _ExternalSEFD(BaseModel):
    antennas: list[_AntennaSEFD]


def _sefd_band_slug(band_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", band_id.strip()).strip("-")


def generated_sefd_name(array: TelescopeArray, freq_mhz: float) -> str | None:
    """File name of the SEFD table the planner writes where SKASim ships none."""
    band = pick_band(array.instrument, freq_mhz)
    if band is None and has_literature_sefd(array.name):
        band = station_sefds(array, freq_mhz).band
    if band is None:
        return None
    slug = _sefd_band_slug(band.id)
    if array.name == "LOFAR" and array.telescope_version:
        return f"lofar-{array.telescope_version.lower()}-band{slug}-sefd.json"
    return f"{array.name.lower()}-band{slug}-sefd.json"


def _is_generated_sefd_path(path: str, array: TelescopeArray, freq_mhz: float) -> bool:
    """True when ``path`` matches this array/band's generated SEFD filename (bare or data/sefd/)."""
    expected = generated_sefd_name(array, freq_mhz)
    if not expected:
        return False
    names = {expected}
    # skasim-gallery configs spell AA0.5 SEFD filenames without the decimal point (aa05).
    if "aa0.5" in expected:
        names.add(expected.replace("aa0.5", "aa05"))
    candidates = names | {f"data/sefd/{name}" for name in names}
    return path in candidates


def _sefd_json(names: Sequence[str] | None, values: Iterable[float]) -> str:
    antennas = [
        {"name": names[i] if names else f"station{i + 1:03d}", "sefd_jy": float(value)}
        for i, value in enumerate(values)
    ]
    return json.dumps({"antennas": antennas}, indent=2)


def generated_sefd_json(
    array: TelescopeArray, freq_mhz: float, bw_mhz: float, low_model: LowModel
) -> tuple[StationSEFDs, str]:
    """The planner's SEFD table of an array, and the same in SKASim's file format."""
    table = station_sefds(array, freq_mhz, bw_mhz, low_model)
    return table, _sefd_json(table.antenna_names, table.value)


def sefd_file_source(
    config: SimConfig, *, low_model: LowModel, base_dir: str | Path, allow_external_paths: bool
) -> str | Path | None:
    """The SEFD table a config names: its JSON text or its file, None if the planner has neither.

    SKASim opens the path relative to the folder it runs in, so a run bundle needs a copy even of
    the tables that come with SKASim's source code.
    """
    path = config.noise_injection.sefd_file or ""
    if row := skasim_metadata()["sefd_tables"].get(path):
        values = row["sefd_jy"] or [row["uniform_sefd_jy"]] * row["n_stations"]
        return _sefd_json(row["antenna_names"], values)
    if allow_external_paths and (file := _path_in(path, Path(base_dir))).is_file():
        return file
    inferred_version = _infer_telescope_version(config, Path(base_dir), allow_external_paths)
    array = get_array(config.telescope, inferred_version)
    freq = config.observation.frequency_mhz
    if path and _is_generated_sefd_path(path, array, freq):
        obs = config.observation
        bandwidth = resolve_grid(
            obs.bandwidth_mhz, obs.n_channels, obs.channel_width_mhz
        ).bandwidth_mhz
        return generated_sefd_json(array, freq, bandwidth, low_model)[1]
    return None


def _resolve_sefds(
    config: SimConfig,
    raw_array: TelescopeArray,
    active_array: TelescopeArray,
    band: ReceiverBand | None,
    bw: float,
    low_model: LowModel,
    excluded: set[int],
    base_dir: Path,
    allow_external_paths: bool,
) -> StationSEFDs | None:
    freq = config.observation.frequency_mhz
    sefd_path = config.noise_injection.sefd_file
    if raw_array.freq_range_mhz and band is None:
        return None
    bundled = skasim_metadata()["sefd_tables"]
    if (
        config.noise_injection.enabled
        and allow_external_paths
        and sefd_path
        and sefd_path not in bundled
        and (local_path := _path_in(sefd_path, base_dir)).is_file()
    ):
        table = _ExternalSEFD.model_validate_json(local_path.read_bytes())
        sefd = StationSEFDs(
            value=np.array([a.sefd_jy for a in table.antennas]),
            antenna_names=tuple(a.name for a in table.antennas),
            band=band or ReceiverBand("custom", freq, freq),
            unit="Jy",
            source=sefd_path,
            provenance=Provenance.SKASIM_RULE,
            note=f"Station SEFDs from {sefd_path}.",
            skasim_file=sefd_path,
        )
    elif (
        config.noise_injection.enabled
        and sefd_path
        and sefd_path in bundled
        and not (
            band is not None
            and raw_array.instrument == "MID"
            and band.id in MID_SEFD
            and MID_SEFD[band.id].file == sefd_path
        )
        and not (sefd_path == LOW_SEFD_FILE and raw_array.instrument == "LOW")
        and not (band is None and sefd_path == raw_array.default_sefd_file)
        and bundled[sefd_path]["n_stations"] == raw_array.n_stations
    ):
        # SKASim's inject_noise unconditionally loads config.noise_injection.sefd_file
        # (ref-pipeline.py:1003-1026), even if its band disagrees with observation.frequency_mhz.
        btable = bundled[sefd_path]
        count = btable["n_stations"]
        values = (
            np.asarray(btable["sefd_jy"], dtype=float)
            if btable["sefd_jy"]
            else np.full(count, btable["uniform_sefd_jy"], dtype=float)
        )
        names = btable["antenna_names"]
        sefd = StationSEFDs(
            value=values,
            antenna_names=tuple(names) if names else None,
            band=band or ReceiverBand("custom", freq, freq),
            unit="Jy",
            source=sefd_path,
            provenance=Provenance.SKASIM_RULE,
            note=f"Station SEFDs from bundled SKASim table {sefd_path}.",
            skasim_file=sefd_path,
        )
    elif band:
        return station_sefds(active_array, freq, bw, low_model)
    elif raw_array.default_sefd_file or has_literature_sefd(raw_array.name):
        sefd = station_sefds(raw_array, freq, bw, low_model)
    else:
        return None
    if len(sefd.value) != raw_array.n_stations:
        raise ValueError(
            f"SEFD table {sefd.source} lists {len(sefd.value)} antennas; "
            f"{raw_array.key} requires {raw_array.n_stations}."
        )
    if excluded:
        keep = [i for i in range(raw_array.n_stations) if i not in excluded]
        names = sefd.antenna_names
        kept_names = tuple(names[i] for i in keep) if names is not None else None
        note = sefd.note
        if (
            raw_array.name == "e-MERLIN"
            and note == emerlin_out_of_band_sefd_note()
            and station_index(raw_array, "Lovell") in excluded
        ):
            note = emerlin_out_of_band_sefd_note(lovell_included=False)
        sefd = sefd.model_copy(
            update={
                "value": sefd.value[keep],
                "antenna_names": kept_names,
                "note": note,
            }
        )
    return sefd


def _noise_checks(
    config: SimConfig,
    sefd: StationSEFDs | None,
    low_model: LowModel,
    array: TelescopeArray,
    grid: SpectralGrid,
    dump_time_s: float,
) -> list[DiagnosticCheck]:
    field = "noise_injection"
    if config.noise_injection.enabled:
        filename = Path(config.noise_injection.sefd_file or "").name.lower()
        band = re.search(r"band[-_ ]?([1-4]|5[ab])(?=[^a-z0-9]|$)", filename)
        if sefd and sefd.band.id != "LOW" and band and band[1] != sefd.band.id:
            return [
                _diagnostic(
                    Severity.WARNING,
                    "Planner",
                    "sefd_band_mismatch",
                    field + ".sefd_file",
                    f"The file names Band {band[1]}, but the observation uses Band {sefd.band.id}.",
                )
            ]
        return (
            [
                _diagnostic(
                    Severity.INFO,
                    "SKASim data",
                    "low_flat_noise",
                    field,
                    "SKASim's bundled LOW injection table uses a flat 200 MHz SEFD. "
                    f"The planner sensitivity uses {low_model}.",
                )
            ]
            if (
                sefd is not None
                and sefd.band.id == "LOW"
                and low_model != "skasim_flat"
                and config.noise_injection.sefd_file == LOW_SEFD_FILE
            )
            else []
        )
    if config.noise_rms_start is not None:
        if not math.isfinite(config.noise_rms_start) or config.noise_rms_start <= 0:
            return [
                _diagnostic(
                    Severity.ERROR,
                    "Planner",
                    "invalid_noise_rms",
                    "noise_rms_start",
                    "Specify a finite positive noise_rms_start.",
                )
            ]
        start = config.noise_rms_start
        end = start if config.noise_rms_end is None else config.noise_rms_end
        level = f"{start:g} Jy" if end == start else f"{start:g} to {end:g} Jy"
        return [
            _diagnostic(
                Severity.INFO,
                "Planner",
                "fixed_visibility_noise",
                "noise_rms_start",
                f"The noise is fixed at {level} per visibility and does not follow the channel "
                "width or the dump time. Make sure it suits "
                f"{array.label} with {grid.channel_width_mhz * 1000:.4g} kHz channels and "
                f"{dump_time_s:g} s dumps.",
            )
        ]
    if config.rms:
        return [
            _diagnostic(
                Severity.INFO,
                "Full simulation",
                "oskar_noise",
                "rms",
                "The OSKAR telescope model supplies the noise level. Check the simulation output.",
            )
        ]
    message = "No thermal noise is configured. SKASim will simulate noiseless visibilities."
    if array.instrument not in ("MID", "LOW") and not array.default_sefd_file:
        message += (
            f" SKASim has no SEFD table for {array.name}, so there is no sensitivity until you "
            "give a station SEFD table or a noise level per visibility."
        )
    return [_diagnostic(Severity.WARNING, "Planner", "no_noise", field, message)]


def _fmt_duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.3g} h"
    if seconds >= 60:
        return f"{seconds / 60:.3g} min"
    return f"{seconds:.3g} s"


def _elevation_checks(
    t_obs_s: float,
    sweep: float,
    ha_start: float,
    array: TelescopeArray,
    center: SkyCoord,
    min_el_deg: float,
    n_timesteps: int,
    track_mode: TrackMode,
) -> list[DiagnosticCheck]:
    """Diagnostics for track time below the planner's elevation limit."""
    lat, dec = array.lat_deg, float(center.dec.deg)
    transit = 90.0 - abs(lat - dec)
    segments = up_hour_angle_segments(ha_start, ha_start + sweep, lat, dec, min_el_deg)
    full = segments == ((ha_start, ha_start + sweep),)
    out: list[DiagnosticCheck] = []
    field_name = "min_el_deg"
    longest = max_up_time_s(lat, dec, min_el_deg)
    keep_up = (
        f"The target is above {min_el_deg:g}° for at most {_fmt_duration(longest)} per day "
        "(centred on transit): use that duration or less with the track centred on transit"
        + (" or a start time when the target is up." if track_mode == "explicit_start" else ".")
        if longest
        else ""
    )
    if not segments:
        if transit <= 0:
            out.append(
                _diagnostic(
                    Severity.ERROR,
                    "Planner",
                    "never_rises",
                    field_name,
                    f"The target never rises at the {array.label} site (transit elevation "
                    f"{transit:.1f}°): there is no observable time. SKASim 0.5 would still "
                    "simulate the track (OSKAR clips sources below the horizon, so its "
                    "visibilities hold noise only).",
                )
            )
        else:
            fix = (
                f"Lower the minimum elevation below the {transit:.1f}° transit elevation."
                if transit < min_el_deg
                else keep_up
            )
            out.append(
                _diagnostic(
                    Severity.ERROR,
                    "Planner",
                    "track_below_min_elevation",
                    field_name,
                    f"The whole {_fmt_duration(t_obs_s)} track is below the {min_el_deg:g}° "
                    f"minimum elevation (transit elevation {transit:.1f}°): there is no "
                    f"observable time. {fix}",
                )
            )
        return out
    up_s = sum(hi - lo for lo, hi in segments) / sweep * t_obs_s
    if not full:
        out.append(
            _diagnostic(
                Severity.WARNING,
                "Planner",
                "low_elevation",
                field_name,
                f"{_fmt_duration(t_obs_s - up_s)} of the {_fmt_duration(t_obs_s)} track is "
                f"below the {min_el_deg:g}° minimum elevation. The planner excludes it from "
                f"the uv coverage, PSF, noise and preview: on-source time "
                f"{_fmt_duration(up_s)}. {keep_up}".rstrip(),
            )
        )
    # SKASim 0.5 starts at culmination when start_time is None (planner track_mode "centred"
    # shifts the track); it simulates every dump of its own track.
    sk_start = 0.0 if track_mode == "centred" else ha_start
    sk_segments = (
        segments
        if track_mode != "centred"
        else up_hour_angle_segments(sk_start, sk_start + sweep, lat, dec, min_el_deg)
    )
    sk_up_s = sum(hi - lo for lo, hi in sk_segments) / sweep * t_obs_s
    if sk_segments != ((sk_start, sk_start + sweep),):
        where = (
            "Its track starts at culmination (start_time=None), so "
            if track_mode == "centred"
            else ""
        )
        out.append(
            _diagnostic(
                Severity.WARNING,
                "SKASim runtime",
                "skasim_low_elevation_dumps",
                field_name,
                f"SKASim 0.5 simulates all {n_timesteps:,} dumps and does not flag low "
                f"elevations. {where}{_fmt_duration(t_obs_s - sk_up_s)} of its track is below "
                f"{min_el_deg:g}°: OSKAR keeps those dumps (it only zeroes sources below 0°), "
                "so SKASim images include them unless they are flagged before imaging.",
            )
        )
    return out


def resolve_run(
    config: SimConfig | Mapping[str, Any],
    *,
    track_mode: Literal["centred", "skasim_culmination_start"] = "centred",
    legacy_half_channel_offset: bool = False,
    low_model: LowModel = "braun2019_anchored",
    beam_model: BeamModel = "physical",
    flagged_stations: Sequence[int] = (),
    dump_time_s: float = DUMP_TIME_S,
    models: Sequence[SkyModelDescriptor] = (),
    extra_flags: Mapping[str, str] | None = None,
    base_dir: str | Path = ".",
    allow_external_paths: bool = True,
    min_el_deg: float = DEFAULT_MIN_ELEVATION_DEG,
) -> ResolvedRun:
    """Resolve the planner's run parameters without calling OSKAR or WSClean.

    ``min_el_deg`` is the planner's elevation limit (Estimate): the estimates integrate only
    the part of the track at or above it. The exported SKASim config is unaffected.
    """
    if not isinstance(config, SimConfig):
        config = SimConfig.model_validate(config)
    inferred_version = _infer_telescope_version(config, Path(base_dir), allow_external_paths)
    try:
        raw_array = get_array(config.telescope, inferred_version)
    except KeyError as exc:
        raise ValueError(
            f"{config.telescope!r} is outside the planner's telescope registry."
        ) from exc
    if not raw_array.has_layout:
        raise ValueError(
            raw_array.missing_layout_reason
            or f"No OSKAR .tm layout available for {raw_array.name}."
        )
    if track_mode not in ("centred", "skasim_culmination_start"):
        raise ValueError(f"Unknown track mode {track_mode!r}.")
    if beam_model not in ("physical", "skasim"):
        raise ValueError(f"Unknown beam model {beam_model!r}; expected 'physical' or 'skasim'.")
    _positive("dump_time_s", dump_time_s)
    min_el_deg = float(min_el_deg)
    if not 0.0 <= min_el_deg < 90.0:
        raise ValueError(f"min_el_deg must be in [0, 90) degrees. Got {min_el_deg:g}.")
    obs = config.observation
    freq = obs.frequency_mhz
    grid = resolve_grid(obs.bandwidth_mhz, obs.n_channels, obs.channel_width_mhz)
    bw, n, df = grid
    times = max(1, int(obs.observation_time_s / dump_time_s))
    if times > MAX_N_TIMESTEPS:
        raise ValueError(
            f"Resolved dump count ({times}) exceeds the maximum of {MAX_N_TIMESTEPS}; "
            "increase dump_time_s or shorten observation_time_s."
        )
    lo, hi = freq - bw / 2, freq + bw / 2
    channels = channel_frequencies(
        freq, n, df, legacy_half_channel_offset=legacy_half_channel_offset
    )
    checks = _config_checks(config, Path(base_dir), models, allow_external_paths)

    def add(severity: Severity, source: str, code: str, field: str, message: str) -> None:
        checks.append(_diagnostic(severity, source, code, field, message))

    array = filter_array(raw_array, flagged_stations)
    coverage = raw_array.freq_range_mhz
    band = pick_band(raw_array.instrument, freq) if coverage else None
    band_excluded = ()
    if raw_array.instrument == "MID" and band and not band_includes_meerkat(band.id):
        band_excluded = tuple(i for i, t in enumerate(raw_array.station_types or "") if t == "M")
        if band_excluded:
            array = filter_array(raw_array, (*flagged_stations, *band_excluded))
            add(
                Severity.INFO,
                "Planner",
                "band_excludes_meerkat",
                "observation.frequency_mhz",
                f"Band {band.id} uses {array.n_stations} SKA 15 m dishes "
                f"({len(band_excluded)} MeerKAT 13.5 m dishes have no Band {band.id} receiver).",
            )
    elif _atca_3mm_excludes_ca06(config, raw_array, Path(base_dir), allow_external_paths):
        band_excluded = (5,)
        array = filter_array(raw_array, (*flagged_stations, *band_excluded))
        add(
            Severity.INFO,
            "Planner",
            "band_excludes_ca06",
            "observation.frequency_mhz",
            f"ATCA 3mm uses {array.n_stations} active 22 m dishes "
            "(CA06 has no 3mm receiver and is excluded from uv, PSF, and noise estimates; "
            "exported 6-antenna SEFD tables assign CA06 1e12 Jy).",
        )
    flagged = tuple(sorted(set(flagged_stations)))
    if flagged:
        noun = "station" if len(flagged) == 1 else "stations"
        add(
            Severity.INFO,
            "Planner",
            "flagged_stations",
            "flagged_stations",
            f"Flagged {len(flagged)} {noun}. SKASim simulates the full array unless "
            "its .tm layout is modified.",
        )
    loaded = (
        _load_external_models(config, Path(base_dir), models, checks)
        if allow_external_paths
        else tuple(models)
    )
    center = _phase_center(config, loaded)
    if center is None:
        center = SkyCoord(150, -30, unit="deg")
        add(
            Severity.INFO,
            "Planner",
            "preview_phase_center",
            "center",
            "The preview uses the demo field until the SKASim phase centre is supplied or loaded.",
        )
    skasim_center = _skasim_catalogue_center(config, loaded)
    if skasim_center is not None and (offset := center.separation(skasim_center).deg) > 1 / 3600:
        add(
            Severity.WARNING,
            "SKASim runtime",
            "skasim_phase_center",
            "center",
            "The plan has no phase centre. SKASim would point at the average RA and Dec of the "
            f"first catalogue ({skasim_center.ra.deg:.4f}°, {skasim_center.dec.deg:.4f}°), "
            f"{offset:.3g}° from the centre of its sources used here. Set the phase centre.",
        )
    resolved_track: TrackMode = "explicit_start" if obs.start_time is not None else track_mode
    sweep = math.tau * obs.observation_time_s / SIDEREAL_DAY_S
    ha_start = _hour_angle(obs.start_time, resolved_track, sweep, center, array.lon_deg)
    if resolved_track == "centred":
        add(
            Severity.WARNING,
            "SKASim runtime",
            "centred_track",
            "observation.start_time",
            "The planner centres the track on culmination. With start_time=None, SKASim "
            "starts at culmination. An explicit UTC start time can align the tracks.",
        )
    for check in _elevation_checks(
        obs.observation_time_s,
        sweep,
        ha_start,
        array,
        center,
        min_el_deg,
        times,
        resolved_track,
    ):
        checks.append(check)
    if obs.observation_time_s < dump_time_s:
        add(
            Severity.WARNING,
            "Planner",
            "short_observation",
            "observation.observation_time_s",
            f"An observation shorter than the {dump_time_s:g} s dump time "
            "still produces one time step.",
        )
    if not (7.5 <= dump_time_s <= 8.5):
        add(
            Severity.INFO,
            "SKASim runtime",
            "custom_dump_time",
            "observation.dump_time_s",
            f"Correlator dump time is set to {dump_time_s:g} s for planning "
            f"(time smearing and MS size). SKASim 0.5 uses {SKASIM_PIPELINE_DUMP_S} s dumps.",
        )
    if legacy_half_channel_offset:
        add(
            Severity.INFO,
            "Planner PoC",
            "legacy_half_channel_offset",
            "observation",
            f"The legacy grid shifts the channel centres down by {df / 2:g} MHz.",
        )
    if array.name == "SKA1LOW":
        add(
            Severity.WARNING,
            "Karabo",
            "legacy_low_site",
            "telescope",
            "The legacy SKA1LOW layout is at longitude 0°, latitude −50°.",
        )
    if array.name == "e-MERLIN" and freq >= 18000:
        flagged_set = set(flagged)
        defford_idx = station_index(raw_array, "Defford")
        lovell_idx = station_index(raw_array, "Lovell")
        no_lovell = next(s.label for s in STATION_SUBSETS["e-MERLIN"] if s.id == "no-lovell")
        defford_off = defford_idx in flagged_set
        lovell_off = lovell_idx in flagged_set
        if defford_off and lovell_off:
            tail = "(both are excluded in the planner)."
        elif lovell_off:
            tail = (
                "(Lovell is already excluded; exclude Defford in the Array tab "
                "to match K-band uv coverage)."
            )
        elif defford_off:
            tail = (
                f"(Defford is already excluded; choose '{no_lovell}' or exclude "
                "Lovell in the Array tab to match K-band uv coverage)."
            )
        else:
            tail = "(exclude them in the Array tab to match K-band uv coverage)."
        add(
            Severity.INFO,
            "Planner",
            "emerlin_kband_antennas",
            "observation.frequency_mhz",
            f"e-MERLIN K-band (19–25 GHz) operates with 5 antennas: Defford (#{defford_idx + 1}) "
            f"and Lovell (#{lovell_idx + 1}) have no K-band receiver {tail}",
        )
    if array.name in _KARABO_MISSING:
        add(
            Severity.WARNING,
            "SKASim runtime",
            "skasim_no_layout",
            "telescope",
            f"SKASim cannot simulate {array.name} yet: Karabo 0.36.0 has no station layout for it. "
            "The estimates here use the planner's own layout.",
        )
    if array.name in _KARABO_WITHOUT_VERSIONS:
        add(
            Severity.WARNING,
            "SKASim runtime",
            "skasim_other_layout",
            "telescope",
            f"SKASim would simulate another {array.name} layout: Karabo 0.36.0 has a single one, "
            f"with LBA and HBA stations together, instead of the {array.n_stations} HBA stations "
            f"of {array.label} used here. The exported config therefore names no configuration.",
        )
    if array.name == "LOFAR" and freq < 100:
        add(
            Severity.INFO,
            "Planner",
            "lofar_lba_aperture",
            "observation.frequency_mhz",
            (
                "LOFAR below 100 MHz: station positions come from the HBA layout. The physical "
                "primary beam uses the LBA apertures (LBA_OUTER 81.34 m for Dutch stations, "
                "LBA_INTL 65 m for international stations)."
                if beam_model == "physical"
                else "LOFAR below 100 MHz: SKASim 0.5 parity uses a 25 m aperture "
                "for every station; real LBA stations (65-81 m) have much narrower primary beams."
            ),
        )

    geometries = {}
    spectral_modes: dict[str, SpectralMode] = {}
    has_cube = any(model.type == "spectral_cube" for model in config.models) or any(
        model.kind == "spectral_cube" for model in loaded
    )
    flag_blocks = []
    for index, block in enumerate(config.imaging):
        try:
            geometry = resolve_image_geometry(
                block.fov_deg,
                block.requested_pixels,
                block.cell_size_arcsec,
                freq,
                array.bmax_m,
                array.skasim_diameter_m,
            )
        except ValueError as exc:
            add(
                Severity.ERROR,
                "SKASim runtime",
                "image_geometry",
                f"imaging[{index}]",
                f"[{block.tag}] {exc}",
            )
        else:
            geometries[block.tag] = geometry
            for warning in geometry.warnings:
                add(
                    Severity.WARNING,
                    "SKASim runtime",
                    "image_geometry",
                    f"imaging[{index}]",
                    f"[{block.tag}] {warning} SKASim compares the pixel with λ/Bmax "
                    f"({geometry.theoretical_beam_arcsec:.3g}″), the narrowest possible beam.",
                )
        if block.imager == "oskar-dirty" and block.robust != 0:
            add(
                Severity.INFO,
                "SKASim runtime",
                "ignored_robust",
                f"imaging[{index}].robust",
                f"[{block.tag}] The OSKAR dirty imager ignores robust and uses natural weighting.",
            )
        if block.spectral_mode == "auto":
            effective_mode: SpectralMode = (
                "cube" if has_cube and block.imager == "wsclean" else "continuum"
            )
        else:
            effective_mode = block.spectral_mode
        spectral_modes[block.tag] = effective_mode
        flag_block = block.model_dump()
        if block.imager == "wsclean" and (
            effective_mode == "cube"
            or (block.spectral_mode == "continuum" and block.channels_out is None)
        ):
            flag_block["join_channels"] = False
        if block.imager == "wsclean" and effective_mode == "cube":
            flag_block["multiscale"] = False
            extra_text = (extra_flags or {}).get(block.tag, "")
            if (
                block.multiscale is True
                or block.multiscale_scales
                or (extra_text and "multiscale_scales" in parse_extra(extra_text).fields)
            ):
                add(
                    Severity.WARNING,
                    "SKASim rule",
                    "cube_disables_multiscale",
                    f"imaging[{index}].multiscale",
                    f"[{block.tag}] SKASim 0.5 disables -multiscale and -multiscale-scales in "
                    "spectral_mode='cube'; WSClean will run standard CLEAN per channel.",
                )
        if extra_flags and extra_flags.get(block.tag):
            flag_block["extra"] = extra_flags[block.tag]
        flag_blocks.append(flag_block)
    checks.extend(extra_checks(flag_blocks))

    diffraction = _diffraction_fov(freq, array.skasim_diameter_m)
    sim_fov = simulation_fov_deg(diffraction, (g.effective_fov_deg for g in geometries.values()))
    beam = GaussianStationBeam(sim_fov, freq * 1e6)
    if sim_fov > diffraction * 1.0001:
        add(
            Severity.WARNING,
            "SKASim runtime",
            "widened_simulation_beam",
            "imaging",
            f"An imaging pass expands the Gaussian beam field to {sim_fov:.4g}° "
            f"from the diffraction field of {diffraction:.4g}°.",
        )

    if coverage and (lo < coverage[0] or hi > coverage[1]):
        add(
            Severity.ERROR,
            "Planner",
            "band_outside_coverage",
            "observation",
            f"The observing band [{lo:g}, {hi:g}] MHz exceeds the array's "
            f"[{coverage[0]:g}, {coverage[1]:g}] MHz coverage.",
        )
    elif bands := BANDS.get(array.instrument, ()):
        touched = [b for b in bands if b.lo_mhz < hi and lo < b.hi_mhz]
        if not any(b.lo_mhz <= lo and hi <= b.hi_mhz for b in touched):
            ranges = ", ".join(f"{b.id} ({b.lo_mhz:g}–{b.hi_mhz:g} MHz)" for b in touched or bands)
            add(
                Severity.WARNING,
                "Planner",
                "receiver_band_straddle" if touched else "outside_receiver_bands",
                "observation",
                f"The observed band {lo:g}–{hi:g} MHz "
                + (
                    f"does not fit in one {array.observatory} receiver band: it reaches {ranges}. "
                    "Reduce the bandwidth or move the centre frequency."
                    if touched
                    else f"is outside every {array.observatory} receiver band: {ranges}."
                ),
            )
    sefd = _resolve_sefds(
        config,
        raw_array,
        array,
        band,
        bw,
        low_model,
        set(flagged).union(band_excluded),
        Path(base_dir),
        allow_external_paths,
    )
    if sefd is not None:
        if sefd.provenance == Provenance.PLACEHOLDER:
            add(
                Severity.INFO, "Planner", "placeholder_sefd", "observation.frequency_mhz", sefd.note
            )
        if band and band.id in {"5a", "5b"} and "M" in (raw_array.station_types or ""):
            for index, block in enumerate(config.imaging):
                if block.imager == "oskar-dirty":
                    add(
                        Severity.WARNING,
                        "Planner",
                        "band5_oskar_dirty",
                        f"imaging[{index}].imager",
                        f"[{block.tag}] Band {sefd.band.id} uses 1e12 Jy for MeerKAT. "
                        "OSKAR dirty imaging does not apply the post-simulation injection weights.",
                    )
        if raw_array.name == "ATCA" and 5 in band_excluded:
            for index, block in enumerate(config.imaging):
                if block.imager == "oskar-dirty":
                    add(
                        Severity.WARNING,
                        "Planner",
                        "atca_3mm_oskar_dirty",
                        f"imaging[{index}].imager",
                        f"[{block.tag}] ATCA 3mm assigns 1e12 Jy to CA06 (no 3mm receiver). "
                        "OSKAR dirty imaging does not apply the post-simulation injection weights.",
                    )
    checks.extend(_noise_checks(config, sefd, low_model, raw_array, grid, dump_time_s))

    continuum_refs = {
        model.reference_frequency_hz
        for model in [*config.models, *loaded]
        if (
            isinstance(model, ContinuumIAlphaModelEntry)
            or isinstance(model, SkyModelDescriptor)
            and model.kind == "continuum_i_alpha"
        )
        and model.reference_frequency_hz is not None
    }
    for reference_hz in sorted(continuum_refs):
        offset = max(abs(lo * 1e6 / reference_hz - 1), abs(hi * 1e6 / reference_hz - 1))
        if bw / freq >= 0.2 or offset >= 0.1:
            add(
                Severity.WARNING,
                "SKASim runtime",
                "wideband_linear_taylor",
                "models",
                "SKASim predicts continuum_i_alpha with a linear Taylor approximation. "
                f"This band reaches {offset:.1%} from the {reference_hz / 1e6:g} MHz reference.",
            )
    if not (loaded or config.models or any(getattr(config, key) for key in _LEGACY_SKY_FIELDS)):
        if config.source_flux_jy == [10.0]:
            add(
                Severity.INFO,
                "SKASim runtime",
                "default_point_source",
                "models",
                "SKASim generates a single 10 Jy source in the default field.",
            )
    rows = array.n_stations * (array.n_stations - 1) // 2 * times
    has_images = any(model.type != "component_sky_model" for model in config.models) or any(
        model.kind != "component_sky_model" for model in loaded
    )
    ms_bytes = rows * (n * (80 if has_images else 48) + 120)
    if ms_bytes > 200e9:
        add(
            Severity.WARNING,
            "Planner",
            "large_measurement_set",
            "observation",
            f"The estimated measurement set size is {ms_bytes / 1e9:.3g} GB.",
        )
    run = ResolvedRun(
        config=config,
        array=array,
        flagged_stations=flagged,
        band_excluded_stations=band_excluded,
        extra_flags=dict(extra_flags or {}),
        dump_time_s=float(dump_time_s),
        grid=grid,
        channel_frequencies_mhz=channels,
        band_edges_mhz=(lo, hi),
        n_timesteps=times,
        track_mode=resolved_track,
        start_time=obs.start_time,
        hour_angle_start_rad=ha_start,
        hour_angle_end_rad=ha_start + sweep,
        center=center,
        geometries=geometries,
        spectral_modes=spectral_modes,
        diffraction_fov_deg=diffraction,
        simulation_fov_deg=sim_fov,
        beam=beam,
        sefd=sefd,
        models=loaded,
        low_model=low_model,
        legacy_half_channel_offset=legacy_half_channel_offset,
        beam_model=beam_model,
        min_el_deg=min_el_deg,
        checks=tuple(checks),
    )
    if loaded:
        from .estimate.primary_beam import resolve_primary_beam

        checks.extend(model_validation_checks(run, resolve_primary_beam(run)))
        run = replace(run, checks=tuple(checks))
    return run


def model_validation_checks(run, effective_beam):
    freq = run.config.observation.frequency_mhz
    return validate_models(
        run.models,
        center=run.center,
        frequency_mhz=freq,
        bandwidth_mhz=run.grid.bandwidth_mhz,
        channel_width_mhz=run.grid.channel_width_mhz,
        simulation_fov_deg=run.simulation_fov_deg,
        power_fwhm_deg=effective_beam.fwhm_deg(freq * 1e6),
        pb_provenance=effective_beam.provenance,
    )


def sanitize_skasim_json(
    raw_json: str | bytes,
) -> tuple[str, float | None, list[DiagnosticCheck]]:
    """Strip legacy ``observation.integration_time_s`` from SKASim JSON and return dump time."""
    text = raw_json.decode("utf-8") if isinstance(raw_json, bytes) else raw_json
    try:
        parsed_raw = json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return text, None, []
    if not isinstance(parsed_raw, dict) or not isinstance(parsed_raw.get("observation"), dict):
        return text, None, []
    obs_dict = parsed_raw["observation"]
    if "integration_time_s" not in obs_dict:
        return text, None, []
    integ = obs_dict.pop("integration_time_s")
    dump_time_s: float | None = None
    note = ""
    if (
        isinstance(integ, (int, float))
        and not isinstance(integ, bool)
        and math.isfinite(integ)
        and integ > 0
    ):
        dump_time_s = float(min(integ, MAX_DUMP_TIME_S))
        if integ > MAX_DUMP_TIME_S:
            note = f", the planner's maximum instead of {integ:g} s,"
    check = _diagnostic(
        Severity.WARNING,
        "SKASim config",
        "ignored_integration_time",
        "observation.integration_time_s",
        "observation.integration_time_s is not accepted by SKASim's ObsConfig; "
        f"mapped to planner dump time ({dump_time_s or DUMP_TIME_S:g} s{note}) "
        "and omitted from SKASim export.",
    )
    return json.dumps(parsed_raw), dump_time_s, [check]


def import_skasim_config(
    raw_json: str | bytes,
    *,
    base_dir: str | Path = ".",
    allow_external_paths: bool = True,
) -> tuple[SimConfig, list[DiagnosticCheck]]:
    """Parse SKASim JSON and report compatibility and file-availability checks."""
    sanitized, _, compat_checks = sanitize_skasim_json(raw_json)
    config = SimConfig.model_validate_json(sanitized)
    inferred_version = _infer_telescope_version(config, Path(base_dir), allow_external_paths)
    if config.telescope_version is None and inferred_version is not None:
        config = config.model_copy(update={"telescope_version": inferred_version})
    return config, [
        *compat_checks,
        *_config_checks(config, Path(base_dir), allow_external_paths=allow_external_paths),
    ]


# What Karabo 0.36.0, the version SKASim 0.5 is built on, does with telescopes that the planner
# has its own layouts for. To be dropped once SKASim can say which telescopes it can simulate.
_KARABO_WITHOUT_VERSIONS = frozenset({"LOFAR"})
_KARABO_MISSING = frozenset({"e-MERLIN"})


def export_skasim_config(
    config: SimConfig | ResolvedRun | Mapping[str, Any],
    *,
    extra_flags: Mapping[str, str] | None = None,
    indent: int = 2,
) -> str:
    """Export a portable SKASim JSON config, optionally mapping extra WSClean flags."""
    if isinstance(config, ResolvedRun):
        config = config.config
    if not isinstance(config, SimConfig):
        config = SimConfig.model_validate(config)

    # In particular, preserve the absence of implicit pixels for FoV-/cell-only geometry.
    data = config.model_dump(mode="json", exclude_none=True, exclude_unset=True)
    if not config.source_flux_jy:
        data.pop("source_flux_jy", None)
    try:
        array = get_array(config.telescope, config.telescope_version)
    except KeyError:
        pass
    else:
        if "telescope" in data:
            data["telescope"] = array.name
        if array.name in _KARABO_WITHOUT_VERSIONS:
            data.pop("telescope_version", None)
        elif array.telescope_version and (
            config.telescope_version is None or array.instrument not in ("MID", "LOW")
        ):
            data["telescope_version"] = array.telescope_version
    if extra_flags:
        passes = data.setdefault(
            "imaging",
            [
                block.model_dump(mode="json", exclude_unset=True, exclude_none=True)
                for block in config.imaging
            ],
        )
        remaining = dict(extra_flags)
        for block, imaging in zip(config.imaging, passes, strict=True):
            extra = remaining.pop(block.tag, "")
            if not extra or block.imager != "wsclean":
                continue
            flags = parse_extra(extra)
            if flags.bad:
                raise ValueError(f"[{block.tag}] Invalid WSClean arguments {flags.bad!r}.")
            imported = extra_from_import(block)
            cmd_parsed = parse_extra(imported.extra)
            if not cmd_parsed.bad:
                for k, v in cmd_parsed.fields.items():
                    imaging.setdefault(k, v)
            imaging.update(flags.managed_fields)
            imaging.update(flags.fields)
            merged_groups: list[list[str]] = []
            seen_flags: dict[str, int] = {}
            for tokens_src in (
                () if cmd_parsed.bad else cmd_parsed.passthrough,
                flags.passthrough,
            ):
                for grp in flag_groups(tokens_src):
                    key_fl = grp[0].lower()
                    if key_fl in seen_flags:
                        merged_groups[seen_flags[key_fl]] = grp
                    else:
                        seen_flags[key_fl] = len(merged_groups)
                        merged_groups.append(grp)
            flat_pass = [tok for grp in merged_groups for tok in grp]
            base_tokens = split_wsclean_command(imported.cmd)
            if flat_pass:
                imaging["wsclean_command"] = shlex.join([*base_tokens, *flat_pass])
            elif "wsclean_command" in imaging and not cmd_parsed.bad:
                if base_tokens == ["wsclean"]:
                    imaging.pop("wsclean_command", None)
                else:
                    imaging["wsclean_command"] = shlex.join(base_tokens)
        if remaining:
            raise ValueError(f"Unknown imaging tags {', '.join(remaining)}.")
    # Revalidate any first-class fields populated from WSClean flags.
    validated = SimConfig.model_validate(data)
    return validated.model_dump_json(exclude_none=True, exclude_unset=True, indent=indent)
