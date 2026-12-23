"""In-memory sky models and SKASim's component catalogue format."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Self

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..provenance import DiagnosticCheck

ModelKind = Literal[
    "component_sky_model",
    "continuum_i_alpha",
    "casa_taylor_terms",
    "spectral_cube",
    "static_stokes_maps",
    "alpha",
]


class CatalogSource(BaseModel):
    """The fields read by SKASim Source.from_json, in its native units."""

    model_config = ConfigDict(allow_inf_nan=False, extra="ignore")

    ra: float
    dec: float = Field(ge=-90, le=90)
    I: float  # noqa: E741
    Q: float
    U: float
    V: float
    ref_freq: float = Field(ge=0)
    spec_index: float
    rot_meas: float
    major_axis: float = Field(ge=0)
    minor_axis: float = Field(ge=0)
    pa: float
    true_redshift: float
    obs_redshift: float


class InlineSourceInput(BaseModel):
    """A point or Gaussian with either absolute coordinates or sky offsets."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    ra_deg: float | None = Field(default=None, ge=0, lt=360)
    dec_deg: float | None = Field(default=None, ge=-90, le=90)
    east_offset_arcsec: float = 0.0
    north_offset_arcsec: float = 0.0
    flux_jy: float = Field(gt=0)
    reference_frequency_hz: float = Field(default=1.4e9, gt=0)
    spectral_index: float = -0.7
    major_axis_arcsec: float = Field(default=0, ge=0)
    minor_axis_arcsec: float = Field(default=0, ge=0)
    pa_deg: float = 0.0

    @model_validator(mode="after")
    def _validate_source(self) -> Self:
        if (self.ra_deg is None) != (self.dec_deg is None):
            raise ValueError("Supply both ra_deg and dec_deg for an absolute position.")
        if self.ra_deg is not None and (self.east_offset_arcsec or self.north_offset_arcsec):
            raise ValueError("Choose absolute coordinates or sky offsets for each source.")
        if self.major_axis_arcsec < self.minor_axis_arcsec or (
            self.major_axis_arcsec > 0 and self.minor_axis_arcsec == 0
        ):
            raise ValueError("A Gaussian requires major_axis_arcsec >= minor_axis_arcsec > 0.")
        return self


@dataclass(frozen=True)
class SourceColumns:
    """Vectorized column arrays cached for fast NumPy projection and splatting."""

    ra: NDArray[np.float64]
    dec: NDArray[np.float64]
    flux_i: NDArray[np.float64]
    flux_q: NDArray[np.float64]
    flux_u: NDArray[np.float64]
    flux_v: NDArray[np.float64]
    rot_meas: NDArray[np.float64]
    ref_freq: NDArray[np.float64]
    spec_index: NDArray[np.float64]
    major_axis: NDArray[np.float64]
    minor_axis: NDArray[np.float64]
    pa: NDArray[np.float64]
    unique_ref_freqs: tuple[float, ...]
    has_spectral_index: bool


@dataclass(frozen=True, eq=False)
class SkyModelDescriptor:
    """A model and its loaded arrays, with spatial axes ordered (y, x)."""

    kind: ModelKind
    name: str
    path: str | None = None
    data: NDArray[np.float32] | None = None
    wcs: WCS | None = None
    bunit: str = ""
    sources: tuple[CatalogSource, ...] = ()
    alpha: SkyModelDescriptor | None = None
    tt1_data: NDArray[np.float32] | None = None
    reference_frequency_hz: float | None = None
    frequencies_hz: NDArray[np.float64] | None = None
    frequency_edges_hz: NDArray[np.float64] | None = None
    specsys: str | None = None
    checks: tuple[DiagnosticCheck, ...] = ()
    demo: bool = False
    description: str | None = None
    #: SKASim cannot read the file on disk (CSV, TXT, a JSON object around the list), so exports
    #: write ``catalogue_json()`` instead of copying or referencing it.
    converted: bool = False
    _source_columns: SourceColumns | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def source_columns(self) -> SourceColumns | None:
        if not self.sources:
            return None
        cols = self._source_columns
        if cols is not None:
            return cols
        src = self.sources
        ra = np.fromiter((s.ra for s in src), dtype=np.float64, count=len(src))
        dec = np.fromiter((s.dec for s in src), dtype=np.float64, count=len(src))
        flux_i = np.fromiter((s.I for s in src), dtype=np.float64, count=len(src))
        flux_q = np.fromiter((s.Q for s in src), dtype=np.float64, count=len(src))
        flux_u = np.fromiter((s.U for s in src), dtype=np.float64, count=len(src))
        flux_v = np.fromiter((s.V for s in src), dtype=np.float64, count=len(src))
        rot_meas = np.fromiter((s.rot_meas for s in src), dtype=np.float64, count=len(src))
        ref_freq = np.fromiter((s.ref_freq for s in src), dtype=np.float64, count=len(src))
        spec_index = np.fromiter((s.spec_index for s in src), dtype=np.float64, count=len(src))
        major_axis = np.fromiter((s.major_axis for s in src), dtype=np.float64, count=len(src))
        minor_axis = np.fromiter((s.minor_axis for s in src), dtype=np.float64, count=len(src))
        pa = np.fromiter((s.pa for s in src), dtype=np.float64, count=len(src))
        cols = SourceColumns(
            ra=ra,
            dec=dec,
            flux_i=flux_i,
            flux_q=flux_q,
            flux_u=flux_u,
            flux_v=flux_v,
            rot_meas=rot_meas,
            ref_freq=ref_freq,
            spec_index=spec_index,
            major_axis=major_axis,
            minor_axis=minor_axis,
            pa=pa,
            unique_ref_freqs=tuple(float(v) for v in np.unique(ref_freq)),
            has_spectral_index=bool(np.any(spec_index != 0)),
        )
        object.__setattr__(self, "_source_columns", cols)
        return cols

    @property
    def spatial_shape(self) -> tuple[int, int] | None:
        return None if self.data is None else (self.data.shape[-2], self.data.shape[-1])

    @property
    def frequency_range_hz(self) -> tuple[float, float] | None:
        edges = self.frequency_edges_hz
        return None if edges is None else (float(edges.min()), float(edges.max()))

    def catalogue_json(self) -> list[dict[str, Any]]:
        """Return the list of source objects SKASim reads from a JSON catalogue."""
        if self.kind != "component_sky_model":
            raise ValueError("Only component sky models have a catalogue.")
        return [source.model_dump() for source in self.sources]


def build_inline_catalogue(
    sources: Sequence[InlineSourceInput | Mapping[str, Any]],
    center_ra_deg: float,
    center_dec_deg: float,
    name: str,
) -> SkyModelDescriptor:
    """Build a SKASim JSON-ready catalogue without creating a file."""
    if not sources:
        raise ValueError("Provide at least one inline source.")
    center = SkyCoord(center_ra_deg, center_dec_deg, unit="deg")
    catalogue = []
    for item in sources:
        source = (
            item if isinstance(item, InlineSourceInput) else InlineSourceInput.model_validate(item)
        )
        if source.ra_deg is None:
            position = center.spherical_offsets_by(
                source.east_offset_arcsec * u.arcsec,
                source.north_offset_arcsec * u.arcsec,
            )
            ra, dec = position.ra.deg, position.dec.deg
        else:
            ra, dec = source.ra_deg, source.dec_deg
        catalogue.append(
            CatalogSource(
                ra=ra,
                dec=dec,
                I=source.flux_jy,
                Q=0,
                U=0,
                V=0,
                ref_freq=source.reference_frequency_hz,
                spec_index=source.spectral_index,
                rot_meas=0,
                major_axis=source.major_axis_arcsec,
                minor_axis=source.minor_axis_arcsec,
                pa=source.pa_deg,
                true_redshift=0,
                obs_redshift=0,
            )
        )
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_") or "inline_catalogue"
    return SkyModelDescriptor(
        kind="component_sky_model",
        name=name,
        path=f"models/{stem}.json",
        sources=tuple(catalogue),
    )
