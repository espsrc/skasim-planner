"""SKA layouts and station sensitivity tables used by the planner."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cache
from importlib.resources import files
from math import isfinite, pi
from typing import Literal

import numpy as np
from astropy.constants import c
from numpy.typing import NDArray
from pydantic import field_serializer

from .provenance import MeasuredValue, Provenance

Instrument = Literal["MID", "LOW"]
LowModel = Literal["braun2019_anchored", "skasim_flat", "poc_v21"]
C_M_S = float(c.value)
TELESCOPE_VERSION = "ska-ost-array-config-2.3.1"
LOW_SEFD_FILE = "data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json"
FREQ_RANGES_MHZ = {"MID": (350.0, 15400.0), "LOW": (50.0, 350.0)}


@dataclass(frozen=True)
class ReceiverBand:
    id: str
    lo_mhz: float
    hi_mhz: float

    @property
    def center_mhz(self) -> float:
        return (self.lo_mhz + self.hi_mhz) / 2


BANDS: dict[Instrument, tuple[ReceiverBand, ...]] = {
    "MID": (
        ReceiverBand("1", 350, 1050),
        ReceiverBand("2", 950, 1760),
        ReceiverBand("3", 1650, 3050),
        ReceiverBand("4", 2800, 5180),
        ReceiverBand("5a", 4600, 8500),
        ReceiverBand("5b", 8300, 15400),
    ),
    "LOW": (ReceiverBand("LOW", 50, 350),),
}


@dataclass(frozen=True)
class MidSEFDTable:
    ska_jy: float
    meerkat_jy: float
    file: str | None = None


MID_SEFD = {
    "1": MidSEFDTable(538.2269, 618.9414, "data/sefd/ska-mid-aastar-band1-sefd.json"),
    "2": MidSEFDTable(303.8493, 461.2323, "data/sefd/ska-mid-aastar-band2-sefd.json"),
    "3": MidSEFDTable(350, 1e12),
    "4": MidSEFDTable(350, 1e12),
    "5a": MidSEFDTable(309.2263, 1e12, "data/sefd/ska-mid-aastar-band5a-sefd.json"),
    "5b": MidSEFDTable(401.38, 1e12, "data/sefd/ska-mid-aastar-band5b-sefd.json"),
}


def band_includes_meerkat(band_id: str) -> bool:
    return MID_SEFD[band_id].meerkat_jy < 1e11


@dataclass(frozen=True, eq=False)
class TelescopeArray:
    name: str
    label: str
    instrument: Instrument
    telescope_version: str | None
    lon_deg: float
    lat_deg: float
    dish_diameter_m: float
    freq_range_mhz: tuple[float, float]
    n_stations: int
    e: NDArray[np.float64]
    n: NDArray[np.float64]
    u: NDArray[np.float64]
    station_types: str | None
    bmin_m: float
    bmax_m: float


class StationSEFDs(MeasuredValue):
    model_config = {"arbitrary_types_allowed": True}

    value: NDArray[np.float64]
    band: ReceiverBand
    note: str
    skasim_file: str | None = None

    @field_serializer("value", when_used="json")
    def _value_as_list(self, value: NDArray[np.float64]) -> list[float]:
        return value.tolist()


def _data_file(name: str) -> str:
    return files("skasim_planner").joinpath("data", name).read_text(encoding="utf-8")


def _baseline_limits(e, n, u):
    positions = np.column_stack((e, n, u))
    i, j = np.triu_indices(len(e), k=1)
    lengths = np.linalg.norm(positions[j] - positions[i], axis=1)
    return float(lengths.min()), float(lengths.max())


def filter_array(array: TelescopeArray, flagged_stations: Sequence[int]) -> TelescopeArray:
    flagged = set(flagged_stations)
    if not flagged:
        return array
    if any(not isinstance(i, (int, np.integer)) or not 0 <= i < array.n_stations for i in flagged):
        raise ValueError(f"Station indices must be integers in [0, {array.n_stations})")
    keep = np.ones(array.n_stations, dtype=bool)
    keep[np.array(list(flagged), dtype=int)] = False
    if keep.sum() < 2:
        raise ValueError("At least two active stations are required")
    e, n, u = (axis[keep] for axis in (array.e, array.n, array.u))
    for axis in (e, n, u):
        axis.setflags(write=False)
    types = array.station_types
    if types is not None:
        types = "".join(types[i] for i in np.flatnonzero(keep))
    bmin, bmax = _baseline_limits(e, n, u)
    return replace(
        array, n_stations=len(e), e=e, n=n, u=u, station_types=types, bmin_m=bmin, bmax_m=bmax
    )


@cache
def _arrays() -> dict[str, TelescopeArray]:
    arrays = {}
    for name, data in json.loads(_data_file("arrays.json")).items():
        instrument: Instrument = "LOW" if "LOW" in name else "MID"
        suffix = name.partition("-AA")[2]
        label = (
            ("AA*" if suffix == "star" else f"AA{suffix}") if suffix else (f"{name} (legacy model)")
        )
        e, n, u = (np.array(data[key], dtype=np.float64) for key in ("e", "nn", "u"))
        for axis in (e, n, u):
            axis.setflags(write=False)
        arrays[name] = TelescopeArray(
            name,
            label,
            instrument,
            TELESCOPE_VERSION if suffix else None,
            data["lon"],
            data["lat"],
            15.0 if instrument == "MID" else 38.0,
            FREQ_RANGES_MHZ[instrument],
            data["n"],
            e,
            n,
            u,
            data["types"],
            *_baseline_limits(e, n, u),
        )
    return arrays


def list_telescopes() -> tuple[TelescopeArray, ...]:
    return tuple(_arrays().values())


def get_array(name: str) -> TelescopeArray:
    return _arrays()[name]


def pick_band(instrument: Instrument, freq_mhz: float) -> ReceiverBand | None:
    candidates = [b for b in BANDS[instrument] if b.lo_mhz <= freq_mhz <= b.hi_mhz]
    if instrument == "MID":
        return min(
            candidates,
            key=lambda band: (MID_SEFD[band.id].file is None, abs(freq_mhz - band.center_mhz)),
            default=None,
        )
    return next(iter(candidates), None)


@cache
def _braun_table() -> tuple[str, NDArray[np.float64], NDArray[np.float64], float]:
    data = json.loads(_data_file("braun2019_low_sefd.json"))
    return (
        data["reference"],
        np.array(data["freq_mhz"]),
        np.array(data["sefd_jy"]),
        data["skasim_200mhz_jy"],
    )


def _braun_effective_sefd(
    lo: float,
    hi: float,
    freq: NDArray[np.float64],
    sefd: NDArray[np.float64],
) -> float:
    log_freq, log_sefd = np.log(freq), np.log(sefd)
    if lo == hi:
        return float(np.exp(np.interp(np.log(lo), log_freq, log_sefd)))

    # Log-log interpolation is a power law on each segment. Integrate SEFD^-2
    # over each segment to obtain the noise-equivalent value for uniform channels.
    edges = np.r_[lo, freq[(freq > lo) & (freq < hi)], hi]
    log_values = np.interp(np.log(edges), log_freq, log_sefd)
    log_ratio = np.log1p(np.diff(edges) / edges[:-1])
    exponent = log_ratio - 2 * np.diff(log_values)
    factor = np.divide(
        np.expm1(exponent),
        exponent,
        out=np.ones_like(exponent),
        where=exponent != 0,
    )
    integral = np.sum(edges[:-1] * np.exp(-2 * log_values[:-1]) * log_ratio * factor)
    return float((integral / (hi - lo)) ** -0.5)


def _poc_sefd(freq_mhz: float, anchor: float) -> float:
    def tsys_per_area(frequency: float) -> float:
        wavelength = C_M_S / (frequency * 1e6)
        area = min(256 * wavelength**2 / 3, pi * 19**2)
        return (40 + 60 * wavelength**2.55) / area

    return anchor * (tsys_per_area(freq_mhz) / tsys_per_area(200.0))


def station_sefds(
    array: TelescopeArray,
    freq_mhz: float,
    bw_mhz: float = 0.0,
    low_model: LowModel = "braun2019_anchored",
) -> StationSEFDs:
    """Return one SEFD per station, in the order of the array layout."""
    if not isfinite(bw_mhz) or bw_mhz < 0:
        raise ValueError("bw_mhz must be finite and nonnegative")
    band = pick_band(array.instrument, freq_mhz)
    if band is None:
        raise ValueError(f"{freq_mhz:g} MHz is outside SKA-{array.instrument} receiver coverage")

    if array.instrument == "MID":
        table = MID_SEFD[band.id]
        types = array.station_types or "S" * array.n_stations
        values = np.where(np.array(list(types)) == "M", table.meerkat_jy, table.ska_jy)
        provenance = Provenance.SKASIM_RULE if table.file else Provenance.PLACEHOLDER
        source = table.file or f"Planner placeholder for SKA-MID Band {band.id}"
        note = f"Band {band.id} uses {table.ska_jy:g} Jy per SKA dish."
        if "M" in types:
            note += f" MeerKAT dishes use {table.meerkat_jy:g} Jy."
        file = table.file if array.name == "SKA-MID-AAstar" else None
        return StationSEFDs(
            value=values,
            unit="Jy",
            provenance=provenance,
            source=source,
            band=band,
            note=note,
            skasim_file=file,
        )

    reference, frequencies, braun, anchor = _braun_table()
    provenance = Provenance.PLACEHOLDER
    formula = None
    if low_model == "braun2019_anchored":
        lo = max(band.lo_mhz, freq_mhz - bw_mhz / 2)
        hi = min(band.hi_mhz, freq_mhz + bw_mhz / 2)
        braun_200 = float(braun[frequencies == 200][0])
        value = (
            anchor
            if lo == hi == 200
            else (_braun_effective_sefd(lo, hi, frequencies, braun) * (anchor / braun_200))
        )
        source = reference
        formula = "SEFD_eff = (SKASim_200 / Braun_200) * mean(Braun_SEFD^-2)^-0.5"
        note = (
            f"Braun Table 9 scaled to SKASim's {anchor:g} Jy station SEFD at 200 MHz, "
            f"{anchor / braun_200:.2f}× Braun's {braun_200:.0f} Jy."
        )
    elif low_model == "skasim_flat":
        value, source, provenance = anchor, LOW_SEFD_FILE, Provenance.SKASIM_RULE
        note = "SKASim applies its 200 MHz station SEFD across the LOW band."
    elif low_model == "poc_v21":
        value, source = _poc_sefd(freq_mhz, anchor), "Planner PoC v2.1"
        note = "PoC v2.1 sky-noise and effective-area scaling at the band centre."
    else:
        raise ValueError(f"Unknown LOW SEFD model {low_model!r}")
    return StationSEFDs(
        value=np.full(array.n_stations, value),
        unit="Jy",
        provenance=provenance,
        source=source,
        formula=formula,
        band=band,
        note=note,
        skasim_file=LOW_SEFD_FILE if array.name == "SKA-LOW-AAstar" else None,
    )
