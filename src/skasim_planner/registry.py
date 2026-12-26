"""OSKAR layouts and station sensitivity tables used by the planner."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cache
from importlib.resources import files
from importlib.util import find_spec
from math import isfinite, pi
from pathlib import Path
from typing import Literal

import numpy as np
from astropy.constants import c
from numpy.typing import NDArray
from pydantic import field_serializer

from .oskar_layout import parse_karabo_telescopes, read_oskar_tm
from .provenance import MeasuredValue, Provenance

Instrument = Literal["MID", "LOW"]
LowModel = Literal["braun2019_anchored", "skasim_flat", "poc_v21"]
C_M_S = float(c.value)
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


BANDS: dict[str, tuple[ReceiverBand, ...]] = {
    "MID": (
        ReceiverBand("1", 350, 1050),
        ReceiverBand("2", 950, 1760),
        ReceiverBand("3", 1650, 3050),
        ReceiverBand("4", 2800, 5180),
        ReceiverBand("5a", 4600, 8500),
        ReceiverBand("5b", 8300, 15400),
    ),
    "LOW": (ReceiverBand("LOW", 50, 350),),
    "VLA": (
        ReceiverBand("4", 54, 86),
        ReceiverBand("P", 224, 480),
        ReceiverBand("L", 1000, 2000),
        ReceiverBand("S", 2000, 4000),
        ReceiverBand("C", 4000, 8000),
        ReceiverBand("X", 8000, 12000),
        ReceiverBand("Ku", 12000, 18000),
        ReceiverBand("K", 18000, 26500),
        ReceiverBand("Ka", 26500, 40000),
        ReceiverBand("Q", 40000, 50000),
    ),
    "e-MERLIN": (
        ReceiverBand("L", 1250, 1770),
        ReceiverBand("C", 4300, 7500),
        ReceiverBand("K", 19000, 25000),
    ),
    "MeerKAT": (
        ReceiverBand("UHF", 544, 1088),
        ReceiverBand("L", 856, 1712),
        ReceiverBand("S", 1750, 3500),
    ),
    # ATCA CABB receivers (two 2048 MHz IFs per band).
    "ATCA": (
        ReceiverBand("16cm", 1076, 3124),
        ReceiverBand("4cm", 3900, 11000),
        ReceiverBand("15mm", 16000, 25000),
        ReceiverBand("7mm", 30000, 50000),
        ReceiverBand("3mm", 83000, 105000),
    ),
    # ALMA front-end bands 1 and 3-10 (band 2 omitted).
    "ALMA": (
        ReceiverBand("1", 35000, 50000),
        ReceiverBand("3", 84000, 116000),
        ReceiverBand("4", 125000, 163000),
        ReceiverBand("5", 163000, 211000),
        ReceiverBand("6", 211000, 275000),
        ReceiverBand("7", 275000, 373000),
        ReceiverBand("8", 385000, 500000),
        ReceiverBand("9", 602000, 720000),
        ReceiverBand("10", 787000, 950000),
    ),
    "SMA": (
        ReceiverBand("230", 180000, 280000),
        ReceiverBand("345", 280000, 420000),
    ),
    # CARMA (decommissioned 2015) receivers.
    "CARMA": (
        ReceiverBand("1cm", 27000, 35000),
        ReceiverBand("3mm", 85000, 116000),
        ReceiverBand("1mm", 215000, 270000),
    ),
    "LOFAR": (
        ReceiverBand("LBA", 10, 90),
        ReceiverBand("HBA Low", 110, 190),
        ReceiverBand("HBA Mid", 170, 230),
        ReceiverBand("HBA High", 210, 250),
    ),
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
    key: str
    name: str
    label: str
    observatory: str
    instrument: str
    telescope_version: str | None
    lon_deg: float
    lat_deg: float
    #: Diameter in SKASim's DIAMETERS, wrong for some arrays. Only for what SKASim computes with
    #: it; `primary_beam.station_beams_for_array` has the real station sizes.
    skasim_diameter_m: float
    freq_range_mhz: tuple[float, float] | None
    n_stations: int
    e: NDArray[np.float64]
    n: NDArray[np.float64]
    u: NDArray[np.float64]
    station_types: str | None
    bmin_m: float
    bmax_m: float
    has_layout: bool = True
    missing_layout_reason: str | None = None
    default_sefd_file: str | None = None


class StationSEFDs(MeasuredValue):
    model_config = {"arbitrary_types_allowed": True}

    value: NDArray[np.float64]
    band: ReceiverBand
    note: str
    antenna_names: tuple[str, ...] | None = None
    skasim_file: str | None = None
    assumptions: str | None = None
    citations: tuple[dict[str, str], ...] = ()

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


DEFAULT_SEFD_FILES = {
    "SKA-MID-AAstar": MID_SEFD["2"].file,
    "SKA-LOW-AAstar": LOW_SEFD_FILE,
    "MeerKAT": "data/sefd/meerkat-sefd-Lband.json",
    "VLA": "data/sefd/vla-sefd-Lband.json",
    "e-MERLIN": "data/sefd/emerlin-sefd.json",
}
PRIMARY_VERSIONS = {
    "LOFAR": "dutch",
    "VLA": "a",
    "ATCA": "6a",
    "ALMA": "cycle11.1",
    "CARMA": "a",
    "SMA": "compact",
}


@dataclass(frozen=True)
class StationSubset:
    id: str
    label: str
    exclude: tuple[str, ...]


@dataclass(frozen=True)
class ArrayConfiguration:
    id: str
    label: str
    flagged_stations: tuple[int, ...]


FULL_CONFIGURATION_LABELS: dict[str, str] = {
    "e-MERLIN": "with Lovell",
}

STATION_SUBSETS: dict[str, tuple[StationSubset, ...]] = {
    "e-MERLIN": (StationSubset(id="no-lovell", label="without Lovell", exclude=("Lovell",)),),
}


def _antenna_indices(array: TelescopeArray, context: str) -> dict[str, int]:
    """Map SKASim antenna names (from the array's bundled SEFD table) to 0-based station indices."""
    file = array.default_sefd_file
    if file is None:
        raise ValueError(f"{context}: no bundled SEFD table with antenna names for {array.name}.")
    table = skasim_metadata()["sefd_tables"].get(file)
    if table is None:
        raise ValueError(f"{context}: SEFD table {file!r} is missing from SKASim metadata.")
    names = table.get("antenna_names")
    if not names:
        raise ValueError(f"{context}: SEFD table {file!r} for {array.name} has no antenna_names.")
    if table["n_stations"] != array.n_stations or len(names) != array.n_stations:
        raise ValueError(
            f"{context}: SEFD table {file!r} lists "
            f"{len(names)} antennas (n_stations={table['n_stations']}), "
            f"but layout {array.key} has {array.n_stations} stations."
        )
    name_to_index: dict[str, int] = {}
    for idx, name in enumerate(names):
        if name in name_to_index:
            raise ValueError(f"{context}: duplicate antenna name {name!r} in {file!r}.")
        name_to_index[name] = idx
    return name_to_index


def station_index(array: TelescopeArray, name: str) -> int:
    """0-based station index of a named antenna (SKASim antenna names), or ValueError."""
    indices = _antenna_indices(array, f"Cannot find antenna {name!r}")
    if name not in indices:
        raise ValueError(
            f"Antenna {name!r} not found in {array.name} antenna_names ({', '.join(indices)})."
        )
    return indices[name]


def resolve_station_subset(array: TelescopeArray, subset: StationSubset) -> tuple[int, ...]:
    """Resolve a named station subset to sorted 0-based station indices by antenna name."""
    name_to_index = _antenna_indices(array, f"Cannot resolve station subset {subset.id!r}")
    indices: list[int] = []
    for name in subset.exclude:
        if name not in name_to_index:
            raise ValueError(
                f"Antenna {name!r} in subset {subset.id!r} not found in "
                f"{array.default_sefd_file!r} antenna_names ({', '.join(name_to_index)})."
            )
        indices.append(name_to_index[name])
    return tuple(sorted(set(indices)))


def emerlin_out_of_band_sefd_note(lovell_included: bool = True) -> str:
    """Placeholder note for e-MERLIN outside L-band (SKASim bundles only the L-band table)."""
    lovell = "including Lovell 40 Jy" if lovell_included else "Lovell 40 Jy excluded here"
    return (
        f"SKASim bundles an L-band 7-station e-MERLIN SEFD table ({lovell}); treat C/K-band "
        "sensitivity as approximate unless a band-specific SEFD file is supplied."
    )


def array_configurations(array: TelescopeArray) -> tuple[ArrayConfiguration, ...]:
    """Return selectable station-subset configurations for an array (empty if none)."""
    subsets = STATION_SUBSETS.get(array.name)
    if not subsets:
        return ()
    full_label = FULL_CONFIGURATION_LABELS.get(array.name, "full array")
    configs = [ArrayConfiguration(id="all", label=full_label, flagged_stations=())]
    for subset in subsets:
        configs.append(
            ArrayConfiguration(
                id=subset.id,
                label=subset.label,
                flagged_stations=resolve_station_subset(array, subset),
            )
        )
    return tuple(configs)


@cache
def skasim_metadata():
    return json.loads(_data_file("skasim_sefd.json"))


@cache
def literature_sefd_metadata() -> dict:
    return json.loads(_data_file("literature_sefds.json"))


def has_literature_sefd(name: str) -> bool:
    """Return True if the planner bundles published literature-cited SEFDs for ``name``."""
    return name in literature_sefd_metadata()["telescopes"]


def _discover_layouts(snapshot):
    diameters = skasim_metadata()["diameters_m"]
    canonical = {name.casefold(): name for name in diameters}
    canonical.update({row["telescope"].casefold(): row["telescope"] for row in snapshot.values()})
    canonical["emerlin"] = "e-MERLIN"
    roots = []
    mapped = {}
    for row in snapshot.values():
        name, version = row["telescope"], row["version"]
        stem = f"{name}.{version}" if version else name
        mapped[f"{stem}.tm".casefold()] = (name, version)
        if name in snapshot:
            mapped[f"{name}.tm".casefold()] = (name, version)
    package = None
    if root := os.getenv("SKASIM_KARABO_ROOT"):
        package = Path(root)
    elif (spec := find_spec("karabo")) and spec.submodule_search_locations:
        package = Path(next(iter(spec.submodule_search_locations)))
    if package is not None:
        if (package / "karabo").is_dir():
            package /= "karabo"
        roots.append(package / "data")
        if (package / "simulation/telescope.py").is_file():
            patterns, versions = parse_karabo_telescopes(package / "simulation")
            for name, pattern in patterns.items():
                for version in versions.get(name, [None]):
                    mapped[pattern.format(version).casefold()] = (name, version)
    # Explicit search paths take precedence over Karabo and the packaged snapshot.
    roots.extend(Path(p) for p in reversed(os.getenv("SKASIM_TM_DIR", "").split(os.pathsep)) if p)
    for root in roots:
        for tm in sorted(root.glob("*.tm")):
            if not (tm / "layout.txt").is_file() or not (tm / "position.txt").is_file():
                continue
            stem, _, suffix = tm.stem.partition(".")
            candidate, version = mapped.get(tm.name.casefold(), (stem, suffix or None))
            name = canonical.get(candidate.casefold())
            if name is None or (name in PRIMARY_VERSIONS and version is None):
                continue
            key = f"{name}:{version}" if version else name
            if name in snapshot and snapshot[name]["version"] == version:
                key = name
            previous = snapshot.get(key, {})
            diameter = (
                previous.get("diameter_m") or diameters.get(name.upper()) or diameters.get(name)
            )
            if diameter is None:
                continue
            layout = read_oskar_tm(tm)
            types = previous.get("types")
            if types and (
                previous["n"] != layout["n"]
                or not all(
                    # Packaged SKA coordinates are rounded to the nearest decimetre.
                    np.allclose(previous[k], layout[k], atol=0.050001, rtol=0)
                    for k in ("e", "nn", "u")
                )
            ):
                raise ValueError(f"{tm} differs from the SKA layout with known station types.")
            snapshot[key] = dict(
                layout,
                telescope=name,
                version=version,
                diameter_m=diameter,
                has_layout=True,
                types=types,
            )


@cache
def _arrays() -> dict[str, TelescopeArray]:
    snapshot = json.loads(_data_file("arrays.json"))
    _discover_layouts(snapshot)
    arrays = {}
    for key, data in snapshot.items():
        name, version = data["telescope"], data["version"]
        instrument = name
        observatory = name
        label = name
        if name.startswith(("SKA1", "SKA-MID-", "SKA-LOW-")):
            instrument = "LOW" if "LOW" in name else "MID"
            observatory = f"SKA-{instrument}"
            suffix = name.partition("-AA")[2]
            label = (
                ("AA*" if suffix == "star" else f"AA{suffix}")
                if suffix
                else f"{name} (legacy model)"
            )
        elif name == "LOFAR" and version in ("dutch", "ilt"):
            label = "LOFAR Dutch" if version == "dutch" else "LOFAR ILT"
        elif version:
            label = (
                f"VLA-{version.upper().replace('N', 'n')}" if name == "VLA" else f"{name} {version}"
            )
        e, n, u = (np.array(data[k], dtype=np.float64) for k in ("e", "nn", "u"))
        for axis in (e, n, u):
            axis.setflags(write=False)
        has_layout = data["has_layout"]
        arrays[key] = TelescopeArray(
            key,
            name,
            label,
            observatory,
            instrument,
            version,
            data["lon"] if has_layout else 0.0,
            data["lat"] if has_layout else 0.0,
            data["diameter_m"],
            FREQ_RANGES_MHZ.get(instrument),
            data["n"],
            e,
            n,
            u,
            data["types"],
            *(_baseline_limits(e, n, u) if has_layout else (0.0, 0.0)),
            has_layout,
            data.get("missing_layout_reason"),
            DEFAULT_SEFD_FILES.get(name),
        )
    return arrays


def list_telescopes() -> tuple[TelescopeArray, ...]:
    return tuple(_arrays().values())


def get_array(name: str, version: str | None = None) -> TelescopeArray:
    telescope, _, key_version = name.partition(":")
    candidates = [a for a in list_telescopes() if a.name.casefold() == telescope.casefold()]
    if not candidates:
        raise KeyError(name)
    first = candidates[0]
    if first.instrument in ("MID", "LOW") and first.telescope_version and not key_version:
        return first  # The adapter reports SKA-OST version differences as diagnostics.
    requested = version if version is not None else key_version or PRIMARY_VERSIONS.get(first.name)
    if requested is None:
        return first
    if all(a.telescope_version is None for a in candidates):
        raise ValueError(f"telescope_version is not supported for {first.name!r} (leave unset).")
    for arr in candidates:
        if arr.telescope_version and arr.telescope_version.casefold() == requested.casefold():
            if not key_version or key_version.casefold() == requested.casefold():
                return arr
    accepted = ", ".join(a.telescope_version for a in candidates if a.telescope_version)
    raise ValueError(
        f"Unsupported telescope_version {requested!r} for {first.name!r}. "
        f"Accepted versions: {accepted}"
    )


def pick_band(instrument: str, freq_mhz: float) -> ReceiverBand | None:
    candidates = [b for b in BANDS.get(instrument, ()) if b.lo_mhz <= freq_mhz <= b.hi_mhz]
    if instrument == "MID":
        return min(
            candidates,
            key=lambda band: (MID_SEFD[band.id].file is None, abs(freq_mhz - band.center_mhz)),
            default=None,
        )
    return min(candidates, key=lambda band: abs(freq_mhz - band.center_mhz), default=None)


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


def _nearest_band(instrument: str, freq_mhz: float) -> ReceiverBand | None:
    bands = BANDS.get(instrument, ())
    if not bands:
        return None
    return min(
        bands,
        key=lambda b: (
            0.0
            if b.lo_mhz <= freq_mhz <= b.hi_mhz
            else min(abs(freq_mhz - b.lo_mhz), abs(freq_mhz - b.hi_mhz)),
            abs(freq_mhz - b.center_mhz),
        ),
    )


def _literature_station_sefds(
    array: TelescopeArray,
    freq_mhz: float,
    bw_mhz: float = 0.0,
) -> StationSEFDs:
    """Return literature-cited nominal station SEFDs for LOFAR, ATCA, ALMA, CARMA or SMA."""
    meta = literature_sefd_metadata()
    spec = meta["telescopes"][array.name]
    all_citations = meta["citations"]
    citations = tuple(
        {"key": k, **{ck: str(cv) for ck, cv in all_citations[k].items()}}
        for k in spec["citation_keys"]
        if k in all_citations
    )
    band = pick_band(array.instrument, freq_mhz)
    out_of_band = band is None
    if band is None:
        band = _nearest_band(array.instrument, freq_mhz)
        if band is None:
            raise ValueError(f"No receiver bands defined for {array.name}.")
    bspec = spec["bands"][band.id]
    provenance = Provenance.PLACEHOLDER if out_of_band else Provenance.ESTIMATE
    formula: str | None = None
    assumptions = bspec["assumptions"]
    if out_of_band:
        assumptions = (
            f"Frequency {freq_mhz:g} MHz lies outside nominal {array.name} receiver bands; "
            f"clamped to nearest band ({band.id}: {band.lo_mhz:g}-{band.hi_mhz:g} MHz). "
            + assumptions
        )

    n = array.n_stations
    if array.name == "LOFAR":
        curve_f = np.asarray(bspec["freq_mhz"], dtype=float)
        curve_s = np.asarray(bspec["dutch_sefd_jy"], dtype=float)
        lo = max(1e-3, freq_mhz - bw_mhz / 2)
        hi = max(lo, freq_mhz + bw_mhz / 2)
        dutch_val = _braun_effective_sefd(lo, hi, curve_f, curve_s)
        intl_scale = float(bspec["intl_scale"])
        dutch_end = min(n, int(spec["station_layout"]["dutch_end_index"]))
        values = np.full(n, dutch_val, dtype=float)
        if n > dutch_end:
            values[dutch_end:] = dutch_val * intl_scale
        names = tuple(
            f"CS{i + 1:03d}" if i < 48 else f"RS{i - 47:03d}" if i < 62 else f"IS{i - 61:03d}"
            for i in range(n)
        )
        formula = "SEFD_eff = mean(SEFD(f)^-2)^-0.5 (van Haarlem et al. 2013, Fig. 3)"
        if n > dutch_end:
            note = (
                f"LOFAR {band.id} zenith SEFD: {dutch_val:.0f} Jy (Dutch), "
                f"{dutch_val * intl_scale:.0f} Jy (International). "
                "Literature model (van Haarlem et al. 2013, Fig. 3 & Tables 1, 4)."
            )
        else:
            note = (
                f"LOFAR {band.id} zenith SEFD: {dutch_val:.0f} Jy per Dutch station. "
                "Literature model (van Haarlem et al. 2013, Fig. 3)."
            )
    elif array.name == "ATCA":
        curve_f = np.asarray(bspec["freq_mhz"], dtype=float)
        curve_s = np.asarray(bspec["sefd_jy"], dtype=float)
        lo = max(1e-3, freq_mhz - bw_mhz / 2)
        hi = max(lo, freq_mhz + bw_mhz / 2)
        ant_val = _braun_effective_sefd(lo, hi, curve_f, curve_s)
        values = np.full(n, ant_val, dtype=float)
        names = tuple(f"CA{i + 1:02d}" for i in range(n))
        ca06_inactive = not bspec.get("ca06_active", True) and n >= 6
        if ca06_inactive:
            values[5] = 1e12
        formula = "SEFD_eff = mean(SEFD(f)^-2)^-0.5 (ATNF ATCA Sensitivity Calculator)"
        if ca06_inactive:
            note = (
                f"ATCA {band.id} nominal SEFD: {ant_val:.0f} Jy per 22 m dish (CA01-CA05; "
                "CA06 has no 3mm receiver and is set to 1e12 Jy). "
                "ATCA Users Guide Table 1.1 & ATNF Sensitivity Calculator."
            )
        else:
            note = (
                f"ATCA {band.id} nominal SEFD: {ant_val:.0f} Jy per 22 m dish "
                "(typical Narrabri weather). ATCA Users Guide Table 1.1 & "
                "ATNF Sensitivity Calculator."
            )
    elif array.name == "ALMA":
        ant_val = float(bspec["sefd_jy"])
        values = np.full(n, ant_val, dtype=float)
        names = tuple(f"DA{i + 1:02d}" for i in range(n))
        note = (
            f"ALMA Band {band.id} nominal 12 m SEFD: {ant_val:.0f} Jy "
            f"(Tsys = {bspec['tsys_k']:g} K, eta_ap = {bspec['eta_ap']:.2f}, "
            f"PWV Octile {bspec['pwv_octile']} = {bspec['pwv_mm']} mm, 60 deg el). "
            "ALMA Cycle 13 Technical Handbook."
        )
    elif array.name == "CARMA":
        ovro_val = float(bspec["ovro_sefd_jy"])
        bima_val = float(bspec["bima_sefd_jy"])
        n_ovro = min(n, int(spec["station_layout"]["ovro_10m_count"]))
        values = np.full(n, bima_val, dtype=float)
        values[:n_ovro] = ovro_val
        names = tuple(f"C{i + 1:02d}" for i in range(n))
        note = (
            f"CARMA {band.id} nominal SSB-equivalent SEFD: {ovro_val:.0f} Jy "
            f"(6x 10.4 m OVRO) / {bima_val:.0f} Jy (9x 6.1 m BIMA) at "
            f"Tsys,SSB = {bspec['tsys_ssb_k']:g} K, 60 deg el. "
            "CARMA Memos #33, #49, #52 & #61."
        )
    elif array.name == "SMA":
        ant_val = float(bspec["sefd_jy"])
        values = np.full(n, ant_val, dtype=float)
        names = tuple(f"SMA{i + 1}" for i in range(n))
        note = (
            f"SMA {band.id} GHz nominal SSB-equivalent SEFD: {ant_val:.0f} Jy per 6 m dish "
            f"(Tsys,DSB = {bspec['tsys_dsb_k']:g} K, PWV = {bspec['pwv_mm']} mm, 60 deg el). "
            "Ho et al. (2004), SMA Specs & Gurwell (2020)."
        )
    else:  # pragma: no cover - defensive guard
        raise ValueError(f"Unsupported literature SEFD telescope {array.name!r}.")

    if out_of_band:
        note = f"Out of nominal {array.name} receiver bands (clamped to {band.id}). " + note

    return StationSEFDs(
        value=values,
        antenna_names=names,
        band=band,
        unit="Jy",
        source=spec["source_label"],
        formula=formula,
        skasim_file=None,
        provenance=provenance,
        note=note,
        assumptions=assumptions,
        citations=citations,
    )


def station_sefds(
    array: TelescopeArray,
    freq_mhz: float,
    bw_mhz: float = 0.0,
    low_model: LowModel = "braun2019_anchored",
) -> StationSEFDs:
    """Return one SEFD per station, in the order of the array layout."""
    if not isfinite(bw_mhz) or bw_mhz < 0:
        raise ValueError("bw_mhz must be finite and nonnegative")
    if array.freq_range_mhz is None:
        file = array.default_sefd_file
        if file is None:
            if has_literature_sefd(array.name):
                return _literature_station_sefds(array, freq_mhz, bw_mhz)
            raise ValueError(f"SKASim does not bundle an SEFD table for {array.name}.")
        table = skasim_metadata()["sefd_tables"][file]
        count = table["n_stations"]
        values = (
            np.asarray(table["sefd_jy"], dtype=float)
            if table["sefd_jy"]
            else np.full(count, table["uniform_sefd_jy"])
        )
        names = table["antenna_names"] or [f"station{i:03d}" for i in range(1, count + 1)]
        provenance = Provenance.SKASIM_RULE
        note = f"Station SEFDs from {file}."
        band = pick_band(array.instrument, freq_mhz) or ReceiverBand("table", freq_mhz, freq_mhz)
        if array.name in ("MeerKAT", "VLA"):
            lband = ReceiverBand("L", 900 if array.name == "MeerKAT" else 1000, 2000)
            if lband.lo_mhz <= freq_mhz <= lband.hi_mhz:
                band = lband
            else:
                provenance = Provenance.PLACEHOLDER
                note = (
                    f"SKASim bundles an L-band {array.name} SEFD table ({values[0]:g} Jy); "
                    "treat sensitivity outside L-band as approximate unless a "
                    "band-specific SEFD file is supplied."
                )
        elif array.name == "e-MERLIN" and not 1200 <= freq_mhz <= 1800:
            provenance = Provenance.PLACEHOLDER
            note = emerlin_out_of_band_sefd_note()
        return StationSEFDs(
            value=values,
            antenna_names=tuple(names),
            band=band,
            unit="Jy",
            source=file,
            skasim_file=file,
            provenance=provenance,
            note=note,
        )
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


def serialize_sefd_summary(sefd: StationSEFDs | None) -> dict[str, object] | None:
    """Return a consistent JSON-serialisable SEFD summary masking inactive (>= 1e11 Jy) antennas."""
    if sefd is None:
        return None
    active = sefd.value[sefd.value < 1e11]
    vals = active if active.size else sefd.value
    return {
        "band": sefd.band.id,
        "median_jy": float(np.median(vals)),
        "min_jy": float(np.min(vals)),
        "max_jy": float(np.max(vals)),
        "source": sefd.source,
        "note": sefd.note,
        "assumptions": sefd.assumptions,
        "citations": list(sefd.citations),
        "skasim_file": sefd.skasim_file,
        "provenance": sefd.provenance.value,
    }
