"""Cited parametric physical primary beams and SKASim 0.5 parity mode.

This module implements per-station-type Stokes-I primary-beam models backed by the
packaged ``data/primary_beams.json`` dataset, heterogeneous baseline beams
``P_ij = V_i V_j``, effective imaging-pass beams ``P_eff = sum_c W_c P_c / sum_c W_c``,
and an exact ``"skasim"`` parity mode that reproduces SKASim 0.5's Gaussian beam
bit for bit.

Effective-beam approximation for heterogeneous arrays
-----------------------------------------------------
For a heterogeneous array with baseline classes ``c = (type_i, type_j)``, the exact
dirty image is ``I_D = sum_c PSF_c * (P_c * I_sky)``, where each class has its own
synthesised beam ``PSF_c`` (normalised to unit peak at the origin). Approximating
this with a single effective image beam ``P_eff = sum_c W_c P_c / sum_c W_c`` applied
before convolution by the combined PSF ``PSF_tot = sum_c W_c PSF_c / sum_c W_c`` is:

* **Exact at the peak of any isolated point source** anywhere in the field, because
  ``PSF_c(0) = 1`` for every class ``c``;
* **Exact for PB correction** (``I_pbcor = I / P_eff``) of point-source flux densities,
  matching WSClean's "beam weighted identically to the imager";
* **Approximate for extended emission** on angular scales where the class PSFs differ
  (for example, MeerKAT dishes in SKA-MID AA* sit in the core while SKA 15 m dishes
  span up to 150 km; in e-MERLIN the 76.2 m Lovell Telescope is on a single Jodrell
  Bank station with lower SEFD and narrower beam than the 25–32 m dishes), and for
  off-axis sidelobe structure. Measured relative peak error for an off-axis circular
  Gaussian source under Briggs ``robust=0``:

  - **SKA-MID AA* (Band 2, 1360 MHz):** ``0.00%`` for a point source; ``-1.05%`` at
    ``1x PSF`` (``-1.98%`` at ``2x PSF``, ``-2.99%`` at ``10x PSF``) at HWHM, and
    ``-2.69%`` to ``-7.47%`` at ``P = 0.2``. Using natural SEFD weights instead of
    imaging-pass weights shifts ``P_eff`` by at most ``0.009`` (``0.014`` at
    ``robust=-1``).
  - **e-MERLIN with Lovell (L-band, 1420 MHz, Lovell–Mk2 flagged):** ``0.00%`` for a
    point source; ``+3.22%`` at ``1x PSF`` (``+8.07%`` at ``2x PSF``, ``+17.5%`` at
    ``10x PSF``) at HWHM, and ``+4.64%`` to ``+53.6%`` at ``P = 0.2``. Weighting choice
    matters strongly: FWHM moves from ``16.1'`` (natural) to ``19.6'`` (``robust=0``,
    ``max|dP| = 0.160``) and ``24.1'`` (``robust=-1``, ``max|dP| = 0.293``).

Aperture-array elevation handling
---------------------------------
Planar aperture arrays (SKA-LOW, LOFAR) are modelled as zenith Airy patterns
foreshortened along the elevation axis by ``1 / sin(elevation)`` (so
``FWHM_el = FWHM_zenith / sin(el)`` and ``FWHM_az = FWHM_zenith``). When resolving a
run with imaging weights, a single projected beam uses the imaging-weighted mean
elevation and representative parallactic angle. Evaluating a separate beam per
timestep on every sky grid would multiply the cost of the preview and spectra.
"""

from __future__ import annotations

import copy
import json
import math
import threading
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from importlib.resources import files
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..provenance import Provenance
from ..registry import C_M_S, StationSEFDs, TelescopeArray, filter_array

BeamModel = Literal["physical", "skasim"]
ElevationAxis = Literal["mean", "az", "el"]

COSINE_TAPER_A = 1.1889647809329453
# Exact first positive root of 2 J_1(x) / x = 1 / sqrt(2) (Airy half-power point).
AIRY_HALF_POWER_X = 1.6163399483107032
# Exact uniform-disc power FWHM in units of lambda / D: 2 * x_{1/2} / pi.
AIRY_FWHM_COEFF = 2.0 * AIRY_HALF_POWER_X / math.pi
# First positive zero of J_1(x) (Airy first null).
AIRY_FIRST_NULL_X = 3.8317059702075125
DEFAULT_PB_CUTOFF = 0.2
# Minimum primary-beam power ever divided by in PB correction (even for cutoff=0 / "None").
MIN_PB_CORRECTION_GAIN = 1e-6
MIN_ELEVATION_DEG = 5.0
_LN2 = math.log(2.0)
_TWO_LN2 = 2.0 * _LN2
_FOUR_LN2 = 4.0 * _LN2

_RUN_BEAM_CACHE_LOCK = threading.Lock()
_RUN_BEAM_CACHE: weakref.WeakKeyDictionary[Any, dict[str, EffectivePrimaryBeam]] = (
    weakref.WeakKeyDictionary()
)
_PASS_BEAM_CACHE: weakref.WeakKeyDictionary[Any, dict[tuple, EffectivePrimaryBeam]] = (
    weakref.WeakKeyDictionary()
)


@cache
def _load_primary_beam_data_cached() -> dict[str, Any]:
    raw = files("skasim_planner").joinpath("data", "primary_beams.json").read_text(encoding="utf-8")
    return json.loads(raw)


def load_primary_beam_data() -> dict[str, Any]:
    """Load a mutable copy of the packaged ``data/primary_beams.json`` model catalogue."""
    return copy.deepcopy(_load_primary_beam_data_cached())


@cache
def _registry_key_to_telescope_cached() -> dict[str, str]:
    data = _load_primary_beam_data_cached()
    mapping: dict[str, str] = {}
    for telescope, entry in data["telescopes"].items():
        for key in entry["registry_keys"]:
            mapping[key] = telescope
    return mapping


def _registry_key_to_telescope() -> dict[str, str]:
    return dict(_registry_key_to_telescope_cached())


def pb_cutoff_presets() -> dict[str, float]:
    """Return the named PB-correction cutoff presets from ``primary_beams.json``."""
    return {
        k: float(v) for k, v in _load_primary_beam_data_cached()["pb_correction"]["presets"].items()
    }


def beam_provenance(beam_model: BeamModel) -> Provenance:
    """Return planner provenance for the selected beam model."""
    if beam_model == "physical":
        return Provenance.ESTIMATE
    if beam_model == "skasim":
        return Provenance.SKASIM_RULE
    raise ValueError(f"Unknown beam_model {beam_model!r}; expected 'physical' or 'skasim'.")


def _as_float_array(value: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(value, dtype=np.float64)


def _maybe_scalar(value: NDArray[np.float64] | np.float64) -> NDArray[np.float64] | np.float64:
    """Return ``np.float64`` for 0-d outputs so scalar calls match SKASim parity mode."""
    return np.float64(value) if np.ndim(value) == 0 else value


def _validate_freq_hz_array(freq_hz: ArrayLike) -> NDArray[np.float64]:
    f_hz = _as_float_array(freq_hz)
    if not np.all(np.isfinite(f_hz) & (f_hz > 0.0)):
        raise ValueError("freq_hz must be finite and positive.")
    return f_hz


def _validate_freq_hz_scalar(freq_hz: float) -> float:
    val = float(freq_hz)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError("freq_hz must be finite and positive.")
    return val


def _validate_optional_freq_mhz(freq_mhz: float | None) -> float | None:
    if freq_mhz is None:
        return None
    val = float(freq_mhz)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError("freq_mhz must be finite and positive.")
    return val


def _validate_flagged_indices(flagged_stations: Sequence[int], n_total: int) -> set[int]:
    """Validate 0-based station indices against ``[0, n_total)`` and return a set."""
    excluded: set[int] = set()
    for idx in flagged_stations:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise ValueError(f"Station indices must be integers in [0, {n_total}), got {idx!r}")
        val = int(idx)
        if not 0 <= val < n_total:
            raise ValueError(f"Station indices must be integers in [0, {n_total}), got {val}")
        excluded.add(val)
    return excluded


def _remap_flagged_baselines(
    flagged_baselines: Sequence[tuple[int, int]],
    n_raw: int,
    raw_to_active: Mapping[int, int],
) -> tuple[tuple[int, int], ...]:
    """Validate raw baseline index pairs in ``[0, n_raw)`` and map them to active indices."""
    remapped: list[tuple[int, int]] = []
    for pair in flagged_baselines:
        a_raw, b_raw = pair
        for idx in (a_raw, b_raw):
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
                raise ValueError(
                    f"Baseline station indices must be integers in [0, {n_raw}), got {idx!r}"
                )
        a, b = int(a_raw), int(b_raw)
        if not (0 <= a < n_raw and 0 <= b < n_raw) or a == b:
            raise ValueError(
                f"Baseline indices must be distinct integers in [0, {n_raw}), got ({a}, {b})"
            )
        if a in raw_to_active and b in raw_to_active:
            remapped.append((raw_to_active[a], raw_to_active[b]))
    return tuple(remapped)


# ---------------------------------------------------------------------------
# Pure-NumPy Bessel J1 (Abramowitz & Stegun 9.4.4 & 9.4.6) and beam shapes
# ---------------------------------------------------------------------------


def bessel_j1(x: ArrayLike) -> NDArray[np.float64]:
    """Evaluate Bessel function of the first kind ``J_1(x)`` in pure NumPy.

    Uses Abramowitz & Stegun polynomial approximations 9.4.4 (``|x| <= 3``,
    ``|eps| < 1.3e-8 * |x|``) and 9.4.6 (``|x| > 3``, ``|eps| < 4e-8 / sqrt(|x|)``).
    """
    arr = _as_float_array(x)
    ax = np.abs(arr)
    out = np.empty_like(ax, dtype=np.float64)
    small = ax <= 3.0
    if np.any(small):
        xs = ax[small]
        u = (xs / 3.0) ** 2
        poly = 0.5 + u * (
            -0.56249985
            + u
            * (
                0.21093573
                + u * (-0.03954289 + u * (0.00443319 + u * (-0.00031761 + u * 0.00001109)))
            )
        )
        out[small] = xs * poly
    large = ~small
    if np.any(large):
        xl = ax[large]
        t = 3.0 / xl
        f1 = 0.79788456 + t * (
            0.00000156
            + t
            * (
                0.01659667
                + t * (0.00017105 + t * (-0.00249511 + t * (0.00113653 - t * 0.00020033)))
            )
        )
        theta1 = (
            xl
            - 2.35619449
            + t
            * (
                0.12499612
                + t
                * (
                    0.00005650
                    + t * (-0.00637879 + t * (0.00074348 + t * (0.00079824 - t * 0.00029166)))
                )
            )
        )
        out[large] = f1 * np.cos(theta1) / np.sqrt(xl)
    return np.where(arr < 0.0, -out, out)


def airy_jinc(x: ArrayLike) -> NDArray[np.float64]:
    """Evaluate ``2 * J_1(x) / x`` cleanly at ``x = 0`` (returns ``1.0``)."""
    arr = np.abs(_as_float_array(x))
    out = np.empty_like(arr, dtype=np.float64)
    small = arr <= 3.0
    if np.any(small):
        u = (arr[small] / 3.0) ** 2
        out[small] = 2.0 * (
            0.5
            + u
            * (
                -0.56249985
                + u
                * (
                    0.21093573
                    + u * (-0.03954289 + u * (0.00443319 + u * (-0.00031761 + u * 0.00001109)))
                )
            )
        )
    large = ~small
    if np.any(large):
        xl = arr[large]
        out[large] = 2.0 * bessel_j1(xl) / xl
    return out


def gaussian_voltage(t: ArrayLike) -> NDArray[np.float64]:
    """Normalised Gaussian voltage beam ``V(t) = exp(-2 ln(2) t^2)`` for ``t = theta / FWHM``."""
    ta = _as_float_array(t)
    return np.exp(-_TWO_LN2 * np.square(ta))


def gaussian_power(t: ArrayLike) -> NDArray[np.float64]:
    """Normalised Gaussian power beam ``P(t) = exp(-4 ln(2) t^2)`` for ``t = theta / FWHM``."""
    ta = _as_float_array(t)
    return np.exp(-_FOUR_LN2 * np.square(ta))


def cosine_taper_voltage(t: ArrayLike, a: float = COSINE_TAPER_A) -> NDArray[np.float64]:
    """Cosine-tapered field illumination voltage pattern (Mauch+2020 / katbeam).

    Evaluates ``V(t) = cos(pi * u) / (1 - 4 * u^2)`` (with ``u = a * |t| >= 0``)
    via the exact unbranched identity ``(pi / 4) * sinc(u - 0.5) / (u + 0.5)``,
    which removes the ``u = 1/2`` singularity across all ``u >= 0``.
    """
    u = a * np.abs(_as_float_array(t))
    return (math.pi / 4.0) * np.sinc(u - 0.5) / (u + 0.5)


def cosine_taper_power(t: ArrayLike, a: float = COSINE_TAPER_A) -> NDArray[np.float64]:
    """Cosine-tapered power pattern ``V(t)^2`` (half power at ``t = 0.5``)."""
    return np.square(cosine_taper_voltage(t, a=a))


def airy_voltage(t: ArrayLike, blockage: float = 0.0) -> NDArray[np.float64]:
    """Uniform-aperture Airy voltage pattern for ``t = theta / FWHM_unblocked``.

    When ``blockage == 0.0``, evaluates ``2 J_1(x) / x`` with half power at ``t = 0.5``.
    For nonzero linear blockage ratio ``eps = d / D`` in ``(0, 1)``, evaluates the
    annular-aperture pattern ``[A(x) - eps^2 A(eps x)] / (1 - eps^2)`` using the
    unblocked scaling ``x = 2 * AIRY_HALF_POWER_X * t`` (so central blockage narrows
    the main lobe and shifts the half-power point to ``t < 0.5``).
    """
    x = (2.0 * AIRY_HALF_POWER_X) * _as_float_array(t)
    if blockage == 0.0:
        return airy_jinc(x)
    if not 0.0 <= blockage < 1.0:
        raise ValueError(f"blockage ratio must lie in [0, 1), got {blockage!r}")
    eps2 = blockage * blockage
    return (airy_jinc(x) - eps2 * airy_jinc(blockage * x)) / (1.0 - eps2)


def airy_power(t: ArrayLike, blockage: float = 0.0) -> NDArray[np.float64]:
    """Uniform-aperture Airy power pattern ``V(t)^2`` for ``t = theta / FWHM_unblocked``.

    Half power lies at ``t = 0.5`` for ``blockage == 0.0`` and narrows to ``t < 0.5``
    when ``blockage > 0.0``.
    """
    return np.square(airy_voltage(t, blockage=blockage))


def shape_voltage(shape: str, t: ArrayLike) -> NDArray[np.float64]:
    """Evaluate a named normalised voltage pattern at ``t = theta / FWHM``."""
    if shape == "gaussian":
        return gaussian_voltage(t)
    if shape == "cosine_taper":
        return cosine_taper_voltage(t)
    if shape == "airy":
        return airy_voltage(t)
    raise ValueError(f"Unknown primary-beam shape {shape!r}")


def shape_power(shape: str, t: ArrayLike) -> NDArray[np.float64]:
    """Evaluate a named normalised power pattern at ``t = theta / FWHM``."""
    if shape == "gaussian":
        return gaussian_power(t)
    if shape == "cosine_taper":
        return cosine_taper_power(t)
    if shape == "airy":
        return airy_power(t)
    raise ValueError(f"Unknown primary-beam shape {shape!r}")


# ---------------------------------------------------------------------------
# Polynomial evaluators (VLA Memo 195 and ATCA MIRIAD/CASA inverse poly)
# ---------------------------------------------------------------------------


def _eval_even_poly(x: NDArray[np.float64], coeffs: Sequence[float]) -> NDArray[np.float64]:
    """Evaluate ``sum_k coeffs[k] * x^(2k)`` using Horner's rule in ``x^2``."""
    x2 = np.square(x)
    acc = np.full_like(x2, float(coeffs[-1]), dtype=np.float64)
    for c in reversed(coeffs[:-1]):
        acc = acc * x2 + float(c)
    return acc


def _bisect_monotone_decreasing(
    fn,
    target: float,
    lo: float,
    hi: float,
    *,
    tol: float = 1e-13,
    max_iter: int = 80,
) -> float:
    """Find ``x`` in ``[lo, hi]`` with ``fn(x) = target`` for decreasing ``fn``."""
    f_lo = float(fn(lo))
    if f_lo <= target:
        return lo
    f_hi = float(fn(hi))
    if f_hi >= target:
        return hi
    a, b = lo, hi
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        if b - a <= tol * max(1.0, mid):
            return mid
        if float(fn(mid)) > target:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def _first_crossing_radius(
    fn,
    level: float,
    r_max: float,
    *,
    n_grid: int = 2048,
    tol: float = 1e-12,
) -> float:
    """Find the smallest positive radius where ``fn(r) <= level`` on ``[0, r_max]``."""
    grid = np.linspace(0.0, r_max, n_grid + 1)
    vals = np.asarray(fn(grid), dtype=np.float64)
    below = np.flatnonzero(vals <= level)
    if below.size == 0:
        return r_max
    idx = int(below[0])
    if idx == 0:
        return 0.0
    lo, hi = float(grid[idx - 1]), float(grid[idx])
    return _bisect_monotone_decreasing(fn, level, lo, hi, tol=tol)


@dataclass(frozen=True)
class _VLARow:
    band: str
    freq_mhz: float
    coeffs: tuple[float, ...]
    r_clip_arcmin_ghz: float
    p_at_clip: float
    fwhm_arcmin_ghz: float


@dataclass(frozen=True)
class _ATCARow:
    band: str
    freq_mhz: float | None
    lo_mhz: float
    hi_mhz: float
    coeffs: tuple[float, ...]
    cutoff: float


def _vla_row_fwhm_arcmin_ghz(coeffs: Sequence[float], r_clip: float) -> float:
    hwhm = _first_crossing_radius(
        lambda xs: _eval_even_poly(np.asarray(xs, dtype=np.float64), coeffs),
        0.5,
        r_clip,
        n_grid=512,
    )
    return 2.0 * hwhm


def _parse_vla_rows(
    model: Mapping[str, Any],
) -> tuple[dict[str, tuple[float, float]], tuple[_VLARow, ...]]:
    band_ranges: dict[str, tuple[float, float]] = {}
    rows: list[_VLARow] = []
    for band_name, bdata in model["bands"].items():
        lo, hi = float(bdata["freq_range_mhz"][0]), float(bdata["freq_range_mhz"][1])
        band_ranges[band_name] = (lo, hi)
        for row in bdata["rows"]:
            coeffs = tuple(float(c) for c in row["coeffs"])
            r_clip = float(row["r_clip_arcmin_ghz"])
            rows.append(
                _VLARow(
                    band=band_name,
                    freq_mhz=float(row["freq_mhz"]),
                    coeffs=coeffs,
                    r_clip_arcmin_ghz=r_clip,
                    p_at_clip=float(row.get("p_at_clip", 0.0)),
                    fwhm_arcmin_ghz=_vla_row_fwhm_arcmin_ghz(coeffs, r_clip),
                )
            )
    rows.sort(key=lambda r: r.freq_mhz)
    return band_ranges, tuple(rows)


def _select_vla_row(
    freq_mhz: float,
    band_ranges: Mapping[str, tuple[float, float]],
    rows: Sequence[_VLARow],
) -> tuple[_VLARow, bool]:
    matching_bands = [b for b, (lo, hi) in band_ranges.items() if lo <= freq_mhz <= hi]
    if matching_bands:
        candidates = [r for r in rows if r.band in matching_bands]
        return min(candidates, key=lambda r: abs(r.freq_mhz - freq_mhz)), False
    return min(rows, key=lambda r: abs(r.freq_mhz - freq_mhz)), True


def _parse_atca_rows(
    model: Mapping[str, Any],
) -> tuple[tuple[_ATCARow, ...], tuple[_ATCARow, ...], float]:
    default_cutoff = float(model.get("cutoff", 0.03))
    cabb_16cm: list[_ATCARow] = []
    other_bands: list[_ATCARow] = []
    for row in model["rows"]:
        lo, hi = float(row["freq_range_mhz"][0]), float(row["freq_range_mhz"][1])
        item = _ATCARow(
            band=str(row["band"]),
            freq_mhz=None if row.get("freq_mhz") is None else float(row["freq_mhz"]),
            lo_mhz=lo,
            hi_mhz=hi,
            coeffs=tuple(float(c) for c in row["coeffs"]),
            cutoff=float(row.get("cutoff", default_cutoff)),
        )
        if item.freq_mhz is not None:
            cabb_16cm.append(item)
        else:
            other_bands.append(item)
    cabb_16cm.sort(key=lambda r: r.freq_mhz or 0.0)
    other_bands.sort(key=lambda r: r.lo_mhz)
    return tuple(cabb_16cm), tuple(other_bands), default_cutoff


def _atca_eval_single_freq(
    x_arcmin_ghz: NDArray[np.float64],
    freq_mhz: float,
    cabb_16cm: Sequence[_ATCARow],
    other_bands: Sequence[_ATCARow],
) -> NDArray[np.float64]:
    """Evaluate ATCA inverse polynomial at one frequency, interpolating 16 cm CABB bins."""
    if cabb_16cm and cabb_16cm[0].lo_mhz <= freq_mhz <= cabb_16cm[-1].hi_mhz:
        centres = np.array([r.freq_mhz for r in cabb_16cm], dtype=np.float64)
        if freq_mhz <= centres[0]:
            row = cabb_16cm[0]
            p = 1.0 / _eval_even_poly(x_arcmin_ghz, row.coeffs)
            return np.where(p >= row.cutoff, p, 0.0)
        if freq_mhz >= centres[-1]:
            row = cabb_16cm[-1]
            p = 1.0 / _eval_even_poly(x_arcmin_ghz, row.coeffs)
            return np.where(p >= row.cutoff, p, 0.0)
        idx = int(np.searchsorted(centres, freq_mhz))
        r0, r1 = cabb_16cm[idx - 1], cabb_16cm[idx]
        w = (freq_mhz - centres[idx - 1]) / (centres[idx] - centres[idx - 1])
        p0 = 1.0 / _eval_even_poly(x_arcmin_ghz, r0.coeffs)
        p1 = 1.0 / _eval_even_poly(x_arcmin_ghz, r1.coeffs)
        p = (1.0 - w) * p0 + w * p1
        cutoff = (1.0 - w) * r0.cutoff + w * r1.cutoff
        return np.where(p >= cutoff, p, 0.0)

    for row in other_bands:
        if row.lo_mhz <= freq_mhz <= row.hi_mhz:
            p = 1.0 / _eval_even_poly(x_arcmin_ghz, row.coeffs)
            return np.where(p >= row.cutoff, p, 0.0)

    # Outside defined bands: fall back to nearest band edge.
    all_rows = [*cabb_16cm, *other_bands]

    def _dist(r: _ATCARow) -> float:
        if freq_mhz < r.lo_mhz:
            return r.lo_mhz - freq_mhz
        if freq_mhz > r.hi_mhz:
            return freq_mhz - r.hi_mhz
        return 0.0

    nearest = min(all_rows, key=_dist)
    p = 1.0 / _eval_even_poly(x_arcmin_ghz, nearest.coeffs)
    return np.where(p >= nearest.cutoff, p, 0.0)


def _elevation_scale(projection: str, elevation_deg: float | None, axis: ElevationAxis) -> float:
    """Return multiplicative FWHM factor due to planar foreshortening."""
    if projection != "planar" or elevation_deg is None:
        return 1.0
    if axis == "az":
        return 1.0
    el_clamped = max(float(elevation_deg), MIN_ELEVATION_DEG)
    sin_el = math.sin(math.radians(el_clamped))
    if axis == "el":
        return 1.0 / sin_el
    if axis == "mean":
        return 1.0 / math.sqrt(sin_el)
    raise ValueError(f"Unknown elevation axis {axis!r}; expected 'mean', 'az', or 'el'.")


# ---------------------------------------------------------------------------
# Per-station-type primary beam
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StationBeam:
    """Parametric Stokes-I primary beam for a single station or dish type."""

    telescope: str
    station_type: str
    name: str
    diameter_m: float
    kind: str
    projection: Literal["dish", "planar"]
    valid_freq_mhz: tuple[float, float] | None
    valid_down_to_power: float
    confidence: str
    sources: tuple[str, ...]
    notes: str | None
    _spec: Mapping[str, Any]
    _vla_bands: Mapping[str, tuple[float, float]] | None = None
    _vla_rows: tuple[_VLARow, ...] = ()
    _atca_cabb: tuple[_ATCARow, ...] = ()
    _atca_other: tuple[_ATCARow, ...] = ()
    _atca_cutoff: float = 0.03

    def is_extrapolated(self, freq_hz: ArrayLike) -> bool:
        """Return True if any requested frequency falls outside the model's valid range."""
        freqs_mhz = np.atleast_1d(_validate_freq_hz_array(freq_hz)) / 1e6
        if self.kind == "vla_polynomial":
            band_4 = self._spec.get("band_4")
            b4_lo, b4_hi = band_4["freq_range_mhz"] if band_4 else (54.0, 86.0)
            for f in freqs_mhz:
                if f < 150.0:
                    if not (b4_lo <= f <= b4_hi):
                        return True
                elif self._vla_bands is not None:
                    if not any(lo <= f <= hi for lo, hi in self._vla_bands.values()):
                        return True
            return False
        if self.kind == "inverse_polynomial":
            all_rows = [*self._atca_cabb, *self._atca_other]
            return any(not any(r.lo_mhz <= f <= r.hi_mhz for r in all_rows) for f in freqs_mhz)
        if self.valid_freq_mhz is None:
            return False
        lo, hi = self.valid_freq_mhz
        return bool(np.any((freqs_mhz < lo) | (freqs_mhz > hi)))

    def _meerkat_fwhm_coeff(self, freqs_mhz: NDArray[np.float64]) -> NDArray[np.float64]:
        tables = self._spec["width"]["tables"]
        uhf = tables["UHF"]
        lband = tables["L"]
        sband = tables["S"]
        uhf_f = np.array([r["freq_mhz"] for r in uhf], dtype=np.float64)
        uhf_c = np.array([r["fwhm_coeff"] for r in uhf], dtype=np.float64)
        l_f = np.array([r["freq_mhz"] for r in lband], dtype=np.float64)
        l_c = np.array([r["fwhm_coeff"] for r in lband], dtype=np.float64)
        s_f = np.array([r["freq_mhz"] for r in sband], dtype=np.float64)
        s_c = np.array([r["fwhm_coeff"] for r in sband], dtype=np.float64)
        # Midpoint between UHF centre (816 MHz) and L centre (1284 MHz) is 1050 MHz;
        # midpoint between L top (1712 MHz) and S bottom (1750 MHz) is 1731 MHz.
        out = np.full_like(freqs_mhz, np.nan, dtype=np.float64)
        m_uhf = freqs_mhz <= 1050.0
        m_l = (freqs_mhz > 1050.0) & (freqs_mhz <= 1731.0)
        m_s = freqs_mhz > 1731.0
        if np.any(m_uhf):
            out[m_uhf] = np.interp(freqs_mhz[m_uhf], uhf_f, uhf_c)
        if np.any(m_l):
            out[m_l] = np.interp(freqs_mhz[m_l], l_f, l_c)
        if np.any(m_s):
            out[m_s] = np.interp(freqs_mhz[m_s], s_f, s_c)
        return out

    def zenith_fwhm_rad(self, freq_hz: ArrayLike) -> NDArray[np.float64] | np.float64:
        """Return zenith power-pattern FWHM in radians, vectorised over ``freq_hz``."""
        f_hz = _validate_freq_hz_array(freq_hz)
        f_mhz = f_hz / 1e6
        lam = C_M_S / f_hz

        if self.kind == "aperture_array":
            if "effective_diameter_m" in self._spec:
                d_eff = float(self._spec["effective_diameter_m"])
                return _maybe_scalar(AIRY_FWHM_COEFF * lam / d_eff)
            width = self._spec["width"]
            return _maybe_scalar(float(width["fwhm_coeff"]) * lam / self.diameter_m)

        if self.kind == "shaped_fwhm":
            width = self._spec["width"]
            law = width["law"]
            if law == "fwhm_coeff":
                return _maybe_scalar(float(width["fwhm_coeff"]) * lam / self.diameter_m)
            if law == "fwhm_coeff_table":
                tbl = width["table"]
                tf = np.log(np.array([r["freq_mhz"] for r in tbl], dtype=np.float64))
                tc = np.array([r["fwhm_coeff"] for r in tbl], dtype=np.float64)
                coeff = np.interp(np.log(f_mhz), tf, tc)
                return _maybe_scalar(coeff * lam / self.diameter_m)
            if law == "fwhm_table":
                coeff = self._meerkat_fwhm_coeff(f_mhz)
                return _maybe_scalar(coeff * lam / self.diameter_m)
            if law == "fwhm_arcmin_ghz":
                return _maybe_scalar(np.deg2rad(float(width["value"]) / (f_mhz / 1e3) / 60.0))
            if law == "fwhm_arcmin_at_ref":
                return _maybe_scalar(
                    np.deg2rad(
                        (float(width["fwhm_arcmin"]) / 60.0)
                        * (float(width["ref_freq_mhz"]) / f_mhz)
                    )
                )
            if law == "fwhm_deg_at_ref":
                return _maybe_scalar(
                    np.deg2rad(float(width["fwhm_deg"]) * (float(width["ref_freq_mhz"]) / f_mhz))
                )
            raise ValueError(f"Unsupported width law {law!r}")

        if self.kind == "vla_polynomial":
            flat = np.atleast_1d(f_mhz).ravel()
            out = np.empty_like(flat, dtype=np.float64)
            band_4 = self._spec.get("band_4")
            for idx, fm in enumerate(flat):
                if fm < 150.0 and band_4 is not None:
                    w4 = band_4["width"]
                    out[idx] = math.radians(
                        float(w4["fwhm_deg"]) * (float(w4["ref_freq_mhz"]) / float(fm))
                    )
                else:
                    assert self._vla_bands is not None
                    row, _ = _select_vla_row(float(fm), self._vla_bands, self._vla_rows)
                    out[idx] = math.radians(row.fwhm_arcmin_ghz / (float(fm) / 1e3) / 60.0)
            return _maybe_scalar(out.reshape(f_hz.shape))

        if self.kind == "inverse_polynomial":
            flat = np.atleast_1d(f_mhz).ravel()
            out = np.empty_like(flat, dtype=np.float64)
            for idx, fm in enumerate(flat):
                fm_val = float(fm)

                def _p_at_x(xs, _fm=fm_val):
                    return _atca_eval_single_freq(
                        np.asarray(xs, dtype=np.float64), _fm, self._atca_cabb, self._atca_other
                    )

                hwhm_ag = _first_crossing_radius(_p_at_x, 0.5, 80.0, n_grid=512)
                out[idx] = math.radians(2.0 * hwhm_ag / (fm_val / 1e3) / 60.0)
            return _maybe_scalar(out.reshape(f_hz.shape))

        raise ValueError(f"Unsupported primary-beam model kind {self.kind!r}")

    def fwhm_rad(
        self,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> float:
        """Return power FWHM in radians at scalar ``freq_hz``."""
        f_val = _validate_freq_hz_scalar(freq_hz)
        scale = _elevation_scale(self.projection, elevation_deg, axis)
        return float(self.zenith_fwhm_rad(f_val)) * scale

    def fwhm_deg(
        self,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> float:
        """Return power FWHM in degrees at scalar ``freq_hz``."""
        return math.degrees(self.fwhm_rad(freq_hz, elevation_deg=elevation_deg, axis=axis))

    def fwhm_axes_deg(
        self,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
    ) -> tuple[float, float]:
        """Return ``(fwhm_az_deg, fwhm_el_deg)`` in degrees."""
        az = self.fwhm_deg(freq_hz, elevation_deg=elevation_deg, axis="az")
        el = self.fwhm_deg(freq_hz, elevation_deg=elevation_deg, axis="el")
        return az, el

    def power(
        self,
        theta_rad: ArrayLike,
        freq_hz: ArrayLike,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> NDArray[np.float64] | np.float64:
        """Evaluate Stokes-I power ``P(theta, freq)`` vectorised over radius and frequency."""
        f_valid = _validate_freq_hz_array(freq_hz)
        theta, freq = np.broadcast_arrays(_as_float_array(theta_rad), f_valid)
        valid = np.isfinite(theta) & (np.abs(theta) <= math.pi / 2.0)
        safe_theta = np.where(valid, np.abs(theta), 0.0)

        if self.kind in ("shaped_fwhm", "aperture_array"):
            scale = _elevation_scale(self.projection, elevation_deg, axis)
            fwhm = self.zenith_fwhm_rad(freq) * scale
            t = safe_theta / fwhm
            resp = shape_power(self._spec["shape"], t)
            return _maybe_scalar(np.where(valid, resp, 0.0))

        if self.kind == "vla_polynomial":
            return _maybe_scalar(self._vla_power(safe_theta, freq, valid))

        if self.kind == "inverse_polynomial":
            return _maybe_scalar(self._atca_power(safe_theta, freq, valid))

        raise ValueError(f"Unsupported primary-beam model kind {self.kind!r}")

    def voltage(
        self,
        theta_rad: ArrayLike,
        freq_hz: ArrayLike,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> NDArray[np.float64] | np.float64:
        """Evaluate signed voltage pattern ``V(theta, freq)`` with ``V(0) = 1``."""
        f_valid = _validate_freq_hz_array(freq_hz)
        theta, freq = np.broadcast_arrays(_as_float_array(theta_rad), f_valid)
        valid = np.isfinite(theta) & (np.abs(theta) <= math.pi / 2.0)
        safe_theta = np.where(valid, np.abs(theta), 0.0)

        if self.kind in ("shaped_fwhm", "aperture_array"):
            scale = _elevation_scale(self.projection, elevation_deg, axis)
            fwhm = self.zenith_fwhm_rad(freq) * scale
            t = safe_theta / fwhm
            resp = shape_voltage(self._spec["shape"], t)
            return _maybe_scalar(np.where(valid, resp, 0.0))

        # VLA polynomial and ATCA inverse polynomial are clipped at or before the first null,
        # so P >= 0 everywhere they are non-zero and V = +sqrt(P).
        return _maybe_scalar(
            np.sqrt(
                np.maximum(self.power(theta, freq, elevation_deg=elevation_deg, axis=axis), 0.0)
            )
        )

    def _vla_power(
        self,
        theta: NDArray[np.float64],
        freq: NDArray[np.float64],
        valid: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        out = np.zeros_like(theta, dtype=np.float64)
        f_mhz = freq / 1e6
        unique_freqs = np.unique(f_mhz)
        band_4 = self._spec.get("band_4")
        assert self._vla_bands is not None
        for fm in unique_freqs:
            mask = (f_mhz == fm) & valid
            if not np.any(mask):
                continue
            if fm < 150.0 and band_4 is not None:
                w4 = band_4["width"]
                fwhm = math.radians(float(w4["fwhm_deg"]) * (float(w4["ref_freq_mhz"]) / float(fm)))
                out[mask] = gaussian_power(theta[mask] / fwhm)
            else:
                row, _ = _select_vla_row(float(fm), self._vla_bands, self._vla_rows)
                x = np.rad2deg(theta[mask]) * 60.0 * (float(fm) / 1e3)
                inside = x < row.r_clip_arcmin_ghz
                p = np.zeros_like(x, dtype=np.float64)
                if np.any(inside):
                    p[inside] = np.maximum(0.0, _eval_even_poly(x[inside], row.coeffs))
                out[mask] = p
        return out

    def _atca_power(
        self,
        theta: NDArray[np.float64],
        freq: NDArray[np.float64],
        valid: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        out = np.zeros_like(theta, dtype=np.float64)
        f_mhz = freq / 1e6
        unique_freqs = np.unique(f_mhz)
        for fm in unique_freqs:
            mask = (f_mhz == fm) & valid
            if not np.any(mask):
                continue
            x = np.rad2deg(theta[mask]) * 60.0 * (float(fm) / 1e3)
            out[mask] = _atca_eval_single_freq(x, float(fm), self._atca_cabb, self._atca_other)
        return out

    def _sin_to_theta_rad(
        self,
        east_deg: ArrayLike,
        north_deg: ArrayLike,
        *,
        elevation_deg: float | None = None,
        parallactic_angle_deg: float = 0.0,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        l_cos = np.deg2rad(_as_float_array(east_deg))
        m_cos = np.deg2rad(_as_float_array(north_deg))
        r2 = np.square(l_cos) + np.square(m_cos)
        valid = np.isfinite(r2) & (r2 <= 1.0)
        if self.projection == "planar" and elevation_deg is not None:
            sin_el = math.sin(math.radians(max(float(elevation_deg), MIN_ELEVATION_DEG)))
            if parallactic_angle_deg != 0.0:
                q = math.radians(parallactic_angle_deg)
                cq, sq = math.cos(q), math.sin(q)
                dl_az = l_cos * cq - m_cos * sq
                dm_el = l_cos * sq + m_cos * cq
            else:
                dl_az, dm_el = l_cos, m_cos
            r2_eff = np.square(dl_az) + np.square(dm_el * sin_el)
            theta = np.arcsin(np.sqrt(np.minimum(1.0, np.where(valid, r2_eff, 0.0))))
        else:
            theta = np.arcsin(np.sqrt(np.where(valid, r2, 0.0)))
        return theta, valid

    def voltage_2d(
        self,
        east_deg: ArrayLike,
        north_deg: ArrayLike,
        freq_hz: ArrayLike,
        *,
        elevation_deg: float | None = None,
        parallactic_angle_deg: float = 0.0,
    ) -> NDArray[np.float64] | np.float64:
        """Evaluate signed voltage pattern on SIN-projected ``(east_deg, north_deg)`` offsets."""
        theta, valid = self._sin_to_theta_rad(
            east_deg,
            north_deg,
            elevation_deg=elevation_deg,
            parallactic_angle_deg=parallactic_angle_deg,
        )
        # Foreshortening is already folded into theta; pass elevation_deg=None below.
        resp = self.voltage(theta, freq_hz, elevation_deg=None)
        return _maybe_scalar(np.where(valid, resp, 0.0))

    def power_2d(
        self,
        east_deg: ArrayLike,
        north_deg: ArrayLike,
        freq_hz: ArrayLike,
        *,
        elevation_deg: float | None = None,
        parallactic_angle_deg: float = 0.0,
    ) -> NDArray[np.float64] | np.float64:
        """Evaluate Stokes-I power pattern on SIN-projected ``(east_deg, north_deg)`` offsets."""
        theta, valid = self._sin_to_theta_rad(
            east_deg,
            north_deg,
            elevation_deg=elevation_deg,
            parallactic_angle_deg=parallactic_angle_deg,
        )
        resp = self.power(theta, freq_hz, elevation_deg=None)
        return _maybe_scalar(np.where(valid, resp, 0.0))

    def radius_at_power_rad(
        self,
        level: float,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> float:
        """Return main-lobe angular radius in radians where ``P(r, freq_hz) = level``.

        Clamped to ``pi / 2`` (the visible hemisphere, consistent with :meth:`power`).
        """
        if not 0.0 < level < 1.0:
            raise ValueError(f"Power level must lie strictly in (0, 1), got {level!r}")
        f_val = _validate_freq_hz_scalar(freq_hz)

        radius: float | None = None
        if self.kind in ("shaped_fwhm", "aperture_array"):
            fwhm = self.fwhm_rad(f_val, elevation_deg=elevation_deg, axis=axis)
            shape = self._spec["shape"]
            if shape == "gaussian":
                radius = fwhm * math.sqrt(-math.log(level) / _FOUR_LN2)
            elif shape == "cosine_taper":
                # First null is at u = a * t = 1.5 -> t = 1.5 / a = 1.26160.
                t_null = 1.5 / COSINE_TAPER_A
                t_val = _bisect_monotone_decreasing(
                    lambda t: float(cosine_taper_power(t)), level, 0.0, t_null
                )
                radius = fwhm * t_val
            elif shape == "airy":
                t_null = AIRY_FIRST_NULL_X / (2.0 * AIRY_HALF_POWER_X)
                t_val = _bisect_monotone_decreasing(
                    lambda t: float(airy_power(t)), level, 0.0, t_null
                )
                radius = fwhm * t_val
        elif self.kind == "vla_polynomial":
            fm = f_val / 1e6
            band_4 = self._spec.get("band_4")
            if fm < 150.0 and band_4 is not None:
                fwhm = self.fwhm_rad(f_val)
                radius = fwhm * math.sqrt(-math.log(level) / _FOUR_LN2)
            else:
                assert self._vla_bands is not None
                row, _ = _select_vla_row(fm, self._vla_bands, self._vla_rows)
                if level <= row.p_at_clip:
                    radius = math.radians(row.r_clip_arcmin_ghz / (fm / 1e3) / 60.0)
                else:
                    x_val = _first_crossing_radius(
                        lambda xs: _eval_even_poly(np.asarray(xs, dtype=np.float64), row.coeffs),
                        level,
                        row.r_clip_arcmin_ghz,
                        n_grid=512,
                    )
                    radius = math.radians(x_val / (fm / 1e3) / 60.0)
        elif self.kind == "inverse_polynomial":
            fm = f_val / 1e6
            x_val = _first_crossing_radius(
                lambda xs: _atca_eval_single_freq(
                    np.asarray(xs, dtype=np.float64), fm, self._atca_cabb, self._atca_other
                ),
                level,
                160.0,
                n_grid=1024,
            )
            radius = math.radians(x_val / (fm / 1e3) / 60.0)

        if radius is None:
            raise ValueError(f"Unsupported primary-beam model kind {self.kind!r}")
        return min(math.pi / 2.0, radius)

    def radius_at_power_deg(
        self,
        level: float,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> float:
        """Return main-lobe angular radius in degrees where ``P(r, freq_hz) = level``."""
        return math.degrees(
            self.radius_at_power_rad(level, freq_hz, elevation_deg=elevation_deg, axis=axis)
        )


@cache
def station_beam(telescope: str, station_type: str) -> StationBeam:
    """Return the :class:`StationBeam` for a telescope and station-type ID."""
    data = _load_primary_beam_data_cached()
    if telescope not in data["telescopes"]:
        raise KeyError(f"Unknown telescope {telescope!r} in primary_beams.json")
    t_entry = data["telescopes"][telescope]
    if station_type not in t_entry["station_types"]:
        raise KeyError(f"Unknown station type {station_type!r} for telescope {telescope!r}")
    st = t_entry["station_types"][station_type]
    resolved_tel = telescope
    if "ref" in st:
        ref_tel, _, ref_type = st["ref"].split(".", 2)
        st = data["telescopes"][ref_tel]["station_types"][ref_type]
        resolved_tel = ref_tel
    model = st["model"]
    if model is None:
        raise ValueError(f"Station type {telescope}.{station_type} has no beam model.")
    kind = str(model["kind"])
    projection: Literal["dish", "planar"] = (
        "planar"
        if model.get("projection", t_entry.get("projection", "dish")) == "planar"
        else "dish"
    )
    vfreq = model.get("valid_freq_mhz")
    valid_freq = None if vfreq is None else (float(vfreq[0]), float(vfreq[1]))
    valid_down = float(model.get("valid_down_to_power", model.get("cutoff", 0.05)))
    vla_bands = None
    vla_rows: tuple[_VLARow, ...] = ()
    atca_cabb: tuple[_ATCARow, ...] = ()
    atca_other: tuple[_ATCARow, ...] = ()
    atca_cutoff = 0.03
    if kind == "vla_polynomial":
        vla_bands, vla_rows = _parse_vla_rows(model)
    elif kind == "inverse_polynomial":
        atca_cabb, atca_other, atca_cutoff = _parse_atca_rows(model)
    return StationBeam(
        telescope=resolved_tel,
        station_type=station_type,
        name=str(st["name"]),
        diameter_m=float(st["diameter_m"]),
        kind=kind,
        projection=projection,
        valid_freq_mhz=valid_freq,
        valid_down_to_power=valid_down,
        confidence=str(st.get("confidence", "")),
        sources=tuple(st.get("source", ())),
        notes=st.get("notes"),
        _spec=model,
        _vla_bands=vla_bands,
        _vla_rows=vla_rows,
        _atca_cabb=atca_cabb,
        _atca_other=atca_other,
        _atca_cutoff=atca_cutoff,
    )


# ---------------------------------------------------------------------------
# Baseline beams, station-type mapping, and effective imaging-pass beam
# ---------------------------------------------------------------------------


def baseline_power(
    beam_i: StationBeam,
    beam_j: StationBeam,
    theta_rad: ArrayLike,
    freq_hz: ArrayLike,
    *,
    elevation_deg: float | None = None,
    axis: ElevationAxis = "mean",
) -> NDArray[np.float64] | np.float64:
    """Evaluate baseline power beam ``P_ij = V_i * V_j`` (= ``sqrt(P_i*P_j)`` in main lobe)."""
    if beam_i == beam_j:
        return beam_i.power(theta_rad, freq_hz, elevation_deg=elevation_deg, axis=axis)
    vi = beam_i.voltage(theta_rad, freq_hz, elevation_deg=elevation_deg, axis=axis)
    vj = beam_j.voltage(theta_rad, freq_hz, elevation_deg=elevation_deg, axis=axis)
    return _maybe_scalar(vi * vj)


def telescope_for_array(array: TelescopeArray | str) -> str:
    """Resolve a :class:`TelescopeArray` or registry key to its ``primary_beams.json`` telescope."""
    key = array.key if isinstance(array, TelescopeArray) else str(array)
    mapping = _registry_key_to_telescope_cached()
    if key in mapping:
        return mapping[key]
    telescopes = _load_primary_beam_data_cached()["telescopes"]
    if isinstance(array, TelescopeArray) and array.observatory in telescopes:
        return array.observatory
    if isinstance(array, TelescopeArray) and array.name in telescopes:
        return array.name
    raise KeyError(f"No primary-beam mapping for registry array {key!r}")


def _resolve_index_ranges(
    assign: Mapping[str, Any],
    *,
    freq_mhz: float | None,
    lofar_mode: Literal["HBA", "LBA"] | None,
) -> dict[int, str]:
    if "by_mode" in assign:
        if lofar_mode is not None:
            mode = lofar_mode
        elif freq_mhz is not None and freq_mhz < 100.0:
            mode = "LBA"
        else:
            mode = "HBA"
        ranges = assign["by_mode"][mode]
    else:
        ranges = assign["ranges"]
    full_types_map: dict[int, str] = {}
    for r in ranges:
        lo, hi = int(r["indices"][0]), int(r["indices"][1])
        for idx in range(lo, hi + 1):
            full_types_map[idx] = str(r["type"])
    return full_types_map


def station_types_for_array(
    array: TelescopeArray,
    *,
    flagged_stations: Sequence[int] = (),
    freq_mhz: float | None = None,
    lofar_mode: Literal["HBA", "LBA"] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Map every active station of an **unfiltered** ``array`` to its station-type key.

    ``flagged_stations`` are 0-based raw station indices in ``[0, array.n_stations)``.
    Every index is bounds-checked and excluded consistently across all station-type
    assignment methods (``uniform``, ``registry_types_string``, ``index_list``,
    and ``index_ranges``).
    """
    f_mhz = _validate_optional_freq_mhz(freq_mhz)
    n_raw = array.n_stations
    excluded = _validate_flagged_indices(flagged_stations, n_raw)

    telescope = telescope_for_array(array)
    t_entry = _load_primary_beam_data_cached()["telescopes"][telescope]
    assign = t_entry["station_type_assignment"]
    method = assign["method"]

    if method == "uniform":
        full_types: Sequence[str] = (str(assign["type"]),) * n_raw
    elif method == "registry_types_string":
        type_map = assign["map"]
        raw = array.station_types if array.station_types is not None else "S" * n_raw
        if len(raw) != n_raw:
            raise ValueError(
                f"{array.key}: station_types has {len(raw)} entries for {n_raw} stations. "
                "Use filter_array when removing stations so their types stay aligned."
            )
        full_types = tuple(str(type_map[ch]) for ch in raw)
    elif method == "index_list":
        entries = assign["list"]
        if n_raw != len(entries):
            raise ValueError(
                f"{array.key}: expected {len(entries)} stations for an unfiltered array "
                f"(got {n_raw})."
            )
        full_types = [str(item[1]) for item in entries]
    elif method == "index_ranges":
        full_types_map = _resolve_index_ranges(assign, freq_mhz=f_mhz, lofar_mode=lofar_mode)
        missing = [idx for idx in range(n_raw) if idx not in full_types_map]
        if missing:
            raise ValueError(f"{array.key}: unmapped station indices {missing[:5]}")
        full_types = [full_types_map[idx] for idx in range(n_raw)]
    else:
        raise ValueError(f"Unsupported station_type_assignment method {method!r}")

    return telescope, tuple(t for idx, t in enumerate(full_types) if idx not in excluded)


def station_beams_for_array(
    array: TelescopeArray,
    *,
    freq_mhz: float | None = None,
    prefiltered_excluded: Sequence[int] = (),
) -> tuple[StationBeam, ...]:
    """The beam model, with the real diameter, of every station of ``array``.

    For an already filtered array, ``prefiltered_excluded`` has the raw indices that were removed.
    Arrays without cited beam data get SKASim's diameter for all stations.
    """
    try:
        telescope, types, _, _ = _station_types_for_prefiltered_array(
            array, prefiltered_excluded=prefiltered_excluded, freq_mhz=freq_mhz
        )
    except (KeyError, ValueError):  # not in primary_beams.json, or another layout
        return (_generic_dish_station_beam(array),) * array.n_stations
    beams = {t: station_beam(telescope, t) for t in set(types)}
    return tuple(beams[t] for t in types)


def _station_types_for_prefiltered_array(
    array: TelescopeArray,
    *,
    prefiltered_excluded: Sequence[int] = (),
    freq_mhz: float | None = None,
    lofar_mode: Literal["HBA", "LBA"] | None = None,
) -> tuple[str, tuple[str, ...], int, set[int]]:
    """Internal helper for an already-filtered ``run.array`` plus its raw excluded indices."""
    f_mhz = _validate_optional_freq_mhz(freq_mhz)
    # Deduplicate while checking integer types before computing full_n.
    raw_excluded_set: set[int] = set()
    for idx in prefiltered_excluded:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise ValueError(f"Excluded station indices must be integers, got {idx!r}")
        raw_excluded_set.add(int(idx))
    full_n = array.n_stations + len(raw_excluded_set)
    excluded = _validate_flagged_indices(tuple(raw_excluded_set), full_n)

    telescope = telescope_for_array(array)
    t_entry = _load_primary_beam_data_cached()["telescopes"][telescope]
    assign = t_entry["station_type_assignment"]
    method = assign["method"]

    if method == "uniform":
        return telescope, (str(assign["type"]),) * array.n_stations, full_n, excluded

    if method == "registry_types_string":
        type_map = assign["map"]
        raw = array.station_types if array.station_types is not None else "S" * array.n_stations
        if len(raw) != array.n_stations:
            raise ValueError(
                f"{array.key}: station_types has {len(raw)} entries for "
                f"{array.n_stations} stations. "
                "Use filter_array when removing stations so their types stay aligned."
            )
        return telescope, tuple(str(type_map[ch]) for ch in raw), full_n, excluded

    if method == "index_list":
        entries = assign["list"]
        if full_n != len(entries):
            raise ValueError(
                f"{array.key}: expected {len(entries)} total stations (got {full_n} including "
                f"{len(excluded)} excluded)."
            )
        full_types = [str(item[1]) for item in entries]
        active = tuple(t for idx, t in enumerate(full_types) if idx not in excluded)
        return telescope, active, full_n, excluded

    if method == "index_ranges":
        full_types_map = _resolve_index_ranges(assign, freq_mhz=f_mhz, lofar_mode=lofar_mode)
        missing = [idx for idx in range(full_n) if idx not in full_types_map]
        if missing:
            raise ValueError(f"{array.key}: unmapped station indices {missing[:5]}")
        active = tuple(full_types_map[idx] for idx in range(full_n) if idx not in excluded)
        return telescope, active, full_n, excluded

    raise ValueError(f"Unsupported station_type_assignment method {method!r}")


def baseline_class_weights(
    station_types: Sequence[str],
    baseline_weights: ArrayLike | None = None,
    *,
    flagged_baselines: Sequence[tuple[int, int]] = (),
) -> dict[tuple[str, str], float]:
    """Aggregate per-baseline weights into normalised baseline-class shares.

    ``baseline_weights`` follows the upper-triangular station-pair ordering
    ``np.triu_indices(len(station_types), 1)`` used throughout ``estimate/uv.py``
    and ``estimate/weighting.py``. ``flagged_baselines`` uses 0-based active
    (post-filter) indices into ``station_types``.
    """
    n = len(station_types)
    if n < 2:
        raise ValueError("At least two stations are required to form baselines.")
    i_idx, j_idx = np.triu_indices(n, 1)
    n_bl = len(i_idx)
    if baseline_weights is None:
        w = np.ones(n_bl, dtype=np.float64)
    else:
        w = np.asarray(baseline_weights, dtype=np.float64)
        if w.shape != (n_bl,):
            raise ValueError(f"baseline_weights length {w.shape} != expected ({n_bl},)")

    flagged_pairs: set[tuple[int, int]] = set()
    for a_raw, b_raw in flagged_baselines:
        for idx in (a_raw, b_raw):
            if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
                raise ValueError(
                    f"Baseline station indices must be integers in [0, {n}), got {idx!r}"
                )
        a, b = int(a_raw), int(b_raw)
        if not (0 <= a < n and 0 <= b < n) or a == b:
            raise ValueError(
                f"Baseline station indices must be distinct integers in [0, {n}), got ({a}, {b})"
            )
        flagged_pairs.add((a, b) if a < b else (b, a))
    totals: dict[tuple[str, str], float] = {}
    for b_idx in range(n_bl):
        wi = float(w[b_idx])
        if wi <= 0.0:
            continue
        si, sj = int(i_idx[b_idx]), int(j_idx[b_idx])
        if flagged_pairs and (si, sj) in flagged_pairs:
            continue
        ta, tb = station_types[si], station_types[sj]
        cls = (ta, tb) if ta <= tb else (tb, ta)
        totals[cls] = totals.get(cls, 0.0) + wi

    total_w = sum(totals.values())
    if total_w <= 0.0:
        raise ValueError("Total positive baseline weight is zero.")
    return {cls: val / total_w for cls, val in sorted(totals.items())}


def imaging_pass_baseline_weights(weights: Any, uv: Any) -> NDArray[np.float64]:
    """Compute per-baseline total imaging weights from ``Weights`` and ``UVSamples``."""
    natural = np.asarray(weights.density.natural, dtype=np.float64)
    gain = np.asarray(weights.sample_gain(uv.u, uv.v), dtype=np.float64)
    return np.sum(natural[None, None, :] * gain, axis=(0, 1))


def natural_sefd_baseline_weights(
    n_stations: int,
    sefd: StationSEFDs | ArrayLike | None,
    *,
    use_sefd_weights: bool = True,
) -> NDArray[np.float64]:
    """Return natural baseline weights ``1 / (SEFD_i * SEFD_j)`` or uniform ones."""
    i_idx, j_idx = np.triu_indices(n_stations, 1)
    if not use_sefd_weights or sefd is None:
        return np.ones(len(i_idx), dtype=np.float64)
    vals = np.asarray(getattr(sefd, "value", sefd), dtype=np.float64)
    if vals.shape != (n_stations,):
        raise ValueError(f"SEFD length {vals.shape} != n_stations ({n_stations},)")
    w = 1.0 / (vals[i_idx] * vals[j_idx])
    wmax = float(np.max(w)) if w.size else 1.0
    return w / wmax if wmax > 0.0 else np.ones(len(i_idx), dtype=np.float64)


def mean_track_elevation_deg(run: Any, *, n_samples: int = 64) -> float:
    """Return the mean above-horizon elevation along ``run``'s hour-angle track (degrees).

    Only the time above the run's elevation limit (``run.up_segments_rad``) is averaged.
    """
    segments = getattr(run, "up_segments_rad", None)
    if segments is None or run.track_fully_up:
        ha = np.linspace(run.hour_angle_start_rad, run.hour_angle_end_rad, max(2, n_samples))
    elif segments:
        ha = run.sample_hour_angles(np.arange(max(2, n_samples)), max(2, n_samples))
    else:
        return MIN_ELEVATION_DEG
    lat = math.radians(float(run.array.lat_deg))
    dec = math.radians(float(run.center.dec.deg))
    sin_el = np.clip(
        math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * np.cos(ha), -1.0, 1.0
    )
    el_deg = np.rad2deg(np.arcsin(sin_el))
    above = el_deg[el_deg > 0.0]
    mean_el = float(np.mean(above)) if above.size else MIN_ELEVATION_DEG
    return max(mean_el, MIN_ELEVATION_DEG)


@dataclass(frozen=True)
class EffectivePrimaryBeam:
    """Effective Stokes-I primary beam for an array or imaging pass.

    Supports both ``beam_model="physical"`` (provenance :attr:`Provenance.ESTIMATE`)
    and ``beam_model="skasim"`` (provenance :attr:`Provenance.SKASIM_RULE`).
    """

    beam_model: BeamModel
    provenance: Provenance
    telescope: str
    array_key: str
    projection: Literal["dish", "planar"]
    station_beams: Mapping[str, StationBeam]
    class_weights: Mapping[tuple[str, str], float]
    default_elevation_deg: float | None = None
    skasim_beam: Any = None
    default_cutoff: float = DEFAULT_PB_CUTOFF
    valid_down_to_power: float = 0.05
    parallactic_angle_deg: float = 0.0

    @property
    def cache_key(self) -> tuple:
        return (
            self.beam_model,
            self.array_key,
            tuple(self.class_weights.items()),
            self.default_elevation_deg,
            self.parallactic_angle_deg,
            self.skasim_beam,
        )

    @property
    def model_citations(self) -> list[dict[str, str]]:
        citations = _load_primary_beam_data_cached()["citations"]
        return [{"id": key, **citations[key]} for key in self.citations]

    @property
    def is_heterogeneous(self) -> bool:
        return self.beam_model == "physical" and len(self.class_weights) > 1

    @property
    def station_types(self) -> tuple[str, ...]:
        return tuple(sorted(self.station_beams.keys()))

    @property
    def citations(self) -> tuple[str, ...]:
        if self.beam_model == "skasim":
            return ()
        seen: list[str] = []
        for sb in self.station_beams.values():
            for key in sb.sources:
                if key not in seen:
                    seen.append(key)
        return tuple(seen)

    def _effective_el(self, elevation_deg: float | None) -> float | None:
        return self.default_elevation_deg if elevation_deg is None else elevation_deg

    def is_extrapolated(self, freq_hz: ArrayLike) -> bool:
        f_valid = _validate_freq_hz_array(freq_hz)
        if self.beam_model == "skasim":
            return False
        return any(sb.is_extrapolated(f_valid) for sb in self.station_beams.values())

    def power(
        self,
        theta_rad: ArrayLike,
        freq_hz: ArrayLike,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> NDArray[np.float64] | np.float64:
        """Evaluate effective Stokes-I power response ``P_eff(theta, freq)``."""
        f_valid = _validate_freq_hz_array(freq_hz)
        if self.beam_model == "skasim":
            assert self.skasim_beam is not None
            theta, freq = np.broadcast_arrays(_as_float_array(theta_rad), f_valid)
            if freq.ndim == 0 or np.all(freq == freq.flat[0]):
                return _maybe_scalar(self.skasim_beam.power_response(theta, float(freq.flat[0])))
            out = np.empty_like(theta, dtype=np.float64)
            for fv in np.unique(freq):
                mask = freq == fv
                out[mask] = self.skasim_beam.power_response(theta[mask], float(fv))
            return _maybe_scalar(out)

        el = self._effective_el(elevation_deg)
        if len(self.class_weights) == 1:
            (ta, tb), _ = next(iter(self.class_weights.items()))
            return baseline_power(
                self.station_beams[ta],
                self.station_beams[tb],
                theta_rad,
                f_valid,
                elevation_deg=el,
                axis=axis,
            )

        voltages = {
            st: sb.voltage(theta_rad, f_valid, elevation_deg=el, axis=axis)
            for st, sb in self.station_beams.items()
        }
        out = np.zeros_like(next(iter(voltages.values())), dtype=np.float64)
        for (ta, tb), weight in self.class_weights.items():
            out += weight * (voltages[ta] * voltages[tb])
        return _maybe_scalar(out)

    def power_2d(
        self,
        east_deg: ArrayLike,
        north_deg: ArrayLike,
        freq_hz: ArrayLike,
        *,
        elevation_deg: float | None = None,
        parallactic_angle_deg: float | None = None,
    ) -> NDArray[np.float64] | np.float64:
        """Evaluate effective Stokes-I power response on SIN ``(east_deg, north_deg)`` offsets.

        In ``"skasim"`` mode this executes the exact floating-point expression from
        ``smearing.py::primary_beam`` for bit-for-bit parity.
        """
        if self.beam_model == "skasim":
            assert self.skasim_beam is not None
            # Exact IEEE-754 operation order of smearing.py::primary_beam.
            radius2 = np.deg2rad(east_deg) ** 2 + np.deg2rad(north_deg) ** 2
            if np.ndim(freq_hz) == 0:
                f_scalar = _validate_freq_hz_scalar(freq_hz)
                out = np.exp(
                    -np.where(np.isfinite(radius2), radius2, np.inf)
                    / self.skasim_beam.sigma_rad(f_scalar) ** 2
                )
                return _maybe_scalar(out)
            f_arr = _validate_freq_hz_array(freq_hz)
            # Evaluate sigma_rad once per unique frequency before broadcasting to the 2D grid.
            unique_f, inv = np.unique(f_arr, return_inverse=True)
            sigma_unique = np.fromiter(
                (self.skasim_beam.sigma_rad(float(fv)) for fv in unique_f),
                dtype=np.float64,
                count=unique_f.size,
            )
            sigma = sigma_unique[inv].reshape(f_arr.shape)
            r2_safe = np.where(np.isfinite(radius2), radius2, np.inf)
            out = np.exp(-r2_safe / sigma**2)
            return _maybe_scalar(out)

        f_valid = _validate_freq_hz_array(freq_hz)
        el = self._effective_el(elevation_deg)
        if parallactic_angle_deg is None:
            parallactic_angle_deg = self.parallactic_angle_deg
        if len(self.class_weights) == 1:
            (ta, tb), _ = next(iter(self.class_weights.items()))
            if ta == tb:
                return self.station_beams[ta].power_2d(
                    east_deg,
                    north_deg,
                    f_valid,
                    elevation_deg=el,
                    parallactic_angle_deg=parallactic_angle_deg,
                )
        voltages = {
            st: sb.voltage_2d(
                east_deg,
                north_deg,
                f_valid,
                elevation_deg=el,
                parallactic_angle_deg=parallactic_angle_deg,
            )
            for st, sb in self.station_beams.items()
        }
        out = np.zeros_like(next(iter(voltages.values())), dtype=np.float64)
        for (ta, tb), weight in self.class_weights.items():
            out += weight * (voltages[ta] * voltages[tb])
        return _maybe_scalar(out)

    def radius_at_power_rad(
        self,
        level: float,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> float:
        """Return main-lobe angular radius in radians where ``P_eff(r, freq_hz) = level``."""
        if not 0.0 < level < 1.0:
            raise ValueError(f"Power level must lie strictly in (0, 1), got {level!r}")
        f_val = _validate_freq_hz_scalar(freq_hz)

        if self.beam_model == "skasim":
            assert self.skasim_beam is not None
            arg = self.skasim_beam.sigma_rad(f_val) * math.sqrt(-math.log(level))
            return math.asin(min(1.0, arg))

        el = self._effective_el(elevation_deg)
        if len(self.class_weights) == 1:
            (ta, tb), _ = next(iter(self.class_weights.items()))
            if ta == tb:
                return self.station_beams[ta].radius_at_power_rad(
                    level, f_val, elevation_deg=el, axis=axis
                )

        max_fwhm = max(
            sb.fwhm_rad(f_val, elevation_deg=el, axis=axis) for sb in self.station_beams.values()
        )
        r_max = min(math.pi / 2.0, 2.5 * max_fwhm)
        return _first_crossing_radius(
            lambda rs: self.power(rs, f_val, elevation_deg=el, axis=axis),
            level,
            r_max,
            n_grid=2048,
        )

    def radius_at_power_deg(
        self,
        level: float,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> float:
        """Return main-lobe angular radius in degrees where ``P_eff(r, freq_hz) = level``."""
        return math.degrees(
            self.radius_at_power_rad(level, freq_hz, elevation_deg=elevation_deg, axis=axis)
        )

    def fwhm_rad(
        self,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> float:
        """Return effective power FWHM in radians."""
        f_val = _validate_freq_hz_scalar(freq_hz)
        if self.beam_model == "skasim":
            assert self.skasim_beam is not None
            return math.radians(self.skasim_beam.power_fwhm_deg(f_val))
        el = self._effective_el(elevation_deg)
        if len(self.class_weights) == 1:
            (ta, tb), _ = next(iter(self.class_weights.items()))
            if ta == tb:
                return self.station_beams[ta].fwhm_rad(f_val, elevation_deg=el, axis=axis)
        return 2.0 * self.radius_at_power_rad(0.5, f_val, elevation_deg=el, axis=axis)

    def fwhm_deg(
        self,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> float:
        """Return effective power FWHM in degrees."""
        if self.beam_model == "skasim":
            return self.skasim_beam.power_fwhm_deg(_validate_freq_hz_scalar(freq_hz))
        return math.degrees(self.fwhm_rad(freq_hz, elevation_deg=elevation_deg, axis=axis))

    def fwhm_axes_deg(
        self,
        freq_hz: float,
        *,
        elevation_deg: float | None = None,
    ) -> tuple[float, float]:
        """Return ``(fwhm_az_deg, fwhm_el_deg)`` in degrees."""
        return (
            self.fwhm_deg(freq_hz, elevation_deg=elevation_deg, axis="az"),
            self.fwhm_deg(freq_hz, elevation_deg=elevation_deg, axis="el"),
        )

    def circles_deg(
        self,
        freq_hz: float,
        *,
        cutoff: float | None = None,
        elevation_deg: float | None = None,
        axis: ElevationAxis = "mean",
    ) -> dict[str, float]:
        """Return overlay circle radii (degrees) for FWHM and PB cutoff (Phase-2 helper)."""
        cut = self.default_cutoff if cutoff is None else float(cutoff)
        return {
            "fwhm_radius_deg": 0.5 * self.fwhm_deg(freq_hz, elevation_deg=elevation_deg, axis=axis),
            "cutoff_radius_deg": self.radius_at_power_deg(
                cut, freq_hz, elevation_deg=elevation_deg, axis=axis
            ),
            "cutoff": cut,
        }


# ---------------------------------------------------------------------------
# Factory functions and PB-correction helpers
# ---------------------------------------------------------------------------


def _generic_dish_station_beam(array: TelescopeArray) -> StationBeam:
    """Fallback generic tapered-dish beam (1.13 lambda/D cosine taper) for custom .tm arrays."""
    model = {
        "kind": "shaped_fwhm",
        "shape": "cosine_taper",
        "width": {"law": "fwhm_coeff", "fwhm_coeff": 1.13},
        "valid_down_to_power": 0.05,
    }
    return StationBeam(
        telescope=array.name,
        station_type=f"{array.name}_GENERIC",
        name=f"{array.name} {array.skasim_diameter_m:g} m (generic tapered dish fallback)",
        diameter_m=float(array.skasim_diameter_m),
        kind="shaped_fwhm",
        projection="dish",
        valid_freq_mhz=None,
        valid_down_to_power=0.05,
        confidence="generic fallback",
        sources=(),
        notes=(
            "No cited primary-beam entry in primary_beams.json; using 1.13 lambda/D cosine taper."
        ),
        _spec=model,
    )


def _build_effective_primary_beam(
    array: TelescopeArray,
    *,
    telescope: str,
    st_types: Sequence[str],
    sefd: StationSEFDs | ArrayLike | None,
    use_sefd_weights: bool,
    baseline_weights: ArrayLike | None,
    active_flagged_baselines: Sequence[tuple[int, int]],
    elevation_deg: float | None,
) -> EffectivePrimaryBeam:
    """Assemble a physical :class:`EffectivePrimaryBeam` from active (post-filter) inputs."""
    if baseline_weights is None:
        bw = natural_sefd_baseline_weights(
            array.n_stations, sefd, use_sefd_weights=use_sefd_weights
        )
    else:
        bw = np.asarray(baseline_weights, dtype=np.float64)
    c_weights = baseline_class_weights(st_types, bw, flagged_baselines=active_flagged_baselines)
    active_types = sorted({t for pair in c_weights for t in pair})
    s_beams = {st: station_beam(telescope, st) for st in active_types}
    projection: Literal["dish", "planar"] = (
        "planar" if any(sb.projection == "planar" for sb in s_beams.values()) else "dish"
    )
    valid_floor = max(sb.valid_down_to_power for sb in s_beams.values())
    return EffectivePrimaryBeam(
        beam_model="physical",
        provenance=Provenance.ESTIMATE,
        telescope=telescope,
        array_key=array.key,
        projection=projection,
        station_beams=s_beams,
        class_weights=c_weights,
        default_elevation_deg=elevation_deg if projection == "planar" else None,
        valid_down_to_power=valid_floor,
    )


def primary_beam_for_array(
    array: TelescopeArray,
    *,
    beam_model: BeamModel = "physical",
    freq_mhz: float | None = None,
    sefd: StationSEFDs | ArrayLike | None = None,
    use_sefd_weights: bool = True,
    baseline_weights: ArrayLike | None = None,
    flagged_stations: Sequence[int] = (),
    flagged_baselines: Sequence[tuple[int, int]] = (),
    lofar_mode: Literal["HBA", "LBA"] | None = None,
    elevation_deg: float | None = None,
    skasim_beam: Any = None,
    allow_generic_fallback: bool = True,
) -> EffectivePrimaryBeam:
    """Build an :class:`EffectivePrimaryBeam` for an **unfiltered** :class:`TelescopeArray`.

    Parameters
    ----------
    array:
        Unfiltered telescope array (full station count ``N``).
    sefd:
        Optional per-station SEFDs of length ``N`` (subsetted internally when
        ``flagged_stations`` is non-empty).
    baseline_weights:
        Optional per-baseline weights of length ``N * (N - 1) // 2`` in
        ``np.triu_indices(N, 1)`` order (subsetted internally when
        ``flagged_stations`` is non-empty).
    flagged_stations:
        0-based raw station indices in ``[0, N)`` to exclude. The array,
        ``sefd``, and ``baseline_weights`` are all filtered internally.
    flagged_baselines:
        Pairs ``(i, j)`` of 0-based **raw (pre-filter)** station indices in
        ``[0, N)`` to exclude (e.g. ``[(4, 5)]`` for e-MERLIN's Lovell–Mk2
        baseline regardless of ``flagged_stations``). Baselines are not
        auto-flagged (SKASim simulates all baselines unless explicitly flagged).
    """
    prov = beam_provenance(beam_model)
    f_mhz = _validate_optional_freq_mhz(freq_mhz)
    n_raw = array.n_stations
    excluded = _validate_flagged_indices(flagged_stations, n_raw)
    raw_to_active = {
        raw_idx: active_idx
        for active_idx, raw_idx in enumerate(i for i in range(n_raw) if i not in excluded)
    }
    active_flagged_baselines = _remap_flagged_baselines(flagged_baselines, n_raw, raw_to_active)

    if excluded:
        active_array = filter_array(array, tuple(sorted(excluded)))
        keep = np.ones(n_raw, dtype=bool)
        keep[sorted(excluded)] = False
    else:
        active_array = array
        keep = None

    try:
        telescope = telescope_for_array(array)
    except KeyError:
        if beam_model == "physical" and allow_generic_fallback:
            sb = _generic_dish_station_beam(active_array)
            st = sb.station_type
            return EffectivePrimaryBeam(
                beam_model="physical",
                provenance=Provenance.PLACEHOLDER,
                telescope=active_array.name,
                array_key=active_array.key,
                projection="dish",
                station_beams={st: sb},
                class_weights={(st, st): 1.0},
                valid_down_to_power=0.05,
            )
        if beam_model == "skasim":
            telescope = active_array.name
        else:
            raise
    if beam_model == "skasim":
        if skasim_beam is None:
            raise ValueError(
                "skasim_beam (GaussianStationBeam) is required for beam_model='skasim'."
            )
        return EffectivePrimaryBeam(
            beam_model="skasim",
            provenance=prov,
            telescope=telescope,
            array_key=active_array.key,
            projection="dish",
            station_beams={},
            class_weights={},
            skasim_beam=skasim_beam,
        )

    telescope, st_types = station_types_for_array(
        array,
        flagged_stations=tuple(sorted(excluded)),
        freq_mhz=f_mhz,
        lofar_mode=lofar_mode,
    )

    active_sefd: StationSEFDs | ArrayLike | None = sefd
    if keep is not None and sefd is not None:
        sefd_vals = np.asarray(getattr(sefd, "value", sefd), dtype=np.float64)
        if sefd_vals.shape != (n_raw,):
            raise ValueError(f"SEFD length {sefd_vals.shape} != unfiltered n_stations ({n_raw},)")
        active_sefd = sefd_vals[keep]

    active_bw: ArrayLike | None = baseline_weights
    if keep is not None and baseline_weights is not None:
        bw_raw = np.asarray(baseline_weights, dtype=np.float64)
        n_bl_raw = n_raw * (n_raw - 1) // 2
        if bw_raw.shape != (n_bl_raw,):
            raise ValueError(
                f"baseline_weights length {bw_raw.shape} != unfiltered expected ({n_bl_raw},)"
            )
        i_raw, j_raw = np.triu_indices(n_raw, 1)
        active_bw = bw_raw[keep[i_raw] & keep[j_raw]]

    return _build_effective_primary_beam(
        active_array,
        telescope=telescope,
        st_types=st_types,
        sefd=active_sefd,
        use_sefd_weights=use_sefd_weights,
        baseline_weights=active_bw,
        active_flagged_baselines=active_flagged_baselines,
        elevation_deg=elevation_deg,
    )


def _primary_beam_for_prefiltered_array(
    array: TelescopeArray,
    *,
    beam_model: BeamModel = "physical",
    freq_mhz: float | None = None,
    sefd: StationSEFDs | ArrayLike | None = None,
    use_sefd_weights: bool = True,
    baseline_weights: ArrayLike | None = None,
    prefiltered_excluded: Sequence[int] = (),
    flagged_baselines: Sequence[tuple[int, int]] = (),
    lofar_mode: Literal["HBA", "LBA"] | None = None,
    elevation_deg: float | None = None,
    skasim_beam: Any = None,
    allow_generic_fallback: bool = True,
) -> EffectivePrimaryBeam:
    """Internal path for ``resolve_primary_beam(run)`` whose ``run.array`` is already filtered."""
    prov = beam_provenance(beam_model)
    f_mhz = _validate_optional_freq_mhz(freq_mhz)
    try:
        telescope = telescope_for_array(array)
    except KeyError:
        if beam_model == "physical" and allow_generic_fallback:
            sb = _generic_dish_station_beam(array)
            st = sb.station_type
            return EffectivePrimaryBeam(
                beam_model="physical",
                provenance=Provenance.PLACEHOLDER,
                telescope=array.name,
                array_key=array.key,
                projection="dish",
                station_beams={st: sb},
                class_weights={(st, st): 1.0},
                valid_down_to_power=0.05,
            )
        if beam_model == "skasim":
            telescope = array.name
        else:
            raise
    if beam_model == "skasim":
        if skasim_beam is None:
            raise ValueError(
                "skasim_beam (GaussianStationBeam) is required for beam_model='skasim'."
            )
        return EffectivePrimaryBeam(
            beam_model="skasim",
            provenance=prov,
            telescope=telescope,
            array_key=array.key,
            projection="dish",
            station_beams={},
            class_weights={},
            skasim_beam=skasim_beam,
        )

    telescope, st_types, full_n, excluded = _station_types_for_prefiltered_array(
        array,
        prefiltered_excluded=prefiltered_excluded,
        freq_mhz=f_mhz,
        lofar_mode=lofar_mode,
    )
    raw_to_active = {
        raw_idx: active_idx
        for active_idx, raw_idx in enumerate(i for i in range(full_n) if i not in excluded)
    }
    active_flagged_baselines = _remap_flagged_baselines(flagged_baselines, full_n, raw_to_active)
    return _build_effective_primary_beam(
        array,
        telescope=telescope,
        st_types=st_types,
        sefd=sefd,
        use_sefd_weights=use_sefd_weights,
        baseline_weights=baseline_weights,
        active_flagged_baselines=active_flagged_baselines,
        elevation_deg=elevation_deg,
    )


def _weighted_planar_projection(run, time_weights) -> tuple[float, float]:
    if time_weights is None:
        return mean_track_elevation_deg(run), 0.0
    if hasattr(run, "sample_hour_angles"):
        # The time weights come from uv samples spread over the time above the elevation limit.
        ha = run.sample_hour_angles(np.arange(len(time_weights)), len(time_weights))
    else:
        span = run.hour_angle_end_rad - run.hour_angle_start_rad
        ha = run.hour_angle_start_rad + (
            (np.arange(len(time_weights)) + 0.5) * span / len(time_weights)
        )
    lat, dec = np.deg2rad([run.array.lat_deg, run.center.dec.deg])
    sin_el = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    w = np.where(sin_el > 0, time_weights, 0)
    if not w.any():
        return mean_track_elevation_deg(run), 0.0
    el = np.rad2deg(np.arcsin(np.clip(sin_el, -1, 1)))
    # Average the projected zenith axes modulo 180 degrees. Near zenith the
    # ellipse is nearly circular, so those samples contribute little to its angle.
    east = np.cos(lat) * np.sin(ha)
    north = np.sin(lat) * np.cos(dec) - np.cos(lat) * np.sin(dec) * np.cos(ha)
    pa = np.rad2deg(0.5 * np.arctan2(w @ (2 * east * north), w @ (north**2 - east**2)))
    return max(float(w @ el / w.sum()), MIN_ELEVATION_DEG), float(pa)


def resolve_primary_beam(
    run: Any,
    *,
    beam_model: BeamModel | None = None,
    weights: Any = None,
    uv: Any = None,
    flagged_baselines: Sequence[tuple[int, int]] = (),
    lofar_mode: Literal["HBA", "LBA"] | None = None,
    elevation_deg: float | None = None,
) -> EffectivePrimaryBeam:
    """Resolve the :class:`EffectivePrimaryBeam` for a :class:`ResolvedRun` (and optional pass).

    When ``beam_model`` is ``None``, defaults to ``"physical"`` unless the run
    explicitly sets ``run.beam_model``. Pass ``weights`` and ``uv`` from an
    imaging pass to weight baseline classes identically to the imager (Briggs,
    uniform, taper, uv cuts). Weights built by the imager already contain the
    sampled sums, so supplying the UV samples again is optional. Without an
    imaging pass, use natural SEFD weights.

    ``flagged_baselines`` uses 0-based **raw (pre-filter)** station indices in the
    unfiltered array layout (e.g. ``[(4, 5)]`` for e-MERLIN's Lovell–Mk2 baseline).
    In keeping with SKASim's run rule, Lovell–Mk2 is **not** auto-flagged here;
    pass ``flagged_baselines=[(4, 5)]`` explicitly when eMCP parity is desired.
    """
    model: BeamModel = (
        beam_model if beam_model is not None else getattr(run, "beam_model", "physical")
    )
    beam_provenance(model)

    if weights is not None and uv is getattr(weights, "sample_uv", None):
        uv = None

    cache_owner = run if weights is None else weights
    cache = _RUN_BEAM_CACHE if weights is None else _PASS_BEAM_CACHE
    can_cache = (
        uv is None and not flagged_baselines and lofar_mode is None and elevation_deg is None
    )
    key = (
        model
        if weights is None
        else (
            model,
            run.array.key,
            run.flagged_stations,
            run.band_excluded_stations,
            run.config.observation.frequency_mhz,
            run.hour_angle_start_rad,
            run.hour_angle_end_rad,
            float(run.center.dec.deg),
            run.beam if model == "skasim" else None,
            getattr(run, "min_el_deg", None),
        )
    )

    def build():
        return _build_run_primary_beam(
            run, model, weights, uv, flagged_baselines, lofar_mode, elevation_deg
        )

    if can_cache:
        with _RUN_BEAM_CACHE_LOCK:
            try:
                entries = cache.setdefault(cache_owner, {})
            except TypeError:
                pass  # Some standalone callers supply runs that cannot be weakly referenced.
            else:
                if key not in entries:
                    entries[key] = build()
                return entries[key]
    return build()


def _build_run_primary_beam(run, model, weights, uv, flagged_baselines, lofar_mode, elevation_deg):
    excluded = tuple(getattr(run, "flagged_stations", ())) + tuple(
        getattr(run, "band_excluded_stations", ())
    )
    bw = time_weights = None
    if model == "physical" and weights is not None:
        if uv is None:
            bw = weights.sample_baseline_weights
            time_weights = weights.sample_time_weights
        else:
            samples = weights.density.natural * weights.sample_gain(uv.u, uv.v)
            bw = samples.sum(axis=(0, 1))
            time_weights = samples.sum(axis=(1, 2))
    freq_mhz = float(run.config.observation.frequency_mhz)
    el = elevation_deg
    pa = 0.0
    if model == "physical" and el is None:
        try:
            tel = telescope_for_array(run.array)
        except KeyError:
            tel = None
        if (
            tel is not None
            and _load_primary_beam_data_cached()["telescopes"][tel].get("projection") == "planar"
        ):
            el, pa = _weighted_planar_projection(run, time_weights)

    eff = _primary_beam_for_prefiltered_array(
        run.array,
        beam_model=model,
        freq_mhz=freq_mhz,
        sefd=run.sefd,
        use_sefd_weights=bool(run.config.noise_injection.enabled),
        baseline_weights=bw,
        prefiltered_excluded=excluded,
        flagged_baselines=flagged_baselines,
        lofar_mode=lofar_mode,
        elevation_deg=el,
        skasim_beam=run.beam,
    )
    if pa:
        eff = replace(eff, parallactic_angle_deg=pa)
    return eff


def evaluate_run_primary_beam(
    run: Any,
    east: ArrayLike,
    north: ArrayLike,
    f_hz: ArrayLike,
    *,
    beam_model: BeamModel | None = None,
) -> NDArray[np.float64] | np.float64:
    """Evaluate ``run``'s primary beam on SIN ``(east, north)`` offsets in degrees."""
    eff = resolve_primary_beam(run, beam_model=beam_model)
    return eff.power_2d(east, north, f_hz)


def pb_correct(
    image: ArrayLike,
    pb_map: ArrayLike,
    *,
    cutoff: float = DEFAULT_PB_CUTOFF,
) -> NDArray[np.float64]:
    """Divide ``image`` by ``pb_map`` where ``pb_map >= max(cutoff, 1e-6)``, else NaN."""
    if not 0.0 <= cutoff < 1.0:
        raise ValueError(f"cutoff must lie in [0, 1), got {cutoff!r}")
    img = _as_float_array(image)
    pb = _as_float_array(pb_map)
    floor = max(float(cutoff), MIN_PB_CORRECTION_GAIN)
    keep = np.isfinite(pb) & (pb >= floor)
    safe_pb = np.where(keep, pb, 1.0)
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.where(keep, img / safe_pb, np.nan)
    return np.where(np.isfinite(out), out, np.nan)


def pb_noise_map(
    sigma0: float,
    pb_map: ArrayLike,
    *,
    cutoff: float = DEFAULT_PB_CUTOFF,
) -> NDArray[np.float64]:
    """Return PB-corrected noise map ``sigma0 / pb_map`` masked to NaN below ``cutoff``."""
    return pb_correct(np.full_like(_as_float_array(pb_map), float(sigma0)), pb_map, cutoff=cutoff)
