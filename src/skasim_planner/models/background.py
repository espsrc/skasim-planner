"""Synthetic extragalactic radio background source catalogue generator.

Flux distribution
-----------------
1.4 GHz differential source counts from Matthews, Condon, Cotton & Mauch (2021),
*Source Counts Spanning Eight Decades of Flux Density at 1.4 GHz*, ApJ 909, 193
(arXiv:2101.07827):

- Table 5 (MeerKAT DEEP2 direct counts at 1.266 GHz, 12 bins from
  ``log10(S/Jy) = -4.90`` to ``-2.70``), shifted to 1.4 GHz with ``alpha = -0.7``
  (``delta log10(S) = delta log10(S^2 n(S)) = -0.7 * log10(1.4 / 1.266)``).
- Table 6 (NVSS 1.4 GHz direct counts, ``log10(S/Jy) = -2.50`` to ``-0.10``),
  closed at ``S_max = 1.0 Jy`` by interpolating its ``-0.10`` and ``+0.10`` bins.
- Faint-end ``P(D)`` convergence below the faintest DEEP2 bin
  (``11.73 uJy`` at 1.4 GHz, shifted from ``log10(S_1.266/Jy) = -4.90``):
  ``S^2 n(S) ~ S^(1/2)`` (i.e. ``n(S) ~ S^(-1.5)``, Matthews et al. 2021, §4),
  extrapolated down to a flux floor of ``S_floor = 1 uJy`` at 1.4 GHz (about one
  decade below the faintest direct DEEP2 bin; deeper counts are not constrained).
  When a small field would require ``S_min < S_floor`` to reach the requested
  source count, ``S_min`` is clamped to ``S_floor`` and only
  ``round(N(>S_floor) * Omega)`` sources are generated (at least 1 if the
  expected count is ``>= 0.5``, else 0).

Between table knots, ``S^2 n(S)`` is log-linear (exact piecewise power law in
``n(S)``), giving closed-form integrals and exact inverse-CDF sampling.

Spectral scaling
----------------
Ordinary single Gaussians use a spectral index drawn from ``N(-0.7, 0.2)`` and scaled
from 1.4 GHz to the observing frequency: ``S(nu) = S_1.4 * (nu / 1.4 GHz)^alpha``.

Extended radio galaxies split their 1.4 GHz flux among a flat core and steep
lobes, jets or tails. Each component scales independently.

Angular sizes
-------------
Star-forming galaxies (and all hosts when ``extended_agn=False``) are single
elliptical Gaussians with median major-axis FWHM

    theta_med(S_1.4) = sqrt(0.45"^2 + (0.85" * (S_1.4 / 1 mJy)^0.25)^2)

giving ~0.52" at 10 uJy, ~0.66" at 100 uJy and ~0.96" at 1 mJy, consistent with
multi-resolution deep-field measurements (Bondi et al. 2018, A&A 618, L8;
Cotton et al. 2018, ApJ 856, 67; Lindroos et al. 2018, MNRAS 476, 3544;
Jimenez-Andrade et al. 2019, A&A 625, A114; Muxlow et al. 2020, MNRAS 495, 1188).
Major axes have log-normal scatter ``sigma_ln = 0.50`` clipped to ``[0.05", 120"]``;
axis ratios are uniform in ``[0.3, 1.0]`` and position angles uniform in ``[0, 180) deg``.

With ``extended_agn=True``:
- Flat-spectrum AGN (10% of AGN) are mas-scale self-absorbed cores (median ``0.003"``,
  ``sigma_ln = 0.60``, clipped to ``[0.001", 0.03"]``).
- Compact steep-spectrum AGN (76% of AGN) split into 35% mas-scale core-dominated
  sources (median ``0.004"``, ``sigma_ln = 0.60``, clipped to ``[0.001", 0.05"]``;
  reproducing ~20-30% VLBI detection fractions in mJIVE-20 Deller & Middelberg 2014,
  VLBA-COSMOS Herrera Ruiz et al. 2017 and EVN GOODS-N Radcliffe et al. 2018) and
  65% sub-arcsecond compact sources (median ``0.25"``, ``sigma_ln = 0.55``, clipped
  to ``[0.03", 1.5"]``; Bondi et al. 2018 RX-AGN, Guidetti et al. 2017 AGN).
- Extended AGN (14% of AGN) place a point (mas-scale) core (``major = minor = 0``)
  at the host centre plus steep-spectrum lobes, jets or bent tails.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .schemas import CatalogSource, SkyModelDescriptor

DEG2_PER_SR = (180.0 / math.pi) ** 2

COUNTS_REFERENCE = "Matthews et al. (2021), ApJ 909, 193"
COUNTS_SHORT_REF = "Matthews+2021"
SIZE_REFERENCE = "Bondi+2018 / Cotton+2018 / Muxlow+2020 SFG + compact/mas AGN"

REF_FREQ_HZ = 1.4e9
# Extrapolates the faintest Matthews+2021 power-law segment (~12 uJy -> 1 uJy,
# about one decade); deeper counts are not constrained.
S_FLOOR_JY = 1e-6
S_MAX_JY = 1.0
# Hard cap on generated host galaxies so generation + 512^2 preview stays responsive (< ~3 s).
MAX_BACKGROUND_HOSTS = 30_000
DEFAULT_DENSITY_PER_DEG2 = 1000.0
DEFAULT_PB_FRACTION = 2.0
# Extended AGN morphology split (FR I, FR II, bent tail): keeps Mingo et al. (2019) ~8% bent
# share and weights FR II slightly above FR I as an illustrative planning prior.
EXTENDED_MORPHOLOGY_PROBS: tuple[float, float, float] = (0.45, 0.47, 0.08)
ALPHA_MEAN = -0.7
ALPHA_STD = 0.2

SIZE_FLOOR_ARCSEC = 0.45  # faint-end SFG median floor before log-normal scatter
SIZE_NORM_ARCSEC = 0.85
SIZE_SLOPE = 0.25
SIZE_LOGNORMAL_SIGMA = 0.50
SIZE_MIN_ARCSEC = 0.05
SIZE_MAX_ARCSEC = 120.0
AXIS_RATIO_MIN = 0.3

# Compact AGN angular-size parameters (arcsec): mas-scale cores vs sub-arcsec compact AGN.
COMPACT_AGN_MAS_FRAC = 0.35
COMPACT_AGN_MAS_MED_ARCSEC = 0.004
COMPACT_AGN_MAS_SIGMA = 0.60
COMPACT_AGN_MAS_RANGE: tuple[float, float] = (0.001, 0.05)
COMPACT_AGN_SUB_MED_ARCSEC = 0.25
COMPACT_AGN_SUB_SIGMA = 0.55
COMPACT_AGN_SUB_RANGE: tuple[float, float] = (0.03, 1.5)

FLAT_AGN_MED_ARCSEC = 0.003
FLAT_AGN_SIGMA = 0.60
FLAT_AGN_RANGE: tuple[float, float] = (0.001, 0.03)

# Matthews et al. (2021) ApJ 909, 193, Table 5: DEEP2 1.266 GHz direct counts.
# Pairs of (log10(S_1.266 / Jy), log10(S^2 n(S) / [Jy sr^-1])).
_DEEP2_1266_TABLE: tuple[tuple[float, float], ...] = (
    (-4.90, 2.730),
    (-4.70, 2.801),
    (-4.50, 2.788),
    (-4.30, 2.802),
    (-4.10, 2.716),
    (-3.90, 2.639),
    (-3.70, 2.563),
    (-3.50, 2.423),
    (-3.30, 2.366),
    (-3.10, 2.393),
    (-2.90, 2.305),
    (-2.70, 2.317),
)

# Matthews et al. (2021) ApJ 909, 193, Table 6: NVSS 1.4 GHz direct counts.
# Pairs of (log10(S_1.4 / Jy), log10(S^2 n(S) / [Jy sr^-1])).
_NVSS_1400_TABLE: tuple[tuple[float, float], ...] = (
    (-2.50, 2.475),
    (-2.30, 2.498),
    (-2.10, 2.598),
    (-1.90, 2.676),
    (-1.70, 2.743),
    (-1.50, 2.793),
    (-1.30, 2.831),
    (-1.10, 2.849),
    (-0.90, 2.844),
    (-0.70, 2.822),
    (-0.50, 2.757),
    (-0.30, 2.670),
    (-0.10, 2.551),
)
# Table 6 bin at log10(S) = +0.10, used only to anchor the S_max = 1 Jy knot.
_NVSS_1400_NEXT_BIN: tuple[float, float] = (0.10, 2.434)


def _build_count_knots() -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Assemble sorted 1.4 GHz (S, S^2 n(S)) knots and exact segment integrals."""
    # Shift DEEP2 1.266 GHz -> 1.4 GHz with alpha = -0.7:
    # S_1.4 = k * S_1.266 => S_1.4^2 n_1.4(S_1.4) = k * S_1.266^2 n_1.266(S_1.266).
    dk = math.log10((1.4 / 1.266) ** ALPHA_MEAN)
    deep2_1400 = [(ls + dk, ly + dk) for ls, ly in _DEEP2_1266_TABLE]

    # Faint-end P(D) scaling (Matthews et al. 2021 §4): S^2 n(S) ~ S^(1/2) below 10 uJy.
    ls0, ly0 = deep2_1400[0]
    faint_log_s = -9.0
    faint_knot = [(faint_log_s, ly0 + 0.5 * (faint_log_s - ls0))]

    # Bright end: interpolate Table 6 bins -0.10 and +0.10 to log10(S_max = 1 Jy) = 0.0.
    (ls_a, ly_a), (ls_b, ly_b) = _NVSS_1400_TABLE[-1], _NVSS_1400_NEXT_BIN
    bright_knot = [(0.0, ly_a + (ly_b - ly_a) * (0.0 - ls_a) / (ls_b - ls_a))]

    pts = faint_knot + deep2_1400 + list(_NVSS_1400_TABLE) + bright_knot
    log_s = np.array([p[0] for p in pts], dtype=np.float64)
    log_y = np.array([p[1] for p in pts], dtype=np.float64)
    s_knots = 10.0**log_s
    a_knots = 10.0**log_y
    gamma = np.diff(log_y) / np.diff(log_s)  # S^2 n(S) = A_k * (S / S_k)^gamma_k
    beta = gamma - 1.0  # int n(S) dS = A_k * S_k^(-gamma_k) * int S^(beta - 1) dS

    seg_totals = np.empty(len(gamma), dtype=np.float64)
    for k in range(len(gamma)):
        coeff = a_knots[k] * (s_knots[k] ** (-gamma[k]))
        b = beta[k]
        if abs(b) < 1e-9:
            seg_totals[k] = coeff * math.log(s_knots[k + 1] / s_knots[k])
        else:
            seg_totals[k] = coeff * (s_knots[k + 1] ** b - s_knots[k] ** b) / b
    cum_above_sr = np.concatenate([np.cumsum(seg_totals[::-1])[::-1], [0.0]])
    return s_knots, a_knots, gamma, beta, cum_above_sr


_S_KNOTS, _A_KNOTS, _GAMMA, _BETA, _CUM_ABOVE_SR = _build_count_knots()


def differential_counts_per_sr(s_jy: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """1.4 GHz differential source counts ``n(S) = dN / (dS dOmega)`` in ``Jy^-1 sr^-1``."""
    s = np.asarray(s_jy, dtype=np.float64)
    if np.any(s <= 0):
        raise ValueError("Flux density must be positive.")
    log_s = np.log10(s)
    log_s_kn = np.log10(_S_KNOTS)
    log_a_kn = np.log10(_A_KNOTS)
    idx = np.clip(np.searchsorted(log_s_kn, log_s, side="right") - 1, 0, len(_GAMMA) - 1)
    log_s2n = log_a_kn[idx] + _GAMMA[idx] * (log_s - log_s_kn[idx])
    return (10.0**log_s2n) / (s * s)


def _integral_above_to_1jy_sr(s_jy: float) -> float:
    """Exact integral ``int_{s_jy}^{1 Jy} n(S) dS`` per steradian."""
    if s_jy <= 0:
        raise ValueError("Flux density must be positive.")
    if s_jy >= S_MAX_JY:
        return 0.0
    k = int(np.searchsorted(_S_KNOTS, s_jy, side="right")) - 1
    k = max(0, min(k, len(_GAMMA) - 1))
    coeff = float(_A_KNOTS[k]) * (float(_S_KNOTS[k]) ** (-float(_GAMMA[k])))
    b = float(_BETA[k])
    s_hi = float(_S_KNOTS[k + 1])
    if abs(b) < 1e-9:
        part = coeff * math.log(s_hi / s_jy)
    else:
        part = coeff * (s_hi**b - s_jy**b) / b
    return float(_CUM_ABOVE_SR[k + 1]) + part


def integral_counts_per_sr(s_min_jy: float, s_max_jy: float = S_MAX_JY) -> float:
    """Exact integral 1.4 GHz counts ``N(s_min < S < s_max)`` per steradian."""
    if s_min_jy <= 0 or s_max_jy <= 0:
        raise ValueError("Flux limits must be positive.")
    if s_min_jy >= s_max_jy:
        return 0.0
    if s_max_jy > S_MAX_JY:
        raise ValueError(f"s_max_jy cannot exceed the bright cap ({S_MAX_JY:g} Jy).")
    return _integral_above_to_1jy_sr(s_min_jy) - _integral_above_to_1jy_sr(s_max_jy)


def integral_counts_per_deg2(s_min_jy: float, s_max_jy: float = S_MAX_JY) -> float:
    """Exact integral 1.4 GHz counts ``N(s_min < S < s_max)`` per square degree."""
    return integral_counts_per_sr(s_min_jy, s_max_jy) / DEG2_PER_SR


def _invert_cum_to_1jy_sr(target_sr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Vectorized exact inverse of ``N(S < S' < 1 Jy) = target_sr``."""
    t = np.asarray(target_sr, dtype=np.float64)
    # _CUM_ABOVE_SR is strictly decreasing from _CUM_ABOVE_SR[0] down to 0.0.
    idx = np.searchsorted(-_CUM_ABOVE_SR, -t, side="right") - 1
    idx = np.clip(idx, 0, len(_GAMMA) - 1)
    rem = t - _CUM_ABOVE_SR[idx + 1]
    a = _A_KNOTS[idx]
    s0 = _S_KNOTS[idx]
    g = _GAMMA[idx]
    b = _BETA[idx]
    s_hi = _S_KNOTS[idx + 1]
    coeff = a * (s0 ** (-g))
    near_zero = np.abs(b) < 1e-9
    safe_b = np.where(near_zero, 1.0, b)
    base = np.maximum(s_hi**safe_b - rem * safe_b / coeff, 1e-300)
    s_pow = base ** (1.0 / safe_b)
    s_log = s_hi * np.exp(-rem / coeff)
    return np.where(near_zero, s_log, s_pow)


def flux_limit_for_density_sr(density_per_sr: float, s_max_jy: float = S_MAX_JY) -> float:
    """Solve ``N(S_min < S < s_max_jy) = density_per_sr`` for ``S_min`` (Jy at 1.4 GHz)."""
    if not math.isfinite(density_per_sr) or density_per_sr <= 0:
        raise ValueError("Target surface density must be finite and positive.")
    if s_max_jy <= 0 or s_max_jy > S_MAX_JY:
        raise ValueError(f"s_max_jy must be in (0, {S_MAX_JY:g}].")
    base_above = _integral_above_to_1jy_sr(s_max_jy)
    target = density_per_sr + base_above
    return float(_invert_cum_to_1jy_sr(np.array([target], dtype=np.float64))[0])


def flux_limit_for_density_deg2(density_per_deg2: float, s_max_jy: float = S_MAX_JY) -> float:
    """Solve ``N(S_min < S < s_max_jy) = density_per_deg2`` (deg^-2) for ``S_min`` (Jy, 1.4 GHz)."""
    if not math.isfinite(density_per_deg2) or density_per_deg2 <= 0:
        raise ValueError("Target surface density must be finite and positive.")
    return flux_limit_for_density_sr(density_per_deg2 * DEG2_PER_SR, s_max_jy=s_max_jy)


def median_angular_size_arcsec(s_14_jy: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Median SFG major-axis FWHM (arcsec) vs 1.4 GHz flux density (Jy).

    Combines a ``0.45"`` faint-end median floor in quadrature with
    ``0.85" * (S_1.4 / mJy)^0.25``, giving ~0.52" at 10 uJy, ~0.66" at 100 uJy
    and ~0.96" at 1 mJy (Bondi et al. 2018; Cotton et al. 2018; Lindroos et al.
    2018; Jimenez-Andrade et al. 2019; Muxlow et al. 2020). Applied to the
    median before log-normal scatter (``sigma_ln = 0.50``), not as a hard
    per-source minimum.
    """
    s_mjy = np.asarray(s_14_jy, dtype=np.float64) * 1e3
    scaled = SIZE_NORM_ARCSEC * (np.maximum(s_mjy, 1e-12) ** SIZE_SLOPE)
    return np.hypot(SIZE_FLOOR_ARCSEC, scaled)


def _spherical_offset_deg(
    ra0_deg: float,
    dec0_deg: float,
    pa_rad: NDArray[np.float64] | float,
    sep_rad: NDArray[np.float64] | float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact spherical offset (matches ``SkyCoord.directional_offset_by`` to ~1e-14 deg)."""
    dec0 = math.radians(dec0_deg)
    sin_d0, cos_d0 = math.sin(dec0), math.cos(dec0)
    sin_r, cos_r = np.sin(sep_rad), np.cos(sep_rad)
    sin_d = np.clip(sin_d0 * cos_r + cos_d0 * sin_r * np.cos(pa_rad), -1.0, 1.0)
    dec_deg = np.rad2deg(np.arcsin(sin_d))
    dra = np.arctan2(sin_r * np.sin(pa_rad), cos_d0 * cos_r - sin_d0 * sin_r * np.cos(pa_rad))
    ra_deg = (ra0_deg + np.rad2deg(dra)) % 360.0
    return ra_deg, dec_deg


def _fmt_flux(jy: float) -> str:
    if jy < 1e-6:
        return f"{jy * 1e9:.3g} nJy"
    if jy < 1e-3:
        return f"{jy * 1e6:.3g} µJy"
    if jy < 1.0:
        return f"{jy * 1e3:.3g} mJy"
    return f"{jy:.3g} Jy"


def _fmt_angle_deg(deg: float) -> str:
    arcsec = deg * 3600.0
    if arcsec >= 3600.0:
        return f"{deg:.3g}°"
    if arcsec >= 60.0:
        return f"{arcsec / 60.0:.3g}′"
    return f"{arcsec:.3g}″"


def _fmt_density(deg2: float) -> str:
    if deg2 >= 100.0:
        return f"{deg2:,.0f} deg⁻²"
    if deg2 >= 10.0:
        return f"{deg2:.3g} deg⁻²"
    return f"{deg2:.2g} deg⁻²"


# Conditional probabilities are planning priors. See docs/physics/models.md §9.
def _draw_populations(flux_jy: NDArray[np.float64], rng: np.random.Generator) -> NDArray[np.str_]:
    p_agn = np.interp(np.log10(flux_jy), [-5, -4, -3, -2], [0.10, 0.40, 0.75, 0.95])
    is_agn = rng.random(flux_jy.size) < p_agn
    # Conditional on an AGN: 10% flat singles, 14% extended, the rest compact.
    subtype = rng.random(flux_jy.size)
    extended = is_agn & (subtype >= 0.10) & (subtype < 0.24)
    morphology = rng.choice(
        ["fr_i", "fr_ii", "bent"], size=flux_jy.size, p=list(EXTENDED_MORPHOLOGY_PROBS)
    )
    return np.select(
        [extended, is_agn & (subtype < 0.10), is_agn],
        [morphology, "flat", "compact"],
        default="sfg",
    )


# Per arm: axial distance (fraction of half-span), major and minor FWHM
# (fractions of full span), share of arm flux, spectral index.
_ARM_PROFILES = {
    "fr_i": ((0.26, 0.27, 0.055, 0.62, -0.83), (0.73, 0.49, 0.18, 0.38, -1.02)),
    "fr_ii": ((0.68, 0.36, 0.16, 0.70, -1.00), (1.0, 0.055, 0.035, 0.30, -0.80)),
    "bent": (
        (0.24, 0.24, 0.060, 0.42, -0.80),
        (0.61, 0.36, 0.095, 0.34, -0.95),
        (1.00, 0.48, 0.140, 0.24, -1.10),
    ),
}


def _radio_galaxy(
    parent: CatalogSource, flux_14: float, morphology: str, rng: np.random.Generator
) -> list[CatalogSource]:
    """Place a compact core at the drawn position and two arms in its tangent plane."""
    median = 12 * (flux_14 * 1000) ** 0.17 * (1.6 if morphology == "bent" else 1)
    span = float(np.clip(rng.lognormal(math.log(median), 0.55), 3, 80))
    axis = math.radians(parent.pa) + rng.choice([0, math.pi])
    core_share = rng.uniform(0.12, 0.30)
    arm_share = rng.uniform(0.40, 0.60)
    asymmetry = rng.uniform(-0.15, 0.15)
    bend = rng.uniform(0.55, 1.35) if morphology == "bent" else 0
    spectral_offset = rng.uniform(-0.05, 0.05)
    frequency_ratio = parent.ref_freq / REF_FREQ_HZ

    def component(ra, dec, share, alpha, major, minor, pa):
        # Rounded like the single-Gaussian rows; I follows the rounded spectral index.
        alpha = round(float(alpha), 3)
        return CatalogSource(
            ra=float(ra),
            dec=float(dec),
            I=float(f"{flux_14 * share * frequency_ratio**alpha:.7g}"),
            Q=parent.Q,
            U=parent.U,
            V=parent.V,
            ref_freq=parent.ref_freq,
            spec_index=alpha,
            rot_meas=parent.rot_meas,
            major_axis=round(float(major), 3),
            minor_axis=round(float(minor), 3),
            pa=round(math.degrees(pa) % 180, 1) % 180,
            true_redshift=parent.true_redshift,
            obs_redshift=parent.obs_redshift,
        )

    core = component(parent.ra, parent.dec, core_share, rng.uniform(-0.3, 0), 0, 0, axis)
    sources = [core]
    for side, weight in ((1, arm_share), (-1, 1 - arm_share)):
        arm = 0.5 * span * (1 + side * asymmetry)
        for t, major, minor, share, alpha in _ARM_PROFILES[morphology]:
            # Both tails curve downwind; the Gaussian PA follows the local tangent.
            along, across = side * t, bend * t**2
            bearing = axis + math.atan2(across, along)
            distance = math.radians(arm * math.hypot(along, across) / 3600)
            ra, dec = _spherical_offset_deg(parent.ra, parent.dec, bearing, distance)
            tangent = axis + math.atan2(2 * bend * t, side)
            sources.append(
                component(
                    ra,
                    dec,
                    (1 - core_share) * weight * share,
                    alpha + spectral_offset,
                    span * major,
                    span * minor,
                    tangent,
                )
            )
    return sources


def _largest_angular_extent_arcsec(parts: list[CatalogSource]) -> float:
    """Largest great-circle separation between any two component centres of one host."""
    ra = np.radians([p.ra for p in parts])
    dec = np.radians([p.dec for p in parts])
    xyz = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)
    chord = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2).max()
    return math.degrees(2.0 * math.asin(min(1.0, chord / 2.0))) * 3600.0


@dataclass(frozen=True)
class BackgroundCatalogueResult:
    """Generated synthetic background catalogue and summary metrics.

    Counts: ``n_sources``, ``n_requested`` and ``expected_at_floor`` count host
    galaxies; ``n_extended`` counts the hosts split into several components;
    ``galaxy_types`` has one entry per host. Catalogue rows (components) are
    ``len(descriptor.sources)``, which exceeds ``n_sources`` when ``n_extended > 0``.

    ``brightest_obs_jy`` is the largest integrated host flux. The size statistics
    (``median_major_arcsec``, ``frac_below_*``) take one size per host: the
    major-axis FWHM of a single Gaussian, or for an extended host its largest
    angular extent (maximum separation between component centres).
    """

    descriptor: SkyModelDescriptor
    field_diameter_deg: float
    solid_angle_deg2: float
    pb_fwhm_deg: float
    pb_fraction: float
    field_size_mode: str
    frequency_mhz: float
    n_sources: int
    galaxy_types: tuple[str, ...]
    n_extended: int
    n_requested: int
    density_per_deg2: float
    requested_density_per_deg2: float | None
    seed: int
    s_min_1400_jy: float
    s_floor_1400_jy: float
    s_max_1400_jy: float
    floor_hit: bool
    cap_hit: bool
    max_hosts: int
    expected_at_floor: float
    message: str
    brightest_obs_jy: float
    median_major_arcsec: float
    frac_below_0p5_arcsec: float
    frac_below_1p0_arcsec: float


def generate_background_catalogue(
    *,
    center_ra_deg: float,
    center_dec_deg: float,
    frequency_mhz: float,
    pb_fwhm_deg: float | None = None,
    pb_fraction: float | None = None,
    field_diameter_deg: float | None = None,
    n_sources: int | None = None,
    density_per_deg2: float | None = None,
    seed: int = 1,
    extended_agn: bool = True,
    s_floor_jy: float = S_FLOOR_JY,
    s_max_jy: float = S_MAX_JY,
    max_hosts: int = MAX_BACKGROUND_HOSTS,
) -> BackgroundCatalogueResult:
    """Generate a synthetic extragalactic radio background component catalogue.

    Positions are uniform over a circular spherical cap centred on
    ``(center_ra_deg, center_dec_deg)`` of diameter ``field_diameter_deg`` (if
    given) or ``pb_fraction * pb_fwhm_deg`` (default ``pb_fraction = 2.0``).

    Source abundance can be specified either as a surface density
    ``density_per_deg2`` (default ``1000 deg^-2`` when neither is given) or, for
    backward compatibility, as an explicit host count ``n_sources``.

    In density mode, ``S_min`` solves ``N(S_min < S < s_max_jy) = d``, clamped
    at the ``s_floor_jy`` flux floor (default ``1 uJy`` at 1.4 GHz,
    ``N(>1 uJy) = 76,702 deg^-2``), and ``N = round(d_eff * Omega)`` hosts are
    drawn Poisson-free. If ``N`` would exceed ``max_hosts`` (default ``30,000``),
    the catalogue is capped at ``max_hosts`` and ``S_min`` is raised to match
    ``max_hosts / Omega``. Fluxes are scaled to ``frequency_mhz`` with
    individual component spectral indices and stored at
    ``ref_freq = frequency_mhz``.
    """
    if not (-90.0 <= center_dec_deg <= 90.0 and math.isfinite(center_ra_deg)):
        raise ValueError("Invalid phase centre coordinates.")
    if not (math.isfinite(frequency_mhz) and frequency_mhz > 0.0):
        raise ValueError("frequency_mhz must be finite and positive.")
    if isinstance(seed, bool) or not (isinstance(seed, (int, np.integer)) and int(seed) >= 0):
        raise ValueError("seed must be a non-negative integer.")
    if isinstance(max_hosts, bool) or not (
        isinstance(max_hosts, (int, np.integer)) and int(max_hosts) >= 1
    ):
        raise ValueError("max_hosts must be a positive integer.")
    if not (math.isfinite(s_floor_jy) and 0.0 < s_floor_jy < s_max_jy <= S_MAX_JY):
        raise ValueError(f"s_floor_jy must satisfy 0 < s_floor_jy < s_max_jy <= {S_MAX_JY:g}.")

    if field_diameter_deg is not None and pb_fraction is not None:
        raise ValueError("Specify either pb_fraction or field_diameter_deg, not both.")
    if field_diameter_deg is not None:
        if isinstance(field_diameter_deg, bool) or not (
            math.isfinite(field_diameter_deg) and 0.0 < float(field_diameter_deg) <= 179.0
        ):
            raise ValueError("field_diameter_deg must be in (0, 179].")
        field_size_mode = "deg"
        eff_diameter_deg = float(field_diameter_deg)
        if pb_fwhm_deg is not None:
            if not (math.isfinite(pb_fwhm_deg) and pb_fwhm_deg > 0.0):
                raise ValueError("pb_fwhm_deg must be finite and positive.")
            eff_pb_fwhm_deg = float(pb_fwhm_deg)
            eff_pb_fraction = eff_diameter_deg / eff_pb_fwhm_deg
        else:
            eff_pb_fwhm_deg = 0.0
            eff_pb_fraction = 0.0
    else:
        if pb_fwhm_deg is None or not (math.isfinite(pb_fwhm_deg) and pb_fwhm_deg > 0.0):
            raise ValueError("pb_fwhm_deg must be finite and positive.")
        eff_pb_fraction = DEFAULT_PB_FRACTION if pb_fraction is None else float(pb_fraction)
        if isinstance(pb_fraction, bool) or not (
            math.isfinite(eff_pb_fraction) and 0.0 < eff_pb_fraction <= 2.0
        ):
            raise ValueError("pb_fraction must be in (0, 2].")
        field_size_mode = "pb"
        eff_pb_fwhm_deg = float(pb_fwhm_deg)
        eff_diameter_deg = min(eff_pb_fraction * eff_pb_fwhm_deg, 179.0)

    if density_per_deg2 is not None and n_sources is not None:
        raise ValueError("Specify either density_per_deg2 or n_sources, not both.")

    max_hosts_int = int(max_hosts)
    seed = int(seed)
    radius_rad = math.radians(eff_diameter_deg / 2.0)
    cos_r = math.cos(radius_rad)
    omega_sr = 2.0 * math.pi * (1.0 - cos_r)
    solid_angle_deg2 = omega_sr * DEG2_PER_SR

    density_at_floor_sr = integral_counts_per_sr(s_floor_jy, s_max_jy)
    density_at_floor_deg2 = density_at_floor_sr / DEG2_PER_SR
    expected_at_floor = density_at_floor_sr * omega_sr

    density_mode = n_sources is None
    requested_density_deg2: float | None = None
    expected_unclamped = 0.0
    if density_mode:
        raw_density = DEFAULT_DENSITY_PER_DEG2 if density_per_deg2 is None else density_per_deg2
        if isinstance(raw_density, bool) or not (
            math.isfinite(raw_density) and float(raw_density) > 0.0
        ):
            raise ValueError("density_per_deg2 must be finite and positive.")
        requested_density_deg2 = float(raw_density)
        floor_requested = requested_density_deg2 > density_at_floor_deg2
        floor_clamped_density_sr = (
            density_at_floor_sr if floor_requested else requested_density_deg2 * DEG2_PER_SR
        )
        expected_unclamped = floor_clamped_density_sr * omega_sr
        unclamped_n = int(math.floor(expected_unclamped + 0.5))
        n_requested = int(math.floor(requested_density_deg2 * solid_angle_deg2 + 0.5))
        if unclamped_n > max_hosts_int:
            cap_hit = True
            actual_n = max_hosts_int
            cap_density_sr = actual_n / omega_sr
            if cap_density_sr >= density_at_floor_sr:
                floor_hit = True
                sampling_density_sr = density_at_floor_sr
                s_min_1400_jy = s_floor_jy
            else:
                floor_hit = False
                sampling_density_sr = cap_density_sr
                s_min_1400_jy = flux_limit_for_density_sr(sampling_density_sr, s_max_jy=s_max_jy)
        else:
            cap_hit = False
            floor_hit = floor_requested
            actual_n = unclamped_n
            sampling_density_sr = floor_clamped_density_sr
            s_min_1400_jy = (
                s_floor_jy
                if floor_hit
                else flux_limit_for_density_sr(sampling_density_sr, s_max_jy=s_max_jy)
            )
    else:
        if isinstance(n_sources, bool) or not (
            isinstance(n_sources, (int, np.integer)) and 1 <= int(n_sources) <= max_hosts_int
        ):
            raise ValueError(f"n_sources must be an integer in [1, {max_hosts_int}].")
        n_requested = int(n_sources)
        cap_hit = False
        s_min_unconstrained = flux_limit_for_density_sr(n_requested / omega_sr, s_max_jy=s_max_jy)
        if s_min_unconstrained < s_floor_jy:
            floor_hit = True
            s_min_1400_jy = s_floor_jy
            sampling_density_sr = density_at_floor_sr
            if expected_at_floor >= 0.5:
                actual_n = max(1, min(n_requested, int(math.floor(expected_at_floor + 0.5))))
            else:
                actual_n = 0
        else:
            floor_hit = False
            s_min_1400_jy = s_min_unconstrained
            sampling_density_sr = n_requested / omega_sr
            actual_n = n_requested

    eff_density_deg2 = sampling_density_sr / DEG2_PER_SR

    obs_freq_hz = frequency_mhz * 1e6
    galaxy_types = ()
    n_extended = 0
    if actual_n > 0:
        rng = np.random.default_rng(seed)

        # 1. Uniform positions on the circular spherical cap (no clustering).
        pa_rad = rng.uniform(0.0, 2.0 * math.pi, actual_n)
        sep_rad = np.arccos(1.0 - rng.uniform(0.0, 1.0, actual_n) * (1.0 - cos_r))
        ra_deg, dec_deg = _spherical_offset_deg(center_ra_deg, center_dec_deg, pa_rad, sep_rad)

        # 2. Exact inverse-CDF 1.4 GHz fluxes on [s_min_1400_jy, s_max_jy].
        base_above = _integral_above_to_1jy_sr(s_max_jy)
        u_cum = rng.uniform(base_above, base_above + sampling_density_sr, actual_n)
        s_14_jy = _invert_cum_to_1jy_sr(u_cum)

        # 3. Spectral indices N(-0.7, 0.2) and scaling to observing frequency.
        alpha = np.round(rng.normal(ALPHA_MEAN, ALPHA_STD, actual_n), 3)
        s_obs_jy = s_14_jy * ((obs_freq_hz / REF_FREQ_HZ) ** alpha)

        # 4. Elliptical Gaussian SFG baseline sizes: 0.45" floor + flux scaling, log-normal scatter.
        theta_med = median_angular_size_arcsec(s_14_jy)
        major_arcsec = np.clip(
            theta_med * np.exp(rng.normal(0.0, SIZE_LOGNORMAL_SIGMA, actual_n)),
            SIZE_MIN_ARCSEC,
            SIZE_MAX_ARCSEC,
        )
        axis_ratio = rng.uniform(AXIS_RATIO_MIN, 1.0, actual_n)
        minor_arcsec = major_arcsec * axis_ratio
        pa_deg = rng.uniform(0.0, 180.0, actual_n)

        if extended_agn:
            populations = _draw_populations(s_14_jy, rng)
            galaxy_types = tuple(populations.tolist())
            flat = populations == "flat"
            n_flat = int(flat.sum())
            alpha[flat] = np.round(rng.uniform(-0.3, 0.0, n_flat), 3)
            s_obs_jy[flat] = s_14_jy[flat] * (obs_freq_hz / REF_FREQ_HZ) ** alpha[flat]
            major_arcsec[flat] = np.clip(
                rng.lognormal(math.log(FLAT_AGN_MED_ARCSEC), FLAT_AGN_SIGMA, n_flat),
                FLAT_AGN_RANGE[0],
                FLAT_AGN_RANGE[1],
            )
            minor_arcsec[flat] = major_arcsec[flat] * axis_ratio[flat]

            compact = populations == "compact"
            n_compact = int(compact.sum())
            is_mas = rng.random(n_compact) < COMPACT_AGN_MAS_FRAC
            mas_maj = np.clip(
                rng.lognormal(
                    math.log(COMPACT_AGN_MAS_MED_ARCSEC), COMPACT_AGN_MAS_SIGMA, n_compact
                ),
                COMPACT_AGN_MAS_RANGE[0],
                COMPACT_AGN_MAS_RANGE[1],
            )
            sub_maj = np.clip(
                rng.lognormal(
                    math.log(COMPACT_AGN_SUB_MED_ARCSEC), COMPACT_AGN_SUB_SIGMA, n_compact
                ),
                COMPACT_AGN_SUB_RANGE[0],
                COMPACT_AGN_SUB_RANGE[1],
            )
            major_arcsec[compact] = np.where(is_mas, mas_maj, sub_maj)
            minor_arcsec[compact] = major_arcsec[compact] * axis_ratio[compact]
        else:
            galaxy_types = ("single",) * actual_n

        rows = []
        for i, kind in enumerate(galaxy_types):
            parent = CatalogSource(
                ra=float(ra_deg[i]),
                dec=float(dec_deg[i]),
                I=float(f"{s_obs_jy[i]:.6g}"),
                Q=0.0,
                U=0.0,
                V=0.0,
                ref_freq=float(obs_freq_hz),
                spec_index=float(alpha[i]),
                rot_meas=0.0,
                major_axis=round(float(major_arcsec[i]), 4),
                minor_axis=round(float(minor_arcsec[i]), 4),
                pa=round(float(pa_deg[i]), 1),
                true_redshift=0.0,
                obs_redshift=0.0,
            )
            if kind in _ARM_PROFILES:
                parts = _radio_galaxy(parent, float(s_14_jy[i]), kind, rng)
                rows.extend(parts)
                n_extended += 1
                s_obs_jy[i] = sum(part.I for part in parts)
                major_arcsec[i] = _largest_angular_extent_arcsec(parts)
            else:
                rows.append(parent)
        sources = tuple(rows)
        brightest_obs_jy = float(np.max(s_obs_jy))
        median_major_arcsec = float(np.median(major_arcsec))
        frac_below_0p5_arcsec = float(np.mean(major_arcsec < 0.5))
        frac_below_1p0_arcsec = float(np.mean(major_arcsec < 1.0))
    else:
        sources = ()
        brightest_obs_jy = 0.0
        median_major_arcsec = 0.0
        frac_below_0p5_arcsec = 0.0
        frac_below_1p0_arcsec = 0.0

    src_word = "source" if actual_n == 1 else "sources"
    if density_mode:
        if cap_hit:
            message = (
                f"Capped at {actual_n:,} {src_word}: "
                f"S_min(1.4 GHz) = {_fmt_flux(s_min_1400_jy)} "
                f"({_fmt_density(eff_density_deg2)}; requested ~{n_requested:,})"
            )
        elif floor_hit:
            if actual_n == 0:
                message = (
                    f"0 sources (density capped at {density_at_floor_deg2:,.0f} deg⁻² by "
                    f"{_fmt_flux(s_floor_jy)} flux floor; expected {expected_at_floor:.2g} "
                    f"in field)"
                )
            else:
                message = (
                    f"{actual_n:,} {src_word} (density capped at "
                    f"{density_at_floor_deg2:,.0f} deg⁻² by {_fmt_flux(s_floor_jy)} flux floor)"
                )
        elif actual_n == 0:
            message = (
                f"0 sources (expected {expected_unclamped:.2g} in field at "
                f"{_fmt_density(eff_density_deg2)}, S_min(1.4 GHz) = {_fmt_flux(s_min_1400_jy)})"
            )
        else:
            message = (
                f"{actual_n:,} {src_word} ({_fmt_density(eff_density_deg2)}, "
                f"S_min(1.4 GHz) = {_fmt_flux(s_min_1400_jy)})"
            )
    elif floor_hit:
        if actual_n == 0:
            message = (
                f"0 sources (flux floor {_fmt_flux(s_floor_jy)} reached; "
                f"expected {expected_at_floor:.2g} in field, too small for {n_requested})"
            )
        elif actual_n < n_requested:
            message = (
                f"{actual_n} {src_word} (flux floor {_fmt_flux(s_floor_jy)} reached; "
                f"field too small for {n_requested})"
            )
        else:
            message = f"{actual_n} {src_word} (flux floor {_fmt_flux(s_floor_jy)} reached)"
    else:
        message = f"{actual_n} {src_word} (S_min(1.4 GHz) = {_fmt_flux(s_min_1400_jy)})"

    if actual_n and extended_agn:
        message += f" · {n_extended:,} extended · {len(sources):,} components"
    freq_label = (
        f"{frequency_mhz / 1e3:.3g} GHz" if frequency_mhz >= 1000.0 else f"{frequency_mhz:.4g} MHz"
    )
    if cap_hit:
        limit_note = f"; capped at {actual_n:,} hosts (requested ~{n_requested:,})"
    elif floor_hit and density_mode:
        limit_note = (
            f"; density capped at {density_at_floor_deg2:,.0f} deg⁻² by "
            f"{_fmt_flux(s_floor_jy)} flux floor"
        )
    elif floor_hit and actual_n < n_requested:
        limit_note = (
            f"; flux floor {_fmt_flux(s_floor_jy)} reached, field too small for {n_requested}"
        )
    elif floor_hit:
        limit_note = f"; flux floor {_fmt_flux(s_floor_jy)} reached"
    else:
        limit_note = ""
    if extended_agn:
        model_note = (
            f"single-Gaussian sizes: {SIZE_REFERENCE}; {n_extended} extended radio galaxies, "
            f"{len(sources)} components, uniform galaxy positions"
        )
    else:
        model_note = (
            f"sizes: {SIZE_REFERENCE}; α ~ N({ALPHA_MEAN:g}, {ALPHA_STD:g}), uniform positions"
        )
    if eff_pb_fwhm_deg > 0.0:
        pb_pct = int(round(eff_pb_fraction * 100))
        field_note = (
            f"Field ⌀ {_fmt_angle_deg(eff_diameter_deg)} "
            f"({pb_pct}% of {_fmt_angle_deg(eff_pb_fwhm_deg)} PB)"
        )
    else:
        field_note = f"Field ⌀ {_fmt_angle_deg(eff_diameter_deg)}"
    description = (
        f"Synthetic extragalactic background (counts: {COUNTS_REFERENCE}; {model_note}). "
        f"{field_note}, {actual_n} {src_word} ({_fmt_density(eff_density_deg2)}){limit_note}, "
        f"S_min(1.4 GHz) = {_fmt_flux(s_min_1400_jy)} (S_max = {_fmt_flux(s_max_jy)}), "
        f"ν = {freq_label}, seed {seed}."
    )
    descriptor = SkyModelDescriptor(
        kind="component_sky_model",
        name=f"Synthetic background (counts: {COUNTS_SHORT_REF})",
        path="models/synthetic_background.json",
        sources=sources,
        demo=False,
        description=description,
    )
    return BackgroundCatalogueResult(
        descriptor=descriptor,
        field_diameter_deg=eff_diameter_deg,
        solid_angle_deg2=solid_angle_deg2,
        pb_fwhm_deg=eff_pb_fwhm_deg,
        pb_fraction=eff_pb_fraction,
        field_size_mode=field_size_mode,
        frequency_mhz=frequency_mhz,
        n_sources=actual_n,
        galaxy_types=galaxy_types,
        n_extended=n_extended,
        n_requested=n_requested,
        density_per_deg2=eff_density_deg2,
        requested_density_per_deg2=requested_density_deg2,
        seed=seed,
        s_min_1400_jy=s_min_1400_jy,
        s_floor_1400_jy=s_floor_jy,
        s_max_1400_jy=s_max_jy,
        floor_hit=floor_hit,
        cap_hit=cap_hit,
        max_hosts=max_hosts_int,
        expected_at_floor=expected_at_floor,
        message=message,
        brightest_obs_jy=brightest_obs_jy,
        median_major_arcsec=median_major_arcsec,
        frac_below_0p5_arcsec=frac_below_0p5_arcsec,
        frac_below_1p0_arcsec=frac_below_1p0_arcsec,
    )
