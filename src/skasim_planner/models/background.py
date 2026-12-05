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
Each source is assigned a spectral index drawn from ``N(-0.7, 0.2)`` and scaled
from 1.4 GHz to the observing frequency: ``S(nu) = S_1.4 * (nu / 1.4 GHz)^alpha``.

Angular sizes
-------------
Elliptical Gaussians with median major-axis FWHM following Windhorst, Mathis &
Neuschaefer (1990, ASP Conf. Ser. 10, 389),
``theta_W(S_1.4) = 2.0" * (S_1.4 / 1 mJy)^0.30``, combined in quadrature with a
``1.0"`` faint-end median floor motivated by high-resolution deep-field observations
of microjansky star-forming galaxy discs (Muxlow et al. 2005, MNRAS 358, 1159;
Owen & Morrison 2008, AJ 136, 1889; Guidetti et al. 2017, MNRAS 471, 210):

    theta_med(S_1.4) = sqrt(1.0"^2 + (2.0" * (S_1.4 / 1 mJy)^0.30)^2)

Major axes are drawn from a log-normal distribution around ``theta_med`` with
``sigma_ln = 0.45`` (~0.20 dex), clipped to ``[0.05", 120"]`` (so the ``1.0"``
term is a median floor before scatter, not a hard per-source minimum); axis
ratios are uniform in ``[0.3, 1.0]`` and position angles uniform in ``[0, 180) deg``.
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
SIZE_REFERENCE = "Windhorst et al. (1990) + 1″ median floor"

REF_FREQ_HZ = 1.4e9
# Extrapolates the faintest Matthews+2021 power-law segment (~12 uJy -> 1 uJy,
# about one decade); deeper counts are not constrained.
S_FLOOR_JY = 1e-6
S_MAX_JY = 1.0
ALPHA_MEAN = -0.7
ALPHA_STD = 0.2

SIZE_FLOOR_ARCSEC = 1.0  # faint-end median floor before log-normal scatter
SIZE_NORM_ARCSEC = 2.0
SIZE_SLOPE = 0.30
SIZE_LOGNORMAL_SIGMA = 0.45
SIZE_MIN_ARCSEC = 0.05
SIZE_MAX_ARCSEC = 120.0
AXIS_RATIO_MIN = 0.3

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


def median_angular_size_arcsec(s_14_jy: NDArray[np.float64] | float) -> NDArray[np.float64]:
    """Median major-axis FWHM (arcsec) vs 1.4 GHz flux density (Jy).

    Windhorst et al. (1990) ``2.0" * (S_1.4 / mJy)^0.30`` added in quadrature
    with a ``1.0"`` faint-end disc median floor (Muxlow et al. 2005; Owen &
    Morrison 2008). Applied to the median before log-normal scatter
    (``sigma_ln = 0.45``), not as a hard per-source minimum.
    """
    s_mjy = np.asarray(s_14_jy, dtype=np.float64) * 1e3
    windhorst = SIZE_NORM_ARCSEC * (np.maximum(s_mjy, 1e-12) ** SIZE_SLOPE)
    return np.hypot(SIZE_FLOOR_ARCSEC, windhorst)


def _spherical_offset_deg(
    ra0_deg: float,
    dec0_deg: float,
    pa_rad: NDArray[np.float64],
    sep_rad: NDArray[np.float64],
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


@dataclass(frozen=True)
class BackgroundCatalogueResult:
    """Generated synthetic background catalogue and summary metrics."""

    descriptor: SkyModelDescriptor
    field_diameter_deg: float
    solid_angle_deg2: float
    pb_fwhm_deg: float
    pb_fraction: float
    frequency_mhz: float
    n_sources: int
    n_requested: int
    seed: int
    s_min_1400_jy: float
    s_floor_1400_jy: float
    s_max_1400_jy: float
    floor_hit: bool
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
    pb_fwhm_deg: float,
    pb_fraction: float = 0.1,
    n_sources: int = 300,
    seed: int = 1,
    s_floor_jy: float = S_FLOOR_JY,
    s_max_jy: float = S_MAX_JY,
) -> BackgroundCatalogueResult:
    """Generate a synthetic extragalactic radio background component catalogue.

    Positions are uniform over a circular spherical cap of diameter
    ``pb_fraction * pb_fwhm_deg`` centred on ``(center_ra_deg, center_dec_deg)``.
    1.4 GHz fluxes are drawn from Matthews et al. (2021) truncated on
    ``[S_min, s_max_jy]`` where ``S_min = max(s_floor_jy, S_min_req)`` and
    ``S_min_req`` gives expected count ``n_sources`` in the field. When the
    ``s_floor_jy`` flux floor (default ``1 uJy`` at 1.4 GHz, ~1 decade below
    the faintest Matthews+2021 bin at ``~12 uJy``) binds, only
    ``round(N(>s_floor_jy) * area)`` sources are generated (at least 1 if
    expected count ``>= 0.5``, else 0). Fluxes are scaled to ``frequency_mhz``
    with spectral indices ``alpha ~ N(-0.7, 0.2)`` and stored at
    ``ref_freq = frequency_mhz``.
    """
    if not (-90.0 <= center_dec_deg <= 90.0 and math.isfinite(center_ra_deg)):
        raise ValueError("Invalid phase centre coordinates.")
    if not (math.isfinite(frequency_mhz) and frequency_mhz > 0.0):
        raise ValueError("frequency_mhz must be finite and positive.")
    if not (math.isfinite(pb_fwhm_deg) and pb_fwhm_deg > 0.0):
        raise ValueError("pb_fwhm_deg must be finite and positive.")
    if not (math.isfinite(pb_fraction) and 0.0 < pb_fraction <= 2.0):
        raise ValueError("pb_fraction must be in (0, 2].")
    if isinstance(n_sources, bool) or not (
        isinstance(n_sources, (int, np.integer)) and 1 <= int(n_sources) <= 5000
    ):
        raise ValueError("n_sources must be an integer in [1, 5000].")
    if isinstance(seed, bool) or not (isinstance(seed, (int, np.integer)) and int(seed) >= 0):
        raise ValueError("seed must be a non-negative integer.")
    if not (math.isfinite(s_floor_jy) and 0.0 < s_floor_jy < s_max_jy <= S_MAX_JY):
        raise ValueError(f"s_floor_jy must satisfy 0 < s_floor_jy < s_max_jy <= {S_MAX_JY:g}.")

    n_requested = int(n_sources)
    seed = int(seed)
    field_diameter_deg = min(pb_fraction * pb_fwhm_deg, 179.0)
    radius_rad = math.radians(field_diameter_deg / 2.0)
    cos_r = math.cos(radius_rad)
    omega_sr = 2.0 * math.pi * (1.0 - cos_r)
    solid_angle_deg2 = omega_sr * DEG2_PER_SR

    density_at_floor_sr = integral_counts_per_sr(s_floor_jy, s_max_jy)
    expected_at_floor = density_at_floor_sr * omega_sr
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

    obs_freq_hz = frequency_mhz * 1e6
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

        # 4. Elliptical Gaussian sizes: Windhorst (1990) + 1" median floor, then log-normal scatter.
        theta_med = median_angular_size_arcsec(s_14_jy)
        major_arcsec = np.clip(
            theta_med * np.exp(rng.normal(0.0, SIZE_LOGNORMAL_SIGMA, actual_n)),
            SIZE_MIN_ARCSEC,
            SIZE_MAX_ARCSEC,
        )
        axis_ratio = rng.uniform(AXIS_RATIO_MIN, 1.0, actual_n)
        minor_arcsec = major_arcsec * axis_ratio
        pa_deg = rng.uniform(0.0, 180.0, actual_n)

        sources = tuple(
            CatalogSource(
                ra=float(ra_deg[i]),
                dec=float(dec_deg[i]),
                I=float(f"{s_obs_jy[i]:.6g}"),
                Q=0.0,
                U=0.0,
                V=0.0,
                ref_freq=float(obs_freq_hz),
                spec_index=float(alpha[i]),
                rot_meas=0.0,
                major_axis=round(float(major_arcsec[i]), 3),
                minor_axis=round(float(minor_arcsec[i]), 3),
                pa=round(float(pa_deg[i]), 1),
                true_redshift=0.0,
                obs_redshift=0.0,
            )
            for i in range(actual_n)
        )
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
    if floor_hit:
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

    pb_pct = int(round(pb_fraction * 100))
    freq_label = (
        f"{frequency_mhz / 1e3:.3g} GHz" if frequency_mhz >= 1000.0 else f"{frequency_mhz:.4g} MHz"
    )
    floor_note = (
        f"; flux floor {_fmt_flux(s_floor_jy)} reached, field too small for {n_requested}"
        if floor_hit and actual_n < n_requested
        else (f"; flux floor {_fmt_flux(s_floor_jy)} reached" if floor_hit else "")
    )
    description = (
        f"Synthetic extragalactic background (counts: {COUNTS_REFERENCE}; "
        f"sizes: {SIZE_REFERENCE}; α ~ N({ALPHA_MEAN:g}, {ALPHA_STD:g}), uniform positions). "
        f"Field ⌀ {_fmt_angle_deg(field_diameter_deg)} ({pb_pct}% of "
        f"{_fmt_angle_deg(pb_fwhm_deg)} PB), {actual_n} {src_word}{floor_note}, "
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
        field_diameter_deg=field_diameter_deg,
        solid_angle_deg2=solid_angle_deg2,
        pb_fwhm_deg=pb_fwhm_deg,
        pb_fraction=pb_fraction,
        frequency_mhz=frequency_mhz,
        n_sources=actual_n,
        n_requested=n_requested,
        seed=seed,
        s_min_1400_jy=s_min_1400_jy,
        s_floor_1400_jy=s_floor_jy,
        s_max_1400_jy=s_max_jy,
        floor_hit=floor_hit,
        expected_at_floor=expected_at_floor,
        message=message,
        brightest_obs_jy=brightest_obs_jy,
        median_major_arcsec=median_major_arcsec,
        frac_below_0p5_arcsec=frac_below_0p5_arcsec,
        frac_below_1p0_arcsec=frac_below_1p0_arcsec,
    )
