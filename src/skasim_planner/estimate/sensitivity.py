"""Stokes I thermal noise, flux to brightness conversion, and integration time."""

import numpy as np

from ..registry import C_M_S
from .uv import ARCSEC


def sigma_natural_jy(sefds, t_obs_s, bw_hz, eta_c=0.88):
    s = np.asarray(getattr(sefds, "value", sefds), dtype=float)
    if len(s) < 2 or np.any(s <= 0) or min(t_obs_s, bw_hz, eta_c) <= 0:
        raise ValueError("Positive SEFDs, time, bandwidth and efficiency are required")
    i, j = np.triu_indices(len(s), 1)
    return 1 / (2 * eta_c * np.sqrt(t_obs_s * bw_hz * np.sum(1 / (s[i] * s[j]))))


def weighted_rms(natural_jy, penalty, n_channels):
    continuum = natural_jy * penalty
    return continuum, continuum * np.sqrt(n_channels)


def range_rms_jy(start, end, n_baselines, n_timesteps, n_channels):
    return np.sqrt((start**2 + start * end + end**2) / (6 * n_baselines * n_timesteps * n_channels))


def brightness_temp_k(sigma_jy, freq_hz, maj_arcsec, min_arcsec):
    omega = np.pi * maj_arcsec * min_arcsec / (4 * np.log(2) * ARCSEC**2)
    return sigma_jy * 1e-26 * (C_M_S / freq_hz) ** 2 / (2 * 1.380649e-23 * omega)


def solve_time_for_rms(current_t_s, current_rms, target_rms):
    if min(current_t_s, current_rms, target_rms) <= 0:
        raise ValueError("Time and rms must be positive")
    return float(np.clip(current_t_s * (current_rms / target_rms) ** 2, 1, 30 * 86400))
