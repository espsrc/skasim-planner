"""Stokes I thermal noise, flux to brightness conversion, and integration time."""

import numpy as np

from ..flags import pass_imaging_flags
from ..registry import C_M_S
from .uv import ARCSEC


def effective_cube_channels(run, tag: str | None) -> int:
    """Return WSClean's effective output channel count for ``tag`` in cube mode.

    SKASim `_resolve_spectral_cube_wsclean_config` (ref-imaging.py:45-51) and
    `effective_wsclean_channels_out` (ref-imaging.py:74-78) honour an explicit
    `channels_out` (or `-channels-out` flag) rather than forcing `n_channels`.
    """
    n_ch = int(run.grid.n_channels)
    if tag is None or run.spectral_modes.get(tag) != "cube":
        return n_ch
    blk = next((b for b in run.config.imaging if b.tag == tag), None)
    if blk is None or blk.imager != "wsclean":
        return n_ch
    flags = pass_imaging_flags(run, tag)
    ch_out = flags.managed_fields.get("channels_out", blk.channels_out)
    if ch_out is None:
        return n_ch
    return max(1, min(int(ch_out), n_ch))


def output_channel_frequencies_mhz(run, tag: str | None) -> tuple[np.ndarray, float]:
    """Return ``(centres_mhz, width_mhz)`` for the effective output channels of ``tag``.

    When ``channels_out = K < n_channels`` in cube mode, WSClean averages MS channels
    into ``K`` equal-width output slabs of width ``B / K`` centred across the band.
    """
    n_out = effective_cube_channels(run, tag)
    if n_out == run.grid.n_channels:
        return run.channel_frequencies_mhz, float(run.grid.channel_width_mhz)
    bw = float(run.grid.bandwidth_mhz)
    df_out_mhz = bw / n_out
    mean_freq = float(run.channel_frequencies_mhz.mean())
    centres = mean_freq + ((np.arange(n_out, dtype=float) + 0.5) / n_out - 0.5) * bw
    return centres, df_out_mhz


def range_slab_rms_jy(start, end, n_baselines, n_timesteps, n_channels, n_out, channel):
    """Natural Stokes-I RMS of output channel ``channel`` when ``n_channels`` bin to ``n_out``."""
    if n_out >= n_channels:
        return range_channel_rms_jy(start, end, n_baselines, n_timesteps, n_channels, channel)
    j0 = channel * n_channels // n_out
    j1 = max(j0 + 1, (channel + 1) * n_channels // n_out)
    j = np.arange(j0, j1, dtype=float)
    r = start + j * ((end - start) / n_channels)
    return float(np.sqrt(np.mean(r * r) / (2 * n_baselines * n_timesteps * len(r))))


def sigma_natural_jy(sefds, t_obs_s, bw_hz, eta_c=0.88):
    s = np.asarray(getattr(sefds, "value", sefds), dtype=float)
    if len(s) < 2 or np.any(s <= 0) or min(t_obs_s, bw_hz, eta_c) <= 0:
        raise ValueError("Positive SEFDs, time, bandwidth and efficiency are required")
    i, j = np.triu_indices(len(s), 1)
    return 1 / (2 * eta_c * np.sqrt(t_obs_s * bw_hz * np.sum(1 / (s[i] * s[j]))))


def weighted_rms(natural_jy, penalty, n_channels):
    continuum = natural_jy * penalty
    return continuum, continuum * np.sqrt(n_channels)


def range_channel_rms_jy(start, end, n_baselines, n_timesteps, n_channels, channel):
    # OSKAR oskar_telescope_set_noise_rms: inc = (end - start) / n; r[j] = start + j * inc.
    r_j = start + channel * ((end - start) / n_channels)
    return float(r_j / np.sqrt(2 * n_baselines * n_timesteps))


def range_rms_jy(start, end, n_baselines, n_timesteps, n_channels):
    j = np.arange(n_channels, dtype=float)
    r = start + j * ((end - start) / n_channels)
    return float(np.sqrt(np.mean(r * r) / (2 * n_baselines * n_timesteps * n_channels)))


def brightness_temp_k(sigma_jy, freq_hz, maj_arcsec, min_arcsec):
    omega = np.pi * maj_arcsec * min_arcsec / (4 * np.log(2) * ARCSEC**2)
    return sigma_jy * 1e-26 * (C_M_S / freq_hz) ** 2 / (2 * 1.380649e-23 * omega)


def solve_time_for_rms(current_t_s, current_rms, target_rms):
    if min(current_t_s, current_rms, target_rms) <= 0:
        raise ValueError("Time and rms must be positive")
    return float(np.clip(current_t_s * (current_rms / target_rms) ** 2, 1, 30 * 86400))
