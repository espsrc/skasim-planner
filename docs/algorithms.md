# Algorithms and conventions

This document specifies the physics, numerical algorithms, and provenance rules implemented in `skasim-planner`. Every formula and constant matches the committed codebase. For the assumptions, error bounds, and failure regimes of these approximations, see [Assumptions and trade-offs](assumptions.md). For threading, gridding optimisations, and caching, see [Performance](performance.md).

## Conventions and provenance

- **Units and mathematical conventions.** Configuration frequencies are in MHz; physical formulas use Hz and wavelength `λ = c / ν` with `c = 299,792,458 m/s` (`astropy.constants.c`). Trigonometric and Fourier expressions use radians. Flux densities are in Jy, image brightnesses in Jy/beam (observed views) or Jy/pixel (model/apparent views), and baselines in metres (physical) or wavelengths (projected). Throughout this document, `sinc(x)` denotes the normalised sinc `sin(πx) / (πx)` with `sinc(0) = 1` (matching `numpy.sinc`).
- **Sky coordinates.** Phase-centre offsets use orthographic (SIN) direction cosines `(l, m)` stored in degrees as `(east, north)`, with `l_rad = deg2rad(east)` and `m_rad = deg2rad(north)` so `sin²θ = l_rad² + m_rad²`. Preview images orient east to the left (decreasing column index) and north up (decreasing row index); both the phase centre and snapped view centre fall on pixel centres.
- **Provenance labels.** Every scientific output carries one of four provenance tags (`provenance.py::Provenance`):
  - **SKASim rule** (`skasim_rule`): configuration or runtime rule mirrored from audited `espsrc/skasim` (`fix/open-issues`, commit `fae01dc`).
  - **Estimate** (`estimate`): planner-side analytical or numerical calculation.
  - **Placeholder** (`placeholder`): provisional model or value derived from one (for example, Braun-shaped SKA-LOW SEFD anchored to SKASim's 200 MHz value, or SKA-MID Bands 3–4).
  - **Full simulation needed** (`full_sim_needed`): quantity that requires running OSKAR/SKASim (for example, OSKAR telescope-model noise when `rms=true`).

---

## 1. Run resolution and SKASim rules

**What it computes.** Validates a SKASim JSON configuration, resolves the spectral grid, time sampling, track hour angles, per-pass image geometry, simulation field, station SEFDs, and sky-model checks without invoking OSKAR or WSClean.

**Code.** `skasim_adapter.py::resolve_run`, `resolve_grid`, `channel_frequencies`, `resolve_image_geometry`, `GaussianStationBeam`, `flags.py::parse_extra`, `registry.py::get_array`, `models/loaders.py::validate_models`.

### Spectral grid (`SKASim rule`)

Given any two of total bandwidth `B`, channel count `n`, and channel width `df` (all positive; `B` and `df` in MHz):

| Missing input | Resolution rule |
| --- | --- |
| None (all three given) | Must satisfy `|B − n · df| ≤ 1e-6 MHz`, else error. |
| All three missing | Defaults: `B = 100.0 MHz`, `n = 8`, `df = 12.5 MHz`. |
| `B` | `B = n · df` |
| `df` | `df = B / n` |
| `n` | `n = max(1, round_half_even(B / df))`, then adjust `B = n · df`. |

Limits: `1 ≤ n ≤ 65,536`, lower band edge `ν_center − B / 2 > 0 MHz`.

Channel centres in OSKAR order (`0 ≤ k < n`):

```text
f_k = ν_center + (k − n / 2 + 1/2) · df
```

The mean of `f_k` equals `ν_center` (matching SKASim `1294878`). Passing `legacy_half_channel_offset=True` omits the `+1/2` shift for PoC v2.1 parity (`f_k` shifted down by `df / 2`).

### Time sampling and track (`SKASim rule` / `Estimate`)

- **Dump count.** For observation duration `T` (integer seconds, `1 ≤ T ≤ 30 × 86,400 s`) and correlator dump time `τ`:
  ```text
  N_t = max(1, floor(T / τ))
  ```
  with hard cap `N_t ≤ 1,000,000`, giving effective OSKAR integration interval `τ_eff = T / N_t` (`estimate/smearing.py::effective_dump_time_s`). The planner defaults to `τ = 8.0 s` (`DUMP_TIME_S`, configurable via `dump_time_s`). The planner emits an info check (`custom_dump_time`) when `τ` is outside `[7.5, 8.5] s` and a warning (`short_observation`) when `T < τ`.
- **Track hour angles.** With sidereal day `T_sid = 86,164.0905 s`, the hour-angle sweep is `ΔH_track = 2π · T / T_sid` rad:
  - `centred` (planner default, `Estimate`): `H_start = −ΔH_track / 2`, `H_end = +ΔH_track / 2`. (Note: `export.py::build_summary_dict` and `render_summary_markdown` currently tag the combined `observation` / `Integration` summary row as `SKASim rule` regardless of `track_mode`.)
  - `skasim_culmination_start` (`SKASim rule`): `H_start = 0`, `H_end = ΔH_track`.
  - `explicit_start` (`SKASim rule`): when `observation.start_time` (UTC) is given, `H_start = wrap(GMST(start_time) + lon − α_ICRS, ±180°)` using astropy's packaged IERS table (`auto_download=False`, `auto_max_age=None`: no download and no age limit) without J2000→of-date precession (`~0.28°` / `68 s` HA and `~7′` Dec offset in 2025 vs TETE, matching SKASim/OSKAR's un-precessed interferometer coordinates).
- **Elevation limit (`Estimate`).** With `min_el_deg = el_min` (default `15°`, `DEFAULT_MIN_ELEVATION_DEG`), the target is up for `|H| ≤ H₀` modulo `2π`, `cos H₀ = (sin el_min − sin φ sin δ₀) / (cos φ cos δ₀)` (`≤ −1`: always up; `≥ 1`: never). `up_hour_angle_segments` intersects `[H_start, H_end]` with these arcs (one segment for centred tracks up to a sidereal day, more for culmination or explicit starts and multi-day tracks). Derived quantities (`ResolvedRun`): `up_sweep_rad = Σ ΔH_s`, `on_source_time_s = T · up_sweep_rad / ΔH_track`, `up_dump_indices` (full-track dumps whose centres `H_start + (k + 1/2) · ΔH_track / N_t` lie in a segment) and `n_timesteps_up`. `N_t` itself is unchanged (SKASim simulates and writes every dump). Checks: `low_elevation` (warning, part of the track below the limit, with the on-source time and the longest up-time per day), `skasim_low_elevation_dumps` (`SKASim runtime` warning: SKASim's own track, culmination start when `start_time` is absent, dips below the limit and is not flagged), `never_rises` / `track_below_min_elevation` (errors; every estimate raises `ValueError` via `ResolvedRun.check_track`).

### Image geometry (`SKASim rule`)

Resolved independently per imaging pass from `(fov_deg, pixels, cell_size_arcsec)` using the longest active physical baseline `B_max` (m) and registry dish diameter `D` (m) at `ν_center`:

- Diffraction field: `F_diff = degrees(1.25 · λ / D)`.
- Reference beam: `θ_ref = degrees(λ / B_max) · 3600` (arcsec).
- Power-of-two helper `derive_px(r)`: smallest power of two `≥ max(64, ceil(r))`; raises an error if `> 16,384`.

| Provided inputs | Resolution rule |
| --- | --- |
| All three | Must satisfy `fov ≈ px · cell / 3600` within `1e-6` relative tolerance. |
| None (legacy) | `fov = F_diff`, `px = 512`, `cell = fov · 3600 / 512` (warning). |
| `px` + `cell` | `fov = px · cell / 3600`. |
| `fov` + `px` | `cell = fov · 3600 / px`. |
| `fov` + `cell` | `px = derive_px(fov · 3600 / cell)`, then `fov = px · cell / 3600`. |
| `fov` only | Target 5 pixels per `θ_ref`: `px = derive_px(fov · 3600 / (θ_ref / 5))`, clamped to `16,384` with warning; `cell = fov · 3600 / px`. |
| `px` only | `fov = F_diff`, `cell = fov · 3600 / px`. |
| `cell` only | `px = derive_px(F_diff · 3600 / cell)`, `fov = px · cell / 3600`. |

Warnings are emitted when `θ_ref / cell < 3` (under-sampled) or `> 10` (over-sampled).

### Station filtering and WSClean flags (`SKASim rule` / `Estimate`)

- **Flagged and band-excluded stations.** User-flagged stations (`flagged_stations`, `Estimate`) and SKA-MID MeerKAT stations in Bands 3, 4, 5a, or 5b (`band_excluded_stations`, where MeerKAT has no receiver) are removed from `run.array` via `registry.py::filter_array` before geometry, UV, PSF, and primary-beam calculations. At least two stations must remain.
- **WSClean flags (`flags.py::parse_extra`, `flags.py::extra_checks`, `skasim_adapter.py::resolve_run`).** The estimates follow the command SKASim runs. SKASim adds `-weight briggs <robust>`, `-size`, `-scale`, `-niter`, `-name`, `-channels-out`, `-mgain`, `-auto-threshold`, and `-auto-mask` after `wsclean_command`, and WSClean uses the last value, so these flags have no effect inside `wsclean_command` (`managed_wsclean_flag`). In the planner's extra flags, `-weight briggs <R>` (any finite `R`), `-niter`, and `-channels-out` are exported as the pass's fields. Any other `-weight` cannot reach WSClean: the pass's `robust` applies (`unsupported_wsclean_weight`). `tests/test_skasim_parity.py` compares this with SKASim's own `build_wsclean_argv`. Any other flag is passed to WSClean and listed in `wsclean_flags_not_in_estimates`, except those that change neither beam, noise, nor CLEAN depth. Supported planner flags are `-taper-gaussian`, `-minuv-l`, `-maxuv-l`, `-beam-size`, `-pol`, `-gain`, `-threshold`, `-mgain`, `-auto-threshold`, `-auto-mask`, `-padding`, `-j`, `-multiscale`, and `-multiscale-scales`. When a flag appears more than once, the last occurrence wins. Absent WSClean defaults reported by `wsclean_defaults` (`SKASim rule`) are `-local-rms`, `-auto-threshold 0.3`, `-auto-mask 3.0`, `-multiscale` (continuum only; disabled in `cube` mode), and `-join-channels` (disabled in `cube` mode or when `spectral_mode="continuum"` with `channels_out=None`; note that when `spectral_mode="auto"` resolves to `continuum` with `channels_out=None`, `skasim_adapter.py` does not clear `join_channels`, so `wsclean_defaults` still lists `-join-channels`). `SKASIM_WSCLEAN_MGAIN = 0.8` is recorded as a constant in `skasim_adapter.py` to match SKASim's `build_wsclean_argv`, but is neither reported in `wsclean_defaults` nor consumed by `estimate/residuals.py::clean_settings`.
- **Sky-model checks (`models/loaders.py::validate_models`).** Spectral cubes must overlap the observing band (`cube_outside_band`, an error as in SKASim); a cube that extends beyond it by more than `1%` of `B` gives a warning; non-`TOPOCENT` spectral frames emit `cube_specsys_topocentric` because no Doppler conversion is applied; non-Stokes-I image/cube headers are rejected; image corners must project within `90°` of the phase centre.

---

## 2. Geometry and UV sampling

**What it computes.** Equatorial baseline vectors, Earth-rotation `(u, v, w)` coordinates, sky projections, and representative frequency/time sample sets.

**Provenance.** `Estimate`.

**Code.** `estimate/uv.py::enu_to_xyz`, `baseline_vectors`, `baseline_vectors_ordered`, `uv_subband_freqs`, `density_subband_freqs`, `dump_count`, `uvw`, `uv_chunks`, `compute_uv_samples`; `estimate/projection.py::off_deg`, `lm_to_radec`, `wcs_pixel_to_icrs_deg`, `wcs_icrs_deg_to_pixel`.

### Coordinate transforms

Station positions are local East, North, Up `(E, N, U)` in metres relative to the array centre at site latitude `φ` (rad). Conversion to equatorial `(X, Y, Z)` (m):

```text
X = −sin(φ) · N + cos(φ) · U
Y = E
Z =  cos(φ) · N + sin(φ) · U
```

Unique baselines are `b = r_j − r_i` for station indices `0 ≤ i < j < N_stat` (`N_b = N_stat (N_stat − 1) / 2`). At hour angle `H` and phase-centre declination `δ₀`, the projected baseline in wavelengths is:

```text
u = ( sin(H) · X + cos(H) · Y ) / λ
v = (−sin(δ₀) · cos(H) · X + sin(δ₀) · sin(H) · Y + cos(δ₀) · Z ) / λ
w = ( cos(δ₀) · cos(H) · X − cos(δ₀) · sin(H) · Y + sin(δ₀) · Z ) / λ
```

Hermitian conjugate visibilities sit at `(−u, −v)`. All imaging previews are coplanar (`w = 0`).

For a sky position `(α, δ)` with `Δα = α − α₀`, SIN direction cosines (radians) on the front hemisphere (`sin(δ) sin(δ₀) + cos(δ) cos(δ₀) cos(Δα) > 0`) are:

```text
l = cos(δ) · sin(Δα)
m = sin(δ) · cos(δ₀) − cos(δ) · sin(δ₀) · cos(Δα)
```

FITS and CASA input models use full astropy WCS transforms (`wcs_pixel_to_icrs_deg`, `wcs_icrs_deg_to_pixel`, supporting SIN, TAN, CAR, and non-ICRS frames via `.icrs`).

### Frequency and time sampling

- **UV sub-bands (`uv_subband_freqs`, `density_subband_freqs`).** If `B / ν_center ≤ 0.02`, `uv_subband_freqs` uses `n_f = 1` at the mean channel frequency `ν̄`; otherwise `n_f = min(5, n)` sub-band centres:
  ```text
  ν_k = ν̄ + ((k + 1/2) / n_f − 1/2) · B,   0 ≤ k < n_f
  ```
  For Briggs density gridding (`density_subband_freqs`, stored on `DensityGrid.frequencies_mhz` and reused by `psf.py`, `smearing.py`, and `calerrors.py`), narrowband (`B / ν_center ≤ 0.02`) short snapshots with hour-angle sweep `< 0.05 rad` (`T ≲ 686 s`) expand to `n_f = min(5, n)` sub-bands when `n > 1` so multi-channel tracks do not collapse into a single radial UV ring in the density grid.
- **Time sampling (`dump_count`, `uv_chunks`, `ResolvedRun.sample_hour_angles`).** The `n_t` time samples are spread uniformly over the time above the elevation limit: sample `t` sits at fraction `(t + 1/2) / n_t` of the concatenated up-segments. When the whole track is above the limit this is exactly `H_t = H_start + (t + 1/2) · (H_end − H_start) / n_t` for `0 ≤ t < n_t`. Samples are streamed in memory-bounded chunks. Below, `N_up = n_timesteps_up` (`= N_t` when the track stays above the limit):
  - **Adaptive mode (`exact=False`, default):** uses all `N_up` dumps whenever `N_up · N_b · n_f ≤ 2.5 × 10⁷`; otherwise thins to `n_t = max(1, min(N_up, floor(budget / (N_b · n_f))))` with `budget = 1.6 × 10⁷` for the density grid and `3.0 × 10⁶` for the PSF and plain preview grids.
  - **Exact mode (`exact=True`):** uses every physical dump above the limit, `n_t = N_up`, raising `ValueError` if `N_up · N_b · n_f > 2.5 × 10⁹`.
  - **Display UV sample (`compute_uv_samples`):** caps `n_f ≤ floor(1.2 × 10⁶ / (8 N_b))` and `n_t ≤ min(96, N_up, floor(1.2 × 10⁶ / (N_b n_f)))` for plots, LAS/shadowing histograms, and initial `u_max`.
  - The density-grid sub-band rule above uses the up hour-angle sweep `up_sweep_rad` for the `0.05 rad` snapshot test; residual sidelobe sampling (`sidelobe_sampling`) uses it for its anti-grating time step; calibration-error steps average the gains of their own up-dumps on the full-track dump clock.

---

## 3. Sensitivity and weighting

**What it computes.** Natural Stokes-I thermal noise, Briggs/natural/uniform imaging weights, Gaussian UV taper, UV range cuts, and the weighting noise penalty.

**Provenance.** Radiometer equation and weighting penalty: `Estimate` (inherits `Placeholder` when driven by a placeholder SEFD, `SKASim rule` when noise is disabled, `Full simulation needed` when `rms=true`). Bundled SKASim SEFD tables: `SKASim rule`; SKA-LOW `braun2019_anchored` and SKA-MID Bands 3–4: `Placeholder`.

**Code.** `registry.py::station_sefds`, `pick_band`; `estimate/sensitivity.py::sigma_natural_jy`, `weighted_rms`, `effective_cube_channels`, `output_channel_frequencies_mhz`, `range_rms_jy`, `range_channel_rms_jy`, `range_slab_rms_jy`, `brightness_temp_k`, `solve_time_for_rms`; `estimate/weighting.py::visibility_natural_weights`, `compute_density_grid`, `compute_weights`; `estimate/__init__.py::_sensitivity`.

### Thermal noise and SEFD models

- **Radiometer equation (`sigma_natural_jy`).** For Stokes I, natural continuum RMS in Jy/beam is:
  ```text
  σ_nat = 1 / ( 2 · η_c · sqrt( T · B_Hz · Σ_{i < j} 1 / (SEFD_i · SEFD_j) ) )
  ```
  where `η_c` is the correlator efficiency (default `0.88` for SKASim parity), `T` is the on-source integration time (s): the track time above the minimum elevation (`ResolvedRun.on_source_time_s`, equal to `observation_time_s` when the track stays up), `B_Hz = B · 10⁶` Hz, and `SEFD_i` is station `i`'s system equivalent flux density (Jy).
- **Weighted continuum and channel RMS (`weighted_rms`, `effective_cube_channels`, `output_channel_frequencies_mhz`, `_sensitivity`).**
  ```text
  σ_cont = σ_nat · F_wt
  σ_chan = σ_cont · sqrt(n_out)
  ```
  where `F_wt` is the weighting penalty below and `n_out = clamp(channels_out, 1, n)` for WSClean `cube` passes with explicit `channels_out < n` (otherwise `n_out = n`). When `n_out < n`, WSClean bins MS channels `k · n // n_out .. (k + 1) · n // n_out − 1` into `n_out` output slabs of width `df_out = B / n_out` centred at `ν̄ + ((k + 1/2) / n_out − 1/2) · B`; `n_out` and `df_out` are used consistently across channel RMS, solve-time, cube `model_detectability`, 2-D channel previews (including CLEAN residuals and calibration errors), 3-D FITS cubes, API metadata (`n_output_channels`, `output_channel_width_mhz`), and UI channel selectors, while bandwidth smearing retains the native MS channel width `df`. For SKA-LOW with `low_model="braun2019_anchored"` (the only model with `sefd.formula` populated; `registry.py::station_sefds`), `σ_chan` is recomputed at `ν_center` (or at slab centre `f_k` when `channel` is given) using that slab's SEFD and width `df_out · 10⁶` Hz (`estimate/__init__.py::_sensitivity`). Both `skasim_flat` and `poc_v21` scale `σ_chan = σ_cont · sqrt(n_out)` from the band-centre SEFD.
- **OSKAR noise ramp (`range_rms_jy`, `range_channel_rms_jy`, `range_slab_rms_jy`).** Matching OSKAR's discrete channel ramp `r_j = a + j · (b − a) / n` (`0 ≤ j < n`, where `a = noise_rms_start`, `b = noise_rms_end` in Jy per visibility):
  ```text
  σ_nat,j = r_j / sqrt( 2 · N_b · N_t )
  σ_nat   = sqrt( (1 / n) · Σ_{j=0}^{n−1} r_j² / (2 · N_b · N_t · n) )
  ```
  with `N_t = n_timesteps_up`, the dumps above the minimum elevation.
  Single-channel estimates (`_sensitivity(..., channel=k)`) and 3-D FITS cube exports average `r_j²` in quadrature across the MS channels in output slab `k` (`range_slab_rms_jy`, reducing to `σ_nat,j` when `n_out = n`); channel RMS without a selected channel reports the RMS-mean `σ_cont · √n_out`.
- **Brightness temperature (`brightness_temp_k`) and time solver (`solve_time_for_rms`).**
  ```text
  Ω_b = π · θ_maj · θ_min / (4 ln 2)   [rad²]
  ΔT_b = σ · 10⁻²⁶ · λ² / (2 · k_B · Ω_b)   [K],   k_B = 1.380649 × 10⁻²³ J/K
  T_new = clip( T · (σ / σ_target)², 1 s, 30 d )
  ```
  `ΔT_b` uses `σ_chan` in `cube` mode and `σ_cont` in `continuum` mode. `T` and `T_new` are on-source times; `/api/solve-time` repeats the step with the weighting of the new track until the rms is within 0.5% of the target (at most 5 times) and returns the shortest track with the run's start rule whose time above the limit reaches `T_new` (`skasim_adapter.py::observation_time_for_on_source`, bisection, capped at 30 d), plus `on_source_time_s`.

#### Station SEFD sources (`registry.py::station_sefds`)

| Telescope / band | SEFD value (Jy) | Provenance | Notes |
| --- | --- | --- | --- |
| SKA-MID Band 1 (350–1050 MHz) | SKA 538.2269; MeerKAT 618.9414 | `SKASim rule` | Bundled SKASim AA* table. |
| SKA-MID Band 2 (950–1760 MHz) | SKA 303.8493; MeerKAT 461.2323 | `SKASim rule` | Bundled SKASim AA* table. |
| SKA-MID Bands 3, 4 (1650–5180 MHz) | SKA 350 | `Placeholder` | MeerKAT excluded from active array. |
| SKA-MID Band 5a (4600–8500 MHz) | SKA 309.2263 | `SKASim rule` | MeerKAT excluded from active array (`1e12 Jy` sentinel in SKASim table; warns with `oskar-dirty`). |
| SKA-MID Band 5b (8300–15400 MHz) | SKA 401.38 | `SKASim rule` | Same as Band 5a. |
| SKA-LOW `braun2019_anchored` (default) | Braun et al. (2019) Table 9 (`S_B = 2 k_B · 10²⁶ / (A_eff / T_sys)`), log–log interpolated, scaled by `5283.2201 / S_B(200 MHz) ≈ 2.34` | `Placeholder` | Continuum uses exact piecewise power-law inverse-variance mean `S_eff = <S(ν)⁻²>⁻¹/²` over `[max(50, ν_lo), min(350, ν_hi)]` MHz. |
| SKA-LOW `skasim_flat` | 5283.2201 (flat across 50–350 MHz) | `SKASim rule` | Matches the SKASim bundled 200 MHz table. |
| SKA-LOW `poc_v21` | `5283.2201 · [T_sys(λ)/A_e(λ)] / [T_sys(λ_200)/A_e(λ_200)]` | `Placeholder` | Legacy PoC v2.1 formula (`T_sys = 40 + 60 λ^2.55 K`, `A_e = min(256 λ²/3, π · 19²) m²`). |
| MeerKAT, VLA, e-MERLIN | Bundled SKASim L-band tables (`e-MERLIN`: `[350, 175, 400, 450, 400, 40, 400]`) | `SKASim rule` (L-band) / `Placeholder` (outside L-band) | Custom user `sefd_file` overrides when present. |
| LOFAR, ATCA, ALMA, CARMA, SMA | None bundled | — | Enabling `noise_injection` requires a `sefd_file` (`NoiseInjectionConfig` rejects `sefd_file=None`). When `allow_external_paths=True` (Python CLI or library, and verified direct loopback HTTP requests to `skasim-planner serve` without `--disable-local-paths`), a missing local `sefd_file` emits error `missing_sefd_file`; when `allow_external_paths=False` (non-loopback or forwarded HTTP requests, `--disable-local-paths`, or a default `create_app()`), the path is left unchecked (info `external_paths_unchecked`, `run.sefd = None`). In both cases `estimate_observation` raises `ValueError` (HTTP 422) unless a readable local `sefd_file` was loaded. |

In SKA-MID band overlap regions (`pick_band`), bands with a SKASim SEFD table take precedence, then the nearest band centre. For every telescope, an observed band that does not fit in one receiver band (`registry.py::BANDS`) emits warning `receiver_band_straddle`, and one outside all bands `outside_receiver_bands`. When `noise_injection.enabled` is true and `noise_injection.sefd_file` names a bundled SKASim table whose station count matches the raw array (`skasim_adapter.py::_resolve_sefds`), the planner loads that table directly even if it mismatches the observing band (matching SKASim `inject_noise` while still emitting `sefd_band_mismatch`), falling through to `station_sefds` when the table matches the resolved band (preserving per-dish SEFD notes and the SKA-LOW `braun2019_anchored` model).

### Visibility density, Briggs weighting, and taper (`estimate/weighting.py`)

- **Natural per-baseline weight (`visibility_natural_weights`).** When `noise_injection.enabled` is true on WSClean passes, `w_b = [1 / (SEFD_i · SEFD_j)] / max(w)`; otherwise `w_b = 1`. For `imager == "oskar-dirty"`, Karabo's `OskarDirtyImager` forms an unweighted visibility sum, so `compute_density_grid` sets `w_b = 1` for imaging (affecting PSF, effective primary beam, LAS, dropped fraction, shadowing, and UV histograms) while tracking per-baseline thermal noise variance `noise_var = 1 / w_inv_var ∝ SEFD_i · SEFD_j` (`DensityGrid.var_grid`, `total_inv_var_weight`) when `noise_injection.enabled` is true on heterogeneous arrays.
- **UV density grid (`compute_density_grid`).** With image cell `Δ` (rad), the image Nyquist limit is `u_lim = 1 / (2 Δ)`. This grid stores the gains that previews and smearing read; the gains themselves are computed on the finer grid described next. Grid dimension `N_d` starts at `min(N_img, 2048)`. When adaptive time thinning is active (`n_t < N_t`), `N_d` is reduced to `min(N_d, max(128, floor(3 · u_lim / step_u)))` where `step_u = u_max · |H_end − H_start| / n_t`, then made even (`≥ 2`). The effective super-weight is `N_img / N_d`, and cell width is `du = 2 u_lim / N_d`.
  - Samples are mapped to integer cell `(x, y) = floor(u / du + N_d/2 + 0.5)`. Samples outside `1 ≤ x, y < N_d` are dropped and their raw weight fraction is reported (`dropped_fraction`). `compute_density_grid` also computes `effective_dropped_fraction` after applying any WSClean Gaussian taper and `-minuv-l`/`-maxuv-l` cuts, and `estimate_observation` emits warning `nyquist_dropped_visibilities` when `effective_dropped_fraction > 5%`.
  - All samples inside image Nyquist `u_lim` are gridded before Briggs `FinishGridding()` (matching WSClean `ImageWeights`), and `-minuv-l` (`√(u² + v²) < u_min`) / `-maxuv-l` (`> u_max`) cuts are applied afterwards to the finished weight grid `gain` (keeping `briggs_gain` uncut for off-sub-band rescaling, while `total_weight` counts all visibilities so `F_wt` captures both UV-cut and Nyquist-drop SNR loss).
  - Hermitian conjugates `(−u, −v)` are added to the density grid.
- **WSClean's weight grid (`_fine_density`, `_fine_gains`).** Briggs gains depend on how many visibilities share a cell, so they are computed on the grid of WSClean's `ImageWeights`: width `N_w = ceil(N_img · padding)`, rounded up to a multiple of 4 (default padding 1.2), cell `1 / (N_w Δ)`, upper half-plane, all channels of a continuum pass. Cube passes use the channels of one output image, moved to the band centre (`_reference_channel`).
  - After the Briggs formula below, WSClean's default rank filter limits each gain to 3 times the mean gain of the occupied cells in a window of 16 × 16 cells (`_rank_filter`, summed in blocks of 4 or 8 cells). Taper and uv cuts follow.
  - `F_wt` is computed on this grid. `DensityGrid` cells store the visibility-weighted mean gain of the fine cells inside them; a cell that no channel reaches takes the mean gain of the image.
  - The beam is the transform of the weighted fine cells (`Weights.beam_cells`), divided by the `sinc` of the cell. A beam image wider than the padded image uses the uv tracks instead.
- **Briggs weighting and Gaussian taper (`compute_weights`).** Over occupied cells with natural weight sum `W` (for `imager == "wsclean"`, with `R` from `-weight briggs <R>` in the extra flags or from `block.robust`):
  ```text
  natural (R ≥ 5):          g_weight = 1
  uniform (R ≤ −150):       g_weight = 1 / W
  Briggs (any other R):     f² = (5 · 10⁻ᴿ)² · (Σ W) / (Σ W²)
                            g_weight = 1 / (1 + W · f²)
  g_taper(u, v) = exp( −(π · θ_taper)² · (u² + v²) / (4 ln 2) )
  g = g_weight · g_taper
  ```
  where `R` is the Briggs robust parameter. Any finite value applies; `R ≥ 5` is computed as natural (`g_weight = 1`) and `R ≤ −150` as uniform (`g_weight = 1 / W`). `θ_taper` is the `-taper-gaussian` image-plane FWHM in radians. `oskar-dirty` always uses `g = 1` (natural weighting, no taper).
- **Weighting penalty:**
  ```text
  F_wt = sqrt( max(Σ W, W_total) · Σ (W · g²) ) / Σ (W · g)       (WSClean / homogeneous)
  F_wt = sqrt( W_inv_var,all · Σ_kept (noise_var) ) / N_kept      (heterogeneous oskar-dirty)
  ```
  where `W_total` (`DensityGrid.total_weight`) includes all natural visibility weight (including Hermitian conjugates, UV-cut samples, and Nyquist-dropped samples beyond `u_lim`), preserving the `1 / √(1 − f_drop)` noise penalty when visibilities exceed pixel Nyquist. On heterogeneous `oskar-dirty` passes, `W_inv_var,all` (`DensityGrid.total_inv_var_weight`) sums inverse-variance weights across all visibilities and `Σ_kept noise_var` sums per-baseline variance `1 / w_inv_var` over kept cells, reducing to the Cauchy–Schwarz inflation factor `√(⟨SEFD_i SEFD_j⟩ ⟨1 / (SEFD_i SEFD_j)⟩)` at zero drop. Each visibility sample carries imaging weight `w_img = w_b · g` and noise power weight `w_noise = w_b · g²` (or `w_img = 1`, `w_noise = noise_var` for heterogeneous `oskar-dirty`).
- **Sub-band shares and pass weights.** Each sub-band `k`'s imaging-weight share is `s_k = Σ_{cells in k} W_k · g / Σ_all`. Per-baseline and per-time imaging weight sums (`sample_baseline_weights`, `sample_time_weights`) are accumulated on `uv` (falling back to the density-grid stream if UV cuts exclude all display samples) and passed to the effective primary beam.

---

## 4. Point-spread function (PSF)

**What it computes.** Synthesised dirty beam image on a `512²` grid, fitted main-lobe ellipse `(θ_maj, θ_min, PA)`, highest sidelobe, principal-axis cuts, and an optional band-limited resampled display patch.

**Provenance.** `Estimate`.

**Code.** `estimate/psf.py::VisibilityGrid`, `gridding_response`, `grid_visibilities`, `compute_psf`, `_measure_psf`, `_measure_psf_unaliased`, `channel_psf_axes`, `channel_psf_table`, `display_psf_patch`.

### Gridding and deapodization (`VisibilityGrid`, `grid_visibilities`)

A dedicated visibility pass grids imaging weights `w_img = w_b · g` onto an `N × N` Hermitian UV grid (default `N = 512` for PSF; budget `3.0 × 10⁶` samples in adaptive mode, all dumps in exact mode):

- **Kaiser–Bessel anti-aliasing (default, `gridding="kaiser_bessel"`).** Uses a 4-cell (`W = 4`) Kaiser–Bessel kernel with shape parameter `β = 8.6` evaluated via polyphase accumulation on an oversampled `(N · s) × (N · s)` grid, with `s = max(2, min(8, 4096 // N))` (`s = 8` at `N = 512`; `s = 2` at `N ≥ 2048`). Each fractional phase is normalised to unit sum. After the 2-D FFT, the image is divided by the separable analytical kernel Fourier transform (`gridding_response`):
  ```text
  z² = β² − (π · W · k)²,   z = sqrt(|z²|)
  C(k) = (β / sinh β) · { sinh(z) / z  if z² ≥ 0 ;  sin(z) / z  if z² < 0 }
  ```
  with `k ∈ [−0.5, 0.5)` in cycles per grid cell (evaluated in code via `np.sinc(z / np.pi) = sin(z) / z` for `z² < 0`).
- **Nearest-cell mode (`gridding="nearest"`).** Sets `s = 1` and `C(k) = 1` (retained for PoC v2.1 parity).

### Adaptive cell size and half-power ellipse fit (`compute_psf`, `_measure_psf`)

1. **Cell size and unaliased fallback.** Scale `u_max` from the display sample to the highest channel (or gain-table) frequency; clip by `-maxuv-l` and by `2.2 / θ_taper` when tapered; set `cell = max(1 / (2.2 · u_max), θ_taper / 48)`. If active weighted cells span `< u_max / 2`, widen `cell` by powers of two (while keeping all active baselines below grid Nyquist). If any of the 12 azimuths fails to cross `0.5` inside `N/4` cells or if `2.5 · θ_maj > N/4` (e.g., highly elongated E–W fan beams), do **not** double `cell` with `clip=False` (which aliases long baselines modulo Nyquist); instead fall back to `_measure_psf_unaliased`, which measures the 12-azimuth half-power crossings and principal-axis cuts via unaliased 1-D cosine projections (direct for `≤ 100k` visibilities, 2048-bin per-angle projection above that), guards `q ≥ 0.99 · a` against catastrophic cancellation in `a − q`, and builds the display PSF with `clip=True` (widening `cell` only while the minor axis stays Nyquist-sampled, falling back to `cell_init` if clipped mass drops below `20%`).
2. **Half-power contour.** Normalise the central peak to `1.0` (dividing by total weight `Σ w_img` and `C(0)²`). Along 12 position angles `PA_m = 15° · m` (`0° ≤ PA_m ≤ 165°`, north through east), march outward on the bilinearly interpolated PSF in quarter-cell steps to bracket the **first** crossing of `0.5`, then refine with 9 bisection steps using a direct cosine sum over the occupied half-plane UV cells divided by `C(r sin PA / N) · C(r cos PA / N)`.
3. **Ellipse fit.** Fit `1 / r(PA)² = a + b cos(2 PA) + c sin(2 PA)` by discrete Fourier projection over the 12 angles. With `q = √(b² + c²)`:
   ```text
   θ_maj = 2 / √(a − q),   θ_min = 2 / √(a + q)
   PA = (atan2(c, b) + π) / 2   mapped to (−90°, +90°], north through east
   ```
   If `q ≥ a` (non-elliptical contour on sparse arrays), measure `θ_maj` and `θ_min` directly by finding the first `0.5` crossings along the fitted principal directions.
4. **Sidelobe and cuts.** The highest sidelobe is `max(PSF)` for pixels with `r > 1.5 · θ_maj` and `max(|Δx|, |Δy|) ≤ floor(0.75 · N / 2)` (`±192` pixels on the `512²` grid). Major and minor cuts run to `min(2.5 · θ_maj, N/2 − 2)` (61 points), using the direct cosine sum when `θ_maj < 10` cells. `display_psf_patch` resamples the central crop to `~12` pixels across `θ_min` (up to `256²`) by exact band-limited Fourier evaluation.

---

## 5. Primary beam

**What it computes.** Per-station Stokes-I power and signed voltage patterns, heterogeneous baseline beams `P_ij`, imaging-weighted effective array beams `P_eff`, planar aperture-array foreshortening, SKASim parity beams, and PB-corrected images/noise maps.

**Provenance.** Physical mode (planner default): `Estimate` (`Placeholder` for unknown custom `.tm` arrays using the generic `1.13 λ/D` cosine-taper fallback). SKASim parity mode: `SKASim rule`.

**Code.** `estimate/primary_beam.py::bessel_j1`, `cosine_taper_voltage`, `airy_voltage`, `StationBeam`, `baseline_power`, `baseline_class_weights`, `EffectivePrimaryBeam`, `resolve_primary_beam`, `pb_correct`, `pb_noise_map`; data in `data/primary_beams.json`; parity Gaussian in `skasim_adapter.py::GaussianStationBeam`.

### Normalised shapes and station models

For angular distance `θ` (rad) from the pointing centre (`θ = arcsin(√(l² + m²))` on a SIN grid, zero outside `|θ| ≤ π/2`), define `t = θ / FWHM(ν)` where `FWHM(ν) = c_FWHM · (λ / D)` uses the station type's physical diameter `D` (not the single registry `dish_diameter_m`):

| Shape | Signed voltage `V(t)` | Power `P(t)` | `r(0.1) / FWHM` | 1st null / FWHM | 1st sidelobe |
| --- | --- | --- | ---: | ---: | ---: |
| `gaussian` | `exp(−2 ln 2 · t²)` | `exp(−4 ln 2 · t²)` | 0.9113 | — | — |
| `cosine_taper` | `cos(π a t) / (1 − 4 a² t²) = (π/4) · sinc(a|t| − 1/2) / (a|t| + 1/2)`, `a = 1.1889647809` | `V(t)²` | 0.8573 | 1.2616 | −23.0 dB |
| `airy` | `2 J₁(x) / x`, `x = 2 · 1.6163399483 · t` (`J₁` via Abramowitz & Stegun 9.4.4/9.4.6, max error `3.5 × 10⁻⁸`) | `V(t)²` | 0.8449 | 1.1853 | −17.6 dB |

The cosine-taper form is the Mauch et al. (2020) / `katbeam` illumination pattern; the unbranched `sinc` identity removes the `a|t| = 1/2` removable singularity to machine precision (`1.1 × 10⁻¹⁶`).

#### Packaged physical station models (`data/primary_beams.json`)

| Telescope / station type | `D` (m) | Model & width law | Valid range (MHz) | Citations |
| --- | ---: | --- | --- | --- |
| SKA-MID `SKA15` | 15.0 | `cosine_taper`, log-`ν` table from FEKO (`1.089–1.129 λ/D` across 365–12,179 MHz, clamped outside) | 350–15,400 | RASCIL FEKO patterns; SKA-TEL-SKO-0000645; Braun et al. (2019) |
| MeerKAT / SKA-MID `MeerKAT13.5` | 13.5 | `cosine_taper`, per-band Stokes-I FWHM tables (UHF `≤1050`, L `1050–1731`, S `>1731` MHz; `1.12–1.32 λ/D`) | 544–3,500 | Mauch et al. (2020, ApJ 888, 61); SARAO `katbeam` JimBeam (BSD-3-Clause) |
| SKA-LOW `LOW38` | 38.0 (`D_eff = 38.3`) | Planar `airy` (`1.02899 λ / 38.3 m = 1.0209 λ / 38 m`, fitting as-built zenith `1.019–1.025 λ / 38 m`) | 50–350 | `ska-low-tmdata` as-built layouts; `ska-sdp-func-python` |
| LOFAR HBA Dutch / Remote* / Intl | 30.75 / 41.05* / 56.5 | Planar `airy`, `1.02 λ/D` | 110–250 | van Haarlem et al. (2013, A&A 556, A2); Shimwell et al. (2017); Morabito et al. (2025) |
| LOFAR LBA Outer / Inner* / Intl | 81.34 / 32.25* / 65.0 | Planar `airy`, `1.10 λ/D` (auto-selected when `ν < 100 MHz`) | 10–90 | van Haarlem et al. (2013) |
| VLA `VLA25` | 25.0 | Perley even polynomial `P(x) = Σ_k A_k x^(2k)` (`x = r_arcmin · ν_GHz`), 236 rows (nearest row in band), clipped at `r_clip` (`P = 0` beyond); 4-band (`<150 MHz`): Gaussian `11.9°` at 74 MHz | 54–86 (4-band); 9 non-contiguous P–Q bands across 224–50,000 (gaps: 480–1,000, 18,000–19,000, 26,000–28,000, 38,100–41,000) | Perley (2016, EVLA Memo 195); CASA `PBMath1DEVLA.cc`; Cohen et al. (2007) |
| ATCA `ATCA22` | 22.0 | Inverse even polynomial `P(x) = 1 / Σ_k c_k x^(2k)`, linearly interpolated across 7 CABB 16 cm bins; clipped below `0.06` (16 cm) / `0.03` (C–W) | 6 non-contiguous bands across 1,100–120,000 (16 cm 1,100–3,100; C 4,000–7,000; X 7,000–12,500; K 15,000–26,000; Q 30,000–50,000; W 80,000–120,000) | J. Stevens 16 cm fits; Wieringa & Kesteven (1992); MIRIAD `pb.for`; CASA `PBMath` |
| e-MERLIN Lovell / Mk2 / Cambridge / 25 m | 76.2 / 31.1 / 32.0 / 25.0 | `cosine_taper`: `1.13 / 1.13 / 1.13 / 1.09 λ/D` | 1,250–7,500 (Lovell); 1,250–25,000 (others) | e-MERLIN tech page; Muxlow et al. (2020) |
| ALMA `ALMA12` | 12.0 | `cosine_taper`, `1.13 λ/D` | 35,000–950,000 | ALMA Cycle 13 Technical Handbook §3 |
| SMA `SMA6` | 6.0 | `cosine_taper`, `1.14 λ/D` (`50.9″` at 230.9 GHz) | 219,000–231,000 | MacGregor et al. (2015, ApJ 809, 47) |
| CARMA OVRO / BIMA | 10.4 / 6.1 | `gaussian`, `121.0 / 198.0 arcmin / ν_GHz` (`1.221 / 1.172 λ/D`) | 85,000–270,000 | CARMA Memo 52 (Wright et al. 2009); MIRIAD `pb.for` |

\* For LOFAR, `resolve_primary_beam` auto-assigns stations `0–61` (all Dutch core and remote stations, matching `HBA_DUAL_INNER`) to `HBA_DUTCH_24TILE` (`30.75 m`) at `ν ≥ 100 MHz` or `LBA_OUTER` (`81.34 m`) at `ν < 100 MHz`, and stations `62–75` (`LOFAR:ilt`) to `HBA_INTL_96TILE` (`56.5 m`) or `LBA_INTL` (`65.0 m`). `HBA_REMOTE_48TILE` (`41.05 m`) and `LBA_INNER` (`32.25 m`) are defined in `data/primary_beams.json` for direct `station_beam("LOFAR", ...)` calls only and are never auto-assigned.

If any channel frequency lies outside an active station type's `valid_freq_mhz` — or inside any inter-band gap of the non-contiguous VLA or ATCA tables — `estimate_observation` emits warning `primary_beam_extrapolation`.

### Heterogeneous baseline beams and effective beam (`baseline_power`, `EffectivePrimaryBeam`)

For station types `i` and `j`, the baseline power response is the real signed voltage product:

```text
P_ij(θ, ν) = V_i(θ, ν) · V_j(θ, ν)
```

Inside the main lobe (before the first null), `V ≥ 0` so `P_ij = √(P_i P_j)`. Baselines are grouped by unordered station-type pair `c = (type_a, type_b)` and combined into the effective array primary beam:

```text
P_eff(l, m, ν) = Σ_c W_c · P_c(l, m, ν) / Σ_c W_c
```

where `W_c` is the sum of the active imaging pass's sampled visibility weights (`Weights.sample_baseline_weights`, incorporating natural SEFD weights, Briggs/uniform weighting, taper, and UV cuts). When resolved without an imaging pass (`/api/resolve`), natural SEFD weights (or uniform weights if noise injection is off) are used.

### Planar aperture arrays (`_weighted_planar_projection`, `_sin_to_theta_rad`)

For planar arrays (SKA-LOW, LOFAR), the aperture foreshortens along the elevation axis by `sin(el)`. With time-step imaging weights `w_t` on above-horizon samples (`el > 0`), the planner computes a single representative track elevation and parallactic angle `q`:

```text
el_eff = max( (Σ_t w_t · el_t) / (Σ_t w_t), 5° )
east_t = cos(φ) · sin(H_t),   north_t = sin(φ) · cos(δ₀) − cos(φ) · sin(δ₀) · cos(H_t)
q = (1/2) · atan2( Σ_t w_t · (2 · east_t · north_t), Σ_t w_t · (north_t² − east_t²) )
```

This averages the projected zenith axis modulo `180°`, down-weighting samples near zenith where `(east_t, north_t) → 0` and the beam is nearly circular. On the SIN sky grid:

```text
dl_az = l · cos(q) − m · sin(q),   dm_el = l · sin(q) + m · cos(q)
θ_eff = arcsin( sqrt( min(1, dl_az² + (dm_el · sin(el_eff))²) ) )
```

This broadens the elevation FWHM to `FWHM_el = FWHM_zenith / sin(el_eff)` while leaving `FWHM_az = FWHM_zenith` and solid-angle-equivalent mean FWHM `FWHM_zenith / √(sin(el_eff))`. Without imaging weights, 64 uniform track samples give `el_eff` and `q = 0°`.

### SKASim parity mode (`GaussianStationBeam`, `SKASim rule`)

In `"skasim"` mode, all stations share a single Gaussian voltage beam whose reference voltage FWHM at `ν_ref = ν_center` is `F = max(1.25 · λ_ref / D_registry, max_pass_fov_deg)`:

```text
F_ν = radians( min(90°, F · ν_ref / ν) )
s(ν) = sin(F_ν) / (2 · sqrt(2 ln 2))
P_1d(θ, ν) = exp( −sin²(θ) / s(ν)² )   for |θ| ≤ π/2, else 0   (GaussianStationBeam.power_response)
P_2d(l, m, ν) = exp( −(l_rad² + m_rad²) / s(ν)² )              (EffectivePrimaryBeam.power_2d, unmasked)
FWHM_power(ν) = 2 · arcsin( s(ν) · sqrt(ln 2) )
```

Note that 1-D `GaussianStationBeam.power_response(θ, ν)` masks `|θ| > π/2` to `0`, whereas 2-D `EffectivePrimaryBeam.power_2d(east, north, ν)` in `"skasim"` mode evaluates `exp(−(l_rad² + m_rad²) / s(ν)²)` for all finite `(east, north)` without checking `l_rad² + m_rad² ≤ 1` for bit-for-bit parity with legacy `estimate/smearing.py::primary_beam`. At the minimum diffraction field `F = 1.25 λ/D`, `FWHM_power ≈ 0.884 λ/D` (13–27% narrower than physical models). When any imaging pass asks for a field wider than `F_diff`, SKASim widens `F` and the planner warns (`widened_simulation_beam`).

### PB-corrected view and noise map (`pb_correct`, `pb_noise_map`)

For `restored` and `dirty` views with `pb_corrected=True`:

```text
I_pbcor(l, m) = I(l, m) / P_eff(l, m)       where P_eff(l, m) ≥ cutoff, else NaN
σ_pbcor(l, m) = σ₀ / P_eff(l, m)            where P_eff(l, m) ≥ cutoff, else NaN
```

- The division applies to the entire final plane (signal, CLEAN residuals, calibration scatter, and thermal noise).
- The cutoff comes from the Overlays PB cutoff selector (default `0.2`, matching CASA `tclean` `pblimit` and max `5×` noise amplification; `None`: no cutoff (only `P < 1e-6` is blanked)), overridden by the active pass's WSClean `-primary-beam-limit` flag when present (WSClean's own default is `0.005`). Both HTTP `PreviewRequest.pb_cutoff` (`api/schemas.py`) and Python `estimate/primary_beam.py::pb_correct` accept `[0, 1)` (blanking `P_eff < max(cutoff, 1e-6)` or non-finite values); the UI warns below `valid_down_to_power` when PB-corrected with a positive cutoff.
- For continuum views, the divisor `P_eff(l, m) = Σ_f s_f P_eff(l, m, f)` uses the preview's frequency samples and band weights (assuming a flat spectrum). Single-channel views and 3-D FITS cubes divide each channel by its own frequency's `P_eff`.
- Layer RMS, measured calibration DR, and thermal `σ` readouts remain in apparent (uncorrected) units; browser `σ` contours use local `σ(l, m) = σ₀ / P_eff(l, m)`.

---

## 6. Fourier sky preview

**What it computes.** Interactive `size × size` (`2 ≤ size ≤ 512`, API `64–512`) float32 images for `model` (intrinsic Jy/pixel), `apparent` (PB-attenuated Jy/pixel), `restored` (Jy/beam), and `dirty` (Jy/beam), plus 2-D and 3-D FITS exports.

**Provenance.** `Estimate`.

**Code.** `estimate/preview.py::spec_freqs`, `model_plane`, `_restoring_kernel`, `_wide_restoring_params`, `_convolve_restored_wide`, `white_noise`, `render_sky_preview`, `render_sky_preview_fits`, `preview_beam_profile`.

### Grid geometry and frequency evaluation

At display `size` and `zoom` (`zoom > 0`), the pixel scale is `cs = effective_fov_deg / (size · zoom)`. The view centre `(center_l_deg, center_m_deg)` snaps to the nearest multiple of `cs`: `cl = floor(center_l_deg / cs + 0.5) · cs`. Observed views (`restored`, `dirty`) evaluate convolutions on a padded grid (`N_pad = 2 · size` for plain restored, or `5 · size` on the sidelobe ladder) and crop the central `size × size`.

- **Frequencies (`spec_freqs`).** Single-channel view evaluates output channel/slab centre `f_k` (width `df_out = B / n_out` for cube passes with explicit `channels_out < n`) with weight `1`. Continuum MFS picks `n_p = min(9, n)` channel centres across the band (`idx = floor((k + 0.5) · n / n_p)`), assigning each the imaging-weight share `subband_shares` of its nearest UV sub-band divided equally among the preview frequencies mapped to that sub-band.
- **Model plane (`model_plane`, Jy/pixel).**
  - *Catalogue components* (within 30 pixels of the padded grid): evaluate Stokes `I, Q, U, V` (including Faraday rotation `2 · RM · (λ² − λ_ref²)` for `Q, U`), power-law spectrum `(ν / ν_ref)^α`, and `P_eff(l, m, ν)` (except in `model` view). Compact components (`θ_maj < 1.2` px) are bilinearly splatted; wider Gaussians are drawn analytically and normalised to conserve flux.
  - *Image and cube models* (Stokes I only): `continuum_i_alpha` uses `I · (ν / ν_ref)^α`; `casa_taylor_terms` uses `tt0 + tt1 · (ν − ν_ref) / ν_ref`; `static_stokes_maps` is frequency-independent; `spectral_cube` integrates native channels weighted by `overlap / width_hz` (for MFS continuum, integrated over one slab per UV sub-band).
  - *Flux-conserving reprojection:* When the model's smallest pixel scale exceeds `1.5 · cs` **and** the local projected step `max(|∂(x,y)/∂row|, |∂(x,y)/∂col|)` on overlapping non-seam pixels stays `≤ 1 / 1.5`, inverse bilinear interpolation is used, multiplied by the local pixel-area Jacobian `|det(∂(x,y)/∂(col,row))|` (falling back to `(cs² / pixel_area) / max(cos θ, 1e-6)` across CAR wrap seams). Otherwise, forward sub-pixel splatting is used (with `k_x × k_y ≤ 36` subdivisions when model pixels exceed `cs`, or integer block-summing when `cs ≥ 2 · max_scale`).

### Restored and dirty transfers

- **Restored view (`_restoring_kernel`, `_wide_restoring_params`, `channel_psf_axes`, `channel_psf_table`).** The restoring beam is `(θ_maj, θ_min, PA)` from the PSF (or replaced by a circular beam if `-beam-size` is set). For single-channel previews and 3-D FITS `BEAMS` tables, untapered passes scale `(θ_maj, θ_min)` linearly as `ν̄ / f_ch` with fixed PA (using exact unrounded beam axes in FITS restoring kernels); when `-taper-gaussian` is active, `channel_psf_axes` / `channel_psf_table` refits single-channel weights (`compute_channel_weights`) and PSF at band anchors (`2` endpoints for `f_hi / f_lo ≤ 1.05`, up to `7` log-spaced anchors across wider bands), interpolates `(θ_maj, θ_min)` in log space and `2 · PA` circularly, and caches the anchor table on `Weights._channel_psf_cache`. The unit-peak 2-D Gaussian is integrated over each pixel with `n_quad × n_quad` Gauss–Legendre quadrature (`n_quad = 25, 13, 5` for `min(σ_x, σ_y) < 0.25, < 0.8, ≥ 0.8` px) and normalised to beam solid angle `2π σ_maj σ_min` (pixels), so `sky ⊗ kernel` reads directly in Jy/beam. When `ceil(5.5 · max(σ_maj, σ_min)) + 1 > size / 2` (extreme zoom or large taper/fan beam), `_convolve_restored_wide` coarsens by an integer stride `s` (keeping `min(σ_maj, σ_min) / s ≥ 12` px, relaxed to `≥ 2.5` px if `n_c > 1024`), performs linear wrap-free FFT convolution, and resamples onto the `size × size` viewport via exact separable Fourier evaluation.
- **Dirty view.** Always rendered through the full-sky sidelobe ladder (`estimate/residuals.py::render_sidelobe_image`) with nothing cleaned (`split.everything = True`), regardless of the CLEAN residuals switch. Every source within `1.5` image widths of the phase centre (and `1.5` view widths of the view centre) is included, with compact sources placed analytically in Fourier space. The dirty transfer function on an `N`-pixel grid is:
  ```text
  T_dirty(k_x, k_y) = N² · (gridded_imaging_weights / Σ_all w_img) · deapod⁻¹ · sinc(k_x) · sinc(k_y)
  ```
  where `Σ_all w_img` is summed before UV clipping to the display Nyquist `1 / (2 cs)` and `sinc(k_x) · sinc(k_y)` is the pixel-box averaging response.
- **Channel gridding gain rescaling.** Because Briggs/uniform gain `g_weight` is tabulated on the density grid (`Weights.briggs_gain`) at the weights' UV sub-band frequencies, any sample gridded at a different frequency `f` evaluates image Nyquist bounds, `-minuv-l`/`-maxuv-l` cuts, and `-taper-gaussian` in true channel wavelengths `(u_m, v_m) / λ_ch` while looking up untapered `g_weight(u · f_sub / f, v · f_sub / f)` at its nearest sub-band frequency `f_sub` (`Weights.sample_gain`, `_sample_gain_scaled`). Samples inside true Nyquist whose scaled reference coordinates fall outside the density grid (`~in_ref`) or outside reference UV cuts use the visibility-weighted mean gain `fallback_gain = Σ(W · g_weight) / Σ W` (`1.0` for natural/`oskar-dirty`, `N_occ / Σ W` for uniform). Single-channel dirty grids quantise `f` into logarithmic slabs (`0.1%` for sidelobe grids, `0.5%` for dirty cubes) to reuse grids during channel scrubbing.

### Sky-anchored thermal noise and reference `σ`

- **Quadtree white noise (`white_noise`).** Anchors 2-D cell integrals of one Gaussian random field to sky coordinates `(east, north)` at depth `K = max(0, ceil(log₂(16 · ef / cs) − 1e-12))` by hashing `(level, x, y, seed)`, with level innovations scaled by `2⁻ˡᵉᵛᵉˡ`. Every `2 × 2` block of children **sums** to its parent (with Brownian-bridge boundary splitting for non-dyadic zooms), and the returned `(2 · size)²` array is multiplied by `4096`, so a dyadic cell has standard deviation `4096 · 2⁻ᴷ = cs / (ef / 256)`; the factor `N / (cs / (ef / 256))` in `T_n` below cancels this scaling. Panning and zooming therefore preserve the noise realisation. Separate Stokes planes offset `seed` by `0, 100k, 200k, 300k`; channels add `1000 + channel`.
- **UV noise filter.** Nearest-cell gridded noise power `G₂ = Σ w_noise` (`w_noise = w_b · g²` for WSClean, or `w_noise = noise_var` for unweighted heterogeneous `oskar-dirty`, clipped to the display grid and normalised by pre-clip `S_n = Σ_all w_noise`; `estimate/psf.py::grid_visibilities`) filters the white field by `T_n = √G₂ · sinc(k_x) · sinc(k_y) · [N / (cs / (ef / 256))]` and scales by `σ_img / √S_n`. Both 2-D single-channel previews and 3-D FITS cube exports share `_channel_noise_grid_freq` (`mean_freq` for narrowband `B / ν ≤ 5%` restored views, exact channel/slab frequency `f_ch` for wideband restored views, and `0.5%` log slabs for dirty views). Both the realised pixel standard deviation (`sigma_jy`) and analytical band-limited expectation (`expected_sigma_jy = σ_img · √(Σ G₂ sinc² / S_n)`) are returned. Views with `θ_min < 2 · cs` are flagged `pixel_averaged`.
- **Colour-scale and contour reference `σ` (`web/src/utils/colormaps.ts::referenceSigma`, `computePresetScale`).** By default (**Image** mode, following CARTA), the Stokes I Auto stretch (`min = −2.5 σ`, `max ≥ 4 σ`, `asinh β = 3 σ`; signed Stokes `Q/U/V` use a symmetric `±max(peak, 5 σ)`), colourbar `σ` ticks, and `σ` contours anchor to the zoom-independent full-resolution noise `image_sigma_jy` combined in quadrature with any active artefact layer's full-resolution RMS (`residuals.layer_rms_jy` in restored view, `calibration.layer_rms_jy` in restored and dirty views). Flooring Auto `max` at `4 σ` matches the ~4σ peak of a `256²` full-resolution noise field, places `0` at the midpoint of the `β = 3 σ` `asinh` ramp, and prevents zoomed-out (pixel-averaged) empty or faint fields (`peak ≪ σ_img`) from collapsing into a negative-heavy colour bar. When thermal noise is off (`image_sigma_jy = 0`), active artefact layers still combine symmetrically in quadrature (falling back to `0` if none are active). **Display** mode uses the displayed pixel-averaged `sigma_jy`.

### FITS export (`render_sky_preview_fits`)

- **2-D FITS** (continuum passes or single-channel cubes): exports the exact displayed `float32` image (`RA---SIN`, `DEC--SIN`, `LONPOLE = 180.0`, `RADESYS = 'ICRS'`, `SPECSYS = 'TOPOCENT'`), including enabled CLEAN residuals, realistic smearing, calibration errors, and PB correction. Headers include `PBMODEL`, `PBCOR`, `PBCUTOFF`, and (when calibrated) `CALAMP`, `CALPHASE`, `CALINT`, `CALSEED`; uncorrected, uncalibrated `"skasim"` exports keep the legacy FITS header bytes.
- **3-D FITS cubes** (`spectral_mode == "cube"` and `n_out > 1`, capped at `6.4 × 10⁷` voxels / 256 MB): renders `n_out` output channels/slabs (`width = B / n_out`) on the `2 × size` padded grid (with per-channel `BEAMS` binary table unless `-beam-size` is fixed), applying realistic smearing (at native MS width `df`) and PB correction per output channel when enabled, and omitting CLEAN residuals and calibration errors (recorded in `HISTORY`).

---

## 7. CLEAN residuals

**What it computes.** Splits the apparent sky into a cleaned portion (restored with the clean beam) and an uncleaned portion (flux outside the imaged field plus inside flux below the estimated CLEAN stopping depth `T`), then convolves the uncleaned portion with the dirty PSF on a multi-level wrap-free sidelobe ladder.

**Provenance.** `Estimate` (inheriting WSClean defaults with `SKASim rule` provenance).

**Code.** `estimate/residuals.py::clean_settings`, `clean_depth`, `dirty_peak_ratio`, `prepare_split`, `sidelobe_sampling`, `sidelobe_ladder`, `render_sidelobe_image`, `residual_layer`, `_dirty_rms_factor`, `_dirty_rms_factor_bw`, `outside_source_check`.

### CLEAN stopping depth `T` (`clean_settings`, `clean_depth`)

`T` is the highest (shallowest) of three limits:

1. Explicit `-threshold` (Jy, mJy, or µJy).
2. `auto_threshold × σ_img` (0 when noise is not simulated; defaults to `0.3 × σ_img` under WSClean).
3. The depth reached after `niter` minor iterations at loop gain `g` (last `-gain` flag, default `0.1`, clamped to `[1e-3, 1.0]`):
   ```text
   N(T) = [ Σ_k m_k · max(0, ln(P_dirty,k / T)) + n_beams · E(T / σ_img) ] / (−ln(max(1 − g, 1e-12)))
   E(t) = 2 · ∫_t^∞ Q(x) / x dx
   ```
   where `Q(x) = ½ erfc(x / √2)` is the standard normal upper tail, `n_beams = (fov_arcsec)² / (1.1331 · θ_psf,maj · θ_psf,min)` counts dirty beams inside the imaged field (independent of `-beam-size`), `P_dirty,k` is the dirty-image peak brightness (using smeared dirty peaks if realistic smearing is enabled), and `m_k` is the component multiplicity (`max(1, |S_k| / P_dirty,k)` for catalogue components; `|S_px| / |P_dirty,px|` per pixel for image models, histogrammed into 4,000 log bins). Solve `N(T) = niter` by 80-step geometric bisection. `oskar-dirty` or `niter = 0` yields `T = ∞` (nothing cleaned). `-auto-mask` (default `3.0 σ`) is recorded as `auto_mask_unmodelled=True`; `-multiscale` (default on for continuum) sets `multiscale=True`, marking the Högbom-like extended residual as a conservative upper bound.

### Sky split (`prepare_split`, `_image_split`)

- **Inside vs outside.** "Inside" means `max(|east|, |north|) ≤ effective_fov_deg / 2` (the pass's imaged field, independent of zoom or pan). Outside sources always have uncleaned fraction `1.0`.
- **Catalogue components.** Inside components leave uncleaned fraction `f = min(1, T / P_dirty)`. For a point source, `P_dirty = |S|`; for an extended Gaussian, `P_dirty / |S|` is the dirty-PSF-weighted mean of the Gaussian profile measured on the split grid (quantised by 3% in size and `2°` in PA).
- **Image models (Stokes I only).** Drawn onto a fixed `1024²` split grid (`SPLIT_GRID = 1024`) with cell `cs_split = min(θ_psf,maj, θ_psf,min) / 6`, doubling `cs_split` until the grid spans at least twice the model footprint. After convolving with the split-grid dirty PSF, the initial uncleaned fraction `min(1, T / |P_dirty|)` is refined for up to `SPLIT_REFINE = 8` passes: wherever the dirty image of the uncleaned fraction still exceeds `1.02 · T` inside the image, `frac` is scaled by `T / |resid|`. The result is bilinearly interpolated to native pixels (`1.0` outside) to yield lazy `_ScaledArray` cleaned and uncleaned copies whose sum equals the original model. Cached in `_SPLIT_CACHE` (512 MB).

### Multi-level sidelobe ladder (`sidelobe_sampling`, `sidelobe_ladder`, `render_sidelobe_image`)

Each level uses a `PAD = 5` view-widths padded grid (`N_pad = 5 · size`) rendering sources within `ZONE = 1.5` widths of its centre (guaranteeing a `≥ 3`-width wrap-free margin):

- **Anti-grating UV sampling (`sidelobe_sampling`).** Keeps hour-angle and fractional-bandwidth steps below `4 / N_pad` with a `1.5` safety factor, oversampling time by `TIME_OVERSAMPLE = 2` within the sample cap `MAX_SAMPLES = 6 × 10⁷` (`n_f ≤ min(64, n_channels)` for continuum; `1` quantised `0.1%` log-slab frequency for single-channel views). If `n_t · n_f · N_b > MAX_SAMPLES`, `n_t` drops toward `n_t,min` first, then `n_t` and `n_f` scale down jointly by `√(MAX_SAMPLES / (n_t · n_f · N_b))`. Exact mode uses `min(N_t, floor(MAX_SAMPLES / (n_f · N_b)))`.
- **Ladder structure (`sidelobe_ladder`, `step = 4` for dirty/residuals).**
  - Finest level: view-centred at cell `cs`, covering `±1.5 · (size · cs)`.
  - For `zoom < 8` (when zoomed or panned): adds only the phase-centred full-field level at `cs₀ = effective_fov_deg / size` (omitted if `zoom < 1` unpanned so the finest level already covers it).
  - For `zoom ≥ 8`: inserts intermediate coarse levels at `z = 4, 16, …` while `zoom ≥ 2z` (`cs_k = cs₀ / z`), each snapped to `0.5` level widths around `(cl, cm)` to keep the 3-width margin and reuse `_LEVEL0_CACHE` (256 MB) across local pans.
  - Each coarse level subtracts the already-rendered inner zone and evaluates onto the `size × size` viewport via an exact separable Fourier sum (`_eval_rfft`) re-boxed by `sinc(k · cs / cs_k) / sinc(k)`. Sources outside all zones are counted as `dropped`.
- **Compact sources.** Up to `EXACT_SOURCES = 4,000` brightest components with `θ_maj < 3 · cs` per level are evaluated analytically in Fourier space. With realistic smearing off, each uses a circular Gaussian combining its geometric-mean size with an isotropic Bridle–Schwab blur `σ_smear = θ_psf · √(1/p − 1) / √(8 ln 2)` (`p = clip(p_bw · p_t, 1e-3, 1)`). With realistic smearing on, every component and image model uses the anisotropic smearing kernel below.
- **Full-resolution RMS (`_dirty_rms_factor`, `_dirty_rms_factor_bw`).** Restores pixel-averaging and UV-clipping attenuation relative to native imaging Nyquist `1 / (2 Δ_img)` via `Var_full = Var_disp + Σ_k (f_k² − 1) Var(img_k)`:
  - On the finest level when uncleaned emission lies inside the viewport (main lobe dominates): undecorrelated `f = max(1, √(Σ W_img² / Σ (B² W_img²)))`, where `W_img = density.grid · gain` and `B(k_x, k_y) = sinc(k_x cs) sinc(k_y cs) · 1_{|k| < 1/(2 cs_k)}`.
  - On strictly off-view levels: weights 64 radial `|u|` bins of `W_img²` and `B² W_img²` by MFS bandwidth decorrelation `K_bw(a) = (1/2π) ∫_0^{2π} sinc²(a cos θ) dθ` (tabulated for `a ≤ 50`, asymptotic `1/(π a)` for `a > 50`, using `B_eff = df_out` on single-channel/binned-cube previews and `B` on continuum MFS), averaged over 16 `(S² / r²)`-weighted radius quantiles from an `8 × 8` viewport mesh against the top 32 sources in `zone_k \ zone_{k−1}`.
- **Outside-source diagnostic (`outside_source_check`).** Counts catalogue components outside the pass's imaged field and reports the brightest after `P_eff` (warning at `≥ 1000 σ`, info otherwise).

---

## 8. Smearing

**What it computes.** (1) Headline peak-retention checks at the primary-beam half-power radius and image edges (Bridle & Schwab erf for bandwidth; azimuthal mean of the per-sample `SmearingModel` for time averaging); (2) optional realistic anisotropic bandwidth and Earth-rotation time-average smearing in observed sky previews, CLEAN splits, and FITS exports.

**Provenance.** `Estimate`.

**Code.** `estimate/smearing.py::effective_dump_time_s`, `smearing`, `exact_boxcar_retention`, `exact_2d_boxcar_retention`, `SmearingModel` (`time_retention_at`, `retention_at`, `view_meta`), `build_smearing_model`, `azimuthal_time_retention`, `headline_time_smearing`, `smear_plane_batched`, `compact_spectrum_anisotropic`; `estimate/preview.py::_smeared_restored_plane`.

### Headline smearing check (`headline_time_smearing`, `smearing`, `estimate/__init__.py`)

Reported at `primary_beam_half_power` (`r = PB_FWHM / 2`) and at the image edge of the active pass, `image_edge_<tag>` (`r = effective_fov / 2`), emitting warning `smearing` whenever `min(R_bw, R_time) < 0.95`:

- **Bandwidth term (`smearing`, Bridle & Schwab 1999, ASP Conf. Ser. 180, Ch. 18).** Evaluated at radius `r` (arcsec) for geometric-mean PSF `θ = √(θ_maj θ_min)` (arcsec), native MS channel width `df` (MHz), and frequency `ν` (MHz):
  ```text
  β = (df / ν) · (r / θ)
  R_bw(β) = min( 1, 1.0645 · erf(0.8326 · β) / β )    (1 for β ≤ 1e-6)
  ```
- **Time-averaging term (`headline_time_smearing`, `azimuthal_time_retention`).** Builds or reuses the cached `SmearingModel` for `(run, weights)` (using OSKAR's effective dump interval `τ_eff = T / N_t` from `effective_dump_time_s(run)`) and averages its time-only peak retention (`SmearingModel.time_retention_at`, equivalent to `exact_2d_boxcar_retention` with the bandwidth vector set to zero) over `N_PA = 72` uniformly spaced position angles (`36` antipodal pairs on `[0, π)`), whitened by the elliptical PSF `(θ_maj, θ_min, PA)`:
  ```text
  R_time(r) = (1 / N_PA) Σ_{j=0}^{N_PA−1} Σ_k w_k · R_box( ‖u_{2,k}(r sin PA_j, r cos PA_j)‖ / √(8 ln 2) )
  ```
  where `(u_{2x}, u_{2y})` are the PSF-whitened time-streak vectors in sigma units (`SmearingModel._whiten`). This captures declination foreshortening, array UV-velocity covariance, and elliptical PSF orientation without clamping to zero at large loss (see [Assumptions and trade-offs](assumptions.md#8-smearing) for validation accuracy and sparse-array limits).
- **Remaining closed-form rule of thumb (`smearing`).** The circumpolar leading-order quadratic time term `max(0, 1 − 1.22 × 10⁻⁹ · (r / θ)² · τ_eff²)` inside `smearing()` is no longer used for the headline readout; it is retained only for the isotropic far-sidelobe blur `residuals._smearing_sigma_arcsec` (when **Realistic smearing** is off).

### Realistic anisotropic smearing (`SmearingModel`, `build_smearing_model`)

When **Realistic smearing** is enabled, channel bandpasses and correlator dumps are modelled as uniform rectangular boxcars:

1. **Radial bandwidth smearing.** Uniform averaging across width `df` around `ν̄` (imaging-weight-averaged frequency for MFS; channel centre `f_ch` for single-channel views and cubes) convolves a source at SIN direction cosines `(l, m)` (rad) radially with a 1-D boxcar segment:
   ```text
   Δℓ_bw = (df / ν̄) · (l, m)
   K_bw(k_l, k_m) = sinc(k_l · Δl_bw + k_m · Δm_bw)
   ```
2. **2-branch UV-track time smearing.** Over one dump `ΔH = ω_E · τ_eff` (`ω_E = 2π / 86,164.0905 rad/s`), exact baseline velocities are `du/dH = (cos H · X − sin H · Y) / λ =: m_⊥(H)` and `dv/dH = sin(δ₀) · u`. `build_smearing_model` samples up to 4,096 baselines and `min(16, N_t)` hour angles, weights by `w_nat · g(u · f_sub / ν̄, v · f_sub / ν̄)`, and fits `du/dH ≈ a_uu u + a_uv v` by weighted least squares (using a rank-1 minimum-norm pseudoinverse for degenerate snapshots), leaving residual variance `R² = S_mm − (a_uu S_mu + a_uv S_mv) ≥ 0`. Splitting the mean drift `d₀(l, m) = (a_uu l + sin(δ₀) m, a_uv l)` into two equal-weight symmetric branches `d₀ ± c(l, m)` with `c` `Σ_uv`-orthogonal to `d₀` and `cᵀ Σ_uv c = l² R²` preserves both the mean drift and full-track second moment `E_w[(u̇ l + v̇ m)²]`:
   ```text
   Δℓ_{t,±} = (ω_E · τ_eff) · (d₀(l, m) ± c(l, m))
   K_t(k_l, k_m) = ½ sinc(k_l · Δl_{t,+} + k_m · Δm_{t,+}) + ½ sinc(k_l · Δl_{t,−} + k_m · Δm_{t,−})
   ```
   Cached in `_SMEAR_MODEL_CACHE` (32 entries, keyed by `weights` weakref and observing parameters).
3. **Exact boxcar peak retention (`exact_boxcar_retention`, `exact_2d_boxcar_retention`).** For a 1-D boxcar of length `L = β θ` convolved with a Gaussian beam of FWHM `θ`:
   ```text
   R_box(β) = [ sqrt(π / (4 ln 2)) · erf(sqrt(ln 2) · β) ] / β   (1 at β = 0)
   ```
   For combined bandwidth and time smearing (`SmearingModel.retention_at`, `view_meta`), each branch integrates the exact 2-D parallelogram Gaussian convolution in elliptical beam-whitened coordinates (analytical `erf` along the longer streak, 16-point Gauss–Legendre quadrature along the shorter), avoiding the collinear error of multiplying `R_box(β_bw) · R_box(β_t)`.
4. **Zoom-safe rendering.**
   - *Restored views and 3-D cubes (`_smeared_restored_plane`, `smear_plane_batched`):* compact sources (`θ_maj < 1.2` px) are deposited onto the Jy/pixel plane along `(Δx_bw, Δy_bw)` and `(Δx_{t,±}, Δy_{t,±})` using strictly positive bilinear splatting with Gauss–Legendre (`2–5` nodes for `0.05 < l ≤ 2` px) or midpoint quadrature (`step ≤ 0.4` px above `2` px, `m₁ · m₂ ≤ 65,536`). Extended sources and image models are convolved via 50%-overlapping 2-D Hann (`sin²`) tiles (adaptive stride `16–96` px) with physically clipped non-negative parallelogram kernels. This avoids Nyquist Dirichlet `sinc` crosses on zoomed-out restored views and preserves non-negativity of Stokes `I`.
   - *Dirty view and CLEAN sidelobes (`compact_spectrum_anisotropic`):* compact/elliptical components in the exact Fourier budget decompose into an isotropic minor-axis Gaussian plus 1-D Gauss–Hermite quadrature along `√(σ_maj² − σ_min²)` and Gauss–Legendre quadrature along the smearing vectors. Point-like batches on large grids (`n ≥ 1024`, `> 1200` sub-points) use a `1.5×`-oversampled 6-tap Kaiser–Bessel Type-1 NUFFT (`_nufft1_2d_rfft`, `β = 11.4`, `~2 × 10⁻⁴` rel L2 error); smaller or Gaussian batches use separable `float32` `cgemm`, with 32-row-blocked `sinc` strips as an extreme-streak fallback.

---

## 9. Calibration errors

**What it computes.** Experimental direction-independent scalar antenna amplitude and phase gain errors applied to `restored` and `dirty` previews and 2-D FITS exports, together with full-resolution scatter RMS and predicted/measured dynamic range (DR).

**Provenance.** `Estimate` (independent of the exported SKASim config).

**Code.** `estimate/calerrors.py::CalibrationErrors`, `_gains`, `_interval_overlaps`, `_RadialIntervalHist`, `_ErrorGrid`, `_build_transfers`, `_transfers`, `_apparent_peak`, `_k_orth`, `_cal_level_factor`, `calibration_layer`.

### Antenna gains and coherent/scatter decomposition

Default presets: **Good** (`1% / 1°`), **Typical** (`2% / 5°`, initial default when enabled), **Poor** (`5% / 15°`), with `interval_s = 60 s` and `seed = 1`.

1. **Gain draws (`_gains`).** For each solution interval `k` (`0 ≤ k < N_int`) and antenna `i`:
   ```text
   g_{k,i} = (1 + a_{k,i}) · exp(i · φ_{k,i})
   a_{k,i} ~ N(0, ε_a²),   φ_{k,i} ~ N(0, ε_φ²)
   ```
   where `ε_a = amp_rms_pct / 100` and `ε_φ = radians(phase_rms_deg)`. Gains are constant across frequency and over each solution interval (clamped to `[τ, T_track]`; `None` gives `1` interval over the full track; capped at `N_int · N_stat ≤ 1.6 × 10⁷`). Same scalar gains apply to Stokes `I, Q, U, V`.
2. **Coherent attenuation and zero-mean scatter.** For baseline `(i, j)`:
   ```text
   g_i · g_j* = C + η_ij,   C = exp(−ε_φ²),   E[η_ij] = 0
   E[|η_ij|²] = M² − C² = ε_a² (2 + ε_a²) − (exp(−2 ε_φ²) − 1),   M = 1 + ε_a²
   ```
   Multiplying visibility weights by `η_ij` builds the Hermitian scatter transfer `Ẽ` (real scatter image).
3. **Image composition (`estimate/preview.py::render_sky_preview`).** The CLEAN depth `T` and split are computed on the un-attenuated sky first; calibration scatter always acts on the **entire** apparent sky (`split.everything = True`, using the smeared sky if realistic smearing is enabled):
   - **Dirty view:** `C · (sky ⊛ PSF) + sky ⊛ Ẽ`
   - **Restored view:** `C · (cleaned ⊗ beam + uncleaned ⊛ PSF) + sky ⊛ Ẽ`
   - Thermal noise is added after composition. Zero gain RMS (`ε_a = ε_φ = 0`) leaves pixels bit-identical to calibration off.

### UV sampling, gridding, and step-2 sidelobe ladder

- **Thinned-step interval averaging (`_interval_overlaps`, `_build_transfers`).** Every physical dump is assigned to a retained UV step (`_sample_rule`, same anti-grating rule and `6 × 10⁷` cap as CLEAN residuals). Each retained UV step averages the *baseline gain products* `g_{k,i} g_{k,j}*` over its contributing solution intervals weighted by physical dump counts, preserving independent one-dump statistics even when UV steps are thinned.
- **Hermitian gridding (`_ErrorGrid`).** Grids `w_img · η_ij` at `(u, v)` and `w_img · η_ij*` at `(−u, −v)` with the selected gridding kernel (`kaiser_bessel` or `nearest`), deapodization, and display pixel-box `sinc` factor.
- **Step-2 ladder and transfer cache (`CAL_LADDER_STEP = 2`, `_TRANSFER_CACHE`).** Uses `sidelobe_ladder(..., step=2)` so `zoom = 16` builds 4 levels (`z = 16, 8, 4, 1`), retaining high-`|u|` calibration scatter from mid-field sources `4′–12′` away. One shared UV pass builds all missing transfers in the ladder together. `_TRANSFER_CACHE` (160 MB) keys on `(params, id(weights), _run_key(run), gridding, n, nt, freqs, cs0, cell)` — intentionally independent of `beam_model` (switching beam models reuses the direction-independent gain transfers; the effective primary beam enters through the sky split, `_LEVEL0_CACHE`, and `_PEAK_CACHE`).

### Full-resolution RMS (`K_orth`) and predicted vs measured DR

- **Decorrelation-weighted full-resolution RMS (`_RadialIntervalHist`, `_k_orth`, `_cal_level_factor`).** Inside `_build_transfers`, a streaming `O(N_b)` histogram bins interval-coherent weight power `U_{k,b}²` (`H_full`), clipped/boxed display power `U_{k,b,disp}²` (`H_disp,k`), and baseline velocity ratio `ρ(|u|) = <|du/dH| / |u|>` into 64 log-`|u|` bins (~2 KB per cell). Because `η_{k,b}` is constant across the band and solution interval `ΔH_sol = |H_end − H_start| · (Δt_sol / T_track)`, averaging the visibility fringe at sky separation `r` attenuates each `(k, b)` variance by `D_bw² · D_t²`. Assuming `(u̇, v̇) ⊥ (u, v)` and azimuthal isotropy gives the orthogonal decorrelation kernel:
  ```text
  K_orth(a_bw, a_t) = (1 / 2π) ∫_0^{2π} sinc²(a_bw cos θ) · sinc²(a_t sin θ) dθ
  a_bw = (B_eff / ν̄) · |u| · r,   a_t = ΔH_sol · ρ(|u|) · |u| · r
  ```
  where `B_eff` is `B` (continuum) or `df_out` (`ctx.chan_width_mhz`, i.e., `B / n_out` on binned cube views and `df` on unbinned single-channel views). Evaluated with 128 midpoint angles on `[0, π/2]` for `max(a_bw, a_t) ≤ 40` and 48-node endpoint-clustered tangent-mapped quadrature with phase-step tail averaging above `40`, averaged over 16 `S²`-weighted radius quantiles (from an `8 × 8` viewport mesh against the top 32 sources in level `k`'s zone):
  ```text
  f_k = max( 1, sqrt( (Σ_b H_full,b · K̄_orth,b) / (Σ_b H_disp,k,b · K̄_orth,b) ) )
  Var_full = Var_disp + Σ_k (f_k² − 1) · Var(img_k)
  ```
- **Measured DR.** `brightest_apparent_peak_jy / layer_rms_jy`, where `_apparent_peak` computes the brightest apparent peak (in the unaveraged restoring beam, before gain attenuation or optional smearing) restricted to rendered (non-dropped) catalogue sources and image-model footprints inside the ladder zones (cached in `_PEAK_CACHE`, 8 KB).
- **Predicted DR (`≈`, single-source fringe-diagonal estimate).** Let `U_{k,b}` be the summed imaging weight for interval `k` and baseline `b`, and `W = Σ_{k,b} U_{k,b}` (one orientation). Under fringe-diagonal independence with interval coherence (before bandwidth/interval decorrelation and shared-antenna covariance):
  ```text
  Var_pred = (M² − C²) · (Σ_{k,b} U_{k,b}²) / (2 · W²)
  DR_pred = 1 / sqrt(Var_pred)
  ```
  For equal weights and small errors, `DR_pred → √(N_stat (N_stat − 1) N_int) / √(2 (ε_a² + ε_φ²))`.
- **Exact pointwise covariance (diagnostic reference).** At an individual sky pixel with weighted complex fringe sums `A_{k,b} + i B_{k,b}` (divided by `W`), `H = M exp(−2 ε_φ²)`, `v_R = (M² + H²)/2 − C²`, `v_I = (M² − H²)/2`, `c_R = C(M + H)/2 − C²`, and `c_I = C(M − H)/2`, the exact pointwise scatter variance is:
  ```text
  Var_exact = Σ_k [ (v_R − 2 c_R) Σ_b A_{k,b}² + c_R Σ_i (Σ_{b∋i} A_{k,b})²
                  + (v_I − 2 c_I) Σ_b B_{k,b}² + c_I Σ_i (Σ_{b∋i, signed} B_{k,b})² ]
  ```
  where the signed antenna sum takes `+` when antenna `i` is in the same baseline orientation and `−` otherwise. This explains why local DR near a bright source is lower than `DR_pred` (shared-antenna covariances) while wide-field measured DR is higher (bandwidth/time decorrelation).

---

## 10. Other estimates and diagnostics

**Code.** `estimate/track.py::compute_elevation_track`; `estimate/weighting.py::compute_weights`; `estimate/smearing.py::model_detectability`, `ms_size_bytes`, `fidelity_checks`; `estimate/__init__.py::estimate_observation`.

| Output | Provenance | Formula / rule | Diagnostic trigger |
| --- | --- | --- | --- |
| Elevation track | `Estimate` | `el(H) = arcsin(sin φ sin δ₀ + cos φ cos δ₀ cos H)`, transit `90° − |φ − δ₀|`; 200 samples across track for fraction below `min_el_deg` (default `15°`). | Error `never_rises` if transit `≤ 0°`; warning `low_elevation` if any sample `< min_el_deg`. |
| Largest angular scale (LAS) | `Estimate` | `0.983 / q₀₅` rad (`ARCSEC · 0.983 / q₀₅` arcsec), where `q₀₅` is the geometric midpoint of the 5th-percentile bin in a 200-bin log histogram of natural-weighted projected baseline lengths (after UV cuts, clipped to `[u_min, u_max]`). | Model `larger_than_las` flag when source extent `> LAS`. |
| Shadowing | `Estimate` | Natural-weight fraction of display UV samples with projected length `< ½ (D_i + D_j) · ν / c`, with the real dish diameters; zero for aperture arrays. | Warning `shadowing` above `0.1%` (`0.001`). |
| Model detectability | `Estimate` | Catalogue peak `S_app · (θ_b,maj θ_b,min) / √det`, where `θ_b` are the restoring-beam axes and `det` combines beam and source axes (exact 2-D elliptical Gaussian convolution with the restoring beam, using `-beam-size` if set; Stokes I uses the signed maximum, Q/U/V the absolute value; `apparent_spectrum` honours `-pol Q/U/V`) inside `±effective_fov/2`, counting sources `≥ 5 σ`. Image/cube models (Stokes I only; report `0` under `-pol Q/U/V`) convolve the apparent plane with the restoring beam (coarse pass + fine patch refinement around top peaks when strided; coarse pixels with `Ω_beam ≤ pixel_area` convert via `max(|I|) · Ω_beam / pixel_area`; negative-only absorption cubes/maps use `max(|conv|)` and `max(chan_sums, key=abs)`). On `cube` passes, spectral cubes evaluate the `n_out` output slabs against `σ_chan`; on `continuum` MFS passes, in-band cube channels are band-averaged by `1 / n` before convolution against `σ_cont`. | `peak_snr = peak / σ` (`None` when noiseless or `rms=true`). |
| Measurement Set size | `Estimate` | `rows = N_b · N_t`; `bytes = rows · (120 + n · (48 + 32 · has_image_models))` (DATA 32 B + flags/weights 16 B + optional MODEL_DATA 32 B per channel + 120 B row overhead). | Warning `large_measurement_set` above `200 GB`. |
| LOW ionosphere | `Estimate` (`Full simulation needed` for image impact) | Triggered for SKA-LOW when `ν < 200 MHz` and `B_max > 10 km` ("severely" when `ν < 100 MHz` or `B_max > 20 km`). | Warning `low_ionosphere`. |
| Wide-band MFS | `Estimate` (`Full simulation needed` for post-CLEAN spectral structure) | Triggered for `continuum` mode when `B / ν > 0.25`; notes if any loaded model carries spectral-index or Taylor-term structure. | Warning `wideband_mfs`. |

### Parity checks

To compare against the audited PoC v2.1 reference numbers, pass `gridding="nearest"`, `beam_model="skasim"`, `legacy_half_channel_offset=True`, and `low_model="poc_v21"` (or `skasim_flat`). Automated regression tests in `tests/` verify UV signs, PSF axes/PA, Briggs noise penalty, radiometer RMS, bit-identical `"skasim"` primary-beam parity (`tests/test_primary_beam_integration.py`), direct-sum residual and calibration fidelity (`tests/test_residuals.py`, `tests/test_calerrors.py`), and multi-threaded FFT / Morton-gridding parity (`tests/test_perf_parity.py`).
