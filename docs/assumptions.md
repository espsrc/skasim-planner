# Assumptions and trade-offs

This document lists the physical and numerical assumptions in `skasim-planner`, grouped by pipeline stage. Each entry states:

- **(a) Assumption** — what the committed code assumes or simplifies.
- **(b) Why chosen** — interactive speed, missing upstream data, or parity with SKASim.
- **(c) Measured error** — quantified error where measured, citing the test or report.
- **(d) When it breaks** — the observing regime where you should not trust the number.

Every formula referenced below is defined in [Algorithms and conventions](algorithms.md).

---

## 1. Run resolution and sky models

### Centred track and 8.0 s default dumps
- **(a)** Without `observation.start_time`, `resolve_run` centres the track on culmination (`[−T/2, +T/2]`) and defaults to `dump_time_s = 8.0 s`.
- **(b)** Standard planning convention (culmination-centred tracks give symmetric UV coverage and highest mean elevation) and configurable integration time.
- **(c)** The track is centred unless `start_time` is supplied or `track_mode="skasim_culmination_start"` is chosen.
- **(d)** Comparing a default planner UV track or elevation curve against a run with a different start. Set an explicit UTC `start_time` to align them.

### Elevation limit: estimates use only the track time above `min_el_deg`
- **(a)** `resolve_run(min_el_deg=15.0)` (API `min_el_deg`, interface **Min elevation**, CLI `--min-el`) splits the track into hour-angle segments above the limit (`skasim_adapter.py::up_hour_angle_segments`). Every estimate samples only those segments (`ResolvedRun.sample_hour_angles`): uv coverage, Briggs/uniform density, PSF, preview, residual sidelobes, calibration errors, smearing model and the aperture-array beam elevation. Thermal noise uses the on-source time `T · ΣΔH_up / ΔH` (`ResolvedRun.on_source_time_s`) or the up-dump count `n_timesteps_up`. `n_timesteps` and the MS size keep the full track that SKASim writes. A track that never reaches the limit raises `ValueError` (HTTP 422) with diagnostic `never_rises` or `track_below_min_elevation`.
- **(b)** A telescope cannot observe below its limit, so a 24 h request on a setting target must not add uv coverage or sensitivity. SKASim applies no limit and writes every dump. The `15°` default is the PoC and interface default (no per-telescope value exists in SKASim or the registry); Estimate.
- **(c)** A 24 h SKA-MID AA* track at Dec −30° (`11.93 h` above `15°`) reproduces the `11.93 h` centred track: PSF `2.7552″ × 2.0418″`, natural rms `0.96782` vs `0.96783 µJy/beam` (before the fix: `2.7859″ × 2.4736″`, `0.6824 µJy/beam`; `tests/test_elevation_mask.py`, `handoff/work/elevation-mask/REPORT.md`). Tracks fully above the limit are bit-identical to the unmasked code (byte-parity fixtures unchanged).
- **(d)** Comparing with an unflagged SKASim run of a track that dips below the limit (`skasim_low_elevation_dumps` warning); aperture arrays whose practical limit (`30°–45°`) is higher than `15°`.

### Topocentric frequency frame (`SPECSYS = 'TOPOCENT'`)
- **(a)** Input spectral cubes are evaluated at their raw header frequencies with no Doppler conversion between `BARYCENT`, `LSRK`, and `TOPOCENT`. Exported FITS cubes write `SPECSYS = 'TOPOCENT'` (`estimate/preview.py::render_sky_preview_fits`).
- **(b)** Parity with SKASim, which treats correlator channel frequencies as topocentric.
- **(c)** Unmeasured (depends on Earth's orbital velocity `±30 km/s`, i.e., `±10⁻⁴` fractional frequency shift). Verified by `tests/test_physics_group_a.py::test_f12_specsys_warning_and_fits_history`.
- **(d)** Narrow spectral-line planning (e.g., HI or OH lines with `Δv ≲ 30 km/s`) using barycentric or LSRK input cubes without pre-shifting frequencies to the observing epoch.

### Stokes I only for image and cube models
- **(a)** FITS and CASA image/cube models contribute only to Stokes `I`; when `-pol Q/U/V` is active, only catalogue components contribute (`models/loaders.py`, `estimate/preview.py::model_plane`).
- **(b)** Parity with SKASim (`static_stokes_maps` supports Stokes I only in SKASim).
- **(c)** Exact for Stokes I; `100%` omission of any diffuse polarised FITS emission. Non-I FITS/CASA headers are rejected on load (`tests/test_physics_group_a.py::test_f10_fits_export_lonpole_at_north_pole_and_stokes_roundtrip`).
- **(d)** Polarised diffuse sky planning with FITS models.

### Synthetic extragalactic background sources (`models/background.py`)
- **(a)** The one-click background catalogue draws unpolarised (`Q = U = V = 0`) galaxies with centres uniformly inside a circular spherical cap around the active phase centre of diameter `f_PB · FWHM_PB(ν)` (`f_PB ∈ {10%, 25%, 50%, 100%, 120%, 150%, 200%}`, default `200%`) or an explicit diameter in degrees (`0.01°–10°` in the UI, up to `179°` in the API), for a requested surface density `d ∈ {10, 30, 100, 300, 1000, 3000, 10000, 30000} deg⁻²` (default `1000 deg⁻²`; deterministic seed `1–5`; legacy `n_sources` also accepted in the API). 1.4 GHz flux densities are drawn by exact inverse-CDF sampling from a piecewise power-law table of Matthews et al. (2021, ApJ 909, 193, Tables 5–6, DEEP2 1.266 GHz shifted with `α = −0.7` and NVSS 1.4 GHz, plus their §4 `P(D)` faint-end `S² n(S) ∝ S^{1/2}` / `n(S) ∝ S^{−1.5}` slope below the faintest Table 5 bin at `11.73 µJy`), truncated on `[S_min, 1 Jy]` with a flux floor `S_floor = 1 µJy` at 1.4 GHz (`N(>1 µJy) = 76,702 deg⁻²`; ~1 decade below the faintest direct bin; deeper counts are not constrained) and a hard host cap `N_max = 30,000` (raising `S_min` accordingly when the cap binds so generation and `512²` previews remain responsive). The generator draws Poisson-free `N = min(N_max, round(d_eff × Ω))` hosts. The probability of an AGN rises with 1.4 GHz flux. Fourteen percent of AGN have a point core plus lobes or tails (45% FR I, 47% FR II, 8% bent); 10% have flat-spectrum (`α ~ U(−0.3, 0)`) mas-scale cores (`0.003″` median); and 76% are compact steep-spectrum AGN split between 35% mas-scale core-dominated (`0.004″` median) and 65% sub-arcsecond compact (`0.25″` median). Star-forming galaxies draw spectral indices `α ~ N(−0.7, 0.2)` and elliptical Gaussian sizes around `√(0.45″² + (0.85″ (S_1.4/mJy)^0.25)²)` (`σ_ln = 0.50`; Bondi et al. 2018; Cotton et al. 2018; Muxlow et al. 2020).
- **(b)** Each extended source has one core and four or six Gaussian components. Their fluxes sum to the host flux at 1.4 GHz. The spectral indices of individual components set the contrast at other frequencies. [Equations and survey references](physics/models.md#extended-radio-galaxies)
- **(c)** Exact closed-form 1.4 GHz integral counts match Matthews et al. (2021) DEEP2/NVSS counts (`N(>10 µJy) = 15,832 deg⁻²` vs DEEP2 `~16,350 deg⁻²` at 1.266 GHz; `N(>100 µJy) = 973 deg⁻²`; `N(>1 mJy) = 81.9 deg⁻²`; `N(>10 mJy) = 16.8 deg⁻²`; extrapolated `N(>3 µJy) = 39,077 deg⁻²` and `N(>1 µJy) = 76,702 deg⁻²` along the §4 `P(D)` `S^{−1.5}` slope; verified in `tests/test_background_and_demos.py`).
- **(d)** These synthetic fields omit real sky positions, clustering, polarisation and spectral curvature. The adopted angular sizes and conditional class probabilities describe illustrative morphologies. Survey population fractions, jet ages and environments require a calibrated population model.

### Upstream registry layout and diameter quirks
- **(a)** What SKASim computes from a dish diameter (the simulated field, the default FoV, and the beam of SKASim parity mode, `beam_model="skasim"`) uses SKASim's own values verbatim (`skasim_diameter_m`: `ALMA = 25.0 m` instead of `12.0 m`, `SMA = 6.5 m` instead of `6.0 m`, `e-MERLIN = 25.0 m` for all dishes, `CARMA = 10.4 m` for all dishes, `LOFAR = 25.0 m` instead of `30.75–81.34 m`). Shadowing, the physical primary beam, and the sizes shown in the interface use the real diameters. Packaged layouts also carry upstream Karabo `.tm` anomalies: SMA has 7 of 8 pads (pad 1 at `(0,0,0)` omitted); CARMA's north axis is compressed by `sin(37.24°) = 0.6051` (giving `5.85 m` minimum baseline in CARMA-E vs `8.33 m` in CASA) and lacks the 3.5 m SZA dishes; LOFAR has no separate LBA layout (uses HBA sub-station positions).
- **(b)** Parity with SKASim and Karabo 0.34.0 without silently forking upstream definitions (recorded in `data/primary_beams.json::registry_findings`). Physical primary-beam mode uses per-station-type physical diameters and is unaffected by the wrong dish diameters.
- **(c)** In parity mode (`0.884 λ / D_registry`), `ALMA` `25 m` makes the beam `2.66×` narrower than physical `ALMA12` (`1.13 λ / 12 m`: `21.86″` vs `58.23″` at `100 GHz`); `e-MERLIN` `25 m` (`25.66′` at `1420 MHz`) makes Lovell-partnered baselines (`P_ij = √(P_i P_j)`, `13.85′–14.18′` for `LOVELL76 × CAMBRIDGE32/MK2/EM25`, since there is only one Lovell dish) `1.81×–1.85×` wider, and the `robust = 0` array-effective beam `1.47×` wider (`0.428°` vs `0.292°`; `handoff/work/primary-beam/REPORT_phase2.md:22`). CARMA's `0.6051` north compression distorts CARMA UV coverage and PSF elongation.
- **(d)** Parity-mode PB estimates on ALMA, e-MERLIN, CARMA, or LOFAR ILT; precision UV/PSF planning on CARMA or SMA until upstream Karabo `.tm` layouts are fixed.

---

## 2. Geometry and UV sampling

### Narrow-field, coplanar (`w = 0`) flat-sky imaging
- **(a)** Visibility projection computes `u, v` and ignores `w`-term phase curvature `exp(−2πi w (√(1 − l² − m²) − 1))`. All sky previews, CLEAN splits, and calibration-error layers operate as 2-D flat-sky convolutions in SIN direction cosines `(l, m)`.
- **(b)** Speed: 2-D FFTs run in milliseconds; full w-projection or w-stacking would require 3-D gridding.
- **(c)** Exact at phase centre and on coplanar East–West arrays; unmeasured wide-field `w`-term distortion.
- **(d)** Very wide fields (`θ ≳ 1°–5°`) on non-coplanar arrays (e.g., SKA-LOW or long-baseline SKA-MID snapshots away from zenith) where `w · θ² / 2 ≳ 0.1` wavelengths produces phase errors and off-axis PSF distortion that only WSClean w-gridder/w-stacking captures.

### Briggs weights on WSClean's own grid, with skipped dumps on dense arrays
- **(a)** The Briggs gain, the noise penalty and the beam come from the weight grid WSClean builds: cells of `1 / (padded width · pixel scale)`, every channel, its default padding (1.2, or `padding` / `-padding`) and its default weight rank filter (level 3, 16 cells). Consecutive dumps or channels of a baseline that stay within half a cell are counted together. Above `1.5 × 10⁸` samples, or earlier (from `5 × 10⁶`) while the cells at half gain keep about 30 samples, dumps are skipped, never below 256 samples per baseline (`estimate/weighting.py::_fine_density`). In cube passes the weights are those of one output channel at the band centre, because WSClean weights each output channel by itself unless `-join-channels` or `-mf-weighting` is set.
- **(b)** Estimates stay interactive: WSClean would grid `10⁹–10¹⁰` samples for a 4 h SKA-MID plan. One cube channel stands for all because their penalties agree within a few percent and their beams scale with wavelength.
- **(c)** Checked against WSClean 3.7 on noise-only measurement sets with the planner's uv tracks (VLA-A, MeerKAT, e-MERLIN, SKA-MID, SKA-LOW; `R` from −1 to 0.5): noise within `0.5%` (e-MERLIN `1.7%`, the scatter of its measured noise) and beam axes within `0.5%` (`tests/test_wsclean_weights.py`). Skipping dumps changes the penalty by less than `1%` for `R ≥ −1` and the beam by up to `1%`.
- **(d)** Near-uniform weighting (`R ≤ −2`) on long SKA-MID tracks, where skipping dumps underestimates the noise (`13%` at `R = −2` for 4 h and 500 channels): use `exact=True`. Channels far from the centre of a cube with `B / ν > 1`.

### 5-sub-band UV frequency sampling
- **(a)** Previews, smearing, calibration errors and the primary-beam weights sample the uv tracks at `n_f = 1` frequency when `B / ν ≤ 2%` and at `n_f = min(5, n)` otherwise (`estimate/uv.py::uv_subband_freqs`), with dumps thinned to a budget of `3.0 × 10⁶` samples. They read the gain from a stored grid of `N_d ≤ 2048` cells that keeps the mean gain of the finer cells above.
- **(b)** Sub-second interactive response on 307–512 station SKA-LOW arrays, and a small memory footprint per cached plan.
- **(c)** Display UV samples (`compute_uv_samples`, capped at `n_t ≤ 96` and `1.2 × 10⁶` visibilities) drive `LAS`, `shadow_fraction`, and `sample_baseline_weights`. The far sidelobes in the preview of a sparse array are representative in level, not in detail.
- **(d)** Ultra-wideband tracks (`B / ν > 0.5`) with steep radial UV density gradients, or very long tracks on huge arrays where `n_t` drops to a handful of dumps (use `exact=True` to verify).

---

## 3. Sensitivity and weighting

### Thermal-noise model and SEFD sources
- **(a)** Thermal noise uses the Stokes-I radiometer equation with constant correlator efficiency `η_c = 0.88`, no elevation-dependent atmospheric/spillover `T_sys(el)`, no flagging of shadowed visibilities (time below the minimum elevation is excluded, with the on-source time as `T`), and fixed packaged SEFD tables:
  - **SKA-LOW `braun2019_anchored` (default, `Placeholder`):** scales Braun et al. (2019) Table 9 by `5283.2201 / 2257.81 ≈ 2.34×` to match SKASim's 200 MHz value. Continuum RMS uses inverse-variance spectral weighting `S_eff = <S(ν)⁻²>⁻¹/²` (`5791 Jy` across `50–350 MHz`, `ν_eff ≈ 229 MHz`), whereas `weighting`, `psf`, and `preview` grid sub-bands with equal channel weights (`ν_eff ≈ 199 MHz`, equivalent unweighted continuum SEFD `10,281 Jy`) for parity with SKASim's flat noise injection.
  - **SKA-MID Bands 3–4 (`Placeholder`):** assumes `350 Jy` per SKA dish (no SKASim table exists).
  - **MeerKAT, VLA, e-MERLIN outside L-band (`Placeholder`):** reuses the bundled L-band SEFD table across all bands unless a custom `sefd_file` is supplied.
  - **LOFAR, ATCA, ALMA, CARMA, SMA (no bundled table):** `registry.py::station_sefds` has no default SEFD table for these five observatories; enabling `noise_injection` requires a `sefd_file` (`NoiseInjectionConfig` rejects `sefd_file=None`). When `allow_external_paths=True` (Python CLI or library, and verified direct loopback HTTP requests to `skasim-planner serve` without `--disable-local-paths`), a missing local `sefd_file` emits error `missing_sefd_file`; when `allow_external_paths=False` (non-loopback or forwarded HTTP requests, `--disable-local-paths`, or a default `create_app()`), the path is left unchecked (info `external_paths_unchecked`, `run.sefd = None`). In both cases `estimate_observation` raises `ValueError` (HTTP 422) unless a readable local `sefd_file` was loaded.
- **(b)** Missing official SKASim SEFD tables for LOW frequency dependence, MID Bands 3–4, non-L bands, and the five non-SKASim observatories; parity with SKASim's noise injection (`η_c = 0.88`, flat LOW noise). SKASim does not flag low-elevation dumps; the planner excludes them (see *Elevation limit* above).
- **(c)** On SKA-LOW `50–350 MHz`, inverse-variance `S_eff` (`5791 Jy`) is `1.78×` lower than the 64-channel equal-weight continuum SEFD `√⟨S(ν)²⟩ = 10,281 Jy` (`handoff/work/physics-audit/REPORT.md`, F-06; `handoff/work/physics-fixes/REPORT_groupA.md`, §2). SKASim's `5283.2 Jy` at 200 MHz is `2.34×` Braun et al. (2019) Table 9 (`2258 Jy`).
- **(d)** Absolute SKA-LOW sensitivity planning (treat `braun2019_anchored` as provisional until the `2.34×` SKASim/Braun discrepancy is resolved upstream), wide-band SKA-LOW continuum where the `50–80 MHz` Galactic noise dominates equal-weight images, low-elevation tracks (`el < 30°`) where `T_sys` and projection losses rise, and high-frequency (C/X/K/Ka/Q) planning on VLA/e-MERLIN without a band-specific SEFD file.

### Shadowing estimate
- **(a)** `shadow_fraction` counts baselines whose projected length is below the mean of their two dish diameters (`estimate/weighting.py::_shadowed_fraction`, real sizes from `data/primary_beams.json`) and does not flag them. Aperture arrays (SKA-LOW, LOFAR) lie flat on the ground, so their stations do not shadow each other and the fraction is zero.
- **(b)** Speed and parity with OSKAR/SKASim (which do not auto-flag shadowed baselines).
- **(c)** Unmeasured. A baseline counts as fully shadowed or not at all; partial blockage is not estimated.
- **(d)** Compact configurations at low elevation (e.g., CARMA-E or the SKA-MID core).

---

## 4. Point-spread function (PSF)

### 12-PA half-power contour vs WSClean 2-D Gaussian restoring-beam fit
- **(a)** `compute_psf` measures the true first `0.5`-power crossing along 12 azimuths and fits an ellipse (`estimate/psf.py::_measure_psf`). WSClean's default restoring-beam fit (`-beam-fitting-size 10`) runs an unweighted 2-D least-squares Gaussian fit over a `10 × FWHM` box.
- **(b)** Parity with PoC v2.1; directly measures the physical main-lobe half-power width.
- **(c)** On core-heavy SKA-MID and SKA-LOW arrays at `robust ≥ 0`, the dirty PSF has a narrow long-baseline spike atop a broad short-baseline plateau, so WSClean's default `10×` fit reports a **`25%–116%` (up to `~2.2×`) wider** restoring beam: `2.80″` vs `2.23″` on MID `R = 0`, `19.4″` vs `12.1″` on LOW `R = 0`, and `15.3″` vs `7.10″` on MID `R = +2` (`handoff/work/physics-fixes/REPORT_groupA.md`, F-09 / N1). Passing `-beam-fitting-size 2` to WSClean brings it close to the planner's half-power fit.
- **(d)** Comparing planner `θ_maj/θ_min` or `ΔT_b` directly against default WSClean output at `robust ≥ 0` on core-heavy arrays without `-beam-fitting-size 2`.

### Gridding kernel (Kaiser–Bessel vs nearest) and oversampling cap
- **(a)** `VisibilityGrid` uses a 4-cell Kaiser–Bessel kernel (`β = 8.6`) with oversampling `scale = max(2, min(8, 4096 // n))`, dropping to `scale = 2` (half-cell rounding) when `n ≥ 2048`. Nearest-cell gridding (`scale = 1`, no deapodization) is selectable for PoC parity.
- **(b)** Bounds oversampled grid memory (`(n · scale)² × 4 B ≤ 64 MB` at `n = 2048`).
- **(c)** At `n = 2560` (`512 px` sidelobe grid, `scale = 2`), max in-view DFT error is `~1.9%` vs `0.4%` at `scale = 8` (`handoff/work/physics-fixes/REPORT_groupA.md`, F-15). Nearest-cell gridding suffers `sinc²` aliasing roll-off toward the grid edge (up to tens of percent near `±N/2`).
- **(d)** High-dynamic-range (`> 100:1`) dirty-beam sidelobe comparisons on `512 px` previews (`n = 2560`), or any off-axis work with `gridding="nearest"`.

---

## 5. Primary beam

### Effective PB as a class-weight average for heterogeneous arrays
- **(a)** The preview convolves `P_eff · sky` with the combined PSF (`P_eff = Σ_c W_c P_c / Σ_c W_c`), rather than summing `Σ_c PSF_c ⊛ (P_c · sky)` with a separate PSF per baseline class (`estimate/primary_beam.py`).
- **(b)** Speed: avoids maintaining up to 10 separate PSFs and Fourier convolutions per preview (e.g., e-MERLIN has 4 dish types → 10 baseline classes).
- **(c)** Exact (`0.00%`) at the peak of any isolated point source anywhere in the field. For an off-axis circular Gaussian source at Briggs `robust = 0` (`handoff/work/primary-beam/REPORT_phase1.md` §2.4):

  | Array (Briggs `robust = 0`) | Source FWHM | Relative peak error at HWHM | Relative peak error at `P = 0.2` |
  | --- | --- | ---: | ---: |
  | SKA-MID AA*, 1360 MHz | Point | `0.00%` | `0.00%` |
  | SKA-MID AA*, 1360 MHz | `1× PSF` / `2× PSF` / `10× PSF` | `−1.05%` / `−1.98%` / `−2.99%` | `−2.69%` / `−5.01%` / `−7.47%` |
  | e-MERLIN (Lovell–Mk2 flagged), 1420 MHz | Point | `0.00%` | `0.00%` |
  | e-MERLIN (Lovell–Mk2 flagged), 1420 MHz | `1× PSF` / `2× PSF` / `10× PSF` | `+3.22%` / `+8.07%` / `+17.48%` | `+4.64%` / `+17.52%` / `+53.55%` |

- **(d)** Extended sources (`≳ 2× PSF`) far off-axis (`P ≲ 0.2`) on strongly heterogeneous arrays where dish size correlates with baseline length (especially e-MERLIN with Lovell or LOFAR ILT).

### Planar-array PB with single track-mean elevation and omitted element beam
- **(a)** SKA-LOW and LOFAR planar aperture arrays use one projected ellipse at the imaging-weighted mean elevation (`≥ 5°` floor) and representative parallactic angle `q` (`1 / sin(el)` broadening along elevation), rather than evaluating a time-varying 2-D beam at each hour angle. Element/tile beams (SKALA4.1 `64° × 82°`, LOFAR HBA `~20°` tile) and station amplitude tapers/flagged dipoles are omitted (`estimate/primary_beam.py::_weighted_planar_projection`).
- **(b)** Speed: avoids repeating sky-plane beam evaluation across 8–16 hour-angle steps; station-level element models are not bundled.
- **(c)** The `1 / sin(el)` law matches exact horizontal-plane direction-cosine projection of as-built SKA-LOW stations within `1%` at `el ≥ 45°`, and is `2%–3%` too narrow at `el = 30°` (`≥ 110 MHz`, `~5%` at `50 MHz`; `handoff/work/primary-beam/pb_models.md` §11). Omitting the LOFAR HBA tile beam under-attenuates by `2.7%` at the `1.98°` half-power radius at 140 MHz (`pb_models.md` §11).
- **(d)** Long low-elevation tracks (`el < 35°`) spanning wide parallactic-angle rotation (where time averaging smears the elliptical beam into a rounder average than a single static ellipse), or very wide fields (`≳ 10°`) on SKA-LOW where the element pattern matters.

### Azimuthally symmetric, Stokes-I station models and catalogue gaps
- **(a)** All dish models are circularly symmetric Stokes-I power patterns ignoring feed ellipticity, beam squint, polarisation leakage (D-terms), and sidelobes beyond the first null. Models are validated only down to `P = 0.05` (`0.10` for LOFAR HBA Dutch; `0.06`/`0.03` cutoff for ATCA). Specific catalogue limitations: SKA-MID FEKO has 4 frequencies (none in Band 5a, no holography); e-MERLIN has no public per-antenna beam fits (Lovell uncertain by `~10%`, Mk2 `38.1 × 25.4 m` modelled as `31.1 m` circle); LOFAR LBA `α = 1.10` is `12%` wider than LoLSS's measured `3.8°` at 54 MHz; SMA assumes `1/ν` scaling outside `219–231 GHz`.
- **(b)** Missing public full-Mueller measurements and dependency-light runtime (no EveryBeam/katbeam).
- **(c)** Cosine taper matches SKA-MID and MeerKAT FEKO azimuthal means to `|ΔP| ≤ 0.004` for `P ≥ 0.05` (`pb_models.md` §1.2); all 12 cited FWHM test vectors match within `≤ 0.051%` (`tests/test_primary_beam.py::test_fwhm_against_cited_values`, `REPORT_phase1.md` §2.2).
- **(d)** Off-axis polarimetry (`Q, U, V`), sources beyond the `5%` power contour (sidelobes/nulls), and high-precision e-MERLIN/Lovell or LOFAR LBA flux planning.

### PB-corrected cutoff, noise amplification, and flat-spectrum divisor
- **(a)** `pb_correct` divides the final continuum plane by the band-weighted flat-spectrum beam `P_eff(l, m) = Σ_f s_f P_eff(l, m, f)`, masking pixels with `P_eff < max(cutoff, 1e-6)` (`default 0.2`, HTTP API `[0, 1)` in `api/schemas.py`, Python `estimate/primary_beam.py::pb_correct` `[0, 1)` where `None` / `cutoff = 0.0` applies no cutoff and only `P < 1e-6` is blanked). Noise rises as `σ₀ / P_eff` (up to `5×`, `10×`, `20×` for `20% / 10% / 5%`, or `200×` at WSClean's `0.005`).
- **(b)** Matches CASA `tclean` (`pblimit = 0.2`) and keeps continuum PB correction a single division.
- **(c)** Verified on a 1 Jy off-axis point source at `P = 0.5`: restored corrected peak `0.999812 Jy/beam`, dirty `0.999961 Jy/beam`, noise `2.000×` (`REPORT_phase2.md`, `tests/test_primary_beam_integration.py`).
- **(d)** Setting `pb_cutoff < 0.05` (below model validity, where polynomials clip or sidelobes/nulls cause unbounded noise amplification), or PB-correcting steep-spectrum sources across ultra-wide fractional bands (`B / ν ≳ 0.5`) where the true frequency-averaged attenuation differs from the flat-spectrum divisor.

### SKASim parity beam (`beam_model="skasim"`)
- **(a)** Single Gaussian voltage beam with `F = max(1.25 λ/D_registry, max_pass_fov)`, giving `FWHM_power ≈ 0.884 λ/D` at the minimum field and widening whenever any imaging pass has `fov > 1.25 λ/D`.
- **(b)** Bit-for-bit parity with SKASim (`tests/test_primary_beam.py::test_skasim_parity_bit_identical_and_export_unchanged`).
- **(c)** `13%–27%` narrower in FWHM (`25%–47%` smaller solid angle) than physical dish/station beams (`pb_models.md` §1.3); e.g., SKA-MID AA* at 1393 MHz gives `0.726°` vs physical `0.924°` (`REPORT_phase2.md`).
- **(d)** Planning real observations (use the default `physical` mode unless specifically predicting SKASim's output).

---

## 6. Fourier sky preview

### FITS reprojection wide-offset `cos θ` gate and CAR seams
- **(a)** `model_plane` switches from inverse bilinear interpolation (scaled by local Jacobian `|det(∂(x,y)/∂(col,row))|`) to flux-conserving forward sub-pixel splatting whenever `min(sx, sy) ≤ 1.5 · cs` **or** the foreshortened local pixel step exceeds `1 / 1.5` (`estimate/preview.py::_cached_fits_bilerp`). Across CAR all-sky wrap seams (`|Δx| > 0.25 · nx_m`), finite-difference Jacobians are masked to `(cs² / area) / max(cos θ, 1e-6)`.
- **(b)** Prevents flux non-conservation from sub-Nyquist sampling of foreshortened TAN/CAR pixels at wide offsets (`Δδ = 60°`, `cos θ = 0.5`) and eliminates wrap-seam spikes while keeping inverse bilinear speed for well-oversampled maps.
- **(c)** Single-pixel `1.0 Jy` TAN source at `Δδ = 60°` conserves flux to `< 1e-6` (`1.00000 Jy`, was `+47%` before the gate); resolved `σ = 3 px` TAN Gaussian matches to `< 1e-3`; CAR seam max dropped from `13.68` to `0.01005 Jy/px` (`tests/test_physics_group_a.py::test_s1_f02_bilerp_gate_accounts_for_cos_theta_foreshortening`, `test_s2_f02_car_allsky_wrap_seam_no_jacobian_spike`).
- **(d)** Extremely stretched non-square pixels (`> 36:1` aspect ratio) where the forward-splat budget `k_x · k_y ≤ 36` can under-sample the long axis, or projections approaching the horizon (`cos θ → 0`).

### Zoomed-out Nyquist clipping (`clip=True`) and UV `(0, 0)` DC bin
- **(a)** Dirty transfers and thermal noise grids clip visibilities at the display Nyquist `|u|, |v| < 1 / (2 cs)` rather than folding higher-frequency baselines through `sinc(u · cs) sinc(v · cs)`. Visibilities in UV cell `(0, 0)` contribute to `expected_sigma_jy` but yield a spatially constant DC offset with zero sample `std` (`sigma_jy`).
- **(b)** Prevents aliased UV speckles on coarse dirty views and keeps grid memory bounded.
- **(c)** On SKA-MID (`8192 px, fov = 0.7°`, `size = 128`), under-predicts coarse-pixel box-averaged noise by `27.8%` (`0.1225` vs `0.1696 σ_cont`) and dirty point-source pixel peaks by `24.3%` (`0.0721` vs `0.0952 Jy/beam`) at `zoom = 1`, converging to `< 0.001%` once the beam is resolved at `zoom = 32` (`handoff/work/physics-audit/REPORT.md`, F-14). CARTA Image stretch avoids this by using zoom-independent `image_sigma_jy`.
- **(d)** Reading peak Jy/beam or pixel-to-pixel RMS directly off a zoomed-out (`pixel_averaged = True`) dirty preview; zoom in until `θ_min ≥ 2 · cs` for quantitative peak measurements.

### Global vs outer-annulus `fallback_gain` for off-sub-band channel gridding
- **(a)** When a channel below the lowest density sub-band (`f_ch < f_sub`) has visibilities inside true image Nyquist `u_nyq` whose rescaled reference coordinates `(u, v) · f_sub / f_ch` fall outside `d.grid` (`~in_ref`), `estimate/weighting.py::Weights.sample_gain` and `_sample_gain_scaled` assign the visibility-weighted mean untapered gain `fallback_gain = Σ(W · g_weight) / Σ W` over all occupied cells (core-weighted on SKA arrays) rather than an outer-annulus sparse-cell average.
- **(b)** Exact for natural weighting (`1.0`), scale-invariant (`N_occ / Σ W`) for uniform weighting, and avoids per-channel density-grid rebuilds while staying continuous with the 5-sub-band `in_ref` interior.
- **(c)** On `SKA-LOW` `55 MHz` (`f_sub = 80 MHz`, `512 px`), `1 / W̄_occ = 4.89 × 10⁻³` vs true 1-ch outer-ring mean `1.77 × 10⁻²` under `uniform`, cutting dirty-image L2 error `5×` vs hardcoded `1.0` (`3.457 → 0.696` under `uniform`; `3.561 → 0.695` under `briggs -2`); at `R = 0`, global `fallback_gain` (`0.228`) gives smaller dirty L2 error (`0.529`) than an outer-edge average (`0.596`) because the 5-sub-band `in_ref` interior has mean `0.171` (`tests/test_physics_group_b_followup.py::test_m2_followup_out_of_ref_fallback_all_weight_modes`).
- **(d)** Wide-fractional-band low-frequency cube channels with steep radial density gradients and substantial `dropped_fraction` where exact per-channel Briggs density gridding matters.

### Per-channel beam scaling (untapered `ν̄ / ν` vs tapered anchor refit)
- **(a)** For untapered passes, single-channel previews and 3-D FITS `BEAMS` tables scale the band-mean PSF axes linearly as `ν̄ / ν` with fixed PA (`estimate/psf.py::channel_psf_axes`, `channel_psf_table`). When `-taper-gaussian` is active, the planner refits single-channel weights and PSF at `2` endpoints (`f_hi / f_lo ≤ 1.05`) or up to `7` log-spaced anchors across wider bands and interpolates `(θ_maj, θ_min)` in log space and `2 · PA` circularly.
- **(b)** Speed: avoids running a full `compute_psf` pass per channel (up to thousands of channels in a cube) while accurately tracking the transition between UV-limited and taper-limited regimes across wide bands.
- **(c)** Exact for untapered uniform-weight tracks; for a `60″`-tapered SKA-LOW `68–332 MHz` cube, anchor refitting brings per-channel beams to `122.3″` at 68 MHz and `98.6″` at 332 MHz, within `≤ 2.8%` of 1-channel WSClean across the band (`tests/test_physics_group_b.py::test_h3_tapered_channel_psf_and_beams_scaling`).
- **(d)** Wide-fractional-band untapered cubes (`B / ν ≳ 0.2`) with strong frequency-dependent `-minuv-l`/`-maxuv-l` cuts (where untapered passes still use `ν̄ / ν` scaling rather than anchor refitting).

### Continuum MFS dirty/residual factorisation
- **(a)** Continuum dirty and CLEAN-residual previews factorise the band sum as `Σ_c s_c (S_c ⊛ B_c) ≈ (Σ_c s_c S_c) ⊛ (Σ_c s_c B_c)`.
- **(b)** Speed: one sky plane and one MFS dirty transfer instead of `n_f` separate 2-D convolutions.
- **(c)** Exact for `restored` views (single restoring beam) and flat-spectrum skies; omits spectral-PSF sidelobe residuals `I₁ · (B(ν) − B̄)` (unmeasured; flagged by `wideband_mfs` when `B / ν > 0.25`).
- **(d)** Steep-spectrum bright sources across wide fractional bands (`B / ν > 0.25`) in dirty or CLEAN-residual views.

### Wide restoring-beam extreme-zoom coarsening and 3-D FITS cube omissions
- **(a)** When `ceil(5.5 · max(σ_maj, σ_min)) + 1 > size / 2`, `_wide_restoring_params` coarsens the sky plane by stride `s` (`n_c ≤ 1024`, relaxing `min(σ)/s` down to `2.5 px` for extreme fan beams). Separately, 3-D FITS cube exports use the per-channel `2 × size` padded-grid path, omitting sources beyond `2 × size`, CLEAN residuals, and calibration errors.
- **(b)** Prevents periodic wrap ghosts at `zoom ≥ 512` while keeping memory bounded; avoids per-channel 5× padded sidelobe grids across hundreds of cube channels.
- **(c)** Tested on `10″`-tapered MID at `zoom = 512–1024` (off-centre edge `0.54767` vs exact `0.54772`) and a `30:1` fan beam (`300 × 10 px` sigma: `0.66%` edge error, sheet ratio `1.000000`; `tests/test_physics_group_a.py::test_h5_restoring_beam_no_wrap_or_clip_at_extreme_zoom`, `test_s3_h5_extreme_fan_beam_no_wrap_or_sheet_clip`).
- **(d)** Dirty 3-D FITS cubes containing bright sources outside the `2 × size` padded viewport, or cube exports where CLEAN residuals / calibration scatter are expected.

---

## 7. CLEAN residuals

### Unmasked Högbom-like CLEAN depth and split
- **(a)** Models deconvolution as unmasked single-scale Högbom CLEAN (`estimate/residuals.py::clean_depth`, `prepare_split`). `-auto-mask` (SKASim default `3.0 σ`) is recorded as unmodelled; `-multiscale` (default on in continuum) keeps the Högbom model as a conservative upper bound; overlapping sources are split independently; CLEAN never places spurious components on off-field sidelobes above `T`.
- **(b)** Interactive speed without running iterative minor/major deconvolution cycles.
- **(c)** Inside residual peaks stay in `0.80 T < peak ≤ 1.15 T` (`−20%` to `+15%`; `tests/test_residuals.py::test_inside_residual_stays_at_the_clean_depth`), though the spatial pattern is approximate.
- **(d)** Extended diffuse emission under `-multiscale` (actual WSClean residuals will be deeper than shown), heavily confused fields with overlapping sources, or unmasked fields where an off-field source's sidelobes exceed `T`.

### Sidelobe sampling budget (`MAX_SAMPLES`, `PAD`, `ZONE`, `EXACT_SOURCES`)
- **(a)** Each sidelobe grid uses `PAD = 5` view widths (`ZONE = 1.5`, giving a `≥ 3`-width wrap-free margin), up to `EXACT_SOURCES = 4,000` Fourier-placed compact components per level, `n_f ≤ 64` continuum frequencies, `MAX_SAMPLES = 6 × 10⁷` visibilities, and `0.1%` log-quantised single-channel frequency slabs.
- **(b)** Keeps cold sidelobe builds to a few seconds and memory bounded even on 307-station SKA-LOW arrays.
- **(c)** Against direct visibility sums, tested RMS error stays `< 8%` up to `0.97 × ZONE` on both `128 px` and `512 px` previews (`tests/test_residuals.py::test_residual_layer_matches_direct_sum`); `0.1%` channel slab quantisation (`estimate/residuals.py::SIDELOBE_FREQ_STEP = 0.001`, at most `0.05%` radial beam scale shift) keeps per-channel dirty peaks within `1%` of continuum (`tests/test_residuals.py::test_channel_dirty_peak_matches_the_continuum_view`). On ultra-wideband SKA-LOW (`300 MHz` at `200 MHz`, `n = 2560`), `MAX_SAMPLES` caps `n_f` to `43`, leaving weak concentric MFS grating rings (`0.00275 Jy/beam` peak, `0.00069 Jy/beam` RMS on a `1 Jy` source at `600″`, i.e., `~0.3%` peak, `0.07%` RMS; `handoff/work/physics-audit/REPORT.md`, F-15).
- **(d)** Ultra-wideband SKA-LOW `512 px` previews requiring sub-percent far-sidelobe fidelity, catalogues with `> 4,000` bright compact sources in one zone, or bright sources beyond `1.5` image widths of the phase centre (counted as `dropped`).

### Multi-level sidelobe ladder band limits and `K_bw` full-res RMS
- **(a)** At `zoom ≥ 8`, intermediate levels (`z = 4, 16, …` for dirty/residuals; `z = 4, 8, 16, …` for calibration) preserve mid-field high-`|u|` sidelobes while far sources beyond `z = 4` (`> 15.75′` on the `42′` MID default) stay on the full-field `z = 1` level (`10.5 kλ` at `256 px`). Off-view full-resolution RMS scales level variance using 64-bin radial `K_bw` bandwidth decorrelation over 16 `(S² / r²)`-weighted radius quantiles (`estimate/residuals.py::_dirty_rms_factor_bw`).
- **(b)** Raising the full-field level `n₀` to `5120` would cost `100 MB` per cached transfer, `412 ms` per pan, and hit `MAX_SAMPLES` (`handoff/work/calibration-errors/rms-truth/REPORT.md` §3).
- **(c)** Against exact 500-channel × 1,800-dump direct sums on default MID (`handoff/work/calibration-errors/REPORT.md` Round 2):
  - At `zoom = 16`, `6′` and `12′` sources reach `disp/Truth A = 1.005` / `1.004` (`corr = 0.985` / `0.989`) for residuals and `0.971` / `0.946` (`corr = 0.987` / `0.947`) for calibration.
  - At `zoom = 16`, a far `25′` source still sits on `z = 1` (`10.5 kλ`), giving `disp/Truth A = 0.831` (`corr = 0.841`) for residuals and `0.504` (`corr = 0.642`) for calibration.
  - Full-resolution `layer_rms_jy / Truth B` across all 8 tested `(2′–25′ × z1/z16)` cases lies in `0.940–1.084` (`0.994` paired on `2′ z16`) for residuals (`REPORT.md` Round 2 follow-up).
- **(d)** High-zoom (`zoom ≥ 16`) inspection of fine-scale sidelobes or calibration scatter generated by a bright source more than `~0.4` full-field widths away (which still renders at the `z = 1` UV cutoff).

---

## 8. Smearing

### Headline smearing check (Bridle & Schwab bandwidth erf + `SmearingModel` azimuthal-mean time retention)
- **(a)** `estimate_observation` reports `(R_bw, R_time)` at `primary_beam_half_power` and at the image edge of the active pass, `image_edge_<tag>` (emitting warning `smearing` whenever `min(R_bw, R_time) < 0.95`). `R_bw` keeps the closed-form Bridle & Schwab (1999) square-bandpass erf formula evaluated with the geometric-mean PSF `θ = √(θ_maj θ_min)` (`estimate/smearing.py::smearing`). `R_time` is computed by `estimate/smearing.py::headline_time_smearing`, which builds or reuses the cached `SmearingModel` (with OSKAR's effective dump interval `τ_eff = T / N_t`) and averages its time-only peak retention (`SmearingModel.time_retention_at`, equivalent to `exact_2d_boxcar_retention` with the bandwidth vector set to zero and whitened by the elliptical PSF `(θ_maj, θ_min, PA)`) over `72` uniformly spaced position angles (`36` antipodal pairs on `[0, π)`). The closed-form circumpolar quadratic in `smearing()` (`max(0, 1 − 1.22 × 10⁻⁹ · (r/θ)² · τ_eff²)`) is retained only as the rule of thumb for the isotropic far-sidelobe blur (`estimate/residuals.py::_smearing_sigma_arcsec`).
- **(b)** Captures declination foreshortening, array UV-velocity covariance, and elliptical PSF whitening without collapsing to zero at large loss, while reusing the cached `SmearingModel` in a few milliseconds instead of evaluating a full per-visibility direct sum over all baselines and dumps. Keeping `R_bw` as the closed-form Bridle & Schwab erf preserves the exact 1-D square-bandpass formula for a circular beam (differing from the elliptical-PSF bandwidth-only azimuthal mean by `< 0.001` on round beams and `~4%` on e-MERLIN's `2.2:1` PSF).
- **(c)** Validated against an independent direct visibility sum `Σ w_img · sinc((u̇ l + v̇ m) τ_eff) / Σ w_img` across 10 configurations (`handoff/work/smearing/REPORT.md`):
  - *Position-angle convergence:* `72` angles agrees with `36` to `≤ 7.4 × 10⁻¹²` and with `360` to `3.3 × 10⁻¹⁶`.
  - *Well-filled arrays (SKA-MID AA* `mid_cont`, `mid_hi`, and F-13 `2 s`; SKA-LOW AA* `low_cont`; VLA-A Dec `+30°` and `0°` at `10 s` and `2 s`):* `R_time` matches the MFS direct visibility sum within **`−0.17%` to `+0.69%`** (`≤ 0.0067` absolute).
  - *Sparse 6–7 station arrays at heavy smearing (e-MERLIN `1420 MHz`, Dec `+50°`, `4 h`, `8 s` dumps, `0.36°` FoV, `16384 px`, `robust = 0`, PSF `0.2422″ × 0.1096″`):* replaces the old quadratic clamp (`0.0000` at the SKASim HWHM and the image edge, `0.1898` at the physical HWHM) with **`0.611` / `0.519` / `0.447`** at the physical HWHM / image edge / SKASim HWHM (`r = 525″ / 648″ / 770″`). The reference depends on the imaging weights, because on 15–21 baselines the short Lovell–Mark2 baseline and the robust gains dominate:
    - against a direct sum with WSClean-like fine-grid Briggs `R = 0` weights (uv cell `1 / FoV`, 16 channels; orchestrator's independent script), `0.633` / `0.535` / `0.464` with Lovell and `0.500` / `0.417` at `648″` / `770″` without Lovell, the headline agrees within `−5%` to `+1%`;
    - against a direct sum with the planner's own Briggs gains (`sample_gain`, density grid capped at `N_d ≤ 2048`, i.e. `super_weight = 8` here, which shifts weight to long baselines on sparse 8k–16k-pixel tracks), `0.593` / `0.486` / `0.410` with Lovell and `0.422` / `0.342` without, the headline reads `+3%` to `+9%` high with Lovell and `+16%` to `+24%` (`+0.07`) high without;
    - with natural weights the direct sums rise by about `+0.1` with Lovell (Lovell's 40 Jy SEFD weights the short baseline heavily), so on sparse arrays treat the headline as uncertain by about `±0.05–0.1`. The model's own error at matched weights is `+1%` to `+9%` (Gaussian-PSF boxcar against the discrete sparse uv coverage), larger only under strongly core-suppressed weights (uniform, `robust < 0`).
- **(d)** Because `R_time` is an azimuthal mean, it hides strong position-angle anisotropy (for example, at `δ₀ = 0°` near transit, E–W offsets smear much more than N–S offsets — enable **Realistic smearing** in the sky preview to inspect local per-PA retention). On sparse, ring-like arrays (such as e-MERLIN) in the heavy-smearing regime (`R_time ≲ 0.5`), the result depends on the imaging weights by about `±0.05–0.1` (see (c)); the Gaussian-PSF boxcar approximation over-predicts the discrete visibility sum by `+1%–9%` at matched weights and up to `~0.07` under strongly core-suppressed weights. `R_bw` still uses the circular geometric-mean PSF `θ = √(θ_maj θ_min)`, slightly over-estimating retention (`~4%`) on strongly elongated beams.

### Realistic anisotropic smearing (`SmearingModel`)
- **(a)** Channel bandpasses (native MS width `df`) and correlator dumps (`τ_eff = T / N_t`, `estimate/smearing.py::effective_dump_time_s`, `build_smearing_model`) are uniform rectangular boxcars. Time smearing uses a 2-branch `Σ_uv`-orthogonal linear closure for `du/dH` (omitting `≥ 3rd`-moment baseline-to-baseline dispersion). Extended sources and FITS planes are smeared on 50%-overlapping Hann tiles with piecewise-constant kernels (`stride` 16–96 px). Non-coplanar `w`-term smearing and time-varying primary-beam rotation are omitted.
- **(b)** Keeps smeared previews interactive without per-visibility UV evaluation.
- **(c)** Matches 96-sub-dump direct visibility integrations across `δ₀ ∈ [−80°, +45°]` and `PA ∈ [0°, 90°]` on 4 h tracks to `0.00%–6.1%` (`0.00%–5.5%` at `δ₀ = +45°`; `handoff/work/gemini-fixes/REPORT.md` §S1). Exact 2-D joint retention `exact_2d_boxcar_retention` matches exact 2-D parallelogram Gaussian integrals to `< 1e-6` (`tests/test_physics_group_a.py::test_m1_joint_2d_retention_collinear_vs_orthogonal`). Point-like NUFFT has `~2 × 10⁻⁴` relative L2 error (`estimate/smearing.py::_nufft1_2d_rfft`).
- **(d)** Shaped (non-rectangular) channel responses (e.g., Hanning-smoothed spectra), extreme non-coplanar `w`-smearing, or sources whose smearing length changes by more than several beams inside a single 16-pixel tile.

---

## 9. Calibration errors

### Direction-independent, frequency-independent scalar gains
- **(a)** Draws one random scalar gain `g = (1 + a) exp(i φ)` per antenna per solution interval, constant across frequency and identical across Stokes `I, Q, U, V`. Assumes no self-calibration, no static+fast two-component floor, no bandpass/delay slope across frequency, no polarisation leakage (D-terms), and no direction-dependent errors (pointing, primary-beam errors, ionosphere).
- **(b)** Models the dominant direction-independent residual gain-error floor with minimal parameters (`amp_rms_pct`, `phase_rms_deg`, `interval_s`, `seed`) and keeps transfers reusable across beam models.
- **(c)** Against exact direct-sum visibilities (32 MID stations, 600 s, 25 MHz, 1 dump/solution): relative pixel RMS error is `1.88%–2.05%` on the finest level and `4.61%–6.58%` for outside sources (`handoff/work/calibration-errors/REPORT.md`).
- **(d)** Ionosphere-limited SKA-LOW observations, pointing-limited high-frequency dishes, wide-band observations where gains vary across frequency (spectral gain variation further decorrelates channels and lowers true continuum scatter), or polarisation leakage studies.

### Sub-band midpoint UV-cut evaluation in calibration transfers
- **(a)** `estimate/calerrors.py::_build_transfers` evaluates `_sample_gain_scaled` once per density sub-band `band` at `band_mean_scale[band]` (with `density_scale = ref_scales[band]`) rather than per individual frequency `f_scales[k]`.
- **(b)** Speed: avoids multiplying the per-chunk gain lookup cost by up to `64 / 5` on multi-frequency MFS passes.
- **(c)** Exact (`corr ≥ 0.9985`) on single-channel and narrowband passes and accurate (`corr = 0.9969`, `rel_l2 = 8.24%`) on wideband `50–350 MHz` tapered MFS, but on `150%` fractional-bandwidth MFS (`50–350 MHz`, `n_f = 30`) with hard step UV cuts (`-minuv-l 500 -maxuv-l 5000`), grouping frequencies into 5 sub-band midpoints leaves `rel_l2 = 24.1%` (`corr = 0.9714`) vs per-frequency `direct_sum` (review NIT-2).
- **(d)** Ultra-wideband continuum MFS calibration-error previews combining `B / ν ≳ 0.5` with hard `-minuv-l` / `-maxuv-l` step cuts.

### `K_orth` full-resolution RMS and fringe-diagonal predicted DR
- **(a)** `K_orth` assumes (i) frequency-independent gains, (ii) a flat continuum bandpass and flat source spectra within the decorrelation kernel, (iii) azimuthal isotropy and `u̇ ⊥ u` orthogonality, and (iv) fringe-diagonal independence across baselines and intervals; image-model-only levels approximate source positions from model footprints. Predicted DR (`DR_pred`, labelled `≈`) additionally omits bandwidth/interval decorrelation and shared-antenna covariances (`estimate/calerrors.py`).
- **(b)** Streaming `O(N_b)` 64-bin histograms add zero extra UV passes and `~2 KB` per cached transfer cell (`1.65 ms` evaluation).
- **(c)**
  - **`K_orth` vs exact 500-ch × 1,800-dump Truth B (`REPORT.md` Round 2 follow-up):** all 8 `(2′–25′ × z1/z16)` MID cases lie in `0.882–1.031` (paired `0.897–1.025`); wideband `f_k` on MID (`800 MHz @ 1360 MHz`) and LOW (`300 MHz @ 200 MHz`) matches exact 2-D quadrature within `0.10%–0.25%` (`tests/test_calerrors.py::test_k_orth_wideband_matches_exact_quadrature`). Azimuthal UV foreshortening at low declination introduces `~10%–15%` PA dependence.
  - **`DR_pred` vs exact pointwise ensemble DR (`REPORT.md`, 512 seeds, 28 stations):** within `±0.007°` of a bright source, shared-antenna covariances make exact local DR `~1.6×` lower than `DR_pred` (`106` vs `174` full track; `320` vs `506` at 60 s; `872` vs `1,365` at 1 dump). Far away (`±0.35°`), bandwidth/time decorrelation makes exact wide-field DR `1.4×–2.6×` higher than `DR_pred` (`459` vs `174` full track; `748` vs `506` at 60 s; `1,889` vs `1,365` at 1 dump).
- **(d)** Interpreting `DR_pred` as the exact dynamic range immediately adjacent to a bright source (expect `~1.6×` worse locally) or across a wide decorrelated field (where measured DR is higher); or very low-declination snapshots with strongly elliptical UV coverage where `u̇ ⊥ u` degrades.

---

## 10. Other diagnostics

### Largest angular scale (`LAS = 0.983 / q₀₅`)
- **(a)** Uses the natural-weighted 5th percentile of projected baseline lengths in wavelengths (200-bin log histogram on the display UV sample) with provisional constant `0.983`.
- **(b)** Standard planning heuristic sensitive to actual track foreshortening and `-minuv-l` cuts.
- **(c)** Provisional; uncalibrated against full SKASim imaging recovery (planned for Phase 5 comparisons).
- **(d)** Judging exact flux recovery of diffuse emission near `LAS`, which depends strongly on weighting (`robust < 0` shrinks the effective LAS) and deconvolution (`-multiscale`), whereas `LAS` here uses natural weights.

### Unweighted continuum MFS dilution for spectral cubes in `model_detectability`
- **(a)** When a `spectral_cube` model is evaluated on a `continuum` MFS pass, `estimate/smearing.py::model_detectability` averages in-band channels with uniform `1 / n_channels` weights rather than wideband imaging `subband_shares`.
- **(b)** Keeps cube detectability simple and independent of sub-band discretisation; exact on narrow/moderate bands where sub-band shares are nearly uniform.
- **(c)** Minor accepted approximation (review NIT-5): for a narrow line inside an ultra-wide fractional band (`B / ν ≳ 0.5`) with strongly non-uniform sub-band weights (e.g., strong UV cuts or steep Briggs density gradients across the band), the true MFS weight of the line's sub-band can differ from `1 / n_channels`.
- **(d)** Estimating exact continuum MFS S/N of a narrow spectral line embedded in an ultra-wideband pass with heavily frequency-dependent UV weights.

### Ionosphere and Measurement Set size
- **(a)** `low_ionosphere` is a heuristic warning (`ν < 200 MHz` and `B_max > 10 km`); thermal noise, PSF, and sky previews do not simulate ionospheric phase screens. `ms_size_bytes` estimates uncompressed CASA MS storage (`120 + n · (48 + 32 · has_images)` bytes/row).
- **(b)** No propagation simulator in the dependency-light planner; simple per-row storage formula.
- **(c)** Unmeasured; actual MS size varies with storage manager, polarisation count (formula assumes 4 correlations in 32 B complex64 `DATA`), and auxiliary columns (`CORRECTED_DATA`).
- **(d)** Quantitative SKA-LOW/LOFAR image fidelity below 200 MHz on `> 10 km` baselines (requires full simulation with ionospheric screens), or tight disk-quota budgeting where `CORRECTED_DATA` adds another `32 B/channel/row`.

---

## 11. Known limitations pending review

The committed codebase currently exhibits the following verified limitation:

- **Missing bundled SEFD tables (`LOFAR`, `ATCA`, `ALMA`, `CARMA`, `SMA` — `registry.py::station_sefds`):** None of these five observatories has a bundled SEFD table. Enabling `noise_injection` requires a `sefd_file` (`NoiseInjectionConfig` rejects `sefd_file=None`). When `allow_external_paths=True` (Python CLI or library, and verified direct loopback HTTP requests to `skasim-planner serve` without `--disable-local-paths`), a missing local `sefd_file` emits error `missing_sefd_file`; when `allow_external_paths=False` (non-loopback or forwarded HTTP requests, `--disable-local-paths`, or a default `create_app()`), the path is left unchecked (info `external_paths_unchecked`, `run.sefd = None`). In both cases `estimate_observation` raises `ValueError` (HTTP 422) unless a readable local `sefd_file` was loaded.
