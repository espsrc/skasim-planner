# Showcase Gallery Reproduction Guide

This guide walks through reproducing the five published science cases from the [`skasim-gallery`](https://espsrc.github.io/skasim-gallery/) inside `skasim-planner` — both via the interactive web UI (**Config → Open a file** / **Load from server path**) and via the CLI (`validate`, `estimate`, `wsclean-commands`).

Each showcase compares `skasim-planner`'s analytical/Fourier estimates directly against the published full OSKAR + WSClean simulations, and highlights the places where `skasim-planner` intentionally differs from or defers to `skasim` 0.5.

---

## Quick comparison: planner estimates vs. gallery simulations

All numbers below are evaluated directly from the published `skasim-gallery` JSON configurations (using `track_mode="skasim_culmination_start"` where noted to match SKASim's default `start_time=null` behaviour):

| Gallery case | Setup | Gallery natural RMS | Planner natural RMS | Gallery cleaned RMS | Planner weighted RMS | Gallery beam | Planner PSF |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Case 1 — MIGHTEE** | MeerKAT, 4 h, $R=-1$ | `1.38 µJy` | `1.38 µJy` | `5.63 µJy` | `5.71 µJy` (+1.4%) | `5.94″ × 4.06″` | `5.94″ × 4.53″` |
| **Case 1 — MIGHTEE** | SKA-MID AA\*, 4 h, $R=-1$ | `0.58 µJy` | `0.58 µJy` | `1.78 µJy` | `1.73 µJy` (−2.8%; `1.79 µJy` at culmination start) | `1.52″ × 0.94″` | `1.43″ × 1.26″` (`1.16″ × 0.83″` at culmination start) |
| **Case 1 — MIGHTEE** | VLA B, 4 h, $R=0$ | `3.18 µJy` | `3.18 µJy` | — | `4.60 µJy` | `3.8″ × 2.9″` | `3.59″ × 3.02″` (`3.86″ × 3.13″` at culmination start) |
| **Case 1 — MIGHTEE** | VLA D, 4 h, $R=0$ | `3.18 µJy` | `3.18 µJy` | — | `4.97 µJy` | `40.0″ × 29.1″` | `37.4″ × 30.7″` (`39.7″ × 31.6″` at culmination start) |
| **Case 2 — Polarization** | SKA-LOW AA\*, 175 MHz, 2 h, Stokes I & V (`-beam-size 20`) | — | `22.2 µJy` *(Braun-anchored)* | `25.6 µJy` *(4532 Jy custom SEFD)* | `31.0 µJy` *(Braun-anchored)* | `20.0″ × 20.0″` | `20.0″ × 20.0″` *(forced restoring beam)* |
| **Case 3 — Staged delivery** | SKA-MID AA0.5, 1 h, $R=-2$ | `40.55 µJy` | `40.55 µJy` | `49.47 µJy` | `50.95 µJy` (+3.0%) | `11.68″` | `29.5″ × 14.2″` *(4-dish sparse PSF)* |
| **Case 3 — Staged delivery** | SKA-MID AA1, 30 min, $R=-2$ | `26.55 µJy` | `26.55 µJy` | `42.95 µJy` | `41.36 µJy` (−3.7%) | `15.81″` | `36.9″ × 18.4″` *(8-dish sparse PSF)* |
| **Case 3 — Staged delivery** | SKA-MID AA2, 10 min, $R=-2$ | `5.42 µJy` | `5.42 µJy` | `12.42 µJy` | `12.40 µJy` (−0.2%) | `0.95″` | `0.88″ × 0.79″` |
| **Case 3 — Staged delivery** | SKA-MID AA\*, 10 min, $R=-2$ | `2.83 µJy` | `2.83 µJy` | `8.29 µJy` | `8.25 µJy` (−0.5%) | `1.14″` | `1.42″ × 1.00″` |
| **Case 3 — Staged delivery** | SKA-MID AA4, 10 min, $R=-2$ | `1.97 µJy` | `1.97 µJy` | `4.84 µJy` | `4.83 µJy` (−0.2%) | `0.40″` | `0.44″ × 0.42″` |
| **Case 4 — Redshift ($z=0.5$)** | Arp 299, Band 2 / 5a / 5b, 10 min, $R=-2$ | fixed vis. noise | `0.07` / `0.18` / `0.18 µJy` | — | `0.59` / `0.60` / `0.49 µJy` | — | `1.24″×0.29″` / `0.15″×0.09″` / `0.17″×0.13″` |
| **Case 5 — HI kinematics** | pyHIARD $i = 10^\circ / 45^\circ / 80^\circ$, 20 min, 256 ch, $R=1$ | — | — | `0.59–1.07 mJy/ch` *(corrected SEFD)* | `0.81 / 0.52 / 0.45 mJy/ch` *(AA\* Band 2 SEFD)* | — | `7.09″ × 5.37″` |

!!! note "Track timing (`start_time: null`)"
    When `observation.start_time` is omitted, `skasim-planner` centres the track on transit by default (giving symmetric uv coverage), whereas `skasim` 0.5 starts at culmination (`HA = 0`). To match SKASim's exact PSF orientation and ellipticity in CLI runs, pass `--track-mode skasim_culmination_start`, or set an explicit UTC `start_time` in **Beam & track** so both tools simulate the identical hour-angle range.

---

## Case 1 — MIGHTEE deep field (MeerKAT, SKA-MID AA\*, VLA B/D)

**Reference configs:** `case1-mightee/config/mightee_{meerkat,ska1mid,vla_B,vla_D}.json`

**What it exercises:** Cross-facility comparison at matched 4 h integration time, bundled L-band / Band 2 SEFD tables with custom correlator efficiencies ($\eta_c = 0.98, 0.95, 0.93$), multi-pass WSClean + OSKAR-dirty configs, and `-no-update-model-required` passthrough flags.

### Steps in `skasim-planner`

1. Open **Config** (`5`) → **Open a file** (or **Load from server path** on localhost) and select `mightee_ska1mid.json` (or `mightee_meerkat.json`, `mightee_vla_B.json`, `mightee_vla_D.json`).
2. If you have the sky catalogue `data/mightee-dr1-trecs-0p2deg.json` next to the config, localhost import loads all 10,119 components automatically; otherwise generate a synthetic T-RECS-like background in **Target & sky models → Add background sources** to explore confusion and sidelobes.
3. Switch between the imaging passes (`wsclean-r0p5`, `wsclean-r-1`, and `dirty`) in the **Imaging passes** section or the Results header to compare the Briggs weighting penalty ($\times 1.14$ at $R=0.5$ vs $\times 2.98$ at $R=-1.0$ on SKA-MID AA\*).
4. Inspect the exact WSClean commands from the CLI or **Config → WSClean commands**:

```bash
skasim-planner estimate case1-mightee/config/mightee_ska1mid.json --pass wsclean-r-1 --track-mode skasim_culmination_start
skasim-planner wsclean-commands case1-mightee/config/mightee_ska1mid.json --text
```

**Expected diagnostics:**

- `centred_track` (Warning) if using the default centred track without `start_time`.
- `image_geometry` (Info/Warning) on `wsclean-r0p5` / `wsclean-r-1` because SKASim compares pixel size against $\lambda/B_{\max}$ (`0.437″`), while the fitted robust `0.5` / `-1` beams (`3.74″` / `1.26″`) are well sampled (`5.3` / `3.6 px` per beam).

---

## Case 2 — Circular polarization in the confusion limit (SKA-LOW AA\*)

**Reference config:** `case2-polarization/config/ska_low_175mhz_stokes_iv.json`  
**Sky model:** `data/sky_model_64ch_2h.json` (60,462 unpolarized T-RECS sources + 2 circularly polarized sources `POL_A` and `POL_B` with $V = +205\,\mu\mathrm{Jy}$ and $V = -129\,\mu\mathrm{Jy}$).

**What it exercises:** Dual-pass Stokes I + Stokes V imaging (`-pol I` / `-pol V`), forced circular restoring beam (`-beam-size 20`), Gaussian uv taper (`-taper-gaussian 5asec`), and legacy `observation.integration_time_s: 20`.

### Steps in `skasim-planner`

1. Import `ska_low_175mhz_stokes_iv.json` via **Config → Load from server path** (localhost) or run from the CLI:

```bash
skasim-planner validate case2-polarization/ska_low_175mhz_stokes_iv.json
skasim-planner estimate case2-polarization/ska_low_175mhz_stokes_iv.json --pass stokes-v-20arcsec
skasim-planner wsclean-commands case2-polarization/ska_low_175mhz_stokes_iv.json --text
```

2. `skasim-planner` automatically maps the legacy `observation.integration_time_s: 20` field to **Dump τ = 20 s** (`360` dumps over 2 h), raises the `ignored_integration_time` warning, and omits `integration_time_s` on export so `skasim` 0.5 accepts the exported JSON.
3. In the **Sky** tab (`1`), switch the active imaging pass between `stokes-i-20arcsec` and `stokes-v-20arcsec`:
   - In **`stokes-i-20arcsec`**, the field is crowded with thousands of unpolarized T-RECS sources.
   - In **`stokes-v-20arcsec`**, the planner automatically switches the preview and detectability calculation to **Stokes V** (using signed flux and `|V|` significance), revealing the positive (`POL_A`) and negative (`POL_B`) circularly polarized sources cleanly above the thermal noise floor with a `20″ × 20″` restoring beam.

!!! warning "Custom SEFD file (`noise-sefd/ska-low-aastar-200mhz-sefd.json`)"
    The gallery run injected a custom flat `4532 Jy` station SEFD table (`noise-sefd/ska-low-aastar-200mhz-sefd.json`) that is not shipped inside `skasim` 0.5. When that file is absent, `skasim-planner` reports `missing_sefd_file` (Error) and falls back to its temporary placeholder LOW SEFD model (`braun2019_anchored` by default, or `skasim_flat` at `5283.2 Jy` with `--low-model skasim_flat`). Replace `sefd_file` with `data/sefd/ska-low-aastar-200mhz-300mhzbw-sefd.json` (or your own SEFD JSON) before running `skasim`.

---

## Case 3 — SKAO staged delivery (SKA-MID AA0.5 → AA4)

**Reference configs:** `case3-staged-delivery/config/ska1mid_{aa05,aa1,aa2,aastar,aa4}_lband.json`  
**Sky model:** `data/SDC1_560_1400_10uJy.json` (80,095 SKA Data Challenge 1 components with per-source spectral indices).

**What it exercises:** Comparing all five SKA-MID staged assemblies (`4`, `8`, `64`, `144`, and `197` dishes) on an `8192 × 8192` image over `0.6°` with Briggs $R=-2$, multiscale scales `[0, 6, 12, 24, 48, 96]`, and per-assembly Band 2 SEFD tables.

### Steps in `skasim-planner`

1. Load any of the five configs (`ska1mid_aa05_lband.json` through `ska1mid_aa4_lband.json`).
2. `skasim` 0.5 ships only the AA\* Band 2 SEFD table (`data/sefd/ska-mid-aastar-band2-sefd.json`). For AA0.5, AA1, AA2, and AA4, `skasim-planner` recognizes the gallery SEFD paths (`data/sefd/ska-mid-aa{05,1,2,4}-band2-sefd.json`), computes the exact per-dish Band 2 SEFDs (`303.85 Jy` SKA 15 m, `461.23 Jy` MeerKAT 13.5 m), logs `generated_sefd_file` (Info), and packages the matching JSON table directly inside the downloaded `.zip` **Run bundle**.
3. Open **Array & PSF** (`3`) as you step from **AA0.5** to **AA4** to watch the uv coverage fill in and the synthesised beam tighten from `~29″` (AA0.5) to `0.44″` (AA4), while natural RMS drops from `40.55 µJy/beam` to `1.97 µJy/beam`.
4. Download the **Run bundle (`.zip`)** from **Config** (`5`): every assembly produces a self-contained directory that validates directly in `skasim` 0.5.

---

## Case 4 — Redshifted radio galaxies (Arp 220 & Arp 299 across Bands 2, 5a, 5b)

**Reference configs:** `case4-redshift-galaxies/config/band{2,5a,5b}/arp299_ska1mid_band*_z0.50.json`  
**Sky models:** CASA pagedimage `.model` directories (`data/Arp299_{1.35,5,11.85}GHz_z0.50.model`).

**What it exercises:** Pure-Python CASA `.model` directory loading (`casa_taylor_terms`, no `casacore` needed), Band 5a/5b automatic exclusion of MeerKAT 13.5 m dishes (`144 → 80` SKA 15 m dishes), fixed per-visibility OSKAR noise (`noise_rms_start` / `noise_rms_end`), comma-separated phase centres (`"0h0m0s, +0d0m0.0000s"`), and advanced WSClean multiscale passthrough flags (`-multiscale-scale-bias`, `-multiscale-gain`, `-multiscale-max-scales`, `-clean-border`).

### Steps in `skasim-planner`

1. Import `arp299_ska1mid_band2_z0.50.json`, `band5a`, or `band5b` via **Config → Load from server path** (localhost), or upload the CASA `.model` directory via **Target & sky models → Browse folder**.
2. Notice the automatic **Band 5 receiver check** (`band_excludes_meerkat`): at `6.55 GHz` (Band 5a) and `11.85 GHz` (Band 5b), the 64 MeerKAT dishes have no Band 5 receiver and are excluded from the uv coverage, PSF, and primary beam, leaving 80 SKA 15 m dishes.
3. Zoom into the **Sky** tab (`1`) (or click **Go to model…**) to inspect the rescaled Arp 299 merger morphology against the `0.02°` (`72″`) Band 2 / 5a / 5b beams.

**Intentional differences / caveats:**

- **Cosmological rescaling** ($\theta(z)$, luminosity distance dimming, K-correction, and SFR evolution) is performed upstream when generating the input `.model` images; `skasim-planner` previews and validates the resulting sky models directly.
- **`casa_taylor_terms` deprecation:** `skasim` 0.5 marks the CASA `ft` backend as deprecated (`deprecated_casa_ft` warning) and does not allow combining `casa_ft` with other model entries. For new simulations, prefer FITS `continuum_i_alpha` with `wsclean_predict`.
- **Unmodelled WSClean flags:** `-multiscale-scale-bias`, `-multiscale-gain`, `-multiscale-max-scales`, and `-clean-border` are preserved verbatim in `wsclean_command` and `wsclean_commands.sh`, and flagged with `wsclean_flags_not_in_estimates` because the analytical CLEAN residual preview does not model per-scale bias tuning.

---

## Case 5 — HI gas kinematics in spiral galaxies (pyHIARD 3D cubes)

**Reference configs:** `case5-hi-kinematics/config/hi_galaxy_model1_i{10,45,80}_ska_mid_lband.json`  
**Sky models:** 3D HI FITS cubes (`data/hi_galaxy_model1_i{10,45,80}_0p75arcsec.fits`, up to `609 MB` at $i = 80^\circ$).

**What it exercises:** Large 3D spectral-line cubes (`189–609` channels × `512 × 512` pixels), legacy `CTYPE3 = 'VELO-HEL'` radio-Doppler headers with `ALTRVAL`/`RESTFRQ`, automatic cube mode (`spectral_mode = "auto"` → `"cube"`), per-channel spectrum inspection, and `BARYCENT` spectral-frame diagnostics.

### Steps in `skasim-planner`

1. Import any of the three inclination configs (`i10`, `i45`, or `i80`) via localhost **Load from server path** or CLI:

```bash
skasim-planner estimate case5-hi/hi_galaxy_model1_i45_ska_mid_lband.json
skasim-planner wsclean-commands case5-hi/hi_galaxy_model1_i45_ska_mid_lband.json --text
```

2. `skasim-planner` resolves the `VELO-HEL` axis against `ALTRVAL` and `RESTFRQ` using the radio Doppler convention ($\nu = \nu_0(1 - v/c)$), placing all three cubes cleanly inside their observing bands (`1393.39–1394.58`, `1392.51–1395.45`, and `1392.06–1395.91 MHz`).
3. Switch to the **Spectrum** tab (`2`) to inspect the double-horned HI velocity profile against the $5\sigma$ per-channel sensitivity threshold, then click individual channels to scrub the rotating disc in the **Sky** tab (`1`) or export a **3-D FITS preview cube**.

**Important `skasim` 0.5 caveats surfaced by the planner:**

- **Velocity axis (`cube_velocity_axis` error):** `skasim-planner` previews `VELO-HEL` / `VRAD` / `VOPT` cubes in memory, but `skasim` 0.5 strictly requires `CTYPE3 = 'FREQ'` on disk. Convert the cube's spectral axis to `FREQ` (Hz) before running `skasim`.
- **Multiscale disabled in cube mode (`cube_disables_multiscale` warning):** Although the gallery configs specify `"multiscale": true` and `"multiscale_scales": [0, 3, 9, 27, 81]`, `skasim` 0.5's `resolve_wsclean_img_config` forces `multiscale = False` and drops `multiscale_scales` whenever `spectral_mode == "cube"`. Both the diagnostic check and `wsclean-commands` warn you explicitly.
- **Spectral frame (`cube_specsys_topocentric` warning):** The pyHIARD cubes carry `SPECSYS = 'BARYCENT'`, whereas `skasim` 0.5 treats cube frequencies as topocentric without Doppler shifting.
- **Local memory limit:** Localhost sessions and CLI commands allow decoded FITS cubes up to **1 GiB** (sufficient for the `609 MB` $i=80^\circ$ cube), while remote HTTP uploads remain capped at `256 MB` per file / `512 MB` per session by default.
- **Custom SEFD path:** The gallery configs reference `noise-sefd/ska-mid-aastar-band2-corrected-sefd.json`. For a runnable `skasim` 0.5 bundle, switch `sefd_file` to the bundled `data/sefd/ska-mid-aastar-band2-sefd.json` (or supply your custom SEFD file).

---

## Note on SEFD tables

Per `skasim` architecture, authoritative multi-band station SEFD tables belong upstream in `espsrc/skasim`. `skasim-planner` mirrors `skasim`'s bundled tables verbatim (`SKA-MID-AAstar` Bands 1, 2, 5a, 5b; `SKA-LOW-AAstar` 200 MHz; MeerKAT, VLA, and e-MERLIN L-band) and uses clearly tagged temporary fallback/estimate SEFDs (such as the Braun-anchored SKA-LOW model and literature defaults for LOFAR, ATCA, ALMA, CARMA, and SMA) until those tables migrate upstream into `skasim`.
