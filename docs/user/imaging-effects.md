# Imaging Effects

The **Imaging effects** section (bottom of the left setup panel) controls the primary-beam model and three optional experimental physical layers applied to the **Sky** preview and FITS exports.

!!! note "Planner-only scope"
    Settings in **Imaging effects** (primary beam model, realistic smearing, CLEAN residuals, and calibration errors) affect the planner's **Sky** preview, detectability/PB readouts, and FITS exports, and are saved in planner sessions — they are **not** written into exported SKASim JSON configurations.

<figure markdown="span">
  ![Annotated Imaging effects section with Realistic smearing, CLEAN residuals, and Calibration errors enabled](../assets/screenshots/annotated/setup-effects.webp){ .screenshot }
  <figcaption><strong>Imaging effects</strong> section with all three experimental layers enabled.</figcaption>
</figure>

1. **Scope indicator** — reminds you that these controls affect only the planner's sky preview and FITS exports.
2. **Primary-beam model** — switch between **Physical (Estimate)** and **SKASim 0.5 parity**.
3. **Realistic smearing** — toggles 2-D anisotropic bandwidth and time-average smearing.
4. **CLEAN residuals** — toggles uncleaned sidelobe residuals in the **Restored** view.
5. **Calibration errors** — toggles per-antenna scalar amplitude and phase gain scatter.
6. **Calibration quality presets** — **Good**, **Typical**, **Poor**, or **Custom** gain RMS presets.
7. **Gain rms** — per-antenna amplitude (%) and phase (°) scatter.
8. **Solution interval** — coherence duration of antenna gains, with **1 dump** and **Full track** shortcuts.
9. **Calibration seed** — integer seed for reproducible gain realizations.
10. **Effect summary** — live readout of smearing retention/streak, CLEAN depth/residual RMS, and predicted vs measured dynamic range.

---

## Primary beam model

Choose between two primary-beam models:

- **Physical (Estimate)** *(default)*: uses cited per-station-type primary beams (`data/primary_beams.json`) — cosine-taper FEKO/katbeam patterns for SKA-MID and MeerKAT, planar foreshortened Airy beams for SKA-LOW and LOFAR, Perley (2016) even polynomials for VLA, Stevens / MIRIAD inverse polynomials for ATCA, and dish-specific patterns for e-MERLIN (Lovell/Mk2/Cambridge/25 m), ALMA, SMA, and CARMA. Heterogeneous arrays combine baseline classes using the active imaging pass's visibility weights.
- **SKASim 0.5 parity (SKASim rule)**: uses SKASim 0.5's single-diameter Gaussian voltage beam (reference width in degrees $F = \max(\mathrm{degrees}(1.25\,\lambda_{\mathrm{ref}}/D_{\mathrm{registry}}),\ \mathrm{FoV}_{\max})$), which is $13\%\text{–}27\%$ narrower than physical beams at minimum field and widens whenever an imaging pass exceeds the diffraction field. Use this mode only when predicting SKASim 0.5's exact current output.

Switching **Primary beam** reuses the cached PSF, UV gridding, and calibration transfers, rebuilding only sky-dependent planes.

---

## Realistic smearing

Toggle **Realistic smearing** to simulate anisotropic **bandwidth smearing** (over the native MS channel width $\Delta\nu$) and **Earth-rotation time-average smearing** (over OSKAR's effective dump interval $\tau_{\mathrm{eff}} = T / N_t$) in both **Restored** and **Dirty** views, CLEAN splits, and 2-D/3-D FITS exports.

- **What it shows:** Off-axis compact sources stretch radially (bandwidth) and tangentially/anisotropically along the UV-track velocity vector (time) and lose peak brightness while conserving integrated flux.
- **Readout:** Displays **`min. peak retained`** (%) and **`max. streak`** (arcsec) across the displayed view, with a hover tooltip splitting bandwidth vs time retention.
- **How it differs from the headline check:** The **Beam & track** table reports the closed-form Bridle & Schwab bandwidth retention and the azimuthal-mean time retention, whereas **Realistic smearing** resolves full 2-D position-angle anisotropy (critical near $\delta = 0^\circ$ or on elongated beams).

---

## CLEAN residuals

Toggle **CLEAN residuals** to model deconvolution in the **Restored** view (note: the **Dirty** view *always* renders uncleaned sidelobes through the full-sky sidelobe ladder regardless of this toggle).

- **How it works:** Estimates the Högbom-like CLEAN stopping depth $T$ from `-threshold`, `-auto-threshold × σ_img` (SKASim default `0.3 σ`), and `clean_iterations` at loop gain `-gain` (default `0.1`). Flux inside the imaged FoV above $T$ is restored with the clean beam; flux inside the FoV below $T$ plus **all sources outside the imaged FoV** (within $1.5\times$ image widths) are convolved with the dirty PSF on a wrap-free multi-level sidelobe ladder.
- **Readout:** Reports **CLEAN depth** $T$, full-resolution residual **rms** (Jy/beam), count of sources **outside the field** (and any far sources beyond $1.5$ image widths **omitted**), plus a reminder (*"Depth assumes Högbom CLEAN"*) whenever `-multiscale` is active.
- **Interaction with colour scale:** In **Image** $\sigma$-reference mode, the full-resolution residual RMS combines in quadrature with thermal noise $\sigma_{\mathrm{img}}$ to anchor Auto stretch and $\sigma$ contours.

<figure markdown="span">
  ![Comparison of Model × PB, Restored, Restored with CLEAN residuals, and Dirty image products on the FR II radio galaxy](../assets/screenshots/annotated/compare-image-products.webp){ .screenshot }
  <figcaption>Four sky-preview image products zoomed 4× on the demo FR II radio galaxy (SKA-MID AA*, Band 2).</figcaption>
</figure>

1. **Model × PB** — sky model attenuated by the primary beam before interferometric filtering.
2. **Restored** — ideal CLEAN restoration: model convolved with the fitted restoring beam plus thermal noise.
3. **Restored + CLEAN residuals** — **CLEAN residuals** enabled, adding dirty-beam sidelobes from uncleaned flux below the stopping depth and off-field sources.
4. **Dirty** — full-sky model convolved with the dirty PSF (full sidelobe structure) plus thermal noise.

---

## Calibration errors

Toggle **Calibration errors** to simulate direction-independent scalar per-antenna amplitude and phase gain errors in **Restored** and **Dirty** views and 2-D FITS exports (omitted from 3-D FITS cube exports).

### Controls

- **Quality presets:**
  - **Good:** `1%` amplitude RMS, `1°` phase RMS
  - **Typical** *(default)*: `2%` amplitude RMS, `5°` phase RMS
  - **Poor:** `5%` amplitude RMS, `15°` phase RMS
  - **Custom:** enter any **Gain rms** (`0–100%`, `0–180°`)
- **Solution interval:** duration over which each antenna holds a constant random gain (clamped to `[τ, T_track]`), with quick buttons for **1 dump** (uncorrelated dump-to-dump) and **Full track** (static antenna error across the whole observation). Default: `60 s`.
- **Seed:** non-negative integer (`default 1`) for reproducible gain realisations.

### Readout

- **DR predicted (`≈`) vs measured:** Predicted DR is the single-source fringe-diagonal analytical estimate before bandwidth/interval decorrelation and shared-antenna covariances. Measured DR divides the brightest apparent peak inside the ladder zones by the decorrelation-corrected full-resolution calibration scatter RMS (`K_orth`).
- **Layer rms:** Full-resolution calibration scatter RMS expressed as a multiple of thermal $\sigma$ (or Jy/beam when noiseless). If `Layer rms > 1σ`, your observation is dynamic-range-limited rather than thermal-noise-limited.

!!! tip "PB correction & Imaging effects"
    When **PB corrected** is enabled in the Sky tab, the division by $P_{\mathrm{eff}}(l, m)$ applies to the **entire** final plane — signal, CLEAN residuals, calibration scatter, and thermal noise — while the summary RMS and DR numbers in **Imaging effects** remain in apparent (uncorrected) units.
