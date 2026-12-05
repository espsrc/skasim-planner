# Assumptions & Limitations

`skasim-planner` achieves interactive speeds (milliseconds to seconds) by replacing full visibility synthesis with analytical and Fourier-plane approximations. This page summarises the key assumptions, their equations, and **when each approximation fails**.

For measured error bounds, regression test references, and every low-level edge case, see the exhaustive developer specification in [Assumptions (Exhaustive)](../assumptions.md).

---

## 1. Flat-sky, coplanar ($w = 0$) imaging

**Assumption:** Baseline projection computes $(u, v)$ and omits non-coplanar phase curvature $\exp\bigl(-2\pi i\, w (\sqrt{1 - l^2 - m^2} - 1)\bigr)$. All sky previews, CLEAN splits, and calibration-error layers operate as 2-D flat-sky convolutions in SIN direction cosines $(l, m)$.

**When it fails:** Very wide fields ($\theta \gtrsim 1^\circ\text{–}5^\circ$) on non-coplanar arrays (such as SKA-LOW or long-baseline SKA-MID snapshots far from zenith) where the Fresnel term $w\,\theta^2 / 2 \gtrsim 0.1$ wavelengths causes off-axis phase errors and PSF distortion that require WSClean w-gridder/w-stacking.

---

## 2. Thermal noise & SEFD models

**Assumption:** Constant correlator efficiency $\eta_c = 0.88$, no elevation-dependent atmospheric/spillover $T_{\mathrm{sys}}(\mathrm{el})$, no flagging of shadowed visibilities (time below the minimum elevation is excluded, see [§11](#11-elevation-limit)), and fixed packaged SEFD tables:

- **SKA-LOW `braun2019_anchored`:** scales Braun et al. (2019) Table 9 by `2.34×` to anchor to SKASim's `5283.2 Jy` at `200 MHz` and uses inverse-variance spectral weighting $S_{\mathrm{eff}} = \langle S(\nu)^{-2} \rangle^{-1/2}$ (`5791 Jy` across `50–350 MHz`), whereas UV gridding uses equal channel weights (equivalent continuum SEFD `10,281 Jy`).
- **SKA-MID Bands 3–4:** provisional `350 Jy` per SKA dish.
- **MeerKAT / VLA / e-MERLIN outside L-band:** reuses the bundled L-band SEFD table unless a custom `sefd_file` is supplied.
- **LOFAR, ATCA, ALMA, CARMA, SMA:** no bundled SEFD table (use **OSKAR visibility noise range** or supply a local `sefd_file`).

**When it fails:** Absolute SKA-LOW sensitivity budgeting (until the `2.34×` SKASim/Braun discrepancy is resolved upstream), wide-band SKA-LOW continuum where 50–80 MHz Galactic noise dominates equal-weight images, low-elevation tracks ($\mathrm{el} < 30^\circ$), and high-frequency VLA/e-MERLIN bands without a custom SEFD table.

---

## 3. Adaptive UV thinning & 5-sub-band frequency sampling

**Assumption:** In **Fast** (adaptive) mode, time dumps are thinned when $N_t N_b n_f > 2.5 \times 10^7$ (density-grid budget $1.6 \times 10^7$, PSF/preview budget $3.0 \times 10^6$), and continuum UV coverage uses $n_f = \min(5, n)$ sub-bands (or $n_f = 1$ when $B/\nu \le 2\%$ outside short snapshots with $\Delta H < 0.05\ \mathrm{rad}$). The Briggs density grid is capped at $N_d \le 2048$ cells.

**When it fails:** Ultra-wideband tracks ($B/\nu > 0.5$) with steep radial UV density gradients, very large images (`8k–16k px`) on sparse arrays (where $N_d \le 2048$ coarsens Briggs cells relative to WSClean), or very long tracks on 307–512 station arrays. Enable **Exact (all dumps)** to remove time thinning.

---

## 4. PSF half-power fit vs WSClean 2-D Gaussian fit

**Assumption:** `compute_psf` fits an ellipse directly to the first `0.5`-power crossing along 12 azimuths, whereas WSClean's default restoring-beam fit (`-beam-fitting-size 10`) performs an unweighted least-squares 2-D Gaussian fit over a $10 \times \mathrm{FWHM}$ box.

**When it fails:** Comparing planner $\theta_{\mathrm{maj}} \times \theta_{\mathrm{min}}$ or $\Delta T_b$ directly against default WSClean output at `robust ≥ 0` on core-heavy SKA arrays, where the broad short-baseline plateau makes WSClean's default restoring beam **$25\%\text{–}116\%$ wider** (pass `-beam-fitting-size 2` to WSClean to match the main-lobe half-power width).

---

## 5. Primary beam approximations

**Assumption:**

1. **Class-weighted $P_{\mathrm{eff}}$:** Heterogeneous arrays convolve $P_{\mathrm{eff}} \cdot \mathrm{sky}$ with one combined PSF instead of $\sum_c \mathrm{PSF}_c \circledast (P_c \cdot \mathrm{sky})$. Exact (`0.00%` error) for isolated point sources anywhere in the field, but up to `−7.5%` on SKA-MID and `+53.6%` on e-MERLIN (with Lovell) for very extended (`10× PSF`) sources at $P = 0.2$.
2. **Static track-mean planar beam:** SKA-LOW and LOFAR apply a single projected ellipse at mean elevation $\mathrm{el}_{\mathrm{eff}}$ and parallactic angle $q$, omitting time-varying beam rotation and individual dipole/tile element beams.
3. **Circularly symmetric Stokes I:** Dish models ignore feed ellipticity, beam squint, polarisation leakage (D-terms), and sidelobes beyond the first null; validated down to $P = 0.05$ ($0.10$ for LOFAR HBA Dutch).
4. **Flat-spectrum PB correction:** Continuum `pb_correct` divides by the band-weighted beam $\sum_f s_f P_{\mathrm{eff}}(l, m, f)$.

**When it fails:** Extended sources ($\gtrsim 2\times\mathrm{PSF}$) far off-axis on strongly heterogeneous arrays (e-MERLIN with Lovell, LOFAR ILT); long low-elevation SKA-LOW/LOFAR tracks ($\mathrm{el} < 35^\circ$) with large parallactic-angle rotation; off-axis polarimetry ($Q, U, V$); PB cutoffs below $5\%$; or steep-spectrum PB correction across ultra-wide bands ($B/\nu \gtrsim 0.5$).

---

## 6. Continuum MFS factorisation & zoomed-out Nyquist clipping

**Assumption:** Continuum dirty and CLEAN-residual views factorise $\sum_c s_c (S_c \circledast B_c) \approx (\sum_c s_c S_c) \circledast (\sum_c s_c B_c)$. Dirty transfers and noise grids also clip visibilities at display Nyquist $|u|, |v| < 1/(2 c_s)$.

**When it fails:**

- Steep-spectrum bright sources across wide fractional bands ($B/\nu > 0.25$, flagged by `wideband_mfs`), where spectral-PSF sidelobes $I_1 \cdot (B(\nu) - \bar{B})$ are omitted.
- Reading peak Jy/beam or pixel-to-pixel RMS directly off a zoomed-out (`Pixel-averaged`) dirty preview — zoom in until $\theta_{\min} \ge 2 c_s$ for quantitative peak readings.

---

## 7. Högbom-like CLEAN residuals & sidelobe ladder

**Assumption:** Models deconvolution as unmasked single-scale Högbom CLEAN down to stopping depth $T$, ignoring `-auto-mask` (default $3\sigma$) and treating `-multiscale` conservatively as a Högbom upper bound. Sources beyond $1.5$ image widths of the phase centre are omitted, and at `zoom ≥ 16`, far sources ($> 0.4\ \mathrm{FoV}$) remain on the coarser `z = 1` UV cutoff.

**When it fails:** Diffuse extended emission under `-multiscale` (real WSClean residuals will be deeper), heavily confused overlapping sources, ultra-wideband SKA-LOW `512 px` far-sidelobe fidelity, or bright contaminating sources beyond $1.5$ image widths.

---

## 8. Smearing approximations

**Assumption:** Rectangular channel bandpasses ($\Delta\nu$) and correlator dumps ($\tau_{\mathrm{eff}} = T / N_t$). Headline $R_{\mathrm{bw}}$ uses the circular geometric-mean PSF $\theta = \sqrt{\theta_{\mathrm{maj}}\theta_{\mathrm{min}}}$; headline $R_{\mathrm{time}}$ averages over 72 position angles; **Realistic smearing** uses a 2-branch $\Sigma_{uv}$-orthogonal linear velocity closure and 50%-overlapping Hann tiles for extended maps.

**When it fails:**

- Headline $R_{\mathrm{time}}$ hides strong position-angle anisotropy (e.g. near $\delta_0 = 0^\circ$ where E–W offsets smear far more than N–S) — enable **Realistic smearing** to inspect directional streaks.
- On sparse 6–7 station arrays (e.g. e-MERLIN) in heavy smearing ($R_{\mathrm{time}} \lesssim 0.5$), headline $R_{\mathrm{time}}$ is sensitive to imaging-weight details by $\pm 0.05\text{–}0.1$.
- Non-rectangular spectral responses (e.g. Hanning-smoothed channels) or strong non-coplanar $w$-smearing.

---

## 9. Calibration errors

**Assumption:** Direction-independent, frequency-independent scalar antenna gains $g_{k,i} = (1 + a_{k,i}) e^{i \phi_{k,i}}$ (identical across Stokes $I, Q, U, V$), with no self-calibration, bandpass slope, D-terms, or ionospheric screens. Analytical $\mathrm{DR}_{\mathrm{pred}}$ assumes fringe-diagonal independence across baselines and intervals.

**When it fails:** Ionosphere-limited SKA-LOW/LOFAR observations ($\nu < 200\ \mathrm{MHz}$, $B_{\max} > 10\ \mathrm{km}$), pointing-limited high-frequency dishes, or reading $\mathrm{DR}_{\mathrm{pred}}$ literally right next to a bright source (shared-antenna covariances make exact local DR $\sim 1.6\times$ worse, whereas wide-field decorrelation makes far-field DR $1.4\times\text{–}2.6\times$ better).

---

## 10. Sky models, spectral frames & upstream `.tm` quirks

**Assumption:**

- Spectral cubes are evaluated in topocentric frequency (`SPECSYS = 'TOPOCENT'`) with no Doppler shift from `BARYCENT` or `LSRK` ($\pm 30\ \mathrm{km\,s^{-1}}$ orbital shift).
- Image and cube models are **Stokes I only**; only catalogues contribute to $Q, U, V$.
- Synthetic background catalogues assume unclustered uniform positions, extrapolate Matthews et al. (2021) below $11.73\,\mu\mathrm{Jy}$ to a $1\,\mu\mathrm{Jy}$ floor with $n(S) \propto S^{-1.5}$, and conserve the drawn 1.4 GHz flux across each host. The population mix and projected jet sizes are planning priors. Each component follows a single power law. Extended systems can straddle the field boundary, and their diffuse parts can fall below the noise. [Background model and references](models.md#extended-radio-galaxies)
- Upstream Karabo 0.34.0 `.tm` layouts carry known quirks preserved for SKASim parity: **SMA** has 7 of 8 pads; **CARMA**'s north axis is compressed by $\sin(37.24^\circ) = 0.6051$; **LOFAR** reuses HBA sub-station coordinates for LBA; and **SKASim 0.5 parity** beam mode uses upstream registry diameters (`ALMA = 25 m`, `e-MERLIN = 25 m`, etc. — physical beam mode is unaffected).

**When it fails:** Narrow spectral-line planning ($\Delta v \lesssim 30\ \mathrm{km\,s^{-1}}$) without pre-shifting barycentric/LSRK cubes; diffuse polarised FITS planning; precision CARMA/SMA uv-coverage planning; or using SKASim parity beam mode on ALMA, e-MERLIN, CARMA, or LOFAR ILT.

---

## 11. Elevation limit

**Assumption:** A single hard elevation limit $\mathrm{el}_{\min}$ (**Min elevation**, default $15^\circ$, Estimate) for every telescope. Track time below it is excluded from every estimate (uv coverage, weighting, PSF, noise, smearing, preview, calibration errors), so the radiometer time is the on-source time above the limit ([model](models.md#time-sampling-elevation-limit)). Neither SKASim 0.5 nor the planner's telescope registry defines per-telescope limits; $15^\circ$ is the PoC and interface default and a typical dish lower limit. Data above the limit are used with full weight: no elevation-dependent $T_{\mathrm{sys}}$, atmospheric opacity or shadowing flags.

**SKASim parity:** SKASim 0.5 does not flag low elevations. OSKAR 2.8.3 zeroes sources below $0^\circ$ at each time step (`sky/advanced/apply_horizon_clip`, default on, not overridden by Karabo 0.34) but writes every dump, so a SKASim image of a track that dips below the limit also contains those dumps (noise only below $0^\circ$). The exported config is unchanged; the planner warns (`skasim_low_elevation_dumps`).

**When it fails:** Comparing the planner's numbers directly with an unflagged SKASim run of a track that goes below the limit; aperture arrays (SKA-LOW, LOFAR), whose usable elevation range is set by the element beam and sensitivity loss rather than a mechanical limit (raise **Min elevation** to e.g. $30^\circ\text{–}45^\circ$ for conservative planning); and telescopes whose real limit differs from $15^\circ$ (set it explicitly).
