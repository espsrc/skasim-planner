# Results & Workspace Tabs

The main workspace consists of the top **Header** (plan title, 5 workspace tabs, sync indicator, checks chip, reset, Export menu, Help, Light/Dark theme toggle, and Results-column toggle), the central **Tab canvas**, and the right-hand **Results** column.

---

## Results column & compact Results band

On wide screens (`≥ 1440 px`), the **Results** column sits on the right; press `r` (or click the right-panel icon in the header) to collapse it into a single-line **Results band** above the workspace.

- **Plan card:** summarises active telescope, site latitude, active/total stations, dish diameters, $B_{\max}$, frequency/bandwidth/channels, duration & dump $\tau$, target coordinates & transit elevation, and active pass FoV/pixels/cell.
- **Hero KPI:** **Continuum rms** for the active pass, showing `natural × weighting` underneath.
- **KPI tiles:** **Channel rms**, **$\Delta T_b$** (brightness temperature RMS), **PSF** ($\theta_{\mathrm{maj}} \times \theta_{\mathrm{min}}$ and PA), **PB FWHM**, **Largest scale** (LAS), **Transit el.** (turns amber if part of the track falls below minimum elevation, red if target never rises), **MS size**, and **Dumps**.
- **Checks:** filterable list of Errors, Warnings, and Info notes (see [Diagnostics & Checks](diagnostics.md)).

  When the plan cannot be computed (for example, the target stays below the minimum elevation), the results show `—`, the plots are empty, the header says **Not updated**, and **Checks** gives the reason. Numbers from an earlier plan are never kept on screen.
- **All details:** expandable breakdown grouping Resolution, Sensitivity, and Field/data/sampling (including **Highest sidelobe**, **Natural-weighting rms**, **Weighting factor**, **Shadowed weight**, and **Engine sampling**).

<figure markdown="span">
  ![Annotated Results column showing pass selector, plan summary, headline rms, KPI tiles, provenance dots, and checks filter](../assets/screenshots/annotated/results-rail.webp){ .screenshot }
  <figcaption><strong>Results</strong> column for the MID AA* HI quick setup, which has two imaging passes.</figcaption>
</figure>

1. **Imaging pass** — selects which imaging pass the KPIs refer to.
2. **Plan summary** — active array, frequency, time, target coordinates, and image geometry.
3. **Headline sensitivity** — weighted image rms for the active pass.
4. **Natural × weighting** — natural-weight rms multiplied by the weighting noise penalty $F_{\mathrm{wt}}$.
5. **Result tiles** — key derived quantities (hover any tile for its definition and formula).
6. **Provenance dot** — colour-coded indicator for SKASim rule, planner estimate, or placeholder.
7. **Checks filter** — filter diagnostics by **All**, **Errors**, **Warnings**, or **Info**.
8. **Diagnostic check** — click any row to jump directly to the relevant control.

<figure markdown="span">
  ![Annotated compact Results band shown when the Results column is collapsed](../assets/screenshots/annotated/results-band.webp){ .screenshot }
  <figcaption>Compact <strong>Results band</strong> shown above the workspace when the Results column is hidden (key <code>r</code>).</figcaption>
</figure>

1. **Array and plan summary** — telescope, frequency, and duration at a glance.
2. **Headline continuum rms** — weighted sensitivity for the active pass.
3. **Further results** — channel rms, $\Delta T_b$, PSF, PB FWHM, LAS, and remaining KPIs.

<figure markdown="span">
  ![Annotated Help popover showing provenance legend, text-label toggle, and keyboard shortcuts](../assets/screenshots/annotated/menu-help.webp){ .screenshot }
  <figcaption><strong>Help</strong> popover (<code>?</code> button in the header): provenance legend and keyboard shortcuts.</figcaption>
</figure>

1. **SKASim rule (exact)** — value follows SKASim's own configuration or runtime rules.
2. **Planner estimate** — analytical or Fourier calculation by `skasim-planner`.
3. **Placeholder data** — bundled stand-in input or any result derived from one.
4. **Full simulation needed** — quantity that only a full SKASim/OSKAR run can answer.
5. **Show provenance as text labels** — switches compact coloured dots to full text badges across the UI.
6. **Keyboard shortcuts** — quick-reference list of single-key workspace shortcuts.

<figure markdown="span">
  ![Dark theme overview of skasim-planner](../assets/screenshots/02-overview-dark.webp){ .screenshot }
  <figcaption>Dark theme toggled from the top-right moon/sun button. All plots, colour bars, and overlays adapt automatically.</figcaption>
</figure>

---

## 1. Sky tab (`1`)

In a window between 760 and 1,080 px wide (half of a desktop screen) the setup panel and the view stay side by side, and the **Results** column opens over the view. In narrower windows the view comes first and the setup panel below it.

The **Sky** tab renders interactive Fourier-plane sky previews on a GPU-accelerated WebGL2 canvas (with automatic Canvas 2D fallback) so colour stretches, colour-bar drags, panning, and zooming feel instantaneous.

### Top toolbar

<figure markdown="span">
  ![Annotated Sky tab toolbar showing pass selector, image product, PB corrected toggle, continuum/channel switcher, Go to model, and Display button](../assets/screenshots/annotated/sky-toolbar.webp){ .screenshot }
  <figcaption><strong>Sky</strong> toolbar for the MID AA* HI quick setup, which shows the pass and spectral selectors.</figcaption>
</figure>

1. **Imaging pass** — selects which imaging pass is rendered.
2. **Image product** — switches between **Restored**, **Dirty**, **Model × PB**, and **Model**.
3. **PB corrected** — divides the image and noise by the effective primary beam $P_{\mathrm{eff}}(l, m)$.
4. **Spectral selection** — switches between continuum (MFS) and a single-channel scrubber.
5. **Go to model** — centres and zooms directly onto any loaded sky model.
6. **Display** — opens or closes the Display panel (colour scale, overlays, and export).

<!-- -->

- **Imaging pass switcher** (shown when $> 1$ pass exists): switches active pass and shows Stokes polarisation if non-`I`.
- **Image product:**
  - **Restored** (`Jy/beam`): apparent sky convolved with the restoring beam (plus thermal noise, optional realistic smearing, CLEAN residuals, and calibration errors).
  - **Dirty** (`Jy/beam`): full-sky dirty-beam convolution on the multi-level sidelobe ladder (plus thermal noise, optional smearing and calibration errors). Press `d` to toggle between **Dirty** and **Restored**.
  - **Model × PB** (`Jy/pixel`): primary-beam attenuated sky before interferometric filtering.
  - **Model** (`Jy/pixel`): intrinsic sky model before primary-beam attenuation.
- **PB corrected** (available on **Restored** and **Dirty**): divides the entire image (including noise and imaging effects) by $P_{\mathrm{eff}}(l, m)$, blanking pixels below the **PB cutoff** with a hatched mask.
- **Continuum / Channel:** switch between multi-frequency synthesis continuum and an interactive channel scrubber (`ch k / n_out` and channel centre frequency).
- **Go to model…:** zooms and recentres cleanly onto any loaded sky model's footprint.
- **Display:** toggles the **Display** inspector (docked beside the canvas when space permits, floating otherwise).

### Sky viewer, zoom & PB correction

<figure markdown="span">
  ![Annotated Sky viewer showing image label, PB contour, pixel-averaged badge, compass, beam ellipse, scale bar, zoom controls, colour bar, offset axes, and cursor readout](../assets/screenshots/annotated/sky-viewer.webp){ .screenshot }
  <figcaption><strong>Sky viewer</strong> canvas, overlays, colour bar, and cursor readout bar.</figcaption>
</figure>

1. **Image label** — active imaging pass tag and Stokes parameter.
2. **Primary-beam contour** — dashed `50%` (FWHM) primary-beam ring.
3. **Pixel-averaged badge** — appears when pixels are coarser than $\theta_{\min}/2$; click to zoom straight to full resolution.
4. **N / E compass** — sky orientation (north up, east left).
5. **Synthesised beam** — restoring PSF ellipse at the current zoom scale.
6. **Scale bar** — angular scale bar matching the displayed view.
7. **Zoom controls** — zoom out, current zoom level, zoom in, fit (`1×`), and recentre on phase centre.
8. **Colour bar** — flux density and $\sigma$ ticks; drag vertically to adjust the display maximum, double-click to reset.
9. **Offset axes** — angular offsets $(\Delta l, \Delta m)$ from the phase centre.
10. **Cursor read-out** — ICRS RA/Dec, offset, flux, local S/N, and primary-beam response at the pointer.
11. **Image stats** — display pixel size, displayed noise $\sigma_{\mathrm{disp}}$, full-resolution noise $\sigma_{\mathrm{img}}$, and gridding kernel.

<!-- -->

- **Zoom range:** powers of two from **`1/16×`** (16× wider than the imaged pass FoV) up to **`256×`** via mouse wheel (zooms about the cursor), on-canvas **− / +** HUD buttons, or keyboard `+` / `−` / `0`.
- **Zooming out below `1×`** reveals off-field sources outside the blue **image `"<tag>"`** FoV box so you can spot contaminating sources inside or beyond the primary beam.
- **Pan:** click-and-drag smoothly at 60 fps, or single-click anywhere to recentre; use the HUD **Fit** button (`1×`, phase centre) or **Target** button (recentre on phase centre keeping current zoom).
- **Pixel-averaged badge:** when display pixels are coarser than $\theta_{\min}/2$, an amber **`Pixel-averaged · click to zoom`** pill appears at the top of the canvas. Click it to jump straight to the zoom where the synthesised beam is properly sampled (`≥ 2.5 px` across $\theta_{\min}$).

<figure markdown="span">
  ![Comparison of Sky viewer at 0.25x, 1x, and 8x zoom on the FR II radio galaxy](../assets/screenshots/annotated/compare-zoom.webp){ .screenshot }
  <figcaption>Multi-scale exploration in the <strong>Sky</strong> tab from `0.25×` (wide off-field context) through `1×` (imaged FoV) to `8×` (FR II radio galaxy).</figcaption>
</figure>

1. **Zoom `0.25×`** — exposes sources outside the blue imaged-FoV box and beyond the primary beam.
2. **Zoom `1×`** — frames the active imaging pass's field of view.
3. **Zoom `8×`** — centred via **Go to model… → FR II radio galaxy** to inspect resolved structure.

<figure markdown="span">
  ![Comparison of Apparent vs PB-corrected Sky preview at 0.5x zoom](../assets/screenshots/annotated/compare-pb-correction.webp){ .screenshot }
  <figcaption>Apparent (no PB correction) vs <strong>PB corrected</strong> view at `0.5×` zoom with a 20% PB cutoff.</figcaption>
</figure>

1. **Apparent (no PB correction)** — uniform thermal noise across the field while off-axis sources fade with primary-beam attenuation.
2. **PB corrected** (`PB cutoff 20%`) — restores true intrinsic fluxes while edge noise rises as $\sigma_0 / P_{\mathrm{eff}}$ up to the dotted cutoff ring.

<figure markdown="span">
  ![Comparison of PB cutoff None vs 20 percent on a PB-corrected Sky preview at 0.25x zoom](../assets/screenshots/annotated/compare-pb-cutoff.webp){ .screenshot }
  <figcaption><strong>PB cutoff</strong> comparison at `0.25×` zoom in PB-corrected mode.</figcaption>
</figure>

1. **PB cutoff: None** — without a cutoff, dividing by near-zero off-axis beam values amplifies edge noise without bound.
2. **PB cutoff: 20%** — blanks pixels where beam power falls below `20%`, capping noise boost at `5×`.

### Display inspector

<figure markdown="span">
  ![Annotated Display panel Colour scale section](../assets/screenshots/annotated/sky-display-colour.webp){ .screenshot }
  <figcaption><strong>Display</strong> inspector — <strong>Colour scale</strong> controls.</figcaption>
</figure>

1. **Colour map** — `Inferno`, `Viridis`, `Cubehelix`, `Grayscale`, or `Blue–Red`.
2. **Stretch** — `asinh` (noise-anchored), `sqrt`, or `linear`.
3. **Scale presets** — `Auto`, `Faint`, percentile clips (`99.5%`, `99%`, `95%`), and `Min–Max`.
4. **Noise reference $\sigma$** — anchor stretch and contours to full-resolution **Image** noise or **Display** pixel noise.
5. **Reference $\sigma$ value** — numerical noise scale currently anchoring the stretch.
6. **Minimum and maximum** — explicit colour-scale bounds.
7. **Flux unit** — `Jy`, `mJy`, `µJy`, or `nJy`.
8. **Lock scale** — freezes `[min, max, β]` across zooms, views, and parameter edits.

<figure markdown="span">
  ![Colour-scale comparison showing three presets on the demo field and Auto asinh on an empty field](../assets/screenshots/annotated/compare-colour-scale.webp){ .screenshot }
  <figcaption>Three colour scales on the demo field at 2× zoom. The fourth panel shows Auto on an empty field at 1× zoom.</figcaption>
</figure>

1. **Auto · asinh** — noise-anchored default balancing bright peaks and faint emission.
2. **Faint · asinh** — lower saturation ceiling (`25σ`) emphasising diffuse structure and the noise floor.
3. **Min–Max · linear** — linear mapping over the full pixel range, highlighting only the brightest peaks.
4. **Auto · asinh on an empty field** — the colour scale runs from $-2.5\sigma$ to $+4\sigma$, with zero near the middle of the bar.

<figure markdown="span">
  ![Annotated Display panel Overlays and Preview & export sections](../assets/screenshots/annotated/sky-display-overlays.webp){ .screenshot }
  <figcaption><strong>Display</strong> inspector — <strong>Overlays</strong> and <strong>Preview &amp; export</strong> controls.</figcaption>
</figure>

1. **PB** — toggles primary-beam `50%` FWHM and cutoff contours.
2. **FoV** — toggles the active imaging-pass field-of-view box.
3. **Footprints** — toggles colour-coded sky-model outlines.
4. **Beam** — toggles the PSF ellipse, scale bar, and N/E compass.
5. **$\sigma$ contours** — toggles significance contours.
6. **PB cutoff** — beam-power blanking threshold for the PB-corrected view.
7. **Contour levels** — choose an explicit list of $\sigma$ levels or geometric $\sqrt{N}$ steps.
8. **Negative contours** — toggles dashed negative $-\sigma$ contours.
9. **Contour level chips** — active $\sigma$ levels (click `×` to remove).
10. **Add $\sigma$ levels** — append custom significance levels.
11. **Contour colour** — automatic per-level colours or a fixed colour.
12. **Preview grid size** — `256 px` (fast) or `512 px` (sharp) preview raster.
13. **New thermal-noise realization** — draws a new sky-anchored thermal noise seed.
14. **Download PNG** — saves the rendered canvas and overlays as PNG.
15. **Download FITS** — exports a 2-D FITS image (or 3-D FITS spectral cube in cube mode).

<!-- -->

- **Colour scale:**
  - **Colour map:** `Inferno` (default), `Viridis`, `Cubehelix`, `Grayscale`, `Blue–Red`.
  - **Stretch:** `asinh (3σ)` (noise-anchored: linear inside $\sim 3\sigma$, logarithmic above), `sqrt`, or `linear`.
  - **Scale clip presets:** `Auto`, `Faint` ($v_{\max} = 25\sigma$), `99.5%`, `99%`, `95%`, `Min–Max`. Drag the vertical colour bar up/down for continuous logarithmic contrast adjustment; double-click to reset.
  - **$\sigma$ ref (`Image` vs `Display`):** **Image** (default, CARTA-style) anchors Auto stretch, $\beta$, and $\sigma$ contours to the zoom-independent full-resolution noise $\sigma_{\mathrm{img}}$ (combined in quadrature with active CLEAN residual / calibration layer RMS). **Display** anchors to the displayed pixel-averaged $\sigma_{\mathrm{disp}}$.
  - **Min / Max / Unit & Lock scale:** enter exact physical bounds in `Jy`, `mJy`, `µJy`, or `nJy`, or toggle **Lock scale** to freeze `[min, max, β]` across zooms, channels, and views.
- **Overlays:**
  - Toggle chips for **PB** (50% FWHM + cutoff rings), **FoV** (active pass box), **Footprints** (colour-coded model outlines), **Beam** (restoring ellipse, angular scale bar, N/E compass), and **$\sigma$ contours**.
  - **PB cutoff:** `None` (no cutoff; only $P < 10^{-6}$ blanked), `50%`, `30%`, `20%` (default, CASA `tclean`), `10%`, `5%`, `2%`, `1%`, `0.5%`. Automatically locks when `-primary-beam-limit` is set in WSClean flags.
  - **Contours:** choose **Levels** (automatic confusion-aware ladder `[3, 5, 10]σ` up to `[100, 300, 1000]σ`, or add/remove custom $\sigma$ levels) or **$\sqrt{N}$ steps** (geometric progression $\mathrm{base} \times (\sqrt{N})^n$ with $N \in \{2, 3, 4, 10\}$ up to `vmax`), optional **Negative −$\sigma$ (dashed)** (automatic symmetric $\pm\sigma$ for Stokes `Q/U/V`), and automatic or fixed contour colours. On PB-corrected images, contours trace **local** significance $I_{\mathrm{pbcor}} / (\sigma_0 / P_{\mathrm{eff}})$.
- **Preview & export:**
  - **Grid:** `256 px` (fast default) or `512 px` (high-resolution).
  - **New noise:** draws a fresh sky-anchored thermal noise seed.
  - **PNG:** saves the rendered raster + overlays.
  - **FITS / FITS cube:** exports a standard 2-D FITS image (including active smearing, CLEAN residuals, calibration errors, and PB correction) or a 3-D FITS spectral cube (in `cube` mode with $n_{\mathrm{out}} > 1$, including per-channel `BEAMS` table, smearing, and PB correction).

### Cursor readout bar

Hovering anywhere over the sky canvas updates the fixed bottom readout with ICRS **RA/Dec**, phase-centre offset **`Δl, Δm`**, pixel **flux** (and local **S/N** in $\sigma$), **PB %**, plus display **`cell`**, **`σ_disp`**, **`σ_img`**, gridding kernel (`KB` / `nearest`), and active effect tags (`smearing`, `residuals`, `cal errors`).

---

## 2. Spectrum tab (`2`)

<figure markdown="span">
  ![Annotated Spectrum tab showing receiver coverage, observed band, spectral lines, and 5-sigma sensitivity limit](../assets/screenshots/annotated/tab-spectrum.webp){ .screenshot }
  <figcaption><strong>Spectrum</strong> tab for the default Band 2 continuum plan. The top plot shows receiver coverage, and the bottom plot shows the observed 950–1760 MHz band and velocity axis.</figcaption>
</figure>

1. **Observed band summary** — frequency span, channel count, and per-channel thermal rms.
2. **Show OH lines** — toggles OH maser line markers.
3. **PNG export** — downloads either the receiver-coverage plot or the observed-band plot as PNG.
4. **Receiver coverage panel** — telescope receiver bands, draggable observed band, and apparent model spectra.
5. **Telescope receivers** — official receiver bands (click any band to tune to its continuum preset).
6. **Observed band bar** — drag horizontally to retune $\nu_{\mathrm{center}}$, or drag its handles to resize $B$.
7. **Observed band panel** — individual channels, spectral lines, radio velocity axis, and the dashed $5\sigma$ point-source limit.
8. **Hover & click read-out** — displays exact channel values on hover; clicking selects that channel in the **Sky** tab.

<!-- -->

- **Top panel — Receiver coverage & observed band:**
  - Displays all defined receiver bands for the active observatory; **click any band** to tune to the active observatory's continuum preset for it.
  - Drag the amber **Observed** bar to shift $\nu_{\mathrm{center}}$, or drag its left/right grip handles to resize bandwidth $B$ live.
  - Plots log–log primary-beam-attenuated spectra for every enabled model plus rest/redshifted line markers (toggle **Show OH lines** in the toolbar).
- **Bottom panel — Observed band:**
  - Linear frequency axis (bottom) and radio velocity offset from the selected spectral line / band centre (top), with individual channel ticks and the dashed **$5\sigma$ per-channel point-source threshold**.
  - **Hover** to inspect exact frequency, $\Delta v$, $v_{\mathrm{radio}}$, channel index, and per-model flux.
  - **Click** anywhere in the band to select that channel and inspect it in the **Sky** tab.
  - Export either plot as **PNG (coverage)** or **PNG (band)**.

<figure markdown="span">
  ![Comparison of SKA-MID AA* and SKA-LOW AA* receiver coverage on the Spectrum tab](../assets/screenshots/annotated/compare-spectrum-telescope.webp){ .screenshot }
  <figcaption>Receiver coverage compared between multi-band <strong>SKA-MID AA*</strong> and wide-band <strong>SKA-LOW AA*</strong>.</figcaption>
</figure>

1. **SKA-MID AA\* (worked example)** — Bands 1–5b spanning `0.35–15.4 GHz`, observing the Band 2 continuum setup (`810 MHz` at `1.355 GHz`).
2. **SKA-LOW AA\*** — single `50–350 MHz` aperture-array band, observing `75 MHz` at `150 MHz`.

---

## 3. Array & PSF tab (`3`)

<figure markdown="span">
  ![Annotated Array & PSF tab showing Briggs robust, uv range, PSF chips, station layout, uv coverage, synthesised PSF, and PSF cuts](../assets/screenshots/annotated/tab-array-psf.webp){ .screenshot }
  <figcaption><strong>Array &amp; PSF</strong> tab: four linked diagnostic panels with live Briggs robust and uv-range controls at the top.</figcaption>
</figure>

1. **Briggs robust** — live weighting slider for the active imaging pass, with ticks every `0.5` from `−2` to `+2`.
2. **uv range cut** — dual-handle slider for `-minuv-l` / `-maxuv-l`.
3. **PSF summary chips** — fitted beam FWHM, PA, highest sidelobe, weighting noise penalty, and LAS.
4. **Exact** — uses every physical dump instead of adaptive thinning.
5. **Station layout** — true 1:1 map; click any station marker to flag or unflag it.
6. **Active stations** — live count of active vs total stations.
7. **Layout zoom** — switch between the whole array and dense core, or zoom manually.
8. **uv coverage** — $(u, v)$ and $(-u, -v)$ tracks with uv-cut zones and a $B_{\max}/\lambda$ circle at the highest sampled sub-band frequency.
9. **uv zoom** — zoom presets and controls for the $uv$ plane.
10. **Synthesised PSF** — 2-D dirty beam with dashed `50%` contour and green fitted FWHM ellipse.
11. **PSF stretch** — switch between `asinh`, `dB`, and `linear` display scales.
12. **PSF cuts & uv weights** — principal-axis beam cuts and natural vs imaging $uv$ weight histograms.
13. **PNG export** — downloads each diagnostic panel individually as PNG.

The top toolbar provides live **Briggs robust** and **uv range** sliders (synced with **Imaging passes**), summary chips (**PSF**, **PA**, **Sidelobe**, **Penalty**, **LAS**), and the **Exact** dump-sampling checkbox. Below sit four exportable (`PNG`) panels:

1. **Station layout:** true 1:1 $(\Delta E, \Delta N)$ map with concentric radius rings, **Full** / **Core** zoom presets, wheel/button zoom, distinct colours for SKA vs MeerKAT dishes, hollow rings for band-excluded dishes, and interactive **click-to-flag** (`×` markers) with **Unflag all**.
2. **uv coverage:** $(u, v)$ and Hermitian conjugate $(-u, -v)$ tracks in $\lambda$/$\mathrm{k}\lambda$/$\mathrm{M}\lambda$. The dashed red $B_{\max}/\lambda$ circle uses the longest active baseline after flagging, and its legend gives the radius and frequency. The panel includes zoom controls and shades the exclusions in amber when `-minuv-l` / `-maxuv-l` cuts are active.
3. **Synthesised PSF:** band-limited resampled 2-D dirty beam in **asinh**, **dB** (default, `-30` to `0 dB`), or **linear** scale with dashed white 50% contour and solid green fitted FWHM ellipse.
4. **PSF cuts & uv weights:** top sub-plot shows major and minor principal-axis cuts (solid/dashed) with the 50% level; bottom sub-plot compares **Natural** vs **Briggs / Imaging** weight share across logarithmic baseline length bins (with shaded uv-cut edges).

---

## 4. Beam & track tab (`4`)

<figure markdown="span">
  ![Annotated Beam & track tab showing start time, minimum elevation, primary beam power, elevation curve, and smearing table](../assets/screenshots/annotated/tab-beam-track.webp){ .screenshot }
  <figcaption><strong>Beam &amp; track</strong> tab: primary beam comparison, elevation vs hour angle, and bandwidth/time smearing retention table.</figcaption>
</figure>

1. **Start time (UTC)** — explicit UTC track start; leave empty to centre the track on meridian transit.
2. **Minimum elevation** — elevation limit (default `15°`); track time below it is excluded from every estimate (also in **Observation time**).
3. **Site latitude & track timing** — telescope latitude and summary of transit/track timing.
4. **Primary-beam power** — active beam vs alternative mode (**Physical** vs **SKASim parity**) with image-edge markers.
5. **Provenance badge** — indicates whether the plotted beam curve is a planner estimate (`Est`) or SKASim rule.
6. **Elevation vs hour angle** — full sidereal day, highlighted observed track, transit peak, and below-limit zone.
7. **Bandwidth & time smearing table** — peak retention at the PB half-power radius and every imaging-pass edge.
8. **PNG export** — downloads the primary-beam or elevation plot as PNG.

<!-- -->

- **Top toolbar:** optional **Start time (UTC)** as `YYYY-MM-DD HH:MM` (clear to centre on transit) and **Min elevation (°)** threshold (default `15°`), with site latitude and a fraction-below-limit badge that also shows the on-source time used by the estimates.
- **Primary beam power:** compares the active beam (solid) against the alternative mode (**Physical** vs **SKASim parity**, dashed amber), marking the 50% HWHM and the active pass's FoV edge.
- **Elevation:** full sidereal-day curve (grey), highlighted observed track (navy/blue), the part of the track below the limit (dashed red, excluded from the estimates), transit peak dot, and red shaded below-limit zone.
- **Bandwidth & time smearing table:** lists peak retention (%) at the primary-beam half-power radius and at the edge of the active pass's image, for both **Bandwidth** (Bridle & Schwab) and **Time-averaging** (per-sample azimuthal mean), highlighting any value `< 95%` in amber.

---

## 5. Config tab (`5`)

See [Sessions, Export & SKASim](sessions-export.md) for the **Config** tab's live JSON editor, validation, bundle download, and SKASim execution workflow.
