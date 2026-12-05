# Results & Workspace Tabs

The main workspace consists of the top **Header** (plan title, 5 workspace tabs, sync indicator, checks chip, reset, Export menu, Help, Light/Dark theme toggle, and Results-column toggle), the central **Tab canvas**, and the right-hand **Results** column.

---

## Results column & compact Results band

On wide screens (`≥ 1440 px`), the **Results** column sits on the right; press `r` (or click the right-panel icon in the header) to collapse it into a single-line **Results band** above the workspace.

- **Plan card:** summarises active telescope, site latitude, active/total stations, dish diameters, $B_{\max}$, frequency/bandwidth/channels, duration & dump $\tau$, target coordinates & transit elevation, and active pass FoV/pixels/cell.
- **Hero KPI:** **Continuum rms** for the active pass, showing `natural × weighting` underneath.
- **KPI tiles:** **Channel rms**, **$\Delta T_b$** (brightness temperature RMS), **PSF** ($\theta_{\mathrm{maj}} \times \theta_{\mathrm{min}}$ and PA), **PB FWHM**, **Largest scale** (LAS), **Transit el.** (turns amber if part of the track falls below minimum elevation, red if target never rises), **MS size**, and **Dumps**.
- **Checks:** filterable list of Errors, Warnings, and Info notes (see [Diagnostics & Checks](diagnostics.md)).
- **All details:** expandable breakdown grouping Resolution, Sensitivity, and Field/data/sampling (including **Highest sidelobe**, **Natural-weighting rms**, **Weighting factor**, **Shadowed weight**, and **Engine sampling**).

<figure markdown="span">
  ![Dark theme overview of skasim-planner](../assets/screenshots/02-overview-dark.webp){ .screenshot }
  <figcaption>Dark theme toggled from the top-right moon/sun button. All plots, colour bars, and overlays adapt automatically.</figcaption>
</figure>

---

## 1. Sky tab (`1`)

The **Sky** tab renders interactive Fourier-plane sky previews on a GPU-accelerated WebGL2 canvas (with automatic Canvas 2D fallback) so colour stretches, colour-bar drags, panning, and zooming feel instantaneous.

### Top toolbar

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

### Zoom, pan & below-1× exploration

- **Zoom range:** powers of two from **`1/16×`** (16× wider than the imaged pass FoV) up to **`256×`** via mouse wheel (zooms about the cursor), on-canvas **− / +** HUD buttons, or keyboard `+` / `−` / `0`.
- **Zooming out below `1×`** reveals off-field sources outside the blue **image `"<tag>"`** FoV box so you can spot contaminating sources inside or beyond the primary beam.
- **Pan:** click-and-drag smoothly at 60 fps, or single-click anywhere to recentre; use the HUD **Fit** button (`1×`, phase centre) or **Target** button (recentre on phase centre keeping current zoom).
- **Pixel-averaged badge:** when display pixels are coarser than $\theta_{\min}/2$, an amber **`Pixel-averaged · click to zoom`** pill appears at the top of the canvas. Click it to jump straight to the zoom where the synthesised beam is properly sampled (`≥ 2.5 px` across $\theta_{\min}$).

<figure markdown="span">
  ![Sky preview zoomed into the FR II radio galaxy with the docked Display inspector open](../assets/screenshots/03-sky-frii-zoom.webp){ .screenshot }
  <figcaption>Zooming into the <strong>FR II radio galaxy</strong> via <strong>Go to model…</strong> with the Results column collapsed and the docked <strong>Display</strong> inspector open.</figcaption>
</figure>

<figure markdown="span">
  ![Sky preview zoomed out to 0.5x showing sources outside the imaged FoV box](../assets/screenshots/04-sky-zoom-out.webp){ .screenshot }
  <figcaption>Zoomed out to <strong>0.5×</strong>, exposing off-field catalogue sources outside the blue imaged-FoV box that contribute uncleaned sidelobes.</figcaption>
</figure>

<figure markdown="span">
  ![Sky preview in PB-corrected mode at 0.5x with 20% PB cutoff](../assets/screenshots/05-sky-pb-corrected.webp){ .screenshot }
  <figcaption><strong>PB corrected</strong> view at <strong>0.5×</strong> showing the dashed <strong>PB FWHM · 50%</strong> ring, dotted <strong>PB cutoff · 20%</strong> mask boundary, and growing edge noise.</figcaption>
</figure>

### Display inspector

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
  ![Spectrum tab showing receiver bands, draggable observed window, and zoomed band with HI line](../assets/screenshots/10-spectrum.webp){ .screenshot }
  <figcaption><strong>Spectrum</strong> tab: top panel shows receiver bands and log–log apparent spectra across the full observatory range; bottom panel zooms into the observed band with radio velocity and channel selection.</figcaption>
</figure>

- **Top panel — Receiver coverage & observed band:**
  - Displays all defined receiver bands for the active observatory; **click any band** to tune to its continuum preset.
  - Drag the amber **Observed** bar to shift $\nu_{\mathrm{center}}$, or drag its left/right grip handles to resize bandwidth $B$ live.
  - Plots log–log primary-beam-attenuated spectra for every enabled model plus rest/redshifted line markers (toggle **Show OH lines** in the toolbar).
- **Bottom panel — Observed band:**
  - Linear frequency axis (bottom) and radio velocity offset from the selected spectral line / band centre (top), with individual channel ticks and the dashed **$5\sigma$ per-channel point-source threshold**.
  - **Hover** to inspect exact frequency, $\Delta v$, $v_{\mathrm{radio}}$, channel index, and per-model flux.
  - **Click** anywhere in the band to select that channel and inspect it in the **Sky** tab.
  - Export either plot as **PNG (coverage)** or **PNG (band)**.

---

## 3. Array & PSF tab (`3`)

<figure markdown="span">
  ![Array and PSF tab showing station layout, uv coverage, synthesised PSF, and radial weights](../assets/screenshots/08-array-psf.webp){ .screenshot }
  <figcaption><strong>Array &amp; PSF</strong> tab: four linked diagnostic panels with live Briggs robust and uv-range sliders at the top.</figcaption>
</figure>

The top toolbar provides live **Briggs robust** and **uv range** sliders (synced with **Imaging passes**), summary chips (**PSF**, **PA**, **Sidelobe**, **Penalty**, **LAS**), and the **Exact** dump-sampling checkbox. Below sit four exportable (`PNG`) panels:

1. **Station layout:** true 1:1 $(\Delta E, \Delta N)$ map with concentric radius rings, **Full** / **Core** zoom presets, wheel/button zoom, distinct colours for SKA vs MeerKAT dishes, hollow rings for band-excluded dishes, and interactive **click-to-flag** (`×` markers) with **Unflag all**.
2. **uv coverage:** $(u, v)$ and Hermitian conjugate $(-u, -v)$ tracks in $\lambda$/$\mathrm{k}\lambda$/$\mathrm{M}\lambda$, dashed red $B_{\max}/\lambda$ circle for the active post-flagging array, zoom controls, and amber shaded exclusion regions whenever `-minuv-l` / `-maxuv-l` cuts are active.
3. **Synthesised PSF:** band-limited resampled 2-D dirty beam in **asinh**, **dB** (default, `-30` to `0 dB`), or **linear** scale with dashed white 50% contour and solid green fitted FWHM ellipse.
4. **PSF cuts & uv weights:** top sub-plot shows major and minor principal-axis cuts (solid/dashed) with the 50% level; bottom sub-plot compares **Natural** vs **Briggs / Imaging** weight share across logarithmic baseline length bins (with shaded uv-cut edges).

---

## 4. Beam & track tab (`4`)

<figure markdown="span">
  ![Beam and track tab showing primary beam comparison, elevation track, and smearing table](../assets/screenshots/09-beam-track.webp){ .screenshot }
  <figcaption><strong>Beam &amp; track</strong> tab: Physical vs SKASim 0.5 primary beam comparison, elevation vs hour angle, and bandwidth/time smearing retention table.</figcaption>
</figure>

- **Top toolbar:** optional **Start time (UTC)** picker (clear to centre on transit) and **Min elevation (°)** threshold (default `15°`), with site latitude and fraction-below-limit badges.
- **Primary beam power:** compares the active beam (solid) against the alternative mode (**Physical** vs **SKASim 0.5 parity**, dashed amber), marking the 50% HWHM and the active pass's FoV edge.
- **Elevation:** full sidereal-day curve (grey), highlighted observed track (navy/blue), transit peak dot, and red shaded below-limit zone.
- **Bandwidth & time smearing table:** lists peak retention (%) at `primary_beam_half_power` and every pass's `image_edge_<tag>` for both **Bandwidth** (Bridle & Schwab) and **Time-averaging** (per-sample azimuthal mean), highlighting any value `< 95%` in amber.

---

## 5. Config tab (`5`)

See [Sessions, Export & SKASim](sessions-export.md) for the **Config** tab's live JSON editor, validation, bundle download, and SKASim execution workflow.
