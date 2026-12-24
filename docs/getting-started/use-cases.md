# Use Cases

These short, concrete recipes show how to use `skasim-planner` for common radio-astronomy planning workflows and which diagnostics to watch at each step.

---

## 1. Deep continuum field with SKA-MID

**Goal:** Reach $\sim 2\text{–}5\,\mu\mathrm{Jy}\,\mathrm{beam}^{-1}$ continuum RMS in Band 2 with a well-sampled PSF and realistic confusion/sidelobe context.

1. Open **Quick setup… → MID AA2 continuum** (or select **SKA-MID** → assembly **AA\*** for 144 dishes).
2. In **Spectral setup**, select **Continuum** and click **2** (Band 2: `1355 MHz`, `810 MHz` BW, `64 ch`).
3. In **Observation time**, enter `3` in **Time for rms** (`µJy`), select **Continuum**, and click **Solve** to compute the required integration time.
4. Open **Imaging passes**, click **Suggest → FoV + Cell** to frame the primary beam with at least 4 pixels across the PSF minor axis, and adjust **Briggs robust** between `−0.5` (higher resolution) and `+0.5` (higher sensitivity).
5. Open **Imaging effects** and turn on **CLEAN residuals** and **Calibration errors** (**Typical**, `2% / 5°`, `60 s`).

**What to look at:**

- **Results column:** Compare **Continuum rms** against `natural × weighting` and check the **Weighting factor** penalty in **All details**.
- **Imaging effects readout:** Check whether **CLEAN residuals** RMS or **Calibration errors** layer RMS (shown as a multiple of thermal $\sigma$) exceeds thermal noise, and check **DR predicted** vs **measured**.
- **Checks:** Look for `wideband_mfs` ($B/\nu > 25\%$) and `smearing` (`< 95%` peak retention at the PB half-power radius — increase `n_channels` if bandwidth smearing triggers).

---

## 2. HI 21 cm spectral-line cube

**Goal:** Plan an HI emission cube targeting a nearby disc galaxy, matching channel velocity width and cube geometry.

1. Choose **Quick setup… → MID AA\* HI** (1393.24 MHz, 25 MHz bandwidth, 0.05 MHz channels, with a `hi` cube pass), which loads the demo **HI disc galaxy ($z = 0.0195$)** cube.
2. In **Spectral setup**, switch to the **Line** tab, select **HI 21 cm** (`1420.405752 MHz`), and click **Match cube (HI disc galaxy)** (or enter your target **Redshift z** and choose **Grid inputs → Bandwidth + channel width**, e.g. `25 kHz` $\approx 5.4\,\mathrm{km\,s^{-1}}$).
3. Open **Imaging passes**, select pass `hi` (or set **Mode → Cube** with **Imager → WSClean**). Optionally open **Additional WSClean parameters** and set **Channels out** (e.g. `32`) to bin fine MS channels into wider output slabs without increasing bandwidth smearing.
4. Open **Target & sky models**, expand the HI cube entry, and click **Fix centre & FoV** (viewfinder icon) so the phase centre and image FoV frame the galaxy.
5. Switch to the **Spectrum** tab (`2`): inspect the line profile against the dashed $5\sigma$ per-channel threshold and click on the line peak to send that channel to the **Sky** tab.

**What to look at:**

- **Results column:** **Channel rms** and **$\Delta T_b$** (in `cube` mode, $\Delta T_b$ is computed from the per-channel RMS and output channel width $\Delta\nu_{\mathrm{out}} = B / n_{\mathrm{out}}$).
- **Sky tab:** Switch to **Channel** and scrub across the galaxy's velocity gradient; export a **3-D FITS cube** (`FITS cube`) with per-channel `BEAMS` table.
- **Checks:** Note `cube_specsys_topocentric` if your input cube uses `BARYCENT` or `LSRK` (no Doppler shift is applied).

---

## 3. SKA-LOW wide-field continuum

**Goal:** Explore wide-field sensitivity, elevation foreshortening, and Galactic-noise trade-offs across 50–350 MHz.

1. Choose **Quick setup… → LOW AA\* full band** (`307` stations, `200 MHz`, `300 MHz` BW, `64 ch`).
2. Under **Noise & engine**, inspect **SEFD model**:
   - **Braun 2019 (anchored)** (default, <span class="prov-badge prov-placeholder">Placeholder</span>): models the steep Galactic sky-temperature rise below `100 MHz` anchored to SKASim's `200 MHz` value (`5283.2 Jy`).
   - **SKASim flat 5283 Jy** (<span class="prov-badge prov-skasim">SKASim rule</span>): matches SKASim's flat noise injection.
3. Open **Target & sky models** and test a low-declination vs northern target (e.g. `COSMOS`, $\delta = +2.2^\circ$, transiting at $61^\circ$ from Murchison vs a field transiting at $35^\circ$).
4. In the **Sky** tab, zoom out to `0.5×` and check the elliptical **PB FWHM · 50%** ring: planar aperture arrays foreshorten along elevation by $1 / \sin(\mathrm{el}_{\mathrm{eff}})$, making the primary beam visibly elliptical at low elevation.

**What to look at:**

- **Beam & track tab:** Compare the **Physical primary beam** curve against **SKASim parity** (which is narrower unless widened to the pass FoV).
- **Checks:** Expect `low_ionosphere` ($\nu < 200\,\mathrm{MHz}$, $B_{\max} > 10\,\mathrm{km}$), reminding you that ionospheric phase screens require full simulation, and `wideband_mfs` ($B/\nu = 1.5 > 0.25$).

---

## 4. e-MERLIN with and without the Lovell Telescope

**Goal:** Compare sensitivity, PSF, and primary-beam field of view on e-MERLIN when including or excluding the 76.2 m Lovell dish.

1. In **Telescope**, click **e-MERLIN** (7 antennas, $B_{\max} = 217.5\,\mathrm{km}$). The default target (Dec −30°) stays below the 15° elevation limit there: click **Move target to Dec +23°** in the message, or enter a northern **Phase centre**.
2. Under **Configuration**, switch between:
   - **e-MERLIN with Lovell — 7 ant** (Lovell 76.2 m has `SEFD = 40 Jy` in L-band, dominating natural sensitivity and shrinking the effective primary beam to `~14.9′` at `1.51 GHz`).
   - **e-MERLIN without Lovell — 6 ant** (flags Lovell automatically; all remaining dishes are 25–32 m, widening the effective primary beam to `~27′` while increasing natural RMS).
3. Open the **Array & PSF** tab (`3`) to see Lovell marked with a red `×` in the **Station layout** when excluded, and compare the **Synthesised PSF** and **PSF cuts & uv weights**.
4. Switch to **Beam & track** (`4`) to compare the heterogeneous physical beam against the single-diameter `25 m` SKASim parity beam.

**What to look at:**

- **Results column:** Watch **Continuum rms**, **PB FWHM**, and **PSF** jump as you toggle configurations.
- **Checks:** When Lovell is excluded, an info diagnostic reminds you that SKASim simulates the full 7-antenna `.tm` layout unless you edit its `.tm` file (the planner exports the full `e-MERLIN` telescope name).

---

## 5. Checking bandwidth & time smearing on long baselines

**Goal:** Verify whether correlator channel width $\Delta\nu$ and dump time $\tau$ cause radial or tangential smearing at the edge of your field on long baselines (e.g. e-MERLIN, VLA-A, or SKA-MID AA4).

1. Select a long-baseline array (e.g. **VLA → VLA-A** or **e-MERLIN**) and a target that transits high (e.g. `Lockman Hole` or `COSMOS`).
2. Check **Observation time → Dump τ**: read the inline **PB edge retention (azimuthal mean)** readout next to the dump-time buttons (`½`, `1`, `2`, `4`, `8`, `16` s).
3. Switch to **Beam & track** (`4`) and inspect the **Bandwidth & time smearing** table at the primary-beam half-power radius and at the edge of the image. Cells below `95%` highlight in amber.
4. To inspect position-angle anisotropy (e.g. near $\delta = 0^\circ$ where E–W offsets smear far more than N–S offsets), open **Imaging effects** and turn on **Realistic smearing**.
5. In the **Sky** tab, zoom in on an off-axis compact source and read **min. peak retained** and **max. streak** in the **Imaging effects** summary. Reduce **Dump τ** (e.g. `8 s → 2 s`) or increase **N ch** until retention exceeds your science threshold (typically `≥ 95%`).

**What to look at:**

- **Checks:** Any `smearing` warning indicates `< 95%` peak retention in either bandwidth or time at the PB half-power radius or at the edge of the active pass's image.
- **Note on dump time:** setting `Dump τ` outside `[7.5, 8.5] s` triggers an informational note (`custom_dump_time`).

---

## 6. Preparing and exporting a validated SKASim configuration

**Goal:** Turn an interactive plan into a reproducible, validated SKASim simulation directory.

1. Configure your telescope, spectral grid, integration time, sky models, and imaging passes.
2. **Set an explicit UTC start time** in **Beam & track** (`4`) if you want a track that does not default to being centred on transit.
3. Check the **Checks** panel and resolve any **Errors** (red) and relevant **Warnings** (amber).
4. Open the **Config** tab (`5`):
   - Set **Output dir** and an optional **Random seed**.
   - Keep **Merge component catalogues** enabled if you loaded more than one component catalogue (SKASim accepts at most one `component_sky_model` per config).
   - Inspect the live `skasim-plan.json` on the right; you can edit JSON directly and press `Ctrl+S` (**Apply to plan**) to validate edits back into the UI.
   - Review the **Run bundle** file list (verify no unexpected `not bundled` server-local paths if moving the zip to another machine).
5. Click **Download run bundle (.zip)**, then run on your SKASim machine:

```bash
unzip skasim-plan.zip
cd skasim-plan
skasim --config skasim-plan.json
```

---

## 7. Exploring sky models outside the imaged field (zoom out below 1×)

**Goal:** Spot bright contaminating sources outside your imaged FoV box that can throw sidelobes into the image.

1. In the **Sky** tab (`1`), click the **−** zoom button (or scroll down with the mouse wheel) to zoom out below `1×` — down to `1/2×`, `1/4×`, `1/8×`, or `1/16×`.
2. Ensure **FoV**, **PB**, and **Footprints** chips are active in the **Display → Overlays** section.
3. Switch between **Model** (intrinsic sky), **Model × PB** (primary-beam attenuated), and **Restored** (with **Imaging effects → CLEAN residuals** enabled).

**What to look at:**

- The blue **image `"<tag>"`** square marks your active pass's imaged FoV; anything outside it is **uncleaned** during deconvolution.
- With **CLEAN residuals** enabled, off-field sources inside `1.5×` the image width cast dirty-beam sidelobes directly across your target field; **Checks** lists an `outside_sources` diagnostic reporting how many catalogue sources sit outside the FoV and the apparent flux of the brightest one.

<figure markdown="span">
  ![Comparison of Sky viewer at 0.25x, 1x, and 8x zoom on the FR II radio galaxy](../assets/screenshots/annotated/compare-zoom.webp){ .screenshot }
  <figcaption>Zooming across scales in the <strong>Sky</strong> tab: wide off-field context (0.25×), full imaged FoV (1×), and close-up on the FR II radio galaxy (8×).</figcaption>
</figure>

1. **Zoom `0.25×`** — exposes catalogue sources beyond the imaged FoV box and outside the primary-beam FWHM.
2. **Zoom `1×`** — frames the full active imaging-pass field of view.
3. **Zoom `8×`** — centred via **Go to model… → FR II radio galaxy** to inspect resolved lobe and hotspot structure.

---

## 8. Primary-beam correction and noise amplification

**Goal:** Evaluate true flux recovery and edge noise inflation across the primary beam, and choose a safe PB cutoff.

1. In the **Sky** tab (`1`), zoom out slightly (e.g. `0.5×`) so the **PB FWHM · 50%** and **PB cutoff** rings are both visible.
2. Click **PB corrected** in the top toolbar (available on **Restored** and **Dirty** views).
3. In the right **Display → Overlays** panel, change **PB cutoff** from the default **20%** (matching CASA `tclean` `pblimit = 0.2`, max `5×` noise boost) to **10%**, **5%**, or **None** (no cutoff; only $P < 10^{-6}$ is blanked).
4. Hover the cursor from the phase centre out toward the PB edge and watch the cursor readout bar at the bottom: **PB %** drops while the **flux** restores to true intrinsic Jy/beam and the local **$\sigma$** rises as $\sigma_0 / P_{\mathrm{eff}}$.

**What to look at:**

- Notice that $\sigma$ contours follow **local** significance $I_{\mathrm{pbcor}} / (\sigma_0 / P_{\mathrm{eff}})$, so noise peaks at the edge do not falsely cross $3\sigma$ contours even though visual noise amplitude grows toward the cutoff ring.
- If you set `-primary-beam-limit <p>` in **Extra WSClean flags**, the **PB cutoff** selector locks to that value automatically.
- Watch for the warning *"Cutoff below beam model validity"* if you drop below a beam model's validated power limit (typically `5%`, or `10%` for LOFAR HBA Dutch).

<figure markdown="span">
  ![Comparison of Apparent vs PB-corrected Sky preview at 0.5x zoom](../assets/screenshots/annotated/compare-pb-correction.webp){ .screenshot }
  <figcaption>Apparent (uncorrected) vs <strong>PB corrected</strong> view at `0.5×` zoom with a 20% primary-beam cutoff.</figcaption>
</figure>

1. **Apparent (no PB correction)** — uniform thermal noise across the field while off-axis sources fade with the primary beam.
2. **PB corrected** (`PB cutoff 20%`) — restores intrinsic fluxes while noise rises as $\sigma_0 / P_{\mathrm{eff}}$ toward the dotted cutoff ring.

<figure markdown="span">
  ![Comparison of PB cutoff None vs 20 percent on a PB-corrected Sky preview at 0.25x zoom](../assets/screenshots/annotated/compare-pb-cutoff.webp){ .screenshot }
  <figcaption>Effect of the <strong>PB cutoff</strong> mask on a wide (`0.25×`) PB-corrected view.</figcaption>
</figure>

1. **PB cutoff: None** — without a cutoff, dividing by small beam responses amplifies edge noise without bound.
2. **PB cutoff: 20%** — blanks pixels where beam power drops below 20% (limiting noise inflation to `5×`).
