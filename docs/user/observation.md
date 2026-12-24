# Observation & Time

This page covers the **Spectral setup**, **Observation time**, and **Noise & engine** sections of the setup panel, plus phase-centre and track-timing controls.

---

## Spectral setup

The **Spectral setup** section configures the centre frequency $\nu_{\mathrm{center}}$, total bandwidth $B$, channel count $n$, and channel width $\Delta\nu$.

<figure markdown="span">
  ![Annotated Spectral setup section showing modes, receiver bands, frequency, and spectral grid controls](../assets/screenshots/annotated/setup-spectral.webp){ .screenshot }
  <figcaption><strong>Spectral setup</strong> for the default SKA-MID AA* Band 2 continuum plan (1355 MHz centre, 810 MHz bandwidth, 64 channels).</figcaption>
</figure>

1. **Spectral mode** — switch between **Continuum**, **Zoom**, and **Line** presets.
2. **Receiver band** — quick-select buttons for the active observatory's official receiver bands.
3. **Receiver range** — official frequency span of the selected receiver band.
4. **Centre frequency** — band centre $\nu_{\mathrm{center}}$ in MHz.
5. **Grid inputs** — chooses which two of `(Bandwidth, Channels, Channel width)` you type in.
6. **Bandwidth and channel count** — the two editable fields in the default grid.
7. **Derived channel width** — bandwidth divided by channel count in the default grid.

### Quick modes: Continuum, Zoom, Line

- **Continuum:** displays one-click receiver-band buttons for the active observatory (setting the band's default centre frequency, bandwidth, and `64` channels) along with the official receiver frequency span.
- **Zoom:** offers standard zoom-band widths (`0.78125`, `1.5625`, `3.125`, `6.25`, `12.5`, `25`, `50`, `100`, `200 MHz`) keeping or defaulting channel width to `50 kHz`.
- **Line:** picks a rest spectral line (**HI 21 cm**, **OH 1612/1665/1667/1720**, **CH3OH 6.7 GHz**, **H2O 22 GHz**, **NH3 (1,1)**, **SiO 43 GHz**) and computes $\nu_{\mathrm{center}} = \nu_{\mathrm{rest}} / (1 + z)$ from **Redshift z**. If an enabled spectral cube is loaded, a **Match cube** button tunes the centre frequency and bandwidth (`1.15×` the cube span) to enclose it.

### Grid inputs (two-of-three rule)

Following SKASim's spectral-grid rule (<span class="prov-badge prov-skasim">SKASim rule</span>), you specify **two** of `(Bandwidth, Channels, Channel width)` via **Grid inputs** and the third is derived automatically:

- **Bandwidth + channels** (`bw-n`): derives $\Delta\nu = B / n$.
- **Bandwidth + channel width** (`bw-width`): derives $n = \max(1, \mathrm{round\_half\_even}(B / \Delta\nu))$ and adjusts effective bandwidth to $B_{\mathrm{eff}} = n \cdot \Delta\nu$.
- **Channels + channel width** (`n-width`): derives $B = n \cdot \Delta\nu$.

Channel centres follow OSKAR order:

$$
f_k = \nu_{\mathrm{center}} + \left(k - \frac{n}{2} + \frac{1}{2}\right)\Delta\nu, \qquad 0 \le k < n
$$

Limits: $1 \le n \le 65{,}536$ channels, and the lower band edge $\nu_{\mathrm{center}} - B / 2$ must be strictly positive.

!!! tip "Interactive retuning on the Spectrum tab"
    On the **Spectrum** tab (`2`), you can click any receiver band to tune it, drag the amber **Observed** window to shift $\nu_{\mathrm{center}}$, or drag its left/right handles to resize $B$ live.

---

## Target & phase centre

The **Phase centre** input (in **Target & sky models**) accepts:

- **Sexagesimal ICRS coordinates:** e.g. `10h00m00.00s -30d00m00.0s`, `10:00:00 -30:00:00`, or `10h00m00s -30°00′00″`.
- **Decimal degrees:** e.g. `150.0 -30.0`.
- **Offline target names (39 built-in aliases):** e.g. `COSMOS`, `ECDFS`, `Lockman Hole`, `ELAIS-N1`, `M87`, `Centaurus A`, `Cygnus A`, `3C 286`, `PKS 1934-638`, `M82`, `Sgr A*`, `Coma Cluster`.
- **Online CDS Sesame lookup:** type any other catalogue name and press `Enter`. This is the only time the planner uses the network, and only the name is sent.
- **Blank (auto-centre):** leaving **Phase centre** blank centres the observation on the loaded sky models automatically.

You can also point the phase centre directly at any loaded model using its **Fix centre** (crosshair) or **Fix centre & FoV** (viewfinder) buttons.

---

## Observation time, dump time & RMS solver

<figure markdown="span">
  ![Annotated Observation time section showing duration, dump time, and RMS time solver](../assets/screenshots/annotated/setup-time.webp){ .screenshot }
  <figcaption><strong>Observation time</strong> section with duration slider, correlator dump time, and target-RMS solver.</figcaption>
</figure>

1. **Observation duration and unit** — numeric duration in `s`, `min`, or `h`.
2. **Duration slider** — logarithmic scale from `1 min` to `12 h`.
3. **Correlator dump time $\tau$** — integration interval per visibility dump.
4. **Dump-time presets** — one-click buttons for `½`, `1`, `2`, `4`, `8`, and `16` s.
5. **Dumps & time-smearing summary** — total number of OSKAR dumps and PB-edge time-smearing retention.
6. **Target rms** — desired image sensitivity in µJy/beam for the time solver.
7. **Target rms mode** — whether the target refers to **Auto**, **Continuum**, or **Per channel**.
8. **Solve** — computes and applies the observation duration needed to reach the target rms.

Longer tracks rotate baselines further through the $(u, v)$ plane, filling radial and azimuthal gaps and improving PSF sidelobes alongside thermal sensitivity:

<figure markdown="span">
  ![Comparison of uv coverage for 15 min snapshot, 1 h track, and 8 h track on SKA-MID AA*](../assets/screenshots/annotated/compare-uv-track.webp){ .screenshot }
  <figcaption>Effect of observation duration on SKA-MID AA* uv coverage at $\delta = -30^\circ$, centred on transit. The dashed circle marks 605 kλ at 1.679 GHz, the highest sampled sub-band frequency in this setup.</figcaption>
</figure>

1. **15 min snapshot** (`0.25 h`) — sparse radial arms with little azimuthal coverage.
2. **1 h track** (`1 h`) — curved Earth-rotation arcs begin filling the inner and mid-$uv$ plane.
3. **8 h track** (`8 h`) — dense azimuthal coverage across the inner and middle baselines.

### Duration

Set **Duration** in **s**, **min**, or **h** (`1 s` to `30 d`), or drag the logarithmic slider (`1 min` to `12 h`).

### Correlator dump time ($\tau$)

**Dump $\tau$** sets the correlator integration interval (`0.05`–`3600 s`, with quick buttons for `½`, `1`, `2`, `4`, `8`, `16` s; default **`8 s`**). The derived readout underneath shows:

- Total OSKAR dumps $N_t = \max(1, \lfloor T / \tau \rfloor)$ (capped at $1{,}000{,}000$).
- Live **PB edge retention (azimuthal mean)** (<span class="prov-badge prov-estimate">Estimate</span>) from the per-sample time-smearing model, highlighted in amber whenever retention drops below `95%`.

### Minimum elevation

**Min elevation** (degrees, default **`15°`**, <span class="prov-badge prov-estimate">Estimate</span>) is the lowest elevation at which the telescope observes. The planner uses only the part of the track at or above it: the uv coverage and its plot, the Briggs/uniform weights, the PSF, the image noise, smearing, the sky preview (dirty, restored, residuals, calibration errors) and the aperture-array beam. The readout underneath shows the **on-source time** above the limit and, when part of the track is below it, how many of the $N_t$ dumps remain. For example, a 24 h SKA-MID track at Dec $-30^\circ$ gives 11.9 h on source above `15°` and the same PSF and noise as an 11.9 h track centred on transit; requesting more time adds nothing until the target rises again.

The same setting appears in the **Beam & track** tab, where the excluded part of the observed track is drawn dashed red. Neither SKASim nor the planner's telescope registry defines per-telescope limits; `15°` suits dishes, and for aperture arrays (SKA-LOW, LOFAR) a higher value such as `30°`–`45°` gives conservative estimates.

If the whole track is below the limit (or the target never rises), the estimates stop with an error (`track_below_min_elevation` or `never_rises`) that says what to change. When the target is too low for the telescope all day, the message offers **Move target to Dec …** (same right ascension, 60° high at transit; the demo sky models move with it) and, when the target does rise, **Observe down to …°**. The exported SKASim config is not affected (see the notes below).

### Time for rms solver

Enter a target image RMS in **µJy/beam**, choose **Auto** (per-channel in `cube` mode, continuum otherwise), **Continuum**, or **Per channel**, and click **Solve**. The planner scales the on-source time $T$ above the minimum elevation as $T_{\mathrm{new}} = T \cdot (\sigma / \sigma_{\mathrm{target}})^2$ and takes the shortest track (same start rule) that contains $T_{\mathrm{new}}$ above the limit. A longer track also changes the weighting, so it repeats this with the new track until the rms is within 0.5% of the target, and then updates the plan duration. The longest duration is 30 days. When that is not enough, the message says which rms 30 days give. When the target sets, the solved duration is longer than the on-source time, and the message shows both.

---

## Track timing & SKASim notes

By default, `skasim-planner` **centres the observation track on meridian transit (culmination)**:

$$
H \in \left[-\frac{\Delta H_{\mathrm{track}}}{2},\ +\frac{\Delta H_{\mathrm{track}}}{2}\right], \qquad \Delta H_{\mathrm{track}} = 2\pi \frac{T}{T_{\mathrm{sid}}}
$$

To specify an exact UTC start time instead, open the **Beam & track** tab (`4`) and set **Start time (UTC, optional)** (click **Clear (centre on transit)** to return to transit-centred mode). You can also adjust **Min elevation (°)** (default `15°`): track time below it is excluded from every estimate (see [Minimum elevation](#minimum-elevation)).

!!! warning "SKASim notes to be aware of"
    1. **Track start without `start_time`:** the planner centres the track on culmination ($H \in [-\Delta H/2, +\Delta H/2]$) and emits warning `centred_track`. **Set an explicit UTC start time** in **Beam & track** (or pass `--track-mode skasim_culmination_start` on the CLI) to choose the start yourself.
    2. **Dump time $\tau$:** setting `Dump τ` outside `[7.5, 8.5] s` triggers an informational note (`custom_dump_time`).
    3. **No elevation flagging:** SKASim simulates every dump of its track, so a SKASim image of a track that dips below the minimum elevation includes them, unlike the planner's estimates. The planner warns with `skasim_low_elevation_dumps`. To keep both in step, choose a duration and start time that keep the target above the limit (the `low_elevation` warning gives the longest such duration).

---

## Noise & engine

The **Noise & engine** section controls both the SKASim thermal-noise configuration and the planner's numerical engine settings:

<figure markdown="span">
  ![Annotated Noise & engine section showing thermal-noise mode, SEFD file, efficiency, gridding kernel, and dump sampling](../assets/screenshots/annotated/setup-noise.webp){ .screenshot }
  <figcaption><strong>Noise &amp; engine</strong> section of the setup panel.</figcaption>
</figure>

1. **Thermal-noise mode** — chooses between SEFD injection, OSKAR visibility noise range, OSKAR telescope-model noise, and noiseless.
2. **SEFD file** — station SEFD table referenced by SKASim.
3. **SEFD JSON download** — generates and downloads a SKASim-compatible station SEFD JSON table.
4. **Correlator efficiency $\eta_c$** — efficiency factor applied in the radiometer equation (default `0.88`).
5. **Gridding kernel** — selects the preview engine's gridding kernel (**Kaiser-Bessel (AA)** or **Nearest-cell**).
6. **Dump sampling** — **Exact** grids every physical dump instead of adaptive thinning.

### Thermal noise modes

| Mode | SKASim config mapping | Provenance |
| --- | --- | --- |
| **SEFD injection (SKASim)** | `noise_injection.enabled = true`, `sefd_file`, `eta_c` (default `0.88`) | <span class="prov-badge prov-skasim">SKASim rule</span> for bundled tables; <span class="prov-badge prov-placeholder">Placeholder</span> for provisional bands/models |
| **OSKAR visibility noise range** | `noise_rms_start`, `noise_rms_end` (Jy per visibility across channel ramp) | <span class="prov-badge prov-estimate">Estimate</span> |
| **OSKAR telescope-model noise** | `rms = true` (delegated to OSKAR's `.tm` noise files) | <span class="prov-badge prov-fullsim">Full simulation needed</span> (sensitivity KPIs show `—`) |
| **Noiseless** | All noise fields disabled | No sensitivity: the rms tiles show `—` |

- **SKA-LOW SEFD model:** Choose between **Braun 2019 (anchored)** (default, <span class="prov-badge prov-placeholder">Placeholder</span> — tracks the Galactic noise slope from 50–350 MHz anchored to SKASim's `5283.2 Jy` at 200 MHz) and **SKASim flat 5283 Jy** (<span class="prov-badge prov-skasim">SKASim rule</span>).
- **Generate & download SEFD JSON:** Generates a SKASim-compatible station SEFD JSON file for the active array and frequency (useful when running SKASim on bands without a bundled table, such as SKA-MID Bands 3–4 or SKA-LOW at non-200 MHz frequencies).
- **Observatories without bundled SEFD tables** (**LOFAR**, **ATCA**, **ALMA**, **CARMA**, **SMA**): the planner has no noise data for them, so it shows no sensitivity until you give a local `sefd_file` JSON path or a noise level per visibility (**OSKAR visibility noise range**).
- **A level per visibility is fixed:** it does not follow the channel width or the dump time. Splitting the same band into four times more channels would halve the image rms, which is not physical. Set the level again when you change either of them.

### Planner engine settings

These settings affect only the planner's calculations and are **not** written into exported SKASim configs:

- **Kernel:** **Kaiser-Bessel (AA)** (default 4-cell anti-aliased gridding with analytical deapodisation) or **Nearest-cell (v2.1)** (legacy PoC parity).
- **Dump sampling — Exact (all dumps):** when unchecked (**Fast** / adaptive), large arrays thin time steps above `2.5 × 10⁷` samples for sub-second interactivity; check **Exact** to grid every physical dump (up to `2.5 × 10⁹` visibilities).
