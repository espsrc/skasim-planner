# Observation & Time

This page covers the **Spectral setup**, **Observation time**, and **Noise & engine** sections of the setup panel, plus phase-centre and track-timing controls.

---

## Spectral setup

The **Spectral setup** section configures the centre frequency $\nu_{\mathrm{center}}$, total bandwidth $B$, channel count $n$, and channel width $\Delta\nu$.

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
- **Online CDS Sesame lookup:** any other catalogue name resolves automatically when online.
- **Blank (auto-centre):** leaving **Phase centre** blank centres the observation on the loaded sky models automatically.

You can also point the phase centre directly at any loaded model using its **Fix centre** (crosshair) or **Fix centre & FoV** (viewfinder) buttons.

---

## Observation time, dump time & RMS solver

### Duration

Set **Duration** in **s**, **min**, or **h** (`1 s` to `30 d`), or drag the logarithmic slider (`1 min` to `12 h`).

### Correlator dump time ($\tau$)

**Dump $\tau$** sets the correlator integration interval (`0.05`–`3600 s`, with quick buttons for `½`, `1`, `2`, `4`, `8`, `16` s; default **`8 s`**). The derived readout underneath shows:

- Total OSKAR dumps $N_t = \max(1, \lfloor T / \tau \rfloor)$ (capped at $1{,}000{,}000$).
- Live **PB edge retention (azimuthal mean)** (<span class="prov-badge prov-estimate">Estimate</span>) from the per-sample time-smearing model, highlighted in amber whenever retention drops below `95%`.

### Time for rms solver

Enter a target image RMS in **µJy/beam**, choose **Auto** (per-channel in `cube` mode, continuum otherwise), **Continuum**, or **Per channel**, and click **Solve**. The backend solves $T_{\mathrm{new}} = T \cdot (\sigma / \sigma_{\mathrm{target}})^2$ (iterating for the exact weighting/track update and clamping to `[1 s, 30 d]`) and updates the plan duration immediately.

---

## Track timing & SKASim 0.5 caveats

By default, `skasim-planner` **centres the observation track on meridian transit (culmination)**:

$$
H \in \left[-\frac{\Delta H_{\mathrm{track}}}{2},\ +\frac{\Delta H_{\mathrm{track}}}{2}\right], \qquad \Delta H_{\mathrm{track}} = 2\pi \frac{T}{T_{\mathrm{sid}}}
$$

To specify an exact UTC start time instead, open the **Beam & track** tab (`4`) and set **Start time (UTC, optional)** (click **Clear (centre on transit)** to return to transit-centred mode). You can also adjust **Min elevation (°)** (default `15°`) to flag tracks that dip below your horizon limit.

!!! warning "Two SKASim 0.5 caveats to be aware of"
    1. **Track start without `start_time`:** SKASim 0.5 starts the observation *at* culmination ($H \in [0, +\Delta H_{\mathrm{track}}]$) when `observation.start_time` is omitted, whereas the planner centres on culmination ($H \in [-\Delta H/2, +\Delta H/2]$). The planner emits warning `centred_track`; **set an explicit UTC start time** in **Beam & track** (or pass `--track-mode skasim_culmination_start` on the CLI) if you need bit-aligned tracks with SKASim 0.5.
    2. **Dump time $\tau$:** SKASim 0.5's pipeline hardcodes `7.997 s` dumps regardless of planner `dump_time_s`. Setting `Dump τ` outside `[7.5, 8.5] s` triggers an informational note (`custom_dump_time`) reminding you of the difference.

---

## Noise & engine

The **Noise & engine** section controls both the SKASim thermal-noise configuration and the planner's numerical engine settings:

### Thermal noise modes

| Mode | SKASim config mapping | Provenance |
| --- | --- | --- |
| **SEFD injection (SKASim)** | `noise_injection.enabled = true`, `sefd_file`, `eta_c` (default `0.88`) | <span class="prov-badge prov-skasim">SKASim rule</span> for bundled tables; <span class="prov-badge prov-placeholder">Placeholder</span> for provisional bands/models |
| **OSKAR visibility noise range** | `noise_rms_start`, `noise_rms_end` (Jy per visibility across channel ramp) | <span class="prov-badge prov-estimate">Estimate</span> |
| **OSKAR telescope-model noise** | `rms = true` (delegated to OSKAR's `.tm` noise files) | <span class="prov-badge prov-fullsim">Full simulation needed</span> (sensitivity KPIs show `—`) |
| **Noiseless** | All noise fields disabled | <span class="prov-badge prov-skasim">SKASim rule</span> |

- **SKA-LOW SEFD model:** Choose between **Braun 2019 (anchored)** (default, <span class="prov-badge prov-placeholder">Placeholder</span> — tracks the Galactic noise slope from 50–350 MHz anchored to SKASim's `5283.2 Jy` at 200 MHz) and **SKASim flat 5283 Jy** (<span class="prov-badge prov-skasim">SKASim rule</span>).
- **Generate & download SEFD JSON:** Generates a SKASim-compatible station SEFD JSON file for the active array and frequency (useful when running SKASim on bands without a bundled table, such as SKA-MID Bands 3–4 or SKA-LOW at non-200 MHz frequencies).
- **Observatories without bundled SEFD tables** (**LOFAR**, **ATCA**, **ALMA**, **CARMA**, **SMA**): default to **OSKAR visibility noise range**, or you can provide a custom local `sefd_file` JSON path.

### Planner engine settings

These settings affect only the planner's calculations and are **not** written into exported SKASim configs:

- **Kernel:** **Kaiser-Bessel (AA)** (default 4-cell anti-aliased gridding with analytical deapodisation) or **Nearest-cell (v2.1)** (legacy PoC parity).
- **Dump sampling — Exact (all dumps):** when unchecked (**Fast** / adaptive), large arrays thin time steps above `2.5 × 10⁷` samples for sub-second interactivity; check **Exact** to grid every physical dump (up to `2.5 × 10⁹` visibilities).
