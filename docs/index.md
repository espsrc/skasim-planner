# skasim-planner

**`skasim-planner`** is a fast, local radio interferometry observation planner and Fourier-plane preview tool for standalone observation planning and preparing validated [SKASim](https://github.com/espsrc/skasim) simulation configurations.

It runs offline on your laptop or on a shared regional-centre server with minimal pure-Python dependencies (`numpy`, `astropy`, `pydantic`, `fastapi`, `uvicorn`) — no OSKAR, Karabo, WSClean, CASA, or SciPy installation is required.

<figure markdown="span">
  ![skasim-planner main interface showing SKA-MID AA* sky preview, setup panel, and results column](assets/screenshots/01-overview-light.webp){ .screenshot }
  <figcaption>The default SKA-MID AA* Band 2 continuum plan uses a centre frequency of 1,355 MHz, an 810 MHz bandwidth, and 64 channels. The setup panel, Sky preview, and live results show the <code>cont</code> pass.</figcaption>
</figure>

---

## Purpose & who it is for

Planning a radio interferometry observation — or configuring an end-to-end SKASim visibility simulation — requires balancing angular resolution, surface-brightness sensitivity, field of view, bandwidth and time-average smearing, uv coverage, primary-beam attenuation, and deconvolution depth. Running a full visibility simulator to explore parameter space takes minutes to hours per iteration.

`skasim-planner` answers planning questions in milliseconds to seconds:

- **Observation planners** exploring sensitivity, synthesised beam shape, largest angular scale, elevation tracks, and smearing across **59 array layouts from 10 observatories** (SKA-MID, SKA-LOW, MeerKAT, VLA, LOFAR, e-MERLIN, ALMA, ATCA, CARMA, and SMA).
- **SKASim users** assembling sky models, validating receiver bands and WSClean imaging passes, and exporting a self-contained run bundle (`.zip`) ready for `skasim --config skasim-plan.json`.
- **Proposal writers and instrument scientists** testing how Briggs weighting, uv cuts, Gaussian tapers, station flagging, primary-beam correction, CLEAN residuals, and residual calibration errors affect real FITS/CASA sky models or component catalogues.

---

## Key features

- **Instant radiometer & weighting estimates:** Stokes-I continuum and per-channel thermal RMS, brightness-temperature sensitivity $\Delta T_b$, Briggs / natural / uniform weighting factor $F_{\mathrm{wt}}$, Gaussian uv tapers, `-minuv-l` / `-maxuv-l` cuts, and an interactive **Time for rms** solver.
- **Synthesised PSF & interactive array control:** 512² Kaiser–Bessel anti-aliased PSF gridding, 12-azimuth half-power ellipse fitting, principal-axis cuts, interactive station flagging directly on the array layout, and named configurations (including **e-MERLIN with / without Lovell**).
- **Physical & SKASim-parity primary beams:** Cited per-station-type primary beams (including heterogeneous baseline beams for SKA-MID, e-MERLIN, LOFAR ILT, and CARMA, plus elevation foreshortening for planar aperture arrays), alongside a **SKASim parity** Gaussian mode.
- **Interactive Fourier sky preview:** GPU-accelerated (WebGL2) **Restored**, **Dirty**, **Model × PB**, and **Model** views from **1/16×** (zoomed out beyond the imaged FoV) to **256×**, with **PB-corrected** views, configurable **PB cutoff**, noise-anchored `asinh`/`sqrt`/`linear` stretches, local $\sigma$ contours, channel scrubbing, and **2-D / 3-D FITS** export.
- **Experimental physical imaging effects:** Toggle anisotropic bandwidth and time-average smearing, multi-level CLEAN residual sidelobes (from both inside and outside the imaged field), and scalar antenna gain calibration errors with predicted and measured dynamic range.
- **Bring your own sky models (or generate them):** Drag-and-drop JSON/CSV component catalogues, FITS Stokes-I + spectral-index ($\alpha$) maps, CASA `.model`/`.image`/`.tt0`/`.tt1` folders, and FITS spectral cubes, plus built-in **Demo field** models and synthetic extragalactic **Background** catalogues with optional extended radio galaxies (FR I, FR II, bent tails). **Move model to phase centre** re-centres any model in memory without touching your files.
- **Validated SKASim hand-off & CLI:** Import or edit SKASim JSON configs live, export portable `.zip` run bundles, save/reopen planner sessions, export Markdown/JSON summaries, or script `skasim-planner validate` and `skasim-planner estimate` from the command line.

---

## Understanding provenance labels

Every scientific value in the interface, API responses, and exported summaries carries an explicit **provenance badge** so you can tell at a glance whether a number comes directly from SKASim's rules or from the planner's analytical/Fourier estimate engine:

| Badge | API value | Meaning | Examples |
| --- | --- | --- | --- |
| <span class="prov-badge prov-skasim">SKASim rule</span> | `skasim_rule` | Audited configuration or runtime rule mirrored directly from `espsrc/skasim`. | Spectral grid resolution, image pixel/cell derivation, bundled SEFD tables (SKA-MID Bands 1/2/5a/5b, MeerKAT/VLA/e-MERLIN L-band), WSClean defaults, SKASim parity beam. |
| <span class="prov-badge prov-estimate">Estimate</span> | `estimate` | Analytical or numerical calculation performed by `skasim-planner`'s estimate engine. | Synthesised PSF, Briggs weighting factor, radiometer RMS, physical primary beams, elevation track, smearing retention, sky previews, CLEAN residuals, calibration errors, MS size. |
| <span class="prov-badge prov-placeholder">Placeholder</span> | `placeholder` | Provisional input or any result derived from one. | Braun-anchored SKA-LOW SEFD model, SKA-MID Bands 3–4 (`350 Jy`), L-band SEFDs reused outside L-band on MeerKAT/VLA/e-MERLIN, generic fallback beam for unknown custom `.tm` arrays. |
| <span class="prov-badge prov-fullsim">Full simulation needed</span> | `full_sim_needed` | Quantity that cannot be estimated analytically and requires running OSKAR / SKASim. | OSKAR telescope-model noise (`rms = true`), ionospheric phase screens on long SKA-LOW baselines, post-CLEAN wide-band spectral structure. |

!!! tip "Showing full provenance labels in the UI"
    By default, compact coloured dots appear next to values (hover any dot to see its provenance and formula). Click the **Help (`?`)** icon in the top header and enable **Show provenance as text labels** to display full text badges throughout the interface.

---

## Where to go next

- **[Installation & Quick Start](getting-started/index.md)** — install `skasim-planner`, launch the UI, and build your first observation plan in 5 minutes.
- **[Use Cases](getting-started/use-cases.md)** — step-by-step recipes for continuum, HI cubes, SKA-LOW wide fields, e-MERLIN, smearing checks, and SKASim export.
- **[Showcase Gallery Guide](getting-started/gallery-reproduction.md)** — reproducing the five published `skasim-gallery` science cases (MIGHTEE, circular polarization, staged delivery, redshifted galaxies, HI kinematics) with benchmark tables and SKASim 0.5 caveats.
- **[User Guide](user/telescope-array.md)** — detailed walkthrough of every setup section, tab, and export option.
- **[Physical & Mathematical Models](physics/models.md)** — complete equations, conventions, and literature references behind every calculation.
- **[Synthetic Sky Population](physics/sky-population.md)** — the demo field and background source models, adopted numbers, and the surveys behind them.
- **[Optimisation & Benchmarks](performance/optimisation.md)** — CPU optimisations, thread tuning, caching, and measured speed-up plots.
