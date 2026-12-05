# Target & Sky Models

The **Target & sky models** section manages your phase centre and every sky model included in sensitivity detectability, apparent spectra, Fourier sky previews, and exported SKASim bundles.

---

## Supported sky-model formats

Drag and drop files or folders onto the dropzone, click **browse files** / **folder**, or enter a server-local path (when running on localhost without `--disable-local-paths`):

| Format | Extensions / structure | SKASim model type | Notes |
| --- | --- | --- | --- |
| **JSON component catalogue** | `.json` | `component_sky_model` | Native SKASim component list (`ra`, `dec`, `I`, `Q`, `U`, `V`, `ref_freq`, `spec_index`, `rot_meas`, `major_axis`, `minor_axis`, `pa`, redshifts). |
| **CSV / text component catalogue** | `.csv`, `.txt` (comma, semicolon, or whitespace delimited) | `component_sky_model` | Requires `ra` (`ra_deg`), `dec` (`dec_deg`), and `I` (`flux`, `s`, `flux_jy`, `stokes_i`) columns in degrees and Jy. Optional columns: `q`, `u`, `v`, `ref_freq`/`freq`, `spec_index`/`alpha`, `rot_meas`/`rm`, `major_axis`/`maj`, `minor_axis`/`min`, `pa`. Defaults: `ref_freq = 1.4 GHz`, `spec_index = -0.7`. Exportable as SKASim JSON. |
| **FITS Stokes-I image** | `.fits`, `.fit`, `.fts` (2-D or degenerate 3-D/4-D Stokes I) | `static_stokes_maps` | Flux-conserving reprojection supporting SIN, TAN, CAR, and non-ICRS WCS frames. |
| **FITS continuum + spectral-index ($\alpha$) map** | Stokes-I FITS + companion $\alpha$ FITS | `continuum_i_alpha` | Expand a loaded `static_stokes_maps` model and click **Attach α FITS…** (or pass comma-separated paths `stokes_i.fits,alpha.fits` via server path). Evaluates $I(\nu) = I_0 (\nu / \nu_{\mathrm{ref}})^\alpha$. |
| **CASA image / Taylor-term directory** | `.model`, `.image`, `.tt0`, `.tt1` folder | `static_stokes_maps` / `casa_taylor_terms` | Drop a CASA directory or use **folder** upload. Attach a companion `.tt1` directory via **Attach .tt1 folder…** to evaluate $I(\nu) = \mathrm{tt}_0 + \mathrm{tt}_1 (\nu - \nu_{\mathrm{ref}}) / \nu_{\mathrm{ref}}$. |
| **FITS spectral cube** | 3-D / 4-D `.fits` with frequency/velocity axis | `spectral_cube` | Channels integrated over each observing channel/slab. Must overlap the observing band within `±1%` of $B$ (`cube_outside_band`). Non-`TOPOCENT` spectral frames trigger `cube_specsys_topocentric` (no Doppler conversion). |

!!! note "Stokes I limitation for image & cube models"
    FITS and CASA images/cubes contribute to **Stokes I** only; non-Stokes-I headers are rejected on load. Full Stokes (`I, Q, U, V` with Faraday rotation measure `RM`) is supported for component catalogues.

---

## Quick Source Builder

Inline point/Gaussian component models can be created programmatically via [`POST /api/models/builder`](../reference/api-cli.md#http-api-endpoints-srcskasim_plannerapiroutespy) (there is no button in the web UI to create a new inline source model from scratch). When a session contains a model with `inline_sources`, click its pencil (`✎`) icon to edit it in the **Quick Source Builder**:

- Add point or elliptical Gaussian sources specified by offsets `ΔE (″)`, `ΔN (″)` relative to the phase centre, `Flux (mJy)`, spectral index `α`, `Maj (″)`, `Min (″)`, and `PA (°)`. Setting `Maj = 0″` creates a point source.
- Includes one-click **Quick templates**: **Point + 6″ galaxy** and **Double-lobe AGN**.
- Saved models are stored as standard `component_sky_model` catalogues and can be downloaded as SKASim JSON or bundled directly into a run zip.

---

## Built-in demo models & Demo field

`skasim-planner` bundles three deterministic in-memory demo sky models:

1. **Field component catalogue** (`models/field_catalogue.json`): 160 radio sources across two radial populations ($0^\circ\text{–}0.55^\circ$ and $0.55^\circ\text{–}1.85^\circ$), mixing point sources and $2''\text{–}12''$ elliptical Gaussians across four spectral-index classes ($\alpha \in [-1.55, +1.25]$).
2. **FR II radio galaxy** (`models/frii_stokes_i.fits` + `models/frii_alpha.fits`): $160 \times 160$ pixel ($0.5''/\mathrm{px}$) continuum + spectral-index map offset $(+5', +3')$ from the demo centre, with a flat-spectrum core ($\alpha = +0.25$) and steep-spectrum lobes/hotspots (total flux `85 mJy` at `1.4 GHz`).
3. **HI disc galaxy ($z = 0.0195$)** (`models/hi_disc_cube.fits`): $128 \times 64 \times 64$ spectral cube ($25\,\mathrm{kHz}$ channels, $3''/\mathrm{px}$) offset $(-5', -4')$ from the demo centre, modelling a rotating inclined disc ($i = 60^\circ$, $v_{\max} = 180\,\mathrm{km\,s^{-1}}$, integrated flux $2.0\,\mathrm{Jy\,km\,s^{-1}}$).

### Demo field with declination selector

In **Target & sky models**, the **Demo field** row lets you (re-)add all three demo models at any declination:

- **Declination selector (`−80°` to `+80°` in `10°` steps):** defaults automatically to the nearest multiple of `10°` to the active telescope's site latitude that reaches $\ge 30^\circ$ transit elevation (e.g. `−30°` for SKA-MID/SKA-LOW/MeerKAT, `+30°` for VLA, `+50°` for e-MERLIN/LOFAR, `−20°` for ALMA, `+20°` for SMA, `+40°` for CARMA). Switching telescopes updates this default unless you manually pick a declination.
- **Add demo field** button: places all three demo models at $\mathrm{RA} = 150^\circ$ and the chosen declination, replacing any previous demo models while keeping your uploaded models intact. Clicking it does **not** overwrite your phase centre — use a demo model's crosshair icon (`Fix centre`) or clear **Phase centre** to auto-centre on the demos.

---

## Synthetic extragalactic background sources

The **Background** row generates a realistic extragalactic radio source catalogue centred on your active phase centre, allowing you to test confusion, CLEAN residuals, calibration scatter, and wide-field sidelobes without preparing an external catalogue.

<figure markdown="span">
  ![Target and sky models panel showing Demo field and Background controls with 300 synthetic background sources rendered in the Sky preview](../assets/screenshots/12-sky-background-sources.webp){ .screenshot }
  <figcaption><strong>Target &amp; sky models</strong> expanded with the <strong>Demo field</strong> and <strong>Background</strong> rows, after adding 300 Matthews et al. (2021) synthetic background sources across <code>50% PB</code>.</figcaption>
</figure>

### Controls

- **Field diameter (fraction of primary-beam FWHM):** `10% PB` (default), `25% PB`, `50% PB`, or `100% PB`.
- **Source count:** `100 src`, `300 src` (default), or `1000 src`.
- **Realization seed:** `Seed 1` – `Seed 5` (deterministic: identical inputs and seed yield the exact same catalogue).
- **Include extended radio galaxies** is on by default. Clear it and regenerate with the same seed to compare the same galaxies and their 1.4 GHz fluxes as single Gaussians.
- **Add background sources** button: creates or updates a single model named **`Synthetic background (counts: Matthews+2021)`** (`models/synthetic_background.json`). Regenerating with new options replaces the previous synthetic background in place without touching demos or user uploads.

### Physical model & $1\,\mu\mathrm{Jy}$ flux floor

- **Source counts:** 1.4 GHz piecewise power-law differential counts $n(S)$ from **Matthews, Condon, Cotton & Mauch (2021)** (MeerKAT DEEP2 Table 5 + NVSS Table 6, bright cap $S_{\max} = 1\,\mathrm{Jy}$), with exact inverse-CDF sampling.
- **Flux cutoff & $1\,\mu\mathrm{Jy}$ floor:** The faint flux limit $S_{\min}(1.4\,\mathrm{GHz})$ is solved analytically so $N(>S_{\min}, <1\,\mathrm{Jy}) \cdot \Omega_{\mathrm{cap}} = N_{\mathrm{req}}$, clamped at a **$1\,\mu\mathrm{Jy}$ floor** ($S_{\mathrm{floor}} = 10^{-6}\,\mathrm{Jy}$, ~1 decade below the faintest direct DEEP2 bin at $11.73\,\mu\mathrm{Jy}$, using Matthews et al. §4's $P(D)$ slope $S^2 n(S) \propto S^{1/2}$). On very narrow fields where reaching $N_{\mathrm{req}}$ would require dipping below $1\,\mu\mathrm{Jy}$ (for example, `10% PB` on e-MERLIN L-band, where $N(>1\,\mu\mathrm{Jy}) \cdot \Omega \approx 37$), the generator clamps $S_{\min} = 1\,\mu\mathrm{Jy}$, emits only $\mathrm{round}(N(>1\,\mu\mathrm{Jy}) \cdot \Omega)$ sources, and displays an amber notice beneath the controls (e.g. *`37 sources (flux floor 1 µJy reached; field too small for 300)`*).

Most galaxies are single elliptical Gaussians with a faint-end median size near 1″. A small population has two lobes, bright inner jets, or bent tails. The status beneath the generator gives the number of extended systems and the number of catalogue components. An extended galaxy counts once toward the requested source count and contributes five or seven rows to the SKASim export.

At 150 MHz, the steep lobes brighten relative to their flat cores. Zoom in on a bright source with LOFAR international baselines to separate compact knots. A taper blends nearby components and increases sensitivity per beam to diffuse emission. At subarcsecond resolution many ordinary galaxies spread over several beams and can fall below the noise. [Population and spectral model](../physics/models.md#extended-radio-galaxies)

---

## Managing loaded models

Each model row displays its colour swatch (matching its footprint on the **Sky** tab and curve on the **Spectrum** tab), enable/disable checkbox, name, size/count token, and quick actions:

- **Crosshair (`Fix centre`):** sets the observation's **Phase centre** to the model's centre.
- **Viewfinder (`Fix centre & FoV`):** sets both **Phase centre** and the active pass's **FoV** to frame the model.
- **Move to phase centre (`Move model to phase centre`):** re-centres the model on the current **Phase centre** in memory without modifying your files on disk (component catalogues use an exact North-preserving spherical rotation that preserves angular separations and position angles; FITS/CASA images, cubes, and spectral-index maps update their WCS reference around the model centre pixel). Moved models display a **`moved`** badge showing the original centre in its tooltip — click the badge or **Restore original position** in the expanded details to undo. Exporting a SKASim run bundle writes moved copies (updated FITS WCS and rotated JSON catalogue rows) and never references the original file paths for moved models.
- **Expand (click model name):** reveals the SKASim type, centre/span (and original centre when moved), detectability summary (**Apparent flux**, **Peak Jy/beam**, **Peak S/N**, count of sources `≥ 5σ`, and **`Larger than LAS`** badge if the source exceeds the array's largest angular scale), plus **Move to phase centre** / **Restore original position**, **Download JSON** (for catalogues), or **Attach α FITS…** / **Attach .tt1 folder…** (for images).
- **Remove (`✕`):** deletes the model from the current session.
