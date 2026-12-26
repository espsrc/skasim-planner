# Target & Sky Models

The **Target & sky models** section manages your phase centre and every sky model included in sensitivity detectability, apparent spectra, Fourier sky previews, and exported SKASim bundles.

---

## Supported sky-model formats

Drag and drop files or folders onto the dropzone, click **browse files** / **folder**, or enter a server-local path (when running on localhost without `--disable-local-paths`):

| Format | Extensions / structure | SKASim model type | Notes |
| --- | --- | --- | --- |
| **JSON component catalogue** | `.json` | `component_sky_model` | Native SKASim component list, or one source object per line (`ra`, `dec`, `I`, `Q`, `U`, `V`, `ref_freq`, `spec_index`, `rot_meas`, `major_axis`, `minor_axis`, `pa`, redshifts). |
| **CSV / TSV / VizieR text catalogue** | `.csv`, `.tsv`, `.txt` (comma, tab, semicolon, pipe, or whitespace delimited) | `component_sky_model` | Accepts decimal degrees or sexagesimal coordinates (`10:00:00`, `10h00m00s`, `10 00 00`), VizieR column names (`RAJ2000`/`DEJ2000`, `_RAJ2000`/`_DEJ2000`, `RA_ICRS`/`DE_ICRS`, `Sint`/`S_int`/`F1.4`), explicit units in column headers or a VizieR second unit row (`mJy`, `uJy`/`µJy`, `MHz`, `GHz`, `arcmin`), and blank or `---` optional fields (`spec_index` defaults to `-0.7`, `ref_freq` to `1.4 GHz`). Exportable as SKASim JSON. |
| **VOTable catalogue** | `.vot`, `.votable`, `.xml` | `component_sky_model` | Parses standard IVOA / VizieR VOTables using column names or UCDs (`pos.eq.ra`, `pos.eq.dec`, `phot.flux.density`, `spect.index`, `phys.angsize.*`), automatic Astropy unit conversion (`mJy`, `uJy`, `MHz`, `deg`, `arcsec`), sexagesimal strings, and masked optional cells. Exportable as SKASim JSON. |
| **FITS Stokes-I image** | `.fits`, `.fit`, `.fts` (2-D or degenerate 3-D/4-D Stokes I) | `static_stokes_maps` | Flux-conserving reprojection supporting SIN, TAN, CAR, and non-ICRS WCS frames. |
| **FITS continuum + spectral-index ($\alpha$) map** | Stokes-I FITS + companion $\alpha$ FITS | `continuum_i_alpha` | Expand a loaded `static_stokes_maps` model and click **Attach α FITS…** (or pass comma-separated paths `stokes_i.fits,alpha.fits` via server path). Evaluates $I(\nu) = I_0 (\nu / \nu_{\mathrm{ref}})^\alpha$. |
| **CASA image / Taylor-term directory** | `.model`, `.image`, `.tt0`, `.tt1` folder | `static_stokes_maps` / `casa_taylor_terms` | Drop a CASA directory or use **folder** upload. Attach a companion `.tt1` directory via **Attach .tt1 folder…** to evaluate $I(\nu) = \mathrm{tt}_0 + \mathrm{tt}_1 (\nu - \nu_{\mathrm{ref}}) / \nu_{\mathrm{ref}}$. |
| **FITS spectral cube** | 3-D / 4-D `.fits` with frequency/velocity axis | `spectral_cube` | Channels integrated over each observing channel/slab. Must overlap the observing band; channels outside it are not simulated (`cube_outside_band`). Non-`TOPOCENT` spectral frames trigger `cube_specsys_topocentric` (no Doppler conversion). |

!!! note "Flux units of images and cubes"
    Images and cubes must be in Jy/pixel (also mJy, µJy or nJy per pixel). An image in Jy/beam is converted to Jy/pixel with the beam in its header (`BMAJ`, `BMIN`, or the CASA restoring beam). Without a beam, or in another unit such as K, the file is refused, because its flux is unknown. An image without a `BUNIT` is taken as Jy/pixel and marked as an error, because SKASim refuses it.

!!! note "Stokes I limitation for image & cube models"
    FITS and CASA images/cubes contribute to **Stokes I** only; non-Stokes-I headers are rejected on load. Full Stokes (`I, Q, U, V` with Faraday rotation measure `RM`) is supported for component catalogues.

---

## Quick Source Builder

Click **Create source…** in the **Target & sky models** section (or call [`POST /api/models/builder`](../reference/api-cli.md#http-api-endpoints-srcskasim_plannerapiroutespy)) to create an inline point/Gaussian component model from scratch. Click any builder model's pencil (`✎`) icon to edit it later in the **Quick Source Builder**:

- Add point or elliptical Gaussian sources specified by offsets `ΔE (″)`, `ΔN (″)` relative to the phase centre, `Flux (mJy)`, spectral index `α`, `Maj (″)`, `Min (″)`, and `PA (°)`. Setting `Maj = 0″` creates a point source.
- Includes one-click **Quick templates**: **Point + 6″ galaxy** and **Double-lobe AGN**.
- Saved models are stored as standard `component_sky_model` catalogues and can be downloaded as SKASim JSON or bundled directly into a run zip.

---

## Built-in demo models & Demo field

`skasim-planner` bundles three deterministic in-memory demo sky models:

1. **Field component catalogue** (`models/field_catalogue.json`): 160 radio sources across two radial populations ($0^\circ\text{–}0.55^\circ$ and $0.55^\circ\text{–}1.85^\circ$), mixing point sources and $2''\text{–}12''$ elliptical Gaussians across four spectral-index classes ($\alpha \in [-1.55, +1.25]$).
2. **FR II radio galaxy** (`models/frii_stokes_i.fits` + `models/frii_alpha.fits`): $160 \times 160$ pixel ($0.5''/\mathrm{px}$) continuum + spectral-index map offset $(+5', +3')$ from the demo centre, with a flat-spectrum core ($\alpha = +0.25$) and steep-spectrum lobes/hotspots (total flux `85 mJy` at `1.4 GHz`).
3. **HI disc galaxy ($z = 0.0195$)** (`models/hi_disc_cube.fits`): $128 \times 64 \times 64$ spectral cube ($25\,\mathrm{kHz}$ channels, $3''/\mathrm{px}$) offset $(-5', -4')$ from the demo centre, modelling a rotating inclined disc ($i = 60^\circ$, $v_{\max} = 180\,\mathrm{km\,s^{-1}}$, integrated flux $2.0\,\mathrm{Jy\,km\,s^{-1}}$).

### Demo field at the current phase centre

In **Target & sky models**, the **Demo field** row lets you (re-)add all three demo models at the active phase centre:

- **Add demo field** button: places all three demo models at the current **Phase centre** (`config.center`), keeping their relative offsets (`(+5′, +3′)` for the FR II galaxy and `(−5′, −4′)` for the HI disc), and replacing any previous demo models while leaving your uploaded models and synthetic background intact. To place the demo field elsewhere, change **Phase centre** first. If **Phase centre** is empty, the planner uses the current derived phase centre, or falls back to $\mathrm{RA} = 150^\circ, \mathrm{Dec} = -30^\circ$ with a status note.

---

## Synthetic extragalactic background sources

The **Background** row generates a realistic extragalactic radio source catalogue centred on your active phase centre, allowing you to test confusion, CLEAN residuals, calibration scatter, and wide-field sidelobes without preparing an external catalogue.

<figure markdown="span">
  ![Comparison of synthetic background sources without and with extended radio galaxies at 150 MHz on SKA-LOW AA*](../assets/screenshots/annotated/compare-extended-galaxies.webp){ .screenshot }
  <figcaption>Synthetic background at 150 MHz on SKA-LOW AA* with Briggs −0.5, a field diameter of 25% PB, a density of 1,000 deg⁻², and seed 2. Both panels show 64× zoom.</figcaption>
</figure>

1. **Without extended radio galaxies.** Each host appears as a single elliptical Gaussian, with its size drawn from the star-forming galaxy distribution.
2. **With extended radio galaxies.** The central host has a flat-spectrum core and bent, steep-spectrum arms spanning about 64″, with an integrated flux of 25 mJy at 150 MHz. Both draws preserve host positions and integrated 1.4 GHz fluxes. Each panel has its own colour scale.

### Controls

- **Field diameter:** percentage of the primary-beam FWHM (`10%`, `25%`, `50%`, `100%`, `120%`, `150%`, `200% PB` default), or **Degrees…** to enter an explicit circular diameter in degrees (`0.01°`–`10°`).
- **Source density:** `10`, `30`, `100`, `300`, `1,000` (default), `3,000`, `10,000`, or `30,000 /deg²`. Each option displays its equivalent 1.4 GHz flux limit $S_{\min}$ from the Matthews et al. (2021) integral counts (for example, `1,000 /deg²` $\approx 98\,\mu\mathrm{Jy}$ and `10,000 /deg²` $\approx 16\,\mu\mathrm{Jy}$).
- **Realization seed:** `Seed 1` – `Seed 5` (deterministic: identical inputs and seed yield the exact same catalogue).
- **Include extended radio galaxies** is on by default. Clear it and regenerate with the same seed to compare the same galaxies and their 1.4 GHz fluxes as single Gaussians.
- **Add background sources** button: creates or updates a single model named **`Synthetic background (counts: Matthews+2021)`** (`models/synthetic_background.json`). Regenerating with new options replaces the previous synthetic background in place without touching demos or user uploads.

### Physical model, $1\,\mu\mathrm{Jy}$ flux floor & host cap

- **Source counts:** 1.4 GHz piecewise power-law differential counts $n(S)$ from **Matthews, Condon, Cotton & Mauch (2021)** (MeerKAT DEEP2 Table 5 + NVSS Table 6, bright cap $S_{\max} = 1\,\mathrm{Jy}$), with exact inverse-CDF sampling.
- **Density, $1\,\mu\mathrm{Jy}$ floor & 30,000-host cap:** A chosen surface density $d$ sets the 1.4 GHz flux limit $S_{\min}$ via $N(S_{\min} < S < 1\,\mathrm{Jy}) = d$, and the generator draws Poisson-free $N = \mathrm{round}(d\,\Omega_{\mathrm{cap}})$ hosts. Densities above the **$1\,\mu\mathrm{Jy}$ flux floor** ($N(>1\,\mu\mathrm{Jy}) = 76{,}702\,\mathrm{deg}^{-2}$, ~1 decade below the faintest direct DEEP2 bin at $11.73\,\mu\mathrm{Jy}$) are capped at $1\,\mu\mathrm{Jy}$ with an amber notice. To keep generation and $512^2$ previews responsive, total host count is capped at **30,000 hosts**: when $d\,\Omega_{\mathrm{cap}} > 30{,}000$, the generator emits 30,000 hosts, raises $S_{\min}$ to match $30{,}000 / \Omega_{\mathrm{cap}}$, and shows an amber notice beneath the controls (e.g. *`Capped at 30,000 sources: S_min(1.4 GHz) = …`*).

Most galaxies are single elliptical Gaussians: star-forming galaxies have a faint-end median size near 0.5″–0.7″, compact steep-spectrum AGN are sub-arcsecond (0.25″ median) or milliarcsecond-scale cores, and flat-spectrum AGN are milliarcsecond-scale cores. A small population has a point core plus two lobes, bright inner jets, or bent tails. The status beneath the generator gives the number of hosts, effective $S_{\min}(1.4\,\mathrm{GHz})$, extended systems, and catalogue components. An extended galaxy counts once toward the host count and contributes five or seven rows to the SKASim export.

At 150 MHz, the steep lobes brighten relative to their flat cores. Zoom in on a bright source with LOFAR international baselines or e-MERLIN to separate compact cores and knots: compact AGN remain detectable at sub-arcsecond resolution while diffuse star-forming discs and lobes are resolved. A taper blends nearby components and increases sensitivity per beam to diffuse emission. [Population and spectral model](../physics/models.md#extended-radio-galaxies)

---

## Managing loaded models

<figure markdown="span">
  ![Annotated Target & sky models section showing phase centre, dropzone, demo field, background controls, extended radio galaxies toggle, moved badge, and per-model actions](../assets/screenshots/annotated/setup-models.webp){ .screenshot }
  <figcaption><strong>Target &amp; sky models</strong> section with the HI disc galaxy moved to the phase centre.</figcaption>
</figure>

1. **Phase centre (RA / Dec)** — target coordinates, built-in target name, or any other name with `Enter` (online Sesame lookup).
2. **Drop zone** — drag and drop or browse FITS images, spectral cubes, CASA folders, or JSON/CSV catalogues.
3. **Server path** — read a sky model directly from a path on the server disk (localhost only).
4. **Demo field** — click **Add demo field** to place the three demo models at the current phase centre.
5. **Background field diameter** — `10%`–`200% PB` or `Degrees…`. Defaults to `200% PB`.
6. **Background source density** — `10`–`30,000 /deg²` with equivalent $S_{\min}(1.4\,\mathrm{GHz})$. Defaults to `1,000 /deg²`.
7. **Seed & Add background sources** — reproducible realization seed (`1`–`5`) and generator button.
8. **Include extended radio galaxies** — toggles multi-component FR I, FR II, and bent-tail radio galaxies in the synthetic background.
9. **Footprint colour** — colour swatch matching the model's outline in the Sky viewer and curve in Spectrum.
10. **Show / hide** — enables or disables the model in previews, detectability, and exports.
11. **Model name** — click to expand metadata, detectability, and extra actions.
12. **`moved` badge** — click to restore the model's original position.
13. **Fix centre** — sets the observation's **Phase centre** to this model's centre.
14. **Fix centre & FoV** — sets both **Phase centre** and the active pass's FoV to frame this model.
15. **Move model to phase centre** — shifts the model in memory and leaves the source files intact.
16. **Remove model** — deletes the model from the current session.

Each model row displays its colour swatch (matching its footprint on the **Sky** tab and curve on the **Spectrum** tab), enable/disable checkbox, name, size/count token, and quick actions:

- **Crosshair (`Fix centre`):** sets the observation's **Phase centre** to the model's centre.
- **Viewfinder (`Fix centre & FoV`):** sets both **Phase centre** and the active pass's **FoV** to frame the model.
- **Move to phase centre (`Move model to phase centre`):** re-centres the model on the current **Phase centre** in memory without modifying your files on disk (component catalogues use an exact North-preserving spherical rotation that preserves angular separations and position angles; FITS/CASA images, cubes, and spectral-index maps update their WCS reference around the model centre pixel). Moved models display a **`moved`** badge showing the original centre in its tooltip — click the badge or **Restore original position** in the expanded details to undo. Exporting a SKASim run bundle writes moved copies (updated FITS WCS and rotated JSON catalogue rows) and never references the original file paths for moved models.
- **Expand (click model name):** reveals the SKASim type, centre/span (and original centre when moved), detectability summary (**Apparent flux**, **Peak Jy/beam**, **Peak S/N**, count of sources `≥ 5σ`, and **`Larger than LAS`** badge if the source exceeds the array's largest angular scale), plus **Move to phase centre** / **Restore original position**, **Download JSON** (for catalogues), or **Attach α FITS…** / **Attach .tt1 folder…** (for images).
- **Remove (`✕`):** deletes the model from the current session.

If the server no longer has the page's sky models (it was restarted, or a shared server ended an idle session), the planner rebuilds the demo, background and builder models itself. A banner names the uploaded files to load again, and an export stops until you have seen it.

<figure markdown="span">
  ![Comparison before and after moving the FR II radio galaxy model to the phase centre](../assets/screenshots/annotated/compare-move-to-center.webp){ .screenshot }
  <figcaption><strong>Move model to phase centre</strong> applied to the demo FR II radio galaxy (SKA-MID AA*, Band 2, zoom 2×).</figcaption>
</figure>

1. **Before: FR II off-axis at `(+5′, +3′)`** — default demo field with the FR II galaxy offset from the phase centre `(0′, 0′)`.
2. **After: Move model to phase centre** — the FR II model sits on `(0′, 0′)` where the primary-beam response is 100%, while the field catalogue and HI disc galaxy stay at their original positions.
