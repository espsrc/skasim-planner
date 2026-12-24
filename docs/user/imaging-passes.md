# Imaging Passes & WSClean

A single SKASim observation can run one or more **imaging passes** (for example, a wide-field continuum pass `cont` alongside a zoomed spectral-line cube pass `hi`) on the same simulated Measurement Set. The **Imaging passes** section configures every pass and its WSClean options.

<figure markdown="span">
  ![Annotated Imaging passes section showing pass selector, imager, geometry, weighting, uv range, and WSClean flags](../assets/screenshots/annotated/setup-imaging.webp){ .screenshot }
  <figcaption><strong>Imaging passes</strong> for the MID AA* HI quick setup, with the <code>cont</code> and <code>hi</code> passes.</figcaption>
</figure>

1. **Imaging passes** — click a pass chip to make it active.
2. **Add / remove pass** — append (`+`) a new pass or remove (`−`) the active pass.
3. **Imager** — switch between **WSClean** and **OSKAR dirty**.
4. **Mode** — **Auto**, **Continuum (MFS)**, or **Cube**.
5. **Geometry inputs** — choose which two of `(FoV, pixels, cell)` you type in.
6. **Field of view and image size** — active geometry parameters.
7. **Suggest buttons** — fill in the FoV (primary beam), the cell (`PSF / 5`), or both.
8. **Briggs robust weighting** — slider from `−2.0` (uniform-like) to `+2.0` (natural-like), with ticks every `0.5`.
9. **uv range** — dual-handle slider synced with `-minuv-l` and `-maxuv-l`.
10. **Additional WSClean parameters** — expandable drawer for CLEAN iterations, `mgain`, masks, `channels_out`, and toggles.
11. **Extra WSClean flags** — free-form flags box kept in two-way sync with the structured controls.

---

## Managing multiple passes

- Click a pass chip (e.g. `cont`, `hi`) to make it the **active pass**. The Results column, Sky preview, and Array & PSF tab all display the active pass.
- Click **+ Add** to append a new pass (defaulting to a primary-beam-sized continuum WSClean pass) or **− Remove** to delete the active pass (at least one pass must remain).
- Click **Duplicate** to add a copy of the active pass with all its settings and WSClean flags, for example to compare two robust values.
- Type in **Name** to rename the active pass (Enter applies it). SKASim uses the name in its output files, so it has to be unique and cannot contain spaces or any of `/ \ : * ? " < > |`.
- You can also switch passes directly from the **Results** column header or the **Sky** tab toolbar.

---

## Imager and spectral mode

| Control | Options | Behaviour |
| --- | --- | --- |
| **Imager** | **WSClean** / **OSKAR dirty** | **WSClean** supports continuum MFS, spectral cubes, Briggs/uniform/natural weighting, CLEAN, uv cuts, and tapers. **OSKAR dirty** (`oskar-dirty`) produces unweighted natural continuum dirty images only and ignores WSClean flags. |
| **Mode** | **Auto** / **Continuum** / **Cube** | **Auto** (<span class="prov-badge prov-skasim">SKASim rule</span>) selects `cube` when an enabled spectral-cube sky model is present and the imager is WSClean, and `continuum` otherwise. **Continuum** forces MFS imaging; **Cube** forces per-channel imaging (disabled for `oskar-dirty`). |

---

## Image geometry (FoV, pixels, cell)

Like the spectral grid, image geometry follows SKASim's two-of-three rule (<span class="prov-badge prov-skasim">SKASim rule</span>):

- **FoV + pixels:** derives $\mathrm{cell} = 3600 \cdot \mathrm{FoV} / N_{\mathrm{px}}$.
- **FoV + cell:** rounds $N_{\mathrm{px}}$ up to the next power of two in `[64, 16384]` and adjusts effective FoV to $N_{\mathrm{px}} \cdot \mathrm{cell} / 3600$.
- **Pixels + cell:** derives $\mathrm{FoV} = N_{\mathrm{px}} \cdot \mathrm{cell} / 3600$.

### One-click Suggest buttons & under-sampling fixes

- **FoV (`…`)**: sets FoV to the active primary-beam FWHM.
- **Cell (`…`)**: switches to **FoV + cell** with $\mathrm{cell} = \theta_{\min} / 5$ (trimming FoV automatically if needed to stay within SKASim's `16,384 px` maximum).
- **FoV + Cell**: chooses a sensible FoV (primary beam for continuum; cube footprint or `PB / 4` for cubes) and cell size ($\theta_{\min} / 4$ continuum, $\theta_{\min} / 3$ cube) with a power-of-two pixel count.
- **PSF under-sampled warning:** whenever $\theta_{\mathrm{ref}} / \mathrm{cell} < 3$ pixels per beam, an inline amber callout offers **Fix (Cell = PSF/5)** and (when it fits inside `16,384 px`) **Pixels → N** to keep your current FoV.

---

## Weighting and uv range

- **Briggs robust** slider (`−2.0` to `+2.0`, step `0.1`; disabled for `oskar-dirty`): `−2` approaches uniform weighting (sharper PSF, higher noise), `0` balances resolution and sensitivity, and `+2` approaches natural weighting (lowest noise, broader PSF). Typing `-weight briggs <R>` in the extra flags moves this slider.
- **uv range** dual-handle logarithmic slider (synchronised with the **Array & PSF** toolbar and `-minuv-l` / `-maxuv-l` flags): trims short baselines (`-minuv-l`, suppressing diffuse emission and shrinking LAS) and/or long baselines (`-maxuv-l`, lowering resolution). Baseline lengths are shown in both wavelengths ($\lambda$) and physical metres/kilometres at band centre.

<figure markdown="span">
  ![Comparison of Natural, Briggs 0, and Briggs 0 plus 4 arcsec Gaussian taper PSFs on SKA-MID AA*](../assets/screenshots/annotated/compare-psf-weighting.webp){ .screenshot }
  <figcaption>Synthesised PSF and weighting noise penalty on SKA-MID AA* (Band 2) under three weighting choices.</figcaption>
</figure>

1. **Natural (robust +2)** — lowest noise penalty (`×1.00`) with a broader PSF (`7.45″ × 6.79″`).
2. **Briggs robust 0** — sharper PSF (`2.25″ × 2.01″`) at a moderate sensitivity cost (`×1.40`).
3. **Briggs 0 + 4″ Gaussian taper** (`-taper-gaussian 4asec`) — downweights long baselines for a rounder beam (`5.62″ × 5.50″`, penalty `×1.40`) for extended emission.

---

## Additional WSClean parameters & extra flags

Expand **Additional WSClean parameters** to edit common WSClean fields directly:

- **CLEAN iterations** (`clean_iterations`, default `5000`; `0` disables deconvolution)
- **mgain** (`mgain`, SKASim default `0.8`)
- **Auto-mask ($\sigma$)** (`auto_mask`, SKASim default `3.0`)
- **Auto-threshold ($\sigma$)** (`auto_threshold`, SKASim default `0.3`)
- **Channels out** (`channels_out`, default auto): in `cube` mode, setting `channels_out < n_channels` bins fine MS channels into $n_{\mathrm{out}}$ wider output slabs of width $\Delta\nu_{\mathrm{out}} = B / n_{\mathrm{out}}$. Channel RMS, $\Delta T_b$, time solver, detectability, 2-D channel previews, and 3-D FITS cubes all honour $n_{\mathrm{out}}$, while bandwidth smearing retains the native MS channel width $\Delta\nu$.
- **Multiscale**, **Join channels**, and **Local RMS** checkboxes.

Below the drawer, **Extra WSClean flags (non-default, one per line)** stays in **two-way sync** with the fields above (commit on blur or `Ctrl/Cmd + Enter`; press `Esc` to revert).

### Supported WSClean flags

When the same flag appears more than once, **the last occurrence wins**.

| Flag | Example | Effect in `skasim-planner` |
| --- | --- | --- |
| `-weight` | `-weight briggs -0.5` | Sets the pass `robust` (any finite value, also beyond ±2). SKASim always runs `-weight briggs`, so `-weight natural` and `-weight uniform` are not used: the estimates keep the pass `robust`, and Checks says so. Use `-weight briggs 5` for natural and `-weight briggs -5` for uniform weighting. |
| `-taper-gaussian` | `-taper-gaussian 6asec` (accepts `mas`, `asec`, `arcsec`, `amin`, `arcmin`, `deg`, `"`, `'`) | Applies a Gaussian uv taper in true channel wavelengths; refits per-channel PSF and FITS `BEAMS` across band anchors; updates noise penalty $F_{\mathrm{wt}}$. |
| `-minuv-l`, `-maxuv-l` | `-minuv-l 100 -maxuv-l 50000` | Applies radial uv cuts (in wavelengths) after Briggs `FinishGridding()`, updating PSF, LAS, sensitivity, uv plots, and previews. |
| `-channels-out` | `-channels-out 32` | Maps to `channels_out` (bins cube channels when `< n_channels`). |
| `-primary-beam-limit` | `-primary-beam-limit 0.05` | Sets and locks the **PB cutoff** in the Sky preview **PB corrected** view (strictly in `(0, 1)`; WSClean's own default is `0.005`). |
| `-beam-size` | `-beam-size 5asec` | Replaces the restoring beam with a circular Gaussian of the given FWHM in restored previews, detectability, and FITS exports. |
| `-pol` | `-pol I`, `-pol Q`, `-pol U`, `-pol V` | Selects the Stokes parameter evaluated for catalogue models, apparent spectra, detectability, and sky previews (image/cube models are Stokes I only). |
| `-gain` | `-gain 0.1` | Minor-cycle CLEAN loop gain used in the CLEAN stopping-depth model (`[1e-3, 1.0]`, default `0.1`). |
| `-threshold` | `-threshold 50uJy` (supports `Jy`, `mJy`, `uJy`/`µJy`) | Explicit CLEAN stopping threshold used alongside `-auto-threshold` and `niter` in **CLEAN residuals**. |
| `-mgain`, `-auto-threshold`, `-auto-mask`, `-padding`, `-j`, `-multiscale`, `-multiscale-scales` | `-multiscale-scales 0,5,15` | Mapped cleanly to SKASim's structured imaging config fields on export; `-auto-threshold` and `-multiscale` also inform **CLEAN residuals**. |

Flags that only affect speed, memory, logging, output files, or the gridder (such as `-abs-mem`, `-parallel-gridding`, `-save-source-list`) are passed on without a message. Any other flag (such as `-super-weight`, `-maxuvw-m`, `-taper-tukey`, or a misspelt one) is passed on too, but the estimates do not include it: a `wsclean_flags_not_in_estimates` warning lists them. `--flag` means the same as `-flag`, as in WSClean.

### SKASim-managed flags & implicit defaults

- **Managed flags (`-weight`, `-size`, `-scale`, `-niter`, `-name`, `-channels-out`, `-mgain`, `-auto-threshold`, `-auto-mask`):** SKASim adds these itself after `wsclean_command`, and WSClean uses the last value. In the extra flags, `-weight briggs`, `-niter`, `-channels-out`, `-mgain`, `-auto-threshold`, and `-auto-mask` set the matching imaging field; `-size`, `-scale`, and `-name` are not used. Inside the `wsclean_command` of an imported config they have no effect in SKASim, so the planner leaves them out too. A `managed_wsclean_flag` warning names every flag that is not used.
- **Implicit SKASim defaults:** Unless explicitly disabled or overridden, SKASim adds `-local-rms`, `-auto-threshold 0.3`, `-auto-mask 3.0`, `-multiscale` (continuum mode), and `-join-channels` (continuum/multi-channel). The planner reports active implicit defaults as an informational `wsclean_defaults` check (<span class="prov-badge prov-skasim">SKASim rule</span>).

---

## Exporting the WSClean commands

The **WSClean commands** card at the bottom of the **Config** tab (`5`) shows the exact WSClean command SKASim runs for each imaging pass (<span class="prov-badge prov-skasim">SKASim rule</span>). The planner builds it with the same rules as SKASim's `build_wsclean_argv`, after merging the extra WSClean flags into the exported config, so it matches the command SKASim writes to its log. A test checks the result against SKASim's own code.

<figure markdown="span">
  ![Annotated WSClean commands card showing the cont and hi passes, copy buttons, and the script download](../assets/screenshots/annotated/config-wsclean.webp){ .screenshot }
  <figcaption><strong>WSClean commands</strong> for the MID AA* HI quick setup: one command per pass, ready to copy or save as a script.</figcaption>
</figure>

1. **Provenance** — the commands follow SKASim's rule (`skasim/imaging.py`, `build_wsclean_argv`).
2. **Pass** — tag, imager, spectral mode, image size, and cell.
3. **Copy** — copies this pass's command.
4. **Command** — the full WSClean command, one flag per line.
5. **Copy all** — copies every command, each under a comment naming its pass.
6. **`wsclean_commands.sh`** — downloads a shell script that runs every pass's command.
7. **Run the script** — the command to run it on a finished SKASim run.

The **Export** menu has the same script as **WSClean commands (`.sh`)**.

### What the commands contain

In SKASim's order: the `wsclean_command` text with the extra flags (for example `-taper-gaussian 6asec`), then `-weight briggs <robust>`, `-size`, `-scale` (FoV / pixels, in arcsec to six decimals), `-niter`, `-mgain`, `-auto-threshold`, `-auto-mask`, `-channels-out`, `-name <tag>_wsclean`, then `-multiscale` (and `-multiscale-scales`), `-local-rms`, and `-join-channels` unless they are off, `-padding`, `-j`, and the Measurement Set last.

- **Cube** passes have no `-multiscale` and no `-join-channels`, and `-channels-out` is `channels_out` or the number of MS channels.
- **Continuum** passes write one image (`-channels-out 1`, no `-join-channels`) unless `channels_out` is set. **Auto** passes that resolve to continuum keep the defaults: `-channels-out` is the number of MS channels, with `-join-channels`.
- **OSKAR dirty** passes run no WSClean command; the card and the script list them with a note.
- SKASim always runs `-weight briggs` with the pass robust. The card shows a note when the extra flags ask for another weighting.

### The `<output_dir>` placeholder

SKASim chooses the run directory when it runs: the config's `output_dir` made absolute, or `<YYYYmmdd_HHMMSS>_<telescope>` in the directory where SKASim is launched when `output_dir` is unset. The commands therefore read the Measurement Set from `<output_dir>/visibilities.MS`, and each runs inside `<output_dir>/<tag>/`, as SKASim does.

The script replaces `<output_dir>` with the `OUTPUT_DIR` variable. It defaults to the config's `output_dir`, if set; otherwise the script stops until you set it:

```bash
OUTPUT_DIR=/path/to/run sh wsclean_commands.sh
```

The script creates and enters `<output_dir>/<tag>/` for each pass and sets `OPENBLAS_NUM_THREADS=1`, as SKASim does. The same output is available from `POST /api/wsclean-commands` and `skasim-planner wsclean-commands config.json` (see [HTTP API, CLI & Schema Reference](../reference/api-cli.md)).
