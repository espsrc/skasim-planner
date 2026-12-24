# Installation & Quick Start

`skasim-planner` requires **Python 3.11 or 3.12** (`>=3.11,<3.13`). All scientific calculations run in NumPy, Astropy, and Pydantic; the web interface is bundled as pre-built static assets inside the Python package.

---

## Installation

=== "From GitHub (pip)"

    `skasim-planner` is not published on PyPI yet. Install directly from GitHub with `pip`:

    ```bash
    pip install "git+https://github.com/espsrc/skasim-planner.git"
    ```

    Or with [`uv`](https://docs.astral.sh/uv/):

    ```bash
    uv pip install "git+https://github.com/espsrc/skasim-planner.git"
    ```

=== "From source (editable)"

    Clone the repository and install in editable mode (pre-built frontend assets are tracked in `src/skasim_planner/static/`, so Node.js is **not** required unless you edit the web UI):

    ```bash
    git clone https://github.com/espsrc/skasim-planner.git
    cd skasim-planner
    python -m venv .venv
    source .venv/bin/activate
    pip install -e .
    ```

    Optional extras:

    - `pip install -e ".[dev]"` — adds `pytest`, `httpx`, and `ruff`.
    - `pip install -e ".[bench]"` — adds `matplotlib` for generating benchmark plots.
    - `pip install -e ".[docs]"` — adds `mkdocs-material` for building this documentation site locally.

=== "Frontend development (Node.js)"

    Only needed if you modify files under `web/src/` (requires **Node.js 22+**):

    ```bash
    cd web
    npm ci
    npx tsc --noEmit
    npm run build
    ```

    `npm run build` outputs the compiled single-page app directly into `src/skasim_planner/static/`, which FastAPI serves automatically. For live-reloading UI development against a running backend, run `npm run dev` inside `web/`.

---

## Starting the planner

### Launching the web interface

Running `skasim-planner` with no subcommand defaults to `skasim-planner serve`:

```bash
# Start on localhost with a free port and open your browser
skasim-planner

# Bind to a fixed port without opening a browser window
skasim-planner serve --port 8080 --no-browser

# Serve on a remote / regional-centre host (e.g. behind an SSH tunnel or proxy)
skasim-planner serve --host 0.0.0.0 --port 8080 --no-browser
```

#### All `serve` options

| Flag | Default | Description |
| --- | --- | --- |
| `--host HOST` | `127.0.0.1` | Bind address. Loopback addresses (`127.0.0.1`, `localhost`, `::1`) auto-open the browser (unless `--no-browser`) and allow server-local file paths. |
| `--port PORT` | `0` | TCP port (`0` automatically chooses an available port). |
| `--no-browser` | off | Do not launch a browser tab automatically on startup. |
| `--disable-local-paths` | off | Disable reading FITS/CASA sky models or configs directly from local server disk even on localhost. |
| `--max-upload-mb MB` | `256.0` | Maximum uploaded file size in MiB. |
| `--session-ttl SECONDS` | `0` on localhost, `3600` on other hosts | Idle time after which the server forgets a page's sky models; `0` keeps them as long as it runs. |
| `--max-sessions N` | `64` | Sessions kept at once. When the limit is reached, a new page replaces the least recently used session. |
| `--threads N` | `min(8, CPU count)` | BLAS and FFT worker thread limit. Passing an explicit `--threads N` sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `SKASIM_FFT_THREADS` to `N` before NumPy imports; when omitted and no BLAS thread variable is set, `serve` caps `OPENBLAS_NUM_THREADS` at `min(8, CPU count)` while `fft_num_threads()` independently defaults to `min(8, CPU count)`. See [Thread settings](../performance/optimisation.md#3-thread-settings). |
| `--tm-dir PATHS` | *(none)* | Colon-separated search path for additional OSKAR `.tm` station layout directories (also configurable via `SKASIM_TM_DIR`). |
| `--log-level LEVEL` | `warning` | Uvicorn log verbosity (`critical`, `error`, `warning`, `info`, `debug`). |

### Command-line validation and estimation

You can also validate or estimate any SKASim JSON configuration file without starting the web server:

```bash
# Validate a SKASim configuration and print diagnostic checks
skasim-planner validate plan.json
skasim-planner validate plan.json --json

# Compute sensitivity, PSF, PB FWHM, LAS, and MS size
skasim-planner estimate plan.json
skasim-planner estimate plan.json --pass cont --exact --markdown
skasim-planner estimate plan.json --beam-model skasim --json
```

See [HTTP API & CLI Reference](../reference/api-cli.md) for the complete list of flags for `validate` and `estimate`.

### Top header bar

<figure markdown="span">
  ![Annotated header bar of skasim-planner](../assets/screenshots/annotated/header.webp){ .screenshot }
  <figcaption><strong>Header bar</strong> — navigation tabs, sync status, diagnostic checks, export, provenance legend, theme, and Results-column toggle.</figcaption>
</figure>

1. **Plan title** — click to edit the name written into summaries and saved sessions.
2. **Workspace tabs** — switch between **Sky**, **Spectrum**, **Array & PSF**, **Beam & track**, and **Config** (keys `1`–`5`).
3. **Sync status** — green dot when estimates and sky preview are up to date; animated while computing; red **Not updated** when the current plan has no results.
4. **Checks chip** — live count of warnings and errors; click to inspect diagnostics.
5. **Reset plan** — restores the default worked example.
6. **Export menu** — download a SKASim run bundle, config JSON, summary report, or save/open a session.
7. **Help** — opens the provenance legend and keyboard shortcuts.
8. **Light / dark theme** — switches between light and dark colour schemes.
9. **Results column toggle** — shows or hides the right-hand Results column (key `r`).

---

## Offline use

`skasim-planner` is designed to work **completely offline**:

- All 59 telescope layouts, receiver bands, bundled SEFD tables, primary-beam tables, and the three demo sky models are packaged inside the wheel (`src/skasim_planner/data/`).
- The **Phase centre** input includes an offline dictionary of 39 common radio targets and deep fields (e.g. `COSMOS`, `ECDFS`, `Lockman Hole`, `M87`, `Centaurus A`, `3C 286`, `PKS 1934-638`, `Sgr A*`).
- Astropy's packaged IERS table is used for explicit UTC start times, whatever its age, so no network access is attempted.
- Online name resolution via CDS Sesame (`SkyCoord.from_name`) is attempted **only** when you type an unrecognised target name in the **Phase centre** field and press `Enter`. Offline, the planner says that the name was not found and keeps the current target.

---

## Your first plan in 5 minutes

The default plan uses **SKA-MID AA\*** Band 2 continuum at `1355 MHz`, with `810 MHz` of bandwidth, 64 channels, and one imaging pass (`cont`). It loads a 160-component field catalogue, an FR II radio galaxy with a spectral-index map, and an HI disc galaxy at $z = 0.0195$.

Use **Quick setup…** at the top of the left setup panel to load one of five ready-made starter plans:

<figure markdown="span">
  ![Annotated Quick setup menu showing five starter plans and Expand all button](../assets/screenshots/annotated/menu-quick-setup.webp){ .screenshot }
  <figcaption><strong>Quick setup menu</strong> — starter configurations at the top of the left setup panel.</figcaption>
</figure>

1. **Quick setup menu** — replaces the current plan with a starter setup.
2. **Expand / collapse all** — opens or folds every setup section at once.
3. **MID AA\* HI** — SKA-MID AA\* HI spectral-line setup.
4. **MID AA2 continuum** — SKA-MID AA2 continuum setup.
5. **LOW AA\* full band** — SKA-LOW AA\* full-band continuum setup.
6. **MeerKAT L-band continuum** — MeerKAT L-band continuum setup.
7. **VLA-A L-band continuum** — VLA A-configuration L-band continuum setup.

<!-- -->

1. **Choose a telescope and band.**
   In the left **Setup** panel, click an observatory pill (**SKA-MID**, **SKA-LOW**, **MeerKAT**, **VLA**, **e-MERLIN**, **LOFAR**, or pick another from **Other…**), then choose an assembly or configuration. Under **Spectral setup**, click a receiver band button (e.g. Band **2** on SKA-MID) or switch to **Zoom** / **Line** for spectral-line setups.

2. **Set integration time — or solve for a target RMS.**
   Under **Observation time**, drag the **Duration** slider (e.g. to `4 h`) or type a target sensitivity in **Time for rms** (e.g. `5 µJy` in **Continuum** mode) and click **Solve**. The right-hand **Results** column updates immediately with **Continuum rms**, **Channel rms**, **$\Delta T_b$**, **PSF**, **PB FWHM**, **Largest scale**, **Transit el.**, and **MS size**.

3. **Inspect the Sky preview.**
   In the **Sky** tab, use the mouse wheel to zoom in on a source (or choose **Go to model… → FR II radio galaxy**), drag to pan, and switch between **Restored**, **Dirty**, **Model × PB**, and **Model**. Toggle **PB corrected** to see how noise amplifies toward the edge of the primary beam.

4. **Check uv coverage, PSF, and elevation.**
   Press `3` (or click **Array & PSF**) to inspect the station layout, uv tracks, synthesised PSF, and radial uv weight histogram. Click any station dot to flag/unflag it and watch the PSF and RMS respond. Press `4` (**Beam & track**) to verify transit elevation, primary-beam comparison, and bandwidth/time smearing retention.

5. **Review diagnostics and export.**
   Check the **Checks** list in the right column (or the header checks chip) for any warnings (such as under-sampled PSF pixels, low elevation, or smearing `< 95%`). Clicking any diagnostic row jumps straight to the relevant control. When satisfied, click **Export → Run bundle (.zip)** (or open tab `5` **Config**) to download a self-contained SKASim directory, or **Save session (.json)** to resume later.

!!! tip "Keyboard shortcuts"
    - `1`–`5`: switch between **Sky**, **Spectrum**, **Array & PSF**, **Beam & track**, and **Config**
    - `+` / `−` / `0`: zoom Sky preview in, out, or reset to `1×`
    - `d`: toggle between **Dirty** and **Restored** views
    - `r`: show or hide the right-hand **Results** column
