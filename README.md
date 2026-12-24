# skasim-planner

[![CI](https://github.com/espsrc/skasim-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/espsrc/skasim-planner/actions/workflows/ci.yml)
[![Docs](https://github.com/espsrc/skasim-planner/actions/workflows/docs.yml/badge.svg)](https://espsrc.github.io/skasim-planner/)

`skasim-planner` is a local web tool for planning radio-interferometer observations and preparing validated [SKASim](https://github.com/espsrc/skasim) configurations. Choose an array, band and track, load or generate a sky model, and see within seconds the expected noise, synthesised beam, primary beam, smearing and a Fourier-plane preview of the image. When the plan is ready, export a self-contained SKASim run bundle. It runs on a laptop or a shared server with NumPy, Astropy, Pydantic and FastAPI. OSKAR, Karabo, WSClean, CASA and SciPy are not required.

**Documentation:** <https://espsrc.github.io/skasim-planner/>

![skasim-planner: setup panel, sky preview of the demo field with SKA-MID AA* in Band 2, and the results column](docs/assets/screenshots/01-overview-light.webp)

## Key features

- **Sensitivity and weighting**: continuum and channel rms, brightness-temperature sensitivity, natural/uniform/Briggs weighting with uv tapers and cuts, and a solver for the time needed to reach a target rms.
- **Synthesised beam and uv coverage**: gridded PSF with a fitted ellipse, uv tracks, and station flagging directly on the array layout.
- **Primary beams**: physical per-station beams, including heterogeneous arrays, or the SKASim Gaussian beam for parity with SKASim.
- **Sky preview**: Restored, Dirty, Model × PB and Model views; a **PB-corrected** view with a selectable PB cutoff; **zoom out** to 1/16× to see sources beyond the imaged field, and in to 256×; 2-D and 3-D FITS export.
- **Smearing**: headline bandwidth and time-average smearing check, and 2-D anisotropic smearing in the preview (experimental).
- **Calibration errors and CLEAN residuals**: scalar antenna amplitude/phase errors with predicted and measured dynamic range, and residual sidelobes from sources inside and outside the field (experimental).
- **Sky models**: FITS and CASA images, spectral-index maps, cubes, and JSON/CSV component catalogues.
  - **Demo field**: an FR II radio galaxy, a 160-component field catalogue and an HI disc at z = 0.0195, placed at the current phase centre.
  - **Background sources**: galaxies drawn from the Matthews et al. (2021) 1.4 GHz counts by surface density (10–30,000 deg⁻², capped at 30,000 hosts) over a field in % of the primary beam (10–200%) or degrees, with optional **extended radio galaxies** (FR I, FR II, bent tails; on by default) that have flat cores and steep arms.
  - **Move model to phase centre**: re-centres any model by an exact spherical rotation (catalogues) or a WCS re-reference (images and cubes). Files on disk are not modified, and the move can be undone.
- **SKASim export**: import and edit SKASim JSON live, check it against SKASim's rules, and export a `.zip` run bundle, Markdown/JSON summaries or a planner session. `skasim-planner validate` and `estimate` do the same from the command line.
- **Provenance labels**: every value is labelled **SKASim rule**, **Estimate**, **Placeholder** or **Full simulation needed**, so you can see what comes from SKASim, from the planner's calculations, from provisional inputs, or needs a full simulation.

## Supported telescopes

59 array layouts from 10 observatories are bundled and work offline. SKA layouts are from `ska-ost-array-config` 2.3.1; the others are synced from SKASim and Karabo OSKAR `.tm` models. Add your own `.tm` directories with `--tm-dir` or `SKASIM_TM_DIR`.

| Observatory | Configurations (stations) | Receiver bands | Bundled SEFD |
| --- | --- | --- | --- |
| SKA-MID | AA0.5 (4), AA1 (8), AA2 (64), **AA\*** (144), AA4 (197), SKA1MID legacy (197) | Bands 1, 2, 3, 4, 5a, 5b (0.35–15.4 GHz) | Bands 1, 2, 5a, 5b from SKASim; Bands 3–4 placeholder |
| SKA-LOW | AA0.5 (4), AA1 (16), AA2 (64), **AA\*** (307), AA4 (512), SKA1LOW legacy (512) | 50–350 MHz | SKASim 200 MHz station SEFD; the default frequency scaling from Braun et al. (2019) is a placeholder |
| MeerKAT | MeerKAT (64) | UHF, L, S | L band (placeholder in other bands) |
| VLA | **A**, B, C, D, BnA, CnB, DnC (27) | 4, P, L, S, C, X, Ku, K, Ka, Q | L band (placeholder in other bands) |
| e-MERLIN | **with Lovell** (7), without Lovell (6) | L, C, K | L band (placeholder in other bands) |
| LOFAR | **Dutch** (62), ILT (76) | LBA, HBA low/mid/high | None: supply an SEFD file or a visibility rms |
| ALMA | **cycle11.1** – cycle11.10 (43) | Bands 1, 3–10 (35–950 GHz) | None |
| ATCA | **6a** and 15 others (6) | 16cm, 4cm, 15mm, 7mm, 3mm | None |
| CARMA | **A** – E (15) | 1cm, 3mm, 1mm | None |
| SMA | **compact** and 4 others (7) | 230 GHz, 345 GHz | None |

Bold entries are the default configurations (for multi-configuration observatories). Details of beams, diameters and known layout quirks are in the [Telescope & Array](https://espsrc.github.io/skasim-planner/user/telescope-array/) guide.

## Installation

Requires Python 3.11 or 3.12. The web interface is shipped pre-built inside the package, so Node.js is only needed to change the frontend.

**With pip, from GitHub** (the package is not on PyPI yet):

```bash
pip install "git+https://github.com/espsrc/skasim-planner.git"
```

**From source** (editable):

```bash
git clone https://github.com/espsrc/skasim-planner.git
cd skasim-planner
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"     # extras: dev (pytest, httpx, ruff), browser (playwright), bench (matplotlib), docs (mkdocs-material)
```

**Frontend development** (Node.js 22):

```bash
cd web
npm ci
npm run build    # type-checks, then writes the app to src/skasim_planner/static/
npm run dev      # live-reload UI on http://localhost:5173, proxying /api to 127.0.0.1:8000
```

For `npm run dev`, start the backend separately with `skasim-planner serve --port 8000 --no-browser`.

## Quick start

```bash
skasim-planner                                   # same as `skasim-planner serve`: free port, opens the browser
skasim-planner serve --port 8080 --no-browser    # fixed port
skasim-planner serve --threads 4                 # cap BLAS/FFT threads (default: min(8, CPU count))
```

The planner opens on a worked example: SKA-MID AA\* in Band 2 continuum (1355 MHz, 810 MHz bandwidth) with the demo field loaded. Change the telescope, band and duration on the left, inspect the **Sky**, **Array & PSF** and **Beam & track** tabs, check the diagnostics on the right, and use **Export → Run bundle (.zip)** to write a SKASim run directory.

To serve from a remote machine, bind to another interface (`--host 0.0.0.0`) and connect through an SSH tunnel or proxy. Loading models from the server's disk is only enabled on loopback hosts (disable it everywhere with `--disable-local-paths`).

The command line validates or estimates an existing SKASim configuration without the UI:

```bash
skasim-planner validate plan.json                 # exit code 1 if any check is an error
skasim-planner estimate plan.json --pass cont --markdown
skasim-planner estimate plan.json --beam-model skasim --json
```

See the [HTTP API & CLI reference](https://espsrc.github.io/skasim-planner/reference/api-cli/) for all options.

## Development

```bash
pytest -o addopts= -q -p no:warnings          # test suite
ruff check src tests scripts benchmarks && ruff format --check src tests
(cd web && npm test)                       # helper functions of the interface
cd web && npm ci && npm run build             # TypeScript check + production build
```

CI runs the same checks and fails if the committed `src/skasim_planner/static/` differs from a fresh frontend build, so commit the rebuilt assets with any change under `web/src/`. Build the documentation with `pip install -r docs/requirements.txt` and `mkdocs build --strict` (or `mkdocs serve`).

Developer references in this repository:

- [docs/algorithms.md](docs/algorithms.md): stage-by-stage physics, formulas, grids and code pointers
- [docs/assumptions.md](docs/assumptions.md): assumptions, measured error bounds and failure regimes
- [docs/architecture.md](docs/architecture.md): package layout, API/session boundaries and the provenance contract
- [docs/performance.md](docs/performance.md) and [benchmarks/README.md](benchmarks/README.md): threading, gridding/FFT optimisations, caches and benchmarks
- [docs/skasim-phase1-rfc.md](docs/skasim-phase1-rfc.md): proposed upstream changes to SKASim

## Project status

Version 0.1.0, under active development. The interface, HTTP API and session format may change between versions. Smearing, CLEAN residuals and calibration errors in the preview are experimental. The planner gives fast analytical and Fourier-plane estimates, not a visibility simulation. Values labelled **Placeholder** or **Full simulation needed** should be checked with SKASim before they are relied on. Please report problems at <https://github.com/espsrc/skasim-planner/issues>.

## Licence

MIT, the same licence as [SKASim](https://github.com/espsrc/skasim). See [LICENSE](LICENSE).

## Acknowledgements

`skasim-planner` is developed by the [espSRC](https://github.com/espsrc) team, the Spanish SKA Regional Centre prototype, as the planning front end to [SKASim](https://github.com/espsrc/skasim). Array layouts and station SEFD tables come from SKASim, Karabo and the SKAO `ska-ost-array-config` package. The synthetic background uses the 1.4 GHz source counts of Matthews et al. (2021, ApJ 909, 193).
