# skasim-planner architecture

## Purpose

`skasim-planner` supports two workflows. Astronomers can plan and compare radio interferometry observations offline against their own sky models, and they can import, validate, and export [SKASim](https://github.com/espsrc/skasim) JSON configurations. Standalone planning installs as a pure-Python wheel (`numpy`, `astropy`, `pydantic`, `fastapi`, `uvicorn`) and needs no simulator runtime (`OSKAR`, `WSClean`, `CASA`, `Karabo`, or `scipy`).

## Runtime layers

| Layer | Responsibility |
| --- | --- |
| Core & SKASim compatibility (`src/skasim_planner/`) | `skasim_adapter.py` validates configs, resolves runs, and handles import/export. `registry.py` and `oskar_layout.py` load packaged and user `.tm` layouts, receiver bands, and SEFDs. `flags.py`, `presets.py`, `export.py`, and `provenance.py` handle WSClean flags, target/band presets, reports/sessions, and provenance contracts. |
| Sky models (`models/`) | `loaders.py`, `casa_image.py`, `schemas.py`, `demos.py`, `background.py`, and `writers.py` load and validate component catalogues (JSON/CSV), FITS/CASA continuum+alpha and Taylor-term images, static Stokes maps, spectral cubes, the three-model demo field (placed at the phase centre), and one-click synthetic extragalactic background catalogues. |
| Estimate engine (`estimate/`) | NumPy-only physics pipeline: `track.py` (elevation), `uv.py` (Morton-ordered baseline vectors and Earth rotation), `sensitivity.py` (radiometer noise), `weighting.py` (Briggs/taper density), `psf.py` (Kaiser–Bessel gridding and 12-PA beam fit), `primary_beam.py` (cited physical station beams, heterogeneous `P_eff`, planar projection, parity mode, PB correction), `smearing.py` (headline checks, detectability, anisotropic 2-D smearing), `preview.py` (Fourier sky preview, quadtree noise, 2-D/3-D FITS export), `residuals.py` (CLEAN split and multi-level sidelobe ladder), `calerrors.py` (scalar antenna gain errors, step-2 ladder, `K_orth` RMS and DR), and `fft.py` (shared threaded 2-D real FFTs). |
| API & session store (`api/`) | `app.py`, `routes.py`, `schemas.py`, and `session.py` expose stateless FastAPI compute endpoints returning structured JSON and binary `float32` preview planes, plus session-scoped model upload/local-path storage with size caps and TTL expiry. |
| Web UI (`web/`) | React, TypeScript, and Vite single-page app built into `src/skasim_planner/static/`. Draws sky rasters with WebGL2 (`webglRaster.ts`) with Canvas 2D fallback/overlays (`colormaps.ts`, `contours.ts`, `plot.ts`) and applies stretches and colour maps locally. All scientific calculations run in Python. |
| CLI & benchmarks | `cli.py` provides `serve` (loopback default, `--threads`, configurable host/port), `validate`, `estimate` and `wsclean-commands`, deferring NumPy imports until after thread configuration. `benchmarks/` (`run.py`, `plot.py`) provides repeatable CPU, thread-scaling, concurrency, and memory benchmarks. |

The wheel targets Python `>=3.11,<3.13` and bundles the pre-built UI and `data/*.json` (`arrays.json`, `skasim_sefd.json`, `braun2019_low_sefd.json`, `primary_beams.json`). Node is a build-time dependency only.

## Requests and model storage

Compute endpoints are stateless: each request supplies its configuration, planner options (`beam_model`, `track_mode`, `low_model`, `gridding`, `exact`, `flagged_stations`, `dump_time_s`), and referenced model IDs. Uploaded models live in a temporary session store with file/session size caps and TTL expiry, isolated per session. In addition to user uploads, the **Target & sky models** panel offers two built-in generators stored as in-memory session models and exported identically to user models: **Demo field** (`POST /api/models/demos`, placing the FR II galaxy, component catalogue, and HI disc cube at the current phase centre, or the centre of the non-demo models, falling back to RA 150°, Dec −30°) and **Background sources** (`POST /api/models/background`, generating a deterministic synthetic extragalactic component catalogue around the active phase centre from Matthews et al. 2021 counts and literature-based SFG and compact/extended AGN sizes validated against e-MERGE). Optional server-local FITS/CASA path attachments are restricted to verified direct loopback requests (`--disable-local-paths` disables them). Exported SKASim JSON uses portable file paths rather than session model IDs, and excludes planner-only settings such as `beam_model` or calibration errors.

## SKASim integration and telescope discovery

`skasim_adapter.py` and `registry.py` follow SKASim 0.5.0 (`espsrc/skasim`, revision `3c829e9`). The rules copied from it are temporary, and `tests/test_skasim_parity.py` compares them with SKASim's own code: image geometry, simulated field and beam, WSClean command, SEFD tables, dish diameters, time steps and model files. When the upstream Phase 1 core split lands ([Phase 1 RFC](skasim-phase1-rfc.md)), the adapter and registry will import the schema, `resolve(config)`, and telescope data directly from SKASim while the planner retains the independent estimate engine.

`scripts/sync_skasim_telescopes.py` syncs dish diameters and `data/sefd/*.json` from SKASim with Karabo 0.34.0 OSKAR `.tm` layouts. The packaged snapshot contains 59 layouts across 10 observatories (SKA-MID, SKA-LOW, MeerKAT, VLA, LOFAR Dutch/ILT, e-MERLIN, ALMA, ATCA, CARMA, SMA), all with coordinates (`has_layout = True`). Additional `.tm` directories can be discovered at runtime via `SKASIM_KARABO_ROOT`, `SKASIM_TM_DIR`, or `--tm-dir` (each directory requires `position.txt` and `layout.txt`).

Arrays that have a single SKASim `.tm` telescope can still expose named planner station subsets via `registry.py::STATION_SUBSETS` (resolved to 0-based station indices by antenna name from the bundled SEFD table and served under `configurations` in `GET /api/telescopes`). For **e-MERLIN**, the planner offers two configurations: **with Lovell** (all 7 antennas) and **without Lovell** (6 antennas, excluding the 76.2 m Lovell Telescope). Because SKASim has no station-subset mechanism, exported SKASim JSON always writes the full `e-MERLIN` telescope while the planner passes `flagged_stations` to its own estimate/preview endpoints and warns in diagnostics that SKASim simulates the full array unless its `.tm` layout is modified.

## Provenance contract

Every scientific value carries a provenance identifier (`provenance.py::Provenance`), displayed alongside values in the UI, API, and exports. Derived results that depend on a placeholder retain `placeholder`.

| API value | UI label | Meaning |
| --- | --- | --- |
| `skasim_rule` | SKASim rule | Audited configuration or runtime rule applied by SKASim. |
| `estimate` | Estimate | Planner calculation (PSF, weighted RMS, physical PB, preview, residuals, calibration). |
| `placeholder` | Placeholder | Provisional input or result derived from one (e.g., Braun-anchored LOW SEFD, MID Bands 3–4, generic `.tm` beam fallback). |
| `full_sim_needed` | Full simulation needed | Result requiring a full simulator run (e.g., OSKAR telescope-model noise `rms=true`, ionospheric phase errors). |

## Related documentation

- [Algorithms and conventions](algorithms.md) — stage-by-stage formulas, grids, and code pointers
- [Assumptions and trade-offs](assumptions.md) — approximations, measured errors, and validity limits
- [Performance and caching](performance.md) — threading, gridding optimisations, and cache keys
- [Phase 1 RFC](skasim-phase1-rfc.md) — upstream `espsrc/skasim` core split and fixes
- [Benchmark suite](https://github.com/espsrc/skasim-planner/blob/main/benchmarks/README.md) — reproducible timing, scaling, and memory measurements
