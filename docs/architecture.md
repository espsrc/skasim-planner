# skasim-planner architecture

## Purpose

skasim-planner supports two workflows. Astronomers can plan and optimise observations offline by comparing frequency setups, tracks and imaging passes against their sky models. They can also import, validate and export SKASim configuration JSON for a simulation run. Standalone planning works with a normal wheel install and needs no simulator runtime.

## Runtime and interfaces

| Layer | Responsibility |
| --- | --- |
| Python planning and estimate engine | NumPy handles geometry, weighting, PSFs, sensitivity and Fourier previews. Astropy handles FITS, WCS and coordinates. Pydantic defines the configuration, model and result contracts. |
| FastAPI and uvicorn | Resolve configs, validate models and run estimates. Return structured JSON for results and diagnostics, and binary float32 arrays with display metadata for preview images. |
| React, TypeScript and Vite | The single-page app handles forms and interactions. It draws charts and images with direct HTML5 Canvas 2D and applies display stretch and colour maps locally. All scientific calculations run in Python. Vite builds the static files before wheel packaging. |
| CLI | `skasim-planner serve` opens the local UI. `validate plan.json` reports configuration and model checks. `estimate plan.json [--json]` uses the same service functions as the API. |

The default server binds to loopback and opens the browser. The same application supports a configurable host and port for later espSRC deployment. The wheel targets Python `>=3.11,<3.13` and includes the pre-built UI, so Node is a build-time dependency.

## Requests and model storage

Compute endpoints are stateless. Each request supplies its configuration, options and any referenced model IDs. Uploads and their metadata live in an isolated temporary store per session. Enforce file and session size caps, expire uploads by TTL, and resolve opaque model IDs only within the owning session. The model store is the only session state the compute requests need. This keeps simultaneous users' models isolated for future hosted use.

An optional localhost-only attachment can reference a server-local FITS path for large cubes. Restrict it to loopback deployments and keep the attachment session-scoped. Hosted deployments use uploads. A model ID is local to the planning session, so exported SKASim JSON uses model paths for the intended simulation environment.

## SKASim integration

`skasim_adapter.py` is the thin compatibility boundary for SKASim config validation, run resolution and import/export. `registry.py` supplies telescope layouts, receiver bands and SEFD inputs to that boundary and the estimate engine. Both align with the audited `espsrc/skasim` `fix/open-issues` revision `fae01dc`. The planner centres tracks on culmination by default. For parity with that revision, use its culmination-start mode or supply an explicit UTC start time for both tools.

When Phase 1 lands, switch the adapter and registry to direct SKASim core imports for the schema, `resolve(config)` and telescope data. The simulator pipeline will call the same resolver. The planner owns the independent estimates. [Phase 1 RFC](skasim-phase1-rfc.md), [Algorithms spec](algorithms.md)

## Provenance contract

Every scientific value carries its unit where applicable, provenance and source, with an optional formula. The API serialises the following identifiers and the UI displays their labels alongside the values. A derived result that depends on a placeholder retains that qualification.

| API value | UI label | Meaning |
| --- | --- | --- |
| `skasim_rule` | SKASim rule | An audited configuration or runtime rule applied by SKASim. |
| `estimate` | Estimate | A planner calculation, such as a fitted PSF or weighted RMS. |
| `placeholder` | Placeholder | A provisional input or a result derived from one, such as Braun-shaped LOW sensitivity anchored to the SKASim table. |
| `full_sim_needed` | Full simulation needed | A result that requires a simulator run. |

## Roadmap

- Keep typed resolution and estimate functions callable without HTTP or browser state so they can become a public Python API for Jupyter and scripts.
- Extend the registry through multi-telescope plugins that supply site, stations, receiver and sensitivity data to the same engine.
- Phase 5 runs a nightly SKASim matrix on espSRC covering short MID tracks, a LOW case and a spectral cube. Compare image RMS, restoring-beam size and recovered flux. Start with a 10% tolerance for RMS and beam size and open an issue when a comparison fails.
- v1.1 adds station flagging, a Fourier visibility panel, side-by-side comparison and FITS export.

## Telescope discovery

`scripts/sync_skasim_telescopes.py` reads dish diameters from SKASim's `DIAMETERS`
and per-antenna sensitivities from its `data/sefd/*.json`. Karabo's filename and
version maps identify the OSKAR `.tm` layouts that supply site and station coordinates.
The packaged snapshot uses SKASim `fae01dc` and Karabo 0.34.0.

Set `SKASIM_KARABO_ROOT` to a Karabo checkout or its package directory to discover
additional versions. For local OSKAR layouts, set `SKASIM_TM_DIR` to a colon-separated
list of directories or pass `--tm-dir` to `serve`, `validate` or `estimate`. The first
matching directory takes precedence. Each layout needs `position.txt` and `layout.txt`.
Supply station rows in SKASim SEFD table order when using per-antenna noise.

SKASim includes e-MERLIN's diameter and `emerlin-sefd.json`. Karabo 0.34.0 lacks
`emerlin.tm` (see SKASim `7770612`), so the planner can export its SEFDs immediately
and can estimate observations once a layout is available. ASKAP, MKATPlus, NGVLA,
VLBA, WSRT, ACA and PDBI have Karabo layouts but lack diameters in SKASim.
