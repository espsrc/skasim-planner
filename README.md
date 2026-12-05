# skasim-planner

A local radio interferometry observation planner and Fourier-plane preview tool for standalone observation planning and preparing validated [SKASim](https://github.com/espsrc/skasim) configuration files.

It computes sensitivity, Briggs/tapered weighting, synthesised PSFs, physical and SKASim-parity primary beams, elevation tracks, smearing, interactive Fourier sky previews (including experimental CLEAN residuals, anisotropic smearing, calibration errors, and primary-beam correction), and 2-D/3-D FITS exports using NumPy, Astropy, and Pydantic with no simulator runtime required.

## Built-in sky models

In the **Target & sky models** panel you can upload FITS/CASA images, spectral cubes, and JSON/CSV catalogues, or add built-in models that preview and export to SKASim identically:

- **Demo field:** places the three demo models (FR II radio galaxy, field component catalogue, HI disc cube) at RA 150° and a chosen declination (`−80°` to `+80°` in `10°` steps, defaulting near zenith for the active telescope).
- **Background sources:** generates a deterministic synthetic extragalactic component catalogue around the current phase centre (10–100% of the primary-beam FWHM; 100, 300, or 1000 sources; seeds 1–5) from Matthews et al. (2021) 1.4 GHz source counts, `α ~ N(−0.7, 0.2)`, and Windhorst et al. (1990) angular sizes with a `1″` faint-end median floor (see [docs/assumptions.md](docs/assumptions.md) for limitations).

## Quick start (development)

```bash
# Install editable package into the uv environment
uv pip install --python .venv/bin/python -e . --no-deps

# Launch the local web interface (opens in your browser)
.venv/bin/skasim-planner serve

# Override the BLAS/FFT thread cap (default: min(8, CPU count) when unset)
.venv/bin/skasim-planner serve --threads 4

# Validate or estimate a SKASim configuration from the CLI
.venv/bin/skasim-planner validate plan.json
.venv/bin/skasim-planner estimate plan.json --json
```

## Threading

`skasim-planner serve` configures BLAS and FFT worker limits before NumPy is imported using one precedence order:

1. **Explicit `--threads N`**: sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `SKASIM_FFT_THREADS` to `N`.
2. **Existing environment variables**: preserved untouched (`fft_num_threads()` honours `SKASIM_FFT_THREADS` uncapped, then falls back to the BLAS variables capped at `8`).
3. **Default**: when none of the three BLAS variables (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`) is set, `serve` sets `OPENBLAS_NUM_THREADS = min(8, os.cpu_count())` (while preserving any pre-set `SKASIM_FFT_THREADS`); if `SKASIM_FFT_THREADS` is also unset, the FFT pool defaults to `min(8, os.cpu_count())`.

OpenBLAS and the threaded FFT pool (`estimate/fft.py`) are separate process-wide pools of up to `T` threads each, so concurrent FastAPI requests can reach up to `2 × T` active threads. Pass `--threads 4` (or lower) on `≤ 8`-core hosts under concurrent load.

## Development checks

```bash
.venv/bin/ruff check src tests benchmarks
.venv/bin/pytest
cd web && npx tsc --noEmit -p . && npm run build
```

## Documentation

Full user documentation (installation, use cases, UI guide, physics equations, and benchmarks) is published at **[https://espsrc.github.io/skasim-planner/](https://espsrc.github.io/skasim-planner/)** (built from `docs/` via `mkdocs build --strict`).

Developer reference documents in this repository:

- [docs/algorithms.md](docs/algorithms.md) — stage-by-stage physics, formulas, grids, provenance, and code pointers
- [docs/assumptions.md](docs/assumptions.md) — assumptions, measured error bounds, and failure regimes
- [docs/performance.md](docs/performance.md) — threading, gridding/FFT optimisations, and cache architecture
- [docs/architecture.md](docs/architecture.md) — package layout, API/session boundaries, telescope discovery, and provenance contract
- [docs/skasim-phase1-rfc.md](docs/skasim-phase1-rfc.md) — upstream RFC for `espsrc/skasim` (Phase 1 core split, `resolve()`, `.tm` registry, and bug fixes)
- [benchmarks/README.md](benchmarks/README.md) — standard benchmark workloads, cache protocol, and commit comparisons
