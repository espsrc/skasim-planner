# skasim-planner

A fast, dependency-light radio interferometry observation planner and Fourier-plane preview tool — useful both for standalone observation exploration/optimisation and for preparing validated [SKASim](https://github.com/espsrc/skasim) configuration files.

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

When launched with `skasim-planner serve`, if none of `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, or `MKL_NUM_THREADS` is set in the environment, `OPENBLAS_NUM_THREADS` is capped at `min(8, os.cpu_count())` before NumPy is imported (on many-core hosts, uncapped OpenBLAS contention slows small `512²` PSF transforms while larger `cgemm` operations plateau around 8 threads). Pass `--threads N` to `serve` to override the cap explicitly, or set any of the standard BLAS environment variables.

## Development checks

```bash
.venv/bin/ruff check src tests
.venv/bin/pytest
cd web && npm run build
```

## Documentation

- [docs/skasim-phase1-rfc.md](docs/skasim-phase1-rfc.md) — upstream RFC for `espsrc/skasim` (Phase 1 core split, `resolve()`, `.tm` registry, and bug fixes)
- [docs/architecture.md](docs/architecture.md) — system architecture and settled design decisions
- [docs/algorithms.md](docs/algorithms.md) — estimation algorithms, conventions, and provenance rules
