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

`skasim-planner serve` applies BLAS and FFT worker thread limits before NumPy is imported using one consistent precedence:

1. **Explicit flag (`--threads N`)**: sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `SKASIM_FFT_THREADS` to `N`.
2. **User environment variables**: if `--threads` is omitted, any existing `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, or `SKASIM_FFT_THREADS` setting is preserved (`fft_num_threads()` follows `SKASIM_FFT_THREADS`, else the BLAS variables capped at 8).
3. **Default**: when neither `--threads` nor any of `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` is set, `OPENBLAS_NUM_THREADS` (and the FFT pool) defaults to `min(8, os.cpu_count())` — on many-core hosts, uncapped OpenBLAS contention slows small `512²` PSF transforms while larger `cgemm` operations plateau around 8 threads.

OpenBLAS and the threaded FFT helper use separate process-wide pools of up to `T` threads each, so under concurrent FastAPI requests (multi-user or channel prefetch) overlapping BLAS and FFT work can reach up to `2 × T` active threads. On machines with 8 or fewer cores under concurrent load, pass `--threads 4` (or lower) to avoid oversubscription.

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
