# skasim-planner

A fast, dependency-light radio interferometry observation planner and Fourier-plane preview tool — useful both for standalone observation exploration/optimisation and for preparing validated [SKASim](https://github.com/espsrc/skasim) configuration files.

## Quick start (development)

```bash
# Install editable package into the uv environment
uv pip install --python .venv/bin/python -e . --no-deps

# Launch the local web interface (opens in your browser)
.venv/bin/skasim-planner serve

# Validate or estimate a SKASim configuration from the CLI
.venv/bin/skasim-planner validate plan.json
.venv/bin/skasim-planner estimate plan.json --json
```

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
