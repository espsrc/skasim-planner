# skasim-planner Benchmark Suite

This directory provides a standard, repeatable benchmark harness and plotting pipeline for measuring CPU latency, thread scaling, multi-request concurrency, and memory usage across `skasim-planner` commits.

## 1. What is measured and why

The suite covers the full interactive observation-planning path from initial estimation through heavy Fourier-plane previews:

### Standard workloads

Both reference configurations use a **4-hour track** centred on culmination (`10h00m00s -30d00m00s`), **64 channels**, Briggs `robust = 0.0`, `pixels = 4096`, `clean_iterations = 10000`, noise injection enabled, and all three built-in demo sky models loaded simultaneously (`demo_catalogue` with 160 components including elliptical Gaussians, `demo_frii` 160² continuum + spectral-index map, and `demo_hi` spectral cube):

| Workload | Telescope | Stations | Frequency / BW | Imaged FoV |
| --- | --- | ---: | --- | ---: |
| `mid` | `SKA-MID-AAstar` (`ska-ost-array-config-2.3.1`) | 144 | 1393 MHz / 250 MHz | 0.8° |
| `low` | `SKA-LOW-AAstar` (`ska-ost-array-config-2.3.1`) | 307 | 200 MHz / 150 MHz | 3.0° |

### Measured operations

1. **Core estimation stages**:
   - `compute_uv_samples`: Earth-rotation baseline projection sample set.
   - `compute_weights`: Briggs density grid, gain table, LAS, and UV histograms.
   - `compute_psf`: 512² Kaiser–Bessel PSF gridding, FFT, and 12-angle FWHM fit.
   - `estimate_observation`: end-to-end estimation (UV, weights, PSF, sensitivity, apparent spectra, and detectability across all three demo models).
   - `grid_visibilities` (cold 1280² sidelobe grid): raw anti-grating UV gridding kernel (`sidelobe_sampling(run, 1280)`).
2. **Sky previews (`render_sky_preview`)**:
   - Views: `restored` and `dirty`.
   - Sizes: `256 px` (default interactive viewport) and `512 px` (high-resolution viewport; 2560² with 5× residual padding).
   - Zooms: `1`, `4`, and `16`.
   - Modes: plain, `residuals=True`, `smearing=True`, and `residuals=True + smearing=True`.
   - Cold vs warm pan latency (see Section 2).
   - `--calibration-errors` adds the calibration-error layer to the preview operations (`calibration=CalibrationErrors()`: 2% amplitude, 5° phase, 60 s solution interval). The script probes the tested revision's `render_sky_preview` signature, so it also runs on revisions without the feature (it prints a note and skips the layer).
3. **Thread scaling** (`--modes threads`):
   - Isolated subprocesses with `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=T` for `T in (1, 2, 4, 8, 16, 24)` (filtered to host core count).
   - Measures `compute_psf` (512²), `fft_2560` (`rfft2 + irfft2`), `cgemm_2560` (`compact_spectrum_anisotropic`), and `grid_visibilities_1280`.
4. **Concurrency** (`--modes concurrency`):
   - Isolated subprocess with `OPENBLAS_NUM_THREADS=2`, running 12 concurrent `512 px` smeared previews across `1, 2, 4, 8, 12` `ThreadPoolExecutor` workers (simulating FastAPI `run_in_threadpool` multi-user / channel prefetch traffic).
5. **Memory progression** (`--modes memory`):
   - Isolated subprocess on `SKA-LOW-AAstar` recording Linux `/proc/self/status` `VmRSS` after each stage plus peak `VmHWM` and in-process LRU cache footprints (`_PREVIEW_GRIDS`, `_SPLIT_CACHE`, `_LEVEL0_CACHE`).

## 2. Cold vs warm protocol and statistics

- **Cold operations** clear all relevant in-process caches before *every* timed repeat:
  - the preview UV grid cache (`uv_grid_cache`);
  - `preview._DIRTY_TRANSFER_CACHE`, `preview._WHITE_RFFT_CACHE`, and `_restoring_transfer_r32`;
  - `residuals._SPLIT_CACHE` and `residuals._LEVEL0_CACHE`;
  - `smearing._SMEAR_MODEL_CACHE`;
  - `calerrors._TRANSFER_CACHE` and `calerrors._PEAK_CACHE` (when the revision has them).
- **Warm pan operations** first execute one untimed priming render to populate the UV grid, CLEAN split, level-0 residual spectrum, and smearing model caches, then time panning to a distinct `center_l_deg` per repeat so noise/viewport rendering actually runs.
- **Repeats & summary statistic**:
  - Full run: `N = 5` repeats for fast operations (`< ~1 s`) and `N = 3` repeats for heavy cold/advanced operations; `--quick` uses `N = 1` on a compact representative subset (~1–2 minutes).
  - Primary reported statistic: **median** wall-clock latency in milliseconds, alongside `min_ms`, `max_ms`, `n`, and process `peak_rss_mib` (`VmHWM`).

## 3. Thread settings

`skasim-planner serve` resolves BLAS/FFT threads in one consistent precedence: (1) explicit `--threads N` (sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `SKASIM_FFT_THREADS` before NumPy imports), (2) existing user environment variables (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `SKASIM_FFT_THREADS`; `fft_num_threads()` honours `SKASIM_FFT_THREADS` uncapped and caps the BLAS-variable fallback at `8`), (3) default `OPENBLAS_NUM_THREADS = min(8, os.cpu_count())` when none of the three BLAS variables is set (preserving any pre-set `SKASIM_FFT_THREADS`).

Note that OpenBLAS and the threaded FFT helper maintain separate process-wide pools of up to `T` threads each: under concurrent FastAPI requests (e.g. multi-user or channel prefetch), overlapping BLAS and FFT work can use up to `2 × T` active threads. On `<= 8`-core machines under concurrent load, pass `--threads 4` (or lower) to avoid oversubscription.

For repeatable benchmarks, `benchmarks/run.py` records all thread environment variables in JSON metadata and defaults the main `ops` phase to `OPENBLAS_NUM_THREADS=4` (or whatever you pass via `--threads N` / existing env vars). Always compare two commits with identical thread settings.

## 4. Running the suite and comparing two commits

### Quick smoke run (1–2 minutes)

```bash
PYTHONPATH=src .venv/bin/python benchmarks/run.py --quick --output /tmp/quick.json
```

### Full suite (quiet machine)

```bash
PYTHONPATH=src .venv/bin/python benchmarks/run.py --threads 4 --latest
```

`--latest` writes `benchmarks/results/latest/results.json` (tracked in git). Other run directories under `benchmarks/results/` are git-ignored.

### Comparing a base commit against the current tree (without git stash)

```bash
# 1. Export the base commit into a temporary directory (read-only git archive)
TMPBASE=$(mktemp -d)
git archive HEAD | tar -x -C "$TMPBASE"

# 2. Run the suite against the base commit
#    Pass --git-commit (or set SKASIM_BENCH_COMMIT) because `git archive` strips `.git`.
PYTHONPATH="$TMPBASE/src" .venv/bin/python benchmarks/run.py \
  --threads 4 --git-commit "$(git rev-parse HEAD)" \
  --label "base ($(git rev-parse --short HEAD))" \
  --output benchmarks/results/base.json

# 3. Run the suite against the working tree
PYTHONPATH=src .venv/bin/python benchmarks/run.py \
  --threads 4 --label "current" \
  --output benchmarks/results/latest/results.json

# 4. Generate all standard plots (install optional [bench] extra once for matplotlib)
uv pip install --python .venv/bin/python -e ".[bench]"
.venv/bin/python benchmarks/plot.py \
  benchmarks/results/base.json benchmarks/results/latest/results.json \
  --out-dir benchmarks/results/latest

rm -rf "$TMPBASE"
```

## 5. Reading the plots and caveats

`benchmarks/plot.py` writes up to four PNGs using a colour-blind-safe (Okabe–Ito) palette:

- `time_per_operation.png`: median latency per operation (Panel A: core estimation & plain previews on a linear ms axis; Panel B: advanced residuals/smearing previews on a log seconds axis) with min–max range whiskers when `N > 1`.
- `commit_speedup.png` (generated when two JSON files are supplied): side-by-side median latency and speed-up ratio (`base / after`, values `> 1.0×` are faster) across every matched operation.
- `thread_scaling.png`: intra-operation latency vs thread count (`1..24`) and concurrent multi-request throughput (`renders/s`).
- `memory.png`: process `VmRSS` progression across pipeline stages, peak `VmHWM`, and LRU cache occupancy vs caps.

### Caveats

- **Machine load**: run full comparisons on a quiet host. On a shared machine, memory bandwidth and L3 contention inflate variance, especially for large UV gridding and multi-thread runs — label noisy results explicitly.
- **CPU frequency / turbo boost**: short runs may boost higher than sustained multi-minute runs; thermal throttling can drift timings across long loops.
- **OS & Python caches**: cold runs clear all `skasim-planner` caches, but OS page cache and CPU branch predictors remain warm after the first import.
