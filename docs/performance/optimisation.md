# Optimisation & Benchmarks

`skasim-planner` runs in **pure Python, NumPy, Astropy, and Pydantic** — with zero compiled C/Rust/Cython extensions, SciPy, or Numba — yet computes sensitivity, PSFs, and interactive Fourier sky previews in tens of milliseconds to a few seconds. Every numerical optimisation is parity-tested against serial reference implementations (`tests/test_perf_parity.py`).

For low-level cache keys and byte-parity fixture details, see [Performance & Caching (Dev)](../performance.md).

---

## 1. What was optimised

Four complementary CPU optimisations (landed at commit `e68549d` and follow-up `c597255`, benchmarked from pre-optimisation base `7cacd89` to `83a5356`) plus layered in-process caches drive interactive performance:

1. **Lazy package imports & OpenBLAS thread cap (`__init__.py`, `cli.py`):**
   `import skasim_planner` and CLI parsing defer NumPy imports via PEP 562 `__getattr__`, allowing `skasim-planner serve` to cap OpenBLAS threads at `min(8, CPU count)` before OpenBLAS initialises. On 24-core hosts, uncapped OpenBLAS oversubscribes small $512^2$ PSF transforms.
2. **Threaded 2-D real FFTs & cropped inverse FFTs (`estimate/fft.py`):**
   NumPy's `rfft2`/`irfft2` are single-threaded, whereas 1-D pocketfft transforms release the Python GIL. A shared lazy `ThreadPoolExecutor` parallelises 2-D transforms at $\ge 1024^2$ pixels (batched 3-D at $\ge 524{,}288$ pixels) while keeping smaller grids serial. `irfft2_crop` transforms columns once, slices only the kept viewport rows, and runs row `irfft` only on kept rows — cutting inverse-row FFT work by **$5\times$** on `PAD = 5` sidelobe grids and **$2\times$** on $2\times\text{size}$ preview grids.
3. **Morton-blocked, L2-tiled UV gridding (`estimate/uv.py`, `weighting.py`, `psf.py`, `calerrors.py`):**
   UV gridding is dominated by random-access `np.add.at` scatters into $1280^2\text{–}5120^2$ oversampled grids. Static baseline vectors $(b_x, b_y, b_z)$ are sorted once per array along a 10-bit 3-D Morton Z-order curve (`baseline_vectors_ordered`) so neighbouring baselines hit nearby UV cells, and streamed in L2-resident `(block_b, block_t)` tiles ($\le 65{,}536$ samples). `compute_density_grid` uses `np.bincount` when $N_d \le 512$, and `grid_visibilities` walks frequencies lowest-to-highest so clipped in-bounds masks shrink monotonically.
4. **Layered in-process LRU caches (`api/routes.py`, `estimate/*.py`):**
   Separating UV geometry, PSF/weights, preview grids, CLEAN splits, coarse sidelobe levels, and calibration transfers ensures that panning, zooming, switching primary-beam models, or adjusting stretches avoids redoing upstream UV gridding.

---

## 2. Measured speed-ups & latencies

The full benchmark suite in `benchmarks/results/latest/` compares pre-optimisation commit **`7cacd89`** against **`83a5356`** on a **24-core Intel Xeon (Cascadelake)** host (125.8 GiB RAM, Python 3.12.8, NumPy 2.5.5, OpenBLAS 0.3.34, `OPENBLAS_NUM_THREADS = OMP_NUM_THREADS = MKL_NUM_THREADS = SKASIM_FFT_THREADS = 4`). Both reference workloads use 4-hour tracks, 64 channels, Briggs `robust = 0`, `4096 px`, `10,000` CLEAN iterations, and all three demo models simultaneously (`SKA-MID AA*`: 144 stations at 1393 MHz; `SKA-LOW AA*`: 307 stations at 200 MHz).

### Headline operation latencies & commit-vs-commit speed-up

Values are **median** wall-clock times from `benchmarks/results/latest/results.json` (`N = 5` repeats for fast ops, `N = 3` for heavy ops) and speed-up ratios (`before / after`, `7cacd89 → 83a5356`) computed from `benchmarks/results/base_7cacd89.json` and `benchmarks/results/latest/results.json` (plotted in `docs/assets/benchmarks/commit_speedup.webp` below):

| Operation (`--threads 4`) | Current median (`83a5356`) | Min – Max | Speed-up vs `7cacd89` |
| --- | ---: | ---: | ---: |
| `SKA-MID AA*`: `grid_visibilities` $1280^2$ (cold) | **935.9 ms** | 914.7 – 979.1 ms | **3.04×** |
| `SKA-LOW AA*`: `grid_visibilities` $1280^2$ (cold) | **957.6 ms** | 950.6 – 963.7 ms | **2.82×** |
| `SKA-LOW AA*`: dirty 256 px `z=4` resid (cold) | **2,242.0 ms** | 2,241.6 – 2,270.1 ms | **2.76×** |
| `SKA-MID AA*`: dirty 256 px `z=4` resid (cold) | **2,170.9 ms** | 2,151.5 – 2,233.5 ms | **2.73×** |
| `SKA-MID AA*`: dirty 256 px `z=4` resid+smear (cold) | **3,056.0 ms** | 3,042.6 – 3,184.8 ms | **2.57×** |
| `SKA-LOW AA*`: dirty 256 px `z=1` plain (cold) | **1,176.7 ms** | 1,140.6 – 1,267.0 ms | **2.46×** |
| `SKA-MID AA*`: dirty 256 px `z=1` plain (cold) | **1,190.2 ms** | 1,159.0 – 1,237.4 ms | **2.37×** |
| `SKA-MID AA*`: dirty 256 px `z=4` smear (cold) | **3,443.6 ms** | 3,352.9 – 3,530.5 ms | **2.32×** |
| `SKA-MID AA*`: restored 256 px `z=4` resid (cold) | **3,621.3 ms** | 3,613.8 – 3,690.7 ms | **2.28×** |
| `SKA-LOW AA*`: dirty 256 px `z=4` resid+smear (cold) | **3,294.4 ms** | 3,290.8 – 3,314.2 ms | **2.25×** |
| `SKA-LOW AA*`: dirty 512 px `z=1` plain (cold) | **2,096.0 ms** | 2,010.1 – 2,204.4 ms | **2.18×** |
| `SKA-LOW AA*`: restored 256 px `z=4` resid (cold) | **3,299.0 ms** | 3,248.8 – 3,453.8 ms | **2.17×** |
| `SKA-MID AA*`: dirty 512 px `z=4` resid (cold) | **4,389.4 ms** | 3,984.0 – 4,586.4 ms | **2.14×** |
| `SKA-MID AA*`: dirty 512 px `z=1` plain (cold) | **2,295.7 ms** | 2,235.6 – 2,547.5 ms | **2.11×** |
| `SKA-LOW AA*`: restored 256 px `z=4` resid+smear (cold) | **4,481.6 ms** | 4,326.2 – 4,670.5 ms | **1.96×** |
| `SKA-MID AA*`: restored 256 px `z=4` resid+smear (cold) | **5,446.0 ms** | 4,949.6 – 5,471.6 ms | **1.88×** |
| `SKA-LOW AA*`: `compute_weights` | **236.0 ms** | 234.1 – 238.2 ms | **1.53×** |
| `SKA-MID AA*`: restored 256 px `z=1` plain (cold) | **146.6 ms** | 138.6 – 161.7 ms | **1.34×** |
| `SKA-MID AA*`: `compute_weights` | **303.4 ms** | 297.5 – 306.1 ms | **1.29×** |
| `SKA-MID AA*`: `compute_psf` ($512^2$) | **268.8 ms** | 237.4 – 277.3 ms | **1.29×** |
| `SKA-MID AA*`: `estimate_observation` | **589.8 ms** | 569.0 – 601.1 ms | **1.28×** |
| `SKA-LOW AA*`: `estimate_observation` | **467.5 ms** | 461.8 – 488.0 ms | **1.28×** |
| `SKA-MID AA*`: restored 256 px `z=4` plain (warm pan) | **71.5 ms** | 69.5 – 73.8 ms | — *(cache-hit path)* |
| `SKA-LOW AA*`: restored 256 px `z=4` plain (warm pan) | **53.6 ms** | 51.2 – 56.0 ms | — *(cache-hit path)* |
| `SKA-MID AA*`: restored 256 px `z=4` resid (warm pan) | **273.5 ms** | 273.0 – 288.9 ms | — *(13.2× faster than cold)* |

### Benchmark plots

<figure markdown="span">
  ![Commit-vs-commit speed-up comparison from 7cacd89 to 83a5356](../assets/benchmarks/commit_speedup.webp)
  <figcaption><strong>Commit-vs-commit comparison (<code>7cacd89</code> → <code>83a5356</code>):</strong> cold UV gridding and dirty/residual sky previews achieve 2.1×–3.0× end-to-end speed-ups at 4 threads.</figcaption>
</figure>

<figure markdown="span">
  ![Wall-clock time per operation across SKA-MID AA* and SKA-LOW AA*](../assets/benchmarks/time_per_operation.webp)
  <figcaption><strong>Latency per operation (<code>83a5356</code>, 4 threads):</strong> Panel A covers core estimation and plain previews (linear ms); Panel B covers advanced smearing and CLEAN residual previews (log seconds), showing cold vs warm pan timings.</figcaption>
</figure>

<figure markdown="span">
  ![Intra-operation thread scaling and multi-request concurrency](../assets/benchmarks/thread_scaling.webp)
  <figcaption><strong>Thread scaling &amp; concurrency (<code>83a5356</code>):</strong> 2-D $2560^2$ FFTs drop from <code>255.9 ms</code> (1T) to <code>40.3 ms</code> (16T, 6.35×) and smearing <code>cgemm</code> drops from <code>2,857.9 ms</code> to <code>972.5 ms</code> (2.94×), while small $512^2$ PSFs slow down slightly at high thread counts due to OpenBLAS overhead. Multi-request concurrency peaks at <code>5.57 renders/s</code> with 4 workers.</figcaption>
</figure>

<figure markdown="span">
  ![Process memory progression and LRU cache occupancy on SKA-LOW AA*](../assets/benchmarks/memory.webp)
  <figcaption><strong>Memory footprint (SKA-LOW AA*, <code>83a5356</code>):</strong> Python startup is <code>17.2 MiB</code>, standard estimation is <code>117.4 MiB</code>, 512 px preview with smearing is <code>177.5 MiB</code>, and full 512 px residuals+smearing reaches <code>870.7 MiB</code> RSS (peak <code>VmHWM = 990.1 MiB</code>).</figcaption>
</figure>

---

## 3. Thread settings

`skasim-planner serve` sets BLAS and FFT worker limits before NumPy is imported using one consistent precedence order:

1. **Explicit `--threads N` flag:** sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `SKASIM_FFT_THREADS` to `N`.
2. **Existing environment variables:** preserved untouched (`fft_num_threads()` honours `SKASIM_FFT_THREADS` uncapped, and falls back to `OPENBLAS_NUM_THREADS` → `OMP_NUM_THREADS` → `MKL_NUM_THREADS` capped at `8`). If all three BLAS variables are unset (even when `SKASIM_FFT_THREADS` is set), `serve` caps `OPENBLAS_NUM_THREADS` at `min(8, CPU count)`.
3. **Default:** when unset, both OpenBLAS and the threaded FFT pool default to `min(8, os.cpu_count())`.

!!! tip "Multi-user & concurrent servers"
    OpenBLAS and the FFT helper (`estimate/fft.py`) maintain separate process-wide thread pools of up to $T$ workers each, so concurrent FastAPI requests can reach up to $2T$ active threads. On hosts with $\le 8$ cores serving multiple users, start the server with `--threads 4` (or `--threads 2`).

---

## 4. Cache architecture summary

In-process thread-safe LRU caches reuse upstream results across interactive edits:

| Cache | Cap | Reused across |
| --- | --- | --- |
| `_baseline_vectors_ordered_cached` | 24 arrays | Identical array & station flags |
| `_UV_CACHE` | 16 entries | Weighting, imaging pass, sky model, and view changes |
| `_PSF_CACHE` | 16 entries | Sky model edits, view/zoom/pan changes, and `beam_model` switches |
| `_PREVIEW_GRIDS` | 192 MiB / 48 entries | Re-visiting zoom levels, pans, and channel slabs |
| `_SPLIT_CACHE` | 512 MiB | All zooms, pans, and preview resolutions (`256` / `512 px`) |
| `_LEVEL0_CACHE` | 256 MiB | Local pans (snapped to half-level boundaries) and zooms along the ladder |
| `_TRANSFER_CACHE` (cal errors) | 160 MiB | `beam_model` switches, pans, and sky-model edits |
| `_SMEAR_MODEL_CACHE` | 32 entries | Sky-model edits, pans, and zooms |

**Practical takeaway:** First-time (cold) renders after changing telescope, frequency, duration, or Briggs robust take ~`0.15–5.5 s` (depending on active effects), whereas panning, toggling PB correction, changing colour stretches, or revisiting zooms hit cache and finish in **`< 1 ms` (GPU recolour) to `50–275 ms` (warm pan)**.

---

## 5. Running the benchmark suite yourself

Install the optional `[bench]` extra (`matplotlib`) if you want to regenerate plots:

```bash
# Quick smoke run (~1-2 minutes, N = 1 repeat per op)
PYTHONPATH=src python benchmarks/run.py --quick --output /tmp/quick.json

# Full suite (CPU ops, thread scaling, concurrency, memory) at 4 threads
PYTHONPATH=src python benchmarks/run.py --threads 4 --output /tmp/bench.json

# Include calibration-error preview workloads
PYTHONPATH=src python benchmarks/run.py --threads 4 --calibration-errors --output /tmp/bench-cal.json

# Compare two JSON runs and generate all 4 PNG plots
python benchmarks/plot.py /tmp/base.json /tmp/after.json --out-dir /tmp/plots
```

See [`benchmarks/README.md`](https://github.com/espsrc/skasim-planner/blob/main/benchmarks/README.md) for the exact `git archive` workflow to compare any two commits cleanly.
