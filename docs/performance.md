# Performance and caching

`skasim-planner` runs in pure Python, NumPy, Astropy, and Pydantic with no compiled extensions (`scipy`, `numba`, or C/Rust kernels). Interactive latency comes from four CPU optimisations and layered in-process caches. Every optimisation is parity-tested against serial reference implementations (`tests/test_perf_parity.py`, `tests/test_cli.py`).

For the standard benchmark workloads, cache-clearing protocol, and commit-comparison commands, see [benchmarks/README.md](https://github.com/espsrc/skasim-planner/blob/main/benchmarks/README.md).

---

## 1. Threading and lazy imports

### Lazy package imports (`__init__.py`, `cli.py`)
`skasim_planner/__init__.py` resolves all top-level exports lazily via PEP 562 `__getattr__` (and exposes `__dir__()`), and `cli.py` defers NumPy-importing modules into `_cmd_serve`, `_cmd_validate`, and `_cmd_estimate`. As a result, `import skasim_planner` and CLI argument parsing do not import NumPy or mutate `os.environ` (`tests/test_cli.py::test_import_skasim_planner_is_lazy_and_pure`), allowing `skasim-planner serve` to configure BLAS thread limits before OpenBLAS initialises (`tests/test_cli.py::test_cli_serve_thread_cap_before_numpy_import`).

### BLAS and FFT thread precedence (`cli.py::_configure_serve_threads`, `estimate/fft.py::fft_num_threads`)
OpenBLAS thread oversubscription on many-core hosts slows small `512²` PSF transforms while large `cgemm` operations plateau around 8 threads. Both `skasim-planner serve` and the FFT helper follow one precedence order:

1. **Explicit `--threads N` flag (`serve`):** sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `SKASIM_FFT_THREADS` to `N` before NumPy is imported.
2. **Existing environment variables:** if `--threads` is omitted, any pre-set `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, or `SKASIM_FFT_THREADS` is preserved. However, `_configure_serve_threads` checks only the three BLAS variables (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`): if all three are unset (even when `SKASIM_FFT_THREADS` is set), `serve` still sets `OPENBLAS_NUM_THREADS = min(8, os.cpu_count())` while preserving `SKASIM_FFT_THREADS`. Inside `fft_num_threads()`, `SKASIM_FFT_THREADS` is honoured uncapped (`≥ 1`), whereas the fallback to `OPENBLAS_NUM_THREADS` → `OMP_NUM_THREADS` → `MKL_NUM_THREADS` is capped at `8`.
3. **Default:** when neither `--threads` nor any BLAS thread variable is set, `OPENBLAS_NUM_THREADS` and (if `SKASIM_FFT_THREADS` is also unset) the FFT pool default to `min(8, os.cpu_count())`.

OpenBLAS and `estimate/fft.py` maintain separate process-wide thread pools of up to `T` workers each. Under concurrent FastAPI requests (multi-user traffic or channel prefetch), overlapping BLAS and FFT work can use up to `2 × T` active threads; pass `--threads 4` (or lower) on `≤ 8`-core machines under concurrent load.

---

## 2. Numerical optimisations and parity

### Threaded 2-D real FFTs (`estimate/fft.py`)
NumPy's 2-D `rfft2` / `irfft2` run single-threaded, whereas 1-D pocketfft calls release the Python GIL. `estimate/fft.py` provides drop-in `rfft2`, `irfft2`, and `irfft2_crop` over a single lazy `ThreadPoolExecutor`:

- **Activation thresholds:** 2-D arrays activate threading at `≥ 1,048,576` pixels (`1024²`, `THREADED_FFT_MIN_PIXELS = 1 << 20`); batched 3-D arrays activate across the batch dimension at `≥ 524,288` pixels (`_THREADED_BATCH_MIN_PIXELS = 1 << 19`). Smaller grids (`256²`, `512²`) stay serial because thread dispatch outweighs FFT time.
- **Cropped inverse FFT (`irfft2_crop`):** transforms all columns once, slices the kept viewport rows, and runs row `irfft` only on kept rows (cutting inverse-row work by `5×` on `PAD = 5` sidelobe grids and `2×` on `2 × size` preview grids).
- **Used by:** `estimate/preview.py`, `estimate/residuals.py`, `estimate/smearing.py`, and `estimate/calerrors.py`.
- **Why results are unchanged:** small 2-D and batched 3-D transforms are bit-identical (`np.array_equal`) to `np.fft.rfft2`/`irfft2`; large 2-D transforms (`1024²`, `1280²`, odd shapes, padded `irfft2_crop`) match serial NumPy to `≤ 1e-6` relative L2 error (`tests/test_perf_parity.py::test_threaded_fft_2d_parity`, `test_threaded_fft_padded_batched_and_crop_parity`).

### Morton-blocked UV gridding (`estimate/uv.py`, `estimate/weighting.py`, `estimate/psf.py`, `estimate/calerrors.py`)
UV gridding is dominated by random-access `np.add.at` scatters into large grids (`1280²`–`5120²` oversampled):

- **3-D Morton Z-order baseline permutation (`estimate/uv.py::baseline_vectors_ordered`):** sorts static `(bx, by, bz)` baseline vectors once per array (cached, `maxsize=24`) along a 10-bit 3-D Morton curve so neighbouring baselines land in nearby UV cells.
- **L2-resident `(block_b, block_t)` tiles (`estimate/weighting.py::compute_density_grid`, `estimate/psf.py::grid_visibilities`):** streams tiles of `≤ 65,536` `(baseline, time)` samples (`block_t ≤ 512`), computing `(um, vm)` in metres once per tile and fusing frequency-to-cell scaling `uv_scale / du` directly without intermediate copies.
- **Fast accumulation and nested clipping:**
  - `compute_density_grid` uses `np.bincount` when `n ≤ 512` (unweighted integer counts when natural weights are uniform) and retains exact `u / du` division in `DensityGrid.cells` for bit-identical cell indices.
  - `grid_visibilities` walks frequencies lowest-to-highest when `clip=True` so the in-bounds subset shrinks monotonically, reuses a `float64` index scratch buffer (avoiding float32 index drift), and replaces `floor` + modulo with `+ (ng + 0.5)` + `astype(int32)` + conditional `-= ng`.
  - `estimate/calerrors.py::_build_transfers` applies the same Morton baseline ordering, evaluates float32 pixel-box `sinc` once per UV sub-band, nests clip masks from widest to narrowest UV limit, and avoids small-`k` BLAS overhead when `≤ 4` solution intervals overlap a UV step.
- **Why results are unchanged:** `DensityGrid.cells` has `0` mismatches across `1,099,202` tested samples; `compute_density_grid`, `grid_visibilities`, `compute_psf`, and all 8 end-to-end preview combinations match serial reference implementations to `≤ 1e-6` relative L2 error (typical `4e-8–1.3e-7`, float32 summation order; `tests/test_perf_parity.py`). Calibration transfers match `a164384` to `1.03e-6–1.38e-6` relative L2 error (`handoff/work/calibration-errors/REPORT.md` Round 2 follow-up).

### Recorded benchmark timings (shared-machine, noisy)

All timings below are recorded in `handoff/work/perf/REPORT_numpy_bench.md` comparing base commit `8c21420` against `wip/perf` (merged at `e68549d`, follow-ups at `c597255`, verified bit-identical to `e68549d`). They were collected on a **shared 24-core Intel Xeon host** (Python 3.12, NumPy 2.5.5, OpenBLAS) with `benchmarks/run.py --quick --threads 4` (`N = 1` repeat per op) and are therefore **noisy**:

| Operation (`--threads 4`, `N = 1`, shared machine) | Base (`8c21420`) | After (`e68549d` / `c597255`) | Speed-up (noisy) |
| --- | ---: | ---: | ---: |
| `mid.grid_visibilities_1280_cold` | 3,688.5 ms | 1,090.2 ms | 3.38× |
| `low.grid_visibilities_1280_cold` | 3,264.7 ms | 925.9 ms | 3.53× |
| `mid.preview.dirty_256_z1_cold` | 4,006.0 ms | 1,339.4 ms | 2.99× |
| `low.preview.dirty_256_z4_cold` | 7,143.2 ms | 2,613.0 ms | 2.73× |
| `mid.preview.restored_256_z4_resid_cold` | 10,071.0 ms | 4,763.2 ms | 2.11× |
| `mid.preview.restored_256_z4_resid_smear_cold` | 11,362.6 ms | 6,507.1 ms | 1.75× |
| `low.compute_weights` | 393.2 ms | 242.6 ms | 1.62× |
| `mid.compute_weights` | 534.8 ms | 363.3 ms | 1.47× |
| `mid.compute_psf` (`512²`) | 367.4 ms | 251.9 ms | 1.46× |
| `low.compute_psf` (`512²`) | 252.1 ms | 180.1 ms | 1.40× |
| `low.estimate_observation` | 663.1 ms | 461.3 ms | 1.44× |
| `mid.estimate_observation` | 868.3 ms | 719.4 ms | 1.21× |
| `mid.preview.restored_256_z1_cold` | 246.9 ms | 162.6 ms | 1.52× |
| `mid.preview.restored_512_z1_cold` | 497.8 ms | 373.7 ms | 1.33× |
| `fft2560` (`rfft2 + irfft2`, 4 threads) | 293.3 ms | 109.2 ms | 2.69× |
| `peak_hwm_mib` (SKA-LOW memory mode) | 469.5 MiB | 477.9 MiB | ~unchanged |

From the same shared-machine report (`REPORT_numpy_bench.md`): isolated 8-thread `rfft2` microbenchmarks sped up from `22.8 → 9.7 ms` (`1024²`, `2.36×`), `166.5 → 24.5 ms` (`2048²`, `6.81×`), `217.7 → 35.8 ms` (`2560²`, `6.08×`), and `559.0 → 83.9 ms` (`3840²`, `6.66×`). In thread scaling (`quick_after.json`), `compute_psf` (`512²`) measured `314.4 ms` at 4 threads vs `358.8 ms` at 8 threads, while `cgemm2560` dropped from `3,186.4 ms` (1 thread) to `1,620.8 ms` (4 threads) and `1,326.6 ms` (8 threads).

---

## 3. Caching architecture

Caches are layered so that changing only the display view, panning, zooming, switching primary-beam models, or editing sky models invalidates only the stages downstream of the change. All `_BoundedCache` instances and the top-level route caches (`_UV_CACHE`, `_PSF_CACHE`, `_PREVIEW_GRIDS`) are thread-safe LRUs; the per-model `_SPECTRUM_CACHE` and `_FOOTPRINT_CACHE` clear a model's bucket when it reaches 8 or 16 keys.

| Cache & location | Cap / lifetime | Keyed by | Invalidated / bypassed when |
| --- | --- | --- | --- |
| `_baseline_vectors_cached`, `_baseline_vectors_ordered_cached` (`estimate/uv.py`) | 24 arrays | Array key, `lat_deg`, `n_stations`, `(e, n, u)` bytes | Different array or station flagging; cleared by `baseline_vectors.cache_clear()`. |
| `_UV_CACHE` (`api/routes.py`) | 16 entries | Array layout, flags, Dec, frequency grid, duration, dump time, HA span | Any array, pointing Dec, spectral, or track change. |
| `_PSF_CACHE` (`api/routes.py`) | 16 entries (+ inflight lock) | `_uv_key`, `low_model`, `noise_injection`, SEFD bytes, imager, `robust`, `(weight_mode, weight_robust)`, `(taper, minuv, maxuv)`, `effective_fov`, `effective_pixels`, `gridding`, `exact` | Any geometry, weighting, or SEFD change; **shared across sky models, views, zooms, pans, and `beam_model`**. |
| `_RUN_BEAM_CACHE` / `_PASS_BEAM_CACHE` (`estimate/primary_beam.py`) | `WeakKeyDictionary` on `run` / `weights` | `beam_model` (plus array key, flags, freq, HA span, Dec, `run.beam` for pass cache) | Garbage collection of `run` or `weights`; bypassed if explicit `uv`, `flagged_baselines`, `lofar_mode`, or `elevation_deg` is supplied. |
| `_PREVIEW_GRIDS` (`api/routes.py`) | 192 MiB / 48 entries (+ inflight lock) | `(geometry_key, sampling_key)` where `sampling_key` covers dirty/noise grids, `clean-split-psf`, and `sidelobes` (`n`, `cs`, `nt`, `freqs`) | Geometry/weighting change, new zoom cell size `cs`, or new quantised channel slab (`0.1%` sidelobes, `0.5%` cubes). |
| `_DIRTY_TRANSFER_CACHE`, `_WHITE_RFFT_CACHE`, `_restoring_transfer_r32` (`estimate/preview.py`) | 8 / 8 / 32 entries | `(id(g), n, sw, gridding)` (retains `g` ref); `(size, cs, ef, cl, cm, seed)`; `(n, a_q, b_q, pa_q)` | Eviction on new grid, new pan/seed, or new beam width/zoom. |
| `_SMEAR_MODEL_CACHE` (`estimate/smearing.py`) | 32 entries (`weakref` on `weights`) | `id(weights)`, `eff_freq`, `df`, `effective_dump_time_s(run)`, Dec, HA span, `n_timesteps` | `Weights` garbage collection or observing-parameter change. |
| `_COMPACT_CACHE` (`estimate/residuals.py`) | 128 MiB | BLAKE2b of the grid size, positions, fluxes, shapes and smearing vectors of the compact sources (realistic smearing only) | Any change to these numbers; a new noise seed reuses the entry. |
| `_SPLIT_CACHE` (`estimate/residuals.py`) | 512 MiB (retains `weights`) | `SplitContext.key()` (pointing, `primary_beam.cache_key`, `id(weights)`, `freqs`, `shares`, `stokes`, `beam`, `psf_beam`, `gridding`, `exact`, `channel_freq`, `half_fov`, `smearing`, `chan_width_mhz`) + BLAKE2b `model_key`s | Any change to sky models, primary beam, weights, pass FoV, channel, or smearing. **Independent of zoom, pan, and preview `size`.** |
| `_LEVEL0_CACHE` (`estimate/residuals.py`) | 256 MiB (retains `weights`) | `ctx.key()`, `split.key`, `n0`, `cs_k` (plus snapped `(cl_k, cm_k)` for intermediate levels, plus `params` for calibration) | Split, beam, or calibration parameter change, or pan crossing a half-level snap boundary. **Reused across local pans and zooms.** |
| `_WEIGHT_POWER_CACHE` (`estimate/residuals.py`) | 64 MiB (retains `weights`) | `id(weights)` (and `clip_cs`, `box_cs`, `freq_scale` for display radial histograms) | New `Weights` object or new zoom/channel scale. |
| `_TRANSFER_CACHE` (`estimate/calerrors.py`) | 160 MiB (retains `weights`) | `(params, id(weights), _run_key(run), gridding, n, nt, freqs, cs0, cell)` | Gain settings (`amp`, `phase`, `interval`, `seed`), track/weights, or new cell size. **Independent of `beam_model`, view centre, and sky models.** |
| `_PEAK_CACHE` (`estimate/calerrors.py`) | 8 KiB (no `weights` ref) | `(model_key, ctx_key, mask_key)` (includes `primary_beam.cache_key`, `channel_width_mhz`, `band_edges_mhz`, `freqs`, `shares`, `beam`, `split_cs`, zone mask) | Model, beam, spectral, or rendered-zone change. |
| `_SPECTRUM_CACHE`, `_FOOTPRINT_CACHE` (`api/routes.py`) | `WeakKeyDictionary` per model (8 / 16 keys/model) | `(ra, dec, primary.cache_key, ...)` / `(ra, dec)` | Model unloaded or phase centre / effective beam changed. |

---

## 4. Sidelobe ladder cost and cold vs warm vs pan behaviour

### Sidelobe ladder scaling
Every level in `sidelobe_ladder` operates on a `PAD = 5` padded grid (`n = 5 · size`: `1280²` at `256 px`, `2560²` at `512 px`):

- **Number of levels:**
  - `zoom = 1` (unpanned): `1` level (view-centred `z = 1`).
  - `1 < zoom < 8` (or panned at `zoom = 1`): `2` levels (`view` + phase-centred `z = 1`).
  - `zoom = 8`: `3` levels (`z = 8, 4, 1`) for both dirty/residuals and calibration.
  - `zoom = 16`: `3` levels (`z = 16, 4, 1`) for dirty/residuals (`step = 4`); `4` levels (`z = 16, 8, 4, 1`) for calibration (`step = 2`).
- **Transfer memory per level (`complex64` rfft half-plane `n × (n/2 + 1)`):**
  - `256 px` (`n = 1280`): `~6.3 MiB` per level (`~18.8 MiB` for 3 levels, `~25.0 MiB` for 4 levels).
  - `512 px` (`n = 2560`): `~25.0 MiB` per level (`~75 MiB` for 3 levels, `~100 MiB` for 4 levels).
- **Shared UV build:** when multiple calibration levels are cold together (e.g., jumping straight to `zoom = 16`), `_build_transfers` streams the UV track once and fills all missing level grids in the same pass, avoiding repeated trigonometry and gain draws.

### Cold vs warm vs pan cost profile

| Interaction | Cache state | Dominant work performed |
| --- | --- | --- |
| **Cold preview** (first render after changing telescope, frequency, track, robust, or calibration params) | `_PREVIEW_GRIDS`, `_SPLIT_CACHE`, `_LEVEL0_CACHE`, `_TRANSFER_CACHE` miss | Full UV gridding (`grid_visibilities` / `_build_transfers` up to `MAX_SAMPLES = 6 × 10⁷` visibilities per dirty level or shared calibration pass), `1024²` CLEAN split (`_image_brightness` + up to 8 refinement FFTs), and coarse-level spectra. Typically `0.16–6.5 s` on `256 px` MID/LOW workloads without calibration (from the shared-machine table above; longer for cold multi-level calibration builds). |
| **Warm re-render** (revisiting a zoom/pan, toggling display stretch/PB-corrected view, switching `beam_model`) | `_PSF_CACHE`, `_PREVIEW_GRIDS`, `_TRANSFER_CACHE` hit (`_SPLIT_CACHE` & `_LEVEL0_CACHE` hit unless `beam_model` changed) | For stretch or PB-corrected toggle: only browser colour mapping or one `size × size` division. Switching `beam_model` reuses `_PSF_CACHE`, `_PREVIEW_GRIDS`, and `_TRANSFER_CACHE`, rebuilding only sky-dependent split/level-0 spectra. |
| **Pan at fixed zoom** | `_PSF_CACHE`, `_PREVIEW_GRIDS`, `_SPLIT_CACHE`, `_TRANSFER_CACHE`, and `_LEVEL0_CACHE` (within half-level snap) all hit | Rebuilds only the finest level's sky spectrum (`_level_spectrum`), one cropped inverse FFT (`irfft2_crop`), inner-zone subtraction + separable `_eval_rfft` for each coarse level, and quadtree noise (`white_noise`) for the shifted viewport. Zero UV re-gridding. |
| **Zooming along the ladder** (e.g., `1 → 4 → 8 → 16`) | All coarser levels' transfers and `_LEVEL0_CACHE` entries hit | Grids only the new finest cell size `cs` (and any newly inserted intermediate level not yet cached); previously built `z = 1, 4, 8` levels are reused directly. |

---

## 5. Byte-parity tests

`tests/test_calerrors.py` (`tests/data/calerrors_parity.json`, 32 entries from `c8b705d`) and `tests/test_primary_beam_integration.py` (`tests/data/primary_beam_phase2_parity.json`, 264 hashes from `c8b705d`) check SHA-256 digests of `float32` preview/FITS bytes, which depend on BLAS reduction order (`estimate/smearing.py` `cgemm`) but not on `SKASIM_FFT_THREADS`.

- **Session pinning:** `tests/conftest.py` forces `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, and `MKL_NUM_THREADS` to `1` before NumPy is imported; if NumPy was already imported first, the parity tests skip rather than fail.
- **Environment fingerprint:** Each fixture records `numpy_version`, the build-time `openblas configuration` string, the OpenBLAS kernel selected at run time (`blas_runtime_core`, read from the loaded library; DYNAMIC_ARCH builds pick it per CPU), NumPy's run-time SIMD features (`simd_found`) and `blas_threads`. On any mismatch the parity tests skip with the regeneration command instead of failing or silently passing; on another machine, regenerate the fixtures locally first.
- **Regenerating fixtures:** Run `python tests/tools/regenerate_parity.py` to extract `src/` from `c8b705d` via `git archive` into temporary directories and rebuild both JSON fixtures in isolated subprocesses under the pinned thread count.
