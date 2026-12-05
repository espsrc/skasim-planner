#!/usr/bin/env python3
"""Standard repeatable benchmark runner for skasim-planner.

Runs core estimation, UV gridding, sky preview (cold & warm, restored & dirty,
plain / residuals / smearing / both), thread-scaling, concurrency, and memory
footprint measurements, writing one structured JSON artifact.

Example usage:
    PYTHONPATH=src .venv/bin/python benchmarks/run.py --quick --output /tmp/quick.json
    PYTHONPATH=src .venv/bin/python benchmarks/run.py --threads 4 --latest
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import gc
import inspect
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
ALL_MODES = ("ops", "threads", "concurrency", "memory")

WORKLOADS: dict[str, dict[str, Any]] = {
    "mid": {
        "name": "SKA-MID AA*",
        "telescope": "SKA-MID-AAstar",
        "version": "ska-ost-array-config-2.3.1",
        "freq_mhz": 1393.0,
        "bw_mhz": 250.0,
        "n_chan": 64,
        "fov_deg": 0.8,
        "sefd_file": "data/sefd/mid-sefd.json",
    },
    "low": {
        "name": "SKA-LOW AA*",
        "telescope": "SKA-LOW-AAstar",
        "version": "ska-ost-array-config-2.3.1",
        "freq_mhz": 200.0,
        "bw_mhz": 150.0,
        "n_chan": 64,
        "fov_deg": 3.0,
        "sefd_file": "data/sefd/low-sefd.json",
    },
}


# --------------------------------------------------------------------------------------------
# System, git, and memory helpers (no numpy import required)
# --------------------------------------------------------------------------------------------


def _proc_status_mib(field: str) -> float | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(f"{field}:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        return None
    return None


def rss_mib() -> float | None:
    return _proc_status_mib("VmRSS")


def hwm_mib() -> float | None:
    return _proc_status_mib("VmHWM")


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _physical_cores() -> int | None:
    try:
        pairs: set[tuple[str, str]] = set()
        phys = core = None
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("physical id"):
                    phys = line.split(":", 1)[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":", 1)[1].strip()
                elif not line.strip() and phys is not None and core is not None:
                    pairs.add((phys, core))
                    phys = core = None
        if pairs:
            return len(pairs)
    except OSError:
        pass
    return None


def _ram_gib() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except OSError:
        pass
    return None


def _git_info(target_dir: Path) -> tuple[str | None, str | None, bool | None]:
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(target_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty_out = subprocess.check_output(
            # Tracked files only: untracked results or mockups do not change the measured code.
            ["git", "-C", str(target_dir), "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return commit, commit[:7], bool(dirty_out)
    except (OSError, subprocess.CalledProcessError):
        return None, None, None


def _package_path_label(pkg_path: Path) -> str:
    """Where the measured package was imported from, without local absolute paths.

    Inside this repository the path is repo-relative; elsewhere (an archived base checkout)
    only its last three components are kept, since the commit field identifies the code.
    """
    if pkg_path.is_relative_to(REPO_ROOT):
        return pkg_path.relative_to(REPO_ROOT).as_posix()
    return "<external>/" + "/".join(pkg_path.parts[-3:])


def _blas_summary() -> dict[str, Any]:
    import numpy as np

    try:
        cfg = np.show_config(mode="dicts")
        blas = cfg.get("Build Dependencies", {}).get("blas", {})
        lapack = cfg.get("Build Dependencies", {}).get("lapack", {})
        simd = cfg.get("SIMD Extensions", {})
        return {
            "blas_name": blas.get("name"),
            "blas_version": blas.get("version"),
            "blas_ilp64": blas.get("has ilp64"),
            "lapack_name": lapack.get("name"),
            "simd_found": simd.get("found", []),
        }
    except Exception:
        return {"blas_name": "unknown"}


def _calibration_kwarg(render_sky_preview) -> str | None:
    """Name of the calibration-errors keyword of the tested revision, if it has one."""
    params = inspect.signature(render_sky_preview).parameters
    for name in ("calibration", "calibration_errors"):
        if name in params:
            return name
    return None


def _collect_metadata(
    *,
    label: str | None,
    quick: bool,
    modes: list[str],
    calibration_errors: bool,
    git_commit_override: str | None = None,
) -> dict[str, Any]:
    import numpy as np

    import skasim_planner
    from skasim_planner.estimate.preview import render_sky_preview

    pkg_path = Path(skasim_planner.__file__).resolve()
    override = (
        git_commit_override
        if git_commit_override is not None
        else os.environ.get("SKASIM_BENCH_COMMIT")
    )
    override = override.strip() if override else None
    if override is not None:
        git_commit = override
        git_short = override[:7]
        git_dirty = None
    else:
        git_commit, git_short, git_dirty = _git_info(pkg_path.parent)
        if git_commit is None and pkg_path.is_relative_to(REPO_ROOT):
            git_commit, git_short, git_dirty = _git_info(REPO_ROOT)

    cal_supported = _calibration_kwarg(render_sky_preview) is not None
    return {
        "schema_version": 1,
        "label": label or (f"{git_short}{'-dirty' if git_dirty else ''}" if git_short else "run"),
        "date_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "git_commit_short": git_short,
        "git_dirty": git_dirty,
        "os": f"{platform.system()} {platform.release()}",
        "cpu_model": _cpu_model(),
        "cpu_cores_logical": os.cpu_count(),
        "cpu_cores_physical": _physical_cores(),
        "ram_gib": _ram_gib(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "skasim_planner_version": getattr(skasim_planner, "__version__", "unknown"),
        "skasim_planner_file": _package_path_label(pkg_path),
        "blas_config": _blas_summary(),
        "thread_env": {
            var: os.environ.get(var)
            for var in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "SKASIM_FFT_THREADS",
            )
        },
        "quick": quick,
        "modes": modes,
        "calibration_errors_requested": calibration_errors,
        "calibration_errors_supported": cal_supported,
    }


# --------------------------------------------------------------------------------------------
# Workload builder and cache-clearing protocol
# --------------------------------------------------------------------------------------------


def make_run(workload_key: str):
    from skasim_planner.models.demos import demo_catalogue, demo_frii, demo_hi
    from skasim_planner.skasim_adapter import SimConfig, resolve_run

    spec = WORKLOADS[workload_key]
    cfg = SimConfig.model_validate(
        {
            "telescope": spec["telescope"],
            "telescope_version": spec["version"],
            "center": "10h00m00s -30d00m00s",
            "observation": {
                "frequency_mhz": spec["freq_mhz"],
                "bandwidth_mhz": spec["bw_mhz"],
                "n_channels": spec["n_chan"],
                "observation_time_s": 14400.0,
            },
            "noise_injection": {
                "enabled": True,
                "sefd_file": spec["sefd_file"],
                "eta_c": 0.88,
            },
            "imaging": [
                {
                    "tag": "cont",
                    "imager": "wsclean",
                    "spectral_mode": "continuum",
                    "fov_deg": spec["fov_deg"],
                    "pixels": 4096,
                    "robust": 0.0,
                    "clean_iterations": 10000,
                }
            ],
        }
    )
    models = (
        demo_catalogue(150.0, -30.0),
        demo_frii(150.0, -30.0),
        demo_hi(150.0, -30.0),
    )
    return resolve_run(cfg, models=models)


def clear_preview_caches(local_uv_cache: dict) -> None:
    """Clear every in-process cache relevant to cold preview & residual measurements."""
    from skasim_planner.estimate.preview import (
        _DIRTY_TRANSFER_CACHE,
        _WHITE_RFFT_CACHE,
        _restoring_transfer_r32,
    )
    from skasim_planner.estimate.residuals import _LEVEL0_CACHE, _SPLIT_CACHE
    from skasim_planner.estimate.smearing import _SMEAR_MODEL_CACHE

    local_uv_cache.clear()
    _DIRTY_TRANSFER_CACHE.clear()
    _WHITE_RFFT_CACHE.clear()
    _restoring_transfer_r32.cache_clear()
    _SPLIT_CACHE.clear()
    _LEVEL0_CACHE.clear()
    _SMEAR_MODEL_CACHE.clear()
    try:  # Calibration-error caches; absent in revisions without the feature.
        from skasim_planner.estimate.calerrors import _PEAK_CACHE, _TRANSFER_CACHE
    except ImportError:
        pass
    else:
        _TRANSFER_CACHE.clear()
        _PEAK_CACHE.clear()


def _time_op(
    *,
    op_id: str,
    workload: str,
    group: str,
    label: str,
    fn,
    repeats: int,
    before_each=None,
    verbose: bool = True,
) -> tuple[dict[str, Any], Any]:
    samples: list[float] = []
    last_out = None
    for idx in range(repeats):
        if before_each is not None:
            before_each(idx)
        t0 = time.perf_counter()
        last_out = fn(idx)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        samples.append(round(dt_ms, 3))
    med = round(statistics.median(samples), 3)
    rec = {
        "id": op_id,
        "workload": workload,
        "group": group,
        "label": label,
        "median_ms": med,
        "min_ms": min(samples),
        "max_ms": max(samples),
        "n": repeats,
        "samples_ms": samples,
        "rss_mib": rss_mib(),
        "peak_rss_mib": hwm_mib(),
    }
    if verbose:
        span = (
            f" (min={rec['min_ms']:.1f}, max={rec['max_ms']:.1f}, N={repeats})"
            if repeats > 1
            else ""
        )
        print(f"  {op_id:48s}: {med:8.1f} ms{span}", flush=True)
    return rec, last_out


# --------------------------------------------------------------------------------------------
# Mode 1: Operations suite
# --------------------------------------------------------------------------------------------


def _preview_specs(quick: bool, workload: str) -> list[dict[str, Any]]:
    """Return the preview benchmark matrix for a workload."""
    if quick and workload == "low":
        return [
            dict(
                key="restored_256_z1_cold",
                view="restored",
                size=256,
                zoom=1.0,
                warm=False,
                residuals=False,
                smearing=False,
            ),
            dict(
                key="dirty_256_z4_cold",
                view="dirty",
                size=256,
                zoom=4.0,
                warm=False,
                residuals=False,
                smearing=False,
            ),
            dict(
                key="restored_256_z4_resid_smear_warm",
                view="restored",
                size=256,
                zoom=4.0,
                warm=True,
                residuals=True,
                smearing=True,
            ),
        ]
    if quick:
        return [
            # Plain restored & dirty (256 & 512, zooms 1, 4, 16, cold & warm)
            dict(
                key="restored_256_z1_cold",
                view="restored",
                size=256,
                zoom=1.0,
                warm=False,
                residuals=False,
                smearing=False,
            ),
            dict(
                key="restored_512_z1_cold",
                view="restored",
                size=512,
                zoom=1.0,
                warm=False,
                residuals=False,
                smearing=False,
            ),
            dict(
                key="restored_512_z4_warm",
                view="restored",
                size=512,
                zoom=4.0,
                warm=True,
                residuals=False,
                smearing=False,
            ),
            dict(
                key="dirty_256_z1_cold",
                view="dirty",
                size=256,
                zoom=1.0,
                warm=False,
                residuals=False,
                smearing=False,
            ),
            dict(
                key="dirty_512_z4_warm",
                view="dirty",
                size=512,
                zoom=4.0,
                warm=True,
                residuals=False,
                smearing=False,
            ),
            # Smearing
            dict(
                key="restored_256_z16_smear_warm",
                view="restored",
                size=256,
                zoom=16.0,
                warm=True,
                residuals=False,
                smearing=True,
            ),
            dict(
                key="restored_512_z16_smear_warm",
                view="restored",
                size=512,
                zoom=16.0,
                warm=True,
                residuals=False,
                smearing=True,
            ),
            # Residuals
            dict(
                key="restored_256_z4_resid_cold",
                view="restored",
                size=256,
                zoom=4.0,
                warm=False,
                residuals=True,
                smearing=False,
            ),
            dict(
                key="restored_256_z4_resid_warm",
                view="restored",
                size=256,
                zoom=4.0,
                warm=True,
                residuals=True,
                smearing=False,
            ),
            dict(
                key="dirty_256_z4_resid_warm",
                view="dirty",
                size=256,
                zoom=4.0,
                warm=True,
                residuals=True,
                smearing=False,
            ),
            # Residuals + Smearing
            dict(
                key="restored_256_z4_resid_smear_cold",
                view="restored",
                size=256,
                zoom=4.0,
                warm=False,
                residuals=True,
                smearing=True,
            ),
            dict(
                key="restored_256_z4_resid_smear_warm",
                view="restored",
                size=256,
                zoom=4.0,
                warm=True,
                residuals=True,
                smearing=True,
            ),
            dict(
                key="restored_512_z4_resid_smear_warm",
                view="restored",
                size=512,
                zoom=4.0,
                warm=True,
                residuals=True,
                smearing=True,
            ),
        ]
    return [
        # Plain restored (256 & 512, zooms 1, 4, 16, cold & warm)
        dict(
            key="restored_256_z1_cold",
            view="restored",
            size=256,
            zoom=1.0,
            warm=False,
            residuals=False,
            smearing=False,
        ),
        dict(
            key="restored_256_z4_warm",
            view="restored",
            size=256,
            zoom=4.0,
            warm=True,
            residuals=False,
            smearing=False,
        ),
        dict(
            key="restored_512_z1_cold",
            view="restored",
            size=512,
            zoom=1.0,
            warm=False,
            residuals=False,
            smearing=False,
        ),
        dict(
            key="restored_512_z4_warm",
            view="restored",
            size=512,
            zoom=4.0,
            warm=True,
            residuals=False,
            smearing=False,
        ),
        dict(
            key="restored_512_z16_warm",
            view="restored",
            size=512,
            zoom=16.0,
            warm=True,
            residuals=False,
            smearing=False,
        ),
        # Plain dirty (256 & 512, cold & warm)
        dict(
            key="dirty_256_z1_cold",
            view="dirty",
            size=256,
            zoom=1.0,
            warm=False,
            residuals=False,
            smearing=False,
        ),
        dict(
            key="dirty_256_z4_warm",
            view="dirty",
            size=256,
            zoom=4.0,
            warm=True,
            residuals=False,
            smearing=False,
        ),
        dict(
            key="dirty_512_z1_cold",
            view="dirty",
            size=512,
            zoom=1.0,
            warm=False,
            residuals=False,
            smearing=False,
        ),
        dict(
            key="dirty_512_z4_warm",
            view="dirty",
            size=512,
            zoom=4.0,
            warm=True,
            residuals=False,
            smearing=False,
        ),
        # Realistic smearing (restored & dirty, 256 & 512, zooms 1, 4, 16)
        dict(
            key="restored_256_z1_smear_cold",
            view="restored",
            size=256,
            zoom=1.0,
            warm=False,
            residuals=False,
            smearing=True,
        ),
        dict(
            key="restored_256_z16_smear_warm",
            view="restored",
            size=256,
            zoom=16.0,
            warm=True,
            residuals=False,
            smearing=True,
        ),
        dict(
            key="restored_512_z1_smear_cold",
            view="restored",
            size=512,
            zoom=1.0,
            warm=False,
            residuals=False,
            smearing=True,
        ),
        dict(
            key="restored_512_z16_smear_warm",
            view="restored",
            size=512,
            zoom=16.0,
            warm=True,
            residuals=False,
            smearing=True,
        ),
        dict(
            key="dirty_256_z4_smear_cold",
            view="dirty",
            size=256,
            zoom=4.0,
            warm=False,
            residuals=False,
            smearing=True,
        ),
        dict(
            key="dirty_512_z4_smear_warm",
            view="dirty",
            size=512,
            zoom=4.0,
            warm=True,
            residuals=False,
            smearing=True,
        ),
        # CLEAN residuals (restored & dirty, 256 & 512, zooms 1 & 4, cold & warm)
        dict(
            key="restored_256_z1_resid_cold",
            view="restored",
            size=256,
            zoom=1.0,
            warm=False,
            residuals=True,
            smearing=False,
        ),
        dict(
            key="restored_256_z4_resid_cold",
            view="restored",
            size=256,
            zoom=4.0,
            warm=False,
            residuals=True,
            smearing=False,
        ),
        dict(
            key="restored_256_z4_resid_warm",
            view="restored",
            size=256,
            zoom=4.0,
            warm=True,
            residuals=True,
            smearing=False,
        ),
        dict(
            key="restored_512_z1_resid_cold",
            view="restored",
            size=512,
            zoom=1.0,
            warm=False,
            residuals=True,
            smearing=False,
        ),
        dict(
            key="restored_512_z4_resid_cold",
            view="restored",
            size=512,
            zoom=4.0,
            warm=False,
            residuals=True,
            smearing=False,
        ),
        dict(
            key="restored_512_z4_resid_warm",
            view="restored",
            size=512,
            zoom=4.0,
            warm=True,
            residuals=True,
            smearing=False,
        ),
        dict(
            key="dirty_256_z4_resid_cold",
            view="dirty",
            size=256,
            zoom=4.0,
            warm=False,
            residuals=True,
            smearing=False,
        ),
        dict(
            key="dirty_256_z4_resid_warm",
            view="dirty",
            size=256,
            zoom=4.0,
            warm=True,
            residuals=True,
            smearing=False,
        ),
        dict(
            key="dirty_512_z4_resid_cold",
            view="dirty",
            size=512,
            zoom=4.0,
            warm=False,
            residuals=True,
            smearing=False,
        ),
        dict(
            key="dirty_512_z4_resid_warm",
            view="dirty",
            size=512,
            zoom=4.0,
            warm=True,
            residuals=True,
            smearing=False,
        ),
        # Residuals + Smearing (restored & dirty, 256 & 512, cold & warm)
        dict(
            key="restored_256_z4_resid_smear_cold",
            view="restored",
            size=256,
            zoom=4.0,
            warm=False,
            residuals=True,
            smearing=True,
        ),
        dict(
            key="restored_256_z4_resid_smear_warm",
            view="restored",
            size=256,
            zoom=4.0,
            warm=True,
            residuals=True,
            smearing=True,
        ),
        dict(
            key="restored_512_z4_resid_smear_cold",
            view="restored",
            size=512,
            zoom=4.0,
            warm=False,
            residuals=True,
            smearing=True,
        ),
        dict(
            key="restored_512_z4_resid_smear_warm",
            view="restored",
            size=512,
            zoom=4.0,
            warm=True,
            residuals=True,
            smearing=True,
        ),
        dict(
            key="dirty_256_z4_resid_smear_cold",
            view="dirty",
            size=256,
            zoom=4.0,
            warm=False,
            residuals=True,
            smearing=True,
        ),
        dict(
            key="dirty_512_z4_resid_smear_warm",
            view="dirty",
            size=512,
            zoom=4.0,
            warm=True,
            residuals=True,
            smearing=True,
        ),
    ]


def _run_workload_ops(
    wl_key: str,
    *,
    quick: bool,
    repeats_fast: int,
    repeats_heavy: int,
    extra_preview_kw: dict[str, Any],
) -> list[dict[str, Any]]:
    import numpy as np

    from skasim_planner.estimate import estimate_observation
    from skasim_planner.estimate.preview import render_sky_preview
    from skasim_planner.estimate.psf import compute_psf, grid_visibilities
    from skasim_planner.estimate.residuals import sidelobe_sampling
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    wl_name = WORKLOADS[wl_key]["name"]
    fov_deg = WORKLOADS[wl_key]["fov_deg"]
    print(f"\n=== Operations: {wl_name} ===", flush=True)
    run = make_run(wl_key)
    tag = "cont"
    results: list[dict[str, Any]] = []

    rec, uv = _time_op(
        op_id=f"{wl_key}.compute_uv_samples",
        workload=wl_key,
        group="core",
        label=f"{wl_name}: compute_uv_samples",
        fn=lambda _: compute_uv_samples(run),
        repeats=repeats_fast,
    )
    results.append(rec)

    rec, weights = _time_op(
        op_id=f"{wl_key}.compute_weights",
        workload=wl_key,
        group="core",
        label=f"{wl_name}: compute_weights",
        fn=lambda _: compute_weights(run, uv, tag),
        repeats=repeats_fast,
    )
    results.append(rec)

    rec, psf = _time_op(
        op_id=f"{wl_key}.compute_psf",
        workload=wl_key,
        group="core",
        label=f"{wl_name}: compute_psf",
        fn=lambda _: compute_psf(run, uv, weights),
        repeats=repeats_fast,
    )
    results.append(rec)

    rec, _ = _time_op(
        op_id=f"{wl_key}.estimate_observation",
        workload=wl_key,
        group="core",
        label=f"{wl_name}: estimate_observation",
        fn=lambda _: estimate_observation(run),
        repeats=repeats_fast,
    )
    results.append(rec)

    nt_sl, freqs_sl = sidelobe_sampling(run, 1280)
    cell_sl = float(np.deg2rad(fov_deg / 256.0))
    rec, _ = _time_op(
        op_id=f"{wl_key}.grid_visibilities_1280_cold",
        workload=wl_key,
        group="core",
        label=f"{wl_name}: grid_visibilities 1280² (cold)",
        fn=lambda _: grid_visibilities(
            run,
            weights,
            1280,
            cell_sl,
            "kaiser_bessel",
            False,
            clip=True,
            frequencies_mhz=freqs_sl,
            n_dumps=nt_sl,
            rescale_gain=True,
        ),
        repeats=repeats_heavy,
    )
    results.append(rec)

    cache_store: dict[Any, Any] = {}

    def grid_cache(key, builder):
        if key not in cache_store:
            cache_store[key] = builder()
        return cache_store[key]

    def clear_before(_idx: int) -> None:
        clear_preview_caches(cache_store)

    for sp in _preview_specs(quick, wl_key):
        view = sp["view"]
        size = sp["size"]
        zoom = sp["zoom"]
        warm = sp["warm"]
        res_flag = sp["residuals"]
        sm_flag = sp["smearing"]
        cal_flag = bool(
            extra_preview_kw.get("calibration") or extra_preview_kw.get("calibration_errors")
        )
        is_heavy = res_flag or cal_flag or (sm_flag and size >= 512)
        reps = repeats_heavy if is_heavy else repeats_fast
        group = "preview_advanced" if (res_flag or sm_flag) else "preview_plain"
        tags = []
        if res_flag:
            tags.append("resid")
        if sm_flag:
            tags.append("smear")
        if cal_flag:
            tags.append("cal")
        mode_str = "+".join(tags) if tags else "plain"
        cw_str = "warm pan" if warm else "cold"
        label = f"{wl_name}: {view} {size}px z={zoom:g} {mode_str} ({cw_str})"

        if warm:
            clear_preview_caches(cache_store)
            render_sky_preview(
                run,
                tag,
                psf,
                weights,
                1e-5,
                size=size,
                zoom=zoom,
                center_l_deg=0.05 if zoom > 1.0 else 0.0,
                view=view,
                residuals=res_flag,
                smearing=sm_flag,
                uv_grid_cache=grid_cache,
                **extra_preview_kw,
            )
            before_fn = None

            def run_preview(rep_idx: int, *, _sp=sp):
                return render_sky_preview(
                    run,
                    tag,
                    psf,
                    weights,
                    1e-5,
                    size=_sp["size"],
                    zoom=_sp["zoom"],
                    center_l_deg=0.09 + 0.005 * rep_idx,
                    view=_sp["view"],
                    residuals=_sp["residuals"],
                    smearing=_sp["smearing"],
                    uv_grid_cache=grid_cache,
                    **extra_preview_kw,
                )
        else:
            before_fn = clear_before

            def run_preview(_rep_idx: int, *, _sp=sp):
                return render_sky_preview(
                    run,
                    tag,
                    psf,
                    weights,
                    1e-5,
                    size=_sp["size"],
                    zoom=_sp["zoom"],
                    center_l_deg=0.05 if _sp["zoom"] > 1.0 else 0.0,
                    view=_sp["view"],
                    residuals=_sp["residuals"],
                    smearing=_sp["smearing"],
                    uv_grid_cache=grid_cache,
                    **extra_preview_kw,
                )

        rec, _ = _time_op(
            op_id=f"{wl_key}.preview.{sp['key']}",
            workload=wl_key,
            group=group,
            label=label,
            fn=run_preview,
            repeats=reps,
            before_each=before_fn,
        )
        results.append(rec)

    return results


def run_ops_mode(
    *,
    quick: bool,
    repeats_fast: int,
    repeats_heavy: int,
    calibration_errors: bool,
) -> list[dict[str, Any]]:
    from skasim_planner.estimate.preview import render_sky_preview

    cal_kwarg = _calibration_kwarg(render_sky_preview)
    extra_preview_kw: dict[str, Any] = {}
    if calibration_errors:
        if cal_kwarg == "calibration":
            from skasim_planner.estimate.calerrors import CalibrationErrors

            # Default gain errors: 2% amplitude, 5 deg phase, 60 s solution interval.
            extra_preview_kw["calibration"] = CalibrationErrors()
        elif cal_kwarg == "calibration_errors":
            extra_preview_kw["calibration_errors"] = True
        else:
            print(
                "Note: --calibration-errors requested, but render_sky_preview in this revision "
                "has no calibration-errors parameter; running without it.",
                flush=True,
            )

    results: list[dict[str, Any]] = []
    for wl_key in ("mid", "low"):
        results.extend(
            _run_workload_ops(
                wl_key,
                quick=quick,
                repeats_fast=repeats_fast,
                repeats_heavy=repeats_heavy,
                extra_preview_kw=extra_preview_kw,
            )
        )
    return results


# --------------------------------------------------------------------------------------------
# Mode 2, 3, 4: Isolated subprocess workers (threads, concurrency, memory)
# --------------------------------------------------------------------------------------------


def _worker_threads(quick: bool) -> dict[str, Any]:
    import numpy as np

    from skasim_planner.estimate.psf import compute_psf, grid_visibilities
    from skasim_planner.estimate.residuals import sidelobe_sampling
    from skasim_planner.estimate.smearing import compact_spectrum_anisotropic
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    try:
        from skasim_planner.estimate.fft import irfft2 as _irfft2
        from skasim_planner.estimate.fft import rfft2 as _rfft2
    except ImportError:
        _rfft2 = np.fft.rfft2
        _irfft2 = np.fft.irfft2

    run = make_run("mid")
    tag = "cont"
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, tag)

    reps = 1 if quick else 3

    # 1. compute_psf (512^2)
    _ = compute_psf(run, uv, weights)
    psf_s = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = compute_psf(run, uv, weights)
        psf_s.append((time.perf_counter() - t0) * 1000.0)

    # 2. 2560^2 rfft2 + irfft2 (uses shared threaded FFT helper when present)
    rng = np.random.default_rng(7)
    arr = rng.standard_normal((2560, 2560)).astype(np.float32)
    _ = _irfft2(_rfft2(arr), s=(2560, 2560))
    fft_s = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = _irfft2(_rfft2(arr), s=(2560, 2560))
        fft_s.append((time.perf_counter() - t0) * 1000.0)

    # 3. 2560^2 cgemm (compact_spectrum_anisotropic)
    x = rng.uniform(100, 2400, 48)
    y = rng.uniform(100, 2400, 48)
    fl = rng.uniform(0.01, 1.0, 48)
    maj = rng.uniform(0.5, 2.2, 48)
    mn = maj * rng.uniform(0.4, 0.9, 48)
    pa = rng.uniform(0, 180, 48)
    xbw = rng.uniform(-2.0, 2.0, 48)
    ybw = rng.uniform(-2.0, 2.0, 48)
    xt = rng.uniform(-1.0, 1.0, 48)
    yt = rng.uniform(-1.0, 1.0, 48)
    _ = compact_spectrum_anisotropic(2560, x, y, fl, maj, mn, pa, xbw, ybw, xt, yt)
    cgemm_s = []
    for _ in range(reps):
        t0 = time.perf_counter()
        _ = compact_spectrum_anisotropic(2560, x, y, fl, maj, mn, pa, xbw, ybw, xt, yt)
        cgemm_s.append((time.perf_counter() - t0) * 1000.0)

    # 4. 1280^2 cold sidelobe grid_visibilities
    nt_sl, freqs_sl = sidelobe_sampling(run, 1280)
    cell_sl = float(np.deg2rad(0.8 / 256.0))
    grid_s = []
    for _ in range(1 if quick else 2):
        t0 = time.perf_counter()
        _ = grid_visibilities(
            run,
            weights,
            1280,
            cell_sl,
            "kaiser_bessel",
            False,
            clip=True,
            frequencies_mhz=freqs_sl,
            n_dumps=nt_sl,
            rescale_gain=True,
        )
        grid_s.append((time.perf_counter() - t0) * 1000.0)

    return {
        "psf_ms": round(statistics.median(psf_s), 2),
        "fft2560_ms": round(statistics.median(fft_s), 2),
        "cgemm2560_ms": round(statistics.median(cgemm_s), 2),
        "uvgrid1280_ms": round(statistics.median(grid_s), 2),
        "peak_rss_mib": hwm_mib(),
    }


def _worker_concurrency(quick: bool) -> dict[str, Any]:
    from skasim_planner.estimate.preview import render_sky_preview
    from skasim_planner.estimate.psf import compute_psf
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    run = make_run("mid")
    tag = "cont"
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, tag)
    psf = compute_psf(run, uv, weights)

    cache: dict[Any, Any] = {}

    def gc_fn(k, b):
        if k not in cache:
            cache[k] = b()
        return cache[k]

    # Prime caches once
    render_sky_preview(
        run,
        tag,
        psf,
        weights,
        1e-5,
        size=512,
        zoom=2.0,
        view="restored",
        smearing=True,
        uv_grid_cache=gc_fn,
    )

    worker_counts = [1, 4] if quick else [1, 2, 4, 8, 12]
    n_tasks = 4 if quick else 12
    out: dict[str, Any] = {
        "blas_threads_per_worker": int(os.environ.get("OPENBLAS_NUM_THREADS", "2")),
        "workers": {},
    }
    for n_workers in worker_counts:
        offsets = [0.01 * i for i in range(n_tasks)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            list(
                ex.map(
                    lambda dl: render_sky_preview(
                        run,
                        tag,
                        psf,
                        weights,
                        1e-5,
                        size=512,
                        zoom=2.0,
                        center_l_deg=dl,
                        view="restored",
                        smearing=True,
                        uv_grid_cache=gc_fn,
                    ),
                    offsets,
                )
            )
        dt_s = time.perf_counter() - t0
        out["workers"][str(n_workers)] = {
            "n_tasks": n_tasks,
            "total_s": round(dt_s, 3),
            "renders_per_s": round(n_tasks / dt_s, 3),
        }
    out["peak_rss_mib"] = hwm_mib()
    return out


def _worker_memory(quick: bool) -> dict[str, Any]:
    mem: dict[str, Any] = {"startup_rss_mib": rss_mib()}

    from skasim_planner.api import routes as rt
    from skasim_planner.api.routes import _cached_preview_grid
    from skasim_planner.estimate import estimate_observation
    from skasim_planner.estimate.preview import render_sky_preview
    from skasim_planner.estimate.psf import compute_psf
    from skasim_planner.estimate.residuals import _LEVEL0_CACHE, _SPLIT_CACHE
    from skasim_planner.estimate.uv import compute_uv_samples
    from skasim_planner.estimate.weighting import compute_weights

    mem["after_imports_rss_mib"] = rss_mib()
    run = make_run("low")
    tag = "cont"
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, tag)
    psf = compute_psf(run, uv, weights)
    _ = estimate_observation(run)
    gc.collect()
    mem["after_std_estimate_rss_mib"] = rss_mib()

    def gc_mem(k, b):
        return _cached_preview_grid("low", k, b)

    render_sky_preview(
        run, tag, psf, weights, 1e-5, size=512, view="restored", uv_grid_cache=gc_mem
    )
    gc.collect()
    mem["after_std_preview_512_rss_mib"] = rss_mib()

    render_sky_preview(
        run,
        tag,
        psf,
        weights,
        1e-5,
        size=512,
        zoom=4.0,
        view="restored",
        smearing=True,
        uv_grid_cache=gc_mem,
    )
    gc.collect()
    mem["after_smearing_512_rss_mib"] = rss_mib()

    render_sky_preview(
        run,
        tag,
        psf,
        weights,
        1e-5,
        size=256,
        zoom=4.0,
        center_l_deg=0.05,
        view="restored",
        residuals=True,
        smearing=True,
        uv_grid_cache=gc_mem,
    )
    gc.collect()
    mem["after_resid_smear_256_rss_mib"] = rss_mib()

    if not quick:
        render_sky_preview(
            run,
            tag,
            psf,
            weights,
            1e-5,
            size=512,
            zoom=4.0,
            center_l_deg=0.05,
            view="restored",
            residuals=True,
            smearing=True,
            uv_grid_cache=gc_mem,
        )
        gc.collect()
        mem["after_resid_smear_512_rss_mib"] = rss_mib()

    mem["peak_hwm_mib"] = hwm_mib()
    mem["caches_mib"] = {
        "preview_grids": round(rt._PREVIEW_GRIDS_BYTES / 1024**2, 2),
        "preview_grids_cap": round(rt._PREVIEW_GRIDS_MAX_BYTES / 1024**2, 2),
        "split_cache": round(_SPLIT_CACHE.bytes / 1024**2, 2),
        "split_cache_cap": round(_SPLIT_CACHE.max_bytes / 1024**2, 2),
        "level0_cache": round(_LEVEL0_CACHE.bytes / 1024**2, 2),
        "level0_cache_cap": round(_LEVEL0_CACHE.max_bytes / 1024**2, 2),
    }
    return mem


def _run_subprocess_worker(mode: str, *, threads: int, quick: bool) -> dict[str, Any]:
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["SKASIM_FFT_THREADS"] = str(threads)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker", mode]
    if quick:
        cmd.append("--quick")
    out = subprocess.check_output(cmd, env=env, text=True)
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise RuntimeError(f"Worker {mode} produced no JSON output:\n{out}")


def run_thread_scaling_mode(*, quick: bool) -> dict[str, Any]:
    max_cpus = os.cpu_count() or 1
    candidates = (1, 4, 8) if quick else (1, 2, 4, 8, 16, 24)
    counts = [t for t in candidates if t <= max_cpus]
    if not counts:
        counts = [1]
    print(f"\n=== Thread scaling ({counts}) ===", flush=True)
    out: dict[str, Any] = {}
    for nt in counts:
        print(f"  threads={nt:2d} ...", end=" ", flush=True)
        res = _run_subprocess_worker("threads", threads=nt, quick=quick)
        out[str(nt)] = res
        print(
            f"psf={res['psf_ms']:.1f}ms fft2560={res['fft2560_ms']:.1f}ms "
            f"cgemm2560={res['cgemm2560_ms']:.1f}ms grid1280={res['uvgrid1280_ms']:.1f}ms",
            flush=True,
        )
    return out


# --------------------------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the skasim-planner benchmark suite.")
    p.add_argument(
        "--quick",
        action="store_true",
        help="Run a 1-2 minute smoke subset (N=1 repeats, compact matrix).",
    )
    p.add_argument(
        "--modes",
        default=",".join(ALL_MODES),
        help=f"Comma-separated modes to run (choices: {','.join(ALL_MODES)}).",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Set OPENBLAS/OMP/MKL/FFT thread count for the ops phase (default: keep env or 4).",
    )
    p.add_argument(
        "--repeats-fast",
        type=int,
        default=None,
        help="Repeats for fast operations (default: 5 full, 1 quick).",
    )
    p.add_argument(
        "--repeats-heavy",
        type=int,
        default=None,
        help="Repeats for heavy cold/advanced operations (default: 3 full, 1 quick).",
    )
    p.add_argument(
        "--calibration-errors",
        action="store_true",
        help="Enable calibration-errors preview hook if supported by the tested revision.",
    )
    p.add_argument("--label", default=None, help="Human-readable label for plots (e.g. 'base').")
    p.add_argument(
        "--git-commit",
        default=None,
        help=(
            "Override recorded git commit SHA (useful for git archive runs; "
            "also read from SKASIM_BENCH_COMMIT)."
        ),
    )
    p.add_argument("--output", type=Path, default=None, help="Path to write JSON results.")
    p.add_argument(
        "--latest",
        action="store_true",
        help="Write results to benchmarks/results/latest/results.json.",
    )
    p.add_argument(
        "--_worker",
        choices=("threads", "concurrency", "memory"),
        default=None,
        help=argparse.SUPPRESS,
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args._worker is not None:
        if args._worker == "threads":
            payload = _worker_threads(args.quick)
        elif args._worker == "concurrency":
            payload = _worker_concurrency(args.quick)
        else:
            payload = _worker_memory(args.quick)
        print(json.dumps(payload))
        return 0

    # Configure thread env BEFORE importing numpy in the main process.
    if args.threads is not None:
        if args.threads < 1:
            raise SystemExit("--threads must be >= 1")
        for var in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "SKASIM_FFT_THREADS",
        ):
            os.environ[var] = str(args.threads)
    elif not any(
        os.environ.get(v) for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    ):
        default_t = str(max(1, min(4, os.cpu_count() or 1)))
        os.environ["OPENBLAS_NUM_THREADS"] = default_t
        os.environ["OMP_NUM_THREADS"] = default_t
        os.environ["MKL_NUM_THREADS"] = default_t

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    unknown = [m for m in modes if m not in ALL_MODES]
    if unknown:
        raise SystemExit(f"Unknown mode(s): {', '.join(unknown)}. Valid: {', '.join(ALL_MODES)}")

    repeats_fast = args.repeats_fast if args.repeats_fast is not None else (1 if args.quick else 5)
    repeats_heavy = (
        args.repeats_heavy if args.repeats_heavy is not None else (1 if args.quick else 3)
    )

    t_suite_start = time.perf_counter()
    meta = _collect_metadata(
        label=args.label,
        quick=args.quick,
        modes=modes,
        calibration_errors=args.calibration_errors,
        git_commit_override=args.git_commit,
    )
    print(
        f"skasim-planner benchmark | label={meta['label']} | quick={args.quick} | "
        f"pkg={meta['skasim_planner_file']} | threads={meta['thread_env']}",
        flush=True,
    )

    payload: dict[str, Any] = {
        "metadata": meta,
        "operations": [],
        "thread_scaling": {},
        "concurrency": {},
        "memory": {},
    }

    if "ops" in modes:
        payload["operations"] = run_ops_mode(
            quick=args.quick,
            repeats_fast=repeats_fast,
            repeats_heavy=repeats_heavy,
            calibration_errors=args.calibration_errors,
        )
    if "threads" in modes:
        payload["thread_scaling"] = run_thread_scaling_mode(quick=args.quick)
    if "concurrency" in modes:
        print("\n=== Concurrency (OPENBLAS_NUM_THREADS=2) ===", flush=True)
        payload["concurrency"] = _run_subprocess_worker("concurrency", threads=2, quick=args.quick)
        for wk, info in payload["concurrency"].get("workers", {}).items():
            rps, tot = info["renders_per_s"], info["total_s"]
            print(f"  workers={wk:>2s}: {rps:.2f} renders/s ({tot:.2f} s)", flush=True)
    if "memory" in modes:
        print("\n=== Memory progression (SKA-LOW AA*) ===", flush=True)
        payload["memory"] = _run_subprocess_worker("memory", threads=4, quick=args.quick)
        print(f"  peak VmHWM: {payload['memory'].get('peak_hwm_mib')} MiB", flush=True)

    payload["metadata"]["suite_duration_s"] = round(time.perf_counter() - t_suite_start, 2)

    if args.output is not None:
        out_path = args.output
    elif args.latest:
        out_path = DEFAULT_RESULTS_DIR / "latest" / "results.json"
    else:
        stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%d_%H%M%S")
        short = meta.get("git_commit_short") or "nogit"
        out_path = DEFAULT_RESULTS_DIR / f"{stamp}_{short}" / "results.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSaved benchmark JSON ({payload['metadata']['suite_duration_s']:.1f} s): {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
