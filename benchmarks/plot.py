#!/usr/bin/env python3
"""Generate standard benchmark figures from one or more JSON files produced by benchmarks/run.py.

Produces (when the corresponding sections are present):
  - time_per_operation.png  : median time per operation (+ min-max range when N > 1)
  - commit_speedup.png      : before vs after latency & speed-up multiplier (when >= 2 JSONs)
  - thread_scaling.png      : intra-op thread scaling + multi-request concurrency throughput
  - memory.png              : process VmRSS progression, peak VmHWM, and LRU cache footprint

Requires matplotlib (optional `[bench]` dependency).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:
    print(
        f"Error: benchmarks/plot.py requires matplotlib ({exc}). "
        "Install with `pip install -e '.[bench]'` or use an interpreter with matplotlib.",
        file=sys.stderr,
    )
    raise SystemExit(2) from exc

# Colour-blind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_ORANGE = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#222222"


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fbfcfe",
        }
    )


def _meta_subtitle(meta: dict[str, Any]) -> str:
    cpu = meta.get("cpu_model", "CPU")
    cores = meta.get("cpu_cores_logical", "?")
    np_ver = meta.get("numpy_version", "?")
    thr = (meta.get("thread_env") or {}).get("OPENBLAS_NUM_THREADS") or "default"
    q_tag = " [QUICK SMOKE RUN]" if meta.get("quick") else ""
    return f"{cpu} ({cores} logical cores) | NumPy {np_ver} | OPENBLAS_NUM_THREADS={thr}{q_tag}"


def plot_time_per_operation(data: dict[str, Any], out_dir: Path) -> Path | None:
    ops = data.get("operations") or []
    if not ops:
        return None

    fast_ops = [o for o in ops if o.get("group") in ("core", "preview_plain")]
    adv_ops = [o for o in ops if o.get("group") == "preview_advanced"]

    panels = [
        p
        for p in (
            ("Core Estimation & Plain Previews", fast_ops, False),
            ("Advanced Previews (Residuals & Smearing)", adv_ops, True),
        )
        if p[1]
    ]
    n_panels = len(panels)
    heights = [max(3.2, 0.34 * len(p[1]) + 1.2) for p in panels]
    fig, axes = plt.subplots(
        n_panels,
        1,
        figsize=(12.2, sum(heights) + 1.2),
        dpi=200,
        gridspec_kw={"height_ratios": heights} if n_panels > 1 else None,
    )
    if n_panels == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.36, right=0.93, top=0.90, bottom=0.07, hspace=0.34)
    meta = data.get("metadata", {})
    fig.suptitle(
        f"Time per Operation — {meta.get('label', 'run')}\n{_meta_subtitle(meta)}",
        fontsize=11.5,
        fontweight="bold",
        y=0.97,
    )

    for ax, (title, items, use_seconds) in zip(axes, panels, strict=True):
        labels = [it["label"] for it in items][::-1]
        scale = 1e-3 if use_seconds else 1.0
        med = np.array([it["median_ms"] * scale for it in items][::-1])
        lo = np.array([it["min_ms"] * scale for it in items][::-1])
        hi = np.array([it["max_ms"] * scale for it in items][::-1])
        colors = [C_BLUE if it.get("workload") == "mid" else C_GREEN for it in items][::-1]
        y = np.arange(len(labels))

        ax.barh(y, med, height=0.64, color=colors, alpha=0.9)
        if any(it.get("n", 1) > 1 for it in items):
            xerr = np.vstack([np.maximum(0.0, med - lo), np.maximum(0.0, hi - med)])
            ax.errorbar(med, y, xerr=xerr, fmt="none", ecolor=C_DARK, elinewidth=1.1, capsize=2.5)

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.set_title(title)
        if use_seconds:
            ax.set_xscale("log")
            ax.set_xlabel("Median wall-clock time (s, log scale — lower is faster)")
            xmax = float(np.max(hi)) * 2.1
            ax.set_xlim(max(0.02, float(np.min(lo)) * 0.6), xmax)
            for yi, v in zip(y, med, strict=True):
                txt = f" {v:.2f} s" if v < 10 else f" {v:.1f} s"
                ax.text(v * 1.08, yi, txt, va="center", fontsize=8.3, color=C_DARK)
        else:
            ax.set_xlabel("Median wall-clock time (ms, linear scale — lower is faster)")
            xmax = float(np.max(hi)) * 1.24
            ax.set_xlim(0.0, xmax)
            for yi, v in zip(y, med, strict=True):
                ax.text(
                    v + xmax * 0.012, yi, f"{v:.1f} ms", va="center", fontsize=8.3, color=C_DARK
                )

        # Compact legend for MID vs LOW colours
        from matplotlib.patches import Patch

        handles = [
            Patch(facecolor=C_BLUE, label="SKA-MID AA*"),
            Patch(facecolor=C_GREEN, label="SKA-LOW AA*"),
        ]
        ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=8.4)

    out_path = out_dir / "time_per_operation.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_commit_speedup(base: dict[str, Any], after: dict[str, Any], out_dir: Path) -> Path | None:
    base_ops = {o["id"]: o for o in base.get("operations") or []}
    after_ops = [o for o in (after.get("operations") or []) if o["id"] in base_ops]
    if not after_ops:
        return None

    labels = [o["label"] for o in after_ops][::-1]
    t_base = np.array([base_ops[o["id"]]["median_ms"] for o in after_ops][::-1])
    t_after = np.array([o["median_ms"] for o in after_ops][::-1])
    speedup = t_base / np.maximum(t_after, 1e-9)

    fig_h = max(4.8, 0.36 * len(labels) + 1.8)
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.4, fig_h),
        dpi=200,
        gridspec_kw={"width_ratios": [1.55, 1.0]},
        sharey=True,
    )
    fig.subplots_adjust(left=0.31, right=0.95, top=0.86, bottom=0.10, wspace=0.12)

    base_lbl = base.get("metadata", {}).get("label", "base")
    after_lbl = after.get("metadata", {}).get("label", "after")
    sub = _meta_subtitle(after.get("metadata", {}))
    fig.suptitle(
        f"Commit-vs-Commit Comparison: {base_lbl} → {after_lbl}\n{sub}",
        fontsize=11.5,
        fontweight="bold",
        y=0.96,
    )

    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(
        y + h / 2, t_base, height=h, color=C_VERMILION, alpha=0.88, label=f"Before: {base_lbl}"
    )
    ax1.barh(y - h / 2, t_after, height=h, color=C_GREEN, alpha=0.92, label=f"After: {after_lbl}")
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.set_xlabel("Median wall-clock time (ms, log scale — lower is faster)")
    ax1.set_title("A. Wall-Clock Latency")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.6)

    bar_colors = [
        C_GREEN if sp >= 1.05 else (C_VERMILION if sp <= 0.95 else C_SKY) for sp in speedup
    ]
    ax2.axvline(1.0, color=C_DARK, lw=1.2, ls="--")
    ax2.barh(y, speedup, height=0.62, color=bar_colors, alpha=0.9)
    xmax = max(1.6, float(np.max(speedup)) * 1.28)
    ax2.set_xlim(0.0, xmax)
    ax2.set_xlabel("Speed-up ratio (before / after — higher is faster)")
    ax2.set_title("B. Speed-up Factor")
    for yi, sp, ta in zip(y, speedup, t_after, strict=True):
        t_str = f"{ta / 1000:.2f}s" if ta >= 1000 else f"{ta:.0f}ms"
        ax2.text(
            sp + xmax * 0.015,
            yi,
            f"{sp:.2f}× ({t_str})",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=C_DARK,
        )

    out_path = out_dir / "commit_speedup.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_thread_scaling(data: dict[str, Any], out_dir: Path) -> Path | None:
    ts = data.get("thread_scaling") or {}
    conc = (data.get("concurrency") or {}).get("workers") or {}
    if not ts and not conc:
        return None

    ncols = int(bool(ts)) + int(bool(conc))
    fig, axes = plt.subplots(1, ncols, figsize=(7.2 * ncols, 5.4), dpi=200)
    if ncols == 1:
        axes = [axes]
    fig.subplots_adjust(left=0.09, right=0.96, top=0.81, bottom=0.14, wspace=0.28)
    meta = data.get("metadata", {})
    sub = _meta_subtitle(meta)
    fig.suptitle(
        f"CPU Thread Scaling & Multi-Request Concurrency — {meta.get('label', 'run')}\n{sub}",
        fontsize=11.3,
        fontweight="bold",
        y=0.95,
    )

    ax_idx = 0
    if ts:
        ax = axes[ax_idx]
        ax_idx += 1
        t_keys = sorted(int(k) for k in ts)
        series = [
            ("uvgrid1280_ms", "s-", C_VERMILION, "UV sidelobe gridding (1280²)"),
            ("cgemm2560_ms", "o-", C_GREEN, "Smearing cgemm (2560²)"),
            ("psf_ms", "d-", C_BLUE, "compute_psf (512²)"),
            ("fft2560_ms", "^--", C_PURPLE, "2D rfft2 + irfft2 (2560²)"),
        ]
        for field, fmt, color, lbl in series:
            vals = [ts[str(k)][field] for k in t_keys]
            ax.plot(t_keys, vals, fmt, lw=2.1, markersize=6, color=color, label=lbl)
        ax.set_xscale("log", base=2)
        ax.set_xticks(t_keys)
        ax.set_xticklabels([str(k) for k in t_keys])
        ax.set_xlabel("Thread limit (OPENBLAS / OMP / FFT threads)")
        ax.set_ylabel("Median latency (ms — lower is faster)")
        ax.set_title("A. Intra-Operation Thread Scaling")
        ax.set_ylim(bottom=0.0)
        ax.legend(loc="best", frameon=True, fontsize=8.3)

    if conc:
        ax = axes[ax_idx]
        w_keys = sorted(int(k) for k in conc)
        rps = [conc[str(k)]["renders_per_s"] for k in w_keys]
        ideal = [rps[0] * (w / w_keys[0]) for w in w_keys]
        ax.plot(w_keys, ideal, ":", color="#777777", lw=1.5, label="Ideal linear scaling")
        ax.plot(
            w_keys, rps, "o-", lw=2.3, markersize=7, color=C_GREEN, label="Measured (512px smeared)"
        )
        for wk, val in zip(w_keys, rps, strict=True):
            ax.text(
                wk,
                val + max(rps) * 0.04,
                f"{val:.2f}/s",
                ha="center",
                fontsize=8.4,
                fontweight="bold",
            )
        ax.set_xticks(w_keys)
        blas_t = (data.get("concurrency") or {}).get("blas_threads_per_worker", 2)
        ax.set_xlabel(f"Concurrent worker threads ({blas_t} BLAS threads/worker)")
        ax.set_ylabel("Throughput (renders / second — higher is faster)")
        ax.set_ylim(0.0, max(max(rps), max(ideal) * 0.4) * 1.25)
        ax.set_title("B. Multi-Request Concurrency")
        ax.legend(loc="best", frameon=True, fontsize=8.4)

    out_path = out_dir / "thread_scaling.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_memory(data: dict[str, Any], out_dir: Path) -> Path | None:
    mem = data.get("memory") or {}
    if not mem:
        return None

    stage_defs = [
        ("startup_rss_mib", "Python\nStartup", C_SKY),
        ("after_imports_rss_mib", "After\nImports", C_SKY),
        ("after_std_estimate_rss_mib", "Std Est.\n(LOW 4h)", C_BLUE),
        ("after_std_preview_512_rss_mib", "Std Prev.\n512px", C_BLUE),
        ("after_smearing_512_rss_mib", "Smearing\n512px", C_GREEN),
        ("after_resid_smear_256_rss_mib", "Resid+Sm.\n256px", C_PURPLE),
        ("after_resid_smear_512_rss_mib", "Resid+Sm.\n512px", C_PURPLE),
        ("peak_hwm_mib", "Peak\nVmHWM", C_VERMILION),
    ]
    present = [(lbl, mem[k], col) for k, lbl, col in stage_defs if mem.get(k) is not None]
    if not present:
        return None

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.96, top=0.81, bottom=0.16)
    meta = data.get("metadata", {})
    fig.suptitle(
        f"Memory Footprint (SKA-LOW AA*) — {meta.get('label', 'run')}\n{_meta_subtitle(meta)}",
        fontsize=11.3,
        fontweight="bold",
        y=0.95,
    )

    x = np.arange(len(present))
    vals = [p[1] for p in present]
    colors = [p[2] for p in present]
    ax.bar(x, vals, width=0.58, color=colors, alpha=0.9)
    for xi, v in zip(x, vals, strict=True):
        ax.text(
            xi,
            v + max(vals) * 0.02,
            f"{v:.0f}\nMiB",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([p[0] for p in present], fontsize=8.5)
    ax.set_ylabel("Process Resident Memory (MiB)")
    ax.set_ylim(0.0, max(vals) * 1.24)
    ax.set_title("Resident Set Size (VmRSS) Progression & Peak VmHWM")

    caches = mem.get("caches_mib") or {}
    if caches:
        pg, pg_cap = caches.get("preview_grids", 0), caches.get("preview_grids_cap", 0)
        sc, sc_cap = caches.get("split_cache", 0), caches.get("split_cache_cap", 0)
        l0, l0_cap = caches.get("level0_cache", 0), caches.get("level0_cache_cap", 0)
        note = (
            "In-process LRU caches (used / cap):\n"
            f"• _PREVIEW_GRIDS: {pg:.1f} / {pg_cap:.0f} MiB\n"
            f"• _SPLIT_CACHE:   {sc:.1f} / {sc_cap:.0f} MiB\n"
            f"• _LEVEL0_CACHE:  {l0:.1f} / {l0_cap:.0f} MiB"
        )
        ax.text(
            0.02,
            0.96,
            note,
            transform=ax.transAxes,
            va="top",
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.38", "fc": "#fff9f5", "ec": C_VERMILION, "alpha": 0.94},
        )

    out_path = out_dir / "memory.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot skasim-planner benchmark results from one or more JSON files."
    )
    parser.add_argument(
        "json_files",
        nargs="+",
        type=Path,
        help="One JSON file (single run) or two JSON files (base then after for comparison).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for PNG figures (default: parent directory of the last JSON file).",
    )
    args = parser.parse_args(argv)

    datasets = [json.loads(p.read_text(encoding="utf-8")) for p in args.json_files]
    out_dir = args.out_dir if args.out_dir is not None else args.json_files[-1].resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    _configure_style()
    primary = datasets[-1]
    written: list[Path] = []
    for path in (
        plot_time_per_operation(primary, out_dir),
        plot_commit_speedup(datasets[0], datasets[-1], out_dir) if len(datasets) >= 2 else None,
        plot_thread_scaling(primary, out_dir),
        plot_memory(primary, out_dir),
    ):
        if path is not None:
            written.append(path)
            print(f"Wrote {path}")
    if not written:
        print("No plottable sections found in input JSON(s).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
