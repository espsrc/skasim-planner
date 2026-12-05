"""Regenerate deterministic byte-parity fixtures from archived base commits.

Extracts each base commit's ``src/`` tree with ``git archive`` into a temporary
directory and runs the fixture generator in an isolated child Python process
with the pinned BLAS thread count, never importing the working-tree package.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "tests" / "data"

BLAS_THREAD_ENV_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
PINNED_BLAS_THREADS = 1

CALERRORS_COMMIT = "40f6eff4b930431b662780f36faa1f83b57b3c74"
CALERRORS_FIXTURE = DATA_DIR / "calerrors_parity.json"

INTEGRATION_COMMIT = "40f6eff4b930431b662780f36faa1f83b57b3c74"
INTEGRATION_FIXTURE = DATA_DIR / "primary_beam_phase2_parity.json"

_COMMON_CHILD_PREAMBLE = """
import hashlib
import itertools
import json
import sys
from pathlib import Path

extracted_src = Path(sys.argv[1]).resolve()
repo_src = Path(sys.argv[2]).resolve()
blas_threads = int(sys.argv[3])
base_commit = sys.argv[4]

import numpy as np
import skasim_planner


def _verify_archived_imports() -> None:
    for name, mod in list(sys.modules.items()):
        if name == "skasim_planner" or name.startswith("skasim_planner."):
            mod_file = getattr(mod, "__file__", None)
            if mod_file is None:
                continue
            resolved = Path(mod_file).resolve()
            if not resolved.is_relative_to(extracted_src) or resolved.is_relative_to(repo_src):
                raise RuntimeError(
                    f"Module {name} imported from {resolved}, expected under {extracted_src}"
                )


def _blas_runtime_core():
    # OpenBLAS kernel selected at run time (DYNAMIC_ARCH), or None if not OpenBLAS.
    import ctypes

    paths = []
    try:
        with open("/proc/self/maps", encoding="utf-8") as fh:
            for line in fh:
                path = line.split()[-1] if line.strip() else ""
                if "openblas" in path.lower() and path not in paths:
                    paths.append(path)
    except OSError:
        pass
    libs = Path(np.__file__).resolve().parent.parent / "numpy.libs"
    paths += [str(p) for p in sorted(libs.glob("*openblas*")) if str(p) not in paths]
    for path in paths:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for sym in (
            "scipy_openblas_get_corename64_",
            "scipy_openblas_get_corename",
            "openblas_get_corename64_",
            "openblas_get_corename",
        ):
            fn = getattr(lib, sym, None)
            if fn is not None:
                fn.restype = ctypes.c_char_p
                name = fn()
                return name.decode() if name else None
    return None


def _parity_fingerprint() -> dict:
    cfg = np.show_config(mode="dicts")
    blas = cfg.get("Build Dependencies", {}).get("blas", {})
    openblas_config = blas.get("openblas configuration")
    if not openblas_config:
        name = blas.get("name", "unknown")
        version = blas.get("version", "unknown")
        openblas_config = f"{name} {version}"
    return {
        "numpy_version": np.__version__,
        "openblas_configuration": openblas_config,
        "blas_runtime_core": _blas_runtime_core(),
        "simd_found": sorted(cfg.get("SIMD Extensions", {}).get("found", [])),
        "blas_threads": blas_threads,
    }
"""

_CALERRORS_CHILD = (
    _COMMON_CHILD_PREAMBLE
    + """
from dataclasses import replace

from skasim_planner.estimate.preview import render_sky_preview
from skasim_planner.estimate.psf import compute_psf
from skasim_planner.estimate.uv import compute_uv_samples
from skasim_planner.estimate.weighting import compute_weights
from skasim_planner.models import build_inline_catalogue
from skasim_planner.registry import filter_array
from skasim_planner.skasim_adapter import resolve_run

_verify_archived_imports()

cfg = dict(
    telescope="SKA-MID-AAstar",
    center="10h -30d",
    observation=dict(
        frequency_mhz=1393.24,
        bandwidth_mhz=25,
        n_channels=500,
        observation_time_s=600,
    ),
    noise_injection=dict(enabled=True, sefd_file="injected.json"),
    imaging=[
        dict(
            tag="cont",
            imager="wsclean",
            robust=0,
            pixels=8192,
            fov_deg=0.7,
            wsclean_command="wsclean",
        )
    ],
)
run = resolve_run(cfg)
keep = np.sort(np.random.default_rng(3).choice(run.array.n_stations, 32, replace=False))
flagged = tuple(np.setdiff1d(np.arange(run.array.n_stations), keep))
array = filter_array(run.array, flagged)
sefd = run.sefd.model_copy(update={"value": np.asarray(run.sefd.value)[keep]})
run = replace(run, array=array, sefd=sefd)
uv = compute_uv_samples(run)
weights = compute_weights(run, uv, "cont")
psf = compute_psf(run, uv, weights)

sky = [
    build_inline_catalogue(
        [
            dict(flux_jy=1.0, spectral_index=0, east_offset_arcsec=180.0, north_offset_arcsec=90.0),
            dict(
                flux_jy=0.25,
                spectral_index=0,
                east_offset_arcsec=1900.0,
                north_offset_arcsec=100.0,
            ),
        ],
        150,
        -30,
        "test",
    )
]

hashes = {}
for zoom, view, smearing, residuals in itertools.product(
    (1, 4), ("model", "apparent", "restored", "dirty"), (False, True), (False, True)
):
    preview = render_sky_preview(
        replace(run, beam_model="skasim"),
        "cont",
        psf,
        weights,
        4.66e-6,
        size=64,
        zoom=zoom,
        models=sky,
        view=view,
        noise=True,
        seed=4,
        smearing=smearing,
        residuals=residuals,
    )
    key = f"z{zoom}-{view}-sm{int(smearing)}-res{int(residuals)}"
    hashes[key] = {
        "sha256": hashlib.sha256(preview.image.tobytes()).hexdigest(),
        "sigma_jy": float(preview.sigma_jy),
        "expected_sigma_jy": float(preview.expected_sigma_jy),
    }

_verify_archived_imports()
payload = {
    "base_commit": base_commit,
    "environment": _parity_fingerprint(),
    "hashes": hashes,
}
print(json.dumps(payload, indent=2, sort_keys=True))
"""
)

_INTEGRATION_CHILD = (
    _COMMON_CHILD_PREAMBLE
    + """
from dataclasses import asdict

from skasim_planner.estimate import estimate_observation
from skasim_planner.estimate.calerrors import CalibrationErrors
from skasim_planner.estimate.preview import render_sky_preview, render_sky_preview_fits
from skasim_planner.estimate.projection import lm_to_radec
from skasim_planner.estimate.psf import compute_psf
from skasim_planner.estimate.uv import compute_uv_samples
from skasim_planner.estimate.weighting import compute_weights
from skasim_planner.models import demo_frii
from skasim_planner.models.schemas import InlineSourceInput, build_inline_catalogue
from skasim_planner.skasim_adapter import export_skasim_config, resolve_run

_verify_archived_imports()

LEGACY_ESTIMATE_FIELDS = (
    "tag maj_arcsec min_arcsec pa_deg max_sidelobe weighting_factor natural_rms_jy "
    "continuum_rms_jy channel_rms_jy brightness_temp_k pb_fwhm_deg las_arcsec shadow_fraction "
    "ms_size_bytes n_timesteps density_timesteps psf_timesteps super_weight dropped_fraction "
    "track smearing detectability checks sensitivity_provenance provenance"
).split()


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _estimate_hash(est) -> str:
    fields = asdict(est)
    legacy = {key: fields[key] for key in LEGACY_ESTIMATE_FIELDS}
    return _hash(
        json.dumps(
            legacy,
            sort_keys=True,
            default=lambda obj: (
                obj.tolist() if isinstance(obj, (np.ndarray, np.generic)) else obj.model_dump()
            ),
        ).encode()
    )


def _catalogue(f_hz: float, offsets):
    sources = []
    for east, north, flux in offsets:
        ra, dec = lm_to_radec(east, north, 150.0, -30.0)
        sources.append(
            InlineSourceInput(
                ra_deg=float(ra),
                dec_deg=float(dec),
                flux_jy=flux,
                reference_frequency_hz=f_hz,
                spectral_index=0.0,
            )
        )
    return build_inline_catalogue(sources, 150.0, -30.0, "Off-axis points")


def _parity_hashes(low: bool, cube: bool) -> dict[str, str]:
    freq = 200.0 if low else 1393.24
    fov = 2.4 if low else 0.6
    config = dict(
        telescope=f"SKA-{'LOW' if low else 'MID'}-AA0.5",
        center="10h -30d",
        observation=dict(
            frequency_mhz=freq,
            bandwidth_mhz=20,
            n_channels=3,
            observation_time_s=32,
        ),
        noise_injection=dict(enabled=True, eta_c=0.88, sefd_file="injected.json"),
        imaging=[
            dict(
                tag="test",
                imager="wsclean",
                pixels=512,
                fov_deg=fov,
                robust=0,
                clean_iterations=100,
                spectral_mode="cube" if cube else "continuum",
            )
        ],
    )
    sky = _catalogue(freq * 1e6, [(fov * 0.22, fov * 0.08, 0.3), (fov * 0.57, 0, 0.05)])
    run = resolve_run(config, models=[sky, demo_frii()], beam_model="skasim")
    uv = compute_uv_samples(run)
    weights = compute_weights(run, uv, "test")
    psf = compute_psf(run, uv, weights)
    est = estimate_observation(run, precomputed=(uv, weights, psf))
    args = run, "test", psf, weights, est.continuum_rms_jy
    hashes = {"estimate": _estimate_hash(est), "config": _hash(export_skasim_config(run).encode())}
    options = itertools.product(
        ("restored", "dirty"), (False, True), (False, True), (1, 4, 16), (False, True)
    )
    for view, residuals, smearing, zoom, cal_on in options:
        kw = dict(size=64, view=view, residuals=residuals, smearing=smearing, zoom=zoom)
        key = f"{view}/{int(residuals)}/{int(smearing)}/{zoom}/{int(cal_on)}"
        preview = render_sky_preview(
            *args,
            **kw,
            channel=1 if cube else None,
            channel_rms_jy=est.channel_rms_jy,
            calibration=CalibrationErrors() if cal_on else None,
        )
        hashes[f"preview/{key}"] = _hash(preview.image.tobytes())
        if not cal_on and zoom in (1, 4):
            fits_bytes, _, _ = render_sky_preview_fits(*args, **kw)
            hashes[f"fits/{key}"] = _hash(fits_bytes)
    return hashes


results = {
    f"{'low' if low else 'mid'}_{'cube' if cube else 'continuum'}": _parity_hashes(low, cube)
    for low, cube in itertools.product((False, True), repeat=2)
}

_verify_archived_imports()
payload = {
    "base_commit": base_commit,
    "environment": _parity_fingerprint(),
    "hashes": results,
}
print(json.dumps(payload, indent=2, sort_keys=True))
"""
)


def _extract_src(commit: str, dest: Path, repo_root: Path = REPO_ROOT) -> Path:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "archive", "--format=tar", commit, "src"],
        capture_output=True,
        check=True,
    )
    with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as archive:
        archive.extractall(dest, filter="data")
    extracted_src = dest / "src"
    if not (extracted_src / "skasim_planner").is_dir():
        raise RuntimeError(f"Expected skasim_planner package in archive of {commit}")
    return extracted_src


def _run_generator(
    commit: str,
    child_code: str,
    *,
    blas_threads: int = PINNED_BLAS_THREADS,
    repo_root: Path = REPO_ROOT,
) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"skasim_parity_{commit}_") as tmp:
        tmp_path = Path(tmp)
        extracted_src = _extract_src(commit, tmp_path, repo_root=repo_root)
        env = {
            k: v for k, v in os.environ.items() if k not in (*BLAS_THREAD_ENV_VARS, "PYTHONPATH")
        }
        env["PYTHONPATH"] = str(extracted_src)
        for var in BLAS_THREAD_ENV_VARS:
            env[var] = str(blas_threads)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                child_code,
                str(extracted_src),
                str(repo_root / "src"),
                str(blas_threads),
                commit,
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Parity generator for {commit} failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(proc.stdout)


def regenerate_all(*, blas_threads: int = PINNED_BLAS_THREADS) -> tuple[dict, dict]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cal = _run_generator(CALERRORS_COMMIT, _CALERRORS_CHILD, blas_threads=blas_threads)
    CALERRORS_FIXTURE.write_text(json.dumps(cal, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    integ = _run_generator(INTEGRATION_COMMIT, _INTEGRATION_CHILD, blas_threads=blas_threads)
    INTEGRATION_FIXTURE.write_text(
        json.dumps(integ, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return cal, integ


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate byte-parity fixtures from base commits under pinned BLAS threads."
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=PINNED_BLAS_THREADS,
        help=(
            f"BLAS thread count to pin (default: {PINNED_BLAS_THREADS}, "
            "matching tests/conftest.py)."
        ),
    )
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be >= 1")
    cal, integ = regenerate_all(blas_threads=args.threads)
    cal_count = len(cal["hashes"])
    integ_count = sum(len(group) for group in integ["hashes"].values())
    env = cal["environment"]
    print(
        f"Regenerated {CALERRORS_FIXTURE.relative_to(REPO_ROOT)} ({cal_count} entries) and "
        f"{INTEGRATION_FIXTURE.relative_to(REPO_ROOT)} ({integ_count} hashes across "
        f"{len(integ['hashes'])} groups) for numpy {env['numpy_version']}, "
        f"blas_threads={env['blas_threads']} ({env['openblas_configuration']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
