"""CLI smoke and parity tests for skasim-planner."""

from __future__ import annotations

import json
import subprocess
import sys

from skasim_planner.cli import main


def _write_sample_config(tmp_path) -> str:
    cfg = {
        "telescope": "SKA-MID-AAstar",
        "telescope_version": "ska-ost-array-config-2.3.1",
        "center": "10h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 1393.24,
            "bandwidth_mhz": 25.0,
            "channel_width_mhz": 0.05,
            "observation_time_s": 1800,
        },
        "noise_injection": {
            "enabled": True,
            "sefd_file": "data/sefd/ska-mid-aastar-band2-sefd.json",
            "eta_c": 0.88,
        },
        "imaging": [
            {
                "tag": "cont",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.7,
                "pixels": 8192,
                "robust": 0.0,
            }
        ],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return str(path)


def test_cli_version():
    proc = subprocess.run(
        [sys.executable, "-m", "skasim_planner.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "0.1.0" in proc.stdout


def test_cli_validate_and_estimate(tmp_path, capsys):
    cfg_path = _write_sample_config(tmp_path)

    rc = main(["validate", cfg_path, "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["telescope"] == "SKA-MID-AAstar"

    rc = main(["estimate", cfg_path, "--json"])
    assert rc == 0
    est = json.loads(capsys.readouterr().out)
    assert est["kpis"]["continuum_rms_jy"]["value"] > 0
    assert est["kpis"]["psf"]["maj_arcsec"] > 0

    rc = main(["estimate", cfg_path, "--markdown"])
    assert rc == 0
    md = capsys.readouterr().out
    assert "# plan" in md
    assert "Synthesised PSF" in md


def test_cli_validate_rejects_bad_config(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"unknown_key": 42}', encoding="utf-8")
    rc = main(["validate", str(bad), "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is False


def test_cli_checks_once_and_track_mode_choices(tmp_path, capsys):
    from pathlib import Path

    import pytest

    path = Path(_write_sample_config(tmp_path))
    config = json.loads(path.read_text())
    config.pop("telescope_version")
    path.write_text(json.dumps(config))
    assert main(["validate", str(path), "--json"]) == 0
    checks = json.loads(capsys.readouterr().out)["checks"]
    assert sum(c["code"] == "incorrect_telescope_version" for c in checks) == 1
    for cmd in ["validate", "estimate"]:
        with pytest.raises(SystemExit) as exc:
            main([cmd, str(path), "--track-mode", "explicit_start"])
        assert exc.value.code == 2


def test_cli_serve_thread_cap_before_numpy_import():
    """Verify serve caps OPENBLAS_NUM_THREADS before numpy imports and respects env/--threads."""
    import os

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    }
    expected_cap = str(max(1, min(8, os.cpu_count() or 1)))

    # 1. Default cap when no BLAS thread env var is set, before numpy is imported.
    code_default = (
        "import os, sys; "
        "import skasim_planner.cli as cli; "
        "assert 'numpy' not in sys.modules, 'numpy imported before serve thread setup'; "
        "cli._configure_serve_threads(None); "
        "assert 'numpy' not in sys.modules; "
        "print(os.environ.get('OPENBLAS_NUM_THREADS', ''))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code_default],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == expected_cap

    # 2. Existing OPENBLAS_NUM_THREADS or OMP_NUM_THREADS is preserved when --threads is omitted.
    env_preset = {**base_env, "OMP_NUM_THREADS": "3"}
    code_preserve = (
        "import os; "
        "import skasim_planner.cli as cli; "
        "cli._configure_serve_threads(None); "
        "print(os.environ.get('OPENBLAS_NUM_THREADS', ''), os.environ.get('OMP_NUM_THREADS', ''))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code_preserve],
        env=env_preset,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "3"

    # 3. Explicit --threads overrides existing env vars before numpy is imported.
    code_override = (
        "import os, sys; "
        "import skasim_planner.cli as cli; "
        "parser = cli.build_parser(); "
        "args = parser.parse_args(['serve', '--threads', '2']); "
        "assert 'numpy' not in sys.modules; "
        "cli._configure_serve_threads(args.threads); "
        "print(os.environ['OPENBLAS_NUM_THREADS'], os.environ['OMP_NUM_THREADS'], "
        "os.environ['MKL_NUM_THREADS'])"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code_override],
        env=env_preset,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "2 2 2"


def test_cli_serve_threads_rejects_nonpositive():
    import pytest

    from skasim_planner.cli import build_parser

    parser = build_parser()
    for bad in ("0", "-4"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["serve", "--threads", bad])
        assert exc.value.code == 2
