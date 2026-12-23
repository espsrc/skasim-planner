"""CLI smoke and parity tests for skasim-planner."""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request

import pytest

from skasim_planner import cli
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


def test_import_skasim_planner_is_lazy_and_pure():
    """Importing skasim_planner avoids numpy/os.environ side effects and exposes __dir__."""
    import os

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "SKASIM_FFT_THREADS",
        )
    }
    code = (
        "import os, sys; "
        "before = dict(os.environ); "
        "import skasim_planner; "
        "assert 'numpy' not in sys.modules, 'numpy eagerly imported'; "
        "assert dict(os.environ) == before, 'os.environ mutated on import'; "
        "names = dir(skasim_planner); "
        "missing = [x for x in skasim_planner.__all__ if x not in names]; "
        "assert not missing, f'missing from __dir__: {missing}'; "
        "assert 'numpy' not in sys.modules, 'dir(skasim_planner) imported numpy'"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )


def test_cli_serve_thread_cap_before_numpy_import():
    """Verify cli.main(['serve', ...]) configures BLAS/FFT threads before numpy imports."""
    import os

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "SKASIM_FFT_THREADS",
        )
    }
    expected_cap = str(max(1, min(8, os.cpu_count() or 1)))

    def _run_serve_subproc(argv: list[str], extra_env: dict[str, str] | None = None) -> dict:
        import textwrap

        env = {**base_env, **(extra_env or {})}
        code = textwrap.dedent(
            f"""\
            import json, os, sys, types
            import skasim_planner.cli as cli

            assert "numpy" not in sys.modules, "numpy imported on cli import"
            orig_cfg = cli._configure_serve_threads
            state = {{"numpy_before_cfg": None, "uvicorn_calls": []}}

            def wrapped_cfg(t):
                state["numpy_before_cfg"] = "numpy" in sys.modules
                return orig_cfg(t)

            cli._configure_serve_threads = wrapped_cfg
            uv_mod = types.ModuleType("uvicorn")
            uv_mod.Config = lambda app, **kw: kw
            uv_mod.Server = lambda config: types.SimpleNamespace(
                started=True, run=lambda sockets: state["uvicorn_calls"].append(config)
            )
            sys.modules["uvicorn"] = uv_mod
            rc = cli.main({argv!r})
            from skasim_planner.estimate.fft import fft_num_threads
            print(json.dumps({{
                "rc": rc,
                "numpy_before_cfg": state["numpy_before_cfg"],
                "uvicorn_calls": len(state["uvicorn_calls"]),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "SKASIM_FFT_THREADS": os.environ.get("SKASIM_FFT_THREADS"),
                "fft_threads": fft_num_threads(),
            }}))
            """
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        for line in reversed(proc.stdout.splitlines()):
            if line.strip().startswith("{"):
                return json.loads(line)
        raise AssertionError(f"No JSON output from subprocess:\n{proc.stdout}\n{proc.stderr}")

    # 1. Default cap when no thread env var is set.
    res = _run_serve_subproc(["serve", "--no-browser"])
    assert res["rc"] == 0
    assert res["numpy_before_cfg"] is False
    assert res["uvicorn_calls"] == 1
    assert res["OPENBLAS_NUM_THREADS"] == expected_cap
    assert res["fft_threads"] == int(expected_cap)

    # 2. Existing OMP_NUM_THREADS or MKL_NUM_THREADS is preserved and honoured by fft_num_threads().
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        res = _run_serve_subproc(["serve", "--no-browser"], extra_env={var: "3"})
        assert res["rc"] == 0
        assert res["numpy_before_cfg"] is False
        assert res["uvicorn_calls"] == 1
        assert res["OPENBLAS_NUM_THREADS"] is None
        assert res[var] == "3"
        assert res["fft_threads"] == 3

    # 3. Explicit --threads overrides BLAS vars and SKASIM_FFT_THREADS (including > 8).
    res = _run_serve_subproc(["--no-browser", "--threads", "12"])
    assert res["rc"] == 0
    assert res["numpy_before_cfg"] is False
    assert res["uvicorn_calls"] == 1
    assert res["OPENBLAS_NUM_THREADS"] == "12"
    assert res["OMP_NUM_THREADS"] == "12"
    assert res["MKL_NUM_THREADS"] == "12"
    assert res["SKASIM_FFT_THREADS"] == "12"
    assert res["fft_threads"] == 12

    # 4. Explicit --threads overrides pre-existing SKASIM_FFT_THREADS and OMP_NUM_THREADS.
    res = _run_serve_subproc(
        ["serve", "--no-browser", "--threads", "2"],
        extra_env={"OMP_NUM_THREADS": "5", "SKASIM_FFT_THREADS": "6"},
    )
    assert res["rc"] == 0
    assert res["numpy_before_cfg"] is False
    assert res["OPENBLAS_NUM_THREADS"] == "2"
    assert res["OMP_NUM_THREADS"] == "2"
    assert res["MKL_NUM_THREADS"] == "2"
    assert res["SKASIM_FFT_THREADS"] == "2"
    assert res["fft_threads"] == 2


def test_cli_serve_threads_rejects_nonpositive():
    from skasim_planner.cli import build_parser

    parser = build_parser()
    for bad in ("0", "-4"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["serve", "--threads", bad])
        assert exc.value.code == 2


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_cli_serve_answers_at_the_url_it_prints(host):
    try:
        cli._listen(host, 0).close()
    except OSError:
        pytest.skip(f"{host} is not available on this machine")
    proc = subprocess.Popen(
        [sys.executable, "-m", "skasim_planner.cli", "serve", "--no-browser", "--host", host],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        url = proc.stdout.readline().split()[-1]
        assert url.startswith("http://[::1]:" if host == "::1" else "http://127.0.0.1:")
        # The port is already open when the URL is printed, so there is no need to retry.
        with urllib.request.urlopen(f"{url}/api/health", timeout=60) as res:
            assert res.status == 200
    finally:
        proc.terminate()
        proc.communicate(timeout=30)


def test_cli_serve_reports_a_port_in_use(capsys):
    with cli._listen("127.0.0.1", 0) as taken:
        port = taken.getsockname()[1]
        assert cli.main(["serve", "--no-browser", "--port", str(port)]) == 1
    out, err = capsys.readouterr()
    assert "listening on" not in out
    assert f"cannot listen on 127.0.0.1 port {port}" in err and "--port" in err


def test_cli_estimate_reports_failed_checks(tmp_path, capsys):
    config = tmp_path / "plan.json"
    config.write_text(
        json.dumps(
            {
                "telescope": "SKA-MID-AA0.5",
                "telescope_version": "ska-ost-array-config-2.3.1",
                "center": "10h00m00s -30d00m00s",
                "models": [{"type": "component_sky_model", "path": "missing.json"}],
            }
        )
    )
    assert cli.main(["estimate", str(config), "--json"]) == 0
    out, err = capsys.readouterr()
    json.loads(out)  # the messages do not end up inside the JSON output
    assert "[ERROR]" in err and "missing.json" in err
