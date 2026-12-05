"""WSClean command export: parity with SKASim 0.5 ``build_wsclean_argv`` (SKASim rule).

The expected argv lists below were derived from SKASim 0.5.0 (commit 0ece462):

- ``src/skasim/imaging.py:144-197`` ``build_wsclean_argv``: ``wsclean_command`` tokens, then
  ``-weight briggs R -size N N -scale <fov/N>asec (.6f) -niter -mgain (0.8) -auto-threshold (0.3)
  -auto-mask (3.0) -channels-out -name``, then ``-multiscale`` [``-multiscale-scales``] unless
  multiscale is False, ``-local-rms`` and ``-join-channels`` unless False, ``-padding``, ``-j``,
  and the Measurement Set last;
- ``src/skasim/imaging.py:36-78``: cube mode forces ``join_channels=False``, ``multiscale=False``
  and ``channels_out=n_channels`` when unset; explicit continuum without ``channels_out`` uses
  ``channels_out=1`` and no ``-join-channels``; ``auto`` resolving to continuum is unchanged, so
  ``-channels-out`` is ``n_channels``;
- ``src/skasim/imaging.py:291`` output prefix ``<tag>_wsclean``; ``src/skasim/manifest.py:226``
  Measurement Set ``<work_dir>/visibilities.MS``; ``src/skasim/pipeline.py:1250`` ``n_channels``.

``test_parity_with_upstream_build_wsclean_argv`` also runs SKASim's own code when a checkout is
available (``SKASIM_SRC=/path/to/skasim/src`` or ``../skasim/src`` next to the repository).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from skasim_planner.api import create_app
from skasim_planner.cli import main as cli_main
from skasim_planner.skasim_adapter import resolve_run
from skasim_planner.wsclean import (
    PLACEHOLDER_NOTE,
    format_argv_lines,
    skasim_config_for_run,
    wsclean_commands,
    wsclean_commands_payload,
)

MS = "<output_dir>/visibilities.MS"
REPO = Path(__file__).resolve().parents[1]


def _multi_pass_config() -> tuple[dict, dict[str, str]]:
    config = {
        "telescope": "SKA-MID-AAstar",
        "center": "10h00m00.00s -30d00m00.0s",
        "observation": {
            "frequency_mhz": 1355.0,
            "bandwidth_mhz": 100.0,
            "n_channels": 8,
            "observation_time_s": 600,
        },
        "imaging": [
            {
                # auto -> continuum (no cube model): channels_out = n_channels, joined.
                "tag": "cont",
                "imager": "wsclean",
                "fov_deg": 1.0,
                "pixels": 2048,
                "robust": -0.5,
                "clean_iterations": 20000,
            },
            {
                "tag": "line",
                "imager": "wsclean",
                "spectral_mode": "cube",
                "fov_deg": 0.1,
                "pixels": 256,
                "robust": 0.5,
                "clean_iterations": 1000,
                "channels_out": 4,
                "multiscale": True,
            },
            {
                "tag": "mfs",
                "imager": "wsclean",
                "spectral_mode": "continuum",
                "fov_deg": 0.5,
                "cell_size_arcsec": 1.5,
                "robust": 2.0,
                "multiscale": False,
                "local_rms": False,
                "auto_threshold": 1.0,
                "auto_mask": 5.0,
                "wsclean_command": "singularity exec wsclean.sif wsclean -parallel-gridding 4",
            },
            {"tag": "dirty", "imager": "oskar-dirty", "fov_deg": 1.0, "pixels": 1024},
        ],
    }
    extra = {
        "cont": "-taper-gaussian 4asec -mgain 0.6 -multiscale-scales 0,5,15 -padding 1.3 -j 8 "
        "-abs-mem 10",
        "mfs": "-minuv-l 100",
    }
    return config, extra


EXPECTED = {
    "cont": [
        "wsclean",
        "-taper-gaussian",
        "4asec",
        "-abs-mem",
        "10",
        "-weight",
        "briggs",
        "-0.5",
        "-size",
        "2048",
        "2048",
        "-scale",
        "1.757812asec",
        "-niter",
        "20000",
        "-mgain",
        "0.6",
        "-auto-threshold",
        "0.3",
        "-auto-mask",
        "3.0",
        "-channels-out",
        "8",
        "-name",
        "cont_wsclean",
        "-multiscale",
        "-multiscale-scales",
        "0,5,15",
        "-local-rms",
        "-join-channels",
        "-padding",
        "1.3",
        "-j",
        "8",
        MS,
    ],
    "line": [
        "wsclean",
        "-weight",
        "briggs",
        "0.5",
        "-size",
        "256",
        "256",
        "-scale",
        "1.406250asec",
        "-niter",
        "1000",
        "-mgain",
        "0.8",
        "-auto-threshold",
        "0.3",
        "-auto-mask",
        "3.0",
        "-channels-out",
        "4",
        "-name",
        "line_wsclean",
        "-local-rms",
        MS,
    ],
    "mfs": [
        "singularity",
        "exec",
        "wsclean.sif",
        "wsclean",
        "-parallel-gridding",
        "4",
        "-minuv-l",
        "100",
        "-weight",
        "briggs",
        "2.0",
        "-size",
        "2048",
        "2048",
        "-scale",
        "1.500000asec",
        "-niter",
        "5000",
        "-mgain",
        "0.8",
        "-auto-threshold",
        "1.0",
        "-auto-mask",
        "5.0",
        "-channels-out",
        "1",
        "-name",
        "mfs_wsclean",
        MS,
    ],
}


@pytest.fixture(scope="module")
def multi_run():
    config, extra = _multi_pass_config()
    return resolve_run(config, extra_flags=extra)


def test_argv_matches_skasim_rule_for_every_pass(multi_run):
    commands = {c.tag: c for c in wsclean_commands(multi_run)}
    assert list(commands) == ["cont", "line", "mfs", "dirty"]
    for tag, argv in EXPECTED.items():
        assert commands[tag].argv == argv, tag
        assert commands[tag].imager == "wsclean"
        assert commands[tag].work_dir == f"<output_dir>/{tag}"
    assert commands["line"].spectral_mode == "cube"
    assert commands["cont"].spectral_mode == "continuum"
    # n_channels SKASim passes (pipeline.py:1250) equals the planner's resolved grid.
    assert skasim_config_for_run(multi_run).observation.n_channels == multi_run.grid.n_channels
    # The OSKAR dirty pass runs no WSClean command.
    dirty = commands["dirty"]
    assert dirty.imager == "oskar-dirty" and dirty.argv is None and dirty.command is None
    assert "no WSClean command" in dirty.notes[0]


def test_command_strings_round_trip_through_shlex(multi_run):
    import shlex

    for cmd in wsclean_commands(multi_run):
        if cmd.argv is None:
            continue
        assert shlex.split(cmd.command) == cmd.argv
        # The multi-line form is the same command with backslash-newline continuations.
        assert shlex.split(cmd.command_lines.replace("\\\n", " ")) == cmd.argv
        lines = cmd.command_lines.split(" \\\n  ")
        assert lines[-1] == shlex.quote(MS)
        assert all(not line.endswith(" ") for line in lines)


def test_format_groups_flags_with_values_including_negative_numbers():
    argv = ["wsclean", "-weight", "briggs", "-0.5", "-multiscale", "-j", "4", "/x.ms"]
    assert format_argv_lines(argv, last='"$MS"') == (
        'wsclean \\\n  -weight briggs -0.5 \\\n  -multiscale \\\n  -j 4 \\\n  "$MS"'
    )


def test_natural_weighting_note_and_default_plan():
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        state = client.get("/api/presets").json()["default_state"]
    run = resolve_run(state["config"], extra_flags={"cont": "-weight natural"})
    (cmd,) = wsclean_commands(run)
    # SKASim always appends -weight briggs <robust>; -weight natural is not exported.
    assert cmd.argv[cmd.argv.index("-weight") + 1 : cmd.argv.index("-weight") + 3] == [
        "briggs",
        "0.0",
    ]
    assert "-weight natural is not passed to SKASim" in cmd.notes[0]


def _sh_n(script: str, tmp_path: Path) -> None:
    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("no POSIX sh")
    path = tmp_path / "wsclean_commands.sh"
    path.write_text(script)
    proc = subprocess.run([sh, "-n", str(path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_script_parses_with_sh_n_and_runs_the_commands(multi_run, tmp_path):
    when = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    payload = wsclean_commands_payload(multi_run, title="Test plan\n$(rm -rf /)", generated_at=when)
    script = payload["script"]
    assert script.startswith("#!/bin/sh\n")
    assert "# Generated: 2026-12-05 12:00 UTC" in script
    assert "# Telescope: SKA-MID-AAstar" in script
    # The title is a comment: control characters are flattened, so it cannot start a new line.
    assert "# WSClean commands for the imaging passes of: Test plan $(rm -rf /)" in script
    assert "<output_dir>" in script and "OUTPUT_DIR=/path/to/run sh wsclean_commands.sh" in script
    assert 'Pass "dirty": OSKAR dirty imager' in script
    _sh_n(script, tmp_path)
    _sh_n(payload["text"], tmp_path)

    # Run the script with a fake wsclean that records its argv and working directory.
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "calls.jsonl"
    fake = bindir / "wsclean"
    fake.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"open({str(log)!r}, 'a').write(json.dumps([os.getcwd(), sys.argv[1:]]) + '\\n')\n"
    )
    fake.chmod(0o755)
    (bindir / "singularity").write_text(
        f'#!/bin/sh\nshift 3\nexec "{fake}" "$@"\n'  # singularity exec <image> wsclean ...
    )
    (bindir / "singularity").chmod(0o755)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}
    env["OUTPUT_DIR"] = str(run_dir)
    script_path = tmp_path / "wsclean_commands.sh"
    script_path.write_text(script)
    proc = subprocess.run(["sh", str(script_path)], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [Path(cwd).name for cwd, _ in calls] == ["cont", "line", "mfs"]
    ms = f"{run_dir.resolve()}/visibilities.MS"
    for (cwd, args), tag in zip(calls, ("cont", "line", "mfs"), strict=True):
        assert Path(cwd) == run_dir.resolve() / tag
        expected = EXPECTED[tag][:-1] + [ms]
        first_flag = expected.index("wsclean") + 1
        assert args == expected[first_flag:]

    # Without OUTPUT_DIR (and no output_dir in the config) the script stops with a message.
    env.pop("OUTPUT_DIR")
    proc = subprocess.run(["sh", str(script_path)], env=env, capture_output=True, text=True)
    assert proc.returncode != 0 and "Set OUTPUT_DIR" in proc.stderr


def test_script_defaults_output_dir_from_config(tmp_path):
    config, _ = _multi_pass_config()
    config["output_dir"] = "my runs/plan 1"
    run = resolve_run(config)
    script = wsclean_commands_payload(run)["script"]
    assert "OUTPUT_DIR=${OUTPUT_DIR:-'my runs/plan 1'}" in script
    _sh_n(script, tmp_path)


def test_api_wsclean_commands():
    config, extra = _multi_pass_config()
    app = create_app(allow_local_paths=False)
    with TestClient(app) as client:
        r = client.post(
            "/api/wsclean-commands",
            json={"config": config, "extra_flags": extra, "title": "API plan"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["provenance"] == "skasim_rule"
        assert body["filename"] == "wsclean_commands.sh"
        assert body["placeholders"] == {"<output_dir>": PLACEHOLDER_NOTE}
        passes = {p["tag"]: p for p in body["passes"]}
        for tag, argv in EXPECTED.items():
            assert passes[tag]["argv"] == argv
            assert passes[tag]["provenance"] == "skasim_rule"
        assert passes["dirty"]["argv"] is None and passes["dirty"]["command"] is None
        assert "API plan" in body["script"]
        # cont and line start with wsclean; mfs starts with singularity.
        assert len(re.findall(r"^wsclean \\$", body["text"], re.M)) == 2

        bad = client.post(
            "/api/wsclean-commands",
            json={"config": {**config, "telescope": "NOPE"}},
        )
        assert bad.status_code == 422


def test_cli_wsclean_commands(tmp_path, capsys):
    config, _ = _multi_pass_config()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(config))
    assert cli_main(["wsclean-commands", str(path), "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    passes = {p["tag"]: p for p in body["passes"]}
    assert passes["line"]["argv"] == EXPECTED["line"]
    out = tmp_path / "wsclean_commands.sh"
    assert cli_main(["wsclean-commands", str(path), "-o", str(out)]) == 0
    assert out.read_text().startswith("#!/bin/sh\n")
    _sh_n(out.read_text(), tmp_path)
    assert cli_main(["wsclean-commands", str(tmp_path / "missing.json")]) == 2


# --------------------------------------------------------------------------- #
# Live parity with SKASim's own code, when a checkout is available
# --------------------------------------------------------------------------- #

_UPSTREAM_RUNNER = r"""
import json, sys
from pathlib import Path
import astropy.units as u
from skasim.config import ImgConfig, SimConfig, resolve_spectral_mode
from skasim.imaging import build_wsclean_argv, resolve_wsclean_img_config

data = json.load(sys.stdin)
config = SimConfig.model_validate_json(data["config"])
out = {}
for img in config.imaging:
    if img.imager != "wsclean":
        continue
    g = data["geometry"][img.tag]
    # pipeline.py:247-258 _effective_img_config
    img = img.model_copy(update={"pixels": g[0], "fov_deg": g[1], "cell_size_arcsec": g[2]})
    # pipeline.py:1234 compute_fov (fov_deg is always set once the geometry is resolved)
    fov = (img.fov_deg * u.deg).to(u.rad)
    n_channels = config.observation.n_channels or 1
    # imaging.py:296-304 run_wsclean_imaging
    mode = resolve_spectral_mode(img, config)
    img = resolve_wsclean_img_config(img, mode, n_channels)
    argv = build_wsclean_argv(
        img, Path(data["ms"]), fov, output_prefix=f"{img.tag}_wsclean", n_channels=n_channels
    )
    out[img.tag] = argv
print(json.dumps(out))
"""


def _upstream_src() -> Path | None:
    for candidate in (os.environ.get("SKASIM_SRC"), REPO.parent / "skasim" / "src"):
        if candidate and (Path(candidate) / "skasim" / "imaging.py").is_file():
            return Path(candidate)
    return None


def test_parity_with_upstream_build_wsclean_argv(multi_run, tmp_path):
    src = _upstream_src()
    if src is None:
        pytest.skip("no SKASim checkout (set SKASIM_SRC=/path/to/skasim/src)")
    paths = [str(src)]
    try:
        import loguru  # noqa: F401
    except ImportError:
        # skasim.utils imports loguru only for logging; a stand-in keeps the import light.
        stub = tmp_path / "stub" / "loguru"
        stub.mkdir(parents=True)
        (stub / "__init__.py").write_text("import logging\nlogger = logging.getLogger('loguru')\n")
        paths.insert(0, str(stub.parent))
    ms = "/abs/run/visibilities.MS"
    payload = {
        "config": skasim_config_for_run(multi_run).model_dump_json(exclude_unset=True),
        "geometry": {
            tag: [g.effective_pixels, g.effective_fov_deg, g.effective_cell_size_arcsec]
            for tag, g in multi_run.geometries.items()
        },
        "ms": ms,
    }
    proc = subprocess.run(
        [sys.executable, "-c", _UPSTREAM_RUNNER],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
        cwd=tmp_path,
    )
    if proc.returncode != 0 and "ModuleNotFoundError" in proc.stderr:
        pytest.skip(f"SKASim checkout does not import here: {proc.stderr.strip().splitlines()[-1]}")
    assert proc.returncode == 0, proc.stderr
    upstream = json.loads(proc.stdout)
    planner = {c.tag: c.argv for c in wsclean_commands(multi_run) if c.argv is not None}
    assert set(upstream) == set(planner) == set(EXPECTED)
    for tag, argv in planner.items():
        assert upstream[tag] == argv[:-1] + [ms], tag
