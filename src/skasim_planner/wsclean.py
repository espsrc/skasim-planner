"""The WSClean command lines SKASim 0.5 runs for each imaging pass (SKASim rule).

Ported from SKASim 0.5.0 (``src/skasim/imaging.py`` and ``src/skasim/pipeline.py``, commit
0ece462). The planner cannot import those functions: ``skasim.imaging`` needs loguru and the
simulation stack. ``tests/test_wsclean_commands.py`` pins the expected argv lists and, when an
upstream checkout is available, runs SKASim's own ``build_wsclean_argv`` for parity.

What SKASim does for a WSClean pass, and where:

- ``pipeline.py:1407`` resolves each pass's geometry (``_effective_img_config``,
  ``pipeline.py:247-258``): ``pixels``, ``fov_deg`` and ``cell_size_arcsec`` become the effective
  values.
- ``pipeline.py:1224-1252`` (``_run_imaging_pass``) runs WSClean in ``<work_dir>/<tag>`` with the
  FoV from ``compute_fov`` (``pipeline.py:128-140``) and ``n_channels`` =
  ``observation.n_channels or 1``.
- ``imaging.py:279-305`` (``run_wsclean_imaging``) names the output ``<tag>_wsclean``, applies the
  spectral-mode rule (``resolve_wsclean_img_config``, ``imaging.py:36-71``) and builds the argv
  (``build_wsclean_argv``, ``imaging.py:144-197``).
- ``imaging.py:200-213`` (``run_wsclean_command``) runs it with ``cwd=<work_dir>/<tag>`` and
  ``OPENBLAS_NUM_THREADS=1``.
- ``manifest.py:200-226`` (``create_run_context``): ``work_dir`` is ``output_dir`` made absolute, or
  ``<YYYYmmdd_HHMMSS>_<telescope>`` in the launch directory, and the Measurement Set is
  ``<work_dir>/visibilities.MS``.

The run directory is only known when SKASim runs, so the commands use the placeholder
``<output_dir>`` for it.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from astropy import units as u

from . import __version__
from .flags import parse_extra
from .provenance import Provenance
from .skasim_adapter import (
    SKASIM_WSCLEAN_AUTO_MASK,
    SKASIM_WSCLEAN_AUTO_THRESHOLD,
    SKASIM_WSCLEAN_MGAIN,
    ImageGeometry,
    ImgConfig,
    ResolvedRun,
    SimConfig,
    export_skasim_config,
)

SKASIM_VERSION = "0.5.0"
OUTPUT_DIR_PLACEHOLDER = "<output_dir>"
MS_NAME = "visibilities.MS"
SCRIPT_FILENAME = "wsclean_commands.sh"
# Same test as flags._FLAG: a dash followed by a letter starts a flag; "-0.5" is a value.
_FLAG = re.compile(r"^-{1,2}(?!(?:inf(?:inity)?|nan)$)[a-z]", re.IGNORECASE)
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")

PLACEHOLDER_NOTE = (
    "<output_dir> is the SKASim run directory, known only when SKASim runs: the config's "
    "output_dir made absolute, or <YYYYmmdd_HHMMSS>_<telescope> in the directory where SKASim "
    "is launched when output_dir is unset. SKASim writes the Measurement Set to "
    "<output_dir>/visibilities.MS and runs each pass's WSClean command inside <output_dir>/<tag>/."
)


@dataclass(frozen=True)
class WscleanPassCommand:
    """One imaging pass. ``argv`` is None for a pass that does not run WSClean."""

    tag: str
    imager: str
    spectral_mode: str
    pixels: int | None
    cell_arcsec: float | None
    work_dir: str
    argv: list[str] | None
    notes: list[str] = field(default_factory=list)

    @property
    def command(self) -> str | None:
        return None if self.argv is None else shlex.join(self.argv)

    @property
    def command_lines(self) -> str | None:
        return None if self.argv is None else format_argv_lines(self.argv)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "imager": self.imager,
            "spectral_mode": self.spectral_mode,
            "pixels": self.pixels,
            "cell_arcsec": self.cell_arcsec,
            "work_dir": self.work_dir,
            "argv": self.argv,
            "command": self.command,
            "command_lines": self.command_lines,
            "notes": list(self.notes),
            "provenance": Provenance.SKASIM_RULE.value,
        }


# --------------------------------------------------------------------------- #
# SKASim rules (ports; see the module docstring for file:line)
# --------------------------------------------------------------------------- #


def effective_img_config(img: ImgConfig, geometry: ImageGeometry) -> ImgConfig:
    """SKASim ``_effective_img_config`` (pipeline.py:247-258)."""
    return img.model_copy(
        update={
            "pixels": geometry.effective_pixels,
            "fov_deg": geometry.effective_fov_deg,
            "cell_size_arcsec": geometry.effective_cell_size_arcsec,
        }
    )


def resolve_wsclean_img_config(img: ImgConfig, spectral_mode: str, n_channels: int) -> ImgConfig:
    """SKASim ``resolve_wsclean_img_config`` and its cube helper (imaging.py:36-71)."""
    if spectral_mode == "cube":
        kwargs = img.model_dump(exclude_unset=True)
        kwargs["join_channels"] = False
        kwargs["multiscale"] = False
        kwargs["multiscale_scales"] = None
        if img.channels_out is None:
            kwargs["channels_out"] = n_channels
        return ImgConfig(**kwargs)
    if img.spectral_mode == "continuum" and img.channels_out is None:
        kwargs = img.model_dump(exclude_unset=True)
        kwargs["channels_out"] = 1
        kwargs["join_channels"] = False
        return ImgConfig(**kwargs)
    return img


def effective_wsclean_channels_out(img: ImgConfig, n_channels: int) -> int:
    """SKASim ``effective_wsclean_channels_out`` (imaging.py:74-78)."""
    if img.channels_out is not None:
        return int(img.channels_out)
    return int(n_channels)


def build_wsclean_argv(
    img: ImgConfig,
    visibility_path: str,
    fov: u.Quantity,
    output_prefix: str,
    n_channels: int = 1,
) -> list[str]:
    """SKASim ``build_wsclean_argv`` (imaging.py:144-197), flag for flag."""
    imaging_cellsize = fov / img.pixels
    channels_out = effective_wsclean_channels_out(img, n_channels)
    argv = shlex.split(img.wsclean_command) + [
        "-weight",
        "briggs",
        str(img.robust),
        "-size",
        str(img.pixels),
        str(img.pixels),
        "-scale",
        f"{imaging_cellsize.to(u.arcsec).value:.6f}asec",
        "-niter",
        str(img.clean_iterations),
        "-mgain",
        str(img.mgain if img.mgain is not None else SKASIM_WSCLEAN_MGAIN),
        "-auto-threshold",
        str(
            img.auto_threshold if img.auto_threshold is not None else SKASIM_WSCLEAN_AUTO_THRESHOLD
        ),
        "-auto-mask",
        str(img.auto_mask if img.auto_mask is not None else SKASIM_WSCLEAN_AUTO_MASK),
        "-channels-out",
        str(channels_out),
        "-name",
        output_prefix,
    ]
    if img.multiscale is not False:
        argv.append("-multiscale")
        if img.multiscale_scales:
            argv += ["-multiscale-scales", ",".join(str(s) for s in img.multiscale_scales)]
    if img.local_rms is not False:
        argv.append("-local-rms")
    if img.join_channels is not False:
        argv.append("-join-channels")
    if img.padding is not None:
        argv += ["-padding", str(img.padding)]
    if img.threads is not None:
        argv += ["-j", str(img.threads)]
    argv.append(str(visibility_path))
    return argv


# --------------------------------------------------------------------------- #
# Planner run -> per-pass commands
# --------------------------------------------------------------------------- #


def skasim_config_for_run(run: ResolvedRun) -> SimConfig:
    """The config SKASim receives: the exported JSON, with the planner's extra flags merged."""
    return SimConfig.model_validate_json(
        export_skasim_config(run.config, extra_flags=run.extra_flags)
    )


def _weight_note(run: ResolvedRun, tag: str, robust: float) -> str | None:
    extra = (run.extra_flags or {}).get(tag, "")
    if not extra:
        return None
    parsed = parse_extra(extra)
    if parsed.weight_mode in ("natural", "uniform"):
        return (
            f"The planner's -weight {parsed.weight_mode} is not passed to SKASim: SKASim always "
            f"runs -weight briggs with the pass robust ({robust:g})."
        )
    if parsed.unsupported_weight:
        return (
            f"{', '.join(parsed.unsupported_weight)} is not passed to SKASim: SKASim always "
            f"runs -weight briggs with the pass robust ({robust:g})."
        )
    return None


def wsclean_commands(run: ResolvedRun) -> list[WscleanPassCommand]:
    """Every imaging pass of ``run`` with the WSClean argv SKASim 0.5 would run for it."""
    config = skasim_config_for_run(run)
    n_channels = config.observation.n_channels or 1  # pipeline.py:1250
    visibility_path = f"{OUTPUT_DIR_PLACEHOLDER}/{MS_NAME}"
    out: list[WscleanPassCommand] = []
    for block in config.imaging:
        tag = block.tag
        work_dir = f"{OUTPUT_DIR_PLACEHOLDER}/{tag}"
        mode = run.spectral_modes.get(tag, "continuum")
        geometry = run.geometries.get(tag)
        if block.imager != "wsclean":
            out.append(
                WscleanPassCommand(
                    tag,
                    block.imager,
                    mode,
                    geometry.effective_pixels if geometry else None,
                    geometry.effective_cell_size_arcsec if geometry else None,
                    work_dir,
                    None,
                    [
                        "OSKAR dirty imager (Karabo OskarDirtyImager): SKASim runs no WSClean "
                        "command for this pass."
                    ],
                )
            )
            continue
        if geometry is None:
            out.append(
                WscleanPassCommand(
                    tag,
                    block.imager,
                    mode,
                    None,
                    None,
                    work_dir,
                    None,
                    ["The image geometry does not resolve; fix the pass's FoV, pixels or cell."],
                )
            )
            continue
        img = resolve_wsclean_img_config(effective_img_config(block, geometry), mode, n_channels)
        fov = (img.fov_deg * u.deg).to(u.rad)  # compute_fov, pipeline.py:134-135
        argv = build_wsclean_argv(img, visibility_path, fov, f"{tag}_wsclean", n_channels)
        notes = [n for n in (_weight_note(run, tag, img.robust),) if n]
        out.append(
            WscleanPassCommand(
                tag,
                block.imager,
                mode,
                img.pixels,
                geometry.effective_cell_size_arcsec,
                work_dir,
                argv,
                notes,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def _groups(argv: list[str]) -> list[list[str]]:
    """Split argv into the executable, one group per flag with its values, and the MS path."""
    *head, last = argv
    groups: list[list[str]] = []
    for token in head:
        if not groups or _FLAG.match(token):
            groups.append([token])
        else:
            groups[-1].append(token)
    return [*groups, [last]]


def format_argv_lines(argv: list[str], *, last: str | None = None) -> str:
    """Shell text with one flag (and its values) per line, continued with `` \\``.

    ``last`` replaces the final token (the Measurement Set path) verbatim, e.g. with a quoted
    shell variable.
    """
    groups = _groups(argv)
    lines = [" ".join(shlex.quote(t) for t in grp) for grp in groups]
    if last is not None and lines:
        lines[-1] = last
    return " \\\n  ".join(lines)


def _comment(text: str) -> str:
    return _CONTROL.sub(" ", text).strip()


def _pass_summary(cmd: WscleanPassCommand) -> str:
    parts = ["WSClean" if cmd.imager == "wsclean" else "OSKAR dirty", cmd.spectral_mode]
    if cmd.pixels:
        parts.append(f"{cmd.pixels} px")
    if cmd.cell_arcsec:
        parts.append(f'cell {cmd.cell_arcsec:.4g}"')
    return ", ".join(parts)


def render_commands_text(commands: list[WscleanPassCommand]) -> str:
    """All WSClean commands, each under a comment naming its pass, for the clipboard."""
    blocks = []
    for cmd in commands:
        if cmd.argv is None:
            note = cmd.notes[0] if cmd.notes else "no WSClean command."
            blocks.append(f'# Pass "{cmd.tag}": {_comment(note)}')
            continue
        blocks.append(
            f'# Pass "{cmd.tag}" ({_pass_summary(cmd)}), run inside {cmd.work_dir}/\n'
            f"{cmd.command_lines}"
        )
    return "\n\n".join(blocks) + "\n"


def render_wsclean_script(
    run: ResolvedRun,
    commands: list[WscleanPassCommand],
    *,
    title: str | None = None,
    generated_at: datetime | None = None,
) -> str:
    """A POSIX shell script that re-runs every pass's WSClean command on a SKASim run."""
    config = run.config
    when = (generated_at or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M UTC")
    plan = _comment(title or config.title or "SKA Observation Plan")
    telescope = run.array.name + (
        f" ({run.array.telescope_version})" if run.array.telescope_version else ""
    )
    lines = [
        "#!/bin/sh",
        f"# WSClean commands for the imaging passes of: {plan}",
        f"# Telescope: {_comment(telescope)}",
        f"# Generated: {when} by skasim-planner {__version__}",
        "#",
        f"# Each command is the WSClean call SKASim {SKASIM_VERSION} makes for that pass",
        "# (SKASim rule: skasim/imaging.py build_wsclean_argv). SKASim runs it inside",
        "# <output_dir>/<tag>/ on <output_dir>/visibilities.MS. <output_dir> is the SKASim",
        "# run directory, known only when SKASim runs: the config's output_dir made",
        "# absolute, or <YYYYmmdd_HHMMSS>_<telescope> in the directory where SKASim is",
        "# launched when output_dir is unset. Below it is $OUTPUT_DIR.",
        "#",
        "# Run SKASim first, then re-image its Measurement Set with:",
        f"#   OUTPUT_DIR=/path/to/run sh {SCRIPT_FILENAME}",
        "",
        "set -eu",
    ]
    if config.output_dir:
        lines.append(f"OUTPUT_DIR=${{OUTPUT_DIR:-{shlex.quote(config.output_dir)}}}")
    else:
        lines.append(
            ': "${OUTPUT_DIR:?Set OUTPUT_DIR to the SKASim run directory '
            '(the folder with visibilities.MS)}"'
        )
    lines += [
        'OUTPUT_DIR=$(cd "$OUTPUT_DIR" && pwd)',
        "# SKASim runs WSClean with OPENBLAS_NUM_THREADS=1 (imaging.py run_wsclean_command).",
        "export OPENBLAS_NUM_THREADS=1",
    ]
    ms = f'"$OUTPUT_DIR/{MS_NAME}"'
    for cmd in commands:
        lines.append("")
        if cmd.argv is None:
            note = cmd.notes[0] if cmd.notes else "no WSClean command."
            lines.append(f'# Pass "{_comment(cmd.tag)}": {_comment(note)}')
            continue
        lines.append(f'# Pass "{cmd.tag}" ({_pass_summary(cmd)})')
        lines.extend(f"# Note: {_comment(n)}" for n in cmd.notes)
        pass_dir = f'"$OUTPUT_DIR"/{shlex.quote(cmd.tag)}'
        lines.append(f"mkdir -p {pass_dir}")
        lines.append(f"cd {pass_dir}")
        lines.append(format_argv_lines(cmd.argv, last=ms))
    return "\n".join(lines) + "\n"


def wsclean_commands_payload(
    run: ResolvedRun, *, title: str | None = None, generated_at: datetime | None = None
) -> dict[str, Any]:
    """JSON body for ``POST /api/wsclean-commands`` and ``skasim-planner wsclean-commands``."""
    commands = wsclean_commands(run)
    return {
        "provenance": Provenance.SKASIM_RULE.value,
        "skasim_version": SKASIM_VERSION,
        "rule": "skasim/imaging.py build_wsclean_argv",
        "placeholders": {OUTPUT_DIR_PLACEHOLDER: PLACEHOLDER_NOTE},
        "output_dir": run.config.output_dir,
        "passes": [c.to_dict() for c in commands],
        "text": render_commands_text(commands),
        "script": render_wsclean_script(run, commands, title=title, generated_at=generated_at),
        "filename": SCRIPT_FILENAME,
    }
