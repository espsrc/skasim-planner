"""Map extra WSClean command-line options to imaging fields and diagnostics."""

from __future__ import annotations

import math
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from .provenance import CheckSeverity, DiagnosticCheck

MANAGED = frozenset({"-weight", "-size", "-scale", "-niter", "-name", "-channels-out"})
#: Flags `build_wsclean_argv` always adds after `wsclean_command`. WSClean takes the last one.
_ALWAYS_ADDED = MANAGED | {"-mgain", "-auto-threshold", "-auto-mask"}
_FIELDS = {
    "-mgain": "mgain",
    "-auto-threshold": "auto_threshold",
    "-auto-mask": "auto_mask",
    "-padding": "padding",
    "-j": "threads",
    "-multiscale-scales": "multiscale_scales",
}
#: Flags the estimates use, besides the ones above.
_MODELLED = frozenset(
    "-taper-gaussian -minuv-l -maxuv-l -beam-size -pol -primary-beam-limit -gain -threshold "
    "-multiscale -join-channels -local-rms".split()
)
#: WSClean 3.7 options that change neither the beam, the noise nor the CLEAN depth: resources,
#: logging, extra output files, the gridder and its accuracy, and spectral fits.
_NO_EFFECT = frozenset(
    "-abs-mem -mem -temp-dir -log-time -quiet -verbose -v -reorder -no-reorder -save-reordered "
    "-reuse-reordered -parallel-reordering -parallel-gridding -parallel-deconvolution "
    "-deconvolution-threads -channel-to-node -compound-tasks -no-work-on-master "
    "-max-mpi-message-size -update-model-required -no-update-model-required "
    "-model-storage-manager -no-dirty -make-psf -save-first-residual -save-source-list "
    "-save-uv -save-weights -save-psf-pb -save-aterms -store-imaging-weights -gridder "
    "-use-wgridder -use-idg -idg-mode -direct-ft -direct-ft-precision -wgridder-accuracy "
    "-wtowers-accuracy -wtowers-padding -wtowers-subgrid-size -wtowers-support "
    "-wtowers-w-padding -wtowers-w-support -nwlayers -nwlayers-factor -nwlayers-for-size "
    "-wstack-nwlayers -wstack-nwlayers-factor -wstack-nwlayers-for-size -wstack-grid-mode "
    "-wstack-kernel-size -wstack-oversampling -grid-mode -kernel-size -oversampling "
    "-min-grid-resolution -no-min-grid-resolution -small-inversion -no-small-inversion "
    "-fit-spectral-pol -fit-spectral-log-pol -deconvolution-channels -join-polarizations "
    "-link-polarizations -draw-model".split()
)
_KEPT = ("multiscale", "local_rms", "join_channels", "channels_out", "wsclean_predict_command")
_FLAG = re.compile(r"^-{1,2}(?!(?:inf(?:inity)?|nan)$)[a-z]", re.IGNORECASE)
_ANGLE = re.compile(
    r"((?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(masec|marcsec|mas|asec|arcsec|amin|arcmin|deg|[\"'])?",
    re.IGNORECASE,
)


def _canonical(flag: str) -> str:
    """WSClean reads ``--flag`` as ``-flag``."""
    return flag[1:] if flag.startswith("--") else flag


FlagValue = float | int | list[int]


@dataclass
class ParsedExtra:
    passthrough: list[str] = field(default_factory=list)
    fields: dict[str, FlagValue] = field(default_factory=dict)
    managed_fields: dict[str, Any] = field(default_factory=dict)
    managed: list[str] = field(default_factory=list)
    bad: list[str] = field(default_factory=list)
    taper: float = 0.0  # arcsec
    beam_size: float = 0.0  # arcsec (WSClean -beam-size circular restoring beam)
    pol: str = "I"  # Stokes polarization (I, Q, U, V)
    minuv: float = 0.0  # wavelengths
    maxuv: float = 0.0  # wavelengths
    pb_limit: float | None = None  # WSClean -primary-beam-limit in (0, 1)
    weight_robust: float | None = None  # R of -weight briggs R, exported as the pass's robust
    unsupported_weight: list[str] = field(default_factory=list)
    not_modelled: list[str] = field(default_factory=list)  # flags the estimates leave out


@dataclass(frozen=True)
class ImportedExtra:
    extra: str
    cmd: str
    keep: dict[str, Any]
    #: Flags of `wsclean_command` that SKASim's own flags override, such as "-weight natural".
    overridden: tuple[str, ...] = ()


def _mapping(imaging: Mapping[str, Any] | BaseModel) -> Mapping[str, Any]:
    return imaging.model_dump() if isinstance(imaging, BaseModel) else imaging


def _number(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("Expected a finite number")
    return number


def _angle_arcsec(value: str) -> float:
    match = _ANGLE.fullmatch(value)
    if match is None:
        raise ValueError("Expected an angle in arcsec, arcmin, or degrees")
    number, unit = match.groups()
    scale = {
        "deg": 3600.0,
        "amin": 60.0,
        "arcmin": 60.0,
        "'": 60.0,
        "masec": 1e-3,
        "marcsec": 1e-3,
        "mas": 1e-3,
    }.get((unit or "").lower(), 1.0)
    return _number(number) * scale


def _field_value(flag: str, value: str) -> FlagValue:
    if flag == "-j":
        return math.floor(_number(value) + 0.5)
    if flag == "-multiscale-scales":
        scales = [_number(item) for item in value.split(",")]
        if any(not item.is_integer() or item < 0 for item in scales):
            raise ValueError("Expected nonnegative integer scales")
        return [int(item) for item in scales]
    return _number(value)


def flag_groups(tokens: Sequence[str]) -> list[list[str]]:
    """Split tokens into groups of one flag and its arguments."""
    groups: list[list[str]] = []
    for token in tokens:
        if _FLAG.match(token) or not groups:
            groups.append([token])
        else:
            groups[-1].append(token)
    return groups


def split_wsclean_command(command: str) -> list[str]:
    # Accept bare angular quote suffixes on -taper-gaussian and -beam-size before shlex.
    command = re.sub(
        r"""(?<!\S)(--?(?:taper-gaussian|beam-size)\s+(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)(["'])(?=\s|$)""",
        lambda m: m[1] + ("asec" if m[2] == '"' else "amin"),
        command,
        flags=re.IGNORECASE,
    )
    return shlex.split(command)


def parse_extra(extra: str | Mapping[str, Any] | None = None) -> ParsedExtra:
    """Parse flags, preserving tokens intended for the external command."""
    result = ParsedExtra()
    if isinstance(extra, Mapping):
        extra = extra.get("extra")
    try:
        tokens = split_wsclean_command(extra or "")
    except ValueError as exc:
        result.bad.append(str(exc))
        return result

    index = 0
    while index < len(tokens):
        flag = tokens[index]
        index += 1
        if not _FLAG.match(flag):
            result.bad.append(flag)
            continue
        flag = _canonical(flag)
        start = index
        while index < len(tokens) and not _FLAG.match(tokens[index]):
            index += 1
        args = tokens[start:index]
        if flag in MANAGED:
            result.managed.append(flag)
            try:
                if flag == "-weight":
                    if len(args) == 2 and args[0].lower() == "briggs":
                        rob = _number(args[1])
                        result.weight_robust = rob
                        result.managed_fields["robust"] = rob
                    elif not args:
                        result.bad.append(flag)
                    else:  # SKASim runs no other weighting: the pass's robust applies.
                        result.weight_robust = None
                        result.managed_fields.pop("robust", None)
                        result.unsupported_weight.append(shlex.join([flag, *args]))
                elif flag == "-niter" and len(args) == 1:
                    nit = _number(args[0])
                    if nit.is_integer() and nit >= 0:
                        result.managed_fields["clean_iterations"] = int(nit)
                elif flag == "-channels-out" and len(args) == 1:
                    nout = _number(args[0])
                    if nout.is_integer() and nout >= 1:
                        result.managed_fields["channels_out"] = int(nout)
            except ValueError:
                if flag == "-weight":
                    result.bad.append(shlex.join([flag, *args]))
            continue
        try:
            if flag in _FIELDS:
                (value,) = args
                result.fields[_FIELDS[flag]] = _field_value(flag, value)
                continue
            if flag == "-taper-gaussian":
                (value,) = args
                result.taper = _angle_arcsec(value)
            if flag == "-beam-size":
                (value,) = args
                beam = _angle_arcsec(value)
                if beam <= 0:
                    raise ValueError("Expected a positive beam size")
                result.beam_size = beam
            if flag == "-pol":
                (value,) = args
                tokens_pol = [ch for ch in value.upper().replace(",", "") if ch in "IQUV"]
                if tokens_pol:
                    result.pol = tokens_pol[0]
            if flag in {"-minuv-l", "-maxuv-l"}:
                (value,) = args
                uv = _number(value)
                if uv < 0:
                    raise ValueError("Expected a nonnegative baseline length")
                if flag == "-minuv-l":
                    result.minuv = uv
                else:
                    result.maxuv = uv
            if flag == "-primary-beam-limit":
                (value,) = args
                pbl = _number(value)
                if not 0.0 < pbl < 1.0:
                    raise ValueError("Expected a primary-beam limit strictly between 0 and 1")
                result.pb_limit = pbl
        except ValueError:
            result.bad.append(shlex.join([flag, *args]))
            continue
        result.passthrough.extend([flag, *args])
        if flag not in _MODELLED and flag not in _NO_EFFECT and flag not in result.not_modelled:
            result.not_modelled.append(flag)
    return result


def extra_from_import(imaging: Mapping[str, Any] | BaseModel) -> ImportedExtra:
    """Recover the editable flag text, executable, and remaining imaging fields.

    Flags of `wsclean_command` that SKASim always sets itself have no effect there, so they are
    left out of the text and reported in `overridden`.
    """
    data = _mapping(imaging)
    command = data.get("wsclean_command") or "wsclean"
    try:
        tokens = split_wsclean_command(command)
    except ValueError:
        # Keep malformed command text so parse_extra can report its quoting error.
        tokens = []
    first_flag = next((i for i, token in enumerate(tokens) if _FLAG.match(token)), len(tokens))
    groups = flag_groups(tokens[first_flag:])
    args = [t for group in groups if _canonical(group[0]) not in _ALWAYS_ADDED for t in group]
    overridden = tuple(
        shlex.join(group) for group in groups if _canonical(group[0]) in _ALWAYS_ADDED
    )
    for flag, name in _FIELDS.items():
        value = data.get(name)
        if value is not None and value != []:
            args.extend(
                (flag, ",".join(map(str, value)) if isinstance(value, list) else str(value))
            )
    keep = {key: data[key] for key in _KEPT if data.get(key) is not None}
    extra = shlex.join(args)
    if not tokens and command.strip():
        extra = f"{command} {extra}".rstrip()
    return ImportedExtra(extra, shlex.join(tokens[:first_flag]) or "wsclean", keep, overridden)


def extra_checks(imaging: Sequence[Mapping[str, Any] | BaseModel]) -> list[DiagnosticCheck]:
    checks: list[DiagnosticCheck] = []
    for index, block in enumerate(imaging):
        data = _mapping(block)
        imported = extra_from_import(data)
        extra = data.get("extra", imported.extra)
        parsed = parse_extra(extra)
        tag = data.get("tag", "default")
        field = f"imaging[{index}]"

        def add(
            severity: CheckSeverity,
            source: str,
            code: str,
            message: str,
            tag: str = tag,
            field: str = field,
        ) -> None:
            checks.append(
                DiagnosticCheck(
                    severity=severity,
                    source=source,
                    message=f"[{tag}] {message}",
                    code=code,
                    field=field,
                )
            )

        if data.get("imager", "oskar-dirty") != "wsclean":
            if extra or imported.cmd != "wsclean" or imported.keep:
                add(
                    CheckSeverity.WARNING,
                    "Planner",
                    "ignored_wsclean_flags",
                    "The OSKAR dirty imager ignores WSClean flags.",
                )
            continue
        for spec in imported.overridden:
            add(
                CheckSeverity.WARNING,
                "SKASim runtime",
                "managed_wsclean_flag",
                f"{spec!r} in wsclean_command has no effect: SKASim adds its own "
                f"{spec.split()[0]} after it. Use the imaging fields to change it.",
            )
        for flag in dict.fromkeys(parsed.managed):
            if flag in ("-size", "-scale", "-name"):
                add(
                    CheckSeverity.WARNING,
                    "SKASim runtime",
                    "managed_wsclean_flag",
                    f"SKASim sets {flag} itself, so the one in the extra flags is not used. "
                    "Use the imaging fields to change the image size and cell.",
                )
        robust = data.get("robust")
        robust = parsed.managed_fields.get("robust", 0.0 if robust is None else robust)
        for spec in parsed.unsupported_weight:
            add(
                CheckSeverity.WARNING,
                "SKASim rule",
                "unsupported_wsclean_weight",
                f"{spec!r} is not used: SKASim always runs -weight briggs, here with robust "
                f"{robust:g}, and the estimates do the same. For natural weighting set robust "
                "to 5, for uniform weighting to -5 (-weight briggs 5 or -5).",
            )
        for flag in parsed.bad:
            add(
                CheckSeverity.ERROR,
                "Planner",
                "invalid_wsclean_flag",
                f"Cannot parse WSClean argument {flag!r}.",
            )
        if parsed.not_modelled:
            add(
                CheckSeverity.WARNING,
                "Planner",
                "wsclean_flags_not_in_estimates",
                f"The estimates do not include {', '.join(parsed.not_modelled)}. WSClean still "
                "gets them, so its beam, noise or CLEAN depth can differ. Check the spelling: "
                "WSClean stops at an option it does not know.",
            )
        if parsed.taper:
            add(
                CheckSeverity.INFO,
                "Planner",
                "wsclean_taper",
                f"The planner uses a {parsed.taper:g} arcsec Gaussian uv taper for estimates.",
            )
        if data.get("extra") and (parsed.fields or parsed.managed_fields):
            names = ", ".join([*parsed.managed_fields, *parsed.fields])
            add(
                CheckSeverity.INFO,
                "Planner",
                "mapped_wsclean_fields",
                f"Extra flags map to the imaging fields {names}.",
            )
        defaults = [
            flag
            for flag, name in (
                ("-local-rms", "local_rms"),
                ("-join-channels", "join_channels"),
                ("-multiscale", "multiscale"),
            )
            if data.get(name) is not False and flag not in parsed.passthrough
        ]
        if data.get("auto_threshold") is None and "auto_threshold" not in parsed.fields:
            defaults.append("-auto-threshold 0.3")
        if data.get("auto_mask") is None and "auto_mask" not in parsed.fields:
            defaults.append("-auto-mask 3.0")
        if defaults:
            joined = (
                defaults[0]
                if len(defaults) == 1
                else f"{', '.join(defaults[:-1])} and {defaults[-1]}"
            )
            add(
                CheckSeverity.INFO,
                "SKASim runtime",
                "wsclean_defaults",
                f"SKASim adds {joined} unless explicitly disabled or overridden.",
            )
    return checks


def pass_imaging_flags(run: Any, tag: str) -> ParsedExtra:
    """Parse WSClean flags for `tag` from both `wsclean_command` and `extra_flags`."""
    blk = next((b for b in run.config.imaging if b.tag == tag), None)
    if blk is None or blk.imager != "wsclean":
        return ParsedExtra()
    from_cmd = extra_from_import(blk).extra
    extra = (run.extra_flags or {}).get(tag, "")
    combined = f"{from_cmd} {extra}".strip()
    return parse_extra(combined) if combined else ParsedExtra()
