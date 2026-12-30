"""Command-line interface for skasim-planner."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import socket
import sys
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .errors import error_text

# Mirrors skasim_adapter.DEFAULT_MIN_ELEVATION_DEG; not imported here because numpy must load
# only after the serve thread limits are set.
_DEFAULT_MIN_EL_DEG = 15.0

_THREAD_ENV_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
_EXPLICIT_THREAD_ENV_VARS = (*_THREAD_ENV_VARS, "SKASIM_FFT_THREADS")


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid positive integer: {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("--threads must be >= 1")
    return parsed


def _seconds(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number of seconds: {value!r}") from exc
    if not 0 <= parsed < float("inf"):
        raise argparse.ArgumentTypeError("must be 0 or a positive number of seconds")
    return parsed


def _default_serve_threads() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def _configure_serve_threads(threads: int | None) -> int | None:
    """Configure BLAS and FFT thread limits before numpy is imported.

    Precedence:
    1. Explicit ``--threads N``: sets ``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS``,
       ``MKL_NUM_THREADS``, and ``SKASIM_FFT_THREADS`` to ``N``.
    2. Existing user environment variables (``OPENBLAS_NUM_THREADS``, ``OMP_NUM_THREADS``,
       ``MKL_NUM_THREADS``, and ``SKASIM_FFT_THREADS``): preserved untouched.
    3. Default: when none of the three BLAS variables is set, caps ``OPENBLAS_NUM_THREADS``
       at ``min(8, os.cpu_count())`` to avoid oversubscription on many-core hosts.
    """
    if threads is not None:
        if threads < 1:
            raise ValueError("--threads must be >= 1")
        val = str(int(threads))
        for var in _EXPLICIT_THREAD_ENV_VARS:
            os.environ[var] = val
        return int(threads)
    if not any(os.environ.get(var) for var in _THREAD_ENV_VARS):
        cap = _default_serve_threads()
        os.environ["OPENBLAS_NUM_THREADS"] = str(cap)
        return cap
    return None


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _listen(host: str, port: int) -> socket.socket:
    """Open the server's socket. Port 0 picks a free one; a port already in use raises OSError."""
    info = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)[0]
    sock = socket.socket(*info[:3])
    try:
        if os.name != "nt":  # on Windows this option would let two servers share one port
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(info[4])
        sock.listen()
    except OSError:
        sock.close()
        raise
    return sock


def _display_url(host: str, port: int) -> str:
    host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    host = args.host
    # Bind first: the address is only announced (and the browser opened) once it is ours.
    try:
        sock = _listen(host, args.port)
    except (OSError, OverflowError) as exc:
        hint = " Choose another --port, or omit it to use a free one." if args.port > 0 else ""
        print(
            f"Error: cannot listen on {host} port {args.port}: {error_text(exc)}.{hint}",
            file=sys.stderr,
        )
        return 1
    port = int(sock.getsockname()[1])
    own_machine = _is_loopback_host(host)
    allow_local = own_machine and not args.disable_local_paths
    ttl = args.session_ttl
    if ttl is None:  # on the user's own machine, sessions last as long as the server
        ttl = 0.0 if own_machine else 3600.0
    app = create_app(
        allow_local_paths=allow_local,
        max_upload_bytes=int(args.max_upload_mb * 1024 * 1024),
        session_ttl_seconds=ttl or None,
        max_sessions=args.max_sessions,
    )
    url = _display_url(host, port)
    print(f"skasim-planner v{__version__} listening on {url}", flush=True)
    if not args.no_browser and own_machine:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level=args.log_level))
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        pass
    return 0 if server.started else 1


def _cmd_validate(args: argparse.Namespace) -> int:
    from .skasim_adapter import DUMP_TIME_S, import_skasim_config, resolve_run, sanitize_skasim_json

    path = Path(args.config)
    if not path.is_file():
        print(f"Error: config file not found: {path}", file=sys.stderr)
        return 2
    try:
        raw_text = path.read_text(encoding="utf-8")
        sanitized, dump_time_s, compat_checks = sanitize_skasim_json(raw_text)
        cfg, _ = import_skasim_config(sanitized, base_dir=path.parent)
        run = resolve_run(
            cfg,
            track_mode=args.track_mode,
            low_model=args.low_model,
            beam_model=args.beam_model,
            dump_time_s=dump_time_s if dump_time_s is not None else DUMP_TIME_S,
            base_dir=path.parent,
            min_el_deg=args.min_el,
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"valid": False, "error": error_text(exc)}, indent=2))
        else:
            print(f"Validation error: {error_text(exc)}", file=sys.stderr)
        return 1

    all_checks = (*compat_checks, *run.checks)
    has_errors = any(
        (c.severity.value if hasattr(c.severity, "value") else str(c.severity)) == "error"
        for c in all_checks
    )
    if args.json:
        payload = {
            "valid": not has_errors,
            "telescope": run.array.name,
            "n_timesteps": run.n_timesteps,
            "n_timesteps_up": run.n_timesteps_up,
            "on_source_time_s": run.on_source_time_s,
            "min_el_deg": run.min_el_deg,
            "checks": [
                {
                    "severity": c.severity.value
                    if hasattr(c.severity, "value")
                    else str(c.severity),
                    "source": c.source,
                    "code": c.code,
                    "field": c.field,
                    "message": c.message,
                }
                for c in all_checks
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        status = "INVALID" if has_errors else "OK"
        print(
            f"[{status}] {run.array.name} | {run.config.observation.frequency_mhz:g} MHz "
            f"(BW {run.grid.bandwidth_mhz:g} MHz, {run.grid.n_channels} ch) | "
            f"{run.n_timesteps} dumps"
        )
        for c in all_checks:
            sev = c.severity.value if hasattr(c.severity, "value") else str(c.severity)
            print(f"  [{sev.upper()}] ({c.source}) {c.message}")
    return 1 if has_errors else 0


def _cmd_estimate(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from .estimate import estimate_observation
    from .export import build_summary_dict, render_summary_markdown
    from .skasim_adapter import DUMP_TIME_S, import_skasim_config, resolve_run, sanitize_skasim_json

    path = Path(args.config)
    if not path.is_file():
        print(f"Error: config file not found: {path}", file=sys.stderr)
        return 2
    try:
        raw_text = path.read_text(encoding="utf-8")
        sanitized, dump_time_s, compat_checks = sanitize_skasim_json(raw_text)
        cfg, _ = import_skasim_config(sanitized, base_dir=path.parent)
        run = resolve_run(
            cfg,
            track_mode=args.track_mode,
            low_model=args.low_model,
            beam_model=args.beam_model,
            dump_time_s=dump_time_s if dump_time_s is not None else DUMP_TIME_S,
            base_dir=path.parent,
            min_el_deg=args.min_el,
        )
        if compat_checks:
            run = replace(run, checks=(*compat_checks, *run.checks))
        est = estimate_observation(
            run,
            tag=args.imaging_pass,
            gridding=args.gridding,
            exact=args.exact,
        )
    except Exception as exc:
        print(f"Estimate error: {error_text(exc)}", file=sys.stderr)
        return 1

    if args.json:
        summary = build_summary_dict(
            run, est, title=path.stem, exact=args.exact, gridding=args.gridding
        )
        print(json.dumps(summary, indent=2))
    elif args.markdown:
        print(
            render_summary_markdown(
                run, est, title=path.stem, exact=args.exact, gridding=args.gridding
            )
        )
    else:
        print(
            f"{run.array.name} | pass={est.tag} | "
            f'PSF {est.maj_arcsec:.2f}" x {est.min_arcsec:.2f}" (PA {est.pa_deg:.1f} deg) | '
            f"factor x{est.weighting_factor:.2f}"
        )
        if est.continuum_rms_jy is None:
            print("  Noise level requires an OSKAR simulation.")
        elif not est.continuum_rms_jy:
            print("  No thermal noise in this plan, so no sensitivity.")
        else:
            print(
                f"  Natural rms: {est.natural_rms_jy * 1e6:.3g} uJy/beam | "
                f"Continuum rms: {est.continuum_rms_jy * 1e6:.3g} uJy/beam | "
                f"Channel rms: {est.channel_rms_jy * 1e6:.3g} uJy/beam"
            )
        pb_provenance = (
            "SKASim rule" if run.beam_model == "skasim" else est.pb_provenance.value.capitalize()
        )
        print(
            f"  PB FWHM: {est.pb_fwhm_deg * 60:.2f}' ({pb_provenance}) | "
            f"LAS: {est.las_arcsec / 60:.2f}' | "
            f"MS size: {est.ms_size_bytes / 1e9:.3g} GB | "
            f"Dumps: {est.n_timesteps}"
            + (
                f" ({est.n_timesteps_up} above {est.min_el_deg:g} deg, "
                f"{est.on_source_time_s / 3600:.3g} h on source)"
                if est.n_timesteps_up != est.n_timesteps
                else ""
            )
        )
    # The summaries list the checks too. Failed ones also go to standard error, whatever the format,
    # so that they are seen when the output is piped or saved.
    for check in est.checks:
        if check.severity.value == "error":
            print(f"[ERROR] ({check.source}) {check.message}", file=sys.stderr)
    return 0


def _cmd_wsclean_commands(args: argparse.Namespace) -> int:
    from .skasim_adapter import import_skasim_config, resolve_run
    from .wsclean import wsclean_commands_payload

    path = Path(args.config)
    if not path.is_file():
        print(f"Error: config file not found: {path}", file=sys.stderr)
        return 2
    try:
        cfg, _ = import_skasim_config(path.read_text(encoding="utf-8"), base_dir=path.parent)
        run = resolve_run(cfg, base_dir=path.parent)
        payload = wsclean_commands_payload(run, title=cfg.title or path.stem)
    except Exception as exc:
        print(f"WSClean commands error: {error_text(exc)}", file=sys.stderr)
        return 1
    if args.json:
        text = json.dumps(payload, indent=2) + "\n"
    elif args.text:
        text = payload["text"]
    else:
        text = payload["script"]
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skasim-planner",
        description="Fast radio interferometry observation planner and SKASim configuration tool.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Start the local web server and open the UI.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=0, help="Bind port (0 picks a free port).")
    p_serve.add_argument("--no-browser", action="store_true", help="Do not open a browser window.")
    p_serve.add_argument(
        "--disable-local-paths",
        action="store_true",
        help="Disable local filesystem model loading even on localhost.",
    )
    p_serve.add_argument("--max-upload-mb", type=float, default=256.0)
    p_serve.add_argument(
        "--session-ttl",
        type=_seconds,
        metavar="SECONDS",
        help="Forget a page's sky models after this idle time; 0 keeps them as long as the server "
        "runs (default: 0 on localhost, 3600 on other hosts).",
    )
    p_serve.add_argument(
        "--max-sessions",
        type=_positive_int,
        default=64,
        metavar="N",
        help="Sessions kept at once; a new one replaces the least recently used (default: 64).",
    )
    p_serve.add_argument("--log-level", default="warning")
    p_serve.add_argument(
        "--threads",
        type=_positive_int,
        default=None,
        help=(
            "BLAS/FFT worker thread limit. Precedence: (1) explicit --threads N "
            "(sets OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS and "
            "SKASIM_FFT_THREADS before numpy imports), (2) user env vars "
            "(OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS, SKASIM_FFT_THREADS), "
            "(3) default min(8, os.cpu_count())."
        ),
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_val = sub.add_parser("validate", help="Validate a SKASim JSON configuration.")
    p_val.add_argument("config", help="Path to SKASim JSON config.")
    p_val.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_val.add_argument(
        "--track-mode",
        default="centred",
        choices=("centred", "skasim_culmination_start"),
    )
    p_val.add_argument(
        "--low-model",
        default="braun2019_anchored",
        choices=("braun2019_anchored", "skasim_flat", "poc_v21"),
    )
    p_val.add_argument("--beam-model", choices=("physical", "skasim"), default="physical")
    p_val.add_argument(
        "--min-el",
        type=float,
        default=_DEFAULT_MIN_EL_DEG,
        help="Minimum elevation (deg); the planner excludes track time below it.",
    )
    p_val.set_defaults(func=_cmd_validate)

    p_est = sub.add_parser(
        "estimate", help="Compute sensitivity, PSF, and diagnostics for a config."
    )
    p_est.add_argument("config", help="Path to SKASim JSON config.")
    p_est.add_argument("--pass", dest="imaging_pass", default=None, help="Imaging pass tag.")
    p_est.add_argument("--exact", action="store_true", help="Compute over every time dump.")
    p_est.add_argument(
        "--gridding",
        default="kaiser_bessel",
        choices=("kaiser_bessel", "nearest"),
    )
    p_est.add_argument(
        "--min-el",
        type=float,
        default=_DEFAULT_MIN_EL_DEG,
        help="Minimum elevation (deg); the planner excludes track time below it.",
    )
    p_est.add_argument(
        "--track-mode",
        default="centred",
        choices=("centred", "skasim_culmination_start"),
    )
    p_est.add_argument(
        "--low-model",
        default="braun2019_anchored",
        choices=("braun2019_anchored", "skasim_flat", "poc_v21"),
    )
    p_est.add_argument("--json", action="store_true", help="Emit structured JSON summary.")
    p_est.add_argument("--markdown", action="store_true", help="Emit Markdown summary report.")
    p_est.add_argument("--beam-model", choices=("physical", "skasim"), default="physical")
    p_est.set_defaults(func=_cmd_estimate)

    p_ws = sub.add_parser(
        "wsclean-commands",
        help="Print the WSClean command SKASim runs for each imaging pass of a config.",
    )
    p_ws.add_argument("config", help="Path to SKASim JSON config.")
    p_ws_fmt = p_ws.add_mutually_exclusive_group()
    p_ws_fmt.add_argument(
        "--json", action="store_true", help="Emit JSON (argv and command for each pass)."
    )
    p_ws_fmt.add_argument(
        "--text", action="store_true", help="Emit only the commands, without the script lines."
    )
    p_ws.add_argument(
        "-o", "--output", default=None, help="Write to this file instead of standard output."
    )
    p_ws.set_defaults(func=_cmd_wsclean_commands)

    for command in (p_serve, p_val, p_est, p_ws):
        command.add_argument(
            "--tm-dir", help="Search path for OSKAR .tm layouts (colon-separated)."
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Default subcommand to `serve` when invoked with no subcommand (and no --help/--version).
    if not raw_argv or (
        raw_argv[0].startswith("-") and raw_argv[0] not in ("-h", "--help", "--version")
    ):
        raw_argv = ["serve", *raw_argv]
    args = parser.parse_args(raw_argv)
    if args.command == "serve":
        _configure_serve_threads(args.threads)
    if args.tm_dir is not None:
        os.environ["SKASIM_TM_DIR"] = args.tm_dir
        from .registry import _arrays

        _arrays.cache_clear()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
