"""CLI execution boundary: workspace, output, error envelopes and exit codes."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
from functools import cache

os.environ.setdefault("POLARS_MAX_THREADS", "2")

import machine_lib as ml
import research_paths

from . import app_socket, runtime
from .parser import JsonArgumentParser, _add_common_args, _help_document, application_parser
from .runtime import CliError, EXIT_CODES, _error_body, _prepare_output, emit, make_event_sink, note

_REQUEST_SINGLE_PATH_ATTRS = (
    "registry",
    "buffer",
    "seeds",
    "selection",
    "freeze",
    "criteria",
    "batch",
    "spec",
    "recipe",
    "ledger",
    "vault",
    "out",
    "out_dir",
    "emit",
    "cards",
    "add",
    "denylist",
)


def _normalize_request_paths(options) -> None:
    """Resolve relative CLI path arguments against the request-scoped working directory."""
    if getattr(options, "research_dir", None) is not None:
        options.research_dir = str(research_paths.resolve_request_path(options.research_dir))
    if not research_paths.has_scoped_cwd():
        return
    command = getattr(options, "command", None)
    for attr in _REQUEST_SINGLE_PATH_ATTRS:
        if attr == "selection" and command == "super":
            continue
        val = getattr(options, attr, None)
        if isinstance(val, str) and val and val != "-":
            setattr(options, attr, str(research_paths.resolve_request_path(val)))
    raw_file = getattr(options, "file", None)
    if (
        isinstance(raw_file, str)
        and raw_file
        and raw_file != "-"
        and not runtime._looks_like_inline_expression(raw_file)
    ):
        options.file = str(research_paths.resolve_request_path(raw_file))
    raw_files = getattr(options, "files", None)
    if isinstance(raw_files, list):
        options.files = [
            str(research_paths.resolve_request_path(item))
            if isinstance(item, str) and item and item != "-"
            else item
            for item in raw_files
        ]


def _dispatch(args):
    """Validate common argument constraints, configure logging and caches, and invoke command."""
    runtime.protect_output(args)
    for name, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            args._parser.error(f"--{name.replace('_', '-')} must be finite")
        if name in {"limit", "offset", "top", "days", "tail_tokens", "min_members",
                    "min_shared", "min_overlap", "peer_limit"} and value is not None and value < 0:
            raise CliError("INVALID_INPUT", f"--{name.replace('_', '-')} must be zero or greater",
                           "use a non-negative value")
    if not getattr(args, "func", None):
        args.command = getattr(args, "command", None) or "help"
        return _help_document(args._parser)
    sink = make_event_sink(getattr(args, "stream", False), getattr(args, "verbose", False))
    ml.configure_metadata_cache(
        max_age=getattr(args, "meta_max_age", None),
        refresh=getattr(args, "refresh_meta", None),
    )
    return args.func(args, sink)


@cache
def _output_parser():
    common = JsonArgumentParser(prog="research_cli.py", add_help=False, common=False)
    _add_common_args(common)
    for key in runtime._PROTECTED_OUTPUT_ARGS:
        common.add_argument("--" + key.replace("_", "-"), default=argparse.SUPPRESS)
    return common


def _normalize_subparser_double_dash(arguments: list[str]) -> list[str]:
    """Normalize ``<cmd> -- <sub>`` for Python 3.12 argparse subparsers (e.g. ``daemon -- reload``)."""
    cmd, sub = app_socket.extract_cmd_pair(arguments)
    if cmd == "daemon" and sub in {"start", "stop", "status", "config", "ping", "reload", "migrate", "_serve"}:
        out: list[str] = []
        seen_cmd = False
        stripped = False
        for idx, tok in enumerate(arguments):
            if not seen_cmd and tok == "daemon":
                seen_cmd = True
                out.append(tok)
                continue
            if seen_cmd and not stripped and tok == "--" and idx + 1 < len(arguments) and arguments[idx + 1] == sub:
                stripped = True
                continue
            out.append(tok)
        return out
    return arguments


def main(argv=None):
    """One boundary for parsing, workspace selection, saving and error envelopes."""

    arguments = _normalize_subparser_double_dash(
        app_socket.strip_no_daemon(list(sys.argv[1:] if argv is None else argv))
    )
    options = argparse.Namespace(save=None, compact=False, quiet=False, research_dir=None,
                                 command="help")
    prepared = None
    save_allowed = True
    code = EXIT_CODES["OK"]
    with contextlib.ExitStack() as stack:
        stack.enter_context(ml.scoped_diagnostic_handler(note))
        stack.enter_context(ml.scoped_metadata_cache())
        try:
            try:
                # Read only common options first into a scratch namespace so errors honour
                # --save/--compact without shadowing the main parser's `_parser` default.
                common_options = argparse.Namespace(save=None, compact=False, quiet=False, research_dir=None)
                _output_parser().parse_known_args(arguments, namespace=common_options)
                for key in ("save", "compact", "quiet", "research_dir", *runtime._PROTECTED_OUTPUT_ARGS):
                    if hasattr(common_options, key):
                        setattr(options, key, getattr(common_options, key))
                stack.enter_context(runtime.scoped_quiet(options.quiet))
                if options.research_dir is not None:
                    resolved_dir = stack.enter_context(research_paths.scoped_research_dir(options.research_dir))
                    options.research_dir = resolved_dir
                prepared = _prepare_output(options.save)
                parser = application_parser()
                parser.parse_args(arguments, namespace=options)
                _normalize_request_paths(options)
                if options.research_dir is not None:
                    stack.enter_context(research_paths.scoped_research_dir(options.research_dir))
                data = _dispatch(options)
                payload = {"ok": True, "command": options.command, "data": data}
                if (
                    isinstance(data, dict)
                    and isinstance(data.get("exit_code"), int)
                    and not isinstance(data.get("exit_code"), bool)
                ):
                    code = data["exit_code"]
            except CliError as exc:
                error = exc
                try:
                    runtime.protect_output(options)
                except runtime.OutputConflict as conflict:
                    error = conflict
                save_allowed = not isinstance(error, runtime.OutputConflict)
                payload = {"ok": False, "command": getattr(error, "command", options.command),
                           "error": _error_body(error)}
                if getattr(error, "data", None) is not None:
                    payload["data"] = error.data
                code = error.exit_code
            except ml.BrainError as exc:
                error_code = getattr(exc, "code", "SERVICE_ERROR")
                if error_code == "AUTH_FAILED" and ml.invalidate_session():
                    note(f"session cache cleared after {error_code}")
                payload = {"ok": False, "command": options.command,
                           "error": {"code": error_code, "message": str(exc),
                                     "hint": getattr(exc, "hint", None)}}
                if getattr(exc, "details", None) is not None:
                    payload["error"]["details"] = exc.details
                code = EXIT_CODES.get(error_code, EXIT_CODES["SERVICE_ERROR"])
            except KeyboardInterrupt:
                payload = {"ok": False, "command": options.command,
                           "error": {"code": "INTERRUPTED", "message": "cancelled", "hint": None}}
                code = EXIT_CODES["INTERRUPTED"]
            except Exception as exc:
                error = {"code": "SERVICE_ERROR", "message": f"{type(exc).__name__}: {exc}",
                         "hint": "unexpected failure; see stderr for the traceback"}
                import traceback
                traceback.print_exc(file=sys.stderr)
                payload = {"ok": False, "command": options.command, "error": error}
                code = EXIT_CODES["SERVICE_ERROR"]

            try:
                emit(payload, compact=options.compact, prepared=prepared if save_allowed else None)
            except OSError as exc:
                payload = {"ok": False, "command": options.command,
                           "error": {"code": "INVALID_INPUT", "message": f"cannot write output: {exc}",
                                     "hint": "choose a writable --save path"}}
                emit(payload, compact=options.compact)
                code = EXIT_CODES["INVALID_INPUT"]
            if not payload["ok"]:
                error = payload["error"]
                note(f"{error['code']}: {error['message']}", force=True)
                if error.get("hint"):
                    note(error["hint"], force=True)
            return code
        finally:
            if prepared:
                prepared[1].unlink(missing_ok=True)
