"""CLI execution boundary: workspace, output, error envelopes and exit codes."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from functools import cache

import machine_lib as ml
import research_paths

from . import runtime
from .parser import JsonArgumentParser, _add_common_args, _help_document, application_parser
from .runtime import CliError, EXIT_CODES, _error_body, _prepare_output, emit, make_event_sink, note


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


def main(argv=None):
    """One boundary for parsing, workspace selection, saving and error envelopes."""

    arguments = list(sys.argv[1:] if argv is None else argv)
    options = argparse.Namespace(save=None, compact=False, quiet=False, research_dir=None,
                                 command="help")
    prepared = None
    save_allowed = True
    previous_quiet = runtime._QUIET
    previous_directory = os.environ.get(research_paths.ENV_VAR)
    previous_policy = ml.metadata_cache_policy()
    previous_handler = ml.set_diagnostic_handler(note)
    code = EXIT_CODES["OK"]
    try:
        try:
            # Read only common options first into a scratch namespace so errors honour
            # --save/--compact without shadowing the main parser's `_parser` default.
            common_options = argparse.Namespace(save=None, compact=False, quiet=False, research_dir=None)
            _output_parser().parse_known_args(arguments, namespace=common_options)
            for key in ("save", "compact", "quiet", "research_dir", *runtime._PROTECTED_OUTPUT_ARGS):
                if hasattr(common_options, key):
                    setattr(options, key, getattr(common_options, key))
            runtime._QUIET = options.quiet
            if options.research_dir is not None:
                os.environ[research_paths.ENV_VAR] = str(Path(options.research_dir).expanduser().resolve())
            prepared = _prepare_output(options.save)
            parser = application_parser()
            parser.parse_args(arguments, namespace=options)
            data = _dispatch(options)
            payload = {"ok": True, "command": options.command, "data": data}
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
            if isinstance(exc, ModuleNotFoundError) and exc.name == "bs4":
                error = {"code": "SERVICE_ERROR", "message": "缺少 HTML 解析依赖 bs4。forum 子命令自带解析，不需要它。",
                         "hint": "python -m pip install beautifulsoup4",
                         "details": {"missing_module": exc.name}}
            else:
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
        ml.set_diagnostic_handler(previous_handler)
        if prepared:
            prepared[1].unlink(missing_ok=True)
        runtime._QUIET = previous_quiet
        ml.configure_metadata_cache(**previous_policy)
        if previous_directory is None:
            os.environ.pop(research_paths.ENV_VAR, None)
        else:
            os.environ[research_paths.ENV_VAR] = previous_directory
