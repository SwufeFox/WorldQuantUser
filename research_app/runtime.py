"""Shared CLI contract, JSON output, input settings and authenticated sessions."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import machine_lib as ml
import research_config as config_io


VERSION = "4.0.0"


EXIT_CODES = {
    "OK": 0,
    "USAGE": 2,
    "INVALID_INPUT": 2,
    "CONFIRM_REQUIRED": 2,
    "AUTH_MISSING": 3,
    "AUTH_FAILED": 3,
    "AUTH_CAPTCHA": 3,
    "ACCESS_DENIED": 3,
    "RATE_LIMITED": 4,
    "SESSION_BUSY": 4,
    "SERVICE_ERROR": 4,
    "NOT_FOUND": 5,
    "SIMULATION_FAILED": 6,
    "SUBMIT_DISABLED": 7,
    "INTERRUPTED": 130,
}


ERROR_CODES = {
    "USAGE": "Bad command line; see `research_cli.py schema`.",
    "INVALID_INPUT": "A research file, expression or setting failed validation.",
    "CONFIRM_REQUIRED": "A submission was staged. Repeat the same request within the confirmation window.",
    "AUTH_MISSING": "No BRAIN credentials configured (environment or .env).",
    "AUTH_FAILED": "BRAIN rejected the configured credentials.",
    "AUTH_CAPTCHA": "BRAIN wants a captcha before issuing a session; wait, then retry.",
    "ACCESS_DENIED": "The BRAIN account lacks permission for this endpoint.",
    "NOT_FOUND": "An alpha id or endpoint does not exist for this account.",
    "RATE_LIMITED": "BRAIN rate limited us and the backoff budget ran out.",
    "SESSION_BUSY": "Another process is signing in to BRAIN; retry shortly.",
    "SERVICE_ERROR": "Network or HTTP failure while talking to BRAIN.",
    "SIMULATION_FAILED": "Every submitted simulation failed.",
    "SUBMIT_DISABLED": "Real submission is disabled by the submission policy.",
    "INTERRUPTED": "Cancelled by signal.",
}


METRIC_KEYS = ("sharpe", "fitness", "turnover", "returns", "drawdown", "margin",
               "longCount", "shortCount", "pnl")
_PROTECTED_OUTPUT_ARGS = ("freeze", "selection", "batch_path", "checkpoint", "resume", "recover", "emit",
                          "review_receipt", "pc_distribution", "seeds", "save_archive")


def parse_tags(raw):
    """Normalize comma- or space-separated tag arguments into a deduplicated list."""
    if raw is None:
        return None
    items = [raw] if isinstance(raw, str) else raw
    if not isinstance(items, (list, tuple)) or any(not isinstance(tag, str) for tag in items):
        raise CliError("INVALID_INPUT", "tags must be text",
                       "pass one or more string tags, e.g. --tags quality cashflow")
    tags = []
    for chunk in items:
        for part in chunk.replace(",", " ").split():
            cleaned = part.strip()
            if cleaned and cleaned not in tags:
                tags.append(cleaned)
    return tags


class CliError(Exception):
    """A failure we can explain: stable ``code``, message and optional hint."""

    def __init__(self, code, message, hint=None, details=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        # Optional structured payload so a caller can act on the failure without
        # re-deriving it from the message text.
        self.details = details

    @property
    def exit_code(self):
        return EXIT_CODES.get(self.code, 2)


class OutputConflict(CliError):
    """The error document must not be saved over the protected state either."""


def protect_output(args, *paths):
    """Reject ``--save`` when it targets durable state such as runs, daemon files, shelves, or seeds."""
    target = getattr(args, "save", None)
    if not target or target == "-":
        return
    destination = Path(target).expanduser().resolve()
    import research_paths
    root = Path(getattr(args, "research_dir", None) or research_paths.research_dir()).expanduser().resolve()
    for state_dir in (root / "runs", root / "daemon", root / "pnl", root / "simulation-slots", root / "submissions",
                      root / "cache" / "metadata"):
        if destination == state_dir or state_dir in destination.parents:
            raise OutputConflict(
                "INVALID_INPUT", "--save would overwrite durable workspace state or cache",
                "choose a response path outside the managed workspace directories",
                details={"protected_path": str(destination)},
            )
    from .buffer_cmd import buffer_path, seeds_path
    import alpha_registry
    protected = (
        *paths,
        *(getattr(args, name, None) for name in _PROTECTED_OUTPUT_ARGS),
        root / "workspace.db",
        root / "workspace.db-wal",
        root / "workspace.db-shm",
        root / "workspace.db-journal",
        root / "views.jsonl",
        root / "metadata-log.jsonl",
        root / alpha_registry.DEFAULT_FILENAME if hasattr(alpha_registry, "DEFAULT_FILENAME") else root / "alpha-registry.jsonl",
        buffer_path(args),
        seeds_path(args),
    )
    for path in protected:
        if path and destination == Path(path).expanduser().resolve():
            raise OutputConflict(
                "INVALID_INPUT", "--save would overwrite durable research state",
                "choose a response path distinct from the checkpoint, selection, shelf and seed metadata",
                details={"protected_path": str(destination)})


def _error_body(exc):
    """Build the error object, including details when the raiser supplied them."""
    body = {"code": exc.code, "message": exc.message, "hint": exc.hint}
    details = getattr(exc, "details", None)
    if details is not None:
        body["details"] = details
    return body


def emit(payload, compact=False, prepared=None):
    """Serialize once, then save atomically and write exactly the same document."""
    text = json.dumps(payload, ensure_ascii=False, indent=None if compact else 2,
                      separators=(",", ":") if compact else None, default=str) + "\n"
    if prepared:
        target, temporary = prepared
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, target)
    sys.stdout.write(text)
    sys.stdout.flush()
    return text


_QUIET = False


def note(message, *, force=False):
    """Human-facing diagnostics. Quiet mode suppresses progress, never errors."""
    if not _QUIET or force:
        sys.stderr.write(str(message) + "\n")
        sys.stderr.flush()


def make_event_sink(stream, verbose):
    """Build an ``on_event`` callback that emits JSON Lines to stderr."""
    if not stream:
        return None

    def sink(kind, payload):
        if kind == "polling" and not verbose:
            return
        record = {"event": kind}
        record.update(payload or {})
        note(json.dumps(record, ensure_ascii=False, default=str))

    return sink


def session_reader(args, *, deadline=None):
    """Open BRAIN on first use and share one re-login after an operation rejects the session."""
    session = None
    retried = False
    limits = {} if deadline is None else {"deadline": deadline}

    def run(work):
        nonlocal session, retried
        if session is None:
            session = ml.load_session(use_cache=not getattr(args, "no_cache", False),
                                      refresh=getattr(args, "relogin", False), **limits)
        try:
            return work(session)
        except ml.AuthError as exc:
            if retried or exc.code != "AUTH_FAILED":
                raise
            retried = True
            session = ml.load_session(use_cache=False, refresh=True, **limits)
            return work(session)

    return run


def with_session(args, work, *, deadline=None):
    """Run ``work(session)``, re-authenticating once if the session died."""
    return session_reader(args, deadline=deadline)(work)


def _looks_like_inline_expression(value):
    """True when a positional argument is an inline FASTEXPR snippet rather than a file path."""
    if not isinstance(value, str) or not value or value == "-":
        return False
    if "/" in value.partition("(")[0] or "\\" in value:
        return False
    if value.lower().endswith((".json", ".jsonl", ".py", ".txt", ".spec")):
        return False
    if "(" not in value or ")" not in value:
        return False
    try:
        return not Path(value).exists()
    except OSError:
        return True


def collect_alphas(args, metadata=None):
    """Merge inputs in order, optionally collecting research-file side metadata."""
    file_settings, alphas = {}, []
    raw_file = getattr(args, "file", None)
    inline_file_expr = raw_file if _looks_like_inline_expression(raw_file) else None
    paths = ([raw_file] if raw_file and inline_file_expr is None else [])
    paths.extend(getattr(args, "files", None) or [])
    if sum(str(path) == "-" for path in paths) > 1:
        raise CliError("INVALID_INPUT", "stdin (-) may be read only once",
                       "pass '-' at most once across positional, --file, and --files inputs")
    for path in paths:
        try:
            text = config_io.read_input_text(path)
            settings, entries = config_io.parse_research_text(text, source=str(path))
        except config_io.ResearchError as exc:
            raise CliError("INVALID_INPUT", str(exc),
                           "run `python research_cli.py schema` for the accepted research file shapes") from exc
        if metadata is not None and Path(path).suffix.lower() != ".py" and text.lstrip().startswith("{"):
            payload = json.loads(text)
            for key in ("legs", "legend", "note"):
                if payload.get(key) is not None:
                    metadata[key] = payload[key]
        file_settings.update(settings)
        alphas.extend(entries)
    if inline_file_expr is not None:
        alphas.append(inline_file_expr)
    if getattr(args, "expression", None) is not None:
        alphas.append(args.expression)
    expressions = getattr(args, "expr", None)
    if expressions is not None:
        alphas.extend([expressions] if isinstance(expressions, str) else expressions)
    if not alphas:
        raise CliError("USAGE", "no expressions supplied",
                       "pass an inline expression, a research file, --file, or --expr")
    return file_settings, alphas


def merge_settings(file_settings, args):
    """CLI flags win over the file, which wins over machine_lib defaults."""
    try:
        overrides = ml.normalize_setting_keys(file_settings)
    except ValueError as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "run `python research_cli.py schema` for valid simulation setting keys") from exc
    named = {
        "region": getattr(args, "region", None),
        "universe": getattr(args, "universe", None),
        "instrumentType": getattr(args, "instrument_type", None),
        "neutralization": getattr(args, "neutralization", None),
        "decay": getattr(args, "decay", None),
        "delay": getattr(args, "delay", None),
        "truncation": getattr(args, "truncation", None),
        "pasteurization": getattr(args, "pasteurization", None),
        "nanHandling": getattr(args, "nan_handling", None),
        "testPeriod": getattr(args, "test_period", None),
    }
    if getattr(args, "quick_mode", False):
        named["simulationMode"] = "QUICK"
    elif getattr(args, "full_mode", False):
        named["simulationMode"] = "FULL"
    explicit = {key: value for key, value in named.items() if value is not None}
    for key, value in getattr(args, "setting", None) or ():
        try:
            normalized = ml.normalize_setting_keys({key: value})
        except ValueError as exc:
            raise CliError("INVALID_INPUT", str(exc),
                           "pass --setting NAME=VALUE without conflicting aliases") from exc
        for canonical, item in normalized.items():
            if canonical in explicit and json.dumps(explicit[canonical], sort_keys=True) != json.dumps(item, sort_keys=True):
                raise CliError("INVALID_INPUT", "conflicting explicit values for setting %r" % canonical,
                               "use one value across --setting and named setting flags")
            explicit[canonical] = item
    overrides.update(explicit)
    try:
        return ml.resolve_settings(overrides)
    except ValueError as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "check setting types and values against `python research_cli.py schema`")


def _prepare_output(target):
    """Check the destination before a command can spend quota or change state."""
    if not target or target == "-":
        return None
    path = Path(target).expanduser().resolve()
    try:
        if path.is_dir() or (path.exists() and not os.access(path, os.W_OK)):
            raise OSError("destination is not a writable file")
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".%s." % path.name,
                                                 suffix=".tmp", dir=str(path.parent))
        os.close(descriptor)
    except OSError as exc:
        raise CliError("INVALID_INPUT", "cannot save output to %s: %s" % (path, exc),
                       "choose a writable --save path, or use --save - for stdout") from exc
    return path, Path(temporary)
