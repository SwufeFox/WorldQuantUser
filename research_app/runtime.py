"""Shared CLI contract, JSON output, input settings and authenticated sessions."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import json
import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import machine_lib as ml
import research_config as config_io
import research_paths
from cli_contract import CliError, EXIT_CODES as EXIT_CODES, json_document
from cli_contract import error_body as _error_body  # noqa: F401 - re-exported for research_app.app


VERSION = "4.0.0"


ERROR_CODES = {
    "USAGE": "Bad command line; see `research_cli.py schema`.",
    "INVALID_INPUT": "A research file, expression or setting failed validation.",
    "CONFIRM_REQUIRED": "An explicit confirmation is required before submission.",
    "AUTH_MISSING": "No BRAIN credentials configured (environment or .env).",
    "AUTH_FAILED": "BRAIN rejected the configured credentials.",
    "AUTH_CAPTCHA": "BRAIN wants a captcha before issuing a session; wait, then retry.",
    "ACCESS_DENIED": "The BRAIN account lacks permission for this endpoint.",
    "NOT_FOUND": "An alpha id or endpoint does not exist for this account.",
    "RATE_LIMITED": "BRAIN rate limited us and the backoff budget ran out.",
    "SESSION_BUSY": "Another process is signing in to BRAIN; retry shortly.",
    "SERVICE_ERROR": "Network or HTTP failure while talking to BRAIN.",
    "CORRELATION_PENDING": "BRAIN has yet to return a correlation result.",
    "CORRELATION_ERROR": "BRAIN reported a production correlation computation error.",
    "quick_not_checkable": "The Alpha is a QUICK result and must be simulated in FULL for live checks.",
    "SIMULATION_FAILED": "Every submitted simulation failed.",
    "SUBMIT_DISABLED": "Real submission is disabled by the submission policy.",
    "GATE_SKIPPED": "The offline gate completed and --fail-on-skip found skipped arms; stdout contains the gate summary.",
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


def parse_id_list(values):
    """Split space- or comma-separated IDs while preserving first-seen order."""
    items = (values,) if isinstance(values, str) else (values or ())
    ids = []
    for value in items:
        for part in str(value).replace(",", " ").split():
            if part and part not in ids:
                ids.append(part)
    return ids


def load_criteria_overrides(path, defaults, label, hint=None):
    """Load optional JSON criteria overrides over ``defaults``, refusing unreadable files."""
    criteria = dict(defaults)
    source = "defaults"
    if path:
        resolved = research_paths.resolve_request_path(path)
        if resolved.exists():
            try:
                with open(resolved, encoding="utf-8") as handle:
                    payload = json.load(handle)
            except (OSError, ValueError) as exc:
                if hint:
                    raise ValueError(f"{label} {path} is unreadable ({exc}); {hint}") from exc
                raise ValueError(f"{label} {path} is unreadable: {exc}") from exc
            if isinstance(payload, dict):
                criteria.update({k: v for k, v in payload.items() if k in defaults})
                source = str(resolved) if research_paths.has_scoped_cwd() else path
    return criteria, source


class OutputConflict(CliError):
    """The error document must not be saved over the protected state either."""


def protect_output(args, *paths):
    """Reject ``--save`` when it targets durable state such as runs, daemon files, shelves, or seeds."""
    target = getattr(args, "save", None)
    if not target or target == "-":
        return
    destination = research_paths.resolve_request_path(target)
    root = research_paths.resolve_request_path(getattr(args, "research_dir", None) or research_paths.research_dir())
    for state_dir in (root / "runs", root / "daemon", root / "pnl", root / "simulation-slots", root / "submissions",
                      root / "cache"):
        if destination == state_dir or state_dir in destination.parents:
            raise OutputConflict(
                "INVALID_INPUT", "--save would overwrite durable workspace state or cache",
                "choose a response path outside the managed workspace directories",
                details={"protected_path": str(destination)},
            )
    from .buffer_cmd import buffer_path, seeds_path
    protected = (
        *paths,
        *(getattr(args, name, None) for name in _PROTECTED_OUTPUT_ARGS),
        root / "workspace.db",
        root / "workspace.db-wal",
        root / "workspace.db-shm",
        root / "workspace.db-journal",
        root / "views.jsonl",
        root / "metadata-log.jsonl",
        root / "claims.jsonl",
        root / "alpha-registry.jsonl",
        buffer_path(args),
        seeds_path(args),
    )
    for path in protected:
        if path and destination == research_paths.resolve_request_path(path):
            raise OutputConflict(
                "INVALID_INPUT", "--save would overwrite durable research state",
                "choose a response path distinct from the checkpoint, selection, shelf and seed metadata",
                details={"protected_path": str(destination)})


def emit(payload, compact=False, prepared=None):
    """Serialize once, then save atomically and write exactly the same document."""
    text = json_document(payload, compact=compact)
    if prepared:
        target, temporary = prepared
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, target)
    sys.stdout.write(text)
    sys.stdout.flush()
    return text


_QUIET = False
_QUIET_VAR: ContextVar[bool | None] = ContextVar("wqu_runtime_quiet", default=None)
_STDERR_LOCK = threading.Lock()


def is_quiet() -> bool:
    """Return True when quiet mode is enabled for the current request or process."""
    scoped = _QUIET_VAR.get()
    return bool(_QUIET) if scoped is None else bool(scoped)


@contextlib.contextmanager
def scoped_quiet(quiet: bool | None):
    """Temporarily bind request-scoped quiet mode without mutating ``runtime._QUIET``."""
    if quiet is None:
        yield is_quiet()
        return
    token = _QUIET_VAR.set(bool(quiet))
    try:
        yield bool(quiet)
    finally:
        _QUIET_VAR.reset(token)


def note(message, *, force=False):
    """Human-facing diagnostics. Quiet mode suppresses progress, never errors."""
    if not is_quiet() or force:
        with _STDERR_LOCK:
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
    lock = threading.Lock()
    limits = {} if deadline is None else {"deadline": deadline}

    def run(work):
        nonlocal session, retried
        with lock:
            if session is None:
                session = ml.load_session(use_cache=not getattr(args, "no_cache", False),
                                          refresh=getattr(args, "relogin", False), **limits)
            current = session
        try:
            return work(ml.resolve_thread_session(current))
        except ml.AuthError as exc:
            if exc.code != "AUTH_FAILED":
                raise
            with lock:
                if current is session:
                    if retried:
                        raise
                    retried = True
                    session = ml.load_session(use_cache=False, refresh=True, **limits)
                refreshed = session
            return work(ml.resolve_thread_session(refreshed))

    return run


def with_session(args, work, *, deadline=None):
    """Run ``work(session)``, re-authenticating once if the session died."""
    return session_reader(args, deadline=deadline)(work)


def parse_retry_after(
    raw: object,
    default: float,
    bounds: tuple[float, float] | None = None,
) -> float:
    """Parse an HTTP ``Retry-After`` header (delta-seconds or HTTP-date) defensively."""
    from datetime import datetime, UTC
    from email.utils import parsedate_to_datetime

    value: float | None = None
    if raw is not None:
        text = str(raw).strip()
        if text:
            try:
                parsed_num = float(text)
                if math.isfinite(parsed_num):
                    value = parsed_num
            except ValueError:
                try:
                    dt = parsedate_to_datetime(text)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=UTC)
                    delta = (dt.astimezone(UTC) - datetime.now(UTC)).total_seconds()
                    if math.isfinite(delta):
                        value = max(0.0, delta)
                except (TypeError, ValueError, OverflowError):
                    value = None
    if value is None or not math.isfinite(value):
        value = float(default)
    if bounds is not None:
        lo, hi = bounds
        value = min(max(value, lo), hi)
    return value


def get_json_with_retry(
    sess, url: str, *, timeout: float = 30, attempts: int | None = None, deadline: float | None = None,
    on_401=None, retry_after_statuses: tuple[int, ...] | None = None, retry_after_default: float = 2.0,
    retry_after_bounds: tuple[float, float] = (1.0, 8.0), fallback_sleep: float = 2.0,
    catch_exceptions: tuple[type[BaseException], ...] = (Exception,), catch_response_errors: bool = False,
    expect_dict: bool = False, accept=None, sleep_fn=None, status_sink: list | None = None,
):
    """GET JSON from ``url`` with bounded attempts/deadline, optional 401 refresh, and Retry-After backoff.

    ``deadline``, when provided, is compared against wall-clock ``time.time()``.
    Optional ``accept(payload)`` predicate allows retrying incomplete HTTP 200 payloads.
    """
    sleeper = time.sleep if sleep_fn is None else sleep_fn
    max_attempts = 1 if (deadline is None and attempts is None) else attempts
    attempt = 0
    while (deadline is None or time.time() < deadline) and (max_attempts is None or attempt < max_attempts):
        attempt += 1
        try:
            resp = sess.get(url, timeout=timeout)
        except (ml.AuthError, ml.MissingCredentials):
            raise
        except catch_exceptions as exc:
            if status_sink is not None:
                status_sink[:] = [str(exc)[:60]]
            sleeper(fallback_sleep)
            continue
        try:
            if status_sink is not None:
                status_sink[:] = [resp.status_code]
            if on_401 is not None and resp.status_code == 401:
                sess = on_401(sess)
                continue
            if resp.status_code == 200 and resp.text.strip():
                try:
                    payload = resp.json()
                except ValueError as exc:
                    if status_sink is not None:
                        status_sink[:] = [f"invalid JSON ({str(exc)[:40]})"]
                    sleeper(fallback_sleep)
                    continue
                if expect_dict and not isinstance(payload, dict):
                    if status_sink is not None:
                        status_sink[:] = [f"non-dict JSON ({type(payload).__name__})"]
                    sleeper(fallback_sleep)
                    continue
                if accept is None or accept(payload):
                    return sess, payload
            if retry_after_statuses is None or resp.status_code in retry_after_statuses:
                sleeper(
                    parse_retry_after(
                        resp.headers.get("Retry-After"),
                        retry_after_default,
                        retry_after_bounds,
                    )
                )
                continue
        except (ml.AuthError, ml.MissingCredentials):
            raise
        except (catch_exceptions if catch_response_errors else ()) as exc:
            if status_sink is not None:
                status_sink[:] = [str(exc)[:60]]
        sleeper(fallback_sleep)
    return sess, None


TERMINAL_SIM_STATUSES = ("COMPLETE", "WARNING", "ERROR", "FAIL", "FAILED")


def poll_simulation_location(
    sess, location: str, *, timeout: float = 30.0, max_wait_seconds: float | None = 600.0,
    deadline: float | None = None, grace_wait_seconds: float = 0.0, grace_progress_threshold: float = 0.75,
    on_401=None, max_auth_retries: int | None = None, retry_after_429_default: float = 5.0,
    retry_after_429_bounds: tuple[float, float] = (2.0, 12.0), retry_after_200_default: float | None = None,
    retry_after_200_bounds: tuple[float, float] = (1.0, 10.0), fallback_sleep: float = 1.5,
    error_sleep: float = 3.0, catch_exceptions: tuple[type[BaseException], ...] = (Exception,),
    raise_on_non_200: bool = False, min_attempts: int = 0, sleep_fn=None, monotonic_fn=None,
) -> tuple[object, dict]:
    """Poll a validated BRAIN simulation ``Location`` URL until a terminal status or deadline.

    ``deadline``, when provided, MUST be on the ``time.monotonic()`` clock (matching ``monotonic_fn``).
    Set ``min_attempts=1`` when ``max_wait_seconds=0`` should still perform one non-blocking probe.
    """
    loc = ml._validated_progress_url(location)
    now_fn = time.monotonic if monotonic_fn is None else monotonic_fn
    sleeper = time.sleep if sleep_fn is None else sleep_fn
    base_deadline = deadline if deadline is not None else now_fn() + max(0.0, float(max_wait_seconds or 0.0))
    grace = max(0.0, float(grace_wait_seconds or 0.0))
    last_progress, auth_retries, attempts = 0.0, 0, 0

    def _effective_deadline() -> float:
        return base_deadline + grace if (grace > 0.0 and last_progress >= grace_progress_threshold) else base_deadline

    while attempts < min_attempts or now_fn() < _effective_deadline():
        attempts += 1
        try:
            resp = sess.get(loc, timeout=timeout)
            if resp.status_code == 401 and on_401 is not None:
                auth_retries += 1
                if (max_auth_retries is not None and auth_retries > max_auth_retries) or (
                    attempts >= min_attempts and now_fn() >= _effective_deadline()
                ):
                    break
                sess = on_401(sess)
                continue
            if resp.status_code == 429:
                wait = parse_retry_after(resp.headers.get("Retry-After"), retry_after_429_default, retry_after_429_bounds)
            elif resp.status_code != 200:
                if raise_on_non_200:
                    raise CliError(
                        "SIMULATION_FAILED", f"polling {loc} failed (HTTP {resp.status_code}): {resp.text[:300]}",
                        f"check simulation status at {loc} before retrying",
                    )
                wait = fallback_sleep
            else:
                payload = None
                if (resp.text or "").strip():
                    with contextlib.suppress(ValueError):
                        payload = resp.json()
                if isinstance(payload, dict):
                    prog = payload.get("progress")
                    if isinstance(prog, (int, float)) and not isinstance(prog, bool):
                        last_progress = max(last_progress, float(prog))
                    if str(payload.get("status") or "").upper() in TERMINAL_SIM_STATUSES:
                        return sess, payload
                ra_hdr = resp.headers.get("Retry-After")
                if retry_after_200_default is not None:
                    wait = parse_retry_after(ra_hdr, retry_after_200_default, retry_after_200_bounds)
                elif ra_hdr:
                    ra = parse_retry_after(ra_hdr, 0.0)
                    wait = min(max(ra, retry_after_200_bounds[0]), retry_after_200_bounds[1]) if ra > 0.0 else fallback_sleep
                else:
                    wait = fallback_sleep
        except (CliError, ml.AuthError, ml.MissingCredentials):
            raise
        except catch_exceptions:
            wait = error_sleep
        rem = _effective_deadline() - now_fn()
        sleep_for = max(0.0, wait)
        if attempts >= min_attempts and (rem <= 0.0 or (sleep_for > 0.0 and sleep_for >= rem)):
            break
        if sleep_for > 0.0:
            sleeper(sleep_for if rem <= 0.0 else min(sleep_for, rem))
    return sess, {"status": "TIMEOUT", "progress": round(last_progress, 3)}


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
        return not research_paths.resolve_request_path(value).exists()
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
                raise CliError("INVALID_INPUT", f"conflicting explicit values for setting {canonical!r}",
                               "use one value across --setting and named setting flags")
            explicit[canonical] = item
    overrides.update(explicit)
    try:
        return ml.resolve_settings(overrides)
    except ValueError as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "check setting types and values against `python research_cli.py schema`") from exc


def _prepare_output(target):
    """Check the destination before a command can spend quota or change state."""
    if not target or target == "-":
        return None
    path = research_paths.resolve_request_path(target)
    try:
        if path.is_dir() or (path.exists() and not os.access(path, os.W_OK)):
            raise OSError("destination is not a writable file")
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.",
                                                 suffix=".tmp", dir=str(path.parent))
        os.close(descriptor)
    except OSError as exc:
        raise CliError("INVALID_INPUT", f"cannot save output to {path}: {exc}",
                       "choose a writable --save path, or use --save - for stdout") from exc
    return path, Path(temporary)
