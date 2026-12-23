"""Alpha checks, performance/recordsets, daily PnL, submission and correlations."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import inspect
import json
import math
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from shlex import quote as shell_quote
from time import sleep
from urllib.parse import quote

import cache_store
from check_evidence import normalize_checks, platform_check_names

from . import auth, transport
from .config import (
    ALPHA_CATEGORIES,
    ALPHA_COLORS,
    BRAIN_API_URL,
    SPLIT_METRIC_KEYS,
    SUBMIT_UNLOCK_ENV,
    _UNSET,
)
from .errors import (
    AuthError,
    BrainError,
    CaptchaRequired,
    CorrelationComputationError,
    CorrelationPending,
    NotFound,
    PermissionDenied,
    QuickNotCheckable,
    RateLimited,
    ReadInterrupted,
    ServiceError,
    SubmissionDisabled,
)


_OPERATOR_MENTION = re.compile(r"[Oo]perator\s+[`'\"]?([A-Za-z_][A-Za-z0-9_]*)")


_OPERATOR_FATAL = re.compile(
    r"unknown operator|not a valid operator|operator .{0,40}(not found|does not "
    r"exist|is not supported|not available|not permitted|is not allowed)",
    re.IGNORECASE,
)


def note_operator_rejection(expression, message, context=None):
    """Learn an operator-level rejection so the linter flags it next time.

    BRAIN answers some rejections with ``Operator <name> ...``. Two flavours
    matter and they are not equally severe:

    * the operator is unknown or unavailable in this config -- ``block``;
    * the operator exists but does not accept this kind of input, e.g.
      ``Operator subtract does not support event inputs`` -- ``warn``.

    Blanket-denying the second kind would disable perfectly good operators, so
    the two are stored with different severities.
    """
    if not message:
        return None
    match = _OPERATOR_MENTION.search(message)
    if not match:
        return None
    operator = match.group(1)
    severity = "block" if _OPERATOR_FATAL.search(message) else "warn"
    try:
        import expression_lint
        return expression_lint.record_rejection(
            operator, message, severity=severity,
            context=context or {"expression": expression},
        )
    except Exception:
        # Learning from a rejection must never break a simulation run.
        return None


# Checks whose limit is a ceiling: PASS when value <= limit. Every other check
# in the catalog uses a floor (value >= limit). The displayed value and formal
# verdict can differ, including when platform exceptions apply. Numeric
# comparison is diagnostic evidence and never replaces the formal result.
_CEILING_CHECKS = frozenset({
    "SELF_CORRELATION",
    "PROD_CORRELATION",
    "CONCENTRATED_WEIGHT",
    "HIGH_TURNOVER",
})


def reconcile_check(name, check):
    """Compare a check's value and limit without changing its formal verdict.

    Returns ``{"expected", "consistent"}``, or None when the check carries no
    value/limit pair to compare (CONCENTRATED_WEIGHT often has neither) or is
    still pending.
    """
    check = check or {}
    value = check.get("value")
    limit = check.get("limit")
    result = check.get("result")
    if value is None or limit is None or result in (None, "PENDING"):
        return None
    lower_is_better = (name or "").upper() in _CEILING_CHECKS
    passed = value <= limit if lower_is_better else value >= limit
    expected = "PASS" if passed else "FAIL"
    return {"expected": expected, "consistent": expected == result}


def _extract_checks(alpha_payload):
    """Normalize platform checks, preserving ambiguity and numeric diagnostics."""
    checks = normalize_checks((alpha_payload.get("is") or {}).get("checks"))
    for name, info in checks.items():
        info.pop("expected_result", None)
        info.pop("value_consistent", None)
        for key in ("result", "limit", "value"):
            info.setdefault(key, None)
        verdict = reconcile_check(name, info)
        if verdict is not None:
            info["expected_result"] = verdict["expected"]
            info["value_consistent"] = verdict["consistent"]
    return checks or None


def fetch_alpha_metrics(s, alpha_id, on_event=None, deadline=None, *, sleep_on_retry_after=True):
    """Read one alpha's settings, in-sample metrics and platform checks.

    Returns the raw ``GET /alphas/{id}`` payload (``regular``, ``settings``,
    ``is``, ``checks``, ...). Quota-free: it never consumes a simulation slot.
    Raises ``NotFound`` for an unknown id. Returns a private ``_deferred``
    sentinel when a Retry-After would exceed ``deadline`` (or when
    ``sleep_on_retry_after=False``).
    """
    poll_options = {} if sleep_on_retry_after else {"sleep_on_retry_after": False}
    payload, delay = transport._poll_json_when_ready(
        s, BRAIN_API_URL + "/alphas/" + alpha_id, on_event, deadline, endpoint="alpha",
        status_errors={404: NotFound(f"alpha {alpha_id} not found")},
        **poll_options,
    )
    if delay is None:
        return payload
    return {"_deferred": True, "next_poll_after_seconds": delay}


def is_quick_simulation(alpha):
    """Identify a Quick simulation from its recorded settings."""
    settings = alpha.get("settings")
    mode = settings.get("simulationMode") if isinstance(settings, dict) else None
    return isinstance(mode, str) and mode.strip().upper() == "QUICK"


def fetch_alpha_checks(s, alpha_id, max_wait_seconds=180.0, on_event=None):
    """Return live platform checks, including computed SELF_CORRELATION.

    ``GET /alphas/{id}`` embeds a *cached* check snapshot, which reports
    SELF_CORRELATION as PENDING or omits it entirely. The dedicated
    ``GET /alphas/{id}/check`` endpoint triggers the computation and answers
    with ``Retry-After`` until the job finishes, so it is the only way to read
    the real correlation value. This polls it within a bounded budget.

    ``complete`` indicates a nonempty check payload was received, not that every
    check resolved. ``payload_received`` also records successful empty payloads.
    The CLI reports check resolution separately from transport completion.
    A zero wait budget allows one request with the default transport timeout.
    """
    if max_wait_seconds is not None and (not math.isfinite(max_wait_seconds) or max_wait_seconds < 0):
        raise ValueError("max_wait_seconds must be finite and non-negative")
    started = time.monotonic()
    deadline = started + max_wait_seconds if max_wait_seconds else None
    url = BRAIN_API_URL + "/alphas/" + alpha_id + "/check"
    payload = None
    checks = None
    while True:
        response = s.get(url, timeout=transport._request_timeout(deadline))
        status = response.status_code
        if status in (401, 403):
            raise AuthError(f"BRAIN rejected the session (HTTP {status}) for alpha {alpha_id} checks")
        if status == 404:
            raise NotFound(f"alpha {alpha_id} not found")
        retry_after = transport._retry_after_seconds(response)
        if status == 429 and not retry_after:
            raise RateLimited(f"checks for alpha {alpha_id} are rate limited",
                                  retry_after=transport._rate_limit_reset_seconds(response) or None)
        if status == 400 and not retry_after:
            from requests.exceptions import RequestException

            # A 400 by itself does not establish simulation mode.
            if deadline is None or time.monotonic() < deadline:
                try:
                    alpha = fetch_alpha_metrics(s, alpha_id, deadline=deadline)
                except AuthError:
                    raise
                except (BrainError, RequestException):
                    alpha = None
                if (isinstance(alpha, dict) and alpha.get("id") in (None, alpha_id)
                        and is_quick_simulation(alpha)):
                    error = QuickNotCheckable(
                        f"{alpha_id} 是 QUICK 仿真，只有筛选检查集（通常 7 项），"
                        "不可用于 FULL 判定；需以 simulationMode=FULL 重跑。")
                    error.hint = "python research_cli.py help propose  # 在原 spec 中设置 simulationMode=FULL 后重跑"
                    error.details = {"http_status": status, "response_body": getattr(response, "text", "")}
                    raise error
        pending_status = status in (400, 429) or status in transport._TRANSIENT_READ_STATUSES
        if not 200 <= status < 300 and not (retry_after and pending_status):
            error = ServiceError(f"HTTP {status} fetching checks for alpha {alpha_id}")
            error.retry_after = retry_after or None
            error.details = {"http_status": status, "response_body": getattr(response, "text", "")}
            raise error
        if retry_after > 0:
            wait = retry_after
            if on_event and deadline is not None and time.monotonic() < deadline:
                on_event({"event": "check_pending", "alpha_id": alpha_id,
                          "retry_after_seconds": wait})
        else:
            try:
                payload = response.json()
            except ValueError:
                payload = None
            if payload is not None:
                try:
                    checks = _extract_checks(payload)
                except (AttributeError, TypeError) as exc:
                    raise ServiceError(f"invalid check payload for alpha {alpha_id}") from exc
                if checks:
                    if not platform_check_names(checks):
                        raise ServiceError(f"invalid check payload for alpha {alpha_id}")
                    if any(check["result"] is not None and not isinstance(check["result"], str)
                           for check in checks.values()):
                        raise ServiceError(f"invalid check result for alpha {alpha_id}")
                    break
            wait = 5.0
        if deadline is None or wait >= deadline - time.monotonic():
            if status == 429:
                raise RateLimited(f"checks for alpha {alpha_id} are rate limited",
                                      retry_after=retry_after or None)
            if status in transport._TRANSIENT_READ_STATUSES:
                error = ServiceError(f"HTTP {status} fetching checks for alpha {alpha_id}")
                error.retry_after = retry_after or None
                raise error
            break
        time.sleep(wait)
        if time.monotonic() >= deadline:
            break
    result = {
        "alpha_id": alpha_id,
        "checks": checks,
        "self_correlation": (checks or {}).get("SELF_CORRELATION"),
        "complete": bool(checks),
        "payload_received": payload is not None,
    }
    if not checks or (checks.get("PROD_CORRELATION") or {}).get("result") in {"PENDING", "ERROR"}:
        result["wait"] = {"elapsed_seconds": round(time.monotonic() - started, 3),
                          "max_wait_seconds": max_wait_seconds or 0,
                          "retry_after_seconds": retry_after or transport._rate_limit_reset_seconds(response) or None,
                          "http_status": status, "response_body": getattr(response, "text", "")}
    return result


def _performance_request(alpha_id, team_id=None, competition_id=None):
    if team_id is not None and competition_id is not None:
        raise ValueError("choose either a team or a competition, not both")
    for name, value in (("alpha_id", alpha_id), ("team_id", team_id), ("competition_id", competition_id)):
        if (name == "alpha_id" or value is not None) and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} must be a nonempty identifier")
    kind, identifier = ("competition", competition_id) if competition_id is not None else (
        ("team", team_id) if team_id is not None else ("user", "self"))
    collection = {"competition": "competitions", "team": "teams", "user": "users"}[kind]
    quoted_id = quote(identifier, safe="")
    quoted_alpha = quote(alpha_id, safe="")
    path = f"/{collection}/{quoted_id}/alphas/{quoted_alpha}/before-and-after-performance"
    return {"scope": {"kind": kind, "id": identifier}, "source": BRAIN_API_URL + path}


def fetch_merged_performance(s, alpha_id, team_id=None, competition_id=None,
                             max_wait_seconds=180.0, on_event=None):
    """Read the platform's merged before/after comparison without submitting an alpha.

    The provider owns the partition and metric period. A ready response is not
    proof of train-only evidence or of a causal marginal contribution.
    """
    request = _performance_request(alpha_id, team_id, competition_id)
    if (isinstance(max_wait_seconds, bool) or not isinstance(max_wait_seconds, (int, float))
            or not math.isfinite(max_wait_seconds) or max_wait_seconds < 0):
        raise ValueError("max_wait_seconds must be a finite, non-negative number")
    deadline = time.monotonic() + max_wait_seconds
    while True:
        response = s.get(request["source"], timeout=transport._request_timeout(deadline))
        status = response.status_code
        if status in (401, 403):
            raise AuthError(f"merged performance access rejected (HTTP {status})")
        if status == 404:
            raise NotFound("merged performance is unavailable for the requested alpha and scope")
        retry_after = transport._retry_after_seconds(response)
        if not math.isfinite(retry_after):
            raise ServiceError("merged performance returned an invalid Retry-After")
        observed = {**request, "retrieved_at": datetime.now(timezone.utc).isoformat(), "http_status": status}
        if retry_after > 0 and (200 <= status < 300 or status in (429, 503)):
            if retry_after >= deadline - time.monotonic():
                return {**observed, "complete": False, "payload": None,
                        "next_poll_after_seconds": retry_after}
            if on_event:
                on_event("performance_pending", {"alpha_id": alpha_id, "retry_after_seconds": retry_after})
            sleep(retry_after)
            if time.monotonic() >= deadline:
                return {**observed, "complete": False, "payload": None,
                        "next_poll_after_seconds": 0.0}
            continue
        if status == 429:
            raise RateLimited("merged performance read was rate limited")
        if not 200 <= status < 300:
            raise ServiceError(f"HTTP {status} fetching merged performance")
        try:
            payload = response.json()
            json.dumps(payload, allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise ServiceError("merged performance response was not finite JSON") from exc
        stats = payload.get("stats") if isinstance(payload, dict) else None
        if not isinstance(stats, dict) or any(
            side not in stats or (stats[side] is not None and not isinstance(stats[side], dict))
            for side in ("before", "after")
        ):
            raise ServiceError("merged performance response has no usable before/after statistics object")
        return {**observed, "complete": True, "payload": payload, "next_poll_after_seconds": None}


def _recordset_paths(alpha_id, names):
    if not isinstance(alpha_id, str) or not re.fullmatch(r"[A-Za-z0-9]+", alpha_id):
        raise ValueError("recordset reads require a BRAIN alpha ID")
    if any(not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) for name in names):
        raise ValueError("invalid recordset name; use e.g. yearly-stats")
    base = f"{BRAIN_API_URL}/alphas/{alpha_id}/recordsets"
    return base, {name: f"{base}/{name}" for name in names}


def _read_recordset(s, url, deadline, *, one_shot=False):
    """Read a native response within the shared wait budget or in one attempt."""
    from requests.exceptions import RequestException

    result = {"source": url, "state": "unavailable", "payload": None}
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 and not one_shot:
            return {**result, "reason": "wait_budget_exhausted"}
        timeout = 12.0 if one_shot else min(12.0, remaining)
        try:
            response = s.get(url, timeout=timeout, allow_redirects=False)
        except RequestException:
            return {**result, "reason": "transport_error"}
        status = response.status_code
        result.update(http_status=status, retrieved_at=cache_store.utc_now().isoformat())
        if status == 401:
            raise AuthError("BRAIN rejected the session while reading alpha recordsets")
        if status in (403, 404):
            return {**result, "reason": "access_denied" if status == 403 else "not_found"}
        delay = transport._retry_after_seconds(response)
        if not math.isfinite(delay):
            return {**result, "reason": "invalid_retry_after"}
        if delay > 0 and (200 <= status < 300 or status in (429, 503)):
            if delay >= deadline - time.monotonic():
                return {**result, "state": "pending", "reason": "retry_after",
                        "next_poll_after_seconds": delay}
            sleep(delay)
            if time.monotonic() >= deadline:
                return {**result, "state": "pending", "reason": "retry_after",
                        "next_poll_after_seconds": 0.0}
            continue
        if not 200 <= status < 300:
            return {**result, "reason": "rate_limited" if status == 429 else "http_error"}
        if not response.content.strip():
            return {**result, "reason": "empty_response"}
        try:
            payload = response.json()
            json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError):
            return {**result, "reason": "invalid_json"}
        return {**result, "state": "available", "payload": payload}


_RECORDSET_MAX_WORKERS = 5
_SESSION_TRANSPORT_ATTRS = ("get", "post", "put", "patch", "delete", "head", "options", "request", "send")


def _can_isolate_session(s):
    """Return True when *s* is an unpatched requests.Session safe to clone per worker thread."""
    try:
        import requests
    except ImportError:
        return False
    return isinstance(s, requests.Session) and not any(attr in vars(s) for attr in _SESSION_TRANSPORT_ATTRS)


def fetch_alpha_recordsets(s, alpha_id, names=(), max_wait_seconds=180.0):
    """Discover native series and read explicitly named recordsets.

    The discovery response and each named read have separate availability
    evidence. Schemas and rows retain platform dates and units. Completeness
    stays unknown when the response has no pagination evidence.
    """
    base, paths = _recordset_paths(alpha_id, names)
    if (type(max_wait_seconds) not in (int, float) or not math.isfinite(max_wait_seconds)
            or max_wait_seconds < 0):
        raise ValueError("max_wait_seconds must be a finite, non-negative number")
    deadline = time.monotonic() + max_wait_seconds
    one_shot = max_wait_seconds == 0

    if not paths:
        discovery = _read_recordset(s, base, deadline, one_shot=one_shot)
        raw_entries = {}
    else:
        total_tasks = 1 + len(paths)
        worker_count = min(_RECORDSET_MAX_WORKERS, total_tasks)
        use_isolated = _can_isolate_session(s)
        thread_local = threading.local()
        created_sessions = []
        sessions_lock = threading.Lock()

        def get_worker_session():
            if not use_isolated:
                return s
            sess = getattr(thread_local, "session", None)
            if sess is None:
                sess = auth.isolated_session(s)
                thread_local.session = sess
                with sessions_lock:
                    created_sessions.append(sess)
            return sess

        def read_url(url):
            return _read_recordset(get_worker_session(), url, deadline, one_shot=one_shot)

        raw_entries = {}
        try:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                discovery_future = executor.submit(read_url, base)
                entry_futures = {name: executor.submit(read_url, url) for name, url in paths.items()}
                all_futures = [discovery_future, *entry_futures.values()]
                try:
                    discovery = discovery_future.result()
                    for name, future in entry_futures.items():
                        raw_entries[name] = future.result()
                except BaseException:
                    for pending in all_futures:
                        pending.cancel()
                    raise
        finally:
            for sess in created_sessions:
                close_fn = getattr(sess, "close", None)
                if callable(close_fn):
                    close_fn()

    payload = discovery.pop("payload")
    rows = payload if isinstance(payload, list) else (payload.get("results") if isinstance(payload, dict) else None)
    discovery["complete"] = None
    if isinstance(rows, list) and all(isinstance(row, dict) and isinstance(row.get("name"), str)
                                     and row["name"] for row in rows):
        discovery["available"] = rows
        if isinstance(payload, list):
            discovery["complete"] = True
        elif payload.get("next"):
            discovery["complete"] = False
        elif type(payload.get("count")) is int:
            discovery["complete"] = payload["count"] == len(rows)
    else:
        if discovery["state"] == "available":
            discovery.update(state="unavailable", reason="missing_catalog" if not payload else "invalid_catalog")
        discovery["available"] = None
    advertised = discovery["available"]
    advertised_names = {row["name"] for row in advertised or []}
    datasets = {}
    for name in paths:
        # A catalog can omit an available series, including yearly statistics.
        entry = raw_entries[name]
        payload = entry.pop("payload")
        entry.update(advertised=True if name in advertised_names else False if discovery["complete"] else None,
                     schema=None, records=None, records_returned=None, reported_count=None, complete=None)
        if entry["state"] == "available":
            if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
                entry.update(state="unavailable", reason="missing_records" if not payload else "invalid_records")
            else:
                records = payload["records"]
                count = payload.get("count")
                count = count if type(count) is int and count >= 0 else None
                complete = False if payload.get("next") else (
                    count == len(records) if count is not None else None)
                entry.update(schema=payload.get("schema"), records=records, records_returned=len(records),
                             reported_count=count, complete=complete)
        datasets[name] = entry
    return {"alpha_id": alpha_id, "train_only_verified": False,
            "discovery": discovery, "series": datasets}


_PNL_EVIDENCE_FORMAT = "worldquantuser.pnl-evidence"


def _pnl_digest(series):
    return hashlib.sha256(json.dumps(series, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _matching_pnl_evidence(metadata, alpha_id, digest):
    for candidate in (metadata, metadata.get("previous")):
        if (isinstance(candidate, dict) and candidate.get("format") == _PNL_EVIDENCE_FORMAT
                and candidate.get("alpha_id") == alpha_id and candidate.get("data_sha256") == digest):
            return candidate
    return None


def pnl_cache_status(cache_dir, alpha_id, series=None):
    """Describe cache evidence without assuming a legacy file was fully fetched."""
    import pnl_store

    store_evidence = pnl_store.pnl_evidence_status(cache_dir, alpha_id, series=series)
    if store_evidence is not None:
        return store_evidence

    return _legacy_pnl_status(cache_dir, alpha_id, series)


def pnl_cache_statuses(cache_dir, series_by_id):
    """Verify a batch of loaded PnLs, checking legacy proof only for unregistered IDs."""
    import pnl_store

    statuses = pnl_store.pnl_evidence_statuses(cache_dir, series_by_id)
    for aid, values in series_by_id.items():
        if aid not in statuses:
            statuses[aid] = _legacy_pnl_status(cache_dir, aid, values)
    return statuses


def _legacy_pnl_status(cache_dir, alpha_id, series):
    path = Path(cache_dir) / (alpha_id + ".json")
    metadata_path = Path(cache_dir) / ".meta" / (alpha_id + ".json")
    evidence = {"source": "cache", "path": str(path), "metadata_path": str(metadata_path),
                "complete": None, "as_of": None, "error": None, "points": 0}
    if series is None:
        series, data_error = cache_store.load_json(path)
        if data_error:
            evidence["error"] = data_error
            return evidence
    if not isinstance(series, dict):
        evidence.update(complete=False, error="invalid_pnl_cache")
        return evidence
    evidence["points"] = len(series)
    metadata, evidence["error"] = cache_store.load_json(metadata_path)
    if not isinstance(metadata, dict) or metadata.get("format") != _PNL_EVIDENCE_FORMAT:
        return evidence
    try:
        digest = _pnl_digest(series)
    except (TypeError, ValueError):
        evidence.update(complete=False, error="invalid_pnl_values")
        return evidence
    matched = _matching_pnl_evidence(metadata, alpha_id, digest)
    if matched is None and path.exists():
        # Columnar Parquet caches normalize JSON integers (e.g. 100) to float64 (100.0).
        disk_series, disk_err = cache_store.load_json(path)
        if not disk_err and isinstance(disk_series, dict) and disk_series.keys() == series.keys():
            try:
                disk_digest = _pnl_digest(disk_series)
                disk_matched = _matching_pnl_evidence(metadata, alpha_id, disk_digest)
                if disk_matched is not None and all(float(disk_series[k]) == series[k] for k in series):
                    matched = disk_matched
            except (TypeError, ValueError, OverflowError):
                matched = None
    metadata = matched
    if metadata is None:
        evidence.update(complete=False, error="pnl_metadata_mismatch")
        return evidence
    evidence.update({key: metadata.get(key) for key in
                     ("complete", "as_of", "pages", "start", "end", "missing_values")})
    evidence["error"] = None
    return evidence


def _write_pnl_cache(path, metadata_path, series, metadata, deadline):
    """Persist daily PnL atomically to Delta-Parquet + SQLite WAL (with lock protection)."""
    import pnl_store

    cache_dir = Path(path).parent
    alpha_id = metadata.get("alpha_id") or Path(path).stem
    lock_timeout = max(0, min(1, deadline - time.monotonic()))
    return pnl_store.write_pnl(cache_dir, alpha_id, series, metadata, timeout=lock_timeout)


_DEFAULT_PNL_BATCH_WORKERS = 8
_DEFAULT_PNL_WRITE_BATCH_SIZE = 64


class _BatchStopped(Exception):
    """Internal sentinel raised when a batch worker stops without starting new HTTP work."""


class _BatchCoordinator:
    """Coordinate deadline, auth/captcha halts, and shared rate-limit pauses across workers."""

    def __init__(self):
        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self.fatal_error = None
        self._pause_until = 0.0

    def should_stop(self, deadline):
        if self.stop_event.is_set():
            return True
        if deadline is not None and time.monotonic() >= deadline:
            return True
        return False

    def signal_pause(self, delay):
        if not delay or delay <= 0:
            return
        target = time.monotonic() + delay
        with self._lock:
            if target > self._pause_until:
                self._pause_until = target

    def wait_if_paused(self, deadline):
        with self._lock:
            pause_until = self._pause_until
        remaining = pause_until - time.monotonic()
        if remaining <= 0:
            return
        if deadline is not None and remaining >= deadline - time.monotonic():
            raise RateLimited("daily PnL read exceeded its wait budget", retry_after=remaining)
        time.sleep(remaining)
        if self.stop_event.is_set():
            raise _BatchStopped()

    def record_fatal(self, exc):
        with self._lock:
            if self.fatal_error is None or (
                isinstance(exc, (AuthError, CaptchaRequired))
                and not isinstance(self.fatal_error, (AuthError, CaptchaRequired))
            ):
                self.fatal_error = exc
        self.stop_event.set()


def _validate_pnl_fetch_params(page_limit, attempts, max_wait_seconds):
    if not isinstance(page_limit, int) or isinstance(page_limit, bool) or page_limit < 1:
        raise ValueError("page_limit must be a positive integer")
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    if (isinstance(max_wait_seconds, bool) or not isinstance(max_wait_seconds, (int, float))
            or not math.isfinite(max_wait_seconds) or max_wait_seconds < 0):
        raise ValueError("max_wait_seconds must be a finite, non-negative number")


def _fetch_daily_pnl_remote(s, alpha_id, page_limit, attempts, deadline, evidence, coordinator=None):
    """Fetch and strictly validate all daily PnL pages for one alpha from BRAIN."""
    from requests.exceptions import RequestException

    out = {}
    offset = 0
    total = None
    seen_pages = set()
    try:
        while True:
            url = BRAIN_API_URL + "/alphas/" + alpha_id + "/recordsets/daily-pnl"
            for attempt in range(attempts):
                if coordinator is not None:
                    if coordinator.should_stop(deadline):
                        raise _BatchStopped()
                    coordinator.wait_if_paused(deadline)
                    if coordinator.should_stop(deadline):
                        raise _BatchStopped()
                if time.monotonic() >= deadline:
                    raise RateLimited("daily PnL read exceeded its wait budget")
                try:
                    response = s.get(url, params={"limit": page_limit, "offset": offset},
                                     timeout=transport._request_timeout(deadline))
                except RequestException as exc:
                    if (transport._transient_read_error(exc)
                            and transport._wait_for_read_retry(attempt + 1, attempts, deadline)):
                        continue
                    raise
                if response.status_code in (401, 403):
                    raise AuthError("session rejected while reading daily PnL")
                if response.status_code == 404:
                    raise NotFound(f"daily PnL is unavailable for {alpha_id}")
                retry_after = transport._retry_after_seconds(response)
                if retry_after <= 0 and response.status_code == 200 and response.text.strip():
                    evidence.pop("retry_after_seconds", None)
                    break
                reset = transport._rate_limit_reset_seconds(response) if not retry_after else 0
                reported = retry_after or reset
                wait = reported or 2.0 ** attempt
                if reported:
                    evidence["retry_after_seconds"] = reported
                if coordinator is not None and (reported or response.status_code == 429):
                    coordinator.signal_pause(wait)
                if attempt + 1 == attempts:
                    if reported:
                        raise RateLimited("daily PnL is not ready; retry after the reported delay",
                                              retry_after=reported)
                    break
                if wait >= deadline - time.monotonic():
                    raise RateLimited("daily PnL read exceeded its wait budget",
                                          retry_after=reported or None)
                time.sleep(wait)
            if response.status_code == 429:
                raise RateLimited("daily PnL read was rate limited")
            if response.status_code != 200 or not response.text.strip():
                raise ServiceError(f"daily PnL page unavailable (HTTP {response.status_code})")
            try:
                payload = response.json()
            except ValueError as exc:
                raise ServiceError("daily PnL page was not JSON") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
                raise ServiceError("daily PnL page has no record array")
            records = payload["records"]
            evidence["pages"] += 1
            count = payload.get("count")
            if count is not None:
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise ServiceError("daily PnL page has an invalid count")
                if total is not None and total != count:
                    raise ServiceError("daily PnL changed during pagination")
                total = count
            more = bool(payload.get("next"))
            encoded_page = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
            signature = hashlib.sha256(encoded_page).digest()
            if records and signature in seen_pages:
                raise ServiceError("daily PnL repeated a page")
            seen_pages.add(signature)
            for row in records:
                if not isinstance(row, (list, tuple)) or len(row) < 2 or not isinstance(row[0], str):
                    raise ServiceError("daily PnL contains a malformed record")
                value = row[1]
                if value is None:
                    evidence["missing_values"] += 1
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ServiceError("daily PnL contains a non-finite or nonnumeric value")
                if row[0] in out and out[row[0]] != float(value):
                    raise ServiceError("daily PnL changed within an overlapping page")
                out[row[0]] = float(value)
            offset += len(records)
            evidence["points"] = len(out)
            if total is not None:
                if offset > total:
                    raise ServiceError("daily PnL exceeded its declared count")
                if offset == total:
                    break
                if not records:
                    raise ServiceError("daily PnL ended before its declared count")
            elif not more and len(records) < page_limit:
                break
            elif not records:
                raise ServiceError("daily PnL pagination did not advance")
    except _BatchStopped:
        raise
    except RequestException as exc:
        evidence["error"] = "SERVICE_ERROR"
        raise ServiceError(f"daily PnL transport failed: {type(exc).__name__}") from exc
    except BrainError as exc:
        evidence["error"] = exc.code
        raise

    evidence.update(complete=True, as_of=datetime.now(timezone.utc).isoformat(),
                    start=min(out) if out else None, end=max(out) if out else None)
    return out


def fetch_daily_pnl(s, alpha_id, cache_dir=None, max_age_hours=24.0,
                    page_limit=10000, attempts=3, report=None, max_wait_seconds=180.0, *, deadline=None):
    """Read daily PnL; never return or cache a silently truncated recordset.

    Data lives primarily in Delta-Parquet + SQLite ``meta.sqlite`` (with transparent
    legacy JSON fallback). A hash-bound metadata record records successful pagination.
    Retry-After takes precedence over a nonempty body.
    """
    _validate_pnl_fetch_params(page_limit, attempts, max_wait_seconds)
    evidence = {"source": "platform", "complete": False, "pages": 0,
                "points": 0, "as_of": None, "error": None, "missing_values": 0}

    def publish():
        if isinstance(report, dict):
            report.clear()
            report.update(evidence)

    if cache_dir and max_age_hours > 0:
        import pnl_store

        try:
            cached, store_evidence = pnl_store.read_pnl_with_evidence(
                cache_dir, alpha_id, max_age_hours=max_age_hours
            )
            if isinstance(cached, dict) and cached:
                evidence = (store_evidence if store_evidence is not None
                            else _legacy_pnl_status(cache_dir, alpha_id, cached))
                if evidence["complete"] is True:
                    publish()
                    return cached if store_evidence is not None else {key: float(value) for key, value in cached.items()}
        except (OSError, ValueError, TypeError, cache_store.CacheError):
            pass

    evidence = {"source": "platform", "complete": False, "pages": 0,
                "points": 0, "as_of": None, "error": None, "missing_values": 0}
    relative_deadline = time.monotonic() + max_wait_seconds
    deadline = relative_deadline if deadline is None else min(deadline, relative_deadline)
    try:
        out = _fetch_daily_pnl_remote(s, alpha_id, page_limit, attempts, deadline, evidence)
    except Exception:
        publish()
        raise

    if cache_dir:
        path = Path(cache_dir) / (alpha_id + ".json")
        metadata_path = Path(cache_dir) / ".meta" / (alpha_id + ".json")
        metadata = {**evidence, "format": _PNL_EVIDENCE_FORMAT, "version": 1,
                    "alpha_id": alpha_id, "data_sha256": _pnl_digest(out)}
        try:
            receipt = _write_pnl_cache(path, metadata_path, out, metadata, deadline)
            evidence.update(path=receipt["path"], metadata_path=receipt["metadata_path"], cached=True)
        except (OSError, cache_store.CacheError) as exc:
            evidence.update(cached=False, cache_error=type(exc).__name__)
    publish()
    return out


_ORIGINAL_FETCH_DAILY_PNL = fetch_daily_pnl


def _call_patched_fetch_daily_pnl(patched, s, alpha_id, *, cache_dir, max_age_hours,
                                  page_limit, attempts, report, max_wait_seconds, deadline):
    """Invoke a monkeypatched fetch_daily_pnl while respecting narrower test signatures."""
    all_kwargs = {
        "cache_dir": cache_dir,
        "max_age_hours": max_age_hours,
        "page_limit": page_limit,
        "attempts": attempts,
        "report": report,
        "max_wait_seconds": max_wait_seconds,
        "deadline": deadline,
    }
    try:
        sig = inspect.signature(patched)
    except (TypeError, ValueError):
        return patched(s, alpha_id, **all_kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return patched(s, alpha_id, **all_kwargs)
    filtered = {k: v for k, v in all_kwargs.items() if k in params}
    return patched(s, alpha_id, **filtered)


def fetch_daily_pnls(
    s,
    alpha_ids,
    cache_dir=None,
    max_age_hours=24.0,
    page_limit=10000,
    attempts=3,
    reports=None,
    errors=None,
    max_wait_seconds=180.0,
    *,
    deadline=None,
    max_workers=_DEFAULT_PNL_BATCH_WORKERS,
    write_batch_size=_DEFAULT_PNL_WRITE_BATCH_SIZE,
):
    """Batch-load daily PnL with single-snapshot cache lookup, bounded concurrency, and batched commits.

    Executes in three stages:
    1. Single-pass manifest lookup via ``pnl_store.read_committed_with_evidence`` plus
       legacy JSON fallback only for unregistered IDs.
    2. Bounded parallel HTTP pagination for cache misses using isolated worker sessions
       and shared deadline / auth / rate-limit coordination.
    3. Chunked persistence of completed misses via ``pnl_store.write_pnl_many`` so
       interrupted or deadline-capped batches still persist already-fetched series.

    When ``errors`` is a dict, non-fatal per-alpha exceptions are recorded into
    ``errors[alpha_id]`` instead of raising; ``AuthError`` and ``CaptchaRequired``
    always stop sibling workers promptly and propagate after flushing completed writes.
    """
    _validate_pnl_fetch_params(page_limit, attempts, max_wait_seconds)
    if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    if not isinstance(write_batch_size, int) or isinstance(write_batch_size, bool) or write_batch_size < 1:
        raise ValueError("write_batch_size must be a positive integer")

    ordered_ids = list(dict.fromkeys(aid for aid in (alpha_ids or ()) if aid))
    if not ordered_ids:
        return {}

    patched_single = fetch_daily_pnl
    if patched_single is not _ORIGINAL_FETCH_DAILY_PNL:
        results = {}
        for aid in ordered_ids:
            if deadline is not None and time.monotonic() >= deadline:
                break
            rep = {}
            try:
                series = _call_patched_fetch_daily_pnl(
                    patched_single, s, aid,
                    cache_dir=cache_dir, max_age_hours=max_age_hours,
                    page_limit=page_limit, attempts=attempts,
                    report=rep, max_wait_seconds=max_wait_seconds, deadline=deadline,
                )
                results[aid] = series
                if isinstance(reports, dict):
                    reports[aid] = rep
            except (AuthError, CaptchaRequired):
                if isinstance(reports, dict) and rep:
                    reports[aid] = rep
                raise
            except Exception as exc:
                if isinstance(reports, dict) and rep:
                    reports[aid] = rep
                if isinstance(errors, dict):
                    errors[aid] = exc
                else:
                    raise
        return results

    import pnl_store

    results = {}
    misses = []

    # Stage 1: single-snapshot batch cache lookup + legacy JSON fallback for unregistered IDs.
    if cache_dir and max_age_hours > 0:
        cache_path = Path(cache_dir)
        oldest = time.time() - max_age_hours * 3600
        try:
            cached_series, cached_evidence, declared = pnl_store.read_committed_with_evidence(
                cache_dir, ordered_ids, max_age_hours=max_age_hours
            )
        except (OSError, ValueError, TypeError, cache_store.CacheError):
            cached_series, cached_evidence, declared = {}, {}, set()

        for aid in ordered_ids:
            series = cached_series.get(aid)
            ev = cached_evidence.get(aid)
            if isinstance(series, dict) and series and ev and ev.get("complete") is True:
                results[aid] = series
                if isinstance(reports, dict):
                    reports[aid] = ev
                continue
            if aid not in declared:
                path = cache_path / f"{aid}.json"
                try:
                    if path.is_file() and path.stat().st_mtime > oldest:
                        payload, err = cache_store.load_json(path)
                        if err is None:
                            legacy = pnl_store._normalize_series(payload)
                            if legacy:
                                legacy_ev = _legacy_pnl_status(cache_dir, aid, legacy)
                                if legacy_ev.get("complete") is True:
                                    results[aid] = legacy
                                    if isinstance(reports, dict):
                                        reports[aid] = legacy_ev
                                    continue
                except (OSError, ValueError, TypeError, OverflowError, cache_store.CacheError):
                    pass
            misses.append(aid)
    else:
        misses = list(ordered_ids)

    if not misses:
        return {aid: results[aid] for aid in ordered_ids if aid in results}

    # Stage 2 & 3: bounded parallel HTTP pagination + chunked write_pnl_many commits.
    relative_deadline = time.monotonic() + max_wait_seconds
    effective_deadline = relative_deadline if deadline is None else min(deadline, relative_deadline)

    coordinator = _BatchCoordinator()
    pending_writes = []

    def flush_writes():
        if not pending_writes or not cache_dir:
            pending_writes.clear()
            return
        chunk = list(pending_writes)
        pending_writes.clear()
        records = []
        for aid, series, ev in chunk:
            metadata = {**ev, "format": _PNL_EVIDENCE_FORMAT, "version": 1,
                        "alpha_id": aid, "data_sha256": _pnl_digest(series)}
            records.append((aid, series, metadata))
        lock_timeout = max(0.5, min(5.0, effective_deadline - time.monotonic()))
        try:
            receipts = pnl_store.write_pnl_many(cache_dir, records, timeout=lock_timeout)
            for aid, _series, ev in chunk:
                receipt = receipts.get(aid)
                if receipt:
                    ev.update(path=receipt["path"], metadata_path=receipt["metadata_path"], cached=True)
        except (OSError, cache_store.CacheError) as exc:
            for _aid, _series, ev in chunk:
                ev.update(cached=False, cache_error=type(exc).__name__)

    worker_count = min(max_workers, len(misses))
    use_isolated = False
    if worker_count > 1:
        try:
            import requests
            use_isolated = isinstance(s, requests.Session)
        except ImportError:
            use_isolated = False

    thread_local = threading.local()
    created_sessions = []
    sessions_lock = threading.Lock()

    def get_worker_session():
        if not use_isolated:
            return s
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = auth.isolated_session(s)
            thread_local.session = sess
            with sessions_lock:
                created_sessions.append(sess)
        return sess

    def fetch_one(aid):
        if coordinator.should_stop(effective_deadline):
            return aid, None, None, _BatchStopped()
        ev = {"source": "platform", "complete": False, "pages": 0,
              "points": 0, "as_of": None, "error": None, "missing_values": 0}
        try:
            worker_s = get_worker_session()
            out = _fetch_daily_pnl_remote(
                worker_s, aid, page_limit, attempts, effective_deadline, ev, coordinator=coordinator
            )
            return aid, out, ev, None
        except _BatchStopped as exc:
            return aid, None, None, exc
        except (AuthError, CaptchaRequired) as exc:
            coordinator.record_fatal(exc)
            return aid, None, ev, exc
        except Exception as exc:
            if not isinstance(errors, dict):
                coordinator.record_fatal(exc)
            return aid, None, ev, exc

    def handle_outcome(aid, out, ev, exc):
        if isinstance(exc, _BatchStopped):
            return
        if isinstance(reports, dict) and ev is not None:
            reports[aid] = ev
        if exc is not None:
            if isinstance(errors, dict) and not isinstance(exc, (AuthError, CaptchaRequired)):
                errors[aid] = exc
            return
        results[aid] = out
        if cache_dir:
            pending_writes.append((aid, out, ev))
            if len(pending_writes) >= write_batch_size:
                flush_writes()

    try:
        if worker_count == 1:
            for aid in misses:
                if coordinator.should_stop(effective_deadline):
                    break
                handle_outcome(*fetch_one(aid))
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(fetch_one, aid) for aid in misses]
                for future in as_completed(futures):
                    handle_outcome(*future.result())
                    if coordinator.stop_event.is_set():
                        for pending_future in futures:
                            pending_future.cancel()
    finally:
        flush_writes()
        for sess in created_sessions:
            close_fn = getattr(sess, "close", None)
            if callable(close_fn):
                close_fn()

    if coordinator.fatal_error is not None:
        raise coordinator.fatal_error

    return {aid: results[aid] for aid in ordered_ids if aid in results}


def read_alpha_submission_status(s, alpha_id, *, max_wait_seconds=30.0):
    """Read an earlier submission's outcome without issuing another POST.

    An UNSUBMITTED alpha snapshot is not a rejection receipt: evaluation may
    still be running. Only a ready submission endpoint with resolved failing
    checks proves that this evaluation ended in rejection.
    """
    from check_evidence import summarize_checks
    from requests.exceptions import RequestException

    if not transport.valid_simulation_id(alpha_id):
        raise ValueError("invalid Alpha ID")
    report = {"state": "unknown", "source": "submission_status", "alpha_id": alpha_id}
    if max_wait_seconds is not None and max_wait_seconds <= 0:
        return {**report, "reason": "read_budget_exhausted"}
    deadline = time.monotonic() + min(30, max_wait_seconds or 30)
    try:
        response = s.get(BRAIN_API_URL + "/alphas/" + alpha_id + "/submit",
                         timeout=transport._request_timeout(deadline), allow_redirects=False)
    except RequestException as exc:
        raise ReadInterrupted(f"submission status read failed ({type(exc).__name__})") from exc
    status = response.status_code
    report["status_code"] = status
    if status in (401, 403):
        raise AuthError("BRAIN denied the submission status read")
    delay = transport._retry_after_seconds(response)
    if not math.isfinite(delay):
        return {**report, "reason": "invalid_retry_after"}
    if delay > 0:
        return {**report, "state": "pending", "reason": "platform_retry_after",
                "retry_at": time.time() + delay}
    if status not in (200, 400):
        return {**report, "reason": "submission_status_unavailable"}
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict) or payload.get("id") not in (None, alpha_id):
        return {**report, "reason": "submission_response_unverified"}
    platform_status = str(payload.get("status") or "").upper()
    if platform_status in {"PENDING", "RUNNING", "SIMULATING", "CHECKING", "ACCEPTED"}:
        return {**report, "state": "pending", "reason": "platform_evaluating"}
    if payload.get("is") is not None and not isinstance(payload["is"], dict):
        return {**report, "reason": "submission_response_unverified"}
    checks = _extract_checks(payload)
    summary = summarize_checks(checks)
    report["checks"] = checks
    if summary["resolved"] and summary["failed"]:
        return {**report, "state": "rejected", "failed_checks": summary["failed"],
                "reason": "completed_submission_checks_failed"}
    return {**report, "reason": "no_terminal_submission_evidence"}


def submit_alpha(s, alpha_id, confirm=False, max_wait_seconds=180.0, on_event=None):
    """Submit one alpha to its competition, or report what would happen.

    BRAIN exposes no separate "test submission": the pre-submission test *is*
    ``GET /alphas/{id}/check`` (see :func:`fetch_alpha_checks`), and the only
    write action is ``POST /alphas/{id}/submit``. Submission is irreversible
    from a user's point of view, so ``confirm`` must be True to send it;
    otherwise a dry-run document describing the current checks is returned.
    """
    if confirm and not auth.agent_submit_allowed():
        raise SubmissionDisabled(
            f"submission is disabled: {SUBMIT_UNLOCK_ENV} is not 'true' in the environment or .env, so an "
            "agent may not submit alphas on this account. Backtesting, checks and "
            f"self-correlation analysis remain available; set {SUBMIT_UNLOCK_ENV}=true to allow real "
            "submissions."
        )
    current = fetch_alpha_metrics(s, alpha_id)
    status = current.get("status")
    if confirm and (current.get("id") not in (None, alpha_id)
                    or not isinstance(status, str) or not status.strip()):
        raise ServiceError("cannot verify the Alpha ID and status before submission")
    document = {
        "alpha_id": alpha_id,
        "status": status,
        "submitted": False,
        "post_attempted": False,
    }
    if status in ("ACTIVE", "SUBMITTED"):
        document.update({
            "checks": _extract_checks(current) or {},
            "submission": "CONFIRMED",
            "submitted": True,
            "date_submitted": current.get("dateSubmitted"),
            "reason": f"already {status}",
        })
        return document
    if is_quick_simulation(current):
        document.update(
            submission="NOT_SENT",
            post_attempted=False,
            reason="Quick simulation results are for screening; rerun with simulationMode=FULL",
        )
        return document
    if not confirm:
        # the platform has no separate test-submission call: the test *is* the
        # check flow, so run it live instead of echoing the cached snapshot.
        live = fetch_alpha_checks(s, alpha_id,
                                  max_wait_seconds=max_wait_seconds,
                                  on_event=on_event)
        document["checks"] = live.get("checks")
        document["self_correlation"] = live.get("self_correlation")
        document["checks_complete"] = live.get("complete")
        document["submission"] = "NOT_SENT"
        document["reason"] = "confirmation required: rerun with --yes"
        return document
    deadline = time.monotonic() + (max_wait_seconds or 0)
    url = BRAIN_API_URL + "/alphas/" + alpha_id + "/submit"
    if on_event:
        # The caller checkpoints this boundary before transport can accept the
        # irreversible request. A failed callback prevents the POST entirely.
        on_event({"event": "submit_posting", "alpha_id": alpha_id})
    document["post_attempted"] = True
    response = s.post(url, timeout=transport._request_timeout(deadline), allow_redirects=False)
    post_status = response.status_code
    retry_after = transport._retry_after_seconds(response)
    outcome_error = None
    if on_event:
        on_event({"event": "submit_sent", "alpha_id": alpha_id,
                  "status_code": post_status,
                  "retry_after_seconds": retry_after if math.isfinite(retry_after) else None})
    while 200 <= post_status < 300 and 0 < retry_after < deadline - time.monotonic():
        time.sleep(retry_after)
        if time.monotonic() >= deadline:
            break
        try:
            response = transport._get_poll_response(s, url, deadline)
        except ReadInterrupted as exc:
            outcome_error = str(exc)
            break
        if not 200 <= response.status_code < 300:
            outcome_error = f"submission status read returned HTTP {response.status_code}"
            break
        retry_after = transport._retry_after_seconds(response)
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}

    if post_status >= 500 or post_status == 408 or 300 <= post_status < 400:
        outcome_error = f"submission request returned HTTP {post_status}"
    if outcome_error:
        document.update(submission="UNCERTAIN", status_code=response.status_code,
                        reason=outcome_error + "; verify platform status before another attempt",
                        response=payload)
        return document

    # Four outcomes, not two. A 2xx from this endpoint means "accepted for
    # evaluation", not "submitted": the platform answers 201 with an empty body while
    # the checks are still being computed, and an alpha that then fails them stays
    # UNSUBMITTED with no error anywhere. Treating the status code as success is the
    # mistake this function used to make, and it is the same mistake that produced a
    # false "twenty submitted" report during the campaign.
    checks = (payload.get("is") or {}).get("checks") or []
    failed = [check for check in checks
              if check.get("result") not in (None, "PASS", "PENDING")]

    if post_status >= 400:
        document.update({
            "submission": "REJECTED",
            "submitted": False,
            "status_code": response.status_code,
            "checks": _extract_checks({"is": {"checks": checks}}) or {},
            "failed_checks": [check.get("name") for check in failed],
            "reason": ("refused: " + ", ".join(
                f"{check.get('name')}={check.get('value')}" for check in failed)
                if failed else f"refused with HTTP {response.status_code}"),
            "response": payload,
        })
        return document

    # A 2xx only buys an evaluation. The read-back decides.
    try:
        refreshed = fetch_alpha_metrics(s, alpha_id)
    except BrainError as exc:
        document.update({
            "submission": "UNCERTAIN",
            "submitted": False,
            "status_code": response.status_code,
            "reason": f"accepted but the read-back failed ({type(exc).__name__}); re-check dateSubmitted "
                      "before treating this as submitted",
            "response": payload,
        })
        return document

    date_submitted = refreshed.get("dateSubmitted")
    document.update({
        "submitted": bool(date_submitted),
        "submission": "CONFIRMED" if date_submitted else "ACCEPTED",
        "status": refreshed.get("status"),
        "date_submitted": date_submitted,
        "status_code": response.status_code,
        "checks": _extract_checks(refreshed) or {},
        "response": payload,
    })
    if not date_submitted:
        document["reason"] = (
            "accepted for asynchronous evaluation but dateSubmitted is still empty; "
            "reconcile this attempt with read-only status checks before another submission")
    return document


def list_alphas(s, limit=100, offset=0, order="-is.sharpe", status="UNSUBMITTED",
                region=None, universe=None, min_sharpe=None, min_fitness=None,
                alpha_type_not="SUPER", hidden=False, search=None, *,
                delay=None, instrument_type=None, category=None, color=None,
                tag=None, max_turnover=None, date_created_from=None,
                date_created_to=None, date_submitted_from=None, deadline=None):
    """List the account's own alphas (``GET /users/self/alphas``) as ``list[dict]``.

    Metadata only: this never re-simulates anything and consumes no quota.
    Filters are pushed server-side, so paging a large account stays cheap.
    ``order`` uses the API syntax, e.g. ``-is.sharpe`` or ``is.fitness``.

    Careful: ``status`` defaults to ``"UNSUBMITTED"``, which **hides the
    submitted book**. Paging the default filter and then reporting "every alpha
    is unsubmitted" is a wrong conclusion that has already cost one analysis
    pass. Pass ``status="ACTIVE"`` to read what is actually submitted, or
    ``status=None`` for no filter at all.
    """
    params = {
        "limit": min(int(limit), 100),
        "offset": int(offset),
        "order": order,
        "hidden": "true" if hidden else "false",
    }
    if alpha_type_not:
        params["type!="] = alpha_type_not
    if status:
        params["status"] = status
    if region:
        params["settings.region"] = region
    if universe:
        params["settings.universe"] = universe
    if delay is not None:
        params["settings.delay"] = int(delay)
    if instrument_type:
        params["settings.instrumentType"] = instrument_type
    if category:
        params["category"] = category
    if color:
        params["color"] = color
    if tag:
        params["tag"] = tag
    if min_sharpe is not None:
        params["is.sharpe>"] = min_sharpe
    if min_fitness is not None:
        params["is.fitness>"] = min_fitness
    if max_turnover is not None:
        params["is.turnover<"] = max_turnover
    if date_created_from:
        params["dateCreated>="] = date_created_from
    if date_created_to:
        params["dateCreated<"] = date_created_to
    if date_submitted_from:
        params["dateSubmitted>="] = date_submitted_from
    if search:
        params["search"] = search
    limits = {} if deadline is None else {"deadline": deadline}
    payload = transport.request_json(s, "GET", "/users/self/alphas", params=params, **limits)
    return transport._as_results(payload, "alphas")


def extract_split(payload):
    """Pull BRAIN's own train/test split out of an alpha payload.

    A regular simulation always runs the platform's fixed window (this account
    reports 2019-01-01..2023-12-31; ``startDate``/``endDate`` in the settings
    are assigned by BRAIN and are silently ignored when a caller sends their
    own). The only out-of-sample evidence the API exposes is ``testPeriod``:
    the tail of that window becomes ``test`` and everything before it ``train``.

    Returns ``{"test_period", "train", "test"}`` with ``None`` blocks when the
    alpha was simulated with ``testPeriod: P0Y`` (no split exists).
    """
    if not isinstance(payload, dict):
        return None
    settings = payload.get("settings") or {}
    train = payload.get("train")
    test = payload.get("test")
    if not isinstance(train, dict) and not isinstance(test, dict):
        return None

    def block(source):
        if not isinstance(source, dict):
            return None
        picked = {k: source.get(k) for k in SPLIT_METRIC_KEYS if k in source}
        for key in ("startDate", "endDate"):
            value = source.get(key)
            if value is not None:
                picked[key] = value
        return picked or None

    return {
        "test_period": settings.get("testPeriod"),
        "train": block(train),
        "test": block(test),
    }


def set_alpha_metadata(s, alpha_id, name=None, category=None, tags=None,
                       description=None, *, color=_UNSET, hidden=None,
                       selection_description=None, combo_description=None,
                       osmosis_points=_UNSET):
    """Set an alpha's writable metadata and return the updated payload.

    ``name``, ``category``, ``tags``, ``color`` and ``hidden`` are top-level properties;
    ``tags`` must be a list, not a string. ``description`` is nested under ``regular``
    (``{"regular": {"description": ...}}``), while SuperAlpha descriptions are nested
    under ``selection`` and ``combo``.

    The update is verified by re-reading rather than trusting the PATCH status, for
    the same reason a submission is verified by ``dateSubmitted``: this API answers
    with success codes for requests it has only accepted.
    """
    payload = {}
    if name is not None:
        payload["name"] = name
    if category is not None:
        if category not in ALPHA_CATEGORIES:
            cats = ", ".join(ALPHA_CATEGORIES)
            raise ValueError(f"category must be one of {cats}, got {category!r}")
        payload["category"] = category
    if tags is not None:
        payload["tags"] = list(tags)
    if description is not None:
        payload["regular"] = {"description": str(description)}
    if selection_description is not None:
        payload["selection"] = {"description": str(selection_description)}
    if combo_description is not None:
        payload["combo"] = {"description": str(combo_description)}
    if color is not _UNSET:
        if color is None or (isinstance(color, str) and color.strip().upper() == "NONE"):
            payload["color"] = None
        else:
            normalized_color = str(color).strip().upper()
            if normalized_color not in ALPHA_COLORS:
                colors = ", ".join(ALPHA_COLORS)
                raise ValueError(f"color must be one of {colors} or None, got {color!r}")
            payload["color"] = normalized_color
    if hidden is not None:
        if not isinstance(hidden, bool):
            raise ValueError("hidden must be a boolean")
        payload["hidden"] = hidden
    if osmosis_points is not _UNSET:
        if osmosis_points is None:
            payload["osmosisPoints"] = None
        else:
            if isinstance(osmosis_points, bool) or not isinstance(osmosis_points, int) or osmosis_points <= 0:
                raise ValueError(f"osmosis_points must be a positive int or None, got {osmosis_points!r}")
            payload["osmosisPoints"] = osmosis_points
    if not payload:
        raise ValueError("nothing to update")

    response = s.patch(BRAIN_API_URL + "/alphas/" + alpha_id, json=payload,
                       timeout=transport._request_timeout(None))
    if response.status_code != 200:
        raise ServiceError(
            f"metadata update failed: HTTP {response.status_code} {(response.text or '')[:200]}"
        )

    current = fetch_alpha_metrics(s, alpha_id)
    mismatched = []
    for key, value in payload.items():
        if key in ("regular", "selection", "combo"):
            # `regular` / `selection` / `combo` are full objects on read-back; compare only description.
            if (current.get(key) or {}).get("description") != value.get("description"):
                mismatched.append(f"{key}.description")
        elif current.get(key) != value:
            mismatched.append(key)
    if mismatched:
        mismatched_str = ", ".join(mismatched)
        raise ServiceError(f"metadata did not stick: {mismatched_str}")
    return current


_CORRELATION_KINDS = ("self", "prod", "power-pool")


def _fetch_alpha_correlation_endpoint(
    s, alpha_id, kind, *, max_wait_seconds=60.0, max_step_wait=None,
    max_attempts=None, on_event=None
):
    """Poll ``GET /alphas/{id}/correlations/{kind}`` until ready or budget expires."""
    from requests.exceptions import RequestException

    if not transport.valid_simulation_id(alpha_id):
        raise ValueError("invalid Alpha ID")
    if kind not in _CORRELATION_KINDS:
        kinds = ", ".join(_CORRELATION_KINDS)
        raise ValueError(f"correlation kind must be one of {kinds}")
    if (isinstance(max_wait_seconds, bool) or not isinstance(max_wait_seconds, (int, float))
            or not math.isfinite(max_wait_seconds) or max_wait_seconds < 0):
        raise ValueError("max_wait_seconds must be a finite, non-negative number")

    url = f"{BRAIN_API_URL}/alphas/{alpha_id}/correlations/{kind}"
    started = time.monotonic()
    deadline = started + max_wait_seconds
    attempt = 0
    last_status = None
    last_retry_after = None
    receipts = []
    command = f"python research_cli.py alpha {kind}-corr {shell_quote(alpha_id)} --max-wait {max_wait_seconds:g}"

    while True:
        if attempt and time.monotonic() >= deadline:
            break
        attempt += 1
        try:
            response = s.get(
                url,
                timeout=transport._request_timeout(deadline if max_wait_seconds > 0 else None),
            )
        except RequestException as exc:
            raise ReadInterrupted(
                f"{kind} correlation read failed ({type(exc).__name__})"
            ) from exc

        status = getattr(response, "status_code", 200)
        last_status = status
        if status == 401:
            raise AuthError(f"BRAIN rejected the session (HTTP 401) for {kind} correlation")
        if status == 403:
            raise PermissionDenied(
                f"BRAIN denied access (HTTP 403) to {kind} correlation for {alpha_id}"
            )
        if status == 404:
            raise NotFound(f"alpha {alpha_id} or {kind} correlation not found")

        retry_after = transport._retry_after_seconds(response)
        last_retry_after = retry_after or transport._rate_limit_reset_seconds(response)
        body_text = getattr(response, "text", "") or ""
        receipt = {"attempt": attempt, "http_status": status, "response_body": body_text,
                   "retry_after_seconds": last_retry_after or None,
                   "elapsed_seconds": round(time.monotonic() - started, 3),
                   "max_wait_seconds": max_wait_seconds}
        receipts.append(receipt)
        if on_event and kind == "self":
            on_event({"event": "correlation_attempt", "alpha_id": alpha_id, "kind": kind, **receipt})

        def platform_error(message, error_type=CorrelationComputationError):
            error = error_type(message)
            error.hint = command
            error.details = {"alpha_id": alpha_id, **receipt}
            if kind == "self":
                error.details["receipts"] = receipts
            return error

        transient = status in transport._TRANSIENT_READ_STATUSES
        if kind == "prod" and transient and not last_retry_after:
            raise platform_error(
                f"production correlation service returned HTTP {status} for {alpha_id}")
        if not 200 <= status < 300 and status not in (429, 503) and not (transient and last_retry_after):
            raise platform_error(f"HTTP {status} fetching {kind} correlation for {alpha_id}", ServiceError)

        if 200 <= status < 300 and retry_after <= 0 and body_text.strip():
            try:
                payload = response.json()
            except ValueError as exc:
                raise platform_error(f"{kind} correlation returned non-JSON", ServiceError) from exc
            if not isinstance(payload, dict):
                raise platform_error(f"{kind} correlation returned a non-object payload", ServiceError)
            state = str(payload.get("result") or payload.get("status") or "").strip().upper()
            if kind == "prod" and (state == "ERROR" or payload.get("error")):
                raise platform_error(f"平台报告生产相关计算出错（{alpha_id}）。")
            if kind == "self" and (state == "ERROR" or payload.get("error")):
                raise platform_error(f"平台报告自相关计算出错（{alpha_id}）。", ServiceError)
            maximum = payload.get("max")
            if (kind == "prod" and maximum is not None and
                    not (type(maximum) in (int, float) and -1 <= maximum <= 1)):
                raise platform_error(f"平台返回无效的生产相关值（{alpha_id}）。")
            ready = (kind == "power-pool" or (state != "PENDING" and (maximum is not None or
                     (kind == "self" and isinstance(payload.get("records"), list)))))
            if ready:
                raw_bytes = getattr(response, "content", None)
                if not isinstance(raw_bytes, (bytes, bytearray)):
                    raw_bytes = body_text.encode("utf-8")
                return {
                    "alpha_id": alpha_id,
                    "kind": kind,
                    "source": f"GET /alphas/{alpha_id}/correlations/{kind}",
                    "captured_at": datetime.now(timezone.utc).isoformat(),
                    "http_status": status,
                    "response_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "schema": payload.get("schema"),
                    "max": payload.get("max"),
                    "min": payload.get("min"),
                    "records": payload.get("records") or [],
                    "raw_json_response": payload,
                }

        if on_event and kind != "self":
            on_event({"event": "correlation_pending", "alpha_id": alpha_id, "kind": kind, **receipt})
        if max_attempts is not None and attempt >= max_attempts:
            break
        if max_wait_seconds <= 0 or time.monotonic() >= deadline:
            break
        wait = last_retry_after or (2.0 if max_step_wait is None else min(2.0, max_step_wait))
        remaining = deadline - time.monotonic()
        if wait >= remaining:
            break
        time.sleep(wait)

    elapsed = round(time.monotonic() - started, 3)
    delay = f"服务端建议再等 {last_retry_after:g} 秒" if last_retry_after else "服务端未提供建议间隔"
    timing = f"已等待 {elapsed:g} 秒，{delay}，本次等待上限 {max_wait_seconds:g} 秒"
    details = {"alpha_id": alpha_id, **receipts[-1], "elapsed_seconds": elapsed,
               "attempts": attempt}
    if kind == "self":
        details["receipts"] = receipts
    if last_status == 429:
        error = RateLimited(
            f"平台限制了相关性请求（HTTP 429，{timing}）。",
            retry_after=last_retry_after if last_retry_after and last_retry_after > 0 else None,
        )
    elif kind == "prod" and not 200 <= last_status < 300:
        error = CorrelationComputationError(f"生产相关接口返回 HTTP {last_status}（{timing}）。")
    elif kind == "prod":
        error = CorrelationPending(f"平台仍在计算生产相关（{timing}）；不是失败，不需要重跑仿真。")
    elif kind == "self":
        last_body = receipts[-1]["response_body"]
        body = last_body[:160] if last_body else "空响应体"
        error = CorrelationPending(
            f"自相关仍未返回结果。已重试 {attempt - 1} 次共 {elapsed:g} 秒（总请求 {attempt} 次）；"
            f"最后一次回执是 HTTP {last_status}，{body}（{delay}，本次等待上限 {max_wait_seconds:g} 秒）。")
    else:
        error = ServiceError(f"{kind}-correlation stayed pending or empty for {alpha_id} ({timing})")
    error.hint = command
    error.details = details
    if last_retry_after and last_retry_after > 0:
        error.retry_after = last_retry_after
    raise error


def fetch_self_correlation(s, alpha_id, tries=6, max_wait=5.0, *,
                           max_wait_seconds=None, on_event=None):
    """Return the platform's own self-correlation view for one alpha.

    The counterpart's Sharpe determines whether the substitute route clears its
    required margin; a bare maximum correlation cannot answer that question.

    The endpoint frequently answers HTTP 200 with an *empty body* plus a Retry-After
    header. That means "not now", not "no data": reading it as absence silently
    reports an alpha as uncorrelated. The response is retried while the body is blank.
    """
    if max_wait_seconds is None:
        capture = _fetch_alpha_correlation_endpoint(
            s, alpha_id, "self",
            max_wait_seconds=max(0.0, float(max_wait) * int(tries)),
            max_step_wait=float(max_wait),
            max_attempts=int(tries),
            on_event=on_event,
        )
    else:
        capture = _fetch_alpha_correlation_endpoint(
            s, alpha_id, "self",
            max_wait_seconds=max_wait_seconds,
            on_event=on_event,
        )
    return {
        "alpha_id": alpha_id,
        "max": capture["max"],
        "min": capture["min"],
        "records": capture["records"],
        "schema": capture["schema"],
        "captured_at": capture["captured_at"],
    }


def fetch_prod_correlation(s, alpha_id, *, max_wait_seconds=60.0, on_event=None):
    """Fetch production correlation histogram/records via ``GET /alphas/{id}/correlations/prod``."""
    return _fetch_alpha_correlation_endpoint(
        s, alpha_id, "prod", max_wait_seconds=max_wait_seconds, on_event=on_event
    )


def build_prod_correlation_archive(alpha_id, capture):
    """Package a ``fetch_prod_correlation`` capture into the ``--pc-distribution`` archive contract."""
    if not transport.valid_simulation_id(alpha_id):
        raise ValueError("invalid Alpha ID")
    if not isinstance(capture, dict) or not isinstance(capture.get("raw_json_response"), dict):
        raise ValueError("capture must contain raw_json_response from fetch_prod_correlation")
    return {
        "source": "GET /alphas/{id}/correlations/prod",
        "requested_ids": [alpha_id],
        "results": {
            alpha_id: [{
                "captured_at": capture["captured_at"],
                "http_status": capture.get("http_status", 200),
                "retry_after": capture.get("retry_after"),
                "response_sha256": capture.get("response_sha256"),
                "raw_json_response": capture["raw_json_response"],
            }],
        },
    }


def fetch_power_pool_correlation(s, alpha_id, *, max_wait_seconds=60.0, on_event=None):
    """Fetch Power Pool correlation detail via ``GET /alphas/{id}/correlations/power-pool``."""
    return _fetch_alpha_correlation_endpoint(
        s, alpha_id, "power-pool", max_wait_seconds=max_wait_seconds, on_event=on_event
    )


def power_pool_correlation_verdict(payload, limit=0.5):
    """Evaluate Power Pool correlation against its strict ``< limit`` ceiling (default 0.5)."""
    records = payload.get("records") or []
    max_corr = payload.get("max")
    max_valid = type(max_corr) in (int, float) and math.isfinite(max_corr)
    counterparts = []
    bins_at_or_above = 0
    is_histogram = bool(
        records and all(
            isinstance(row, (list, tuple)) and len(row) == 3
            and type(row[0]) in (int, float) and type(row[1]) in (int, float)
            and type(row[2]) is int
            for row in records
        )
    )
    if is_histogram:
        bins_at_or_above = sum(
            row[2] for row in records if row[0] >= limit or (row[1] > limit and row[2] > 0 and max_valid and max_corr >= limit)
        )
    else:
        for row in records:
            if (isinstance(row, (list, tuple)) and len(row) > 5
                    and type(row[5]) in (int, float) and math.isfinite(row[5])
                    and abs(row[5]) >= limit):
                counterparts.append({
                    "alpha_id": row[0],
                    "name": row[1] if len(row) > 1 else None,
                    "correlation": row[5],
                    "sharpe": row[6] if len(row) > 6 else None,
                })
    known = bool(records) or max_valid
    blocked = bool(counterparts) or bins_at_or_above > 0 or (max_valid and abs(max_corr) >= limit)
    if not known:
        reason = "no Power Pool correlation records: not scored yet"
    elif blocked:
        reason = f"Power Pool correlation at or above limit (< {limit:g} required)"
    else:
        reason = "Power Pool correlation strictly below limit"
    return {
        "blocked": blocked,
        "known": known,
        "limit": limit,
        "max_correlation": max_corr if max_valid else None,
        "records": len(records),
        "counterparts": counterparts,
        "bins_at_or_above_limit": bins_at_or_above if is_histogram else None,
        "reason": reason,
    }


def self_correlation_verdict(payload, limit=0.7, sharpe_margin=1.10):
    """Decide whether a submission is blocked, and whether the substitute route holds.

    The rule allows a correlated alpha through when its Sharpe exceeds, by the margin,
    the Sharpe of *every* alpha it correlates with above the limit - not merely the
    worst one. Checking only the maximum correlation's counterpart is the tempting
    shortcut and it is wrong in the direction that matters: a second, higher-Sharpe
    counterpart raises the bar.
    """
    records = payload.get("records") or []
    correlated = [row for row in records
                  if len(row) > 5 and isinstance(row[5], (int, float))
                  and abs(row[5]) > limit]
    if not correlated:
        # `known` separates two things that look identical in `blocked`: a real
        # measurement where everything sits under the limit, and a payload with no
        # records at all because the platform has not scored this alpha yet. Reading
        # the second as "clear" is the same mistake as reading an empty body as
        # zero correlation, one layer up -- and it is how an unscored alpha gets
        # reported as submittable.
        return {"blocked": False, "known": bool(records),
                "reason": "nothing above the correlation limit" if records
                          else "no correlation records: not scored yet",
                "counterparts": [], "sharpe_needed": None, "records": len(records)}

    sharpes = [row[6] for row in correlated if len(row) > 6 and isinstance(row[6], (int, float))]
    needed = max(sharpes) * sharpe_margin if sharpes else None
    return {
        "blocked": True,
        "known": True,
        "records": len(records),
        "reason": "self-correlation above the limit",
        "counterparts": [
            {"alpha_id": row[0], "name": row[1], "correlation": row[5],
             "sharpe": row[6] if len(row) > 6 else None,
             "fitness": row[9] if len(row) > 9 else None}
            for row in correlated
        ],
        "sharpe_needed": round(needed, 4) if needed else None,
    }
