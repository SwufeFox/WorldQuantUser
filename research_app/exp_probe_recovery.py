"""Saved probe batch loading, persistence, reconciliation, and platform task recovery."""

from __future__ import annotations

import heapq
import inspect
import json
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import alpha_registry
import cache_store
import machine_lib as ml
import research_paths
import simulation_capabilities
import simulation_slots

from . import costs, incentives, research_route, selection
from .exp_common import (
    _CHECKPOINT_POLL_FIELDS,
    _MULTI_CHECKPOINT_FIELDS,
    _PROBE_CONTEXT_FIELDS,
    _batch_incomplete_labels,
    _checkpoint_event_updates,
    _checkpoint_lock_details,
    _commit_checkpoint_records,
    _has_finished_result,
    _merge_checkpoint_record,
    _multi_options,
    _native_parent_pending,
    _probe_comparisons,
    _probe_routes,
    _probe_summary,
    _probe_visible_row,
    _request_fingerprint,
    _selection_call,
    _settings_signature,
    _simulation_deadline,
    _train_metrics,
    _validate_saved_native_owner,
)
from .runtime import CliError, note, protect_output, with_session as _default_with_session


def _probe_row(record, arm, gate, show_test):
    from .simulation_diagnostics import resource_limit

    train = _train_metrics(record)
    row = {"label": arm["label"], "alpha_id": record.get("alpha_id"),
           "role": alpha_registry.evidence_role(arm, record),
           "design": arm.get("design"), "proxy_of": arm.get("proxy_of"),
           "expression": arm["expression"], "decay": record.get("decay"),
           "settings": dict(record["settings"]),
           "settings_signature": _settings_signature(record["settings"]),
           "status": record.get("status"), "error": record.get("error"),
           "train_sharpe": train.get("sharpe"), "train_fitness": train.get("fitness"),
           "train_turnover": train.get("turnover"), "train_returns": train.get("returns"),
           "train_margin": train.get("margin"),
           "train_sharpe_h1": (record.get("half_sharpes") or (None, None))[0],
           "train_sharpe_h2": (record.get("half_sharpes") or (None, None))[1],
           "ops": arm["ops"], "gate": gate}
    row["incentives"] = incentives.check_summary(record.get("checks"))
    if diagnostic := resource_limit(record, arm["expression"]):
        row["diagnostic"] = diagnostic
    if "classification_ids" in record:
        row["classification_ids"] = record["classification_ids"]
    for key in (*_CHECKPOINT_POLL_FIELDS, *_MULTI_CHECKPOINT_FIELDS,
                "submission_attempted", "submission_refused", "evaluation_status",
                "progress_observation", "platform_stall", "local_stop_reason"):
        if key in record:
            row[key] = record[key]
    if show_test:
        metrics = record.get("metrics") or {}
        row.update({"sharpe": metrics.get("sharpe"), "fitness": metrics.get("fitness"),
                    "turnover": metrics.get("turnover"),
                    "test_sharpe": ((record.get("out_of_sample") or {}).get("test") or {}).get("sharpe"),
                    "failed_checks": sorted(key for key, body in (record.get("checks") or {}).items()
                                            if isinstance(body, dict) and body.get("result") == "FAIL")})
    return row


def _submission_state(record):
    if _terminal_probe_without_alpha(record):
        return "terminal"
    if record.get("alpha_id") or record.get("progress_url") or record.get("multi_parent_url"):
        return "accepted"
    return "not_submitted" if record.get("submission_attempted") is False else "unknown_submission"


def _probe_document_update(document, target):
    arms, records = document["arms"], document["records"]
    rows = [_probe_row(record, arm, (document.get("gate") or [{}] * len(arms))[index], True)
            for index, (record, arm) in enumerate(zip(records, arms))]
    for index, row in enumerate(rows):
        row["arm_index"] = index
        row["submission_state"] = _submission_state(records[index])
        row["cost_evidence"] = costs.evidence(_train_metrics(records[index]), "train", document.get("cost_bps"))
    incomplete = _batch_incomplete_labels(rows, records)
    document.update({"rows": rows, "complete": not incomplete, "incomplete": incomplete,
                     "all_empty": bool(rows) and len(incomplete) == len(rows),
                     "comparisons": _probe_comparisons(rows, document.get("design"))})
    document["execution"] = {"total": len(rows), "finished": sum(_has_finished_result(r) for r in records),
        "train_evidence": len(rows) - len(incomplete),
        **{state: sum(row["submission_state"] == state for row in rows)
           for state in ("accepted", "not_submitted", "unknown_submission", "terminal")}}
    if (document.get("execution_stop") or {}).get("reason") == "stopped_by_design_change":
        document["next_actions"] = []
        document.pop("quick_pnl", None)
        return
    pending_quick_pnl = [arm["label"] for arm, record in zip(arms, records)
                         if ml.is_quick_simulation(record) and _probe_needs_train_pnl(record)
                         and (record.get("pnl_evidence") or {}).get("complete") is not True]
    if pending_quick_pnl:
        document["quick_pnl"] = {
            "pending_labels": pending_quick_pnl, "platform_read_only": True,
            "recover_argv": ["python", "research_cli.py", "--research-dir", research_paths.research_dir(),
                             "probe", "--recover", str(target)],
        }
    else:
        document.pop("quick_pnl", None)
    actions = []
    if any(_probe_needs_recovery(row) for row in rows):
        actions.append({"action": "recover", "batch_path": str(target), "platform_read_only": True})
    if any(row["submission_state"] == "not_submitted"
           or (row["submission_state"] == "accepted"
               and ((row.get("progress_url") and not row.get("platform_stall")) or _native_parent_pending(row)))
           for row in rows):
        actions.append({"action": "resume", "batch_path": str(target), "requires_explicit_request": True})
    if document.get("recording_policy", {}).get("enabled") and not document.get("recording"):
        actions.append({"action": "recover", "batch_path": str(target), "reason": "reconcile_recording"})
    document["next_actions"] = actions
    for action in actions:
        action["argv"] = ["python", "research_cli.py", "--research-dir", research_paths.research_dir(),
                          "probe", "--" + action["action"], str(target)]


def _probe_response(document, path, show_test=False, manifest=None, summary=False):
    keys = ("name", *_PROBE_CONTEXT_FIELDS, "track", "routes", "run_id", "started_at", "request_fingerprint",
            "arm_order", "design", "complete", "incomplete", "all_empty", "comparisons",
            "execution", "execution_stop", "recording", "recording_policy", "next_actions", "quick_pnl", "preflight",
            "preflight_deferred",
            "concurrency", "scheduling", "capability_snapshot", "multi_size")
    rows = [_probe_visible_row(row, show_test) for row in document["rows"]]
    if manifest is not None:
        sources = {row.get("source_file") for row in manifest["rows"] if row.get("source_file")}
        matching_sources = []
        for source in sources:
            if Path(source).resolve() == Path(path).resolve():
                matching_sources.append(source)
                continue
            try:
                canonical, _saved = _load_probe_batch(source)
            except CliError:
                continue
            if canonical == Path(path).resolve():
                matching_sources.append(source)
        current = [{**row, "source_file": source} for source in matching_sources for row in rows
                   if row.get("alpha_id")]
        rows = _selection_call(selection.ordered_rows, manifest, current)
    response = {key: document[key] for key in keys if key in document}
    response.update({"path": str(path), "rows": rows, "show_test": show_test,
                     "simulated": document["execution"]["accepted"]})
    if document.get("recording"):
        response["registry"] = document["recording"]
    if manifest:
        response["selection_id"] = manifest["selection_id"]
    if summary:
        response["summary"] = _probe_summary(response)
    return response


def _probe_reconcile(document):
    policy = document.get("recording_policy")
    if not policy or not policy.get("enabled"):
        document["recording"] = {"state": "skipped" if policy else "deferred",
            "reason": "recording_disabled" if policy else "legacy_recording_policy_unknown",
            "recorded": 0, "appended": 0}
        return
    records = []
    for arm, record in zip(document["arms"], document["records"]):
        records.append({**record, "idea": arm.get("idea") or document.get("idea"),
            "note": arm.get("note") or document.get("note"),
            "provenance": {"run_id": document.get("run_id"),
                "request_fingerprint": document.get("request_fingerprint"),
                "source_spec": document.get("spec"), "arm_label": arm["label"]}})
    summary = alpha_registry.record_simulation(
        records, {}, idea=document.get("idea"), mechanism=document.get("mechanism"),
        note=document.get("note"), registry_path=policy["registry"], source="simulate", batch=document.get("name"))
    # Checkpoint callbacks may have already written rows during this invocation.
    summary["appended"] += (document.get("recording") or {}).get("appended", 0)
    document["recording"] = {"state": "reconciled", **summary}


def _probe_needs_train_pnl(record):
    return (bool(record.get("alpha_id")) and _has_finished_result(record)
            and bool(((record.get("out_of_sample") or {}).get("test") or {}).get("startDate"))
            and (not record.get("half_sharpes") or any(value is None for value in record["half_sharpes"])))


def _probe_halves(session, records, *, deadline=None, defer_quick_pnl=False):
    from .exp_compare import half_split_sharpes

    eligible = []
    for record in records:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if defer_quick_pnl and ml.is_quick_simulation(record):
            continue
        if not _has_finished_result(record) or not record.get("alpha_id"):
            continue
        boundary = ((record.get("out_of_sample") or {}).get("test") or {}).get("startDate")
        if not boundary:
            record["half_sharpes"] = [None, None]
            continue
        if record.get("half_sharpes") and all(value is not None for value in record["half_sharpes"]):
            continue
        eligible.append((record, boundary))

    if not eligible:
        return

    from requests.exceptions import RequestException

    rdir = Path(research_paths.ensure_dir())
    pnl_dir = rdir / "pnl"
    reports = {}
    errors = {}
    try:
        loaded = ml.fetch_daily_pnls(
            session,
            [record["alpha_id"] for record, _ in eligible],
            cache_dir=pnl_dir,
            max_age_hours=24,
            reports=reports,
            errors=errors,
            deadline=deadline,
        )
    except (ml.BrainError, RequestException, OSError) as exc:
        for record, _ in eligible:
            record["half_sharpes"] = [None, None]
            record["half_sharpes_error"] = str(exc)
        return

    for record, boundary in eligible:
        alpha_id = record["alpha_id"]
        if alpha_id in errors:
            exc = errors[alpha_id]
            if isinstance(exc, (ml.BrainError, RequestException, OSError)):
                record["half_sharpes"] = [None, None]
                record["half_sharpes_error"] = str(exc)
                continue
            raise exc
        if alpha_id not in loaded:
            continue
        pnl = loaded[alpha_id]
        evidence = reports.get(alpha_id, {})
        record["pnl_evidence"] = evidence
        record["half_sharpes"] = half_split_sharpes(pnl, boundary) if evidence.get("complete") is True else (None, None)
        record.pop("half_sharpes_error", None)
        if isinstance(pnl, dict) and pnl:
            try:
                from . import local_corr

                reg = (record.get("settings") or {}).get("region")
                lc = local_corr.score_pnl_local_corr(
                    alpha_id,
                    pnl,
                    region=reg,
                    research_dir=rdir,
                    pnl_dir=pnl_dir,
                    end_day=str(boundary)[:10],
                )
                if lc is not None:
                    record["local_corr"] = lc
            except Exception:
                pass


def _probe_checkpoint_record(previous, arm, payload, *, submitting):
    merged = _merge_checkpoint_record(previous, payload)
    merged.update({"settings": dict(arm["settings"]), "expression": arm["expression"],
                   "mechanism": arm["label"], "decay": arm["settings"]["decay"]})
    merged["role"] = alpha_registry.evidence_role(arm, previous, payload)
    if submitting:
        merged.update({"submission_attempted": True, "status": "UNKNOWN_SUBMISSION"})
    if merged.get("alpha_id") or merged.get("progress_url") or merged.get("multi_parent_url"):
        merged["submission_attempted"] = True
    if _has_finished_result(merged):
        for key in ("progress_url", "next_poll_at", "metrics_pending"):
            if key not in payload:
                merged.pop(key, None)
    return merged


def _save_probe_checkpoint(document, target, *, indent=None):
    _probe_document_update(document, target)
    cache_store.write_json_atomic(target, document, indent=indent)


def _save_probe_records(document, target, updates, *, submitting=False):
    records, arms = document["records"], document["arms"]
    replacements = {
        index: _probe_checkpoint_record(records[index], arms[index], payload, submitting=submitting)
        for index, payload in updates
    }

    def persist(pending):
        if not submitting and (pending.get("recording_policy") or {}).get("enabled") and any(
            _has_finished_result(row) or _terminal_probe_without_alpha(row) or row.get("platform_stall")
            for row in replacements.values()
        ):
            try:
                _probe_reconcile(pending)
            except (OSError, ValueError, cache_store.CacheError) as exc:
                note("probe seed recording deferred: %s" % exc)
        _save_probe_checkpoint(pending, target)

    _commit_checkpoint_records(document, replacements, persist)


def _save_probe_progress(document, target, indices, kind, payload):
    updates = ((indices[index], row) for index, row in _checkpoint_event_updates(kind, payload, len(indices)))
    _save_probe_records(document, target, updates, submitting=kind in {"submitting", "multi_submitting"})


def _recovery_expression_key(expression, language):
    if not expression:
        return None
    if ml.is_python_language(language):
        return alpha_registry.expression_hash(expression, language=language)
    from fastexpr_ast import ParseError, parse

    # A formatted submission and its captured source have the same tree.
    # Keep opaque source exact instead of dropping whitespace inside strings.
    try:
        return "fastexpr", parse(expression).render()
    except (ParseError, RecursionError):
        return "raw", expression.strip()


def _probe_recovery_index(session, limit, pages, deadline):
    index = {}
    for page in range(pages):
        if time.monotonic() >= deadline:
            raise ml.RateLimited("probe recovery wait budget expired during alpha lookup")
        batch = ml.list_alphas(session, limit=limit, offset=page * limit,
                               order="-dateCreated", status="UNSUBMITTED", deadline=deadline)
        for alpha in batch:
            code, _description, _ops = ml.regular_expression(alpha)
            key = _recovery_expression_key(code, ml.alpha_language(alpha))
            if key:
                index.setdefault(key, []).append({"alpha_id": alpha.get("id"),
                    "signature": _settings_signature(alpha.get("settings"))})
        if len(batch) < limit:
            break
    return index


def _terminal_probe_without_alpha(record):
    attempted = record.get("submission_attempted")
    if record.get("alpha_id"):
        return False
    if record.get("submission_refused") is True and alpha_registry.terminal_execution_failure(record):
        return True
    if attempted is False:
        return False
    status = str(record.get("status") or "").upper()
    # Legacy rows can describe unlocated successful results. An explicit POST
    # attempt distinguishes today's terminal no-ID result from that old layout.
    return (status in simulation_slots.TERMINAL_FAILURE_STATUSES
            or (attempted is True and status in simulation_slots.TERMINAL_STATUSES))


def _probe_needs_recovery(row):
    if row.get("platform_stall") or row.get("local_stop_reason") == "stopped_by_design_change":
        return False
    if _native_parent_pending(row):
        return True
    return (row.get("submission_attempted") is not False
            and (row.get("train_fitness") is None or row.get("metrics_pending"))
            and not _terminal_probe_without_alpha(row))


_PROBE_RECOVERY_MAX_WORKERS = 8
_PROBE_CHECKPOINT_FLUSH_INTERVAL = 1.0


def _accepts_keyword(func, name):
    side_effect = getattr(func, "side_effect", None)
    target = side_effect if callable(side_effect) else func
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _recover_probe_rows(session, rows, limit=400, pages=3, max_wait_seconds=300.0,
                        on_progress=None, *, deadline=None, max_workers=None):
    """Read known jobs first; use expression/settings lookup only for unidentified arms."""
    from requests.exceptions import RequestException

    limit = min(100, max(1, limit))
    missing = [row for row in rows if row.get("train_fitness") is None or row.get("metrics_pending")]
    matched, still_missing, ambiguous = {}, set(), []
    not_submitted = [row["label"] for row in missing if row.get("submission_attempted") is False]
    if deadline is None:
        deadline = time.monotonic() + max_wait_seconds

    ready = deque()
    unidentified = deque()
    now_mono = time.monotonic()
    now_wall = time.time()
    for row in sorted(missing, key=lambda item: not (item.get("alpha_id") or item.get("progress_url"))):
        label = row["label"]
        if (not _probe_needs_recovery(row) or now_mono >= deadline
                or (row.get("next_poll_at") or 0) > now_wall):
            still_missing.add(label)
            continue
        if row.get("alpha_id"):
            ready.append(("metrics", row))
        elif row.get("progress_url"):
            ready.append(("poll", row))
        else:
            unidentified.append(row)

    eligible_count = len(ready) + len(unidentified)
    if eligible_count == 0:
        return {"recovered": len(matched), "still_missing": [row["label"] for row in missing
                                                               if row["label"] in still_missing],
                "ambiguous": ambiguous, "matched": matched, "not_submitted": not_submitted}

    if max_workers is None:
        max_workers = _PROBE_RECOVERY_MAX_WORKERS
    worker_count = min(max(1, int(max_workers)), eligible_count)
    use_isolated = False
    if worker_count > 1:
        try:
            import requests
            use_isolated = isinstance(session, requests.Session)
        except ImportError:
            use_isolated = False

    poll_nonblocking = _accepts_keyword(ml.poll_simulation, "sleep_on_retry_after")
    metrics_nonblocking = _accepts_keyword(ml.fetch_alpha_metrics, "sleep_on_retry_after")

    thread_local = threading.local()
    created_sessions = []
    sessions_lock = threading.Lock()
    stop_event = threading.Event()

    def get_worker_session():
        if not use_isolated:
            return session
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = ml.isolated_session(session)
            thread_local.session = sess
            with sessions_lock:
                created_sessions.append(sess)
        return sess

    def poll_task(progress_url, observation):
        if stop_event.is_set() or time.monotonic() >= deadline:
            return "stopped", None
        try:
            worker_s = get_worker_session()
            options = {"progress_observation": observation} if observation else {}
            if poll_nonblocking:
                options["sleep_on_retry_after"] = False
            progress = ml.poll_simulation(worker_s, progress_url, deadline=deadline, **options)
            return "ok", progress
        except ml.AuthError as exc:
            stop_event.set()
            return "auth_error", exc
        except ml.NotFound as exc:
            return "not_found", exc
        except (ml.BrainError, RequestException) as exc:
            return "error", exc
        except Exception as exc:
            stop_event.set()
            return "fatal", exc

    def metrics_task(alpha_id):
        if stop_event.is_set() or time.monotonic() >= deadline:
            return "stopped", None
        try:
            worker_s = get_worker_session()
            options = {"sleep_on_retry_after": False} if metrics_nonblocking else {}
            payload = ml.fetch_alpha_metrics(worker_s, alpha_id, deadline=deadline, **options)
            return "ok", payload
        except ml.AuthError as exc:
            stop_event.set()
            return "auth_error", exc
        except ml.NotFound as exc:
            return "not_found", exc
        except (ml.BrainError, RequestException) as exc:
            return "error", exc
        except Exception as exc:
            stop_event.set()
            return "fatal", exc

    delayed = []
    deferred_rows = set()
    seq = 0
    index = lookup_error = None
    fatal_error = None

    def schedule_delay(stage, row, delay_seconds):
        nonlocal seq
        seq += 1
        deferred_rows.add(id(row))
        heapq.heappush(delayed, (time.monotonic() + delay_seconds, seq, stage, row))

    def resolve_unidentified():
        nonlocal index, lookup_error, fatal_error
        while unidentified and not stop_event.is_set():
            if time.monotonic() >= deadline:
                break
            row = unidentified.popleft()
            label = row["label"]
            if not row.get("settings") and row.get("settings_signature") in (None, "", "{}"):
                still_missing.add(label)
                continue
            if index is None and lookup_error is None:
                try:
                    index = _probe_recovery_index(session, limit, pages, deadline)
                except ml.AuthError as exc:
                    fatal_error = exc
                    stop_event.set()
                    return
                except (ml.BrainError, RequestException) as exc:
                    lookup_error = exc
            if lookup_error is not None:
                row["error"] = str(lookup_error)
                still_missing.add(label)
                if on_progress:
                    on_progress(row)
                continue
            wanted = (_settings_signature(row["settings"]) if "settings" in row
                      else row.get("settings_signature") or _settings_signature(None))
            key = _recovery_expression_key(row.get("expression"), _recovery_language(row, wanted))
            exact = [candidate for candidate in index.get(key, [])
                     if candidate["signature"] == wanted]
            if len(exact) != 1:
                if len(exact) > 1:
                    ambiguous.append({"label": label,
                                      "candidates": [item["alpha_id"] for item in exact]})
                still_missing.add(label)
                continue
            alpha_id = exact[0]["alpha_id"]
            row["alpha_id"] = alpha_id
            row["metrics_pending"] = True
            if on_progress:
                on_progress(row)
            if time.monotonic() < deadline and not stop_event.is_set():
                ready.append(("metrics", row))
            else:
                still_missing.add(label)

    def handle_result(stage, row, outcome):
        nonlocal fatal_error
        kind, value = outcome
        label = row["label"]
        if kind in ("auth_error", "fatal"):
            if fatal_error is None:
                fatal_error = value
            stop_event.set()
            return
        if kind == "stopped":
            still_missing.add(label)
            if id(row) in deferred_rows:
                deferred_rows.discard(id(row))
                if on_progress:
                    on_progress(row)
            return
        if kind == "not_found":
            deferred_rows.discard(id(row))
            if stage == "poll":
                # An expired or temporarily invisible receipt does not prove
                # that POST never happened. An older matching expression is
                # not proof of this job's outcome either; retain the receipt.
                row["error"] = "simulation receipt not found; submission remains unresolved"
            else:
                row["error"] = "alpha evidence not found; keep the accepted request for read-only recovery"
            row["next_poll_at"] = time.time() + 15
            still_missing.add(label)
            if on_progress:
                on_progress(row)
            return
        if kind == "error":
            deferred_rows.discard(id(row))
            row["error"] = str(value)
            still_missing.add(label)
            if on_progress:
                on_progress(row)
            return

        if stage == "poll":
            progress = value
            if progress is None:
                deferred_rows.discard(id(row))
                unidentified.append(row)
                return
            status = str(progress.get("status") or "").upper()
            if status == "PLATFORM_STALLED":
                deferred_rows.discard(id(row))
                ml.mark_platform_stalled(row, progress["platform_stall"])
                still_missing.add(label)
                if on_progress:
                    on_progress(row)
                return
            if progress.get("progress_observation"):
                row["progress_observation"] = progress["progress_observation"]
            row["status"] = status or None
            row["submission_attempted"] = True
            alpha_id = progress.get("alpha")
            if not alpha_id:
                row["error"] = progress.get("message")
                if _terminal_probe_without_alpha(row):
                    deferred_rows.discard(id(row))
                    for key in _CHECKPOINT_POLL_FIELDS:
                        row.pop(key, None)
                    still_missing.add(label)
                    if on_progress:
                        on_progress(row)
                    return
                wait_seconds = progress.get("next_poll_after_seconds")
                delay = max(0.0, float(wait_seconds)) if wait_seconds is not None else None
                if (poll_nonblocking and status == "PENDING" and delay is not None and delay > 0
                        and time.monotonic() + delay < deadline and not stop_event.is_set()):
                    row["next_poll_at"] = time.time() + delay
                    schedule_delay("poll", row, delay)
                    return
                deferred_rows.discard(id(row))
                if wait_seconds is not None:
                    row["next_poll_at"] = time.time() + max(0, float(wait_seconds))
                still_missing.add(label)
                if on_progress:
                    on_progress(row)
                return
            deferred_rows.discard(id(row))
            row["alpha_id"] = alpha_id
            row["simulation_status"] = row["status"]
            row["metrics_pending"] = True
            row.pop("progress_url", None)
            row.pop("next_poll_at", None)
            row.pop("poll_after_seconds", None)
            if on_progress:
                on_progress(row)
            if time.monotonic() < deadline and not stop_event.is_set():
                ready.append(("metrics", row))
            else:
                still_missing.add(label)
            return

        payload = value
        if payload.get("_deferred"):
            wait_seconds = max(0.0, float(payload.get("next_poll_after_seconds") or 0))
            if (metrics_nonblocking and wait_seconds > 0
                    and time.monotonic() + wait_seconds < deadline and not stop_event.is_set()):
                ml.defer_alpha_metrics(row, payload)
                schedule_delay("metrics", row, wait_seconds)
                return
            deferred_rows.discard(id(row))
            ml.defer_alpha_metrics(row, payload)
            still_missing.add(label)
            if on_progress:
                on_progress(row)
            return

        deferred_rows.discard(id(row))
        alpha_id = row["alpha_id"]
        split = ml.extract_split(payload) or {}
        train = split.get("train") or {}
        if train.get("fitness") is None:
            still_missing.add(label)
        row.update({"status": payload.get("status") or row.get("simulation_status") or row.get("status"),
                    "train_sharpe": train.get("sharpe"),
                    "train_fitness": train.get("fitness"), "train_turnover": train.get("turnover"),
                    "train_returns": train.get("returns"), "error": None,
                    "settings_signature": _settings_signature(row.get("settings"))})
        row.pop("metrics_pending", None)
        row.pop("next_poll_at", None)
        row.pop("poll_after_seconds", None)
        row.pop("simulation_status", None)
        raw = {"alpha_id": alpha_id, "status": row["status"],
               "role": row.get("role"),
               "expression": row.get("expression"), "settings": row.get("settings") or {},
               "metrics": payload.get("is"), "out_of_sample": split,
               "checks": ml._extract_checks(payload), "error": None,
               "submission_attempted": True, "mechanism": label,
               "decay": (row.get("settings") or {}).get("decay")}
        classifications = ml.alpha_classification_ids(payload)
        if classifications is not None:
            raw["classification_ids"] = classifications
        if train.get("fitness") is not None:
            matched[label] = alpha_id
        if on_progress:
            on_progress(row, raw)

    in_flight = {}
    try:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            while not stop_event.is_set() and (ready or in_flight or delayed or unidentified):
                now = time.monotonic()
                while delayed and delayed[0][0] <= now:
                    _, _, stage, row = heapq.heappop(delayed)
                    ready.append((stage, row))

                if now >= deadline:
                    break

                while ready and len(in_flight) < worker_count and not stop_event.is_set():
                    stage, row = ready.popleft()
                    if time.monotonic() >= deadline:
                        ready.appendleft((stage, row))
                        break
                    if stage == "poll":
                        obs = row.get("progress_observation")
                        fut = executor.submit(poll_task, row["progress_url"], dict(obs) if obs else None)
                    else:
                        fut = executor.submit(metrics_task, row["alpha_id"])
                    in_flight[fut] = (stage, row)

                if not in_flight and not ready and unidentified:
                    resolve_unidentified()
                    continue

                if in_flight:
                    timeout = max(0.0, deadline - time.monotonic())
                    if delayed:
                        timeout = min(timeout, max(0.0, delayed[0][0] - time.monotonic()))
                    done, _ = wait(in_flight, timeout=timeout, return_when=FIRST_COMPLETED)
                    for fut in done:
                        stage, row = in_flight.pop(fut)
                        handle_result(stage, row, fut.result())
                        if stop_event.is_set():
                            for pending_fut in list(in_flight):
                                pending_fut.cancel()
                            break
                elif delayed:
                    next_at = delayed[0][0]
                    if next_at >= deadline:
                        break
                    sleep_for = next_at - time.monotonic()
                    if sleep_for > 0:
                        time.sleep(sleep_for)

            if in_flight:
                for pending_fut in list(in_flight):
                    pending_fut.cancel()
                if not stop_event.is_set():
                    for pending_fut, (_stage, row) in list(in_flight.items()):
                        still_missing.add(row["label"])
                        if id(row) in deferred_rows:
                            deferred_rows.discard(id(row))
                            if on_progress:
                                on_progress(row)
    finally:
        for sess in created_sessions:
            close_fn = getattr(sess, "close", None)
            if callable(close_fn):
                close_fn()

    if fatal_error is not None:
        raise fatal_error

    for _stage, row in ready:
        still_missing.add(row["label"])
        if id(row) in deferred_rows:
            deferred_rows.discard(id(row))
            if on_progress:
                on_progress(row)
    for _, _, _stage, row in delayed:
        still_missing.add(row["label"])
        if id(row) in deferred_rows:
            deferred_rows.discard(id(row))
            if on_progress:
                on_progress(row)
    for row in unidentified:
        still_missing.add(row["label"])

    return {"recovered": len(matched), "still_missing": [row["label"] for row in missing
                                                           if row["label"] in still_missing],
            "ambiguous": ambiguous, "matched": matched, "not_submitted": not_submitted}


def _recovery_language(row, signature):
    settings = row.get("settings")
    if not isinstance(settings, dict):
        try:
            settings = json.loads(signature)
        except (TypeError, ValueError):
            return None
    return settings.get("language") if isinstance(settings, dict) else None


def _load_probe_batch(value, *, source_paths=None, within=None, observe_source=None):
    alias = Path(value).expanduser()
    visited = set()
    while True:
        try:
            path = alias.resolve()
        except (OSError, RuntimeError) as exc:
            raise CliError("INVALID_INPUT", "cannot resolve probe response path %s" % alias, str(exc)) from exc
        if within is not None and not path.is_relative_to(within):
            raise CliError("INVALID_INPUT", "probe response path is outside the research directory",
                           "keep probe batches and responses inside the active research directory")
        if path in visited:
            raise CliError("INVALID_INPUT", "cyclic probe response path",
                           "pass the canonical batch file path directly")
        visited.add(path)
        if source_paths is not None:
            source_paths.add(path)
        if observe_source is not None:
            observe_source(alias, path)
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CliError("INVALID_INPUT", "cannot read batch file %s" % path, str(exc)) from exc
        if isinstance(document, dict) and isinstance(document.get("data"), dict):
            document = document["data"]
        if not isinstance(document, dict):
            raise CliError("INVALID_INPUT", "probe batch must be an object",
                           "pass a JSON batch or response saved by `probe`")
        if document.get("path") and not document.get("arms"):
            if not isinstance(document["path"], str):
                raise CliError("INVALID_INPUT", "probe response path must be a string",
                               "inspect the saved probe response JSON")
            destination = Path(document["path"]).expanduser()
            alias = destination if destination.is_absolute() else path.parent / destination
            continue
        break
    rows = document.get("rows") or []
    if not rows:
        raise CliError("INVALID_INPUT", "%s has no probe rows" % path.name,
                       "verify this is a saved `probe` batch or response file")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise CliError("INVALID_INPUT", "probe rows must be objects",
                       "verify this is a valid `probe` batch file")
    saved = document.get("records") or [{} for _ in rows]
    if not isinstance(saved, list) or len(saved) != len(rows) or not all(isinstance(record, dict) for record in saved):
        raise CliError("INVALID_INPUT", "probe batch records do not align with rows",
                       "recover from the intact batch file or check for partial edits")
    if not document.get("arms"):
        arms = []
        for index, (row, record) in enumerate(zip(rows, saved)):
            settings = row.get("settings") or record.get("settings")
            if not settings and row.get("settings_signature"):
                try:
                    settings = json.loads(row["settings_signature"])
                except (ValueError, TypeError) as exc:
                    raise CliError("INVALID_INPUT", "legacy settings signature is not recoverable",
                                   "supply a spec or batch with complete settings") from exc
            if settings is not None and not isinstance(settings, dict):
                raise CliError("INVALID_INPUT", "probe arm settings must be an object",
                               "inspect the saved arm settings in the batch file")
            arms.append({"label": row.get("label", "arm%d" % (index + 1)),
                "role": alpha_registry.evidence_role(row, record),
                "expression": row.get("expression") or record.get("expression") or "",
                "settings": settings or {}, "arm_index": index, "ops": row.get("ops"),
                "design": row.get("design"), "proxy_of": row.get("proxy_of")})
        document["arms"] = arms
    arms = document["arms"]
    if (not isinstance(arms, list) or len(arms) != len(rows)
            or not all(isinstance(arm, dict) and isinstance(arm.get("settings"), dict)
                       and isinstance(arm.get("expression"), str) and arm.get("label") for arm in arms)
            or len({arm["label"] for arm in arms}) != len(arms)):
        raise CliError("INVALID_INPUT", "probe batch arm identities are inconsistent",
                       "restore the original saved batch checkpoint without editing arm labels or rows")
    records = []
    for index, (arm, row, record) in enumerate(zip(arms, rows, saved)):
        arm["arm_index"] = index
        arm.setdefault("ops", row.get("ops"))
        role = _selection_call(alpha_registry.evidence_role, arm, row, record)
        arm["role"] = role
        record = {**record, "expression": arm["expression"], "settings": arm["settings"],
                  "decay": arm["settings"].get("decay"), "mechanism": arm["label"]}
        record["role"] = role
        for key in ("alpha_id", "status", "submission_attempted", "submission_refused",
                    "error", "simulation_status", "classification_ids",
                    *_CHECKPOINT_POLL_FIELDS, *_MULTI_CHECKPOINT_FIELDS):
            if key not in record and key in row:
                record[key] = row[key]
        if not record.get("out_of_sample"):
            record["out_of_sample"] = {"train": {key: row.get("train_" + key)
                for key in ("sharpe", "fitness", "turnover", "returns")}}
        if record.get("alpha_id") and not record.get("metrics"):
            record["metrics_pending"] = True
        if _terminal_probe_without_alpha(record):
            for key in _CHECKPOINT_POLL_FIELDS:
                record.pop(key, None)
        records.append(record)
    document["records"] = records
    if any(record.get("multi_request_id") for record in records) and not _multi_options(None, document):
        raise CliError("INVALID_INPUT", "native Multi batch lacks its saved request size",
                       "restore the original batch file with its saved multi_size field")
    fingerprint = _request_fingerprint(arms)
    if document.get("request_fingerprint") and document["request_fingerprint"] != fingerprint:
        raise CliError("INVALID_INPUT", "saved probe request fingerprint does not match its arms",
                       "keep the original arms and settings fixed; create a new spec for a different experiment")
    document.setdefault("request_fingerprint", fingerprint)
    document.setdefault("arm_order", [arm["label"] for arm in arms])
    document.setdefault("run_id", None)
    document.setdefault("started_at", None)
    track = document.get("track")
    if track is None and document.get("mechanism") == research_route.ATOM_RUNNER_MECHANISM:
        track = "ATOM"
    document["routes"] = _probe_routes(track, arms)
    document["track"] = document["routes"][0]["track"]
    _probe_document_update(document, path)
    return path, document


def load_probe_batch(value, *, source_paths=None, within=None, observe_source=None):
    """Load and validate a saved probe batch checkpoint from path or payload."""
    return _load_probe_batch(value, source_paths=source_paths, within=within,
                             observe_source=observe_source)


def _cmd_probe_recover(args, *, with_session=_default_with_session):
    path, _document = _load_probe_batch(args.recover)
    protect_output(args, path)
    try:
        with cache_store.file_lock(str(path) + ".lock", timeout=0):
            return _recover_probe_batch(args, path, with_session=with_session)
    except cache_store.LockTimeout as exc:
        raise CliError("SERVICE_ERROR", "this probe batch is already being updated",
                       "inspect the existing writer; keep this batch and its lock",
                       details=_checkpoint_lock_details(path)) from exc


def _native_probe_groups(document):
    """Keep every member of any unresolved native parent together on recovery."""
    requests = {record["multi_request_id"] for row, record in zip(document["rows"], document["records"])
                if record.get("multi_request_id") and (_native_parent_pending(record)
                    or (not _has_finished_result(record) and _probe_needs_recovery(row)))}
    groups = {}
    for index, record in enumerate(document["records"]):
        if record.get("multi_request_id") in requests:
            settings = document["arms"][index]["settings"]
            groups.setdefault(_settings_signature(settings), []).append(index)
    return groups.values()


def _recover_probe_batch(args, path, *, with_session=_default_with_session):
    deadline = _simulation_deadline(args)
    path, document = _load_probe_batch(path)
    show_test = bool(getattr(args, "show_test", False))
    if show_test and not getattr(args, "selection", None):
        raise CliError("USAGE", "--show-test requires --selection",
                       "pass --selection PATH from a training freeze before opening the test view")
    manifest = _selection_call(selection.load, args.selection) if show_test else None
    rows = document["rows"]
    multi = _multi_options(args, document)
    if getattr(args, "native_poll_once", False):
        multi["native_poll_once"] = True
    defer_quick_pnl = getattr(args, "defer_quick_pnl", False)
    pnl_alpha_ids = set(getattr(args, "pnl_alpha_id", None) or ())
    if pnl_alpha_ids:
        known_quick_ids = {record.get("alpha_id") for record in document["records"]
                           if ml.is_quick_simulation(record)}
        unknown_ids = pnl_alpha_ids - known_quick_ids
        if unknown_ids:
            raise CliError("INVALID_INPUT", "--pnl-alpha-id requires QUICK Alpha IDs in this batch",
                           "choose QUICK Alpha IDs from `rows[].alpha_id` in this batch",
                           details={"unknown_quick_alpha_ids": sorted(unknown_ids)})
    native_indices = list(_native_probe_groups(document))
    if document.get("recording"):
        document["recording"]["appended"] = 0

    def pnl_records():
        return (record for record in document["records"]
                if not pnl_alpha_ids or (ml.is_quick_simulation(record)
                                         and record.get("alpha_id") in pnl_alpha_ids))

    def recover(session):
        records = document["records"]
        account = None
        if session is not None:
            _validate_saved_native_owner(session, document)
        unresolved = [record for record in records if record.get("slot_reservation")
                      and not record.get("multi_request_id") and not _terminal_probe_without_alpha(record)]
        if session is not None and unresolved:
            account = simulation_capabilities.account_provenance(session)
            restored = [_selection_call(simulation_slots.restore_record, record, account)
                        for record in unresolved]
            if any(restored):
                _save_probe_checkpoint(document, path, indent=1)
        native_before = {row["label"] for row in document["rows"]
                         if row.get("multi_request_id") and row.get("train_fitness") is None}
        if session is not None:
            progress_lock = threading.Lock()
            for indices in native_indices:
                if time.monotonic() >= deadline:
                    break
                arms = [document["arms"][index] for index in indices]
                settings = arms[0]["settings"]

                def progress(kind, payload):
                    with progress_lock:
                        _save_probe_progress(document, path, indices, kind, payload)

                produced = ml.simulate_alphas(session, [(arm["expression"], arm["settings"]["decay"])
                    for arm in arms], settings=settings, labels=[arm["label"] for arm in arms],
                    initial_records=[records[index] for index in indices], deadline=deadline,
                    concurrency=document.get("concurrency"), on_event=progress, recover_only=True, **multi)
                _save_probe_records(document, path, zip(indices, produced))
        active_rows = document["rows"]
        for row, record in zip(active_rows, records):
            if "simulation_status" in record:
                row["simulation_status"] = record["simulation_status"]
        positions = {id(row): index for index, row in enumerate(active_rows)}

        checkpoint_dirty = False
        last_flush = time.monotonic()

        def flush_checkpoint(*, force=False):
            nonlocal checkpoint_dirty, last_flush
            if not checkpoint_dirty:
                return
            now = time.monotonic()
            if not force and now - last_flush < _PROBE_CHECKPOINT_FLUSH_INTERVAL:
                return
            _save_probe_checkpoint(document, path, indent=1)
            checkpoint_dirty = False
            last_flush = now

        def save_recovered(row, raw=None):
            nonlocal checkpoint_dirty
            index = positions[id(row)]
            record = records[index]
            if raw is not None:
                record = records[index] = _merge_checkpoint_record(record, raw)
            for key in ("alpha_id", "status", "submission_attempted", "error"):
                if key in row:
                    record[key] = row[key]
            for key in (*_CHECKPOINT_POLL_FIELDS, "simulation_status", "evaluation_status",
                        "platform_stall", "progress_observation"):
                if key in row:
                    record[key] = row[key]
                else:
                    record.pop(key, None)
            simulation_slots.reconcile_record(record, account)
            checkpoint_dirty = True
            flush_checkpoint(force=False)

        try:
            outcome = _recover_probe_rows(session, [row for row in active_rows
                if not row.get("multi_request_id") and row["label"] not in native_before],
                on_progress=save_recovered, deadline=deadline)
        finally:
            flush_checkpoint(force=True)
        for row in active_rows:
            label = row["label"]
            if label in native_before:
                if row.get("train_fitness") is None:
                    outcome["still_missing"].append(label)
                    if row.get("submission_attempted") is False:
                        outcome["not_submitted"].append(label)
                elif row.get("alpha_id"):
                    outcome["matched"][label] = row["alpha_id"]
                    outcome["recovered"] += 1
        _probe_halves(session, pnl_records(), deadline=deadline, defer_quick_pnl=defer_quick_pnl)
        return outcome

    now = time.time()
    needs_platform = any(_probe_needs_recovery(row) and (row.get("next_poll_at") or 0) <= now
                         for row in rows)
    needs_halves = any(_probe_needs_train_pnl(record) for record in pnl_records()
                       if not (defer_quick_pnl and ml.is_quick_simulation(record)))
    outcome = with_session(args, recover, deadline=deadline) if needs_platform or needs_halves else recover(None)
    _probe_reconcile(document)
    _save_probe_checkpoint(document, path, indent=1)
    result = _probe_response(document, path, show_test, manifest, summary=getattr(args, "summary", False))
    if show_test:
        research_paths.log_view("probe-recover", "test", [row.get("alpha_id") for row in result["rows"]],
                                note={"selection_id": manifest["selection_id"], "batch_path": str(path)})
    return {**result, **outcome}
