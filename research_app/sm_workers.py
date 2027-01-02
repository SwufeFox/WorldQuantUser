"""Autonomous state-machine step workers and orphan slot reconciliation."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from datetime import date, datetime, UTC
from math import isfinite, sqrt
from shlex import quote
import sqlite3
from statistics import mean, stdev
from threading import Lock
import time

from requests.exceptions import RequestException

import alpha_registry
import cache_store
from check_evidence import summarize_checks
import machine_lib as ml
import registry_index
import simulation_capabilities
import simulation_multi
import simulation_slots
import spc_experiment
import workspace_db

from . import (batch_admission, brief, buffer_cmd, exp_common, exp_probe_spec, pp_budget,
               selection, simulation_diagnostics, state_machine, validation)


_BUNDLE_LOAD_FAILED = object()
_CHECKPOINT_FLUSH_INTERVAL = 0.5


def _run_concurrent_reads(session, callables, *, max_workers=4):
    """Run independent read callables concurrently with per-thread isolated sessions."""
    return ml.run_concurrent_reads(session, callables, max_workers=max_workers, factory=ml.isolated_session)


def _load_shared_arm_settings_or_block(doc, arms):
    """Return shared arm settings or block the run at GATE_PREFLIGHT_BLOCKED."""
    try:
        return state_machine.shared_arm_settings(arms)
    except state_machine.CliError as exc:
        doc["state"] = "GATE_PREFLIGHT_BLOCKED"
        doc["preflight_block"] = {"reason": "incompatible_arm_settings", "message": str(exc)}
        doc["next_wake_at"] = None
        return None


def _preload_local_corr_bundles(scope_keys, *, research_dir, pnl_dir, min_days):
    """Preload book and anchor bundles once per unique key, marking failures with _BUNDLE_LOAD_FAILED."""
    book_bundles, anchor_bundles = {}, {}
    scope_list = list(scope_keys)
    if not scope_list:
        return book_bundles, anchor_bundles

    from . import local_corr

    for end_day, reg_key in scope_list:
        if end_day not in book_bundles:
            try:
                book_bundles[end_day] = local_corr.load_book_bundle(
                    research_dir=research_dir, pnl_dir=pnl_dir, min_days=min_days, end_day=end_day,
                )
            except Exception:
                book_bundles[end_day] = _BUNDLE_LOAD_FAILED
        group_key = (reg_key, end_day)
        if group_key not in anchor_bundles:
            try:
                anchor_bundles[group_key] = local_corr.load_anchor_bundle_cached(
                    region=reg_key, research_dir=research_dir, pnl_dir=pnl_dir, min_days=min_days, end_day=end_day,
                )
            except Exception:
                anchor_bundles[group_key] = _BUNDLE_LOAD_FAILED
    return book_bundles, anchor_bundles


def progress_hash(doc):
    """Return a stable fingerprint of durable scientific and platform execution state."""
    records = doc.get("records") or []
    full_records = doc.get("full_records") or []
    payload = {
        "state": doc.get("state"),
        "records": [
            {k: rec.get(k) for k in ("label", "status", "alpha_id", "progress_url", "multi_parent_url", "metrics_pending", "error")}
            for rec in records if isinstance(rec, dict)
        ],
        "full_records": [
            {k: rec.get(k) for k in ("label", "status", "alpha_id", "progress_url", "multi_parent_url", "metrics_pending", "error")}
            for rec in full_records if isinstance(rec, dict)
        ],
        "submit_attempt": doc.get("submit_attempt"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _record_deferral(doc, cfg, *, retry_at=None, reason=None):
    current_hash = progress_hash(doc)
    if current_hash != doc.get("progress_hash"):
        doc["progress_hash"] = current_hash
        doc["unchanged_defers"] = 0
        doc["stalled"] = False
    elif retry_at is None or retry_at <= time.time():
        doc["unchanged_defers"] = int(doc.get("unchanged_defers") or 0) + 1
    else:
        # An explicit future Retry-After window explains waiting without declaring stall.
        doc["unchanged_defers"] = 0

    max_defers = int(cfg.get("max_unchanged_defers", 3))
    if retry_at is not None and retry_at > time.time():
        doc["next_wake_at"] = retry_at
    elif doc["unchanged_defers"] >= max_defers:
        if doc.get("state") == "AUTO_PREFLIGHT":
            doc["state"] = "GATE_PREFLIGHT_BLOCKED"
            doc["preflight_block"] = {"reason": reason or "stalled_deferral", "defers": doc["unchanged_defers"]}
            doc["next_wake_at"] = None
        else:
            doc["stalled"] = True
            doc["next_wake_at"] = time.time() + 600
    else:
        doc["next_wake_at"] = time.time() + 10


def _defer_preflight_catalog(doc, cfg, exc):
    attempts = int(doc.get("preflight_catalog_attempts") or 0) + 1
    doc["preflight_catalog_attempts"] = attempts
    doc["last_error"] = {"code": exc.code, "message": str(exc)}
    if attempts > int(cfg.get("max_unchanged_defers", 3)):
        doc["state"] = "GATE_PREFLIGHT_BLOCKED"
        doc["preflight_block"] = {
            "reason": "catalog_unverified",
            "message": "required catalog metadata remained unavailable after preflight retries",
            "code": exc.code,
            "retries": attempts - 1,
            "details": exc.details,
        }
        doc["next_wake_at"] = None
        return

    earliest = time.time() + 30
    catalog = (exc.details or {}).get("field_catalog") or {}
    retry_times = [row["retry_at"] for row in catalog.get("catalogs", [])
                   if isinstance(row.get("retry_at"), (int, float)) and isfinite(row["retry_at"])]
    _record_deferral(doc, cfg, retry_at=max([earliest, *retry_times]), reason="catalog_unverified")


def _isolate_lint_failures(doc, cfg, exc):
    """Reject individual malformed arms in a small independent Multi exploration."""
    arms = doc["arms"]
    if (doc.get("design", {}).get("mode") != "explore" or not 2 <= len(arms) < 16
            or not cfg.get("multi_size") or cfg["multi_size"] < 2
            or exc.code != "INVALID_INPUT"):
        return False
    report = exc.details
    if not isinstance(report, dict):
        return False
    lint = report.get("results") or []
    if len(lint) != len(arms) or any(result.get("expression") != arm["expression"]
                                     for result, arm in zip(lint, arms)):
        return False
    errors = [result.get("errors") or [] for result in lint]
    if not any(errors) or all(errors) or sum(map(len, errors)) != len(report.get("errors") or []):
        return False
    for idx, findings in enumerate(errors):
        if findings:
            error = "; ".join(finding["message"] for finding in findings)
            rejected = {"status": "ERROR", "error": error, "evaluation_status": "preflight_rejected"}
            doc["records"][idx].update(rejected)
            doc["rows"][idx].update(rejected)
    doc["execution"] = _quick_execution(doc["records"])
    return True


def _step_preflight(engine, doc, session, cfg):
    arms = doc.get("arms") or []
    settings = _load_shared_arm_settings_or_block(doc, arms)
    if settings is None:
        return
    registry_path = str(engine.root / "alpha-registry.jsonl")

    # 1. Exact duplicate gate against previously finished ledger items.
    novelty = exp_probe_spec._novelty_gate(arms, registry_path=registry_path)
    exact_completed = [
        item for item in (novelty or [])
        if isinstance(item, dict) and item.get("completed_refs")
    ]
    if exact_completed and len(exact_completed) == len(arms):
        doc["state"] = "GATE_PREFLIGHT_BLOCKED"
        doc["preflight_block"] = {"reason": "exact_repeat", "matches": exact_completed}
        doc["next_wake_at"] = None
        return

    # 1b. Attach offline Pyramid-Gap & Book-Marginal context warning on crowded LIT targets.
    try:
        from . import book_marginal, consultant_scope
        if consultant_scope.pyramid_snapshot_path(engine.root).is_file():
            bm_ctx = book_marginal.load_book_context(engine.root, include_pnl_panel=False)
            pyr_info = book_marginal.resolve_pyramid_status(
                settings.get("region"),
                doc.get("category"),
                bm_ctx.get("pyramid_snapshot"),
                delay=int(settings.get("delay") or 1),
            )
            doc["pyramid_target"] = pyr_info
    except Exception:
        pass

    # 2. Scope field proof warming + exploration diversity checks.
    account = simulation_capabilities.account_provenance(session)
    proof_cache = {}

    if doc.get("design", {}).get("mode") == "explore" and len(arms) >= 16:
        admission = batch_admission.build_admission(arms, session, account, proof_cache=proof_cache)
        if not admission["ok"]:
            retry_at = admission.get("next_retry_at")
            budget_deferred = any((scope.get("required_fields") or {}).get("budget_deferred_ids")
                                  for scope in admission.get("field_evidence", []))
            if retry_at or (budget_deferred and admission.get("diversity", {}).get("state") == "unknown"):
                _record_deferral(doc, cfg, retry_at=retry_at, reason="admission_field_evidence_pending")
                return
            doc["state"] = "GATE_PREFLIGHT_BLOCKED"
            doc["preflight_block"] = {"reason": "exploration_admission", "blocking": admission.get("blocking")}
            doc["next_wake_at"] = None
            return

    # 3. Scoped field warming & online preflight lint (including epistemic beliefs & scope leases).
    pairs = ml.normalize_alphas([arm["expression"] for arm in arms], settings)
    try:
        from types import SimpleNamespace
        validation._preflight_lint(
            session,
            pairs,
            settings,
            SimpleNamespace(
                no_cache=False,
                track=doc.get("track"),
                research_dir=engine.root,
                ignore_beliefs=bool(doc.get("ignore_beliefs", False)),
                respect_leases=bool(doc.get("respect_leases", False)),
                lease_owner=doc.get("lease_owner"),
                arms_meta=arms,
            ),
            proof_cache=proof_cache,
        )
    except (ml.CaptchaRequired, ml.RateLimited, ml.ServiceError, RequestException):
        raise
    except validation.FieldEvidenceRefreshError as exc:
        _defer_preflight_catalog(doc, cfg, exc)
        return
    except (ml.BrainError, state_machine.CliError, ValueError) as exc:
        if not isinstance(exc, state_machine.CliError) or not _isolate_lint_failures(doc, cfg, exc):
            doc["state"] = "GATE_PREFLIGHT_BLOCKED"
            doc["preflight_block"] = {
                "reason": "preflight_rejected",
                "code": getattr(exc, "code", type(exc).__name__),
                "message": str(exc),
                "details": getattr(exc, "details", None),
            }
            doc["next_wake_at"] = None
            return

    doc["preflight_complete"] = True
    doc["preflight_block"] = None
    doc["last_error"] = None
    doc.pop("preflight_catalog_attempts", None)
    doc["unchanged_defers"] = 0
    doc["stalled"] = False
    doc["next_wake_at"] = None
    doc["state"] = "AUTO_QUICK_SIM"


def _has_acceptance_receipt(record):
    return bool(record.get("platform_accepted") or record.get("progress_url")
                or record.get("multi_parent_url") or record.get("alpha_id"))


_QUICK_TERMINAL = simulation_slots.TERMINAL_FAILURE_STATUSES | {
    "FAILED", "PLATFORM_STALLED", simulation_multi.UNATTRIBUTED_RESULT,
}


def _quick_has_recovery_work(records):
    """Detect unfinished accepted work or an uncertain prior POST."""
    settled = alpha_registry.FINISHED_STATUSES | _QUICK_TERMINAL
    return any(
        (record.get("progress_url") and not record.get("platform_stall"))
        or ((record.get("submission_attempted") or _has_acceptance_receipt(record))
            and (record.get("metrics_pending") or str(record.get("status") or "QUEUED").upper() not in settled))
        for record in records
    )


def _quick_execution(records):
    statuses = [str(record.get("status") or "QUEUED").upper() for record in records]
    return {
        "total": len(records),
        "not_submitted": sum(status == "QUEUED" and not record.get("submission_attempted")
                             for status, record in zip(statuses, records)),
        "accepted": sum(_has_acceptance_receipt(record) for record in records),
        "finished": sum(status in alpha_registry.FINISHED_STATUSES and bool(record.get("alpha_id"))
                        and not record.get("metrics_pending") for status, record in zip(statuses, records)),
        "terminal": sum(status in _QUICK_TERMINAL for status in statuses),
    }


_BOUNDARY_CHECKPOINT_EVENTS = frozenset({
    "submitting", "multi_submitting", "submitted", "multi_submitted",
})


def _has_new_multi_terminal_evidence(previous, updated):
    if not previous.get("multi_parent_terminal") and updated.get("multi_parent_terminal"):
        return True
    if len(updated.get("multi_children") or ()) > len(previous.get("multi_children") or ()):
        return True
    return len(updated.get("multi_unattributed_children") or ()) > len(
        previous.get("multi_unattributed_children") or ()
    )


def _simulation_checkpoint(engine, doc, records_key):
    state = doc["state"]
    lock = Lock()
    fields = (records_key, "execution") if records_key == "records" else (records_key,)
    dirty = False
    last_flush = None

    def flush():
        nonlocal dirty, last_flush
        with lock:
            if not dirty:
                return
            _persist_worker_progress(engine, doc, state, fields, merge_on_cancel=True)
            dirty = False
            last_flush = time.monotonic()

    def on_event(kind, payload):
        nonlocal dirty, last_flush
        if kind not in {"submitting", "submitted", "completed", "failed", "deferred", "pending"} and "records" not in payload:
            return
        snapshots = payload.get("records", [payload])
        with lock:
            records = doc[records_key]
            boundary = kind in _BOUNDARY_CHECKPOINT_EVENTS
            for snapshot in snapshots:
                index = snapshot.get("index")
                if type(index) is int and 0 <= index < len(records):
                    previous = records[index]
                    # The simulator emits the whole receipt, including removals after polling.
                    accepted = _has_acceptance_receipt(previous) or _has_acceptance_receipt(snapshot)
                    updated = {key: value for key, value in snapshot.items() if key != "index"}
                    if accepted:
                        updated["platform_accepted"] = True
                    if not boundary and _has_new_multi_terminal_evidence(previous, updated):
                        boundary = True
                    records[index] = updated
            if records_key == "records":
                doc["execution"] = _quick_execution(records)
            dirty = True
            now = time.monotonic()
            state_changed = False
            if not boundary and engine is not None and doc.get("run_id"):
                live_state = workspace_db.get_run_state(doc["run_id"], research_dir=engine.root)
                state_changed = live_state is not None and live_state != state
            if boundary or state_changed or last_flush is None or (now - last_flush) >= _CHECKPOINT_FLUSH_INTERVAL:
                _persist_worker_progress(
                    engine, doc, state, fields,
                    merge_on_cancel=kind not in {"submitting", "multi_submitting"},
                )
                dirty = False
                last_flush = time.monotonic()

    on_event.flush = flush
    return on_event


def _unattributed_quick_entries(doc, session, settings, registry_path):
    """Harvest actual Alpha facts under the executed formula, without arm attribution."""
    receipts = {}
    for record in doc["records"]:
        children = record.get("multi_unattributed_children")
        if not children:
            continue
        terminal_at = record.get("multi_parent_terminal_observed_at")
        observed_at = (datetime.fromtimestamp(terminal_at, UTC).isoformat()
                       if isinstance(terminal_at, (int, float)) and isfinite(terminal_at) else None)
        for receipt in children:
            alpha_id = receipt.get("alpha_id")
            if ml.valid_simulation_id(alpha_id):
                receipts[alpha_id] = {"child_id": receipt["child_id"],
                                     "parent_terminal_observed_at": observed_at}
    for record in doc["records"]:
        receipts.pop(record.get("alpha_id"), None)
    if not receipts:
        return [], False

    with alpha_registry.indexed_registry(registry_path) as index:
        if index is not None:
            receipts = {aid: receipt for aid, receipt in receipts.items() if not index.entry(aid)}
    entries = []
    waiting = False
    deadline = time.monotonic() + 12
    for alpha_id, receipt in receipts.items():
        if time.monotonic() >= deadline:
            waiting = True
            break
        try:
            payload = ml.fetch_alpha_metrics(session, alpha_id, deadline=deadline)
        except (ml.BrainError, RequestException):
            waiting = True
            continue
        if payload.get("_deferred") or not payload.get("is"):
            waiting = True
            continue
        executed, _, _ = ml.regular_expression(payload)
        actual = payload.get("settings") or {}
        if (payload.get("id") != alpha_id or not executed
                or any(actual.get(k) != settings.get(k) for k in (
                    "instrumentType", "region", "universe", "delay", "decay",
                    "neutralization", "truncation", "language"))
                or actual.get("simulationMode", "QUICK") != "QUICK"):
            continue
        entries.append(alpha_registry.build_entry(
            {"alpha_id": alpha_id, "expression": executed, "settings": {**actual, "simulationMode": "QUICK"},
             "metrics": payload["is"], "checks": ml._extract_checks(payload),
             "out_of_sample": ml.extract_split(payload), "status": "COMPLETE"},
            source="simulate", batch=doc["run_id"],
            note="Recovered from a verified native child under its executed expression; requested arm unassigned.",
            extra={"native_recovery": {**receipt, "requested_arm_attribution": "unassigned"}}))
    return entries, waiting


def effective_multi_size(cfg, settings, arm_count):
    """Compute a safe native multi-simulation batch size for the target scope.

    GLB universes (especially ``MINVOL1M``) hit platform resource limits when too
    many arms are bundled into one native multi-simulation parent, so cap them
    conservatively while preserving the configured ``multi_size`` elsewhere.
    """
    if ml.is_python_language((settings or {}).get("language")):
        return None
    cap = min(int(cfg.get("multi_size", 10) or 1), int(arm_count))
    region = str((settings or {}).get("region") or "").upper()
    universe = str((settings or {}).get("universe") or "").upper()
    mode = str((settings or {}).get("simulationMode") or "QUICK").upper()
    if region == "GLB":
        if universe == "MINVOL1M":
            cap = min(cap, 1 if mode == "FULL" else 3)
        else:
            cap = min(cap, 4)
    return cap if cap >= 2 else None


def _step_quick_sim(engine, doc, session, cfg):
    arms = doc.get("arms") or []
    records = doc.get("records") or []
    settings = _load_shared_arm_settings_or_block(doc, arms)
    if settings is None:
        return
    account = simulation_capabilities.account_provenance(session)
    quota = simulation_slots.quota_snapshot(account)
    quota_state = quota["state"]
    remaining = quota["remaining"]
    reset_at = quota["reset_at"]
    quota_floor = int(cfg.get("quota_floor", 0))
    quick = settings.get("simulationMode") != "FULL"
    recover_only = quick and _quick_has_recovery_work(records)
    dispatch_only = quick and not recover_only
    pending_new = not recover_only and any(not rec.get("submission_attempted") for rec in records)
    if pending_new and quota.get("blocked"):
        doc["next_wake_at"] = reset_at or (time.time() + 120)
        doc["last_error"] = {"code": "RATE_LIMITED", "message": "daily quota blocked",
                             "reset_times": quota["reset_times"]}
        return
    if pending_new and quota_state == "observed" and remaining is not None and 0 < quota_floor >= remaining:
        doc["next_wake_at"] = reset_at or (time.time() + 120)
        doc["last_error"] = {
            "code": "QUOTA_FLOOR",
            "message": f"quota floor {quota_floor} reached (remaining={remaining}, state={quota_state})",
            "reset_times": quota["reset_times"],
        }
        return

    expressions = [arm["expression"] for arm in arms]
    labels = [arm["label"] for arm in arms]
    multi_size = effective_multi_size(cfg, settings, len(arms))
    doc["records"] = records
    scheduling = {}

    checkpoint = _simulation_checkpoint(engine, doc, "records")
    try:
        result_records = ml.simulate_alphas(
            session,
            expressions,
            settings=settings,
            labels=labels,
            concurrency=int(cfg.get("concurrency", 8)),
            multi_size=multi_size,
            dispatch_only=dispatch_only,
            recover_only=recover_only,
            native_poll_once=bool(multi_size or any(rec.get("multi_request_id") for rec in records)),
            native_probe_unknown=True,
            full_probe_unknown=True,
            native_child_workers=4,
            single_dispatch=quota_floor > 0 and quota_state == "reset_due",
            deadline=time.monotonic() + 25.0,
            fetch_metrics=True,
            initial_records=records,
            scheduling_report=scheduling,
            on_event=checkpoint,
        )
    except _StepSuperseded:
        raise
    except ml.RateLimited as exc:
        checkpoint.flush()
        wait = getattr(exc, "retry_after", None) or 30
        _record_deferral(doc, cfg, retry_at=time.time() + wait, reason="RATE_LIMITED")
        doc["last_error"] = {"code": "RATE_LIMITED", "message": str(exc)}
        return
    except BaseException:
        checkpoint.flush()
        raise

    doc["last_error"] = None
    for idx, rec in enumerate(result_records):
        if idx < len(records):
            records[idx] = {**records[idx], **rec}
    doc["records"] = records

    # Refresh execution summary & rows using existing probe row summarization.
    prior_local_corr = {}
    for prev in doc.get("rows") or ():
        if not isinstance(prev, dict):
            continue
        prev_aid = prev.get("alpha_id")
        prev_lc = prev.get("local_corr")
        if prev_aid and isinstance(prev_lc, dict):
            prev_end_day = prev_lc.get("end_day") or None
            prev_reg = str(prev_lc.get("region")).upper() if prev_lc.get("region") else None
            prior_local_corr[(prev_aid, prev_end_day, prev_reg)] = prev_lc

    entries = []
    row_specs = []
    pending_lc = []
    pending_lc_keys = set()
    registry_path = str(engine.root / "alpha-registry.jsonl")
    for arm, rec in zip(arms, records):
        status = str(rec.get("status") or "QUEUED").upper()
        split = rec.get("out_of_sample") or {}
        train = split.get("train") if isinstance(split, dict) else {}
        if status in alpha_registry.FINISHED_STATUSES and rec.get("alpha_id") and not rec.get("metrics_pending"):
            entry = alpha_registry.build_entry(
                {"alpha_id": rec["alpha_id"], "expression": arm["expression"],
                 "settings": arm["settings"], "metrics": rec.get("metrics") or {},
                 "checks": rec.get("checks") or {}, "out_of_sample": split,
                 "status": status},
                idea=arm.get("idea") or doc.get("idea"),
                mechanism=arm.get("mechanism") or doc.get("mechanism") or arm["label"],
                source="simulate",
                family=arm.get("family"),
                batch=doc["run_id"],
            )
            entry["role"] = arm.get("role")
            entries.append(entry)
        elif status in (simulation_slots.TERMINAL_FAILURE_STATUSES | {"FAILED", "PLATFORM_STALLED"}):
            entries.append({
                "key": f"failure:{hashlib.sha256((arm['expression'] + str(doc['run_id']) + arm['label']).encode()).hexdigest()[:16]}",
                "alpha_id": None,
                "execution_outcome": "platform_stalled" if rec.get("platform_stall") else "failed",
                "expression": arm["expression"],
                "settings": arm["settings"],
                "status": status,
                "error": rec.get("error"),
                **({"evaluation_status": rec["evaluation_status"]} if rec.get("evaluation_status") else {}),
                **({"multi_failure_evidence": rec["multi_failure_evidence"]} if rec.get("multi_failure_evidence") else {}),
                **({"platform_stall": rec["platform_stall"], "progress_url": rec.get("progress_url")}
                   if rec.get("platform_stall") else {}),
                "idea": arm.get("idea") or doc.get("idea"),
                "mechanism": arm.get("mechanism") or doc.get("mechanism"),
                "source": "simulate",
                "batch": doc["run_id"],
            })

        lc_key = None
        if status == "COMPLETE" and rec.get("alpha_id"):
            aid = rec["alpha_id"]
            oos = rec.get("out_of_sample") or {}
            test_start = ((oos.get("test") or {}).get("startDate") or "")[:10] or None
            reg = (arm.get("settings") or {}).get("region") or settings.get("region")
            reg_key = str(reg).upper() if reg else None
            lc_key = (aid, test_start, reg_key)
            if lc_key not in prior_local_corr and lc_key not in pending_lc_keys:
                pending_lc_keys.add(lc_key)
                pending_lc.append((aid, test_start, reg, reg_key))

        row_specs.append((arm, rec, status, train, lc_key))

    resolved_lc = dict(prior_local_corr)
    if pending_lc:
        min_overlap = 60
        pnl_dir = engine.root / "pnl"
        pnl_dir.mkdir(parents=True, exist_ok=True)
        pnl_errors = {}
        try:
            pnl_map = ml.fetch_daily_pnls(
                session,
                [aid for aid, _, _, _ in pending_lc],
                cache_dir=pnl_dir,
                errors=pnl_errors,
                max_wait_seconds=12.0,
            )
        except Exception:
            pnl_map = {}

        scorable = [
            (aid, test_start, reg, reg_key, pnl_map[aid])
            for aid, test_start, reg, reg_key in pending_lc
            if aid not in pnl_errors
            and isinstance(pnl_map.get(aid), dict)
            and len(pnl_map[aid]) >= min_overlap
        ]
        if scorable:
            from . import local_corr

            book_bundles, anchor_bundles = _preload_local_corr_bundles(
                ((test_start, reg_key) for _, test_start, _, reg_key, _ in scorable),
                research_dir=engine.root,
                pnl_dir=pnl_dir,
                min_days=min_overlap,
            )

            for aid, test_start, reg, reg_key, pnl_series in scorable:
                book_bundle = book_bundles.get(test_start)
                anchor_bundle = anchor_bundles.get((reg_key, test_start))
                if book_bundle is _BUNDLE_LOAD_FAILED or anchor_bundle is _BUNDLE_LOAD_FAILED:
                    continue
                try:
                    row_lc = local_corr.score_pnl_local_corr(
                        aid,
                        pnl_series,
                        region=reg,
                        research_dir=engine.root,
                        pnl_dir=pnl_dir,
                        end_day=test_start,
                        min_overlap=min_overlap,
                        book_bundle=book_bundle,
                        anchor_bundle=anchor_bundle,
                    )
                except Exception:
                    row_lc = None
                if row_lc is not None:
                    resolved_lc[(aid, test_start, reg_key)] = row_lc

    rows = []
    for arm, rec, status, train, lc_key in row_specs:
        row_lc = resolved_lc.get(lc_key) if lc_key is not None else None
        rows.append({
            "label": arm["label"],
            "role": arm.get("role"),
            "status": status,
            "alpha_id": rec.get("alpha_id"),
            "train_sharpe": train.get("sharpe") if isinstance(train, dict) else None,
            "train_fitness": train.get("fitness") if isinstance(train, dict) else None,
            "train_turnover": train.get("turnover") if isinstance(train, dict) else None,
            "train_margin": train.get("margin") if isinstance(train, dict) else None,
            "error": rec.get("error"),
            **({"local_corr": row_lc} if row_lc is not None else {}),
            **({"evaluation_status": rec["evaluation_status"]} if rec.get("evaluation_status") else {}),
            **({"platform_stall": rec["platform_stall"]} if rec.get("platform_stall") else {}),
        })

    recovered, recovery_pending = _unattributed_quick_entries(doc, session, settings, registry_path)
    if entries or recovered:
        with alpha_registry.append_batch(registry_path) as (stored, append):
            for entry in entries:
                append(entry)
            for entry in recovered:
                if entry["key"] not in stored:
                    append(entry)

    doc["rows"] = rows
    doc["execution"] = execution = _quick_execution(records)

    unfinished = execution["total"] - execution["finished"] - execution["terminal"]
    if unfinished or recovery_pending:
        now = time.time()
        next_poll = min((at for rec in records for key in ("next_poll_at", "multi_next_parent_poll_at")
                         if isinstance(at := rec.get(key), (int, float)) and at > now), default=None)
        if recovery_pending and next_poll is None:
            next_poll = now + 30
        if dispatch_only and next_poll is None and _quick_has_recovery_work(records):
            next_poll = now + 1
        if execution["not_submitted"] == unfinished:
            # Capacity contention is a known wait. Keep checking for a free slot
            # without accumulating unchanged steps or delaying a ready run for ten minutes.
            cooldown = scheduling.get("submission_retry_at")
            if isinstance(cooldown, (int, float)) and cooldown > now:
                next_poll = cooldown
                doc["stalled"] = False
            elif (scheduling.get("shared_slots") or {}).get("available") == 0:
                next_poll = now + 10
                doc["stalled"] = False
        _record_deferral(doc, cfg, retry_at=next_poll, reason="platform_pending")
        return

    doc["comparisons"] = exp_common._probe_comparisons(rows, doc.get("design") or {"mode": "explore"})
    has_candidate = any(
        row.get("alpha_id") and exp_common.finite_metric(row.get("train_sharpe"))
        for row in rows
    )
    doc["unchanged_defers"] = 0
    doc["stalled"] = False
    doc["next_wake_at"] = None
    doc["state"] = "GATE_TRIAGE" if has_candidate else "FAILED"
    if not has_candidate:
        failure = next((rec.get("error") for rec in records if rec.get("multi_failure_attribution")
                        and rec.get("status") in simulation_slots.TERMINAL_FAILURE_STATUSES
                        and rec.get("error")), None)
        if failure:
            doc["last_error"] = {"code": "SIMULATION_FAILED", "message": failure}
        elif stalled := next((rec for rec in records if rec.get("platform_stall")), None):
            doc["last_error"] = {"code": "PLATFORM_STALLED", "message": stalled["error"]}


def _step_hydrate_pnl(engine, doc, session, cfg):
    from . import pnl_snapshot

    selected = doc.get("selected_arms") or []
    pnl_dir = engine.root / "pnl"
    pnl_dir.mkdir(parents=True, exist_ok=True)
    registry_path = str(engine.root / "alpha-registry.jsonl")
    selected_ids = [item["alpha_id"] for item in selected if item.get("alpha_id")]
    entries = (
        registry_index.load_latest_entries(
            registry_path, alpha_ids=selected_ids, require_alpha_id=True
        )
        if selected_ids else {}
    )

    by_label = {}
    verified_arms = []
    for item in selected:
        alpha_id = item["alpha_id"]
        split = (entries.get(alpha_id) or {}).get("out_of_sample") or {}
        train_start = (split.get("train") or {}).get("startDate")
        test_start = (split.get("test") or {}).get("startDate")
        try:
            has_train_window = date.fromisoformat(str(train_start)[:10]) < date.fromisoformat(str(test_start)[:10])
        except ValueError:
            has_train_window = False
        if not has_train_window:
            by_label[item["label"]] = {
                "alpha_id": alpha_id,
                "yearly_train": {"state": "unavailable", "reason": "train_window_not_verified"},
                "gate_pass": False,
            }
            continue
        verified_arms.append((item, alpha_id, train_start, test_start))

    reports = {}
    errors = {}
    pnl_map = {}
    if verified_arms:
        pnl_map = ml.fetch_daily_pnls(
            session,
            [alpha_id for _, alpha_id, _, _ in verified_arms],
            cache_dir=pnl_dir,
            reports=reports,
            errors=errors,
            max_wait_seconds=25,
        )

    min_overlap = 60
    resolved_arms = []
    for item, alpha_id, train_start, test_start in verified_arms:
        exc = errors.get(alpha_id)
        if exc is not None:
            if isinstance(exc, (ml.CaptchaRequired, ml.RateLimited, ml.ServiceError, RequestException)):
                raise exc
            if isinstance(exc, ml.BrainError):
                by_label[item["label"]] = {"alpha_id": alpha_id, "yearly_train": {"state": "unavailable", "reason": str(exc)}, "gate_pass": False}
                continue
            raise exc
        pnl_series = pnl_map.get(alpha_id)
        entry_settings = (entries.get(alpha_id) or {}).get("settings") or {}
        reg = entry_settings.get("region") or (doc.get("settings") or {}).get("region")
        reg_key = str(reg).upper() if reg else None
        end_day = str(test_start)[:10]
        resolved_arms.append((item, alpha_id, train_start, test_start, end_day, reg, reg_key, pnl_series))

    scorable_arms = [
        (end_day, reg_key)
        for _, _, _, _, end_day, _, reg_key, pnl_series in resolved_arms
        if isinstance(pnl_series, dict) and len(pnl_series) >= min_overlap
    ]
    book_bundles, anchor_bundles = _preload_local_corr_bundles(
        scorable_arms,
        research_dir=engine.root,
        pnl_dir=pnl_dir,
        min_days=min_overlap,
    )
    if scorable_arms:
        from . import local_corr

    fetched_items = []
    for item, alpha_id, train_start, test_start, end_day, reg, reg_key, pnl_series in resolved_arms:
        report = reports.get(alpha_id, {})
        lc = None
        if isinstance(pnl_series, dict) and len(pnl_series) >= min_overlap:
            book_bundle = book_bundles.get(end_day)
            anchor_bundle = anchor_bundles.get((reg_key, end_day))
            if book_bundle is not _BUNDLE_LOAD_FAILED and anchor_bundle is not _BUNDLE_LOAD_FAILED:
                try:
                    lc = local_corr.score_pnl_local_corr(
                        alpha_id,
                        pnl_series,
                        region=reg,
                        research_dir=engine.root,
                        pnl_dir=pnl_dir,
                        end_day=end_day,
                        min_overlap=min_overlap,
                        book_bundle=book_bundle,
                        anchor_bundle=anchor_bundle,
                    )
                except Exception:
                    lc = None
        fetched_items.append((item, report, {"alpha_id": alpha_id, "train_start": train_start, "test_start": test_start}, lc))

    if fetched_items:
        yearly_results = pnl_snapshot.yearly_train_batch([row for _, _, row, _ in fetched_items], pnl_dir)
        for index, (item, report, _, lc) in enumerate(fetched_items):
            yearly = yearly_results[index] if index < len(yearly_results) else None
            yearly = yearly or {"state": "unavailable", "reason": "missing_yearly_train_result"}
            by_label[item["label"]] = {
                "alpha_id": item["alpha_id"],
                "yearly_train": yearly,
                "pnl_fetch": report,
                **({"local_corr": lc} if lc is not None else {}),
                "gate_pass": yearly.get("state") == "pass",
            }

    doc["hydration"] = {"by_label": by_label}
    doc["unchanged_defers"] = 0
    doc["stalled"] = False
    doc["next_wake_at"] = None
    doc["state"] = "GATE_APPROVE_FULL"


def _series_map(series_entry, field_name):
    if not isinstance(series_entry, dict) or series_entry.get("complete") is False:
        return {}
    properties = (series_entry.get("schema") or {}).get("properties") or []
    columns = {prop.get("name"): i for i, prop in enumerate(properties) if isinstance(prop, dict)}
    indices = (columns.get("date"), columns.get(field_name))
    result = {}
    for row in series_entry.get("records") or []:
        if isinstance(row, dict):
            day, value = row.get("date"), row.get(field_name)
        elif (isinstance(row, (list, tuple)) and None not in indices
              and len(row) > max(indices)):
            day, value = row[indices[0]], row[indices[1]]
        else:
            continue
        if not isinstance(day, str) or not exp_common.finite_metric(value):
            continue
        try:
            day = date.fromisoformat(day).isoformat()
        except ValueError:
            continue
        if day in result and result[day] != value:
            return {}
        result[day] = value
    return result


def _compute_cost_audit(payload, recordsets):
    metrics = payload.get("is") or payload.get("metrics") or {}
    book_size = metrics.get("bookSize")
    if not exp_common.finite_metric(book_size) or book_size <= 0:
        return None
    series = (recordsets or {}).get("series") or {}
    # The same daily-pnl series feeds yearly Sharpe and summed weekly PnL.
    pnl_map = _series_map(series.get("daily-pnl"), "pnl")
    turnover_map = _series_map(series.get("turnover"), "turnover")
    if any(value < 0 for value in turnover_map.values()):
        return None
    days = sorted(pnl_map.keys() & turnover_map.keys())
    if len(days) < 20:
        return None
    daily_traded = [turnover_map[day] * book_size for day in days]
    traded = sum(daily_traded)
    if not exp_common.finite_metric(traded) or traded <= 0:
        return None
    scenarios = []
    for bps in (5, 10, 20):
        net = [pnl_map[day] - bps / 10000.0 * amount for day, amount in zip(days, daily_traded)]
        if not all(exp_common.finite_metric(value) for value in net):
            return None
        volatility = stdev(net)
        scenarios.append({
            "cost_bps": bps,
            "net_sharpe": round(mean(net) / volatility * sqrt(252), 3) if volatility > 0 else None,
            "net_margin_bps": round(sum(net) / traded * 10000.0, 2),
        })
    return {"joint_sessions": len(days), "scenarios": scenarios}


def _full_production_correlation_unresolved(doc):
    if (doc.get("last_error") or {}).get("code") in {
        "FULL_PROD_CORRELATION_ERROR", "FULL_PROD_CORRELATION_PENDING"
    }:
        return True
    validation = doc.get("validation") or {}
    checks = (doc.get("full_checks") or {}).get("checks") or {}
    production = checks.get("PROD_CORRELATION") or {}
    result = str(production.get("result") or "").strip().upper()
    return validation.get("checks_complete") is False and result in {"ERROR", "PENDING"}


def _step_full_validate(engine, doc, session, cfg):
    approved = doc.get("approved_arms") or []
    try:
        if doc.get("selection_frozen") is not True or len(approved) != 1:
            raise ValueError("FULL confirmation needs exactly one frozen selection")
        manifest = selection.load(doc.get("selection_path"), source="triage")
        if (manifest["selection_id"] != doc.get("selection_id")
                or manifest["inputs"].get("run_id") != doc["run_id"]
                or manifest["window"].get("train_only") is not True
                or len(manifest["rows"]) != 1):
            raise ValueError("FULL confirmation selection manifest does not match the run")
        frozen = manifest["rows"][0]
        if (frozen.get("label"), frozen.get("alpha_id")) != (approved[0].get("label"), approved[0].get("alpha_id")):
            raise ValueError("approved arm does not match the frozen selection")
        full_arm = brief.full_arm(frozen)
        settings = ml.resolve_settings(full_arm["settings"])
    except (KeyError, TypeError, ValueError) as exc:
        doc["state"] = "FAILED"
        doc["next_wake_at"] = None
        doc["last_error"] = {"code": "INVALID_INPUT", "message": str(exc)}
        return

    receipt_identity = {"label": full_arm["label"], "expression": full_arm["expression"], "settings": settings}
    full_records = doc.get("full_records") or [{
        **receipt_identity, "arm_index": 0, "status": "QUEUED", "submission_attempted": False,
    }]
    if len(full_records) != 1 or any(full_records[0].get(key) != value for key, value in receipt_identity.items()):
        doc["state"] = "FAILED"
        doc["next_wake_at"] = None
        doc["last_error"] = {"code": "INVALID_INPUT", "message": "FULL receipt does not match the frozen selection"}
        return

    doc["full_records"] = full_records
    terminal = alpha_registry.FINISHED_STATUSES | simulation_slots.TERMINAL_FAILURE_STATUSES | {"FAILED", "PLATFORM_STALLED"}
    candidate_rec = full_records[0]
    if str(candidate_rec.get("status") or "").upper() not in terminal or candidate_rec.get("metrics_pending"):
        if not candidate_rec.get("submission_attempted"):
            # FULL ignores the soft quota floor. Accepted work remains readable when quota is exhausted.
            quota = simulation_slots.quota_snapshot(simulation_capabilities.account_provenance(session))
            if quota.get("blocked"):
                doc["next_wake_at"] = quota.get("reset_at") or (time.time() + 120)
                return
        checkpoint = _simulation_checkpoint(engine, doc, "full_records")
        try:
            result_records = ml.simulate_alphas(
                session,
                [full_arm["expression"]],
                settings=settings,
                labels=[full_arm["label"]],
                concurrency=int(cfg.get("concurrency", 8)),
                deadline=time.monotonic() + 25.0,
                fetch_metrics=True,
                initial_records=full_records,
                full_probe_unknown=True,
                on_event=checkpoint,
            )
        except _StepSuperseded:
            raise
        except BaseException:
            checkpoint.flush()
            raise
        if (len(result_records) != 1 or result_records[0].get("index", 0) != 0
                or any(result_records[0].get(key, value) != value for key, value in receipt_identity.items())):
            doc["state"] = "FAILED"
            doc["next_wake_at"] = None
            doc["last_error"] = {"code": "SIMULATION_FAILED", "message": "FULL result does not match the frozen selection"}
            return
        candidate_rec = {**receipt_identity, "arm_index": 0, **result_records[0]}
        doc["full_records"] = [candidate_rec]
        _persist_worker_progress(engine, doc, "AUTO_FULL_VALIDATE", ("full_records",))
        if str(candidate_rec.get("status") or "").upper() not in terminal or candidate_rec.get("metrics_pending"):
            _record_deferral(doc, cfg, retry_at=candidate_rec.get("next_poll_at"), reason="full_pending")
            return

    full_alpha_id = candidate_rec.get("alpha_id")
    if candidate_rec.get("platform_stall"):
        doc.update(state="FAILED", next_wake_at=None,
                   last_error={"code": "PLATFORM_STALLED", "message": candidate_rec["error"]})
        return
    if (str(candidate_rec.get("status") or "").upper() not in alpha_registry.FINISHED_STATUSES
            or not full_alpha_id or full_alpha_id == frozen["alpha_id"]):
        doc["state"] = "FAILED"
        doc["next_wake_at"] = None
        doc["last_error"] = (simulation_diagnostics.resource_limit(candidate_rec, frozen.get("expression"))
                             or {"code": "SIMULATION_FAILED", "message": "FULL confirmation simulation failed"})
        return

    checks_wait_budget = 10
    metrics_deadline = time.monotonic() + 10
    phase1 = _run_concurrent_reads(session, {
        "metrics": lambda s: ml.fetch_alpha_metrics(s, full_alpha_id, deadline=metrics_deadline),
        "checks": lambda s: ml.fetch_alpha_checks(s, full_alpha_id, max_wait_seconds=checks_wait_budget),
    }, max_workers=2)
    payload, metrics_exc = phase1["metrics"]
    checks_report, checks_exc = phase1["checks"]
    # Surface authentication/captcha failures from either concurrent read before
    # returning early on a deferred metrics payload or secondary error.
    phase1_priority = ml.pick_priority_error(metrics_exc, checks_exc)
    if isinstance(phase1_priority, ml.AuthError):
        raise phase1_priority
    if metrics_exc is not None:
        raise metrics_exc
    if payload.get("id") not in (None, full_alpha_id):
        doc["state"] = "FAILED"
        doc["next_wake_at"] = None
        doc["last_error"] = {"code": "SIMULATION_FAILED", "message": "FULL metrics refer to a different Alpha ID"}
        return
    if payload.get("_deferred"):
        _record_deferral(doc, cfg, retry_at=time.time() + 15, reason="full_metrics_pending")
        return
    if checks_exc is not None:
        raise checks_exc
    checks = checks_report.get("checks") or {}
    check_summary = summarize_checks(checks)
    failed_checks = sorted(set(check_summary["failed"]) - set(check_summary["errored"]))
    split = ml.extract_split(payload) or {}
    test_sharpe = (split.get("test") or {}).get("sharpe")
    if not exp_common.finite_metric(test_sharpe) and split.get("test"):
        split["test"] = {**split["test"], "sharpe": None}

    sc_check = checks_report.get("self_correlation") or {}
    sc_result = str(sc_check.get("result") or "").strip().upper()
    check_value = sc_check.get("value")
    prod_check = checks.get("PROD_CORRELATION") or {}
    prod_result = str(prod_check.get("result") or "").strip().upper()
    prod_val = prod_check.get("value")
    if isinstance(prod_val, (int, float)) and not isinstance(prod_val, bool) and -1.0 <= float(prod_val) <= 1.0:
        try:
            from . import crowd_proxy
            arm_reg = (doc.get("settings") or {}).get("region") or doc.get("region")
            crowd_proxy.record_prod_anchor(
                full_alpha_id,
                float(prod_val),
                region=arm_reg,
                note="auto-recorded from full validation",
                research_dir=engine.root,
            )
        except Exception:
            pass
    waiting_for_production = _full_production_correlation_unresolved(doc)
    if (not failed_checks and sc_result == "PASS" and prod_result in {"ERROR", "PENDING"}
            and exp_common.finite_metric(test_sharpe) and test_sharpe > 0):
        # Retain the completed FULL and formal checks while production correlation is unresolved.
        value = check_value if exp_common.finite_metric(check_value) and abs(check_value) <= 1 else None
        wait = checks_report.get("wait") or {}
        now = time.time()
        read_elapsed = wait.get("elapsed_seconds", 0)
        previous = (doc.get("last_error") or {}).get("details") or {}
        started_at = (previous.get("waiting_since") if waiting_for_production
                      and previous.get("alpha_id") == full_alpha_id else None)
        started_at = started_at if isinstance(started_at, (int, float)) else now - read_elapsed
        elapsed = round(max(read_elapsed, now - started_at), 3)
        retry_after = wait.get("retry_after_seconds")
        delay = retry_after or (180 if prod_result == "ERROR" else 60)
        suggestion = f"服务端建议再等 {retry_after:g} 秒" if retry_after else "服务端未提供建议间隔"
        timing = f"已等待 {elapsed:g} 秒，{suggestion}，本次等待上限 {checks_wait_budget} 秒"
        message = (f"平台仍在计算生产相关（{timing}）；不是失败，不需要重跑仿真。"
                   if prod_result == "PENDING" else f"平台报告生产相关计算出错（{timing}）。")
        message += f"daemon 将在 {delay:g} 秒后再次查询。"
        command = f"python research_cli.py inspect {quote(doc['run_id'])}"
        doc.update(
            full_alpha_id=full_alpha_id, full_checks=checks_report,
            validation={
                "full_alpha_id": full_alpha_id, "test_sharpe": test_sharpe,
                "self_correlation": {"known": True, "blocked": False, "value": value,
                                     "reason": "live self-correlation check passed"},
                "failed_checks": [], "checks_complete": False,
            },
            last_error={"code": f"FULL_PROD_CORRELATION_{prod_result}",
                        "message": message, "hint": command,
                        "details": {**wait, "platform_check": prod_check, "elapsed_seconds": elapsed,
                                    "alpha_id": full_alpha_id, "waiting_since": started_at,
                                    "read_elapsed_seconds": read_elapsed,
                                    "max_wait_seconds": checks_wait_budget, "retry_after_seconds": retry_after,
                                    "next_check_after_seconds": delay}},
        )
        _record_deferral(doc, cfg, retry_at=now + delay,
                         reason="production_correlation_unresolved")
        return
    if not checks and waiting_for_production:
        # An empty follow-up contains no new evidence and cannot unblock FULL.
        _record_deferral(doc, cfg, retry_at=time.time() + 60, reason="production_correlation_unresolved")
        return

    # A confirmed failure is sufficient to finalize a rejection, even if
    # correlation and daily recordsets are still being generated.
    if failed_checks:
        self_corr = {}
        recordsets = {}
    else:
        def _fetch_phase2_recordsets(s):
            try:
                return ml.fetch_alpha_recordsets(
                    s, full_alpha_id, ("daily-pnl", "turnover"), max_wait_seconds=10
                )
            except (ml.AuthError, ml.RateLimited, ml.ServiceError, RequestException):
                raise
            except ml.BrainError:
                return {}

        sc_check_raw = checks.get("SELF_CORRELATION") or {}
        sc_pending_hint = (
            sc_result == "PENDING"
            or str(sc_check_raw.get("result") or "").strip().upper() == "PENDING"
        )
        if sc_pending_hint:
            try:
                self_corr = ml.fetch_self_correlation(
                    session, full_alpha_id, max_wait_seconds=cfg.get("self_corr_wait_seconds", 10))
            except ml.CorrelationPending as sc_exc:
                # Persist the checks already read and give other runnable FULLs the lane.
                doc.update(full_alpha_id=full_alpha_id, full_checks=checks_report,
                           last_error={"code": sc_exc.code, "message": str(sc_exc), "hint": sc_exc.hint,
                                       "details": getattr(sc_exc, "details", {})})
                delay = getattr(sc_exc, "retry_after", None) or 60
                _record_deferral(doc, cfg, retry_at=time.time() + delay, reason="self_correlation_pending")
                return
            recordsets = _fetch_phase2_recordsets(session)
        else:
            phase2 = _run_concurrent_reads(session, {
                "self_corr": lambda s: ml.fetch_self_correlation(
                    s, full_alpha_id, max_wait_seconds=cfg.get("self_corr_wait_seconds", 10)),
                "recordsets": _fetch_phase2_recordsets,
            }, max_workers=2)
            self_corr, sc_exc = phase2["self_corr"]
            recordsets, rs_exc = phase2["recordsets"]
            phase2_priority = ml.pick_priority_error(sc_exc, rs_exc)
            if isinstance(phase2_priority, ml.AuthError):
                raise phase2_priority
            if sc_exc is not None:
                if isinstance(sc_exc, ml.CorrelationPending):
                    # Persist the checks already read and give other runnable FULLs the lane.
                    doc.update(full_alpha_id=full_alpha_id, full_checks=checks_report,
                               last_error={"code": sc_exc.code, "message": str(sc_exc), "hint": sc_exc.hint,
                                           "details": getattr(sc_exc, "details", {})})
                    delay = getattr(sc_exc, "retry_after", None) or 60
                    _record_deferral(doc, cfg, retry_at=time.time() + delay, reason="self_correlation_pending")
                    return
                raise sc_exc
            if rs_exc is not None:
                raise rs_exc
    if waiting_for_production or (doc.get("last_error") or {}).get("code") == "CORRELATION_PENDING":
        doc["last_error"] = None
    reported_rows = self_corr.get("records") or []
    correlation_rows = [row for row in reported_rows if isinstance(row, (list, tuple))
                        and len(row) > 5 and exp_common.finite_metric(row[5]) and abs(row[5]) <= 1]
    sc_verdict = ml.self_correlation_verdict({**self_corr, "records": correlation_rows})
    if len(correlation_rows) != len(reported_rows) and not sc_verdict["blocked"]:
        sc_verdict.update(known=False, reason="malformed self-correlation records")
    sc_verdict["value"] = (check_value if exp_common.finite_metric(check_value) and abs(check_value) <= 1
                           else max((abs(row[5]) for row in correlation_rows), default=None))
    if sc_result == "PASS" and not sc_verdict["known"]:
        sc_verdict.update(known=True, reason="live self-correlation check passed")

    if recordsets and recordsets.get("alpha_id") not in (None, full_alpha_id):
        recordsets = {}

    full_local_corr = None
    try:
        from . import local_corr

        pnl_map = _series_map(((recordsets or {}).get("series") or {}).get("daily-pnl"), "pnl")
        reg = (settings or {}).get("region") or ((payload or {}).get("settings") or {}).get("region")
        if pnl_map:
            full_local_corr = local_corr.score_pnl_local_corr(
                full_alpha_id, pnl_map, region=reg, research_dir=engine.root,
            )
        else:
            full_local_corr = local_corr.score_cached_local_corr(
                full_alpha_id, region=reg, research_dir=engine.root,
            )
    except Exception:
        full_local_corr = None

    validation_result = {
        "full_alpha_id": full_alpha_id,
        "test_sharpe": test_sharpe if exp_common.finite_metric(test_sharpe) else None,
        "self_correlation": sc_verdict,
        **({"local_corr": full_local_corr} if full_local_corr is not None else {}),
        "failed_checks": failed_checks,
        "checks_complete": checks_report.get("complete") is True and check_summary["resolved"],
    }
    doc.update(full_alpha_id=full_alpha_id, full_checks=checks_report,
               cost_audit=_compute_cost_audit(payload, recordsets), validation=validation_result)

    failed_reason = None
    if not exp_common.finite_metric(test_sharpe):
        failed_reason = "test_sharpe_unavailable"
    elif test_sharpe <= 0:
        failed_reason = "nonpositive_test_sharpe"
    elif failed_checks or sc_verdict.get("blocked") or sc_result == "FAIL":
        failed_reason = "failed_platform_checks"

    if doc.get("track") == "POWER_POOL":
        budget = pp_budget.alpha_budget(full_arm["expression"], settings, checks=checks)
        validation_result["pp_budget"] = budget
        if isinstance(budget, dict) and ((budget.get("gates") or {}).get("blocking")
                                         or (budget.get("budget") or {}).get("ok") is False):
            failed_reason = failed_reason or "power_pool_budget"

    if not failed_reason and not (validation_result["checks_complete"] and sc_verdict["known"]):
        _record_deferral(doc, cfg, retry_at=time.time() + 15, reason="checks_pending")
        return

    # Record one final observation, after checks have resolved or a rejection is proven.
    arm_meta = next((arm for arm in doc.get("arms", []) if arm.get("label") == frozen["label"]), {})
    entry = alpha_registry.build_entry(
        {"alpha_id": full_alpha_id, "expression": full_arm["expression"],
         "settings": settings, "metrics": payload.get("is") or {}, "checks": checks,
         "out_of_sample": split, "status": payload.get("status") or "COMPLETE"},
        idea=arm_meta.get("idea") or doc.get("idea"),
        mechanism=arm_meta.get("mechanism") or doc.get("mechanism") or frozen["label"],
        source="simulate", family=arm_meta.get("family"), batch=doc["run_id"],
    )
    if failed_reason:
        validation_result["failed_reason"] = failed_reason
        entry.update(verdict="rejected", validation_failure=failed_reason)
    alpha_registry.record_entry(entry, path=str(engine.root / "alpha-registry.jsonl"))

    doc["unchanged_defers"] = 0
    doc["stalled"] = False
    doc["next_wake_at"] = None
    doc["state"] = "REJECTED_AT_VALIDATION" if failed_reason else "GATE_DESCRIBE"


def _step_buffer(engine, doc, session, cfg):
    alpha_id = doc.get("full_alpha_id")
    meta = doc.get("candidate_metadata") or {}
    if not alpha_id or not meta:
        doc["state"] = "FAILED"
        doc["last_error"] = {"code": "INVALID_INPUT", "message": "missing full_alpha_id or candidate_metadata"}
        return

    parity_key = {"alpha_id": alpha_id, "metadata": meta}
    _persist_worker_progress(engine, doc, "AUTO_BUFFER", ())
    if doc.get("buffer_metadata_verified") != parity_key:
        ml.set_alpha_metadata(
            session,
            alpha_id,
            name=meta["name"],
            category=meta["category"],
            tags=meta["tags"],
            description=meta["description"],
        )
    payload = ml.fetch_alpha_metrics(session, alpha_id)
    code, live_desc, _ = ml.regular_expression(payload)
    if payload.get("_deferred"):
        _record_deferral(doc, cfg, reason="buffer_metadata_pending")
        return
    if payload.get("id") not in (None, alpha_id) or (live_desc or "").strip() != meta["description"].strip():
        doc.pop("buffer_metadata_verified", None)
        doc["state"] = "GATE_DESCRIBE"
        doc["next_wake_at"] = None
        doc["last_error"] = {"code": "INVALID_INPUT", "message": "remote description did not match submitted description"}
        return

    doc["buffer_metadata_verified"] = parity_key
    _persist_worker_progress(engine, doc, "AUTO_BUFFER", ("buffer_metadata_verified",))
    seed_path = str(engine.root / buffer_cmd.SEEDS_FILENAME)
    shelf_path = str(engine.root / buffer_cmd.BUFFER_FILENAME)
    split = ml.extract_split(payload) or {}
    seed_row = {
        "alpha_id": alpha_id,
        "name": meta["name"],
        "category": meta["category"],
        "tags": meta["tags"],
        "description": meta["description"],
        "expression": code,
        "settings": dict(payload.get("settings") or {}),
        "metrics": {"train": split.get("train"), "test": split.get("test"), "full": payload.get("is")},
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    buffer_cmd._write_seed(seed_path, seed_row)
    checks_map = (doc.get("full_checks") or {}).get("checks") or {}
    shelf_entry = {
        "event": "shelved",
        "alpha_id": alpha_id,
        "selection_id": doc.get("selection_id"),
        "name": meta["name"],
        "category": meta["category"],
        "self_correlation": ((doc.get("validation") or {}).get("self_correlation") or {}).get("value"),
        "train": split.get("train"),
        "test": split.get("test"),
        "checks": buffer_cmd._checks_summary(checks_map),
        "eligible": True,
        "at": seed_row["recorded_at"],
    }
    buffer_cmd._append(shelf_path, shelf_entry)
    doc["shelf_entry"] = shelf_entry
    doc["next_wake_at"] = None
    doc["state"] = "GATE_CONFIRM_SUBMIT"


def _step_submitting(engine, doc, session, cfg):
    """Reconcile a legacy attempt without issuing a new submission POST."""
    from types import SimpleNamespace
    from . import alphas, buffer_cmd

    alpha_id = doc.get("full_alpha_id")
    prior = doc.get("submit_attempt") or {}
    if not prior.get("post_attempted") and prior.get("state") != "UNCERTAIN":
        doc.update(state="GATE_CONFIRM_SUBMIT", next_wake_at=None)
        return

    current = ml.fetch_alpha_metrics(session, alpha_id)
    if current.get("id") not in (None, alpha_id):
        raise ml.ServiceError("legacy submission read-back returned a different alpha ID")
    if alphas._confirmed(current):
        args = SimpleNamespace(alpha_id=alpha_id, research_dir=engine.root,
                               registry=str(engine.root / "alpha-registry.jsonl"),
                               buffer=str(engine.root / buffer_cmd.BUFFER_FILENAME))
        alphas._reconcile_submission(session, args, current, doc.get("selection_id"))
        doc["submit_attempt"] = {**prior, "state": "CONFIRMED", "submitted": True, "status": "ACTIVE",
                                 "date_submitted": current.get("dateSubmitted")}
        doc.update(state="COMPLETED", next_wake_at=None)
        return
    recovery = ml.read_alpha_submission_status(session, alpha_id, max_wait_seconds=10)
    doc["submit_attempt"] = {**prior, "recovery": recovery}
    if recovery.get("state") == "rejected":
        doc.update(state="REJECTED_AT_SUBMIT", next_wake_at=None)
        return
    retry_at = recovery.get("retry_at") or (time.time() + 15)
    _record_deferral(doc, cfg, retry_at=retry_at, reason="submission_uncertain")


def _cancellation_targets(doc):
    terminal = alpha_registry.FINISHED_STATUSES | simulation_slots.TERMINAL_FAILURE_STATUSES | {"FAILED"}
    urls = set()
    unknown = False
    for rec in (doc.get("records") or []) + (doc.get("full_records") or []):
        if not rec.get("multi_parent_terminal") and rec.get("multi_parent_url"):
            urls.add(rec["multi_parent_url"])
        status = str(rec.get("simulation_status") or rec.get("status") or "").upper()
        if rec.get("slot_reservation_state") in {"cancelled", "already_gone"}:
            continue
        if status not in terminal:
            if rec.get("progress_url"):
                urls.add(rec["progress_url"])
            elif status == "UNKNOWN_SUBMISSION" and not rec.get("multi_parent_url"):
                unknown = True
    return sorted(urls), unknown


_CANCELLATION_MAX_WORKERS = 8
_CANCELLATION_DONE_STATES = frozenset({"cancelled", "already_gone", "terminal"})


def _execute_cancel_target(worker_session, url, previous):
    if previous == "cancellation_pending":
        try:
            progress = ml.poll_simulation(worker_session, url, deadline=time.monotonic() + 15)
        except ml.NotFound:
            return {"state": "already_gone", "http_status": 404}
        if str(progress.get("status") or "").upper() not in simulation_slots.ORPHAN_RELEASE_STATUSES:
            return None
        return {"state": "terminal", "platform": progress}
    return ml.cancel_simulation(worker_session, url, deadline=time.monotonic() + 15)


def _step_cancelling(engine, doc, session, cfg):
    urls, unknown = _cancellation_targets(doc)
    receipts = doc.setdefault("cancellation_receipts", {})
    reservations = [record for key in ("records", "full_records") for record in (doc.get(key) or [])
                    if record.get("slot_reservation") and (record.get("progress_url") in urls
                                                          or record.get("multi_parent_url") in urls)]
    if reservations:
        account = simulation_capabilities.account_provenance(session)
        for record in reservations:
            try:
                simulation_slots.validate_reservation_owner(record, account, research_dir=engine.root)
            except ValueError as exc:
                raise ml.AuthError(str(exc)) from exc

    pending = [
        (url, (receipts.get(url) or {}).get("state"))
        for url in urls
        if (receipts.get(url) or {}).get("state") not in _CANCELLATION_DONE_STATES
    ]
    changed = False
    first_error = None

    if pending:
        cancel_results, _, first_error = ml.run_worker_fanout(
            session,
            ((url, (url, previous)) for url, previous in pending),
            lambda worker_session, item: _execute_cancel_target(worker_session, item[0], item[1]),
            max_workers=_CANCELLATION_MAX_WORKERS,
            factory=ml.isolated_session,
            abort_on=Exception,
        )
        for url, value in cancel_results.items():
            if value is not None:
                receipts[url] = value
                changed = True

    if changed:
        _persist_worker_progress(engine, doc, "AUTO_CANCELLING", ("cancellation_receipts",))
    if first_error is not None:
        raise first_error

    if any((receipts.get(url) or {}).get("state") not in _CANCELLATION_DONE_STATES for url in urls):
        reason = "platform cancellation pending"
        doc["last_error"] = {"code": "CANCELLATION_PENDING", "message": reason}
        _record_deferral(doc, cfg, reason=reason)
        return
    if unknown:
        doc.update(state="GATE_CANCELLATION_UNVERIFIED", stalled=False, next_wake_at=None,
                   last_error={"code": "CANCELLATION_UNVERIFIED",
                               "message": "a submission has no recoverable platform Location; cancellation cannot be verified"})
        return
    doc["next_wake_at"] = None
    doc["last_error"] = None
    doc["state"] = "CANCELLED"


def _step_spc(engine, doc, session, cfg):
    inputs = doc["spc_inputs"]
    try:
        report = spc_experiment.experiment(doc["source_spec"], inputs["runs"], reference_path=inputs["reference"])
    except (OSError, ValueError) as exc:
        doc["last_error"] = {"code": "INVALID_INPUT", "message": str(exc)}
        report = {"ok": False}
    total = len(inputs["runs"])
    doc["experiment"] = report
    doc["state"] = "COMPLETED" if report.get("ok") else "FAILED"
    doc["execution"] = {"total": total, "not_submitted": 0, "accepted": total,
                        "finished": total, "terminal": 0 if report.get("ok") else 1}
    doc["next_wake_at"] = None


_HANDLERS = {
    "AUTO_SPC": _step_spc,
    "AUTO_PREFLIGHT": _step_preflight,
    "AUTO_QUICK_SIM": _step_quick_sim,
    "AUTO_HYDRATE_PNL": _step_hydrate_pnl,
    "AUTO_FULL_VALIDATE": _step_full_validate,
    "AUTO_BUFFER": _step_buffer,
    "AUTO_SUBMITTING": _step_submitting,
    "AUTO_CANCELLING": _step_cancelling,
}


@contextmanager
def _open_session(session_factory):
    session = session_factory()
    try:
        yield session
    finally:
        close = getattr(session, "close", None)
        if callable(close):
            close()


class _StepSuperseded(Exception):
    """Stop a worker whose run was changed while it was outside the state lock."""


def _merge_cancel_receipts(engine, current, doc):
    if current.get("state") != "AUTO_CANCELLING":
        return
    for key in ("records", "full_records", "cancellation_receipts"):
        if key in doc:
            current[key] = doc[key]
    engine.save_run(current)


def _persist_worker_progress(engine, doc, expected_state, fields, *, merge_on_cancel=True):
    with cache_store.file_lock(engine.state_lock_path):
        current = engine.load_run_raw(doc["run_id"])
        if current.get("state") != expected_state:
            if merge_on_cancel:
                _merge_cancel_receipts(engine, current, doc)
            raise _StepSuperseded
        for key in fields:
            current[key] = doc[key]
        if fields:
            engine.save_run(current, durable=not merge_on_cancel)


def _defer_platform_error(doc, cfg, exc):
    retry_after = getattr(exc, "retry_after", None)
    if isinstance(exc, RequestException) and exc.response is not None:
        try:
            retry_after = ml._retry_after_seconds(exc.response)
        except ml.ReadInterrupted as invalid_header:
            exc = invalid_header
    retry_at = None
    if isinstance(retry_after, (int, float)) and isfinite(retry_after) and retry_after > 0:
        retry_at = time.time() + retry_after
    _record_deferral(doc, cfg, retry_at=retry_at, reason=str(exc))
    doc["last_error"] = {"code": getattr(exc, "code", type(exc).__name__), "message": str(exc)}
    if getattr(exc, "hint", None):
        doc["last_error"]["hint"] = exc.hint
    if getattr(exc, "details", None):
        doc["last_error"]["details"] = exc.details


def advance_run_once(engine, run_id, session_factory):
    """Run one autonomous step with the workspace state lock released during I/O."""
    from . import state_machine

    claim = engine.daemon_dir / f"worker-{run_id}.lock"
    engine.run_path(run_id)
    try:
        with cache_store.file_lock(claim, timeout=0):
            doc = _advance_claimed_run(engine, run_id, session_factory)
    except cache_store.LockTimeout as exc:
        if str(claim) not in str(exc):
            raise
        return engine.load_run_raw(run_id)
    if isinstance(doc, dict) and doc.get("state") in state_machine.TERMINAL_STATES:
        try:
            claim.unlink(missing_ok=True)
        except OSError:
            pass
    return doc


def _advance_claimed_run(engine, run_id, session_factory):
    with cache_store.file_lock(engine.state_lock_path):
        doc = engine.load_run_raw(run_id)
        from_state = doc.get("state")
        handler = _HANDLERS.get(from_state)
        if handler is None:
            return doc
        cfg = engine.load_config()
    if (doc.get("last_error") or {}).get("code") == "AUTH_CAPTCHA":
        doc["last_error"] = None
    try:
        if from_state == "AUTO_CANCELLING":
            for key in ("records", "full_records"):
                for record in doc.get(key) or []:
                    if record.get("slot_reservation"):
                        try:
                            simulation_slots.restore_record(record, research_dir=engine.root)
                        except ValueError as exc:
                            raise ml.AuthError(str(exc)) from exc
        if from_state == "AUTO_SPC" or (from_state == "AUTO_CANCELLING" and not _cancellation_targets(doc)[0]):
            handler(engine, doc, None, cfg)
        else:
            with _open_session(session_factory) as session:
                handler(engine, doc, session, cfg)
    except _StepSuperseded:
        return engine.load_run_raw(run_id)
    except ml.CaptchaRequired as exc:
        doc["state"] = from_state
        doc["stalled"] = True
        doc["next_wake_at"] = None
        doc["last_error"] = {"code": exc.code, "message": str(exc)}
    except (ml.BrainError, RequestException) as exc:
        doc["state"] = from_state
        _defer_platform_error(doc, cfg, exc)
    except Exception as exc:
        doc["state"] = from_state
        _record_deferral(doc, cfg, reason="worker_error")
        doc["last_error"] = {"code": "WORKER_ERROR", "message": f"{type(exc).__name__}: {exc}"}
    with cache_store.file_lock(engine.state_lock_path):
        current = engine.load_run_raw(run_id)
        if current.get("state") != from_state:
            _merge_cancel_receipts(engine, current, doc)
            return current
        engine.save_run(doc, from_state=from_state, trigger="worker")
        return doc


def reconcile_orphan_slots(engine, session_factory, *, max_age_min=45.0):
    """Reconcile the authenticated account's reservations, prune expired scope leases, and harvest completed alphas."""
    import workspace_db

    pruned_leases = workspace_db.prune_expired_scope_leases(research_dir=engine.root)
    if not simulation_slots.has_slot_reservations(engine.root):
        return {"released": [], "harvested": [], "pruned_leases": pruned_leases}

    harvested = []
    registry_path = str(engine.root / "alpha-registry.jsonl")

    with _open_session(session_factory) as session:
        account = simulation_capabilities.account_provenance(session)
        if not account.get("fingerprint"):
            return {"released": [], "harvested": []}

        deadline = time.monotonic() + 15.0

        def poll_one(worker_session, url):
            try:
                target, simulation_id = ml._quick_progress_target(url)
                progress, delay = ml._read_simulation_snapshot(worker_session, target, simulation_id, deadline=deadline)
            except (ml.AuthError, ml.CaptchaRequired):
                raise
            except ml.NotFound:
                return {"status": "NOT_FOUND", "http_status": 404}
            except (ml.BrainError, RequestException):
                return None
            if progress.get("id") not in (None, simulation_id):
                return None
            if delay:
                if progress.get("progress") is not None:
                    return {
                        "status": progress.get("status") or "RUNNING",
                        "alpha": None,
                        "progress": progress.get("progress"),
                        "children": progress.get("children"),
                    }
                return None
            alpha_id = progress.get("alpha") or progress.get("alphaId")
            return {
                "status": progress.get("status"),
                "alpha": alpha_id if ml.valid_simulation_id(alpha_id) else None,
                "progress": progress.get("progress"),
                "children": progress.get("children"),
            }

        def cancel_one(url):
            try:
                resp = session.delete(url, timeout=15)
                return getattr(resp, "status_code", None)
            except RequestException:
                return None

        def poll_many(urls):
            results, _, abort_error = ml.run_worker_fanout(
                session,
                [(url, url) for url in urls],
                poll_one,
                max_workers=min(4, len(urls)),
                factory=ml.isolated_session,
                abort_on=(ml.AuthError, ml.CaptchaRequired),
            )
            if abort_error is not None:
                raise abort_error
            return results

        res = simulation_slots.reconcile_orphans(
            account,
            lambda url: poll_one(session, url),
            max_age_min=max_age_min,
            stuck_after_min=30.0,
            cancel=cancel_one,
            deadline=deadline,
            research_dir=engine.root,
            poll_many=poll_many,
        )
        released_all = res.get("released") or []
        known_ids = set()
        if released_all:
            released_ids = [item.get("alpha") for item in released_all if item.get("alpha")]
            if released_ids:
                indexed_known = None
                try:
                    with alpha_registry.indexed_registry(registry_path) as index:
                        if index is not None:
                            indexed_known = index.existing_alpha_ids(released_ids)
                except sqlite3.Error:
                    indexed_known = None
                if indexed_known is not None:
                    known_ids = indexed_known
                else:
                    known_ids = {e.get("alpha_id") for e in alpha_registry.load_entries(registry_path)}

        to_harvest = [
            aid for aid in dict.fromkeys(item.get("alpha") for item in released_all)
            if aid and aid not in known_ids
        ]
        if to_harvest:
            harvest_deadline = time.monotonic() + 30.0

            def fetch_one(worker_session, alpha_id):
                if time.monotonic() >= harvest_deadline:
                    return None
                payload = ml.fetch_alpha_metrics(worker_session, alpha_id, deadline=harvest_deadline)
                if not isinstance(payload, dict) or payload.get("_deferred"):
                    return None
                return payload

            payloads, _, abort_error = ml.run_worker_fanout(
                session,
                [(alpha_id, alpha_id) for alpha_id in to_harvest],
                fetch_one,
                max_workers=min(4, len(to_harvest)),
                factory=ml.isolated_session,
                abort_on=(ml.AuthError, ml.CaptchaRequired),
                capture_on=(ml.BrainError, RequestException),
            )
            entries_to_record = []
            for alpha_id in to_harvest:
                payload = payloads.get(alpha_id)
                if payload is None:
                    continue
                code, _, _ = ml.regular_expression(payload)
                entry = alpha_registry.build_entry(
                    {"alpha_id": alpha_id, "expression": code or "",
                     "settings": payload.get("settings") or {},
                     "metrics": payload.get("is") or {},
                     "out_of_sample": ml.extract_split(payload) or {},
                     "status": payload.get("status") or "COMPLETE"},
                    source="reconcile_slots",
                )
                entries_to_record.append((alpha_id, entry))
            if entries_to_record:
                with alpha_registry.append_batch(registry_path) as (_, append):
                    for alpha_id, entry in entries_to_record:
                        append(entry)
                        harvested.append(alpha_id)
                        known_ids.add(alpha_id)
            if abort_error is not None:
                raise abort_error

    return {"released": released_all, "harvested": harvested}
