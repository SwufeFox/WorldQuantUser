"""Shared leaf primitives for simulation, probe, ablation, and comparison workflows."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import time
from pathlib import Path

import alpha_registry
import expression_lint
import machine_lib as ml
import simulation_capabilities
import simulation_multi
import simulation_slots

from . import incentives, research_route
from .runtime import CliError, METRIC_KEYS
from .validation import attach_field_contracts, lint_python_source


_CHECKPOINT_EVENTS = {"submitting", "submitted", "pending", "completed", "failed", "deferred"}

_CHECKPOINT_POLL_FIELDS = ("progress_url", "next_poll_at", "poll_after_seconds", "metrics_pending")

_MULTI_CHECKPOINT_EVENTS = {"multi_submitting", "multi_submitted", "multi_pending"}

_MULTI_CHECKPOINT_FIELDS = (
    "multi_request_id", "multi_member", "multi_size", "multi_parent_url",
    "multi_child_id", "multi_parent_terminal", "multi_parent_status",
    "multi_terminal_evidence", "multi_failure_attribution", "multi_failure_evidence",
    *simulation_multi.PARENT_TIMING_FIELDS,
)

_PROBE_CONTEXT_FIELDS = ("idea", "mechanism", "note", "quick_source", "breeding_source")


def _train_metrics(record):
    """The metrics a selection decision is allowed to see: the train period only.

    The platform's headline numbers use the full window, which contains the test
    year, so every path that ranks, filters or ablates must come through here unless
    the caller has explicitly frozen the design (``--frozen`` / ``--show-test``).
    """
    return (record.get("out_of_sample") or {}).get("train") or {}


def _train_table(rows):
    columns = (("label", "label"), ("role", "role"), ("state", "status"),
               ("train S", "train_sharpe"), ("train F", "train_fitness"),
               ("turnover", "train_turnover"), ("margin_bps", "margin_bps"),
               ("half 1 S", "train_sharpe_h1"), ("half 2 S", "train_sharpe_h2"),
               ("alpha_id", "alpha_id"))

    def cell(row, key):
        value = row.get(key)
        if key == "role" and value is None:
            value = "unspecified"
        if key == "margin_bps":
            value = (row.get("cost_evidence") or {}).get("margin_bps")
        return "-" if value is None else str(value).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(title for title, _ in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend("| " + " | ".join(cell(row, key) for _, key in columns) + " |" for row in rows)
    return "\n".join(lines)


def _probe_summary(response):
    rows = response.get("rows", response.get("results", []))
    fields = ("train_sharpe", "train_fitness", "train_turnover", "train_margin",
              "train_sharpe_h1", "train_sharpe_h2")
    quota = next((report["quota"] for report in reversed(response.get("scheduling") or [])
                  if report.get("quota") is not None), None)
    incentive_rows = [row for row in rows if (row.get("incentives") or {}).get("state") == "reported"]
    checkpoint_path = response.get("path")
    saved = (not response.get("dry_run") and not response.get("check")
             and isinstance(checkpoint_path, str) and Path(checkpoint_path).is_file())
    return {"path": response.get("path"), "run_id": response.get("run_id"),
            "request_fingerprint": response.get("request_fingerprint"), "view": "train",
            "full_evidence": {"available": saved, "source": "checkpoint" if saved else None,
                              "path": checkpoint_path if saved else None},
            "total_count": (response.get("execution") or {}).get("total", response.get("arms", len(rows))),
            "displayed_count": min(20, len(rows)), "rows_omitted": max(0, len(rows) - 20),
            "execution": response.get("execution"), "recording": response.get("recording"),
            "quota": quota,
            "incentives": [{"label": row.get("label"), "alpha_id": row.get("alpha_id"), **row["incentives"]}
                           for row in incentive_rows[:incentives.SUMMARY_LIMIT]],
            "incentives_reported_count": len(incentive_rows),
            "incentives_unknown_count": len(rows) - len(incentive_rows),
            "incentives_omitted": max(0, len(incentive_rows) - incentives.SUMMARY_LIMIT),
            "roles": {role: sum((row.get("role") or "unspecified") == role for row in rows)
                      for role in ("candidate", "diagnostic", "unspecified")},
            "missing_evidence_count": sum(any(row.get(key) is None for key in fields) for row in rows),
            "missing_evidence": [{"label": row.get("label"),
                                  "fields": [key for key in fields if row.get(key) is None]}
                                 for row in rows[:20] if any(row.get(key) is None for key in fields)],
            "next_actions": response.get("next_actions", []), "table": _train_table(rows[:20])}


def _finished(record):
    """A run that produced final numbers.

    ``WARNING`` is a finished run: BRAIN marks a simulation WARNING when a check
    warns without failing (UNITS is the usual one) and every metric is final.
    Counting only COMPLETE made a batch of WARNING records look like zero
    completions, so `simulate` reported SIMULATION_FAILED and skipped recording.
    """
    return (record.get("status") or "").upper() in alpha_registry.FINISHED_STATUSES


def summarize(records):
    """Count outcomes and rank the scored alphas so a caller can pick winners."""
    completed = [r for r in records if _finished(r)]
    failed_statuses = simulation_slots.TERMINAL_FAILURE_STATUSES | {"FAILED"}
    failed = [r for r in records if (r.get("status") or "").upper() in failed_statuses]
    scored = [r for r in completed if isinstance(r.get("metrics"), dict)]
    ranking = sorted(
        (
            {
                "alpha_id": r.get("alpha_id"),
                "expression": r.get("expression"),
                **{k: r["metrics"].get(k) for k in METRIC_KEYS if k in r["metrics"]},
            }
            for r in scored
        ),
        key=lambda item: item.get("sharpe") if item.get("sharpe") is not None else float("-inf"),
        reverse=True,
    )
    return {
        "total": len(records),
        "completed": len(completed),
        "failed": len(failed),
        "pending": sum(
            (r.get("status") or "").upper() == "PENDING" or bool(r.get("progress_url"))
            for r in records
        ),
        "queued": sum((r.get("status") or "").upper() == "QUEUED" for r in records),
        "other": len(records) - len(completed) - len(failed),
        "ranking": ranking,
        "best": ranking[0] if ranking else None,
    }


def _metric_value(record, key):
    metrics = record.get("metrics") or {}
    value = metrics.get(key)
    return value if value is not None else float("-inf")


def _compact_metrics(record):
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        record.pop("metrics", None)
        return
    record["metrics"] = {k: metrics.get(k) for k in METRIC_KEYS if k in metrics}


def _selection_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except (ValueError, OSError) as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "check the referenced selection, batch, or slot file before retrying") from exc


def _require_spec(args):
    """`probe --recover` needs no spec; every other mode does."""
    spec = getattr(args, "spec", None)
    if spec:
        return spec
    raise CliError("USAGE", "probe needs a spec file",
                   "pass spec.json, or --recover BATCH_JSON to repair an existing batch")


def _finite_metric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def finite_metric(value):
    """Return True when value is a finite real number (excluding booleans)."""
    return _finite_metric(value)


def _has_finished_result(record):
    status = str(record.get("status") or "").upper()
    if status not in alpha_registry.FINISHED_STATUSES | {"ACTIVE", "SUBMITTED", "UNSUBMITTED"}:
        return False
    metrics = record.get("metrics") or _train_metrics(record)
    return any(_finite_metric(metrics.get(key)) for key in ("sharpe", "fitness", "returns", "turnover"))


def _batch_incomplete_labels(rows, records):
    """Scientific evidence completeness is separate from terminal execution."""
    return [row["label"] for row in rows if row.get("train_fitness") is None]


def _probe_comparisons(rows, design):
    """Describe intervention minus control using only explicit train evidence."""
    result = {"scope": "train", "rows": []}
    if not design or design.get("mode") != "controlled":
        result["unavailable_reason"] = ("explore_no_attribution" if design and
                                        design.get("mode") == "explore" else "design_unavailable")
        return result
    controls = [row for row in rows if row.get("label") == design.get("control")]
    control = controls[0] if len(controls) == 1 else None
    for row in rows:
        if row is control:
            continue
        comparison = {"control": design.get("control"), "label": row.get("label"),
                      "design": row.get("design"), "proxy_of": row.get("proxy_of"),
                      "deltas": {}, "unavailable": {}}
        for metric in ("sharpe", "fitness", "turnover", "returns"):
            arm_value = row.get("train_" + metric)
            control_value = control.get("train_" + metric) if control else None
            reasons = []
            if control is None:
                reasons.append("control_unavailable")
            elif not _finite_metric(control_value):
                reasons.append("control_train_metric_unavailable")
            if not _finite_metric(arm_value):
                reasons.append("arm_train_metric_unavailable")
            if reasons:
                comparison["unavailable"][metric] = reasons
            else:
                comparison["deltas"][metric] = arm_value - control_value
        result["rows"].append(comparison)
    return result


def _probe_visible_row(row, show_test):
    validation = {"sharpe", "fitness", "turnover", "test_sharpe", "failed_checks", "classification_ids"}
    return {key: value for key, value in row.items() if show_test or key not in validation}


def _settings_signature(settings):
    """Compare known settings without inventing missing defaults.

    Python uses the effective wire settings. FASTEXPR retains the signature
    used by earlier batches and ledger lookups.
    """
    settings = settings or {}
    if ml.is_python_language(settings.get("language")):
        settings = ml.regular_wire_settings(settings)
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def _request_fingerprint(arms):
    """Hash the ordered, materialized requests saved for a single batch.

    Unlike replay matching, this includes labels and the full resolved
    settings. Source file paths are provenance; saved source is the input.
    """
    request = [{"label": arm["label"], "expression": arm["expression"],
                "settings": arm["settings"]} for arm in arms]
    return hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def _native_parent_pending(record):
    return bool(record.get("multi_parent_url") and not record.get("multi_parent_terminal"))


def _merge_checkpoint_record(previous, payload):
    updated = {**previous, **{key: value for key, value in payload.items() if key != "index"}}
    if "multi_request_id" in payload and payload["multi_request_id"] is None:
        for key in (*simulation_multi.STATE_KEYS, *simulation_multi.PARENT_TIMING_FIELDS):
            updated.pop(key, None)
    if payload.get("alpha_id") or payload.get("status") in simulation_slots.TERMINAL_STATUSES:
        # Once a poll yields an Alpha ID, subsequent metrics reads use that ID.
        # Missing transport markers in the new event supersede the old ones.
        for key in (*_CHECKPOINT_POLL_FIELDS, "simulation_status", "simulation_error", "progress_observation"):
            if key not in payload:
                updated.pop(key, None)
    if payload.get("platform_stall"):
        for key in ("next_poll_at", "poll_after_seconds", "progress_observation"):
            updated.pop(key, None)
    return updated


def _checkpoint_event_updates(kind, payload, size):
    if kind in _MULTI_CHECKPOINT_EVENTS:
        rows = payload["records"]
        indices = [row.get("index") for row in rows]
        if (not indices or any(type(index) is not int or not 0 <= index < size for index in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("invalid native Multi checkpoint event indices")
        return zip(indices, rows)
    index = payload.get("index")
    if kind in _CHECKPOINT_EVENTS and type(index) is int and 0 <= index < size:
        return ((index, payload),)
    return ()


def _commit_checkpoint_records(document, updates, save):
    """Write all replacements before publishing any of them to the live batch."""
    if not updates:
        return
    records = document["records"]
    pending = records.copy()
    for index, record in updates.items():
        pending[index] = record
    checkpoint = {**document, "records": pending}
    save(checkpoint)
    # Active callers keep a reference to the records list while scheduling work.
    records[:] = pending
    document.update({**checkpoint, "records": records})


def _checkpoint_lock_details(path):
    """Describe contention without treating an old lock file as a live lease."""
    path = Path(path)
    lock_path = path.with_name(path.name + ".lock")
    details = {"reason": "batch_locked", "batch_path": str(path),
               "checkpoint": str(path), "lock_path": str(lock_path),
               "next_action": "inspect_existing_writer"}
    try:
        with lock_path.open(encoding="utf-8") as handle:
            pid, stamp = handle.readline(200).strip().split(" ", 1)
        if pid.isdigit():
            datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            details["owner"] = {"pid": int(pid), "acquired_at": stamp, "observed": True}
    except (OSError, ValueError):
        pass
    return details


def _requested_concurrency(args, saved=None):
    requested = getattr(args, "concurrency", None)
    if requested is None:
        requested = getattr(args, "batch_size", None)
    if requested is None and saved:
        requested = saved.get("concurrency", saved.get("batch_size"))
    if requested is not None and (isinstance(requested, bool) or not isinstance(requested, int) or requested < 1):
        raise CliError("INVALID_INPUT", "--batch-size must be a positive integer",
                       "pass an integer >= 1, e.g. --batch-size 4")
    return requested


def _multi_options(args, saved=None):
    size = getattr(args, "multi_size", None) if saved is None else saved.get("multi_size")
    if size is None:
        return {}
    if type(size) is not int or not 2 <= size <= simulation_multi.MAX_CHILDREN:
        raise CliError("INVALID_INPUT", f"--multi-size must be an integer from 2 to {simulation_multi.MAX_CHILDREN}",
                       f"pass --multi-size between 2 and {simulation_multi.MAX_CHILDREN}")
    return {"multi_size": size}


def _validate_saved_native_owner(session, document):
    if not document.get("multi_size"):
        return
    # Finished parents and singleton tails still bind a batch to its account
    # when the scheduler only receives the remaining queued rows.
    attempted = [record for record in document["records"] if (
        record.get("submission_attempted") is True or record.get("alpha_id")
        or record.get("progress_url") or record.get("multi_request_id"))]
    if not attempted:
        return
    account = simulation_capabilities.account_provenance(session)
    saved = ((document.get("capability_snapshot") or {}).get("account") or {}).get("fingerprint")
    if saved and saved != account.get("fingerprint"):
        raise CliError("INVALID_INPUT", "native Multi checkpoint belongs to another or unidentified account",
                       "switch back to the account that created the checkpoint before resuming or recovering")
    for record in attempted:
        _selection_call(simulation_slots.validate_reservation_owner, record, account)


def _invocation_capabilities(session, args, *, deadline=None):
    snapshot = getattr(args, "capability_snapshot", None)
    current = simulation_capabilities.account_provenance(session)
    prior_account = (snapshot or {}).get("account") or {}
    changed = (current.get("fingerprint") and prior_account.get("fingerprint")
               and current["fingerprint"] != prior_account["fingerprint"])
    if snapshot is None or changed:
        snapshot = simulation_capabilities.fetch(session, refresh=True, deadline=deadline)
        args.capability_snapshot = snapshot
    return snapshot


def _simulation_deadline(args):
    return time.monotonic() + getattr(args, "max_wait_seconds", 300.0)


def _reject_saved_overrides(args, mode="resume/recover"):
    changing = ("setting", "region", "universe", "instrument_type", "neutralization",
                "decay", "delay", "truncation", "pasteurization", "nan_handling", "test_period", "multi_size")
    if (any(getattr(args, key, None) is not None for key in changing)
            or getattr(args, "quick_mode", False) or getattr(args, "full_mode", False)):
        raise CliError("USAGE", f"{mode} uses saved settings; explicit overrides are not allowed",
                       "omit simulation settings flags; start a new spec if you need different settings")


def _offline_simulation_lint(pairs, settings, scoped=None):
    if ml.is_python_language(settings.get("language")):
        known_fields = (scoped or {}).get("known_fields")
        reports = [lint_python_source(source, known_fields=known_fields, lookback=settings.get("lookback"))
                   for source, _ in pairs]
        return {"ok": all(report["ok"] for report in reports), "language": "PYTHON",
                "errors": [error for report in reports for error in report["errors"]],
                "warnings": [warning for report in reports for warning in report["warnings"]],
                "results": reports}
    if scoped is None:
        return expression_lint.lint_all(pairs, denylist=expression_lint.load_denylist())
    report = expression_lint.lint_all(
        pairs, denylist=expression_lint.load_denylist(),
        known_fields=scoped.get("known_fields"), field_types=scoped.get("field_types"),
        strict_fields=scoped.get("known_fields") is not None)
    attach_field_contracts(report, scoped)
    return report


def _probe_routes(track, arms):
    """Describe resolved routes without changing their platform request identity."""
    try:
        routes = [research_route.normalize_route({"track": track}, settings=arm["settings"])
                  for arm in arms]
    except ValueError as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "check spec track and settings against `python research_cli.py schema probe`") from exc
    return list({(row["language"], row["simulation_mode"]): row for row in routes}.values())
