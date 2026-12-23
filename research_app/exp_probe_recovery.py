"""Saved probe batch loading, persistence, reconciliation, and platform task recovery."""

from __future__ import annotations

import json
from pathlib import Path

import alpha_registry
import machine_lib as ml
import research_paths
import simulation_slots

from . import costs, incentives, research_route
from .exp_common import (
    _CHECKPOINT_POLL_FIELDS,
    _MULTI_CHECKPOINT_FIELDS,
    _batch_incomplete_labels,
    _has_finished_result,
    _multi_options,
    _native_parent_pending,
    _probe_comparisons,
    _probe_routes,
    _request_fingerprint,
    _selection_call,
    _settings_signature,
    _train_metrics,
)
from .runtime import CliError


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


def _probe_needs_train_pnl(record):
    return (bool(record.get("alpha_id")) and _has_finished_result(record)
            and bool(((record.get("out_of_sample") or {}).get("test") or {}).get("startDate"))
            and (not record.get("half_sharpes") or any(value is None for value in record["half_sharpes"])))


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


def _load_probe_batch(value, *, source_paths=None, within=None, observe_source=None):
    alias = Path(value).expanduser()
    visited = set()
    while True:
        try:
            path = alias.resolve()
        except (OSError, RuntimeError) as exc:
            raise CliError("INVALID_INPUT", f"cannot resolve probe response path {alias}", str(exc)) from exc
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
            raise CliError("INVALID_INPUT", f"cannot read batch file {path}", str(exc)) from exc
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
        raise CliError("INVALID_INPUT", f"{path.name} has no probe rows",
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
            arms.append({"label": row.get("label", f"arm{index + 1}"),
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
