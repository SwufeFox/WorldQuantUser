"""Shared leaf primitives for simulation, probe, ablation, and comparison workflows."""

from __future__ import annotations

import hashlib
import json
import math

import alpha_registry
import machine_lib as ml
import simulation_multi

from . import research_route
from .runtime import CliError


_CHECKPOINT_POLL_FIELDS = ("progress_url", "next_poll_at", "poll_after_seconds", "metrics_pending")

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


def _multi_options(args, saved=None):
    size = getattr(args, "multi_size", None) if saved is None else saved.get("multi_size")
    if size is None:
        return {}
    if type(size) is not int or not 2 <= size <= simulation_multi.MAX_CHILDREN:
        raise CliError("INVALID_INPUT", f"--multi-size must be an integer from 2 to {simulation_multi.MAX_CHILDREN}",
                       f"pass --multi-size between 2 and {simulation_multi.MAX_CHILDREN}")
    return {"multi_size": size}


def _probe_routes(track, arms):
    """Describe resolved routes without changing their platform request identity."""
    try:
        routes = [research_route.normalize_route({"track": track}, settings=arm["settings"])
                  for arm in arms]
    except ValueError as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "check spec track and settings against `python research_cli.py schema probe`") from exc
    return list({(row["language"], row["simulation_mode"]): row for row in routes}.values())
