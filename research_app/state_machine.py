"""Persistent 4-gate state machine model, protocol firewall, and workspace migration."""

from __future__ import annotations

from datetime import datetime, UTC
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import uuid

import alpha_registry
import cache_store
import fastexpr_ast
import machine_lib as ml
import pnl_store
import research_paths
import simulation_slots
import workspace_db

from . import (book_marginal, buffer_cmd, exp_common, exp_probe_spec, labs, local_corr,
               research_route, selection, simulation_diagnostics, validation)
from .runtime import CliError, parse_tags

AUTO_STATES = frozenset({
    "AUTO_PREFLIGHT",
    "AUTO_SPC",
    "AUTO_QUICK_SIM",
    "AUTO_HYDRATE_PNL",
    "AUTO_FULL_VALIDATE",
    "AUTO_BUFFER",
    "AUTO_SUBMITTING",
    "AUTO_CANCELLING",
})

GATE_STATES = frozenset({
    "GATE_CANCELLATION_UNVERIFIED",
    "GATE_PREFLIGHT_BLOCKED",
    "GATE_TRIAGE",
    "GATE_APPROVE_FULL",
    "GATE_DESCRIBE",
    "GATE_CONFIRM_SUBMIT",
    "GATE_LABS",
})

TERMINAL_STATES = frozenset({
    "COMPLETED",
    "DROPPED",
    "ARCHIVED",
    "REJECTED_AT_VALIDATION",
    "SHELVED",
    "SUBMITTED",
    "REJECTED_AT_SUBMIT",
    "CANCELLED",
    "FAILED",
})

PRE_FREEZE_STATES = frozenset({
    "AUTO_PREFLIGHT",
    "GATE_PREFLIGHT_BLOCKED",
    "AUTO_QUICK_SIM",
    "GATE_TRIAGE",
    "AUTO_HYDRATE_PNL",
    "GATE_APPROVE_FULL",
    "GATE_LABS",
})

DEFAULT_DAEMON_CONFIG = {
    "quota_floor": 0,
    "concurrency": 8,
    "multi_size": 10,
    "max_unchanged_defers": 3,
    "self_corr_wait_seconds": 10,
    "reconcile_interval_seconds": 300,
    "preflight_ready_arms": 0,
    "max_pending_gates": 24,
}

_DROP_VERDICTS = frozenset({"rejected", "falsified", "no_go"})
_REDACT_ROW_KEYS = frozenset({
    "test", "test_sharpe", "test_fitness", "test_turnover",
    "retention", "full_metrics", "validation", "checks", "cost_audit",
    "out_of_sample", "metrics", "is", "full", "test_metrics", "test_pnl", "test_pnl_path",
})
_REDACT_DOC_KEYS = frozenset({"validation", "cost_audit", "full_records", "full_checks"})


def _utc_now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def _allowed_actions(doc):
    state = doc.get("state")
    run_id = doc.get("run_id")
    if state == "GATE_CANCELLATION_UNVERIFIED":
        return [{"action": "cancel", "command": f"research_cli.py cancel {run_id}"}]
    if state == "GATE_PREFLIGHT_BLOCKED":
        return [
            {"action": "retry-preflight", "command": f"research_cli.py act {run_id} retry-preflight"},
            {"action": "request-labs", "command": f"research_cli.py act {run_id} request-labs --trigger anomaly --fields ... --question \"...\" --expect \"...\" --branch \"...\""},
            {"action": "drop", "command": f"research_cli.py act {run_id} drop --reason \"...\""},
        ]
    if state == "GATE_TRIAGE":
        return [
            {"action": "hydrate-pnl",
             "command": f"research_cli.py act {run_id} hydrate-pnl --top 3"},
            {"action": "request-labs",
             "command": f"research_cli.py act {run_id} request-labs --trigger anomaly --fields ... --question \"...\" --expect \"...\" --branch \"...\""},
            {"action": "drop",
             "command": f"research_cli.py act {run_id} drop --verdict falsified --reason \"...\""},
        ]
    if state == "GATE_APPROVE_FULL":
        return [
            {"action": "approve-full",
             "command": f"research_cli.py act {run_id} approve-full"},
            {"action": "request-labs",
             "command": f"research_cli.py act {run_id} request-labs --trigger anomaly --fields ... --question \"...\" --expect \"...\" --branch \"...\""},
            {"action": "back-to-triage",
             "command": f"research_cli.py act {run_id} back-to-triage"},
            {"action": "drop",
             "command": f"research_cli.py act {run_id} drop --verdict rejected --reason \"...\""},
        ]
    if state == "GATE_LABS":
        ticket_id = doc.get("labs_ticket_id") or "TICKET_ID"
        return [
            {"action": "labs-resolve",
             "command": f"research_cli.py labs resolve {ticket_id} --summary \"...\""},
            {"action": "drop",
             "command": f"research_cli.py act {run_id} drop --verdict no_go --reason \"...\""},
        ]
    if state == "GATE_DESCRIBE":
        return [
            {"action": "describe",
             "command": f"research_cli.py act {run_id} describe --name \"...\" --category CAT --tags t1 t2 --description \"...\""},
            {"action": "drop",
             "command": f"research_cli.py act {run_id} drop --verdict rejected --reason \"...\""},
        ]
    if state == "GATE_CONFIRM_SUBMIT":
        return [
            {"action": "submit",
             "command": f"research_cli.py alpha submit {doc.get('full_alpha_id') or 'ALPHA_ID'} --yes"},
            {"action": "hold",
             "command": f"research_cli.py act {run_id} hold"},
        ]
    if state in AUTO_STATES:
        return [{"action": "cancel", "command": f"research_cli.py cancel {run_id}"}]
    return []


def _train_public_value(value):
    if isinstance(value, list):
        return [_train_public_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {key: _train_public_value(item) for key, item in value.items()
            if key not in _REDACT_ROW_KEYS and not key.startswith(("test_", "full_"))}


def _full_receipt_summary(doc):
    if "full_simulation_status" in doc or "full_prod_correlation_result" in doc:
        return {
            "full_alpha_id": doc.get("full_alpha_id"),
            "full_simulation_status": doc.get("full_simulation_status"),
            "full_prod_correlation_result": doc.get("full_prod_correlation_result"),
        }
    records = doc.get("full_records") or []
    check_report = doc.get("full_checks") or {}
    prod_check = (check_report.get("checks") or {}).get("PROD_CORRELATION") or {}
    return {
        "full_alpha_id": doc.get("full_alpha_id"),
        "full_simulation_status": records[0].get("status") if len(records) == 1 else None,
        "full_prod_correlation_result": prod_check.get("result"),
    }


def public_run_view(doc, *, arm_label=None, research_dir=None):
    """Return a JSON-safe run view obeying the protocol-level Train/Test firewall.

    Before a training selection is frozen (``PRE_FREEZE_STATES`` or
    ``selection_frozen`` is falsy), all test-period, post-validation, and live
    check metrics are redacted from the response.
    """
    state = doc.get("state")
    pre_freeze = state in PRE_FREEZE_STATES or not doc.get("selection_frozen")

    rows = []
    arms = {arm["label"]: arm for arm in doc.get("arms") or []}
    records = {record.get("label"): record for record in doc.get("records") or []}
    bm_ctx = None
    bm_loaded = False
    for row in doc.get("rows") or []:
        if arm_label is not None and row.get("label") != arm_label:
            continue
        if pre_freeze:
            item = _train_public_value(row)
        else:
            item = dict(row)
        label = row.get("label")
        diagnostic = simulation_diagnostics.resource_limit(
            records.get(label) or row, (arms.get(label) or {}).get("expression"))
        if diagnostic:
            item["diagnostic"] = diagnostic
        train_blk = item.get("train") if isinstance(item.get("train"), dict) else {}
        t_sh = item.get("train_sharpe") if item.get("train_sharpe") is not None else (
            train_blk.get("sharpe") if train_blk.get("sharpe") is not None else item.get("sharpe")
        )
        if t_sh is not None:
            try:
                if not bm_loaded:
                    bm_loaded = True
                    bm_ctx = book_marginal.load_book_context(research_dir, include_pnl_panel=False)
                arm_cfg = (arms.get(label) or {}).get("settings") or doc.get("settings") or {}
                lc_flat = local_corr.compact_summary(item.get("local_corr"))
                bm = book_marginal.score_postsim_candidate(
                    {
                        **item,
                        **lc_flat,
                        "sharpe": t_sh,
                        "fitness": item.get("train_fitness") if item.get("train_fitness") is not None else (
                            train_blk.get("fitness") if train_blk.get("fitness") is not None else item.get("fitness")
                        ),
                        "turnover": item.get("train_turnover") if item.get("train_turnover") is not None else (
                            train_blk.get("turnover") if train_blk.get("turnover") is not None else item.get("turnover")
                        ),
                        "margin": item.get("train_margin") if item.get("train_margin") is not None else (
                            train_blk.get("margin") if train_blk.get("margin") is not None else item.get("margin")
                        ),
                        "region": arm_cfg.get("region"),
                        "delay": arm_cfg.get("delay", 1),
                    },
                    ctx=bm_ctx,
                )
                item["delta_v_book"] = bm["delta_v_book"]
                item["delta_v_tier"] = bm["tier"]
            except Exception:
                pass
        rows.append(item)

    if arm_label is not None and not rows:
        raise CliError("NOT_FOUND", f"arm {arm_label!r} not found in run {doc.get('run_id')}",
                       f"run `research_cli.py inspect {doc.get('run_id')}` without --arm to see available labels")

    view = {
        "run_id": doc.get("run_id"),
        "name": doc.get("name"),
        "track": doc.get("track"),
        "design": doc.get("design"),
        "state": state,
        "metrics_scope": "train" if pre_freeze else "train+test",
        "test_view_open": not pre_freeze,
        "selection_frozen": bool(doc.get("selection_frozen")),
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
        "next_wake_at": doc.get("next_wake_at"),
        "next_wake_times": simulation_slots.time_zones(doc.get("next_wake_at")),
        "unchanged_defers": doc.get("unchanged_defers", 0),
        "stalled": bool(doc.get("stalled", False)),
        "request_fingerprint": doc.get("request_fingerprint"),
        "idea": doc.get("idea"),
        "mechanism": doc.get("mechanism"),
        "execution": doc.get("execution"),
        "selected_arms": doc.get("selected_arms"),
        "approved_arms": doc.get("approved_arms"),
        "comparisons": doc.get("comparisons"),
        "hydration": doc.get("hydration"),
        "labs_ticket_id": doc.get("labs_ticket_id"),
        "pre_labs_state": doc.get("pre_labs_state"),
        "labs_resolution": doc.get("labs_resolution"),
        "warnings": doc.get("warnings") or [],
        "preflight_block": doc.get("preflight_block"),
        "last_error": doc.get("last_error"),
        "rows": rows,
        "allowed_actions": _allowed_actions(doc),
    }
    if doc.get("track") == "SPC" and state in {"COMPLETED", "FAILED"}:
        view["experiment"] = doc.get("experiment")
    if doc.get("unverified_checks"):
        view["unverified_checks"] = doc["unverified_checks"]
    if not pre_freeze:
        view.update(_full_receipt_summary(doc))
        if len(doc.get("full_records") or []) == 1:
            diagnostic = simulation_diagnostics.resource_limit(doc["full_records"][0])
            if diagnostic:
                view["full_simulation_diagnostic"] = diagnostic
        view["selection_path"] = doc.get("selection_path")
        view["validation"] = doc.get("validation")
        view["cost_audit"] = doc.get("cost_audit")
        view["full_checks"] = doc.get("full_checks")
        view["candidate_metadata"] = doc.get("candidate_metadata")
        view["shelf_entry"] = doc.get("shelf_entry")
        view["submit_attempt"] = doc.get("submit_attempt")
    else:
        for key in ("comparisons", "hydration", "execution", "selected_arms", "approved_arms"):
            view[key] = _train_public_value(view[key])
        for key in _REDACT_DOC_KEYS:
            view.pop(key, None)
        if doc.get("records"):
            view["records_count"] = len(doc["records"])
    return view


def _flat_arm_rows(doc):
    """Return compact train-safe arm rows for ``runs --flat`` without leaking test metrics."""
    from . import local_corr

    out = []
    for row in doc.get("rows") or ():
        to = row.get("train_turnover")
        mg = row.get("train_margin")
        item = {
            "label": row.get("label"),
            "alpha_id": row.get("alpha_id"),
            "status": row.get("status"),
            "train_sharpe": row.get("train_sharpe"),
            "train_fitness": row.get("train_fitness"),
            "train_turnover_pct": round(float(to) * 100.0, 2) if to is not None else None,
            "train_margin_bp": round(float(mg) * 10000.0, 2) if mg is not None else None,
            "error": row.get("error"),
        }
        lc_summary = local_corr.compact_summary(row.get("local_corr"))
        if lc_summary:
            item.update(lc_summary)
        out.append(item)
    return out


def _run_summary(doc, *, flat=False):
    execution = doc.get("execution") or {}
    summary = {
        "run_id": doc.get("run_id"),
        "name": doc.get("name"),
        "track": doc.get("track"),
        "state": doc.get("state"),
        "updated_at": doc.get("updated_at"),
        "next_wake_at": doc.get("next_wake_at"),
        "next_wake_times": simulation_slots.time_zones(doc.get("next_wake_at")),
        "unchanged_defers": doc.get("unchanged_defers", 0),
        "stalled": bool(doc.get("stalled", False)),
        "execution": execution,
        "preflight_block": doc.get("preflight_block"),
        "last_error": doc.get("last_error"),
        "allowed_actions": _allowed_actions(doc),
    }
    if flat:
        summary["arms"] = _flat_arm_rows(doc)
    if doc.get("selection_frozen") and doc.get("state") not in PRE_FREEZE_STATES:
        summary.update(_full_receipt_summary(doc))
    return summary


def _static_validate_arms(arms):
    for arm in arms:
        settings = arm.get("settings") or {}
        expression = arm.get("expression") or ""
        if ml.is_python_language(settings.get("language")):
            report = validation.lint_python_source(expression, None, lookback=arm.get("lookback"))
            if not report["ok"]:
                raise CliError("INVALID_INPUT",
                               f"arm {arm.get('label')!r} failed static Python preflight: {report['errors']}",
                               "fix `@alpha(data=[...])`, lookback, or Python syntax before proposing",
                               details={"arm": arm.get("label"), "errors": report["errors"]})
        else:
            try:
                fastexpr_ast.parse_program(expression)
            except fastexpr_ast.ParseError as exc:
                raise CliError("INVALID_INPUT",
                               f"arm {arm.get('label')!r} has invalid FASTEXPR syntax: {exc}",
                               "run `research_cli.py ledger fmt` or `lint` on the draft expression before proposing",
                               details={"arm": arm.get("label"), "error": str(exc)}) from exc


def shared_arm_settings(arms):
    """Resolve a homogeneous set of simulation settings for one run."""
    try:
        first, *rest = [ml.resolve_settings(arm.get("settings")) for arm in arms]
    except ValueError as exc:
        raise CliError("INVALID_INPUT", f"invalid simulation settings: {exc}",
                       "check each arm's settings in the spec") from exc
    if any(settings != first for settings in rest):
        raise CliError("INVALID_INPUT", "arms in one run must share simulation settings",
                       "split arms with different settings into separate specs")
    return first


def _allocate_run_id(runs_dir, name, *, research_dir=None):
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in str(name or "run")).strip("-")
    slug = "-".join(part for part in slug.split("-") if part)[:28] or "run"
    stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    for _ in range(16):
        suffix = uuid.uuid4().hex[:6]
        run_id = f"{slug}-{stamp}-{suffix}"
        if not workspace_db.run_exists(run_id, research_dir=research_dir) and not (runs_dir / f"{run_id}.json").exists():
            return run_id
    return f"run-{uuid.uuid4().hex[:12]}"


def build_run_sched(doc):
    """Build compact scheduling metadata stored in ``runs.sched_json`` for the daemon scheduler."""
    from . import sm_workers

    arms = doc.get("arms") or []
    records = doc.get("records") or []
    execution = doc.get("execution") or {}
    error = doc.get("last_error") or {}
    code = error.get("code")
    full_waiting = bool(
        sm_workers._full_production_correlation_unresolved(doc)
        or code == "CORRELATION_PENDING"
        or (code == "SERVICE_ERROR"
            and str(error.get("message") or "").startswith("self-correlation stayed empty"))
    )
    accepted = execution.get("accepted") or 0
    has_receipt = any(sm_workers._has_acceptance_receipt(record) for record in records)
    return {
        "is_full_simulation": bool(arms and (arms[0].get("settings") or {}).get("simulationMode") == "FULL"),
        "full_waiting_for_correlation": full_waiting,
        "has_full_records": bool(doc.get("full_records")),
        "quick_recovering": bool(accepted > 0 or has_receipt),
        "quick_has_recovery_work": bool(sm_workers._quick_has_recovery_work(records)),
        "all_records_accepted": bool(records and all(sm_workers._has_acceptance_receipt(record) for record in records)),
        "not_submitted": int(execution.get("not_submitted") or 0),
    }


class StateMachineEngine:
    """Durable, single-writer state machine managing experiment runs under a research directory."""

    def __init__(self, research_dir=None):
        """Initialize workspace directories under *research_dir* without spawning background tasks."""
        self.root = Path(research_dir or research_paths.ensure_dir()).expanduser().resolve()
        self.runs_dir = self.root / "runs"
        self.daemon_dir = self.root / "daemon"
        self.config_path = self.daemon_dir / "config.json"
        self.state_lock_path = self.daemon_dir / "state.lock"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.daemon_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.name == "posix" and not self.daemon_dir.is_symlink():
            try:
                st = os.lstat(self.daemon_dir)
                if st.st_uid == os.getuid() and (st.st_mode & 0o077):
                    os.chmod(self.daemon_dir, 0o700)
            except OSError:
                pass

    def run_path(self, run_id):
        """Return canonical JSON path for *run_id*, validating safe filename characters."""
        if not isinstance(run_id, str) or not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
            raise CliError("INVALID_INPUT", f"invalid run_id {run_id!r}",
                           "pass a valid run ID returned by `propose`, `inbox`, or `runs`")
        path = (self.runs_dir / f"{run_id}.json").resolve()
        if path.parent != self.runs_dir:
            raise CliError("INVALID_INPUT", f"invalid run_id {run_id!r}",
                           "run ID must resolve directly inside runs/")
        return path

    def load_config(self):
        """Return daemon scheduling configuration merged over defaults from ``workspace.db``."""
        legacy = {}
        if self.config_path.is_file():
            raw, err = cache_store.load_json(self.config_path, default={})
            if not err and isinstance(raw, dict):
                legacy = {key: raw[key] for key in DEFAULT_DAEMON_CONFIG
                          if type(raw.get(key)) in (int, float) and 0 <= raw[key] < math.inf}
        return workspace_db.get_config(DEFAULT_DAEMON_CONFIG, legacy=legacy, research_dir=self.root)

    def update_config(self, updates):
        """Persist updated scheduling config fields atomically inside ``workspace.db``."""
        with cache_store.file_lock(self.state_lock_path):
            cfg = self.load_config()
            for key, value in (updates or {}).items():
                if key not in DEFAULT_DAEMON_CONFIG:
                    raise CliError("INVALID_INPUT", f"unknown config key {key!r}",
                                   f"allowed keys: {', '.join(sorted(DEFAULT_DAEMON_CONFIG))}")
                if value is None:
                    continue
                if type(value) not in (int, float) or not 0 <= value < math.inf:
                    raise CliError("INVALID_INPUT", f"{key} must be a non-negative number",
                                   f"pass a numeric value >= 0 for {key}")
                cfg[key] = int(value)
            workspace_db.set_config(cfg, research_dir=self.root)
            return cfg

    def load_run_raw(self, run_id):
        """Load raw run document for *run_id* from ``workspace.db``, raising NOT_FOUND if absent."""
        self.run_path(run_id)
        doc = workspace_db.get_run(run_id, research_dir=self.root)
        if doc is None:
            path = self.run_path(run_id)
            if path.is_file():
                raw, err = cache_store.load_json(path)
                if err or not isinstance(raw, dict):
                    raise CliError("INVALID_INPUT", f"run {run_id!r} file is unreadable: {err}",
                                   f"inspect {path} for JSON corruption")
            raise CliError("NOT_FOUND", f"run {run_id!r} does not exist",
                           "run `research_cli.py runs` or `inbox` to list available runs")
        return doc

    def save_run(self, doc, *, from_state=None, trigger=None, detail=None, durable=False):
        """Atomically persist *doc* to ``workspace.db`` and append a transition event."""
        doc["updated_at"] = _utc_now()
        self.run_path(doc["run_id"])
        workspace_db.upsert_run(doc, sched=build_run_sched(doc), from_state=from_state, trigger=trigger,
                                detail=detail, durable=durable, research_dir=self.root)
        return doc

    def iter_schedulable_runs(self, *, states=None, limit=None):
        """Return projected scheduling rows for matching runs, newest first."""
        return workspace_db.list_run_scheduling_rows(states=states, limit=limit, research_dir=self.root)

    def backfill_sched_metadata(self, *, states=None):
        """Backfill missing ``sched_json`` metadata for existing runs in *states*."""
        return workspace_db.backfill_run_sched(
            AUTO_STATES if states is None else states,
            build_run_sched,
            research_dir=self.root,
        )

    def reconcile_submitted_alpha(self, alpha_id, date_submitted, *, unverified_checks=None):
        """Complete local runs that own an alpha observed ACTIVE by the caller."""
        matched, updated, deferred = [], [], []
        with cache_store.file_lock(self.state_lock_path):
            for doc in workspace_db.runs_for_alpha(alpha_id, research_dir=self.root):
                run_id, previous = doc["run_id"], doc["state"]
                matched.append(run_id)
                attempt = doc.get("submit_attempt") or {}
                if (previous == "COMPLETED" and attempt.get("state") == "CONFIRMED"
                        and (not unverified_checks or doc.get("unverified_checks") == unverified_checks)):
                    continue
                # Keep any other accepted simulations under the scheduler's care.
                if previous in AUTO_STATES - {"AUTO_SUBMITTING"}:
                    deferred.append(run_id)
                    continue
                doc.update(state="COMPLETED", next_wake_at=None, stalled=False,
                           submit_attempt={**attempt, "state": "CONFIRMED", "submitted": True,
                                           "alpha_id": alpha_id, "status": "ACTIVE",
                                           "date_submitted": date_submitted})
                if unverified_checks:
                    doc["unverified_checks"] = unverified_checks
                self.save_run(doc, from_state=previous, trigger="alpha:submit",
                              detail={"alpha_id": alpha_id}, durable=True)
                updated.append(run_id)
        return {"complete": not deferred, "matched": matched, "updated": updated, "deferred": deferred}

    def propose(self, spec_payload, *, source_path=None):
        """Validate a spec offline and create a durable run."""
        if isinstance(spec_payload, (str, bytes)):
            try:
                spec_payload = json.loads(spec_payload)
            except ValueError as exc:
                raise CliError("INVALID_INPUT", f"spec must be valid JSON: {exc}",
                               "fix JSON syntax before calling `propose`") from exc
        if not isinstance(spec_payload, dict):
            raise CliError("INVALID_INPUT", "spec must be a JSON object",
                           "see `research_cli.py schema propose` for the required spec shape")

        try:
            track = research_route.normalize_route(spec_payload)["track"]
        except ValueError as exc:
            raise CliError("INVALID_INPUT", str(exc), "check the track and settings in the proposed spec") from exc
        if track == "SPC":
            return self._propose_spc(spec_payload, source_path)
        normalized, arms, design, fingerprint = self._prepare_proposal(spec_payload, source_path=source_path)
        with cache_store.file_lock(self.state_lock_path):
            return self._propose_locked(
                normalized, arms=arms, design=design, fingerprint=fingerprint,
                source_path=source_path, track=track,
            )

    def _prepare_proposal(self, spec_payload, *, source_path=None):
        spec_path_str = str(source_path or "-")
        normalized = exp_probe_spec._normalize_probe_spec(dict(spec_payload), spec_path_str)
        _, _, _, arms, design = exp_probe_spec._probe_inputs(
            type("Args", (), {"spec": spec_path_str, "name": normalized.get("name"),
                              "research_dir": str(self.root)})(),
            document=normalized,
        )
        spec_idea = (normalized.get("idea") or "").strip()
        missing_idea = [arm["label"] for arm in arms if not (arm.get("idea") or spec_idea).strip()]
        if missing_idea:
            raise CliError("INVALID_INPUT",
                           f"missing non-empty `idea` on arms: {', '.join(missing_idea[:10])}",
                           "set `idea` on the spec or every arm explaining the hypothesis",
                           details={"missing_idea_labels": missing_idea})
        shared_setg = shared_arm_settings(arms)
        _static_validate_arms(arms)

        ignore_beliefs = bool(spec_payload.get("ignore_beliefs", False))
        respect_leases = bool(spec_payload.get("respect_leases", False))
        lease_owner = spec_payload.get("lease_owner")
        spec_family = str(spec_payload.get("family") or "").strip()
        spec_dataset = spec_payload.get("dataset")
        raw_arms_in = spec_payload.get("arms") if isinstance(spec_payload.get("arms"), list) else []
        ep_ctx = validation.load_epistemic_context(self.root, check_beliefs=not ignore_beliefs)
        beh_ctx = ep_ctx.get("behavioral") or {}
        ep_warnings: list[dict] = []
        if (
            ep_ctx["active_beliefs"]
            or ep_ctx["active_leases_by_key"]
            or beh_ctx.get("cooling_cells")
            or beh_ctx.get("has_history")
        ):
            fmeta = validation.load_offline_physics_context(shared_setg, research_dir=self.root)["field_meta"]
            blocked_arms: list[dict] = []
            for idx, arm in enumerate(arms):
                raw_a = raw_arms_in[idx] if idx < len(raw_arms_in) and isinstance(raw_arms_in[idx], dict) else {}
                ds_hint = arm.get("dataset") or raw_a.get("dataset") or spec_dataset
                fam_hint = str(arm.get("family") or raw_a.get("family") or spec_family).strip()
                if ds_hint and "dataset" not in arm:
                    arm["dataset"] = ds_hint
                if fam_hint and "family" not in arm:
                    arm["family"] = fam_hint
                is_ctrl = str(arm.get("design") or "").lower() == "control" or str(arm.get("role") or "").lower() == "diagnostic"
                guard = validation.evaluate_epistemic_guard(
                    arm["expression"],
                    arm["settings"],
                    explicit_dataset=ds_hint,
                    family=fam_hint,
                    is_control=is_ctrl,
                    field_meta=fmeta,
                    epistemic_ctx=ep_ctx,
                    ignore_beliefs=ignore_beliefs,
                    respect_leases=respect_leases,
                    lease_owner=lease_owner,
                    research_dir=self.root,
                )
                if guard["errors"]:
                    blocked_arms.append({"label": arm["label"], "errors": guard["errors"]})
                for w in guard["warnings"]:
                    ep_warnings.append({"label": arm["label"], **w})
            if blocked_arms:
                first_err = blocked_arms[0]["errors"][0]
                code_name = first_err.get("code") or "epistemic_belief_closed"
                if code_name == "diminishing_returns_cooling":
                    hint_msg = (
                        "pivot to an open mechanism/dataset, inspect diagnostics via `research_cli.py labs suggest`, "
                        "or pass `--ignore-beliefs` to override sunk-cost cooling intentionally"
                    )
                elif code_name == "epistemic_belief_closed":
                    hint_msg = (
                        "pass `--ignore-beliefs` to force an intentional re-test, or reopen the belief via "
                        "`research_cli.py ledger beliefs reopen ...`"
                    )
                else:
                    hint_msg = (
                        "wait for the peer agent's scope lease to expire, pass matching `--lease-owner`, "
                        "or omit `--respect-leases`"
                    )
                raise CliError(
                    "INVALID_INPUT",
                    f"proposal blocked by {code_name} on {len(blocked_arms)} arm(s): {first_err.get('message')}",
                    hint_msg,
                    details={"blocked_arms": blocked_arms},
                )
        normalized["_epistemic_warnings"] = ep_warnings
        if ignore_beliefs:
            normalized["ignore_beliefs"] = True
        if respect_leases:
            normalized["respect_leases"] = True
        if lease_owner:
            normalized["lease_owner"] = str(lease_owner)

        fingerprint = exp_common._request_fingerprint(arms)
        return normalized, arms, design, fingerprint

    def _propose_unlocked(self, spec_payload, *, source_path=None, track):
        normalized, arms, design, fingerprint = self._prepare_proposal(spec_payload, source_path=source_path)
        return self._propose_locked(
            normalized, arms=arms, design=design, fingerprint=fingerprint,
            source_path=source_path, track=track,
        )

    def _propose_locked(self, normalized, *, arms, design, fingerprint, source_path=None, track):
        existing = workspace_db.find_active_by_fingerprint(
            fingerprint, AUTO_STATES | GATE_STATES, research_dir=self.root, summary_only=True
        )
        if existing is not None:
            eid = existing["run_id"]
            raise CliError(
                "INVALID_INPUT",
                f"identical request already active in run {eid}",
                f"run `research_cli.py inspect {eid}` instead of proposing a duplicate",
                details={"run_id": eid, "state": existing.get("state")},
            )

        cfg = self.load_config()
        max_wip = int(cfg.get("max_pending_gates", 0) or 0)
        if max_wip > 0:
            pending_gates = workspace_db.list_run_scheduling_rows(
                states=GATE_STATES, research_dir=self.root
            )
            if len(pending_gates) >= max_wip:
                raise CliError(
                    "RESOURCE_EXHAUSTED",
                    f"workspace pending gate WIP limit reached ({len(pending_gates)}/{max_wip} runs awaiting gate review)",
                    "resolve pending runs in `research_cli.py inbox` (`act RUN_ID ...`), or adjust `--max-pending-gates` via `research_cli.py daemon config`",
                    details={
                        "pending_gate_count": len(pending_gates),
                        "max_pending_gates": max_wip,
                        "sample_run_ids": [r["run_id"] for r in pending_gates[:5]],
                    },
                )

        run_id = _allocate_run_id(self.runs_dir, normalized.get("name") or (Path(source_path).stem if source_path else "run"), research_dir=self.root)
        now = _utc_now()
        records = [{
            "arm_index": arm["arm_index"],
            "label": arm["label"],
            "role": arm.get("role"),
            "expression": arm["expression"],
            "settings": arm["settings"],
            "ops": arm.get("ops"),
            "status": "QUEUED",
            "submission_attempted": False,
        } for arm in arms]
        ep_warns = list(normalized.get("_epistemic_warnings") or [])
        doc = {
            "version": 4,
            "run_id": run_id,
            "name": normalized.get("name") or run_id,
            "track": track,
            "design": design,
            "state": "AUTO_PREFLIGHT",
            "selection_frozen": False,
            "request_fingerprint": fingerprint,
            "idea": normalized.get("idea"),
            "mechanism": normalized.get("mechanism"),
            **({"ignore_beliefs": True} if normalized.get("ignore_beliefs") else {}),
            **({"respect_leases": True} if normalized.get("respect_leases") else {}),
            **({"lease_owner": normalized["lease_owner"]} if normalized.get("lease_owner") else {}),
            "warnings": labs.open_ticket_warnings_for_arms(arms, research_dir=self.root) + ep_warns,
            "source_spec": str(source_path) if source_path else None,
            "created_at": now,
            "updated_at": now,
            "next_wake_at": None,
            "unchanged_defers": 0,
            "stalled": False,
            "progress_hash": None,
            "arms": arms,
            "records": records,
            "rows": [{"label": arm["label"], "role": arm.get("role"), "status": "QUEUED"} for arm in arms],
            "execution": {"total": len(arms), "not_submitted": len(arms), "accepted": 0, "finished": 0, "terminal": 0},
            "config_snapshot": {k: v for k, v in self.load_config().items()},
        }
        self.save_run(doc, trigger="propose", detail={"arms": len(arms), "track": track})
        return public_run_view(doc, research_dir=self.root)

    def promote_wave_candidates(self, payload: dict) -> dict:
        """Promote qualifying L1 wave candidates into v4 L2 state-machine runs (`GATE_TRIAGE` / `GATE_APPROVE_FULL` / `AUTO_FULL_VALIDATE`)."""
        from . import pnl_snapshot

        if not isinstance(payload, dict):
            raise CliError("INVALID_INPUT", "promotion payload must be a JSON object", "pass `{candidates: [...]}`")
        raw_cands = payload.get("candidates")
        if not isinstance(raw_cands, list) or not raw_cands:
            return {"promoted_count": 0, "runs": []}

        raw_track = payload.get("track") or "REGULAR"
        try:
            track = research_route._track(str(raw_track))
        except ValueError:
            track = "REGULAR"
        if track == "SPC":
            track = "REGULAR"
        auto_approve = bool(payload.get("auto_approve_full", False))
        batch_name = str(payload.get("name") or "wave-l2").strip() or "wave-l2"
        source_spec = payload.get("source_spec")
        pnl_dir = self.root / "pnl"

        promoted_views = []
        wip_deferred = []
        with cache_store.file_lock(self.state_lock_path):
            cfg = self.load_config()
            max_wip = int(cfg.get("max_pending_gates", 0) or 0)
            current_gate_wip = (
                len(workspace_db.list_run_scheduling_rows(states=GATE_STATES, research_dir=self.root))
                if max_wip > 0
                else 0
            )
            for idx, cand in enumerate(raw_cands):
                if not isinstance(cand, dict) or not cand.get("alpha_id") or not cand.get("expression"):
                    continue
                aid = str(cand["alpha_id"])
                lbl = str(cand.get("label") or f"cand_{idx + 1}")
                expr = str(cand["expression"])
                setg = dict(cand.get("settings") or {})
                # Ensure L1 record represents QUICK/train stage so AUTO_FULL_VALIDATE runs an independent FULL sim
                arm_setg = {**ml.DEFAULT_SETTINGS, **setg, "simulationMode": "QUICK"}
                arm_obj = {
                    "arm_index": 0,
                    "label": lbl,
                    "role": "candidate",
                    "design": "explore",
                    "expression": expr,
                    "idea": str(cand.get("idea") or payload.get("idea") or f"Wave L1 promoted candidate {lbl}"),
                    "settings": arm_setg,
                    "ops": cand.get("ops"),
                }
                fp = exp_common._request_fingerprint([arm_obj])
                existing = workspace_db.find_active_by_fingerprint(
                    fp, AUTO_STATES | GATE_STATES, research_dir=self.root, summary_only=True
                )
                if existing is not None:
                    continue

                now = _utc_now()
                tr_sh = cand.get("train_sharpe")
                tr_fit = cand.get("train_fitness")
                tr_to = cand.get("train_turnover")
                tr_mg = cand.get("train_margin")
                lc = cand.get("local_corr")
                tr_start = cand.get("train_start")
                te_start = cand.get("test_start")

                raw_wave_trials = float(payload.get("wave_trial_count") or len(raw_cands) or 1)
                wave_n_eff = float(payload.get("n_eff") or max(1.0, 1.0 + math.sqrt(max(0.0, raw_wave_trials - 1.0))))
                yearly = {"state": "unavailable", "reason": "train_window_not_verified"}
                if isinstance(tr_start, str) and isinstance(te_start, str) and tr_start and te_start and tr_start[:10] < te_start[:10]:
                    try:
                        y_rows = pnl_snapshot.yearly_train_batch(
                            [{"alpha_id": aid, "train_start": tr_start, "test_start": te_start, "n_eff": wave_n_eff}],
                            pnl_dir,
                        )
                        if y_rows:
                            yearly = y_rows[0]
                    except Exception as exc:  # noqa: BLE001
                        yearly = {"state": "unavailable", "reason": str(exc)[:120]}

                gate_pass = yearly.get("state") == "pass"
                rigor = yearly.get("rigor") if isinstance(yearly.get("rigor"), dict) else {}
                rigor_hold_reasons: list[str] = []
                if rigor.get("available"):
                    dsr_val = rigor.get("dsr")
                    top5_val = rigor.get("top5_day_share")
                    loyo_val = rigor.get("loyo_retention")
                    if isinstance(dsr_val, (int, float)) and dsr_val < 0.70:
                        rigor_hold_reasons.append(f"dsr={dsr_val:.3f}<0.70(n_eff={rigor.get('n_eff')})")
                    if isinstance(top5_val, (int, float)) and top5_val > 0.55:
                        rigor_hold_reasons.append(f"top5_day_share={top5_val:.3f}>0.55")
                    if isinstance(loyo_val, (int, float)) and loyo_val < 0.40:
                        rigor_hold_reasons.append(f"loyo_retention={loyo_val:.3f}<0.40")
                lands_in_gate = not (auto_approve and gate_pass and not rigor_hold_reasons)
                if max_wip > 0 and lands_in_gate and current_gate_wip >= max_wip:
                    wip_deferred.append({
                        "label": lbl,
                        "alpha_id": aid,
                        "reason": f"max_pending_gates={max_wip}",
                    })
                    continue

                run_id = _allocate_run_id(self.runs_dir, f"{batch_name}-{lbl}", research_dir=self.root)
                selected_item = {
                    "label": lbl,
                    "alpha_id": aid,
                    "train_sharpe": tr_sh,
                    "train_fitness": tr_fit,
                    "train_delta_v_book": cand.get("delta_v_book"),
                }
                hydration = {
                    "by_label": {
                        lbl: {
                            "alpha_id": aid,
                            "yearly_train": yearly,
                            **({"local_corr": lc} if isinstance(lc, dict) else {}),
                            "gate_pass": gate_pass,
                        }
                    }
                }
                init_state = "GATE_APPROVE_FULL" if gate_pass else "GATE_TRIAGE"
                run_warnings = []
                if auto_approve and gate_pass and rigor_hold_reasons:
                    run_warnings.append({
                        "code": "STATISTICAL_RIGOR_HOLD",
                        "message": (
                            f"held at GATE_APPROVE_FULL instead of auto-unsealing test view: "
                            f"{', '.join(rigor_hold_reasons)}"
                        ),
                    })
                doc = {
                    "version": 4,
                    "run_id": run_id,
                    "name": f"{batch_name}:{lbl}",
                    "track": track,
                    "design": "explore",
                    "state": init_state,
                    "selection_frozen": False,
                    "promoted_from_wave": payload.get("wave_run_id"),
                    "request_fingerprint": fp,
                    "idea": arm_obj["idea"],
                    "mechanism": cand.get("mechanism") or payload.get("mechanism"),
                    "settings": arm_setg,
                    "warnings": run_warnings,
                    "source_spec": str(source_spec) if source_spec else None,
                    "created_at": now,
                    "updated_at": now,
                    "next_wake_at": None,
                    "unchanged_defers": 0,
                    "stalled": False,
                    "progress_hash": None,
                    "arms": [arm_obj],
                    "records": [{
                        "arm_index": 0,
                        "label": lbl,
                        "role": "candidate",
                        "expression": expr,
                        "settings": arm_setg,
                        "ops": cand.get("ops"),
                        "alpha_id": aid,
                        "status": "COMPLETE",
                        "submission_attempted": True,
                    }],
                    "rows": [{
                        "label": lbl,
                        "role": "candidate",
                        "alpha_id": aid,
                        "status": "COMPLETE",
                        "train_sharpe": tr_sh,
                        "train_fitness": tr_fit,
                        "train_turnover": tr_to,
                        "train_margin": tr_mg,
                        **({"local_corr": lc} if isinstance(lc, dict) else {}),
                    }],
                    "selected_arms": [selected_item],
                    "hydration": hydration,
                    "execution": {"total": 1, "not_submitted": 0, "accepted": 1, "finished": 1, "terminal": 1},
                    "config_snapshot": {k: v for k, v in cfg.items()},
                }
                if not lands_in_gate:
                    chosen = _freeze_full_selection(doc, {"arms": lbl}, self.runs_dir, self.root)
                    doc["approved_arms"] = chosen
                    doc["selection_frozen"] = True
                    doc["state"] = "AUTO_FULL_VALIDATE"
                    research_paths.log_view(
                        "wave run --auto-approve-full",
                        "test",
                        [aid],
                        note=f"run_id={run_id};selection_id={doc.get('selection_id')}",
                        research_dir=self.root,
                    )
                self.save_run(
                    doc,
                    trigger="wave_l2_promote",
                    detail={"alpha_id": aid, "state": doc["state"], "auto_approve_full": auto_approve},
                )
                if doc["state"] in GATE_STATES:
                    current_gate_wip += 1
                promoted_views.append({
                    "run_id": run_id,
                    "label": lbl,
                    "alpha_id": aid,
                    "state": doc["state"],
                    "track": track,
                    "hydration_gate_pass": gate_pass,
                    "selection_frozen": doc["selection_frozen"],
                    "selection_id": doc.get("selection_id"),
                    **({"rigor_hold_reasons": rigor_hold_reasons} if rigor_hold_reasons else {}),
                })
        return {
            "promoted_count": len(promoted_views),
            "runs": promoted_views,
            **({"wip_deferred_count": len(wip_deferred), "wip_deferred": wip_deferred} if wip_deferred else {}),
        }

    def _propose_spc(self, spec_payload, source_path):
        if source_path is None:
            raise CliError("INVALID_INPUT", "SPC `propose` requires a spec file path containing relative run files",
                           "pass `research_cli.py propose SPEC.json`")
        src = Path(source_path).expanduser().resolve()
        runs = spec_payload.get("runs")
        if not isinstance(runs, list) or not runs or any(not isinstance(item, str) or not item.strip() for item in runs):
            raise CliError("INVALID_INPUT", "SPC spec requires a non-empty list of run file paths",
                           "set `runs` in the SPC spec JSON before proposing")
        run_paths = [str((src.parent / Path(item).expanduser()).resolve()) for item in runs]
        ref_raw = spec_payload.get("reference")
        ref_path = str((src.parent / Path(ref_raw).expanduser()).resolve()) if isinstance(ref_raw, str) and ref_raw.strip() else None
        return self._queue_spc(spec_payload, src, run_paths, ref_path)

    def _queue_spc(self, spec_payload, src, run_paths, ref_path):
        fingerprint = hashlib.sha256(json.dumps(spec_payload, sort_keys=True).encode()).hexdigest()
        with cache_store.file_lock(self.state_lock_path):
            existing = workspace_db.find_active_by_fingerprint(
                fingerprint, AUTO_STATES, research_dir=self.root, summary_only=True
            )
            if existing:
                raise CliError("INVALID_INPUT", f"identical SPC request already active in run {existing['run_id']}",
                               f"inspect {existing['run_id']} for its progress")
            run_id = _allocate_run_id(self.runs_dir, spec_payload.get("name") or "spc", research_dir=self.root)
            doc = {
                "version": 4,
                "run_id": run_id,
                "name": spec_payload.get("name") or run_id,
                "track": "SPC",
                "design": {"mode": "spc"},
                "state": "AUTO_SPC",
                "selection_frozen": False,
                "request_fingerprint": fingerprint,
                "source_spec": str(src),
                "spc_inputs": {"runs": run_paths, "reference": ref_path},
                "created_at": _utc_now(),
                "arms": [],
                "records": [],
                "rows": [],
                "execution": {"total": len(run_paths), "not_submitted": len(run_paths),
                              "accepted": 0, "finished": 0, "terminal": 0},
            }
            self.save_run(doc, trigger="propose-spc")
        return public_run_view(doc, research_dir=self.root)

    def inbox(self, *, gate=None, limit=20):
        """Return runs paused at interaction gates, active AUTO counts, and OPEN Labs tickets."""
        gates = GATE_STATES if gate is None else (GATE_STATES & {gate})
        counts, (actionable, active_auto) = workspace_db.run_overview(
            groups=(gates, AUTO_STATES), limit=limit, summary_only=True, research_dir=self.root)
        open_labs = labs.open_ticket_summary(self.root, limit=limit)
        return {
            "research_dir": str(self.root),
            "actionable": [_run_summary(doc) for doc in actionable],
            "actionable_total": sum(counts.get(state, 0) for state in gates),
            "active_auto": [_run_summary(doc) for doc in active_auto],
            "active_auto_total": sum(counts.get(state, 0) for state in AUTO_STATES),
            "open_labs_tickets": open_labs["tickets"],
            "open_labs_total": open_labs["count"],
            "counts_by_state": counts,
            "quota": _read_latest_quota_snapshot(self.root),
        }

    def list_runs(self, *, state=None, limit=50, prefix=None, flat=False):
        """List runs optionally filtered by state or name/run_id prefix."""
        summary_only = not flat
        if prefix:
            matched_total, docs = workspace_db.runs_by_prefix(
                prefix, state=state, limit=limit, summary_only=summary_only, research_dir=self.root)
        else:
            counts, (docs,) = workspace_db.run_overview(
                groups=({state} if state else None,), limit=limit, summary_only=summary_only, research_dir=self.root)
            matched_total = counts.get(state, 0) if state else sum(counts.values())
        return {
            "research_dir": str(self.root),
            "count": matched_total,
            "runs": [_run_summary(doc, flat=flat) for doc in docs],
        }

    def archive_stale_gates(
        self,
        *,
        older_than_days=7.0,
        states=None,
        dry_run=False,
        reason=None,
    ):
        """Archive untouched pre-describe gate runs older than *older_than_days* into ``ARCHIVED``."""
        from datetime import timedelta

        days = float(older_than_days)
        if not math.isfinite(days) or days < 0:
            raise CliError("INVALID_INPUT", "--archive-stale-days must be a finite number >= 0",
                           "pass e.g. `--archive-stale-days 7`")
        safe_default = ("GATE_TRIAGE", "GATE_PREFLIGHT_BLOCKED", "GATE_APPROVE_FULL")
        target_states = tuple(states) if states else safe_default
        forbidden = set(target_states) & (
            AUTO_STATES | {"GATE_CANCELLATION_UNVERIFIED", "GATE_DESCRIBE", "GATE_CONFIRM_SUBMIT", "SHELVED", "SUBMITTED"}
        )
        if forbidden:
            raise CliError("INVALID_INPUT", f"cannot bulk-archive active/protected states: {sorted(forbidden)}",
                           "only pre-describe GATE_* states with no unverified cancellation may be bulk-archived")
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
        with cache_store.file_lock(self.state_lock_path):
            res = workspace_db.archive_stale_runs(
                cutoff_iso=cutoff,
                states=target_states,
                reason=reason or f"stale_gate_older_than_{days:g}d",
                dry_run=dry_run,
                research_dir=self.root,
            )
        return {"research_dir": str(self.root), "older_than_days": days, **res}

    def inspect_run(self, run_id, *, arm_label=None):
        """Return firewall-filtered evidence for one run and record test access."""
        return self.read_run_view(self.load_run_raw(run_id), tool="inspect", arm_label=arm_label)

    def read_run_view(self, doc, *, tool, arm_label=None):
        """Build a run view for an explicit inspection or targeted wait."""
        view = public_run_view(doc, arm_label=arm_label, research_dir=self.root)
        if view["test_view_open"] and doc.get("track") != "SPC":
            research_paths.log_view(tool, "test", _view_alpha_ids(doc, arm_label),
                                    note=doc["run_id"], research_dir=self.root)
        return view

    def act(self, run_id, action, params=None):
        """Apply a validated model decision at a GATE_* state and advance to the next state."""
        params = dict(params or {})
        with cache_store.file_lock(self.state_lock_path):
            doc = self.load_run_raw(run_id)
            state = doc.get("state")
            if action == "request-labs" and state in labs.REQUEST_STATES:
                _transition_to_labs(doc, state, params, self.root)
                return public_run_view(doc, research_dir=self.root)

            if state == "GATE_PREFLIGHT_BLOCKED":
                if action == "retry-preflight":
                    doc["unchanged_defers"] = 0
                    doc.pop("preflight_catalog_attempts", None)
                    doc["stalled"] = False
                    doc["preflight_block"] = None
                    doc["next_wake_at"] = None
                    doc["state"] = "AUTO_PREFLIGHT"
                elif action == "drop":
                    doc["drop_reason"] = params.get("reason")
                    doc["state"] = "DROPPED"
                else:
                    raise CliError("INVALID_INPUT", f"action {action!r} invalid in {state}",
                                   f"use `retry-preflight`, `request-labs`, or `drop` on run {run_id}")

            elif state == "GATE_TRIAGE":
                if action == "hydrate-pnl":
                    selected = _select_triage_arms(doc, params, research_dir=self.root)
                    doc["selected_arms"] = selected
                    doc["next_wake_at"] = None
                    doc["state"] = "AUTO_HYDRATE_PNL"
                elif action == "drop":
                    _archive_with_verdict(doc, params, self.root)
                else:
                    raise CliError("INVALID_INPUT", f"action {action!r} invalid in {state}",
                                   f"use `hydrate-pnl`, `request-labs`, or `drop` on run {run_id}")

            elif state == "GATE_APPROVE_FULL":
                if action == "approve-full":
                    approved = _freeze_full_selection(doc, params, self.runs_dir, self.root)
                    doc["approved_arms"] = approved
                    doc["selection_frozen"] = True
                    doc["next_wake_at"] = None
                    doc["state"] = "AUTO_FULL_VALIDATE"
                elif action == "back-to-triage":
                    doc["state"] = "GATE_TRIAGE"
                elif action == "drop":
                    _archive_with_verdict(doc, params, self.root)
                else:
                    raise CliError("INVALID_INPUT", f"action {action!r} invalid in {state}",
                                   f"use `approve-full`, `request-labs`, `back-to-triage`, or `drop` on run {run_id}")

            elif state == "GATE_LABS":
                if action == "drop":
                    _archive_with_verdict(doc, params, self.root)
                else:
                    ticket_id = doc.get("labs_ticket_id")
                    raise CliError("INVALID_INPUT", f"action {action!r} invalid in {state}",
                                   f"resolve with `research_cli.py labs resolve {ticket_id} --summary \"...\"` or drop the run")

            elif state == "GATE_DESCRIBE":
                if action == "describe":
                    if not doc.get("full_alpha_id") or not doc.get("selection_frozen") or not doc.get("selection_id"):
                        raise CliError("INVALID_INPUT", "candidate lacks frozen FULL validation evidence",
                                       "drop the run or propose a new evaluation with a verified train selection")
                    name = (params.get("name") or "").strip()
                    category = params.get("category")
                    tags = parse_tags(params.get("tags"))
                    description = params.get("description")
                    problems = buffer_cmd.validate_seed(name, category, tags, description)
                    if problems:
                        raise CliError(
                            "INVALID_INPUT",
                            "invalid candidate metadata: " + "; ".join(problems),
                            "use official Power Pool headings `Idea:`, `Rationale for data used:`, "
                            "`Rationale for operators used:` with `- ` bullets and >=100 chars",
                            details={"problems": problems},
                        )
                    doc["candidate_metadata"] = {
                        "name": name,
                        "category": category,
                        "tags": tags,
                        "description": description.strip(),
                    }
                    doc["next_wake_at"] = None
                    doc["state"] = "AUTO_BUFFER"
                elif action == "drop":
                    _archive_with_verdict(doc, params, self.root)
                else:
                    raise CliError("INVALID_INPUT", f"action {action!r} invalid in {state}",
                                   f"use `describe --name ... --category ... --tags ... --description ...` or `drop` on run {run_id}")

            elif state == "GATE_CONFIRM_SUBMIT":
                if action == "hold":
                    doc["state"] = "SHELVED"
                else:
                    raise CliError("INVALID_INPUT", f"action {action!r} invalid in {state}",
                                   f"use `alpha submit {doc.get('full_alpha_id') or 'ALPHA_ID'}` or `act {run_id} hold`")

            else:
                raise CliError("INVALID_INPUT", f"run {run_id} is in state {state} and does not accept gate actions",
                               f"inspect allowed actions via `research_cli.py inspect {run_id}`")

            self.save_run(doc, from_state=state, trigger=f"act:{action}", detail=params.get("reason"))
            if action == "approve-full":
                research_paths.log_view("approve-full", "test", _view_alpha_ids(doc),
                                        note=run_id, research_dir=self.root)
            return public_run_view(doc, research_dir=self.root)

    def cancel(self, run_id, *, reason=None):
        """Cancel a run, scheduling platform simulation cancellation if live tasks exist."""
        with cache_store.file_lock(self.state_lock_path):
            doc = self.load_run_raw(run_id)
            state = doc.get("state")
            if state in TERMINAL_STATES:
                return public_run_view(doc, research_dir=self.root)
            if state == "AUTO_SUBMITTING" and (doc.get("submit_attempt") or {}).get("post_attempted"):
                raise CliError("INVALID_INPUT", "submission has already entered platform reconciliation",
                               "inspect this run for the platform submission outcome")
            doc["cancel_reason"] = reason
            doc["next_wake_at"] = None
            # A worker may be between sending a request and persisting its receipt.
            cancel_states = {"AUTO_QUICK_SIM", "AUTO_FULL_VALIDATE", "AUTO_CANCELLING", "GATE_CANCELLATION_UNVERIFIED"}
            doc["state"] = "AUTO_CANCELLING" if state in cancel_states or _has_live_simulation(doc) else "CANCELLED"
            self.save_run(doc, from_state=state, trigger="cancel", detail=reason)
            return public_run_view(doc, research_dir=self.root)

    def migrate_workspace(self, *, dry_run=False):
        """Import legacy v3 ``backlog/`` and ``backlog-results/`` state into v4 ``runs/``."""
        inbox = self.root / "backlog"
        results = self.root / "backlog-results"
        migrated = []
        skipped = []
        seen_batches = set()

        with cache_store.file_lock(self.state_lock_path):
            known_fp = set(workspace_db.list_request_fingerprints(research_dir=self.root))
            known_fp.update(
                doc["request_fingerprint"]
                for _, doc in workspace_db.legacy_run_documents(self.runs_dir)
                if doc.get("request_fingerprint")
            )
            batch_files = sorted(results.glob("*-batch.json")) if results.is_dir() else []
            for batch_path in batch_files:
                seen_batches.add(batch_path.name)
                raw, err = cache_store.load_json(batch_path)
                if err or not isinstance(raw, dict):
                    skipped.append({"path": str(batch_path), "reason": err or "invalid"})
                    continue
                fp = raw.get("request_fingerprint")
                if fp and fp in known_fp:
                    skipped.append({"path": str(batch_path), "reason": "already_migrated"})
                    continue
                arms = raw.get("arms") or []
                records = raw.get("records") or []
                rows = raw.get("rows") or []
                complete = bool(raw.get("complete"))
                has_full = any(((r.get("settings") or {}).get("simulationMode") or "").upper() == "FULL" for r in records)
                exec_summary = raw.get("execution") or {}
                if has_full:
                    target_state = "ARCHIVED"
                elif not complete:
                    target_state = "AUTO_QUICK_SIM" if (exec_summary.get("accepted") or exec_summary.get("not_submitted")) else "FAILED"
                elif any(type(r.get("train_sharpe")) in (int, float) for r in rows):
                    target_state = "GATE_TRIAGE"
                else:
                    target_state = "FAILED"

                stem = batch_path.name.removesuffix("-batch.json")
                run_id = _allocate_run_id(self.runs_dir, f"migrated-{stem}", research_dir=self.root)
                now = _utc_now()
                doc = {
                    "version": 4,
                    "run_id": run_id,
                    "name": raw.get("name") or stem,
                    "track": raw.get("track") or "REGULAR",
                    "design": raw.get("design") or {"mode": "explore"},
                    "state": target_state,
                    "selection_frozen": False,
                    "request_fingerprint": fp or hashlib.sha256(str(batch_path).encode()).hexdigest(),
                    "idea": raw.get("idea"),
                    "mechanism": raw.get("mechanism"),
                    "migrated_from": str(batch_path),
                    "created_at": now,
                    "updated_at": now,
                    "next_wake_at": None,
                    "unchanged_defers": 0,
                    "stalled": False,
                    "arms": arms,
                    "records": records,
                    "rows": rows,
                    "execution": exec_summary,
                }
                if has_full:
                    doc["migration_note"] = "Archived legacy FULL results without a verified frozen train selection."
                if not dry_run:
                    self.save_run(doc, trigger="migrate-workspace", detail={"source": str(batch_path)})
                known_fp.add(doc["request_fingerprint"])
                migrated.append({"run_id": run_id, "state": target_state, "source": str(batch_path)})

            if inbox.is_dir():
                for spec_path in sorted(inbox.glob("*.json")):
                    stem = spec_path.stem
                    if f"{stem}-batch.json" in seen_batches:
                        continue
                    spec_doc, err = cache_store.load_json(spec_path)
                    if err or not isinstance(spec_doc, dict):
                        skipped.append({"path": str(spec_path), "reason": err or "invalid"})
                        continue
                    try:
                        track = research_route.normalize_route(spec_doc)["track"]
                        if track == "SPC":
                            skipped.append({"path": str(spec_path), "reason": "propose this SPC spec separately"})
                            continue
                        view = self._propose_unlocked(spec_doc, source_path=spec_path, track=track) if not dry_run else {
                            "run_id": f"dry-run-{stem}", "state": "AUTO_PREFLIGHT"
                        }
                        migrated.append({"run_id": view["run_id"], "state": view["state"], "source": str(spec_path)})
                    except (CliError, ValueError) as exc:
                        skipped.append({"path": str(spec_path), "reason": str(exc)})

            archive_root = self.root / "legacy-v3-archive"
            archived_to = None
            if not dry_run:
                moved_any = False
                for legacy_name in ("backlog", "backlog-results", "backlog-claimed", "backlog-consumed"):
                    src_dir = self.root / legacy_name
                    if src_dir.exists():
                        archive_root.mkdir(parents=True, exist_ok=True)
                        dest = archive_root / legacy_name
                        if dest.exists():
                            dest = archive_root / f"{legacy_name}-{uuid.uuid4().hex[:8]}"
                        shutil.move(str(src_dir), str(dest))
                        moved_any = True
                if moved_any:
                    archived_to = str(archive_root)

        pnl_res = pnl_store.migrate_legacy_pnl_dir(
            self.root / "pnl",
            archive_dir=archive_root / "pnl-json",
            dry_run=dry_run,
        )
        catalog_res = ml.migrate_legacy_datafield_cache(
            self.root / "cache" / "metadata", archive_dir=archive_root / "datafields-json", dry_run=dry_run,
        )
        slot_dir = self.root / "simulation-slots"
        slots_migrated = 0
        if slot_dir.is_dir():
            for spath in sorted(slot_dir.glob("*.json")):
                if spath.name.startswith("."):
                    continue
                sraw, serr = cache_store.load_json(spath)
                if not serr and isinstance(sraw, dict) and sraw.get("account_fingerprint"):
                    archive_path = archive_root / "simulation-slots-json" / spath.name
                    if dry_run or simulation_slots.import_legacy_journal(
                        spath, research_dir=self.root, archive_path=archive_path,
                    ):
                        slots_migrated += 1

        if not dry_run and (pnl_res.get("migrated") or catalog_res.get("migrated") or slots_migrated):
            archived_to = str(archive_root)

        return {
            "dry_run": bool(dry_run),
            "migrated": migrated,
            "skipped": skipped,
            "pnl_json_migrated": pnl_res.get("migrated", 0),
            "slots_json_migrated": slots_migrated,
            "datafields_json_migrated": catalog_res.get("migrated", 0),
            "datafields_json_skipped": catalog_res.get("skipped", 0),
            "archived_to": archived_to,
        }


def _view_alpha_ids(doc, arm_label=None):
    alpha_ids = [row.get("alpha_id") for row in doc.get("approved_arms") or []
                 if arm_label is None or row.get("label") == arm_label]
    if alpha_ids and doc.get("full_alpha_id"):
        alpha_ids.append(doc["full_alpha_id"])
    return list(dict.fromkeys(alpha_ids))


def _has_live_simulation(doc):
    terminal = alpha_registry.FINISHED_STATUSES | simulation_slots.TERMINAL_FAILURE_STATUSES | {"FAILED"}
    return any(
        (rec.get("progress_url") or rec.get("multi_parent_url")) and
        str(rec.get("status") or "").upper() not in terminal
        for rec in (doc.get("records") or []) + (doc.get("full_records") or [])
    )


def _select_triage_arms(doc, params, *, research_dir=None):
    rows = doc.get("rows") or []
    arms_by_label = {arm["label"]: arm for arm in (doc.get("arms") or []) if "label" in arm}
    explicit = params.get("arms")
    if explicit:
        wanted = [label.strip() for label in (explicit if isinstance(explicit, list) else str(explicit).split(",")) if label.strip()]
        row_map = {row.get("label"): row for row in rows}
        selected = []
        for label in wanted:
            row = row_map.get(label)
            if row is None or not row.get("alpha_id"):
                raise CliError("INVALID_INPUT", f"arm {label!r} is missing or lacks a completed alpha_id",
                               f"inspect completed arms with `research_cli.py inspect {doc['run_id']}`")
            if row.get("role") == "diagnostic" or (arms_by_label.get(label) or {}).get("design") == "control":
                raise CliError("INVALID_INPUT", f"arm {label!r} is diagnostic/control and cannot enter FULL confirmation",
                               "select non-diagnostic candidate arms for `hydrate-pnl`")
            selected.append({"label": label, "alpha_id": row["alpha_id"],
                             "train_sharpe": row.get("train_sharpe"), "train_fitness": row.get("train_fitness")})
        return selected

    top_n = int(params.get("top") or 3)
    bm_ctx = None
    try:
        bm_ctx = book_marginal.load_book_context(research_dir, include_pnl_panel=False)
    except Exception:
        bm_ctx = None

    eligible = []
    for row in rows:
        label = row.get("label")
        arm = arms_by_label.get(label) or {}
        if row.get("role") == "diagnostic" or arm.get("design") == "control":
            continue
        sharpe, fitness = row.get("train_sharpe"), row.get("train_fitness")
        if row.get("alpha_id") and type(sharpe) in (int, float) and type(fitness) in (int, float) and sharpe > 0 and fitness > 0:
            dv = sharpe
            if bm_ctx is not None:
                try:
                    sett = arm.get("settings") or {}
                    lc_flat = local_corr.compact_summary(row.get("local_corr")) or {}
                    dv = book_marginal.score_postsim_candidate(
                        {
                            "region": sett.get("region"),
                            "delay": sett.get("delay", 1),
                            "train_sharpe": sharpe,
                            "train_fitness": fitness,
                            "train_turnover": row.get("train_turnover"),
                            "train_margin": row.get("train_margin"),
                            **lc_flat,
                        },
                        ctx=bm_ctx,
                    )["delta_v_book"]
                except Exception:
                    dv = sharpe
            eligible.append({
                "label": label,
                "alpha_id": row["alpha_id"],
                "train_sharpe": sharpe,
                "train_fitness": fitness,
                "train_delta_v_book": dv,
            })
    eligible.sort(key=lambda item: (-item.get("train_delta_v_book", item["train_sharpe"]), -item["train_sharpe"], str(item["label"])))
    if not eligible:
        raise CliError("INVALID_INPUT", "no positive-train candidate arms available to hydrate",
                       f"drop this run with `research_cli.py act {doc['run_id']} drop --verdict falsified`")
    return eligible[:max(1, top_n)]


def _freeze_full_selection(doc, params, runs_dir, root):
    selected = doc.get("selected_arms") or []
    if not selected:
        raise CliError("INVALID_INPUT", "no hydrated arms available to freeze for FULL confirmation",
                       "run `hydrate-pnl` at GATE_TRIAGE before `approve-full`")
    hydration = (doc.get("hydration") or {}).get("by_label") or {}
    passing = [item for item in selected if (hydration.get(item["label"]) or {}).get("gate_pass") is True
               and hydration[item["label"]].get("alpha_id") == item.get("alpha_id")]
    explicit = params.get("arms")
    if explicit:
        labels = explicit if isinstance(explicit, list) else str(explicit).split(",")
        wanted = [label.strip() for label in labels if isinstance(label, str) and label.strip()]
        if len(wanted) != 1:
            raise CliError("INVALID_INPUT", "FULL approval requires exactly one arm",
                           "pass `approve-full --arms LABEL` with one arm that passed hydration")
        passing = [item for item in passing if item["label"] == wanted[0]]
    if not passing:
        raise CliError("INVALID_INPUT", "no requested arm passed the train-only PnL gate",
                       "inspect hydration evidence, hydrate another arm, or drop this run")
    if not explicit and len(passing) > 1:
        row_by_label = {r.get("label"): r for r in (doc.get("rows") or []) if isinstance(r, dict)}
        arms_map = {arm["label"]: arm for arm in (doc.get("arms") or []) if "label" in arm}
        try:
            bm_ctx = book_marginal.load_book_context(root, include_pnl_panel=False)
            def _approve_rank_key(item):
                lbl = item["label"]
                r = row_by_label.get(lbl) or {}
                sett = (arms_map.get(lbl) or {}).get("settings") or {}
                lc_flat = local_corr.compact_summary((hydration.get(lbl) or {}).get("local_corr") or r.get("local_corr")) or {}
                dv = book_marginal.score_postsim_candidate(
                    {
                        "region": sett.get("region"),
                        "delay": sett.get("delay", 1),
                        "train_sharpe": item.get("train_sharpe"),
                        "train_fitness": item.get("train_fitness"),
                        "train_turnover": r.get("train_turnover"),
                        "train_margin": r.get("train_margin"),
                        **lc_flat,
                    },
                    ctx=bm_ctx,
                )["delta_v_book"]
                return (-dv, -(item.get("train_sharpe") or 0.0), str(lbl))
            passing = sorted(passing, key=_approve_rank_key)
        except Exception:
            pass
    chosen = passing[:1]

    arms_by_label = {arm["label"]: arm for arm in (doc.get("arms") or []) if "label" in arm}
    freeze_rows = []
    for item in chosen:
        arm = arms_by_label.get(item["label"]) or {}
        freeze_rows.append({
            "alpha_id": item["alpha_id"],
            "label": item["label"],
            "role": arm.get("role"),
            "expression": arm.get("expression"),
            "settings": arm.get("settings"),
            "train_sharpe": item.get("train_sharpe"),
            "train_fitness": item.get("train_fitness"),
        })

    sel_path = runs_dir / f"{doc['run_id']}-selection.json"
    if sel_path.exists():
        sel_path = runs_dir / f"{doc['run_id']}-selection-{uuid.uuid4().hex[:6]}.json"
    manifest = selection.freeze(
        sel_path,
        source="triage",
        rows=freeze_rows,
        criteria={"min_train_sharpe": 1.0, "mode": "state_machine_gate"},
        inputs={"run_id": doc["run_id"], "research_dir": str(root),
                "registry_path": str(Path(root) / "alpha-registry.jsonl")},
        window={"train_only": True},
    )
    doc["selection_id"] = manifest["selection_id"]
    doc["selection_path"] = str(sel_path)
    return chosen


def _archive_with_verdict(doc, params, root):
    import mechanism_identity

    verdict = (params.get("verdict") or "rejected").strip().lower()
    if verdict not in _DROP_VERDICTS:
        raise CliError("INVALID_INPUT", f"verdict must be one of {sorted(_DROP_VERDICTS)}, got {verdict!r}",
                       "pass --verdict rejected, falsified, or no_go")
    reason = params.get("reason")
    doc["drop_reason"] = reason
    doc["drop_verdict"] = verdict
    registry_path = str(Path(root) / "alpha-registry.jsonl")
    alpha_ids = []
    with alpha_registry.append_batch(registry_path) as (latest, append):
        for row in doc.get("rows") or []:
            alpha_id = row.get("alpha_id")
            if alpha_id:
                alpha_ids.append(alpha_id)
            entry = latest.get(alpha_id) if alpha_id else None
            if entry is not None:
                append(alpha_registry.relabel(entry, verdict=verdict, note=reason))
    if verdict in {"falsified", "no_go"}:
        setg = doc.get("settings") if isinstance(doc.get("settings"), dict) else {}
        reg = str(setg.get("region") or "")
        univ = str(setg.get("universe") or "")
        delay = int(setg.get("delay", -1)) if setg.get("delay") is not None else -1
        recorded_beliefs = []
        for arm in doc.get("arms") or []:
            if not isinstance(arm, dict) or arm.get("design") == "control":
                continue
            expr = arm.get("expression") or ""
            lang = (arm.get("settings") or {}).get("language") or setg.get("language")
            skel_h = mechanism_identity.skeleton_hash(expr, lang) or ""
            skel_s = mechanism_identity.skeleton_of(expr, lang)
            ds = str(arm.get("dataset") or params.get("dataset") or "").strip().lower()
            fam = str(arm.get("family") or doc.get("family") or "").strip() or None
            if ds or skel_h or fam:
                bel = workspace_db.upsert_belief(
                    region=reg,
                    universe=univ,
                    delay=delay,
                    dataset_id=ds,
                    skeleton_hash=skel_h,
                    skeleton_sample=skel_s,
                    family=fam,
                    verdict=verdict,
                    reason=reason or doc.get("idea"),
                    evidence_run_ids=[doc["run_id"]],
                    evidence_alpha_ids=alpha_ids,
                    reopen_when=params.get("reopen_when") if isinstance(params.get("reopen_when"), dict) else None,
                    research_dir=root,
                )
                recorded_beliefs.append(bel["belief_id"])
        if recorded_beliefs:
            doc["recorded_belief_ids"] = list(dict.fromkeys(recorded_beliefs))
    doc["state"] = "ARCHIVED"


def _transition_to_labs(doc, from_state, params, root):
    (region, universe, delay), fields = labs.select_request_scope(doc.get("arms") or [], params.get("fields"))
    ticket = labs.build_ticket({
        "trigger_rule": params.get("trigger") or "anomaly",
        "region": region,
        "universe": universe,
        "delay": delay,
        "dataset": params.get("dataset"),
        "fields": fields,
        "questions": params.get("question"),
        "expected_metrics": params.get("expect"),
        "branches": params.get("branch"),
        "source_run_id": doc["run_id"],
    })
    doc.update(labs_ticket_id=ticket["ticket_id"], pre_labs_state=from_state, labs_resolution=None,
               next_wake_at=None, state="GATE_LABS", updated_at=_utc_now())
    workspace_db.insert_labs_ticket(ticket, run=doc, from_state=from_state, research_dir=root)


def _read_latest_quota_snapshot(root):
    observation = workspace_db.latest_quota_snapshot(research_dir=root, legacy_dir=Path(root) / "simulation-slots")
    return simulation_slots.quota_view(observation, shared=observation is not None)
