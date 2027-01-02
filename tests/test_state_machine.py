"""Offline tests for the v4 4-gate persistent state machine and workers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from pathlib import Path
import sqlite3
from threading import Event, Thread
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import requests

import alpha_registry
import cache_store
import expression_lint
import machine_lib as ml
import simulation_capabilities
import workspace_db
from research_app import alphas, buffer_cmd, exp_probe_spec, pnl_snapshot, sm_workers, state_machine, validation
from research_app.runtime import CliError

OFFICIAL_DESCRIPTION = (
    "Idea:\n- Cross-sectional rank of closing price captures short-term mean reversion.\n\n"
    "Rationale for data used:\n- close: split-adjusted daily close price.\n\n"
    "Rationale for operators used:\n- rank: normalizes values across the stock universe."
)


def _explore_spec():
    return {
        "name": "rev-explore",
        "track": "REGULAR",
        "design": "explore",
        "idea": "Short-term reversal rank test",
        "mechanism": "mean_reversion",
        "settings": {"simulationMode": "QUICK"},
        "arms": [
            {"label": "c1", "expression": "rank(close)", "idea": "Close rank control"},
            {"label": "d1", "expression": "rank(volume)", "role": "diagnostic", "idea": "Volume diagnostic"},
        ],
    }


def _dummy_session():
    s = SimpleNamespace(_brain_account_id="ACC_TEST", close=lambda: None)
    return s


def _make_recordsets():
    start = date(2020, 1, 1)
    days = [(start + timedelta(days=i)).isoformat() for i in range(30)]
    pnl_rows = [[d, 100.0 + (i % 5) * 15.0] for i, d in enumerate(days)]
    to_rows = [[d, 0.05] for d in days]
    return {
        "series": {
            "daily-pnl": {"schema": {"properties": [{"name": "date"}, {"name": "pnl"}]}, "records": pnl_rows},
            "turnover": {"schema": {"properties": [{"name": "date"}, {"name": "turnover"}]}, "records": to_rows},
        }
    }


def test_full_four_gate_happy_path_and_train_test_firewall(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    engine = state_machine.StateMachineEngine(tmp_path)
    proposed = engine.propose(_explore_spec())
    run_id = proposed["run_id"]
    assert proposed["state"] == "AUTO_PREFLIGHT"
    assert proposed["metrics_scope"] == "train"
    assert proposed["test_view_open"] is False

    acc = {"fingerprint": "fp-1", "quota": {"remaining": 200, "blocked": False}}
    quick_res = [
        {"index": 0, "label": "c1", "status": "COMPLETE", "alpha_id": "Q1", "submission_attempted": True,
         "metrics": {"sharpe": 2.4, "fitness": 1.6, "turnover": 0.15},
         "out_of_sample": {"train": {"sharpe": 2.5, "fitness": 1.7, "startDate": "2019-01-01"},
                           "test": {"sharpe": 9.9, "startDate": "2023-01-01"}}},
        {"index": 1, "label": "d1", "status": "COMPLETE", "alpha_id": "Q2", "submission_attempted": True,
         "metrics": {"sharpe": 1.1, "fitness": 0.8, "turnover": 0.2},
         "out_of_sample": {"train": {"sharpe": 1.2, "fitness": 0.9, "startDate": "2019-01-01"},
                           "test": {"sharpe": -5.0, "startDate": "2023-01-01"}}},
    ]
    full_res = [{"index": 0, "label": "c1", "status": "COMPLETE", "alpha_id": "F1", "submission_attempted": True}]
    full_payload = {
        "id": "F1",
        "status": "COMPLETE",
        "regular": {"code": "rank(close)", "description": OFFICIAL_DESCRIPTION},
        "settings": {"region": "USA", "universe": "TOP3000", "simulationMode": "FULL"},
        "is": {"sharpe": 2.3, "fitness": 1.6, "turnover": 0.15, "bookSize": 20000000},
        "train": {"sharpe": 2.5, "fitness": 1.7, "turnover": 0.14},
        "test": {"sharpe": 1.4, "fitness": 1.0, "turnover": 0.16},
    }
    checks_ok = {
        "alpha_id": "F1",
        "complete": True,
        "self_correlation": {"result": "PASS", "value": 0.35},
        "checks": {"LOW_SHARPE": {"result": "PASS", "value": 2.3, "limit": 1.58},
                   "SELF_CORRELATION": {"result": "PASS", "value": 0.35, "limit": 0.7}},
    }

    days_pnl = {f"2020-01-{i + 1:02d}": 10.0 + (i % 3) for i in range(25)}

    from brain_core import alphas as core_alphas

    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=acc), \
            mock.patch.object(validation, "_preflight_lint", return_value={"ok": True}), \
            mock.patch.object(ml, "simulate_alphas", side_effect=[quick_res, full_res]), \
            mock.patch.object(core_alphas, "fetch_daily_pnl", return_value=days_pnl), \
            mock.patch.object(pnl_snapshot, "yearly_train_batch", return_value=[{"state": "pass"}]), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=[
                full_payload,
                {**full_payload, "regular": {"code": "rank(close)", "description": OFFICIAL_DESCRIPTION}},
            ]), \
            mock.patch.object(ml, "fetch_alpha_checks", return_value=checks_ok), \
            mock.patch.object(ml, "fetch_self_correlation", return_value={"records": []}), \
            mock.patch.object(ml, "fetch_alpha_recordsets", return_value=_make_recordsets()), \
            mock.patch.object(ml, "set_alpha_metadata", return_value=full_payload), \
            mock.patch.object(ml, "submit_alpha", return_value={"submitted": True, "submission": "CONFIRMED", "date_submitted": "2026-11-27T00:00:00Z"}):

        # AUTO_PREFLIGHT -> AUTO_QUICK_SIM -> GATE_TRIAGE
        d1 = sm_workers.advance_run_once(engine, run_id, _dummy_session)
        assert d1["state"] == "AUTO_QUICK_SIM"
        d2 = sm_workers.advance_run_once(engine, run_id, _dummy_session)
        assert d2["state"] == "GATE_TRIAGE"

        # Protocol Train/Test firewall holds before freeze.
        view_pre = engine.inspect_run(run_id)
        assert view_pre["metrics_scope"] == "train"
        assert view_pre["test_view_open"] is False
        assert "validation" not in view_pre
        assert "full_alpha_id" not in view_pre
        assert "full_alpha_id" not in engine.list_runs(state="GATE_TRIAGE")["runs"][0]
        assert all("test" not in row and "out_of_sample" not in row for row in view_pre["rows"])
        assert len(alpha_registry.load_entries(str(tmp_path / "alpha-registry.jsonl"))) == 2

        # Gate 1: Reject hydrating diagnostic arm; then hydrate candidate arm.
        with pytest.raises(CliError) as bad_diag:
            engine.act(run_id, "hydrate-pnl", {"arms": ["d1"]})
        assert bad_diag.value.code == "INVALID_INPUT"

        g1 = engine.act(run_id, "hydrate-pnl", {"arms": ["c1"]})
        assert g1["state"] == "AUTO_HYDRATE_PNL"
        d3 = sm_workers.advance_run_once(engine, run_id, _dummy_session)
        assert d3["state"] == "GATE_APPROVE_FULL"
        assert engine.inspect_run(run_id)["test_view_open"] is False

        # Gate 2: Approve FULL (freezes selection manifest & opens test view) -> AUTO_FULL_VALIDATE -> GATE_DESCRIBE
        g2 = engine.act(run_id, "approve-full")
        assert g2["state"] == "AUTO_FULL_VALIDATE"
        assert g2["selection_frozen"] is True
        assert Path(g2["selection_path"]).is_file()

        d4 = sm_workers.advance_run_once(engine, run_id, _dummy_session)
        assert d4["state"] == "GATE_DESCRIBE"
        view_post = engine.inspect_run(run_id)
        assert view_post["test_view_open"] is True
        assert view_post["metrics_scope"] == "train+test"
        assert view_post["full_alpha_id"] == d4["full_alpha_id"]
        assert view_post["full_simulation_status"] == d4["full_records"][0]["status"]
        assert engine.list_runs(state="GATE_DESCRIBE")["runs"][0]["full_alpha_id"] == d4["full_alpha_id"]
        assert view_post["validation"]["test_sharpe"] == 1.4
        assert len(view_post["cost_audit"]["scenarios"]) == 3
        views = workspace_db.list_view_logs(tmp_path / "views.jsonl")
        assert [event["tool"] for event in views] == ["approve-full", "inspect"]

        # Gate 3: Reject short prose; accept official Power Pool template -> AUTO_BUFFER -> GATE_CONFIRM_SUBMIT
        with pytest.raises(CliError) as bad_meta:
            engine.act(run_id, "describe", {"name": "s", "category": "PRICE_VOLUME", "tags": ["rev"], "description": "too short"})
        assert bad_meta.value.code == "INVALID_INPUT"

        g3 = engine.act(run_id, "describe", {
            "name": "RevRank_v1",
            "category": "PRICE_VOLUME",
            "tags": ["reversion"],
            "description": OFFICIAL_DESCRIPTION,
        })
        assert g3["state"] == "AUTO_BUFFER"
        d5 = sm_workers.advance_run_once(engine, run_id, _dummy_session)
        assert d5["state"] == "GATE_CONFIRM_SUBMIT"
        assert "F1" in buffer_cmd.read_seeds(str(tmp_path / buffer_cmd.SEEDS_FILENAME))
        assert len(workspace_db.list_shelf_events(str(tmp_path / buffer_cmd.BUFFER_FILENAME))) == 1
        plan = buffer_cmd.cmd_shelf_plan(SimpleNamespace(), None)["submission_plan"]
        assert plan["selected"] == ["F1"] and plan["weight"] == 2.5

        # Gate 4 advertises the single alpha-ID entry point.
        with pytest.raises(CliError) as old_command:
            engine.act(run_id, "submit", {"yes": True})
        assert "alpha submit F1" in old_command.value.hint

        args = SimpleNamespace(alpha_id="F1", yes=True, max_wait=0)
        live = {"complete": True, "checks": {name: {"result": "PASS"}
                                             for name in alphas.SUBMISSION_CHECKS}}
        active = {**full_payload, "status": "ACTIVE", "dateSubmitted": "2026-11-27T01:02:03Z"}
        with mock.patch.object(alphas, "with_session", lambda _args, work: work(_dummy_session())), \
                mock.patch.object(ml, "agent_submit_allowed", return_value=True), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=[full_payload, active]), \
                mock.patch.object(ml, "fetch_alpha_checks", return_value=live):
            submitted = alphas.cmd_alpha_submit(args, None)
        assert submitted["status"] == "ACTIVE"
        assert engine.load_run_raw(run_id)["state"] == "COMPLETED"
        empty = buffer_cmd.cmd_shelf_plan(SimpleNamespace(), None)["submission_plan"]
        assert empty["selected"] == [] and empty["weight"] == 0


def test_run_pages_filter_before_limiting_and_refresh_between_reads(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    for rid, name, state in [("a", "Desk_%A", "GATE_TRIAGE"), ("b", "Desk_%B", "GATE_TRIAGE"),
                             ("c", "desk_%C", "GATE_TRIAGE"), ("Desk_%D", "other", "AUTO_PREFLIGHT"),
                             ("e", "DeskXYZ", "GATE_TRIAGE")]:
        workspace_db.upsert_run({"run_id": rid, "name": name, "state": state,
                                 "updated_at": "2026-10-01"}, research_dir=tmp_path)
    page = engine.list_runs(prefix="Desk_%", state="GATE_TRIAGE", limit=1)
    assert page["count"] == 2
    assert [row["run_id"] for row in page["runs"]] == ["a"]
    assert engine.list_runs(prefix="Desk_%", limit=1)["count"] == 3
    assert engine.inbox(gate="GATE_TRIAGE", limit=1)["actionable_total"] == 4
    workspace_db.upsert_run({"run_id": "a", "name": "Desk_%A", "state": "COMPLETED"}, research_dir=tmp_path)
    assert engine.list_runs(prefix="Desk_%", state="GATE_TRIAGE")["count"] == 1
    assert engine.inbox(gate="GATE_TRIAGE", limit=1)["actionable_total"] == 3


def _approve_fixture(engine, run_id):
    doc = engine.load_run_raw(run_id)
    doc.update(
        state="GATE_APPROVE_FULL",
        selected_arms=[{"label": "c1", "alpha_id": "Q1"}],
        hydration={"by_label": {"c1": {"alpha_id": "Q1", "gate_pass": True}}},
    )
    engine.save_run(doc)
    engine.act(run_id, "approve-full")


@pytest.mark.parametrize("waits_for_cooldown", [False, True])
def test_waiting_for_dispatch_does_not_mark_queued_quick_run_stalled(tmp_path, monkeypatch, waits_for_cooldown):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    engine = state_machine.StateMachineEngine(tmp_path)
    engine.update_config({"max_unchanged_defers": 3})
    run_id = engine.propose(_explore_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc.update(state="AUTO_QUICK_SIM", unchanged_defers=3, stalled=True)
    doc["progress_hash"] = sm_workers.progress_hash(doc)
    engine.save_run(doc)
    retry_at = time.time() + 30

    def simulate(*args, initial_records, scheduling_report, **kwargs):
        if waits_for_cooldown:
            scheduling_report["submission_retry_at"] = retry_at
        else:
            scheduling_report["shared_slots"] = {"available": 0}
        return initial_records

    monkeypatch.setattr(ml, "simulate_alphas", simulate)
    after = sm_workers.advance_run_once(engine, run_id, _dummy_session)

    assert after["state"] == "AUTO_QUICK_SIM"
    assert after["execution"]["not_submitted"] == 2
    assert after["unchanged_defers"] == 0
    assert after["stalled"] is False
    if waits_for_cooldown:
        assert after["next_wake_at"] == retry_at
    else:
        assert time.time() < after["next_wake_at"] < retry_at


def test_unattributed_quick_results_use_the_observed_expression(tmp_path, monkeypatch):
    registry = str(tmp_path / "alpha-registry.jsonl")
    settings = ml.resolve_settings({"simulationMode": "QUICK"})
    receipts = [{"child_id": "Child1", "alpha_id": "Recovered1"},
                {"child_id": "Child2", "alpha_id": "Recovered1"},
                {"child_id": "Child3", "alpha_id": "WrongScope"}]
    doc = {"run_id": "run1", "records": [{"multi_unattributed_children": receipts}]}

    def get_alpha(_session, alpha_id, **_kwargs):
        actual = {**settings, "region": "EUR"} if alpha_id == "WrongScope" else settings
        return {"id": alpha_id, "regular": {"code": "rank(vwap)"}, "settings": actual,
                "is": {"sharpe": 1.2, "fitness": 1.1}}

    fetch = mock.Mock(side_effect=get_alpha)
    monkeypatch.setattr(ml, "fetch_alpha_metrics", fetch)
    entries, waiting = sm_workers._unattributed_quick_entries(doc, object(), settings, registry)
    assert not waiting
    assert fetch.call_count == 2
    assert len(entries) == 1
    entry = entries[0]
    assert entry["alpha_id"] == "Recovered1"
    assert entry["expression"] == "rank(vwap)"
    assert entry["extra"]["native_recovery"]["requested_arm_attribution"] == "unassigned"
    assert "alpha_id" not in doc["records"][0]


def test_quota_floor_pauses_quick_sim_but_not_full_validate(tmp_path, monkeypatch):
    import simulation_slots

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    engine = state_machine.StateMachineEngine(tmp_path)
    engine.update_config({"quota_floor": 10})
    proposed = engine.propose(_explore_spec())
    run_id = proposed["run_id"]

    # Force into AUTO_QUICK_SIM
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_QUICK_SIM"
    engine.save_run(doc)

    low_quota_acc = {"fingerprint": "fp-1"}
    simulation_slots.observe_quota(low_quota_acc, {
        "x-ratelimit-limit": "200",
        "x-ratelimit-remaining": "10",
        "x-ratelimit-reset": "3600",
    })
    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=low_quota_acc), \
            mock.patch.object(ml, "simulate_alphas", side_effect=AssertionError("quota floor must pause quick sim")):
        after_q = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    assert after_q["state"] == "AUTO_QUICK_SIM"
    quota = simulation_slots.quota_snapshot(low_quota_acc)
    assert after_q["next_wake_at"] == quota["reset_at"]
    assert engine.inspect_run(run_id)["next_wake_times"] == quota["reset_times"]
    assert after_q["last_error"]["code"] == "QUOTA_FLOOR"
    assert "state=observed" in after_q["last_error"]["message"]
    assert after_q["last_error"]["reset_times"] == quota["reset_times"]

    # AUTO_FULL_VALIDATE ignores soft quota_floor unless blocked=True.
    _approve_fixture(engine, run_id)

    full_res = [{"index": 0, "label": "c1", "status": "COMPLETE", "alpha_id": "F1", "submission_attempted": True}]
    full_payload = {
        "id": "F1", "status": "COMPLETE", "regular": {"code": "rank(close)", "description": OFFICIAL_DESCRIPTION},
        "settings": {"region": "USA", "universe": "TOP3000", "simulationMode": "FULL"},
        "is": {"sharpe": 2.0, "fitness": 1.3}, "train": {"sharpe": 2.0}, "test": {"sharpe": 1.2},
    }
    checks_ok = {"alpha_id": "F1", "complete": True, "self_correlation": {"result": "PASS", "value": 0.2},
                 "checks": {"LOW_SHARPE": {"result": "PASS"}}}
    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=low_quota_acc), \
            mock.patch.object(ml, "simulate_alphas", return_value=full_res) as sim_mock, \
            mock.patch.object(ml, "fetch_alpha_metrics", return_value=full_payload), \
            mock.patch.object(ml, "fetch_alpha_checks", return_value=checks_ok), \
            mock.patch.object(ml, "fetch_self_correlation", return_value={"records": []}), \
            mock.patch.object(ml, "fetch_alpha_recordsets", return_value={}):
        after_f = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    sim_mock.assert_called_once()
    assert after_f["state"] == "GATE_DESCRIBE"


@pytest.mark.parametrize("reset_header", [None, "999999"])
def test_quota_floor_allows_one_dispatch_after_eastern_midnight(tmp_path, monkeypatch, reset_header):
    import simulation_slots

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    engine = state_machine.StateMachineEngine(tmp_path)
    engine.update_config({"quota_floor": 8})
    run_id = engine.propose(_explore_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc.update(state="AUTO_QUICK_SIM", last_error={"code": "RATE_LIMITED", "message": "old floor deferral"})
    engine.save_run(doc)

    account = {"fingerprint": "fp-1"}
    headers = {"x-ratelimit-limit": "200", "x-ratelimit-remaining": "5"}
    if reset_header is not None:
        headers["x-ratelimit-reset"] = reset_header
    with mock.patch.object(simulation_slots.time, "time", return_value=time.time() - 2 * 86400):
        simulation_slots.observe_quota(account, headers)
    quota = simulation_slots.quota_snapshot(account)
    assert (quota["state"], quota["remaining"]) == ("reset_due", None)

    accepted = [
        {"status": "PENDING", "submission_attempted": True, "progress_url": "https://api.worldquantbrain.com/simulations/accepted"}
        for _ in doc["records"]
    ]
    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=account), \
            mock.patch.object(ml, "simulate_alphas", return_value=accepted) as simulate:
        after = sm_workers.advance_run_once(engine, run_id, _dummy_session)

    simulate.assert_called_once()
    assert simulate.call_args.kwargs["single_dispatch"] is True
    assert after["execution"]["accepted"] == len(accepted)
    assert after["execution"]["not_submitted"] == 0
    assert after["last_error"] is None


def test_three_unchanged_defers_trips_preflight_blocked_and_recovers(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    engine.update_config({"max_unchanged_defers": 3})
    run_id = engine.propose(_explore_spec())["run_id"]

    with mock.patch.object(simulation_capabilities, "account_provenance", side_effect=ml.BrainError("transient")):
        for _ in range(4):
            doc = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    assert doc["state"] == "GATE_PREFLIGHT_BLOCKED"
    assert doc["preflight_block"]["defers"] >= 3

    recovered = engine.act(run_id, "retry-preflight")
    assert recovered["state"] == "AUTO_PREFLIGHT"
    assert recovered["unchanged_defers"] == 0
    assert recovered["preflight_block"] is None


@pytest.mark.parametrize("source", ["lint_rate_limit", "admission_budget"])
def test_preflight_resumes_after_temporary_field_evidence_failure(tmp_path, monkeypatch, source):
    engine = state_machine.StateMachineEngine(tmp_path)
    spec = _explore_spec()
    retry_at = time.time() + 90
    if source == "admission_budget":
        spec["arms"] = [
            {"label": f"arm-{i}", "idea": "Track a separately measured field",
             "expression": f"rank(field{i})" if i < 8 else f"ts_mean(field{i},10)"}
            for i in range(16)
        ]
        admission = {"ok": False, "diversity": {"state": "unknown"},
                     "field_evidence": [{"required_fields": {"budget_deferred_ids": ["field15"]}}]}
        monkeypatch.setattr(sm_workers.batch_admission, "build_admission",
                            mock.Mock(side_effect=[admission, {"ok": True}]))
        lint = mock.Mock()
    else:
        lint = mock.Mock(side_effect=[
            validation.FieldEvidenceRefreshError(
                "RATE_LIMITED", "field evidence is waiting", "",
                details={"field_catalog": {"catalogs": [{"error": "RATE_LIMITED", "retry_at": retry_at}]}}),
            None,
        ])
    monkeypatch.setattr(validation, "_preflight_lint", lint)
    monkeypatch.setattr(exp_probe_spec, "_novelty_gate", lambda *_args, **_kwargs: [])
    run_id = engine.propose(spec)["run_id"]

    deferred = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    assert deferred["state"] == "AUTO_PREFLIGHT"
    assert deferred["next_wake_at"] > time.time()
    assert deferred.get("preflight_block") is None
    assert deferred["execution"]["accepted"] == 0
    if source == "lint_rate_limit":
        assert deferred["next_wake_at"] == retry_at
        assert deferred["last_error"]["code"] == "RATE_LIMITED"
    else:
        lint.assert_not_called()

    ready = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    assert ready["state"] == "AUTO_QUICK_SIM"
    assert ready["preflight_complete"] and ready["last_error"] is None
    assert "preflight_catalog_attempts" not in ready


def test_catalog_preflight_blocks_after_three_scheduled_retries(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_explore_spec())["run_id"]
    details = {"errors": [{"code": "catalog_unverified", "catalog": "fields"}]}
    lint = mock.Mock(side_effect=validation.FieldEvidenceRefreshError(
        "SERVICE_ERROR", "required catalog metadata is unavailable", "retry preflight", details=details))
    monkeypatch.setattr(validation, "_preflight_lint", lint)
    monkeypatch.setattr(exp_probe_spec, "_novelty_gate", lambda *_args, **_kwargs: [])
    simulate = mock.Mock()
    monkeypatch.setattr(ml, "simulate_alphas", simulate)

    for failures in range(1, 4):
        before = time.time()
        pending = sm_workers.advance_run_once(engine, run_id, _dummy_session)
        assert pending["state"] == "AUTO_PREFLIGHT"
        assert pending["preflight_catalog_attempts"] == failures
        assert pending["next_wake_at"] >= before + 30

    blocked = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    assert blocked["state"] == "GATE_PREFLIGHT_BLOCKED"
    assert blocked["preflight_block"]["reason"] == "catalog_unverified"
    assert blocked["preflight_block"]["retries"] == 3
    assert blocked["preflight_block"]["details"] == details
    assert blocked["next_wake_at"] is None
    assert lint.call_count == 4
    simulate.assert_not_called()
    engine.act(run_id, "retry-preflight")
    assert "preflight_catalog_attempts" not in engine.load_run_raw(run_id)


@pytest.mark.parametrize("batch_error", [False, True])
def test_multi_preflight_isolates_only_arm_local_lint_errors(tmp_path, monkeypatch, batch_error):
    engine = state_machine.StateMachineEngine(tmp_path)
    engine.update_config({"multi_size": 10})
    spec = _explore_spec()
    spec["arms"].insert(1, {"label": "invalid", "expression": "hump(ts_backfill(close, 63), 0.02)"})
    spec["arms"][2]["expression"] = "hump(rank(volume), hump=0.02)"
    run_id = engine.propose(spec)["run_id"]
    monkeypatch.setattr(exp_probe_spec, "_novelty_gate", lambda *_args, **_kwargs: [])

    def lint(_session, pairs, _settings, _args, **_kwargs):
        report = expression_lint.lint_all(pairs)
        if batch_error:
            report["errors"].append({"code": "unsupported_setting", "message": "scope not available"})
        raise CliError("INVALID_INPUT", "preflight failed", "fix the reported errors", details=report)

    monkeypatch.setattr(validation, "_preflight_lint", lint)
    doc = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    if batch_error:
        assert doc["state"] == "GATE_PREFLIGHT_BLOCKED"
        assert all(arm["status"] == "QUEUED" for arm in doc["records"])
        return
    assert doc["state"] == "AUTO_QUICK_SIM"
    assert [arm["status"] for arm in doc["records"]] == ["QUEUED", "ERROR", "QUEUED"]
    assert doc["rows"][1]["evaluation_status"] == "preflight_rejected"
    assert "hump=0.02" in doc["rows"][1]["error"]
    assert doc["execution"] == {"total": 3, "not_submitted": 2, "accepted": 0, "finished": 0, "terminal": 1}


@pytest.mark.parametrize("delay", [None, 90])
def test_full_self_correlation_pending_keeps_checks_and_releases_lane(tmp_path, monkeypatch, delay):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_explore_spec())["run_id"]
    _approve_fixture(engine, run_id)
    result = [{"index": 0, "label": "c1", "status": "COMPLETE", "alpha_id": "F1",
               "submission_attempted": True}]
    checks = {"complete": True, "checks": {"SELF_CORRELATION": {"result": "PENDING"}}}
    pending = ml.CorrelationPending("self-correlation is pending")
    pending.retry_after = delay
    monkeypatch.setattr(ml, "simulate_alphas", mock.Mock(return_value=result))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", mock.Mock(return_value={"id": "F1"}))
    monkeypatch.setattr(ml, "fetch_alpha_checks", mock.Mock(return_value=checks))
    monkeypatch.setattr(ml, "fetch_self_correlation", mock.Mock(side_effect=pending))
    recordsets = mock.Mock()
    monkeypatch.setattr(ml, "fetch_alpha_recordsets", recordsets)

    before = time.time()
    doc = sm_workers.advance_run_once(engine, run_id, _dummy_session)

    assert doc["state"] == "AUTO_FULL_VALIDATE" and doc["full_alpha_id"] == "F1"
    assert doc["full_checks"] == checks
    assert doc["last_error"]["code"] == "CORRELATION_PENDING"
    assert doc["next_wake_at"] >= before + (delay or 60)
    recordsets.assert_not_called()


@pytest.mark.parametrize("multi", [False, True])
def test_inspect_explains_resource_failure_and_keeps_platform_message(multi):
    message = "Your simulation probably took too much resource"
    arm = {"label": "a1", "expression": "rank(ts_mean(close,63) / volume)"}
    row = {"label": "a1", "error": message, "status": "ERROR"}
    record = dict(row, multi_failure_evidence=None)
    if multi:
        record.update(error="multi-simulation child failed",
                      multi_failure_evidence=[{"message": message, "status": "ERROR", "http_status": 200}])
    view = state_machine.public_run_view({"run_id": "test", "state": "FAILED", "arms": [arm],
                                          "rows": [row], "records": [record]})
    diagnostic = view["rows"][0]["diagnostic"]
    assert "资源超限" in diagnostic["message"]
    assert "2 个不同字段和 3 次算子" in diagnostic["message"]
    assert "research_cli.py lint --offline --expr" in diagnostic["hint"]
    assert "缩短时间窗" in diagnostic["hint"]
    assert diagnostic["details"]["platform_message"] == message
    if multi:
        assert diagnostic["details"]["platform_receipts"][0]["http_status"] == 200
        record["multi_failure_attribution"] = "unattributed"
        view = state_machine.public_run_view({"run_id": "test", "state": "FAILED", "arms": [arm],
                                              "rows": [row], "records": [record]})
        assert "回执无法确认是否对应此臂" in view["rows"][0]["diagnostic"]["message"]


@pytest.mark.parametrize("case", ["fail_check", "self_corr", "negative_test_sharpe", "pp_budget"])
def test_validation_auto_rejects_failing_candidates(tmp_path, case):
    engine = state_machine.StateMachineEngine(tmp_path)
    spec = _explore_spec()
    if case == "pp_budget":
        spec["track"] = "POWER_POOL"
        spec["arms"] = [{"label": "c1", "expression": "rank(a) + rank(b) + rank(c) + rank(d)", "idea": "4 fields"}]
    run_id = engine.propose(spec)["run_id"]

    _approve_fixture(engine, run_id)

    full_res = [{"index": 0, "label": "c1", "status": "COMPLETE", "alpha_id": "F1", "submission_attempted": True}]
    test_sharpe = -0.2 if case == "negative_test_sharpe" else 1.5
    full_payload = {
        "id": "F1", "status": "COMPLETE", "regular": {"code": spec["arms"][0]["expression"]},
        "settings": {"region": "USA", "universe": "TOP3000", "simulationMode": "FULL"},
        "is": {"sharpe": 2.0, "fitness": 0.63 if case == "fail_check" else 1.5},
        "train": {"sharpe": 2.1}, "test": {"sharpe": test_sharpe},
    }
    checks = {"LOW_SHARPE": {"result": "PASS"}}
    if case == "fail_check":
        checks["LOW_FITNESS"] = {"result": "FAIL", "value": 0.63, "limit": 1.0}
    sc_payload = {"records": [["X", "X", 0, 0, 0, 0.85, 1.5]]} if case == "self_corr" else {"records": []}
    acc = {"fingerprint": "fp-1", "quota": {"remaining": 50, "blocked": False}}

    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=acc), \
            mock.patch.object(ml, "simulate_alphas", return_value=full_res), \
            mock.patch.object(ml, "fetch_alpha_metrics", return_value=full_payload), \
            mock.patch.object(ml, "fetch_alpha_checks", return_value={"alpha_id": "F1", "complete": case != "fail_check", "checks": checks}), \
            mock.patch.object(ml, "fetch_self_correlation", return_value=sc_payload) as correlation, \
            mock.patch.object(ml, "fetch_alpha_recordsets", return_value={}) as recordsets:
        after = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    assert after["state"] == "REJECTED_AT_VALIDATION"
    if case == "fail_check":
        assert after["validation"]["failed_checks"] == ["LOW_FITNESS"]
        correlation.assert_not_called()
        recordsets.assert_not_called()


def test_uncertain_submit_reconciles_without_reposting(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_explore_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc.update({"state": "AUTO_SUBMITTING", "full_alpha_id": "F1", "selection_frozen": True})
    engine.save_run(doc)

    with mock.patch.object(ml, "submit_alpha") as post:
        pending = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    assert pending["state"] == "GATE_CONFIRM_SUBMIT"
    post.assert_not_called()

    doc = engine.load_run_raw(run_id)
    doc.update(state="AUTO_SUBMITTING", submit_attempt={"state": "UNCERTAIN", "post_attempted": True})
    engine.save_run(doc)

    # Reconcile readback finds ACTIVE + dateSubmitted without ever calling submit_alpha again.
    with mock.patch.object(ml, "submit_alpha", side_effect=AssertionError("must never double-POST")), \
            mock.patch.object(ml, "fetch_alpha_metrics", return_value={"id": "F1", "status": "ACTIVE", "dateSubmitted": "2026-11-27T01:02:03Z"}):
        done = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    assert done["state"] == "COMPLETED"
    assert done["submit_attempt"]["state"] == "CONFIRMED"

    # Separate run: read_alpha_submission_status -> rejected
    run2 = engine.propose({**_explore_spec(), "name": "uncertain-reject", "arms": [{"label": "c1", "expression": "rank(open)", "idea": "x"}]})["run_id"]
    d2 = engine.load_run_raw(run2)
    d2.update({"state": "AUTO_SUBMITTING", "full_alpha_id": "F2", "submit_attempt": {"state": "UNCERTAIN", "post_attempted": True}})
    engine.save_run(d2)
    with mock.patch.object(ml, "submit_alpha", side_effect=AssertionError("must never double-POST")), \
            mock.patch.object(ml, "fetch_alpha_metrics", return_value={"id": "F2", "status": "UNSUBMITTED"}), \
            mock.patch.object(ml, "read_alpha_submission_status", return_value={"state": "rejected", "failed_checks": ["LOW_FITNESS"]}):
        rej = sm_workers.advance_run_once(engine, run2, _dummy_session)
    assert rej["state"] == "REJECTED_AT_SUBMIT"


def test_reconcile_orphan_slots_harvests_completed_alpha(tmp_path, monkeypatch):
    import simulation_slots

    engine = state_machine.StateMachineEngine(tmp_path)
    account = {"fingerprint": "fp-orphan"}
    journal_path, _lock_path = simulation_slots._paths(account["fingerprint"], tmp_path)
    simulation_slots._save({
        "version": 1,
        "account_fingerprint": account["fingerprint"],
        "reservations": {
            "slot-1": {
                "state": "accepted",
                "progress_url": "https://api.worldquantbrain.com/simulations/orphan1",
                "created_at": 1.0,
            }
        },
    }, research_dir=tmp_path)
    assert not Path(journal_path).exists()
    other = {"fingerprint": "fp-other"}
    other_journal, _ = simulation_slots._paths(other["fingerprint"], tmp_path)
    simulation_slots._save({
        "version": 1,
        "account_fingerprint": other["fingerprint"],
        "reservations": {"slot-2": {"state": "accepted", "progress_url":
                                     "https://api.worldquantbrain.com/simulations/other1"}},
    }, research_dir=tmp_path)
    alpha_payload = {
        "id": "ORPHAN1",
        "status": "COMPLETE",
        "regular": {"code": "rank(close)"},
        "settings": {"region": "USA", "universe": "TOP3000"},
        "is": {"sharpe": 2.0, "fitness": 1.4},
    }
    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=account), \
            mock.patch.object(ml, "_read_simulation_snapshot",
                              return_value=({"status": "COMPLETE", "alpha": "ORPHAN1"}, None)) as poll, \
            mock.patch.object(ml, "fetch_alpha_metrics", return_value=alpha_payload):
        res = sm_workers.reconcile_orphan_slots(engine, _dummy_session, max_age_min=0.0)
    poll.assert_called_once_with(mock.ANY, "https://api.worldquantbrain.com/simulations/orphan1", "orphan1", deadline=mock.ANY)
    assert res["harvested"] == ["ORPHAN1"]
    entries = alpha_registry.load_entries(str(tmp_path / "alpha-registry.jsonl"))
    assert [e["alpha_id"] for e in entries] == ["ORPHAN1"]
    assert "slot-2" in simulation_slots._load(other_journal, other["fingerprint"], research_dir=tmp_path)["reservations"]


def test_reconcile_orphan_slots_cancels_stalled_retry_after_sim(tmp_path):
    import simulation_slots

    engine = state_machine.StateMachineEngine(tmp_path)
    account = {"fingerprint": "fp-stalled"}
    journal_path, _ = simulation_slots._paths(account["fingerprint"], tmp_path)
    url = "https://api.worldquantbrain.com/simulations/stalled1"
    simulation_slots._save({
        "version": 1,
        "account_fingerprint": account["fingerprint"],
        "reservations": {
            "slot-stuck": {
                "state": "accepted",
                "progress_url": url,
                "created_at": 1.0,
                "last_progress": 0.1,
                "last_progress_at": 1.0,
            }
        },
    }, research_dir=tmp_path)

    deleted_urls = []

    class _DeleteSession:
        def delete(self, target_url, timeout=15):
            deleted_urls.append(target_url)
            return mock.Mock(status_code=200)

    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=account), \
            mock.patch.object(ml, "_read_simulation_snapshot",
                              return_value=({"id": "stalled1", "progress": 0.1}, 2.5)):
        res = sm_workers.reconcile_orphan_slots(engine, _DeleteSession, max_age_min=45.0)
    assert deleted_urls == [url]
    assert [r["id"] for r in res["released"]] == ["slot-stuck"]
    assert simulation_slots._load(journal_path, account["fingerprint"], research_dir=tmp_path)["reservations"] == {}


def test_reconcile_orphan_slots_uses_existing_alpha_ids_without_load_entries(tmp_path):
    from contextlib import contextmanager
    import sqlite3
    import simulation_slots

    engine = state_machine.StateMachineEngine(tmp_path)
    reg_path = tmp_path / "alpha-registry.jsonl"
    alpha_registry.record_entry({
        "key": "KNOWN1",
        "alpha_id": "KNOWN1",
        "status": "COMPLETE",
        "expression": "rank(close)",
    }, path=str(reg_path))

    account = {"fingerprint": "fp-known"}
    released = [{"alpha": "KNOWN1"}, {"alpha": "NEW1"}]
    alpha_payload = {
        "id": "NEW1",
        "status": "COMPLETE",
        "regular": {"code": "rank(volume)"},
        "settings": {"region": "USA", "universe": "TOP3000"},
        "is": {"sharpe": 1.5, "fitness": 1.1},
    }

    with mock.patch.object(simulation_slots, "has_slot_reservations", return_value=True), \
            mock.patch.object(simulation_capabilities, "account_provenance", return_value=account), \
            mock.patch.object(simulation_slots, "reconcile_orphans", return_value={"released": released}), \
            mock.patch.object(ml, "fetch_alpha_metrics", return_value=alpha_payload) as fetch_mock, \
            mock.patch.object(alpha_registry, "load_entries", side_effect=AssertionError("full scan")):
        res_indexed = sm_workers.reconcile_orphan_slots(engine, _dummy_session, max_age_min=0.0)

    assert res_indexed["harvested"] == ["NEW1"]
    fetch_mock.assert_called_once_with(mock.ANY, "NEW1", deadline=mock.ANY)

    # Verify fallback when indexed_registry raises sqlite3.Error sees both KNOWN1 and NEW1.
    @contextmanager
    def _broken_index(*_a, **_kw):
        raise sqlite3.OperationalError("boom")
        yield  # pragma: no cover

    with mock.patch.object(simulation_slots, "has_slot_reservations", return_value=True), \
            mock.patch.object(simulation_capabilities, "account_provenance", return_value=account), \
            mock.patch.object(simulation_slots, "reconcile_orphans", return_value={"released": released}), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=AssertionError("already known")), \
            mock.patch.object(alpha_registry, "indexed_registry", _broken_index):
        res_fallback = sm_workers.reconcile_orphan_slots(engine, _dummy_session, max_age_min=0.0)

    assert res_fallback["harvested"] == []


def test_reconcile_orphan_slots_parallel_polls_batches_registry_writes_and_skips_deferred(tmp_path):
    import threading
    import simulation_slots

    engine = state_machine.StateMachineEngine(tmp_path)
    account = {"fingerprint": "fp-parallel-orphan"}
    simulation_slots._save({
        "version": 1,
        "account_fingerprint": account["fingerprint"],
        "reservations": {
            f"slot-{i}": {
                "state": "accepted",
                "progress_url": f"https://api.worldquantbrain.com/simulations/orphan{i}",
                "created_at": 1.0,
            }
            for i in range(3)
        },
    }, research_dir=tmp_path)

    poll_barrier = threading.Barrier(3, timeout=5.0)

    def fake_poll(_session, _target, sim_id, deadline=None):
        assert deadline is not None
        poll_barrier.wait()
        idx = sim_id[-1]
        return ({"status": "COMPLETE", "alpha": f"ORPHAN{idx}"}, None)

    def fake_fetch(_session, alpha_id, deadline=None):
        assert deadline is not None
        if alpha_id == "ORPHAN2":
            return {"_deferred": True, "retry_after": 120.0}
        return {
            "id": alpha_id,
            "status": "COMPLETE",
            "regular": {"code": f"rank({alpha_id.lower()})"},
            "settings": {"region": "USA", "universe": "TOP3000"},
            "is": {"sharpe": 1.8, "fitness": 1.3},
        }

    batch_calls = []
    real_append_batch = alpha_registry.append_batch

    def tracked_batch(*a, **kw):
        batch_calls.append(1)
        return real_append_batch(*a, **kw)

    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=account), \
            mock.patch.object(ml, "_read_simulation_snapshot", side_effect=fake_poll), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_fetch), \
            mock.patch.object(alpha_registry, "append_batch", side_effect=tracked_batch):
        res = sm_workers.reconcile_orphan_slots(engine, _dummy_session, max_age_min=0.0)

    assert res["harvested"] == ["ORPHAN0", "ORPHAN1"]
    assert len(batch_calls) == 1
    entries = alpha_registry.load_entries(str(tmp_path / "alpha-registry.jsonl"))
    assert [e["alpha_id"] for e in entries] == ["ORPHAN0", "ORPHAN1"]


def test_slot_migration_preserves_newer_sqlite_journal(tmp_path):
    import simulation_slots

    path, _ = simulation_slots._paths("fp-migration", tmp_path)
    legacy = {"version": 1, "account_fingerprint": "fp-migration",
              "reservations": {"old": {"state": "accepted"}}}
    cache_store.write_json_atomic(path, legacy)
    assert simulation_slots._load(path, "fp-migration", research_dir=tmp_path) == legacy

    current = {**legacy, "reservations": {"current": {"state": "accepted"}}}
    simulation_slots._save(current, research_dir=tmp_path)
    assert Path(path).is_file()
    assert simulation_slots._load(path, "fp-migration", research_dir=tmp_path) == current
    archive = tmp_path / "archived-slots.json"
    assert simulation_slots.import_legacy_journal(path, research_dir=tmp_path, archive_path=archive)
    assert archive.is_file()
    assert simulation_slots._load(path, "fp-migration", research_dir=tmp_path) == current


def test_latest_quota_uses_legacy_accounts_until_migrated(tmp_path):
    import simulation_slots
    import workspace_db

    path, _ = simulation_slots._paths("current", tmp_path)
    current = {"version": 1, "account_fingerprint": "current", "reservations": {},
               "quota": {"observed_at": 10}}
    simulation_slots._save(current, research_dir=tmp_path)
    cache_store.write_json_atomic(path, {**current, "quota": {"observed_at": 30}})
    other_path, _ = simulation_slots._paths("legacy", tmp_path)
    cache_store.write_json_atomic(other_path, {**current, "account_fingerprint": "legacy",
                                               "quota": {"observed_at": 20}})
    assert workspace_db.latest_quota_snapshot(research_dir=tmp_path) == {"observed_at": 20}


def test_cancel_and_migrate_workspace(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_explore_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_QUICK_SIM"
    doc["records"][0].update({"status": "PENDING", "progress_url": "https://api.worldquantbrain.com/simulations/live1"})
    engine.save_run(doc)

    cancelling = engine.cancel(run_id, reason="superseded")
    assert cancelling["state"] == "AUTO_CANCELLING"
    with mock.patch.object(ml, "cancel_simulation", return_value={"state": "cancelled", "http_status": 204}) as cancel_mock:
        cancelled = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    cancel_mock.assert_called_once_with(mock.ANY, "https://api.worldquantbrain.com/simulations/live1", deadline=mock.ANY)
    assert cancelled["state"] == "CANCELLED"

    # Legacy workspace migration (--dry-run and live archive)
    backlog = tmp_path / "backlog"
    results = tmp_path / "backlog-results"
    backlog.mkdir()
    results.mkdir()
    (results / "old-batch.json").write_text(json.dumps({
        "name": "legacy-probe",
        "track": "REGULAR",
        "complete": True,
        "arms": [{"label": "a1", "expression": "rank(vwap)", "settings": {}}],
        "records": [{"label": "a1", "status": "COMPLETE", "alpha_id": "LEG1"}],
        "rows": [{"label": "a1", "alpha_id": "LEG1", "train_sharpe": 1.8}],
        "execution": {"total": 1, "accepted": 1, "finished": 1},
    }), encoding="utf-8")
    (backlog / "queued.json").write_text(json.dumps({
        "name": "legacy-queued",
        "idea": "Queued idea",
        "design": "explore",
        "arms": [{"label": "q1", "expression": "rank(high)"}],
    }), encoding="utf-8")

    dry = engine.migrate_workspace(dry_run=True)
    assert dry["dry_run"] is True
    assert len(dry["migrated"]) == 2
    assert backlog.exists() and results.exists()

    live = engine.migrate_workspace(dry_run=False)
    assert len(live["migrated"]) == 2
    assert not backlog.exists() and not results.exists()
    assert (tmp_path / "legacy-v3-archive").is_dir()


def test_platform_wait_does_not_block_cli_or_overwrite_cancel(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_explore_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_QUICK_SIM"
    engine.save_run(doc)
    started = Event()
    release = Event()
    url = "https://api.worldquantbrain.com/simulations/live1"

    def step(engine, doc, _session, _cfg):
        started.set()
        assert release.wait(timeout=45)
        doc["records"][0].update(progress_url=url, status="PENDING")
        sm_workers._persist_worker_progress(engine, doc, "AUTO_QUICK_SIM", ("records",))
        raise AssertionError("superseded step must exit before advancing")

    monkeypatch.setitem(sm_workers._HANDLERS, "AUTO_QUICK_SIM", step)
    with ThreadPoolExecutor(2) as workers:
        advance = workers.submit(sm_workers.advance_run_once, engine, run_id, _dummy_session)
        try:
            assert started.wait(timeout=12)
            assert workers.submit(engine.update_config, {"concurrency": 2}).result(timeout=12)["concurrency"] == 2
            proposed = workers.submit(engine.propose, {**_explore_spec(), "arms": [
                {"label": "other", "expression": "rank(open)"},
            ]}).result(timeout=12)
            assert proposed["state"] == "AUTO_PREFLIGHT"
            cancelled = workers.submit(engine.cancel, run_id).result(timeout=12)
            assert cancelled["state"] == "AUTO_CANCELLING"
        finally:
            release.set()
        assert advance.result(timeout=12)["records"][0]["progress_url"] == url
    pending = ml.RateLimited("wait before cancel", retry_after=60)
    with mock.patch.object(ml, "cancel_simulation", side_effect=pending):
        after = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    assert after["state"] == "AUTO_CANCELLING"
    assert after["next_wake_at"] > time.time() + 50
    assert after["last_error"]["code"] == "RATE_LIMITED"


def test_approval_rejects_failed_and_multiple_arms(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    spec = _explore_spec()
    spec["arms"][1].pop("role")
    run_id = engine.propose(spec)["run_id"]
    doc = engine.load_run_raw(run_id)
    doc.update(state="GATE_APPROVE_FULL", selected_arms=[
        {"label": "c1", "alpha_id": "Q1"}, {"label": "d1", "alpha_id": "Q2"},
    ], hydration={"by_label": {"c1": {"gate_pass": False}}})
    engine.save_run(doc)
    for params in ({}, {"arms": ["c1"]}, {"arms": ["c1", "d1"]}):
        with pytest.raises(CliError, match="passed|exactly one"):
            engine.act(run_id, "approve-full", params)
    assert not list(engine.runs_dir.glob("*-selection.json"))
    doc["hydration"]["by_label"]["d1"] = {"alpha_id": "Q2", "gate_pass": True}
    engine.save_run(doc)
    assert engine.act(run_id, "approve-full")["approved_arms"] == [{"label": "d1", "alpha_id": "Q2"}]


def test_drop_appends_ledger_verdict_without_discarding_simulation_evidence(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_explore_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc.update(state="GATE_APPROVE_FULL", rows=[{"label": "c1", "alpha_id": "Q1"}])
    engine.save_run(doc)
    registry = tmp_path / "alpha-registry.jsonl"
    original, _ = alpha_registry.record_entry(alpha_registry.build_entry({
        "alpha_id": "Q1",
        "expression": "rank(close)",
        "settings": {"region": "USA", "universe": "TOP3000"},
        "metrics": {"sharpe": 1.5},
        "checks": [{"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "FAIL"}],
    }), registry)

    decision = engine.act(run_id, "drop", {"verdict": "falsified", "reason": "Negative training year"})

    assert decision["state"] == "ARCHIVED"
    assert len(registry.read_text().splitlines()) == 2
    latest, = alpha_registry.load_entries(registry)
    assert latest["note"] == "Negative training year"
    assert latest["verdict"] == "falsified"
    assert latest["verdict_manual"] is True
    for key in ("expression", "settings", "metrics", "checks", "failing_checks"):
        assert latest[key] == original[key]


def test_propose_rejects_different_settings_without_writing_a_run(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    spec = _explore_spec()
    spec["arms"][1]["settings"] = {"decay": 17}
    with pytest.raises(CliError, match="share simulation settings"):
        engine.propose(spec)
    assert engine.list_runs()["count"] == 0


def test_propose_rejects_unrecordable_family_before_queueing(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    spec = _explore_spec()
    spec["arms"][1]["family"] = "analyst monitoring"
    with pytest.raises(CliError, match="unsupported ledger family") as error:
        engine.propose(spec)
    assert error.value.code == "INVALID_INPUT"
    assert engine.list_runs()["count"] == 0


def test_run_and_event_roll_back_together(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_explore_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_QUICK_SIM"
    with pytest.raises(TypeError):
        engine.save_run(doc, from_state="AUTO_PREFLIGHT", trigger="test", detail=object())
    assert engine.load_run_raw(run_id)["state"] == "AUTO_PREFLIGHT"
    with workspace_db.connect(tmp_path) as conn:
        assert [tuple(row) for row in conn.execute("SELECT to_state, trigger FROM run_events")] == [("AUTO_PREFLIGHT", "propose")]


def test_spc_runs_off_request_thread_without_a_platform_session(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    calls = []
    monkeypatch.setattr(sm_workers.spc_experiment, "experiment", lambda *args, **kw: calls.append(args) or {"ok": True})
    predictions = [{"company_name": "Apple Inc.", "ticker": "AAPL", "isin": "US0378331005",
                    "mic": "XNAS", "confidence_score": 0.82, "investment_horizon": 22,
                    "return_prediction": 0.045}]
    spec = {"track": "SPC", "name": "Offline test", "prompt": "Predict return",
            "sampleOutput": json.dumps(predictions), "modelFamily": "local",
            "weight": 1.0, "updateFrequency": "daily", "runs": ["model.json"]}
    proposed = engine.propose(spec, source_path=tmp_path / "spec.json")
    assert proposed["state"] == "AUTO_SPC"
    assert calls == []
    done = sm_workers.advance_run_once(engine, proposed["run_id"], lambda: pytest.fail("SPC is local"))
    assert done["state"] == "COMPLETED"
    assert len(calls) == 1


def test_dry_run_leaves_sqlite_absent_and_archives_unfrozen_legacy_full(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    existing = engine.runs_dir / "old.json"
    existing.write_text(json.dumps({"run_id": "old", "state": "COMPLETED"}), encoding="utf-8")
    results = tmp_path / "backlog-results"
    results.mkdir()
    (results / "full-batch.json").write_text(json.dumps({
        "complete": True, "records": [{"settings": {"simulationMode": "FULL"}, "alpha_id": "F1"}],
        "rows": [{"alpha_id": "F1", "metrics": {"sharpe": 2.0}}],
    }), encoding="utf-8")
    preview = engine.migrate_workspace(dry_run=True)
    assert preview["dry_run"] is True and preview["migrated"]
    assert not workspace_db.db_path(tmp_path).exists()
    migrated = engine.migrate_workspace()["migrated"][0]
    assert migrated["state"] == "ARCHIVED"
    assert engine.inspect_run(migrated["run_id"])["test_view_open"] is False
    assert existing.is_file()


def test_cancellation_recovers_accepted_url_from_slot_journal(tmp_path, monkeypatch):
    import simulation_slots

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_explore_spec())["run_id"]
    url = "https://api.worldquantbrain.com/simulations/accepted1"
    fingerprint = "account-test"
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_CANCELLING"
    doc["records"][0].update(status="UNKNOWN_SUBMISSION", slot_reservation={
        "workspace": simulation_slots._workspace(), "account_fingerprint": fingerprint, "id": "slot-1",
    })
    engine.save_run(doc)
    workspace_db.save_slot_journal(fingerprint, {"version": 1, "account_fingerprint": fingerprint,
        "reservations": {"slot-1": {"state": "accepted", "progress_url": url}}}, research_dir=tmp_path)
    with mock.patch.object(simulation_capabilities, "account_provenance", return_value={"fingerprint": fingerprint}), \
            mock.patch.object(ml, "cancel_simulation", return_value={"state": "cancelled"}) as cancel:
        cancelled = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    cancel.assert_called_once_with(mock.ANY, url, deadline=mock.ANY)
    assert cancelled["state"] == "CANCELLED"


def test_cancellation_without_a_location_leaves_auto_queue_without_claiming_cancel(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_explore_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_CANCELLING"
    doc["records"][0].update(status="UNKNOWN_SUBMISSION", submission_attempted=True)
    engine.save_run(doc)
    with mock.patch.object(ml, "cancel_simulation") as cancel:
        parked = sm_workers.advance_run_once(engine, run_id, _dummy_session)
    cancel.assert_not_called()
    assert parked["state"] == "GATE_CANCELLATION_UNVERIFIED"
    assert parked["last_error"]["code"] == "CANCELLATION_UNVERIFIED"
    assert parked["records"][0]["status"] == "UNKNOWN_SUBMISSION"
    assert parked["next_wake_at"] is None
    assert engine.cancel(run_id)["state"] == "AUTO_CANCELLING"


def test_keepalive_reads_do_not_block_on_active_write_tx(tmp_path):
    workspace_db.upsert_run(
        {"run_id": "run-seed", "name": "seed", "state": "AUTO_QUICK_SIM"},
        research_dir=tmp_path,
    )
    writer_ready = Event()
    release_writer = Event()
    writer_errors = []

    def _hold_write():
        try:
            with workspace_db.immediate_tx(tmp_path, durable=True) as conn:
                workspace_db._write_run(
                    conn,
                    {"run_id": "run-inflight", "name": "inflight", "state": "GATE_TRIAGE"},
                )
                writer_ready.set()
                assert release_writer.wait(timeout=5.0)
        except BaseException as exc:  # noqa: BLE001
            writer_errors.append(exc)
            writer_ready.set()

    with workspace_db.keepalive(tmp_path):
        writer = Thread(target=_hold_write, daemon=True)
        writer.start()
        assert writer_ready.wait(timeout=5.0)

        read_done = Event()
        read_result = {}

        def _concurrent_read():
            try:
                read_result["runs"] = workspace_db.runs_by_prefix("", research_dir=tmp_path)[1]
                read_result["overview"] = workspace_db.run_overview(
                    groups=[["AUTO_QUICK_SIM"], ["GATE_TRIAGE"]],
                    limit=10,
                    research_dir=tmp_path,
                )
            except BaseException as exc:  # noqa: BLE001
                read_result["error"] = exc
            finally:
                read_done.set()

        reader = Thread(target=_concurrent_read, daemon=True)
        reader.start()
        try:
            assert read_done.wait(timeout=2.0), "reader blocked behind active immediate_tx write"
        finally:
            release_writer.set()
            reader.join(timeout=5.0)
            writer.join(timeout=5.0)

    assert not writer_errors
    assert "error" not in read_result
    assert [doc["run_id"] for doc in read_result["runs"]] == ["run-seed"]
    counts, (auto_runs, gate_runs) = read_result["overview"]
    assert counts == {"AUTO_QUICK_SIM": 1}
    assert [doc["run_id"] for doc in auto_runs] == ["run-seed"]
    assert gate_runs == []


def test_keepalive_snapshot_and_durable_pragma_hygiene(tmp_path):
    def _sample_ticket(ticket_id):
        now = "2026-12-21T00:00:00+00:00"
        return {
            "ticket_id": ticket_id,
            "status": "OPEN",
            "trigger_rule": "distribution",
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "dataset": None,
            "fields": ["close"],
            "questions": ["Check updates?"],
            "expected_metrics": ["update_rate"],
            "branches": ["low -> indicator"],
            "notebook_snippet": "# snippet",
            "source_run_id": None,
            "resolution": None,
            "selected_branch": None,
            "created_at": now,
            "updated_at": now,
            "resolved_at": None,
        }

    with workspace_db.keepalive(tmp_path):
        # 1. Repeated run_overview() calls on reused pooled connections see fresh commits.
        counts_0, (pages_0,) = workspace_db.run_overview(groups=[["AUTO_PREFLIGHT"]], limit=10, research_dir=tmp_path)
        assert counts_0 == {}
        assert pages_0 == []

        workspace_db.upsert_run({"run_id": "r1", "state": "AUTO_PREFLIGHT"}, research_dir=tmp_path)
        counts_1, (pages_1,) = workspace_db.run_overview(groups=[["AUTO_PREFLIGHT"]], limit=10, research_dir=tmp_path)
        assert counts_1 == {"AUTO_PREFLIGHT": 1}
        assert [doc["run_id"] for doc in pages_1] == ["r1"]

        # 2. Repeated summarize_open_labs_tickets() calls see fresh commits.
        tcount_0, trows_0 = workspace_db.summarize_open_labs_tickets(limit=10, research_dir=tmp_path)
        assert (tcount_0, trows_0) == (0, [])

        workspace_db.insert_labs_ticket(_sample_ticket("T1"), research_dir=tmp_path)
        tcount_1, trows_1 = workspace_db.summarize_open_labs_tickets(limit=10, research_dir=tmp_path)
        assert tcount_1 == 1
        assert [row["ticket_id"] for row in trows_1] == ["T1"]

        # 3. Pool check-in rolls back any lingering explicit BEGIN on a checked-out connection.
        with workspace_db.connect(tmp_path) as conn:
            conn.execute("BEGIN")
            conn.execute("SELECT COUNT(*) FROM runs").fetchone()
            assert conn.in_transaction
        workspace_db.upsert_run({"run_id": "r2", "state": "AUTO_PREFLIGHT"}, research_dir=tmp_path)
        with workspace_db.connect(tmp_path) as conn:
            assert not conn.in_transaction
            assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2

        # 4. durable=True elevates PRAGMA synchronous=FULL only during that tx and restores NORMAL (1).
        with workspace_db.immediate_tx(tmp_path, durable=True) as conn:
            assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
            workspace_db._write_run(conn, {"run_id": "r3", "state": "AUTO_PREFLIGHT"})
        with workspace_db.immediate_tx(tmp_path, durable=False) as conn:
            assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1

        # Even if a durable=True tx fails and rolls back, synchronous is restored to NORMAL (1).
        with pytest.raises(RuntimeError, match="boom"):
            with workspace_db.immediate_tx(tmp_path, durable=True) as conn:
                assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
                raise RuntimeError("boom")
        with workspace_db.immediate_tx(tmp_path, durable=False) as conn:
            assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1


def test_keepalive_teardown_closes_pooled_handles_and_caps_pool_size(tmp_path):
    target = workspace_db.db_path(tmp_path)
    checked_out = []
    writer_handle = None

    with workspace_db.keepalive(tmp_path):
        pool = workspace_db._active_pool(target)
        assert pool is not None

        # Check out more connections than _READ_POOL_SIZE simultaneously.
        burst = workspace_db._READ_POOL_SIZE + 4
        ctxs = [workspace_db.connect(tmp_path) for _ in range(burst)]
        conns = [ctx.__enter__() for ctx in ctxs]
        checked_out.extend(conns)
        for ctx in ctxs:
            ctx.__exit__(None, None, None)

        # Cached idle pool is strictly bounded to _READ_POOL_SIZE.
        assert pool._readers.qsize() == workspace_db._READ_POOL_SIZE

        with workspace_db.immediate_tx(tmp_path) as wconn:
            writer_handle = wconn
            workspace_db._write_run(wconn, {"run_id": "r-pool", "state": "COMPLETED"})

    # Exiting keepalive detaches the pool and closes all pooled reader, writer, and keepalive handles.
    assert workspace_db._active_pool(target) is None
    for conn in checked_out:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError):
        writer_handle.execute("SELECT 1")


def test_connect_create_false_leaves_absent_db_uncreated(tmp_path):
    target = workspace_db.db_path(tmp_path)
    assert not target.exists()
    with workspace_db.connect(tmp_path, create=False) as conn:
        assert conn is None
    assert not target.exists()
    assert workspace_db.runs_by_prefix("", research_dir=tmp_path) == (0, [])
    assert workspace_db.run_overview(groups=[["AUTO_PREFLIGHT"]], limit=5, research_dir=tmp_path) == ({}, [[]])
    assert workspace_db.summarize_open_labs_tickets(limit=5, research_dir=tmp_path) == (0, [])
    assert not target.exists()


def test_migrate_workspace_uses_list_request_fingerprints_and_preserves_dedup(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    # Seed one run in workspace.db with fingerprint "fp-db".
    workspace_db.upsert_run(
        {
            "run_id": "existing-db-run",
            "name": "Existing DB",
            "state": "COMPLETED",
            "request_fingerprint": "fp-db",
            "created_at": "2026-12-01T00:00:00Z",
            "updated_at": "2026-12-01T00:00:00Z",
        },
        research_dir=tmp_path,
    )
    # Seed one legacy run JSON file on disk with fingerprint "fp-legacy".
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / "legacy-disk-run.json").write_text(
        json.dumps({
            "run_id": "legacy-disk-run",
            "name": "Legacy Disk",
            "state": "GATE_TRIAGE",
            "request_fingerprint": "fp-legacy",
            "created_at": "2026-12-01T00:01:00Z",
            "updated_at": "2026-12-01T00:01:00Z",
        }),
        encoding="utf-8",
    )

    results = tmp_path / "backlog-results"
    results.mkdir()
    for stem, fp in (
        ("dup-db", "fp-db"),
        ("dup-legacy", "fp-legacy"),
        ("fresh", "fp-new"),
    ):
        (results / f"{stem}-batch.json").write_text(
            json.dumps({
                "name": stem,
                "track": "REGULAR",
                "complete": True,
                "request_fingerprint": fp,
                "arms": [{"label": "a1", "expression": "rank(close)", "settings": {}}],
                "records": [{"label": "a1", "status": "COMPLETE", "alpha_id": f"A_{stem}"}],
                "rows": [{"label": "a1", "alpha_id": f"A_{stem}", "train_sharpe": 1.6}],
                "execution": {"total": 1, "accepted": 1, "finished": 1},
            }),
            encoding="utf-8",
        )

    fp_calls = []
    real_list_fps = workspace_db.list_request_fingerprints

    def spy_list_fps(*, research_dir=None):
        fp_calls.append(research_dir)
        return real_list_fps(research_dir=research_dir)

    def fail_full_run_scan(*args, **kwargs):
        raise AssertionError("migrate_workspace must not decode full run documents")

    monkeypatch.setattr(workspace_db, "list_request_fingerprints", spy_list_fps)
    monkeypatch.setattr(workspace_db, "_run_rows", fail_full_run_scan)
    monkeypatch.setattr(workspace_db, "runs_by_prefix", fail_full_run_scan)

    out = engine.migrate_workspace(dry_run=True)
    assert len(fp_calls) == 1
    assert len(out["migrated"]) == 1
    assert out["migrated"][0]["source"].endswith("fresh-batch.json")
    skipped_reasons = {Path(item["path"]).name: item["reason"] for item in out["skipped"]}
    assert skipped_reasons == {
        "dup-db-batch.json": "already_migrated",
        "dup-legacy-batch.json": "already_migrated",
    }


def _make_daily_pnl(days_count: int, *, start: date = date(2020, 1, 1), phase: float = 0.0) -> dict[str, float]:
    import math

    return {
        (start + timedelta(days=i)).isoformat(): round(math.sin((i + 1) * 0.17 + phase) * 100.0, 4)
        for i in range(days_count)
    }


def test_hydrate_pnl_preloads_local_corr_bundles_once_per_unique_key(tmp_path, monkeypatch):
    from research_app import local_corr

    local_corr.clear_caches()
    engine = state_machine.StateMachineEngine(tmp_path)
    reg_path = str(tmp_path / "alpha-registry.jsonl")
    pnl_dir = tmp_path / "pnl"
    pnl_dir.mkdir(parents=True, exist_ok=True)

    # Seed one ACTIVE book alpha so local_self correlation produces real non-empty scores.
    import pnl_store

    book_pnl = _make_daily_pnl(120, phase=0.0)
    pnl_store.write_pnl(pnl_dir, "BOOK_USA", book_pnl, {"complete": True, "points": len(book_pnl)})
    alpha_registry.record_entry({
        "key": "BOOK_USA",
        "alpha_id": "BOOK_USA",
        "status": "ACTIVE",
        "expression": "rank(close)",
        "settings": {"region": "USA", "universe": "TOP3000"},
    }, path=reg_path)

    arm_specs = [
        ("a1", "Q1", "USA", "2023-01-01", _make_daily_pnl(90, phase=0.1)),
        ("a2", "Q2", "USA", "2023-01-01", _make_daily_pnl(90, phase=0.2)),
        ("a3", "Q3", "usa", "2023-01-01", _make_daily_pnl(90, phase=0.3)),
        ("a4", "Q4", "EUR", "2023-01-01", _make_daily_pnl(90, phase=0.4)),
        ("a5", "Q5", "USA", "2024-01-01", _make_daily_pnl(90, phase=0.5)),
        ("short", "Q6", "ASI", "2025-01-01", _make_daily_pnl(30, phase=0.6)),
        ("empty", "Q7", "CHN", "2025-01-01", {}),
    ]
    for _label, aid, reg, test_start, _series in arm_specs:
        alpha_registry.record_entry({
            "key": aid,
            "alpha_id": aid,
            "status": "COMPLETE",
            "expression": "rank(volume)",
            "settings": {"region": reg, "universe": "TOP3000"},
            "out_of_sample": {
                "train": {"startDate": "2019-01-01"},
                "test": {"startDate": test_start},
            },
        }, path=reg_path)

    pnl_by_id = {aid: series for _, aid, _, _, series in arm_specs}
    doc = {
        "run_id": "run-hydrate-preload",
        "state": "AUTO_HYDRATE_PNL",
        "settings": {"region": "USA"},
        "selected_arms": [{"label": label, "alpha_id": aid} for label, aid, _, _, _ in arm_specs],
    }

    real_book = local_corr.load_book_bundle
    real_anchor = local_corr.load_anchor_bundle_cached
    real_meta = local_corr._read_active_book_meta
    book_calls = []
    anchor_calls = []
    meta_calls = []

    def spy_book(**kwargs):
        book_calls.append(kwargs.get("end_day"))
        return real_book(**kwargs)

    def spy_anchor(**kwargs):
        anchor_calls.append((kwargs.get("region"), kwargs.get("end_day")))
        return real_anchor(**kwargs)

    def spy_meta(rdir):
        meta_calls.append(rdir)
        return real_meta(rdir)

    monkeypatch.setattr(local_corr, "load_book_bundle", spy_book)
    monkeypatch.setattr(local_corr, "load_anchor_bundle_cached", spy_anchor)
    monkeypatch.setattr(local_corr, "_read_active_book_meta", spy_meta)
    monkeypatch.setattr(
        sm_workers.ml,
        "fetch_daily_pnls",
        lambda _s, ids, **_kw: {aid: pnl_by_id[aid] for aid in ids},
    )
    monkeypatch.setattr(
        pnl_snapshot,
        "yearly_train_batch",
        lambda rows, _pdir: [{"state": "pass"} for _ in rows],
    )

    sm_workers._step_hydrate_pnl(engine, doc, _dummy_session(), {})

    assert doc["state"] == "GATE_APPROVE_FULL"
    assert book_calls == ["2023-01-01", "2024-01-01"]
    assert len(meta_calls) == 2
    assert anchor_calls == [
        ("USA", "2023-01-01"),
        ("EUR", "2023-01-01"),
        ("USA", "2024-01-01"),
    ]

    by_label = doc["hydration"]["by_label"]
    assert "local_corr" not in by_label["short"]
    assert "local_corr" not in by_label["empty"]
    assert by_label["short"]["gate_pass"] is True
    assert by_label["empty"]["gate_pass"] is True

    # Verify preloaded scoring produces identical local_corr results to direct scoring.
    for label, aid, reg, test_start, series in arm_specs[:5]:
        expected = local_corr.score_pnl_local_corr(
            aid,
            series,
            region=reg,
            research_dir=tmp_path,
            pnl_dir=pnl_dir,
            end_day=test_start,
        )
        assert by_label[label]["local_corr"] == expected
        assert by_label[label]["local_corr"]["local_self"]["available"] is True


def test_hydrate_pnl_error_order_and_preload_failure_isolation(tmp_path, monkeypatch):
    from research_app import local_corr

    engine = state_machine.StateMachineEngine(tmp_path)
    reg_path = str(tmp_path / "alpha-registry.jsonl")
    for aid in ("E1", "E2"):
        alpha_registry.record_entry({
            "key": aid,
            "alpha_id": aid,
            "status": "COMPLETE",
            "expression": "rank(close)",
            "settings": {"region": "USA"},
            "out_of_sample": {
                "train": {"startDate": "2019-01-01"},
                "test": {"startDate": "2023-01-01"},
            },
        }, path=reg_path)

    # Case 1: Fetch errors are processed before any bundle preloading, keeping exact raise order.
    doc_err = {
        "run_id": "run-hydrate-err",
        "state": "AUTO_HYDRATE_PNL",
        "settings": {"region": "USA"},
        "selected_arms": [{"label": "a1", "alpha_id": "E1"}, {"label": "a2", "alpha_id": "E2"}],
    }

    def fake_fetch_errors(_s, _ids, *, errors=None, **_kw):
        errors["E1"] = ml.BrainError("bad alpha")
        errors["E2"] = ml.RateLimited("slow down", retry_after=10)
        return {}

    book_mock = mock.Mock()
    anchor_mock = mock.Mock()
    monkeypatch.setattr(sm_workers.ml, "fetch_daily_pnls", fake_fetch_errors)
    monkeypatch.setattr(local_corr, "load_book_bundle", book_mock)
    monkeypatch.setattr(local_corr, "load_anchor_bundle_cached", anchor_mock)

    with pytest.raises(ml.RateLimited, match="slow down"):
        sm_workers._step_hydrate_pnl(engine, doc_err, _dummy_session(), {})
    book_mock.assert_not_called()
    anchor_mock.assert_not_called()

    # Case 2: Bundle preload failure does not abort yearly_train_batch or state transition.
    doc_ok = {
        "run_id": "run-hydrate-preload-fail",
        "state": "AUTO_HYDRATE_PNL",
        "settings": {"region": "USA"},
        "selected_arms": [{"label": "a1", "alpha_id": "E1"}, {"label": "a2", "alpha_id": "E2"}],
    }
    pnl_data = {"E1": _make_daily_pnl(90, phase=0.1), "E2": _make_daily_pnl(90, phase=0.2)}
    monkeypatch.setattr(sm_workers.ml, "fetch_daily_pnls", lambda _s, ids, **_kw: {i: pnl_data[i] for i in ids})
    monkeypatch.setattr(local_corr, "load_book_bundle", mock.Mock(side_effect=RuntimeError("book load boom")))
    monkeypatch.setattr(local_corr, "load_anchor_bundle_cached", mock.Mock(return_value={"anchors": []}))
    monkeypatch.setattr(pnl_snapshot, "yearly_train_batch", lambda rows, _pdir: [{"state": "pass"} for _ in rows])

    sm_workers._step_hydrate_pnl(engine, doc_ok, _dummy_session(), {})
    assert doc_ok["state"] == "GATE_APPROVE_FULL"
    assert doc_ok["hydration"]["by_label"]["a1"]["gate_pass"] is True
    assert doc_ok["hydration"]["by_label"]["a2"]["gate_pass"] is True
    assert "local_corr" not in doc_ok["hydration"]["by_label"]["a1"]
    assert "local_corr" not in doc_ok["hydration"]["by_label"]["a2"]


def _seed_cancelling_run(engine, urls, *, receipts=None, reservations=None):
    spec = {
        **_explore_spec(),
        "arms": [
            {"label": f"arm_{idx}", "expression": f"rank(close + {idx})", "idea": f"Arm {idx}"}
            for idx in range(len(urls))
        ],
    }
    run_id = engine.propose(spec)["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_CANCELLING"
    for idx, url in enumerate(urls):
        doc["records"][idx].update({"status": "PENDING", "progress_url": url})
        if reservations and idx in reservations:
            doc["records"][idx]["slot_reservation"] = reservations[idx]
    if receipts:
        doc["cancellation_receipts"] = dict(receipts)
    engine.save_run(doc)
    return run_id


def test_step_cancelling_parallelizes_cancel_and_coalesces_writes(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    urls = [f"https://api.worldquantbrain.com/simulations/sim-{idx:02d}" for idx in range(17)]
    already_done = urls[0]
    run_id = _seed_cancelling_run(
        engine,
        urls,
        receipts={already_done: {"state": "cancelled", "http_status": 204}},
    )

    from threading import Lock

    lock = Lock()
    active = 0
    peak_active = 0
    called_urls = []

    def fake_cancel(session, url, *, deadline=None):
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
            called_urls.append(url)
        try:
            time.sleep(0.03)
            return {"state": "cancelled", "http_status": 204}
        finally:
            with lock:
                active -= 1

    persist_calls = 0
    real_persist = sm_workers._persist_worker_progress

    def spy_persist(*args, **kwargs):
        nonlocal persist_calls
        persist_calls += 1
        return real_persist(*args, **kwargs)

    with mock.patch.object(ml, "cancel_simulation", side_effect=fake_cancel), \
            mock.patch.object(sm_workers, "_persist_worker_progress", side_effect=spy_persist):
        result = sm_workers.advance_run_once(engine, run_id, _dummy_session)

    assert result["state"] == "CANCELLED"
    assert sorted(called_urls) == sorted(urls[1:])
    assert peak_active >= 2
    assert peak_active <= sm_workers._CANCELLATION_MAX_WORKERS
    assert persist_calls == 1
    persisted = engine.load_run_raw(run_id)
    assert persisted["state"] == "CANCELLED"
    assert all(persisted["cancellation_receipts"][u]["state"] == "cancelled" for u in urls)


def test_step_cancelling_parallelizes_poll_and_handles_not_found_and_pending(tmp_path):
    from threading import Barrier

    engine = state_machine.StateMachineEngine(tmp_path)
    urls = [f"https://api.worldquantbrain.com/simulations/poll-{idx:02d}" for idx in range(4)]
    run_id = _seed_cancelling_run(
        engine,
        urls,
        receipts={u: {"state": "cancellation_pending", "http_status": 202} for u in urls},
    )

    barrier = Barrier(4, timeout=5.0)
    persist_calls = 0
    real_persist = sm_workers._persist_worker_progress

    def spy_persist(*args, **kwargs):
        nonlocal persist_calls
        persist_calls += 1
        return real_persist(*args, **kwargs)

    def fake_poll(session, url, *, deadline=None):
        barrier.wait()
        if url == urls[0]:
            return {"status": "COMPLETE"}
        if url == urls[1]:
            raise ml.NotFound("simulation gone")
        if url == urls[2]:
            return {"status": "PENDING"}
        return {"status": "CANCELLED"}

    with mock.patch.object(ml, "poll_simulation", side_effect=fake_poll), \
            mock.patch.object(sm_workers, "_persist_worker_progress", side_effect=spy_persist):
        first = sm_workers.advance_run_once(engine, run_id, _dummy_session)

    assert first["state"] == "AUTO_CANCELLING"
    assert first["last_error"]["code"] == "CANCELLATION_PENDING"
    assert persist_calls == 1
    assert first["cancellation_receipts"][urls[0]]["state"] == "terminal"
    assert first["cancellation_receipts"][urls[1]] == {"state": "already_gone", "http_status": 404}
    assert first["cancellation_receipts"][urls[2]]["state"] == "cancellation_pending"
    assert first["cancellation_receipts"][urls[3]]["state"] == "terminal"

    polled_second = []

    def fake_poll_second(session, url, *, deadline=None):
        polled_second.append(url)
        return {"status": "COMPLETE"}

    with mock.patch.object(ml, "poll_simulation", side_effect=fake_poll_second):
        second = sm_workers.advance_run_once(engine, run_id, _dummy_session)

    assert polled_second == [urls[2]]
    assert second["state"] == "CANCELLED"


def test_step_cancelling_persists_partial_receipts_on_rate_limit_and_stops_queued(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    urls = [f"https://api.worldquantbrain.com/simulations/rl-{idx:02d}" for idx in range(10)]
    run_id = _seed_cancelling_run(engine, urls)
    monkeypatch.setattr(sm_workers, "_CANCELLATION_MAX_WORKERS", 2)

    first_done = Event()
    attempted = []
    persist_calls = 0
    real_persist = sm_workers._persist_worker_progress

    def spy_persist(*args, **kwargs):
        nonlocal persist_calls
        persist_calls += 1
        return real_persist(*args, **kwargs)

    def fake_cancel(session, url, *, deadline=None):
        attempted.append(url)
        if url == urls[0]:
            first_done.set()
            return {"state": "cancelled", "http_status": 204}
        if url == urls[1]:
            assert first_done.wait(timeout=5.0)
            raise ml.RateLimited("too many cancel requests", retry_after=45)
        time.sleep(0.05)
        return {"state": "cancelled", "http_status": 204}

    with mock.patch.object(ml, "cancel_simulation", side_effect=fake_cancel), \
            mock.patch.object(sm_workers, "_persist_worker_progress", side_effect=spy_persist):
        after = sm_workers.advance_run_once(engine, run_id, _dummy_session)

    assert after["state"] == "AUTO_CANCELLING"
    assert after["last_error"]["code"] == "RATE_LIMITED"
    assert after["next_wake_at"] > time.time() + 30
    assert persist_calls == 1
    assert len(attempted) < len(urls)
    persisted = engine.load_run_raw(run_id)
    assert persisted["cancellation_receipts"][urls[0]]["state"] == "cancelled"

    second_attempted = []

    def fake_cancel_resume(session, url, *, deadline=None):
        second_attempted.append(url)
        return {"state": "cancelled", "http_status": 204}

    with mock.patch.object(ml, "cancel_simulation", side_effect=fake_cancel_resume):
        finished = sm_workers.advance_run_once(engine, run_id, _dummy_session)

    assert finished["state"] == "CANCELLED"
    assert urls[0] not in second_attempted


def test_step_cancelling_isolated_session_and_single_url_bypass(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)

    # Multi-URL with real requests.Session uses ml.isolated_session and closes all created sessions.
    urls_multi = [f"https://api.worldquantbrain.com/simulations/iso-{idx:02d}" for idx in range(4)]
    run_multi = _seed_cancelling_run(engine, urls_multi)
    created = []

    class _TrackedSession:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    def make_isolated(src):
        sess = _TrackedSession()
        created.append(sess)
        return sess

    def fake_cancel_iso(session, url, *, deadline=None):
        assert isinstance(session, _TrackedSession)
        time.sleep(0.01)
        return {"state": "cancelled", "http_status": 204}

    with mock.patch.object(ml, "isolated_session", side_effect=make_isolated), \
            mock.patch.object(ml, "cancel_simulation", side_effect=fake_cancel_iso):
        res_multi = sm_workers.advance_run_once(engine, run_multi, requests.Session)

    assert res_multi["state"] == "CANCELLED"
    assert 1 <= len(created) <= len(urls_multi)
    assert all(sess.closed for sess in created)

    # Single-URL with real requests.Session bypasses ThreadPoolExecutor and ml.isolated_session.
    from brain_core import auth as core_auth

    run_single = _seed_cancelling_run(engine, ["https://api.worldquantbrain.com/simulations/single-01"])
    with mock.patch.object(core_auth, "ThreadPoolExecutor", side_effect=AssertionError("should not create pool")), \
            mock.patch.object(ml, "isolated_session", side_effect=AssertionError("should not isolate")), \
            mock.patch.object(ml, "cancel_simulation", return_value={"state": "cancelled", "http_status": 204}):
        res_single = sm_workers.advance_run_once(engine, run_single, requests.Session)
    assert res_single["state"] == "CANCELLED"

    # Multi-URL with non-requests.Session double passes session through without ml.isolated_session.
    run_double = _seed_cancelling_run(engine, urls_multi[:3])
    with mock.patch.object(ml, "isolated_session", side_effect=AssertionError("should not isolate double")), \
            mock.patch.object(ml, "cancel_simulation", return_value={"state": "cancelled", "http_status": 204}):
        res_double = sm_workers.advance_run_once(engine, run_double, _dummy_session)
    assert res_double["state"] == "CANCELLED"


def test_step_cancelling_concurrent_slot_release_serializes_safely(tmp_path, monkeypatch):
    import simulation_slots

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    engine = state_machine.StateMachineEngine(tmp_path)
    fingerprint = "account-concurrent-cancel"
    urls = [f"https://api.worldquantbrain.com/simulations/slot-{idx:02d}" for idx in range(8)]
    reservations = {
        idx: {
            "workspace": simulation_slots._workspace(),
            "account_fingerprint": fingerprint,
            "id": f"slot-{idx:02d}",
        }
        for idx in range(len(urls))
    }
    run_id = _seed_cancelling_run(engine, urls, reservations=reservations)
    workspace_db.save_slot_journal(
        fingerprint,
        {
            "version": 1,
            "account_fingerprint": fingerprint,
            "reservations": {
                f"slot-{idx:02d}": {"state": "accepted", "progress_url": url}
                for idx, url in enumerate(urls)
            },
        },
        research_dir=tmp_path,
    )

    class _FakeDeleteResp:
        status_code = 204
        headers = {}

    def make_session():
        sess = requests.Session()
        sess._brain_account_id = "ACC_CONCURRENT"
        return sess

    with mock.patch.object(simulation_capabilities, "account_provenance",
                           return_value={"fingerprint": fingerprint}), \
            mock.patch.object(requests.Session, "delete", return_value=_FakeDeleteResp()):
        result = sm_workers.advance_run_once(engine, run_id, make_session)

    assert result["state"] == "CANCELLED"
    journal = workspace_db.load_slot_journal(fingerprint, research_dir=tmp_path)
    assert journal["reservations"] == {}
    assert len(journal["cancelled"]) == len(urls)


def test_step_quick_sim_preload_failure_skips_scoring_without_per_arm_retries(tmp_path, monkeypatch):
    from research_app import local_corr

    engine = state_machine.StateMachineEngine(tmp_path)
    spec = {
        **_explore_spec(),
        "arms": [
            {"label": "a1", "expression": "rank(close + 1)", "idea": "Arm 1"},
            {"label": "a2", "expression": "rank(close + 2)", "idea": "Arm 2"},
            {"label": "a3", "expression": "rank(close + 3)", "idea": "Arm 3"},
        ],
    }
    run_id = engine.propose(spec)["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_QUICK_SIM"

    sim_records = [
        {
            "label": f"a{idx}",
            "status": "COMPLETE",
            "alpha_id": f"Q{idx}",
            "out_of_sample": {
                "train": {"sharpe": 1.2 + idx * 0.1},
                "test": {"startDate": "2023-01-01"},
            },
            "metrics": {},
            "checks": {},
        }
        for idx in (1, 2, 3)
    ]
    pnl_data = {f"Q{idx}": _make_daily_pnl(90, phase=idx * 0.1) for idx in (1, 2, 3)}

    monkeypatch.setattr(simulation_capabilities, "account_provenance", lambda _s: {"fingerprint": "fp-quick"})
    monkeypatch.setattr(sm_workers.simulation_slots, "quota_snapshot", lambda _a: {"state": "unknown", "remaining": None, "reset_at": None, "reset_times": []})
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_a, **_kw: sim_records)
    monkeypatch.setattr(sm_workers.ml, "fetch_daily_pnls", lambda _s, ids, **_kw: {i: pnl_data[i] for i in ids})

    # Case 1: load_book_bundle fails -> called once per end_day, score_pnl_local_corr never called.
    book_fail = mock.Mock(side_effect=RuntimeError("book load boom"))
    anchor_ok = mock.Mock(return_value={"anchors": []})
    score_spy = mock.Mock(side_effect=AssertionError("score_pnl_local_corr must be skipped on preload failure"))
    monkeypatch.setattr(local_corr, "load_book_bundle", book_fail)
    monkeypatch.setattr(local_corr, "load_anchor_bundle_cached", anchor_ok)
    monkeypatch.setattr(local_corr, "score_pnl_local_corr", score_spy)

    sm_workers._step_quick_sim(engine, doc, _dummy_session(), {})
    assert book_fail.call_count == 1
    assert anchor_ok.call_count == 1
    score_spy.assert_not_called()
    assert len(doc["rows"]) == 3
    assert all("local_corr" not in row for row in doc["rows"])

    # Case 2: load_anchor_bundle_cached fails -> called once per (region, end_day), score_pnl_local_corr never called.
    doc2 = engine.load_run_raw(run_id)
    doc2["state"] = "AUTO_QUICK_SIM"
    book_ok = mock.Mock(return_value={"book": []})
    anchor_fail = mock.Mock(side_effect=RuntimeError("anchor load boom"))
    monkeypatch.setattr(local_corr, "load_book_bundle", book_ok)
    monkeypatch.setattr(local_corr, "load_anchor_bundle_cached", anchor_fail)

    sm_workers._step_quick_sim(engine, doc2, _dummy_session(), {})
    assert book_ok.call_count == 1
    assert anchor_fail.call_count == 1
    score_spy.assert_not_called()
    assert len(doc2["rows"]) == 3
    assert all("local_corr" not in row for row in doc2["rows"])


def test_preflight_and_quick_sim_share_incompatible_arm_settings_block(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    incompatible_arms = [
        {"label": "a1", "expression": "rank(close)", "settings": {"region": "USA", "universe": "TOP3000"}},
        {"label": "a2", "expression": "rank(open)", "settings": {"region": "EUR", "universe": "TOP2500"}},
    ]
    doc_preflight = {"run_id": "run-pf", "state": "AUTO_PREFLIGHT", "arms": incompatible_arms, "next_wake_at": 123.0}
    doc_quick = {"run_id": "run-qs", "state": "AUTO_QUICK_SIM", "arms": incompatible_arms, "records": [], "next_wake_at": 123.0}

    sm_workers._step_preflight(engine, doc_preflight, _dummy_session(), {})
    sm_workers._step_quick_sim(engine, doc_quick, _dummy_session(), {})

    for doc in (doc_preflight, doc_quick):
        assert doc["state"] == "GATE_PREFLIGHT_BLOCKED"
        assert doc["preflight_block"]["reason"] == "incompatible_arm_settings"
        assert doc["next_wake_at"] is None
    assert doc_preflight["preflight_block"] == doc_quick["preflight_block"]

