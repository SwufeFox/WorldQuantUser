"""Offline regressions for fail-closed autonomous validation."""

from datetime import date, timedelta
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import alpha_registry
from research_app import local_corr, pnl_snapshot, selection, sm_workers


def _full_doc(tmp_path):
    settings = {"simulationMode": "QUICK", "testPeriod": "P1Y"}
    arm = {"label": "a", "alpha_id": "Q1", "expression": "rank(close)", "settings": settings}
    path = tmp_path / "run-selection.json"
    manifest = selection.freeze(path, source="triage", rows=[arm], inputs={"run_id": "run"},
                                window={"train_only": True})
    return {"run_id": "run", "state": "AUTO_FULL_VALIDATE", "selection_frozen": True,
            "selection_path": str(path), "selection_id": manifest["selection_id"],
            "approved_arms": [{"label": "a", "alpha_id": "Q1"}], "arms": [arm]}


@pytest.mark.parametrize("bad_identity", ["extra_approval", "wrong_receipt", "wrong_result", "failed_result"])
def test_full_receipt_never_validates_a_different_arm(tmp_path, monkeypatch, bad_identity):
    """A FULL receipt must identify the one frozen arm and have succeeded."""
    doc = _full_doc(tmp_path)
    result = {"label": "a", "status": "COMPLETE", "alpha_id": "F1"}
    if bad_identity == "extra_approval":
        doc["approved_arms"].append({"label": "b", "alpha_id": "Q2"})
    elif bad_identity == "wrong_receipt":
        doc["full_records"] = [{"label": "b", "status": "COMPLETE", "alpha_id": "F1"}]
    elif bad_identity == "wrong_result":
        result["label"] = "b"
    else:
        result["status"] = "FAILED"
    simulate = Mock(return_value=[result])
    fetch = Mock()
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", simulate)
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_metrics", fetch)
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", Mock())
    sm_workers._step_full_validate(SimpleNamespace(root=tmp_path), doc, object(), {})
    assert doc["state"] == "FAILED"
    fetch.assert_not_called()
    if bad_identity in {"extra_approval", "wrong_receipt"}:
        simulate.assert_not_called()


@pytest.mark.parametrize("test_sharpe", [None, float("nan"), float("inf"), True, "1.2", 0.0])
def test_full_validation_rejects_unproven_test_performance(tmp_path, monkeypatch, test_sharpe):
    """The platform must report a finite, positive Test Sharpe."""
    doc = _full_doc(tmp_path)
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "F1"},
    ])
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_metrics", lambda *_, **__: {
        "id": "F1", "is": {"sharpe": 2.0}, "test": {"sharpe": test_sharpe},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_checks", lambda *_, **__: {
        "complete": True, "checks": {}, "self_correlation": {"result": "PASS", "value": 0.25},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_self_correlation", lambda *_, **__: {"records": []})
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_recordsets", lambda *_, **__: {})
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", Mock())
    sm_workers._step_full_validate(SimpleNamespace(root=tmp_path), doc, object(), {})
    assert doc["state"] == "REJECTED_AT_VALIDATION"
    assert doc["validation"]["failed_reason"] == (
        "nonpositive_test_sharpe" if type(test_sharpe) is float and test_sharpe == 0.0
        else "test_sharpe_unavailable"
    )


@pytest.mark.parametrize(("prod_result", "delay"), [("ERROR", 180), ("PENDING", 60)])
def test_full_retains_receipt_while_production_correlation_is_unresolved(
        tmp_path, monkeypatch, prod_result, delay):
    doc = _full_doc(tmp_path)
    self_check = {"result": "PASS", "value": 0.25}
    report = {"complete": True, "alpha_id": "F1", "self_correlation": self_check,
              "checks": {"SELF_CORRELATION": self_check, "PROD_CORRELATION": {"result": prod_result}}}
    simulate = Mock(return_value=[{"label": "a", "status": "COMPLETE", "alpha_id": "F1"}])
    details = Mock()
    recordsets = Mock()
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", simulate)
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_metrics", lambda *_, **__: {
        "id": "F1", "is": {"sharpe": 2.0}, "test": {"sharpe": 2.9},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_checks", Mock(side_effect=[report, {"checks": None}]))
    monkeypatch.setattr(sm_workers.ml, "fetch_self_correlation", details)
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_recordsets", recordsets)
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", Mock())
    engine = SimpleNamespace(root=tmp_path)

    before = time.time()
    sm_workers._step_full_validate(engine, doc, object(), {})

    assert doc["state"] == "AUTO_FULL_VALIDATE"
    assert doc["full_alpha_id"] == "F1"
    assert doc["full_checks"] == report
    assert doc["validation"]["test_sharpe"] == 2.9
    assert doc["validation"]["checks_complete"] is False
    assert doc["last_error"]["code"] == f"FULL_PROD_CORRELATION_{prod_result}"
    assert "本次等待上限 10 秒" in doc["last_error"]["message"]
    assert ("平台仍在计算生产相关" if prod_result == "PENDING" else "平台报告生产相关计算出错") in doc["last_error"]["message"]
    assert "research_cli.py inspect run" in doc["last_error"]["hint"]
    assert doc["last_error"]["details"]["platform_check"]["result"] == prod_result
    assert doc["next_wake_at"] >= before + delay

    sm_workers._step_full_validate(engine, doc, object(), {})
    assert doc["state"] == "AUTO_FULL_VALIDATE"
    assert doc["full_checks"] == report
    assert doc["last_error"]["code"] == f"FULL_PROD_CORRELATION_{prod_result}"
    sm_workers._defer_platform_error(doc, {}, sm_workers.ml.RateLimited("checks are rate limited"))
    sm_workers.ml.fetch_alpha_checks.side_effect = [{"checks": None}]
    sm_workers._step_full_validate(engine, doc, object(), {})
    assert doc["state"] == "AUTO_FULL_VALIDATE"
    assert doc["full_checks"] == report
    assert doc["validation"]["checks_complete"] is False
    assert doc["last_error"]["code"] == "RATE_LIMITED"
    simulate.assert_called_once()
    details.assert_not_called()
    recordsets.assert_not_called()


@pytest.mark.parametrize("yearly_state", ["pass", "fail", "unavailable", "insufficient_full_train_years", None])
def test_hydration_requires_explicit_yearly_train_pass(tmp_path, monkeypatch, yearly_state):
    """Missing and inconclusive yearly evidence must not become an approval."""
    doc = {"selected_arms": [{"label": "a", "alpha_id": "Q1"}]}
    monkeypatch.setattr(alpha_registry, "load_entries", lambda _: [{
        "alpha_id": "Q1", "out_of_sample": {
            "train": {"startDate": "2019-01-01"}, "test": {"startDate": "2023-01-01"},
        },
    }])
    from brain_core import alphas as core_alphas

    monkeypatch.setattr(core_alphas, "fetch_daily_pnl", Mock())
    monkeypatch.setattr(pnl_snapshot, "yearly_train_batch", lambda *_: [{"state": yearly_state}] if yearly_state else [])
    sm_workers._step_hydrate_pnl(SimpleNamespace(root=tmp_path), doc, object(), {})
    assert doc["state"] == "GATE_APPROVE_FULL"
    assert doc["hydration"]["by_label"]["a"]["gate_pass"] is (yearly_state == "pass")


def test_step_hydrate_pnl_uses_registry_index_with_fallback_parity(tmp_path, monkeypatch):
    """_step_hydrate_pnl must query RegistryIndex without load_entries and match fallback output."""
    from contextlib import contextmanager
    import sqlite3

    reg_path = tmp_path / "alpha-registry.jsonl"
    alpha_registry.record_entry({
        "key": "H1",
        "alpha_id": "H1",
        "settings": {"region": "USA"},
        "out_of_sample": {
            "train": {"startDate": "2019-01-01"},
            "test": {"startDate": "2023-01-01"},
        },
    }, path=str(reg_path))
    alpha_registry.record_entry({
        "key": "H_OTHER",
        "alpha_id": "H_OTHER",
        "settings": {"region": "EUR"},
    }, path=str(reg_path))

    monkeypatch.setattr(sm_workers.ml, "fetch_daily_pnls", lambda _s, ids, **kw: {aid: {} for aid in ids})
    monkeypatch.setattr(pnl_snapshot, "yearly_train_batch", lambda rows, _pdir: [{"state": "pass"} for _ in rows])

    doc_indexed = {"selected_arms": [{"label": "a", "alpha_id": "H1"}]}
    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "load_entries", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("full scan")))
        sm_workers._step_hydrate_pnl(SimpleNamespace(root=tmp_path), doc_indexed, object(), {})

    @contextmanager
    def _no_index(*_a, **_kw):
        yield None

    @contextmanager
    def _broken_index(*_a, **_kw):
        raise sqlite3.OperationalError("boom")
        yield  # pragma: no cover

    doc_fallback = {"selected_arms": [{"label": "a", "alpha_id": "H1"}]}
    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", _no_index)
        sm_workers._step_hydrate_pnl(SimpleNamespace(root=tmp_path), doc_fallback, object(), {})

    doc_err = {"selected_arms": [{"label": "a", "alpha_id": "H1"}]}
    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", _broken_index)
        sm_workers._step_hydrate_pnl(SimpleNamespace(root=tmp_path), doc_err, object(), {})

    assert doc_indexed == doc_fallback == doc_err
    assert doc_indexed["state"] == "GATE_APPROVE_FULL"
    assert doc_indexed["hydration"]["by_label"]["a"]["gate_pass"] is True


def test_quick_never_uses_aggregate_metric_for_train(tmp_path, monkeypatch):
    """Aggregate metrics can coexist with a missing train split."""
    arm = {"label": "a", "expression": "rank(close)", "settings": {"testPeriod": "P1Y"}}
    doc = {"run_id": "run", "state": "AUTO_QUICK_SIM", "arms": [arm], "records": [{"label": "a"}]}
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [{
        "status": "COMPLETE", "alpha_id": "Q1", "metrics": {"sharpe": 2.5},
        "out_of_sample": {"test": {"sharpe": 5.0}},
    }])
    sm_workers._step_quick_sim(SimpleNamespace(root=tmp_path), doc, object(), {})
    assert doc["state"] == "FAILED"
    assert doc["rows"][0]["train_sharpe"] is None


def test_audit_uses_named_turnover_field_and_handles_flat_net_pnl():
    """Cost estimates use overlap, schema names and the observed turnover series."""
    days = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(20)]
    recordsets = {"series": {
        "daily-pnl": {"records": [{"date": day, "pnl": 100.0} for day in days]},
        "turnover": {"schema": {"properties": [{"name": "turnover"}, {"name": "date"}]},
                     "records": [[0.1, day] for day in days]},
    }}
    audit = sm_workers._compute_cost_audit({"is": {"bookSize": 1000.0}}, recordsets)
    assert audit["joint_sessions"] == 20
    assert audit["scenarios"][0] == {"cost_bps": 5, "net_sharpe": None, "net_margin_bps": 9995.0}
    recordsets["series"]["turnover"]["complete"] = False
    assert sm_workers._compute_cost_audit({"is": {"bookSize": 1000.0}}, recordsets) is None


def test_quick_and_full_use_current_simulator_signature(tmp_path, monkeypatch):
    """Both paths can enter the real dependency with no credentials."""
    simulate = sm_workers.ml.simulate_alphas
    modes = []

    def offline(session, expressions, **kwargs):
        modes.append(kwargs["settings"]["simulationMode"])
        return simulate(session, expressions, dry_run=True, **kwargs)

    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", offline)
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", Mock())
    engine = SimpleNamespace(root=tmp_path)
    doc = _full_doc(tmp_path)
    quick = {**doc, "state": "AUTO_QUICK_SIM", "records": [{"label": "a", "status": "QUEUED"}]}
    sm_workers._step_quick_sim(engine, quick, None, {})
    sm_workers._step_full_validate(engine, doc, None, {})
    assert modes == ["QUICK", "FULL"]


def test_checkpoint_keeps_native_and_single_transport_receipts(monkeypatch):
    """One callback captures complete native batches and single polling results."""
    doc = {"state": "AUTO_QUICK_SIM", "records": [{"label": "a"}, {"label": "b"}]}
    persist = Mock()
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", persist)
    checkpoint = sm_workers._simulation_checkpoint(None, doc, "records")
    checkpoint("multi_submitting", {"index": 0, "records": [
        {"index": 0, "label": "a", "multi_request_id": "request"},
        {"index": 1, "label": "b", "multi_request_id": "request"},
    ]})
    assert [row["multi_request_id"] for row in doc["records"]] == ["request", "request"]
    assert persist.call_args.kwargs == {"merge_on_cancel": False}
    checkpoint("submitted", {"index": 0, "label": "a", "progress_url": "simulation-a"})
    assert doc["records"][0]["progress_url"] == "simulation-a"
    assert persist.call_args.kwargs == {"merge_on_cancel": True}
    checkpoint("completed", {"index": 0, "label": "a", "alpha_id": "Q1"})
    assert doc["records"][0] == {"label": "a", "alpha_id": "Q1", "platform_accepted": True}
    assert doc["execution"]["accepted"] == 1


def test_checkpoint_coalesces_progress_bursts_but_flushes_barriers_and_cancel_immediately(tmp_path, monkeypatch):
    """Non-boundary bursts coalesce under throttle; boundaries, terminal evidence, and cancel flush immediately."""
    import workspace_db
    from research_app import state_machine

    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose({
        "name": "coalesce-test",
        "design": "explore",
        "idea": "Verify checkpoint coalescing and immediate boundary/cancel flush",
        "arms": [{"label": f"a{i}", "expression": f"rank(f{i})"} for i in range(6)],
    })["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_QUICK_SIM"
    engine.save_run(doc, from_state="AUTO_PREFLIGHT", trigger="test")

    persisted_kinds = []
    real_persist = sm_workers._persist_worker_progress

    def spy_persist(*args, **kwargs):
        persisted_kinds.append(kwargs.get("merge_on_cancel", True))
        return real_persist(*args, **kwargs)

    monkeypatch.setattr(sm_workers, "_persist_worker_progress", spy_persist)
    monkeypatch.setattr(sm_workers, "_CHECKPOINT_FLUSH_INTERVAL", 60.0)
    checkpoint = sm_workers._simulation_checkpoint(engine, doc, "records")

    # Pre-POST barrier flushes immediately with merge_on_cancel=False.
    checkpoint("submitting", {"index": 0, "label": "a0", "submission_attempted": True})
    assert persisted_kinds == [False]
    # Post-POST submitted receipt flushes immediately with merge_on_cancel=True.
    checkpoint("submitted", {"index": 0, "label": "a0", "progress_url": "sim-0"})
    assert persisted_kinds == [False, True]

    # Rapid non-boundary burst coalesces without hitting _persist_worker_progress.
    for i in range(6):
        checkpoint("deferred", {"index": i, "label": f"a{i}", "status": "PENDING"})
    assert len(persisted_kinds) == 2

    # Multi-sim terminal parent evidence flushes immediately before slot release.
    checkpoint("multi_pending", {"index": 0, "records": [
        {"index": 0, "label": "a0", "multi_parent_terminal": True, "multi_children": ["C1"]},
    ]})
    assert len(persisted_kinds) == 3

    # Coalesce another non-boundary update, then cancel externally -> next event raises _StepSuperseded immediately.
    checkpoint("completed", {"index": 1, "label": "a1", "alpha_id": "A1", "status": "COMPLETE"})
    assert len(persisted_kinds) == 3
    engine.cancel(run_id, reason="user-cancelled")
    with pytest.raises(sm_workers._StepSuperseded):
        checkpoint("completed", {"index": 2, "label": "a2", "alpha_id": "A2", "status": "COMPLETE"})
    assert len(persisted_kinds) == 4
    reloaded = engine.load_run_raw(run_id)
    assert reloaded["state"] == "AUTO_CANCELLING"
    assert reloaded["records"][2]["alpha_id"] == "A2"

    # Verify _replace_run_alphas skips DELETE when run_alphas rows are unchanged.
    with workspace_db.immediate_tx(tmp_path) as conn:
        changes_before = conn.total_changes
        workspace_db._replace_run_alphas(conn, run_id, reloaded)
        assert conn.total_changes == changes_before



def test_quick_retries_do_not_duplicate_ledger_rows(tmp_path, monkeypatch):
    """Replaying one completed arm while another polls produces one ledger entry."""
    arms = [{"label": x, "expression": f"rank({field})", "settings": {"testPeriod": "P1Y"}}
            for x, field in [("a", "close"), ("b", "volume")]]
    doc = {"run_id": "run", "state": "AUTO_QUICK_SIM", "arms": arms,
           "records": [{"label": "a", "status": "QUEUED"}, {"label": "b", "status": "QUEUED"}]}
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "Q1", "metrics": {"sharpe": 1.2}},
        {"label": "b", "status": "PENDING", "submission_attempted": True},
    ])
    engine = SimpleNamespace(root=tmp_path)
    sm_workers._step_quick_sim(engine, doc, None, {})
    sm_workers._step_quick_sim(engine, doc, None, {})
    raw_ledger = tmp_path / "alpha-registry.jsonl"
    assert len(raw_ledger.read_text(encoding="utf-8").splitlines()) == 1


def _synthetic_pnl(seed: int, n_days: int = 80):
    start = date(2020, 1, 1)
    return {
        (start + timedelta(days=i)).isoformat(): float((i * 7 + seed * 13) % 50)
        for i in range(n_days)
    }


def test_quick_sim_batches_pnl_fetches_preloads_bundles_and_caches_local_corr(tmp_path, monkeypatch):
    """Multi-tick quick recovery fetches PnL in one batch per tick and scores each arm once."""
    arms = [
        {"label": label, "expression": f"rank({field})", "settings": {"region": "USA", "testPeriod": "P1Y"}}
        for label, field in [("a", "close"), ("b", "volume"), ("c", "vwap")]
    ]
    doc = {
        "run_id": "run-batch",
        "state": "AUTO_QUICK_SIM",
        "arms": arms,
        "records": [{"label": arm["label"], "status": "QUEUED"} for arm in arms],
    }
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(
        local_corr,
        "fetch_pnl_and_local_corr",
        Mock(side_effect=AssertionError("sequential fetch_pnl_and_local_corr must not be called")),
    )

    pnl_by_id = {"Q1": _synthetic_pnl(1), "Q2": _synthetic_pnl(2), "Q3": _synthetic_pnl(3)}
    batch_calls = []

    def fake_fetch_daily_pnls(_session, alpha_ids, *, cache_dir=None, errors=None, max_wait_seconds=None, **_kwargs):
        ids = list(alpha_ids)
        batch_calls.append({"ids": ids, "cache_dir": cache_dir, "max_wait_seconds": max_wait_seconds})
        return {aid: pnl_by_id[aid] for aid in ids}

    book_bundle = {"meta": {}, "series": {}}
    anchor_bundle = {"anchors": []}
    book_loads = Mock(return_value=book_bundle)
    anchor_loads = Mock(return_value=anchor_bundle)
    score_calls = []

    def fake_score(alpha_id, pnl_series, *, region=None, end_day=None, book_bundle=None, anchor_bundle=None, **_kwargs):
        score_calls.append((alpha_id, region, end_day, book_bundle, anchor_bundle))
        return {
            "alpha_id": alpha_id,
            "region": str(region).upper() if region else None,
            "scope": "train" if end_day else "full",
            **({"end_day": end_day} if end_day else {}),
            "pnl_points": len(pnl_series),
            "local_self": {"same_region_max": 0.12},
            "local_prod": {"nearest_r": 0.25},
        }

    monkeypatch.setattr(sm_workers.ml, "fetch_daily_pnls", fake_fetch_daily_pnls)
    monkeypatch.setattr(local_corr, "load_book_bundle", book_loads)
    monkeypatch.setattr(local_corr, "load_anchor_bundle_cached", anchor_loads)
    monkeypatch.setattr(local_corr, "score_pnl_local_corr", fake_score)

    engine = SimpleNamespace(root=tmp_path)
    oos = {"train": {"sharpe": 1.6, "startDate": "2020-01-01"}, "test": {"startDate": "2023-01-01"}}

    # Tick 1: arms a & b complete, arm c still pending.
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "Q1", "metrics": {"sharpe": 1.6}, "out_of_sample": oos},
        {"label": "b", "status": "COMPLETE", "alpha_id": "Q2", "metrics": {"sharpe": 1.4}, "out_of_sample": oos},
        {"label": "c", "status": "PENDING", "submission_attempted": True},
    ])
    sm_workers._step_quick_sim(engine, doc, object(), {})

    assert doc["state"] == "AUTO_QUICK_SIM"
    assert len(batch_calls) == 1
    assert batch_calls[0]["ids"] == ["Q1", "Q2"]
    assert batch_calls[0]["max_wait_seconds"] == 12.0
    assert book_loads.call_count == 1
    assert anchor_loads.call_count == 1
    assert [(c[0], c[1], c[2]) for c in score_calls] == [
        ("Q1", "USA", "2023-01-01"),
        ("Q2", "USA", "2023-01-01"),
    ]
    assert all(c[3] is book_bundle and c[4] is anchor_bundle for c in score_calls)
    assert doc["rows"][0]["local_corr"]["alpha_id"] == "Q1"
    assert doc["rows"][1]["local_corr"]["alpha_id"] == "Q2"
    assert "local_corr" not in doc["rows"][2]

    # Tick 2: no new completions -> 0 fetches, 0 scoring calls, cached local_corr preserved.
    sm_workers._step_quick_sim(engine, doc, object(), {})
    assert len(batch_calls) == 1
    assert len(score_calls) == 2
    assert doc["rows"][0]["local_corr"]["alpha_id"] == "Q1"
    assert doc["rows"][1]["local_corr"]["alpha_id"] == "Q2"

    # Tick 3: arm c completes -> fetches and scores only Q3, transitions to GATE_TRIAGE.
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "Q1", "metrics": {"sharpe": 1.6}, "out_of_sample": oos},
        {"label": "b", "status": "COMPLETE", "alpha_id": "Q2", "metrics": {"sharpe": 1.4}, "out_of_sample": oos},
        {"label": "c", "status": "COMPLETE", "alpha_id": "Q3", "metrics": {"sharpe": 1.8}, "out_of_sample": oos},
    ])
    sm_workers._step_quick_sim(engine, doc, object(), {})

    assert doc["state"] == "GATE_TRIAGE"
    assert len(batch_calls) == 2
    assert batch_calls[1]["ids"] == ["Q3"]
    assert [c[0] for c in score_calls] == ["Q1", "Q2", "Q3"]
    assert [row["local_corr"]["alpha_id"] for row in doc["rows"]] == ["Q1", "Q2", "Q3"]


def test_quick_sim_isolates_partial_pnl_failures_and_retries_next_tick(tmp_path, monkeypatch):
    """A single alpha failure in fetch_daily_pnls does not block siblings and retries next tick."""
    arms = [
        {"label": "a", "expression": "rank(close)", "settings": {"region": "USA", "testPeriod": "P1Y"}},
        {"label": "b", "expression": "rank(volume)", "settings": {"region": "USA", "testPeriod": "P1Y"}},
        {"label": "c", "expression": "rank(vwap)", "settings": {"region": "USA", "testPeriod": "P1Y"}},
    ]
    doc = {
        "run_id": "run-partial",
        "state": "AUTO_QUICK_SIM",
        "arms": arms,
        "records": [{"label": arm["label"], "status": "QUEUED"} for arm in arms],
    }
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    oos = {"train": {"sharpe": 1.5, "startDate": "2020-01-01"}, "test": {"startDate": "2023-01-01"}}
    pnl_by_id = {"Q1": _synthetic_pnl(1), "Q2": _synthetic_pnl(2), "Q3": _synthetic_pnl(3)}

    fetch_batches = []
    fail_q2 = True

    def fake_fetch_daily_pnls(_session, alpha_ids, *, errors=None, **_kwargs):
        ids = list(alpha_ids)
        fetch_batches.append(ids)
        out = {}
        for aid in ids:
            if aid == "Q2" and fail_q2:
                if isinstance(errors, dict):
                    errors[aid] = RuntimeError("transient timeout")
            else:
                out[aid] = pnl_by_id[aid]
        return out

    monkeypatch.setattr(sm_workers.ml, "fetch_daily_pnls", fake_fetch_daily_pnls)
    monkeypatch.setattr(local_corr, "load_book_bundle", lambda **_kwargs: {"meta": {}, "series": {}})
    monkeypatch.setattr(local_corr, "load_anchor_bundle_cached", lambda **_kwargs: {"anchors": []})
    monkeypatch.setattr(
        local_corr,
        "score_pnl_local_corr",
        lambda aid, _pnl, *, region=None, end_day=None, **_kwargs: {
            "alpha_id": aid,
            "region": str(region).upper() if region else None,
            "end_day": end_day,
        },
    )

    engine = SimpleNamespace(root=tmp_path)

    # Tick 1: Q1 & Q2 complete, Q2 fails PnL fetch, arm c still pending.
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "Q1", "metrics": {"sharpe": 1.5}, "out_of_sample": oos},
        {"label": "b", "status": "COMPLETE", "alpha_id": "Q2", "metrics": {"sharpe": 1.5}, "out_of_sample": oos},
        {"label": "c", "status": "PENDING", "submission_attempted": True},
    ])
    sm_workers._step_quick_sim(engine, doc, object(), {})
    assert doc["rows"][0]["local_corr"]["alpha_id"] == "Q1"
    assert "local_corr" not in doc["rows"][1]
    assert fetch_batches == [["Q1", "Q2"]]

    # Tick 2: Q2 recovers and arm c completes -> retries Q2 and fetches Q3, skips cached Q1.
    fail_q2 = False
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "Q1", "metrics": {"sharpe": 1.5}, "out_of_sample": oos},
        {"label": "b", "status": "COMPLETE", "alpha_id": "Q2", "metrics": {"sharpe": 1.5}, "out_of_sample": oos},
        {"label": "c", "status": "COMPLETE", "alpha_id": "Q3", "metrics": {"sharpe": 1.5}, "out_of_sample": oos},
    ])
    sm_workers._step_quick_sim(engine, doc, object(), {})
    assert doc["state"] == "GATE_TRIAGE"
    assert fetch_batches == [["Q1", "Q2"], ["Q2", "Q3"]]
    assert [row["local_corr"]["alpha_id"] for row in doc["rows"]] == ["Q1", "Q2", "Q3"]


def test_quick_sim_rescores_when_test_start_changes(tmp_path, monkeypatch):
    """Changing test_start invalidates the cached local_corr entry to preserve the train firewall."""
    arms = [
        {"label": "a", "expression": "rank(close)", "settings": {"region": "USA", "testPeriod": "P1Y"}},
        {"label": "b", "expression": "rank(volume)", "settings": {"region": "USA", "testPeriod": "P1Y"}},
    ]
    doc = {
        "run_id": "run-firewall",
        "state": "AUTO_QUICK_SIM",
        "arms": arms,
        "records": [{"label": "a", "status": "QUEUED"}, {"label": "b", "status": "QUEUED"}],
    }
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers.ml, "fetch_daily_pnls", lambda _s, ids, **_kw: {aid: _synthetic_pnl(1) for aid in ids})
    monkeypatch.setattr(local_corr, "load_book_bundle", lambda **_kw: {"meta": {}, "series": {}})
    monkeypatch.setattr(local_corr, "load_anchor_bundle_cached", lambda **_kw: {"anchors": []})
    scored_end_days = []

    def fake_score(aid, _pnl, *, region=None, end_day=None, **_kw):
        scored_end_days.append((aid, end_day))
        return {"alpha_id": aid, "region": str(region).upper() if region else None, "end_day": end_day}

    monkeypatch.setattr(local_corr, "score_pnl_local_corr", fake_score)
    engine = SimpleNamespace(root=tmp_path)

    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "Q1", "metrics": {"sharpe": 1.5},
         "out_of_sample": {"train": {"sharpe": 1.5}, "test": {"startDate": "2023-01-01"}}},
        {"label": "b", "status": "PENDING", "submission_attempted": True},
    ])
    sm_workers._step_quick_sim(engine, doc, object(), {})
    assert scored_end_days == [("Q1", "2023-01-01")]

    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "Q1", "metrics": {"sharpe": 1.5},
         "out_of_sample": {"train": {"sharpe": 1.5}, "test": {"startDate": "2024-01-01"}}},
        {"label": "b", "status": "PENDING", "submission_attempted": True},
    ])
    sm_workers._step_quick_sim(engine, doc, object(), {})
    assert scored_end_days == [("Q1", "2023-01-01"), ("Q1", "2024-01-01")]
    assert doc["rows"][0]["local_corr"]["end_day"] == "2024-01-01"


def test_full_validate_records_prod_anchor_using_engine_root(tmp_path, monkeypatch):
    """_step_full_validate must auto-record PROD_CORRELATION anchor using engine.root without AttributeError."""
    from research_app import crowd_proxy

    doc = _full_doc(tmp_path)
    doc["settings"] = {"region": "EUR"}
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "F_ANCHOR"},
    ])
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_metrics", lambda *_, **__: {
        "id": "F_ANCHOR", "is": {"sharpe": 2.2}, "test": {"sharpe": 1.9},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_checks", lambda *_, **__: {
        "complete": True,
        "checks": {
            "SELF_CORRELATION": {"result": "PASS", "value": 0.20},
            "PROD_CORRELATION": {"result": "PASS", "value": 0.51},
        },
        "self_correlation": {"result": "PASS", "value": 0.20},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_self_correlation", lambda *_, **__: {"records": []})
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_recordsets", lambda *_, **__: {})
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", Mock())

    engine = SimpleNamespace(root=tmp_path)
    sm_workers._step_full_validate(engine, doc, object(), {})

    anchors = crowd_proxy.load_prod_anchors(research_dir=tmp_path)
    assert "F_ANCHOR" in anchors
    assert anchors["F_ANCHOR"]["max_prod"] == pytest.approx(0.51)
    assert anchors["F_ANCHOR"]["region"] == "EUR"

