"""Regression tests for bounded parallel recordsets and two-phase caller fan-out."""

from __future__ import annotations

import argparse
import json
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import requests

import machine_lib as ml
from brain_core import alphas as core_alphas
from research_app import alphas as cli_alphas, selection, sm_workers


def _json_response(payload=None, status=200, headers=None):
    resp = requests.Response()
    resp.status_code = status
    resp.headers.update(headers or {})
    resp._content = json.dumps(payload if payload is not None else {}).encode("utf-8")
    return resp


def _full_doc(tmp_path):
    settings = {"simulationMode": "QUICK", "testPeriod": "P1Y", "region": "USA"}
    arm = {"label": "a", "alpha_id": "Q1", "expression": "rank(close)", "settings": settings}
    path = tmp_path / "run-selection.json"
    manifest = selection.freeze(
        path,
        source="triage",
        rows=[arm],
        inputs={"run_id": "run"},
        window={"train_only": True},
    )
    return {
        "run_id": "run",
        "state": "AUTO_FULL_VALIDATE",
        "selection_frozen": True,
        "selection_path": str(path),
        "selection_id": manifest["selection_id"],
        "approved_arms": [{"label": "a", "alpha_id": "Q1"}],
        "arms": [arm],
    }


@pytest.mark.parametrize("names", [("daily-pnl", "turnover"), ("daily-pnl", "turnover", "coverage", "yearly-stats")])
def test_fetch_alpha_recordsets_runs_discovery_and_named_reads_concurrently(names):
    """Discovery and 2 or 4 named recordsets must overlap in one round-trip (fails if sequential)."""
    barrier = threading.Barrier(1 + len(names), timeout=2.0)

    def fake_get(url, **_kwargs):
        barrier.wait()
        if url.endswith("/recordsets"):
            return _json_response([{"name": names[0], "title": "First"}])
        name = url.rsplit("/", 1)[-1]
        return _json_response({"schema": {"properties": [{"name": "date"}]}, "records": [[name]], "count": 1})

    session = mock.Mock()
    session.get.side_effect = fake_get

    result = core_alphas.fetch_alpha_recordsets(session, "A1", names, max_wait_seconds=10.0)

    assert result["alpha_id"] == "A1"
    assert result["train_only_verified"] is False
    assert result["discovery"]["complete"] is True
    assert list(result["series"].keys()) == list(names)
    assert result["series"][names[0]]["advertised"] is True
    for other in names[1:]:
        assert result["series"][other]["advertised"] is False
        assert result["series"][other]["records"] == [[other]]


def test_fetch_alpha_recordsets_bounds_concurrency():
    """Concurrency stays bounded by _RECORDSET_MAX_WORKERS even when many names are requested."""
    names = tuple(f"series-{i}" for i in range(8))
    active = 0
    peak = 0
    lock = threading.Lock()

    def fake_get(url, **_kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            time.sleep(0.03)
            if url.endswith("/recordsets"):
                return _json_response([])
            return _json_response({"records": [], "count": 0})
        finally:
            with lock:
                active -= 1

    session = mock.Mock()
    session.get.side_effect = fake_get

    result = core_alphas.fetch_alpha_recordsets(session, "A1", names, max_wait_seconds=10.0)
    assert len(result["series"]) == len(names)
    assert 2 <= peak <= core_alphas._RECORDSET_MAX_WORKERS


def test_fetch_alpha_recordsets_isolates_requests_session_and_closes_on_auth_error(monkeypatch):
    """Real requests.Session uses per-thread isolated sessions and closes them even on AuthError."""
    shared = requests.Session()
    created = []
    seen_sessions = []
    lock = threading.Lock()

    def make_isolated(_src):
        sess = mock.MagicMock()

        def fake_get(url, **_kwargs):
            with lock:
                seen_sessions.append(sess)
            if url.endswith("/turnover"):
                return _json_response({"detail": "unauthorized"}, status=401)
            if url.endswith("/recordsets"):
                return _json_response([])
            return _json_response({"records": [], "count": 0})

        sess.get.side_effect = fake_get
        with lock:
            created.append(sess)
        return sess

    try:
        monkeypatch.setattr(core_alphas.auth, "isolated_session", make_isolated)
        with pytest.raises(ml.AuthError):
            core_alphas.fetch_alpha_recordsets(shared, "A1", ("daily-pnl", "turnover"), max_wait_seconds=10.0)
    finally:
        shared.close()

    assert len(created) >= 1
    assert seen_sessions
    assert all(s is not shared for s in seen_sessions)
    assert all(s.close.call_count == 1 for s in created)


def test_fetch_alpha_recordsets_does_not_isolate_mock_session(monkeypatch):
    """Mock sessions bypass auth.isolated_session so offline tests stay self-contained."""
    iso_mock = mock.Mock(side_effect=AssertionError("must not isolate mock session"))
    monkeypatch.setattr(core_alphas.auth, "isolated_session", iso_mock)
    session = mock.Mock()
    session.get.side_effect = lambda url, **_kw: (
        _json_response([]) if url.endswith("/recordsets") else _json_response({"records": [], "count": 0})
    )
    result = core_alphas.fetch_alpha_recordsets(session, "A1", ("daily-pnl", "turnover"), max_wait_seconds=0)
    assert set(result["series"]) == {"daily-pnl", "turnover"}
    iso_mock.assert_not_called()


def test_step_full_validate_runs_two_concurrent_phases_in_order(tmp_path, monkeypatch):
    """Phase 1 (metrics + checks) overlaps, then Phase 2 (self-corr + recordsets) overlaps."""
    doc = _full_doc(tmp_path)
    p1_barrier = threading.Barrier(2, timeout=2.0)
    p2_barrier = threading.Barrier(2, timeout=2.0)
    events = []
    lock = threading.Lock()

    def fake_metrics(_s, _aid, **_kw):
        p1_barrier.wait()
        with lock:
            events.append("p1_metrics")
        return {"id": "F1", "is": {"sharpe": 2.1, "bookSize": 1000.0}, "test": {"sharpe": 1.8}}

    def fake_checks(_s, _aid, **_kw):
        p1_barrier.wait()
        with lock:
            events.append("p1_checks")
        return {
            "complete": True,
            "checks": {"SELF_CORRELATION": {"result": "PASS", "value": 0.2}},
            "self_correlation": {"result": "PASS", "value": 0.2},
        }

    def fake_self_corr(_s, _aid, **_kw):
        p2_barrier.wait()
        with lock:
            events.append("p2_self_corr")
        return {"records": []}

    def fake_recordsets(_s, _aid, names, **_kw):
        p2_barrier.wait()
        with lock:
            events.append("p2_recordsets")
        assert tuple(names) == ("daily-pnl", "turnover")
        return {"alpha_id": "F1", "series": {}}

    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "F1"},
    ])
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_metrics", fake_metrics)
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_checks", fake_checks)
    monkeypatch.setattr(sm_workers.ml, "fetch_self_correlation", fake_self_corr)
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_recordsets", fake_recordsets)
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", mock.Mock())

    sm_workers._step_full_validate(SimpleNamespace(root=tmp_path), doc, object(), {})

    assert doc["state"] == "GATE_DESCRIBE"
    assert set(events[:2]) == {"p1_metrics", "p1_checks"}
    assert set(events[2:]) == {"p2_self_corr", "p2_recordsets"}


@pytest.mark.parametrize("gate_kind", ["failed_checks", "deferred_metrics", "id_mismatch", "prod_pending", "prod_error"])
def test_step_full_validate_skips_phase2_when_phase1_gates_block(tmp_path, monkeypatch, gate_kind):
    """Phase 2 must never run on failed checks, deferred/mismatched metrics, or unresolved PROD_CORRELATION."""
    doc = _full_doc(tmp_path)
    metrics_payload = {"id": "F1", "is": {"sharpe": 2.0}, "test": {"sharpe": 1.9}}
    checks_report = {
        "complete": True,
        "checks": {"SELF_CORRELATION": {"result": "PASS", "value": 0.2}},
        "self_correlation": {"result": "PASS", "value": 0.2},
    }
    if gate_kind == "failed_checks":
        checks_report["checks"]["LOW_SHARPE"] = {"result": "FAIL"}
    elif gate_kind == "deferred_metrics":
        metrics_payload["_deferred"] = True
    elif gate_kind == "id_mismatch":
        metrics_payload["id"] = "OTHER"
    elif gate_kind == "prod_pending":
        checks_report["checks"]["PROD_CORRELATION"] = {"result": "PENDING"}
    elif gate_kind == "prod_error":
        checks_report["checks"]["PROD_CORRELATION"] = {"result": "ERROR"}

    self_corr_mock = mock.Mock(side_effect=AssertionError("Phase 2 self_corr must not run"))
    recordsets_mock = mock.Mock(side_effect=AssertionError("Phase 2 recordsets must not run"))
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "F1"},
    ])
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_metrics", lambda *_, **__: metrics_payload)
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_checks", lambda *_, **__: checks_report)
    monkeypatch.setattr(sm_workers.ml, "fetch_self_correlation", self_corr_mock)
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_recordsets", recordsets_mock)
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", mock.Mock())

    sm_workers._step_full_validate(SimpleNamespace(root=tmp_path), doc, object(), {})

    self_corr_mock.assert_not_called()
    recordsets_mock.assert_not_called()
    if gate_kind == "failed_checks":
        assert doc["state"] == "REJECTED_AT_VALIDATION"
    elif gate_kind == "id_mismatch":
        assert doc["state"] == "FAILED"
    else:
        assert doc["state"] == "AUTO_FULL_VALIDATE"


@pytest.mark.parametrize("exc_cls", [ml.CaptchaRequired, ml.RateLimited, ml.ServiceError, requests.ConnectionError])
def test_step_full_validate_reraises_transient_recordset_errors(tmp_path, monkeypatch, exc_cls):
    """CaptchaRequired, RateLimited, ServiceError, and RequestException from recordsets must re-raise."""
    doc = _full_doc(tmp_path)
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "F1"},
    ])
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_metrics", lambda *_, **__: {
        "id": "F1", "is": {"sharpe": 2.0}, "test": {"sharpe": 1.8},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_checks", lambda *_, **__: {
        "complete": True, "checks": {}, "self_correlation": {"result": "PASS", "value": 0.2},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_self_correlation", lambda *_, **__: {"records": []})
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_recordsets", mock.Mock(side_effect=exc_cls("boom")))
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", mock.Mock())

    with pytest.raises(exc_cls):
        sm_workers._step_full_validate(SimpleNamespace(root=tmp_path), doc, object(), {})


def test_step_full_validate_ignores_other_brain_error_from_recordsets_and_closes_sessions(tmp_path, monkeypatch):
    """Non-transient BrainError from recordsets is ignored, and isolated sessions are closed."""
    doc = _full_doc(tmp_path)
    shared = requests.Session()
    created = []
    lock = threading.Lock()

    def make_isolated(_src):
        sess = mock.MagicMock()
        with lock:
            created.append(sess)
        return sess

    monkeypatch.setattr(sm_workers.ml, "isolated_session", make_isolated)
    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "F1"},
    ])
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_metrics", lambda *_, **__: {
        "id": "F1", "is": {"sharpe": 2.0}, "test": {"sharpe": 1.8},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_checks", lambda *_, **__: {
        "complete": True,
        "checks": {"SELF_CORRELATION": {"result": "PASS", "value": 0.2}},
        "self_correlation": {"result": "PASS", "value": 0.2},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_self_correlation", lambda *_, **__: {"records": []})
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_recordsets", mock.Mock(side_effect=ml.NotFound("no recordset")))
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", mock.Mock())

    try:
        sm_workers._step_full_validate(SimpleNamespace(root=tmp_path), doc, shared, {})
    finally:
        shared.close()

    assert doc["state"] == "GATE_DESCRIBE"
    assert len(created) >= 2
    assert all(s.close.call_count == 1 for s in created)


def test_step_full_validate_defers_on_phase2_correlation_pending(tmp_path, monkeypatch):
    """CorrelationPending raised in concurrent Phase 2 defers cleanly and preserves checks."""
    doc = _full_doc(tmp_path)
    checks_report = {
        "complete": True,
        "checks": {"SELF_CORRELATION": {"result": "PASS", "value": 0.2}},
        "self_correlation": {"result": "PASS", "value": 0.2},
    }
    pending = ml.CorrelationPending("self-correlation still running")
    pending.retry_after = 75

    monkeypatch.setattr(sm_workers.ml, "simulate_alphas", lambda *_, **__: [
        {"label": "a", "status": "COMPLETE", "alpha_id": "F1"},
    ])
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_metrics", lambda *_, **__: {
        "id": "F1", "is": {"sharpe": 2.0}, "test": {"sharpe": 1.8},
    })
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_checks", lambda *_, **__: checks_report)
    monkeypatch.setattr(sm_workers.ml, "fetch_self_correlation", mock.Mock(side_effect=pending))
    monkeypatch.setattr(sm_workers.ml, "fetch_alpha_recordsets", lambda *_, **__: {"alpha_id": "F1", "series": {}})
    monkeypatch.setattr(sm_workers.simulation_capabilities, "account_provenance", lambda _: {})
    monkeypatch.setattr(sm_workers, "_persist_worker_progress", mock.Mock())

    before = time.time()
    sm_workers._step_full_validate(SimpleNamespace(root=tmp_path), doc, object(), {})

    assert doc["state"] == "AUTO_FULL_VALIDATE"
    assert doc["full_alpha_id"] == "F1"
    assert doc["full_checks"] == checks_report
    assert doc["last_error"]["code"] == "CORRELATION_PENDING"
    assert doc["next_wake_at"] >= before + 75


def test_cmd_alpha_get_overlaps_all_requested_fetches_and_records_prod_anchor(tmp_path, monkeypatch):
    """cmd_alpha_get overlaps metrics, performance, recordsets, and correlations with bounded workers."""
    barrier = threading.Barrier(4, timeout=2.0)
    shared = requests.Session()
    created = []
    lock = threading.Lock()

    def make_isolated(_src):
        sess = mock.MagicMock()
        with lock:
            created.append(sess)
        return sess

    def fake_metrics(_s, _aid):
        barrier.wait()
        return {
            "id": "A1",
            "regular": {"code": "rank(close)"},
            "settings": {"region": "EUR"},
            "is": {"sharpe": 1.5, "checks": []},
        }

    def fake_perf(_s, _aid, **_kw):
        barrier.wait()
        return {
            "complete": True,
            "payload": {"stats": {"before": {"sharpe": 1.0}, "after": {"sharpe": 1.5}}},
            "next_poll_after_seconds": None,
        }

    def fake_recordsets(_s, _aid, _names, **_kw):
        barrier.wait()
        return {"alpha_id": "A1", "train_only_verified": False, "discovery": {}, "series": {}}

    def fake_self_corr(_s, _aid, **_kw):
        barrier.wait()
        return {"records": [], "raw_json_response": {"hidden": True}}

    def fake_prod_corr(_s, _aid, **_kw):
        return {"max": 0.42, "raw_json_response": {"hidden": True}}

    def fake_pp_corr(_s, _aid, **_kw):
        raise ml.PermissionDenied("level gated")

    recorded_anchors = []
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(cli_alphas, "with_session", lambda _a, fn: fn(shared))
    monkeypatch.setattr(cli_alphas.ml, "isolated_session", make_isolated)
    monkeypatch.setattr(cli_alphas.ml, "fetch_alpha_metrics", fake_metrics)
    monkeypatch.setattr(cli_alphas.ml, "fetch_merged_performance", fake_perf)
    monkeypatch.setattr(cli_alphas.ml, "fetch_alpha_recordsets", fake_recordsets)
    monkeypatch.setattr(cli_alphas.ml, "fetch_self_correlation", fake_self_corr)
    monkeypatch.setattr(cli_alphas.ml, "fetch_prod_correlation", fake_prod_corr)
    monkeypatch.setattr(cli_alphas.ml, "fetch_power_pool_correlation", fake_pp_corr)
    monkeypatch.setattr(
        cli_alphas,
        "_record_prod_anchor_best_effort",
        lambda aid, data, *, region=None, note=None: recorded_anchors.append((aid, data.get("max"), region)),
    )

    args = argparse.Namespace(
        alpha_id="A1",
        performance="summary",
        recordsets=["daily-pnl"],
        correlations=["self", "prod", "power-pool"],
        max_wait=10.0,
        team_id=None,
        competition_id=None,
    )
    try:
        doc = cli_alphas.cmd_alpha_get(args, None)
    finally:
        shared.close()

    assert doc["alpha_id"] == "A1"
    assert doc["merged_performance"]["complete"] is True
    assert doc["recordsets"]["alpha_id"] == "A1"
    assert list(doc["correlations"].keys()) == ["self", "prod", "power-pool"]
    assert doc["correlations"]["self"]["state"] == "available"
    assert "raw_json_response" not in doc["correlations"]["self"]
    assert doc["correlations"]["prod"]["state"] == "available"
    assert doc["correlations"]["power-pool"]["state"] == "level_gated"
    assert recorded_anchors == [("A1", 0.42, "EUR")]
    assert len(created) >= 1
    assert all(s.close.call_count == 1 for s in created)


def test_cmd_alpha_get_propagates_auth_error_from_correlation(tmp_path, monkeypatch):
    """AuthError raised by a correlation worker must propagate out of cmd_alpha_get."""
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(cli_alphas, "with_session", lambda _a, fn: fn(mock.Mock()))
    monkeypatch.setattr(cli_alphas.ml, "fetch_alpha_metrics", lambda _s, _aid: {
        "id": "A1", "regular": {"code": "rank(close)"}, "settings": {"region": "USA"}, "is": {"sharpe": 1.0},
    })
    monkeypatch.setattr(cli_alphas.ml, "fetch_self_correlation", mock.Mock(side_effect=ml.AuthError("expired")))

    args = argparse.Namespace(
        alpha_id="A1",
        performance=None,
        recordsets=None,
        correlations=["self"],
        max_wait=10.0,
        team_id=None,
        competition_id=None,
    )
    with pytest.raises(ml.AuthError):
        cli_alphas.cmd_alpha_get(args, None)
