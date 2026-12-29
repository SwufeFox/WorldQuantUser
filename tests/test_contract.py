#!/usr/bin/env python3
"""v4 Contract tests for the resident-daemon CLI toolchain.

Everything here runs offline without credentials or external network traffic.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import alpha_registry  # noqa: E402
import machine_lib as ml  # noqa: E402
import research_config as config_io  # noqa: E402
from research_app import app as cli_app  # noqa: E402
from research_app import description as cli_description  # noqa: E402
from research_app import parser as cli_parser  # noqa: E402


def run_cli(*args, input_text=None):
    """Run research_cli.py in a subprocess with BRAIN_* credentials stripped."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("BRAIN_")}
    return subprocess.run(
        [sys.executable, str(ROOT / "research_cli.py"), *args],
        capture_output=True, encoding="utf-8", cwd=str(ROOT), env=env, input=input_text,
    )


def invoke(*args):
    """Invoke CLI in-process, returning (exit_code, stdout, stderr)."""
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = cli_app.main(list(args))
    return code, stdout.getvalue(), stderr.getvalue()


def test_brief_focus_can_find_claims_outside_recent_and_protects_claim_file(tmp_path):
    path = tmp_path / "claims.jsonl"
    rows = [{"claim": "known duplicate", "evidence": ["alpha Alpha001"]}, {"claim": "recent"}]
    original = "\n".join(json.dumps(row) for row in rows) + "\n"
    path.write_text(original, encoding="utf-8")
    args = ("--research-dir", str(tmp_path), "brief", "--top", "1", "--alpha", "Alpha001")
    code, stdout, stderr = invoke(*args)
    assert code == 0, (stdout, stderr)
    claims = json.loads(stdout)["data"]["claims"]
    assert claims["recent"][0]["claim"] == "recent"
    assert claims["alpha_focus"]["items"][0]["claim"] == "known duplicate"
    code, stdout, _ = invoke(*args, "--save", str(path))
    assert code != 0 and json.loads(stdout)["error"]["code"] == "INVALID_INPUT"
    code, stdout, _ = invoke("--research-dir", str(tmp_path), "help", "brief", "--save", str(path))
    assert code != 0 and json.loads(stdout)["error"]["code"] == "INVALID_INPUT"
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(("days", "error"), [("nan", "USAGE"), ("inf", "USAGE"),
                                             ("1000000000", "INVALID_INPUT")])
def test_brief_rejects_an_invalid_window(tmp_path, days, error):
    code, stdout, _ = invoke("--research-dir", str(tmp_path), "brief", "--days", days)
    assert code != 0 and json.loads(stdout)["error"]["code"] == error


@pytest.mark.parametrize("scenario", [
    "pending", "failed", "dry", "active", "no-run", "unverified",
    "advisory-null", "advisory-pending", "advisory-failed", "advisory-duplicate",
    "required-null", "ambiguous-advisory",
])
def test_alpha_submit_command(tmp_path, monkeypatch, scenario):
    import workspace_db
    from research_app import alphas

    alpha_id = "ALPHA123"
    names = ("SELF_CORRELATION", "PROD_CORRELATION", "REGULAR_SUBMISSION", "DATA_DIVERSITY")
    checks = {name: {"result": "PASS", "value": 0.26} for name in names}
    blockers = {
        "failed": "DATA_DIVERSITY",
        "pending": "REGULAR_SUBMISSION",
        "advisory-failed": "OSMOSIS_ALLOCATION",
        "required-null": "SELF_CORRELATION",
        "ambiguous-advisory": "MATCHES_THEMES",
    }
    if scenario == "pending":
        del checks["REGULAR_SUBMISSION"]
    if scenario == "failed":
        checks["DATA_DIVERSITY"]["result"] = "FAIL"
    if scenario == "required-null":
        checks["SELF_CORRELATION"]["result"] = None
    if scenario.startswith("advisory-") and scenario != "advisory-duplicate":
        checks.update({"MATCHES_THEMES": {"result": None, "themes": []},
                       "MATCHES_PYRAMID": None, "OSMOSIS_ALLOCATION": {"value": None}})
    if scenario == "advisory-pending":
        checks["MATCHES_THEMES"]["result"] = "PENDING"
    if scenario == "advisory-failed":
        checks["OSMOSIS_ALLOCATION"]["result"] = "FAIL"
    if scenario == "advisory-duplicate":
        checks = [{"name": name, **record} for name, record in checks.items()] + [
            {"name": "MATCHES_THEMES", "result": "PASS", "themes": [{"name": "Pyramid"}], "multiplier": 1.6},
            {"name": "MATCHES_THEMES", "result": "WARNING", "themes": [{"name": "Power Pool"}], "multiplier": 1.0},
        ]
    if scenario == "ambiguous-advisory":
        checks = [{"name": name, **record} for name, record in checks.items()] + [
            {"name": "MATCHES_THEMES", "result": None},
            {"name": "MATCHES_THEMES", "result": "FAIL"},
        ]
    before = {"id": alpha_id, "status": "ACTIVE" if scenario == "active" else "UNSUBMITTED",
              "settings": {"simulationMode": "FULL"}, "regular": {"code": "rank(close)"},
              "is": {"sharpe": 2.0, "fitness": 1.2}}
    after = {**before, "status": "SUBMITTED" if scenario == "unverified" else "ACTIVE",
             "dateSubmitted": "2026-11-27T01:00:00Z"}
    session = mock.Mock()
    monkeypatch.setattr(alphas, "with_session", lambda _args, work: work(session))
    monkeypatch.setattr(ml, "agent_submit_allowed", lambda: True)
    monkeypatch.setattr(ml, "fetch_alpha_checks", mock.Mock(return_value={"complete": True, "checks": checks}))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", mock.Mock(side_effect=[before, after]))
    monkeypatch.setattr(ml, "fetch_daily_pnl", mock.Mock(return_value={}))

    def submit(_session, _aid, *, on_event, **_kwargs):
        on_event({"event": "submit_posting", "alpha_id": alpha_id})
        return {"submission": "CONFIRMED", "post_attempted": True, "status": "ACTIVE", "submitted": True}

    post = mock.Mock(side_effect=submit)
    monkeypatch.setattr(ml, "submit_alpha", post)
    flags = () if scenario == "dry" else ("--yes",)
    code, stdout, stderr = invoke("--research-dir", str(tmp_path), "alpha", "submit", alpha_id, *flags)
    report = json.loads(stdout)
    if scenario in blockers or scenario == "unverified":
        assert code != 0, stderr
        assert report["ok"] is False
        details = report["error"]["details"]
        if scenario == "unverified":
            post.assert_called_once()
            assert details["status"] == "SUBMITTED" and not details["submitted"]
            assert list((tmp_path / "submissions").glob("*.json"))
        else:
            post.assert_not_called()
            assert details["blocking"] == [blockers[scenario]]
        assert workspace_db.list_metadata_logs(tmp_path / "metadata-log.jsonl") == []
        return
    assert code == 0, (stdout, stderr)
    data = report["data"]
    if scenario == "dry":
        post.assert_not_called()
        assert set(data["submission_checks"]) == set(names)
        assert data["checks_complete"] and not data["blocking"] and not data["submitted"]
        assert workspace_db.list_metadata_logs(tmp_path / "metadata-log.jsonl") == []
        return
    if scenario == "active":
        post.assert_not_called()
        assert data["already_active"] and data["reason"] == "already ACTIVE"
    else:
        post.assert_called_once()
    if scenario == "advisory-null":
        assert data["checks_complete"] and not data["blocking"]
        assert data["checks"]["MATCHES_THEMES"] == {"result": None, "themes": []}
        assert data["checks"]["MATCHES_PYRAMID"] == {"result": None}
        assert data["checks"]["OSMOSIS_ALLOCATION"] == {"value": None}
    if scenario == "advisory-duplicate":
        assert data["checks_complete"] and not data["blocking"]
        assert [record["multiplier"] for record in data["checks"]["MATCHES_THEMES"]["observations"]] == [1.6, 1.0]
    assert data["status"] == "ACTIVE" and data["submitted"]
    assert data["reconciliation"]["runs"]["matched"] == []
    ledger, = alpha_registry.load_entries(tmp_path / "alpha-registry.jsonl")
    assert (ledger["status"], ledger["verdict"]) == ("ACTIVE", "submitted")
    assert ledger["metrics"]["sharpe"] == 2.0
    if scenario == "no-run":
        assert set(ledger["checks"]) == set(names)
    shelf_map = {}
    for ev in workspace_db.list_shelf_events(tmp_path / "submit-buffer.jsonl"):
        workspace_db.apply_shelf_event(shelf_map, ev)
    shelf = shelf_map[alpha_id]
    assert shelf["status"] == "SUBMITTED" and shelf["state"] == "consumed"
    if scenario == "no-run":
        assert shelf["self_correlation"] == 0.26 and shelf["production_correlation"] == 0.26
        assert shelf["date_submitted"] == after["dateSubmitted"]
    meta_rows = workspace_db.list_metadata_logs(tmp_path / "metadata-log.jsonl")
    assert len(meta_rows) == 1 and meta_rows[0]["event"] == "submission_confirmed"


@pytest.mark.parametrize("verdict", ["ERROR", "PENDING"])
def test_forced_unverified_prod_requires_separate_confirmation_and_is_auditable(tmp_path, monkeypatch, verdict):
    import workspace_db
    from research_app import alphas, state_machine

    alpha_id = "ALPHA123"
    engine = state_machine.StateMachineEngine(tmp_path)
    doc = engine.propose({"name": "audit-test", "design": "explore", "idea": "Audit submit decision",
                          "arms": [{"label": "arm", "expression": "rank(close)"}]})
    doc = engine.load_run_raw(doc["run_id"])
    doc.update(state="GATE_CONFIRM_SUBMIT", full_alpha_id=alpha_id, selection_frozen=True)
    engine.save_run(doc)
    before = {"id": alpha_id, "status": "UNSUBMITTED", "settings": {"simulationMode": "FULL"},
              "regular": {"code": "rank(close)"}, "is": {"sharpe": 2.0, "fitness": 1.2}}
    active = {**before, "status": "ACTIVE", "dateSubmitted": "2026-12-05T01:00:00Z"}
    checks = {name: {"result": "PASS"} for name in alphas.SUBMISSION_CHECKS}
    checks["PROD_CORRELATION"] = {"result": verdict}
    expected = {"PROD_CORRELATION": verdict}
    monkeypatch.setattr(alphas, "with_session", lambda _args, work: work(object()))
    monkeypatch.setattr(ml, "agent_submit_allowed", lambda: True)
    monkeypatch.setattr(ml, "fetch_alpha_checks", mock.Mock(return_value={"complete": True, "checks": checks}))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", mock.Mock(side_effect=[before, before, active, active]))
    monkeypatch.setattr(ml, "fetch_daily_pnl", mock.Mock(return_value={}))

    def submit(_session, _id, *, on_event, **_kw):
        assert json.loads(alphas._submission_path(alpha_id).read_text())["unverified_checks"] == expected
        on_event({"event": "submit_posting"})
        return {"submission": "CONFIRMED", "post_attempted": True}

    post = mock.Mock(side_effect=submit)
    monkeypatch.setattr(ml, "submit_alpha", post)
    call = ("--research-dir", str(tmp_path), "alpha", "submit", alpha_id, "--yes", "--force")

    code, stdout, _ = invoke(*call)
    error = json.loads(stdout)["error"]
    assert code != 0 and error["code"] == "CONFIRM_REQUIRED"
    assert error["details"]["unverified_checks"] == expected
    post.assert_not_called()
    assert not alphas._submission_path(alpha_id).exists()

    code, stdout, _ = invoke(*call, "--confirm-unverified-prod")
    assert code == 0
    assert json.loads(stdout)["data"]["unverified_checks"] == expected
    assert engine.inspect_run(doc["run_id"])["unverified_checks"] == expected
    code, stdout, _ = invoke(*call)
    assert code == 0 and json.loads(stdout)["data"]["unverified_checks"] == expected
    post.assert_called_once()
    meta_rows = workspace_db.list_metadata_logs(tmp_path / "metadata-log.jsonl")
    assert len(meta_rows) == 1 and meta_rows[0]["unverified_checks"] == expected


def test_alpha_submit_disabled_before_auth(tmp_path, monkeypatch):
    from research_app import alphas

    monkeypatch.setattr(ml, "agent_submit_allowed", lambda: False)
    with mock.patch.object(alphas, "with_session") as session:
        code, stdout, _ = invoke("--research-dir", str(tmp_path), "alpha", "submit", "ALPHA123", "--yes")
    session.assert_not_called()
    assert code == 7 and json.loads(stdout)["error"]["code"] == "SUBMIT_DISABLED"


def test_alpha_submit_refuses_unverified_initial_status(tmp_path, monkeypatch):
    from research_app import alphas

    monkeypatch.setattr(alphas, "with_session", lambda _args, work: work(object()))
    monkeypatch.setattr(ml, "agent_submit_allowed", lambda: True)
    monkeypatch.setattr(ml, "fetch_alpha_metrics", lambda _session, alpha_id: {"id": alpha_id})
    with mock.patch.object(ml, "submit_alpha") as post:
        code, stdout, _ = invoke("--research-dir", str(tmp_path), "alpha", "submit", "ALPHA123", "--yes")
    post.assert_not_called()
    assert code == 4
    assert json.loads(stdout)["error"]["code"] == "SERVICE_ERROR"
    assert not list(tmp_path.glob("submissions/*.json"))


def test_repeated_cli_calls_isolate_lists_and_workspace_defaults(tmp_path):
    parser = cli_parser.application_parser()
    first = parser.parse_args(["lint", "--offline"])
    first.files.append("previous-file")
    first.expr.append("rank(close)")
    second = parser.parse_args(["lint", "--offline"])
    assert not second.files and not second.expr

    for name in ("first", "second"):
        directory = tmp_path / name
        code, stdout, _ = invoke("--research-dir", str(directory), "inbox")
        assert code == 0
        assert Path(json.loads(stdout)["data"]["research_dir"]) == directory.resolve()


@pytest.mark.parametrize("limit", ["0", "-0.1", "1.01"])
def test_shelf_plan_rejects_invalid_threshold_even_when_empty(tmp_path, limit):
    code, stdout, _ = invoke("--research-dir", str(tmp_path), "shelf", "plan", "--max-correlation", limit)
    assert code != 0
    assert json.loads(stdout)["error"]["code"] == "INVALID_INPUT"


def test_shelf_plan_compares_unrounded_train_correlations_at_the_earlier_boundary(tmp_path):
    from datetime import date, timedelta
    import pnl_store

    days = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(180)]
    registry = tmp_path / "custom.jsonl"
    registry.write_text("".join(json.dumps({
        "alpha_id": aid, "out_of_sample": {"test": {"startDate": cutoff}},
    }) + "\n" for aid, cutoff in [("A", days[120]), ("B", days[160])]), encoding="utf-8")
    path = tmp_path / "custom-shelf.jsonl"
    path.write_text("".join(json.dumps({"event": "shelved", "alpha_id": aid,
                                        "train": {"sharpe": weight}}) + "\n"
                            for aid, weight in [("A", 3), ("B", 2), ("C", 1)]), encoding="utf-8")
    x = {day: (-1.0) ** i for i, day in enumerate(days)}
    rho = -0.59998
    y = {day: rho * x[day] + (1 - rho ** 2) ** 0.5 * (-1.0) ** (i // 2)
         for i, day in enumerate(days)}
    for i, day in enumerate(days[120:]):
        x[day] = y[day] = 1e8 * (i + 1)
    pnl_store.write_pnl_many(tmp_path / "pnl", [("A", x, {}), ("B", y, {}), ("C", x, {})])

    def run(command, *flags):
        code, stdout, stderr = invoke("--research-dir", str(tmp_path), "shelf", command,
                                      "--registry", str(registry), "--buffer", str(path), *flags)
        assert code == 0, (stdout, stderr)
        return json.loads(stdout)["data"]["submission_plan"]

    strict = run("plan", "--max-correlation", "0.59")
    assert strict["threshold"] == 0.59
    assert strict["selected"] == ["A"]
    assert strict["excluded"][0]["conflicts"][0]["rho"] == pytest.approx(rho)
    relaxed = run("plan", "--max-correlation", "0.60")
    assert relaxed["selected"] == ["A", "B"]
    assert relaxed["unknown_pairs"] == [["A", "C"], ["B", "C"]]
    assert run("plan") == run("list")


def test_shelf_sync_uses_platform_status_and_is_idempotent(tmp_path, monkeypatch):
    from research_app import buffer_cmd

    path = tmp_path / "submit-buffer.jsonl"
    for alpha_id in ("ACTIVE1", "OTHER2"):
        buffer_cmd._append(path, {"event": "shelved", "alpha_id": alpha_id, "status": "UNSUBMITTED",
                                  "at": "2026-10-01", "eligible": True})
    monkeypatch.setattr(buffer_cmd, "with_session", lambda _args, work: work(object()))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", lambda _session, alpha_id: {
        "id": alpha_id, "status": "ACTIVE" if alpha_id == "ACTIVE1" else "UNSUBMITTED"})
    for expected in (2, 0):
        code, stdout, stderr = invoke("--research-dir", str(tmp_path), "shelf", "sync")
        assert code == 0, (stdout, stderr)
        assert json.loads(stdout)["data"]["updated"] == expected
    import workspace_db

    shelf = {}
    for ev in workspace_db.list_shelf_events(path):
        workspace_db.apply_shelf_event(shelf, ev)
    assert shelf["ACTIVE1"]["status"] == "SUBMITTED" and shelf["ACTIVE1"]["state"] == "consumed"
    assert shelf["OTHER2"]["status"] == "UNSUBMITTED" and shelf["OTHER2"].get("state") is None


def test_shelf_sync_filters_active_by_default_and_supports_all_flag(tmp_path, monkeypatch):
    from research_app import buffer_cmd

    path = tmp_path / "submit-buffer.jsonl"
    for alpha_id in ("DONE1", "DROP1", "OPEN1", "OPEN2"):
        buffer_cmd._append(path, {"event": "shelved", "alpha_id": alpha_id, "status": "UNSUBMITTED",
                                  "at": "2026-10-01", "eligible": True})
    buffer_cmd._append(path, {"event": "consumed", "alpha_id": "DONE1", "at": "2026-10-02"})
    buffer_cmd._append(path, {"event": "dropped", "alpha_id": "DROP1", "at": "2026-10-02"})

    fetched = []
    session_calls = []

    def fake_session(_args, work):
        session_calls.append(True)
        return work(object())

    def fake_fetch(_session, alpha_id):
        fetched.append(alpha_id)
        return {"id": alpha_id, "status": "ACTIVE" if alpha_id.startswith("OPEN") else "UNSUBMITTED"}

    monkeypatch.setattr(buffer_cmd, "with_session", fake_session)
    monkeypatch.setattr(ml, "fetch_alpha_metrics", fake_fetch)

    code, stdout, stderr = invoke("--research-dir", str(tmp_path), "shelf", "sync")
    assert code == 0, (stdout, stderr)
    data = json.loads(stdout)["data"]
    assert data["count"] == 2
    assert data["updated"] == 2
    assert data["complete"] is True
    assert [row["alpha_id"] for row in data["rows"]] == ["OPEN1", "OPEN2"]
    assert sorted(fetched) == ["OPEN1", "OPEN2"]
    assert len(session_calls) == 1

    # Now all entries are closed (consumed or dropped); default sync must not open a session.
    fetched.clear()
    code, stdout, stderr = invoke("--research-dir", str(tmp_path), "shelf", "sync")
    assert code == 0, (stdout, stderr)
    empty_data = json.loads(stdout)["data"]
    assert empty_data == {"path": str(path), "count": 0, "updated": 0, "complete": True, "rows": []}
    assert fetched == []
    assert len(session_calls) == 1

    # Opting into --all re-syncs consumed and dropped history too.
    code, stdout, stderr = invoke("--research-dir", str(tmp_path), "shelf", "sync", "--all")
    assert code == 0, (stdout, stderr)
    all_data = json.loads(stdout)["data"]
    assert all_data["count"] == 4
    assert all_data["complete"] is True
    assert [row["alpha_id"] for row in all_data["rows"]] == ["DONE1", "DROP1", "OPEN1", "OPEN2"]
    assert sorted(fetched) == ["DONE1", "DROP1", "OPEN1", "OPEN2"]
    assert len(session_calls) == 2


def test_shelf_sync_fetches_concurrently_outside_submission_lock_and_preserves_order(tmp_path, monkeypatch):
    from contextlib import contextmanager
    import threading
    import time
    import cache_store
    from research_app import alphas, buffer_cmd

    path = tmp_path / "submit-buffer.jsonl"
    for alpha_id in ("A1", "A2", "A3", "A4", "bad id!"):
        buffer_cmd._append(path, {"event": "shelved", "alpha_id": alpha_id, "status": "UNSUBMITTED",
                                  "at": "2026-10-01", "eligible": True})

    active_locks = set()
    lock_guard = threading.Lock()
    locks_seen_during_fetch = []
    submission_locks_acquired = []
    real_file_lock = cache_store.file_lock

    @contextmanager
    def tracking_file_lock(lock_path, *args, **kwargs):
        with real_file_lock(lock_path, *args, **kwargs):
            with lock_guard:
                active_locks.add(lock_path)
                if lock_path.endswith(".json.lock"):
                    submission_locks_acquired.append(lock_path)
            try:
                yield
            finally:
                with lock_guard:
                    active_locks.discard(lock_path)

    barrier = threading.Barrier(4, timeout=5.0)
    fetched = []
    delays = {"A1": 0.04, "A2": 0.02, "A3": 0.01, "A4": 0.0}

    def fake_fetch(_session, alpha_id):
        with lock_guard:
            fetched.append(alpha_id)
            sub_lock = str(alphas._submission_path(alpha_id)) + ".lock"
            locks_seen_during_fetch.append(sub_lock in active_locks)
        barrier.wait()
        time.sleep(delays[alpha_id])
        return {"id": alpha_id, "status": "UNSUBMITTED"}

    monkeypatch.setattr(cache_store, "file_lock", tracking_file_lock)
    monkeypatch.setattr(buffer_cmd, "with_session", lambda _args, work: work(object()))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", fake_fetch)

    code, stdout, stderr = invoke("--research-dir", str(tmp_path), "shelf", "sync", "--workers", "4")
    assert code == 0, (stdout, stderr)
    data = json.loads(stdout)["data"]
    assert data["count"] == 5
    assert data["complete"] is False
    assert [row["alpha_id"] for row in data["rows"]] == ["A1", "A2", "A3", "A4", "bad id!"]
    assert data["rows"][-1]["error"]["code"] == "INVALID_INPUT"
    assert sorted(fetched) == ["A1", "A2", "A3", "A4"]
    assert locks_seen_during_fetch == [False, False, False, False]
    assert len(submission_locks_acquired) == 4


def test_shelf_sync_propagates_auth_error_and_cancels_remaining_work(tmp_path, monkeypatch):
    import threading
    import time
    from research_app import buffer_cmd

    path = tmp_path / "submit-buffer.jsonl"
    ids = [f"AUTH{i}" for i in range(1, 9)]
    for alpha_id in ids:
        buffer_cmd._append(path, {"event": "shelved", "alpha_id": alpha_id, "status": "UNSUBMITTED",
                                  "at": "2026-10-01", "eligible": True})

    started = []
    guard = threading.Lock()

    def fake_fetch(_session, alpha_id):
        with guard:
            started.append(alpha_id)
        if alpha_id == "AUTH1":
            raise ml.AuthError("session expired")
        time.sleep(0.05)
        return {"id": alpha_id, "status": "UNSUBMITTED"}

    monkeypatch.setattr(buffer_cmd, "with_session", lambda _args, work: work(object()))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", fake_fetch)

    code, stdout, stderr = invoke("--research-dir", str(tmp_path), "shelf", "sync", "--workers", "2")
    assert code != 0
    payload = json.loads(stdout)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "AUTH_FAILED"
    assert len(started) < len(ids)


def test_probe_cli_validates_scope_and_supports_empty_ledger(tmp_path):
    code, stdout, _ = invoke("--research-dir", str(tmp_path), "ledger", "probe", "--scope", "bad")
    assert code != 0
    assert json.loads(stdout)["error"]["code"] == "INVALID_INPUT"
    code, stdout, _ = invoke("--research-dir", str(tmp_path), "ledger", "probe", "--scope", "HKG/TOP800/d1")
    assert code == 0
    result = json.loads(stdout)["data"]
    assert result["attempts"] == 0 and result["metrics_scope"] == "train"


def test_labs_ticket_cli_round_trip(tmp_path):
    prefix = ("--research-dir", str(tmp_path), "labs")

    def call(*args):
        code, stdout, stderr = invoke(*prefix, *args)
        assert code == 0, (stdout, stderr)
        payload = json.loads(stdout)
        assert payload["ok"] is True
        return payload["data"]

    ticket = call("open", "--trigger", "distribution", "--region", "USA", "--universe", "TOP3000",
                  "--delay", "1", "--fields", "close", "--question", "How often does close update?",
                  "--expect", "daily update rate", "--branch", "sparse -> examine events")
    ticket_id = ticket["ticket_id"]
    projection = call("list", "--status", "open", "--field", "close")["tickets"][0]
    assert projection["ticket_id"] == ticket_id
    assert "notebook_snippet" not in projection
    assert call("show", ticket_id)["notebook_snippet"]
    assert call("resolve", ticket_id, "--summary", "The daily update rate is 0.02.")["status"] == "RESOLVED"
    assert call("list", "--status", "open")["count"] == 0


def test_breed_loads_database_run_by_id(tmp_path, monkeypatch):
    import workspace_db
    from research_app import breeding

    source = {"run_id": "db-source", "state": "GATE_TRIAGE", "track": "REGULAR",
              "arms": [], "rows": [], "records": [], "request_fingerprint": "source-fingerprint"}
    workspace_db.upsert_run(source, research_dir=tmp_path)

    def generation(batch, history, *, seed, limit):
        assert batch == source
        assert (seed, limit) == (17, 2)
        return [{"label": "offspring", "expression": "rank(close)"}], {}

    monkeypatch.setattr(breeding, "generation", generation)
    output = tmp_path / "offspring.json"
    code, stdout, stderr = invoke("--research-dir", str(tmp_path), "ledger", "breed", "db-source",
                                  "--out", str(output), "--seed", "17", "--limit", "2")
    assert code == 0, (stdout, stderr)
    assert json.loads(output.read_text(encoding="utf-8"))["breeding_source"]["run_id"] == "db-source"


class SchemaAndCliContractTests(unittest.TestCase):
    def test_schema_is_v4_single_json_document(self):
        proc = run_cli("schema")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        data = payload["data"]
        self.assertEqual(data["version"], "4.0.0")
        for key in ("exit_codes", "error_codes", "research_file",
                    "settings_defaults", "credentials", "commands"):
            self.assertIn(key, data)
        self.assertEqual(data["exit_codes"]["CONFIRM_REQUIRED"], 2)
        self.assertEqual(data["exit_codes"]["ACCESS_DENIED"], 3)
        self.assertEqual(data["exit_codes"]["SESSION_BUSY"], 4)
        self.assertEqual(data["exit_codes"]["GATE_SKIPPED"], 8)
        self.assertIn("--fail-on-skip", data["offline_tools"]["gate_arms"]["usage"])

    def test_help_discovers_both_offline_gate_tools(self):
        proc = run_cli("help")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(set(json.loads(proc.stdout)["data"]["offline_tools"]), {"prior_gate", "gate_arms"})

    def test_v4_commands_present_in_schema_and_parser(self):
        parser = cli_parser.build_parser()
        self.assertEqual(parser.parse_args(["daemon", "status"]).timeout, 15)
        self.assertEqual(parser.parse_args(["daemon", "status", "--timeout", "25"]).timeout, 25)
        v4_cmds = (
            ("propose",),
            ("inbox",),
            ("runs",),
            ("inspect", "run-1"),
            ("act", "run-1", "approve-full"),
            ("cancel", "run-1"),
            ("wait",),
            ("ledger", "breed", "run-1", "--out", "offspring.json", "--seed", "1", "--limit", "2"),
            ("daemon", "migrate"),
            ("daemon", "status"),
            ("daemon", "config"),
            ("daemon", "ping"),
            ("daemon", "reload"),
            ("book", "list"),
            ("wave", "gate", "spec.json"),
            ("gm", "spec", "spec.json"),
            ("shelf", "list"),
            ("shelf", "plan"),
            ("labs", "list"),
            ("labs", "suggest", "--limit", "5"),
        )
        schema_doc = json.loads(run_cli("schema").stdout)["data"]
        listed = set(schema_doc["commands"]["subcommands"])
        self.assertEqual(len(listed), 25)
        for name in ("propose", "inbox", "runs", "inspect", "act", "cancel",
                     "wait", "daemon", "book", "ledger", "wave", "gm", "shelf"):
            self.assertIn(name, listed)

        for argv in v4_cmds:
            with self.subTest(argv=argv):
                cmd_schema = json.loads(run_cli("schema", *argv[:1]).stdout)
                self.assertTrue(cmd_schema["ok"])
                parsed = parser.parse_args(argv)
                self.assertEqual(parsed.command, argv[0])

    def test_removed_v3_commands_fail_cleanly_with_usage(self):
        for argv in (
            ("campaign", "status"),
            ("probe", "spec.json"),
            ("simulate", "rank(close)"),
            ("resume", "batch.json"),
            ("triage", "CAND1"),
            ("promote", "batch.json"),
            ("buffer", "list"),
            ("act", "RUN1", "submit", "--yes"),
            # alpha describe was reinstated in 4.x: it now journals to metadata-log.jsonl.
            ("alpha", "cancel-sim", "S1"),
        ):
            with self.subTest(argv=argv):
                code, stdout, _stderr = invoke(*argv)
                self.assertEqual(code, 2)
                err = json.loads(stdout)
                self.assertFalse(err["ok"])
                self.assertEqual(err["error"]["code"], "USAGE")

    def test_v4_help_omits_removed_v3_triage_and_promote_notices(self):
        code, stdout, stderr = invoke("help", "book")
        self.assertEqual(code, 0, stderr)
        book_commands = json.loads(stdout)["data"]["commands"]
        code_l, stdout_l, stderr_l = invoke("help", "ledger")
        self.assertEqual(code_l, 0, stderr_l)
        ledger_commands = json.loads(stdout_l)["data"]["commands"]
        for table, name, expected_help in (
            (book_commands, "marginal", "Slope vs the book's actual change."),
            (ledger_commands, "benchmark", "Internal fitness vs the platform's."),
            (book_commands, "health", "Per-member contribution to the book."),
        ):
            with self.subTest(command=name):
                summary = table[name]
                self.assertEqual(summary, expected_help)
                self.assertNotIn("triage", summary.lower())
                self.assertNotIn("promote", summary.lower())

        code, stdout, stderr = invoke("help", "alpha", "prod-corr")
        self.assertEqual(code, 0, stderr)
        prod_corr_help = json.loads(stdout)["data"]
        description = prod_corr_help.get("description", "")
        self.assertNotIn("promote", description.lower())
        self.assertNotIn("triage", description.lower())
        self.assertNotIn("--pc-distribution", description.lower())
        self.assertIn("production correlation archive JSON", description)

        save_archive_opt = next(
            opt for opt in prod_corr_help["options"]
            if "--save-archive" in opt.get("flags", [])
        )
        self.assertEqual(
            save_archive_opt["help"],
            "Save the production correlation distribution archive JSON.",
        )
        self.assertNotIn("promote", save_archive_opt["help"].lower())
        self.assertNotIn("triage", save_archive_opt["help"].lower())
        self.assertNotIn("--pc-distribution", save_archive_opt["help"].lower())

    def test_version_and_wait_aliases(self):
        proc = run_cli("--version")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("4.0.0", proc.stdout)

        parser = cli_parser.build_parser()
        for argv, dest, expected_default in (
            (("wait",), "max_wait", 30.0),
            (("alpha", "get", "SYNTHETIC"), "max_wait", 180.0),
            (("alpha", "check", "SYNTHETIC"), "max_wait", 180.0),
            (("ledger", "sync"), "max_wait_seconds", 300.0),
        ):
            parsed = parser.parse_args(argv)
            self.assertEqual(getattr(parsed, dest), expected_default)
            for flag in ("--max-wait", "--max-wait-seconds"):
                override = parser.parse_args((*argv, flag, "2.5"))
                self.assertEqual(getattr(override, dest), 2.5)

    def test_catalog_scope_args_contract(self):
        parser = cli_parser.build_parser()
        schema = cli_parser.describe_parser(parser)
        catalog_schema = schema["subcommands"]["catalog"]["subcommands"]

        optional_with_instrument = (
            "datasets", "find", "fields", "concepts",
            "verify", "field-audit", "scout",
        )
        for subcmd in optional_with_instrument:
            parsed = parser.parse_args(("catalog", subcmd))
            self.assertEqual(parsed.region, ml.DEFAULT_SETTINGS["region"])
            self.assertEqual(parsed.universe, ml.DEFAULT_SETTINGS["universe"])
            self.assertEqual(parsed.delay, ml.DEFAULT_SETTINGS["delay"])
            self.assertEqual(parsed.instrument_type, ml.DEFAULT_SETTINGS["instrumentType"])

            override = parser.parse_args((
                "catalog", subcmd,
                "--region", "eur",
                "--universe", "top1200",
                "--delay", "0",
                "--instrument-type", "equity",
            ))
            self.assertEqual(override.region, "EUR")
            self.assertEqual(override.universe, "TOP1200")
            self.assertEqual(override.delay, 0)
            self.assertEqual(override.instrument_type, "EQUITY")

        with self.assertRaises(cli_app.CliError) as missing_scope:
            parser.parse_args(("catalog", "inventory"))
        self.assertEqual(missing_scope.exception.code, "USAGE")

        inv = parser.parse_args(("catalog", "inventory", "--region", "eur", "--universe", "top1200"))
        self.assertEqual(inv.region, "EUR")
        self.assertEqual(inv.universe, "TOP1200")
        self.assertEqual(inv.delay, ml.DEFAULT_SETTINGS["delay"])
        self.assertEqual(inv.instrument_type, ml.DEFAULT_SETTINGS["instrumentType"])
        inv_opts = {opt["flags"][0]: opt for opt in catalog_schema["inventory"]["options"]}
        self.assertTrue(inv_opts["--region"]["required"])
        self.assertNotIn("default", inv_opts["--region"])
        self.assertTrue(inv_opts["--universe"]["required"])
        self.assertNotIn("default", inv_opts["--universe"])

        cats = parser.parse_args(("catalog", "categories"))
        self.assertEqual(cats.region, ml.DEFAULT_SETTINGS["region"])
        self.assertEqual(cats.universe, ml.DEFAULT_SETTINGS["universe"])
        self.assertEqual(cats.delay, ml.DEFAULT_SETTINGS["delay"])
        self.assertFalse(hasattr(cats, "instrument_type"))
        with self.assertRaises(cli_app.CliError) as bad_cat_flag:
            parser.parse_args(("catalog", "categories", "--instrument-type", "EQUITY"))
        self.assertEqual(bad_cat_flag.exception.code, "USAGE")
        cat_flags = {flag for opt in catalog_schema["categories"]["options"] for flag in opt["flags"]}
        self.assertNotIn("--instrument-type", cat_flags)
        ds_scope_flags = [
            opt["flags"][0]
            for opt in catalog_schema["datasets"]["options"]
            if opt["flags"][0] in {"--instrument-type", "--region", "--universe", "--delay"}
        ]
        self.assertEqual(ds_scope_flags, ["--instrument-type", "--region", "--universe", "--delay"])

    def test_max_wait_args_contract(self):
        parser = cli_parser.build_parser()
        schema = cli_parser.describe_parser(parser)

        cases = (
            (("wait",), ("wait",), "max_wait", 30.0, cli_parser._non_negative_seconds),
            (("alpha", "get", "SYNTHETIC"), ("alpha", "get"), "max_wait", 180.0, cli_parser._non_negative_seconds),
            (("alpha", "check", "SYNTHETIC"), ("alpha", "check"), "max_wait", 180.0, cli_parser._non_negative_seconds),
            (("alpha", "submit", "SYNTHETIC"), ("alpha", "submit"), "max_wait", 180.0, cli_parser._non_negative_seconds),
            (("alpha", "self-corr", "SYNTHETIC"), ("alpha", "self-corr"), "max_wait", 30.0, cli_parser._non_negative_seconds),
            (("alpha", "prod-corr", "SYNTHETIC"), ("alpha", "prod-corr"), "max_wait", 60.0, cli_parser._non_negative_seconds),
            (("alpha", "pp-corr", "SYNTHETIC"), ("alpha", "pp-corr"), "max_wait", 60.0, cli_parser._non_negative_seconds),
            (("alpha", "preflight", "SYNTHETIC"), ("alpha", "preflight"), "max_wait", 180.0, cli_parser._non_negative_seconds),
            (("ledger", "sync"), ("ledger", "sync"), "max_wait_seconds", 300.0, float),
        )
        for argv, path, dest, expected_default, expected_type in cases:
            parsed = parser.parse_args(argv)
            self.assertEqual(getattr(parsed, dest), expected_default)
            for flag in ("--max-wait", "--max-wait-seconds"):
                override = parser.parse_args((*argv, flag, "2.5"))
                self.assertEqual(getattr(override, dest), 2.5)

            subparser = cli_parser._find_command_parser(parser, list(path))
            wait_action = next(
                action for action in subparser._actions
                if "--max-wait-seconds" in action.option_strings
            )
            self.assertEqual(wait_action.dest, dest)
            self.assertIs(wait_action.type, expected_type)

            node = schema
            for part in path:
                node = node["subcommands"][part]
            wait_opt = next(opt for opt in node["options"] if "--max-wait-seconds" in opt["flags"])
            self.assertEqual(wait_opt["flags"], ["--max-wait-seconds", "--max-wait"])
            self.assertEqual(wait_opt["type"], "number")
            self.assertEqual(wait_opt["default"], expected_default)

        # ledger sync keeps type=float so cmd_ledger_sync raises its own USAGE CliError.
        self.assertEqual(parser.parse_args(("ledger", "sync", "--max-wait", "-1")).max_wait_seconds, -1.0)
        with self.assertRaises(cli_app.CliError) as neg_wait:
            parser.parse_args(("wait", "--max-wait", "-1"))
        self.assertEqual(neg_wait.exception.code, "USAGE")

    def test_finite_float_validators_and_schema_number_type(self):
        self.assertEqual(cli_parser._non_negative_seconds.__name__, "_non_negative_seconds")
        self.assertIn("TTL-style", cli_parser._non_negative_seconds.__doc__ or "")
        self.assertEqual(cli_parser._cost_bps.__name__, "_cost_bps")
        self.assertEqual(cli_parser._positive_seconds.__name__, "_positive_seconds")

        cases = (
            (
                cli_parser._non_negative_seconds,
                ("0", "1.5"),
                "must be a number of seconds",
                "must be a finite number of seconds, zero or greater",
                ("-1", "nan", "inf", "-inf"),
            ),
            (
                cli_parser._cost_bps,
                ("0", "5.5"),
                "cost must be a number of basis points",
                "cost must be finite and non-negative",
                ("-0.1", "nan", "inf", "-inf"),
            ),
            (
                cli_parser._positive_seconds,
                ("0.5", "15"),
                "must be a number of seconds",
                "must be a finite number of seconds greater than zero",
                ("0", "-1", "nan", "inf", "-inf"),
            ),
        )
        for validator, valid_inputs, parse_error, range_error, bad_range_inputs in cases:
            for raw in valid_inputs:
                self.assertEqual(validator(raw), float(raw))
            with self.assertRaises(argparse.ArgumentTypeError) as parse_exc:
                validator("not-a-number")
            self.assertEqual(str(parse_exc.exception), parse_error)
            for raw in bad_range_inputs:
                with self.assertRaises(argparse.ArgumentTypeError) as range_exc:
                    validator(raw)
                self.assertEqual(str(range_exc.exception), range_error)

        schema = cli_parser.describe_parser(cli_parser.build_parser())
        for path, flag in (
            (("catalog", "datasets"), "--meta-max-age"),
            (("ledger", "compare"), "--cost-bps"),
            (("daemon", "status"), "--timeout"),
            (("ledger", "sync"), "--max-wait-seconds"),
        ):
            node = schema
            for part in path:
                node = node["subcommands"][part]
            opt = next(entry for entry in node["options"] if flag in entry["flags"])
            self.assertEqual(opt["type"], "number")

    def test_power_pool_description_headings_contract(self):
        text = (
            "Idea:\n- Higher quality firms should earn higher subsequent returns.\n\n"
            "Rationale for data used:\n- assets: total reported corporate assets.\n\n"
            "Rationale for operators used:\n- rank: compares firms cross-sectionally."
        )
        checked = cli_description.check(text)
        self.assertTrue(checked["required_ok"], checked)
        old = text.replace("Idea:", "IDEA:")
        self.assertFalse(cli_description.check(old)["template_ok"])

    def test_save_protection_covers_state_machine_and_ledger_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rel in ("runs/r1.json", "daemon/endpoint.json",
                        "alpha-registry.jsonl", "submit-buffer.jsonl", "seeds.jsonl"):
                code, stdout, _ = invoke("--research-dir", str(root), "inbox", "--save", str(root / rel))
                self.assertEqual(code, 2)
                self.assertEqual(json.loads(stdout)["error"]["code"], "INVALID_INPUT")

    def test_workspace_override_compact_nonfinite_and_suggestions(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {"BRAIN_RESEARCH_DIR": str(ROOT / "unused")}):
            code, stdout, stderr = invoke("ledger", "list", "--research-dir", directory, "--compact")
            self.assertEqual(code, 0, stderr)
            self.assertEqual(len(stdout.strip().splitlines()), 1)
            self.assertEqual(json.loads(stdout)["data"]["registry"],
                             str(Path(directory) / "alpha-registry.jsonl"))

        code, stdout, _ = invoke("alpha", "list", "--min-sharpe", "nan")
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(stdout)["error"]["code"], "USAGE")

        code, stdout, _ = invoke("help", "catalog", "fields")
        self.assertEqual(code, 0)
        self.assertIn("catalog fields", json.loads(stdout)["data"]["usage"])

        code, stdout, _ = invoke("propose", "spec.json", "--stdni")
        self.assertEqual(code, 2)
        self.assertIn("--stdin", json.loads(stdout)["error"]["details"]["suggestions"])


class ResearchConfigTests(unittest.TestCase):
    def test_research_file_formats(self):
        self.assertEqual(config_io.parse_research_text('["rank(cap)"]'), ({}, ["rank(cap)"]))
        settings, alphas = config_io.parse_research_text(json.dumps({"settings": {"decay": 3}, "alphas": ["rank(cap)"]}))
        self.assertEqual(settings["decay"], 3)
        self.assertEqual(alphas, ["rank(cap)"])
        _, plain = config_io.parse_research_text("# comment\n\nrank(cap)\n  rank(assets)  \n")
        self.assertEqual(plain, ["rank(cap)", "rank(assets)"])


if __name__ == "__main__":
    unittest.main()
