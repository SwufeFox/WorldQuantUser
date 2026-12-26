"""Offline tests for the v4 DaemonServer loopback HTTP IPC, auth, wakeup, and CLI lifecycle."""

from __future__ import annotations

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from unittest import mock

import pytest

import cache_store
import machine_lib as ml
import simulation_capabilities
from research_app import daemon, exp_probe_spec, labs, sm_workers, state_machine, validation
from research_app.runtime import CliError

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("error", [TimeoutError(), urllib.error.URLError(TimeoutError())])
def test_status_read_timeout_does_not_report_stopped(tmp_path, monkeypatch, error):
    endpoint = {"host": "127.0.0.1", "port": 12345, "token": "test"}
    monkeypatch.setattr(daemon, "_read_endpoint", lambda engine: endpoint)
    call = mock.Mock(side_effect=error)
    monkeypatch.setattr(daemon, "_http_call", call)

    status = daemon.cmd_daemon_status(Namespace(research_dir=tmp_path, timeout=21), None)

    call.assert_called_once_with(endpoint, "GET", "/v1/status", timeout=21)
    assert status["running"] is None and status["server_running"] is None
    assert status["worker"]["state"] == "status_read_timeout"
    assert status["status_read_timeout"] is True
    assert status["status_timeout_seconds"] == 21


def _http_raw(url, method="GET", token=None, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(req, timeout=5.0)


def test_loopback_http_auth_and_wait_wakeup(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    srv = daemon.DaemonServer(engine, session_factory=lambda: type("S", (), {"close": lambda self: None})())
    ticket = labs.open_ticket({"trigger_rule": "distribution", "region": "USA", "universe": "TOP3000",
                               "delay": 1, "fields": ["close"], "questions": ["How often does close change?"],
                               "expected_metrics": ["Update rate"], "branches": ["Compare horizons"]},
                              research_dir=tmp_path)

    acc = {"fingerprint": "fp-ipc", "quota": {"remaining": 100, "blocked": False}}
    quick_res = [{"index": 0, "label": "c1", "status": "COMPLETE", "alpha_id": "IPC1", "submission_attempted": True,
                  "metrics": {"sharpe": 2.0, "fitness": 1.4, "turnover": 0.15},
                  "out_of_sample": {"train": {"sharpe": 2.1, "fitness": 1.5}, "test": {"sharpe": 1.3}}}]

    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=acc), \
            mock.patch.object(validation, "_preflight_lint", return_value={"ok": True}), \
            mock.patch.object(ml, "simulate_alphas", return_value=quick_res):
        ep = srv.start()
        try:
            url = f"http://{ep['host']}:{ep['port']}/v1/status"
            # Missing or invalid bearer token -> 403 ACCESS_DENIED (GET and POST)
            for method, target_url, body in (
                ("GET", url, None),
                ("POST", f"http://{ep['host']}:{ep['port']}/v1/config", {}),
            ):
                for bad_token in (None, "wrong-token"):
                    with pytest.raises(urllib.error.HTTPError) as denied:
                        _http_raw(target_url, method=method, token=bad_token, body=body)
                    assert denied.value.code == 403
                    err_body = json.loads(denied.value.read().decode("utf-8"))
                    assert err_body["ok"] is False
                    assert err_body["error"]["code"] == "ACCESS_DENIED"

            # Unknown GET and POST routes -> 404 NOT_FOUND without details key
            for method, body in (("GET", None), ("POST", {})):
                with pytest.raises(urllib.error.HTTPError) as missing_route:
                    _http_raw(
                        f"http://{ep['host']}:{ep['port']}/v1/unknown-route",
                        method=method,
                        token=ep["token"],
                        body=body,
                    )
                assert missing_route.value.code == 404
                err_body = json.loads(missing_route.value.read().decode("utf-8"))
                assert err_body["ok"] is False
                assert err_body["error"]["code"] == "NOT_FOUND"
                assert "details" not in err_body["error"]

            status = daemon._http_call(ep, "GET", "/v1/status")
            assert status["running"] is True
            assert status["quota"]["state"] == "unknown"
            assert status["quota"]["remaining"] is None
            assert status["quota"]["reset_timezone"] == "America/New_York"
            assert set(status["quota"]["reset_times"]) == {"UTC", "ET", "CST"}
            for route in ("inbox", "runs"):
                with pytest.raises(urllib.error.HTTPError) as invalid:
                    _http_raw(f"http://{ep['host']}:{ep['port']}/v1/{route}?limit=1.5", token=ep["token"])
                assert invalid.value.code == 400
                assert json.load(invalid.value)["error"]["code"] == "INVALID_INPUT"
            with pytest.raises(urllib.error.HTTPError) as invalid_wait:
                _http_raw(f"http://{ep['host']}:{ep['port']}/v1/wait", method="POST",
                          token=ep["token"], body={"max_wait_seconds": "NaN"})
            assert invalid_wait.value.code == 400
            assert json.load(invalid_wait.value)["error"]["code"] == "INVALID_INPUT"

            spec = {"name": "ipc-test", "design": "explore", "idea": "IPC test idea",
                    "arms": [{"label": "c1", "expression": "rank(close)"}]}
            proposed = daemon._http_call(ep, "POST", "/v1/propose", body={"spec": spec})
            assert proposed["state"] == "AUTO_PREFLIGHT"
            assert proposed["warnings"] == [{"code": "LABS_TICKET_OPEN", "ticket_id": ticket["ticket_id"],
                                             "scope": "USA/TOP3000/D1", "overlapping_fields": ["close"]}]

            waited = daemon._http_call(ep, "POST", "/v1/wait",
                                       body={"run_id": proposed["run_id"], "max_wait_seconds": 30.0}, timeout=35.0)
            assert waited["woken"] is True
            assert waited["run"]["state"] == "GATE_TRIAGE"
            assert waited["run"]["test_view_open"] is False
            assert waited["run"]["warnings"] == proposed["warnings"]
        finally:
            srv.stop()

    assert not (tmp_path / "daemon" / "endpoint.json").exists()


def test_crash_restart_recovery_resumes_auto_quick_sim(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose({
        "name": "restart-recovery",
        "design": "explore",
        "idea": "Survives daemon restart",
        "arms": [{"label": "c1", "expression": "rank(volume)"}],
    })["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_QUICK_SIM"
    engine.save_run(doc)

    acc = {"fingerprint": "fp-rec", "quota": {"remaining": 50, "blocked": False}}
    quick_res = [{"index": 0, "label": "c1", "status": "COMPLETE", "alpha_id": "REC1", "submission_attempted": True,
                  "metrics": {"sharpe": 1.9, "fitness": 1.3},
                  "out_of_sample": {"train": {"sharpe": 1.9, "fitness": 1.3}}}]

    with mock.patch.object(simulation_capabilities, "account_provenance", return_value=acc), \
            mock.patch.object(ml, "simulate_alphas", return_value=quick_res):
        srv = daemon.DaemonServer(engine, session_factory=lambda: type("S", (), {"close": lambda self: None})())
        srv.start()
        try:
            waited = srv.wait_for_gate(run_id=run_id, max_wait_seconds=10.0)
            assert waited["woken"] is True
            assert waited["run"]["state"] == "GATE_TRIAGE"
        finally:
            srv.stop()


def _queue_quick(engine, *expressions):
    run_id = engine.propose({"design": "explore", "idea": "Schedule and recover the quick simulation",
                             "arms": [{"label": f"arm-{i}", "expression": expression}
                                      for i, expression in enumerate(expressions)]})["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "AUTO_QUICK_SIM"
    engine.save_run(doc)
    return run_id


def test_quick_checkpoint_publishes_acceptance_before_poll_finishes(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = _queue_quick(engine, "rank(close)", "rank(open)")
    checkpoint_saved = threading.Event()
    leave_poll = threading.Event()
    next_poll = time.time() + 30

    def simulate(_session, _expressions, **kwargs):
        assert kwargs["native_poll_once"] is True
        records = [{**record, "index": i, "status": "UNKNOWN_SUBMISSION", "submission_attempted": True}
                   for i, record in enumerate(kwargs["initial_records"])]
        kwargs["on_event"]("multi_submitting", {"records": records})
        assert engine.load_run_raw(run_id)["execution"]["accepted"] == 0
        for record in records:
            record.update(status="PENDING", multi_parent_url="https://api.worldquantbrain.com/simulations/batch",
                          multi_next_parent_poll_at=next_poll)
        kwargs["on_event"]("multi_submitted", {"records": records})
        checkpoint_saved.set()
        assert leave_poll.wait(5)
        return records

    monkeypatch.setattr(simulation_capabilities, "account_provenance", lambda _session: {"fingerprint": "checkpoint"})
    monkeypatch.setattr(ml, "simulate_alphas", simulate)
    srv = daemon.DaemonServer(engine, session_factory=lambda: object())
    ep = srv.start()
    try:
        assert checkpoint_saved.wait(5)
        status = daemon._http_call(ep, "GET", "/v1/status")
        assert status["worker"]["run_id"] == run_id
        assert engine.load_run_raw(run_id)["execution"]["accepted"] == 2
    finally:
        leave_poll.set()
        srv.stop()
    assert engine.load_run_raw(run_id)["next_wake_at"] == next_poll


def test_quick_dispatch_sends_more_parents_while_recovery_waits(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    engine.update_config({"reconcile_interval_seconds": 0})
    first = _queue_quick(engine, "rank(close)", "rank(open)")
    recovering = threading.Event()
    release = threading.Event()
    others_dispatched = threading.Event()
    dispatched = []

    def simulate(_session, expressions, **kwargs):
        if kwargs["recover_only"]:
            if expressions[0] == "rank(close)":
                recovering.set()
                assert release.wait(10)
            return kwargs["initial_records"]
        assert kwargs["dispatch_only"]
        rows = [
            {**row, "index": index, "status": "PENDING", "submission_attempted": True,
             "multi_parent_url": f"https://api.worldquantbrain.com/simulations/parent-{expressions[0]}"}
            for index, row in enumerate(kwargs["initial_records"])
        ]
        kwargs["on_event"]("multi_submitted", {"records": rows})
        dispatched.append(expressions[0])
        if len(dispatched) == 3:
            others_dispatched.set()
        return rows

    monkeypatch.setattr(simulation_capabilities, "account_provenance", lambda _session: {})
    monkeypatch.setattr(ml, "simulate_alphas", simulate)
    srv = daemon.DaemonServer(engine, session_factory=lambda: object())
    srv.start()
    try:
        assert recovering.wait(5)
        second = _queue_quick(engine, "rank(high)", "rank(low)")
        third = _queue_quick(engine, "rank(volume)", "rank(vwap)")
        srv.notify_work()
        assert others_dispatched.wait(5)
        assert engine.load_run_raw(first)["execution"]["finished"] == 0
        assert engine.load_run_raw(second)["execution"]["accepted"] == 2
        assert engine.load_run_raw(third)["execution"]["accepted"] == 2
    finally:
        release.set()
        srv.stop()


def test_failed_quick_step_yields_to_the_next_ready_quick_run(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    broken = _queue_quick(engine, "rank(close)")
    ready = _queue_quick(engine, "rank(open)")
    engine.propose({"design": "explore", "idea": "Preflight stays schedulable",
                    "arms": [{"label": "one", "expression": "rank(volume)"}]})
    broken_doc = engine.load_run_raw(broken)
    broken_doc["created_at"] = "2026-01-01T00:00:00+00:00"
    engine.save_run(broken_doc)
    calls = []

    def simulate(_session, expressions, **_kwargs):
        calls.append(expressions[0])
        if expressions == ["rank(close)"]:
            raise ValueError("invalid legacy record")
        return [{"status": "COMPLETE", "alpha_id": "READY1", "submission_attempted": True,
                 "out_of_sample": {"train": {"sharpe": 2.0, "fitness": 1.4}}}]

    monkeypatch.setattr(simulation_capabilities, "account_provenance", lambda _session: {"fingerprint": "ready"})
    monkeypatch.setattr(ml, "simulate_alphas", simulate)
    monkeypatch.setattr(exp_probe_spec, "_novelty_gate", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(validation, "_preflight_lint", lambda *_args, **_kwargs: None)
    srv = daemon.DaemonServer(engine, session_factory=lambda: object())
    srv.start()
    try:
        assert srv.wait_for_gate(run_id=ready, max_wait_seconds=5)["woken"] is True
        # Preflight runs in its own lane and can dispatch rank(volume) concurrently.
        assert calls.index("rank(close)") < calls.index("rank(open)")
        assert engine.load_run_raw(broken)["last_error"]["code"] == "WORKER_ERROR"
        assert srv.status_snapshot()["worker"]["last_run_error"]["run_id"] == broken
    finally:
        srv.stop()


def test_full_preflight_and_dispatch_take_priority_within_their_lanes():
    def run(state, mode, accepted=0):
        return {"state": state, "arms": [{"settings": {"simulationMode": mode}}],
                "execution": {"accepted": accepted}}

    full = run("AUTO_PREFLIGHT", "FULL")
    quick = run("AUTO_PREFLIGHT", "QUICK")
    assert daemon._work_lane(full) == daemon._work_lane(quick)
    assert daemon._run_priority(full) < daemon._run_priority(quick)

    full["state"] = quick["state"] = "AUTO_QUICK_SIM"
    assert daemon._work_lane(full) == daemon._work_lane(quick)
    assert daemon._run_priority(full) < daemon._run_priority(quick)
    recovery = run("AUTO_QUICK_SIM", "QUICK", accepted=1)
    assert daemon._run_priority(recovery) < daemon._run_priority(full)
    recovery["records"] = full["records"] = [{"platform_accepted": True}]
    assert daemon._work_lane(recovery) == "quick_recovery"
    assert daemon._work_lane(full) == "maintenance"


def test_full_waiting_for_self_correlation_yields_to_ready_maintenance_work():
    older = {"run_id": "older", "state": "AUTO_FULL_VALIDATE",
             "full_records": [{"alpha_id": "A"}], "created_at": "01", "updated_at": "04"}
    other = {"run_id": "other", "state": "AUTO_FULL_VALIDATE",
             "full_records": [{"alpha_id": "B"}], "created_at": "02", "updated_at": "03"}
    fresh = {"run_id": "fresh", "state": "AUTO_FULL_VALIDATE", "created_at": "05", "updated_at": "05"}
    assert sorted([older, other, fresh], key=daemon._run_order) == [other, older, fresh]
    older["last_error"] = {"code": "CORRELATION_PENDING"}
    assert sorted([older, other, fresh], key=daemon._run_order) == [other, fresh, older]
    older["last_error"] = {"code": "SERVICE_ERROR", "message": "self-correlation stayed empty after 1 attempts"}
    recovery = {"run_id": "recover", "state": "AUTO_QUICK_SIM", "execution": {"accepted": 1}}
    assert daemon._run_priority(recovery) < daemon._run_priority(older)


def test_quick_recovery_revisits_the_least_recently_polled_ready_parent():
    row = {"status": "PENDING", "platform_accepted": True}
    earlier = {"run_id": "older", "state": "AUTO_QUICK_SIM", "created_at": "01",
               "updated_at": "04", "records": [row], "execution": {"accepted": 1}}
    later = {"run_id": "newer", "state": "AUTO_QUICK_SIM", "created_at": "02",
             "updated_at": "03", "records": [row], "execution": {"accepted": 1}}
    assert sorted([earlier, later], key=daemon._run_order) == [later, earlier]


def test_preflight_buffer_counts_only_quick_arms_ready_to_dispatch():
    def run(state, mode, pending):
        return {"state": state, "arms": [{"settings": {"simulationMode": mode}}],
                "execution": {"not_submitted": pending}}

    ready = run("AUTO_QUICK_SIM", "QUICK", 9)
    preflight = run("AUTO_PREFLIGHT", "QUICK", 10)
    full = run("AUTO_QUICK_SIM", "FULL", 1)
    assert not daemon._preflight_buffer_full([ready, preflight, full], 10)
    assert daemon._preflight_buffer_full([ready, preflight, full], 9)
    assert not daemon._preflight_buffer_full([ready, preflight, full], 0)


def test_quick_dispatch_runs_while_preflight_full_and_recovery_are_busy(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    engine.update_config({"reconcile_interval_seconds": 0})
    recovery = _queue_quick(engine, "rank(close)")
    doc = engine.load_run_raw(recovery)
    doc["records"][0]["progress_url"] = "https://api.worldquantbrain.com/simulations/accepted"
    engine.save_run(doc)
    full = _queue_quick(engine, "rank(open)")
    doc = engine.load_run_raw(full)
    doc["state"] = "AUTO_FULL_VALIDATE"
    engine.save_run(doc)
    stale_full = _queue_quick(engine, "rank(vwap)")
    doc = engine.load_run_raw(stale_full)
    doc.update(state="AUTO_FULL_VALIDATE", last_error={"code": "RATE_LIMITED"},
               full_checks={"checks": {"PROD_CORRELATION": {"result": "ERROR"}}},
               validation={"checks_complete": False})
    engine.save_run(doc)
    hydration = _queue_quick(engine, "rank(low)")
    doc = engine.load_run_raw(hydration)
    doc["state"] = "AUTO_HYDRATE_PNL"
    engine.save_run(doc)
    preflight = engine.propose({"idea": "Keep field verification independent", "design": "explore",
                                "arms": [{"label": "one", "expression": "rank(volume)"}]})["run_id"]
    started = {run_id: threading.Event() for run_id in (recovery, full, stale_full, preflight, hydration)}
    finish = threading.Event()
    dispatched = threading.Event()
    dispatches = []

    def advance(_engine, run_id, _session_factory):
        doc = engine.load_run_raw(run_id)
        if run_id in started:
            started[run_id].set()
            assert finish.wait(10)
        else:
            dispatches.append(run_id)
            dispatched.set()
        doc["next_wake_at"] = time.time() + 60
        engine.save_run(doc)
        return doc

    monkeypatch.setattr(sm_workers, "advance_run_once", advance)
    srv = daemon.DaemonServer(engine)
    srv.start()
    try:
        assert all(event.wait(5) for event in started.values())
        ready = _queue_quick(engine, "rank(high)")
        srv.notify_work()
        assert dispatched.wait(5)
        lanes = srv.status_snapshot()["worker"]["lanes"]
        assert lanes["quick_recovery"]["run_id"] == recovery
        assert lanes["full_validation"]["run_id"] == full
        assert lanes["maintenance"]["run_id"] == stale_full
        assert lanes["preflight"]["run_id"] == preflight
        assert lanes["pnl_hydration"]["run_id"] == hydration
        assert dispatches == [ready]
    finally:
        finish.set()
        srv.stop()


def test_captcha_exposes_stopped_worker_without_losing_ipc(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    _queue_quick(engine, "rank(close)")

    def captcha():
        raise ml.CaptchaRequired("sign-in needs manual verification")

    srv = daemon.DaemonServer(engine, session_factory=captcha)
    ep = srv.start()
    try:
        srv._worker_thread.join(5)
        monkeypatch.setattr(engine, "inbox", mock.Mock(side_effect=AssertionError("status only needs SQL counts")))
        status = daemon._http_call(ep, "GET", "/v1/status")
        assert status["running"] is False and status["server_running"] is True
        assert status["worker"]["alive"] is False and status["worker"]["halt_reason"] == "AUTH_CAPTCHA"
        assert status["worker"]["state"] == "blocked" and status["active_auto_total"] == 1
        assert daemon._probe_endpoint(engine)["pid"] == ep["pid"]
    finally:
        srv.stop()


def test_full_correlation_retry_after_survives_a_single_read():
    session = mock.Mock()
    session.get.return_value = mock.Mock(status_code=200, headers={"Retry-After": "90"}, text="")
    doc = {"state": "AUTO_FULL_VALIDATE"}
    with pytest.raises(ml.ServiceError) as pending:
        ml.fetch_self_correlation(session, "FULL1", tries=1, max_wait=5.0)
    before = time.time()
    sm_workers._defer_platform_error(doc, {}, pending.value)
    session.get.assert_called_once()
    assert doc["next_wake_at"] >= before + 90


def test_concurrent_autostart_rechecks_endpoint_under_lock(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    callers = threading.Barrier(2)
    spawned = []
    endpoint = {"pid": 1234}

    def spawn(_engine):
        spawned.append(True)
        return mock.Mock(poll=lambda: None)

    def start():
        callers.wait(timeout=5)
        return daemon._spawn_and_wait(engine, timeout=5)

    monkeypatch.setattr(daemon, "_probe_endpoint", lambda _engine: endpoint if spawned else None)
    monkeypatch.setattr(daemon, "_spawn_detached_daemon", spawn)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(start), pool.submit(start)]
        assert [future.result(timeout=10) for future in results] == [endpoint, endpoint]
    assert spawned == [True]


def test_shutdown_holds_lifetime_lock_until_worker_finishes(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    server = daemon.DaemonServer(engine)
    worker_draining = threading.Event()
    finish_worker = threading.Event()

    def worker():
        server._stop_event.wait()
        worker_draining.set()
        finish_worker.wait(timeout=5)

    with mock.patch.object(server, "_worker_loop", worker):
        server.start()
        with ThreadPoolExecutor(max_workers=1) as pool:
            stopped = pool.submit(server.stop)
            try:
                assert worker_draining.wait(timeout=5)
                with pytest.raises(cache_store.LockTimeout):
                    with cache_store.file_lock(server.lock_path, timeout=0):
                        pass
            finally:
                finish_worker.set()
            stopped.result(timeout=5)
    with cache_store.file_lock(server.lock_path, timeout=0):
        assert not server.endpoint_path.exists()


def test_offline_wait_matches_requested_run(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    spec = {"name": "wait", "design": "explore", "idea": "Test exact run selection",
            "arms": [{"label": "c1", "expression": "rank(close)"}]}
    target = engine.propose(spec)["run_id"]
    unrelated = engine.propose({**spec, "name": "unrelated",
                                "arms": [{"label": "c1", "expression": "rank(open)"}]})["run_id"]
    doc = engine.load_run_raw(unrelated)
    doc["state"] = "GATE_TRIAGE"
    engine.save_run(doc)

    waiting = daemon.cmd_wait(Namespace(research_dir=tmp_path, run_id=target, max_wait=0), None)
    assert waiting["woken"] is False
    assert waiting["reason"] == "daemon_not_running"
    hit = daemon.cmd_wait(Namespace(research_dir=tmp_path, run_id=unrelated, max_wait=0), None)
    assert hit["woken"] is True
    assert hit["run"]["run_id"] == unrelated
    missing = daemon.cmd_wait(Namespace(research_dir=tmp_path, run_id="missing", max_wait=0), None)
    assert missing["reason"] == "not_found"


def test_subprocess_cli_daemon_start_propose_inbox_stop(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("BRAIN_")}
    spec = tmp_path / "cli-daemon.json"
    spec.write_text(json.dumps({
        "name": "cli-subproc",
        "idea": "Cross-sectional liquidity",
        "design": "explore",
        "arms": [{"label": "c1", "expression": "rank(close)"}],
    }), encoding="utf-8")

    def cli(*args):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "research_cli.py"), "--research-dir", str(tmp_path), *args],
            capture_output=True, encoding="utf-8", cwd=str(ROOT), env=env, timeout=45,
        )
        return proc.returncode, json.loads(proc.stdout), proc.stderr

    try:
        rc, started, stderr = cli("daemon", "start")
        assert rc == 0, stderr
        assert started["data"]["running"] is True

        rc, status, stderr = cli("daemon", "status")
        assert rc == 0, stderr
        assert status["data"]["running"] is True
        assert status["data"]["pid"] == started["data"]["pid"]

        rc, proposed, stderr = cli("propose", str(spec))
        assert rc == 0, stderr
        run_id = proposed["data"]["run_id"]

        rc, runs_doc, stderr = cli("runs")
        assert rc == 0, stderr
        assert any(r["run_id"] == run_id for r in runs_doc["data"]["runs"])

        rc, inbox_doc, stderr = cli("inbox")
        assert rc == 0, stderr
        assert "counts_by_state" in inbox_doc["data"]
    finally:
        subprocess.run(
            [sys.executable, str(ROOT / "research_cli.py"), "--research-dir", str(tmp_path), "daemon", "stop"],
            capture_output=True, encoding="utf-8", cwd=str(ROOT), env=env, timeout=30,
        )


@pytest.mark.parametrize("payload", [
    {"host": "192.0.2.1", "port": 18080, "token": "TEST_MARKER_TOKEN"},
    {"host": "0.0.0.0", "port": 18080, "token": "tok"},
    {"host": "localhost", "port": 18080, "token": "tok"},
    {"host": "example.com", "port": 18080, "token": "tok"},
    {"host": 127, "port": 18080, "token": "tok"},
    {"host": "127.0.0.1", "port": 0, "token": "tok"},
    {"host": "127.0.0.1", "port": -1, "token": "tok"},
    {"host": "127.0.0.1", "port": 65536, "token": "tok"},
    {"host": "127.0.0.1", "port": True, "token": "tok"},
    {"host": "127.0.0.1", "port": "18080", "token": "tok"},
    {"host": "127.0.0.1", "port": 18080, "token": ""},
    {"host": "127.0.0.1", "port": 18080, "token": "tok\r\nX-Injected: 1"},
    {"host": "127.0.0.1", "port": 18080, "token": "tok\nnext"},
])
def test_read_endpoint_rejects_invalid_loopback_port_and_token(tmp_path, payload):
    engine = state_machine.StateMachineEngine(tmp_path)
    endpoint_file = engine.daemon_dir / "endpoint.json"
    endpoint_file.parent.mkdir(parents=True, exist_ok=True)
    endpoint_file.write_text(json.dumps(payload), encoding="utf-8")

    assert daemon._read_endpoint(engine) is None


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_read_endpoint_accepts_valid_loopback_addresses(tmp_path, host):
    engine = state_machine.StateMachineEngine(tmp_path)
    endpoint_file = engine.daemon_dir / "endpoint.json"
    endpoint_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"host": host, "port": 18080, "token": "valid-token"}
    endpoint_file.write_text(json.dumps(payload), encoding="utf-8")

    assert daemon._read_endpoint(engine) == payload


@pytest.mark.parametrize("endpoint", [
    {"host": "192.0.2.1", "port": 18080, "token": "TEST_MARKER_TOKEN"},
    {"host": "127.0.0.1", "port": True, "token": "tok"},
    {"host": "127.0.0.1", "port": 65536, "token": "tok"},
    {"host": "127.0.0.1", "port": 18080, "token": "tok\r\nX-Injected: 1"},
    "not-a-dict",
])
def test_http_call_rejects_invalid_endpoint_without_network_io(monkeypatch, endpoint):
    opener = mock.Mock()
    monkeypatch.setattr(daemon, "_loopback_opener", lambda: opener)

    with pytest.raises(CliError) as exc_info:
        daemon._http_call(endpoint, "GET", "/v1/status")

    assert exc_info.value.code == "INVALID_INPUT"
    opener.open.assert_not_called()


def test_http_call_brackets_ipv6_loopback_host(monkeypatch):
    seen = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"ok": True, "data": {"running": True}}).encode("utf-8")

    class _FakeOpener:
        def open(self, req, timeout=None):
            seen["url"] = req.full_url
            seen["auth"] = req.get_header("Authorization")
            return _FakeResp()

    monkeypatch.setattr(daemon, "_loopback_opener", lambda: _FakeOpener())

    data = daemon._http_call({"host": "::1", "port": 18080, "token": "ipv6-tok"}, "GET", "/v1/status")

    assert data == {"running": True}
    assert seen["url"] == "http://[::1]:18080/v1/status"
    assert seen["auth"] == "Bearer ipv6-tok"


def test_loopback_opener_blocks_http_redirects():
    target_hits = []

    class _TargetHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):  # noqa: N802
            target_hits.append((self.path, self.headers.get("Authorization")))
            body = json.dumps({"ok": True, "data": {"leaked": True}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    target_srv = HTTPServer(("127.0.0.1", 0), _TargetHandler)
    target_port = target_srv.server_address[1]

    class _RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):  # noqa: N802
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/secret")
            self.send_header("Content-Length", "0")
            self.end_headers()

    redirect_srv = HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    redirect_port = redirect_srv.server_address[1]

    t1 = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t2 = threading.Thread(target=redirect_srv.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{redirect_port}/v1/status", method="GET")
        with pytest.raises(urllib.error.HTTPError) as redirected:
            daemon._loopback_opener().open(req, timeout=5.0)
        assert redirected.value.code == 302

        with pytest.raises(CliError) as cli_exc:
            daemon._http_call(
                {"host": "127.0.0.1", "port": redirect_port, "token": "secret-token"},
                "GET",
                "/v1/status",
                timeout=5.0,
            )
        assert cli_exc.value.code == "SERVICE_ERROR"
        assert target_hits == []
    finally:
        redirect_srv.shutdown()
        redirect_srv.server_close()
        target_srv.shutdown()
        target_srv.server_close()


def test_daemon_rejects_oversized_post_body_without_allocating(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    srv = daemon.DaemonServer(engine)
    ep = srv.start()
    try:
        # Exceeds default 16 MiB cap (and even 1 TiB) — rejected before rfile.read(length).
        for declared_length in (daemon._MAX_REQUEST_BODY_BYTES + 1, 17 * 1024 * 1024, 1024 ** 4):
            conn = http.client.HTTPConnection(ep["host"], ep["port"], timeout=5.0)
            try:
                conn.putrequest("POST", "/v1/config")
                conn.putheader("Authorization", f"Bearer {ep['token']}")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Content-Length", str(declared_length))
                conn.endheaders()
                resp = conn.getresponse()
                payload = json.loads(resp.read().decode("utf-8"))
                assert resp.status == 413
                assert payload["ok"] is False
                assert payload["error"]["code"] == "INVALID_INPUT"
            finally:
                conn.close()

        # Also verify end-to-end with a full body sent via urllib when exceeding the cap.
        monkeypatch.setattr(daemon, "_MAX_REQUEST_BODY_BYTES", 1024)
        oversized = b"{" + (b" " * 2046) + b"}"
        req = urllib.request.Request(f"http://{ep['host']}:{ep['port']}/v1/config", data=oversized, method="POST")
        req.add_header("Authorization", f"Bearer {ep['token']}")
        req.add_header("Content-Type", "application/json")
        with pytest.raises(urllib.error.HTTPError) as too_large:
            daemon._loopback_opener().open(req, timeout=5.0)
        assert too_large.value.code == 413
        err_payload = json.loads(too_large.value.read().decode("utf-8"))
        assert err_payload["error"]["code"] == "INVALID_INPUT"
    finally:
        srv.stop()


def test_request_integer_enforces_maximum_and_rejects_bool():
    assert daemon._request_integer("10", "limit", minimum=1, maximum=10) == 10
    with pytest.raises(CliError) as above:
        daemon._request_integer("11", "limit", minimum=1, maximum=10)
    assert above.value.code == "INVALID_INPUT"
    with pytest.raises(CliError) as boolean:
        daemon._request_integer(True, "limit", minimum=0, maximum=10)
    assert boolean.value.code == "INVALID_INPUT"


def test_http_call_unpacks_http_error_and_non_ok_envelopes(monkeypatch):
    import io

    endpoint = {"host": "127.0.0.1", "port": 18080, "token": "tok"}

    class _FakeResp:
        def __init__(self, payload):
            self._raw = json.dumps(payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._raw

    # 1. HTTPError with structured error envelope preserves __cause__
    http_err = urllib.error.HTTPError(
        "http://127.0.0.1:18080/v1/inspect",
        404,
        "Not Found",
        {},
        io.BytesIO(json.dumps({
            "ok": False,
            "error": {"code": "NOT_FOUND", "message": "run missing", "hint": "check run_id", "details": {"id": "r1"}},
        }).encode("utf-8")),
    )
    monkeypatch.setattr(daemon, "_loopback_opener", lambda: mock.Mock(open=mock.Mock(side_effect=http_err)))
    with pytest.raises(CliError) as exc_info:
        daemon._http_call(endpoint, "GET", "/v1/inspect?run_id=r1")
    assert exc_info.value.code == "NOT_FOUND"
    assert exc_info.value.message == "run missing"
    assert exc_info.value.hint == "check run_id"
    assert exc_info.value.details == {"id": "r1"}
    assert exc_info.value.__cause__ is http_err

    # 2. HTTPError with empty JSON error uses fallback message/hint and preserves __cause__
    fallback_http_err = urllib.error.HTTPError(
        "http://127.0.0.1:18080/v1/status",
        503,
        "Service Unavailable",
        {},
        io.BytesIO(json.dumps({"ok": False}).encode("utf-8")),
    )
    monkeypatch.setattr(daemon, "_loopback_opener", lambda: mock.Mock(open=mock.Mock(side_effect=fallback_http_err)))
    with pytest.raises(CliError) as exc_info:
        daemon._http_call(endpoint, "GET", "/v1/status")
    assert exc_info.value.code == "SERVICE_ERROR"
    assert exc_info.value.message == "daemon HTTP 503"
    assert exc_info.value.hint == "inspect daemon error details or run `research_cli.py daemon status`"
    assert exc_info.value.details is None
    assert exc_info.value.__cause__ is fallback_http_err

    # 3. HTTP 200 non-ok JSON response unpacks error without chaining __cause__
    monkeypatch.setattr(
        daemon,
        "_loopback_opener",
        lambda: mock.Mock(open=mock.Mock(return_value=_FakeResp({
            "ok": False,
            "error": {"code": "SESSION_BUSY", "message": "locked", "hint": "retry later", "details": {"pid": 9}},
        }))),
    )
    with pytest.raises(CliError) as exc_info:
        daemon._http_call(endpoint, "POST", "/v1/config", body={})
    assert exc_info.value.code == "SESSION_BUSY"
    assert exc_info.value.message == "locked"
    assert exc_info.value.hint == "retry later"
    assert exc_info.value.details == {"pid": 9}
    assert exc_info.value.__cause__ is None

    # 4. HTTP 200 non-ok JSON response with missing error uses fallback message/hint and no __cause__
    monkeypatch.setattr(
        daemon,
        "_loopback_opener",
        lambda: mock.Mock(open=mock.Mock(return_value=_FakeResp({"ok": False}))),
    )
    with pytest.raises(CliError) as exc_info:
        daemon._http_call(endpoint, "POST", "/v1/config", body={})
    assert exc_info.value.code == "SERVICE_ERROR"
    assert exc_info.value.message == "daemon rejected request"
    assert exc_info.value.hint == "inspect daemon logs and `research_cli.py daemon status`"
    assert exc_info.value.details is None
    assert exc_info.value.__cause__ is None


def test_notify_gate_not_blocked_by_slow_gate_ready(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    srv = daemon.DaemonServer(engine)
    entered = threading.Event()
    allow_exit = threading.Event()
    calls = 0

    def slow_gate_ready(_engine, *, run_id=None, gate=None, inbox=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert allow_exit.wait(timeout=5.0), "slow_gate_ready was never released"
            return None
        return {"ready": True, "reason": "gate_ready", "inbox": {"actionable": []}}

    monkeypatch.setattr(daemon, "_gate_ready", slow_gate_ready)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(srv.wait_for_gate, max_wait_seconds=5.0)
        assert entered.wait(timeout=2.0)

        # notify_gate() MUST return while slow_gate_ready is still blocked on allow_exit.
        # If _gate_cond were held during _gate_ready(), this call would deadlock until allow_exit timed out.
        srv.notify_gate()
        allow_exit.set()

        # Notification arrived while waiter was in _gate_ready(); waiter must re-check
        # immediately rather than waiting for the 1.0s condition wait interval.
        result = waiter.result(timeout=2.0)
        assert result["woken"] is True
        assert result["reason"] == "gate_ready"
        assert calls == 2


def test_wait_for_gate_timeout_reuses_inbox_and_releases_lock(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    srv = daemon.DaemonServer(engine)
    inbox_calls = 0
    original_inbox = engine.inbox

    def counting_inbox(*args, **kwargs):
        nonlocal inbox_calls
        inbox_calls += 1
        # Verify _gate_cond is not held during engine.inbox()
        acquired = srv._gate_cond._lock.acquire(blocking=False)
        assert acquired, "_gate_cond must not be held during engine.inbox()"
        srv._gate_cond._lock.release()
        return original_inbox(*args, **kwargs)

    monkeypatch.setattr(engine, "inbox", counting_inbox)
    res = srv.wait_for_gate(max_wait_seconds=0.0)
    assert res["woken"] is False
    assert res["reason"] == "timeout"
    assert inbox_calls == 1

    # When run_id is specified, timeout fallback calls engine.inbox() outside _gate_cond.
    run_id = engine.propose({
        "name": "timeout-check",
        "design": "explore",
        "idea": "Check timeout fallback outside lock",
        "arms": [{"label": "c1", "expression": "rank(close)"}],
    })["run_id"]
    inbox_calls = 0
    res_run = srv.wait_for_gate(run_id=run_id, max_wait_seconds=0.0)
    assert res_run["woken"] is False
    assert res_run["reason"] == "timeout"
    assert inbox_calls == 1


def test_unified_daemon_start_hosts_warm_app_socket_and_cleans_up_on_stop():
    import tempfile
    from research_app import app_socket

    with tempfile.TemporaryDirectory(prefix="wqd_", dir="/tmp") as raw_dir:
        ws = Path(raw_dir) / "ws"
        ws.mkdir(mode=0o700)
        sock_file = Path(raw_dir) / "app.sock"
        env = {k: v for k, v in os.environ.items() if not k.startswith("BRAIN_")}
        env[app_socket.SOCKET_ENV_VAR] = str(sock_file)

        def cli(*args):
            proc = subprocess.run(
                [sys.executable, str(ROOT / "research_cli.py"), "--research-dir", str(ws), *args],
                capture_output=True, encoding="utf-8", cwd=str(ROOT), env=env, timeout=45,
            )
            return proc.returncode, json.loads(proc.stdout), proc.stderr

        try:
            rc, started, stderr = cli("daemon", "start")
            assert rc == 0, stderr
            daemon_pid = started["data"]["pid"]
            assert started["data"]["running"] is True
            assert started["data"]["app_socket"]["enabled"] is True

            # Wait for async background warm-up inside the same daemon process.
            deadline = time.monotonic() + 15.0
            ping_res = {}
            while time.monotonic() < deadline:
                ping_res = app_socket.send_control("ping", timeout=2.0, sock_path=str(sock_file))
                if ping_res.get("pong") is True:
                    break
                time.sleep(0.05)
            assert ping_res == {"pong": True}, f"embedded warm socket did not become ready: {ping_res}"

            # Verify warm Unix socket shares the exact same PID as the HTTP daemon.
            app_stat = app_socket.send_control("status", timeout=5.0, sock_path=str(sock_file))
            assert app_stat["running"] is True
            assert app_stat["pid"] == daemon_pid
            assert app_stat["socket"] == str(sock_file)

            # Verify a real fast CLI command (`brief`) routes through the unified daemon socket.
            rc, brief_doc, stderr = cli("brief")
            assert rc == 0, stderr
            assert brief_doc["ok"] is True

            # Verify daemon status reflects live warm socket telemetry and request count.
            rc, dstat, stderr = cli("daemon", "status")
            assert rc == 0, stderr
            assert dstat["data"]["app_socket"]["running"] is True
            assert dstat["data"]["app_socket"]["state"] == "ready"
            assert dstat["data"]["app_socket"]["requests_served"] >= 3
        finally:
            rc_stop, stop_doc, stderr_stop = cli("daemon", "stop")
            assert rc_stop == 0, stderr_stop
            assert stop_doc["data"]["stopped"] is True

        assert not sock_file.exists(), "unified daemon stop must unlink its Unix socket"


def test_daemon_embedded_app_socket_skips_when_socket_already_live(tmp_path):
    import socket as _socket
    import struct as _struct
    import tempfile
    from research_app import app_socket

    with tempfile.TemporaryDirectory(prefix="wql_", dir="/tmp") as raw_dir:
        sock_path = os.path.join(raw_dir, "live.sock")
        ext_srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
        ext_srv.bind(sock_path)
        os.chmod(sock_path, 0o600)
        ext_srv.listen(4)
        ext_srv.settimeout(0.1)
        stop_ext = threading.Event()

        def _serve_pong():
            while not stop_ext.is_set():
                try:
                    conn, _ = ext_srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                try:
                    conn.recv(4096)
                    body = b'{"ok":true,"command":"app","data":{"pong":true}}\n'
                    conn.sendall(_struct.pack(app_socket.HEADER_FORMAT, 0, len(body), 0) + body)
                finally:
                    conn.close()

        t = threading.Thread(target=_serve_pong, daemon=True)
        t.start()
        engine = state_machine.StateMachineEngine(tmp_path)
        srv = daemon.DaemonServer(engine, enable_app_socket=True, app_socket_path=sock_path)
        try:
            srv.start()
            deadline = time.monotonic() + 5.0
            snap = {}
            while time.monotonic() < deadline:
                snap = srv.status_snapshot()["app_socket"]
                if snap.get("state") == "skipped":
                    break
                time.sleep(0.02)
            assert snap["state"] == "skipped"
            assert snap["reason"] == "socket_in_use"
            assert snap["running"] is False
            # Existing external socket must still respond untouched.
            assert app_socket.send_control("ping", timeout=2.0, sock_path=sock_path) == {"pong": True}
        finally:
            srv.stop()
            # Daemon stop must NOT unlink the external server's socket.
            assert os.path.exists(sock_path)
            stop_ext.set()
            t.join(timeout=2.0)
            ext_srv.close()


def test_probe_endpoint_uses_zero_io_health_route_and_raised_backlog(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    srv = daemon.DaemonServer(engine)
    try:
        ep = srv.start()
        assert srv._httpd.request_queue_size >= 64
        monkeypatch.setattr(
            srv,
            "status_snapshot",
            lambda: (_ for _ in ()).throw(AssertionError("probe should use /v1/health, not status_snapshot")),
        )
        probed = daemon._probe_endpoint(engine)
        assert probed is not None
        assert probed["pid"] == ep["pid"]
        health = daemon._http_call(ep, "GET", "/v1/health", timeout=2.0)
        assert health["running"] is True
        assert health["server_running"] is True
    finally:
        srv.stop()


def test_wait_for_gate_uses_lightweight_probes_and_detects_external_db_writes(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    srv = daemon.DaemonServer(engine)
    run_id = engine.propose({
        "name": "wait-lightweight",
        "design": "explore",
        "idea": "Verify wait avoids full inbox/doc_json polls while catching external writes",
        "arms": [{"label": "c1", "expression": "rank(close)"}],
    })["run_id"]

    inbox_calls = 0
    orig_inbox = engine.inbox

    def count_inbox(*args, **kwargs):
        nonlocal inbox_calls
        inbox_calls += 1
        return orig_inbox(*args, **kwargs)

    monkeypatch.setattr(engine, "inbox", count_inbox)

    # Idle wait across a 1.0s tick must not decode full doc_json or call engine.inbox() until final timeout.
    with mock.patch.object(engine, "load_run_raw", side_effect=AssertionError("should not decode doc_json while AUTO")):
        res = srv.wait_for_gate(run_id=run_id, max_wait_seconds=1.15)
    assert res["woken"] is False
    assert res["reason"] == "timeout"
    assert inbox_calls == 1

    # Simulate an out-of-process write updating run state to GATE_TRIAGE without calling srv.notify_gate().
    inbox_calls = 0

    def external_transition():
        time.sleep(0.15)
        doc = engine.load_run_raw(run_id)
        doc["state"] = "GATE_TRIAGE"
        engine.save_run(doc, from_state="AUTO_PREFLIGHT", trigger="external-process")

    t = threading.Thread(target=external_transition, daemon=True)
    t.start()
    try:
        woken = srv.wait_for_gate(max_wait_seconds=3.0)
    finally:
        t.join(timeout=2.0)
    assert woken["woken"] is True
    assert woken["reason"] == "gate_ready"
    assert inbox_calls == 1
