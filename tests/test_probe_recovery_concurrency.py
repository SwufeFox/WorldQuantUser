"""Concurrency, non-blocking Retry-After, session isolation, and checkpoint coalescing tests."""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from unittest import mock

import pytest
import requests

import brain_core.transport as brain_transport
import machine_lib as ml
import simulation_slots
from research_app import exp_probe_recovery


def _alpha_payload(alpha_id: str, fitness: float = 1.25) -> dict:
    metrics = {
        "sharpe": 1.8,
        "fitness": fitness,
        "turnover": 0.12,
        "returns": 0.15,
    }
    return {
        "id": alpha_id,
        "status": "COMPLETE",
        "is": {**metrics, "checks": []},
        "train": dict(metrics),
        "test": dict(metrics),
        "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 6, "testPeriod": "P1Y"},
    }


def _make_row(index: int, *, alpha_id: str | None = None, progress_url: str | None = None) -> dict:
    row = {
        "label": f"arm_{index:02d}",
        "expression": f"rank(close + {index})",
        "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 6},
        "submission_attempted": True,
        "status": "PENDING",
        "train_fitness": None,
    }
    if alpha_id is not None:
        row["alpha_id"] = alpha_id
        row["metrics_pending"] = True
    if progress_url is not None:
        row["progress_url"] = progress_url
    return row


def _write_probe_batch(path: Path, count: int) -> Path:
    arms = []
    rows = []
    records = []
    for index in range(count):
        label = f"arm_{index:02d}"
        settings = {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 6}
        expr = f"rank(close + {index})"
        url = f"https://api.worldquantbrain.com/simulations/sim-{index:02d}"
        arms.append({
            "label": label,
            "role": "candidate",
            "expression": expr,
            "settings": settings,
            "arm_index": index,
        })
        rows.append({
            "label": label,
            "expression": expr,
            "settings": settings,
            "status": "PENDING",
            "submission_attempted": True,
            "progress_url": url,
            "train_fitness": None,
        })
        records.append({
            "mechanism": label,
            "expression": expr,
            "settings": settings,
            "decay": 6,
            "status": "PENDING",
            "submission_attempted": True,
            "progress_url": url,
        })
    document = {
        "arms": arms,
        "rows": rows,
        "records": records,
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def test_poll_simulation_and_fetch_alpha_metrics_nonblocking_returns_immediately():
    session = object()
    retry_response = _FakeResponse(200, {"progress": 0.4}, headers={"Retry-After": "12"})
    alpha_retry_response = _FakeResponse(429, {}, headers={"Retry-After": "7"})

    with mock.patch.object(brain_transport, "_get_poll_response", return_value=retry_response), \
            mock.patch.object(brain_transport, "sleep", side_effect=AssertionError("must not sleep")):
        result = ml.poll_simulation(
            session,
            "https://api.worldquantbrain.com/simulations/sim-nb",
            deadline=time.monotonic() + 60,
            sleep_on_retry_after=False,
        )
    assert result["status"] == "PENDING"
    assert result["next_poll_after_seconds"] == 12.0
    assert result["progress_observation"]["progress"] == 0.4

    with mock.patch.object(brain_transport, "_get_poll_response", return_value=alpha_retry_response), \
            mock.patch.object(brain_transport, "sleep", side_effect=AssertionError("must not sleep")):
        deferred = ml.fetch_alpha_metrics(
            session,
            "A_NB",
            deadline=time.monotonic() + 60,
            sleep_on_retry_after=False,
        )
    assert deferred == {"_deferred": True, "next_poll_after_seconds": 7.0}


def test_poll_json_when_ready_default_keeps_blocking_sleep():
    session = object()
    responses = iter([
        _FakeResponse(200, {"progress": 0.5}, headers={"Retry-After": "1.5"}),
        _FakeResponse(200, {"status": "COMPLETE", "alpha": "A_BLOCK"}),
    ])
    slept = []
    with mock.patch.object(brain_transport, "_get_poll_response", side_effect=lambda *a, **kw: next(responses)), \
            mock.patch.object(brain_transport, "sleep", side_effect=slept.append):
        result = ml.poll_simulation(
            session,
            "https://api.worldquantbrain.com/simulations/sim-block",
            deadline=time.monotonic() + 60,
        )
    assert result == {"status": "COMPLETE", "alpha": "A_BLOCK"}
    assert slept == [1.5]


def test_recover_probe_rows_bounded_worker_concurrency_and_main_thread_callbacks():
    rows = [
        _make_row(i, progress_url=f"https://api.worldquantbrain.com/simulations/sim-{i:02d}")
        for i in range(12)
    ]
    main_tid = threading.get_ident()
    callback_tids = set()
    lock = threading.Lock()
    active = 0
    peak = 0

    def fake_poll(_session, url, deadline=None, sleep_on_retry_after=True, **_kw):
        nonlocal active, peak
        assert sleep_on_retry_after is False
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        idx = url.rsplit("-", 1)[-1]
        return {"status": "COMPLETE", "alpha": f"A{idx}"}

    def fake_metrics(_session, alpha_id, deadline=None, sleep_on_retry_after=True, **_kw):
        nonlocal active, peak
        assert sleep_on_retry_after is False
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.03)
        with lock:
            active -= 1
        return _alpha_payload(alpha_id)

    def on_progress(_row, _raw=None):
        callback_tids.add(threading.get_ident())

    with mock.patch.object(ml, "poll_simulation", side_effect=fake_poll), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics):
        outcome = exp_probe_recovery._recover_probe_rows(
            object(), rows, on_progress=on_progress, deadline=time.monotonic() + 10.0, max_workers=4
        )

    assert outcome["recovered"] == 12
    assert outcome["still_missing"] == []
    assert 2 <= peak <= 4
    assert callback_tids == {main_tid}


def test_recover_probe_rows_nonblocking_retry_after_avoids_head_of_line_starvation():
    rows = [
        _make_row(i, progress_url=f"https://api.worldquantbrain.com/simulations/sim-{i:02d}")
        for i in range(10)
    ]

    def fake_poll(_session, url, deadline=None, sleep_on_retry_after=True, **_kw):
        time.sleep(0.02)
        if url.endswith("sim-00"):
            # Long Retry-After that exceeds the 1.0s deadline; must not block arms 01..09.
            return {"status": "PENDING", "progress_url": url, "next_poll_after_seconds": 5.0}
        idx = url.rsplit("-", 1)[-1]
        return {"status": "COMPLETE", "alpha": f"A{idx}"}

    def fake_metrics(_session, alpha_id, deadline=None, sleep_on_retry_after=True, **_kw):
        time.sleep(0.02)
        return _alpha_payload(alpha_id)

    start = time.monotonic()
    with mock.patch.object(ml, "poll_simulation", side_effect=fake_poll), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics):
        outcome = exp_probe_recovery._recover_probe_rows(
            object(), rows, deadline=start + 1.0, max_workers=8
        )
    elapsed = time.monotonic() - start

    assert outcome["recovered"] == 9
    assert outcome["still_missing"] == ["arm_00"]
    assert elapsed < 0.8


def test_recover_probe_rows_reschedules_short_poll_and_metrics_delays():
    rows = [
        _make_row(0, progress_url="https://api.worldquantbrain.com/simulations/sim-00"),
        _make_row(1, alpha_id="A01"),
    ]
    poll_calls = {"count": 0}
    metrics_calls = {"A00": 0, "A01": 0}

    def fake_poll(_session, url, deadline=None, sleep_on_retry_after=True, **_kw):
        poll_calls["count"] += 1
        if poll_calls["count"] == 1:
            return {"status": "PENDING", "progress_url": url, "next_poll_after_seconds": 0.06}
        return {"status": "COMPLETE", "alpha": "A00"}

    def fake_metrics(_session, alpha_id, deadline=None, sleep_on_retry_after=True, **_kw):
        metrics_calls[alpha_id] += 1
        if alpha_id == "A01" and metrics_calls[alpha_id] == 1:
            return {"_deferred": True, "next_poll_after_seconds": 0.06}
        return _alpha_payload(alpha_id)

    with mock.patch.object(ml, "poll_simulation", side_effect=fake_poll), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics):
        outcome = exp_probe_recovery._recover_probe_rows(
            object(), rows, deadline=time.monotonic() + 5.0, max_workers=4
        )

    assert outcome["recovered"] == 2
    assert outcome["still_missing"] == []
    assert poll_calls["count"] == 2
    assert metrics_calls == {"A00": 1, "A01": 2}


def test_recover_probe_rows_auth_error_cancels_pending_and_closes_isolated_sessions():
    rows = [
        _make_row(i, progress_url=f"https://api.worldquantbrain.com/simulations/sim-{i:02d}")
        for i in range(10)
    ]
    base_session = requests.Session()
    created = []
    poll_started = []
    lock = threading.Lock()

    def make_isolated(src):
        assert src is base_session
        sess = mock.MagicMock(spec=requests.Session)
        with lock:
            created.append(sess)
        return sess

    def fake_poll(_session, url, deadline=None, sleep_on_retry_after=True, **_kw):
        with lock:
            poll_started.append(url)
        if url.endswith("sim-00"):
            raise ml.AuthError("expired session")
        time.sleep(0.05)
        return {"status": "PENDING", "progress_url": url, "next_poll_after_seconds": 0.05}

    try:
        with mock.patch.object(ml, "isolated_session", side_effect=make_isolated), \
                mock.patch.object(ml, "poll_simulation", side_effect=fake_poll):
            with pytest.raises(ml.AuthError, match="expired session"):
                exp_probe_recovery._recover_probe_rows(
                    base_session, rows, deadline=time.monotonic() + 10.0, max_workers=2
                )
    finally:
        base_session.close()

    assert 1 <= len(created) <= 2
    assert all(sess.close.call_count == 1 for sess in created)
    # Pending futures beyond the initial active workers were cancelled / skipped.
    assert len(poll_started) < len(rows)


def test_recover_probe_rows_isolated_session_created_for_requests_session_only():
    rows = [_make_row(i, alpha_id=f"A{i:02d}") for i in range(6)]
    base_session = requests.Session()
    created = []
    lock = threading.Lock()

    def make_isolated(src):
        assert src is base_session
        sess = mock.MagicMock(spec=requests.Session)
        with lock:
            created.append(sess)
        return sess

    def fake_metrics(sess, alpha_id, deadline=None, sleep_on_retry_after=True, **_kw):
        assert sess is not base_session
        time.sleep(0.01)
        return _alpha_payload(alpha_id)

    try:
        with mock.patch.object(ml, "isolated_session", side_effect=make_isolated), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics):
            outcome = exp_probe_recovery._recover_probe_rows(
                base_session, rows, deadline=time.monotonic() + 5.0, max_workers=3
            )
    finally:
        base_session.close()

    assert outcome["recovered"] == 6
    assert 1 <= len(created) <= 3
    assert all(sess.close.call_count == 1 for sess in created)

    # Non-requests.Session test double is reused directly without isolated_session.
    rows2 = [_make_row(i, alpha_id=f"B{i:02d}") for i in range(4)]
    fake_double = object()
    seen = []

    def fake_metrics_double(sess, alpha_id, deadline=None, sleep_on_retry_after=True, **_kw):
        seen.append(sess)
        return _alpha_payload(alpha_id)

    with mock.patch.object(ml, "isolated_session", side_effect=AssertionError("should not isolate")), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics_double):
        outcome2 = exp_probe_recovery._recover_probe_rows(
            fake_double, rows2, deadline=time.monotonic() + 5.0, max_workers=4
        )
    assert outcome2["recovered"] == 4
    assert all(s is fake_double for s in seen)


def test_recover_probe_rows_omits_sleep_on_retry_after_for_legacy_monkeypatch():
    rows = [
        _make_row(0, progress_url="https://api.worldquantbrain.com/simulations/sim-00"),
        _make_row(1, progress_url="https://api.worldquantbrain.com/simulations/sim-01"),
    ]

    def legacy_poll(session, url, deadline=None):
        if url.endswith("sim-00"):
            return {"status": "PENDING", "progress_url": url, "next_poll_after_seconds": 0.01}
        return {"status": "COMPLETE", "alpha": "A01"}

    def legacy_metrics(session, alpha_id, deadline=None):
        return _alpha_payload(alpha_id)

    with mock.patch.object(ml, "poll_simulation", side_effect=legacy_poll), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=legacy_metrics):
        outcome = exp_probe_recovery._recover_probe_rows(
            object(), rows, deadline=time.monotonic() + 5.0, max_workers=2
        )

    assert outcome["recovered"] == 1
    assert outcome["still_missing"] == ["arm_00"]
    assert outcome["matched"] == {"arm_01": "A01"}


def test_recover_probe_rows_preserves_still_missing_order_and_unidentified_lookup():
    rows = [
        _make_row(0, progress_url="https://api.worldquantbrain.com/simulations/sim-00"),
        _make_row(1),  # unidentified -> resolved via _probe_recovery_index
        _make_row(2, progress_url="https://api.worldquantbrain.com/simulations/sim-02"),
        _make_row(3),  # unidentified -> not found in index
    ]
    key1 = exp_probe_recovery._recovery_expression_key(rows[1]["expression"], "FASTEXPR")
    sig1 = exp_probe_recovery._settings_signature(rows[1]["settings"])

    def fake_poll(_session, url, deadline=None, sleep_on_retry_after=True, **_kw):
        raise ml.NotFound("missing")

    def fake_metrics(_session, alpha_id, deadline=None, sleep_on_retry_after=True, **_kw):
        return _alpha_payload(alpha_id)

    with mock.patch.object(ml, "poll_simulation", side_effect=fake_poll), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics), \
            mock.patch.object(
                exp_probe_recovery,
                "_probe_recovery_index",
                return_value={key1: [{"alpha_id": "A01", "signature": sig1}]},
            ):
        outcome = exp_probe_recovery._recover_probe_rows(
            object(), rows, deadline=time.monotonic() + 5.0, max_workers=4
        )

    assert outcome["recovered"] == 1
    assert outcome["matched"] == {"arm_01": "A01"}
    assert outcome["still_missing"] == ["arm_00", "arm_02", "arm_03"]


def test_recover_probe_batch_coalesces_checkpoint_writes_and_reconciles_each_event(tmp_path):
    batch_path = _write_probe_batch(tmp_path / "batch.json", 20)
    args = argparse.Namespace(recover=str(batch_path), max_wait=30.0, summary=False)

    reconcile_calls = []
    save_calls = []
    real_save = exp_probe_recovery._save_probe_checkpoint

    def spy_save(document, target, *, indent=None):
        save_calls.append(len([r for r in document["records"] if r.get("alpha_id")]))
        return real_save(document, target, indent=indent)

    def fake_poll(_session, url, deadline=None, sleep_on_retry_after=True, **_kw):
        idx = url.rsplit("-", 1)[-1]
        return {"status": "COMPLETE", "alpha": f"A{idx}"}

    def fake_metrics(_session, alpha_id, deadline=None, sleep_on_retry_after=True, **_kw):
        return _alpha_payload(alpha_id)

    def with_session(_args, fn, **_kw):
        return fn(object())

    with mock.patch.object(ml, "poll_simulation", side_effect=fake_poll), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics), \
            mock.patch.object(exp_probe_recovery, "_probe_halves"), \
            mock.patch.object(exp_probe_recovery, "_probe_reconcile"), \
            mock.patch.object(exp_probe_recovery, "_validate_saved_native_owner"), \
            mock.patch.object(simulation_slots, "reconcile_record", side_effect=lambda rec, acc: reconcile_calls.append(rec.get("mechanism"))), \
            mock.patch.object(exp_probe_recovery, "_save_probe_checkpoint", side_effect=spy_save):
        result = exp_probe_recovery._recover_probe_batch(args, batch_path, with_session=with_session)

    assert result["recovered"] == 20
    # 20 arms * 2 progress callbacks (poll resolved + metrics fetched) = 40 slot reconciliations.
    assert len(reconcile_calls) == 40
    # Coalesced to 1 flush in finally + 1 final post-reconcile save (instead of 40 + 1).
    assert len(save_calls) == 2


def test_recover_probe_batch_flushes_dirty_checkpoint_on_auth_error(tmp_path):
    batch_path = _write_probe_batch(tmp_path / "batch_auth.json", 6)
    args = argparse.Namespace(recover=str(batch_path), max_wait=30.0, summary=False)

    def fake_poll(_session, url, deadline=None, sleep_on_retry_after=True, **_kw):
        if url.endswith("sim-00"):
            return {"status": "COMPLETE", "alpha": "A00"}
        time.sleep(0.05)
        raise ml.AuthError("token expired")

    def fake_metrics(_session, alpha_id, deadline=None, sleep_on_retry_after=True, **_kw):
        return _alpha_payload(alpha_id)

    def with_session(_args, fn, **_kw):
        return fn(object())

    with mock.patch.object(ml, "poll_simulation", side_effect=fake_poll), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics), \
            mock.patch.object(exp_probe_recovery, "_probe_halves"), \
            mock.patch.object(exp_probe_recovery, "_probe_reconcile"), \
            mock.patch.object(exp_probe_recovery, "_validate_saved_native_owner"):
        with pytest.raises(ml.AuthError, match="token expired"):
            exp_probe_recovery._recover_probe_batch(args, batch_path, with_session=with_session)

    saved = json.loads(batch_path.read_text(encoding="utf-8"))
    assert saved["records"][0]["alpha_id"] == "A00"
    assert saved["rows"][0]["train_fitness"] == 1.25


def test_recover_probe_batch_flushes_periodically_when_interval_elapses(tmp_path):
    batch_path = _write_probe_batch(tmp_path / "batch_periodic.json", 6)
    args = argparse.Namespace(recover=str(batch_path), max_wait=30.0, summary=False)
    save_calls = []
    real_save = exp_probe_recovery._save_probe_checkpoint

    def spy_save(document, target, *, indent=None):
        save_calls.append(time.monotonic())
        return real_save(document, target, indent=indent)

    def fake_poll(_session, url, deadline=None, sleep_on_retry_after=True, **_kw):
        time.sleep(0.03)
        idx = url.rsplit("-", 1)[-1]
        return {"status": "COMPLETE", "alpha": f"A{idx}"}

    def fake_metrics(_session, alpha_id, deadline=None, sleep_on_retry_after=True, **_kw):
        time.sleep(0.03)
        return _alpha_payload(alpha_id)

    def with_session(_args, fn, **_kw):
        return fn(object())

    with mock.patch.object(exp_probe_recovery, "_PROBE_CHECKPOINT_FLUSH_INTERVAL", 0.05), \
            mock.patch.object(exp_probe_recovery, "_PROBE_RECOVERY_MAX_WORKERS", 2), \
            mock.patch.object(ml, "poll_simulation", side_effect=fake_poll), \
            mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics), \
            mock.patch.object(exp_probe_recovery, "_probe_halves"), \
            mock.patch.object(exp_probe_recovery, "_probe_reconcile"), \
            mock.patch.object(exp_probe_recovery, "_validate_saved_native_owner"), \
            mock.patch.object(exp_probe_recovery, "_save_probe_checkpoint", side_effect=spy_save):
        result = exp_probe_recovery._recover_probe_batch(args, batch_path, with_session=with_session)

    assert result["recovered"] == 6
    # Periodic flushes occurred during recovery (>2 total saves including final post-reconcile)
    # while still far fewer than the 12 uncoalesced progress events + 1 final save.
    assert 3 <= len(save_calls) < 12
