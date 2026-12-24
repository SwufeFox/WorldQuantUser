"""Unit tests for brain_core.auth.worker_sessions and its concurrent fetcher integrations."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import pytest
import requests

import machine_lib as ml
from brain_core import auth


ROOT = Path(__file__).resolve().parent.parent


def test_worker_sessions_reexported_from_machine_lib():
    assert ml.worker_sessions is auth.worker_sessions


@pytest.mark.parametrize("worker_count", [0, 1, -2])
def test_worker_sessions_single_or_nonpositive_worker_returns_source_without_factory(worker_count):
    source = requests.Session()
    try:
        factory = mock.Mock(side_effect=AssertionError("factory must not be called"))
        with auth.worker_sessions(source, worker_count, factory=factory) as get_worker_session:
            assert get_worker_session() is source
            assert get_worker_session() is source
        factory.assert_not_called()
    finally:
        source.close()


def test_worker_sessions_worker_count_one_does_not_import_requests():
    code = (
        "import sys\n"
        "import machine_lib as ml\n"
        "src = object()\n"
        "with ml.worker_sessions(src, 1) as get_s:\n"
        "    assert get_s() is src\n"
        "assert 'requests' not in sys.modules, 'requests was eagerly imported for worker_count=1'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"


def test_worker_sessions_non_requests_session_double_skips_isolation():
    double = object()
    factory = mock.Mock(side_effect=AssertionError("factory must not be called for test double"))
    with auth.worker_sessions(double, 4, factory=factory) as get_worker_session:
        with ThreadPoolExecutor(max_workers=4) as executor:
            seen = list(executor.map(lambda _: get_worker_session(), range(8)))
    assert all(sess is double for sess in seen)
    factory.assert_not_called()


def test_worker_sessions_concurrent_cloning_reuses_per_thread_and_closes_on_exit():
    source = requests.Session()
    created = []
    lock = threading.Lock()
    barrier = threading.Barrier(3)

    def make_clone(src):
        assert src is source
        sess = mock.MagicMock(spec=requests.Session)
        with lock:
            created.append(sess)
        return sess

    def worker_fn(_idx):
        barrier.wait(timeout=5.0)
        first = get_worker_session()
        second = get_worker_session()
        assert first is second
        return threading.get_ident(), first

    try:
        with auth.worker_sessions(source, 3, factory=make_clone) as get_worker_session:
            with ThreadPoolExecutor(max_workers=3) as executor:
                pairs = list(executor.map(worker_fn, range(3)))
    finally:
        source.close()

    by_thread = dict(pairs)
    assert len(by_thread) == 3
    assert len({id(sess) for sess in by_thread.values()}) == 3
    assert len(created) == 3
    assert all(sess is not source for sess in created)
    assert all(sess.close.call_count == 1 for sess in created)


def test_worker_sessions_default_factory_delegates_to_isolated_session():
    source = requests.Session()
    created = []

    def fake_isolated(src):
        assert src is source
        sess = mock.MagicMock(spec=requests.Session)
        created.append(sess)
        return sess

    try:
        with mock.patch.object(auth, "isolated_session", side_effect=fake_isolated) as iso:
            with auth.worker_sessions(source, 2) as get_worker_session:
                clone = get_worker_session()
                assert clone is created[0]
                assert get_worker_session() is clone
        iso.assert_called_once_with(source)
        assert created[0].close.call_count == 1
    finally:
        source.close()


@pytest.mark.parametrize("exc_cls", [ml.AuthError, RuntimeError])
def test_worker_sessions_closes_all_created_sessions_on_error(exc_cls):
    source = requests.Session()
    created = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def make_clone(_src):
        sess = mock.MagicMock(spec=requests.Session)
        with lock:
            created.append(sess)
        return sess

    def worker_fn(_idx):
        sess = get_worker_session()
        barrier.wait(timeout=5.0)
        return sess

    try:
        with pytest.raises(exc_cls, match="boom"):
            with auth.worker_sessions(source, 2, factory=make_clone) as get_worker_session:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    list(executor.map(worker_fn, range(2)))
                raise exc_cls("boom")
    finally:
        source.close()

    assert len(created) == 2
    assert all(sess.close.call_count == 1 for sess in created)


def test_fetch_daily_pnls_flushes_writes_before_closing_worker_sessions():
    import json
    import pnl_store

    events = []
    events_lock = threading.Lock()
    a0_fetched = threading.Event()
    source = requests.Session()
    created = []

    def make_response(status, payload):
        resp = requests.Response()
        resp.status_code = status
        resp._content = json.dumps(payload).encode("utf-8")
        return resp

    def make_clone(_src):
        sess = mock.MagicMock(spec=requests.Session)

        def fake_get(url, params=None, timeout=None):
            aid = url.split("/alphas/")[1].split("/")[0]
            if aid == "A1":
                a0_fetched.wait(timeout=5.0)
                return make_response(401, {"detail": "unauthorized"})
            resp = make_response(200, {"records": [["2020-01-01", 1.0]], "count": 1})
            a0_fetched.set()
            return resp

        def record_close():
            with events_lock:
                events.append("close")

        sess.get.side_effect = fake_get
        sess.close.side_effect = record_close
        with events_lock:
            created.append(sess)
        return sess

    orig_write = pnl_store.write_pnl_many

    def tracked_write(*args, **kwargs):
        with events_lock:
            events.append("flush")
        return orig_write(*args, **kwargs)

    try:
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(auth, "isolated_session", side_effect=make_clone), \
                mock.patch.object(pnl_store, "write_pnl_many", side_effect=tracked_write):
            with pytest.raises(ml.AuthError):
                ml.fetch_daily_pnls(
                    source, ["A0", "A1"], cache_dir=directory, max_workers=2, write_batch_size=10
                )
    finally:
        source.close()

    assert len(created) >= 1
    assert all(sess.close.call_count == 1 for sess in created)
    assert "flush" in events
    assert events.index("flush") < events.index("close")


def test_run_concurrent_reads_and_worker_fanout_reexported_from_machine_lib():
    assert ml.run_concurrent_reads is auth.run_concurrent_reads
    assert ml.run_worker_fanout is auth.run_worker_fanout


def test_run_concurrent_reads_and_fanout_single_worker_do_not_import_requests():
    code = (
        "import sys\n"
        "import machine_lib as ml\n"
        "src = object()\n"
        "assert ml.run_concurrent_reads(src, {'a': lambda s: s is src}, max_workers=1) == {'a': (True, None)}\n"
        "res, errs, abort = ml.run_worker_fanout(src, [('k', 1)], lambda s, v: (s is src, v), max_workers=1)\n"
        "assert res == {'k': (True, 1)} and errs == {} and abort is None\n"
        "assert 'requests' not in sys.modules, 'requests was eagerly imported for single worker'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"


def test_run_worker_fanout_capture_vs_abort_and_priority_error():
    ready_to_abort = threading.Event()
    abort_barrier = threading.Barrier(2)
    non_abort_done = 0
    done_lock = threading.Lock()

    def _mark_non_abort():
        nonlocal non_abort_done
        with done_lock:
            non_abort_done += 1
            if non_abort_done == 3:
                ready_to_abort.set()

    def worker(_s, payload, _stop_event):
        if payload == "capture_val":
            _mark_non_abort()
            raise ValueError("per-item bad value")
        if payload == "capture_brain":
            _mark_non_abort()
            raise ml.ServiceError("per-item service failure")
        if payload == "none":
            _mark_non_abort()
            return None
        assert ready_to_abort.wait(timeout=5.0)
        abort_barrier.wait(timeout=5.0)
        if payload == "auth":
            raise ml.AuthError("expired")
        if payload == "captcha":
            raise ml.CaptchaRequired("solve captcha")
        return payload

    results, captured, abort_error = auth.run_worker_fanout(
        object(),
        [
            ("none", "none"),
            ("cap_val", "capture_val"),
            ("cap_brain", "capture_brain"),
            ("a", "auth"),
            ("c", "captcha"),
        ],
        worker,
        max_workers=5,
        abort_on=ml.AuthError,
        capture_on=(ml.BrainError, ValueError),
        pass_stop_event=True,
    )

    # AuthError/CaptchaRequired (subclasses of BrainError) must abort rather than be captured.
    assert isinstance(abort_error, ml.CaptchaRequired)
    assert "a" not in captured and "c" not in captured
    assert isinstance(captured["cap_val"], ValueError)
    assert isinstance(captured["cap_brain"], ml.ServiceError)
    assert results["none"] is None


def test_run_worker_fanout_unexpected_exception_cancels_and_closes_sessions():
    source = requests.Session()
    created = []
    lock = threading.Lock()
    entered = threading.Event()
    saw_stop = threading.Event()

    def make_clone(_src):
        sess = mock.MagicMock(spec=requests.Session)
        with lock:
            created.append(sess)
        return sess

    def worker(_s, payload, stop_event):
        if payload == "boom":
            entered.wait(timeout=5.0)
            raise RuntimeError("unexpected failure")
        entered.set()
        if stop_event.wait(timeout=5.0):
            saw_stop.set()
        return payload

    try:
        with pytest.raises(RuntimeError, match="unexpected failure"):
            auth.run_worker_fanout(
                source,
                [("slow", "slow"), ("boom", "boom")],
                worker,
                max_workers=2,
                factory=make_clone,
                abort_on=ml.AuthError,
                capture_on=(ValueError,),
                pass_stop_event=True,
            )
    finally:
        source.close()

    assert saw_stop.is_set()
    assert len(created) >= 1
    assert all(sess.close.call_count == 1 for sess in created)

