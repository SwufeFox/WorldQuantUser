"""Offline unit tests and concurrency benchmark for fast_wave single-flight relogin."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

import machine_lib as ml
from research_app import fast_wave


@pytest.fixture(autouse=True)
def _reset_relogin_state():
    """Ensure every test starts and ends with clean relogin coordinator state."""
    def _reset():
        with fast_wave._RELOGIN_COND:
            fast_wave._RELOGIN_LAST_TS = 0.0
            fast_wave._RELOGIN_COOLDOWN_UNTIL = 0.0
            fast_wave._RELOGIN_SESSION = None
            fast_wave._RELOGIN_IN_FLIGHT = False

    _reset()
    yield
    _reset()


def _make_legacy_blocking_relogin(lock: threading.Lock, load_session_fn, sleep_fn, note_fn, isolated_fn):
    """Reference copy of the previous lock-held _relogin_single_flight for before/after comparison."""
    state = {"last_ts": 0.0, "session": None}

    def _legacy(old_sess):
        with lock:
            now = time.time()
            if state["session"] is not None and (now - state["last_ts"]) < 20.0:
                return isolated_fn(state["session"])
            try:
                fresh = load_session_fn(refresh=True)
                state["session"] = fresh
                state["last_ts"] = time.time()
                return isolated_fn(fresh)
            except Exception as exc:
                wait = float(getattr(exc, "retry_after", None) or 20.0)
                clamped = min(max(wait, 10.0), 60.0)
                note_fn(f"wave relogin deferred ({exc}); sleeping {clamped:.0f}s")
                sleep_fn(clamped)
                return old_sess

    return _legacy


def _run_rate_limited_storm(
    *,
    num_threads: int,
    retry_after: float | None,
    use_legacy: bool = False,
    real_sleep_seconds: float = 0.06,
) -> dict:
    """Run a concurrent RateLimited storm and measure auth calls, lock-held sleeps, and stalls."""
    real_sleep = time.sleep
    metrics_lock = threading.Lock()
    auth_calls = 0
    auth_calls_while_lock_held = 0
    sleeps_while_lock_held = 0
    active_sleepers = 0
    max_concurrent_sleepers = 0
    requested_sleeps: list[float] = []
    notes: list[str] = []

    target_lock = threading.Lock() if use_legacy else fast_wave._RELOGIN_LOCK

    def fake_load_session(*, refresh=False):
        nonlocal auth_calls, auth_calls_while_lock_held
        assert refresh is True
        locked = target_lock.locked()
        with metrics_lock:
            auth_calls += 1
            if locked:
                auth_calls_while_lock_held += 1
        # Brief pause so concurrent peers contend on the coordinator.
        real_sleep(0.015)
        raise ml.RateLimited("HTTP 429 during auth", retry_after=retry_after)

    def fake_sleep(seconds: float):
        nonlocal sleeps_while_lock_held, active_sleepers, max_concurrent_sleepers
        locked = target_lock.locked()
        with metrics_lock:
            requested_sleeps.append(float(seconds))
            if locked:
                sleeps_while_lock_held += 1
            active_sleepers += 1
            if active_sleepers > max_concurrent_sleepers:
                max_concurrent_sleepers = active_sleepers
        try:
            real_sleep(real_sleep_seconds)
        finally:
            with metrics_lock:
                active_sleepers -= 1

    def fake_note(msg: str):
        with metrics_lock:
            notes.append(msg)

    def fake_isolated(sess):
        return SimpleNamespace(base=sess, isolated=True)

    if use_legacy:
        relogin_fn = _make_legacy_blocking_relogin(
            target_lock, fake_load_session, fake_sleep, fake_note, fake_isolated
        )
    else:
        with fast_wave._RELOGIN_COND:
            fast_wave._RELOGIN_LAST_TS = 0.0
            fast_wave._RELOGIN_COOLDOWN_UNTIL = 0.0
            fast_wave._RELOGIN_SESSION = None
            fast_wave._RELOGIN_IN_FLIGHT = False

        orig_load = ml.load_session
        orig_iso = ml.isolated_session
        orig_sleep = fast_wave.time.sleep
        orig_note = fast_wave.note
        ml.load_session = fake_load_session
        ml.isolated_session = fake_isolated
        fast_wave.time.sleep = fake_sleep
        fast_wave.note = fake_note
        relogin_fn = fast_wave._relogin_single_flight

    barrier = threading.Barrier(num_threads)
    results = [None] * num_threads
    errors: list[BaseException] = []
    old_sessions = [SimpleNamespace(worker=i) for i in range(num_threads)]

    def worker(idx: int):
        try:
            barrier.wait(timeout=5.0)
            results[idx] = relogin_fn(old_sessions[idx])
        except BaseException as exc:  # pragma: no cover - surfaced by assertion below
            with metrics_lock:
                errors.append(exc)

    try:
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            assert not t.is_alive(), "worker thread deadlocked"
    finally:
        if not use_legacy:
            ml.load_session = orig_load
            ml.isolated_session = orig_iso
            fast_wave.time.sleep = orig_sleep
            fast_wave.note = orig_note

    assert not errors, f"unexpected worker errors: {errors}"
    assert all(results[i] is old_sessions[i] for i in range(num_threads))

    if use_legacy:
        # Serialized sleeps add up sequentially across all workers.
        simulated_stall_seconds = sum(requested_sleeps)
    else:
        # Parallel sleeps complete within the single longest sleep window.
        simulated_stall_seconds = max(requested_sleeps) if requested_sleeps else 0.0

    return {
        "mode": "before_blocking" if use_legacy else "after_non_blocking",
        "num_threads": num_threads,
        "retry_after": retry_after,
        "auth_calls": auth_calls,
        "redundant_auth_calls": max(0, auth_calls - 1),
        "auth_calls_while_lock_held": auth_calls_while_lock_held,
        "sleeps_while_lock_held": sleeps_while_lock_held,
        "max_concurrent_sleepers": max_concurrent_sleepers,
        "requested_sleep_count": len(requested_sleeps),
        "simulated_stall_seconds": round(simulated_stall_seconds, 3),
    }


def test_relogin_single_flight_success_releases_lock_and_isolates_sessions(monkeypatch):
    real_sleep = time.sleep
    metrics_lock = threading.Lock()
    auth_calls = 0
    auth_while_locked = 0
    isolate_while_locked = 0
    base_sess = SimpleNamespace(token="fresh-token")

    def fake_load_session(*, refresh=False):
        nonlocal auth_calls, auth_while_locked
        assert refresh is True
        locked = fast_wave._RELOGIN_LOCK.locked()
        with metrics_lock:
            auth_calls += 1
            if locked:
                auth_while_locked += 1
        real_sleep(0.03)
        return base_sess

    def fake_isolated(sess):
        nonlocal isolate_while_locked
        locked = fast_wave._RELOGIN_LOCK.locked()
        with metrics_lock:
            if locked:
                isolate_while_locked += 1
        return SimpleNamespace(base=sess)

    monkeypatch.setattr(ml, "load_session", fake_load_session)
    monkeypatch.setattr(ml, "isolated_session", fake_isolated)

    num_threads = 24
    barrier = threading.Barrier(num_threads)
    results = [None] * num_threads

    def worker(idx: int):
        barrier.wait(timeout=5.0)
        results[idx] = fast_wave._relogin_single_flight(SimpleNamespace(old=idx))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert auth_calls == 1
    assert auth_while_locked == 0
    assert isolate_while_locked == 0
    assert all(r is not None and r.base is base_sess for r in results)
    assert len({id(r) for r in results}) == num_threads

    # Follow-up call within the 20s TTL reuses the cached base session without re-authenticating.
    cached = fast_wave._relogin_single_flight(SimpleNamespace(old="later"))
    assert cached.base is base_sess
    assert auth_calls == 1


@pytest.mark.parametrize("num_threads", [24, 32])
@pytest.mark.parametrize("retry_after", [10.0, 20.0, 60.0])
def test_relogin_rate_limited_storm_benchmark_24_and_32_workers(num_threads, retry_after):
    after = _run_rate_limited_storm(num_threads=num_threads, retry_after=retry_after, use_legacy=False)

    assert after["auth_calls"] == 1
    assert after["redundant_auth_calls"] == 0
    assert after["auth_calls_while_lock_held"] == 0
    assert after["sleeps_while_lock_held"] == 0
    assert after["max_concurrent_sleepers"] == num_threads
    assert after["requested_sleep_count"] == num_threads
    assert after["simulated_stall_seconds"] <= retry_after


def test_before_and_after_storm_benchmark_comparison():
    for retry_after, expected_before_24 in [(10.0, 240.0), (20.0, 480.0), (60.0, 1440.0)]:
        before_24 = _run_rate_limited_storm(
            num_threads=24, retry_after=retry_after, use_legacy=True, real_sleep_seconds=0.002
        )
        after_24 = _run_rate_limited_storm(
            num_threads=24, retry_after=retry_after, use_legacy=False, real_sleep_seconds=0.06
        )

        assert before_24["auth_calls"] == 24
        assert before_24["redundant_auth_calls"] == 23
        assert before_24["sleeps_while_lock_held"] == 24
        assert before_24["max_concurrent_sleepers"] == 1
        assert before_24["simulated_stall_seconds"] == pytest.approx(expected_before_24)

        assert after_24["auth_calls"] == 1
        assert after_24["redundant_auth_calls"] == 0
        assert after_24["sleeps_while_lock_held"] == 0
        assert after_24["max_concurrent_sleepers"] == 24
        assert after_24["simulated_stall_seconds"] <= retry_after

    before_32 = _run_rate_limited_storm(
        num_threads=32, retry_after=20.0, use_legacy=True, real_sleep_seconds=0.002
    )
    after_32 = _run_rate_limited_storm(
        num_threads=32, retry_after=20.0, use_legacy=False, real_sleep_seconds=0.06
    )
    assert before_32["redundant_auth_calls"] == 31
    assert before_32["sleeps_while_lock_held"] == 32
    assert before_32["max_concurrent_sleepers"] == 1
    assert after_32["auth_calls"] == 1
    assert after_32["redundant_auth_calls"] == 0
    assert after_32["sleeps_while_lock_held"] == 0
    assert after_32["max_concurrent_sleepers"] == 32
    assert after_32["simulated_stall_seconds"] <= 20.0


def test_relogin_mid_cooldown_arrival_sleeps_remaining_and_recovers(monkeypatch):
    clock = {"now": 100.0}
    sleeps: list[tuple[float, bool]] = []
    auth_calls = 0
    fresh_sess = SimpleNamespace(token="recovered")

    def fake_monotonic():
        return clock["now"]

    def fake_sleep(seconds: float):
        sleeps.append((seconds, fast_wave._RELOGIN_LOCK.locked()))

    def fake_load_session(*, refresh=False):
        nonlocal auth_calls
        auth_calls += 1
        if auth_calls == 1:
            raise ml.RateLimited("throttled", retry_after=30.0)
        return fresh_sess

    monkeypatch.setattr(fast_wave.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(fast_wave.time, "sleep", fake_sleep)
    monkeypatch.setattr(fast_wave, "note", lambda _msg: None)
    monkeypatch.setattr(ml, "load_session", fake_load_session)
    monkeypatch.setattr(ml, "isolated_session", lambda s: SimpleNamespace(base=s))

    old_a = SimpleNamespace(id="a")
    old_b = SimpleNamespace(id="b")
    old_c = SimpleNamespace(id="c")

    # 1. Leader fails at t=100.0 -> cooldown_until = 130.0, sleeps 30.0s outside lock.
    assert fast_wave._relogin_single_flight(old_a) is old_a
    assert auth_calls == 1
    assert sleeps == [(30.0, False)]

    # 2. Mid-cooldown caller at t=112.0 -> sleeps remaining 18.0s outside lock, no auth call.
    clock["now"] = 112.0
    assert fast_wave._relogin_single_flight(old_b) is old_b
    assert auth_calls == 1
    assert sleeps[-1] == (pytest.approx(18.0), False)

    # 3. Post-cooldown caller at t=130.5 -> refreshes, clears cooldown, returns isolated fresh session.
    clock["now"] = 130.5
    recovered = fast_wave._relogin_single_flight(old_c)
    assert auth_calls == 2
    assert recovered.base is fresh_sess
    assert fast_wave._RELOGIN_COOLDOWN_UNTIL == 0.0


@pytest.mark.parametrize(
    ("exc", "expected_wait"),
    [
        (ml.RateLimited("too low", retry_after=3.0), 10.0),
        (RuntimeError("generic failure"), 20.0),
        (ml.RateLimited("missing retry_after", retry_after=None), 20.0),
        (ml.RateLimited("too high", retry_after=150.0), 60.0),
    ],
)
def test_relogin_backoff_clamping_bounds(monkeypatch, exc, expected_wait):
    sleeps: list[tuple[float, bool]] = []
    monkeypatch.setattr(fast_wave.time, "sleep", lambda s: sleeps.append((s, fast_wave._RELOGIN_LOCK.locked())))
    monkeypatch.setattr(fast_wave, "note", lambda _msg: None)
    monkeypatch.setattr(ml, "load_session", lambda *, refresh=False: (_ for _ in ()).throw(exc))

    old_sess = SimpleNamespace(id="old")
    assert fast_wave._relogin_single_flight(old_sess) is old_sess
    assert sleeps == [(expected_wait, False)]


def test_relogin_clears_in_flight_on_base_exception(monkeypatch):
    class _SyntheticAbort(BaseException):
        pass

    real_sleep = time.sleep
    leader_entered = threading.Event()
    calls = 0
    calls_lock = threading.Lock()
    fresh_sess = SimpleNamespace(token="ok")

    def fake_load_session(*, refresh=False):
        nonlocal calls
        with calls_lock:
            calls += 1
            call_num = calls
        if call_num == 1:
            leader_entered.set()
            real_sleep(0.03)
            raise _SyntheticAbort("simulated interrupt")
        return fresh_sess

    monkeypatch.setattr(ml, "load_session", fake_load_session)
    monkeypatch.setattr(ml, "isolated_session", lambda s: SimpleNamespace(base=s))

    leader_exc: list[BaseException] = []
    peer_results: list[object] = []

    def leader():
        try:
            fast_wave._relogin_single_flight(SimpleNamespace(id="leader"))
        except _SyntheticAbort as exc:
            leader_exc.append(exc)

    def peer():
        assert leader_entered.wait(timeout=2.0)
        res = fast_wave._relogin_single_flight(SimpleNamespace(id="peer"))
        peer_results.append(res)

    t_leader = threading.Thread(target=leader)
    t_peers = [threading.Thread(target=peer) for _ in range(4)]
    t_leader.start()
    for t in t_peers:
        t.start()
    t_leader.join(timeout=5.0)
    for t in t_peers:
        t.join(timeout=5.0)
        assert not t.is_alive(), "peer thread deadlocked after leader BaseException"

    assert len(leader_exc) == 1
    assert fast_wave._RELOGIN_IN_FLIGHT is False
    assert len(peer_results) == 4
    assert all(r.base is fresh_sess for r in peer_results)


def test_extract_children_four_workers_on_401_uses_single_flight_not_login(monkeypatch):
    real_sleep = time.sleep
    metrics_lock = threading.Lock()
    direct_ml_login_calls = 0
    single_flight_calls = 0
    auth_calls = 0

    def forbidden_login():
        nonlocal direct_ml_login_calls
        with metrics_lock:
            direct_ml_login_calls += 1
        raise AssertionError("_extract_children must not call ml.login() directly")

    class _FakeSession:
        def __init__(self, expired: bool):
            self.expired = expired

        def get(self, url, timeout=15):
            cid = url.rsplit("/", 1)[-1]
            if self.expired:
                return SimpleNamespace(status_code=401, text="", headers={})
            return SimpleNamespace(
                status_code=200,
                text='{"alpha": "' + f"A_{cid}" + '"}',
                headers={},
                json=lambda: {"alpha": f"A_{cid}"},
            )

    def fake_load_session(*, refresh=False):
        nonlocal auth_calls
        assert refresh is True
        with metrics_lock:
            auth_calls += 1
        real_sleep(0.02)
        return _FakeSession(expired=False)

    orig_relogin = fast_wave._relogin_single_flight

    def spy_relogin(old_sess):
        nonlocal single_flight_calls
        with metrics_lock:
            single_flight_calls += 1
        return orig_relogin(old_sess)

    monkeypatch.setattr(ml, "login", forbidden_login)
    monkeypatch.setattr(ml, "load_session", fake_load_session)
    monkeypatch.setattr(ml, "isolated_session", lambda _s: _FakeSession(expired=False))
    monkeypatch.setattr(fast_wave, "_relogin_single_flight", spy_relogin)

    num_workers = 4
    barrier = threading.Barrier(num_workers)
    outputs = [None] * num_workers

    def extract_worker(idx: int):
        barrier.wait(timeout=5.0)
        sess, kids = fast_wave._extract_children(_FakeSession(expired=True), {"children": [f"child_{idx}"]})
        outputs[idx] = (sess, kids)

    threads = [threading.Thread(target=extract_worker, args=(i,)) for i in range(num_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert direct_ml_login_calls == 0
    assert single_flight_calls == num_workers
    assert auth_calls == 1
    for i in range(num_workers):
        sess, kids = outputs[i]
        assert sess.expired is False
        assert kids == [(f"A_child_{i}", None)]


if __name__ == "__main__":
    print(
        f"{'mode':<20} {'threads':>7} {'backoff':>7} {'auth':>5} {'redundant':>9} "
        f"{'lock_sleeps':>11} {'max_par_sleep':>13} {'stall_s':>9}"
    )
    for n_threads in (24, 32):
        for backoff in (10.0, 20.0, 60.0):
            for legacy in (True, False):
                row = _run_rate_limited_storm(
                    num_threads=n_threads,
                    retry_after=backoff,
                    use_legacy=legacy,
                    real_sleep_seconds=0.002 if legacy else 0.06,
                )
                print(
                    f"{row['mode']:<20} {row['num_threads']:>7} {row['retry_after']:>7.1f} "
                    f"{row['auth_calls']:>5} {row['redundant_auth_calls']:>9} "
                    f"{row['sleeps_while_lock_held']:>11} {row['max_concurrent_sleepers']:>13} "
                    f"{row['simulated_stall_seconds']:>9.1f}"
                )
