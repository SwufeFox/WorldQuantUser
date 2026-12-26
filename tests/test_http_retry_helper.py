"""Unit tests for shared research_app.runtime.get_json_with_retry helper."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from research_app.runtime import get_json_with_retry


def _resp(status_code: int, body=None, headers=None, text=None):
    return SimpleNamespace(
        status_code=status_code,
        text=("" if text is None and body is None else (text if text is not None else "{}")),
        headers=headers or {},
        json=(lambda: body),
    )


def test_get_json_with_retry_handles_401_429_and_status_sink():
    sleeps = []
    relogins = []
    responses = [
        _resp(401),
        _resp(429, headers={"Retry-After": "99"}),
        _resp(503),
        _resp(200, body={"ok": True}, text='{"ok": true}'),
    ]

    class _Sess:
        def __init__(self, tag):
            self.tag = tag

        def get(self, url, timeout=30):
            assert timeout == 15
            return responses.pop(0)

    def _on_401(old):
        relogins.append(old.tag)
        return _Sess("fresh")

    status_sink = [None]
    sess, data = get_json_with_retry(
        _Sess("old"),
        "https://api.worldquantbrain.com/alphas/A1",
        timeout=15,
        attempts=5,
        on_401=_on_401,
        retry_after_statuses=(429,),
        retry_after_default=3.0,
        retry_after_bounds=(1.5, 6.0),
        fallback_sleep=2.0,
        catch_response_errors=True,
        sleep_fn=sleeps.append,
        status_sink=status_sink,
    )
    assert sess.tag == "fresh"
    assert data == {"ok": True}
    assert relogins == ["old"]
    assert sleeps == [6.0, 2.0]
    assert status_sink == [200]


def test_get_json_with_retry_deadline_mode_and_unmasked_exceptions():
    sleeps = []
    calls = 0

    class _Sess:
        def get(self, url, timeout=30):
            nonlocal calls
            calls += 1
            if calls == 1:
                return _resp(202, headers={"Retry-After": "0.1"})
            return _resp(200, body={"checks": []}, text='{"checks": []}')

    _, data = get_json_with_retry(
        _Sess(),
        "https://api.worldquantbrain.com/alphas/P1/check",
        timeout=30,
        deadline=time.time() + 10.0,
        retry_after_bounds=(1.5, 5.0),
        catch_exceptions=(),
        sleep_fn=sleeps.append,
    )
    assert data == {"checks": []}
    assert sleeps == [1.5]

    class _BoomSess:
        def get(self, url, timeout=30):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        get_json_with_retry(
            _BoomSess(),
            "https://api.worldquantbrain.com/alphas/P1/check",
            deadline=time.time() + 10.0,
            catch_exceptions=(),
            sleep_fn=sleeps.append,
        )


def test_get_json_with_retry_exhaustion_records_exception_in_status_sink():
    sleeps = []
    status_sink = [None]

    class _ErrSess:
        def get(self, url, timeout=30):
            raise ValueError("network exploded")

    sess_in = _ErrSess()
    sess_out, data = get_json_with_retry(
        sess_in,
        "https://api.worldquantbrain.com/alphas/A2",
        attempts=2,
        fallback_sleep=2.0,
        catch_response_errors=True,
        sleep_fn=sleeps.append,
        status_sink=status_sink,
    )
    assert sess_out is sess_in
    assert data is None
    assert sleeps == [2.0, 2.0]
    assert status_sink == ["network exploded"]


def test_get_json_with_retry_expect_dict_nan_retry_after_and_deadline_plus_attempts(monkeypatch):
    from research_app import fast_wave, runtime

    sleeps = []
    responses = [
        _resp(200, body=["not", "a", "dict"], text='["not","a","dict"]'),
        _resp(200, body=None, text="null"),
        _resp(429, headers={"Retry-After": "nan"}),
        _resp(200, body={"alpha": "A99"}, text='{"alpha": "A99"}'),
    ]

    class _Sess:
        def get(self, _url, timeout=30):
            return responses.pop(0)

    monkeypatch.setattr(runtime.time, "sleep", sleeps.append)
    status_sink = [None]
    _, data = get_json_with_retry(
        _Sess(),
        "https://api.worldquantbrain.com/simulations/C1",
        attempts=5,
        deadline=time.time() + 30.0,
        retry_after_statuses=(429,),
        retry_after_default=2.5,
        retry_after_bounds=(1.0, 6.0),
        fallback_sleep=1.0,
        expect_dict=True,
        status_sink=status_sink,
    )
    assert data == {"alpha": "A99"}
    assert sleeps == [1.0, 1.0, 2.5]
    assert status_sink == [200]

    # Passing both deadline and attempts caps iterations at attempts even before deadline expires.
    calls = 0

    class _Always429:
        def get(self, _url, timeout=30):
            nonlocal calls
            calls += 1
            return _resp(429, headers={"Retry-After": "1"})

    _, res = get_json_with_retry(
        _Always429(),
        "https://api.worldquantbrain.com/simulations/C2",
        attempts=2,
        deadline=time.time() + 60.0,
        sleep_fn=lambda _s: None,
    )
    assert res is None
    assert calls == 2

    # fast_wave._extract_children retries non-dict HTTP 200 JSON without raising AttributeError.
    child_resps = [
        _resp(200, body=["bad"], text='["bad"]'),
        _resp(200, body={"alpha": "CHILD1"}, text='{"alpha":"CHILD1"}'),
    ]

    class _ChildSess:
        def get(self, _url, timeout=15):
            return child_resps.pop(0)

    monkeypatch.setattr(fast_wave.time, "sleep", lambda _s: None)
    _, extracted = fast_wave._extract_children(_ChildSess(), {"children": ["cid1"]})
    assert extracted == [("CHILD1", None)]


def test_parse_retry_after_and_malformed_200_json_retry():
    """parse_retry_after handles HTTP-dates and garbage safely; malformed 200 JSON retries cleanly."""
    from research_app.runtime import parse_retry_after

    assert parse_retry_after("not-a-number", 4.0, (1.0, 10.0)) == 4.0
    assert parse_retry_after("inf", 4.0, (1.0, 10.0)) == 4.0
    assert parse_retry_after("nan", 4.0, (1.0, 10.0)) == 4.0
    assert parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT", 4.0, (1.0, 10.0)) == 1.0
    assert parse_retry_after("7.5", 4.0, (1.0, 10.0)) == 7.5

    def _bad_json():
        raise ValueError("Expecting value")

    responses = [
        SimpleNamespace(status_code=200, text="<html>502</html>", headers={}, json=_bad_json),
        _resp(429, headers={"Retry-After": "garbage-date"}),
        _resp(200, body={"ok": True}, text='{"ok": true}'),
    ]
    sleeps: list[float] = []

    class _Sess:
        def get(self, _url, timeout=30):
            return responses.pop(0)

    status_sink = [None]
    _, data = get_json_with_retry(
        _Sess(),
        "https://api.worldquantbrain.com/alphas/A3",
        attempts=5,
        retry_after_statuses=(429,),
        retry_after_default=3.5,
        retry_after_bounds=(1.0, 6.0),
        fallback_sleep=1.25,
        catch_response_errors=False,
        sleep_fn=sleeps.append,
        status_sink=status_sink,
    )
    assert data == {"ok": True}
    assert sleeps == [1.25, 3.5]
    assert status_sink == [200]


def test_poll_simulation_location_grace_no_dead_tail_sleep_min_attempts_and_auth_errors():
    """poll_simulation_location handles grace, skips dead tail sleeps, supports min_attempts=1, and propagates auth errors."""
    import machine_lib as ml
    from research_app.runtime import CliError, poll_simulation_location

    # 1. Grace window extends deadline once progress >= 0.75, handles 401 refresh & HTTP-date 429,
    #    and treats FAIL as terminal.
    clock = [0.0]
    sleeps: list[float] = []
    relogins: list[str] = []

    def _sleep(sec: float):
        sleeps.append(sec)
        clock[0] += sec

    responses = [
        _resp(401),
        _resp(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),  # past date -> clamp to min 2.0
        _resp(200, body={"progress": 0.80}, text='{"progress": 0.80}', headers={"Retry-After": "6.0"}),
        _resp(200, body={"status": "FAIL", "message": "bad expr"}, text='{"status": "FAIL"}'),
    ]

    class _Sess:
        def __init__(self, tag):
            self.tag = tag

        def get(self, _url, timeout=30):
            return responses.pop(0)

    def _on_401(old):
        relogins.append(old.tag)
        return _Sess("fresh")

    sess, out = poll_simulation_location(
        _Sess("old"),
        "https://api.worldquantbrain.com/simulations/sim-1",
        max_wait_seconds=5.0,
        grace_wait_seconds=10.0,
        on_401=_on_401,
        retry_after_429_bounds=(2.0, 12.0),
        retry_after_200_bounds=(1.0, 10.0),
        sleep_fn=_sleep,
        monotonic_fn=lambda: clock[0],
    )
    assert sess.tag == "fresh"
    assert relogins == ["old"]
    assert out["status"] == "FAIL"
    assert sleeps == [2.0, 6.0]

    # 2. When wait >= remaining budget, break immediately without wasting a dead tail sleep.
    clock2 = [0.0]
    sleeps2: list[float] = []
    poll_calls = [0]

    class _PendingSess:
        def get(self, _url, timeout=30):
            poll_calls[0] += 1
            return _resp(200, body={"progress": 0.2}, text='{"progress": 0.2}', headers={"Retry-After": "5.0"})

    _, out2 = poll_simulation_location(
        _PendingSess(),
        "https://api.worldquantbrain.com/simulations/sim-2",
        max_wait_seconds=3.5,
        retry_after_200_bounds=(1.0, 10.0),
        sleep_fn=lambda s: (sleeps2.append(s), clock2.__setitem__(0, clock2[0] + s)),
        monotonic_fn=lambda: clock2[0],
    )
    assert out2 == {"status": "TIMEOUT", "progress": 0.2}
    assert poll_calls[0] == 1
    assert sleeps2 == []

    # 3. min_attempts=1 performs a single non-blocking probe even when max_wait_seconds=0.
    probe_calls = [0]

    class _SingleProbeSess:
        def get(self, _url, timeout=30):
            probe_calls[0] += 1
            return _resp(200, body={"status": "COMPLETE", "alpha": "A_ZERO"}, text='{"status":"COMPLETE"}')

    _, out3 = poll_simulation_location(
        _SingleProbeSess(),
        "https://api.worldquantbrain.com/simulations/sim-3",
        max_wait_seconds=0.0,
        min_attempts=1,
        sleep_fn=lambda _s: (_ for _ in ()).throw(AssertionError("should not sleep")),
        monotonic_fn=lambda: 100.0,
    )
    assert probe_calls[0] == 1
    assert out3["alpha"] == "A_ZERO"

    # 4. AuthError/MissingCredentials from on_401 are never swallowed by catch_exceptions.
    class _Always401:
        def get(self, _url, timeout=30):
            return _resp(401)

    with pytest.raises(ml.CaptchaRequired):
        poll_simulation_location(
            _Always401(),
            "https://api.worldquantbrain.com/simulations/sim-4",
            max_wait_seconds=10.0,
            on_401=lambda _s: (_ for _ in ()).throw(ml.CaptchaRequired("captcha")),
            catch_exceptions=(Exception,),
            sleep_fn=lambda _s: None,
            monotonic_fn=lambda: 0.0,
        )

    # 5. raise_on_non_200 surfaces CliError immediately.
    class _Err500:
        def get(self, _url, timeout=30):
            return _resp(500, text="boom")

    with pytest.raises(CliError) as exc_info:
        poll_simulation_location(
            _Err500(),
            "https://api.worldquantbrain.com/simulations/sim-5",
            max_wait_seconds=10.0,
            raise_on_non_200=True,
            catch_exceptions=(),
            sleep_fn=lambda _s: None,
            monotonic_fn=lambda: 0.0,
        )
    assert exc_info.value.code == "SIMULATION_FAILED"


def test_fast_wave_fetch_ba_retries_incomplete_200_and_superalpha_enforces_positive_429_floor(monkeypatch):
    """fast_wave._fetch_ba retries incomplete HTTP 200 dicts; superalpha never busy-spins on Retry-After: 0."""
    from research_app import fast_wave, superalpha

    ba_resps = [
        _resp(200, body={}, text="{}", headers={"Retry-After": "1.2"}),
        _resp(200, body={"stats": {"before": {}, "after": {}}}, text='{"stats":{}}', headers={"Retry-After": "1.5"}),
        _resp(
            200,
            body={
                "partitionName": "USA",
                "stats": {
                    "before": {"fitness": 1.1, "sharpe": 1.5},
                    "after": {"fitness": 1.3, "sharpe": 1.7},
                },
            },
            text='{"partitionName":"USA"}',
        ),
    ]
    ba_sleeps: list[float] = []

    class _BaSess:
        def get(self, _url, timeout=15):
            return ba_resps.pop(0)

    monkeypatch.setattr(fast_wave.time, "sleep", ba_sleeps.append)
    ba = fast_wave._fetch_ba(_BaSess(), "A1")
    assert ba == {"part": "USA", "bF": 1.1, "aF": 1.3, "dF": 0.2, "bS": 1.5, "aS": 1.7, "dS": 0.2}
    assert ba_sleeps == [1.2, 1.5]

    sa_sleeps: list[float] = []
    sa_posts = [
        _resp(429, headers={"Retry-After": "0"}),
        _resp(201, headers={"Location": "https://api.worldquantbrain.com/simulations/sup-1"}),
    ]
    sa_polls = [
        _resp(429, headers={"Retry-After": "0"}),
        _resp(200, body={"progress": 0.5}, text='{"progress": 0.5}', headers={"Retry-After": "0"}),
        _resp(200, body={"status": "COMPLETE", "alpha": "SUP_A1"}, text='{"status": "COMPLETE"}'),
    ]

    class _SaSess:
        def post(self, _url, json=None, timeout=30):
            return sa_posts.pop(0)

        def get(self, _url, timeout=30):
            return sa_polls.pop(0)

    monkeypatch.setattr(superalpha.time, "sleep", sa_sleeps.append)
    alpha_id, payload = superalpha._post_and_poll_super(_SaSess(), {"type": "SUPER"}, max_wait_seconds=60.0)
    assert alpha_id == "SUP_A1"
    assert payload["status"] == "COMPLETE"
    assert all(s >= 1.0 for s in sa_sleeps), f"unexpected zero/sub-1s spin sleep: {sa_sleeps}"
    assert sa_sleeps == [1.0, 1.0, 2.0]


def test_poll_simulation_location_rejects_forged_url_before_get():
    import machine_lib as ml
    from research_app.runtime import poll_simulation_location

    calls = []

    class _Sess:
        def get(self, url, timeout=30):
            calls.append(url)
            return _resp(200, body={"status": "COMPLETE"}, text='{"status":"COMPLETE"}')

    with pytest.raises(ml.SimulationError):
        poll_simulation_location(_Sess(), "https://evil.example/simulations/sim1")
    assert calls == []


def test_poll_simulation_location_401_refresh_and_max_auth_retries():
    from research_app.runtime import poll_simulation_location

    relogins = []

    class _Always401Sess:
        def __init__(self, tag):
            self.tag = tag

        def get(self, _url, timeout=30):
            return _resp(401)

    def _refresh(old):
        relogins.append(old.tag)
        return _Always401Sess(f"fresh_{len(relogins)}")

    sess, data = poll_simulation_location(
        _Always401Sess("init"),
        "/simulations/sim_auth",
        max_wait_seconds=60.0,
        on_401=_refresh,
        max_auth_retries=2,
        sleep_fn=lambda _s: None,
    )
    assert relogins == ["init", "fresh_1"]
    assert sess.tag == "fresh_2"
    assert data == {"status": "TIMEOUT", "progress": 0.0}


def test_poll_simulation_location_429_clamping_malformed_json_and_fail_status():
    from research_app.runtime import TERMINAL_SIM_STATUSES, poll_simulation_location

    assert "FAIL" in TERMINAL_SIM_STATUSES

    now = [100.0]
    sleeps = []

    def _sleep(sec):
        sleeps.append(sec)
        now[0] += sec

    def _bad_json():
        raise ValueError("bad json")

    responses = [
        _resp(429, headers={"Retry-After": "99"}),
        _resp(429, headers={"Retry-After": "garbage"}),
        SimpleNamespace(status_code=200, text="<html>oops</html>", headers={"Retry-After": "0.2"}, json=_bad_json),
        _resp(200, body=["not-a-dict"], text='["not-a-dict"]'),
        _resp(200, body={"status": "FAIL", "message": "sim failed"}, text='{"status":"FAIL"}'),
    ]

    class _Sess:
        def get(self, _url, timeout=30):
            return responses.pop(0)

    _, data = poll_simulation_location(
        _Sess(),
        "/simulations/sim_fail",
        max_wait_seconds=60.0,
        retry_after_429_default=4.5,
        retry_after_429_bounds=(2.0, 12.0),
        retry_after_200_bounds=(1.0, 10.0),
        fallback_sleep=1.5,
        sleep_fn=_sleep,
        monotonic_fn=lambda: now[0],
    )
    assert data == {"status": "FAIL", "message": "sim failed"}
    assert sleeps == [12.0, 4.5, 1.0, 1.5]


def test_poll_simulation_location_progress_grace_period():
    from research_app.runtime import poll_simulation_location

    # Case 1: progress >= 0.75 extends deadline by grace_wait_seconds and completes.
    now = [0.0]
    sleeps = []

    def _sleep(sec):
        sleeps.append(sec)
        now[0] += sec

    responses = [
        _resp(200, body={"progress": 0.8}, text='{"progress":0.8}', headers={"Retry-After": "10"}),
        _resp(200, body={"status": "COMPLETE", "alpha": "A_GRACE"}, text='{"status":"COMPLETE"}'),
    ]

    class _GraceSess:
        def get(self, _url, timeout=30):
            return responses.pop(0)

    _, data = poll_simulation_location(
        _GraceSess(),
        "/simulations/sim_grace",
        max_wait_seconds=8.0,
        grace_wait_seconds=10.0,
        retry_after_200_bounds=(1.0, 10.0),
        sleep_fn=_sleep,
        monotonic_fn=lambda: now[0],
    )
    assert data["status"] == "COMPLETE"
    assert data["alpha"] == "A_GRACE"
    assert sleeps == [10.0]

    # Case 2: progress < 0.75 does NOT extend deadline past max_wait_seconds and skips dead tail sleep.
    now2 = [0.0]
    sleeps2 = []

    def _sleep2(sec):
        sleeps2.append(sec)
        now2[0] += sec

    class _LowProgSess:
        def get(self, _url, timeout=30):
            return _resp(200, body={"progress": 0.5}, text='{"progress":0.5}', headers={"Retry-After": "10"})

    _, data2 = poll_simulation_location(
        _LowProgSess(),
        "/simulations/sim_nograce",
        max_wait_seconds=8.0,
        grace_wait_seconds=10.0,
        retry_after_200_bounds=(1.0, 10.0),
        sleep_fn=_sleep2,
        monotonic_fn=lambda: now2[0],
    )
    assert data2 == {"status": "TIMEOUT", "progress": 0.5}
    assert sleeps2 == []


def test_migrated_callers_retry_after_and_fail_terminal_handling(tmp_path, monkeypatch):
    from research_app import fast_wave, region_agnostic as ra, superalpha
    from research_app.runtime import CliError

    # fast_wave._poll_sim exits immediately on "FAIL".
    calls = []

    class _FailSess:
        def get(self, url, timeout=20):
            calls.append(url)
            return _resp(200, body={"status": "FAIL", "message": "boom"}, text='{"status":"FAIL"}')

    _, res = fast_wave._poll_sim(_FailSess(), "/simulations/fw_fail", max_wait=30.0)
    assert res["status"] == "FAIL"
    assert len(calls) == 1

    # fast_wave._fetch_ba handles HTTP-date / non-numeric Retry-After via get_json_with_retry.
    ba_sleeps = []
    ba_resps = [
        _resp(429, headers={"Retry-After": "not-a-float"}),
        _resp(200, body={"partitionName": "P1", "stats": {"before": {"fitness": 1.0, "sharpe": 1.5}, "after": {"fitness": 1.2, "sharpe": 1.8}}}, text="{}"),
    ]

    class _BaSess:
        def get(self, _url, timeout=15):
            return ba_resps.pop(0)

    monkeypatch.setattr(fast_wave.time, "sleep", ba_sleeps.append)
    ba = fast_wave._fetch_ba(_BaSess(), "A1")
    assert ba == {"part": "P1", "bF": 1.0, "aF": 1.2, "dF": 0.2, "bS": 1.5, "aS": 1.8, "dS": 0.3}
    assert ba_sleeps == [1.5]

    # superalpha._post_and_poll_super handles non-numeric Retry-After on POST 429 and poll 429, and raises CliError on FAIL.
    sa_sleeps = []
    sa_posts = [
        _resp(429, headers={"Retry-After": "garbage"}),
        _resp(201, headers={"Location": "/simulations/sa_1"}),
    ]
    sa_gets = [
        _resp(429, headers={"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}),
        _resp(200, body={"status": "FAIL", "message": "bad combo"}, text='{"status":"FAIL"}'),
    ]

    class _SaSess:
        def post(self, _url, json=None, timeout=30):
            return sa_posts.pop(0)

        def get(self, _url, timeout=30):
            return sa_gets.pop(0)

    monkeypatch.setattr(superalpha.time, "sleep", sa_sleeps.append)
    with pytest.raises(CliError, match="SuperAlpha simulation failed \\(FAIL\\)"):
        superalpha._post_and_poll_super(_SaSess(), {"type": "SUPER"}, max_wait_seconds=60.0)
    assert sa_sleeps == [5.0, 1.0]

    # region_agnostic._poll_and_harvest_ra honors Retry-After on HTTP 429 clamped to bounds.
    ra_sleeps = []
    ra_gets = [
        _resp(429, headers={"Retry-After": "9"}),
        _resp(200, body={"status": "COMPLETE"}, text='{"status":"COMPLETE"}'),
    ]

    class _RaSess:
        def get(self, _url, timeout=30):
            return ra_gets.pop(0)

    monkeypatch.setattr(ra.time, "sleep", ra_sleeps.append)
    rec = ra._poll_and_harvest_ra(
        _RaSess(),
        label="ra1",
        simulation_url="/simulations/ra_1",
        settings={},
        expression="rank(close)",
        ledger_path=tmp_path / "ra.jsonl",
        max_wait_seconds=60.0,
    )
    assert rec["status"] == "COMPLETE"
    assert ra_sleeps == [9.0]
