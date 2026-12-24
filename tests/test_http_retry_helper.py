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
