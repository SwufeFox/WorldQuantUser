"""Offline security regression tests for BRAIN progress URL validation and auth/cookie scoping."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

import cache_store
import machine_lib as ml
import research_paths
from research_app import app, fast_wave, region_agnostic as ra, superalpha


FORGED_URLS = [
    "http://127.0.0.1:8000/marker-sim-check",
    "http://api.worldquantbrain.com/simulations/sim1",
    "https://evil.example/simulations/sim1",
    "https://api.worldquantbrain.com/alphas/123",
    "https://user:pass@api.worldquantbrain.com/simulations/sim1",
    "https://api.worldquantbrain.com:8443/simulations/sim1",
    "//evil.example/simulations/sim1",
    "https://api.worldquantbrain.com/simulations/sim1#frag",
]


class _FakeResp:
    def __init__(self, status_code=200, body=None, headers=None):
        self.status_code = status_code
        self.text = json.dumps(body) if body is not None else ""
        self._body = body
        self.headers = headers or {}

    def json(self):
        return self._body


# ---------------------------------------------------------------------------
# Requirement 1: region_agnostic.py URL validation
# ---------------------------------------------------------------------------


def test_ra_normalize_sim_url_accepts_valid_inputs():
    assert ra._normalize_sim_url("") == ""
    assert ra._normalize_sim_url("   ") == ""
    assert ra._normalize_sim_url("sim_abc-123") == "https://api.worldquantbrain.com/simulations/sim_abc-123"
    assert ra._normalize_sim_url("/simulations/sim_abc-123") == "https://api.worldquantbrain.com/simulations/sim_abc-123"
    assert (
        ra._normalize_sim_url("https://api.worldquantbrain.com/simulations/sim_abc-123")
        == "https://api.worldquantbrain.com/simulations/sim_abc-123"
    )


@pytest.mark.parametrize("bad_url", FORGED_URLS)
def test_ra_normalize_sim_url_rejects_forged_urls(bad_url):
    with pytest.raises(ml.SimulationError):
        ra._normalize_sim_url(bad_url)


@pytest.mark.parametrize("dry_run", [False, True])
def test_ra_resume_rejects_forged_ledger_url_before_network(tmp_path: Path, capsys, dry_run):
    ledger = tmp_path / "ra-ledger.jsonl"
    ledger.write_text(
        json.dumps({
            "label": "forged",
            "status": "SUBMITTED",
            "simulation_id": "marker-ra-sim-check",
            "simulation_url": "http://127.0.0.1:9999/marker-ra-sim-check",
            "settings": {},
            "expression": "rank(close)",
        }) + "\n",
        encoding="utf-8",
    )

    session_called = []
    argv = ["--research-dir", str(tmp_path), "--compact", "ra", "resume", "--ledger", str(ledger)]
    if dry_run:
        argv.append("--dry-run")

    with patch("research_app.region_agnostic.with_session", side_effect=lambda *a, **kw: session_called.append(True)):
        rc = app.main(argv)

    assert rc != 0
    assert session_called == []
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert "BRAIN" in out["error"]["message"] or "progress URL" in out["error"]["message"]


@pytest.mark.parametrize("dry_run", [False, True])
def test_ra_resume_rejects_forged_cli_url_before_network(tmp_path: Path, capsys, dry_run):
    session_called = []
    argv = [
        "--research-dir", str(tmp_path), "--compact",
        "ra", "resume", "http://127.0.0.1:9999/marker-ra-cli-check",
    ]
    if dry_run:
        argv.append("--dry-run")

    with patch("research_app.region_agnostic.with_session", side_effect=lambda *a, **kw: session_called.append(True)):
        rc = app.main(argv)

    assert rc != 0
    assert session_called == []
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False


@pytest.mark.parametrize("bad_url", FORGED_URLS)
def test_ra_poll_and_harvest_rejects_forged_url_for_direct_callers(tmp_path: Path, bad_url):
    get_calls = []

    class _RecordingSession:
        def get(self, url, timeout=30):
            get_calls.append(url)
            return _FakeResp(200, {"status": "COMPLETE"})

    with pytest.raises(ml.SimulationError):
        ra._poll_and_harvest_ra(
            _RecordingSession(),
            label="direct",
            simulation_url=bad_url,
            settings={},
            expression="rank(close)",
            ledger_path=tmp_path / "ra-ledger.jsonl",
            max_wait_seconds=5.0,
        )
    assert get_calls == []


def test_ra_post_simulation_rejects_forged_location_header():
    class _ForgedPostSession:
        def post(self, url, json=None, timeout=30):
            return _FakeResp(201, {}, {"Location": "http://127.0.0.1:9999/marker-ra-post"})

    with pytest.raises(ml.SimulationError):
        ra._post_ra_simulation(_ForgedPostSession(), {"type": "REGION_AGNOSTIC"})


# ---------------------------------------------------------------------------
# Requirement 2: superalpha.py Location validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_loc", FORGED_URLS)
def test_superalpha_post_and_poll_rejects_forged_location_before_get(bad_loc):
    get_calls = []

    class _ForgedSuperSession:
        def post(self, url, json=None, timeout=30):
            return _FakeResp(201, {}, {"Location": bad_loc})

        def get(self, url, timeout=30):
            get_calls.append(url)
            return _FakeResp(200, {"status": "COMPLETE", "alpha": "SA1"})

    with pytest.raises(ml.SimulationError):
        superalpha._post_and_poll_super(_ForgedSuperSession(), {"type": "SUPER"})
    assert get_calls == []


@pytest.mark.parametrize(
    "valid_loc,expected_url",
    [
        ("/simulations/super_123", "https://api.worldquantbrain.com/simulations/super_123"),
        (
            "https://api.worldquantbrain.com/simulations/super_456",
            "https://api.worldquantbrain.com/simulations/super_456",
        ),
    ],
)
def test_superalpha_post_and_poll_accepts_valid_location(valid_loc, expected_url):
    get_calls = []

    class _ValidSuperSession:
        def post(self, url, json=None, timeout=30):
            return _FakeResp(201, {}, {"Location": valid_loc})

        def get(self, url, timeout=30):
            get_calls.append(url)
            return _FakeResp(200, {"status": "COMPLETE", "alpha": "SA_OK"})

    alpha_id, data = superalpha._post_and_poll_super(_ValidSuperSession(), {"type": "SUPER"})
    assert alpha_id == "SA_OK"
    assert data["status"] == "COMPLETE"
    assert get_calls == [expected_url]


# ---------------------------------------------------------------------------
# Requirement 3: fast_wave.py Location validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_loc", FORGED_URLS)
def test_fast_wave_submit_batch_rejects_forged_location_without_retrying(bad_loc):
    post_calls = []

    class _ForgedBatchSession:
        def post(self, url, json=None, timeout=30):
            post_calls.append(url)
            return _FakeResp(201, {}, {"Location": bad_loc})

    with pytest.raises(ml.SimulationError):
        fast_wave._submit_batch(_ForgedBatchSession(), "b1", [{"type": "REGULAR"}])
    assert len(post_calls) == 1


@pytest.mark.parametrize(
    "valid_loc,expected_url",
    [
        ("/simulations/fw_123", "https://api.worldquantbrain.com/simulations/fw_123"),
        (
            "https://api.worldquantbrain.com/simulations/fw_456",
            "https://api.worldquantbrain.com/simulations/fw_456",
        ),
    ],
)
def test_fast_wave_submit_batch_accepts_valid_location(valid_loc, expected_url):
    class _ValidBatchSession:
        def post(self, url, json=None, timeout=30):
            return _FakeResp(201, {}, {"Location": valid_loc})

    _, loc = fast_wave._submit_batch(_ValidBatchSession(), "b1", [{"type": "REGULAR"}])
    assert loc == expected_url


@pytest.mark.parametrize("bad_loc", FORGED_URLS)
def test_fast_wave_poll_sim_rejects_forged_location_before_get(bad_loc):
    get_calls = []

    class _RecordingPollSession:
        def get(self, url, timeout=20):
            get_calls.append(url)
            return _FakeResp(200, {"status": "COMPLETE"})

    with pytest.raises(ml.SimulationError):
        fast_wave._poll_sim(_RecordingPollSession(), bad_loc, max_wait=5.0)
    assert get_calls == []


def test_fast_wave_poll_sim_accepts_relative_brain_location():
    get_calls = []

    class _ValidPollSession:
        def get(self, url, timeout=20):
            get_calls.append(url)
            return _FakeResp(200, {"status": "COMPLETE", "alpha": "A1"})

    _, data = fast_wave._poll_sim(_ValidPollSession(), "/simulations/fw_ok", max_wait=5.0)
    assert data["status"] == "COMPLETE"
    assert get_calls == ["https://api.worldquantbrain.com/simulations/fw_ok"]


# ---------------------------------------------------------------------------
# Requirement 4: brain_core/auth.py credential and cookie scoping
# ---------------------------------------------------------------------------


def test_authenticate_scopes_basic_auth_to_post_and_records_username():
    observed_post = {}
    resp = _FakeResp(201, {"user": {"id": "U42"}, "permissions": ["SIM"], "token": {"expiry": 3600}})

    def _fake_post(self, url, **kwargs):
        observed_post["url"] = url
        observed_post["auth"] = kwargs.get("auth")
        observed_post["session_auth_during_post"] = self.auth
        return resp

    from brain_core import auth as core_auth

    with patch.object(core_auth, "get_credentials", return_value=(" User@Example.COM ", "s3cr3t")), \
         patch.object(requests.Session, "post", _fake_post):
        session, info = ml.authenticate()

    assert observed_post["url"] == ml.BRAIN_API_URL + "/authentication"
    assert observed_post["auth"] == (" User@Example.COM ", "s3cr3t")
    assert observed_post["session_auth_during_post"] is None
    assert session.auth is None
    assert session._brain_username == "user@example.com"
    assert session._brain_account_id == "U42"
    payload = ml._session_payload(session, info)
    assert payload["username"] == "user@example.com"
    assert "password" not in payload


def test_session_from_entry_omits_auth_and_scopes_cookies_to_brain_https():
    payload = {
        "cookies": {"t": "secret-cookie-token"},
        "user_id": "U99",
        "username": "user@example.com",
        "permissions": ["SIM"],
    }
    session = ml._session_from_entry(payload, ("user@example.com", "s3cr3t"))

    assert session.auth is None
    assert session._brain_username == "user@example.com"
    assert session._brain_account_id == "U99"

    cookies = list(session.cookies)
    assert len(cookies) == 1
    assert cookies[0].name == "t"
    assert cookies[0].value == "secret-cookie-token"
    assert cookies[0].domain == "api.worldquantbrain.com"
    assert cookies[0].secure is True

    # Verify Requests never attaches Authorization or Cookie to non-BRAIN or HTTP targets.
    for unsafe_url in (
        "http://127.0.0.1:9999/marker",
        "http://api.worldquantbrain.com/simulations/sim1",
        "https://evil.example/simulations/sim1",
    ):
        prepared = session.prepare_request(requests.Request("GET", unsafe_url))
        assert "Authorization" not in prepared.headers
        assert "Cookie" not in prepared.headers

    # Verify Requests DOES attach the Cookie (and still no Authorization) to BRAIN HTTPS.
    safe_prepared = session.prepare_request(
        requests.Request("GET", "https://api.worldquantbrain.com/simulations/sim1")
    )
    assert "Authorization" not in safe_prepared.headers
    assert "t=secret-cookie-token" in safe_prepared.headers.get("Cookie", "")


def test_load_session_account_matching_still_works_without_persistent_auth(tmp_path: Path, monkeypatch):
    from brain_core import auth as core_auth

    cache_path = tmp_path / "session.json"
    monkeypatch.setattr(core_auth, "session_cache_path", lambda: cache_path)
    monkeypatch.setattr(research_paths, "lock_path", lambda name: str(tmp_path / f"{name}.lock"))

    auth_calls = []

    def _fake_auth():
        auth_calls.append(1)
        s = requests.Session()
        s.cookies.set("t", "fresh-cookie", domain="api.worldquantbrain.com", secure=True)
        s._brain_username = "alice@example.com"
        s._brain_account_id = "A1"
        s._brain_permissions = ["SIM"]
        return s, {"user_id": "A1", "permissions": ["SIM"], "token_expiry": 3600}

    monkeypatch.setattr(core_auth, "authenticate", _fake_auth)
    monkeypatch.setattr(core_auth, "get_credentials", lambda: ("Alice@Example.com", "pw"))

    s1 = ml.load_session()
    assert len(auth_calls) == 1
    assert s1.auth is None

    meta = {}
    s2 = ml.load_session(meta=meta)
    assert len(auth_calls) == 1
    assert meta["cached"] is True
    assert s2.auth is None
    assert s2._brain_username == "alice@example.com"
    assert s2.cookies.get("t") == "fresh-cookie"
    assert all(c.domain == "api.worldquantbrain.com" and c.secure for c in s2.cookies)

    # Switching configured account must miss the cached session.
    monkeypatch.setattr(core_auth, "get_credentials", lambda: ("bob@example.com", "pw2"))
    meta_bob = {}
    ml.load_session(meta=meta_bob)
    assert len(auth_calls) == 2
    assert meta_bob["cache_state"] == "account-mismatch"
