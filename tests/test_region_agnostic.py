"""Offline tests for native Region Agnostic (ra) CLI and helpers."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from research_app import app, region_agnostic as ra
from research_app.runtime import CliError


def test_build_ra_payload_defaults_and_validation():
    pl = ra.build_ra_payload("rank(close)")
    assert pl["type"] == "REGION_AGNOSTIC"
    assert pl["regular"] == "rank(close)"
    st = pl["settings"]
    assert st["region"] == "ALL"
    assert st["universe"] == "LARGE"
    assert st["delay"] == 1
    assert st["visualization"] is False
    assert st["neutralization"] == "STATISTICAL"

    with pytest.raises(CliError) as exc_neut:
        ra.build_ra_payload("rank(close)", {"neutralization": "COUNTRY"})
    assert exc_neut.value.code == "INVALID_INPUT"

    with pytest.raises(CliError) as exc_delay:
        ra.build_ra_payload("rank(close)", {"delay": 0})
    assert exc_delay.value.code == "INVALID_INPUT"

    with pytest.raises(CliError) as exc_univ:
        ra.build_ra_payload("rank(close)", {"universe": "TOP3000"})
    assert exc_univ.value.code == "INVALID_INPUT"


def test_build_ra_payload_normalization_none_preservation_and_validation():
    pl = ra.build_ra_payload(
        "  rank(close)  ",
        {
            "instrumentType": "equity",
            "region": "all",
            "universe": "medium",
            "neutralization": "crowding",
            "pasteurization": "off",
            "unitHandling": "verify",
            "nanHandling": "on",
            "language": "fastexpr",
            "maxTrade": "on",
            "delay": "1",
            "decay": "12",
            "truncation": "0.05",
            "visualization": 1,
            "testPeriod": "P1Y6M",
            "extra_unchanged": "keepMe",
        },
    )
    st = pl["settings"]
    assert pl["regular"] == "rank(close)"
    assert st["instrumentType"] == "EQUITY"
    assert st["region"] == "ALL"
    assert st["universe"] == "MEDIUM"
    assert st["neutralization"] == "CROWDING"
    assert st["pasteurization"] == "OFF"
    assert st["unitHandling"] == "VERIFY"
    assert st["nanHandling"] == "ON"
    assert st["language"] == "FASTEXPR"
    assert st["maxTrade"] == "ON"
    assert st["delay"] == 1 and isinstance(st["delay"], int)
    assert st["decay"] == 12 and isinstance(st["decay"], int)
    assert st["truncation"] == pytest.approx(0.05) and isinstance(st["truncation"], float)
    assert st["visualization"] is True
    assert st["testPeriod"] == "P1Y6M"
    assert st["extra_unchanged"] == "keepMe"

    # None overrides must not overwrite DEFAULT_RA_SETTINGS
    pl_none = ra.build_ra_payload(
        "rank(close)",
        {
            "region": None,
            "universe": None,
            "neutralization": None,
            "delay": None,
            "decay": None,
            "truncation": None,
            "visualization": None,
            "testPeriod": None,
        },
    )
    assert pl_none["settings"] == ra.DEFAULT_RA_SETTINGS

    # Unchanged CliError validation paths
    with pytest.raises(CliError) as exc_empty:
        ra.build_ra_payload("   ")
    assert exc_empty.value.code == "INVALID_INPUT"

    with pytest.raises(CliError) as exc_region:
        ra.build_ra_payload("rank(close)", {"region": "usa"})
    assert exc_region.value.code == "INVALID_INPUT"


def test_normalize_brain_sim_settings_fallbacks_for_missing_defaults():
    from research_app.sim_settings import normalize_brain_sim_settings

    normalized = normalize_brain_sim_settings({}, {"testPeriod": "p2y0m"})
    assert normalized["instrumentType"] == "EQUITY"
    assert normalized["region"] == "USA"
    assert normalized["universe"] == "TOP3000"
    assert normalized["neutralization"] == "SUBINDUSTRY"
    assert normalized["pasteurization"] == "ON"
    assert normalized["unitHandling"] == "VERIFY"
    assert normalized["nanHandling"] == "OFF"
    assert normalized["language"] == "FASTEXPR"
    assert normalized["maxTrade"] == "OFF"
    assert normalized["delay"] == 1
    assert normalized["decay"] == 0
    assert normalized["truncation"] == pytest.approx(0.08)
    assert normalized["visualization"] is False
    assert normalized["testPeriod"] == "p2y0m"


def test_ra_simulate_dry_run_cli_and_triage(tmp_path: Path, capsys):
    spec = {
        "settings": {"universe": "LARGE", "neutralization": "STATISTICAL", "decay": 8},
        "arms": [
            {"label": "a1", "expression": "rank(close)"},
            {"label": "a2", "expression": "-rank(vwap)", "settings": {"neutralization": "CROWDING"}},
        ],
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    rc = app.main(["--research-dir", str(tmp_path), "--compact", "ra", "simulate", "--spec", str(spec_path), "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["data"]["dry_run"] is True
    assert out["data"]["count"] == 2
    assert out["data"]["payloads"][1]["payload"]["settings"]["neutralization"] == "CROWDING"

    ledger = tmp_path / "ra-ledger.jsonl"
    rows = [
        {
            "label": "with_eur",
            "parent_id": "P1",
            "settings": {"neutralization": "STATISTICAL"},
            "children": [
                {"id": "G1", "region": "GLB", "fitness": 2.4, "sharpe": 3.1, "cluster_test": 1.9, "fails": []},
                {"id": "E1", "region": "EUR", "fitness": 1.3, "sharpe": 2.0, "cluster_test": 1.5, "fails": []},
            ],
        },
        {
            "label": "no_eur",
            "parent_id": "P2",
            "settings": {"neutralization": "STATISTICAL"},
            "children": [
                {"id": "G2", "region": "GLB", "fitness": 2.3, "sharpe": 2.9, "cluster_test": 1.8, "fails": []},
                {"id": "U2", "region": "USA", "fitness": 1.7, "sharpe": 2.1, "cluster_test": 1.7, "fails": []},
            ],
        },
    ]
    ledger.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (tmp_path / "ra_prod_corr_cache.json").write_text(json.dumps({"G2": {"max": 0.58, "ge07": 0}}), encoding="utf-8")

    rc2 = app.main([
        "--research-dir", str(tmp_path), "--compact",
        "ra", "triage", "--min-fitness", "2.2", "--min-cluster", "1.58", "--exclude-region", "EUR",
    ])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["ok"] is True
    assert out2["data"]["matched"] == 1
    assert out2["data"]["candidates"][0]["parent_id"] == "P2"
    assert out2["data"]["candidates"][0]["prod"]["max"] == 0.58


def test_ra_simulate_mocked_online_writes_ledger(tmp_path: Path, capsys):
    class FakeResp:
        def __init__(self, status_code=200, body=None, headers=None):
            self.status_code = status_code
            self.text = json.dumps(body) if body is not None else ""
            self._body = body
            self.headers = headers or {}

        def json(self):
            return self._body

    expected_ledger = tmp_path / "ra-ledger.jsonl"
    seen_submitted_before_poll = []

    class FakeSession:
        def post(self, url, json=None, timeout=30):
            return FakeResp(201, {}, {"Location": "https://api.worldquantbrain.com/simulations/sim1"})

        def get(self, url, timeout=30):
            if url.endswith("/simulations/sim1"):
                # Verify Location was already persisted BEFORE polling started
                lines = [json.loads(ln) for ln in expected_ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
                seen_submitted_before_poll.extend(lines)
                return FakeResp(200, {"status": "COMPLETE", "alpha": "P_MOCK"})
            if url.endswith("/alphas/P_MOCK"):
                return FakeResp(200, {"id": "P_MOCK", "type": "REGION_AGNOSTIC", "children": ["C_GLB", "C_USA"]})
            if url.endswith("/alphas/C_GLB"):
                return FakeResp(200, {
                    "id": "C_GLB",
                    "settings": {"region": "GLB", "universe": "MINVOL1M", "neutralization": "STATISTICAL"},
                    "is": {
                        "fitness": 2.35, "sharpe": 3.10, "returns": 0.08, "turnover": 0.14, "margin": 0.0016, "drawdown": 0.04,
                        "checks": [{"name": "CLUSTER_TEST", "result": "PASS", "value": 1.85}],
                    },
                })
            if url.endswith("/alphas/C_USA"):
                return FakeResp(200, {
                    "id": "C_USA",
                    "settings": {"region": "USA", "universe": "TOP3000", "neutralization": "STATISTICAL"},
                    "is": {"fitness": 1.65, "sharpe": 2.15, "returns": 0.06, "turnover": 0.15, "margin": 0.0012, "drawdown": 0.05, "checks": []},
                })
            return FakeResp(404, {})

    with patch("research_app.region_agnostic.with_session", side_effect=lambda *a: a[-1](FakeSession())):
        rc = app.main([
            "--research-dir", str(tmp_path), "--compact",
            "ra", "simulate", "--label", "mock1", "--expression", "rank(close)", "--workers", "1",
        ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["data"]["count"] == 1
    lpath = Path(out["data"]["ledger_path"])
    assert lpath.exists()

    # Immediate SUBMITTED checkpoint existed on disk before first GET poll
    assert len(seen_submitted_before_poll) == 1
    assert seen_submitted_before_poll[0]["status"] == "SUBMITTED"
    assert seen_submitted_before_poll[0]["simulation_id"] == "sim1"
    assert seen_submitted_before_poll[0]["simulation_url"] == "https://api.worldquantbrain.com/simulations/sim1"

    rows = [json.loads(ln) for ln in lpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    assert rows[0]["status"] == "SUBMITTED"
    assert rows[1]["status"] == "COMPLETE"
    assert rows[1]["simulation_id"] == "sim1"
    assert rows[1]["simulation_url"] == "https://api.worldquantbrain.com/simulations/sim1"
    assert rows[1]["parent_id"] == "P_MOCK"
    assert len(rows[1]["children"]) == 2


def test_ra_simulate_post_read_timeout_does_not_retry(tmp_path: Path, capsys):
    post_calls = []

    class ReadTimeoutSession:
        def post(self, url, json=None, timeout=30):
            post_calls.append(url)
            raise requests.exceptions.ReadTimeout("read timed out after server accepted request")

    with patch("research_app.region_agnostic.with_session", side_effect=lambda *a: a[-1](ReadTimeoutSession())):
        rc = app.main([
            "--research-dir", str(tmp_path), "--compact",
            "ra", "simulate", "--label", "rt1", "--expression", "rank(close)", "--workers", "1",
        ])
    assert rc == 0
    assert len(post_calls) == 1, "POST ReadTimeout must NEVER auto-retry and duplicate accepted BRAIN simulations"
    out = json.loads(capsys.readouterr().out)
    rec = out["data"]["results"][0]
    assert rec["status"] == "POST_AMBIGUOUS"
    assert "ReadTimeout" in rec["error"]

    rows = [json.loads(ln) for ln in (tmp_path / "ra-ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    assert rows[0]["status"] == "POST_AMBIGUOUS"


def test_ra_simulate_post_5xx_does_not_retry(tmp_path: Path, capsys):
    post_calls = []

    class Resp504:
        status_code = 504
        text = "Gateway Timeout"
        headers = {}

    class GatewayTimeoutSession:
        def post(self, url, json=None, timeout=30):
            post_calls.append(url)
            return Resp504()

    with patch("research_app.region_agnostic.with_session", side_effect=lambda *a: a[-1](GatewayTimeoutSession())):
        rc = app.main([
            "--research-dir", str(tmp_path), "--compact",
            "ra", "simulate", "--label", "gw1", "--expression", "rank(close)", "--workers", "1",
        ])
    assert rc == 0
    assert len(post_calls) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["data"]["results"][0]["status"] == "POST_AMBIGUOUS"


def test_ra_simulate_post_connect_timeout_retries_safely(tmp_path: Path, capsys):
    post_calls = []

    class FakeResp:
        def __init__(self, status_code=200, body=None, headers=None):
            self.status_code = status_code
            self.text = json.dumps(body) if body is not None else ""
            self._body = body
            self.headers = headers or {}

        def json(self):
            return self._body

    class ConnectFlakySession:
        def post(self, url, json=None, timeout=30):
            post_calls.append(url)
            if len(post_calls) == 1:
                raise requests.exceptions.ConnectTimeout("tcp connect timed out")
            return FakeResp(201, {}, {"Location": "https://api.worldquantbrain.com/simulations/sim_ct"})

        def get(self, url, timeout=30):
            if url.endswith("/simulations/sim_ct"):
                return FakeResp(200, {"status": "COMPLETE", "alpha": "P_CT"})
            if url.endswith("/alphas/P_CT"):
                return FakeResp(200, {"id": "P_CT", "children": []})
            return FakeResp(404, {})

    with patch("research_app.region_agnostic.time.sleep", return_value=None), \
         patch("research_app.region_agnostic.with_session", side_effect=lambda *a: a[-1](ConnectFlakySession())):
        rc = app.main([
            "--research-dir", str(tmp_path), "--compact",
            "ra", "simulate", "--label", "ct1", "--expression", "rank(close)", "--workers", "1",
        ])
    assert rc == 0
    assert len(post_calls) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["data"]["results"][0]["status"] == "COMPLETE"
    assert out["data"]["results"][0]["parent_id"] == "P_CT"


def test_ra_poll_timeout_preserves_location_and_resume_completes(tmp_path: Path, capsys):
    class FakeResp:
        def __init__(self, status_code=200, body=None, headers=None):
            self.status_code = status_code
            self.text = json.dumps(body) if body is not None else ""
            self._body = body
            self.headers = headers or {}

        def json(self):
            return self._body

    class SlowSession:
        def post(self, url, json=None, timeout=30):
            return FakeResp(201, {}, {"Location": "https://api.worldquantbrain.com/simulations/sim_slow"})

        def get(self, url, timeout=30):
            return FakeResp(200, {"progress": 0.25}, {"Retry-After": "1.0"})

    with patch("research_app.region_agnostic.with_session", side_effect=lambda *a: a[-1](SlowSession())):
        rc = app.main([
            "--research-dir", str(tmp_path), "--compact",
            "ra", "simulate", "--label", "slow1", "--expression", "rank(close)",
            "--workers", "1", "--max-wait-seconds", "0",
        ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    rec = out["data"]["results"][0]
    assert rec["status"] == "TIMEOUT"
    assert rec["simulation_id"] == "sim_slow"
    assert rec["simulation_url"] == "https://api.worldquantbrain.com/simulations/sim_slow"

    # Dry-run resume discovers the timed-out simulation from ledger without network calls
    rc_dry = app.main(["--research-dir", str(tmp_path), "--compact", "ra", "resume", "--dry-run"])
    assert rc_dry == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["data"]["count"] == 1
    assert dry_out["data"]["pending"][0]["simulation_id"] == "sim_slow"

    # Live resume polls existing Location WITHOUT ever calling POST
    resume_posts = []

    class ResumeSession:
        def post(self, url, json=None, timeout=30):
            resume_posts.append(url)
            raise AssertionError("ra resume must never POST")

        def get(self, url, timeout=30):
            if url.endswith("/simulations/sim_slow"):
                return FakeResp(200, {"status": "COMPLETE", "alpha": "P_RESUMED"})
            if url.endswith("/alphas/P_RESUMED"):
                return FakeResp(200, {"id": "P_RESUMED", "children": ["C_GLB"]})
            if url.endswith("/alphas/C_GLB"):
                return FakeResp(200, {
                    "id": "C_GLB",
                    "settings": {"region": "GLB", "universe": "MINVOL1M", "neutralization": "STATISTICAL"},
                    "is": {"fitness": 2.5, "sharpe": 3.2, "returns": 0.09, "turnover": 0.12, "margin": 0.002, "drawdown": 0.03, "checks": []},
                })
            return FakeResp(404, {})

    with patch("research_app.region_agnostic.with_session", side_effect=lambda *a: a[-1](ResumeSession())):
        rc_res = app.main(["--research-dir", str(tmp_path), "--compact", "ra", "resume"])
    assert rc_res == 0
    assert len(resume_posts) == 0
    res_out = json.loads(capsys.readouterr().out)
    assert res_out["data"]["count"] == 1
    assert res_out["data"]["results"][0]["status"] == "COMPLETE"
    assert res_out["data"]["results"][0]["parent_id"] == "P_RESUMED"

    # Subsequent resume sees 0 pending entries
    assert ra.find_pending_ra_simulations(tmp_path / "ra-ledger.jsonl") == []


def test_ra_workers_cli_validation_rejects_out_of_range(tmp_path: Path, capsys):
    """ra simulate/check/resume reject --workers outside 1..4 rather than silently clamping."""
    for bad in ("0", "-2", "5"):
        rc = app.main(["--research-dir", str(tmp_path), "--compact", "ra", "check", "P1", "--workers", bad])
        assert rc == 2
        err_doc = json.loads(capsys.readouterr().out)
        assert err_doc["ok"] is False

        rc2 = app.main(["--research-dir", str(tmp_path), "--compact", "ra", "resume", "--dry-run", "--workers", bad])
        assert rc2 == 2
        err_doc2 = json.loads(capsys.readouterr().out)
        assert err_doc2["ok"] is False

        rc3 = app.main([
            "--research-dir", str(tmp_path), "--compact",
            "ra", "simulate", "--expression", "rank(close)", "--dry-run", "--workers", bad,
        ])
        assert rc3 == 2
        err_doc3 = json.loads(capsys.readouterr().out)
        assert err_doc3["ok"] is False


def test_ra_resume_check_and_simulate_use_isolated_sessions_and_preserve_order(tmp_path: Path, capsys):
    """ra resume, ra check (--live-check), and ra simulate isolate sessions per worker, fan out concurrently, and preserve order."""
    import threading
    from research_app import region_agnostic as ra_mod

    class FakeResp:
        def __init__(self, status_code=200, body=None, headers=None):
            self.status_code = status_code
            self.text = json.dumps(body) if body is not None else ""
            self._body = body
            self.headers = headers or {}

        def json(self):
            return self._body

    def _child_doc(cid: str, region: str) -> dict:
        return {
            "id": cid,
            "settings": {"region": region, "universe": "TOP3000", "neutralization": "STATISTICAL"},
            "is": {"fitness": 2.0, "sharpe": 2.5, "returns": 0.08, "turnover": 0.12, "margin": 0.002, "drawdown": 0.03, "checks": []},
        }

    # Build a real requests.Session with a mocked adapter/send via custom Session subclass?
    # Better: use real requests.Session and patch requests.Session.get / post so can_isolate_session() is True!
    root_sess = requests.Session()
    root_sess.headers["X-Root"] = "1"
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    seen_session_ids: set[int] = set()
    barrier = threading.Barrier(2, timeout=5.0)

    def _record_session(self_sess):
        nonlocal in_flight, max_in_flight
        with lock:
            seen_session_ids.add(id(self_sess))
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)

    def _leave():
        nonlocal in_flight
        with lock:
            in_flight -= 1

    def _fake_get(self_sess, url, timeout=30):
        _record_session(self_sess)
        try:
            if "/simulations/s" in url:
                sid = url.rsplit("/", 1)[-1]
                try:
                    barrier.wait()
                except threading.BrokenBarrierError:
                    pass
                return FakeResp(200, {"status": "COMPLETE", "alpha": f"P_{sid}"})
            if "/alphas/P_" in url and not url.endswith("/check"):
                pid = url.rsplit("/", 1)[-1]
                return FakeResp(200, {"id": pid, "type": "REGION_AGNOSTIC", "status": "UNSUBMITTED", "children": [f"{pid}_G", f"{pid}_U"]})
            if url.endswith("/check"):
                return FakeResp(200, {"is": {"checks": [{"name": "LOW_SHARPE", "result": "PASS"}]}})
            if url.endswith("_G"):
                return FakeResp(200, _child_doc(url.rsplit("/", 1)[-1], "GLB"))
            if url.endswith("_U"):
                return FakeResp(200, _child_doc(url.rsplit("/", 1)[-1], "USA"))
            return FakeResp(404, {})
        finally:
            _leave()

    def _fake_post(self_sess, url, json=None, timeout=30):
        _record_session(self_sess)
        try:
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
            expr = (json or {}).get("regular") or ""
            sid = "s1" if "close" in expr else "s2"
            return FakeResp(201, {}, {"Location": f"https://api.worldquantbrain.com/simulations/{sid}"})
        finally:
            _leave()

    try:
        # 1. ra resume with 2 parents and --workers 4 (outer=2, inner=2)
        with (
            patch.object(requests.Session, "get", _fake_get),
            patch.object(ra_mod, "with_session", side_effect=lambda *a: a[-1](root_sess)),
        ):
            rc = app.main([
                "--research-dir", str(tmp_path), "--compact",
                "ra", "resume", "s1", "s2", "--workers", "4",
            ])
        assert rc == 0
        res_out = json.loads(capsys.readouterr().out)
        assert [r["parent_id"] for r in res_out["data"]["results"]] == ["P_s1", "P_s2"]
        assert max_in_flight >= 2
        assert id(root_sess) not in seen_session_ids
        assert len(seen_session_ids) >= 2

        # 2. ra simulate with 2 arms and --workers 4 uses isolated outer sessions (never root_sess)
        seen_session_ids.clear()
        max_in_flight = 0
        barrier.reset()
        spec_path = tmp_path / "sim_spec.json"
        spec_path.write_text(
            json.dumps({"arms": [{"label": "arm1", "expression": "rank(close)"}, {"label": "arm2", "expression": "rank(open)"}]}),
            encoding="utf-8",
        )
        with (
            patch.object(requests.Session, "post", _fake_post),
            patch.object(requests.Session, "get", _fake_get),
            patch.object(ra_mod, "with_session", side_effect=lambda *a: a[-1](root_sess)),
        ):
            rc_sim = app.main([
                "--research-dir", str(tmp_path), "--compact",
                "ra", "simulate", "--spec", str(spec_path), "--workers", "4",
            ])
        assert rc_sim == 0
        sim_out = json.loads(capsys.readouterr().out)
        assert [r["label"] for r in sim_out["data"]["results"]] == ["arm1", "arm2"]
        assert max_in_flight >= 2
        assert id(root_sess) not in seen_session_ids
        assert len(seen_session_ids) >= 2

        # 3. ra check --live-check with 2 parents preserves order and isolates sessions
        seen_session_ids.clear()
        max_in_flight = 0
        check_barrier = threading.Barrier(2, timeout=5.0)

        def _fake_check_get(self_sess, url, timeout=30):
            _record_session(self_sess)
            try:
                if "/alphas/P_" in url and not url.endswith("/check"):
                    try:
                        check_barrier.wait()
                    except threading.BrokenBarrierError:
                        pass
                return _fake_get(self_sess, url, timeout=timeout)
            finally:
                _leave()

        with (
            patch.object(requests.Session, "get", _fake_check_get),
            patch.object(ra_mod, "with_session", side_effect=lambda *a: a[-1](root_sess)),
        ):
            rc_chk = app.main([
                "--research-dir", str(tmp_path), "--compact",
                "ra", "check", "P_s1", "P_s2", "--live-check", "--workers", "4",
            ])
        assert rc_chk == 0
        chk_out = json.loads(capsys.readouterr().out)
        assert [p["parent_id"] for p in chk_out["data"]["parents"]] == ["P_s1", "P_s2"]
        assert all(p["parent_checks"] == [{"name": "LOW_SHARPE", "result": "PASS"}] for p in chk_out["data"]["parents"])
        assert id(root_sess) not in seen_session_ids
        assert len(seen_session_ids) >= 2
    finally:
        root_sess.close()


def test_ra_single_flight_401_relogin_closes_sessions_and_live_check_recovers(tmp_path: Path, capsys):
    """Concurrent 401s trigger at most one ml.login(), close refreshed sessions on exit, and recover /check."""
    import threading
    from research_app import region_agnostic as ra_mod

    class FakeResp:
        def __init__(self, status_code=200, body=None, headers=None):
            self.status_code = status_code
            self.text = json.dumps(body) if body is not None else ""
            self._body = body
            self.headers = headers or {}

        def json(self):
            return self._body

    root_sess = requests.Session()
    root_sess.headers["X-Token"] = "expired"
    login_calls = 0
    login_lock = threading.Lock()
    closed_sessions: list[int] = []
    orig_close = requests.Session.close
    sync_401 = threading.Barrier(2, timeout=5.0)

    def _tracked_close(self_sess):
        closed_sessions.append(id(self_sess))
        return orig_close(self_sess)

    def _fake_login():
        nonlocal login_calls
        with login_lock:
            login_calls += 1
        fresh = requests.Session()
        fresh.headers["X-Token"] = "fresh"
        return fresh

    def _fake_get(self_sess, url, timeout=30):
        if self_sess.headers.get("X-Token") == "expired":
            if url.endswith("/alphas/P1") or url.endswith("/alphas/P2"):
                try:
                    sync_401.wait()
                except threading.BrokenBarrierError:
                    pass
            return FakeResp(401, {})
        if url.endswith("/check"):
            return FakeResp(200, {"is": {"checks": [{"name": "OK", "result": "PASS"}]}})
        pid = url.rsplit("/", 1)[-1]
        return FakeResp(200, {"id": pid, "type": "REGION_AGNOSTIC", "status": "UNSUBMITTED", "children": []})

    try:
        with (
            patch.object(requests.Session, "get", _fake_get),
            patch.object(requests.Session, "close", _tracked_close),
            patch.object(ra_mod.ml, "login", side_effect=_fake_login),
            patch.object(ra_mod, "with_session", side_effect=lambda *a: a[-1](root_sess)),
        ):
            rc = app.main([
                "--research-dir", str(tmp_path), "--compact",
                "ra", "check", "P1", "P2", "--live-check", "--workers", "2",
            ])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert [p["parent_id"] for p in out["data"]["parents"]] == ["P1", "P2"]
        assert all(p["parent_checks"] == [{"name": "OK", "result": "PASS"}] for p in out["data"]["parents"])
        assert login_calls == 1, f"expected single-flight login, got {login_calls}"
        assert id(root_sess) not in closed_sessions
        assert len(closed_sessions) >= 3  # 2 worker clones + login base + refreshed clones
    finally:
        root_sess.close()


def test_ra_check_fail_fast_cancels_queued_parents(tmp_path: Path):
    """When a worker raises an error in ra check, queued parents beyond the active pool are cancelled."""
    import threading
    import time as _time
    import machine_lib as ml
    from research_app import region_agnostic as ra_mod

    started: list[str] = []
    lock = threading.Lock()
    failed = threading.Event()

    class _OkResp:
        status_code = 200
        text = '{"id":"ok","children":[]}'
        headers = {}

        def json(self):
            return {"id": "ok", "children": []}

    class _BoomSess:
        def get(self, url, timeout=30):
            pid = url.rsplit("/", 1)[-1]
            with lock:
                started.append(pid)
            if pid == "P0":
                failed.set()
                raise ml.AuthError("expired")
            failed.wait(timeout=2.0)
            _time.sleep(0.05)
            return _OkResp()

    pids = [f"P{i}" for i in range(10)]
    with patch.object(ra_mod, "with_session", side_effect=lambda *a: a[-1](_BoomSess())):
        rc = app.main(["--research-dir", str(tmp_path), "--compact", "ra", "check", *pids, "--workers", "2"])
    assert rc != 0
    assert len(started) < len(pids)

