"""Unit tests for SuperAlpha (type=SUPER) payload validation, summary, templates, and CLI dry-run."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_app import superalpha
from research_app.runtime import CliError
from research_app.superalpha import build_super_payload, cmd_super_simulate, summarize_super_alpha


def test_build_super_payload_defaults_and_normalization():
    payload = build_super_payload(
        "own && turnover < 0.15",
        "1",
        {"region": "eur", "universe": "top2500", "selectionLimit": 50, "componentActivation": "os", "maxTrade": "on"},
    )
    assert payload["type"] == "SUPER"
    assert payload["selection"] == "own && turnover < 0.15"
    assert payload["combo"] == "1"
    st = payload["settings"]
    assert st["region"] == "EUR"
    assert st["universe"] == "TOP2500"
    assert st["selectionLimit"] == 50
    assert st["selectionHandling"] == "POSITIVE"
    assert st["componentActivation"] == "OS"
    assert st["maxTrade"] == "ON"


@pytest.mark.parametrize("bad_limit", [0, 9, 1001, -5])
def test_build_super_payload_rejects_out_of_range_selection_limit(bad_limit):
    with pytest.raises(CliError) as exc:
        build_super_payload("own", "1", {"selectionLimit": bad_limit})
    assert exc.value.code == "INVALID_INPUT"


def test_build_super_payload_rejects_empty_expressions():
    with pytest.raises(CliError):
        build_super_payload("", "1")
    with pytest.raises(CliError):
        build_super_payload("own", "   ")


def test_build_super_payload_normalization_none_preservation_and_validation():
    payload = build_super_payload(
        "own && turnover < 0.15",
        "1",
        {
            "instrumentType": "equity",
            "region": "glb",
            "universe": "minvol1m",
            "neutralization": "country",
            "pasteurization": "off",
            "unitHandling": "verify",
            "nanHandling": "on",
            "language": "fastexpr",
            "maxTrade": "on",
            "selectionHandling": "non_zero",
            "componentActivation": "os",
            "delay": "1",
            "decay": "5",
            "truncation": "0.1",
            "visualization": 1,
            "selectionLimit": "25",
            "testPeriod": "P2Y0M",
        },
    )
    st = payload["settings"]
    assert st["instrumentType"] == "EQUITY"
    assert st["region"] == "GLB"
    assert st["universe"] == "MINVOL1M"
    assert st["neutralization"] == "COUNTRY"
    assert st["pasteurization"] == "OFF"
    assert st["unitHandling"] == "VERIFY"
    assert st["nanHandling"] == "ON"
    assert st["language"] == "FASTEXPR"
    assert st["maxTrade"] == "ON"
    assert st["selectionHandling"] == "NON_ZERO"
    assert st["componentActivation"] == "OS"
    assert st["delay"] == 1 and isinstance(st["delay"], int)
    assert st["decay"] == 5 and isinstance(st["decay"], int)
    assert st["truncation"] == pytest.approx(0.1) and isinstance(st["truncation"], float)
    assert st["visualization"] is True
    assert st["selectionLimit"] == 25 and isinstance(st["selectionLimit"], int)
    assert st["testPeriod"] == "P2Y0M"

    # None overrides must not overwrite DEFAULT_SUPER_SETTINGS
    payload_none = build_super_payload(
        "own",
        "1",
        {
            "region": None,
            "universe": None,
            "neutralization": None,
            "delay": None,
            "decay": None,
            "truncation": None,
            "visualization": None,
            "selectionLimit": None,
            "selectionHandling": None,
            "componentActivation": None,
            "maxTrade": None,
            "testPeriod": None,
        },
    )
    assert payload_none["settings"] == superalpha.DEFAULT_SUPER_SETTINGS

    # Unchanged CliError validation paths
    for bad_settings in (
        {"selectionLimit": "abc"},
        {"selectionHandling": "invalid"},
        {"componentActivation": "both"},
        {"maxTrade": "maybe"},
    ):
        with pytest.raises(CliError) as exc:
            build_super_payload("own", "1", bad_settings)
        assert exc.value.code == "INVALID_INPUT"


def test_summarize_super_alpha_separates_expected_and_ht_checks():
    raw = {
        "id": "SA123456",
        "type": "SUPER",
        "status": "UNSUBMITTED",
        "name": "Test SA",
        "settings": {
            "region": "USA", "universe": "TOP3000", "delay": 1, "decay": 0,
            "neutralization": "SUBINDUSTRY", "selectionLimit": 100,
            "selectionHandling": "POSITIVE", "componentActivation": "OS", "maxTrade": "OFF",
        },
        "selection": {"code": "own && turnover < 0.15", "selectionCount": 25},
        "combo": {"code": "1"},
        "is": {
            "sharpe": 3.0, "fitness": 2.1, "turnover": 0.08, "margin": 0.0020,
            "returns": 0.06, "drawdown": 0.015,
            "checks": [
                {"name": "LOW_SHARPE", "result": "PASS", "value": 3.0, "limit": 1.58},
                {"name": "LOW_2Y_SHARPE", "result": "PASS", "value": 2.4, "limit": 1.58},
                {"name": "HT_TURNOVER", "result": "FAIL", "value": 0.08, "limit": 0.05},
            ],
        },
    }
    s = summarize_super_alpha(raw)
    assert s["alpha_id"] == "SA123456"
    assert s["margin_bp"] == 20.0
    assert s["net_sharpe_5bp"] == 2.25
    assert s["net_sharpe_10bp"] == 1.5
    assert s["net_sharpe_20bp"] == 0.0
    assert s["n_submission_fails"] == 0
    assert s["informational_fails"] == ["HT_TURNOVER(0.08)"]
    assert s["selection_count"] == 25


def test_cli_super_templates_and_dual_dry_run(tmp_path):
    cli = str(REPO_ROOT / "research_cli.py")
    r_tpl = subprocess.run(
        [sys.executable, cli, "--research-dir", str(tmp_path), "--compact",
         "super", "templates", "--region", "GLB", "--not-own"],
        capture_output=True, text=True, check=True,
    )
    tpl_data = json.loads(r_tpl.stdout)
    assert tpl_data["ok"] is True
    assert tpl_data["data"]["region"] == "GLB"
    assert tpl_data["data"]["ownership"] == "not_own"
    assert len(tpl_data["data"]["templates"]) == 3

    r_dry = subprocess.run(
        [sys.executable, cli, "--research-dir", str(tmp_path), "--compact",
         "super", "simulate",
         "--selection", "own && turnover < 0.15",
         "--combo", "1",
         "--region", "USA",
         "--selection-limit", "50",
         "--dual-activation",
         "--dry-run"],
        capture_output=True, text=True, check=True,
    )
    dry_data = json.loads(r_dry.stdout)
    assert dry_data["ok"] is True
    assert dry_data["data"]["dry_run"] is True
    assert dry_data["data"]["count"] == 2
    acts = [j["activation"] for j in dry_data["data"]["jobs"]]
    assert acts == ["IS", "OS"]


def test_cmd_super_simulate_success_writes_and_returns_ledger_path(tmp_path, monkeypatch):
    """Offline test covering post-simulation ledger write and returned ledger_path when research_dir() returns str."""
    import argparse

    # Ensure research_dir() returns a plain str (matching production research_paths.research_dir)
    monkeypatch.setattr(superalpha.research_paths, "research_dir", lambda: str(tmp_path))

    class _FakeResp:
        status_code = 200

        def json(self):
            return {
                "id": "SA_MOCK_01",
                "type": "SUPER",
                "status": "UNSUBMITTED",
                "name": "Mock SA",
                "settings": {
                    "region": "USA", "universe": "TOP3000", "delay": 1, "decay": 0,
                    "neutralization": "SUBINDUSTRY", "selectionLimit": 50,
                    "selectionHandling": "POSITIVE", "componentActivation": "IS", "maxTrade": "OFF",
                },
                "selection": {"code": "own && turnover < 0.15", "selectionCount": 12},
                "combo": {"code": "1"},
                "is": {
                    "sharpe": 2.5, "fitness": 1.8, "turnover": 0.09, "margin": 0.0018,
                    "returns": 0.05, "drawdown": 0.012,
                    "checks": [{"name": "LOW_SHARPE", "result": "PASS", "value": 2.5, "limit": 1.58}],
                },
            }

    class _FakeSession:
        def get(self, url, timeout=30):
            assert url.endswith("/alphas/SA_MOCK_01")
            return _FakeResp()

    monkeypatch.setattr(superalpha, "with_session", lambda args, fn: fn(_FakeSession()))
    monkeypatch.setattr(
        superalpha,
        "_post_and_poll_super",
        lambda sess, payload, max_wait_seconds=300.0: ("SA_MOCK_01", {"status": "COMPLETE", "alpha": "SA_MOCK_01"}),
    )

    args = argparse.Namespace(
        spec=None,
        selection="own && turnover < 0.15",
        combo="1",
        region="USA",
        universe="TOP3000",
        delay=1,
        decay=0,
        neutralization="SUBINDUSTRY",
        truncation=0.08,
        selection_limit=50,
        selection_handling="POSITIVE",
        activation="IS",
        max_trade="OFF",
        dual_activation=False,
        dry_run=False,
        max_wait=60.0,
        label="mock_sa",
    )

    out = cmd_super_simulate(args, None)
    expected_ledger = tmp_path / "superalpha-ledger.jsonl"
    assert out["count"] == 1
    assert out["zero_fail_count"] == 1
    assert out["errors"] == []
    assert out["ledger_path"] == str(expected_ledger)
    assert expected_ledger.exists()
    lines = expected_ledger.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["alpha_id"] == "SA_MOCK_01"
    assert entry["label"] == "mock_sa"


def _make_fake_super_alpha(alpha_id: str, activation: str = "IS", sharpe: float = 2.5) -> dict:
    return {
        "id": alpha_id,
        "type": "SUPER",
        "status": "UNSUBMITTED",
        "name": f"Mock {alpha_id}",
        "settings": {
            "region": "USA", "universe": "TOP3000", "delay": 1, "decay": 0,
            "neutralization": "SUBINDUSTRY", "selectionLimit": 50,
            "selectionHandling": "POSITIVE", "componentActivation": activation, "maxTrade": "OFF",
        },
        "selection": {"code": "own && turnover < 0.15", "selectionCount": 12},
        "combo": {"code": "1"},
        "is": {
            "sharpe": sharpe, "fitness": 1.8, "turnover": 0.09, "margin": 0.0018,
            "returns": 0.05, "drawdown": 0.012,
            "checks": [{"name": "LOW_SHARPE", "result": "PASS", "value": sharpe, "limit": 1.58}],
        },
    }


def _make_sim_args(**overrides):
    import argparse

    defaults = dict(
        spec=None,
        selection="own && turnover < 0.15",
        combo="1",
        region="USA",
        universe="TOP3000",
        delay=1,
        decay=0,
        neutralization="SUBINDUSTRY",
        truncation=0.08,
        selection_limit=50,
        selection_handling="POSITIVE",
        component_activation="IS",
        max_trade="OFF",
        test_period="P0Y0M",
        dual_activation=False,
        dry_run=False,
        max_wait_seconds=60.0,
        label="mock_sa",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_cmd_super_simulate_scopes_lock_to_post_and_poll_only(tmp_path, monkeypatch):
    """_super_sim_lock is held during _post_and_poll_super and released before post-sim I/O."""
    import contextlib

    monkeypatch.setattr(superalpha.research_paths, "research_dir", lambda: str(tmp_path))
    monkeypatch.setattr(superalpha.research_paths, "ensure_dir", lambda: str(tmp_path))

    lock_state = {"held": False}
    events: list[tuple[str, bool]] = []

    @contextlib.contextmanager
    def _tracking_lock(research_dir=None):
        assert not lock_state["held"]
        lock_state["held"] = True
        events.append(("lock_enter", True))
        try:
            yield
        finally:
            lock_state["held"] = False
            events.append(("lock_exit", False))

    class _FakeResp:
        status_code = 200

        def __init__(self, alpha_id: str, activation: str):
            self._alpha_id = alpha_id
            self._activation = activation

        def json(self):
            return _make_fake_super_alpha(self._alpha_id, activation=self._activation)

    class _FakeSession:
        def get(self, url, timeout=30):
            events.append(("sess_get", lock_state["held"]))
            assert not lock_state["held"], "lock must be released before GET /alphas/{alpha_id}"
            alpha_id = url.rsplit("/", 1)[-1]
            activation = "OS" if alpha_id.endswith("_OS") else "IS"
            return _FakeResp(alpha_id, activation)

    def _fake_post_and_poll(sess, payload, max_wait_seconds=300.0):
        events.append(("post_and_poll", lock_state["held"]))
        assert lock_state["held"], "lock must be held during _post_and_poll_super"
        act = payload["settings"]["componentActivation"]
        aid = f"SA_SCOPE_{act}"
        return aid, {"status": "COMPLETE", "alpha": aid}

    def _fake_local_corr(sess, summary, *, research_dir=None):
        events.append(("local_corr", lock_state["held"]))
        assert not lock_state["held"], "lock must be released before _attach_super_local_corr"
        return summary

    real_append = superalpha.append_super_ledger

    def _wrapped_append(record):
        events.append(("append_ledger", lock_state["held"]))
        assert not lock_state["held"], "lock must be released before append_super_ledger"
        return real_append(record)

    monkeypatch.setattr(superalpha, "_super_sim_lock", _tracking_lock)
    monkeypatch.setattr(superalpha, "with_session", lambda args, fn: fn(_FakeSession()))
    monkeypatch.setattr(superalpha, "_post_and_poll_super", _fake_post_and_poll)
    monkeypatch.setattr(superalpha, "_attach_super_local_corr", _fake_local_corr)
    monkeypatch.setattr(superalpha, "append_super_ledger", _wrapped_append)

    out = cmd_super_simulate(_make_sim_args(dual_activation=True), None)
    assert out["count"] == 2
    assert out["errors"] == []
    assert len(out["dual_comparison"]) == 1
    assert not lock_state["held"]

    expected_per_job = [
        ("lock_enter", True),
        ("post_and_poll", True),
        ("lock_exit", False),
        ("sess_get", False),
        ("local_corr", False),
        ("append_ledger", False),
    ]
    assert events == expected_per_job * 2

    lines = (tmp_path / "superalpha-ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_cmd_super_simulate_allows_competing_caller_during_post_sim_io(tmp_path, monkeypatch):
    """A second caller can acquire _super_sim_lock while the first caller waits in post-sim I/O."""
    import threading

    monkeypatch.setattr(superalpha.research_paths, "research_dir", lambda: str(tmp_path))
    monkeypatch.setattr(superalpha.research_paths, "ensure_dir", lambda: str(tmp_path))

    caller1_in_post_io = threading.Event()
    caller2_entered_sim = threading.Event()
    caller1_finished_post_io = threading.Event()
    overlap_observed = {"ok": False}

    class _FakeResp:
        status_code = 200

        def __init__(self, alpha_id: str):
            self._alpha_id = alpha_id

        def json(self):
            return _make_fake_super_alpha(self._alpha_id)

    class _FakeSession:
        def __init__(self, tag: str):
            self.tag = tag

        def get(self, url, timeout=30):
            alpha_id = url.rsplit("/", 1)[-1]
            if self.tag == "caller1":
                caller1_in_post_io.set()
                assert caller2_entered_sim.wait(timeout=5.0), (
                    "caller2 was blocked from acquiring _super_sim_lock during caller1 post-sim I/O"
                )
                caller1_finished_post_io.set()
            return _FakeResp(alpha_id)

    def _fake_post_and_poll(sess, payload, max_wait_seconds=300.0):
        if sess.tag == "caller2":
            overlap_observed["ok"] = caller1_in_post_io.is_set() and not caller1_finished_post_io.is_set()
            caller2_entered_sim.set()
        aid = f"SA_{sess.tag.upper()}"
        return aid, {"status": "COMPLETE", "alpha": aid}

    monkeypatch.setattr(superalpha, "with_session", lambda args, fn: fn(_FakeSession(args.label)))
    monkeypatch.setattr(superalpha, "_post_and_poll_super", _fake_post_and_poll)
    monkeypatch.setattr(superalpha, "_attach_super_local_corr", lambda sess, summary, *, research_dir=None: summary)

    outputs: dict[str, dict] = {}
    errors: list[BaseException] = []

    def _run(tag: str):
        try:
            outputs[tag] = cmd_super_simulate(_make_sim_args(label=tag), None)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=_run, args=("caller1",))
    t1.start()
    assert caller1_in_post_io.wait(timeout=5.0)

    t2 = threading.Thread(target=_run, args=("caller2",))
    t2.start()

    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert errors == []
    assert overlap_observed["ok"] is True
    assert outputs["caller1"]["count"] == 1 and outputs["caller1"]["errors"] == []
    assert outputs["caller2"]["count"] == 1 and outputs["caller2"]["errors"] == []

    lines = (tmp_path / "superalpha-ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert {json.loads(line)["alpha_id"] for line in lines} == {"SA_CALLER1", "SA_CALLER2"}


def test_cmd_super_simulate_releases_lock_on_cli_error_before_next_job(tmp_path, monkeypatch):
    """CliError in _post_and_poll_super releases _super_sim_lock before the next job runs."""
    import contextlib

    monkeypatch.setattr(superalpha.research_paths, "research_dir", lambda: str(tmp_path))
    monkeypatch.setattr(superalpha.research_paths, "ensure_dir", lambda: str(tmp_path))

    real_lock = superalpha._super_sim_lock
    lock_depth = {"n": 0, "max_seen": 0, "enters": 0, "exits": 0}

    @contextlib.contextmanager
    def _counting_lock(research_dir=None):
        with real_lock(research_dir):
            lock_depth["n"] += 1
            lock_depth["enters"] += 1
            lock_depth["max_seen"] = max(lock_depth["max_seen"], lock_depth["n"])
            try:
                yield
            finally:
                lock_depth["n"] -= 1
                lock_depth["exits"] += 1

    class _FakeResp:
        status_code = 200

        def json(self):
            return _make_fake_super_alpha("SA_JOB_2", activation="OS")

    class _FakeSession:
        def get(self, url, timeout=30):
            assert lock_depth["n"] == 0
            return _FakeResp()

    calls = {"n": 0}

    def _fake_post_and_poll(sess, payload, max_wait_seconds=300.0):
        calls["n"] += 1
        assert lock_depth["n"] == 1
        if calls["n"] == 1:
            raise CliError("SIMULATION_FAILED", "simulated remote failure", "retry later")
        return "SA_JOB_2", {"status": "COMPLETE", "alpha": "SA_JOB_2"}

    monkeypatch.setattr(superalpha, "_super_sim_lock", _counting_lock)
    monkeypatch.setattr(superalpha, "with_session", lambda args, fn: fn(_FakeSession()))
    monkeypatch.setattr(superalpha, "_post_and_poll_super", _fake_post_and_poll)
    monkeypatch.setattr(superalpha, "_attach_super_local_corr", lambda sess, summary, *, research_dir=None: summary)

    out = cmd_super_simulate(_make_sim_args(dual_activation=True), None)
    assert lock_depth["n"] == 0
    assert lock_depth["max_seen"] == 1
    assert lock_depth["enters"] == 2
    assert lock_depth["exits"] == 2
    assert out["count"] == 1
    assert len(out["errors"]) == 1
    assert out["errors"][0]["code"] == "SIMULATION_FAILED"
    assert out["errors"][0]["label"] == "mock_sa_IS"
    assert out["results"][0]["alpha_id"] == "SA_JOB_2"
    lines = (tmp_path / "superalpha-ledger.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["alpha_id"] == "SA_JOB_2"

