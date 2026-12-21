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
