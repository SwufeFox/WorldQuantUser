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

from research_app.runtime import CliError
from research_app.superalpha import build_super_payload, summarize_super_alpha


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
