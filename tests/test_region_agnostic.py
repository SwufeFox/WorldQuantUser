"""Offline tests for native Region Agnostic (ra) CLI and helpers."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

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

    class FakeSession:
        def post(self, url, json=None, timeout=30):
            return FakeResp(201, {}, {"Location": "https://api.worldquantbrain.com/simulations/sim1"})

        def get(self, url, timeout=30):
            if url.endswith("/simulations/sim1"):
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

    with patch("research_app.region_agnostic.with_session", side_effect=lambda fn: fn(FakeSession())):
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
    rec = json.loads(lpath.read_text(encoding="utf-8").strip())
    assert rec["parent_id"] == "P_MOCK"
    assert len(rec["children"]) == 2
