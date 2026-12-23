"""Offline unit tests for `harvest` command and catalog --underutilized/--has-theme filters."""

import argparse
import json
import sqlite3
from unittest import mock

import pytest

from research_app import catalog, harvest, parser as cli_parser


def _make_workspace_db(tmp_path):
    db_path = tmp_path / "workspace.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE runs (run_id TEXT PRIMARY KEY, state TEXT, created_at TEXT, updated_at TEXT, doc_json TEXT)"
    )
    done_doc = {
        "settings": {"region": "GLB"},
        "execution": {"accepted": 2, "finished": 2, "total": 2},
        "arms": [
            {"expression": "expr_good", "settings": {"region": "GLB"}},
            {"expression": "expr_low_cl", "settings": {"region": "GLB"}},
        ],
        "rows": [
            {"label": "arm1", "alpha_id": "GLBGOOD1"},
            {"label": "arm2", "alpha_id": "GLBLOWC1"},
        ],
    }
    running_doc = {
        "settings": {"region": "EUR"},
        "execution": {"accepted": 10, "finished": 0, "total": 10},
        "arms": [{"expression": "e1"}],
        "rows": [],
    }
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        ("d10-tb99-glb-20261210170000-aaa", "GATE_TRIAGE", "2026-12-10T17:00:00", "2026-12-10T17:05:00", json.dumps(done_doc)),
    )
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        ("d10-tb99-eur-20261210170100-bbb", "AUTO_QUICK_SIM", "2026-12-10T17:01:00", "2026-12-10T17:06:00", json.dumps(running_doc)),
    )
    conn.commit()
    conn.close()
    return db_path


def test_harvest_filters_glb_cluster_and_extracts_theme_pass(tmp_path):
    _make_workspace_db(tmp_path)

    payloads = {
        "GLBGOOD1": {
            "id": "GLBGOOD1",
            "settings": {"region": "GLB"},
            "regular": {"code": "expr_good", "operatorCount": 5},
            "is": {
                "sharpe": 5.2,
                "fitness": 4.7,
                "returns": 0.12,
                "turnover": 0.13,
                "margin": 0.0016,
                "checks": [
                    {"name": "HT_IGNORE_ME", "expected_result": "FAIL"},
                    {"name": "CLUSTER_TEST", "value": 2.9, "expected_result": "PASS"},
                    {"name": "LOW_2Y_SHARPE", "value": 5.5, "expected_result": "PASS"},
                    {"name": "MATCHES_PYRAMID", "multiplier": 1.2, "effective": 1},
                    {
                        "name": "MATCHES_THEMES",
                        "result": "PENDING",
                        "observations": [
                            {
                                "result": "PASS",
                                "multiplier": 2.2,
                                "themes": [{"name": "GLB/D1 Cluster Alphas Theme", "multiplier": 2.0}],
                            }
                        ],
                    },
                ],
            },
        },
        "GLBLOWC1": {
            "id": "GLBLOWC1",
            "settings": {"region": "GLB"},
            "regular": {"code": "expr_low_cl", "operatorCount": 5},
            "is": {
                "sharpe": 3.0,
                "fitness": 2.5,
                "returns": 0.08,
                "turnover": 0.12,
                "margin": 0.0011,
                "checks": [
                    {"name": "CLUSTER_TEST", "value": 1.40, "expected_result": "PASS"},
                ],
            },
        },
    }

    class FakeResp:
        def __init__(self, body):
            self.status_code = 200
            self._body = body

        def json(self):
            return self._body

    class FakeSession:
        def get(self, url, timeout=30):
            aid = url.rsplit("/", 1)[-1]
            return FakeResp(payloads[aid])

    p = cli_parser.build_parser()
    args = p.parse_args([
        "--research-dir", str(tmp_path),
        "harvest", "--prefix", "d10-tb99", "--min-fitness", "2.0",
        "--min-glb-cluster", "1.58", "--workers", "4",
    ])

    with mock.patch("research_app.harvest.with_session", side_effect=lambda a, fn: fn(FakeSession())):
        out = harvest.cmd_harvest(args, None)

    assert out["audited_count"] == 2
    assert out["hit_count"] == 1
    assert out["still_running_count"] == 1
    hit = out["hits"][0]
    assert hit["alpha_id"] == "GLBGOOD1"
    assert hit["fails"] == []
    assert hit["theme_pass_multiplier"] == 2.2
    assert hit["pyramid"] == "1.2(e1)"
    assert hit["margin_bps"] == 16.0


def test_catalog_fields_underutilized_and_has_theme_filters():
    fake_fields = [
        {"id": "f_both", "type": "MATRIX", "coverage": 0.95, "alphaCount": 2, "underutilized": True, "themes": [{"id": "PBVkxVD"}]},
        {"id": "f_uu_only", "type": "MATRIX", "coverage": 0.95, "alphaCount": 5, "underutilized": True, "themes": []},
        {"id": "f_crowded", "type": "MATRIX", "coverage": 0.95, "alphaCount": 5000, "underutilized": False, "themes": [{"id": "PBVkxVD"}]},
    ]
    p = cli_parser.build_parser()
    args = p.parse_args([
        "catalog", "fields", "dl_riskfree_returns",
        "--region", "GLB", "--universe", "MINVOL1M",
        "--underutilized", "--has-theme",
    ])
    with mock.patch("research_app.catalog._catalog_access", return_value=object()), \
         mock.patch("machine_lib.get_datafields", return_value=fake_fields):
        out = catalog.cmd_catalog_fields(args, None)

    assert [f["id"] for f in out["fields"]] == ["f_both"]
    assert out["count"] == 1


def test_catalog_datasets_has_theme_and_min_cov_filters():
    fake_ds = [
        {"id": "ds_ok", "coverage": 0.90, "themes": [{"id": "PBVkxVD"}]},
        {"id": "ds_low_cov", "coverage": 0.30, "themes": [{"id": "PBVkxVD"}]},
        {"id": "ds_no_theme", "coverage": 0.95, "themes": []},
    ]
    p = cli_parser.build_parser()
    args = p.parse_args([
        "catalog", "datasets", "--region", "GLB", "--universe", "MINVOL1M",
        "--has-theme", "--min-cov", "0.6",
    ])
    with mock.patch("research_app.catalog._catalog_access", return_value=object()), \
         mock.patch("machine_lib.get_datasets", return_value=fake_ds):
        out = catalog.cmd_catalog_datasets(args, None)

    assert [d["id"] for d in out["datasets"]] == ["ds_ok"]
    assert out["count"] == 1


def test_harvest_calls_triangulate_series_once_per_candidate_and_preserves_output(tmp_path):
    """cmd_harvest must triangulate each candidate once and preserve identical local_corr output."""
    from datetime import date, timedelta
    import math
    import pnl_store
    from research_app import crowd_proxy, local_corr

    def _series(offset: float, n_days: int = 120):
        d = date(2022, 1, 3)
        out = {}
        for i in range(n_days):
            val = math.sin(0.17 * i + offset) + 0.35 * math.cos(0.41 * i - offset * 0.5)
            out[d.isoformat()] = round(val * 1000.0, 4)
            d += timedelta(days=1)
        return out

    local_corr.clear_caches()
    db_path = tmp_path / "workspace.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE runs (run_id TEXT PRIMARY KEY, state TEXT, created_at TEXT, updated_at TEXT, doc_json TEXT)"
    )
    glb_run_doc = {
        "settings": {"region": "GLB"},
        "execution": {"accepted": 2, "finished": 2, "total": 2},
        "arms": [
            {"expression": "expr_glb1", "settings": {"region": "GLB"}},
            {"expression": "expr_glb2", "settings": {"region": "GLB"}},
        ],
        "rows": [
            {"label": "arm1", "alpha_id": "CAND_GLB1"},
            {"label": "arm2", "alpha_id": "CAND_GLB2"},
        ],
    }
    eur_run_doc = {
        "settings": {"region": "EUR"},
        "execution": {"accepted": 1, "finished": 1, "total": 1},
        "arms": [
            {"expression": "expr_eur1", "settings": {"region": "EUR"}},
        ],
        "rows": [
            {"label": "arm1", "alpha_id": "CAND_EUR1"},
        ],
    }
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        ("d10-tri-glb-20261210170000-aaa", "GATE_TRIAGE", "2026-12-10T17:00:00", "2026-12-10T17:05:00", json.dumps(glb_run_doc)),
    )
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        ("d10-tri-eur-20261210170100-bbb", "GATE_TRIAGE", "2026-12-10T17:01:00", "2026-12-10T17:06:00", json.dumps(eur_run_doc)),
    )
    conn.commit()
    conn.close()

    pnl_dir = tmp_path / "pnl"
    pnl_dir.mkdir(parents=True)
    series_map = {
        "CAND_GLB1": _series(0.0),
        "CAND_GLB2": _series(0.35),
        "CAND_EUR1": _series(0.80),
        "BOOK_GLB1": _series(0.05),
        "ANC_GLB1": _series(0.10),
        "ANC_GLB2": _series(1.40),
    }
    for aid, s in series_map.items():
        pnl_store.write_pnl(pnl_dir, aid, s, {"complete": True, "points": len(s)})

    (tmp_path / "alpha-registry.jsonl").write_text(
        json.dumps({"alpha_id": "BOOK_GLB1", "status": "ACTIVE", "settings": {"region": "GLB"}}) + "\n",
        encoding="utf-8",
    )
    # Only GLB anchors exist; CAND_EUR1 will get tri=None to verify None is not recomputed.
    crowd_proxy.record_prod_anchor("ANC_GLB1", 0.72, min_prod=-0.35, region="GLB", research_dir=tmp_path)
    crowd_proxy.record_prod_anchor("ANC_GLB2", 0.42, min_prod=-0.28, region="GLB", research_dir=tmp_path)

    def _payload(aid: str, region: str):
        return {
            "id": aid,
            "settings": {"region": region},
            "regular": {"code": f"expr_{aid.lower()}", "operatorCount": 5},
            "is": {
                "sharpe": 4.2,
                "fitness": 3.5,
                "returns": 0.11,
                "turnover": 0.12,
                "margin": 0.0014,
                "checks": [
                    {"name": "CLUSTER_TEST", "value": 2.4, "expected_result": "PASS"},
                ],
            },
        }

    payloads = {
        "CAND_GLB1": _payload("CAND_GLB1", "GLB"),
        "CAND_GLB2": _payload("CAND_GLB2", "GLB"),
        "CAND_EUR1": _payload("CAND_EUR1", "EUR"),
    }

    class FakeResp:
        def __init__(self, body):
            self.status_code = 200
            self._body = body

        def json(self):
            return self._body

    class FakeSession:
        def get(self, url, timeout=30):
            aid = url.rsplit("/", 1)[-1]
            return FakeResp(payloads[aid])

    p = cli_parser.build_parser()
    args = p.parse_args([
        "--research-dir", str(tmp_path),
        "harvest", "--prefix", "d10-tri", "--min-fitness", "2.0",
        "--min-glb-cluster", "1.58", "--workers", "2",
    ])

    with mock.patch("research_app.harvest.with_session", side_effect=lambda a, fn: fn(FakeSession())), \
         mock.patch.object(crowd_proxy, "triangulate_series", wraps=crowd_proxy.triangulate_series) as tri_spy:
        out = harvest.cmd_harvest(args, None)
        assert tri_spy.call_count == 3

    assert out["hit_count"] == 3
    by_id = {h["alpha_id"]: h for h in out["hits"]}
    assert set(by_id) == {"CAND_GLB1", "CAND_GLB2", "CAND_EUR1"}

    for aid, reg in [("CAND_GLB1", "GLB"), ("CAND_GLB2", "GLB"), ("CAND_EUR1", "EUR")]:
        hit = by_id[aid]
        expected_lc = local_corr.score_pnl_local_corr(
            aid, series_map[aid], region=reg, research_dir=tmp_path, pnl_dir=pnl_dir
        )
        assert hit["local_corr"] == expected_lc
        for k, v in local_corr.compact_summary(expected_lc).items():
            assert hit[k] == v
        if reg == "GLB":
            assert "prod_triangulation" in hit
            assert hit["local_corr"]["local_prod"]["available"] is True
        else:
            assert "prod_triangulation" not in hit
            assert hit["local_corr"]["local_prod"]["available"] is False

