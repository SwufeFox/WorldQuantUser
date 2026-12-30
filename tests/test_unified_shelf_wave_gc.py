"""End-to-end offline regression tests for the unified wave -> SQLite shelf bridge,
recency/zero-decay preflight gates, declarative `wave pack`, intra-wave clone/cold-scope
diversity caps, unanchored `crowd_proxy` warnings, and `daemon gc` hygiene."""

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date, timedelta
import io
import json
import os
from pathlib import Path
import time
from unittest import mock

import numpy as np
import pytest

import alpha_registry
import fastexpr_ast
import machine_lib as ml
import physics_lint
import pnl_store
import workspace_db
from research_app import (
    alpha_preflight,
    app,
    crowd_proxy,
    wave_lineage,
)


def _invoke(*argv: str) -> tuple[int, dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = app.main(list(argv))
    return code, json.loads(buf.getvalue())


def _multi_year_days(start_year: int = 2020, years: int = 4) -> list[str]:
    cur = date(start_year, 1, 2)
    end = date(start_year + years, 1, 1)
    out: list[str] = []
    while cur < end:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def test_recency_gates_and_alpha_preflight_shelve_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`alpha preflight --shelve` pre-filters dead/decayed feeds with 0 HTTP and shelves GO winners into SQLite."""
    days = _multi_year_days(2020, 4)  # 2020..2023
    rng = np.random.default_rng(20261230)

    # 1) DEAD_FEED: active in 2020-2021, 0.0 in 2022-2023 (USA option3 discontinued pattern)
    dead_pnl = {
        d: (0.002 + 0.008 * float(rng.standard_normal()) if d < "2022-01-01" else 0.0)
        for d in days
    }
    # 2) FAST_DECAY: strong in 2020-2022, negative in 2023
    decay_pnl = {
        d: (0.0025 + 0.006 * float(rng.standard_normal()) if d < "2023-01-01" else -0.001 + 0.008 * float(rng.standard_normal()))
        for d in days
    }
    # 3) STEADY_GO: strong across all 4 years including 2023
    steady_pnl = {
        d: 0.0022 + 0.007 * float(rng.standard_normal())
        for d in days
    }
    pnl_store.write_pnl_many(
        tmp_path / "pnl",
        [
            ("DEAD1", dead_pnl, {"complete": True}),
            ("DECAY1", decay_pnl, {"complete": True}),
            ("WIN1", steady_pnl, {"complete": True}),
        ],
    )

    valid_desc = (
        "Idea:\n- Tail-preserving option implied volatility skew predicts cross-sectional equity returns.\n\n"
        "Rationale for data used:\n- opt23_iv_skew: captures put-call implied volatility spread.\n\n"
        "Rationale for operators used:\n- group_zscore: normalizes within industry while preserving extreme tails."
    )
    checked_calls: list[str] = []

    def fake_metrics(_session, aid):
        return {
            "id": aid,
            "type": "REGULAR",
            "status": "UNSUBMITTED",
            "name": "USA_Opt23_Skew_1pyr",
            "category": "VOLUME",
            "tags": ["1pyr", "usa", "top3000", "option", "low_prod"],
            "settings": {
                "region": "USA",
                "universe": "TOP3000",
                "delay": 1,
                "neutralization": "CROWDING",
                "simulationMode": "FULL",
                "endDate": "2023-12-29",
            },
            "regular": {"code": "group_zscore(-opt23_iv_skew, industry)", "description": valid_desc, "operatorCount": 2},
            "is": {"sharpe": 2.35, "fitness": 2.40, "turnover": 0.09, "margin": 0.0053},
        }

    def fake_checks(_session, aid, **_kw):
        checked_calls.append(aid)
        return {
            "complete": True,
            "checks": {
                "LOW_SHARPE": {"result": "PASS", "value": 2.35, "limit": 1.58},
                "PROD_CORRELATION": {"result": "PASS", "value": 0.5436, "limit": 0.70},
                "SELF_CORRELATION": {"result": "PASS", "value": 0.31, "limit": 0.70},
                "MATCHES_PYRAMID": {
                    "result": "PASS",
                    "effective": 1,
                    "pyramids": [{"name": "USA/D1/OPTION", "multiplier": 1.3}],
                },
            },
        }

    def fake_sc(_session, _aid, **_kw):
        return {"max": 0.31, "records": []}

    from research_app import alphas as _alphas
    monkeypatch.setattr(_alphas, "with_session", lambda _a, fn: fn(object()))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", fake_metrics)
    monkeypatch.setattr(ml, "fetch_alpha_checks", fake_checks)
    monkeypatch.setattr(ml, "fetch_self_correlation", fake_sc)
    monkeypatch.setattr(ml, "run_concurrent_reads", lambda sess, tasks, **_kw: {k: (fn(sess), None) for k, fn in tasks.items()})

    code, out = _invoke(
        "--research-dir", str(tmp_path),
        "alpha", "preflight", "DEAD1", "DECAY1", "WIN1",
        "--shelve", "--min-retention", "0.60",
    )
    # Overall exit is 1 because DEAD1 & DECAY1 are NO-GO, while WIN1 is shelved!
    assert code == 1
    data = out["data"]
    assert data["shelved_ids"] == ["WIN1"]
    # Zero /check calls wasted on DEAD1 or DECAY1!
    assert checked_calls == ["WIN1"]
    by_id = {r["alpha_id"]: r for r in data["results"]}
    assert by_id["DEAD1"]["nogo"][0]["name"] == "DEAD_RECENT_FEED"
    assert by_id["DECAY1"]["nogo"][0]["name"] in {"NONPOSITIVE_RECENT_SHARPE", "LOW_RECENT_RETENTION"}
    assert by_id["WIN1"]["verdict"] == "GO"
    assert by_id["WIN1"]["shelf"]["seed_recorded"] is True

    # Verify `shelf plan` immediately schedules WIN1 with 0 unknown pairs
    p_code, p_out = _invoke("--research-dir", str(tmp_path), "shelf", "plan", "--max-correlation", "0.70")
    assert p_code == 0 and p_out["ok"] is True
    assert p_out["data"]["submission_plan"]["selected"] == ["WIN1"]

    # Verify live `PROD_CORRELATION` WARNING with value > limit (expected_result=FAIL) triggers NO-GO, not BLOCKED
    def fake_checks_warn_prod(_session, _aid, **_kw):
        return {
            "complete": True,
            "checks": {
                "LOW_SHARPE": {"result": "PASS", "value": 2.25, "limit": 1.58},
                "PROD_CORRELATION": {"result": "WARNING", "expected_result": "FAIL", "value": 0.8025, "limit": 0.70},
                "SELF_CORRELATION": {"result": "PASS", "value": 0.45, "limit": 0.70},
            },
        }

    monkeypatch.setattr(ml, "fetch_alpha_checks", fake_checks_warn_prod)
    w_code, w_out = _invoke("--research-dir", str(tmp_path), "alpha", "preflight", "WIN1", "--min-retention", "0.60")
    assert w_code == 1
    assert w_out["data"]["results"][0]["verdict"] == "NO-GO"
    assert any(item["name"] == "PROD_CORRELATION" for item in w_out["data"]["results"][0]["nogo"])


def test_wave_lineage_preserves_calendar_split_boundary_when_redacting_test() -> None:
    """`redact_test=True` strips holdout performance metrics while retaining `test.startDate` for `shelf plan`."""
    payload = {
        "id": "WAV1",
        "type": "REGULAR",
        "status": "UNSUBMITTED",
        "settings": {"region": "CHN", "universe": "TOP2000U", "delay": 1, "testPeriod": "P1Y"},
        "regular": {"code": "rank(close)", "operatorCount": 1},
        "is": {"sharpe": 3.1, "fitness": 2.8},
        "train": {"sharpe": 3.0, "fitness": 2.7, "startDate": "2014-01-01"},
        "test": {"sharpe": 3.4, "fitness": 3.1, "startDate": "2023-01-01"},
    }
    item = wave_lineage.build_registry_item_from_alpha_payload(payload, label="a1", redact_test=True)
    assert item is not None
    assert item["out_of_sample"]["test"] == {"startDate": "2023-01-01"}
    assert "sharpe" not in item["out_of_sample"]["test"]


def test_shelf_import_vault_and_drop(tmp_path: Path) -> None:
    """`shelf import-vault --archive` migrates Regular + SuperAlpha GO entries and separates `--alpha-type` plans."""
    days = _multi_year_days(2021, 3)
    rng = np.random.default_rng(77)
    s_reg = {d: 0.002 + 0.009 * float(rng.standard_normal()) for d in days}
    s_sup = {d: 0.003 + 0.007 * float(rng.standard_normal()) for d in days}
    pnl_store.write_pnl_many(
        tmp_path / "pnl",
        [("REG_V1", s_reg, {"complete": True}), ("SUP_V1", s_sup, {"complete": True})],
    )
    vault_path = tmp_path / "prize-pool-vault.json"
    vault_path.write_text(
        json.dumps({
            "regular_go_verified": [
                {
                    "alpha_id": "REG_V1",
                    "region": "IND",
                    "universe": "TOP500",
                    "delay": 1,
                    "pyramid": "IND/D1/ANALYST",
                    "pyramid_status": "BLANK",
                    "fitness": 3.11,
                    "sharpe": 2.81,
                    "turnover_pct": 12.0,
                    "margin_bp": 34.0,
                    "live_prod": 0.6008,
                    "max_peer_r": 0.18,
                }
            ],
            "superalpha_go_verified": [
                {
                    "alpha_id": "SUP_V1",
                    "region": "CHN",
                    "universe": "TOP2000U",
                    "fitness": 3.16,
                    "sharpe": 3.57,
                    "turnover_pct": 11.1,
                    "margin_bp": 17.5,
                    "live_prod": 0.5945,
                }
            ],
        }),
        encoding="utf-8",
    )

    code, imp = _invoke("--research-dir", str(tmp_path), "shelf", "import-vault", "--archive")
    assert code == 0 and imp["ok"] is True
    assert imp["data"]["imported_events"] == 2
    assert not vault_path.exists()

    # Regular plan selects REG_V1; SuperAlpha plan selects SUP_V1
    c_reg, p_reg = _invoke("--research-dir", str(tmp_path), "shelf", "plan", "--alpha-type", "REGULAR")
    assert c_reg == 0 and p_reg["data"]["submission_plan"]["selected"] == ["REG_V1"]
    c_sup, p_sup = _invoke("--research-dir", str(tmp_path), "shelf", "plan", "--alpha-type", "SUPER")
    assert c_sup == 0 and p_sup["data"]["submission_plan"]["selected"] == ["SUP_V1"]

    # Drop REG_V1 cleanly via `shelf drop`
    c_drp, drp = _invoke("--research-dir", str(tmp_path), "shelf", "drop", "REG_V1", "--reason", "superseded")
    assert c_drp == 0 and drp["data"]["dropped"] == 1
    c_reg2, p_reg2 = _invoke("--research-dir", str(tmp_path), "shelf", "plan", "--alpha-type", "REGULAR")
    assert c_reg2 == 0 and p_reg2["data"]["submission_plan"]["selected"] == []


def test_wave_pack_enforces_hypothesis_and_mechanism_clone_cap(tmp_path: Path) -> None:
    """`wave pack` expands declarative templates, requires 3-line hypothesis, and caps >3 clones per mechanism."""
    bad_recipe = tmp_path / "bad_recipe.json"
    bad_recipe.write_text(
        json.dumps({
            "name": "missing_hyp",
            "blocks": [{"prefix": "b1", "region": "USA", "templates": ["rank({F})"], "fields": ["fnd6_a"]}],
        }),
        encoding="utf-8",
    )
    code_bad, out_bad = _invoke("--research-dir", str(tmp_path), "wave", "pack", str(bad_recipe))
    assert code_bad != 0 and out_bad["error"]["code"] == "INVALID_INPUT"

    good_recipe = tmp_path / "good_recipe.json"
    emitted = tmp_path / "packed_gated.json"
    good_recipe.write_text(
        json.dumps({
            "name": "w_declarative_test",
            "track": "REGULAR",
            "blocks": [
                {
                    "prefix": "usa_fnd",
                    "region": "USA",
                    "universe": "TOP3000",
                    "dataset": "fundamental6",
                    "hypothesis": {
                        "proposition": "High cash-flow-to-assets firms outperform over 20-60d",
                        "expected": "Positive direction, Sharpe >= 1.7, Margin >= 25bp",
                        "proxy": "fnd6_cfo normalized cross-sectionally within industry",
                    },
                    "templates": ["group_zscore(ts_backfill({F}, {w}), industry)"],
                    "fields": ["fnd6_cfo"],
                    "params": {"w": [21, 42, 63, 126, 252]},
                    "settings_grid": {"neutralization": ["SUBINDUSTRY"], "decay": [6]},
                },
                {
                    "prefix": "glb_pp_block",
                    "track": "PP",
                    "region": "GLB",
                    "universe": "MINVOL1M",
                    "dataset": "intraday_pv_feats",
                    "hypothesis": {
                        "proposition": "Pre-close spread mean-reverts over 5-15d",
                        "expected": "Negative direction, Sharpe >= 2.0",
                        "proxy": "last_trade_price_30m_pre_close_2 / min_last_trade_price_30m_pre_close_2",
                    },
                    "templates": ["-group_zscore(ts_backfill({A} / {B}, 5), industry)"],
                    "bindings": [{"A": "last_trade_price_30m_pre_close_2", "B": "min_last_trade_price_30m_pre_close_2"}],
                    "settings_grid": {"neutralization": ["STATISTICAL"], "decay": [10]},
                }
            ],
        }),
        encoding="utf-8",
    )
    code_ok, out_ok = _invoke(
        "--research-dir", str(tmp_path),
        "wave", "pack", str(good_recipe),
        "--no-rank",
        "--max-clones", "3",
        "--emit", str(emitted),
    )
    assert code_ok == 0 and out_ok["ok"] is True
    rep = out_ok["data"]
    assert rep["expanded_arms"] == 6
    assert rep["allowed_arms"] == 4
    assert rep["skip_reasons"]["mechanism_clone_cap"] == 2
    assert rep["batch_count"] == 2
    assert emitted.is_file()


def test_unanchored_transform_and_tail_rank_compression_warnings() -> None:
    """`crowd_proxy` flags `0.25 <= |nearest_r| < 0.75` as `UNANCHORED_TRANSFORM`, and `physics_lint` warns on uniform rank of tail datasets."""
    hit_mid = crowd_proxy._anchor_hit("ANCH1", 0.58, 0.55, -0.40, 1.2)
    summary = crowd_proxy.summarize_anchor_hits([hit_mid], prod_threshold=0.70)
    assert summary["unanchored_transform"] is True
    assert summary["prod_coverage_status"] == "UNANCHORED_TRANSFORM"
    assert "anchor_warning" in summary

    fmeta = {
        "opt23_skew": physics_lint.FieldPhysicsMeta(
            field_id="opt23_skew",
            dataset="option23",
            category="option",
            field_type="MATRIX",
            coverage=0.92,
            pyramid_multiplier=1.3,
            cadence="daily",
        )
    }
    errs, warns = physics_lint.physics_findings(
        fastexpr_ast.parse("group_rank(-opt23_skew, industry) - 0.5"),
        field_meta=fmeta,
        track="PYRAMID",
        region="USA",
    )
    assert errs == []
    assert any(w["code"] == "tail_signal_uniform_rank_compression" for w in warns)


def test_daemon_gc_purges_terminal_locks_and_archives_legacy_root(tmp_path: Path) -> None:
    """`daemon gc` preserves active `AUTO_*` worker locks, deletes terminal worker locks & old `.tmp` files, and archives legacy clutter."""
    workspace_db.upsert_run({"run_id": "active-run-1", "name": "act", "state": "AUTO_QUICK_SIM"}, research_dir=tmp_path)
    workspace_db.upsert_run({"run_id": "done-run-2", "name": "done", "state": "COMPLETED"}, research_dir=tmp_path)

    daemon_dir = tmp_path / "daemon"
    daemon_dir.mkdir(parents=True, exist_ok=True)
    lk_active = daemon_dir / "worker-active-run-1.lock"
    lk_done = daemon_dir / "worker-done-run-2.lock"
    lk_active.write_text("", encoding="utf-8")
    lk_done.write_text("", encoding="utf-8")

    pnl_dir = tmp_path / "pnl"
    pnl_dir.mkdir(parents=True, exist_ok=True)
    stale_tmp = pnl_dir / "orphan.parquet.tmp"
    stale_tmp.write_text("partial", encoding="utf-8")
    old_ts = time.time() - 30 * 86400
    os.utime(stale_tmp, (old_ts, old_ts))

    legacy_script = tmp_path / "old_gen_script.py"
    legacy_script.write_text("print('legacy')", encoding="utf-8")
    os.utime(legacy_script, (old_ts, old_ts))

    protected_state = tmp_path / "consultant-state.json"
    protected_state.write_text("{}", encoding="utf-8")
    os.utime(protected_state, (old_ts, old_ts))

    # Dry-run first
    c_dry, r_dry = _invoke("--research-dir", str(tmp_path), "daemon", "gc", "--archive-legacy")
    assert c_dry == 0 and r_dry["data"]["applied"] is False
    assert r_dry["data"]["stale_worker_locks_found"] == 1
    assert r_dry["data"]["stale_tmp_files_found"] == 1
    assert r_dry["data"]["legacy_root_items_found"] == 1
    assert lk_done.exists() and stale_tmp.exists() and legacy_script.exists()

    # Apply
    c_app, r_app = _invoke("--research-dir", str(tmp_path), "daemon", "gc", "--archive-legacy", "--apply")
    assert c_app == 0 and r_app["data"]["applied"] is True
    assert r_app["data"]["stale_worker_locks_removed"] == 1
    assert r_app["data"]["stale_tmp_files_removed"] == 1
    assert r_app["data"]["legacy_root_items_archived"] == 1
    assert lk_active.exists()
    assert not lk_done.exists()
    assert not stale_tmp.exists()
    assert not legacy_script.exists()
    assert protected_state.exists()
