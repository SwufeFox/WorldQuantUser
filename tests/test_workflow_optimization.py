"""Regression tests for Consultant-only alpha filtering, official pyramid truth,
wave/ra/super lineage + Train/Test firewall, data-intrinsic features, and Delta V_book."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest import mock

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import alpha_registry
import workspace_db
from research_app import (
    book_marginal,
    book_state,
    consultant_scope,
    fast_wave,
    harvest,
    local_corr,
    stats,
    wave_lineage,
)
import prior_ranker


def test_consultant_scope_filters_pre_consultant_and_ra_containers(tmp_path: Path) -> None:
    consultant_scope.clear_caches()
    local_corr.clear_caches()

    # 1. Without consultant-state.json, regular active alphas are NOT filtered, only RA containers.
    assert consultant_scope.is_non_consultant_alpha(
        {"alpha_id": "OLD_IQC", "status": "ACTIVE", "stage": "OS", "settings": {"region": "USA", "startDate": "2019-01-01"}},
        research_dir=tmp_path,
    ) is False
    assert consultant_scope.is_non_consultant_alpha(
        {"alpha_id": "RA_PARENT", "type": "REGION_AGNOSTIC", "settings": {"region": "ALL"}},
        research_dir=tmp_path,
    ) is True

    # 2. With Consultant state enabled, pre-Consultant 5y Challenge alphas (even with stage='OS')
    #    and explicit non_consultant_ids are excluded everywhere.
    consultant_scope.save_consultant_state(
        {
            "version": 2,
            "is_consultant": True,
            "date_started": "2026-11-17",
            "leaderboard": {"meanProdCorrelation": 0.6226},
            "complete_os_capture": True,
            "consultant_active_ids": ["CONS_A1"],
            "regular_ids": ["CONS_A1"],
            "super_ids": [],
            "ra_parent_ids": ["RA_P1"],
            "non_consultant_ids": ["PRE_C1"],
        },
        research_dir=tmp_path,
    )

    assert consultant_scope.is_non_consultant_alpha("PRE_C1", research_dir=tmp_path) is True
    assert consultant_scope.is_non_consultant_alpha("RA_P1", research_dir=tmp_path) is True
    assert consultant_scope.is_non_consultant_alpha("CONS_A1", research_dir=tmp_path) is False

    # Metadata fallback for unlisted pre-Consultant alpha (BRAIN sets stage='OS' after promotion!)
    pre_alpha = {
        "id": "PRE_META",
        "status": "ACTIVE",
        "stage": "OS",
        "dateSubmitted": "2026-10-05T12:00:00Z",
        "settings": {"region": "USA", "startDate": "2019-01-01"},
    }
    cons_alpha = {
        "id": "CONS_NEW",
        "status": "ACTIVE",
        "stage": "OS",
        "dateSubmitted": "2026-12-27T12:00:00Z",
        "settings": {"region": "EUR", "startDate": "2014-01-01"},
    }
    assert consultant_scope.is_non_consultant_alpha(pre_alpha, research_dir=tmp_path) is True
    assert consultant_scope.is_non_consultant_alpha(cons_alpha, research_dir=tmp_path) is False

    # Verify book_state.describe_book & local_corr._read_active_book_meta honor Consultant scope
    reg_path = tmp_path / "alpha-registry.jsonl"
    for aid, reg in (("PRE_C1", "USA"), ("RA_P1", "ALL"), ("CONS_A1", "EUR")):
        alpha_registry.record_entry(
            alpha_registry.build_entry(
                {"alpha_id": aid, "status": "ACTIVE", "expression": "rank(close)", "settings": {"region": reg}}
            ),
            str(reg_path),
        )
    entries = alpha_registry.load_entries(str(reg_path))
    desc = book_state.describe_book(entries, registry_path=str(reg_path), pnl_dir=tmp_path / "pnl")
    assert desc["local"]["member_ids"] == ["CONS_A1"]
    meta = local_corr._read_active_book_meta(tmp_path)
    assert list(meta.keys()) == ["CONS_A1"]


def test_official_pyramid_parsers() -> None:
    mults = consultant_scope._parse_pyramid_multipliers({
        "pyramids": [
            {"region": "USA", "delay": 1, "category": {"id": "option"}, "multiplier": 1.5},
            {"name": "CHN/D1/OTHER", "multiplier": 1.9},
        ]
    })
    assert mults == {"CHN/D1/OTHER": 1.9, "USA/D1/OPTION": 1.5}

    counts = consultant_scope._parse_pyramid_counts({
        "path": "/users/self/activities/pyramid-alphas",
        "data": {
            "pyramids": [
                {"region": "USA", "delay": 1, "category": {"id": "option"}, "alphaCount": 2},
                {"region": "CHN", "delay": 1, "category": {"id": "other"}, "alphaCount": 9},
            ]
        },
    })
    assert counts == {"USA/D1/OPTION": 2, "CHN/D1/OTHER": 9}


def test_fast_wave_train_test_firewall_and_wave_lineage(tmp_path: Path) -> None:
    raw_alpha = {
        "id": "WAV12345",
        "type": "REGULAR",
        "status": "UNSUBMITTED",
        "category": "option",
        "regular": {"code": "group_rank(-fnd6_x, industry) - 0.5", "operatorCount": 3},
        "settings": {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SUBINDUSTRY",
            "decay": 6,
            "truncation": 0.08,
            "testPeriod": "P1Y",
            "simulationMode": "FULL",
        },
        "is": {
            "sharpe": 2.40,
            "fitness": 1.95,
            "turnover": 0.14,
            "margin": 0.0024,
            "investabilityConstrained": {"sharpe": 2.04, "fitness": 1.70},
            "checks": [
                {"name": "LOW_SHARPE", "result": "PASS", "value": 2.40, "limit": 1.58},
                {"name": "CLUSTER_TEST", "result": "WARNING", "expected_result": "FAIL", "value": 1.33, "limit": 1.58},
                {"name": "POOL_ORTHOGONAL", "result": "WARNING", "expected_result": "FAIL", "value": 0.95, "limit": 1.58},
                {"name": "MATCHES_PYRAMID", "result": "PASS", "multiplier": 1.5, "effective": 1},
            ],
        },
        "test": {"sharpe": 3.10, "startDate": "2023-01-01"},
    }

    with mock.patch.object(fast_wave, "_get_json_retry", return_value=(object(), raw_alpha)), \
            mock.patch.object(fast_wave.local_corr, "fetch_pnl_and_local_corr", return_value=({}, None)) as mock_lc, \
            mock.patch.object(fast_wave, "_fetch_ba", return_value=None):
        _s, rec_hidden, reg_item = fast_wave._inspect_alpha(
            object(), "WAV12345", "arm_opt", "USA",
            rdir=tmp_path, ba_min_f=2.0, ba_min_s=2.5, show_test=False, return_registry_item=True,
        )
        assert rec_hidden["TE"] is None
        assert rec_hidden["TE_pct"] is None
        assert rec_hidden["test_redacted"] is True
        assert rec_hidden["nfail"] == 0
        assert rec_hidden["ic_S"] == 2.04
        assert rec_hidden["ic_ret"] == 0.85
        assert mock_lc.call_args.kwargs["end_day"] == "2023-01-01"

        _s, rec_open = fast_wave._inspect_alpha(
            object(), "WAV12345", "arm_opt", "USA",
            rdir=tmp_path, ba_min_f=2.0, ba_min_s=2.5, show_test=True,
        )
        assert rec_open["TE"] == 3.10
        assert rec_open.get("test_redacted") is None

    assert reg_item is not None
    lin = wave_lineage.record_completed_run(
        track="WAVE",
        name="unit_wave",
        arms=[{"label": "arm_opt", "expression": raw_alpha["regular"]["code"], "settings": raw_alpha["settings"]}],
        rows=[{"label": "arm_opt", "alpha_id": "WAV12345", "status": "COMPLETE", "sharpe": 2.4}],
        registry_items=[reg_item],
        research_dir=tmp_path,
    )
    assert lin["workspace_db_recorded"] is True
    assert lin["registry_appended"] == 1
    stored_run = workspace_db.get_run(lin["run_id"], research_dir=tmp_path)
    assert stored_run is not None and stored_run["track"] == "WAVE"
    reg_entries = alpha_registry.load_entries(str(tmp_path / "alpha-registry.jsonl"))
    assert len(reg_entries) == 1
    assert reg_entries[0]["extra"]["investabilityConstrained"]["sharpe"] == 2.04
    assert "test" not in (reg_entries[0].get("out_of_sample") or {})


def test_non_blocking_warning_checks_and_book_marginal_ranking(tmp_path: Path) -> None:
    checks = {
        "LOW_SHARPE": {"result": "PASS", "value": 2.1},
        "CLUSTER_TEST": {"result": "WARNING", "expected_result": "FAIL", "value": 1.33},
        "POOL_ORTHOGONAL": {"result": "WARNING", "expected_result": "FAIL", "value": 0.95},
        "HT_THEME": {"result": "PASS", "expected_result": "FAIL", "value": 0.35},
    }
    sub, info = stats.partition_check_fails(checks)
    assert sub == []
    assert set(info) == {"CLUSTER_TEST(1.33)", "POOL_ORTHOGONAL(0.95)", "HT_THEME(0.35)"}

    harv = harvest.summarize_alpha_payload({"id": "H1", "is": {"sharpe": 2.1, "checks": [
        {"name": "CLUSTER_TEST", "result": "WARNING", "expected_result": "FAIL", "value": 1.33},
        {"name": "POOL_ORTHOGONAL", "result": "WARNING", "expected_result": "FAIL", "value": 0.95},
    ]}})
    assert harv["fails"] == []

    # Official pyramid snapshot with USA/D1/OPTION at GAP_2/3 and GLB/D1/MODEL at LIT(13)
    (tmp_path / "pyramid-gaps-live.json").write_text(json.dumps({
        "source": "official_brain_api",
        "lit": {"GLB/D1/MODEL": 13},
        "two_of_three": {"USA/D1/OPTION": 2},
        "one_of_three": {},
        "multipliers": {"USA/D1/OPTION": 1.5, "GLB/D1/MODEL": 1.2},
    }), encoding="utf-8")
    consultant_scope.save_consultant_state(
        {"is_consultant": True, "date_started": "2026-11-17", "leaderboard": {"meanProdCorrelation": 0.6226}},
        research_dir=tmp_path,
    )
    book_marginal.clear_caches()

    gap_star = book_marginal.score_postsim_candidate(
        {
            "region": "USA", "category": "option", "S": 2.3, "F": 2.1, "TO": 12.0, "M": 28.0,
            "ops": 4, "nfail": 0, "local_prod_est": 0.44, "local_self_max": 0.18, "ic_ret": 0.88,
        },
        research_dir=tmp_path,
    )
    crowded_lit = book_marginal.score_postsim_candidate(
        {
            "region": "GLB", "category": "model", "S": 2.3, "F": 2.1, "TO": 38.0, "M": 12.0,
            "ops": 9, "nfail": 0, "local_prod_est": 0.68, "local_self_max": 0.65, "ic_ret": 0.40,
        },
        research_dir=tmp_path,
    )
    assert gap_star["pyramid_status"] == "GAP_2/3"
    assert gap_star["delta_v_book"] > crowded_lit["delta_v_book"] + 1.0
    assert gap_star["tier"] == "BOOK_STAR"


def test_data_intrinsic_features_in_prior_feature_matrix() -> None:
    fit_rows = {
        "region": ["USA", "EUR"],
        "ds_category": ["option", "fundamental"],
        "neutralization": ["SUBINDUSTRY", "STATISTICAL"],
        "skeleton_family": ["grk", "grk+surp"],
        "primary_dataset": ["option9", "other466"],
    }
    eb = prior_ranker.HierarchicalEB(prior_m=5.0).fit(fit_rows, np.array([1.0, 0.0]))
    df = pl.DataFrame({
        "region": ["USA", "EUR"],
        "universe": ["TOP3000", "TOP2500"],
        "neutralization": ["SUBINDUSTRY", "STATISTICAL"],
        "decay": [6.0, 8.0],
        "truncation": [0.08, 0.08],
        "nan_handling": ["OFF", "OFF"],
        "mode": ["FULL", "FULL"],
        "n_ops": [4, 5],
        "n_charged_ops": [4, 5],
        "n_unique_ops": [3, 4],
        "n_fields": [1, 2],
        "n_total_fields_genius": [2, 3],
        "skeleton_family": ["grk", "grk+surp"],
        "has_group_rank": [1, 1], "has_group_zscore": [0, 0], "has_zscore": [0, 0], "has_rank": [0, 0],
        "has_signed_power": [0, 0], "has_surp": [0, 1], "has_ts_decay": [0, 0], "has_if_else": [0, 0],
        "has_vec_avg": [0, 0], "has_ts_backfill": [1, 1], "has_group_backfill": [0, 0],
        "has_group_mean": [0, 0], "has_winsorize": [0, 0], "has_ts_rank": [0, 0],
        "has_ts_zscore": [0, 0], "has_ts_delta": [0, 0], "is_pp_eligible_struct": [1, 1],
        "primary_dataset": ["option9", "other466"],
        "n_datasets": [1, 1], "is_single_dataset": [1, 1],
        "ds_category": ["option", "fundamental"],
        "ds_alpha_count": [200.0, 50.0],
        "ds_user_count": [20.0, 25.0],
        "ds_coverage": [0.90, 0.95],
        "ds_date_coverage": [0.98, 0.99],
        "ds_underutilized": [1, 1], "ds_pbvkxvd": [0, 0],
        "ds_pyramid_mult": [1.5, 1.5],
        "ds_value_score": [5.0, 4.0],
        "field_alpha_count_max": [30.0, 10.0],
        "field_user_count_max": [6.0, 5.0],
        "field_coverage_min": [0.90, 0.95],
        "field_date_coverage_min": [0.98, 0.99],
        "field_has_vector": [0, 0],
    })
    X_pl, fnames = prior_ranker.build_feature_matrix(df, eb, include_postsim=False)
    X_py, _ = prior_ranker.build_feature_matrix(df.to_dict(as_series=False), eb, include_postsim=False)
    assert "ds_value_score" in fnames
    assert "ds_yield_per_user_log" in fnames
    assert "field_user_count_max_log" in fnames
    assert "field_yield_per_user_max_log" in fnames
    np.testing.assert_allclose(X_pl, X_py)


def test_archive_stale_gates_and_protected_states(tmp_path: Path) -> None:
    from research_app import state_machine

    engine = state_machine.StateMachineEngine(tmp_path)
    stale_doc = {
        "version": 4,
        "run_id": "stale-triage-001",
        "name": "stale_triage",
        "track": "REGULAR",
        "state": "GATE_TRIAGE",
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:00:00+00:00",
        "arms": [],
        "records": [],
        "rows": [],
    }
    protected_doc = {
        "version": 4,
        "run_id": "protected-describe-001",
        "name": "protected_describe",
        "track": "REGULAR",
        "state": "GATE_DESCRIBE",
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:00:00+00:00",
        "arms": [],
        "records": [],
        "rows": [],
    }
    workspace_db.upsert_run(stale_doc, research_dir=tmp_path)
    workspace_db.upsert_run(protected_doc, research_dir=tmp_path)

    preview = engine.archive_stale_gates(older_than_days=7.0, dry_run=True)
    assert preview["matched"] == 1
    assert preview["archived"] == 0
    assert workspace_db.get_run_state("stale-triage-001", research_dir=tmp_path) == "GATE_TRIAGE"

    applied = engine.archive_stale_gates(older_than_days=7.0, dry_run=False)
    assert applied["archived"] == 1
    assert workspace_db.get_run_state("stale-triage-001", research_dir=tmp_path) == "ARCHIVED"
    assert workspace_db.get_run_state("protected-describe-001", research_dir=tmp_path) == "GATE_DESCRIBE"


def test_osmosis_status_and_exact_100k_plan(tmp_path: Path) -> None:
    from research_app import osmosis

    rows = [
        # Non-Consultant alpha leaking points -> must be flagged & cleared with None
        {
            "alpha_id": "OLD_IQC1", "region": "USA", "delay": 1, "scope": "USA/D1",
            "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "type": "REGULAR",
            "is_consultant": False, "date_submitted": "2026-09-01T00:00:00-04:00",
            "osmosis_points": 10000, "sharpe": 2.5, "fitness": 2.0, "turnover": 0.10,
            "returns": 0.10, "margin_bps": 15.0, "net10_sharpe": 1.8,
            "ic_sharpe": 2.0, "ic_returns": 0.09, "ic_fitness": 1.7, "ic_retention": 0.80, "os_sharpe": 1.5,
        },
        # IC-collapse insider Consultant alpha currently holding points -> must be evicted
        {
            "alpha_id": "INS_COLL", "region": "USA", "delay": 1, "scope": "USA/D1",
            "universe": "TOP3000", "neutralization": "MARKET", "type": "REGULAR",
            "is_consultant": True, "date_submitted": "2026-12-20T00:00:00-05:00",
            "osmosis_points": 10000, "sharpe": 2.8, "fitness": 2.9, "turnover": 0.18,
            "returns": 0.12, "margin_bps": 22.0, "net10_sharpe": 1.9,
            "ic_sharpe": -0.05, "ic_returns": -0.01, "ic_fitness": -0.02, "ic_retention": -0.02, "os_sharpe": 0.1,
        },
    ]
    for i in range(12):
        rows.append({
            "alpha_id": f"CONS_U{i:02d}", "region": "USA", "delay": 1, "scope": "USA/D1",
            "universe": "TOP3000", "neutralization": "SUBINDUSTRY", "type": "REGULAR",
            "is_consultant": True, "date_submitted": "2026-12-18T00:00:00-05:00",
            "osmosis_points": 8000 if i < 10 else 0,
            "sharpe": 2.1 + 0.1 * i, "fitness": 2.0 + 0.1 * i, "turnover": 0.08 + 0.005 * i,
            "returns": 0.09 + 0.008 * i, "margin_bps": 18.0 + i, "net10_sharpe": 1.6 + 0.1 * i,
            "ic_sharpe": 1.9 + 0.1 * i, "ic_returns": 0.085 + 0.007 * i, "ic_fitness": 1.8,
            "ic_retention": 0.88, "os_sharpe": 1.7,
        })

    st = osmosis.summarize_osmosis_status(rows)
    assert st["cop_lock_ready"] is False
    assert len(st["non_consultant_funded"]) == 1

    plan = osmosis.build_osmosis_plan(rows, research_dir=tmp_path, max_per_scope=11)
    assert plan["eligible_scopes_planned"] == 1
    usa_plan = plan["scopes"][0]
    assert usa_plan["target_points"] == 100_000
    assert usa_plan["selected_count"] == 11
    selected_ids = {r["alpha_id"] for r in usa_plan["selected"]}
    assert "OLD_IQC1" not in selected_ids
    assert "INS_COLL" not in selected_ids
    clear_ids = {m["alpha_id"] for m in plan["mutations"] if m["action"] == "clear" and m["new_points"] is None}
    assert {"OLD_IQC1", "INS_COLL"} <= clear_ids


def test_triage_delta_v_book_promotion_and_concurrent_preflight(tmp_path: Path) -> None:
    from research_app import alphas as alphas_mod, state_machine

    (tmp_path / "pyramid-gaps-live.json").write_text(json.dumps({
        "source": "official_brain_api",
        "lit": {"GLB/D1/MODEL": 13},
        "two_of_three": {"EUR/D1/OTHER": 2},
        "one_of_three": {},
        "multipliers": {"EUR/D1/OTHER": 1.5, "GLB/D1/MODEL": 1.0},
    }), encoding="utf-8")
    consultant_scope.save_consultant_state(
        {"is_consultant": True, "date_started": "2026-11-17", "leaderboard": {"meanProdCorrelation": 0.6226}},
        research_dir=tmp_path,
    )
    book_marginal.clear_caches()

    # Provably dead candidate via SphericalProdModel lower bound >= 0.70
    dead_bm = book_marginal.score_postsim_candidate(
        {"region": "EUR", "category": "other", "S": 2.6, "F": 2.4, "M": 25.0, "TO": 10.0, "provably_dead": True},
        research_dir=tmp_path,
    )
    assert dead_bm["tier"] == "BOOK_DILUTIVE_OR_BLOCKED"

    # Triage promotion: arm_gap has slightly lower raw train_sharpe (2.25 vs 2.35)
    # but much stronger margin (28bp vs 6bp) and lower local_prod_est (0.45 vs 0.69)
    doc = {
        "run_id": "triage-dv-001",
        "arms": [
            {"label": "arm_crowded", "settings": {"region": "GLB", "delay": 1}},
            {"label": "arm_gap", "settings": {"region": "EUR", "delay": 1}},
        ],
        "rows": [
            {
                "label": "arm_crowded", "alpha_id": "CRWD001",
                "train_sharpe": 2.35, "train_fitness": 1.5, "train_turnover": 0.36, "train_margin": 0.0006,
                "local_corr": {"local_prod": {"available": True, "triangulated_prod": 0.69},
                               "local_self": {"available": True, "all_book_max": 0.66}},
            },
            {
                "label": "arm_gap", "alpha_id": "GAP0001",
                "train_sharpe": 2.25, "train_fitness": 2.2, "train_turnover": 0.11, "train_margin": 0.0028,
                "local_corr": {"local_prod": {"available": True, "triangulated_prod": 0.45},
                               "local_self": {"available": True, "all_book_max": 0.18}},
            },
        ],
    }
    picked = state_machine._select_triage_arms(doc, {"top": 1}, research_dir=tmp_path)
    assert len(picked) == 1
    assert picked[0]["label"] == "arm_gap"

    # Concurrent preflight test
    fake_alpha = {
        "id": "PF000001",
        "type": "REGULAR",
        "status": "UNSUBMITTED",
        "settings": {"region": "EUR", "delay": 1, "universe": "TOP2500"},
        "regular": {
            "code": "group_rank(-oth466_x, industry) - 0.5",
            "operatorCount": 2,
            "description": (
                "Idea:\n- Peer-relative valuation signal in European equities.\n\n"
                "Rationale for data used:\n- Uses single underutilized other466 fundamental dataset.\n\n"
                "Rationale for operators used:\n- Symmetric zero-centered group_rank(-x, industry) - 0.5."
            ),
        },
        "is": {
            "sharpe": 2.35,
            "fitness": 2.15,
            "turnover": 0.11,
            "margin": 0.0026,
            "investabilityConstrained": {"sharpe": 2.10},
            "checks": [
                {"name": "LOW_SHARPE", "result": "PASS", "value": 2.35, "limit": 1.58},
                {"name": "CLUSTER_TEST", "result": "WARNING", "expected_result": "FAIL", "value": 1.31, "limit": 1.58},
                {"name": "MATCHES_PYRAMID", "result": "PASS", "effective": 1, "pyramids": [{"name": "EUR/D1/OTHER"}]},
            ],
        },
    }
    fake_live_chk = {
        "checks": [
            {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.48, "limit": 0.70},
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.22, "limit": 0.70},
        ]
    }
    fake_sc = {"max": 0.22, "records": [["PEER01", "peer", None, None, None, 0.22, 2.0]]}

    with mock.patch.object(
        alphas_mod.ml,
        "run_concurrent_reads",
        return_value={"get": (fake_alpha, None), "check": (fake_live_chk, None), "sc": (fake_sc, None)},
    ), mock.patch.object(alphas_mod.ml, "fetch_daily_pnl", return_value={}):
        pf = alphas_mod._preflight_one_alpha(
            object(),
            "PF000001",
            research_dir=tmp_path,
            bm_ctx=book_marginal.load_book_context(tmp_path, include_pnl_panel=False),
            require_1pyr=True,
            require_description=True,
        )
    assert pf["verdict"] == "GO"
    assert pf["exit_code"] == 0
    assert pf["description_ready"] is True
    assert pf["pyramid"]["official_status"] == "GAP_2/3"
    assert pf["book_marginal"]["delta_v_book"] > 1.8


def test_phase1_preflight_scaling_and_archive_regressions(tmp_path: Path) -> None:
    import pytest
    from research_app import alphas as alphas_mod, app as app_mod, state_machine
    from research_app.runtime import CliError

    # 1. Sub-0.25bp train_margin (0.00002 = 0.2bp) must NOT double-scale to 2000bp BOOK_STAR,
    #    and low turnover (0.012 = 1.2%) must NOT double-scale to 120%.
    thin = book_marginal.score_postsim_candidate(
        {
            "region": "USA",
            "train_sharpe": 2.2,
            "train_fitness": 1.8,
            "train_turnover": 0.012,
            "train_margin": 0.00002,
        },
        research_dir=tmp_path,
    )
    assert thin["margin_be"] == pytest.approx(0.02)
    assert thin["components"]["osmosis_ic_gain"] == pytest.approx(0.14)
    assert thin["tier"] != "BOOK_STAR"

    # 2. Exact 0.0 prod_corr and 0.0 local_self_same_region must NOT be dropped by falsy `or`
    zero_corr = book_marginal.score_postsim_candidate(
        {
            "region": "USA",
            "sharpe": 2.0,
            "fitness": 1.8,
            "margin_bps": 22.0,
            "prod_corr": 0.0,
            "pred_prod": 0.69,
            "local_self_same_region": 0.0,
            "local_self_max": 0.75,
        },
        research_dir=tmp_path,
    )
    assert zero_corr["prod_est"] == 0.0
    assert zero_corr["max_peer_r"] == 0.0
    # Missing turnover must not receive the <=20% Osmosis bonus
    assert zero_corr["components"]["osmosis_ic_gain"] == 0.0
    with_to = book_marginal.score_postsim_candidate(
        {"region": "USA", "sharpe": 2.0, "fitness": 1.8, "margin_bps": 22.0, "turnover_pct": 12.0},
        research_dir=tmp_path,
    )
    assert with_to["components"]["osmosis_ic_gain"] == pytest.approx(0.14)

    # 3. Preflight self-correlation substitute bar uses 1.10x multiplier (not 0.10x),
    #    unscored self-correlation returns BLOCKED (exit 2), and app.main propagates non-zero exit_code.
    base_alpha = {
        "id": "PF000002",
        "type": "REGULAR",
        "status": "UNSUBMITTED",
        "settings": {"region": "USA", "delay": 1, "universe": "TOP3000"},
        "regular": {"code": "rank(close)", "operatorCount": 1, "description": ""},
        "is": {"sharpe": 2.05, "fitness": 1.6, "turnover": 0.15, "margin": 0.0020, "checks": []},
    }
    # Peer has Sharpe 2.00 -> 1.10x substitute requires 2.20 > 2.05 -> must be NO-GO (exit 1)!
    high_sc = {"max": 0.78, "records": [["PEER99", "peer", None, None, None, 0.78, 2.00]]}
    with mock.patch.object(
        alphas_mod.ml,
        "run_concurrent_reads",
        return_value={"get": (base_alpha, None), "check": ({"checks": []}, None), "sc": (high_sc, None)},
    ), mock.patch.object(alphas_mod.ml, "fetch_daily_pnl", return_value={}):
        pf_nogo = alphas_mod._preflight_one_alpha(
            object(),
            "PF000002",
            research_dir=tmp_path,
            bm_ctx=book_marginal.load_book_context(tmp_path, include_pnl_panel=False),
        )
    assert pf_nogo["verdict"] == "NO-GO"
    assert pf_nogo["exit_code"] == 1

    # Unscored self-corr (empty records, max=None) -> must be BLOCKED (exit 2), not GO!
    unscored_sc = {"max": None, "records": []}
    with mock.patch.object(
        alphas_mod.ml,
        "run_concurrent_reads",
        return_value={"get": (base_alpha, None), "check": ({"checks": []}, None), "sc": (unscored_sc, None)},
    ), mock.patch.object(alphas_mod.ml, "fetch_daily_pnl", return_value={}):
        pf_blocked = alphas_mod._preflight_one_alpha(
            object(),
            "PF000002",
            research_dir=tmp_path,
            bm_ctx=book_marginal.load_book_context(tmp_path, include_pnl_panel=False),
        )
    assert pf_blocked["verdict"] == "BLOCKED"
    assert pf_blocked["exit_code"] == 2

    # app.main propagates non-zero data["exit_code"] while writing valid JSON envelope
    with mock.patch.object(alphas_mod, "with_session", side_effect=lambda _a, fn: fn(object())), \
            mock.patch.object(alphas_mod, "_preflight_one_alpha", return_value=pf_nogo):
        rc = app_mod.main(["--quiet", "--research-dir", str(tmp_path), "alpha", "preflight", "PF000002"])
    assert rc == 1

    # 4. GATE_CANCELLATION_UNVERIFIED is protected from bulk stale-gate archiving
    engine = state_machine.StateMachineEngine(tmp_path)
    unverified_doc = {
        "version": 4,
        "run_id": "cancel-unverified-001",
        "name": "cancel_unverified",
        "track": "REGULAR",
        "state": "GATE_CANCELLATION_UNVERIFIED",
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:00:00+00:00",
        "arms": [],
        "records": [],
        "rows": [],
    }
    workspace_db.upsert_run(unverified_doc, research_dir=tmp_path)
    res = engine.archive_stale_gates(older_than_days=1.0, dry_run=False)
    assert "cancel-unverified-001" not in res["sample_run_ids"]
    assert workspace_db.get_run_state("cancel-unverified-001", research_dir=tmp_path) == "GATE_CANCELLATION_UNVERIFIED"
    with pytest.raises(CliError):
        engine.archive_stale_gates(older_than_days=1.0, states=["GATE_CANCELLATION_UNVERIFIED"])
