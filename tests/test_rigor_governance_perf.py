"""End-to-end regression tests for statistical rigor (PSR/DSR/LOYO), behavioral guardrails,
Kanban WIP governance, submodular shelf scheduling, zero-dict PnL matrices, incremental
byte-offset prior ingestion, and AST/ledger normalization."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
import math
from pathlib import Path

import numpy as np
import pytest

import correlation
import expression_lint
import field_contract
import pnl_panel
import pnl_store
import workspace_db
from research_app import (
    buffer_cmd,
    ledger,
    ledger_ask,
    ledger_reports,
    pnl_snapshot,
    presim_gate,
    state_machine,
    stats,
    submission_planner,
)
from research_app.runtime import CliError
from tools import _prior_catalog, _prior_common, prior_ranker


def _trading_days(start_year: int, count: int) -> list[str]:
    base = date(start_year, 1, 2)
    out: list[str] = []
    cur = base
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# Batch 1: Statistical Rigor (N_eff, PSR, DSR, LOYO, Tail Concentration)
# ---------------------------------------------------------------------------


def test_effective_trial_count_participation_ratio_bounds() -> None:
    ident = np.eye(6, dtype=np.float64)
    assert stats.effective_trial_count(ident) == pytest.approx(6.0)

    ones = np.ones((6, 6), dtype=np.float64)
    assert stats.effective_trial_count(ones) == pytest.approx(1.0)

    block = np.array(
        [
            [1.0, 0.9, 0.0, 0.0],
            [0.9, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.9],
            [0.0, 0.0, 0.9, 1.0],
        ],
        dtype=np.float64,
    )
    n_eff = stats.effective_trial_count(block)
    assert 2.0 < n_eff < 2.5


def test_series_rigor_stats_dsr_autocorr_spike_and_loyo() -> None:
    rng = np.random.default_rng(42)
    days = _trading_days(2019, 4 * 252)

    steady_vals = 0.0018 + 0.01 * rng.standard_normal(len(days))
    steady = dict(zip(days, steady_vals.tolist()))
    r_single = stats.series_rigor_stats(steady, n_eff=1.0)
    r_multi = stats.series_rigor_stats(steady, n_eff=40.0)
    assert r_single["available"] is True
    assert r_single["psr"] > 0.95
    assert r_multi["dsr"] < r_single["dsr"]
    assert r_single["top5_day_share"] < 0.25
    assert r_single["loyo_retention"] > 0.75

    # Positive AR(1) autocorrelation shrinks T_eff below n_days
    ar_vals = np.zeros(len(days), dtype=np.float64)
    eps = rng.standard_normal(len(days))
    for i in range(1, len(days)):
        ar_vals[i] = 0.70 * ar_vals[i - 1] + 0.01 * eps[i] + 0.0005
    r_ar = stats.series_rigor_stats(dict(zip(days, ar_vals.tolist())), n_eff=5.0)
    assert r_ar["lag1_autocorr"] > 0.50
    assert r_ar["t_eff"] < 0.45 * r_ar["n_days"]

    # 3-day spike concentration triggers high top5_day_share and low LOYO retention
    spiky_vals = -0.0001 + 0.002 * rng.standard_normal(len(days))
    spiky_vals[10] = 0.45
    spiky_vals[11] = 0.40
    spiky_vals[12] = 0.35
    r_spike = stats.series_rigor_stats(dict(zip(days, spiky_vals.tolist())), n_eff=10.0)
    assert r_spike["top5_day_share"] > 0.55
    assert r_spike["loyo_retention"] < 0.40


def test_wave_l2_auto_approve_holds_fragile_spike_at_gate(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    days = _trading_days(2019, 5 * 262)

    steady = {d: float(0.0022 + 0.01 * rng.standard_normal()) for d in days}
    # Passes yearly positive Sharpe in every year, but 1 year has an extreme 2-day jackpot (>55% of 4y PnL)
    fragile = {d: float(0.0004 + 0.0015 * ((i % 5) - 2)) for i, d in enumerate(days)}
    fragile[days[300]] = 0.55
    fragile[days[301]] = 0.50

    pnl_store.write_pnl_many(
        tmp_path / "pnl",
        [("A_STEADY", steady, {"complete": True}), ("A_SPIKE", fragile, {"complete": True})],
    )
    engine = state_machine.StateMachineEngine(tmp_path)
    res = engine.promote_wave_candidates(
        {
            "name": "rigor-wave",
            "auto_approve_full": True,
            "wave_trial_count": 16,
            "candidates": [
                {
                    "alpha_id": "A_STEADY",
                    "label": "steady_arm",
                    "expression": "rank(close)",
                    "train_sharpe": 2.4,
                    "train_fitness": 1.6,
                    "train_start": "2019-01-02",
                    "test_start": "2023-01-01",
                },
                {
                    "alpha_id": "A_SPIKE",
                    "label": "spike_arm",
                    "expression": "rank(volume)",
                    "train_sharpe": 2.1,
                    "train_fitness": 1.4,
                    "train_start": "2019-01-02",
                    "test_start": "2023-01-01",
                },
            ],
        }
    )
    by_lbl = {r["label"]: r for r in res["runs"]}
    assert by_lbl["steady_arm"]["state"] == "AUTO_FULL_VALIDATE"
    assert by_lbl["steady_arm"]["selection_frozen"] is True

    assert by_lbl["spike_arm"]["state"] == "GATE_APPROVE_FULL"
    assert by_lbl["spike_arm"]["selection_frozen"] is False
    assert any("top5_day_share" in msg for msg in by_lbl["spike_arm"].get("rigor_hold_reasons", []))


# ---------------------------------------------------------------------------
# Batch 1: Behavioral Finance Regime Lint & Sunk-Cost / Occam Guardrails
# ---------------------------------------------------------------------------


def test_behavioral_finance_regime_contract_and_physics_lint() -> None:
    import physics_lint

    c_analyst = field_contract.audit_field({"id": "anl4_eps_revision", "dataset": "analyst4", "category": "analyst"})
    assert c_analyst["attributes"]["behavioral_regime"]["value"] == "underreaction_drift"

    c_imb = field_contract.audit_field({"id": "imb_order_flow", "dataset": "imbalance2", "category": "imbalance"})
    assert c_imb["attributes"]["behavioral_regime"]["value"] == "overreaction_liquidity"

    fmeta = physics_lint.build_field_physics_map(
        [
            {"id": "anl4_eps_revision", "dataset": "analyst4", "category": "analyst", "type": "MATRIX"},
            {"id": "imb_order_flow", "dataset": "imbalance2", "category": "imbalance", "type": "MATRIX"},
        ]
    )
    cat = expression_lint.prepare_catalog(field_meta=fmeta)
    rep_rev = expression_lint.lint_expression("-ts_delta(anl4_eps_revision, 3)", catalog=cat)
    warn_codes_rev = {w["code"] for w in rep_rev["warnings"]}
    assert "behavioral_underreaction_short_reversal" in warn_codes_rev

    rep_over = expression_lint.lint_expression("ts_mean(imb_order_flow, 252)", catalog=cat)
    warn_codes_over = {w["code"] for w in rep_over["warnings"]}
    assert "behavioral_overreaction_excess_horizon" in warn_codes_over


def test_sunk_cost_diminishing_returns_cooling_and_occam_baseline(tmp_path: Path) -> None:
    reg_path = tmp_path / "alpha-registry.jsonl"
    rows = []
    # 12 stagnant failed tweaks on the exact same (USA, fnd6, rank(ts_delta(F, L))) cell
    for i in range(12):
        sh = 0.80 + (0.01 if i < 6 else 0.015)
        rows.append(
            {
                "key": f"T{i}",
                "alpha_id": f"T{i}",
                "status": "UNSUBMITTED",
                "verdict": "rejected",
                "expression": f"rank(ts_delta(fnd6_ebitda, {20 + i}))",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
                "metrics": {"sharpe": sh, "fitness": 0.4},
                "recorded_at": f"2026-11-{i + 1:02d}T00:00:00Z",
            }
        )
    reg_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    engine = state_machine.StateMachineEngine(tmp_path)
    stagnant_spec = {
        "name": "tweak-13",
        "design": "explore",
        "idea": "13th window tweak on stagnant cell",
        "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
        "arms": [{"label": "a1", "expression": "rank(ts_delta(fnd6_ebitda, 45))"}],
    }
    with pytest.raises(CliError) as exc_info:
        engine.propose(stagnant_spec)
    assert "diminishing_returns_cooling" in str(exc_info.value)

    # Intentional override with ignore_beliefs=True succeeds
    override_view = engine.propose({**stagnant_spec, "name": "tweak-override", "ignore_beliefs": True})
    assert override_view["state"] == "AUTO_PREFLIGHT"

    # Occam simplicity baseline warning on an untested field with >=6 ops and no <=3-op baseline
    complex_doc = {
        "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
        "arms": [
            {
                "label": "heavy_untested",
                "expression": (
                    "group_rank(signed_power(ts_zscore(ts_decay_linear(rank(winsorize(snt21_buzz, std=4)), 20), 60), 1.5), industry)"
                ),
            }
        ],
    }
    rep_no_base = presim_gate.gate_and_rank_document(complex_doc, research_dir=tmp_path, rank_by_prior=False)
    all_warn_codes = {
        w["code"]
        for item in rep_no_base["warnings"]
        for w in item.get("warnings", [])
    }
    assert "complexity_without_simple_baseline" in all_warn_codes

    # Adding a <=3-op simple baseline peer for snt21_buzz clears the Occam warning
    with_base_doc = {
        "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
        "arms": [
            {"label": "simple_base", "expression": "group_rank(snt21_buzz, industry)"},
            *complex_doc["arms"],
        ],
    }
    rep_with_base = presim_gate.gate_and_rank_document(with_base_doc, research_dir=tmp_path, rank_by_prior=False)
    peer_warn_codes = {
        w["code"]
        for item in rep_with_base["warnings"]
        for w in item.get("warnings", [])
    }
    assert "complexity_without_simple_baseline" not in peer_warn_codes


# ---------------------------------------------------------------------------
# Batch 2: Kanban WIP Backpressure, Submodular Pyramid Unlock & Stale-Shelf Eviction
# ---------------------------------------------------------------------------


def test_kanban_max_pending_gates_wip_limit(tmp_path: Path) -> None:
    engine = state_machine.StateMachineEngine(tmp_path)
    engine.update_config({"max_pending_gates": 2})

    for idx in range(2):
        workspace_db.upsert_run(
            {
                "run_id": f"gate_run_{idx}",
                "name": f"gate_run_{idx}",
                "state": "GATE_TRIAGE",
                "updated_at": "2026-12-01T00:00:00Z",
            },
            research_dir=tmp_path,
        )

    spec = {
        "name": "blocked-by-wip",
        "design": "explore",
        "idea": "Should pause until inbox WIP clears",
        "arms": [{"label": "a1", "expression": "rank(close)"}],
    }
    with pytest.raises(CliError) as exc_info:
        engine.propose(spec)
    assert exc_info.value.code == "RESOURCE_EXHAUSTED"
    assert exc_info.value.details["max_pending_gates"] == 2

    promo = engine.promote_wave_candidates(
        {
            "name": "wip-wave",
            "candidates": [
                {"alpha_id": "W1", "label": "w1", "expression": "rank(open)", "train_sharpe": 1.8}
            ],
        }
    )
    assert promo["promoted_count"] == 0
    assert promo["wip_deferred_count"] == 1


def test_submodular_pyramid_step_unlock_and_daily_quota() -> None:
    # Two orthogonal candidates in the SAME GAP_2/3 pyramid (USA/D1/ANALYST) vs one in a SECOND GAP_2/3 pyramid
    days = _trading_days(2021, 200)
    rng = np.random.default_rng(99)
    series_map = {
        "P1_A": dict(zip(days, rng.standard_normal(len(days)).tolist())),
        "P1_B": dict(zip(days, rng.standard_normal(len(days)).tolist())),
        "P2_A": dict(zip(days, rng.standard_normal(len(days)).tolist())),
    }
    weights = {"P1_A": 2.20, "P1_B": 2.10, "P2_A": 1.85}
    meta = {
        "P1_A": {"pyramid": "USA/D1/ANALYST", "pyramid_initial_count": 2},
        "P1_B": {"pyramid": "USA/D1/ANALYST", "pyramid_initial_count": 2},
        "P2_A": {"pyramid": "USA/D1/SENTIMENT", "pyramid_initial_count": 2},
    }
    planned = submission_planner.plan_from_pnl(
        weights,
        series_map,
        max_correlation=0.70,
        weight_basis="delta_v_book",
        candidate_meta=meta,
        daily_quota=2,
    )
    # Step 1 picks P1_A (2.20), lighting USA/D1/ANALYST (2 -> 3).
    # Step 2 drops P1_B's one-time +0.65 unlock bonus (~1.45), so P2_A (~1.85) wins to unlock USA/D1/SENTIMENT!
    assert planned["order"] == ["P1_A", "P2_A"]
    assert planned["quota_deferred"] == ["P1_B"]
    assert planned["schedule"][0]["pyramid_count_after"] == 3
    assert planned["schedule"][1]["id"] == "P2_A"
    assert planned["schedule"][1]["pyramid_count_after"] == 3


def test_stale_shelf_active_book_collision_detection_and_eviction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    days = _trading_days(2020, 260)
    rng = np.random.default_rng(123)
    base_vec = rng.standard_normal(len(days))
    orth_vec = rng.standard_normal(len(days))

    base_ser = dict(zip(days, base_vec.tolist()))
    collide_ser = dict(zip(days, (0.92 * base_vec + 0.08 * orth_vec).tolist()))
    clean_ser = dict(zip(days, orth_vec.tolist()))

    pnl_store.write_pnl_many(
        tmp_path / "pnl",
        [
            ("BOOK_NEW", base_ser, {"complete": True}),
            ("SHELF_COLLIDE", collide_ser, {"complete": True}),
            ("SHELF_CLEAN", clean_ser, {"complete": True}),
        ],
    )
    reg_path = tmp_path / "alpha-registry.jsonl"
    reg_rows = [
        {
            "key": "BOOK_NEW",
            "alpha_id": "BOOK_NEW",
            "status": "ACTIVE",
            "expression": "rank(close)",
            "out_of_sample": {"test": {"startDate": "2023-01-01"}},
        },
        {
            "key": "SHELF_COLLIDE",
            "alpha_id": "SHELF_COLLIDE",
            "status": "UNSUBMITTED",
            "expression": "rank(vwap)",
            "out_of_sample": {"test": {"startDate": "2023-01-01"}},
        },
        {
            "key": "SHELF_CLEAN",
            "alpha_id": "SHELF_CLEAN",
            "status": "UNSUBMITTED",
            "expression": "rank(volume)",
            "out_of_sample": {"test": {"startDate": "2023-01-01"}},
        },
    ]
    reg_path.write_text("".join(json.dumps(r) + "\n" for r in reg_rows), encoding="utf-8")

    shelf_path = tmp_path / "submit-buffer.jsonl"
    buffer_cmd._append_batch(
        shelf_path,
        [
            {
                "event": "shelved",
                "alpha_id": "SHELF_COLLIDE",
                "train": {"sharpe": 2.4, "fitness": 1.8},
                "self_correlation": 0.32,
                "book_size": 0,
                "eligible": True,
                "at": "2026-11-01T00:00:00Z",
            },
            {
                "event": "shelved",
                "alpha_id": "SHELF_CLEAN",
                "train": {"sharpe": 1.9, "fitness": 1.5},
                "self_correlation": 0.25,
                "book_size": 0,
                "eligible": True,
                "at": "2026-11-01T00:00:00Z",
            },
        ],
    )

    args = argparse.Namespace(
        buffer=str(shelf_path),
        registry=str(reg_path),
        research_dir=str(tmp_path),
        max_correlation=0.70,
        weight_basis="train_sharpe",
        daily_quota=None,
    )
    listed = buffer_cmd.cmd_buffer_list(args, None)
    rows_by_id = {r["alpha_id"]: r for r in listed["rows"]}
    assert rows_by_id["SHELF_COLLIDE"]["stale_collision"] is True
    assert rows_by_id["SHELF_COLLIDE"]["eligible"] is False
    assert rows_by_id["SHELF_COLLIDE"]["eligibility"] == "stale_collision"
    assert rows_by_id["SHELF_COLLIDE"]["stale_collision_with"] == "BOOK_NEW"

    assert rows_by_id["SHELF_CLEAN"]["stale_collision"] is False
    plan = listed["submission_plan"]
    assert plan["selected"] == ["SHELF_CLEAN"]
    assert [e["id"] for e in plan["evicted_stale_collisions"]] == ["SHELF_COLLIDE"]


# ---------------------------------------------------------------------------
# Batch 3: Zero-Dict Arrow/Polars Matrix Fast Path & Incremental Prior Watermark
# ---------------------------------------------------------------------------


def test_zero_dict_panel_matrix_matches_reference_book_panel(tmp_path: Path) -> None:
    days = _trading_days(2021, 120)
    rng = np.random.default_rng(2026)
    s1 = {d: float(rng.standard_normal()) for d in days[:100]}
    s2 = {d: float(rng.standard_normal()) for d in days[20:]}
    s_short = {d: 0.01 for d in days[:10]}

    pdir = tmp_path / "pnl"
    pnl_store.write_pnl_many(
        pdir,
        [("A1", s1, {"complete": True}), ("A2", s2, {"complete": True}), ("SHORT", s_short, {"complete": True})],
    )

    fast_panel = pnl_snapshot.load_book_panel_fast(
        pdir,
        ["A2", "A1", "SHORT"],
        end_day=days[110],
        min_days=30,
        compute_common=True,
        compute_standardized=True,
    )
    assert fast_panel is not None
    assert fast_panel.book_ids == ["A2", "A1"]

    ref_map = pnl_snapshot.load_series_map(pdir, ["A2", "A1"], end_day=days[110])
    ref_panel = pnl_panel.build_book_panel(
        ["A2", "A1"],
        ref_map,
        compute_common=True,
        compute_standardized=True,
    )
    assert fast_panel.dates == ref_panel.dates
    assert fast_panel.common_dates == ref_panel.common_dates
    np.testing.assert_allclose(fast_panel.raw, ref_panel.raw, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fast_panel.sharpes, ref_panel.sharpes, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fast_panel.port_vol, ref_panel.port_vol, rtol=1e-12, atol=1e-12)

    # Uncommitted legacy <id>.json triggers seamless fallback
    s3 = {d: float(rng.standard_normal()) for d in days[:95]}
    (pdir / "LEGACY_JSON.json").write_text(json.dumps(s3), encoding="utf-8")
    mixed_panel = pnl_snapshot.load_book_panel_fast(pdir, ["A1", "LEGACY_JSON"], min_days=30)
    assert mixed_panel is not None
    assert mixed_panel.book_ids == ["A1", "LEGACY_JSON"]


def test_incremental_byte_offset_prior_history_ingestion(tmp_path: Path) -> None:
    reg_path = tmp_path / "alpha-registry.jsonl"
    initial_rows = [
        {
            "alpha_id": "INC1",
            "status": "UNSUBMITTED",
            "expression": "group_rank(ts_mean(fnd6_ebitda, 20), industry)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "INDUSTRY"},
            "metrics": {"sharpe": 1.45, "fitness": 1.05, "turnover": 0.12, "margin": 0.0018},
            "recorded_at": "2026-11-01T00:00:00Z",
        },
        {
            "alpha_id": "INC2",
            "status": "UNSUBMITTED",
            "expression": "rank(close / ts_delay(close, 5))",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"},
            "metrics": {"sharpe": 0.90, "fitness": 0.60, "turnover": 0.35, "margin": 0.0008},
            "recorded_at": "2026-11-02T00:00:00Z",
        },
    ]
    reg_path.write_text("".join(json.dumps(r) + "\n" for r in initial_rows), encoding="utf-8")

    df0, st0 = prior_ranker.sync_history_parquet(tmp_path, verbose=False)
    assert len(df0) == 2

    # 1) Zero-change incremental check short-circuits with 0 dirty alpha_ids
    df_noop, st_noop = prior_ranker.sync_history_parquet(tmp_path, verbose=False)
    assert st_noop["incremental"] is True
    assert st_noop["dirty_alpha_ids"] == 0
    assert len(df_noop) == 2

    # 2) Append an update to INC1 (live PROD check + ACTIVE) and a brand-new INC3
    appended = [
        {
            "alpha_id": "INC1",
            "status": "ACTIVE",
            "expression": "group_rank(ts_mean(fnd6_ebitda, 20), industry)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "INDUSTRY"},
            "metrics": {"sharpe": 1.45, "fitness": 1.05, "turnover": 0.12, "margin": 0.0018},
            "checks": {"PROD_CORRELATION": {"value": 0.48, "result": "PASS"}},
            "recorded_at": "2026-11-03T00:00:00Z",
        },
        {
            "alpha_id": "INC3",
            "status": "UNSUBMITTED",
            "expression": "group_rank(snt21_buzz, sector)",
            "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "neutralization": "SECTOR"},
            "metrics": {"sharpe": 1.72, "fitness": 1.25, "turnover": 0.15, "margin": 0.0022},
            "recorded_at": "2026-11-04T00:00:00Z",
        },
    ]
    with open(reg_path, "a", encoding="utf-8") as fh:
        for r in appended:
            fh.write(json.dumps(r) + "\n")

    df_inc, st_inc = prior_ranker.sync_history_parquet(tmp_path, verbose=False)
    assert st_inc["incremental"] is True
    assert st_inc["dirty_alpha_ids"] == 2
    assert st_inc["appended_registry_lines"] == 2

    df_full, _ = _prior_catalog.ingest_all_history(tmp_path, verbose=False)
    assert df_inc.sort("alpha_id").to_dicts() == df_full.sort("alpha_id").to_dicts()

    # 3) Truncating/rewriting the registry triggers safe full-scan fallback
    reg_path.write_text(json.dumps(initial_rows[0]) + "\n", encoding="utf-8")
    df_rewritten, st_rewritten = prior_ranker.sync_history_parquet(tmp_path, verbose=False)
    assert st_rewritten.get("incremental") is False
    assert len(df_rewritten) == 1


# ---------------------------------------------------------------------------
# Batch 4: Unified AST Parser, Correlation Consolidation & Ledger Split
# ---------------------------------------------------------------------------


def test_unified_ast_parse_fastexpr_and_ledger_split_invariants() -> None:
    expr = (
        "base = ts_backfill(fnd6_ebitda, 60); "
        "sig = winsorize(base, std=4.0); "
        "sig > 0 ? group_rank(sig, industry) : -group_rank(sig, sector)"
    )
    parsed = _prior_common.parse_fastexpr(expr)
    # Local vars (`base`, `sig`) and kwargs (`std`) are excluded; `industry`/`sector` are aux fields
    assert parsed["fields"] == ["fnd6_ebitda"]
    assert set(parsed["aux_fields"]) == {"industry", "sector"}
    assert parsed["has_ts_backfill"] == 1
    assert parsed["has_winsorize"] == 1
    assert parsed["has_if_else"] == 1
    # Ternary counts 2 ops and ts_backfill is exempt (total - 1 == charged)
    assert parsed["n_ops"] - parsed["n_charged_ops"] == 1

    # Malformed historical expression falls back cleanly without raising
    malformed = _prior_common.parse_fastexpr("group_rank(ts_mean(fnd6_ebitda, 20, industry")
    assert "fnd6_ebitda" in malformed["fields"]

    # Consolidated correlation.unit_correlation_rows matches stats.unit_correlation_rows
    mat = [[float((i * 7 + j) % 13) for j in range(30)] for i in range(3)]
    u1 = correlation.unit_correlation_rows(mat, min_points=20)
    u2 = stats.unit_correlation_rows(mat)
    assert u1 is not None and u2 is not None
    np.testing.assert_allclose(u1, u2, rtol=1e-13, atol=1e-13)
    assert math.isclose(float(np.dot(u1[0], u1[0])), 1.0, rel_tol=1e-12)

    # Ledger module split invariant
    ledger_lines = len(Path(ledger.__file__).read_text(encoding="utf-8").splitlines())
    assert ledger_lines < 900
    assert ledger.cmd_ask is ledger_ask.cmd_ask
    assert ledger.cmd_ledger_stability is ledger_reports.cmd_ledger_stability


# ---------------------------------------------------------------------------
# Batch 5: Red-Team Boundary & Race Regressions
# ---------------------------------------------------------------------------


def test_unprefixed_sunk_cost_cooling_does_not_leak_across_datasets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reg_path = tmp_path / "alpha-registry.jsonl"
    rows = [
        {
            "key": f"U{i}",
            "alpha_id": f"U{i}",
            "status": "UNSUBMITTED",
            "verdict": "rejected",
            "expression": f"group_rank(ts_mean(custom_unprefixed_a, {15 + i}), industry)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
            "metrics": {"sharpe": 0.60 + (0.01 if i < 6 else 0.012), "fitness": 0.3},
        }
        for i in range(12)
    ]
    reg_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    engine = state_machine.StateMachineEngine(tmp_path)
    # 1) Same unprefixed field + same skeleton is blocked
    with pytest.raises(CliError) as exc_info:
        engine.propose(
            {
                "name": "same-unprefixed",
                "design": "explore",
                "idea": "13th tweak on custom_unprefixed_a",
                "arms": [{"label": "a1", "expression": "group_rank(ts_mean(custom_unprefixed_a, 40), industry)"}],
            }
        )
    assert "diminishing_returns_cooling" in str(exc_info.value)

    # 2) Different unprefixed field AND brand-new prefixed dataset sharing the same skeleton are NOT blocked!
    ok_other = engine.propose(
        {
            "name": "different-datasets-same-skeleton",
            "design": "explore",
            "idea": "Orthogonal datasets sharing a standard group_rank(ts_mean(...)) skeleton",
            "respect_leases": True,
            "lease_owner": "scout-1",
            "arms": [
                {"label": "unpref_b", "expression": "group_rank(ts_mean(custom_unprefixed_b, 40), industry)"},
                {"label": "pref_snt", "expression": "group_rank(ts_mean(snt21_buzz, 40), industry)"},
            ],
        }
    )
    assert ok_other["state"] == "AUTO_PREFLIGHT"
    # Verify epistemic/lease spec keys did not trigger spurious "ignoring unknown key(s)" stderr warnings
    captured = capsys.readouterr()
    assert "ignoring unknown key" not in captured.err


def test_submodular_empty_book_no_supermodular_jump_and_partial_date_scaling() -> None:
    days_full = _trading_days(2020, 260)
    days_sub = days_full[60:]  # partial date coverage
    rng = np.random.default_rng(2026)

    v1 = 0.0018 + 0.01 * rng.standard_normal(len(days_sub))
    v2_orth = 0.0016 + 0.01 * rng.standard_normal(len(days_full))
    v3_collinear = 0.65 * np.pad(v1, (60, 0)) + 0.35 * (0.0016 + 0.01 * rng.standard_normal(len(days_full)))

    series_map = {
        "C_FIRST": dict(zip(days_sub, v1.tolist())),
        "C_ORTH": dict(zip(days_full, v2_orth.tolist())),
        "C_COLL": dict(zip(days_full, v3_collinear.tolist())),
    }
    weights = {"C_FIRST": 2.10, "C_ORTH": 1.85, "C_COLL": 1.86}
    seq = submission_planner.sequence_submodular(
        ["C_FIRST", "C_COLL", "C_ORTH"],
        weights=weights,
        series_map=series_map,
        book_panel=None,
    )
    # Step 1 picks C_FIRST with marginal_gain == static_weight (no phantom supermodular jump at step 2!)
    assert seq["schedule"][0]["id"] == "C_FIRST"
    assert seq["schedule"][0]["marginal_gain"] == pytest.approx(2.10, abs=1e-4)
    # Step 2 penalizes C_COLL for positive overlap with C_FIRST so orthogonal C_ORTH wins cleanly,
    # and every step's marginal_gain stays <= static_weight (true diminishing returns).
    assert seq["order"][1] == "C_ORTH"
    for row in seq["schedule"]:
        assert row["marginal_gain"] <= row["static_weight"] + 1e-6


def test_incremental_prior_partial_line_and_quick_to_full_upgrade(tmp_path: Path) -> None:
    reg_path = tmp_path / "alpha-registry.jsonl"
    # Initial QUICK record without failing_checks + check sidecar creating an "OTHER"-region stub
    chk_path = tmp_path / "init_check.json"
    chk_path.write_text(
        json.dumps({"alpha_id": "STUB1", "checks": {"PROD_CORRELATION": {"value": 0.41, "result": "PASS"}}}),
        encoding="utf-8",
    )
    quick_row = {
        "alpha_id": "UPG1",
        "status": "UNSUBMITTED",
        "expression": "rank(fnd6_ebitda)",
        "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "testPeriod": "P1Y0M"},
        "metrics": {"sharpe": 1.25, "fitness": 0.85, "turnover": 0.20, "margin": 0.0012},
    }
    reg_path.write_text(json.dumps(quick_row) + "\n", encoding="utf-8")

    df0, _ = prior_ranker.sync_history_parquet(tmp_path, verbose=False)
    by_id0 = {r["alpha_id"]: r for r in df0.to_dicts()}
    assert by_id0["UPG1"]["mode"] == "QUICK"
    assert by_id0["UPG1"]["nfail"] == -1
    assert by_id0["STUB1"]["region"] == "OTHER"

    # Append FULL upgrade for UPG1 (with failing_checks=[] -> nfail=0), concrete region for STUB1,
    # AND an in-flight half-written JSON line lacking a trailing newline!
    full_upg = {
        "alpha_id": "UPG1",
        "status": "ACTIVE",
        "expression": "rank(fnd6_ebitda)",
        "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "testPeriod": "P0Y0M"},
        "metrics": {"sharpe": 1.92, "fitness": 1.48, "turnover": 0.16, "margin": 0.0021},
        "failing_checks": [],
    }
    stub_fill = {
        "alpha_id": "STUB1",
        "status": "UNSUBMITTED",
        "expression": "group_rank(anl4_eps, industry)",
        "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "neutralization": "INDUSTRY"},
        "metrics": {"sharpe": 1.65, "fitness": 1.15},
        "failing_checks": ["LOW_2Y_SHARPE"],
    }
    partial_prefix = '{"alpha_id": "INFLIGHT", "status": "UNSUBMITTED", "expression": "rank(close)"'
    with open(reg_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(full_upg) + "\n")
        fh.write(json.dumps(stub_fill) + "\n")
        fh.write(partial_prefix)

    df1, st1 = prior_ranker.sync_history_parquet(tmp_path, verbose=False)
    assert st1["incremental"] is True
    by_id1 = {r["alpha_id"]: r for r in df1.to_dicts()}
    assert "INFLIGHT" not in by_id1
    assert by_id1["UPG1"]["mode"] == "FULL"
    assert by_id1["UPG1"]["sharpe"] == pytest.approx(1.92)
    assert by_id1["UPG1"]["fitness"] == pytest.approx(1.48)
    assert by_id1["UPG1"]["nfail"] == 0
    assert by_id1["STUB1"]["region"] == "EUR"
    assert by_id1["STUB1"]["neutralization"] == "INDUSTRY"
    assert by_id1["STUB1"]["nfail"] == 1

    # Flush the rest of the in-flight trailing line + newline; next incremental sync picks it up cleanly!
    with open(reg_path, "a", encoding="utf-8") as fh:
        fh.write(', "settings": {"region": "USA"}, "metrics": {"sharpe": 1.55, "fitness": 1.05}}\n')

    df2, st2 = prior_ranker.sync_history_parquet(tmp_path, verbose=False)
    assert st2["incremental"] is True
    by_id2 = {r["alpha_id"]: r for r in df2.to_dicts()}
    assert "INFLIGHT" in by_id2
    assert by_id2["INFLIGHT"]["sharpe"] == pytest.approx(1.55)

    df_full, _ = _prior_catalog.ingest_all_history(tmp_path, verbose=False)
    assert df2.sort("alpha_id").to_dicts() == df_full.sort("alpha_id").to_dicts()


def test_panel_matrix_isolates_corrupt_delta_shard(tmp_path: Path) -> None:
    pnl_dir = tmp_path / "pnl"
    days = _trading_days(2021, 150)
    pnl_store.write_pnl(pnl_dir, "GOOD_A", {d: 0.01 for d in days}, {"complete": True})
    pnl_store.write_pnl(pnl_dir, "BAD_B", {d: 0.02 for d in days}, {"complete": True})

    # Corrupt BAD_B's delta parquet file while leaving GOOD_A's shard intact
    deltas = sorted((pnl_dir / "deltas").glob("*.parquet"))
    assert len(deltas) == 2
    deltas[-1].write_bytes(b"NOT_A_PARQUET_FILE")

    valid_ids, _loaded_dates, raw, mask, declared = pnl_store.read_committed_panel_matrix(
        pnl_dir, ["GOOD_A", "BAD_B"], min_days=100
    )
    assert declared == {"GOOD_A", "BAD_B"}
    assert len(valid_ids) == 1
    assert raw.shape == (150, 1)
    assert bool(mask.all()) is True

