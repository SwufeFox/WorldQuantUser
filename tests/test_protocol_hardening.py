"""End-to-end offline tests for v4 protocol hardening:
1. Modular `db/` store + SQLite `beliefs` (with `reopen_when`) & TTL `scope_leases`.
2. Track-Aware Physics Lint IR (`--track pyramid | pp | osmosis | super` & cadence x window).
3. Unified Wave x Daemon weighted Slot Broker, L1 Train-only masking, and L2 promotion funnel.
4. SuperAlpha projected crowding- and turnover-constrained combo solver.
5. Zero-network offline Gate Replay Benchmark (`ledger benchmark --replay-gates`).
"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json

import numpy as np

import expression_lint
import mechanism_identity
import physics_lint
import pnl_store
import simulation_slots
import workspace_db
from research_app import app, benchmark, crowd_proxy, fast_wave, presim_gate, state_machine, superalpha


def _invoke(*argv: str) -> tuple[int, dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = app.main(list(argv))
    return code, json.loads(buf.getvalue())


def test_epistemic_beliefs_compile_time_block_reopen_and_scope_leases(tmp_path):
    rdir = tmp_path / "ws"
    rdir.mkdir()

    # Open a Labs ticket to bind as a machine-verifiable reopen_when trigger
    tid = "labs-test-0001"
    workspace_db.insert_labs_ticket(
        {
            "ticket_id": tid,
            "status": "OPEN",
            "trigger_rule": "distribution",
            "region": "EUR",
            "universe": "TOP2500",
            "delay": 1,
            "dataset": "fundamental6",
            "fields": ["fnd6_a", "fnd6_b"],
            "questions": ["Check quarterly sparsity and extreme-tail jump rate"],
            "expected_metrics": ["coverage_by_year", "q99_jump_ratio"],
            "branches": [{"condition": "coverage >= 0.85", "action": "reopen"}],
            "notebook_snippet": "# labs",
            "source_run_id": None,
            "resolution": None,
            "selected_branch": None,
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
            "resolved_at": None,
        },
        research_dir=rdir,
    )

    # Record a falsified belief on skeleton `group_rank(-X, industry)` in dataset `fundamental6`
    skel = mechanism_identity.skeleton_hash("group_rank(-fnd6_a, industry)")
    code, added = _invoke(
        "--research-dir",
        str(rdir),
        "ledger",
        "beliefs",
        "add",
        "--region",
        "EUR",
        "--universe",
        "TOP2500",
        "--delay",
        "1",
        "--dataset",
        "fundamental6",
        "--expression",
        "group_rank(-fnd6_a, industry)",
        "--verdict",
        "falsified",
        "--reason",
        "pure level reversal decays after 2022",
        "--reopen-when",
        json.dumps({"labs_ticket_resolved": tid}),
    )
    assert code == 0 and added["ok"] is True
    assert added["data"]["belief"]["skeleton_hash"] == skel

    # Isomorphic proposal using a DIFFERENT field `fnd6_b` in `fundamental6` with the SAME skeleton
    # must be blocked at compile time by `presim_gate`.
    spec = {
        "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "neutralization": "SUBINDUSTRY"},
        "arms": [
            {
                "label": "iso_blocked",
                "expression": "group_rank(-fnd6_b, industry)",
                "dataset": "fundamental6",
                "idea": "Test isomorphic fundamental6 level rank",
            },
            {
                "label": "diff_skel_ok",
                "expression": "group_rank(ts_zscore(fnd6_b, 252), industry)",
                "dataset": "fundamental6",
                "idea": "Test distinct YoY zscore skeleton",
            },
        ],
    }
    rep1 = presim_gate.gate_and_rank_document(spec, research_dir=rdir)
    assert [a["label"] for a in rep1["allowed_arms"]] == ["diff_skel_ok"]
    assert rep1["rejected"][0]["label"] == "iso_blocked"
    assert rep1["rejected"][0]["reason"] == "epistemic_belief_closed"

    # Resolving the linked Labs ticket automatically satisfies `reopen_when` and unblocks the skeleton!
    workspace_db.close_labs_ticket(
        tid,
        {
            "status": "RESOLVED",
            "resolution": {"summary": "Coverage verified >= 0.91 after backfill fix"},
            "selected_branch": "reopen",
            "updated_at": "2026-01-02T00:00:00+00:00",
            "resolved_at": "2026-01-02T00:00:00+00:00",
        },
        resumable_states=set(),
        research_dir=rdir,
    )
    rep2 = presim_gate.gate_and_rank_document(spec, research_dir=rdir)
    assert {a["label"] for a in rep2["allowed_arms"]} == {"iso_blocked", "diff_skel_ok"}

    # Scope lease collision prevention between parallel Field Scouts / Waves
    acq = workspace_db.acquire_scope_lease(
        region="EUR",
        universe="TOP2500",
        delay=1,
        dataset_id="fundamental6",
        owner_id="scout-alpha",
        ttl_seconds=600,
        research_dir=rdir,
    )
    assert acq["acquired"] is True

    clash = workspace_db.acquire_scope_lease(
        region="EUR",
        universe="TOP2500",
        delay=1,
        dataset_id="fundamental6",
        owner_id="scout-beta",
        ttl_seconds=600,
        research_dir=rdir,
    )
    assert clash["acquired"] is False

    rep_peer = presim_gate.gate_and_rank_document(
        spec, research_dir=rdir, respect_leases=True, lease_owner="scout-beta"
    )
    assert len(rep_peer["allowed_arms"]) == 0
    assert all(r["reason"] == "scope_leased_by_peer" for r in rep_peer["rejected"])

    rep_owner = presim_gate.gate_and_rank_document(
        spec, research_dir=rdir, respect_leases=True, lease_owner="scout-alpha"
    )
    assert len(rep_owner["allowed_arms"]) == 2


def test_track_aware_physics_lint_ir_rules():
    field_meta = {
        "fnd6_atq": physics_lint.FieldPhysicsMeta(
            field_id="fnd6_atq",
            field_type="MATRIX",
            dataset="fundamental6",
            category="fundamental",
            coverage=0.95,
            alpha_count=1800,
            pyramid_multiplier=1.5,
            cadence="quarterly",
        ),
        "anl4_eps": physics_lint.FieldPhysicsMeta(
            field_id="anl4_eps",
            field_type="MATRIX",
            dataset="analyst4",
            category="analyst",
            coverage=0.92,
            alpha_count=300,
            pyramid_multiplier=1.6,
            cadence="daily",
        ),
        "snt1_score": physics_lint.FieldPhysicsMeta(
            field_id="snt1_score",
            field_type="MATRIX",
            dataset="sentiment1",
            category="sentiment",
            coverage=0.40,
            alpha_count=25,
            pyramid_multiplier=1.8,
            cadence="event",
        ),
        "mdl_crowded": physics_lint.FieldPhysicsMeta(
            field_id="mdl_crowded",
            field_type="MATRIX",
            dataset="model99",
            category="model",
            coverage=0.98,
            alpha_count=3200,
            pyramid_multiplier=1.1,
            cadence="daily",
        ),
        "ins_vec": physics_lint.FieldPhysicsMeta(
            field_id="ins_vec",
            field_type="VECTOR",
            dataset="insiders2",
            category="insiders",
            coverage=0.42,
            alpha_count=22,
            pyramid_multiplier=1.7,
            cadence="event",
        ),
    }
    ftypes = {k: v.field_type for k, v in field_meta.items()}

    # 1. Cadence x window mismatch (including local-variable binding propagation!)
    cat_reg = expression_lint.prepare_catalog(field_types=ftypes, field_meta=field_meta, track="regular", region="USA")
    bad_q = expression_lint.lint_expression("x = fnd6_atq; group_rank(ts_delta(x, 5), industry)", catalog=cat_reg)
    assert bad_q["ok"] is False
    assert any(e["code"] == "cadence_window_mismatch" for e in bad_q["errors"])

    good_q = expression_lint.lint_expression("group_rank(ts_delta(fnd6_atq, 252), industry)", catalog=cat_reg)
    assert good_q["ok"] is True

    # 2. Pyramid track: reject >=3 categories and <=1.1x multiplier dilution
    cat_pyr = expression_lint.prepare_catalog(field_types=ftypes, field_meta=field_meta, track="pyramid", region="USA")
    three_cat = expression_lint.lint_expression(
        "rank(fnd6_atq) + rank(anl4_eps) + rank(snt1_score)", catalog=cat_pyr
    )
    assert three_cat["ok"] is False
    assert any(e["code"] == "pyramid_category_overflow" for e in three_cat["errors"])

    low_mult = expression_lint.lint_expression("group_rank(mdl_crowded, industry)", catalog=cat_pyr)
    assert low_mult["ok"] is False
    assert any(e["code"] == "pyramid_low_multiplier_dilution" for e in low_mult["errors"])

    # 3. Power Pool track: multi-dataset block, charged-op cap (ts_backfill exempt), dense heavy-tail power warning
    cat_pp = expression_lint.prepare_catalog(field_types=ftypes, field_meta=field_meta, track="pp", region="USA")
    multi_ds = expression_lint.lint_expression("rank(fnd6_atq) + rank(anl4_eps)", catalog=cat_pp)
    assert multi_ds["ok"] is False
    assert any(e["code"] == "pp_multi_dataset" for e in multi_ds["errors"])

    dense_pow = expression_lint.lint_expression("signed_power(fnd6_atq, 2)", catalog=cat_pp)
    assert dense_pow["ok"] is True
    assert any(w["code"] == "pp_dense_heavy_tail_power" for w in dense_pow["warnings"])

    sparse_pow = expression_lint.lint_expression(
        "signed_power(ts_backfill(vec_avg(ins_vec), 63), 2)", catalog=cat_pp
    )
    assert sparse_pow["ok"] is True
    assert not any(w["code"] == "pp_dense_heavy_tail_power" for w in sparse_pow["warnings"])

    # 4. Osmosis track: sparse low-coverage matrix warning
    cat_osm = expression_lint.prepare_catalog(field_types=ftypes, field_meta=field_meta, track="osmosis", region="EUR")
    osm_sparse = expression_lint.lint_expression("group_rank(snt1_score, industry)", catalog=cat_osm, decay=2)
    assert osm_sparse["ok"] is True
    warn_codes = {w["code"] for w in osm_sparse["warnings"]}
    assert "osmosis_sparse_event_liquidity" in warn_codes
    assert "osmosis_turnover_decay_risk" in warn_codes

    # 5. Super track: raw regular datafield rejected
    cat_sup = expression_lint.prepare_catalog(field_types=ftypes, field_meta=field_meta, track="super", region="USA")
    sup_raw = expression_lint.lint_expression("combo_a(fnd6_atq)", catalog=cat_sup)
    assert sup_raw["ok"] is False
    assert any(e["code"] == "super_regular_datafield_in_combo" for e in sup_raw["errors"])


def test_weighted_slot_broker_l1_firewall_and_l2_promotion(tmp_path, monkeypatch):
    rdir = tmp_path / "ws"
    rdir.mkdir()
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(rdir))
    account = {"fingerprint": "acct_broker_test"}

    # 1. Weighted 8-slot ceiling shared between `daemon` (3 x GLB = 6) and `wave` (2 x USA = 2) -> total 8
    daemon_holders = []
    for idx in range(3):
        h: dict = {}
        ident, _ = simulation_slots.prepare_submission(
            account,
            8,
            lambda res, _h=h: _h.setdefault("slot_reservation", res),
            cost=2,
            region="GLB",
            owner_kind="daemon",
        )
        assert ident is not None
        simulation_slots.reconcile_record(
            h, account, outcome="accepted", progress_url=f"https://api.worldquantbrain.com/simulations/d_{idx}"
        )
        daemon_holders.append(h)

    wave_holders = []
    for idx in range(2):
        h = {}
        ident, _ = simulation_slots.prepare_submission(
            account,
            8,
            lambda res, _h=h: _h.setdefault("slot_reservation", res),
            cost=1,
            region="USA",
            owner_kind="wave",
        )
        assert ident is not None
        simulation_slots.reconcile_record(
            h, account, outcome="accepted", progress_url=f"https://api.worldquantbrain.com/simulations/w_{idx}"
        )
        wave_holders.append(h)

    snap = simulation_slots.snapshot(account, 8)
    assert snap["active"] == 8
    assert snap["reservation_count"] == 5
    assert snap["by_owner_kind"] == {"daemon": 6, "wave": 2}

    # 9th slot (even cost=1) is refused until an existing slot finishes
    blocked_ident, wait_snap = simulation_slots.prepare_submission(
        account, 8, lambda _res: None, cost=1, region="EUR", owner_kind="wave"
    )
    assert blocked_ident is None and wait_snap["active"] == 8

    simulation_slots.reconcile_record(daemon_holders[0], account, outcome="terminal")
    # Freed 2 weighted slots (active=6) -> another GLB (cost=2) now fits!
    glb_h: dict = {}
    ok_ident, _ = simulation_slots.prepare_submission(
        account, 8, lambda res: glb_h.setdefault("slot_reservation", res), cost=2, region="GLB", owner_kind="wave"
    )
    assert ok_ident is not None

    # 2. Strict L1 Train/Test firewall in `fast_wave._inspect_alpha`
    alpha_payload = {
        "id": "A_L1_TEST",
        "type": "REGULAR",
        "settings": {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SUBINDUSTRY",
            "decay": 8,
            "truncation": 0.08,
            "testPeriod": "P1Y",
            "simulationMode": "FULL",
            "language": "FASTEXPR",
        },
        "regular": {"code": "group_rank(-close, industry)", "operatorCount": 2},
        "is": {
            "sharpe": 2.95,
            "fitness": 2.60,
            "turnover": 0.18,
            "margin": 0.0015,
            "startDate": "2016-01-04",
            "checks": [
                {"name": "LOW_SHARPE", "result": "PASS"},
                {"name": "LOW_2Y_SHARPE", "result": "PASS", "value": 3.40},
            ],
        },
        "train": {
            "sharpe": 1.45,
            "fitness": 1.20,
            "turnover": 0.17,
            "margin": 0.0012,
            "startDate": "2016-01-04",
        },
        "test": {
            "sharpe": 4.20,
            "fitness": 3.80,
            "startDate": "2023-01-03",
        },
    }
    ba_called = []
    monkeypatch.setattr(fast_wave, "_get_json_retry", lambda sess, *_a, **_kw: (sess, alpha_payload))
    monkeypatch.setattr(
        fast_wave.local_corr,
        "fetch_pnl_and_local_corr",
        lambda *_a, **_kw: ({}, {"self_corr": {"max_r": 0.22}}),
    )
    monkeypatch.setattr(fast_wave, "_fetch_ba", lambda *_a, **_kw: ba_called.append(True) or {"leaked": True})

    _, rec, reg_item = fast_wave._inspect_alpha(
        object(),
        "A_L1_TEST",
        "arm_l1",
        "USA",
        rdir=rdir,
        ba_min_f=1.0,
        ba_min_s=1.0,
        show_test=False,
        return_registry_item=True,
    )
    assert rec["test_redacted"] is True
    assert rec["S"] == 1.45  # Strictly train split Sharpe, NOT combined `is` 2.95!
    assert rec["F"] == 1.20
    assert rec["TE"] is None
    assert rec["s2y"] is None
    assert ba_called == []

    # 3. L2 promotion into state machine (`GATE_APPROVE_FULL` & `auto_approve_full` -> `AUTO_FULL_VALIDATE`)
    pnl_dir = rdir / "pnl"
    rng = np.random.default_rng(7)
    train_pnl = {}
    for yr in range(2016, 2023):
        for m in range(1, 13):
            for d in range(1, 18):
                train_pnl[f"{yr}-{m:02d}-{d:02d}"] = float(0.002 + rng.normal(0.0, 0.004))
    pnl_store.write_pnl(
        pnl_dir,
        "A_L1_TEST",
        train_pnl,
        {"alpha_id": "A_L1_TEST", "complete": True, "as_of": "2023-01-03"},
    )

    assert fast_wave._effective_wave_slot_limit(8, 1, rdir) == 8
    engine = state_machine.StateMachineEngine(rdir)
    l2_meta = reg_item["_l2_meta"]
    promo = engine.promote_wave_candidates(
        {
            "name": "wave_demo",
            "track": "REGULAR",
            "wave_run_id": "wave-demo-001",
            "auto_approve_full": True,
            "candidates": [l2_meta],
        }
    )
    assert promo["promoted_count"] == 1
    prun = promo["runs"][0]
    assert prun["state"] == "AUTO_FULL_VALIDATE"
    assert prun["selection_frozen"] is True
    assert (rdir / "runs" / f"{prun['run_id']}-selection.json").is_file()
    # Now that an `AUTO_FULL_VALIDATE` run is active in `workspace.db`, wave yields 2 slots for daemon priority!
    assert fast_wave._effective_wave_slot_limit(8, 1, rdir) == 6


def test_superalpha_projected_crowding_constrained_combo_solver(tmp_path):
    rdir = tmp_path / "ws"
    pnl_dir = rdir / "pnl"
    rng = np.random.default_rng(42)
    n_days = 260
    days = [f"2022-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_days)]

    f_crowd = rng.normal(0.0008, 0.006, n_days)
    # Record 3 regional PROD anchors: 2 crowded on f_crowd, 1 low-PROD orthogonal anchor
    for aid, base_arr, max_p in (
        ("ANCH_HI_1", f_crowd + rng.normal(0.0, 0.0005, n_days), 0.88),
        ("ANCH_HI_2", f_crowd + rng.normal(0.0, 0.0007, n_days), 0.85),
        ("ANCH_LO_1", rng.normal(0.0007, 0.005, n_days), 0.34),
    ):
        pnl_store.write_pnl(
            pnl_dir, aid, {d: float(v) for d, v in zip(days, base_arr)}, {"alpha_id": aid, "complete": True}
        )
        crowd_proxy.record_prod_anchor(aid, max_p, min_prod=-0.25, region="EUR", research_dir=rdir)

    reg_rows = []
    # 6 crowded + high-turnover active Regulars
    for i in range(6):
        aid = f"EUR_CROWD_{i}"
        arr = 1.4 * f_crowd + rng.normal(0.0, 0.0006, n_days)
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})
        reg_rows.append(
            {
                "alpha_id": aid,
                "status": "ACTIVE",
                "type": "REGULAR",
                "turnover": 0.48,
                "sharpe": 2.1,
                "settings": {"region": "EUR"},
            }
        )
    # 10 orthogonal low-crowding, low-turnover positive-Sharpe active Regulars
    for i in range(10):
        aid = f"EUR_CLEAN_{i}"
        arr = rng.normal(0.0011, 0.0045, n_days)
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})
        reg_rows.append(
            {
                "alpha_id": aid,
                "status": "ACTIVE",
                "type": "REGULAR",
                "turnover": 0.14,
                "sharpe": 2.4,
                "settings": {"region": "EUR"},
            }
        )

    (rdir / "alpha-registry.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reg_rows) + "\n", encoding="utf-8"
    )

    opt = superalpha.optimize_super_combo(
        region="EUR",
        research_dir=rdir,
        pnl_dir=pnl_dir,
        target_prod=0.60,
        max_turnover=0.22,
    )
    assert opt["candidate_count"] == 16
    assert opt["active_leg_count"] >= 10
    total_w = sum(row["weight"] for row in opt["selected_legs"])
    assert abs(total_w - 1.0) < 1e-3

    opt_m = opt["optimized_metrics"]
    ew_m = opt["equal_weight_baseline"]
    assert opt_m["expected_turnover"] < ew_m["expected_turnover"]
    assert opt_m["triangulated_prod"] < ew_m["triangulated_prod"]
    clean_weight = sum(r["weight"] for r in opt["selected_legs"] if r["alpha_id"].startswith("EUR_CLEAN_"))
    assert clean_weight > 0.85


def test_zero_network_offline_gate_replay_benchmark(tmp_path):
    rdir = tmp_path / "ws"
    pnl_dir = rdir / "pnl"
    rng = np.random.default_rng(99)
    n_days = 140
    days = [f"2022-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_days)]
    f_crowd = rng.normal(0.0005, 0.005, n_days)

    for aid, arr, max_p in (
        ("ANCH_C1", f_crowd + rng.normal(0.0, 0.0004, n_days), 0.86),
        ("ANCH_C2", f_crowd + rng.normal(0.0, 0.0005, n_days), 0.83),
        ("ANCH_S1", rng.normal(0.0008, 0.004, n_days), 0.35),
    ):
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})
        crowd_proxy.record_prod_anchor(aid, max_p, min_prod=-0.20, region="USA", research_dir=rdir)

    # 2 historical 0-FAIL + low-PROD survivors (<=4 ops, clean expressions)
    surv_1_pnl = rng.normal(0.001, 0.004, n_days)
    surv_2_pnl = rng.normal(0.0012, 0.0045, n_days)
    bad_crowd_pnl = f_crowd + rng.normal(0.0, 0.0003, n_days)
    for aid, arr, p_val in (
        ("SURV_1", surv_1_pnl, 0.41),
        ("SURV_2", surv_2_pnl, 0.48),
        ("CROWD_FAIL_1", bad_crowd_pnl, 0.84),
    ):
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})
        crowd_proxy.record_prod_anchor(aid, p_val, min_prod=-0.20, region="USA", research_dir=rdir)

    ledger_entries = [
        {
            "alpha_id": "SURV_1",
            "status": "ACTIVE",
            "recorded_at": "2025-05-01T00:00:00+00:00",
            "expression": "group_rank(-ts_delta(close, 20), industry)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"},
            "checks": [{"name": "LOW_SHARPE", "result": "PASS"}, {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.41}],
        },
        {
            "alpha_id": "SURV_2",
            "status": "SUBMITTED",
            "recorded_at": "2025-05-02T00:00:00+00:00",
            "expression": "group_rank(ts_zscore(volume, 60), subindustry)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"},
            "checks": [{"name": "LOW_SHARPE", "result": "PASS"}, {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.48}],
        },
        {
            "alpha_id": "CROWD_FAIL_1",
            "status": "COMPLETE",
            "recorded_at": "2025-05-03T00:00:00+00:00",
            "expression": "rank(rank(rank(rank(rank(rank(rank(rank(rank(close)))))))))",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"},
            "checks": [{"name": "PROD_CORRELATION", "result": "FAIL", "value": 0.84}],
        },
    ]
    (rdir / "alpha-registry.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ledger_entries) + "\n", encoding="utf-8"
    )

    rep = benchmark.benchmark_gate_replay(research_dir=rdir, max_ops=8, prod_max=0.70)
    assert rep["cohort_size"] == 3
    assert rep["survivor_count"] == 2
    assert rep["non_survivor_count"] == 1
    assert rep["presim_gate"]["survivor_recall"] == 1.0
    assert rep["presim_gate"]["false_rejection_rate"] == 0.0
    assert rep["presim_gate"]["negative_rejection_rate"] == 1.0
    assert rep["crowd_proxy"]["evaluated_count"] == 3
    assert rep["crowd_proxy"]["crowded_catch_rate"] == 1.0

    code, cli_out = _invoke("--research-dir", str(rdir), "ledger", "benchmark", "--replay-gates", "--max-ops", "8")
    assert code == 0 and cli_out["ok"] is True
    assert cli_out["data"]["presim_gate"]["survivor_recall"] == 1.0


def test_ungated_wave_and_propose_enforce_beliefs_and_leases_and_unrelated_labs_stay_closed(tmp_path):
    rdir = tmp_path / "ws_rt1"
    rdir.mkdir()

    # Record a permanently saturated belief with empty reopen_when={}
    code, added = _invoke(
        "--research-dir",
        str(rdir),
        "ledger",
        "beliefs",
        "add",
        "--region",
        "EUR",
        "--universe",
        "TOP2500",
        "--delay",
        "1",
        "--dataset",
        "fundamental6",
        "--expression",
        "group_rank(-fnd6_atq, industry)",
        "--verdict",
        "saturated",
        "--reason",
        "dataset x level-rank skeleton saturated in EUR",
    )
    assert code == 0 and added["ok"] is True

    # Open and resolve an UNRELATED Labs ticket on the same dataset `fundamental6`:
    # must NOT unlock a belief whose `reopen_when` is `{}`!
    workspace_db.insert_labs_ticket(
        {
            "ticket_id": "labs-unrelated-99",
            "status": "OPEN",
            "trigger_rule": "distribution",
            "region": "EUR",
            "universe": "TOP2500",
            "delay": 1,
            "dataset": "fundamental6",
            "fields": ["fnd6_other"],
            "questions": ["Check unrelated field"],
            "expected_metrics": ["coverage"],
            "branches": [],
            "notebook_snippet": "# unrelated",
            "source_run_id": None,
            "resolution": None,
            "selected_branch": None,
            "created_at": "2026-02-01T00:00:00+00:00",
            "updated_at": "2026-02-01T00:00:00+00:00",
            "resolved_at": None,
        },
        research_dir=rdir,
    )
    workspace_db.close_labs_ticket(
        "labs-unrelated-99",
        {
            "status": "RESOLVED",
            "resolution": {"summary": "Unrelated field checked"},
            "selected_branch": None,
            "updated_at": "2026-02-02T00:00:00+00:00",
            "resolved_at": "2026-02-02T00:00:00+00:00",
        },
        resumable_states=set(),
        research_dir=rdir,
    )
    beliefs_now = workspace_db.list_beliefs(status="ACTIVE", evaluate_reopen=True, research_dir=rdir)
    assert len(beliefs_now) == 1
    assert beliefs_now[0]["reopen_eligible"] is False

    # Spec omits explicit `"dataset": "fundamental6"` so field-prefix inference (`fnd6_*` -> `fundamental6`) is tested
    spec_path = tmp_path / "ungated_iso_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "design": "explore",
                "idea": "Attempt isomorphic skeleton without --gate",
                "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "neutralization": "SUBINDUSTRY"},
                "arms": [
                    {
                        "label": "iso_bypass_attempt",
                        "expression": "group_rank(-fnd6_ebitda, industry)",
                        "idea": "Same skeleton on sibling fnd6 field",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # 1. Un-gated `wave run --dry-run` (no `--gate`) must block by default (0 scheduled arms, rejected in lint_rejected)
    c_wave, out_wave = _invoke("--research-dir", str(rdir), "wave", "run", str(spec_path), "--dry-run")
    assert c_wave == 0 and out_wave["ok"] is True
    assert out_wave["data"]["scheduled_arms"] == 0
    assert out_wave["data"]["lint_rejected"][0]["errors"][0]["code"] == "epistemic_belief_closed"

    # 2. Un-gated `propose` (no `--gate`) must block by default
    c_prop, out_prop = _invoke("--research-dir", str(rdir), "propose", str(spec_path))
    assert c_prop != 0 and out_prop["ok"] is False
    assert "epistemic_belief_closed" in json.dumps(out_prop)

    # 3. Explicit `--ignore-beliefs` overrides the belief block on both `wave run` and `propose`
    c_wave_ok, out_wave_ok = _invoke(
        "--research-dir", str(rdir), "wave", "run", str(spec_path), "--dry-run", "--ignore-beliefs"
    )
    assert c_wave_ok == 0 and out_wave_ok["ok"] is True
    assert out_wave_ok["data"]["scheduled_arms"] == 1
    assert out_wave_ok["data"]["lint_rejected"] == []

    c_prop_ok, out_prop_ok = _invoke("--research-dir", str(rdir), "propose", str(spec_path), "--ignore-beliefs")
    assert c_prop_ok == 0 and out_prop_ok["ok"] is True
    assert out_prop_ok["data"]["state"] == "AUTO_PREFLIGHT"

    # 4. Active peer scope lease also blocks un-gated `wave run` when `--respect-leases` is set
    acq = workspace_db.acquire_scope_lease(
        region="EUR",
        universe="TOP2500",
        delay=1,
        dataset_id="fundamental6",
        owner_id="scout-peer-1",
        ttl_seconds=600,
        research_dir=rdir,
    )
    assert acq["acquired"] is True
    c_lease, out_lease = _invoke(
        "--research-dir",
        str(rdir),
        "wave",
        "run",
        str(spec_path),
        "--dry-run",
        "--ignore-beliefs",
        "--respect-leases",
        "--lease-owner",
        "scout-peer-2",
    )
    assert c_lease == 0 and out_lease["ok"] is True
    assert out_lease["data"]["scheduled_arms"] == 0
    assert out_lease["data"]["lint_rejected"][0]["errors"][0]["code"] == "scope_leased_by_peer"


def test_commutative_scalar_bounded_rank_power_no_pp_false_positive():
    field_meta = {
        "fnd6_ebitda": physics_lint.FieldPhysicsMeta(
            field_id="fnd6_ebitda",
            field_type="MATRIX",
            dataset="fundamental6",
            category="fundamental",
            coverage=0.95,
            alpha_count=2200,
            pyramid_multiplier=1.5,
            cadence="quarterly",
        )
    }
    cat_pp = expression_lint.prepare_catalog(
        field_types={"fnd6_ebitda": "MATRIX"},
        field_meta=field_meta,
        track="pp",
        region="USA",
    )
    for expr in (
        "signed_power(0.5 * rank(fnd6_ebitda), 1.5)",
        "signed_power(rank(fnd6_ebitda) * 0.5, 1.5)",
        "signed_power(rank(fnd6_ebitda) * rank(fnd6_ebitda), 1.5)",
    ):
        rep = expression_lint.lint_expression(expr, catalog=cat_pp)
        assert rep["ok"] is True
        assert not any(w["code"] == "pp_dense_heavy_tail_power" for w in rep["warnings"]), expr

    raw_scaled = expression_lint.lint_expression("signed_power(0.5 * fnd6_ebitda, 1.5)", catalog=cat_pp)
    assert any(w["code"] == "pp_dense_heavy_tail_power" for w in raw_scaled["warnings"])


def test_superalpha_subset_forecasts_and_apply_tag_sync(tmp_path):
    rdir = tmp_path / "ws_sa_tag"
    pnl_dir = rdir / "pnl"
    rng = np.random.default_rng(77)
    n_days = 120
    days = [f"2023-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_days)]
    f_crowd = rng.normal(0.0005, 0.005, n_days)

    for aid, arr, max_p in (
        ("ANC_1", f_crowd + rng.normal(0.0, 0.0004, n_days), 0.86),
        ("ANC_2", rng.normal(0.0007, 0.004, n_days), 0.32),
    ):
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})
        crowd_proxy.record_prod_anchor(aid, max_p, min_prod=-0.20, region="EUR", research_dir=rdir)

    cand_ids = []
    for i in range(11):
        aid = f"EUR_LEG_{i}"
        cand_ids.append(aid)
        scale = 1.0 + 0.15 * i
        arr = rng.normal(0.0009 * scale, 0.004 * scale, n_days)
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})

    opt = superalpha.optimize_super_combo(
        cand_ids,
        region="EUR",
        research_dir=rdir,
        pnl_dir=pnl_dir,
        min_legs=10,
        selection_limit=10,
        target_prod=0.65,
    )
    assert "selected_subset_equal_weight" in opt
    assert "selected_subset_inverse_vol" in opt
    assert opt["selected_subset_equal_weight"]["effective_n"] == 10.0
    assert opt["selected_subset_inverse_vol"]["effective_n"] == 10.0
    rec = opt["recommended_superalpha"]
    assert rec["selection_tag"] == "sa_opt_eur"
    assert rec["selection"] == 'own && in(tags, "sa_opt_eur")'
    assert "fallback_filter_selection" in rec

    selected_ids = rec["selected_ids"]
    evicted_id = next(aid for aid in cand_ids if aid not in selected_ids)

    class _Resp:
        def __init__(self, status_code: int, body: dict):
            self.status_code = status_code
            self._body = body
            self.text = json.dumps(body)

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self):
            return self._body

    class _FakeBrainSession:
        def __init__(self):
            self.tags_by_id: dict[str, list[str]] = {
                aid: (["keep_me", "sa_opt_eur"] if idx == 0 else ["keep_me"])
                for idx, aid in enumerate(selected_ids)
            }
            self.tags_by_id[evicted_id] = ["legacy_tag", "sa_opt_eur"]
            self.tags_by_id["STALE_REMOTE_9"] = ["sa_opt_eur", "pp_seed"]

        def get(self, url: str, params=None, timeout=30):
            if url.endswith("/users/self/alphas"):
                t_q = (params or {}).get("tag")
                matches = [
                    {"id": aid, "tags": list(tlist)}
                    for aid, tlist in self.tags_by_id.items()
                    if t_q in tlist
                ]
                return _Resp(200, {"count": len(matches), "results": matches})
            aid = url.rsplit("/", 1)[-1]
            if aid in self.tags_by_id:
                return _Resp(200, {"id": aid, "tags": list(self.tags_by_id[aid])})
            return _Resp(404, {"detail": "not found"})

        def patch(self, url: str, json=None, timeout=30):
            aid = url.rsplit("/", 1)[-1]
            self.tags_by_id[aid] = list((json or {}).get("tags") or [])
            return _Resp(200, {"id": aid, "tags": list(self.tags_by_id[aid])})

    fake_sess = _FakeBrainSession()
    sync_res = superalpha.apply_super_selection_tag(
        fake_sess,
        selected_ids=selected_ids,
        region="EUR",
        tag="AUTO",
        candidate_ids=cand_ids,
        research_dir=rdir,
    )
    assert sync_res["tag"] == "sa_opt_eur"
    assert sync_res["errors"] == []
    assert selected_ids[0] in sync_res["already_tagged"]
    assert len(sync_res["tagged"]) == len(selected_ids) - 1
    assert set(sync_res["untagged_stale"]) == {evicted_id, "STALE_REMOTE_9"}
    for aid in selected_ids:
        assert "sa_opt_eur" in fake_sess.tags_by_id[aid]
        assert "keep_me" in fake_sess.tags_by_id[aid]
    assert fake_sess.tags_by_id[evicted_id] == ["legacy_tag"]
    assert fake_sess.tags_by_id["STALE_REMOTE_9"] == ["pp_seed"]


def test_packaged_json_resources_load_from_brain_core_data_outside_repo(tmp_path, monkeypatch):
    import alpha_unit
    import annotations
    import operator_semantics

    monkeypatch.chdir(tmp_path)
    unit_rules = alpha_unit.load_rules()
    op_rules = operator_semantics.load_rules()
    ann_schema = annotations.load_schema()
    assert unit_rules.get("roles")
    assert op_rules.get("present") is True
    assert op_rules.get("constraints")
    assert ann_schema.get("annotations")


def test_gate_replay_out_of_time_asof_trains_prior_ranker_strictly_before_cutoff(tmp_path):
    rdir = tmp_path / "ws_oot"
    rdir.mkdir()

    rows = []
    # Pre-asof (< 2025-06-01): 12 rows where group_rank(..., industry) passes and rank(ts_delta(...)) fails
    for i in range(6):
        rows.append(
            {
                "alpha_id": f"PRE_POS_{i}",
                "status": "ACTIVE",
                "recorded_at": f"2025-03-0{i + 1}T00:00:00+00:00",
                "expression": f"group_rank(-ts_mean(fnd6_atq, {20 + i * 5}), industry)",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"},
                "metrics": {"sharpe": 2.35, "fitness": 1.55, "turnover": 0.12, "margin": 0.0018},
                "checks": [
                    {"name": "LOW_SHARPE", "result": "PASS"},
                    {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.42},
                ],
            }
        )
        rows.append(
            {
                "alpha_id": f"PRE_NEG_{i}",
                "status": "COMPLETE",
                "recorded_at": f"2025-04-0{i + 1}T00:00:00+00:00",
                "expression": f"rank(ts_delta(close, {3 + i}))",
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "NONE"},
                "metrics": {"sharpe": 0.45, "fitness": 0.20, "turnover": 0.65, "margin": 0.0002},
                "checks": [
                    {"name": "LOW_SHARPE", "result": "FAIL"},
                    {"name": "PROD_CORRELATION", "result": "FAIL", "value": 0.82},
                ],
            }
        )

    # Post-asof (>= 2025-06-01): 4 out-of-time evaluation items
    post_items = [
        (
            "POST_SURV_1",
            "ACTIVE",
            "2025-06-10T00:00:00+00:00",
            "group_rank(-ts_mean(fnd6_ebitda, 60), industry)",
            "SUBINDUSTRY",
            2.40,
            1.60,
            "PASS",
            0.39,
        ),
        (
            "POST_SURV_2",
            "SUBMITTED",
            "2025-06-15T00:00:00+00:00",
            "group_rank(-ts_mean(fnd6_saleq, 90), industry)",
            "SUBINDUSTRY",
            2.15,
            1.42,
            "PASS",
            0.44,
        ),
        (
            "POST_FAIL_1",
            "COMPLETE",
            "2025-06-20T00:00:00+00:00",
            "rank(ts_delta(volume, 4))",
            "NONE",
            0.35,
            0.15,
            "FAIL",
            0.85,
        ),
        (
            "POST_FAIL_2",
            "COMPLETE",
            "2025-06-25T00:00:00+00:00",
            "rank(ts_delta(open, 5))",
            "NONE",
            0.30,
            0.12,
            "FAIL",
            0.81,
        ),
    ]
    for aid, st, ts, expr, neu, sh, fit, res_str, p_val in post_items:
        rows.append(
            {
                "alpha_id": aid,
                "status": st,
                "recorded_at": ts,
                "expression": expr,
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": neu},
                "metrics": {"sharpe": sh, "fitness": fit, "turnover": 0.15},
                "checks": [
                    {"name": "LOW_SHARPE", "result": res_str},
                    {"name": "PROD_CORRELATION", "result": res_str, "value": p_val},
                ],
            }
        )

    (rdir / "alpha-registry.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )

    rep = benchmark.benchmark_gate_replay(
        research_dir=rdir,
        asof="2025-06-01T00:00:00+00:00",
        max_ops=8,
        prod_max=0.70,
    )
    assert rep["split_mode"] == "out_of_time_asof"
    assert rep["train_history_count"] == 12
    assert rep["cohort_size"] == 4
    assert rep["survivor_count"] == 2
    assert rep["non_survivor_count"] == 2
    assert rep["prior_ranker"]["prior_ranker_used"] is True
    assert rep["prior_ranker"]["roc_auc"] == 1.0
    assert not (rdir / "cache" / "prior_models.json").exists()

