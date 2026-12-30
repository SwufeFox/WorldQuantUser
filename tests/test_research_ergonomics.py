"""Offline tests for research ergonomics: FULL multi-arm slots, GLB caps, audit, book-impact, runs --flat, catalog filters."""

from __future__ import annotations

import io
import json
import math
from contextlib import redirect_stdout
from unittest import mock

import correlation
import machine_lib as ml
import pnl_store
import simulation_capabilities
import simulation_slots
from research_app import alphas, app, catalog, presim_gate, sm_workers, state_machine


ACCOUNT = {"fingerprint": "ergo-acct", "username": "ergo@example.com"}
PARENT_URL = ml.BRAIN_API_URL + "/simulations/MultiFullParent"


def _invoke(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = app.main(list(argv))
    return code, json.loads(buf.getvalue())


def test_multi_arm_full_probe_unknown_bypasses_aged_unknown_slot(tmp_path, monkeypatch):
    """Multi-arm FULL runs with full_probe_unknown=True must not deadlock on aged unknown slots."""
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(simulation_slots.research_paths, "research_dir", lambda: tmp_path)
    monkeypatch.setattr(simulation_capabilities, "account_provenance", lambda _s: ACCOUNT)
    now = 20000
    monkeypatch.setattr(simulation_slots.time, "time", lambda: now)

    old, _ = simulation_slots.prepare_submission(ACCOUNT, 2, mock.Mock())
    simulation_slots.reconcile_record({"slot_reservation": old, "submission_attempted": True}, ACCOUNT)
    now += 3601
    recent, _ = simulation_slots.prepare_submission(ACCOUNT, 2, mock.Mock())
    simulation_slots.reconcile_record({"slot_reservation": recent, "submission_attempted": True}, ACCOUNT)

    session = mock.Mock()
    exprs = ["rank(close)", "rank(open)"]
    with (mock.patch.object(ml, "submit_multi_simulation", return_value=PARENT_URL) as post,
          mock.patch.object(ml, "read_simulation_snapshot", return_value=({"status": "PENDING"}, 60))):
        # Without full_probe_unknown, aged unknown keeps slots full -> blocked.
        blocked = ml.simulate_alphas(
            session, exprs, settings={"simulationMode": "FULL"},
            capability_snapshot={"account": ACCOUNT, "effective": 2},
            multi_size=2, concurrency=2, native_poll_once=True, fetch_metrics=False,
        )
        post.assert_not_called()
        assert all(row["status"] == "QUEUED" for row in blocked)

        # With full_probe_unknown=True, MultiRuns admits the 2-arm FULL parent.
        admitted = ml.simulate_alphas(
            session, exprs, settings={"simulationMode": "FULL"},
            capability_snapshot={"account": ACCOUNT, "effective": 2},
            multi_size=2, concurrency=2, native_poll_once=True,
            full_probe_unknown=True, fetch_metrics=False,
        )
        post.assert_called_once()
        assert post.call_args.kwargs["max_retries"] == 1
        assert all(row["multi_parent_url"] == PARENT_URL for row in admitted)


def test_omitted_simulation_mode_honors_full_probe_unknown(tmp_path, monkeypatch):
    """Specs omitting simulationMode default to FULL on BRAIN and must honor full_probe_unknown."""
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(simulation_slots.research_paths, "research_dir", lambda: tmp_path)
    monkeypatch.setattr(simulation_capabilities, "account_provenance", lambda _s: ACCOUNT)
    now = 30000
    monkeypatch.setattr(simulation_slots.time, "time", lambda: now)

    old, _ = simulation_slots.prepare_submission(ACCOUNT, 2, mock.Mock())
    simulation_slots.reconcile_record({"slot_reservation": old, "submission_attempted": True}, ACCOUNT)
    now += 3601
    recent, _ = simulation_slots.prepare_submission(ACCOUNT, 2, mock.Mock())
    simulation_slots.reconcile_record({"slot_reservation": recent, "submission_attempted": True}, ACCOUNT)

    session = mock.Mock()
    exprs = ["rank(close)", "rank(open)"]
    with (mock.patch.object(ml, "submit_multi_simulation", return_value=PARENT_URL) as post,
          mock.patch.object(ml, "read_simulation_snapshot", return_value=({"status": "PENDING"}, 60))):
        admitted = ml.simulate_alphas(
            session, exprs, settings={},
            capability_snapshot={"account": ACCOUNT, "effective": 2},
            multi_size=2, concurrency=2, native_poll_once=True,
            full_probe_unknown=True, fetch_metrics=False,
        )
        post.assert_called_once()
        assert all(row["multi_parent_url"] == PARENT_URL for row in admitted)


def test_probe_unknown_bypasses_aged_submitting_slot(tmp_path, monkeypatch):
    """A SIGKILL mid-POST leaves state='submitting' with no URL; probe_unknown must bypass it after 1h."""
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(simulation_slots.research_paths, "research_dir", lambda: tmp_path)
    now = 40000
    monkeypatch.setattr(simulation_slots.time, "time", lambda: now)

    res, _ = simulation_slots.prepare_submission(ACCOUNT, 1, mock.Mock())
    assert res is not None
    # Recent submitting entry still occupies the slot even when probe_unknown=True.
    assert simulation_slots.snapshot(ACCOUNT, 1, probe_unknown=True)["available"] == 0
    # After _UNKNOWN_ADMISSION_DELAY (3600s), probe_unknown=True reclaims admission capacity
    # while preserving the raw reservation in the journal.
    now += 3601
    snap_probe = simulation_slots.snapshot(ACCOUNT, 1, probe_unknown=True)
    assert snap_probe["available"] == 1
    assert snap_probe["unknown_admissions_pending_reconciliation"] == 1
    # Without probe_unknown, the slot remains conservatively occupied.
    assert simulation_slots.snapshot(ACCOUNT, 1, probe_unknown=False)["available"] == 0


def test_arm_exact_sig_separates_quick_from_full():
    """Promoting a prior QUICK seed to FULL must not collide as ledger_exact_repeat."""
    base = {"region": "IND", "universe": "TOP500", "delay": 1, "neutralization": "INDUSTRY", "decay": 8, "truncation": 0.08}
    expr = "rank(ts_mean(fnd86_average_score, 21))"
    sig_quick = presim_gate._arm_exact_sig(expr, {**base, "simulationMode": "QUICK"})
    sig_full = presim_gate._arm_exact_sig(expr, {**base, "simulationMode": "FULL"})
    sig_default = presim_gate._arm_exact_sig(expr, base)
    assert sig_quick != sig_full
    assert sig_full == sig_default


def test_effective_multi_size_caps_glb_and_python():
    """GLB universes must be conservatively capped while non-GLB keeps cfg multi_size."""
    cfg = {"multi_size": 10}
    assert sm_workers.effective_multi_size(cfg, {"region": "GLB", "universe": "MINVOL1M", "simulationMode": "QUICK"}, 8) == 3
    assert sm_workers.effective_multi_size(cfg, {"region": "GLB", "universe": "MINVOL1M", "simulationMode": "FULL"}, 8) is None
    assert sm_workers.effective_multi_size(cfg, {"region": "GLB", "universe": "TOP3000", "simulationMode": "QUICK"}, 8) == 4
    assert sm_workers.effective_multi_size(cfg, {"region": "USA", "universe": "TOP3000", "simulationMode": "QUICK"}, 8) == 8
    assert sm_workers.effective_multi_size(cfg, {"region": "USA", "universe": "TOP3000", "language": "PYTHON"}, 8) is None


def test_alpha_audit_separates_ht_info_and_computes_net_sharpe(tmp_path, monkeypatch):
    """alpha audit must ignore HT_* in submission fail count and compute exact 5/10/20 bps net Sharpe."""
    payloads = {
        "A_PASS": {
            "id": "A_PASS",
            "status": "UNSUBMITTED",
            "regular": {"code": "rank(close)"},
            "settings": {"region": "GLB", "universe": "MINVOL1M", "delay": 1, "decay": 8,
                         "neutralization": "STATISTICAL", "simulationMode": "FULL"},
            "is": {
                "sharpe": 4.0, "fitness": 3.0, "turnover": 0.10, "margin": 0.0020,
                "returns": 0.10, "drawdown": 0.05,
                "checks": [
                    {"name": "LOW_SHARPE", "result": "PASS", "limit": 1.58, "value": 4.0},
                    {"name": "CLUSTER_TEST", "result": "PASS", "limit": 1.58, "value": 1.8},
                    {"name": "HT_TURNOVER", "result": "WARNING", "limit": 0.2, "value": 0.10},
                ],
            },
        },
        "A_FAIL": {
            "id": "A_FAIL",
            "status": "UNSUBMITTED",
            "regular": {"code": "rank(open)"},
            "settings": {"region": "GLB", "universe": "MINVOL1M", "delay": 1, "decay": 8,
                         "neutralization": "COUNTRY", "simulationMode": "FULL"},
            "is": {
                "sharpe": 2.0, "fitness": 1.2, "turnover": 0.08, "margin": 0.0010,
                "checks": [
                    {"name": "LOW_GLB_AMER_SHARPE", "result": "WARNING", "limit": 1.0, "value": 0.5},
                ],
            },
        },
    }
    monkeypatch.setattr(alphas, "with_session", lambda _args, work: work(object()))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", lambda _s, aid: payloads[aid])

    code, doc = _invoke("--research-dir", str(tmp_path), "alpha", "preflight", "--audit-only", "A_FAIL", "A_PASS", "--workers", "1")
    assert code == 0 and doc["ok"] is True
    data = doc["data"]
    assert data["count"] == 2 and data["zero_fail_count"] == 1
    first, second = data["alphas"]
    assert first["alpha_id"] == "A_PASS"
    assert first["n_submission_fails"] == 0
    assert first["informational_fails"] == ["HT_TURNOVER(0.1)"]
    assert first["margin_bp"] == 20.0
    assert first["net_sharpe_5bp"] == 3.0
    assert first["net_sharpe_10bp"] == 2.0
    assert first["net_sharpe_20bp"] == 0.0
    assert second["alpha_id"] == "A_FAIL" and second["n_submission_fails"] == 1


def test_alpha_book_impact_computes_marginal_sharpe_and_joint_offline(tmp_path):
    """alpha book-impact must compute dS_vol/dS_raw, vs_corrs, and joint impact from local Parquet PnL."""
    pnl_dir = tmp_path / "pnl"
    days = [f"2020-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(240)]
    # Two orthogonal positive-Sharpe book series + one orthogonal high-Sharpe candidate + one duplicate candidate
    b1 = {d: (0.002 if i % 2 == 0 else -0.0005) for i, d in enumerate(days)}
    b2 = {d: (0.002 if (i // 2) % 2 == 0 else -0.0005) for i, d in enumerate(days)}
    c_ortho = {d: (0.003 if (i // 4) % 2 == 0 else -0.0004) for i, d in enumerate(days)}
    c_dup = {d: b1[d] for d in days}
    for aid, smap in (("B1", b1), ("B2", b2), ("C_ORTHO", c_ortho), ("C_DUP", c_dup)):
        pnl_store.write_pnl(pnl_dir, aid, smap, {"alpha_id": aid})

    code, doc = _invoke(
        "--research-dir", str(tmp_path), "book", "impact", "C_DUP", "C_ORTHO",
        "--book-ids", "B1", "B2", "--vs-ids", "B1", "--joint", "--min-overlap", "200",
    )
    assert code == 0 and doc["ok"] is True
    data = doc["data"]
    assert data["book"]["count"] == 2
    assert data["candidates"][0]["alpha_id"] == "C_ORTHO"
    assert data["candidates"][0]["delta_s_vol"] > data["candidates"][1]["delta_s_vol"]
    assert data["candidates"][1]["vs_corrs"]["B1"] == 1.0
    assert data["joint"]["alpha_ids"] == ["C_ORTHO", "C_DUP"]


def test_alpha_book_impact_numpy_edge_cases_and_peer_accuracy(tmp_path):
    """NumPy book-impact path must handle zero-fill, ties, flat, short, vs-ids, and joint accurately."""
    import numpy as np

    pnl_dir = tmp_path / "pnl"
    days = [f"2020-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(260)]
    b1 = {d: math.sin(i * 0.17) * 0.004 + 0.0003 for i, d in enumerate(days)}
    # Missing 40 dates in the middle -> tests dense zero-fill on book_dates
    b2 = {d: math.cos(i * 0.13) * 0.003 + 0.0002 for i, d in enumerate(days) if not (80 <= i < 120)}
    # Duplicate of B1 -> tests stable tie-breaking in peers/top3_peers (B1 before B3)
    b3 = dict(b1)
    # Flat book series -> must remain in peers with r=0.0
    b_flat = {d: 0.0 for d in days}

    c1 = {d: 0.6 * b1[d] + 0.4 * math.sin(i * 0.31) * 0.005 + 0.0004 for i, d in enumerate(days)}
    # Partial overlap (>= min_overlap=200)
    c2 = {d: math.cos(i * 0.23) * 0.004 + 0.0005 for i, d in enumerate(days[:225])}
    c_flat = {d: 0.0 for d in days}
    # Below min_overlap=200 -> excluded into missing
    c_short = {d: 0.001 * ((i % 3) - 1) for i, d in enumerate(days[:100])}
    vs_ok = {d: math.sin(i * 0.29) * 0.003 for i, d in enumerate(days)}
    vs_short = {d: math.cos(i * 0.19) * 0.003 for i, d in enumerate(days[:100])}

    all_series = {
        "B1": b1, "B2": b2, "B3": b3, "B_FLAT": b_flat,
        "C1": c1, "C2": c2, "C_FLAT": c_flat, "C_SHORT": c_short,
        "VS_OK": vs_ok, "VS_SHORT": vs_short,
    }
    for aid, smap in all_series.items():
        pnl_store.write_pnl(pnl_dir, aid, smap, {"alpha_id": aid})

    argv = (
        "--research-dir", str(tmp_path), "book", "impact",
        "C1", "C2", "C_FLAT", "C_SHORT",
        "--book-ids", "B1", "B2", "B3", "B_FLAT",
        "--vs-ids", "VS_OK", "VS_SHORT",
        "--joint", "--min-overlap", "200",
    )

    code_np, doc_np = _invoke(*argv)
    assert code_np == 0 and doc_np["ok"] is True

    data = doc_np["data"]
    assert data["missing"] == ["C_SHORT"]
    by_id = {row["alpha_id"]: row for row in data["candidates"]}
    assert by_id["C1"]["top3_peers"][0]["alpha_id"] == "B1"
    assert by_id["C1"]["top3_peers"][1]["alpha_id"] == "B3"
    assert by_id["C1"]["top3_peers"][0]["r"] == by_id["C1"]["top3_peers"][1]["r"]
    assert by_id["C2"]["overlap_days"] == 225
    assert by_id["C_FLAT"]["pnl_sharpe"] == 0.0
    assert by_id["C_FLAT"]["rho_book_vol"] == 0.0
    assert all(p["r"] == 0.0 for p in by_id["C_FLAT"]["top3_peers"])
    assert "VS_OK" in by_id["C1"]["vs_corrs"] and "VS_SHORT" not in by_id["C1"]["vs_corrs"]
    assert data["joint"]["overlap_days"] == 225

    # Direct unrounded peer correlation accuracy within 1e-12 vs correlation.pearson
    book_ids = ["B1", "B2", "B3", "B_FLAT"]
    book_dates = sorted({d for aid in book_ids for d in all_series[aid]})
    date_idx = {d: i for i, d in enumerate(book_dates)}
    b_mat = np.zeros((len(book_ids), len(book_dates)), dtype=np.float64)
    for row_idx, aid in enumerate(book_ids):
        for d, val in all_series[aid].items():
            b_mat[row_idx, date_idx[d]] = val
    c_arr = np.array([c1[d] for d in book_dates], dtype=np.float64)
    peer_np = alphas._peer_correlations_np(c_arr, b_mat)
    for row_idx, aid in enumerate(book_ids):
        b_list = [float(all_series[aid].get(d, 0.0)) for d in book_dates]
        r_ref = correlation.pearson([c1[d] for d in book_dates], b_list, min_points=2) or 0.0
        assert abs(float(peer_np[row_idx]) - r_ref) < 1e-12


def test_alpha_book_impact_nan_and_short_series_handling(tmp_path, monkeypatch):
    """NaN values in book or candidate series and n < 2 inputs must degrade safely to 0.0."""
    import numpy as np

    days = [f"2021-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(220)]
    b1 = {d: math.sin(i * 0.11) * 0.004 + 0.0002 for i, d in enumerate(days)}
    b2 = {d: math.cos(i * 0.15) * 0.003 + 0.0001 for i, d in enumerate(days)}
    b_nan = dict(b1)
    b_nan[days[10]] = float("nan")
    c_ok = {d: math.sin(i * 0.21) * 0.004 + 0.0003 for i, d in enumerate(days)}
    c_nan = dict(c_ok)
    c_nan[days[25]] = float("nan")

    series_map = {"B1": b1, "B2": b2, "B_NAN": b_nan, "C_OK": c_ok, "C_NAN": c_nan}
    monkeypatch.setattr(
        pnl_store, "read_parquet_series_map",
        lambda _dir, alpha_ids=None: {aid: series_map[aid] for aid in (alpha_ids or []) if aid in series_map},
    )

    argv = (
        "--research-dir", str(tmp_path), "book", "impact",
        "C_OK", "C_NAN", "--book-ids", "B1", "B2", "B_NAN",
        "--vs-ids", "B1", "--joint", "--min-overlap", "200",
    )
    code_np, doc_np = _invoke(*argv)
    assert code_np == 0 and doc_np["ok"] is True

    by_id = {row["alpha_id"]: row for row in doc_np["data"]["candidates"]}
    assert by_id["C_NAN"]["pnl_sharpe"] == 0.0
    assert by_id["C_NAN"]["rho_book_vol"] == 0.0
    assert all(p["r"] == 0.0 for p in by_id["C_NAN"]["top3_peers"])
    assert by_id["C_NAN"]["vs_corrs"]["B1"] == 0.0
    # B_NAN gets 0.0 peer correlation while B1 and B2 keep finite non-zero correlations with C_OK
    c_ok_peers = {p["alpha_id"]: p["r"] for p in by_id["C_OK"]["top3_peers"]}
    assert c_ok_peers["B_NAN"] == 0.0
    assert c_ok_peers["B1"] != 0.0

    # n < 2 edge cases on low-level helpers
    assert alphas._series_stats_np(np.array([0.01])) == (0.0, 0.0, 0.0)
    assert alphas._pearson_np(np.array([0.01]), np.array([0.02])) == 0.0
    assert alphas._peer_correlations_np(np.array([0.01]), np.array([[0.02], [0.03]])).tolist() == [0.0, 0.0]


def test_runs_prefix_and_flat_mode(tmp_path):
    """runs --prefix --flat must filter before limit and emit train-only per-arm rows."""
    engine = state_machine.StateMachineEngine(tmp_path)
    spec_a = {
        "name": "d08-y2-alpha",
        "design": "explore",
        "idea": "test flat runs",
        "family": "other",
        "arms": [{"label": "arm_a", "expression": "rank(close)", "settings": {"region": "USA"}}],
    }
    spec_b = {
        "name": "other-run",
        "design": "explore",
        "idea": "other",
        "family": "other",
        "arms": [{"label": "arm_b", "expression": "rank(open)", "settings": {"region": "USA"}}],
    }
    ra = engine.propose(spec_a)["run_id"]
    engine.propose(spec_b)
    doc = engine.load_run_raw(ra)
    doc["rows"] = [{
        "label": "arm_a", "alpha_id": "X123", "status": "COMPLETE",
        "train_sharpe": 3.5, "train_fitness": 2.9, "train_turnover": 0.08, "train_margin": 0.0025,
        "test_sharpe": 9.99,  # must NOT leak in --flat
        "error": None,
    }]
    engine.save_run(doc)

    code, out = _invoke("--research-dir", str(tmp_path), "runs", "--prefix", "d08-y2-", "--flat")
    assert code == 0 and out["ok"] is True
    assert out["data"]["count"] == 1
    run = out["data"]["runs"][0]
    assert run["name"] == "d08-y2-alpha"
    assert run["arms"][0]["alpha_id"] == "X123"
    assert run["arms"][0]["train_margin_bp"] == 25.0
    assert "test_sharpe" not in run["arms"][0]


def test_catalog_fields_local_filters_and_sorting(tmp_path, monkeypatch):
    """catalog fields --min-cov --max-alphas --sort-by must filter and sort before --limit."""
    sample_fields = [
        {"id": "f_crowded", "type": "MATRIX", "coverage": 0.99, "alphaCount": 500, "userCount": 200},
        {"id": "f_lowcov", "type": "MATRIX", "coverage": 0.40, "alphaCount": 5, "userCount": 2},
        {"id": "f_good_b", "type": "MATRIX", "coverage": 0.85, "alphaCount": 40, "userCount": 15},
        {"id": "f_good_a", "type": "MATRIX", "coverage": 0.90, "alphaCount": 12, "userCount": 5},
    ]
    monkeypatch.setattr(catalog, "_catalog_access", lambda _args: object())
    monkeypatch.setattr(ml, "get_datafields", lambda *_a, **_kw: sample_fields)

    code, out = _invoke(
        "--research-dir", str(tmp_path), "catalog", "fields", "demo_ds",
        "--min-cov", "0.7", "--max-alphas", "100", "--sort-by", "alphas", "--limit", "1",
    )
    assert code == 0 and out["ok"] is True
    assert out["data"]["count"] == 1
    assert out["data"]["fields"][0]["id"] == "f_good_a"


def test_runtime_parse_id_list_deduplicates_preserving_order():
    from research_app import runtime

    assert runtime.parse_id_list(None) == []
    assert runtime.parse_id_list([]) == []
    assert runtime.parse_id_list("A1, B2 A1") == ["A1", "B2"]
    assert runtime.parse_id_list(["A1,B2", " B2  C3 ", "A1", ""]) == ["A1", "B2", "C3"]


def test_runtime_load_criteria_overrides_merges_valid_and_refuses_malformed(tmp_path):
    import pytest
    from research_app import runtime

    defaults = {"a": 1, "b": 2}
    missing = tmp_path / "missing.json"
    criteria, source = runtime.load_criteria_overrides(str(missing), defaults, "demo criteria")
    assert criteria == defaults
    assert source == "defaults"

    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps({"a": 99, "ignored": 123}), encoding="utf-8")
    criteria, source = runtime.load_criteria_overrides(str(valid), defaults, "demo criteria")
    assert criteria == {"a": 99, "b": 2}
    assert source == str(valid)

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[1, 2, 3]", encoding="utf-8")
    criteria, source = runtime.load_criteria_overrides(str(non_dict), defaults, "demo criteria")
    assert criteria == defaults
    assert source == "defaults"

    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match=r"demo criteria .* is unreadable:"):
        runtime.load_criteria_overrides(str(bad), defaults, "demo criteria")
    with pytest.raises(ValueError, match=r"demo criteria .* is unreadable \(.*\); try --flag"):
        runtime.load_criteria_overrides(str(bad), defaults, "demo criteria", hint="try --flag")

