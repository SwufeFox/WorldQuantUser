"""Offline tests for research ergonomics: FULL multi-arm slots, GLB caps, audit, book-impact, runs --flat, catalog filters."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from unittest import mock

import machine_lib as ml
import pnl_store
import simulation_capabilities
import simulation_slots
from research_app import alphas, app, catalog, sm_workers, state_machine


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

    code, doc = _invoke("--research-dir", str(tmp_path), "alpha", "audit", "A_FAIL", "A_PASS", "--workers", "1")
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
        "--research-dir", str(tmp_path), "alpha", "book-impact", "C_DUP", "C_ORTHO",
        "--book-ids", "B1", "B2", "--vs-ids", "B1", "--joint", "--min-overlap", "200",
    )
    assert code == 0 and doc["ok"] is True
    data = doc["data"]
    assert data["book"]["count"] == 2
    assert data["candidates"][0]["alpha_id"] == "C_ORTHO"
    assert data["candidates"][0]["delta_s_vol"] > data["candidates"][1]["delta_s_vol"]
    assert data["candidates"][1]["vs_corrs"]["B1"] == 1.0
    assert data["joint"]["alpha_ids"] == ["C_ORTHO", "C_DUP"]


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

