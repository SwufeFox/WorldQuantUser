"""End-to-end offline tests for unified pre-sim gating, offline/live preflight, auth sync, and normalized CLI routing."""

from __future__ import annotations

import io
import json
import math
from contextlib import redirect_stdout

import alpha_registry
import machine_lib as ml
import pnl_store
import prior_gate
from research_app import account, app, consultant_scope


def _invoke(*argv: str):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = app.main(list(argv))
    return code, json.loads(buf.getvalue())


def test_wave_gate_and_propose_gate_filter_bloated_duplicates_and_preserve_control(tmp_path):
    """Built-in presim_gate must drop >max_ops & prior_gate exact repeats, preserve control arms, and rank top-N."""
    # Seed ledger + migrate prior_gate SQLite store with an exact-repeat arm
    reg = tmp_path / "alpha-registry.jsonl"
    alpha_registry.record_entry(
        {
            "alpha_id": "SEEN1",
            "status": "UNSUBMITTED",
            "expression": "rank(close)",
            "settings": {
                "region": "USA",
                "universe": "TOP3000",
                "delay": 1,
                "neutralization": "SUBINDUSTRY",
                "decay": 4,
                "truncation": 0.08,
                "instrumentType": "EQUITY",
            },
            "metrics": {"train": {"sharpe": 1.1, "fitness": 0.9, "turnover": 0.15}},
        },
        str(reg),
    )
    with redirect_stdout(io.StringIO()):
        assert prior_gate.main(["--research-dir", str(tmp_path), "migrate"]) == 0

    spec_path = tmp_path / "spec.json"
    spec_doc = {
        "name": "unified-gate-test",
        "idea": "Test unified pre-simulation gate and top-N ranking while keeping control arm.",
        "design": "add",
        "settings": {
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "neutralization": "SUBINDUSTRY",
            "decay": 4,
            "truncation": 0.08,
            "instrumentType": "EQUITY",
            "testPeriod": "P1Y",
        },
        "arms": [
            # Control arm matches SEEN1 in prior_gate, must still be preserved because design=="control"
            {
                "label": "control",
                "design": "control",
                "expression": "rank(close)",
                "economic_relation": "baseline closing level rank",
            },
            # Exact duplicate non-control arm -> dropped by prior_gate / exact-repeat check
            {
                "label": "dup_arm",
                "design": "add",
                "expression": "rank(close)",
                "economic_relation": "duplicate closing rank",
            },
            # Bloated arm (> 4 ops when --max-ops 4) -> dropped by GM guard
            {
                "label": "bloated_arm",
                "design": "add",
                "expression": "rank(ts_mean(ts_delta(ts_zscore(ts_backfill(open, 20), 20), 5), 5))",
                "economic_relation": "over-engineered open drift",
            },
            # Clean arm 1
            {
                "label": "cand_vol",
                "design": "add",
                "expression": "rank(ts_mean(volume, 20))",
                "economic_relation": "smoothed liquidity rank",
            },
            # Clean arm 2
            {
                "label": "cand_vwap",
                "design": "add",
                "expression": "rank(vwap / close)",
                "economic_relation": "intraday vwap to close ratio",
            },
        ],
    }
    spec_path.write_text(json.dumps(spec_doc, indent=2), encoding="utf-8")
    emitted_path = tmp_path / "gated.json"

    code, out = _invoke(
        "--research-dir", str(tmp_path),
        "wave", "gate", str(spec_path),
        "--max-ops", "4", "--top", "1", "--emit", str(emitted_path),
    )
    assert code == 0 and out["ok"] is True
    report = out["data"]
    assert report["input_arms"] == 5
    # control preserved + top 1 non-control candidate kept = 2 kept arms
    assert report["allowed_arms"] == 2
    rejected_labels = {r["label"] for r in report["rejected"]}
    assert "dup_arm" in rejected_labels
    assert "bloated_arm" in rejected_labels
    gated_doc = json.loads(emitted_path.read_text(encoding="utf-8"))
    kept_labels = [a["label"] for a in gated_doc["arms"]]
    assert "control" in kept_labels and len(kept_labels) == 2

    # wave run --gate --top 1 --dry-run works in one step without intermediate file
    code_wr, out_wr = _invoke(
        "--research-dir", str(tmp_path),
        "wave", "run", str(spec_path),
        "--gate", "--max-ops", "4", "--top", "1", "--dry-run",
    )
    assert code_wr == 0 and out_wr["ok"] is True
    assert out_wr["data"]["gate"]["allowed_arms"] == 2
    assert out_wr["data"]["scheduled_arms"] == 2

    # propose --gate --max-ops 4 --top 1 enqueues the gated 2-arm run directly into state machine
    code_pr, out_pr = _invoke(
        "--research-dir", str(tmp_path),
        "propose", str(spec_path),
        "--gate", "--max-ops", "4", "--top", "1",
    )
    assert code_pr == 0 and out_pr["ok"] is True
    assert out_pr["data"]["gate"]["allowed_arms"] == 2
    assert out_pr["data"]["execution"]["total"] == 2


def test_alpha_preflight_offline_zero_http_and_self_corr_local(tmp_path, monkeypatch):
    """alpha preflight --offline must screen IS metrics, net Sharpe, book corr, PP budget & description with 0 HTTP."""
    # Forbid any network session loading in --offline mode
    monkeypatch.setattr(ml, "load_session", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("HTTP forbidden")))

    pnl_dir = tmp_path / "pnl"
    days = [f"2021-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(240)]
    book_pnl = {d: math.sin(i * 0.13) * 0.003 + 0.0003 for i, d in enumerate(days)}
    cand_go_pnl = {d: math.cos(i * 0.19) * 0.004 + 0.0005 for i, d in enumerate(days)}
    cand_dup_pnl = dict(book_pnl)
    for aid, smap in (("BOOK1", book_pnl), ("CAND_GO", cand_go_pnl), ("CAND_DUP", cand_dup_pnl)):
        pnl_store.write_pnl(pnl_dir, aid, smap, {"complete": True, "points": len(smap)})

    valid_desc = (
        "Idea:\n- Orthogonal liquidity-adjusted corporate asset efficiency captures under-followed quality.\n\n"
        "Rationale for data used:\n- fnd6_assets: total reported balance-sheet assets.\n\n"
        "Rationale for operators used:\n- rank: normalizes cross-sectional firm scale."
    )
    reg = tmp_path / "alpha-registry.jsonl"
    for entry in (
        {
            "alpha_id": "BOOK1",
            "status": "ACTIVE",
            "expression": "rank(open)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "neutralization": "SUBINDUSTRY"},
            "metrics": {"train": {"sharpe": 1.8, "fitness": 1.4, "turnover": 0.12, "margin": 0.0015}},
        },
        {
            "alpha_id": "CAND_GO",
            "status": "UNSUBMITTED",
            "name": "USA_Fnd6_Assets_1Pyr",
            "category": "FUNDAMENTAL",
            "tags": ["1pyr", "usa"],
            "description": valid_desc,
            "expression": "rank(fnd6_assets)",
            "settings": {
                "region": "USA", "universe": "TOP3000", "delay": 1,
                "neutralization": "SUBINDUSTRY", "simulationMode": "FULL",
            },
            "metrics": {"train": {"sharpe": 2.4, "fitness": 2.1, "turnover": 0.10, "margin": 0.0018}},
            "checks": {
                "LOW_SHARPE": {"result": "PASS", "value": 2.4, "limit": 1.58},
                "MATCHES_PYRAMID": {"result": "PASS", "effective": 1, "multiplier": 1.5,
                                    "pyramids": [{"name": "USA/D1/FUNDAMENTAL", "multiplier": 1.5}]},
            },
        },
        {
            "alpha_id": "CAND_DUP",
            "status": "UNSUBMITTED",
            "expression": "rank(open)",
            "settings": {
                "region": "USA", "universe": "TOP3000", "delay": 1,
                "neutralization": "SUBINDUSTRY", "simulationMode": "FULL",
            },
            "metrics": {"train": {"sharpe": 1.6, "fitness": 1.2, "turnover": 0.12, "margin": 0.0015}},
        },
    ):
        alpha_registry.record_entry(entry, str(reg))

    code_go, doc_go = _invoke(
        "--research-dir", str(tmp_path),
        "alpha", "preflight", "CAND_GO", "--offline", "--require-1pyr", "--require-description",
    )
    assert code_go == 0 and doc_go["ok"] is True
    assert doc_go["data"]["verdict"] == "GO"
    assert doc_go["data"]["mode"] == "offline"
    assert doc_go["data"]["ready"] is True
    assert doc_go["data"]["results"][0]["metrics"]["net_sharpe_10bp"] > 1.0

    code_dup, doc_dup = _invoke(
        "--research-dir", str(tmp_path),
        "alpha", "preflight", "CAND_DUP", "--offline",
    )
    assert code_dup == 1 and doc_dup["data"]["verdict"] == "NO-GO"
    assert any(item["name"] == "LOCAL_SELF_CORRELATION" for item in doc_dup["data"]["results"][0]["nogo"])


def test_auth_sync_and_brief_sync_ground_consultant_workspace(tmp_path, monkeypatch):
    """auth sync and brief --sync must pull official pyramids, leaderboard, income, and themes in one session."""
    monkeypatch.setattr(account, "ml", ml)
    monkeypatch.setattr(
        consultant_scope,
        "sync_official_pyramids",
        lambda _s, **kw: {
            "snapshot_path": str(tmp_path / "pyramid-gaps-live.json"),
            "pyramid_summary": {"lit_count": 12, "two_of_three_count": 4, "blank_count": 20},
            "errors": [],
        },
    )
    monkeypatch.setattr(
        ml,
        "request_json",
        lambda _s, _m, path, **_kw: {
            "dateStarted": "2025-06-01",
            "leaderboard": {"valueFactor": 0.92, "combinedOsmosisRank": 18},
        }
        if path == "/users/self/consultant"
        else {},
    )
    from research_app import book_state, runtime

    monkeypatch.setattr(book_state, "income_readiness", lambda _s: {"active_count": 34, "ready": True})
    monkeypatch.setattr(runtime, "with_session", lambda _args, work, **_kw: work(object()))

    code, doc = _invoke("--research-dir", str(tmp_path), "auth", "sync")
    assert code == 0 and doc["ok"] is True
    assert doc["data"]["pyramids"]["pyramid_summary"]["lit_count"] == 12
    assert doc["data"]["leaderboard"]["leaderboard"]["valueFactor"] == 0.92
    assert doc["data"]["income"]["active_count"] == 34

    code_b, doc_b = _invoke("--research-dir", str(tmp_path), "brief", "--sync")
    assert code_b == 0 and doc_b["ok"] is True
    assert doc_b["data"]["consultant_sync"]["leaderboard"]["leaderboard"]["combinedOsmosisRank"] == 18


def test_catalog_mine_unused_only_and_gm_subcommands(tmp_path, monkeypatch):
    """catalog mine --unused-only and unified gm subcommands must route cleanly."""
    from research_app import catalog, gm_suite

    monkeypatch.setattr(catalog, "cmd_catalog_unused", lambda _args, _sink: {"datasets": [{"dataset": "fnd6", "unused": 5}]})
    code_m, doc_m = _invoke("--research-dir", str(tmp_path), "catalog", "mine", "--unused-only", "--top", "3")
    assert code_m == 0 and doc_m["ok"] is True
    assert doc_m["data"]["datasets"][0]["dataset"] == "fnd6"

    monkeypatch.setattr(
        gm_suite,
        "_tool_dispatch_map",
        lambda: {
            "prior": lambda argv: (print(json.dumps({"tool": "prior", "argv": argv})), 0)[1],
            "svd": lambda argv: (print(json.dumps({"tool": "svd", "argv": argv})), 0)[1],
            "rsm": lambda argv: (print(json.dumps({"tool": "rsm", "argv": argv})), 0)[1],
            "gm": lambda argv: (print(json.dumps({"tool": "gm", "argv": argv})), 0)[1],
        },
    )
    for sub_argv, expected_tool in (
        (["gm", "prior", "gems", "--region", "GLB"], "prior"),
        (["gm", "svd", "--book-svd"], "svd"),
        (["gm", "rsm", "--ledgers", "w.jsonl"], "rsm"),
        (["gm", "pyramids"], "gm"),
    ):
        rc, doc = _invoke("--research-dir", str(tmp_path), *sub_argv)
        assert rc == 0 and doc["ok"] is True
        assert doc["data"]["tool"] == expected_tool
