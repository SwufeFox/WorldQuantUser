"""Parity and no-load_entries regression tests for all 17 migrated CLI/book call sites."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import datetime
import json
from pathlib import Path
import sys
from unittest import mock

import pytest

import alpha_registry
import machine_lib as ml
import registry_index
import research_paths
from research_app import (
    alphas,
    brief,
    buffer_cmd,
    exp_compare,
    feed,
    independence,
    pairs,
    prune,
    superalpha,
)
from research_app.runtime import CliError

_TOOLS_DIR = str(Path(__file__).resolve().parents[1] / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import aqp_strategy_maps  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return str(path)


def _warm_index(registry_path: str) -> None:
    with alpha_registry.indexed_registry(registry_path) as index:
        assert index is not None


def _make_daily_pnl(days: int = 260, *, phase: float = 0.0, scale: float = 1.0) -> dict[str, float]:
    import math

    start = datetime.date(2021, 1, 1)
    out = {}
    for idx in range(days):
        day = (start + datetime.timedelta(days=idx)).isoformat()
        out[day] = round(scale * (0.002 + 0.01 * math.sin(0.15 * idx + phase)), 6)
    return out


def _write_pnl(pnl_dir: Path, alpha_id: str, series: dict[str, float]) -> None:
    pnl_dir.mkdir(parents=True, exist_ok=True)
    (pnl_dir / f"{alpha_id}.json").write_text(json.dumps(series), encoding="utf-8")


def _assert_no_load_entries():
    return mock.patch.object(
        alpha_registry,
        "load_entries",
        side_effect=AssertionError("migrated caller must not fall back to load_entries()"),
    )


def _fallback_mode():
    return mock.patch.object(
        alpha_registry,
        "indexed_registry",
        return_value=nullcontext(None),
    )


def test_index_version_unchanged():
    assert registry_index._INDEX_VERSION == 5


def test_1_require_candidate_eligible_indexed_and_fallback(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "k1", "alpha_id": "DIAG1", "role": "diagnostic", "status": "COMPLETE"},
        {"key": "k2", "alpha_id": "CAND1", "role": "candidate", "status": "COMPLETE"},
    ])
    _warm_index(reg)

    with _assert_no_load_entries():
        ok = alpha_registry.require_candidate_eligible([{"alpha_id": "CAND1"}], registry_path=reg)
        assert ok == [{"alpha_id": "CAND1"}]
        with pytest.raises(ValueError, match="diagnostic"):
            alpha_registry.require_candidate_eligible([{"alpha_id": "DIAG1"}], registry_path=reg)

    with _fallback_mode():
        assert alpha_registry.require_candidate_eligible([{"alpha_id": "CAND1"}], registry_path=reg) == ok
        with pytest.raises(ValueError, match="diagnostic"):
            alpha_registry.require_candidate_eligible([{"alpha_id": "DIAG1"}], registry_path=reg)


def test_2_and_3_candidate_role_and_reject_quick_simulation(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "k_diag", "alpha_id": "DUP_DIAG", "role": "diagnostic", "status": "COMPLETE"},
        {"key": "k_cand", "alpha_id": "DUP_DIAG", "role": "candidate", "status": "COMPLETE"},
        {"key": "k_ok", "alpha_id": "OK1", "role": "candidate", "status": "COMPLETE"},
        {"key": "k_q1", "alpha_id": "QUICK1", "status": "COMPLETE",
         "settings": {"simulationMode": "QUICK"}},
        {"key": "k_q2", "alpha_id": "QUICK1", "status": "COMPLETE",
         "settings": {"simulationMode": "FULL"}},
        {"key": "k_f1", "alpha_id": "FULL1", "status": "COMPLETE",
         "settings": {"simulationMode": "FULL"}},
    ])
    _warm_index(reg)

    # Call site 2: _candidate_role
    args_ok = argparse.Namespace(alpha_id="OK1", registry=reg)
    args_diag = argparse.Namespace(alpha_id="DUP_DIAG", registry=reg)
    with _assert_no_load_entries():
        indexed_role = alphas._candidate_role(args_ok)
        with pytest.raises(CliError, match="diagnostic"):
            alphas._candidate_role(args_diag, {"alpha_id": "DUP_DIAG", "role": "candidate"})
    with _fallback_mode():
        assert alphas._candidate_role(args_ok) == indexed_role
        with pytest.raises(CliError, match="diagnostic"):
            alphas._candidate_role(args_diag, {"alpha_id": "DUP_DIAG", "role": "candidate"})

    # Call site 3: _reject_quick_simulation
    args_q = argparse.Namespace(alpha_id="QUICK1", registry=reg)
    args_f = argparse.Namespace(alpha_id="FULL1", registry=reg)
    with _assert_no_load_entries():
        alphas._reject_quick_simulation(args_f, {"settings": {}})
        with pytest.raises(CliError, match="Quick Mode"):
            alphas._reject_quick_simulation(args_q, {"settings": {}})
    with _fallback_mode():
        alphas._reject_quick_simulation(args_f, {"settings": {}})
        with pytest.raises(CliError, match="Quick Mode"):
            alphas._reject_quick_simulation(args_q, {"settings": {}})


def test_4_cmd_alpha_explain_indexed_and_fallback(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "A1", "alpha_id": "A1", "status": "COMPLETE", "family": "momentum",
         "expression": "rank(close) + rank(volume)",
         "settings": {"universe": "TOP3000", "neutralization": "INDUSTRY", "decay": 4,
                      "truncation": 0.08, "delay": 1},
         "metrics": {"sharpe": 1.8, "fitness": 1.4, "turnover": 0.25, "returns": 0.12, "drawdown": 0.06}},
        {"key": "ABL1", "alpha_id": "ABL1", "status": "COMPLETE", "idea": "loo:leg1 of A1",
         "expression": "rank(close)", "metrics": {"sharpe": 1.2, "fitness": 0.9}},
        {"key": "BOOK1", "alpha_id": "BOOK1", "status": "ACTIVE",
         "expression": "rank(returns)", "metrics": {"sharpe": 1.6}},
    ])
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "A1", _make_daily_pnl(260, phase=0.0))
    _write_pnl(pnl_dir, "BOOK1", _make_daily_pnl(260, phase=1.2))
    _warm_index(reg)

    args = argparse.Namespace(alpha_id="A1", registry=reg, no_corr=False)
    missing_args = argparse.Namespace(alpha_id="NO_SUCH_ALPHA", registry=reg, no_corr=True)
    with mock.patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)):
        with _assert_no_load_entries():
            indexed = alphas.cmd_alpha_explain(args, None)
            with pytest.raises(CliError, match="no ledger entry"):
                alphas.cmd_alpha_explain(missing_args, None)
        with _fallback_mode():
            fallback = alphas.cmd_alpha_explain(args, None)
            with pytest.raises(CliError, match="no ledger entry"):
                alphas.cmd_alpha_explain(missing_args, None)
    assert indexed == fallback
    assert len(indexed["ablations_measured"]) == 1
    assert indexed["ablations_measured"][0]["alpha_id"] == "ABL1"
    assert indexed["book_correlation"]["available"] is True


def test_5_cmd_alpha_book_indexed_and_fallback(tmp_path):
    settings = ml.resolve_settings({"region": "USA", "universe": "TOP3000", "delay": 1})
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "k1", "alpha_id": "A1", "status": "ACTIVE", "expression": "rank(close)",
         "settings": settings, "metrics": {"sharpe": 1.5}, "mechanism": "m_first", "family": "momentum"},
        {"key": "k2", "alpha_id": "A1", "status": "ACTIVE", "expression": "rank(close)",
         "settings": settings, "metrics": {"sharpe": 1.6}, "mechanism": "m_second", "family": "reversal"},
        {"key": "k3", "alpha_id": "HASH_SRC", "status": "COMPLETE", "expression": "rank(volume)",
         "expression_hash": alpha_registry.expression_hash("rank(volume)", "FASTEXPR"),
         "settings": settings, "metrics": {"sharpe": 1.4}, "mechanism": "vol_mech", "family": "attention"},
    ])
    _warm_index(reg)

    platform_alphas = [
        {"id": "A1", "status": "ACTIVE", "regular": {"code": "rank(close)", "language": "FASTEXPR"},
         "is": {"sharpe": 1.5, "fitness": 1.2, "turnover": 0.2}},
        {"id": "A2_BY_HASH", "status": "ACTIVE", "regular": {"code": "rank(volume)", "language": "FASTEXPR"},
         "is": {"sharpe": 1.4, "fitness": 1.1, "turnover": 0.25}},
    ]
    args = argparse.Namespace(registry=reg, limit=50, check=None, income=False)
    with mock.patch.object(alphas, "with_session", return_value=platform_alphas):
        with _assert_no_load_entries():
            indexed = alphas.cmd_alpha_book(args, None)
        with _fallback_mode():
            fallback = alphas.cmd_alpha_book(args, None)
    assert indexed == fallback
    assert indexed["alphas"][0]["mechanism"] == "m_first"
    assert indexed["alphas"][1]["mechanism"] == "vol_mech"


def test_6_9_and_10_buffer_cmd_call_sites(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "B1", "alpha_id": "B1", "status": "ACTIVE", "expression": "rank(close)",
         "out_of_sample": {"test": {"startDate": "2022-01-01"}}},
        {"key": "S1", "alpha_id": "S1", "status": "COMPLETE", "expression": "rank(volume)",
         "out_of_sample": {"test": {"startDate": "2022-01-01"}}},
        {"key": "S2", "alpha_id": "S2", "status": "COMPLETE", "expression": "rank(returns)",
         "out_of_sample": {"test": {"startDate": "2022-01-01"}}},
    ])
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "B1", _make_daily_pnl(200, phase=0.0))
    _write_pnl(pnl_dir, "S1", _make_daily_pnl(200, phase=1.0))
    _write_pnl(pnl_dir, "S2", _make_daily_pnl(200, phase=2.0))
    shelf = tmp_path / "submit-buffer.jsonl"
    shelf_rows = [
        {"event": "shelved", "alpha_id": "S1", "status": "COMPLETE", "eligible": True,
         "train": {"sharpe": 1.6, "fitness": 1.3, "turnover": 0.2}},
        {"event": "shelved", "alpha_id": "S2", "status": "COMPLETE", "eligible": True,
         "train": {"sharpe": 1.5, "fitness": 1.2, "turnover": 0.25}},
    ]
    _write_jsonl(shelf, shelf_rows)
    _warm_index(reg)

    args = argparse.Namespace(buffer=str(shelf), registry=reg, max_correlation=0.7)
    with mock.patch.object(research_paths, "resolve", lambda *parts: str(tmp_path.joinpath(*parts))):
        # Call site 9: _book_evidence
        with _assert_no_load_entries():
            ev_indexed = buffer_cmd._book_evidence(args)
        with _fallback_mode():
            ev_fallback = buffer_cmd._book_evidence(args)
        assert ev_indexed == ev_fallback

        # Call site 6: shelf_submission_plan
        open_entries = buffer_cmd.open_shelf(shelf)
        with _assert_no_load_entries():
            plan_indexed = buffer_cmd.shelf_submission_plan(open_entries, args)
        with _fallback_mode():
            plan_fallback = buffer_cmd.shelf_submission_plan(open_entries, args)
        assert plan_indexed == plan_fallback

        # Call site 10: cmd_buffer_list
        with _assert_no_load_entries():
            list_indexed = buffer_cmd.cmd_buffer_list(args, None)
        with _fallback_mode():
            list_fallback = buffer_cmd.cmd_buffer_list(args, None)
        assert list_indexed == list_fallback


def test_7_cmd_ablate_ids_indexed_and_fallback(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "A1", "alpha_id": "A1", "status": "COMPLETE",
         "expression": "rank(close) + rank(volume)",
         "mechanism": "combo", "settings": {"decay": 4, "region": "USA", "universe": "TOP3000"}},
    ])
    _warm_index(reg)

    def _run(out_dir):
        args = argparse.Namespace(
            ids="A1,MISSING1", registry=reg, out_dir=str(out_dir), modes="full,loo",
            expr=None, file=None, decay=None, region=None, universe=None,
            neutralization=None, truncation=None, delay=None, test_period=None,
            pasteurization=None, nan_handling=None, unit_handling=None,
            max_trade=None, language=None, instrument_type=None,
            simulation_mode=None, visualization=None, out=None,
        )
        return exp_compare.cmd_ablate(args, None)

    with _assert_no_load_entries():
        indexed = _run(tmp_path / "out_idx")
    with _fallback_mode():
        fallback = _run(tmp_path / "out_fb")
    assert indexed["count"] == fallback["count"] == 3
    assert indexed["skipped"] == fallback["skipped"]
    idx_file = json.loads((tmp_path / "out_idx" / "A1-ablation.json").read_text(encoding="utf-8"))
    fb_file = json.loads((tmp_path / "out_fb" / "A1-ablation.json").read_text(encoding="utf-8"))
    assert idx_file == fb_file


def test_8_aqp_strategy_maps_alpha_annotations_indexed_and_fallback(tmp_path):
    reg_path = tmp_path / "alpha-registry.jsonl"
    reg = _write_jsonl(reg_path, [
        {"key": "A1", "alpha_id": "A1", "status": "ACTIVE",
         "expression": "rank(close)", "family": "momentum", "mechanism": "price_mom"},
        {"key": "OTHER", "alpha_id": "OTHER", "status": "COMPLETE",
         "expression": "rank(volume)", "family": "attention", "mechanism": "vol"},
    ])
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "A1", _make_daily_pnl(100, phase=0.0))
    _warm_index(reg)

    roster = {
        "rows": [{
            "id": "A1",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
            "train": {"start": "2021-01-01", "end": "2021-06-01", "sharpe": 1.5, "fitness": 1.2},
            "theme": "momentum", "aqp_tags": ["mom"], "tags_known": True,
        }],
    }
    with mock.patch.object(research_paths, "resolve", lambda *parts: str(tmp_path.joinpath(*parts))), \
            mock.patch.object(alpha_registry, "default_registry_path", return_value=reg):
        with _assert_no_load_entries():
            indexed = aqp_strategy_maps.alpha_annotations(roster)
        with _fallback_mode():
            fallback = aqp_strategy_maps.alpha_annotations(roster)
    assert indexed == fallback
    assert indexed[0][0]["family"] == "momentum"


def test_11_cmd_health_indexed_and_fallback(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "B1", "alpha_id": "B1", "status": "ACTIVE", "family": "momentum",
         "out_of_sample": {"test": {"startDate": "2023-01-01"}}},
        {"key": "B2", "alpha_id": "B2", "status": "SUBMITTED", "family": "quality",
         "out_of_sample": {"test": {"startDate": "2023-01-01"}}},
        {"key": "P1", "alpha_id": "P1", "status": "COMPLETE", "family": "other"},
    ])
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "B1", _make_daily_pnl(200, phase=0.0))
    _write_pnl(pnl_dir, "B2", _make_daily_pnl(200, phase=1.4))
    _warm_index(reg)

    args = argparse.Namespace(
        registry=reg, pool=False, window="train", train_end="2023-01-01",
        min_overlap=50, limit=10, gate=0.70, min_marginal=0.3, min_sharpe=1.0,
    )
    with mock.patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)):
        with _assert_no_load_entries():
            indexed = brief.cmd_health(args, None)
        with _fallback_mode():
            fallback = brief.cmd_health(args, None)
    assert indexed == fallback
    assert indexed["count"] == 2


def test_12_and_13_independence_reports_indexed_and_fallback(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "B1", "alpha_id": "B1", "status": "ACTIVE"},
        {"key": "B2", "alpha_id": "B2", "status": "SUBMITTED"},
        {"key": "CAND", "alpha_id": "CAND", "status": "COMPLETE"},
    ])
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "B1", _make_daily_pnl(280, phase=0.0))
    _write_pnl(pnl_dir, "B2", _make_daily_pnl(280, phase=1.1))
    _write_pnl(pnl_dir, "CAND", _make_daily_pnl(280, phase=2.2))
    _warm_index(reg)

    # Call site 12: marginal_report
    with _assert_no_load_entries():
        m_idx = independence.marginal_report("CAND", registry_path=reg, pnl_dir=str(pnl_dir))
    with _fallback_mode():
        m_fb = independence.marginal_report("CAND", registry_path=reg, pnl_dir=str(pnl_dir))
    assert m_idx == m_fb

    # Call site 13: independence_report
    with _assert_no_load_entries():
        i_idx = independence.independence_report(registry_path=reg, pnl_dir=str(pnl_dir))
    with _fallback_mode():
        i_fb = independence.independence_report(registry_path=reg, pnl_dir=str(pnl_dir))
    assert i_idx == i_fb


def test_14_and_15_pairs_and_prune_indexed_and_fallback(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "BOOK1", "alpha_id": "BOOK1", "status": "ACTIVE", "expression": "rank(close)",
         "metrics": {"sharpe": 1.6, "fitness": 1.4, "returns": 0.08, "turnover": 0.2,
                     "longCount": 100, "shortCount": 100}},
        {"key": "POOL1", "alpha_id": "POOL1", "status": "COMPLETE", "expression": "rank(volume)",
         "metrics": {"sharpe": 1.3, "fitness": 1.1, "returns": 0.06, "turnover": 0.2,
                     "longCount": 100, "shortCount": 100}},
        {"key": "POOL2", "alpha_id": "POOL2", "status": "COMPLETE", "expression": "rank(open)",
         "metrics": {"sharpe": 0.4, "fitness": 0.3, "returns": 0.02, "turnover": 0.2,
                     "longCount": 100, "shortCount": 100}},
        {"key": "UNCACHED", "alpha_id": "UNCACHED", "status": "COMPLETE", "expression": "rank(high)",
         "metrics": {"sharpe": 1.9, "fitness": 1.7}},
    ])
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "BOOK1", _make_daily_pnl(180, phase=0.0))
    _write_pnl(pnl_dir, "POOL1", _make_daily_pnl(180, phase=1.1))
    _write_pnl(pnl_dir, "POOL2", _make_daily_pnl(180, phase=2.3))
    _warm_index(reg)

    # Call site 14: pairs.cmd_pairs
    pairs_args = argparse.Namespace(
        registry=reg, min_leg_sharpe=None, max_leg_sharpe=None,
        max_book_rho=0.95, min_marginal=None, min_composite_sharpe=None,
        min_support_ratio=None, plain_legs=False, rank="marginal", limit=10,
    )
    with mock.patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)):
        with _assert_no_load_entries():
            p_idx = pairs.cmd_pairs(pairs_args, None)
        with _fallback_mode():
            p_fb = pairs.cmd_pairs(pairs_args, None)
    assert p_idx == p_fb
    assert p_idx["pool"] == 2

    # Call site 15: prune.cmd_prune
    prune_args = argparse.Namespace(
        registry=reg, criteria=None, set=None, show_criteria=False, apply=False, limit=10,
    )
    with mock.patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)):
        with _assert_no_load_entries():
            pr_idx = prune.cmd_prune(prune_args, None)
        with _fallback_mode():
            pr_fb = prune.cmd_prune(prune_args, None)
    assert pr_idx == pr_fb
    assert pr_idx["kept"] == 2
    assert pr_idx["dropped"] == 1


def test_16_superalpha_assess_super_readiness_indexed_and_fallback(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "REG1", "alpha_id": "REG1", "status": "ACTIVE", "type": "REGULAR",
         "settings": {"region": "USA"}},
        {"key": "SUP1", "alpha_id": "SUP1", "status": "ACTIVE", "type": "SUPER",
         "settings": {"region": "USA"}},
        {"key": "OTHER1", "alpha_id": "OTHER1", "status": "COMPLETE", "type": "REGULAR",
         "settings": {"region": "USA"}},
    ])
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "REG1", _make_daily_pnl(100, phase=0.0))
    _write_pnl(pnl_dir, "SUP1", _make_daily_pnl(100, phase=1.0))
    _warm_index(reg)

    with _assert_no_load_entries():
        idx = superalpha.assess_super_readiness(["USA"], research_dir=tmp_path, pnl_dir=pnl_dir, min_days=60)
    with _fallback_mode():
        fb = superalpha.assess_super_readiness(["USA"], research_dir=tmp_path, pnl_dir=pnl_dir, min_days=60)
    assert idx == fb
    assert len(idx["regions"]) == 1
    assert idx["regions"][0]["region"] == "USA"


def test_17_cmd_feed_action_indexed_and_fallback(tmp_path):
    rows = [
        {"key": f"trial-{i}", "alpha_id": f"T{i}",
         "status": "ACTIVE" if i == 0 else "COMPLETE",
         "expression": "rank(news_sentiment)", "verdict": "falsified",
         "mechanism": f"mech-{i}", "note": f"note-{i}", "batch": "b1"}
        for i in range(7)
    ]
    rows.append({"key": "err-1", "alpha_id": "E1", "status": "ERROR",
                 "expression": "rank(news_sentiment)", "verdict": "no_go"})
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", rows)
    _warm_index(reg)

    papers = [{"title": "News sentiment and earnings", "abstract": "news sentiment shocks",
               "source": "arxiv", "url": "https://example.org/p1", "year": 2025}]

    def _fake_cmd_feed(args, _sink, _compact=False, _ledger_context=None):
        items = []
        for paper in papers:
            item = dict(paper)
            if _ledger_context is not None:
                item.update(_ledger_context(paper))
            items.append(item)
        return {"items": items, "next_actions": [], "note": "base."}

    args = argparse.Namespace(registry=reg, summary=False)
    with mock.patch.object(feed, "cmd_feed", side_effect=_fake_cmd_feed):
        with _assert_no_load_entries():
            idx = feed.cmd_feed_action(args, None)
        with _fallback_mode():
            fb = feed.cmd_feed_action(args, None)
    assert idx == fb
    assert idx["registry"]["entries"] == 8
    assert idx["items"][0]["book_exposure"]["count"] == 1
    assert idx["items"][0]["prior_trials"]["count"] == 7
    assert idx["items"][0]["prior_trials"]["ledger_entries"] == 8
    assert idx["items"][0]["prior_trials"]["evidence_shown"] == 5
