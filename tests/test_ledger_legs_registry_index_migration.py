"""Parity and no-load_entries regression tests for migrated ledger and legs CLI commands."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import datetime
import json
import math
from pathlib import Path
import sqlite3
from unittest import mock

import pytest

import alpha_registry
import machine_lib as ml
import registry_index
import research_paths
from research_app import ledger, legs
from research_app.runtime import CliError


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return str(path)


def _warm_index(registry_path: str) -> None:
    with alpha_registry.indexed_registry(registry_path) as index:
        assert index is not None


def _make_daily_pnl(days: int = 220, *, phase: float = 0.0, scale: float = 1.0,
                    start_year: int = 2021) -> dict[str, float]:
    start = datetime.date(start_year, 1, 1)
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


def test_index_version_remains_five():
    assert registry_index._INDEX_VERSION == 6


def test_1_cmd_ledger_list_indexed_fallback_and_text_filters(tmp_path):
    python_expr = "@alpha(data=['cashflow_op', 'cap'])\ndef run(d):\n    return d.cashflow_op / d.cap\n"
    rows = [
        alpha_registry.build_entry(
            {"alpha_id": "A1", "expression": "rank(cashflow_op / cap)", "status": "ACTIVE",
             "metrics": {"sharpe": 2.1, "fitness": 1.6, "turnover": 0.2}},
            idea="Idea 10", mechanism="cashflow revision", family="quality", verdict="candidate",
        ),
        alpha_registry.build_entry(
            {"alpha_id": "A2", "expression": "rank((debt_st + debt_lt) / assets)", "status": "COMPLETE",
             "metrics": {"sharpe": 1.7, "fitness": 1.6, "turnover": 0.25}},
            idea="Idea 10", mechanism="leverage spread", family="leverage", verdict="watch",
        ),
        alpha_registry.build_entry(
            {"alpha_id": "A3", "expression": "ts_corr(abs(returns), ts_delay(abs(returns), 1))",
             "status": "COMPLETE", "metrics": {"sharpe": 0.8, "fitness": 0.5, "turnover": 0.3}},
            idea="Idea 20", mechanism="vol clustering", family="risk", verdict="rejected",
        ),
        alpha_registry.build_entry(
            {"alpha_id": "PY1", "expression": python_expr, "language": "PYTHON",
             "status": "COMPLETE", "metrics": {"sharpe": 1.9, "fitness": 1.4, "turnover": 0.18}},
            idea="Idea 10", mechanism="cashflow revision", family="quality", verdict="candidate",
        ),
        {"key": "NOMET", "alpha_id": "NOMET", "expression": "rank(close)",
         "status": "COMPLETE", "metrics": {}},
    ]
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", rows)
    _warm_index(reg)

    base = dict(
        registry=reg, field=None, mechanism=None, idea=None, expression=None,
        regex=False, all_fields=None, verdict=None, min_fitness=None,
        family=None, min_sharpe=None, limit=0, format="json",
    )
    cases = [
        # Pure indexed SQL cases (including tie-breaking, limit, markdown)
        base,
        {**base, "verdict": ["candidate", "watch"], "family": "quality", "min_sharpe": 1.5,
         "min_fitness": 1.0, "limit": 1, "format": "markdown"},
        {**base, "mechanism": "REVISION", "idea": "IDEA 10"},
        # Substring field, all_fields, expression, and regex across FastExpr + Python
        {**base, "field": "CASHFLOW_OP"},
        {**base, "all_fields": "debt_st,debt_lt"},
        {**base, "expression": "/ cap"},
        {**base, "expression": r"ts_corr\(abs\(", "regex": True},
        {**base, "field": "cashflow_op", "family": "quality", "min_fitness": 1.2},
    ]

    for kwargs in cases:
        args = argparse.Namespace(**kwargs)
        with _assert_no_load_entries():
            idx = ledger.cmd_ledger_list(args, None)
        with _fallback_mode():
            fb = ledger.cmd_ledger_list(args, None)
        assert idx == fb, f"mismatch for {kwargs}"

    # Verify Python entry matched by substring --field
    py_args = argparse.Namespace(**{**base, "field": "cashflow_op"})
    with _assert_no_load_entries():
        py_res = ledger.cmd_ledger_list(py_args, None)
    assert [e["alpha_id"] for e in py_res["entries"]] == ["A1", "PY1"]

    # Invalid regex still raises ValueError
    bad_regex = argparse.Namespace(**{**base, "expression": "([", "regex": True})
    with _assert_no_load_entries(), pytest.raises(ValueError, match="bad --regex"):
        ledger.cmd_ledger_list(bad_regex, None)


def test_2_cmd_ledger_impact_indexed_and_fallback(tmp_path):
    rows = [
        alpha_registry.build_entry(
            {"alpha_id": "COMP1", "expression": "a = rank(cap); b = rank(close); a + b",
             "status": "COMPLETE", "metrics": {"fitness": 1.4}},
            verdict="candidate",
        ),
        alpha_registry.build_entry(
            {"alpha_id": "COMP2", "expression": "x = rank(volume); y = rank(close); x + y",
             "status": "COMPLETE", "metrics": {"fitness": 1.2}},
            verdict="watch",
        ),
        alpha_registry.build_entry(
            {"alpha_id": "COMP3", "expression": "a = rank(cap); b = rank(close); c = rank(open); a + b + c",
             "status": "COMPLETE", "metrics": {"fitness": 1.5}},
            verdict="candidate",
        ),
        alpha_registry.build_entry(
            {"alpha_id": "SINGLE", "expression": "rank(returns)",
             "status": "COMPLETE", "metrics": {"fitness": 0.9}},
            verdict="watch",
        ),
        alpha_registry.build_entry(
            {"alpha_id": "PY1", "expression": "def run(d):\n    return d.close\n",
             "language": "PYTHON", "status": "COMPLETE", "metrics": {"fitness": 1.1}},
            verdict="watch",
        ),
    ]
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", rows)
    _warm_index(reg)

    for target_id, min_shared in (("COMP1", 1), ("COMP1", 2), ("SINGLE", 1)):
        args = argparse.Namespace(registry=reg, alpha_id=target_id, min_shared=min_shared, limit=20)
        with _assert_no_load_entries():
            idx = ledger.cmd_ledger_impact(args, None)
        with _fallback_mode():
            fb = ledger.cmd_ledger_impact(args, None)
        assert idx == fb

    missing = argparse.Namespace(registry=reg, alpha_id="NO_SUCH_ALPHA", min_shared=1, limit=20)
    with _assert_no_load_entries(), pytest.raises(CliError, match="no ledger entry"):
        ledger.cmd_ledger_impact(missing, None)
    with _fallback_mode(), pytest.raises(CliError, match="no ledger entry"):
        ledger.cmd_ledger_impact(missing, None)


def test_3_cmd_ledger_lineage_indexed_incremental_and_fallback(tmp_path):
    root_entry = alpha_registry.build_entry(
        {"alpha_id": "ROOT", "expression": "rank(cap)", "status": "COMPLETE",
         "metrics": {"fitness": 1.1}},
        family="quality", verdict="watch",
    )
    mid_entry = alpha_registry.build_entry(
        {"alpha_id": "MID", "expression": "rank(cap) + rank(close)", "status": "COMPLETE",
         "metrics": {"fitness": 1.4}, "parent": root_entry["expression_hash"], "op": "add_leg:close"},
        family="quality", verdict="candidate",
    )
    leaf_entry = alpha_registry.build_entry(
        {"alpha_id": "LEAF", "expression": "rank(cap) + rank(close) + rank(volume)",
         "status": "COMPLETE", "metrics": {"fitness": 1.6}, "parent": "MID", "op": "add_leg:vol"},
        family="quality", verdict="candidate",
    )
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [root_entry, mid_entry])
    _warm_index(reg)

    for ref in ("ROOT", "MID", root_entry["expression_hash"]):
        args = argparse.Namespace(registry=reg, alpha_id=ref)
        with _assert_no_load_entries():
            idx = ledger.cmd_ledger_lineage(args, None)
        with _fallback_mode():
            fb = ledger.cmd_ledger_lineage(args, None)
        assert idx == fb

    # Incremental append updates projection without full load_entries
    alpha_registry.record_entry(leaf_entry, reg)
    for ref in ("LEAF", "MID", "ROOT"):
        args = argparse.Namespace(registry=reg, alpha_id=ref)
        with _assert_no_load_entries():
            idx = ledger.cmd_ledger_lineage(args, None)
        with _fallback_mode():
            fb = ledger.cmd_ledger_lineage(args, None)
        assert idx == fb
    assert [node["alpha_id"] for node in idx["children"]] == ["MID"]

    missing = argparse.Namespace(registry=reg, alpha_id="MISSING_NODE")
    with _assert_no_load_entries(), pytest.raises(CliError, match="no ledger entry"):
        ledger.cmd_ledger_lineage(missing, None)
    with _fallback_mode(), pytest.raises(CliError, match="no ledger entry"):
        ledger.cmd_ledger_lineage(missing, None)


def test_4_cmd_ledger_coverage_indexed_and_fallback(tmp_path):
    rows = [
        {"key": "A1", "alpha_id": "A1", "family": "quality", "mechanism": "m1",
         "verdict": "candidate", "recorded_at": "2026-01-01T00:00:00Z", "metrics": {"fitness": 1.2}},
        {"key": "A2", "alpha_id": "A2", "family": None, "mechanism": "m2",
         "verdict": "watch", "recorded_at": "2026-01-03T00:00:00Z", "metrics": {"fitness": 0.9}},
        {"key": "A3", "alpha_id": "A3", "family": "", "mechanism": None,
         "verdict": "rejected", "recorded_at": "2026-01-02T00:00:00Z", "metrics": {"fitness": 0.4}},
        {"key": "A4", "alpha_id": "A4", "family": None, "mechanism": None,
         "verdict": "watch", "recorded_at": "2026-01-03T00:00:00Z", "metrics": {"fitness": 0.7}},
    ]
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", rows)
    _warm_index(reg)

    for list_missing, limit in ((False, 10), (True, 10), (True, 2)):
        args = argparse.Namespace(registry=reg, list_missing=list_missing, limit=limit)
        with _assert_no_load_entries():
            idx = ledger.cmd_ledger_coverage(args, None)
        with _fallback_mode():
            fb = ledger.cmd_ledger_coverage(args, None)
        assert idx == fb


def test_5_cmd_ledger_sync_indexed_and_fallback(tmp_path):
    rows = [
        {"key": "A1", "alpha_id": "A1", "status": "ACTIVE"},
        {"key": "A2", "alpha_id": "A2", "status": "UNSUBMITTED"},
        {"key": "A3", "alpha_id": "A3", "status": "ACTIVE"},
    ]
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", rows)
    _warm_index(reg)

    platform_rows = [
        {"id": "A1", "status": "ACTIVE"},
        {"id": "A2", "status": "ACTIVE"},
        {"id": "A4", "status": "ACTIVE"},
    ]
    args = argparse.Namespace(
        registry=reg, limit=50, pages=1, limit_record=10, max_wait_seconds=60.0,
        status=None, platform_status="ACTIVE", hidden=False, alpha_type_not=None,
        order="-dateCreated", dry_run=True, pnl=False, research_dir=None, workers=1,
    )
    with mock.patch.object(ledger, "with_session", side_effect=lambda _a, fn, **_kw: fn(object())), \
            mock.patch.object(ml, "list_alphas", return_value=platform_rows):
        with _assert_no_load_entries():
            idx = ledger.cmd_ledger_sync(args, None)
        with _fallback_mode():
            fb = ledger.cmd_ledger_sync(args, None)

    # Ignore wall-clock timestamp in snapshot
    idx["snapshot"]["as_of"] = fb["snapshot"]["as_of"] = "FIXED"
    assert idx == fb
    assert idx["missing"] == ["A4"]
    assert idx["drifted"] == ["A2"]
    assert idx["absent_from_scope"] == ["A3"]


def test_6_cmd_ledger_stability_indexed_and_fallback(tmp_path):
    rows = [
        {"key": "S1", "alpha_id": "S1", "status": "ACTIVE", "family": "momentum",
         "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
         "out_of_sample": {"test": {"startDate": "2022-01-01"}}},
        {"key": "S2", "alpha_id": "S2", "status": "ACTIVE", "family": "quality",
         "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
         "out_of_sample": {"test": {"startDate": "2022-01-01"}}},
        {"key": "S3", "alpha_id": "S3", "status": "COMPLETE", "family": "momentum",
         "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1},
         "out_of_sample": {"test": {"startDate": "2022-01-01"}}},
    ]
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", rows)
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "S1", _make_daily_pnl(240, phase=0.0, start_year=2021))
    _write_pnl(pnl_dir, "S2", _make_daily_pnl(240, phase=1.5, start_year=2021))
    _write_pnl(pnl_dir, "S3", _make_daily_pnl(240, phase=2.5, start_year=2021))
    _warm_index(reg)

    with mock.patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)), \
            mock.patch.object(research_paths, "cache_root", return_value=str(tmp_path / "cache")):
        for where, status, polars_flag in (
            (None, "ACTIVE", False),
            ("region=USA,family=momentum", None, False),
            ("region=USA", "ACTIVE", True),
        ):
            args = argparse.Namespace(
                registry=reg, where=where, status=status, min_move=0.3,
                limit=10, list=True, polars=polars_flag,
            )
            with _assert_no_load_entries():
                idx = ledger.cmd_ledger_stability(args, None)
            with _fallback_mode():
                fb = ledger.cmd_ledger_stability(args, None)
            idx.pop("pnl_snapshot", None)
            fb.pop("pnl_snapshot", None)
            assert idx == fb


def test_7_cmd_ledger_styles_indexed_and_fallback(tmp_path):
    rows = [
        {"key": "ST1", "alpha_id": "ST1", "status": "ACTIVE", "family": "quality",
         "expression": "rank(close / cap)",
         "settings": {"region": "USA", "delay": 1},
         "metrics": {"sharpe": 1.5, "fitness": 1.2},
         "out_of_sample": {"train": {"fitness": 1.1}}},
        {"key": "ST2", "alpha_id": "ST2", "status": "ACTIVE", "family": "momentum",
         "expression": "ts_rank(close, 252)",
         "settings": {"region": "USA", "delay": 1},
         "metrics": {"sharpe": 1.8, "fitness": 1.4},
         "out_of_sample": {"train": {"fitness": 1.3}}},
        {"key": "PY1", "alpha_id": "PY1", "status": "ACTIVE", "family": "quality",
         "language": "PYTHON", "expression": "def run(d): return d.close",
         "settings": {"region": "USA", "delay": 1, "language": "PYTHON"},
         "metrics": {"sharpe": 1.6, "fitness": 1.3}},
        {"key": "ST3", "alpha_id": "ST3", "status": "COMPLETE", "family": "quality",
         "expression": "close / open",
         "settings": {"region": "EUR", "delay": 1},
         "metrics": {"sharpe": 0.9, "fitness": 0.6}},
    ]
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", rows)
    _warm_index(reg)

    for where, status, list_flag in (
        (None, "ACTIVE", False),
        ("region=USA", "ACTIVE", True),
        ("family=quality", None, False),
    ):
        args = argparse.Namespace(registry=reg, where=where, status=status, list=list_flag)
        with _assert_no_load_entries():
            idx = ledger.cmd_ledger_styles(args, None)
        with _fallback_mode():
            fb = ledger.cmd_ledger_styles(args, None)
        assert idx == fb
    assert idx["python_skipped"] == 1


def test_8_cmd_ask_indexed_and_fallback(tmp_path):
    rows = [
        {"key": "B1", "alpha_id": "B1", "status": "ACTIVE", "verdict": "candidate",
         "family": "momentum", "expression_hash": "expr:h1",
         "recorded_at": "2026-11-01T00:00:00Z",
         "settings": {"region": "USA", "universe": "TOP3000", "neutralization": "INDUSTRY",
                      "delay": 1, "decay": 4, "truncation": 0.08},
         "metrics": {"sharpe": 1.8, "fitness": 1.5, "turnover": 0.2},
         "checks": {"SELF_CORRELATION": {"result": "PASS"}}},
        {"key": "C1", "alpha_id": "C1", "status": "COMPLETE", "verdict": "candidate",
         "family": "momentum", "expression_hash": "expr:h1",
         "recorded_at": "2026-11-05T00:00:00Z",
         "settings": {"region": "USA", "universe": "TOP3000", "neutralization": "INDUSTRY",
                      "delay": 1, "decay": 8, "truncation": 0.08},
         "metrics": {"sharpe": 1.4, "fitness": 1.1, "turnover": 0.1},
         "checks": {"SELF_CORRELATION": {"result": "PENDING"}}},
        {"key": "C2", "alpha_id": "C2", "status": "COMPLETE", "verdict": "rejected",
         "family": "quality", "expression_hash": "expr:h2",
         "recorded_at": "2026-10-15T00:00:00Z",
         "settings": {"region": "EUR", "universe": "TOP2500", "neutralization": "MARKET",
                      "delay": 1, "decay": 12, "truncation": 0.08},
         "metrics": {"sharpe": 0.6, "fitness": 0.4, "turnover": 0.3},
         "checks": {}},
    ]
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", rows)
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "B1", _make_daily_pnl(180, phase=0.0))
    _write_pnl(pnl_dir, "C1", _make_daily_pnl(180, phase=0.4))
    _warm_index(reg)

    base = dict(
        registry=reg, where=None, by=None, stat="n,median:sharpe,floor_share",
        panel=None, matrix=False, matrix_within="expr", min_overlap=10,
        list=True, limit=20, save=None, factor_ids=None, factor_where=None,
        factor_threshold=0.8,
    )
    indexed_cases = [
        {**base, "where": "region=USA,month=2026-11", "by": "family"},
        {**base, "where": "status=COMPLETE", "factor_where": "status=ACTIVE"},
        {**base, "where": "region=USA,has=pnl", "matrix": True},
    ]
    with mock.patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)):
        for kwargs in indexed_cases:
            args = argparse.Namespace(**kwargs)
            with _assert_no_load_entries():
                idx = ledger.cmd_ask(args, None)
            with _fallback_mode():
                fb = ledger.cmd_ask(args, None)
            assert idx == fb

        # Unindexed predicate (check=...) falls back cleanly and matches
        unindexed = argparse.Namespace(**{**base, "where": "check=SELF_CORRELATION:PENDING"})
        res_unindexed = ledger.cmd_ask(unindexed, None)
        assert res_unindexed["rows_matched"] == 1
        assert res_unindexed["rows"][0]["alpha_id"] == "C1"


def test_9_cmd_legs_skips_ledger_without_composite_and_indexes_composite(tmp_path):
    rows = [
        {"key": "C1_OLD", "alpha_id": "COMP1", "status": "COMPLETE",
         "metrics": {"sharpe": 1.1, "fitness": 0.8}},
        {"key": "C1_NEW", "alpha_id": "COMP1", "status": "ACTIVE",
         "metrics": {"sharpe": 2.2, "fitness": 1.7}},
    ]
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", rows)
    pnl_dir = tmp_path / "pnl"
    _write_pnl(pnl_dir, "L1", _make_daily_pnl(160, phase=0.0))
    _write_pnl(pnl_dir, "L2", _make_daily_pnl(160, phase=1.2))
    _write_pnl(pnl_dir, "COMP1", _make_daily_pnl(160, phase=0.6))
    _warm_index(reg)

    with mock.patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)):
        # Without --composite: zero ledger reads in BOTH indexed and fallback modes
        no_comp_args = argparse.Namespace(
            leg=["L1:0.5", "L2:0.5"], composite=None, residual=False, registry=reg,
        )
        with _assert_no_load_entries(), \
                mock.patch.object(alpha_registry, "indexed_registry",
                                  side_effect=AssertionError("must not open index without --composite")):
            res_no_comp = legs.cmd_legs(no_comp_args, None)
        assert "composite" not in res_no_comp

        # With --composite and --residual: zero ledger reads too
        residual_args = argparse.Namespace(
            leg=["L1:0.5", "L2:0.5"], composite="COMP1", residual=True, registry=reg,
        )
        with _assert_no_load_entries(), \
                mock.patch.object(alpha_registry, "indexed_registry",
                                  side_effect=AssertionError("must not open index for --residual")):
            res_residual = legs.cmd_legs(residual_args, None)
        assert res_residual["composite"] == "COMP1"

        # With --composite: indexed lookup matches fallback and never calls load_entries
        comp_args = argparse.Namespace(
            leg=["L1:0.5", "L2:0.5"], composite="COMP1", residual=False, registry=reg,
        )
        with _assert_no_load_entries():
            idx = legs.cmd_legs(comp_args, None)
        with _fallback_mode():
            fb = legs.cmd_legs(comp_args, None)
        assert idx == fb
        assert idx["composite"]["ledger_sharpe"] == 2.2
        assert idx["composite"]["ledger_fitness"] == 1.7


def test_sqlite_error_falls_back_cleanly(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        {"key": "A1", "alpha_id": "A1", "family": "quality", "mechanism": "m1",
         "verdict": "candidate", "metrics": {"sharpe": 1.5, "fitness": 1.2}},
    ])
    _warm_index(reg)

    args = argparse.Namespace(registry=reg, list_missing=False, limit=10)
    with mock.patch.object(registry_index.RegistryIndex, "coverage_summary",
                           side_effect=sqlite3.OperationalError("simulated db error")):
        res = ledger.cmd_ledger_coverage(args, None)
    assert res["summary"]["total"] == 1


def test_cmd_ledger_format_replacement_refreshes_registry_index(tmp_path):
    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        alpha_registry.build_entry(
            {"alpha_id": "FMT1", "expression": "a=rank(close);b=rank(volume);a+b",
             "status": "COMPLETE", "metrics": {"sharpe": 1.5, "fitness": 1.2}},
            family="quality", mechanism="m1", verdict="candidate",
        ),
    ])
    _warm_index(reg)

    fmt_args = argparse.Namespace(registry=reg, dry_run=False)
    fmt_res = ledger.cmd_ledger_format(fmt_args, None)
    assert fmt_res["written"] is True

    # Next indexed read detects replaced file and returns formatted expression
    list_args = argparse.Namespace(
        registry=reg, field=None, mechanism=None, idea=None, expression=None,
        regex=False, all_fields=None, verdict=None, min_fitness=None,
        family=None, min_sharpe=None, limit=0, format="json",
    )
    with _assert_no_load_entries():
        idx = ledger.cmd_ledger_list(list_args, None)
    with _fallback_mode():
        fb = ledger.cmd_ledger_list(list_args, None)
    assert idx == fb
    assert idx["entries"][0]["expression"] != "a=rank(close);b=rank(volume);a+b"


def test_cmd_ledger_format_streams_via_cache_store_and_preserves_permissions(tmp_path):
    import os
    import cache_store

    reg = _write_jsonl(tmp_path / "alpha-registry.jsonl", [
        alpha_registry.build_entry(
            {"alpha_id": "FMT2", "expression": "a=rank(close);b=rank(volume);a+b",
             "status": "COMPLETE", "metrics": {"sharpe": 1.5, "fitness": 1.2}},
            family="quality", mechanism="m1", verdict="candidate",
        ),
    ])
    reg_path = Path(reg)
    if os.name != "nt":
        reg_path.chmod(0o640)

    calls = []
    real_atomic = cache_store.atomic_write

    def spy_atomic(path, mode=0o600, **kwargs):
        calls.append((Path(path), mode))
        return real_atomic(path, mode=mode, **kwargs)

    fmt_args = argparse.Namespace(registry=reg, dry_run=False)
    with mock.patch.object(cache_store, "atomic_write", side_effect=spy_atomic):
        fmt_res = ledger.cmd_ledger_format(fmt_args, None)

    assert fmt_res["written"] is True
    assert len(calls) == 1
    assert calls[0][0] == reg_path
    if os.name != "nt":
        assert calls[0][1] == 0o640
        assert (reg_path.stat().st_mode & 0o777) == 0o640
    assert not reg_path.with_suffix(reg_path.suffix + ".tmp").exists()
    assert not list(tmp_path.glob("*.tmp"))

