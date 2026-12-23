"""Parity, edge-case, and regression tests for RegistryIndex structural queries."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sqlite3
from unittest.mock import patch

import alpha_registry
import fastexpr_ast
import machine_lib as ml
import registry_index
import research_paths
from research_app import alphas, catalog, ledger, mine


@contextlib.contextmanager
def _no_index(*_args, **_kwargs):
    yield None


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _long_expr(tail_op="rank"):
    """Build a valid FASTEXPR whose AST skeleton exceeds 200 characters and differs only after char 200."""
    expr = f"{tail_op}(close)"
    for idx in range(26):
        expr = f"ts_mean({expr} + volume, {idx + 2})"
    return expr


def _rich_rows():
    """Mixed ledger rows exercising duplicates, Python, unparseable, >200-char skeletons, and missing metrics."""
    long_a = _long_expr("rank")
    long_b = _long_expr("zscore")
    assert len(fastexpr_ast.skeleton(fastexpr_ast.parse(long_a))) > 200
    assert fastexpr_ast.skeleton(fastexpr_ast.parse(long_a))[:200] == fastexpr_ast.skeleton(fastexpr_ast.parse(long_b))[:200]
    assert fastexpr_ast.skeleton(fastexpr_ast.parse(long_a)) != fastexpr_ast.skeleton(fastexpr_ast.parse(long_b))

    return [
        # Normal FASTEXPR rows across multiple blocks, forms, statuses, ideas, families
        {
            "key": "k1", "alpha_id": "A1", "expression": "rank(assets)",
            "status": "ACTIVE", "family": "quality", "verdict": "candidate",
            "idea": "batch-alpha", "recorded_at": "2026-10-01T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS, "decay": 4, "delay": 1},
            "metrics": {"sharpe": 1.6, "fitness": 1.4},
            "out_of_sample": {"train": {"sharpe": 2.0, "turnover": 0.12}},
        },
        {
            "key": "k2", "alpha_id": "A2", "expression": "rank(atq)",
            "status": "COMPLETE", "family": "quality", "verdict": "watch",
            "idea": "batch-alpha", "recorded_at": "2026-10-02T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS, "decay": 4, "delay": 1},
            "metrics": {"sharpe": 1.0, "fitness": 1.1},
            "out_of_sample": {"train": {"sharpe": 1.5, "turnover": 0.15}},
        },
        {
            "key": "k3", "alpha_id": "A3", "expression": "rank(ts_delta(assets, 63))",
            "status": "COMPLETE", "family": "quality", "verdict": "candidate",
            "idea": "batch-beta", "recorded_at": "2026-10-05T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS, "decay": 2, "delay": 1},
            "metrics": {"sharpe": 1.8, "fitness": 1.6},
            "out_of_sample": {"train": {"sharpe": 1.9, "turnover": 0.18}},
        },
        {
            "key": "k4", "alpha_id": "A4", "expression": "rank(ts_av_diff(atq, 21))",
            "status": "COMPLETE", "family": "quality", "verdict": "candidate",
            "idea": "batch-beta", "recorded_at": "2026-10-06T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS, "decay": 2, "delay": 1},
            "metrics": {"sharpe": 1.7, "fitness": 1.5},
            "out_of_sample": {"train": {"sharpe": 1.8, "turnover": 0.14}},
        },
        {
            "key": "k5", "alpha_id": "A5", "expression": "rank(revenue / cap)",
            "status": "COMPLETE", "family": "value", "verdict": "rejected",
            "idea": "batch-gamma", "recorded_at": "2026-10-10T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS, "decay": 4, "delay": 1},
            "metrics": {"sharpe": -0.9, "fitness": 0.6},
            "out_of_sample": {"train": {"sharpe": -1.2, "turnover": 0.22}},
        },
        {
            "key": "k6", "alpha_id": "A6", "expression": "rank(ebitda / cap)",
            "status": "SUBMITTED", "family": "value", "verdict": "candidate",
            "idea": "batch-gamma", "recorded_at": "2026-10-11T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS, "decay": 4, "delay": 1},
            "metrics": {"sharpe": 1.3, "fitness": 1.2},
            "out_of_sample": {"train": {"sharpe": 1.6, "turnover": 0.11}},
        },
        # Duplicate alpha_id with a different key: newer first_offset wins for latest-by-alpha_id
        {
            "key": "k2_update", "alpha_id": "A2", "expression": "rank(ts_step(assets, 10))",
            "status": "COMPLETE", "family": "quality", "verdict": "candidate",
            "idea": "batch-alpha", "recorded_at": "2026-10-12T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS, "decay": 4, "delay": 1},
            "metrics": {"sharpe": 1.4, "fitness": 1.3},
            "out_of_sample": {"train": {"sharpe": 1.7, "turnover": 0.16}},
        },
        # Python-language entry
        {
            "key": "k_py", "alpha_id": "PY1",
            "expression": "from brain.alphas import alpha\n@alpha(data=['returns'])\ndef s(data, store): return data.returns[-1]",
            "status": "ACTIVE", "family": "momentum", "verdict": "candidate",
            "idea": "batch-py", "recorded_at": "2026-10-13T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS, "language": "PYTHON"},
            "metrics": {"sharpe": 1.5, "fitness": 1.3},
            "out_of_sample": {"train": {"sharpe": 1.6}},
        },
        # Unparseable FASTEXPR row (still has block_raw for decay/form, skipped in mechanisms/alpha_near)
        {
            "key": "k_bad", "alpha_id": "BAD1", "expression": "rank(close + )",
            "status": "COMPLETE", "family": "price", "verdict": "watch",
            "idea": "batch-bad", "recorded_at": "2026-10-14T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS},
            "metrics": {"sharpe": 1.1, "fitness": 0.9},
            "out_of_sample": {"train": {"sharpe": 1.4}},
        },
        # Empty expression row
        {
            "key": "k_empty", "alpha_id": "EMPTY1", "expression": "",
            "status": "COMPLETE", "family": "price", "verdict": "watch",
            "idea": "", "recorded_at": "2026-10-15T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS},
            "metrics": {"sharpe": 1.2, "fitness": 1.0},
            "out_of_sample": {"train": {"sharpe": 1.3}},
        },
        # Missing metrics.sharpe / train.sharpe
        {
            "key": "k_nosh", "alpha_id": "NOSH1", "expression": "rank(close / open)",
            "status": "COMPLETE", "family": "price", "verdict": "watch",
            "idea": "batch-delta", "recorded_at": "2026-10-16T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS},
            "metrics": {},
            "out_of_sample": {},
        },
        # Skeletons longer than 200 characters (one exact match, one prefix-only collision)
        {
            "key": "k_long1", "alpha_id": "LONG1", "expression": long_a,
            "status": "ACTIVE", "family": "price", "verdict": "candidate",
            "idea": "batch-long", "recorded_at": "2026-10-17T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS},
            "metrics": {"sharpe": 1.2, "fitness": 1.1},
            "out_of_sample": {"train": {"sharpe": 1.3}},
        },
        {
            "key": "k_long2", "alpha_id": "LONG2", "expression": long_b,
            "status": "ACTIVE", "family": "price", "verdict": "candidate",
            "idea": "batch-long", "recorded_at": "2026-10-18T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS},
            "metrics": {"sharpe": 1.1, "fitness": 1.0},
            "out_of_sample": {"train": {"sharpe": 1.2}},
        },
        # Price block rows to clear min_arms in decay/form
        {
            "key": "k_p1", "alpha_id": "P1", "expression": "rank(close)",
            "status": "COMPLETE", "family": "price", "verdict": "watch",
            "idea": "batch-delta", "recorded_at": "2026-10-19T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS},
            "metrics": {"sharpe": -0.8, "fitness": 0.4},
            "out_of_sample": {"train": {"sharpe": 1.1}},
        },
        {
            "key": "k_p2", "alpha_id": "P2", "expression": "rank(ts_delta(close, 5))",
            "status": "COMPLETE", "family": "price", "verdict": "watch",
            "idea": "batch-delta", "recorded_at": "2026-10-20T00:00:00Z",
            "settings": {**ml.DEFAULT_SETTINGS},
            "metrics": {"sharpe": 0.9, "fitness": 0.8},
            "out_of_sample": {"train": {"sharpe": 1.2}},
        },
    ]


def _seed_catalog(tmp_path):
    meta_dir = tmp_path / "datafields"
    meta_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        {"id": "assets", "dataset": {"id": "fundamental6"}, "type": "MATRIX", "coverage": 0.9, "description": "Total assets"},
        {"id": "close", "dataset": {"id": "pv1"}, "type": "MATRIX", "coverage": 1.0, "description": "Close price"},
        {"id": "unused_metric", "dataset": {"id": "fundamental6"}, "type": "MATRIX", "coverage": 0.8, "description": "Unused field"},
    ]
    (meta_dir / "fields.json").write_text(json.dumps({"payload": fields}), encoding="utf-8")
    return str(tmp_path)


def test_used_identifiers_and_catalog_unused_parity_and_no_reparse(tmp_path):
    registry = str(tmp_path / "alpha-registry.jsonl")
    _write_jsonl(registry, _rich_rows())
    meta_root = _seed_catalog(tmp_path)

    indexed = mine.used_identifiers(registry)
    with patch.object(alpha_registry, "indexed_registry", _no_index):
        legacy = mine.used_identifiers(registry)
    assert indexed == legacy
    assert {"assets", "atq", "revenue", "cap", "ebitda", "close", "open", "volume"}.issubset(indexed)

    args = argparse.Namespace(registry=registry, top=10)
    with patch.object(research_paths, "metadata_root", return_value=meta_root):
        indexed_unused = catalog.cmd_catalog_unused(args, None)
        with patch.object(alpha_registry, "indexed_registry", _no_index):
            legacy_unused = catalog.cmd_catalog_unused(args, None)
    assert indexed_unused == legacy_unused

    # Regression: zero load_entries and zero fastexpr_ast parses on warm index
    with patch.object(alpha_registry, "load_entries", side_effect=AssertionError("full scan")), \
            patch.object(fastexpr_ast, "parse", side_effect=AssertionError("AST reparse")), \
            patch.object(fastexpr_ast, "parse_program", side_effect=AssertionError("AST reparse")):
        assert mine.used_identifiers(registry) == legacy
        with patch.object(research_paths, "metadata_root", return_value=meta_root):
            assert catalog.cmd_catalog_unused(args, None) == legacy_unused


def test_alpha_near_parity_long_skeleton_and_bounded_parse(tmp_path):
    registry = str(tmp_path / "alpha-registry.jsonl")
    _write_jsonl(registry, _rich_rows())

    cases = [
        dict(target=None, alpha_id=None, expression="rank(revenue / cap)", status=None, limit=4),
        dict(target=None, alpha_id=None, expression="rank(revenue / cap)", status="ACTIVE,SUBMITTED", limit=4),
        dict(target=None, alpha_id="A2", expression=None, status=None, limit=3),
        dict(target="A1", alpha_id=None, expression=None, status=None, limit=3),
        dict(target="rank(assets)", alpha_id=None, expression=None, status="COMPLETE", limit=3),
        # >200-char skeleton exact match vs prefix-only collision
        dict(target=None, alpha_id=None, expression=_long_expr("rank"), status="ACTIVE", limit=5),
    ]

    for case in cases:
        indexed_res = alphas.cmd_alpha_near(argparse.Namespace(registry=registry, **case), None)
        with patch.object(alpha_registry, "indexed_registry", _no_index):
            legacy_res = alphas.cmd_alpha_near(argparse.Namespace(registry=registry, **case), None)
        assert indexed_res == legacy_res, f"mismatch for case={case}"

    # Verify >200-char skeleton distinguishes LONG1 (same) from LONG2 (different suffix after char 200)
    long_res = alphas.cmd_alpha_near(
        argparse.Namespace(registry=registry, target=None, alpha_id=None,
                           expression=_long_expr("rank"), status="ACTIVE", limit=5),
        None,
    )
    assert long_res["same_skeleton"] == ["LONG1"]
    assert long_res["same_skeleton_count"] == 1

    # Regression: zero load_entries and at most limit + 1 AST parses for normal query
    limit = 3
    with patch.object(alpha_registry, "load_entries", side_effect=AssertionError("full scan")), \
            patch.object(fastexpr_ast, "parse", wraps=fastexpr_ast.parse) as parse_spy:
        alphas.cmd_alpha_near(
            argparse.Namespace(registry=registry, target=None, alpha_id=None,
                               expression="rank(revenue / cap)", status=None, limit=limit),
            None,
        )
        assert parse_spy.call_count <= limit + 1


def test_ledger_mechanisms_parity_and_no_reparse(tmp_path):
    registry = str(tmp_path / "alpha-registry.jsonl")
    _write_jsonl(registry, _rich_rows())

    cases = [
        dict(where=None, status=None, with_marginal=False, list=True, limit=10),
        dict(where=None, status="ACTIVE,SUBMITTED", with_marginal=False, list=False, limit=3),
        dict(where="family=quality", status=None, with_marginal=False, list=True, limit=10),
        dict(where="verdict!=rejected,decay=4", status=None, with_marginal=False, list=True, limit=10),
        dict(where="month=2026-10,region=USA", status=None, with_marginal=False, list=True, limit=10),
        # Non-translatable --where falls back cleanly
        dict(where="has=metrics", status=None, with_marginal=False, list=True, limit=10),
    ]

    for case in cases:
        indexed_res = ledger.cmd_ledger_mechanisms(argparse.Namespace(registry=registry, **case), None)
        with patch.object(alpha_registry, "indexed_registry", _no_index):
            legacy_res = ledger.cmd_ledger_mechanisms(argparse.Namespace(registry=registry, **case), None)
        assert indexed_res == legacy_res, f"mismatch for case={case}"

    # Regression: zero load_entries and zero AST reparses on indexed run
    with patch.object(alpha_registry, "load_entries", side_effect=AssertionError("full scan")), \
            patch.object(fastexpr_ast, "parse", side_effect=AssertionError("AST reparse")), \
            patch.object(fastexpr_ast, "parse_program", side_effect=AssertionError("AST reparse")):
        ledger.cmd_ledger_mechanisms(
            argparse.Namespace(registry=registry, where="family=quality", status="ACTIVE,COMPLETE",
                               with_marginal=False, list=True, limit=10),
            None,
        )


def test_ledger_convergence_parity_and_no_reparse(tmp_path):
    registry = str(tmp_path / "alpha-registry.jsonl")
    _write_jsonl(registry, _rich_rows())

    args = argparse.Namespace(registry=registry, no_marginal=True, batches=5)
    with patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)):
        indexed_res = ledger.cmd_ledger_convergence(args, None)
        with patch.object(alpha_registry, "indexed_registry", _no_index):
            legacy_res = ledger.cmd_ledger_convergence(args, None)
    indexed_res.pop("as_of", None)
    legacy_res.pop("as_of", None)
    assert indexed_res == legacy_res

    # Regression: zero load_entries and zero AST reparses on indexed run
    with patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)), \
            patch.object(alpha_registry, "load_entries", side_effect=AssertionError("full scan")), \
            patch.object(fastexpr_ast, "parse", side_effect=AssertionError("AST reparse")), \
            patch.object(fastexpr_ast, "parse_program", side_effect=AssertionError("AST reparse")):
        ledger.cmd_ledger_convergence(args, None)


def test_ledger_decay_and_form_parity_and_no_reparse(tmp_path):
    registry = str(tmp_path / "alpha-registry.jsonl")
    _write_jsonl(registry, _rich_rows())

    decay_args = argparse.Namespace(registry=registry, min_train_sharpe=0.8, min_arms=2)
    indexed_decay = ledger.cmd_ledger_decay(decay_args, None)
    with patch.object(alpha_registry, "indexed_registry", _no_index):
        legacy_decay = ledger.cmd_ledger_decay(decay_args, None)
    assert indexed_decay == legacy_decay

    for include_book in (False, True):
        form_args = argparse.Namespace(registry=registry, min_arms=2, min_per_form=1, include_book=include_book)
        indexed_form = ledger.cmd_ledger_form(form_args, None)
        with patch.object(alpha_registry, "indexed_registry", _no_index):
            legacy_form = ledger.cmd_ledger_form(form_args, None)
        assert indexed_form == legacy_form

    # Regression: zero load_entries and zero AST reparses on indexed runs
    with patch.object(alpha_registry, "load_entries", side_effect=AssertionError("full scan")), \
            patch.object(fastexpr_ast, "parse", side_effect=AssertionError("AST reparse")), \
            patch.object(fastexpr_ast, "parse_program", side_effect=AssertionError("AST reparse")):
        assert ledger.cmd_ledger_decay(decay_args, None) == legacy_decay
        assert ledger.cmd_ledger_form(
            argparse.Namespace(registry=registry, min_arms=2, min_per_form=1, include_book=True),
            None,
        ) == legacy_form


def test_corrupt_sqlite_index_falls_back_transparently_for_all_commands(tmp_path):
    registry = str(tmp_path / "alpha-registry.jsonl")
    _write_jsonl(registry, _rich_rows())
    meta_root = _seed_catalog(tmp_path)

    # Corrupt the index file
    with open(registry_index.index_path(registry), "wb") as handle:
        handle.write(b"not a valid sqlite database")

    with patch.object(research_paths, "metadata_root", return_value=meta_root), \
            patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)):
        used = mine.used_identifiers(registry)
        unused = catalog.cmd_catalog_unused(argparse.Namespace(registry=registry, top=10), None)
        near = alphas.cmd_alpha_near(
            argparse.Namespace(registry=registry, target=None, alpha_id=None,
                               expression="rank(revenue / cap)", status=None, limit=5),
            None,
        )
        mechs = ledger.cmd_ledger_mechanisms(
            argparse.Namespace(registry=registry, where=None, status=None,
                               with_marginal=False, list=True, limit=10),
            None,
        )
        conv = ledger.cmd_ledger_convergence(
            argparse.Namespace(registry=registry, no_marginal=True, batches=5),
            None,
        )
        decay = ledger.cmd_ledger_decay(
            argparse.Namespace(registry=registry, min_train_sharpe=0.8, min_arms=2),
            None,
        )
        form = ledger.cmd_ledger_form(
            argparse.Namespace(registry=registry, min_arms=2, min_per_form=1, include_book=False),
            None,
        )

    # Remove corrupt file so indexed path rebuilds cleanly and compare
    os.unlink(registry_index.index_path(registry))
    with patch.object(research_paths, "metadata_root", return_value=meta_root), \
            patch.object(research_paths, "ensure_dir", return_value=str(tmp_path)):
        assert used == mine.used_identifiers(registry)
        assert unused == catalog.cmd_catalog_unused(argparse.Namespace(registry=registry, top=10), None)
        assert near == alphas.cmd_alpha_near(
            argparse.Namespace(registry=registry, target=None, alpha_id=None,
                               expression="rank(revenue / cap)", status=None, limit=5),
            None,
        )
        assert mechs == ledger.cmd_ledger_mechanisms(
            argparse.Namespace(registry=registry, where=None, status=None,
                               with_marginal=False, list=True, limit=10),
            None,
        )
        conv_idx = ledger.cmd_ledger_convergence(
            argparse.Namespace(registry=registry, no_marginal=True, batches=5),
            None,
        )
        conv.pop("as_of", None)
        conv_idx.pop("as_of", None)
        assert conv == conv_idx
        assert decay == ledger.cmd_ledger_decay(
            argparse.Namespace(registry=registry, min_train_sharpe=0.8, min_arms=2),
            None,
        )
        assert form == ledger.cmd_ledger_form(
            argparse.Namespace(registry=registry, min_arms=2, min_per_form=1, include_book=False),
            None,
        )


def test_v4_index_upgrades_automatically_to_v5(tmp_path):
    registry = str(tmp_path / "alpha-registry.jsonl")
    _write_jsonl(registry, _rich_rows()[:4])
    idx_path = registry_index.index_path(registry)
    conn = sqlite3.connect(idx_path)
    conn.execute("PRAGMA user_version = 4")
    conn.commit()
    conn.close()

    with alpha_registry.indexed_registry(registry) as index:
        assert index is not None
        version = index.connection.execute("PRAGMA user_version").fetchone()[0]
        assert version == registry_index._INDEX_VERSION
        cols = {row[1] for row in index.connection.execute("PRAGMA table_info(registry_entries)")}
        assert {"full_sharpe", "full_fitness", "is_python", "block_raw", "expression_form"}.issubset(cols)
