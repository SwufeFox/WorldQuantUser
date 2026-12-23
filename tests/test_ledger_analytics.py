#!/usr/bin/env python3
"""Unit tests for the shared stdlib-only ledger analytics module."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ledger_analytics


class LedgerAnalyticsModuleTests(unittest.TestCase):
    def test_module_uses_only_stdlib_imports(self):
        source = (ROOT / "ledger_analytics.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        forbidden = {"fastexpr_ast", "machine_lib", "sqlite3", "alpha_registry", "research_app"}
        self.assertTrue(imported.isdisjoint(forbidden), f"unexpected imports: {imported & forbidden}")
        self.assertTrue(
            imported <= (set(sys.stdlib_module_names) | {"__future__"}),
            f"non-stdlib imports found: {imported - set(sys.stdlib_module_names)}",
        )


class UpperMiddleMedianTests(unittest.TestCase):
    def test_empty_returns_none(self):
        self.assertIsNone(ledger_analytics.upper_middle_median([]))

    def test_even_length_picks_upper_middle_not_average(self):
        # Upper-middle of [1.0, 2.0, 3.0, 4.0] is index 2 -> 3.0 (not 2.5)
        self.assertEqual(ledger_analytics.upper_middle_median([4.0, 1.0, 3.0, 2.0]), 3.0)

    def test_odd_length_and_rounding(self):
        self.assertEqual(ledger_analytics.upper_middle_median([1.236, 0.1, 9.9]), 1.24)


class AggregateMechanismsTests(unittest.TestCase):
    def test_grouping_sorting_and_block_rollups(self):
        groups = [
            ("value_quality", "rank(F/F)", ["A1", "A2"], ["quality", "-", None, ""], [1.2, 2.4]),
            ("price_path", "ts_rank(F,N)", ["A3", "A4"], ["momentum"], [0.8, 1.6]),
            ("value_quality", "zscore(F)", ["A5"], ["value"], [1.0]),
        ]
        result = ledger_analytics.aggregate_mechanisms(
            groups,
            skipped=[f"S{i}" for i in range(12)],
            marginals={"A1": 0.2, "A2": 0.6, "A3": 0.4},
        )
        self.assertEqual(result["mechanisms"], 3)
        self.assertEqual(result["members"], 5)
        self.assertEqual(len(result["skipped"]), 10)
        # Tie on members=2 breaks alphabetically by block: price_path before value_quality
        self.assertEqual([r["block"] for r in result["rows"]], ["price_path", "value_quality", "value_quality"])
        self.assertEqual(result["rows"][1]["median_fitness"], 2.4)
        self.assertEqual(result["rows"][1]["median_marginal"], 0.6)
        self.assertEqual(result["rows"][1]["families"], ["quality"])
        # Blocks sorted by -members: value_quality (3) before price_path (2)
        self.assertEqual([b["block"] for b in result["blocks"]], ["value_quality", "price_path"])
        self.assertEqual(result["blocks"][0]["mechanisms"], 2)


class AggregateConvergenceTests(unittest.TestCase):
    def test_thresholds_and_book_keys(self):
        records = [
            ("H-1", "ACTIVE", ("value_quality", "skel1"), 1.5, "2026-10-01T00:00:00Z", "A1"),
            ("H-2", "COMPLETE", ("price_path", "skel2"), 0.99, "2026-10-02T00:00:00Z", "A2"),
            ("H-2", "COMPLETE", ("price_path", "skel3"), 1.0, "2026-10-02T00:00:00Z", "A3"),
            ("  ", "COMPLETE", ("value_quality", "skel1"), 1.2, "2026-10-03T00:00:00Z", "A4"),
        ]
        marginals = {"A1": 0.3, "A2": 0.5, "A3": 0.3, "A4": 0.29}
        result = ledger_analytics.aggregate_convergence(records, marginals=marginals, recent_batches=2)
        self.assertEqual(result["batches"], 3)
        self.assertEqual(result["book_mechanisms"], 1)
        self.assertEqual([row["batch"] for row in result["recent"]], ["H-2", "untagged"])
        self.assertEqual(result["recent"][0]["additive"], 1)
        self.assertEqual(result["recent"][0]["new_to_book"], 2)
        self.assertEqual(result["recent"][1]["additive"], 0)
        self.assertEqual(result["recent"][1]["new_to_book"], 0)
        self.assertEqual(result["recent_productive"], 1)
        self.assertEqual(result["recent_additive"], 1)


class AggregateDecayAndFormTests(unittest.TestCase):
    def test_decay_uses_statistics_median_and_book_ratio(self):
        rows_by_block = {
            "price_path": [(1.0, 0.5, "COMPLETE"), (2.0, 1.8, "ACTIVE")],
            "tiny": [(1.5, 1.2, "COMPLETE")],
        }
        rows = ledger_analytics.aggregate_decay(rows_by_block, min_arms=2)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["block"], "price_path")
        self.assertEqual(row["median_train"], 1.5)
        self.assertEqual(row["median_full"], 1.15)
        self.assertEqual(row["median_ratio"], 0.7)
        self.assertEqual(row["share_below_80pct"], 0.5)
        self.assertEqual(row["book_ratio"], 0.9)

    def test_form_verdicts(self):
        buckets = {
            "edge_change": {"level": [0.1, 0.2], "change": [1.0, 1.2]},
            "median_level": {"level": [1.4, 1.5], "change": [0.8, 0.9]},
            "tie_block": {"level": [0.8, 0.9], "change": [0.9, 1.0]},
            "insufficient_block": {"level": [1.0, 1.1, 1.2], "change": [0.9]},
        }
        rows = ledger_analytics.aggregate_form(buckets, min_arms=4, min_per_form=2)
        verdicts = {row["block"]: row["verdict"] for row in rows}
        self.assertEqual(verdicts["edge_change"], "change")
        self.assertEqual(verdicts["median_level"], "level")
        self.assertEqual(verdicts["tie_block"], "tie")
        self.assertEqual(verdicts["insufficient_block"], "insufficient")


if __name__ == "__main__":
    unittest.main()
