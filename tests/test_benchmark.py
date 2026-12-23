"""Benchmark contribution, warning and unknown-evidence behavior."""

import unittest

from research_app import benchmark


class BenchmarkTests(unittest.TestCase):

    def test_a_dilutive_alpha_scores_zero_however_good_its_own_fitness(self):
        self.assertEqual(benchmark.contribution_factor(-0.05, 0.05), 0.0)
        self.assertEqual(benchmark.contribution_factor(0.10, 0.05), 1.0)
        self.assertAlmostEqual(benchmark.contribution_factor(0.025, 0.05), 0.5)

    def test_a_weak_block_is_discounted_but_never_below_half(self):
        self.assertLess(benchmark.retention_factor(0.5), benchmark.retention_factor(1.0))
        self.assertGreaterEqual(benchmark.retention_factor(0.1), 0.5)

    def test_long_expressions_warn_without_scoring(self):
        self.assertIsNone(benchmark.ops_warning(4, [8, 16, 32]))
        self.assertIsNotNone(benchmark.ops_warning(20, [8, 16, 32]))

    def test_the_block_factor_is_opt_in_and_defaults_to_neutral(self):
        # Off by default, so every stored score keeps its old meaning.
        self.assertEqual(benchmark.block_factor("value_quality", {}), 1.0)
        self.assertEqual(benchmark.block_factor("value_quality", {"block_ratio": 0}), 1.0)

    def test_an_unknown_block_receives_no_penalty(self):
        on = {"block_ratio": 1}
        self.assertEqual(benchmark.block_factor("invented_block", on), 1.0)
        self.assertEqual(benchmark.block_factor(None, on), 1.0)


class FrozenBenchmarkTests(unittest.TestCase):
    def setUp(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from research_app import selection

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.registry = self.root / "ledger.jsonl"
        self.pnl = self.root / "pnl"
        self.pnl.mkdir()
        self.frozen = self.root / "selection.json"
        self.rows = [{"alpha_id": "first", "train_fitness": 2},
                     {"alpha_id": "second", "train_fitness": 1}]
        self.manifest = selection.freeze(
            self.frozen, source="triage", rows=self.rows, criteria=benchmark.DEFAULTS,
            inputs={"registry_path": str(self.registry), "pnl_dir": str(self.pnl)},
            window={"mode": "train", "end": "2021-01-01"})
        self.registry.write_text("\n".join(json.dumps(row) for row in [
            {"alpha_id": "second", "metrics": {"fitness": 100},
             "out_of_sample": {"train": {"sharpe": 2}}},
            {"alpha_id": "first", "metrics": {"fitness": -5},
             "out_of_sample": {"train": {"sharpe": 2}}},
            {"alpha_id": "extra", "metrics": {"fitness": 999}},
        ]), encoding="utf-8")
        patcher = patch("research_paths.log_view")
        self.log = patcher.start()
        self.addCleanup(patcher.stop)

    def test_validation_requires_a_manifest(self):
        with self.assertRaisesRegex(ValueError, "requires --selection"):
            benchmark.benchmark_rows(["first"])

    def test_validation_annotates_training_order_and_records_bound_access(self):
        result = benchmark.benchmark_rows(["second", "first"], selection_path=self.frozen)
        self.assertEqual([row["alpha_id"] for row in result["rows"]], ["first", "second"])
        self.assertLess(result["rows"][0]["internal_fitness"], result["rows"][1]["internal_fitness"])
        self.assertEqual(result["frozen_window"], self.manifest["window"])
        self.assertEqual(self.log.call_args.kwargs["note"]["selection_id"], self.manifest["selection_id"])

    def test_absent_candidate_is_not_filled_from_training_snapshot(self):
        self.registry.write_text('{"alpha_id":"second","metrics":{"fitness":7}}\n', encoding="utf-8")
        result = benchmark.benchmark_rows(selection_path=self.frozen)
        self.assertTrue(result["rows"][0]["missing"])
        self.assertNotIn("train_fitness", result["rows"][0])
        self.assertNotIn("internal_fitness", result["rows"][0])
        self.assertEqual(result["rows"][1]["platform_fitness"], 7)

    def test_inputs_and_criteria_cannot_override_frozen_selection(self):
        for kwargs in ({"ids": ["extra"]}, {"pnl_dir": str(self.root / "other")},
                       {"registry_path": str(self.root / "other.jsonl")},
                       {"criteria": {"delta_full_credit": 100}}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "conflict"):
                benchmark.benchmark_rows(selection_path=self.frozen, **kwargs)

    def _populate_book_and_candidates(self, *, legacy_ids=()):
        import json
        import random
        import pnl_store

        rng = random.Random(23)
        dates = [f"2020-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(150)]
        entries = [
            {"alpha_id": "book_active", "status": "ACTIVE", "expression": "rank(close)",
             "metrics": {"fitness": 1.4, "sharpe": 1.6}},
            {"alpha_id": "book_submitted", "status": "SUBMITTED", "expression": "rank(volume)",
             "metrics": {"fitness": 1.3, "sharpe": 1.5}},
            {"alpha_id": "first", "status": "COMPLETE", "expression": "rank(ts_delta(close, 5))",
             "metrics": {"fitness": 2.0, "sharpe": 2.1},
             "out_of_sample": {"train": {"sharpe": 1.8}, "test": {"sharpe": 1.7}}},
            {"alpha_id": "second", "status": "COMPLETE", "expression": "rank(ts_mean(close, 10))",
             "metrics": {"fitness": 1.6, "sharpe": 1.9},
             "out_of_sample": {"train": {"sharpe": 1.7}, "test": {"sharpe": 1.6}}},
            {"alpha_id": "ignored_rejected", "status": "REJECTED", "expression": "rank(open)",
             "metrics": {"fitness": 0.1}},
        ]
        self.registry.write_text("\n".join(json.dumps(row) for row in entries) + "\n", encoding="utf-8")
        all_series = {
            aid: {day: rng.gauss(0.05, 1.0) for day in dates}
            for aid in ("book_active", "book_submitted", "first", "second")
        }
        parquet_records = [
            (aid, series, {"complete": True, "as_of": "2020-12-31"})
            for aid, series in all_series.items()
            if aid not in legacy_ids
        ]
        if parquet_records:
            pnl_store.write_pnl_many(self.pnl, parquet_records)
        for aid in legacy_ids:
            (self.pnl / f"{aid}.json").write_text(json.dumps(all_series[aid]), encoding="utf-8")

    def test_benchmark_rows_batches_committed_pnl_reads_without_read_pnl(self):
        from unittest.mock import patch
        import pnl_store

        self._populate_book_and_candidates()
        with patch.object(pnl_store, "read_pnl", side_effect=AssertionError("read_pnl must not be called")), \
                patch.object(pnl_store, "read_committed", wraps=pnl_store.read_committed) as read_committed:
            result = benchmark.benchmark_rows(selection_path=self.frozen)

        self.assertEqual(read_committed.call_count, 1)
        self.assertEqual(result["book_members"], 2)
        self.assertEqual(result["book_state"]["local"]["member_ids"], ["book_active", "book_submitted"])
        self.assertEqual([row["alpha_id"] for row in result["rows"]], ["first", "second"])
        for row in result["rows"]:
            self.assertIsNotNone(row["rho_book"])
            self.assertIsNotNone(row["delta"])

    def test_benchmark_rows_supports_legacy_json_fallback_without_parquet_side_effects(self):
        from unittest.mock import patch
        import pnl_store

        self._populate_book_and_candidates(legacy_ids=("book_submitted", "second"))
        before = sorted(p.name for p in self.pnl.iterdir())
        with patch.object(pnl_store, "read_pnl", side_effect=AssertionError("read_pnl must not be called")), \
                patch.object(pnl_store, "read_committed", wraps=pnl_store.read_committed) as read_committed:
            result = benchmark.benchmark_rows(selection_path=self.frozen)

        self.assertEqual(read_committed.call_count, 1)
        self.assertEqual(result["book_members"], 2)
        self.assertIsNotNone(result["rows"][1]["rho_book"])
        self.assertEqual(sorted(p.name for p in self.pnl.iterdir()), before)
        self.assertFalse((self.pnl / ".parquet_cache").exists())

    def test_benchmark_rows_falls_back_when_indexed_registry_unavailable_or_errors(self):
        import sqlite3
        from contextlib import contextmanager
        from unittest.mock import patch
        import alpha_registry

        self._populate_book_and_candidates()
        with patch.object(alpha_registry, "load_entries", wraps=alpha_registry.load_entries) as load_entries:
            expected = benchmark.benchmark_rows(selection_path=self.frozen)
        self.assertEqual(load_entries.call_count, 0)

        @contextmanager
        def _none_index(_path=None, **_kwargs):
            yield None

        with patch.object(alpha_registry, "indexed_registry", side_effect=_none_index), \
                patch.object(alpha_registry, "load_entries", wraps=alpha_registry.load_entries) as load_entries:
            result_none = benchmark.benchmark_rows(selection_path=self.frozen)
        self.assertGreaterEqual(load_entries.call_count, 1)
        self.assertEqual(result_none, expected)

        real_indexed_registry = alpha_registry.indexed_registry
        for exc in (sqlite3.OperationalError("database locked"), OSError("io error")):
            @contextmanager
            def _failing_query_index(path=None, *, _exc=exc, **kwargs):
                with real_indexed_registry(path, **kwargs) as real_index:
                    class _FailingProxy:
                        connection = real_index.connection

                        def entries_by_status(self, _statuses):
                            raise _exc

                        def latest_by_alpha_ids(self, _ids):
                            raise _exc

                    yield _FailingProxy()

            with self.subTest(exc=type(exc).__name__), \
                    patch.object(alpha_registry, "indexed_registry", side_effect=_failing_query_index), \
                    patch.object(alpha_registry, "load_entries", wraps=alpha_registry.load_entries) as load_entries:
                result_err = benchmark.benchmark_rows(selection_path=self.frozen)
            self.assertEqual(load_entries.call_count, 1)
            self.assertEqual(result_err, expected)

            with self.subTest(direct_exc=type(exc).__name__), \
                    patch.object(alpha_registry, "indexed_registry", side_effect=exc), \
                    patch.object(alpha_registry, "load_entries", wraps=alpha_registry.load_entries) as load_entries:
                latest = benchmark._latest_entries(
                    alpha_registry, str(self.registry),
                    alpha_ids=["first", "second"], include_statuses=("ACTIVE", "SUBMITTED"),
                )
            self.assertEqual(load_entries.call_count, 1)
            self.assertIn("book_active", latest)
            self.assertIn("first", latest)

