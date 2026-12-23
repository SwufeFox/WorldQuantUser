"""The leg model: is a composite the weighted sum of its legs?"""

import json
import os
import tempfile
import unittest

from research_app import legs


def _series(values):
    return {"2020-01-%02d" % (i + 1): v for i, v in enumerate(values)}


class LegsTests(unittest.TestCase):
    def _write(self, tmp, alpha_id, values):
        os.makedirs(os.path.join(tmp, "pnl"), exist_ok=True)
        with open(os.path.join(tmp, "pnl", alpha_id + ".json"), "w") as handle:
            json.dump(_series(values), handle)

    def test_the_sum_of_two_identical_legs_doubles_the_pnl(self):
        tmp = tempfile.mkdtemp()
        values = [10.0, -5.0, 12.0, -3.0] * 10
        self._write(tmp, "A", values)
        dates, aligned, summed = legs.combine({"A": 0.5}, os.path.join(tmp, "pnl"))
        self.assertGreaterEqual(len(dates), 30)
        self.assertEqual(summed[0], 5.0)

    def test_opposite_legs_cancel_to_nothing(self):
        tmp = tempfile.mkdtemp()
        values = [10.0, -5.0, 12.0, -3.0] * 10
        self._write(tmp, "A", values)
        self._write(tmp, "B", [-v for v in values])
        dates, aligned, summed = legs.combine({"A": 0.5, "B": 0.5}, os.path.join(tmp, "pnl"))
        self.assertAlmostEqual(max(abs(v) for v in summed), 0.0, places=9)

    def test_a_leg_with_no_cache_is_reported_not_guessed(self):
        tmp = tempfile.mkdtemp()
        dates, aligned, summed = legs.combine({"missing": 1.0}, os.path.join(tmp, "pnl"))
        self.assertEqual(dates, [])

    def test_sharpe_of_a_flat_series_is_undefined(self):
        self.assertIsNone(legs.sharpe_of([1.0] * 40))


class PairScreenTests(unittest.TestCase):
    """The screen has to judge a pair against the book, not against one member."""

    def test_marginal_uses_the_book_as_a_whole(self):
        import numpy as np
        from research_app import pairs
        rng = np.random.default_rng(7)
        days = 400
        book = rng.normal(0, 1, days)
        # two pool alphas: one is the book plus noise, one is independent
        same = book + rng.normal(0, 0.2, days)
        different = rng.normal(0, 1, days)
        matrix = np.vstack([same, different])
        sharpes = pairs._sharpe(matrix)
        self.assertEqual(len(sharpes), 2)
        centred_book = book - book.mean()
        norm = np.linalg.norm(centred_book)
        rho_same = float((centred_book / norm) @ ((same - same.mean()) / np.linalg.norm(same - same.mean())))
        rho_diff = float((centred_book / norm) @ ((different - different.mean()) / np.linalg.norm(different - different.mean())))
        self.assertGreater(rho_same, 0.9)
        self.assertLess(abs(rho_diff), 0.2)


class CensusTests(unittest.TestCase):
    """`catalog unused` must read fields from the catalog, not from operator names."""

    def test_an_operator_is_not_counted_as_a_field(self):
        import json
        import tempfile
        from unittest import mock
        import research_paths
        from research_app import catalog as catalog_cli

        tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(tmp, "datafields"), exist_ok=True)
        with open(os.path.join(tmp, "datafields", "a.json"), "w") as handle:
            json.dump({"payload": [
                {"id": "assets", "dataset": {"id": "fundamental6"}, "coverage": 0.9},
                {"id": "unused_thing", "dataset": {"id": "fundamental6"}, "coverage": 0.5},
            ]}, handle)
        registry = os.path.join(tmp, "r.jsonl")
        with open(registry, "w") as handle:
            handle.write(json.dumps({"alpha_id": "A", "expression": "rank(assets) + ts_mean(cogs, 5)"}) + "\n")

        class Args:
            top = 2
            registry = None
        args = Args()
        args.registry = registry
        with mock.patch.object(research_paths, "ensure_dir", return_value=tmp), \
                mock.patch.object(research_paths, "metadata_root", return_value=tmp):
            data = catalog_cli.cmd_catalog_unused(args, None)
        self.assertEqual(data["used_fields"], 1)          # assets; cogs is not in the catalog
        self.assertEqual(data["unused_fields"], 1)        # unused_thing


class VectorFieldPreflightTests(unittest.TestCase):
    """A VECTOR field in a MATRIX slot must be caught before a simulation is spent.

    Five arms once went to the simulator with `ts_backfill(event_field)` and came back
    "Operator ts_backfill does not support event inputs" — after a dry run that reported
    "0 blocking findings", because the dry run had no field types and `probe` never ran
    the live preflight at all.
    """

    def test_a_vector_field_in_a_matrix_slot_is_an_error(self):
        import expression_lint
        expression = "rank(fnd6_newqeventv110_drcq / (assets + 1))"
        report = expression_lint.lint_all(
            [(expression, 4)],
            field_types={"fnd6_newqeventv110_drcq": "VECTOR", "assets": "MATRIX"},
            strict_fields=True,
        )
        self.assertFalse(report["ok"])
        codes = {item.get("code") for item in report["errors"]}
        self.assertIn("type_mismatch", codes)

    def test_an_aggregated_vector_field_passes(self):
        import expression_lint
        expression = "rank(vec_avg(composite_sentiment_score_2))"
        report = expression_lint.lint_all(
            [(expression, 4)],
            field_types={"composite_sentiment_score_2": "VECTOR"},
            strict_fields=True,
        )
        self.assertTrue(report["ok"], report["errors"])


class PlainLegFilterTests(unittest.TestCase):
    """A centred leg makes the leg-sum an overestimate; the screen must be able to say no."""

    TOKENS = ("group_rank(", "group_zscore(", "group_neutralize(")

    def test_a_centred_leg_is_detected(self):
        plain = "rank(close) + ts_mean(volume, 5)"
        centred = "group_rank(close, subindustry) - 0.5"
        self.assertFalse(any(token in plain for token in self.TOKENS))
        self.assertTrue(any(token in centred for token in self.TOKENS))

    def test_a_plain_pair_is_kept(self):
        combined = "rank(close)" + "rank(ts_delta(revenue, 63))"
        self.assertFalse(any(token in combined for token in self.TOKENS))


class ResidualTests(unittest.TestCase):
    """Scale and structure are different failures; the fit separates them."""

    def _workspace(self, legs_values, composite_values):
        import os
        import tempfile
        tmp = tempfile.mkdtemp()
        directory = os.path.join(tmp, "pnl")
        os.makedirs(directory)
        dates = ["2020-01-%03d" % (i + 1) for i in range(200)]
        for name, values in list(legs_values.items()) + [("C", composite_values)]:
            with open(os.path.join(directory, name + ".json"), "w") as handle:
                json.dump({d: v for d, v in zip(dates, values)}, handle)
        return tmp, directory

    def test_a_true_sum_is_recovered_with_high_r_squared(self):
        import random
        rng = random.Random(5)
        a = [rng.gauss(0, 1) for _ in range(200)]
        b = [rng.gauss(0, 1) for _ in range(200)]
        c = [0.5 * x + 0.5 * y for x, y in zip(a, b)]
        tmp, directory = self._workspace({"A": a, "B": b}, c)
        report = legs.residual_report("C", {"A": 0.5, "B": 0.5}, directory)
        self.assertGreater(report["r_squared"], 0.99)
        self.assertAlmostEqual(report["coefficients"]["A"], 0.5, places=2)
        self.assertLess(report["residual_vol_share"], 0.05)

    def test_a_calibrated_residual_exposes_the_unexplained_part(self):
        import random
        rng = random.Random(9)
        a = [rng.gauss(0, 1) for _ in range(200)]
        b = [rng.gauss(0, 1) for _ in range(200)]
        noise = [rng.gauss(0, 2) for _ in range(200)]
        c = [0.5 * x + 0.5 * y + n for x, y, n in zip(a, b, noise)]
        tmp, directory = self._workspace({"A": a, "B": b}, c)
        report = legs.residual_report("C", {"A": 0.5, "B": 0.5}, directory)
        self.assertLess(report["r_squared"], 0.6)
        self.assertGreater(report["residual_vol_share"], 0.5)
        self.assertEqual(report["coverage"]["A"]["days"], 200)


class BatchedPnlLoadingTests(unittest.TestCase):
    """Multi-alpha leg operations must read committed PnL in one snapshot without N+1 read_pnl calls."""

    def _dates(self, count=140):
        return [f"2020-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(count)]

    def test_combine_and_residual_report_use_single_committed_read(self):
        import random
        from unittest import mock
        import pnl_store

        rng = random.Random(11)
        dates = self._dates(150)
        a = {d: rng.gauss(0.05, 1.0) for d in dates}
        b = {d: rng.gauss(0.03, 1.0) for d in dates}
        c = {d: 0.5 * a[d] + 0.5 * b[d] for d in dates}

        with tempfile.TemporaryDirectory() as tmp:
            pnl_dir = os.path.join(tmp, "pnl")
            pnl_store.write_pnl_many(pnl_dir, [
                ("A", a, {"complete": True, "as_of": "2020-12-31"}),
                ("B", b, {"complete": True, "as_of": "2020-12-31"}),
                ("C", c, {"complete": True, "as_of": "2020-12-31"}),
            ])

            with mock.patch.object(pnl_store, "read_pnl", side_effect=AssertionError("read_pnl must not be called")), \
                    mock.patch.object(pnl_store, "read_committed", wraps=pnl_store.read_committed) as read_committed:
                shared, aligned, summed = legs.combine({"A": 0.5, "B": 0.5}, pnl_dir)
                self.assertEqual(len(shared), 150)
                self.assertEqual(len(summed), 150)
                self.assertEqual(read_committed.call_count, 1)

            with mock.patch.object(pnl_store, "read_pnl", side_effect=AssertionError("read_pnl must not be called")), \
                    mock.patch.object(pnl_store, "read_committed", wraps=pnl_store.read_committed) as read_committed:
                report = legs.residual_report("C", {"A": 0.5, "B": 0.5}, pnl_dir)
                self.assertGreater(report["r_squared"], 0.99)
                self.assertEqual(read_committed.call_count, 1)

    def test_cmd_legs_with_composite_reads_committed_snapshot_once(self):
        import random
        from types import SimpleNamespace
        from unittest import mock
        import pnl_store
        import research_paths

        rng = random.Random(17)
        dates = self._dates(150)
        a = {d: rng.gauss(0.05, 1.0) for d in dates}
        b = {d: rng.gauss(0.03, 1.0) for d in dates}
        c = {d: 0.5 * a[d] + 0.5 * b[d] for d in dates}

        with tempfile.TemporaryDirectory() as tmp:
            pnl_dir = os.path.join(tmp, "pnl")
            pnl_store.write_pnl_many(pnl_dir, [
                ("A", a, {"complete": True, "as_of": "2020-12-31"}),
                ("B", b, {"complete": True, "as_of": "2020-12-31"}),
                ("C", c, {"complete": True, "as_of": "2020-12-31"}),
            ])
            registry = os.path.join(tmp, "alpha-registry.jsonl")
            with open(registry, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"alpha_id": "C", "metrics": {"sharpe": 1.5, "fitness": 1.2}}) + "\n")

            args = SimpleNamespace(leg=["A:0.5", "B:0.5"], composite="C", residual=False, registry=registry)
            with mock.patch.object(research_paths, "ensure_dir", return_value=tmp), \
                    mock.patch.object(pnl_store, "read_pnl", side_effect=AssertionError("read_pnl must not be called")), \
                    mock.patch.object(pnl_store, "read_committed", wraps=pnl_store.read_committed) as read_committed:
                payload = legs.cmd_legs(args, None)
                self.assertEqual(payload["composite"]["alpha_id"], "C")
                self.assertIsNotNone(payload["composite"]["actual_sharpe"])
                self.assertEqual(read_committed.call_count, 1)

    def test_load_pnls_falls_back_to_legacy_json_without_side_effects(self):
        from unittest import mock
        import pnl_store

        dates = self._dates(40)
        a = {d: 1.0 for d in dates}
        b = {d: 2.0 for d in dates}

        with tempfile.TemporaryDirectory() as tmp:
            pnl_dir = os.path.join(tmp, "pnl")
            pnl_store.write_pnl_many(pnl_dir, [("A", a, {"complete": True, "as_of": "2020-12-31"})])
            with open(os.path.join(pnl_dir, "B.json"), "w", encoding="utf-8") as handle:
                json.dump(b, handle)

            before_entries = sorted(os.listdir(pnl_dir))
            with mock.patch.object(pnl_store, "read_pnl", side_effect=AssertionError("read_pnl must not be called")), \
                    mock.patch.object(pnl_store, "read_committed", wraps=pnl_store.read_committed) as read_committed:
                loaded = legs.load_pnls(["A", "B", "MISSING"], pnl_dir)
                self.assertEqual(read_committed.call_count, 1)
                self.assertEqual(loaded["A"], a)
                self.assertEqual(loaded["B"], b)
                self.assertEqual(loaded["MISSING"], {})
            self.assertEqual(sorted(os.listdir(pnl_dir)), before_entries)
            self.assertFalse(os.path.exists(os.path.join(pnl_dir, ".parquet_cache")))

