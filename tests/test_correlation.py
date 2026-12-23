#!/usr/bin/env python3
"""Tests for the correlation maths.

These are the calculations every independence claim rests on, so they get
deterministic fixtures rather than live data: a wrong sign or a silently short
overlap would invalidate the conclusion while looking entirely plausible.
"""

import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import correlation  # noqa: E402


def series(values, start=1):
    """Build ``{date: value}`` with zero-padded dates, easy to eyeball."""
    return {"2020-01-%02d" % (start + i): float(v) for i, v in enumerate(values)}


class AlignTests(unittest.TestCase):
    def test_common_dates_only(self):
        left = series([1, 2, 3])
        right = series([1, 2, 3], start=2)
        x, y, dates = correlation.align(left, right, min_overlap=1)
        self.assertEqual(dates, ["2020-01-02", "2020-01-03"])
        self.assertEqual(x, [2.0, 3.0])

    def test_short_overlap_is_refused_rather_than_averaged(self):
        left = series([1, 2, 3])
        right = series([1, 2, 3], start=2)
        self.assertEqual(correlation.align(left, right, min_overlap=200),
                         ([], [], []))


class PearsonTests(unittest.TestCase):
    def test_perfect_positive(self):
        self.assertAlmostEqual(correlation.pearson([1, 2, 3], [2, 4, 6]), 1.0)

    def test_perfect_negative(self):
        self.assertAlmostEqual(correlation.pearson([1, 2, 3], [6, 4, 2]), -1.0)

    def test_constant_series_is_undefined_not_zero(self):
        # A flat PnL series has no correlation with anything. Reporting 0.0 would
        # read as "measured uncorrelated" and quietly pass a duplicate through.
        self.assertIsNone(correlation.pearson([1, 1, 1], [1, 2, 3]))

    def test_length_mismatch_is_undefined(self):
        self.assertIsNone(correlation.pearson([1, 2, 3], [1, 2]))

    def test_research_correlation_handles_extreme_finite_scales(self):
        from research_app import stats

        for scale in (1e-100, 1e100):
            with self.subTest(scale=scale):
                values = [scale, 2 * scale, 3 * scale]
                self.assertAlmostEqual(stats.correlation(values, values, min_points=3), 1.0)

    def test_large_offsets_and_extremes_keep_a_finite_direction(self):
        for values in ([1e308, 0.0, -1e308], [1e-300, 0.0, -1e-300],
                       [1e16, 1e16 + 2, 1e16 + 4]):
            self.assertEqual(correlation.pearson(values, list(reversed(values))), -1.0)
        self.assertIsNone(correlation.pearson([0.1] * 3, [1, 2, 3]))
        self.assertIsNone(correlation.pearson([1, float("inf"), 3], [1, 2, 3]))
        self.assertEqual(correlation.classify(float("nan")), ("unknown", None))


def test_book_correlator_reuses_equal_date_series_and_aligns_different_dates():
    from research_app.brief import _book_correlator

    a = series([2, -1, 3, 0, 7])
    b = series([1, 4, 2, -1, 6])
    c = series([4, 1, 6, 2, 3])
    sparse = series([-3, 5, 1], start=2)
    query = _book_correlator({"a": a, "b": b, "c": c, "sparse": sparse})
    with mock.patch.object(correlation, "center_for_pearson", wraps=correlation.center_for_pearson) as prepare:
        pairs = [query("a", "b", 3), query("a", "c", 3), query("b", "c", 3)]
        assert prepare.call_count == 3
    assert pairs == [(correlation.pearson(list(left.values()), list(right.values())), len(left))
                     for left, right in [(a, b), (a, c), (b, c)]]
    x, y, days = correlation.align(a, sparse, min_overlap=3)
    assert query("a", "sparse", 3) == (correlation.pearson(x, y), len(days))
    assert query("a", "sparse", 4) == (None, 0)


class MatrixTests(unittest.TestCase):
    def test_every_pair_is_reported(self):
        pnls = {"a": series([1, 2, 3, 4]), "b": series([2, 4, 6, 8]),
                "c": series([4, 3, 2, 1])}
        result = correlation.matrix(pnls, min_overlap=1)
        pairs = {(p["a"], p["b"]): p["r"] for p in result["pairs"]}
        self.assertEqual(len(pairs), 3)
        self.assertAlmostEqual(pairs[("a", "b")], 1.0)
        self.assertAlmostEqual(pairs[("a", "c")], -1.0)

    def test_short_pairs_are_listed_not_dropped(self):
        # A missing pair and a zero pair mean different things; the caller has to
        # be able to tell them apart.
        pnls = {"a": series([1, 2, 3, 4]), "b": series([1, 2], start=3)}
        result = correlation.matrix(pnls, min_overlap=4)
        self.assertEqual(result["measured"], 0)
        self.assertEqual(len(result["skipped"]), 1)

    def test_skip_reason_separates_short_overlap_from_a_flat_series(self):
        # Waiting fixes a short overlap; nothing fixes a flat PnL. A caller that
        # retries the first and waits on the second wastes a run either way.
        pnls = {"a": series([1, 2, 3, 4]), "b": series([1, 2], start=3),
                "c": series([2, 2, 2, 2])}
        result = correlation.matrix(pnls, min_overlap=4)
        reasons = {(p["a"], p["b"]): p["reason"] for p in result["skipped"]}
        self.assertEqual(reasons[("a", "b")], "short_overlap")
        self.assertEqual(reasons[("a", "c")], "undefined")

    def test_finite_overlap_and_minimum_sample_are_independent_of_batch_size(self):
        left = {"a": 1, "b": 2, "c": 3, "d": float("nan"), "e": 5, "f": True}
        right = {"e": float("inf"), "d": 10, "c": -6, "b": -4, "a": -2, "f": 0}
        pair = {"a": left, "b": right}
        more = {"c": {"a": 1, "b": 2}, "d": {}}
        for panel in (pair, {**pair, **more}):
            report = correlation.matrix(panel, min_overlap=0)
            self.assertEqual(report["pairs"], [{"a": "a", "b": "b", "r": -1.0, "n": 3}])
            self.assertEqual(correlation.matrix(panel, min_overlap=4)["measured"], 0)
        self.assertIn({"a": "a", "b": "c", "n": 2, "reason": "undefined"}, report["skipped"])
        self.assertIn({"a": "a", "b": "d", "n": 0, "reason": "short_overlap"}, report["skipped"])
        refs = {"a": right, **more}
        measured = correlation.matrix_against_refs({"a": left, "c": more["c"]}, refs, min_overlap=0)
        self.assertEqual(measured["a"]["all"], [{"with": "a", "n": 3, "r": -1.0}])
        self.assertIsNone(measured["c"]["max"])

    def test_overlap_can_be_flat_or_tiny_relative_to_unshared_outliers(self):
        x = {str(i): float(i) for i in range(200)}
        flat = {day: 0.1 for day in x}
        panel = {"a": x, "b": {**flat, "extra": 1e100},
                 "c": {**x, "extra": 1e200}, "d": {"unshared": -1.0}}
        result = correlation.matrix(panel)
        self.assertIn({"a": "a", "b": "b", "n": 200, "reason": "undefined"}, result["skipped"])
        self.assertIn({"a": "a", "b": "c", "n": 200, "r": 1.0}, result["pairs"])


class SpectrumTests(unittest.TestCase):
    def test_mirror_pair_is_one_bet_and_carries_all_variance(self):
        pair = {"a": "a", "b": "b", "r": -1.0}
        summary = correlation.spectrum(["a", "b"], [pair])
        self.assertEqual(summary["effective_bets"], 1.0)
        self.assertEqual(summary["pc1_share"], 1.0)
        partial = correlation.spectrum(["a", "b", "c"], [pair, {"a": "a", "b": "c", "r": 0.2}])
        self.assertIsNone(partial["effective_bets"])
        self.assertIsNone(partial["pc1_share"])
        self.assertEqual(partial["median_abs_r"], 0.6)


class MaxAgainstTests(unittest.TestCase):
    def test_highest_absolute_wins_and_order_is_stable(self):
        target = series([1, 2, 3, 4])
        refs = {"same": series([2, 4, 6, 8]), "mirror": series([4, 3, 2, 1]),
                "flat": series([0, 0, 0, 0])}
        result = correlation.max_against(target, refs, min_overlap=1)
        self.assertEqual(result["max"]["with"], "same")
        self.assertAlmostEqual(result["max"]["r"], 1.0)
        self.assertEqual(len(result["all"]), 2)  # the flat series has no correlation


class ReferencePanelTests(unittest.TestCase):
    def _assert_matches(self, expected, actual, *, tol):
        if expected["max"] is None:
            self.assertIsNone(actual["max"])
        else:
            self.assertIsNotNone(actual["max"])
            self.assertEqual(actual["max"]["with"], expected["max"]["with"])
            self.assertEqual(actual["max"]["n"], expected["max"]["n"])
            self.assertLessEqual(abs(actual["max"]["r"] - expected["max"]["r"]), tol)
        self.assertEqual(len(actual["all"]), len(expected["all"]))
        for exp_row, act_row in zip(expected["all"], actual["all"]):
            self.assertEqual(act_row["with"], exp_row["with"])
            self.assertEqual(act_row["n"], exp_row["n"])
            self.assertLessEqual(abs(act_row["r"] - exp_row["r"]), tol)

    def test_immutability_and_prepare_panel_idempotence(self):
        refs = {"a": series([1, 2, 3, 4]), "b": series([2, 3, 5, 8])}
        panel = correlation.prepare_panel(refs)
        self.assertIs(correlation.prepare_panel(panel), panel)
        self.assertEqual(panel.ref_ids, ("a", "b"))
        self.assertEqual(len(panel), 2)
        self.assertIn("a", panel)
        self.assertNotIn("z", panel)
        with self.assertRaises(AttributeError):
            panel.ref_ids = ()
        with self.assertRaises(AttributeError):
            panel.extra = 1
        with self.assertRaises(AttributeError):
            del panel._ref_ids
        if panel._values is not None:
            self.assertFalse(panel._values.flags.writeable)
            self.assertFalse(panel._values_sq.flags.writeable)
            self.assertFalse(panel._flat.flags.writeable)
            if panel._unit_values is not None:
                self.assertFalse(panel._unit_values.flags.writeable)

    def test_empty_panel_and_empty_target(self):
        for use_np in (True, False):
            ctx = (nullcontext() if use_np
                   else mock.patch.object(correlation, "_import_numpy", return_value=None))
            with ctx, self.subTest(use_np=use_np):
                empty = correlation.prepare_panel({})
                self.assertEqual(len(empty), 0)
                self.assertEqual(empty.max_against(series([1, 2, 3, 4]), min_overlap=1),
                                 {"max": None, "all": []})
                all_empty = correlation.prepare_panel({"a": {}, "b": None})
                self.assertEqual(all_empty.max_against(series([1, 2, 3, 4]), min_overlap=1),
                                 {"max": None, "all": []})
                non_empty = correlation.prepare_panel({"a": series([1, 2, 3, 4])})
                self.assertEqual(non_empty.max_against({}, min_overlap=1),
                                 {"max": None, "all": []})

    def test_aligned_gapped_nonfinite_flat_extreme_and_exclude_parity(self):
        import random

        rng = random.Random(42)
        days = [f"2020-{m:02d}-{d:02d}" for m in range(1, 13) for d in range(1, 26)]  # 300 days
        aligned_refs = {
            f"r{i}": {day: rng.gauss(0.0, 1.0) for day in days}
            for i in range(10)
        }
        aligned_refs["flat"] = {day: 5.0 for day in days}
        target_aligned = {day: rng.gauss(0.0, 1.0) for day in days}

        # 2% missing dates in both refs and target.
        gapped_refs = {
            rid: {day: val for day, val in s.items() if rng.random() >= 0.02}
            for rid, s in aligned_refs.items()
        }
        target_gapped = {day: val for day, val in target_aligned.items() if rng.random() >= 0.02}

        # Non-finite and boolean values mixed in.
        dirty_refs = {
            "clean": {day: float(i) for i, day in enumerate(days[:40])},
            "dirty": {
                **{day: (-float(i) if i % 7 != 0 else float("nan")) for i, day in enumerate(days[:40])},
                days[1]: float("inf"),
                days[2]: True,
                days[3]: None,
            },
            "flat_with_outlier": {**{day: 0.1 for day in days[:40]}, "2029-12-31": 1e100},
            "tiny_with_outlier": {**{day: float(i) for i, day in enumerate(days[:40])}, "2029-12-31": 1e200},
        }
        dirty_target = {
            **{day: float(i) * 2.0 + 1.0 for i, day in enumerate(days[:40])},
            days[4]: float("-inf"),
            days[5]: False,
        }

        # Extreme scales and large offsets.
        extreme_refs = {
            "huge": {"2020-01-01": 1e308, "2020-01-02": 0.0, "2020-01-03": -1e308, "2020-01-04": 5e307},
            "tiny": {"2020-01-01": 1e-300, "2020-01-02": 0.0, "2020-01-03": -1e-300, "2020-01-04": 5e-301},
            "offset": {"2020-01-01": 1e16, "2020-01-02": 1e16 + 2.0, "2020-01-03": 1e16 + 4.0, "2020-01-04": 1e16 + 1.0},
            "flat": {"2020-01-01": 0.1, "2020-01-02": 0.1, "2020-01-03": 0.1, "2020-01-04": 0.1},
        }
        extreme_target = {"2020-01-01": 1.0, "2020-01-02": 2.0, "2020-01-03": 3.0, "2020-01-04": 1.5}

        cases = [
            ("aligned_vs_aligned", aligned_refs, target_aligned, 60, None),
            ("aligned_vs_gapped_target", aligned_refs, target_gapped, 60, None),
            ("gapped_vs_aligned_target", gapped_refs, target_aligned, 60, None),
            ("gapped_vs_gapped_target", gapped_refs, target_gapped, 60, "r3"),
            ("aligned_exclude_existing", aligned_refs, target_aligned, 60, "r0"),
            ("aligned_exclude_missing", aligned_refs, target_aligned, 60, "NO_SUCH_ID"),
            ("dirty_and_near_constant", dirty_refs, dirty_target, 10, None),
            ("extreme_scales", extreme_refs, extreme_target, 3, None),
        ]

        for use_np in (True, False):
            tol = 1e-12 if use_np else 0.0
            ctx = (nullcontext() if use_np
                   else mock.patch.object(correlation, "_import_numpy", return_value=None))
            with ctx:
                for name, refs, target, min_overlap, exclude in cases:
                    with self.subTest(use_np=use_np, case=name):
                        filtered_refs = (
                            {k: v for k, v in refs.items() if k != exclude}
                            if exclude is not None else refs
                        )
                        expected = correlation.max_against(target, filtered_refs, min_overlap=min_overlap)
                        panel = correlation.prepare_panel(refs)
                        actual = panel.max_against(target, min_overlap=min_overlap, exclude=exclude)
                        self._assert_matches(expected, actual, tol=tol)

    def test_gap_free_panel_with_gapped_near_constant_target_fallback(self):
        days = [f"2020-01-{d:02d}" for d in range(1, 31)]
        # Gap-free panel (self._mask is None): every ref has finite values on all 30 days.
        # Two refs carry an outlier on the last day (which the target omits) so they are
        # flat or near-constant on the shared 29 days, exercising the else-branch fallback.
        refs = {
            "linear": {day: float(i) for i, day in enumerate(days)},
            "flat_on_overlap": {
                **{day: 0.1 for day in days[:-1]},
                days[-1]: 1e100,
            },
            "tiny_on_overlap": {
                **{day: float(i) for i, day in enumerate(days[:-1])},
                days[-1]: 1e200,
            },
        }
        # Gapped near-constant target (omits days[-1], large offset + exact integer step).
        gapped_near_const_target = {
            day: 1e12 + float(i) for i, day in enumerate(days[:-1])
        }

        for use_np in (True, False):
            tol = 1e-12 if use_np else 0.0
            ctx = (nullcontext() if use_np
                   else mock.patch.object(correlation, "_import_numpy", return_value=None))
            with ctx, self.subTest(use_np=use_np):
                panel = correlation.prepare_panel(refs)
                if use_np:
                    self.assertIsNone(panel._mask)
                expected = correlation.max_against(gapped_near_const_target, refs, min_overlap=10)
                actual = panel.max_against(gapped_near_const_target, min_overlap=10)
                self._assert_matches(expected, actual, tol=tol)
                ids = {row["with"] for row in actual["all"]}
                self.assertEqual(ids, {"linear", "tiny_on_overlap"})
                for row in actual["all"]:
                    self.assertEqual(row["n"], len(days) - 1)
                    self.assertAlmostEqual(row["r"], 1.0, delta=tol)

        # Directly verify the precomputed x_low_var=True fallback branch in _masked_pearson.
        with mock.patch.object(correlation, "align", wraps=correlation.align) as align_spy:
            r_linear = correlation._masked_pearson(
                len(days) - 1,
                0.0,
                0.0,
                1.0,
                10.0,
                0.0,
                gapped_near_const_target,
                refs["linear"],
                10,
                vx=0.0,
                x_low_var=True,
            )
            r_flat = correlation._masked_pearson(
                len(days) - 1,
                0.0,
                0.0,
                1.0,
                10.0,
                0.0,
                gapped_near_const_target,
                refs["flat_on_overlap"],
                10,
                vx=0.0,
                x_low_var=True,
            )
        self.assertEqual(align_spy.call_count, 2)
        self.assertAlmostEqual(r_linear, 1.0, places=12)
        self.assertIsNone(r_flat)


class ResidualizeTests(unittest.TestCase):
    def test_shared_factor_is_removed(self):
        control = series([1, 2, 3, 4, 5, 6, 7, 8])
        # Two series dominated by one shared factor, with unrelated small noise.
        # The noise must not be the mirror image of itself, or the residuals come
        # out perfectly anti-correlated and the fixture proves nothing.
        noise_a = [0.31, -0.72, 0.45, 0.11, -0.28, 0.66, -0.53, 0.19]
        noise_b = [-0.44, 0.27, 0.61, -0.35, 0.52, -0.18, 0.24, -0.63]
        a = {"2020-01-%02d" % (i + 1): 3.0 * (i + 1) + noise_a[i]
             for i in range(8)}
        b = {"2020-01-%02d" % (i + 1): 2.0 * (i + 1) + noise_b[i]
             for i in range(8)}
        raw = correlation.pearson([a[d] for d in sorted(a)],
                                 [b[d] for d in sorted(b)])
        self.assertGreater(raw, 0.9)
        ra = correlation.residualize(a, control, min_overlap=4)
        rb = correlation.residualize(b, control, min_overlap=4)
        x, y, _ = correlation.align(ra, rb, min_overlap=4)
        self.assertLess(abs(correlation.pearson(x, y)), 0.5)

    def test_residual_keeps_the_date_index(self):
        control = series([1, 2, 3, 4])
        target = series([2, 4, 6, 8])
        residual = correlation.residualize(target, control, min_overlap=2)
        self.assertEqual(sorted(residual), sorted(target))


if __name__ == "__main__":
    unittest.main()
