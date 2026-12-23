"""One Sharpe, one place: the convention must not fork between callers."""

import argparse
import unittest
from unittest.mock import patch

from research_app import alphas, legs, pairs, stats


class StatsTests(unittest.TestCase):
    def test_alpha_explain_rebuilds_negative_returns_with_the_turnover_floor(self):
        candidate = {"alpha_id": "NEGATIVE", "expression": "rank(close)",
                     "metrics": {"sharpe": -1.2, "returns": -0.04, "turnover": 0.10, "fitness": -0.679}}
        args = argparse.Namespace(alpha_id="NEGATIVE", no_corr=True)
        with patch("alpha_registry.load_entries", return_value=[candidate]), \
                patch("alpha_unit.load_field_datasets", return_value={}), \
                patch.object(alphas, "_closed_reason", return_value=None):
            result = alphas.cmd_alpha_explain(args, None)["fitness_arithmetic"]
        self.assertTrue(result["below_turnover_floor"])
        self.assertEqual(result["implied_fitness"], -0.679)
        self.assertEqual(result["gap"], 0)

    def test_the_canonical_sharpe_matches_the_legacy_helpers(self):
        values = [0.01, -0.02, 0.015, 0.0, 0.005] * 40
        self.assertAlmostEqual(stats.sharpe(values), legs.sharpe_of(values), places=9)

    def test_a_short_series_is_not_measured(self):
        self.assertIsNone(stats.sharpe([0.01] * 5))
        self.assertIsNone(legs.sharpe_of([0.01] * 5))

    def test_a_flat_series_has_no_sharpe(self):
        self.assertIsNone(stats.sharpe([0.0] * 50))

    def test_vectorized_correlations_defer_to_scalar_on_flat_or_short_data(self):
        self.assertIsNone(stats.unit_correlation_rows([[0.1] * 49, list(range(49))]))
        self.assertIsNone(stats.unit_correlation_rows([list(range(29))]))
        self.assertIsNone(stats.unit_correlation_rows([[1e308, -1e308] * 30]))

    def test_pairs_and_legs_agree_on_one_row(self):
        values = [0.02, -0.01, 0.03, -0.02, 0.01] * 30
        matrix = __import__("numpy").array([values])
        self.assertAlmostEqual(pairs._sharpe(matrix)[0], legs.sharpe_of(values), places=9)

    def test_effective_bets_uses_the_mean_pairwise_correlation(self):
        self.assertAlmostEqual(stats.effective_bets([0.25] * 10, 10), 10 / (1 + 9 * 0.25), places=2)
        self.assertIsNone(stats.effective_bets([], 5))

    def test_is_finite_number_accepts_finite_ints_and_floats_only(self):
        for value in (0, -3, 1.5, -0.0):
            self.assertTrue(stats.is_finite_number(value))
        for value in (True, False, None, "1.5", float("nan"), float("inf"), float("-inf")):
            self.assertFalse(stats.is_finite_number(value))

    def test_net_sharpe_bps_scales_gross_sharpe_and_guards_invalid_inputs(self):
        self.assertEqual(stats.net_sharpe_bps(2.0, 20.0, 5.0), 1.5)
        self.assertEqual(stats.net_sharpe_bps(2.0, 20.0, 10.0), 1.0)
        self.assertEqual(stats.net_sharpe_bps(2.0, 20.0, 20.0), 0.0)
        self.assertIsNone(stats.net_sharpe_bps(None, 20.0, 5.0))
        self.assertIsNone(stats.net_sharpe_bps(2.0, None, 5.0))
        self.assertIsNone(stats.net_sharpe_bps(2.0, 0.0, 5.0))
        self.assertIsNone(stats.net_sharpe_bps(2.0, -5.0, 5.0))

    def test_sharpe_rows_matches_scalar_and_handles_flat_or_nan_rows(self):
        import math
        import numpy as np

        good = [0.02, -0.01, 0.03, -0.02, 0.01] * 10
        flat = [0.5] * 50
        bad = list(good)
        bad[7] = float("nan")
        got = stats.sharpe_rows(np.array([good, flat, bad]), min_points=30)
        self.assertAlmostEqual(float(got[0]), stats.sharpe(good), places=12)
        self.assertTrue(math.isnan(float(got[1])))
        self.assertTrue(math.isnan(float(got[2])))
        self.assertTrue(np.all(np.isnan(stats.sharpe_rows(np.array([[1.0, 2.0]]), min_points=30))))


