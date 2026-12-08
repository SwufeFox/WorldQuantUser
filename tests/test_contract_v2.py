#!/usr/bin/env python3
"""Offline tests for field contracts, expression lint and the alpha registry.

Everything here runs without a BRAIN account. The sample catalog records are
trimmed copies of real ``GET /data-fields`` and ``GET /operators`` responses, so
the tests exercise the shapes the modules actually meet.

Run with::

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import argparse
import re
import os
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = str(ROOT)
sys.path.insert(0, str(ROOT))

import alpha_registry  # noqa: E402
import correlation
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import expression_lint
import field_index
from research_app import guarded_sim
import paper_search
import expression_types
import expression_units
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import probe_units  # noqa: E402
import field_contract  # noqa: E402
import machine_lib
import research_paths  # noqa: E402
from research_app import validation as cli_validation


def datafield(field_id, description, dataset="fundamental6", delay=1,
              coverage=0.5, date_coverage=1.0, region="USA", type_="MATRIX"):
    return {
        "id": field_id,
        "description": description,
        "dataset": {"id": dataset},
        "category": {"id": "fundamental"},
        "subcategory": {"id": "fundamental-data"},
        "region": region,
        "delay": delay,
        "type": type_,
        "coverage": coverage,
        "dateCoverage": date_coverage,
    }


# A small slice of the real operator catalog.
OPERATORS = [
    {"name": "rank", "category": "Cross Sectional", "definition": "rank(x, rate=2)"},
    {"name": "ts_delta", "category": "Time Series", "definition": "ts_delta(x, d)"},
    {"name": "ts_backfill", "category": "Time Series",
     "definition": "ts_backfill(x, lookback = d, k = 1, ignore = \"NAN\")"},
    {"name": "add", "category": "Arithmetic", "definition": "add(x, y, filter = false)",
     "description": "Adds two or more inputs element wise. Set filter=true to treat NaNs as 0 before summing."},
    {"name": "subtract", "category": "Arithmetic", "definition": "subtract(x, y, filter = false)"},
    {"name": "vec_sum", "category": "Vector", "definition": "vec_sum(x)"},
    {"name": "bucket", "category": "Group",
     "definition": 'bucket(rank(x), range="0, 1, 0.1", skipBoth = false, NaNGroup = false)'},
    # ``max`` spells its variadic marker with TWO dots, not three. A lint that
    # only recognised ``...`` counted the marker as a required parameter and
    # rejected the legal two-argument call ``max(a, b)``.
    {"name": "max", "category": "Arithmetic", "definition": "max(x, y, ..)"},
]


class FieldContractTests(unittest.TestCase):
    def test_period_inferred_from_family_prefix(self):
        record = datafield("fnd6_newa1v1300_capx", "Capital Expenditures")
        contract = field_contract.audit_field(record)
        period = contract["attributes"]["period"]
        self.assertEqual(period["state"], "inferred")
        self.assertEqual(period["value"], "annual")
        self.assertEqual(period["rule"], "id_family_newa")

    def test_period_handles_version_segment(self):
        # ``newqv1300`` must not need the trailing-letter fallback.
        record = datafield("fnd6_newqv1300_cshoq", "Common Shares Outstanding - Quarter")
        contract = field_contract.audit_field(record)
        self.assertEqual(contract["attributes"]["period"]["value"], "quarterly")
        self.assertEqual(contract["attributes"]["period"]["rule"], "id_family_newq")

    def test_period_inferred_from_analyst4_frequency_token(self):
        # ``analyst4`` writes the frequency inline (``af`` annual, ``qf``
        # quarterly) instead of using a family prefix. Missing this rule made
        # every analyst4 field audit as "period unknown", which blocked the
        # cash-flow-forecast coverage ratio for the wrong reason.
        annual = datafield(
            "anl4_fs_detail_estimates_basic_af_v4_nd_cfps_number",
            "Cash Flow Per Share - number of estimates for the annual period",
        )
        contract = field_contract.audit_field(annual)
        period = contract["attributes"]["period"]
        self.assertEqual(period["state"], "inferred")
        self.assertEqual(period["value"], "annual")

        quarterly = datafield(
            "anl4_fs_detail_estimate_1qf_v4_nd_cfo_mean",
            "Cash Flow From Operations - mean estimate for the quarterly period",
        )
        contract = field_contract.audit_field(quarterly)
        self.assertEqual(contract["attributes"]["period"]["value"], "quarterly")

    def test_analyst4_frequency_token_is_not_applied_to_other_datasets(self):
        # A stray ``_af_`` outside analyst4 must not silently become "annual".
        contract = field_contract.audit_field(datafield("pv1_af_demo", "demo"))
        self.assertNotEqual(contract["attributes"]["period"].get("rule"), "id_anl4_af")

    def test_unit_and_currency_inferred(self):
        record = datafield("fnd6_newa1v1300_at", "Total Assets")
        contract = field_contract.audit_field(record)
        self.assertEqual(contract["attributes"]["unit"]["value"], "currency_amount")
        self.assertEqual(contract["attributes"]["currency"]["value"], "USD")

    def test_declared_versus_inferred_is_distinguishable(self):
        record = datafield("fnd6_newa1v1300_at", "Total Assets", delay=1)
        contract = field_contract.audit_field(record)
        # delay comes straight from the catalog...
        self.assertEqual(contract["delay"]["state"], "declared")
        # ...while period and unit are inferences, and are labelled as such.
        self.assertEqual(contract["attributes"]["period"]["state"], "inferred")

    def test_missing_description_blocks_unit(self):
        record = datafield("mystery_field", "")
        contract = field_contract.audit_field(record)
        self.assertEqual(contract["attributes"]["unit"]["state"], "unknown")
        self.assertIn("unit", contract["blocking_unknowns"])
        self.assertEqual(contract["verdict"], "blocked")

    def test_share_count_differencing_is_blocked(self):
        """Idea 47's blocker, reproduced by rule instead of prose."""
        records = [
            datafield("fnd6_newqv1300_cshopq", "Total Shares Repurchased - Quarter"),
            datafield("fnd6_newqv1300_cshoq", "Common Shares Outstanding"),
        ]
        document = field_contract.audit_fields(records, operation="ts_difference")
        self.assertEqual(document["verdict"], "blocked")
        self.assertIn("corporate_action_adjustment",
                      document["operation"]["blocking_unknowns"])

    def test_cross_field_ratio_keeps_fiscal_alignment_warning(self):
        """Idea 50's caveat, reproduced by rule instead of prose."""
        records = [
            datafield("fnd6_newa1v1300_capx", "Capital Expenditures"),
            datafield("fnd6_newa2v1300_oancf", "Operating Cash Flow"),
            datafield("fnd6_newa1v1300_at", "Total Assets"),
        ]
        document = field_contract.audit_fields(records, operation="ratio")
        self.assertEqual(document["verdict"], "needs_review")
        self.assertIn("fiscal_period_alignment", document["operation"]["warnings"])
        self.assertIn("sign_convention", document["operation"]["warnings"])

    def test_sign_convention_blocks_difference(self):
        records = [
            datafield("fnd6_newa1v1300_capx", "Capital Expenditures"),
            datafield("fnd6_newa2v1300_oancf", "Operating Cash Flow"),
        ]
        document = field_contract.audit_fields(records, operation="difference")
        self.assertEqual(document["verdict"], "blocked")
        self.assertIn("sign_convention", document["operation"]["blocking_unknowns"])

    def test_mixed_periods_block_combination(self):
        records = [
            datafield("fnd6_newqv1300_saleq", "Sales - Quarter"),
            datafield("fnd6_newa2v1300_sale", "Sales - Annual"),
        ]
        document = field_contract.audit_fields(records, operation="ratio")
        self.assertEqual(document["verdict"], "blocked")
        self.assertIn("period", document["operation"]["blocking_unknowns"])

    def test_mixed_units_block_combination(self):
        records = [
            datafield("fnd6_newqv1300_cshoq", "Common Shares Outstanding"),
            datafield("fnd6_newqv1300_atq", "Total Assets"),
        ]
        document = field_contract.audit_fields(records, operation="ratio")
        self.assertEqual(document["verdict"], "blocked")

    def test_same_field_ratio_is_ready(self):
        records = [datafield("fnd6_newa1v1300_at", "Total Assets")]
        document = field_contract.audit_fields(records, operation="ts_difference")
        self.assertEqual(document["verdict"], "ready")

    def test_unknown_operation_rejected(self):
        records = [datafield("fnd6_newa1v1300_at", "Total Assets")]
        with self.assertRaises(ValueError):
            field_contract.audit_fields(records, operation="multiply")


class AlphaEntryValidationTests(unittest.TestCase):
    def test_unknown_per_alpha_key_raises(self):
        # A per-alpha key that the loader does not read must not be ignored: a
        # config claiming to override neutralisation would otherwise test
        # nothing while looking like it did.
        with self.assertRaises(ValueError) as ctx:
            machine_lib.normalize_alphas(
                [{"expression": "rank(close)", "neutralization": "SUBINDUSTRY"}],
                {"decay": 4})
        self.assertIn("neutralization", str(ctx.exception))

    def test_known_per_alpha_keys_still_accepted(self):
        pairs = machine_lib.normalize_alphas(
            [{"expression": "rank(close)", "decay": 7, "mechanism": "m",
              "family": "quality", "candidate_id": "C1", "hypothesis": "h"}],
            {"decay": 4})
        self.assertEqual(pairs, [("rank(close)", 7)])


class ExpressionLintTests(unittest.TestCase):
    def setUp(self):
        self.index = expression_lint.build_operator_index(OPERATORS)

    def test_extract_calls_counts_nested_arguments(self):
        calls = expression_lint.extract_calls("rank(ts_delta(close, 5))")
        names = [call["name"] for call in calls]
        self.assertEqual(names, ["rank", "ts_delta"])
        self.assertEqual(calls[0]["arg_count"], 1)
        self.assertEqual(calls[1]["arg_count"], 2)

    def test_named_arguments_are_not_calls(self):
        calls = expression_lint.extract_calls('ts_backfill(close, 20, k=2, ignore="NAN")')
        self.assertEqual([call["name"] for call in calls], ["ts_backfill"])
        self.assertEqual(calls[0]["arg_count"], 4)

    def test_reserved_identifier_is_reported(self):
        for name in ("eps", "assets"):
            with self.subTest(name=name):
                report = expression_lint.lint_expression(f"{name}=ts_backfill(close,20);rank({name})")
                offending = [e["identifier"] for e in report["errors"] if e["code"] == "reserved_identifier"]
                self.assertEqual(offending, [name])
        for expression in ("rank(assets)", "asset_level = ts_backfill(close,20); rank(asset_level)"):
            report = expression_lint.lint_expression(expression)
            self.assertFalse(any(e["code"] == "reserved_identifier" for e in report["errors"]))

    def test_reserved_check_does_not_fire_on_comparisons(self):
        report = expression_lint.lint_expression(
            "up = close > open; dn = up != 0; rank(up)")
        self.assertEqual(
            [e["code"] for e in report["errors"] if e["code"] == "reserved_identifier"],
            [])

    def test_confirmed_tail_binding_is_blocked_but_renamed_signal_is_allowed(self):
        rejected = expression_lint.lint_expression(
            "tail = ts_mean(returns,21); rank(tail)")
        self.assertEqual([e["identifier"] for e in rejected["errors"]
                          if e["code"] == "reserved_identifier"], ["tail"])
        for expression in ("tail_loss = ts_mean(returns,21); rank(tail_loss)",
                           "rank(returns, tail=0.05)"):
            report = expression_lint.lint_expression(expression)
            self.assertFalse(any(e["code"] == "reserved_identifier"
                                 for e in report["errors"]))

    def test_commas_inside_strings_are_ignored(self):
        calls = expression_lint.extract_calls(
            'group_neutralize(x, bucket(rank(cap), range="0.1,1,0.1"))')
        self.assertEqual([call["name"] for call in calls],
                         ["group_neutralize", "bucket", "rank"])

    def test_keyword_argument_does_not_trigger_arity_warning(self):
        # bucket's documented signature lists optional parameters, so passing
        # range= as a keyword legitimately leaves only two positional
        # arguments. Flagging that as a missing argument is a false positive.
        report = expression_lint.lint_expression(
            'group_neutralize(rank(cap), bucket(rank(cap), range="0.1,1,0.1"))',
            operator_index=self.index)
        codes = [w["code"] for w in report["warnings"]]
        self.assertNotIn("arity_suspicious", codes)

    def test_positional_arity_warning_still_fires(self):
        report = expression_lint.lint_expression(
            "rank(ts_delta(close))",
            operator_index=self.index)
        codes = [w["code"] for w in report["warnings"]]
        self.assertIn("arity_suspicious", codes)

    def test_two_dot_variadic_marker_is_not_a_parameter(self):
        # ``max(x, y, ..)`` documents "at least 2 inputs". Counting the ``..``
        # marker as a required parameter made the legal call max(a, b) warn.
        report = expression_lint.lint_expression(
            "rank(max(close, open))", operator_index=self.index)
        codes = [w["code"] for w in report["warnings"]]
        self.assertNotIn("arity_suspicious", codes)
        self.assertEqual(self.index["max"]["min_arity"], 2)
        self.assertIsNone(self.index["max"]["max_arity"])

    def test_three_dot_variadic_marker_also_accepted(self):
        index = expression_lint.build_operator_index(
            [{"name": "max", "definition": "max(x, y, ...)"}])
        self.assertEqual(index["max"]["min_arity"], 2)
        self.assertIsNone(index["max"]["max_arity"])

    def test_variadic_arithmetic_description_overrides_short_signature(self):
        # The real add signature omits an ellipsis although its description
        # explicitly allows more inputs. A full rolling-window sum is legal.
        expression = "add(" + ", ".join(["close"] * 21) + ", filter=false)"
        report = expression_lint.lint_expression(
            expression, operator_index=self.index)
        self.assertNotIn("arity_suspicious",
                         [w["code"] for w in report["warnings"]])
        self.assertEqual(self.index["add"]["min_arity"], 2)
        self.assertIsNone(self.index["add"]["max_arity"])

    def test_variadic_description_preserves_minimum_inputs(self):
        report = expression_lint.lint_expression(
            "add(close)", operator_index=self.index)
        self.assertIn("arity_suspicious",
                      [w["code"] for w in report["warnings"]])

    def test_short_signature_without_variadic_description_keeps_upper_bound(self):
        index = expression_lint.build_operator_index([
            {"name": "add", "category": "Arithmetic",
             "definition": "add(x, y, filter = false)"}])
        report = expression_lint.lint_expression(
            "add(close, open, high, low)", operator_index=index)
        self.assertIn("arity_suspicious",
                      [w["code"] for w in report["warnings"]])
        report = expression_lint.lint_expression(
            "subtract(close, open, high, low)", operator_index=self.index)
        self.assertIn("arity_suspicious",
                      [w["code"] for w in report["warnings"]])

    def test_variadic_prose_does_not_relax_non_arithmetic_signature(self):
        index = expression_lint.build_operator_index([
            {"name": "rank", "category": "Cross Sectional",
             "definition": "rank(x, rate=2)",
             "description": "Compare two or more inputs in a cross section."}])
        self.assertEqual(index["rank"]["max_arity"], 2)

    def test_signature_parsing_marks_optional_parameters(self):
        index = expression_lint.build_operator_index(
            [{"name": "ts_delta", "definition": "ts_delta(x, d)"},
             {"name": "rank", "definition": "rank(x, rate=2)"}])
        self.assertEqual(index["ts_delta"]["min_arity"], 2)
        self.assertEqual(index["ts_delta"]["max_arity"], 2)
        self.assertEqual(index["rank"]["min_arity"], 1)
        self.assertEqual(index["rank"]["max_arity"], 2)

    def test_quoted_defaults_do_not_change_signature_arity(self):
        index = expression_lint.build_operator_index([
            {"name": "bucket", "definition": 'bucket(rank(x), range="0,1,0.1", NaNGroup=False)'},
        ])
        self.assertEqual(index["bucket"]["min_arity"], 1)
        self.assertEqual(index["bucket"]["max_arity"], 3)
        self.assertEqual(index["bucket"]["optional_parameters"], ("range", "NaNGroup"))
        report = expression_lint.lint_expression('bucket(rank(close), "0,1,0.1")',
            operator_index={**self.index, **index})
        finding = next(warning for warning in report["warnings"] if warning["code"] == "named_parameter_recommended")
        self.assertIn('range="0,1,0.1"', finding["message"])

    def test_named_parameter_enforcement_matches_platform_evidence(self):
        report = expression_lint.lint_expression("hump(ts_delta(close, 5), 0.02)")
        self.assertEqual([row["code"] for row in report["errors"]], ["named_parameter_required"])
        self.assertIn("hump=0.02", report["errors"][0]["message"])
        self.assertTrue(expression_lint.lint_expression("hump(close, hump=0.02)")["ok"])
        index = expression_lint.build_operator_index([
            {"name": "ts_regression", "definition": "ts_regression(y, x, d, lag=0, rettype=0)"},
        ])
        report = expression_lint.lint_expression("ts_regression(close, volume, 63, 1, 0)", operator_index=index)
        self.assertTrue(report["ok"])
        finding = next(warning for warning in report["warnings"] if warning["code"] == "named_parameter_recommended")
        self.assertIn("lag=1, rettype=0", finding["message"])
        named = expression_lint.lint_expression("ts_regression(close, volume, 63, rettype=0)", operator_index=index)
        self.assertFalse(any(warning["code"] == "named_parameter_recommended" for warning in named["warnings"]))

    def test_unknown_operator_is_an_error(self):
        """`regression_neut` has a docs page but is not a real operator."""
        report = expression_lint.lint_expression(
            "rank(regression_neut(close, volume))", operator_index=self.index)
        self.assertFalse(report["ok"])
        self.assertEqual([error["code"] for error in report["errors"]],
                         ["unknown_operator"])
        self.assertEqual(report["errors"][0]["operator"], "regression_neut")

    def test_valid_expression_passes(self):
        report = expression_lint.lint_expression(
            "rank(ts_delta(close, 5))", operator_index=self.index)
        self.assertTrue(report["ok"])
        self.assertEqual(report["errors"], [])

    def test_unbalanced_parens_is_an_error(self):
        report = expression_lint.lint_expression(
            "rank(ts_delta(close, 5)", operator_index=self.index)
        self.assertFalse(report["ok"])
        self.assertIn("unbalanced_parens",
                      [error["code"] for error in report["errors"]])

    def test_unterminated_string_is_an_error(self):
        report = expression_lint.lint_expression(
            'bucket(rank(cap), range="0.1,1,0.1)', operator_index=self.index)
        self.assertFalse(report["ok"])
        self.assertIn("unbalanced_string",
                      [error["code"] for error in report["errors"]])

    def test_empty_expression_is_an_error(self):
        report = expression_lint.lint_expression("   ", operator_index=self.index)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["code"], "empty")

    def test_arity_below_minimum_warns(self):
        report = expression_lint.lint_expression(
            "ts_delta(close)", operator_index=self.index)
        self.assertTrue(report["ok"])  # a warning, not a hard failure
        self.assertIn("arity_suspicious",
                      [warning["code"] for warning in report["warnings"]])

    def test_unknown_identifier_warns_unless_strict(self):
        report = expression_lint.lint_expression(
            "rank(ts_delta(not_a_real_field, 5))",
            operator_index=self.index,
            known_fields={"close", "volume"})
        self.assertTrue(report["ok"])
        self.assertIn("unknown_identifier",
                      [warning["code"] for warning in report["warnings"]])

        strict = expression_lint.lint_expression(
            "rank(ts_delta(not_a_real_field, 5))",
            operator_index=self.index,
            known_fields={"close", "volume"},
            strict_fields=True)
        self.assertFalse(strict["ok"])

    def test_assigned_variables_are_not_treated_as_fields(self):
        # A composite names its intermediate legs; those names are locals, not
        # datafields. Flagging them made every readable multi-line expression
        # fail strict field checking.
        expression = (
            "lev = liabilities / assets;"
            "news = ts_mean(mean_news_impact_projection, 21);"
            "group_rank(lev, subindustry) + group_rank(news, subindustry)"
        )
        report = expression_lint.lint_expression(
            expression,
            operator_index=self.index,
            known_fields={"liabilities", "assets", "mean_news_impact_projection",
                          "subindustry"},
            strict_fields=True)
        flagged = [item.get("identifier") for item in report["errors"]
                   if item.get("code") == "unknown_identifier"]
        self.assertEqual(flagged, [])
        # The stub operator index does not know every call in the snippet, so the
        # assertion stays on what this test is about: locals must not be treated
        # as datafields, while a genuinely missing field still is.
        typo = expression_lint.lint_expression(
            expression + "; rank(not_a_real_field)",
            operator_index=self.index,
            known_fields={"liabilities", "assets", "mean_news_impact_projection",
                          "subindustry"},
            strict_fields=True)
        self.assertIn("not_a_real_field",
                      [item.get("identifier") for item in typo["errors"]
                       if item.get("code") == "unknown_identifier"])

    def test_offline_mode_skips_operator_check(self):
        report = expression_lint.lint_expression(
            "rank(regression_neut(close, volume))", operator_index=None)
        self.assertTrue(report["ok"])
        self.assertEqual(report["calls"][0]["name"], "rank")

    def test_denylist_block_severity_fails_lint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "deny.json")
            expression_lint.record_rejection("subtract", "Operator subtract boom",
                                             path=path, severity="block")
            denylist = expression_lint.load_denylist(path)
            report = expression_lint.lint_expression(
                "subtract(close, open)", operator_index=self.index,
                denylist=denylist)
            self.assertFalse(report["ok"])
            self.assertEqual(report["errors"][0]["code"], "operator_rejected")

    def test_denylist_warn_severity_only_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "deny.json")
            expression_lint.record_rejection(
                "subtract", "Operator subtract was rejected for this configuration",
                path=path, severity="warn")
            denylist = expression_lint.load_denylist(path)
            report = expression_lint.lint_expression(
                "subtract(close, open)", operator_index=self.index,
                denylist=denylist)
            self.assertTrue(report["ok"])
            self.assertEqual(report["warnings"][0]["code"], "operator_rejected")

    def test_rejection_count_increments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "deny.json")
            expression_lint.record_rejection("nope", "unknown operator nope", path=path)
            expression_lint.record_rejection("nope", "unknown operator nope", path=path)
            entries = expression_lint.load_denylist(path)
            self.assertEqual(entries["nope"]["count"], 2)

    def test_rejection_input_kind_is_read_from_the_message(self):
        self.assertEqual(
            expression_lint.rejection_input_kind(
                "Operator ts_backfill does not support event inputs."), "EVENT")
        self.assertIsNone(
            expression_lint.rejection_input_kind("Operator ts_backfill is unavailable"))

    def test_learned_warning_is_scoped_to_the_named_input_type(self):
        # One EVENT-field mistake used to warn on every later use of the operator,
        # MATRIX expressions included (236 warnings in one batch, none of them real).
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "deny.json")
            expression_lint.record_rejection(
                "ts_backfill", "Operator ts_backfill does not support event inputs",
                path=path, severity="warn")
            entries = expression_lint.load_denylist(path)
            self.assertEqual(entries["ts_backfill"]["input_kind"], "EVENT")
            types = {"close": "MATRIX", "mat": "MATRIX", "evt": "EVENT"}
            matrix_only = expression_lint.lint_expression(
                "rank(ts_backfill(mat, 20))", operator_index=self.index,
                denylist=entries, field_types=types)
            self.assertEqual(matrix_only["warnings"], [])
            with_event = expression_lint.lint_expression(
                "rank(ts_backfill(evt, 20))", operator_index=self.index,
                denylist=entries, field_types=types)
            self.assertEqual(with_event["warnings"][0]["code"], "operator_rejected")

    def test_scoped_warning_is_reported_as_unverified_without_a_field_table(self):
        # The warning's whole content is "this input kind was refused"; without a
        # field table that claim cannot be checked, so it is listed once instead of
        # repeated on every call site.
        entries = {"ts_backfill": {"severity": "warn", "input_kind": "EVENT",
                                   "message": "does not support event inputs"}}
        report = expression_lint.lint_expression(
            "rank(ts_backfill(close, 20))", operator_index=self.index,
            denylist=entries)
        self.assertEqual(report["warnings"], [])
        self.assertEqual(report["denylist_unverified"], ["ts_backfill"])

    def test_block_records_fire_even_without_a_field_table(self):
        entries = {"pasteurize": {"severity": "block",
                                  "message": "unknown operator"}}
        report = expression_lint.lint_expression(
            "rank(pasteurize(close))", operator_index=self.index,
            denylist=entries)
        self.assertFalse(report["ok"])
        self.assertEqual(report["errors"][0]["code"], "operator_rejected")

    def test_corrupt_denylist_degrades_to_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "deny.json")
            Path(path).write_text("{not json", encoding="utf-8")
            self.assertEqual(expression_lint.load_denylist(path), {})

    def test_lint_all_flattens_errors(self):
        report = expression_lint.lint_all(
            [("rank(close)", None), ("rank(bogus_op(close))", 4)],
            operator_index=self.index)
        self.assertFalse(report["ok"])
        self.assertEqual(report["expressions"], 2)
        self.assertEqual(len(report["errors"]), 1)
        self.assertIn("expression", report["errors"][0])


class CatalogValidationTests(unittest.TestCase):
    """Lint and simulation preflight share a catalog without touching user data."""

    def setUp(self):
        self.session = object()
        records = [
            datafield("catalog_vector", "Events", dataset="pv1", type_="VECTOR"),
            datafield("close", "Close", dataset="pv1"),
            datafield("annual_field", "Annual", dataset="fundamental6"),
            {"id": "forecast_field", "type": "MATRIX", "dataset": "analyst4"},
        ]
        operators = OPERATORS + [{"name": "vec_avg", "category": "Vector",
                                  "definition": "vec_avg(x)"}]
        def fields(_session, **kwargs):
            if kwargs.get("report") is not None:
                kwargs["report"].update(state="verified", scope={}, coverage={"complete": False})
            return records

        def catalog(_session, **kwargs):
            if kwargs.get("report") is not None:
                kwargs["report"].update(complete=True)
            return operators

        def search(_session, field, _scope, **kwargs):
            return {"matches": [row for row in records if row["id"] == field],
                    "returned_count": len(records), "reported_count": len(records), "complete": True}

        patches = {
            "fields": mock.patch.object(field_index, "fetch_all_fields", side_effect=fields),
            "search": mock.patch.object(machine_lib, "search_datafield", side_effect=search),
            "operators": mock.patch.object(machine_lib, "fetch_operators", side_effect=catalog),
            "denylist": mock.patch.object(expression_lint, "load_denylist", return_value={}),
            "units": mock.patch.object(expression_units, "load_field_units", return_value={}),
            "sessions": mock.patch.object(cli_validation, "with_session",
                                          side_effect=lambda args, work: work(self.session)),
        }
        for name, patcher in patches.items():
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)

    def args(self, expression="rank(close)", **overrides):
        values = {"expression": expression, "offline": False,
                  "strict_fields": False, "allow_lint_errors": True}
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_lint_and_preflight_agree_on_catalog_types_and_market_fields(self):
        for expression, error, turnover in [
            ("rank(catalog_vector)", "type_mismatch", False),
            ("rank(vec_avg(catalog_vector))", None, False),
            ("rank(annual_field)", None, True),
            ("rank(forecast_field)", None, True),
        ]:
            with self.subTest(expression=expression):
                args = self.args(expression)
                self.fields.reset_mock()
                if error:
                    with self.assertRaises(cli_validation.CliError) as failure:
                        cli_validation.cmd_lint(args, None)
                    document = failure.exception.details
                else:
                    document = cli_validation.cmd_lint(args, None)
                self.fields.assert_called_once()
                self.assertEqual(document["known_field_count"], 4)
                self.fields.reset_mock()
                self.search.reset_mock()
                preflight = cli_validation._preflight_lint(
                    self.session, [(expression, 4)], document["settings"], args)
                self.fields.assert_not_called()
                self.search.assert_called_once()
                result = document["results"][0]
                self.assertEqual(result["errors"], preflight["results"][0]["errors"])
                self.assertEqual(result["warnings"], preflight["results"][0]["warnings"])
                self.assertEqual({item["code"] for item in result["errors"]},
                                 {error} if error else set())
                self.assertEqual("turnover_floor_risk" in
                                 {item["code"] for item in result["warnings"]}, turnover)


    def test_offline_lint_never_opens_a_session_or_fetches_metadata(self):
        args = self.args("rank(catalog_vector)", offline=True,
                         strict_fields=True, denylist="chosen-denylist.json")
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(machine_lib.research_paths, "metadata_root", return_value=directory), \
                mock.patch.object(machine_lib, "load_session") as load_session, \
                mock.patch.object(machine_lib, "login") as login:
            document = cli_validation.cmd_lint(args, None)
        self.assertTrue(document["ok"])
        self.assertFalse(document["catalog_checked"])
        self.assertIsNone(document["known_field_count"])
        self.sessions.assert_not_called()
        load_session.assert_not_called()
        login.assert_not_called()
        self.fields.assert_not_called()
        self.search.assert_not_called()
        self.operators.assert_not_called()

    def test_unknown_fields_still_follow_strict_mode(self):
        args = self.args("rank(missing_catalog_field)")
        report = cli_validation.cmd_lint(args, None)["results"][0]
        self.assertIn("unknown_identifier", {item["code"] for item in report["warnings"]})
        args.strict_fields = True
        with self.assertRaises(cli_validation.CliError) as failure:
            cli_validation.cmd_lint(args, None)
        errors = failure.exception.details["results"][0]["errors"]
        self.assertIn("unknown_identifier", {item["code"] for item in errors})

    def test_preflight_preserves_refusal_override_and_metadata_degradation(self):
        args = self.args(allow_lint_errors=False)
        with self.assertRaises(cli_validation.CliError):
            cli_validation._preflight_lint(self.session, [("rank(catalog_vector)", 4)], {}, args)
        args.allow_lint_errors = True
        report = cli_validation._preflight_lint(
            self.session, [("rank(catalog_vector)", 4)], {}, args)
        self.assertFalse(report["ok"])
        self.search.side_effect = machine_lib.ServiceError("field metadata unavailable")
        self.operators.side_effect = RuntimeError("operator metadata unavailable")
        args.allow_lint_errors = False
        with self.assertRaises(cli_validation.CliError) as failure:
            cli_validation._preflight_lint(
                self.session, [("rank(missing_catalog_field)", 4)], {}, args)
        report = failure.exception.details
        self.assertFalse(report["ok"])
        self.assertEqual(report["coverage"], {"fields": "unknown", "operators": "unknown"})
        args.allow_lint_errors = True
        overridden = cli_validation._preflight_lint(
            self.session, [("rank(missing_catalog_field)", 4)], {}, args)
        self.assertFalse(overridden["ok"])
        args.allow_lint_errors = False
        self.denylist.return_value = {"rank": {"severity": "block", "reason": "rejected"}}
        with self.assertRaises(cli_validation.CliError):
            cli_validation._preflight_lint(self.session, [("rank(close)", 4)], {}, args)

    def test_guarded_check_rejects_vector_but_accepts_reduction(self):
        report = guarded_sim.check(
            ["rank(catalog_vector)", "rank(vec_avg(catalog_vector))"],
            session=self.session)
        self.assertEqual({item["code"] for item in report["results"][0]["errors"]},
                         {"type_mismatch"})
        self.assertTrue(report["results"][1]["ok"])

    def test_guarded_direct_simulation_rejects_positional_hump_threshold(self):
        with mock.patch.object(guarded_sim, "_catalog", return_value=(None, {"close"}, {})), \
                mock.patch.object(machine_lib, "simulate_alphas") as dispatch:
            with self.assertRaisesRegex(guarded_sim.UnknownNameError, "hump=0.02"):
                guarded_sim.simulate(["hump(close, 0.02)"], session=self.session)
            dispatch.assert_not_called()

    def test_guarded_reuse_is_bound_to_exact_settings_and_expressions(self):
        expression = "rank(vec_avg(catalog_vector))"
        settings = machine_lib.resolve_settings({"decay": 4})
        report = cli_validation._preflight_lint(
            self.session, [(expression, 4)], settings, self.args(expression))
        self.fields.reset_mock()
        with mock.patch.object(guarded_sim, "check", side_effect=AssertionError("duplicate catalog enumeration")):
            rows = guarded_sim.simulate([expression], settings, session=self.session,
                                        preflight=report, dry_run=True)
            self.assertEqual(rows[0]["payload"]["regular"], expression)
            self.assertEqual(rows[0]["payload"]["settings"], settings)
            for expressions, changed in ((["rank(close)"], settings),
                                         ([expression], {**settings, "decay": 5}),
                                         ([expression], {**settings, "futureOption": True})):
                with self.subTest(settings=changed), self.assertRaises(guarded_sim.UnknownNameError):
                    guarded_sim.simulate(expressions, changed, session=self.session,
                                         preflight=report, force=True, dry_run=True)
        self.fields.assert_not_called()

    def test_guarded_force_cannot_bypass_authoritative_setting_rejection(self):
        settings = machine_lib.resolve_settings({"decay": 4})
        report = {"checked_requests": {"settings": settings, "pairs": [["rank(close)", 4]]},
                  "errors": [{"code": "unsupported_setting", "setting": "decay"}]}
        with self.assertRaises(guarded_sim.UnknownNameError):
            guarded_sim.simulate(["rank(close)"], settings, session=self.session,
                                 preflight=report, force=True, dry_run=True)


class AlphaRegistryTests(unittest.TestCase):
    def _alpha(self, alpha_id="ABC123", expression="rank(close)", sharpe=1.4,
               fitness=1.1, checks=None, status="COMPLETE"):
        return {
            "alpha_id": alpha_id,
            "expression": expression,
            "decay": 4,
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1,
                         "neutralization": "SUBINDUSTRY"},
            "metrics": {"sharpe": sharpe, "fitness": fitness, "turnover": 0.12},
            "checks": checks if checks is not None else [
                {"name": "LOW_SHARPE", "result": "PASS"},
                {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
            ],
            "status": status,
        }

    def test_record_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reg.jsonl")
            entry = alpha_registry.build_entry(
                self._alpha(), idea="Idea 47", mechanism="share retirement",
                verdict="candidate", note="kept")
            alpha_registry.record_entry(entry, path)
            loaded = alpha_registry.load_entries(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["alpha_id"], "ABC123")
            self.assertEqual(loaded[0]["idea"], "Idea 47")
            self.assertEqual(loaded[0]["metrics"]["sharpe"], 1.4)
            # decay is folded into settings so an entry is self-contained.
            self.assertEqual(loaded[0]["settings"]["decay"], 4)

    def test_newest_entry_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reg.jsonl")
            first = alpha_registry.build_entry(self._alpha(sharpe=0.5),
                                              verdict="rejected")
            alpha_registry.record_entry(first, path)
            second = alpha_registry.build_entry(self._alpha(sharpe=1.9),
                                               verdict="candidate")
            alpha_registry.record_entry(second, path)
            loaded = alpha_registry.load_entries(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["metrics"]["sharpe"], 1.9)
            self.assertEqual(loaded[0]["verdict"], "candidate")

    def test_skip_unchanged_avoids_duplicate_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reg.jsonl")
            entry = alpha_registry.build_entry(self._alpha(), verdict="candidate")
            _, first = alpha_registry.record_entry(entry, path)
            again = alpha_registry.build_entry(self._alpha(), verdict="candidate")
            _, second = alpha_registry.record_entry(again, path)
            self.assertTrue(first)
            self.assertFalse(second)
            self.assertEqual(len(Path(path).read_text(encoding="utf-8").splitlines()), 1)

    def test_a_row_without_metrics_cannot_replace_one_with_metrics(self):
        # The newest row wins, so recording a metrics-less row silently deletes the
        # metrics from every view. That happened for real on 2026-11-01: a misread
        # platform payload wrote metrics=None over a live alpha and the record still
        # looked fine. Refusing is the cheap fix.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reg.jsonl")
            alpha_registry.record_entry(
                alpha_registry.build_entry(self._alpha(), verdict="candidate"), path)
            blind = alpha_registry.build_entry(
                {"alpha_id": "ABC123", "expression": "rank(close)", "metrics": {}},
                verdict="candidate")
            with self.assertRaises(ValueError):
                alpha_registry.record_entry(blind, path)
            # The stored row keeps its metrics.
            self.assertEqual(alpha_registry.load_entries(path)[0]["metrics"]["sharpe"], 1.4)

    def test_losing_metrics_on_purpose_is_allowed_when_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reg.jsonl")
            alpha_registry.record_entry(
                alpha_registry.build_entry(self._alpha(), verdict="candidate"), path)
            blind = alpha_registry.build_entry(
                {"alpha_id": "ABC123", "expression": "rank(close)", "metrics": {}},
                verdict="candidate")
            _, written = alpha_registry.record_entry(blind, path,
                                                     allow_metrics_loss=True)
            self.assertTrue(written)

    def test_failing_checks_are_extracted(self):
        checks = [{"name": "LOW_SHARPE", "result": "PASS"},
                  {"name": "CONCENTRATED_WEIGHT", "result": "FAIL"}]
        entry = alpha_registry.build_entry(self._alpha(checks=checks))
        self.assertEqual(entry["failing_checks"], ["CONCENTRATED_WEIGHT"])

    def test_entry_without_alpha_id_is_keyed_by_expression_and_settings(self):
        # Keying on the expression alone conflated one formula run under two
        # universes, so the second record silently replaced the first.
        alpha = self._alpha(alpha_id=None)
        entry = alpha_registry.build_entry(alpha, verdict="rejected")
        self.assertTrue(entry["key"].startswith(("text:", "expr2:")))
        self.assertTrue(entry["key"].startswith(entry["expression_hash"]))
        self.assertIn("@", entry["key"])
        other = alpha_registry.build_entry(
            dict(alpha, settings={"universe": "TOP500", "decay": 12}),
            verdict="rejected")
        self.assertNotEqual(entry["key"], other["key"])

    def test_invalid_verdict_rejected(self):
        with self.assertRaises(ValueError):
            alpha_registry.build_entry(self._alpha(), verdict="amazing")

    def test_summarize_counts_and_ranks(self):
        entries = [
            alpha_registry.build_entry(self._alpha("A1", sharpe=0.4), verdict="rejected"),
            alpha_registry.build_entry(self._alpha("A2", sharpe=1.8,
                                                   expression="rank(open)"),
                                       verdict="candidate"),
        ]
        summary = alpha_registry.summarize(entries)
        self.assertEqual(summary["total"], 2)
        self.assertEqual(summary["by_verdict"]["candidate"], 1)
        self.assertEqual(summary["best"][0]["alpha_id"], "A2")

    def test_markdown_render_includes_every_alpha(self):
        entries = [alpha_registry.build_entry(self._alpha("A1"))]
        markdown = alpha_registry.render_markdown(entries)
        self.assertIn("| alpha |", markdown)
        self.assertIn("A1", markdown)

    def test_corrupt_lines_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "reg.jsonl")
            entry = alpha_registry.build_entry(self._alpha(), verdict="watch")
            alpha_registry.record_entry(entry, path)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write("this is not json\n\n")
            loaded = alpha_registry.load_entries(path)
            self.assertEqual(len(loaded), 1)

    def test_missing_registry_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                alpha_registry.load_entries(os.path.join(tmp, "nope.jsonl")), [])


class ResearchPathTests(unittest.TestCase):
    """Results must land outside the git working tree, on a persistent volume."""

    def test_env_var_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "custom-results")
            old = os.environ.get(research_paths.ENV_VAR)
            os.environ[research_paths.ENV_VAR] = target
            try:
                self.assertEqual(research_paths.research_dir(), target)
                self.assertEqual(research_paths.source(), "env:" + research_paths.ENV_VAR)
                self.assertEqual(research_paths.resolve("x.json"),
                                 os.path.join(target, "x.json"))
            finally:
                if old is None:
                    del os.environ[research_paths.ENV_VAR]
                else:
                    os.environ[research_paths.ENV_VAR] = old

    def test_default_is_outside_the_repository(self):
        old = os.environ.pop(research_paths.ENV_VAR, None)
        try:
            path = os.path.abspath(research_paths.research_dir())
        finally:
            if old is not None:
                os.environ[research_paths.ENV_VAR] = old
        repo = str(ROOT)
        self.assertFalse(
            path == repo or path.startswith(repo + os.sep),
            "research output must not live inside the git working tree: " + path)

    def test_ensure_dir_creates_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "nested", "results")
            old = os.environ.get(research_paths.ENV_VAR)
            os.environ[research_paths.ENV_VAR] = target
            try:
                self.assertFalse(os.path.isdir(target))
                self.assertEqual(research_paths.ensure_dir(), target)
                self.assertTrue(os.path.isdir(target))
            finally:
                if old is None:
                    del os.environ[research_paths.ENV_VAR]
                else:
                    os.environ[research_paths.ENV_VAR] = old

    def test_default_paths_follow_the_shared_root(self):
        base = research_paths.research_dir()
        self.assertTrue(alpha_registry.default_registry_path().startswith(base))
        self.assertTrue(expression_lint.default_denylist_path().startswith(base))


if __name__ == "__main__":
    unittest.main()


class OutOfSampleSplitTests(unittest.TestCase):
    """BRAIN's train/test split is the only OOS evidence the API exposes."""

    def test_extract_split_reads_train_and_test_blocks(self):
        import machine_lib as ml

        # Synthetic metrics distinguish full-window, train and test values.
        payload = {
            "settings": {"testPeriod": "P1Y"},
            "is": {"sharpe": 1.5},
            "train": {"sharpe": 2.0, "fitness": 1.5, "startDate": "2019-01-01"},
            "test": {"sharpe": 0.5, "fitness": 0.2, "turnover": 0.1,
                     "startDate": "2022-12-31", "endDate": "2023-12-31"},
        }
        split = ml.extract_split(payload)
        self.assertEqual(split["test_period"], "P1Y")
        self.assertAlmostEqual(split["train"]["sharpe"], 2.0)
        self.assertAlmostEqual(split["test"]["sharpe"], 0.5)
        self.assertEqual(split["test"]["startDate"], "2022-12-31")
        # Keys outside the metric allow-list must not leak through.
        self.assertNotIn("is", split)

    def test_extract_split_returns_none_without_a_split(self):
        import machine_lib as ml

        # testPeriod P0Y leaves no train/test blocks: there is nothing to report.
        self.assertIsNone(ml.extract_split({"settings": {"testPeriod": "P0Y"}, "is": {}}))
        self.assertIsNone(ml.extract_split(None))

    def test_registry_keeps_out_of_sample(self):
        split = {"test_period": "P1Y", "train": {"sharpe": 2.0}, "test": {"sharpe": 0.5}}
        entry = alpha_registry.build_entry(
            {"alpha_id": "ALPHA_A", "expression": "rank(close)", "status": "UNSUBMITTED",
             "metrics": {"sharpe": 1.5, "fitness": 1.2}, "checks": [], "out_of_sample": split},
            idea="synthetic split", mechanism="stability", verdict="candidate",
        )
        self.assertEqual(entry["out_of_sample"], split)


class CheckReconciliationTests(unittest.TestCase):
    """BRAIN can serve a cached verdict beside a refreshed value.

    A value above a ceiling can retain a cached "PASS" label. A decision must follow
    the current number rather than that stale label.
    """

    def test_ceiling_check_contradiction_is_flagged(self):
        verdict = machine_lib.reconcile_check(
            "SELF_CORRELATION",
            {"value": 0.8, "limit": 0.7, "result": "PASS"},
        )
        self.assertEqual(verdict["expected"], "FAIL")
        self.assertFalse(verdict["consistent"])

    def test_ceiling_check_agreement(self):
        verdict = machine_lib.reconcile_check(
            "SELF_CORRELATION",
            {"value": 0.5, "limit": 0.7, "result": "PASS"},
        )
        self.assertEqual(verdict["expected"], "PASS")
        self.assertTrue(verdict["consistent"])

    def test_floor_check_uses_the_opposite_direction(self):
        low = machine_lib.reconcile_check(
            "LOW_SHARPE", {"value": 0.5, "limit": 1.25, "result": "PASS"})
        self.assertEqual(low["expected"], "FAIL")
        good = machine_lib.reconcile_check(
            "LOW_SHARPE", {"value": 2.1, "limit": 1.25, "result": "PASS"})
        self.assertTrue(good["consistent"])

    def test_regular_submission_count_reaches_quota_at_the_limit(self):
        for used, expected in ((0, "PASS"), (3, "PASS"), (4, "FAIL"), (5, "FAIL")):
            with self.subTest(used=used):
                check = {"value": used, "limit": 4, "result": expected}
                verdict = machine_lib.reconcile_check("REGULAR_SUBMISSION", check)
                self.assertEqual(verdict, {"expected": expected, "consistent": True})

        stale = {"value": 4, "limit": 4, "result": "PASS"}
        result = machine_lib.reconcile_check("REGULAR_SUBMISSION", stale)
        self.assertEqual(result, {"expected": "FAIL", "consistent": False})
        self.assertEqual(stale["result"], "PASS")

    def test_checks_without_value_are_not_reconciled(self):
        self.assertIsNone(machine_lib.reconcile_check(
            "CONCENTRATED_WEIGHT", {"value": None, "limit": None, "result": "PASS"}))
        self.assertIsNone(machine_lib.reconcile_check(
            "SELF_CORRELATION", {"value": None, "limit": None, "result": "PENDING"}))


class RegistryQueryTests(unittest.TestCase):
    """`ledger list` exists so a field is not re-tested by accident."""

    ENTRIES = [
        {"alpha_id": "A1", "verdict": "candidate", "idea": "Idea 70",
         "mechanism": "value_quality", "expression": "rank(cashflow_op/cap)",
         "metrics": {"sharpe": 1.5, "fitness": 1.4}},
        {"alpha_id": "A2", "verdict": "rejected", "idea": "Idea 71",
         "mechanism": "short_interest", "expression": "rank(-news_short_interest)",
         "metrics": {"sharpe": -0.9, "fitness": -0.3}},
        {"alpha_id": "A3", "verdict": "rejected", "idea": "Idea 72",
         "mechanism": "revision_gap",
         "expression": "rank(ts_delta(anl4_cfo_number,63))",
         "metrics": {"fitness": 0.2}},
    ]

    def test_field_match_finds_prior_use(self):
        found = alpha_registry.find_entries(self.ENTRIES, field="anl4_cfo_number")
        self.assertEqual([e["alpha_id"] for e in found], ["A3"])

    def test_field_match_is_case_insensitive(self):
        self.assertEqual(
            len(alpha_registry.find_entries(self.ENTRIES, field="CASHFLOW_OP")), 1)

    def test_verdict_and_fitness_filters_stack(self):
        rejected = alpha_registry.find_entries(self.ENTRIES, verdicts=["rejected"])
        self.assertEqual(len(rejected), 2)
        strong = alpha_registry.find_entries(self.ENTRIES, min_fitness=1.0)
        self.assertEqual([e["alpha_id"] for e in strong], ["A1"])
        both = alpha_registry.find_entries(
            self.ENTRIES, verdicts=["rejected"], min_fitness=1.0)
        self.assertEqual(both, [])

    def test_mechanism_substring(self):
        found = alpha_registry.find_entries(self.ENTRIES, mechanism="interest")
        self.assertEqual([e["alpha_id"] for e in found], ["A2"])

    def test_no_filters_returns_everything(self):
        self.assertEqual(len(alpha_registry.find_entries(self.ENTRIES)), 3)

    def test_family_is_declared_and_validated(self):
        # ``family`` is the number to quote when the question is "how many
        # independent bets", so it must be a closed vocabulary: mechanism
        # labels overstate diversity (13 book alphas, 11 labels, 4 families).
        self.assertIn("oi", alpha_registry.FAMILIES)
        self.assertIn("quality", alpha_registry.FAMILIES)
        entry = alpha_registry.build_entry(
            {"alpha_id": "Z1", "expression": "rank(cashflow_op/cap)"},
            verdict="candidate", mechanism="value_quality", family="quality")
        self.assertEqual(entry["family"], "quality")
        with self.assertRaises(ValueError):
            alpha_registry.build_entry(
                {"alpha_id": "Z2", "expression": "x"}, family="value-ish")

    def test_find_filters_by_family(self):
        entries = [
            dict(self.ENTRIES[0], family="quality"),
            dict(self.ENTRIES[1], family="attention"),
            dict(self.ENTRIES[2], family="analyst"),
        ]
        found = alpha_registry.find_entries(entries, family="quality")
        self.assertEqual([e["alpha_id"] for e in found], ["A1"])

    def test_summarize_counts_families_and_unclassified(self):
        entries = [
            dict(self.ENTRIES[0], family="quality"),
            dict(self.ENTRIES[1], family="quality"),
            dict(self.ENTRIES[2]),
        ]
        summary = alpha_registry.summarize(entries)
        self.assertEqual(summary["by_family"], {"quality": 2})
        self.assertEqual(summary["family_count"], 1)
        self.assertEqual(summary["unclassified_family"], 1)

    def test_falsified_is_a_distinct_verdict(self):
        # A refuted pre-registration is a result, not a failure: it must stay
        # distinguishable from "the expression underperformed" so a later round
        # does not re-open the mechanism by accident.
        self.assertIn("falsified", alpha_registry.VERDICTS)
        self.assertIn("rejected", alpha_registry.VERDICTS)
        found = alpha_registry.find_entries(self.ENTRIES, verdicts=["falsified"])
        self.assertEqual(found, [])


class OperatorBudgetTests(unittest.TestCase):
    """The platform limits operator *instances*, not distinct operators.

    Two composites in this campaign were rejected after spending quota with
    "Expression with 78 operators exceeds limit of 64" and the same message at 95.
    The estimate here reproduces both numbers exactly, which is why it is trusted to
    reject locally instead of at the simulator.
    """

    def test_known_rejections_are_predicted(self):
        block = ("onv = open / ts_delay(close, 1) - 1; intr = close / open - 1; "
                 "oiv = rank(ts_sum(onv, 10)) - rank(ts_sum(intr, 10)); ")
        # Ten operator instances per block; eight blocks is comfortably over the wall.
        self.assertGreater(expression_lint.estimate_operator_count(block * 8),
                           expression_lint.OPERATOR_LIMIT)

    def test_small_expression_has_no_finding(self):
        self.assertEqual(
            expression_lint.operator_budget_findings("rank(close) - 0.5"), [])

    def test_limit_is_an_error_and_warn_band_is_a_warning(self):
        self.assertEqual(
            expression_lint.operator_budget_findings("rank(a)", limit=0, warn=0)[0]["severity"],
            "error")
        self.assertEqual(
            expression_lint.operator_budget_findings("rank(a) + rank(b)",
                                                     limit=10, warn=1)[0]["severity"],
            "warning")

    def test_lint_surfaces_the_finding(self):
        # Distinct-operator count stays small; only the instance count is over.
        expression = " + ".join(["rank(close)"] * 70)
        result = expression_lint.lint_expression(expression)
        codes = {item.get("code") for item in result["errors"]}
        self.assertIn("operator_budget", codes)
        self.assertGreater(result["operator_estimate"], expression_lint.OPERATOR_LIMIT)


class UnitProbeTests(unittest.TestCase):
    """Probe interpretation, pinned to the simulator's own wording.

    The first version read the "found" side of
    ``expected "Unit[TSPrice:1]", found "Unit[]"`` and therefore recorded every
    price-denominated field as dimensionless. Only printing the raw error showed it.
    """

    def test_expected_side_is_the_field_unit(self):
        record = {"status": "WARNING",
                  "error": 'Incompatible unit for input of "add" at index 1, '
                           'expected "Unit[TSPrice:1]", found "Unit[]".'}
        unit, _note = probe_units.interpret(record)
        self.assertEqual(unit, "Unit[TSPrice:1]")

    def test_clean_probe_means_dimensionless(self):
        self.assertEqual(probe_units.interpret({"status": "COMPLETE", "error": None})[0],
                         "dimensionless")

    def test_unknown_field_is_not_a_unit(self):
        unit, note = probe_units.interpret(
            {"status": "ERROR", "error": "Attempted to use unknown variable foo"})
        self.assertIsNone(unit)
        self.assertIn("does not exist", note)

    def test_raw_error_is_kept_for_other_failures(self):
        unit, note = probe_units.interpret(
            {"status": "ERROR", "error": "some other rejection"})
        self.assertIsNone(unit)
        self.assertIn("some other rejection", note)


class TrailingTokenTests(unittest.TestCase):
    """PDF extraction glued page numbers onto eight of the 101 formulas."""

    def test_trailing_digit_is_an_error(self):
        report = expression_lint.lint_expression("(if_else((adv20 < volume), 1, -1)) 9")
        codes = {item.get("code") for item in report["errors"]}
        self.assertIn("trailing_token", codes)

    def test_clean_expression_has_no_finding(self):
        self.assertEqual(
            expression_lint.trailing_token_findings("(if_else((adv20 < volume), 1, -1))"),
            [])

    def test_plain_expression_without_parens_is_fine(self):
        self.assertEqual(expression_lint.trailing_token_findings("rank(close) - 0.5"), [])


class VectorFieldTests(unittest.TestCase):
    """A third of the catalogue is VECTOR, and most operators cannot read it.

    A forum report documents rank() and ts_backfill() failing with "event input" on
    such a field while ts_sum() works; this account hit "Operator multiply does not
    support event inputs" independently. Batch templating without this check fails
    en masse.
    """

    TYPES = {"mdl109_eps_sur_decay": "VECTOR", "close": "MATRIX",
             "five_minute_price_change_pct": "VECTOR"}

    def test_rank_on_a_vector_field_is_flagged(self):
        findings = expression_lint.vector_findings(
            "rank(mdl109_eps_sur_decay)", self.TYPES)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["operator"], "rank")

    def test_aggregation_is_the_documented_workaround(self):
        self.assertEqual(
            expression_lint.vector_findings("ts_sum(mdl109_eps_sur_decay, 90)", self.TYPES),
            [])

    def test_matrix_field_is_not_flagged(self):
        self.assertEqual(
            expression_lint.vector_findings("rank(close)", self.TYPES), [])

    def test_aggregation_inside_another_call_is_accepted(self):
        # rank(vec_avg(vector_field)) is the documented workaround. The first version
        # scanned the outer call's whole argument text and flagged it, blocking four
        # legitimate expressions.
        self.assertEqual(
            expression_lint.vector_findings(
                "rank(vec_avg(five_minute_price_change_pct))", self.TYPES), [])

    def test_direct_use_inside_a_rejecting_operator_is_flagged(self):
        findings = expression_lint.vector_findings(
            "rank(five_minute_price_change_pct)", self.TYPES)
        self.assertEqual(findings[0]["operator"], "rank")

    def test_strict_mode_escalates_to_error(self):
        finding = expression_lint.vector_findings(
            "rank(mdl109_eps_sur_decay)", self.TYPES, strict=True)[0]
        self.assertEqual(finding["severity"], "error")

    def test_no_type_information_means_no_finding(self):
        self.assertEqual(expression_lint.vector_findings("rank(anything)", None), [])

    def test_lint_surfaces_it(self):
        # The handover: this used to be reported by the hand-built VECTOR denylist as
        # `vector_field_input`. The signature table now derives the same verdict as
        # `type_mismatch`, and the denylist only covers operators the table lacks, so the
        # problem is reported once and with expected/actual types attached.
        report = expression_lint.lint_expression(
            "rank(mdl109_eps_sur_decay)", field_types=self.TYPES)
        codes = {item.get("code") for item in report["warnings"] + report["errors"]}
        self.assertIn("type_mismatch", codes)
        self.assertNotIn("vector_field_input", codes)


class AlphaMetadataTests(unittest.TestCase):
    """name and category are writable; description does not exist.

    Eighteen candidate spellings for a description all return "Unexpected property", so
    none is invented: the rule is name and category, and tags stay available as the
    platform's only free-text list.
    """

    class _Session:
        def __init__(self, status=200, payload=None, echo=None):
            self.status_code = status
            self.payload = payload or {}
            self.echo = echo
            self.sent = None

        def patch(self, url, json=None, timeout=None):
            self.sent = json
            outer = self

            class _R:
                status_code = outer.status_code
                text = ""

            return _R()

    def test_invalid_category_is_refused_before_the_call(self):
        with self.assertRaises(ValueError) as ctx:
            machine_lib.set_alpha_metadata(AlphaMetadataTests._Session(),
                                           "A", category="NOT_A_CATEGORY")
        self.assertIn("category must be one of", str(ctx.exception))

    def test_tags_are_sent_as_a_list(self):
        session = AlphaMetadataTests._Session()
        with mock.patch.object(machine_lib, "fetch_alpha_metrics",
                               return_value={"id": "A", "name": "n",
                                             "category": "VOLUME",
                                             "tags": ["t"]}):
            machine_lib.set_alpha_metadata(session, "A", name="n",
                                           category="VOLUME", tags=["t"])
        self.assertIsInstance(session.sent["tags"], list)

    def test_metadata_that_does_not_stick_raises(self):
        # The API answers 200 for updates it has only accepted; the write is verified
        # by re-reading, the same way a submission is verified by dateSubmitted.
        session = AlphaMetadataTests._Session()
        with mock.patch.object(machine_lib, "fetch_alpha_metrics",
                               return_value={"id": "A", "name": None,
                                             "category": None, "tags": []}):
            with self.assertRaises(machine_lib.ServiceError) as ctx:
                machine_lib.set_alpha_metadata(session, "A", name="n")
        self.assertIn("did not stick", str(ctx.exception))

    def test_nothing_to_update_is_refused(self):
        with self.assertRaises(ValueError):
            machine_lib.set_alpha_metadata(AlphaMetadataTests._Session(), "A")


class SelfCorrelationTests(unittest.TestCase):
    """The platform's self-correlation view, and the substitute route's arithmetic.

    A forum thread documents two things this pins: the endpoint answers 200 with an
    empty body plus Retry-After when it is not ready (reading that as "no data" reports
    an alpha as uncorrelated), and the rule allows a correlated alpha through when its
    Sharpe exceeds, by the margin, the Sharpe of *every* correlated alpha.
    """

    def test_no_counterparts_above_the_limit_is_clear(self):
        verdict = machine_lib.self_correlation_verdict(
            {"records": [["A", None, "EQUITY", "USA", "TOP3000", 0.31, 2.0, 0.1, 0.1, 1.5, 0.001]]})
        self.assertFalse(verdict["blocked"])

    def test_an_empty_payload_is_unknown_not_clear(self):
        # No records means "not scored yet", not "uncorrelated". Reporting it as clear
        # is how an unscored alpha gets described as submittable.
        verdict = machine_lib.self_correlation_verdict({"records": []})
        self.assertFalse(verdict["blocked"])
        self.assertFalse(verdict["known"])

    def test_a_scored_alpha_with_low_pairs_is_known_and_clear(self):
        verdict = machine_lib.self_correlation_verdict(
            {"records": [["A", None, "EQUITY", "USA", "TOP3000", 0.31, 2.0, 0.1, 0.1, 1.5, 0.001]]})
        self.assertTrue(verdict["known"])
        self.assertFalse(verdict["blocked"])

    def test_bar_uses_the_highest_counterpart_sharpe_not_the_correlated_one(self):
        # The tempting shortcut is to take the 0.90 pair's Sharpe; a second pair at
        # 0.84 with a higher Sharpe raises the bar and the shortcut would pass it.
        records = [
            ["low_sharpe", None, "EQUITY", "USA", "TOP3000", 0.90, 1.50, 0.1, 0.1, 1.2, 0.001],
            ["high_sharpe", None, "EQUITY", "USA", "TOP3000", 0.84, 2.50, 0.1, 0.1, 2.0, 0.001],
        ]
        verdict = machine_lib.self_correlation_verdict({"records": records})
        self.assertTrue(verdict["blocked"])
        self.assertAlmostEqual(verdict["sharpe_needed"], 2.75, places=3)

    def test_pairs_below_the_limit_do_not_raise_the_bar(self):
        records = [
            ["faint", None, "EQUITY", "USA", "TOP3000", 0.20, 4.00, 0.1, 0.1, 3.0, 0.001],
            ["real", None, "EQUITY", "USA", "TOP3000", 0.85, 2.00, 0.1, 0.1, 1.8, 0.001],
        ]
        verdict = machine_lib.self_correlation_verdict({"records": records})
        self.assertAlmostEqual(verdict["sharpe_needed"], 2.2, places=3)


class ExpressionTypeTests(unittest.TestCase):
    """Five field types, operator signatures, and the mismatches they imply.

    Before this, the VECTOR rule was a hand-built denylist assembled from error messages.
    A signature table derives it: only the vector reducers accept a VECTOR, so `rank` on
    one is a type error rather than a special case.
    """

    TYPES = {"five_minute_price_change_pct": "VECTOR", "close": "MATRIX",
             "subindustry": "GROUP", "top3000": "UNIVERSE", "ticker": "SYMBOL"}

    def codes(self, expression):
        return [f["code"] for f in expression_types.type_findings(
            expression, self.TYPES, strict=True)]

    def test_vector_into_rank_is_a_type_error(self):
        self.assertIn("type_mismatch", self.codes("rank(five_minute_price_change_pct)"))

    def test_vector_reduced_first_is_accepted(self):
        self.assertEqual(self.codes("rank(vec_avg(five_minute_price_change_pct))"), [])

    def test_arithmetic_on_a_vector_is_a_type_error(self):
        self.assertIn("type_mismatch",
                      self.codes("multiply(five_minute_price_change_pct, 2)"))

    def test_group_slot_rejects_a_matrix(self):
        self.assertIn("type_mismatch", self.codes("group_rank(close, close)"))

    def test_group_slot_accepts_a_group(self):
        self.assertEqual(self.codes("group_rank(close, subindustry)"), [])

    def test_bucket_produces_a_group(self):
        self.assertEqual(self.codes("group_rank(close, bucket(rank(close)))"), [])
        self.assertIn("type_mismatch", self.codes("densify(close)"))


    def test_unknown_types_are_not_guessed(self):
        self.assertEqual(self.codes("rank(some_assigned_variable)"), [])

    def test_window_arguments_are_not_type_checked(self):
        self.assertEqual(self.codes("ts_delta(close, 5)"), [])


class LintRegressionFromTheLedgerTests(unittest.TestCase):
    """Two false positives found by replaying 717 ledger expressions through the linter.

    Both were caught only because the flagged alphas had platform scores: an expression
    the platform accepted and scored is proof that the linter is wrong, not the alpha.
    """

    TYPES = {"sixty_minute_price_change_percent": "VECTOR",
             "shares_sold_short_count_2": "VECTOR", "close": "MATRIX",
             "subindustry": "GROUP", "gp": "MATRIX"}

    def test_comment_blocks_are_stripped(self):
        # Two scored alphas carry `/* HYPOTHESIS: ... */`; a name scan read the prose as
        # identifiers and reported every capitalised word.
        text = "/* HYPOTHESIS: higher liabilities may indicate leverage */ rank(close)"
        self.assertEqual(expression_lint.strip_comments(text).strip(), "rank(close)")

    def test_hash_line_comments_are_stripped(self):
        # An alpha opens with `# day1` and was scored normally.
        text = "# day1\nx = ts_mean(close, 5);\nrank(x)"
        stripped = expression_lint.strip_comments(text)
        self.assertNotIn("#", stripped)
        self.assertNotIn("day1", stripped)

    def test_double_slash_comments_are_stripped(self):
        self.assertNotIn("note", expression_lint.strip_comments("rank(close) // note"))

    def test_inference_prefers_a_call_return_type_over_a_field_inside_it(self):
        # `-ts_mean(vec_avg(vector_field), 5)` is a MATRIX. Taking the field type instead
        # produced a type error on four alphas that had already been scored.
        inferred = expression_types.infer(
            "-ts_mean(vec_avg(sixty_minute_price_change_percent), 5)", self.TYPES)
        self.assertEqual(inferred, expression_types.MATRIX)

    def test_inference_prefers_a_call_over_a_group_argument(self):
        inferred = expression_types.infer(
            "group_rank(gp, subindustry) + 0.25 * group_rank(gp, subindustry)", self.TYPES)
        self.assertEqual(inferred, expression_types.MATRIX)


class SubmissionStateTests(unittest.TestCase):
    """Four outcomes, because a 2xx from /submit is not a submission.

    The old code set submitted=True whenever the HTTP status was below 400, which
    contradicted the README's own rule that only dateSubmitted proves completion. During
    the campaign that bug produced a false report of twenty submissions; every one of them
    was still UNSUBMITTED.

    These exercise the state machine, so they run with the submission lock deliberately
    open - the lock has its own tests, and leaving it shut here would only prove that the
    guard fires.
    """

    def setUp(self):
        patcher = mock.patch.dict(os.environ, {machine_lib.SUBMIT_UNLOCK_ENV: "true"})
        patcher.start()
        self.addCleanup(patcher.stop)

    class _Response:
        def __init__(self, status_code, payload=None):
            self.status_code = status_code
            self._payload = payload or {}
            self.text = "{}"
            self.headers = {}

        def json(self):
            return self._payload

    class _Session:
        def __init__(self, response):
            self._response = response

        def post(self, url, timeout=None, *, allow_redirects):
            assert allow_redirects is False
            return self._response

        def get(self, url, timeout=None, params=None):
            return self._response

    def submit(self, response, read_back):
        session = self._Session(response)
        with mock.patch.object(machine_lib, "fetch_alpha_metrics", side_effect=read_back):
            return machine_lib.submit_alpha(session, "A", confirm=True, max_wait_seconds=1)

    def test_unverified_alpha_before_submit_does_not_post(self):
        for payload in ({"id": "A"}, {"id": "OTHER", "status": "UNSUBMITTED"}):
            with self.subTest(payload=payload):
                session = mock.Mock()
                with mock.patch.object(machine_lib, "fetch_alpha_metrics", return_value=payload):
                    with self.assertRaises(machine_lib.ServiceError):
                        machine_lib.submit_alpha(session, "A", confirm=True)
                session.post.assert_not_called()

    def test_confirmed_only_when_date_submitted_is_present(self):
        responses = [{"id": "A", "status": "UNSUBMITTED", "name": "n", "category": "VOLUME"},
                     {"id": "A", "status": "ACTIVE", "dateSubmitted": "2026-10-22T00:00:00Z"}]
        document = self.submit(self._Response(201), responses)
        self.assertEqual(document["submission"], "CONFIRMED")
        self.assertTrue(document["submitted"])
        self.assertEqual(document["date_submitted"], "2026-10-22T00:00:00Z")

    def test_two_hundred_without_date_submitted_is_only_accepted(self):
        responses = [{"id": "A", "status": "UNSUBMITTED", "name": "n", "category": "VOLUME"},
                     {"id": "A", "status": "UNSUBMITTED", "dateSubmitted": None}]
        document = self.submit(self._Response(201), responses)
        self.assertEqual(document["submission"], "ACCEPTED")
        self.assertFalse(document["submitted"])
        self.assertIn("dateSubmitted", document["reason"])

    def test_four_hundred_with_checks_is_rejected_and_names_the_failure(self):
        checks = [{"name": "SELF_CORRELATION", "result": "FAIL", "limit": 0.7,
                   "value": 0.8488}]
        document = self.submit(self._Response(403, {"is": {"checks": checks}}),
                              [{"id": "A", "status": "UNSUBMITTED"}])
        self.assertEqual(document["submission"], "REJECTED")
        self.assertFalse(document["submitted"])
        self.assertEqual(document["failed_checks"], ["SELF_CORRELATION"])
        self.assertIn("0.8488", document["reason"])

    def test_read_back_failure_is_uncertain_not_success(self):
        responses = [{"id": "A", "status": "UNSUBMITTED", "name": "n", "category": "VOLUME"},
                     machine_lib.ServiceError("read-back broke")]
        document = self.submit(self._Response(201), responses)
        self.assertEqual(document["submission"], "UNCERTAIN")
        self.assertFalse(document["submitted"])

    def test_already_active_is_confirmed_without_posting(self):
        session = self._Session(self._Response(500))
        with mock.patch.object(machine_lib, "fetch_alpha_metrics",
                              return_value={"id": "A", "status": "ACTIVE",
                                            "dateSubmitted": "2026-10-01T00:00:00Z"}):
            document = machine_lib.submit_alpha(session, "A", confirm=True)
        self.assertEqual(document["submission"], "CONFIRMED")
        self.assertIn("already ACTIVE", document["reason"])

    def test_quick_result_cannot_start_submission_or_live_precheck(self):
        session = mock.Mock()
        payload = {"id": "A", "status": "UNSUBMITTED", "settings": {"simulationMode": "QUICK"}}
        with mock.patch.object(machine_lib, "fetch_alpha_metrics", return_value=payload), \
             mock.patch.object(machine_lib, "fetch_alpha_checks") as checks:
            for confirm in (False, True):
                with self.subTest(confirm=confirm):
                    document = machine_lib.submit_alpha(session, "A", confirm=confirm)
                    self.assertEqual(document["submission"], "NOT_SENT")
                    self.assertFalse(document["submitted"])
                    self.assertFalse(document["post_attempted"])
                    self.assertIn("simulationMode=FULL", document["reason"])
        checks.assert_not_called()
        session.post.assert_not_called()

    def test_dry_run_reports_not_sent(self):
        session = self._Session(self._Response(500))
        with mock.patch.object(machine_lib, "fetch_alpha_metrics",
                              return_value={"id": "A", "status": "UNSUBMITTED",
                                            "name": "n", "category": "VOLUME"}), \
             mock.patch.object(machine_lib, "fetch_alpha_checks",
                               return_value={"checks": {}, "complete": True}):
            document = machine_lib.submit_alpha(session, "A", confirm=False)
        self.assertEqual(document["submission"], "NOT_SENT")
        self.assertFalse(document["submitted"])


class PaperSearchTests(unittest.TestCase):
    """OpenAlex, because the web search turned out not to be a paper search.

    Measured over three mechanism queries, the general search returned zero to one
    academic domain in ten - the rest were research blogs, accounting explainers and
    brokerage pages. Fine for a definition, useless for the source of an anomaly.
    """

    WORK = {
        "title": " Information in balance sheets ",
        "publication_year": 2011,
        "doi": "https://doi.org/10.1016/j.irfa.2011.06.001",
        "cited_by_count": 20,
        "primary_location": {"source": {"display_name": "International Review of Financial Analysis"}},
        "authorships": [{"author": {"display_name": "A. Author"}},
                        {"author": {"display_name": "B. Author"}}],
        "open_access": {"is_oa": True},
        "abstract_inverted_index": {"Net": [0], "operating": [1], "assets": [2],
                                    "predict": [3], "returns": [4]},
    }

    def test_inverted_index_is_reconstructed(self):
        # OpenAlex ships abstracts as {"word": [positions]}; without reconstruction every
        # result is a title and this stops being better than a web search.
        self.assertEqual(paper_search.reconstruct_abstract(self.WORK),
                         "Net operating assets predict returns")

    def test_missing_abstract_stays_missing(self):
        # Not every publisher licenses the abstract. Absent is reported as absent.
        work = dict(self.WORK)
        work.pop("abstract_inverted_index")
        self.assertIsNone(paper_search.reconstruct_abstract(work))

    def test_normalise_carries_journal_doi_and_citations(self):
        paper = paper_search.normalise(self.WORK)
        self.assertEqual(paper["title"], "Information in balance sheets")
        self.assertEqual(paper["journal"], "International Review of Financial Analysis")
        self.assertEqual(paper["citations"], 20)
        self.assertEqual(len(paper["authors"]), 2)
        self.assertTrue(paper["open_access"])

    def test_empty_query_is_refused(self):
        with self.assertRaises(ValueError):
            paper_search.search_papers("   ")

    def test_min_citations_filters_after_ranking(self):
        # The threshold is applied here rather than as an OpenAlex filter, because the
        # server-side filter interacts badly with relevance ranking on narrow topics.
        payload = {"meta": {"count": 2}, "results": [
            dict(self.WORK), dict(self.WORK, title="Low cited", cited_by_count=1)]}
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(os.environ, {"BRAIN_RESEARCH_DIR": directory}), \
                mock.patch.object(paper_search.urllib.request, "urlopen",
                                  return_value=_FakeResponse(payload)):
            data = paper_search.search_papers("q", limit=10, min_citations=5)
        self.assertEqual([paper["title"] for paper in data["papers"]],
                         ["Information in balance sheets"])


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        import json as _json
        return _json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class EnvExampleTests(unittest.TestCase):
    """`.env.example` must document every variable the code reads.

    This test reads the variable names straight out of the source rather than keeping a
    second list, because a second list drifts in exactly the same way the example did.
    """

    #: Names the operating system or the shell owns; documenting them is noise.
    OS_OWNED = {"XDG_DATA_HOME", "HOME", "PATH", "TMPDIR", "PYTHONPATH"}

    def read(self, name):
        with open(os.path.join(REPO_ROOT, name), encoding="utf-8") as handle:
            return handle.read()

    def documented(self):
        names = set()
        for line in self.read(".env.example").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                names.add(line.split("=", 1)[0].strip())
            elif line.startswith("# ") and "=" in line:
                names.add(line[2:].split("=", 1)[0].strip())
        # commented-out examples such as "# BRAIN_RESEARCH_DIR=..." still document a name
        for match in re.finditer(r"^#\s*([A-Z][A-Z0-9_]{2,})\s*=", self.read(".env.example"),
                                 re.M):
            names.add(match.group(1))
        return names

    def test_every_env_var_the_code_reads_is_documented(self):
        # Scan uppercase literals, including constants used by environment reads.
        # The suffixes and explicit names define the scope of this heuristic.
        suffixes = ("_KEY", "_DIR", "_TTL", "_TIMEOUT", "_PATH", "_URL", "_SECRET", "_TOKEN")
        explicit = {"BRAIN_USERNAME", "BRAIN_PASSWORD"}
        literal = re.compile(r"""["']([A-Z][A-Z0-9_]{4,})["']""")
        used = set()
        source_files = (sorted(ROOT.glob("*.py"))
                        + sorted((ROOT / "brain_core").glob("*.py"))
                        + sorted((ROOT / "research_app").glob("*.py")))
        for path in source_files:
            for candidate in literal.findall(path.read_text(encoding="utf-8")):
                if candidate in explicit or candidate.endswith(suffixes):
                    used.add(candidate)
        used -= self.OS_OWNED
        missing = sorted(used - self.documented())
        self.assertEqual(missing, [], "undocumented in .env.example: %s" % ", ".join(missing))

    def test_no_dated_promises(self):
        # A date written into documentation becomes a false statement on its own, on a day
        # nobody is watching.
        text = self.read(".env.example")
        self.assertNotRegex(text, r"until \d{4}-\d{2}-\d{2}",
                            "dated claims rot; describe the policy instead")


class LocalSelfCheckTests(unittest.TestCase):
    """Daily decisions, diagnostic aggregation and synthetic gate boundaries."""

    def test_daily_aggregation_is_the_identity(self):
        series = {"2023-01-03": 1.0, "2023-01-04": 2.0}
        self.assertEqual(correlation.aggregate(series, "d"), series)

    def test_weekly_buckets_sum_within_the_month(self):
        series = {"2023-01-02": 1.0, "2023-01-03": 2.0, "2023-01-09": 3.0}
        self.assertEqual(correlation.aggregate(series, "w"),
                         {"2023-01-w01": 3.0, "2023-01-w02": 3.0})

    def test_monthly_buckets_sum_within_the_year(self):
        series = {"2023-01-31": 4.0, "2023-02-01": 5.0}
        self.assertEqual(correlation.aggregate(series, "m"),
                         {"2023-01": 4.0, "2023-02": 5.0})

    def test_a_series_with_no_dates_is_ignored(self):
        self.assertEqual(correlation.aggregate({"bad": 1.0}, "w"), {})

    def test_verdict_uses_the_measured_bias(self):
        # A positive screening adjustment moves a near-limit value into the
        # undecided band rather than calling it clear.
        verdict, estimate = correlation.classify(0.67)
        self.assertEqual(verdict, "borderline")
        self.assertLess(estimate, 0.7)
        self.assertGreater(estimate, 0.67)

    def test_clear_and_blocked_are_separated(self):
        self.assertEqual(correlation.classify(0.50)[0], "clear")
        self.assertEqual(correlation.classify(0.90)[0], "blocked")

    def test_borderline_band_is_documented_by_behaviour(self):
        # Synthetic values on either side of the undecided band stay distinct.
        self.assertEqual(correlation.classify(0.67)[0], "borderline")
        self.assertEqual(correlation.classify(0.64)[0], "clear")
        self.assertEqual(correlation.classify(0.70)[0], "blocked")


class ForecastTargetAlignmentTests(unittest.TestCase):
    """`period` says how often a forecast is made, not which fiscal year it targets.

    The contract used to stop at period = annual, which let a 63-day difference of an
    estimate read as "the revision to one forecast". It may equally be a comparison across
    a fiscal-year rollover. The two attributes added here keep that apart, and the operation
    verdict stops calling such a difference ready.
    """

    def record(self, field_id, dataset):
        return {"id": field_id, "dataset": {"id": dataset}, "description": "x",
                "type": "MATRIX", "category": {"id": "analyst"},
                "region": "USA", "delay": 1}

    def test_target_fiscal_period_is_declared_unknown(self):
        contract = field_contract.audit_field(
            self.record("anl4_afv4_eps_number", "analyst4"))
        attribute = contract["attributes"]["target_fiscal_period"]
        self.assertEqual(attribute["state"], "unknown")
        self.assertEqual(attribute["evidence"], "none")

    def test_field_metadata_cannot_supply_expression_lookback(self):
        contract = field_contract.audit_field(
            self.record("anl4_afv4_eps_number", "analyst4"))
        attribute = contract["attributes"]["historical_target_alignment"]
        self.assertEqual(attribute["state"], "unverified")
        self.assertIsNone(attribute["lookback"])

    def test_forecast_family_is_recognised_narrowly(self):
        self.assertTrue(field_contract.is_forecast({"dataset": "analyst4", "field_id": "x"}))
        self.assertTrue(field_contract.is_forecast({"field_id": "anl4_qfv4_eps_number"}))
        self.assertFalse(field_contract.is_forecast(
            {"dataset": "fundamental6", "field_id": "fnd6_newa1v1300_capx"}))

    def test_differencing_a_forecast_is_not_ready(self):
        contracts = [field_contract.audit_field(
            self.record("anl4_afv4_eps_number", "analyst4"))]
        operation = field_contract.audit_operation(contracts, "ts_difference")
        self.assertEqual(operation["verdict"], "needs_review")
        self.assertIn("target_fiscal_alignment_unverified", operation["warnings"])

    def test_differencing_a_reported_figure_is_unaffected(self):
        # The flag is for the forecast family; accounting fields must not inherit it.
        contracts = [field_contract.audit_field(
            self.record("fnd6_newa1v1300_capx", "fundamental6"))]
        operation = field_contract.audit_operation(contracts, "ts_difference")
        self.assertEqual(operation["verdict"], "ready")
        self.assertEqual(operation["warnings"], [])


class TurnoverFloorTests(unittest.TestCase):
    """Disclosure-only constructions warn about turnover-floor risk.

    The check uses market-field categories rather than time-series operator presence:
    ts_backfill is not daily movement, while close/vwap needs no window.
    """

    MARKET = {"close", "returns", "volume", "vwap"}
    UTB = ("-rank(ts_backfill(fn_unrecognized_tax_benefits_a, 504) "
           "/ (abs(ts_backfill(fnd6_cptnewqv1300_atq, 504)) + 1))")

    def test_disclosure_only_shape_warns(self):
        findings = expression_lint.turnover_findings(self.UTB, self.MARKET)
        self.assertEqual([f["code"] for f in findings], ["turnover_floor_risk"])

    def test_a_market_field_silences_the_warning(self):
        expr = self.UTB + " - 0.5*rank(ts_sum(returns, 5))"
        self.assertEqual(expression_lint.turnover_findings(expr, self.MARKET), [])

    def test_price_ratio_does_not_warn(self):
        self.assertEqual(
            expression_lint.turnover_findings("rank(close / vwap - 1)", self.MARKET), [])

    def test_silent_without_a_catalogue(self):
        # Offline there is no category view, and a guess would be worse than silence.
        self.assertEqual(expression_lint.turnover_findings(self.UTB, None), [])

    def test_reaches_lint_expression_as_a_warning_not_an_error(self):
        report = expression_lint.lint_expression(self.UTB, market_fields=self.MARKET)
        self.assertEqual([w["code"] for w in report["warnings"]], ["turnover_floor_risk"])
        self.assertEqual(report["errors"], [])


class UnitCheckTests(unittest.TestCase):
    """Dimensional analysis from units the simulator itself reported.

    The failure that prompted it: `cap + abs(liabilities)`. Market cap carries
    Unit[CSPrice:1,CSShare:1] - price times shares - while total liabilities is
    dimensionless here, so the addition is refused. It cost a submission, and the same
    shape was in three expressions.
    """

    UNITS = {"cap": "Unit[CSPrice:1,CSShare:1]",
             "fnd6_cptnewqv1300_ltq": "dimensionless"}

    def codes(self, expression):
        findings = (expression_units.infix_findings(expression, self.UNITS)
                    + expression_units.unit_findings(expression, self.UNITS))
        return [item["code"] for item in findings]

    def test_unit_parsing_round_trips(self):
        unit = expression_units.parse_unit("Unit[CSPrice:1,CSShare:1]")
        self.assertEqual(unit, {"CSPrice": 1, "CSShare": 1})
        self.assertEqual(expression_units.to_text(unit), "Unit[CSPrice:1,CSShare:1]")

    def test_dimensionless_forms(self):
        for form in ("dimensionless", "Unit[]", ""):
            self.assertEqual(expression_units.parse_unit(form), {})

    def test_the_real_failure_is_caught(self):
        # The exact expression that was refused, in the infix form that was actually used.
        self.assertIn("unit_mismatch",
                      self.codes("cap + abs(ts_backfill(fnd6_cptnewqv1300_ltq, 252))"))

    def test_the_function_form_is_caught_too(self):
        self.assertIn("unit_mismatch",
                      self.codes("add(cap, abs(ts_backfill(fnd6_cptnewqv1300_ltq, 252)))"))

    def test_division_of_different_units_is_fine(self):
        self.assertEqual(
            self.codes("ts_backfill(fnd6_newqv1300_seqq, 252) / cap"), [])

    def test_subtracting_a_scalar_from_a_rank_is_fine(self):
        # rank() drops the unit, so this is dimensionless minus dimensionless.
        self.assertEqual(self.codes("rank(close) - 0.5"), [])

    def test_unary_minus_is_not_a_binary_operator(self):
        self.assertEqual(self.codes("-rank(close) - 0.5"), [])

    def test_unknown_units_stay_silent(self):
        # Nothing measured for these fields, so there is nothing to compare.
        self.assertEqual(self.codes("agg_a + agg_b"), [])

    def test_unit_preserving_operators_pass_the_unit_through(self):
        unit = expression_units.resolve("ts_mean(cap, 5)", self.UNITS)
        self.assertEqual(unit, {"CSPrice": 1, "CSShare": 1})


class AlphaDescriptionTests(unittest.TestCase):
    """`description` is writable, but nested under `regular`.

    Eighteen *top-level* spellings all answered "Unexpected property", and the conclusion
    written down was "the platform has no description property". Reading another project's
    client showed the nested shape; a PATCH returns 200 and the text reads back. The mistake
    was about the shape of a payload, not about the field existing.
    """

    class _Session:
        def __init__(self, response):
            self.payloads = []
            self._response = response

        def patch(self, url, json=None, timeout=None):
            self.payloads.append(json)
            return self._response

    class _Response:
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    def test_description_goes_under_regular(self):
        session = self._Session(self._Response({}))
        with mock.patch.object(machine_lib, "fetch_alpha_metrics",
                               return_value={"id": "A", "regular": {"description": "x"}}):
            machine_lib.set_alpha_metadata(session, "A", description="x")
        self.assertEqual(session.payloads, [{"regular": {"description": "x"}}])

    def test_name_and_tags_stay_top_level(self):
        session = self._Session(self._Response({}))
        with mock.patch.object(machine_lib, "fetch_alpha_metrics",
                               return_value={"id": "A", "name": "n", "tags": ["t"]}):
            machine_lib.set_alpha_metadata(session, "A", name="n", tags=["t"])
        self.assertEqual(session.payloads, [{"name": "n", "tags": ["t"]}])

    def test_verification_compares_only_the_description(self):
        # `regular` comes back as a whole object; comparing objects would always fail even
        # though the write succeeded, which is exactly what happened first.
        response = {"id": "A", "regular": {"description": "x", "code": "...", "language": "FASTEXPR"}}
        session = self._Session(self._Response({}))
        with mock.patch.object(machine_lib, "fetch_alpha_metrics", return_value=response):
            result = machine_lib.set_alpha_metadata(session, "A", description="x")
        self.assertEqual(result["regular"]["description"], "x")

    def test_a_description_that_did_not_stick_is_reported(self):
        response = {"id": "A", "regular": {"description": "other"}}
        session = self._Session(self._Response({}))
        with mock.patch.object(machine_lib, "fetch_alpha_metrics", return_value=response):
            with self.assertRaises(machine_lib.ServiceError):
                machine_lib.set_alpha_metadata(session, "A", description="x")



class UndefinedVariableTests(unittest.TestCase):
    """The mirror of `unused_variable`: used but never assigned.

    `p` appeared in the body of three expressions and was never defined. The check skipped
    any bare name shorter than six characters without an underscore, on the assumption it was
    a keyword we do not model - which is exactly the shape of a one-letter local. Three
    simulations were spent before the simulator said "Attempted to use unknown variable 'p'".
    """

    def lint(self, expression):
        return expression_lint.lint_expression(expression, known_fields={"cap", "close"},
                                               strict_fields=True)

    def test_used_but_never_assigned_is_an_error(self):
        result = self.lint("rank(cap) + p")
        self.assertFalse(result["ok"])
        self.assertIn("undefined_variable", [e["code"] for e in result["errors"]])

    def test_a_defined_local_is_fine(self):
        result = self.lint("lvl = rank(cap);\nlvl - 0.5*p_none" if False else
                           "lvl = rank(cap);\nlvl - 0.5")
        self.assertTrue(result["ok"])

    def test_a_local_used_after_definition_is_fine(self):
        result = self.lint("p = rank(close) - 0.5;\nrank(cap) - 0.5*p")
        self.assertTrue(result["ok"])

    def test_short_field_names_are_not_mistaken_for_locals(self):
        self.assertTrue(self.lint("rank(cap) - 0.5")["ok"])


class MetricsLossDoesNotAbortTheBatchTests(unittest.TestCase):
    """One unrecordable arm must not throw away the arms behind it."""

    def test_a_metrics_less_repeat_is_deferred_and_the_run_continues(self):
        import json
        import tempfile
        import alpha_registry

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ledger.jsonl")
            stored = {"key": "AAA", "alpha_id": "AAA", "metrics": {"fitness": 1.5},
                      "expression": "rank(close)", "settings": {}}
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(stored, sort_keys=True) + "\n")
            records = [
                {"alpha_id": "AAA", "expression": "rank(close)", "settings": {},
                 "metrics": None, "status": "COMPLETE"},
                {"alpha_id": "BBB", "expression": "rank(volume)", "settings": {},
                 "metrics": {"fitness": 1.2}, "status": "COMPLETE"},
            ]
            summary = alpha_registry.record_simulation(records, {}, registry_path=path)
            self.assertEqual(summary["recorded"], 1)
            self.assertEqual(len(summary["deferred"]), 1)
            self.assertEqual(summary["deferred"][0]["alpha_id"], "AAA")
            with open(path, encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle]
            keys = [row["key"] for row in rows]
            self.assertIn("BBB", keys)
            # The stored metrics survive: the refusal kept the old row.
            self.assertEqual(rows[0]["metrics"], {"fitness": 1.5})
