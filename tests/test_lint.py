#!/usr/bin/env python3
"""Tests for offline lint rules that catch what the simulator would reject.

Local lint sees operator names, arity and field ids - it cannot see units. Every rule
here exists because a unit or typing error cost a simulation: the point is to move the
failure forward to the editor.
"""

import json
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import expression_lint
from research_app import app


class GroupProductTests(unittest.TestCase):
    """`bucket` returns a group label, not a number - offline lint can only see the name."""

    def test_arithmetic_on_a_bucket_is_flagged(self):
        # 2026-11-08: three calendar arms multiplied a bucket by 21 and the simulator
        # answered "expected Unit[], found Unit[Group:1]" for each of them.
        report = expression_lint.lint_expression(
            'rank(ts_step(1) - 21*bucket(ts_step(1), range="0,10000,21"))')
        codes = [w["code"] for w in report["warnings"]]
        self.assertIn("group_value_misused", codes)

    def test_a_bucket_fed_into_group_rank_is_fine(self):
        report = expression_lint.lint_expression(
            'group_rank(close, bucket(rank(cap), range="0,1,0.5"))')
        codes = [w["code"] for w in report["warnings"]]
        self.assertNotIn("group_value_misused", codes)

    def test_densify_is_treated_the_same_way(self):
        report = expression_lint.lint_expression("rank(2*densify(bucket(rank(cap))))")
        codes = [w["code"] for w in report["warnings"]]
        self.assertIn("group_value_misused", codes)


if __name__ == "__main__":
    unittest.main()

class FormatTests(unittest.TestCase):
    """`fmt`: the book stores multi-line expressions; everything written here did not."""

    SAMPLE = ("leverage = liabilities / assets; gp = (revenue - cogs) / assets; "
              "core = rank( group_rank(gp, subindustry) + 0.5 * group_rank(leverage, subindustry) ); "
              "core + rank(leverage)")

    def test_one_statement_per_line_and_semicolons_kept(self):
        out = expression_lint.pretty_expression(self.SAMPLE)
        self.assertEqual(out.count(";"), self.SAMPLE.count(";"))
        # three statements -> at least three lines, and the closing call is on its own
        self.assertGreaterEqual(len(out.splitlines()), 4)
        self.assertTrue(out.startswith("leverage ="))

    def test_formatting_preserves_the_expression(self):
        import re
        out = expression_lint.pretty_expression(self.SAMPLE)
        strip = lambda text: re.sub(r"\s+", "", text)
        self.assertEqual(strip(out), strip(self.SAMPLE))

    def test_formatting_is_idempotent(self):
        once = expression_lint.pretty_expression(self.SAMPLE)
        self.assertEqual(expression_lint.pretty_expression(once), once)

    def test_a_short_expression_is_left_alone(self):
        self.assertEqual(expression_lint.pretty_expression("rank(close)"), "rank(close)")


class SafeFormatTests(unittest.TestCase):
    def test_unchanged_source_uses_no_parser(self):
        with mock.patch.object(expression_lint.fastexpr_ast, "parse",
                               side_effect=AssertionError("unchanged source was parsed")):
            self.assertEqual(expression_lint.format_fastexpr("rank(close)"), ("rank(close)", None))

    def test_formats_safe_source_and_preserves_syntax_it_cannot_verify(self):
        safe = "x = close; rank(x)"
        unfamiliar = "x = close; rank([x])"
        self.assertEqual(expression_lint.format_fastexpr(safe), ("x = close;\nrank(x)", None))
        self.assertEqual(expression_lint.format_fastexpr(unfamiliar), (unfamiliar, "unsupported_fastexpr"))

    def test_keeps_comments_and_quoted_whitespace(self):
        for comment in ("# follow-up", "// follow-up", "/* follow-up */"):
            with self.subTest(comment=comment):
                source = f"x = close; {comment}\n   rank(x)"
                self.assertEqual(expression_lint.format_fastexpr(source),
                                 (source, "formatting_would_change_comments"))
        quoted = 'group_rank(close, bucket(rank(cap), range="0,  1, 0.5"))'
        self.assertEqual(expression_lint.format_fastexpr(quoted), (quoted, "formatting_would_change_expression"))


def fmt_result(capsys, root, *arguments):
    code = app.main(["--research-dir", str(root), "--quiet", "ledger", "fmt", *map(str, arguments)])
    return code, json.loads(capsys.readouterr().out)


def test_fmt_previews_safe_suggestions_and_only_writes_explicitly(tmp_path, capsys):
    path = tmp_path / "draft.json"
    unsafe = 'group_rank(close, bucket(rank(cap), range="0,  1, 0.5"))'
    document = {"design": "explore", "arms": [
        {"label": "safe", "expression": "price = close; rank(price)"},
        {"label": "quoted", "expression": unsafe},
        {"label": "python", "expression": "def alpha():\n    pass\n",
         "settings": {"language": "PYTHON", "lookback": 5}},
    ]}
    path.write_text(json.dumps(document), encoding="utf-8")
    original = path.read_bytes()

    code, preview = fmt_result(capsys, tmp_path, path)
    assert code == 0
    data = preview["data"]
    assert data["changed"] == 1
    assert data["written"] is False
    assert data["skipped"] == [
        {"label": "quoted", "reason": "formatting_would_change_expression"},
        {"label": "python", "reason": "python_source"},
    ]
    assert path.read_bytes() == original
    code, written = fmt_result(capsys, tmp_path, path, "--write")
    assert code == 0
    assert written["data"]["written"] is True
    assert json.loads(path.read_bytes()) == data["formatted"]
    assert data["formatted"]["arms"][1:] == document["arms"][1:]
    assert "\n" in data["formatted"]["arms"][0]["expression"]


def test_fmt_rejects_a_batch_or_invalid_spec_without_rewriting(tmp_path, capsys):
    path = tmp_path / "input.json"
    for document in ({"format": "probe-batch", "arms": [{"expression": "x=close;rank(x)"}]},
                     {"design": "explore", "arms": [{"expression": "rank("}]}):
        original = json.dumps(document)
        path.write_text(original, encoding="utf-8")
        code, result = fmt_result(capsys, tmp_path, path, "--write")
        assert code != 0 and result["error"]["code"] == "INVALID_INPUT"
        assert path.read_text(encoding="utf-8") == original


def test_fmt_cannot_save_over_its_input(tmp_path, capsys):
    path = tmp_path / "draft.json"
    original = '{"design": "explore", "arms": [{"expression": "x = close; rank(x)"}]}'
    path.write_text(original, encoding="utf-8")
    code, result = fmt_result(capsys, tmp_path, path, "--save", path)
    assert code != 0 and result["error"]["code"] == "INVALID_INPUT"
    assert path.read_text(encoding="utf-8") == original


def test_fmt_keeps_a_published_campaign_spec_byte_exact(tmp_path, capsys):
    path = tmp_path / "draft.json"
    original = '{"design": "explore", "arms": [{"expression": "x = close; rank(x)"}]}'
    path.write_text(original, encoding="utf-8")
    run_file = tmp_path / "runs" / "demo-run.json"
    run_file.parent.mkdir()
    run_file.write_text(json.dumps({"run_id": "demo-run", "source_spec": str(path.resolve()), "state": "AUTO_QUICK_SIM"}), encoding="utf-8")

    code, preview = fmt_result(capsys, tmp_path, path)
    assert code == 0 and preview["data"]["changed"] == 1
    code, result = fmt_result(capsys, tmp_path, path, "--write")
    assert code != 0 and result["error"]["code"] == "INVALID_INPUT"
    assert path.read_text(encoding="utf-8") == original
    assert json.loads(run_file.read_text(encoding="utf-8"))["run_id"] == "demo-run"


def test_fmt_rejects_and_protects_standalone_python_source(tmp_path, capsys):
    path = tmp_path / "alpha.py"
    path.write_text("print('alpha')\n", encoding="utf-8")
    code, result = fmt_result(capsys, tmp_path, path, "--save", path)
    assert code != 0 and result["error"]["code"] == "INVALID_INPUT"
    assert path.read_text(encoding="utf-8") == "print('alpha')\n"


def test_fmt_can_preview_a_legacy_spec_without_design(tmp_path, capsys):
    path = tmp_path / "legacy.json"
    original = '{"arms": [{"expression": "x = close; rank(x)"}]}'
    path.write_text(original, encoding="utf-8")
    code, preview = fmt_result(capsys, tmp_path, path)
    assert code == 0 and preview["data"]["changed"] == 1
    code, result = fmt_result(capsys, tmp_path, path, "--write")
    assert code != 0 and result["error"]["code"] == "INVALID_INPUT"
    assert path.read_text(encoding="utf-8") == original


class _CountingItemsDict(dict):
    """Dict subclass that counts full-table ``.items()`` scans."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.items_calls = 0

    def items(self):
        self.items_calls += 1
        return super().items()


class LintCatalogAndAstReuseTests(unittest.TestCase):
    """Regression tests for LintCatalog preparation and single-pass AST reuse."""

    def _sample_catalog_inputs(self):
        operator_index = expression_lint.build_operator_index([
            {"name": "rank", "category": "Cross Sectional", "definition": "rank(x, rate=2)"},
            {"name": "ts_delta", "category": "Time Series", "definition": "ts_delta(x, d)"},
            {"name": "vec_avg", "category": "Vector", "definition": "vec_avg(x)"},
            {"name": "custom_vec_op", "category": "Special", "definition": "custom_vec_op(x)"},
        ])
        known_fields = ["close", "annual_eps", "vec_news", "vec_lower"]
        field_types = _CountingItemsDict({
            "close": "MATRIX",
            "annual_eps": "MATRIX",
            "vec_news": "VECTOR",
            "vec_lower": "vector",
        })
        market_fields = ["close"]
        return operator_index, known_fields, field_types, market_fields

    def test_lint_catalog_is_immutable_and_extracts_sets_once(self):
        operator_index, known_fields, field_types, market_fields = self._sample_catalog_inputs()
        catalog = expression_lint.prepare_catalog(
            operator_index=operator_index,
            known_fields=known_fields,
            field_types=field_types,
            market_fields=market_fields,
        )
        self.assertIsInstance(catalog, expression_lint.LintCatalog)
        self.assertIsInstance(catalog.known_fields, frozenset)
        self.assertIsInstance(catalog.market_fields, frozenset)
        self.assertEqual(catalog.vector_fields, frozenset({"vec_news", "vec_lower"}))
        self.assertEqual(field_types.items_calls, 1)
        with self.assertRaises(AttributeError):
            catalog.known_fields = frozenset()

    def test_lint_all_parses_once_and_does_not_rescan_field_types(self):
        operator_index, known_fields, field_types, market_fields = self._sample_catalog_inputs()
        pairs = [
            ("rank(ts_delta(close, 5))", 4),
            ("/* note */ rank(annual_eps)", 4),
            ("rank(vec_avg(vec_news)) + rank(close)", 4),
            ("custom_vec_op(vec_news)", 4),
            ("rank(vec_news)", 4),
            ("rank(close + )", 4),  # unparseable
        ]

        counts = {
            "parse": 0,
            "mask": 0,
            "strip": 0,
            "estimate": 0,
        }
        orig_parse = expression_lint.fastexpr_ast.parse
        orig_mask = expression_lint._mask_strings
        orig_strip = expression_lint.strip_comments
        orig_est = expression_lint.estimate_operator_count

        def count_parse(*args, **kwargs):
            counts["parse"] += 1
            return orig_parse(*args, **kwargs)

        def count_mask(*args, **kwargs):
            counts["mask"] += 1
            return orig_mask(*args, **kwargs)

        def count_strip(*args, **kwargs):
            counts["strip"] += 1
            return orig_strip(*args, **kwargs)

        def count_est(*args, **kwargs):
            counts["estimate"] += 1
            return orig_est(*args, **kwargs)

        with (
            mock.patch.object(expression_lint.fastexpr_ast, "parse", side_effect=count_parse),
            mock.patch.object(expression_lint, "_mask_strings", side_effect=count_mask),
            mock.patch.object(expression_lint, "strip_comments", side_effect=count_strip),
            mock.patch.object(expression_lint, "estimate_operator_count", side_effect=count_est),
        ):
            batch_report = expression_lint.lint_all(
                pairs,
                operator_index=operator_index,
                denylist={},
                known_fields=known_fields,
                strict_fields=True,
                field_types=field_types,
                market_fields=market_fields,
                field_units={},
            )

        self.assertEqual(field_types.items_calls, 1)
        self.assertEqual(counts["parse"], len(pairs))
        self.assertEqual(counts["mask"], len(pairs))
        self.assertEqual(counts["strip"], len(pairs))
        self.assertEqual(counts["estimate"], len(pairs))

        # Verify exact output equivalence against direct un-cataloged lint_expression calls.
        for (expr, _), result in zip(pairs, batch_report["results"]):
            direct = expression_lint.lint_expression(
                expr,
                operator_index=operator_index,
                denylist={},
                known_fields=known_fields,
                strict_fields=True,
                field_types=dict(field_types),
                market_fields=market_fields,
                field_units={},
            )
            direct["expression"] = expr
            self.assertEqual(result, direct)

    def test_preflight_lint_parses_each_expression_at_most_once(self):
        from types import SimpleNamespace
        from research_app import validation

        operator_records = [
            {"name": "rank", "category": "Cross Sectional", "definition": "rank(x, rate=2)"},
            {"name": "ts_delta", "category": "Time Series", "definition": "ts_delta(x, d)"},
        ]
        pairs = [
            ("rank(close)", 4),
            ("rank(ts_delta(close, 5))", 4),
            ("rank(close + )", 4),
        ]
        settings = {
            "instrumentType": "EQUITY",
            "region": "USA",
            "universe": "TOP3000",
            "delay": 1,
            "decay": 4,
            "neutralization": "SUBINDUSTRY",
            "truncation": 0.08,
            "language": "FASTEXPR",
        }
        snapshot = {
            "source": "live",
            "account": {"fingerprint": "acct-test"},
            "settings": {"advertised": {}},
        }
        field_scope = {
            "known_fields": {"close"},
            "field_types": {"close": "MATRIX"},
            "market_fields": {"close"},
            "records": [{"id": "close", "type": "MATRIX"}],
            "evidence": {"state": "verified", "coverage": {"complete": True}},
        }
        parse_calls = 0
        orig_parse = expression_lint.fastexpr_ast.parse

        def count_parse(*args, **kwargs):
            nonlocal parse_calls
            parse_calls += 1
            return orig_parse(*args, **kwargs)

        def fake_fetch_operators(_session, refresh=True, report=None, **_kwargs):
            if report is not None:
                report.update(complete=True, stale=False, error=None, degraded=False, hit=False)
            return operator_records

        args = SimpleNamespace(allow_lint_errors=True, offline=False)
        settings_evidence = {"state": "verified", "checked": ["region"], "unsupported": [], "unknown": []}
        with (
            mock.patch.object(validation.fastexpr_ast, "parse", side_effect=count_parse),
            mock.patch.object(validation.simulation_capabilities, "account_provenance",
                              return_value={"fingerprint": "acct-test"}),
            mock.patch.object(validation.ml, "regular_settings_evidence", return_value=settings_evidence),
            mock.patch.object(validation.ml, "fetch_operators", side_effect=fake_fetch_operators),
            mock.patch.object(validation, "_field_scope", return_value=field_scope),
            mock.patch.object(validation.expression_lint, "load_denylist", return_value={}),
            mock.patch.object(validation.expression_units, "load_field_units", return_value={}),
        ):
            report = validation._preflight_lint(
                mock.Mock(), pairs, settings, args, capability_snapshot=snapshot,
            )

        self.assertEqual(len(report["results"]), len(pairs))
        self.assertEqual(parse_calls, len(pairs))

    def test_cmd_lint_loads_field_units_and_prepares_catalog_once(self):
        from types import SimpleNamespace
        from research_app import validation

        pairs = [("rank(close)", 4), ("rank(volume)", 4), ("rank(close + volume)", 4)]
        settings = {"region": "USA", "universe": "TOP3000", "delay": 1, "language": "FASTEXPR"}
        fields = {
            "known_fields": {"close", "volume"},
            "field_types": {"close": "MATRIX", "volume": "MATRIX"},
            "market_fields": {"close", "volume"},
            "records": [],
            "evidence": {"state": "verified"},
        }
        args = SimpleNamespace(offline=True, strict_fields=False, denylist=None, meta_max_age=None)
        with (
            mock.patch.object(validation, "_collect_lint_pairs", return_value=(settings, pairs)),
            mock.patch.object(validation, "cached_field_scope", return_value=fields),
            mock.patch.object(validation.expression_lint, "load_denylist", return_value={}),
            mock.patch.object(validation.expression_units, "load_field_units", return_value={}) as load_units,
            mock.patch.object(validation.expression_lint, "prepare_catalog",
                              wraps=expression_lint.prepare_catalog) as prep,
        ):
            doc = validation.cmd_lint(args, None)

        self.assertTrue(doc["ok"])
        self.assertEqual(doc["expressions"], 3)
        load_units.assert_called_once()
        prep.assert_called_once()

    def test_fast_wave_reuses_catalog_per_region(self):
        from research_app import fast_wave

        arms = [
            {"label": "a1", "expression": "rank(close)", "settings": {"region": "USA", "universe": "TOP3000", "neutralization": "SUBINDUSTRY"}},
            {"label": "a2", "expression": "rank(volume)", "settings": {"region": "USA", "universe": "TOP3000", "neutralization": "SUBINDUSTRY"}},
            {"label": "a3", "expression": "rank(open)", "settings": {"region": "EUR", "universe": "TOP2500", "neutralization": "SUBINDUSTRY"}},
            {"label": "a4", "expression": "rank(high)", "settings": {"region": "EUR", "universe": "TOP2500", "neutralization": "SUBINDUSTRY"}},
        ]
        with (
            mock.patch.object(fast_wave.crowded_fields, "load_crowded_fields", return_value={}),
            mock.patch.object(fast_wave.expression_lint, "prepare_catalog",
                              wraps=expression_lint.prepare_catalog) as prep,
        ):
            packed = fast_wave.preflight_and_pack(arms)

        self.assertEqual(packed["lint_rejected"], [])
        self.assertEqual(prep.call_count, 2)

    def test_prepare_catalog_preloads_immutable_indexed_operator_rules_once(self):
        with mock.patch.object(
            expression_lint.operator_semantics,
            "load_rules",
            wraps=expression_lint.operator_semantics.load_rules,
        ) as load_rules:
            catalog = expression_lint.prepare_catalog()

        load_rules.assert_called_once()
        self.assertIsInstance(
            catalog.operator_rules,
            expression_lint.operator_semantics.IndexedOperatorRules,
        )
        with self.assertRaises(AttributeError):
            catalog.operator_rules = None

    def test_lint_all_loads_operator_rules_once_and_matches_direct_lint_expression(self):
        operator_index = expression_lint.build_operator_index([
            {"name": "rank", "category": "Cross Sectional", "definition": "rank(x, rate=2)"},
            {"name": "kth_element", "category": "Time Series", "definition": 'kth_element(x, d, k, ignore="NaN")'},
            {"name": "ts_backfill", "category": "Time Series", "definition": "ts_backfill(x, lookback=d, k=1)"},
            {"name": "group_rank", "category": "Group", "definition": "group_rank(x, group)"},
            {"name": "bucket", "category": "Group", "definition": 'bucket(rank(x), range="0,1,0.1", buckets="2,5")'},
        ])
        known_fields = ["close"]
        field_types = {"close": "MATRIX"}
        market_fields = ["close"]
        pairs = [
            ("rank(close)", 4),
            ("kth_element(close, 5, k=7)", 4),
            ("ts_backfill(close, 5, k=10)", 4),
            ('group_rank(close, bucket(rank(close), buckets="0,0.5,0.4"))', 4),
            ('bucket(rank(close), range="0,1,0.1")', 4),
        ]

        with mock.patch.object(
            expression_lint.operator_semantics,
            "load_rules",
            wraps=expression_lint.operator_semantics.load_rules,
        ) as load_rules:
            batch_report = expression_lint.lint_all(
                pairs,
                operator_index=operator_index,
                denylist={},
                known_fields=known_fields,
                strict_fields=True,
                field_types=field_types,
                market_fields=market_fields,
                field_units={},
            )

        load_rules.assert_called_once()

        for (expr, _), result in zip(pairs, batch_report["results"]):
            direct = expression_lint.lint_expression(
                expr,
                operator_index=operator_index,
                denylist={},
                known_fields=known_fields,
                strict_fields=True,
                field_types=field_types,
                market_fields=market_fields,
                field_units={},
            )
            direct["expression"] = expr
            self.assertEqual(result, direct)

    def test_lint_expression_without_catalog_loads_operator_rules_once(self):
        operator_index = expression_lint.build_operator_index([
            {"name": "kth_element", "category": "Time Series", "definition": 'kth_element(x, d, k, ignore="NaN")'},
        ])
        with mock.patch.object(
            expression_lint.operator_semantics,
            "load_rules",
            wraps=expression_lint.operator_semantics.load_rules,
        ) as load_rules:
            report = expression_lint.lint_expression(
                "kth_element(close, 5, k=7)",
                operator_index=operator_index,
            )

        load_rules.assert_called_once()
        self.assertFalse(report["ok"])
        self.assertIn("operator_arg_constraint", [e["code"] for e in report["errors"]])

    def test_explicit_operator_rules_avoids_load_rules_calls(self):
        custom_rules = {
            "returns": {"bucket": "Group"},
            "constraints": [
                {"operator": "kth_element", "kind": "le", "left": "k", "right": "d"},
            ],
        }
        operator_index = expression_lint.build_operator_index([
            {"name": "rank", "category": "Cross Sectional", "definition": "rank(x, rate=2)"},
            {"name": "kth_element", "category": "Time Series", "definition": 'kth_element(x, d, k, ignore="NaN")'},
            {"name": "bucket", "category": "Group", "definition": 'bucket(rank(x), range="0,1,0.1", buckets="2,5")'},
        ])
        with mock.patch.object(
            expression_lint.operator_semantics,
            "load_rules",
            side_effect=AssertionError("load_rules should not be called"),
        ):
            catalog = expression_lint.prepare_catalog(
                operator_index=operator_index,
                operator_rules=custom_rules,
            )
            single = expression_lint.lint_expression(
                "kth_element(close, 5, k=7)",
                operator_index=operator_index,
                operator_rules=custom_rules,
            )
            batch = expression_lint.lint_all(
                [("kth_element(close, 5, k=7)", 4), ('bucket(rank(close), range="0,1,0.1")', 4)],
                catalog=catalog,
            )
            overridden = expression_lint.lint_all(
                [("kth_element(close, 5, k=7)", 4)],
                catalog=catalog,
                operator_rules={"returns": {}, "constraints": []},
            )

        self.assertIn("operator_arg_constraint", [e["code"] for e in single["errors"]])
        batch_codes = [e["code"] for e in batch["errors"]]
        self.assertIn("operator_arg_constraint", batch_codes)
        self.assertIn("signal_type", batch_codes)
        self.assertTrue(overridden["ok"])

    def test_lint_all_with_unprepared_lint_catalog_loads_operator_rules_once(self):
        catalog = expression_lint.LintCatalog()
        pairs = [("rank(close)", 4), ("rank(volume)", 4), ("rank(open)", 4)]
        with mock.patch.object(
            expression_lint.operator_semantics,
            "load_rules",
            wraps=expression_lint.operator_semantics.load_rules,
        ) as load_rules:
            report = expression_lint.lint_all(pairs, catalog=catalog)

        self.assertTrue(report["ok"])
        load_rules.assert_called_once()


