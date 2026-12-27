#!/usr/bin/env python3
"""Tests for the FASTEXPR parser, AST transforms, and skeletons.

The parser is the one component every other tool now depends on, so these tests
pin the properties that matter: it must round-trip real expressions exactly,
extract fields and operators accurately, and not confuse a local variable with
a field.
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fastexpr_ast as fa  # noqa: E402


class RoundTrip(unittest.TestCase):
    def test_simple_field(self):
        self.assertEqual(fa.parse("close").render(), "close")

    def test_assignment_and_signal(self):
        program = fa.parse("a = rank(close);\na - 0.5")
        self.assertEqual(len(program.assignments), 1)
        self.assertEqual(program.render(), "a = rank(close);\na - 0.5")

    def test_kwargs_survive(self):
        source = 'bucket(rank(close), range="0, 1, 0.1")'
        self.assertEqual(fa.parse(source).render(), source)

    def test_precedence_is_preserved(self):
        for source in ["(a + b) * c", "a + b * c", "a - (b - c)", "-(a - 0.5)",
                       "a / (b + 1)", "(a - b) / (abs(c) + 0.05)"]:
            self.assertEqual(fa.parse(source).render(), source, source)

    def test_ternary(self):
        source = "a > b ? a : b"
        self.assertEqual(fa.parse(source).render(), source)

    def test_comments_are_ignored(self):
        source = "// note\n/* block */\na = 1;\n# tail\na"
        self.assertEqual(fa.parse(source).render(), "a = 1;\na")

    def test_unbalanced_raises_with_offset(self):
        with self.assertRaises(fa.ParseError) as caught:
            fa.parse("rank(close")
        self.assertGreater(caught.exception.offset, 0)

    def test_trailing_junk_raises(self):
        with self.assertRaises(fa.ParseError):
            fa.parse("rank(close) 13")


class Fields(unittest.TestCase):
    def test_locals_are_not_fields(self):
        program = fa.parse("hv = group_rank(historical_volatility_60, subindustry) - 0.5;\n"
                           "-(abs(hv) - 0.25)")
        self.assertEqual(fa.field_names(program),
                         ["historical_volatility_60", "subindustry"])

    def test_operators_unique_in_order(self):
        program = fa.parse("a = ts_mean(close, 20);\nrank(a) + rank(open)")
        self.assertEqual(fa.operator_names(program), ["ts_mean", "rank"])


class Skeletons(unittest.TestCase):
    def test_same_shape_same_skeleton(self):
        left = fa.parse("group_rank(close, subindustry) - 0.5")
        right = fa.parse("group_rank(open, subindustry) - 0.5")
        self.assertEqual(fa.skeleton(left), fa.skeleton(right))

    def test_shape_change_changes_skeleton(self):
        left = fa.parse("rank(close)")
        right = fa.parse("-rank(close)")
        self.assertNotEqual(fa.skeleton(left), fa.skeleton(right))

    def test_literals_can_be_kept(self):
        left = fa.parse("ts_delta(close, 5)")
        right = fa.parse("ts_delta(close, 63)")
        self.assertEqual(fa.skeleton(left), fa.skeleton(right))
        self.assertNotEqual(fa.skeleton(left, keep_literals=True),
                            fa.skeleton(right, keep_literals=True))


class Transforms(unittest.TestCase):
    def test_substitute_inlines_a_local(self):
        program = fa.parse("x = rank(close);\nx - 0.5")
        replaced = fa.substitute(program, "x", fa.parse("rank(open)").signal)
        self.assertEqual(replaced.render(), "rank(open) - 0.5")

    def test_substitute_rewrites_all_node_types_and_drops_annotations(self):
        source = (
            '@mechanism("test")\n'
            'x = rank(close);\n'
            'y = f(x, scale=x + 1);\n'
            'x > 0 ? -y : x + 2'
        )
        program = fa.parse(source)
        replaced = fa.substitute(program, "x", fa.parse("open").signal)
        self.assertEqual(replaced.annotations, ())
        self.assertEqual([key for key, _value in replaced.assignments], ["y"])
        self.assertEqual(
            replaced.render(),
            "y = f(open, scale=open + 1);\nopen > 0 ? -y : open + 2",
        )

    def test_substitute_does_not_recurse_into_replacement(self):
        program = fa.parse("x = close;\nx * 2")
        replaced = fa.substitute(program, "x", fa.parse("x + 1").signal)
        self.assertEqual(replaced.render(), "(x + 1) * 2")

    def test_substitute_handles_missing_signal(self):
        program = fa.parse("x = close;\ny = x + 1;")
        replaced = fa.substitute(program, "x", fa.parse("open").signal)
        self.assertIsNone(replaced.signal)
        self.assertEqual(replaced.render(), "y = open + 1")

    def test_map_fields_renames(self):
        program = fa.parse("group_rank(close, subindustry)")
        renamed = fa.map_fields(program, {"close": "vwap"})
        self.assertEqual(renamed.render(), "group_rank(vwap, subindustry)")

    def test_map_fields_rewrites_all_node_types_and_drops_annotations(self):
        source = (
            '@leg(name="a", role="carrier")\n'
            'a = f(close, ref=open + close);\n'
            'close > 0 ? -a : open * 2'
        )
        program = fa.parse(source)
        renamed = fa.map_fields(program, {"close": "vwap", "open": "low"})
        self.assertEqual(renamed.annotations, ())
        self.assertEqual(
            renamed.render(),
            "a = f(vwap, ref=low + vwap);\nvwap > 0 ? -a : low * 2",
        )

    def test_map_fields_handles_missing_signal(self):
        program = fa.parse("a = close + open;")
        renamed = fa.map_fields(program, {"close": "vwap"})
        self.assertIsNone(renamed.signal)
        self.assertEqual(renamed.render(), "a = vwap + open")

    def test_normalise_numbers_rewrites_all_node_types_and_preserves_annotations(self):
        source = (
            '@mechanism("num-norm")\n'
            'a = f(0.50, k=1.000) + 2.500;\n'
            'a > 0.00 ? -0.250 : 3.00'
        )
        program = fa.parse(source)
        normalised = fa._normalise_numbers(program)
        self.assertEqual(normalised.annotations, program.annotations)
        self.assertEqual(
            normalised.render(),
            "a = f(0.5, k=1) + 2.5;\na > 0 ? -0.25 : 3",
        )

    def test_normalise_numbers_handles_missing_signal_and_unparseable_number(self):
        program = fa.parse('@tag("keep")\na = 0.50;')
        normalised = fa._normalise_numbers(program)
        self.assertIsNone(normalised.signal)
        self.assertEqual(normalised.annotations, program.annotations)
        self.assertEqual(normalised.render(), "a = 0.5")

        bad = fa.Number("not-a-float")
        self.assertEqual(fa._normalise_numbers(bad), bad)


class ArgumentListParsing(unittest.TestCase):
    def test_call_empty_positional_and_keyword_args(self):
        for source in [
            "foo()",
            "foo(close)",
            "foo(close, 20)",
            'foo(range="0, 1", decay=2)',
            'foo(close, 20, range="0, 1", decay=2)',
        ]:
            self.assertEqual(fa.parse(source).render(), source, source)

    def test_annotation_empty_positional_and_keyword_args(self):
        bare = fa.parse("@tag\nclose")
        self.assertEqual(bare.annotations, (fa.Annotation("tag", (), ()),))

        empty = fa.parse("@tag()\nclose")
        self.assertEqual(empty.annotations, (fa.Annotation("tag", (), ()),))

        positional = fa.parse('@tag("a", 2)\nclose')
        self.assertEqual(
            positional.annotations,
            (fa.Annotation("tag", (fa.String('"a"'), fa.Number("2")), ()),),
        )

        mixed = fa.parse('@tag("a", key=close, n=3)\nclose')
        self.assertEqual(
            mixed.annotations,
            (
                fa.Annotation(
                    "tag",
                    (fa.String('"a"'),),
                    (("key", fa.Field("close")), ("n", fa.Number("3"))),
                ),
            ),
        )

    def test_malformed_call_and_annotation_arg_lists_report_exact_offsets(self):
        cases = [
            ("rank(close", 10),
            ("f(a b)", 4),
            ("f(a,)", 4),
            ("f(a=)", 4),
            ("@tag(a=1", 8),
            ("@tag(a b)\nclose", 7),
            ("@tag(a,)\nclose", 7),
            ("@tag(a=)\nclose", 7),
        ]
        for source, expected_offset in cases:
            with self.subTest(source=source):
                with self.assertRaises(fa.ParseError) as caught:
                    fa.parse(source)
                self.assertEqual(caught.exception.offset, expected_offset)


class NumericValue(unittest.TestCase):
    def test_exported_in_all(self):
        self.assertIn("numeric_value", fa.__all__)

    def test_bare_and_unary_minus_numbers(self):
        self.assertEqual(fa.numeric_value(fa.Number("42")), 42.0)
        self.assertEqual(fa.numeric_value(fa.Number("0.50")), 0.5)
        self.assertEqual(fa.numeric_value(fa.Number("1e-3")), 1e-3)
        self.assertEqual(fa.numeric_value(fa.UnaryOp("-", fa.Number("2.5"))), -2.5)
        self.assertEqual(
            fa.numeric_value(fa.UnaryOp("-", fa.UnaryOp("-", fa.Number("3")))),
            3.0,
        )
        self.assertEqual(
            fa.numeric_value(
                fa.UnaryOp("-", fa.UnaryOp("-", fa.UnaryOp("-", fa.Number("4"))))
            ),
            -4.0,
        )

    def test_unary_plus_respects_flag(self):
        plus_one = fa.UnaryOp("+", fa.Number("1"))
        minus_plus = fa.UnaryOp("-", fa.UnaryOp("+", fa.Number("2.5")))
        plus_minus = fa.UnaryOp("+", fa.UnaryOp("-", fa.Number("2.5")))
        chained = fa.UnaryOp("-", fa.UnaryOp("+", fa.UnaryOp("-", fa.Number("3"))))

        for node in (plus_one, minus_plus, plus_minus, chained):
            with self.subTest(allow_unary_plus=False, node=node):
                self.assertIsNone(fa.numeric_value(node))
                self.assertIsNone(fa.numeric_value(node, allow_unary_plus=False))

        self.assertEqual(fa.numeric_value(plus_one, allow_unary_plus=True), 1.0)
        self.assertEqual(fa.numeric_value(minus_plus, allow_unary_plus=True), -2.5)
        self.assertEqual(fa.numeric_value(plus_minus, allow_unary_plus=True), -2.5)
        self.assertEqual(fa.numeric_value(chained, allow_unary_plus=True), 3.0)

    def test_non_numeric_other_unary_and_invalid_number_return_none(self):
        for node in (
            fa.Number("not-a-float"),
            fa.UnaryOp("-", fa.Number("not-a-float")),
            fa.UnaryOp("!", fa.Number("1")),
            fa.Field("close"),
            fa.String('"1"'),
            fa.BinOp("+", fa.Number("1"), fa.Number("2")),
            fa.Call("rank", (fa.Number("1"),)),
            None,
        ):
            with self.subTest(node=node):
                self.assertIsNone(fa.numeric_value(node))
                self.assertIsNone(fa.numeric_value(node, allow_unary_plus=True))


class AstHelpers(unittest.TestCase):
    def test_helpers_exported_in_all(self):
        for name in ("map_children", "rewrite_node", "additive_terms"):
            self.assertIn(name, fa.__all__)

    def test_map_children_rebuilds_composite_nodes_in_order(self):
        visited = []

        def record(child):
            visited.append(child.render())
            return fa.Field(f"v_{child.render()}")

        call = fa.parse("f(a, b, k1=c, k2=d)").signal
        rebuilt_call = fa.map_children(call, record)
        self.assertEqual(visited, ["a", "b", "c", "d"])
        self.assertEqual(rebuilt_call.render(), "f(v_a, v_b, k1=v_c, k2=v_d)")

        visited.clear()
        binop = fa.parse("a + b").signal
        rebuilt_binop = fa.map_children(binop, record)
        self.assertEqual(visited, ["a", "b"])
        self.assertEqual(rebuilt_binop.render(), "v_a + v_b")

        visited.clear()
        unary = fa.parse("-a").signal
        rebuilt_unary = fa.map_children(unary, record)
        self.assertEqual(visited, ["a"])
        self.assertEqual(rebuilt_unary.render(), "-v_a")

        visited.clear()
        ternary = fa.parse("a ? b : c").signal
        rebuilt_ternary = fa.map_children(ternary, record)
        self.assertEqual(visited, ["a", "b", "c"])
        self.assertEqual(rebuilt_ternary.render(), "v_a ? v_b : v_c")

    def test_map_children_returns_leaves_and_other_nodes_unchanged(self):
        def boom(_child):
            raise AssertionError("fn should not be called for non-composite nodes")

        for node in (
            fa.Number("1"),
            fa.String('"x"'),
            fa.Field("close"),
            fa.Annotation("tag", (fa.String('"a"'),), ()),
            fa.parse("a = close;\na"),
        ):
            with self.subTest(node=node):
                self.assertIs(fa.map_children(node, boom), node)

    def test_rewrite_node_top_down_short_circuits_and_recurses(self):
        node = fa.parse("a > 0 ? f(a, k=b + 1) : -a").signal

        def transform(current):
            if isinstance(current, fa.Field) and current.name == "a":
                return fa.BinOp("+", fa.Field("a"), fa.Number("1"))
            return None

        rewritten = fa.rewrite_node(node, transform)
        self.assertEqual(
            rewritten.render(),
            "a + 1 > 0 ? f(a + 1, k=b + 1) : -(a + 1)",
        )

    def test_additive_terms_splits_sums_differences_and_unary_minus(self):
        node = fa.parse("a - 0.5 * b + c * 2 - -(d - e)").signal
        got = [(weight, body.render()) for weight, body in fa.additive_terms(node)]
        self.assertEqual(
            got,
            [(1.0, "a"), (-0.5, "b"), (2.0, "c"), (1.0, "d"), (-1.0, "e")],
        )

    def test_additive_terms_allow_signed_factors_flag(self):
        signed_left = fa.parse("-0.5 * x").signal
        signed_right = fa.parse("x * -0.5").signal
        double_neg = fa.parse("--2 * x").signal

        self.assertEqual(
            [(w, b.render()) for w, b in fa.additive_terms(signed_left, allow_signed_factors=True)],
            [(-0.5, "x")],
        )
        self.assertEqual(
            [(w, b.render()) for w, b in fa.additive_terms(signed_right, allow_signed_factors=True)],
            [(-0.5, "x")],
        )
        self.assertEqual(
            [(w, b.render()) for w, b in fa.additive_terms(double_neg, allow_signed_factors=True)],
            [(2.0, "x")],
        )

        # allow_signed_factors=False only extracts bare Number factors (not UnaryOp('-', Number))
        self.assertEqual(
            [(w, b.render()) for w, b in fa.additive_terms(signed_left, allow_signed_factors=False)],
            [(1.0, "-0.5 * x")],
        )
        self.assertEqual(
            [(w, b.render()) for w, b in fa.additive_terms(signed_right, allow_signed_factors=False)],
            [(1.0, "x * -0.5")],
        )
        # Programmatically constructed bare negative Number still extracts when False
        bare_neg = fa.BinOp("*", fa.Number("-0.5"), fa.Field("x"))
        self.assertEqual(
            [(w, b.render()) for w, b in fa.additive_terms(bare_neg, allow_signed_factors=False)],
            [(-0.5, "x")],
        )
        # Unparseable left number falls back to valid right number
        bad_left = fa.BinOp("*", fa.Number("bad"), fa.Number("2"))
        self.assertEqual(
            [(w, b.render()) for w, b in fa.additive_terms(bad_left, allow_signed_factors=False)],
            [(2.0, "bad")],
        )
        self.assertEqual(
            [(w, b.render()) for w, b in fa.additive_terms(bad_left, allow_signed_factors=True)],
            [(2.0, "bad")],
        )


class ScannerHelpersTest(unittest.TestCase):
    def test_find_matching_paren_skips_quotes_and_nested(self):
        text = 'f("a)b", (c + d), \'e)f\') + g()'
        self.assertEqual(fa.find_matching_paren(text, 1), text.rindex(" +") - 1)
        self.assertIsNone(fa.find_matching_paren("f(a, b", 1))
        self.assertIsNone(fa.find_matching_paren("f(a)", 0))
        self.assertIsNone(fa.find_matching_paren("f(a)", 99))

    def test_split_top_level_spans_respects_quotes_and_brackets(self):
        text = 'a = "x;y"; b = f(1;2, [3;4]); c'
        spans = fa.split_top_level_spans(text, ";", brackets="([")
        parts = [text[s:e].strip() for s, e in spans]
        self.assertEqual(parts, ['a = "x;y"', "b = f(1;2, [3;4])", "c"])
        self.assertEqual(fa.split_top_level_spans("", ","), [])
        with self.assertRaises(ValueError):
            fa.split_top_level_spans("a,b", ",,")

    def test_call_argument_spans_closed_unclosed_and_quotes(self):
        text = 'bucket(x, range="0,1,0.1", arr=[1, 2])'
        spans, close_idx = fa.call_argument_spans(text, text.index("("), brackets="([")
        self.assertEqual(close_idx, len(text) - 1)
        self.assertEqual(
            [text[s:e].strip() for s, e in spans],
            ["x", 'range="0,1,0.1"', "arr=[1, 2]"],
        )
        unclosed = "f(a, b"
        self.assertEqual(
            fa.call_argument_spans(unclosed, 1, include_unclosed_tail=False),
            ([(2, 3)], None),
        )
        self.assertEqual(
            fa.call_argument_spans(unclosed, 1, include_unclosed_tail=True),
            ([(2, 3), (4, 6)], None),
        )

    def test_expression_units_respects_quotes_in_strings(self):
        import expression_units

        # Quoted "+" and ")" must not confuse top-level infix or paren scanners.
        self.assertEqual(
            expression_units._top_level_pieces('bucket(x, range="1+2") + y'),
            ['bucket(x, range="1+2")', "y"],
        )
        findings = expression_units.unit_findings(
            'add(bucket(cap, range="0,1)2"), liabilities)',
            {"cap": "Unit[CSPrice:1]", "liabilities": "Unit[]"},
        )
        self.assertEqual(findings, [])


if __name__ == "__main__":
    unittest.main()
