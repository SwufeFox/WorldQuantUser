#!/usr/bin/env python3
"""Tests for field_search: ranked, vocabulary-free catalog search.

What these protect: the search must be forgiving about form (word order,
prefixes, typos) while staying honest about meaning. It never assumes two words
are synonyms, and when nothing matches it says which term was absent instead of
silently relaxing the query.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import field_search as fs  # noqa: E402


def record(fid, coverage=0.5, description=""):
    return {"id": fid, "coverage": coverage, "description": description}


def _levenshtein_distance(left, right):
    """Iterative single-row Levenshtein reference oracle for fuzzy matching tests."""
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, lch in enumerate(left, start=1):
        current = [i]
        for j, rch in enumerate(right, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            substitute = previous[j - 1] + (lch != rch)
            current.append(min(insert, delete, substitute))
        previous = current
    return previous[-1]


class ParseQueryTests(unittest.TestCase):
    def test_splits_words(self):
        required, excluded = fs.parse_query("cfps count")
        self.assertEqual(required, ["cfps", "count"])
        self.assertEqual(excluded, [])

    def test_negation_moves_term_to_excluded(self):
        required, excluded = fs.parse_query("cfps -median")
        self.assertEqual(required, ["cfps"])
        self.assertEqual(excluded, ["median"])

    def test_punctuation_is_a_separator(self):
        required, _ = fs.parse_query("cash-flow,per_share")
        self.assertEqual(required, ["cash", "flow", "per", "share"])

    def test_empty_query(self):
        self.assertEqual(fs.parse_query(""), ([], []))
        self.assertEqual(fs.parse_query(None), ([], []))


class ScoringTests(unittest.TestCase):
    def test_exact_token_beats_prefix_beats_substring(self):
        hits = fs.search_records(
            [record("xxcfpsxx"), record("cfpsx_number"), record("cfps_number")],
            "cfps",
        )
        self.assertEqual([h["id"] for h in hits], ["cfps_number", "cfpsx_number", "xxcfpsxx"])
        self.assertGreater(hits[0]["score"], hits[1]["score"])
        self.assertGreater(hits[1]["score"], hits[2]["score"])

    def test_id_match_beats_description_match(self):
        hits = fs.search_records(
            [
                record("unrelated", description="cash flow per share cfps"),
                record("cfps_number"),
            ],
            "cfps",
        )
        self.assertEqual([h["id"] for h in hits], ["cfps_number", "unrelated"])
        self.assertGreater(hits[0]["score"], hits[1]["score"])

    def test_all_terms_required_by_default(self):
        self.assertEqual(fs.search_records([record("cfps_number")], "cfps count"), [])

    def test_any_term_mode_scores_partial(self):
        hits = fs.search_records([record("cfps_number")], "cfps count", match_all=False)
        self.assertEqual(len(hits), 1)
        self.assertGreater(hits[0]["score"], 0)
        self.assertEqual(hits[0]["matched_terms"], ["cfps"])

    def test_exclusion_removes_match(self):
        self.assertEqual(fs.search_records([record("cfps_median")], "cfps -median"), [])

    def test_reverse_prefix_requires_substantial_token(self):
        # "perc" should not match the fragment "per": that invents hits.
        self.assertEqual(fs.search_records([record("per_share")], "perc"), [])

    def test_reverse_prefix_matches_spelled_out_abbreviation(self):
        # Query spells out what the id abbreviates.
        hits = fs.search_records([record("cash_value")], "cashflow")
        self.assertEqual(len(hits), 1)
        self.assertGreater(hits[0]["score"], 0)

    def test_fuzzy_tolerates_one_edit(self):
        hits = fs.search_records([record("cfps_number")], "cfpps", fuzzy=True)
        self.assertEqual(len(hits), 1)
        self.assertGreater(hits[0]["score"], 0)

    def test_fuzzy_off_by_default(self):
        self.assertEqual(fs.search_records([record("cfps_number")], "cfpps"), [])

    def test_fuzzy_rejects_two_edits(self):
        self.assertEqual(fs.search_records([record("cfps_number")], "cxxxs", fuzzy=True), [])


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            record("anl4_afv4_cfps_number", 0.6751),
            record("anl4_qf_az_cfps_number", 0.3273),
            record("anl4_afv4_eps_number", 1.0),
            record("unrelated_field", 1.0),
        ]

    def test_hits_carry_score_and_matched_terms(self):
        hits = fs.search_records(self.records, "cfps")
        self.assertTrue(hits)
        self.assertIn("score", hits[0])
        self.assertEqual(hits[0]["matched_terms"], ["cfps"])

    def test_ties_break_on_higher_coverage(self):
        hits = fs.search_records(self.records, "cfps")
        self.assertEqual([h["id"] for h in hits],
                         ["anl4_afv4_cfps_number", "anl4_qf_az_cfps_number"])

    def test_limit_applies_after_ranking(self):
        hits = fs.search_records(self.records, "cfps", limit=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["id"], "anl4_afv4_cfps_number")

    def test_empty_query_preserves_input_order(self):
        hits = fs.search_records(self.records, "")
        self.assertEqual([h["id"] for h in hits], [r["id"] for r in self.records])
        self.assertEqual({h["score"] for h in hits}, {0})

    def test_no_match_returns_nothing(self):
        self.assertEqual(fs.search_records(self.records, "zzzz"), [])

    def test_exclusion_only_query_filters_without_scoring(self):
        hits = fs.search_records(self.records, "-eps")
        ids = [h["id"] for h in hits]
        self.assertNotIn("anl4_afv4_eps_number", ids)
        self.assertIn("anl4_afv4_cfps_number", ids)


class AbsentTermTests(unittest.TestCase):
    def test_reports_word_the_catalog_never_uses(self):
        records = [record("cfps_number")]
        self.assertEqual(fs.absent_terms(records, "cfps volume"), ["volume"])

    def test_empty_when_every_word_appears(self):
        records = [record("cfps_number")]
        self.assertEqual(fs.absent_terms(records, "cfps number"), [])

    def test_preserves_order_and_duplicate_terms(self):
        records = [record("cfps_number", description="analyst cash flow")]
        self.assertEqual(
            fs.absent_terms(records, "zeta cfps alpha zeta beta alpha"),
            ["zeta", "alpha", "zeta", "beta", "alpha"],
        )

    def test_ignores_excluded_terms_and_scans_all_records(self):
        records = [
            record("cfps_median", description="median estimate"),
            record("eps_mean", description="mean estimate"),
        ]
        # Excluded term "-median" does not remove cfps_median from absent_terms.
        self.assertEqual(
            fs.absent_terms(records, "cfps missing -median"),
            ["missing"],
        )


class LinearFuzzyAndTokenizationTests(unittest.TestCase):
    def test_within_one_edit_matches_edit_distance_le_1(self):
        samples = [
            "", "a", "b", "ab", "ba", "aa", "abc", "acb", "abd", "abcd",
            "xabc", "axbc", "abxc", "abx", "cfps", "cfpps", "cfp", "cfpx",
            "cxxxs", "cfpsxx", "revenue", "revnue", "revenues", "revneue",
        ]
        for left in samples:
            for right in samples:
                with self.subTest(left=left, right=right):
                    self.assertEqual(
                        fs._within_one_edit(left, right),
                        _levenshtein_distance(left, right) <= 1,
                    )
        # Explicit transposition check: Levenshtein("ab", "ba") == 2.
        self.assertFalse(fs._within_one_edit("ab", "ba"))
        self.assertEqual(_levenshtein_distance("ab", "ba"), 2)

    def test_exclusion_plus_fuzzy_queries(self):
        records = [
            record("cfps_number", 0.9, description="Quarterly Cash Flow Per Share"),
            record("cfps_median", 0.95, description="Median cash flow per share"),
            record("other_field", 0.8, description="Adjusted cash-flow estimate"),
        ]
        # Fuzzy match on "cfpps" with ID exclusion "-median" and substring desc exclusion "-quarterly"
        hits = fs.search_records(records, "cfpps -median", fuzzy=True)
        self.assertEqual([h["id"] for h in hits], ["cfps_number"])

        hits_sub = fs.search_records(records, "cfpps -quart", fuzzy=True)
        self.assertEqual([h["id"] for h in hits_sub], ["cfps_median"])

        # Substring exclusion against full lowercased description (with punctuation)
        hits_desc = fs.search_records(records, "estimat -cash", fuzzy=True)
        self.assertEqual(hits_desc, [])

    def test_lazy_description_tokenization(self):
        orig_tokenize = fs.tokenize
        seen_inputs = []

        def counting_tokenize(text):
            seen_inputs.append(text)
            return orig_tokenize(text)

        rec_id_hit = record("cfps_number", description="some long description text")
        rec_excluded = record("cfps_median", description="excluded description text")
        rec_desc_hit = record("unrelated_id", description="contains cfps metric")

        fs.tokenize = counting_tokenize
        try:
            # 1. Exact ID hit (>= _W_EXACT_DESC) should not tokenize description.
            seen_inputs.clear()
            hits = fs.search_records([rec_id_hit], "cfps")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["score"], fs._W_EXACT_ID)
            self.assertEqual(hits[0]["matched_terms"], ["cfps"])
            self.assertEqual(seen_inputs, ["cfps", "cfps_number"])

            # 2. Excluded record should not tokenize description and only tokenize id once.
            seen_inputs.clear()
            hits = fs.search_records([rec_excluded], "cfps -median")
            self.assertEqual(hits, [])
            # parse_query calls tokenize on "cfps" and "median"; record only tokenizes id once.
            self.assertEqual(seen_inputs.count("cfps_median"), 1)
            self.assertNotIn("excluded description text", seen_inputs)

            # 3. Description hit tokenizes description lazily once across multiple terms.
            seen_inputs.clear()
            hits = fs.search_records([rec_desc_hit], "cfps metric")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["score"], fs._W_EXACT_DESC * 2)
            self.assertEqual(hits[0]["matched_terms"], ["cfps", "metric"])
            self.assertEqual(
                seen_inputs,
                ["cfps", "metric", "unrelated_id", "contains cfps metric"],
            )
        finally:
            fs.tokenize = orig_tokenize


if __name__ == "__main__":
    unittest.main()