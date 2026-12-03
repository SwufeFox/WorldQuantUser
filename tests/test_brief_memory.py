#!/usr/bin/env python3
"""Tests for the three memory sections `brief` gained.

Each section answers a question the counters cannot: which check is the binding
gate, where the search has and has not gone, and which conclusions are durable.
The tests pin the two properties that make them useful rather than decorative:
the funnel must count failures only, and the family label must come from a data
field rather than from an operator name.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from research_app import brief_memory  # noqa: E402
import alpha_registry  # noqa: E402
import machine_lib as ml  # noqa: E402


def row(alpha_id, expression, region, checks, when=None):
    moment = when or datetime.now(timezone.utc) - timedelta(hours=1)
    return {
        "alpha_id": alpha_id,
        "expression": expression,
        "settings": {"region": region, "universe": "TOP3000"},
        "metrics": {"sharpe": 1.0},
        "checks": checks,
        "recorded_at": moment.isoformat(),
    }


class BriefMemoryTest(unittest.TestCase):
    def setUp(self):
        self.catalog = self.enterContext(mock.patch.object(ml, "catalog_field_cache_paths", return_value=()))

    def write(self, rows):
        handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        with handle as stream:
            for item in rows:
                stream.write(json.dumps(item) + "\n")
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_funnel_counts_failures_only_and_shares_them(self):
        path = self.write([
            row("A", "rank(mdl110_score)", "USA",
                {"LOW_SHARPE": {"result": "FAIL"}, "LOW_FITNESS": {"result": "PASS"}}),
            row("B", "rank(fnd42_x)", "USA", {"LOW_SHARPE": {"result": "FAIL"}}),
            row("C", "rank(pv1_close)", "USA", {"LOW_SHARPE": {"result": "PASS"}}),
        ])
        cutoff = datetime.now(timezone.utc) - timedelta(days=1)
        funnel = brief_memory.failure_funnel(path, cutoff)
        self.assertEqual(funnel["arms_with_checks"], 3)
        self.assertEqual(funnel["share_basis"], "arms_with_checks")
        self.assertEqual(funnel["killed_by"][0]["check"], "LOW_SHARPE")
        self.assertEqual(funnel["killed_by"][0]["count"], 2)
        self.assertAlmostEqual(funnel["killed_by"][0]["share"], 0.667, places=3)

    def test_old_rows_fall_outside_the_window(self):
        old = datetime.now(timezone.utc) - timedelta(days=30)
        path = self.write([row("A", "rank(mdl1_x)", "USA",
                               {"LOW_SHARPE": {"result": "FAIL"}}, when=old)])
        cutoff = datetime.now(timezone.utc) - timedelta(days=1)
        funnel = brief_memory.failure_funnel(path, cutoff)
        self.assertEqual(funnel["arms_with_checks"], 0)
        self.assertEqual(funnel["killed_by"], [])

    def test_funnel_uses_latest_timed_platform_checks_and_resolves_original_record(self):
        cutoff = datetime(2026, 12, 1, tzinfo=timezone.utc)
        until = cutoff + timedelta(days=1)
        history = [
            row("revised", "rank(mdl1_x)", "USA", {"LOW_SHARPE": {"result": "FAIL"}}, cutoff),
            row("summary", "rank(mdl1_x)", "USA", {}, cutoff),
            row("no-check", "rank(mdl1_x)", "USA", {}, cutoff),
            row("boundary", "rank(mdl1_x)", "USA", [
                {"name": "A", "result": "FAIL"}, {"name": "B", "result": "ERROR"},
                {"name": "C", "result": "PENDING"},
            ], cutoff.astimezone(timezone(timedelta(hours=8)))),
            row("just-old", "rank(mdl1_x)", "USA", {"A": "FAIL"}, cutoff - timedelta(microseconds=1)),
            row("future", "rank(mdl1_x)", "USA", {"A": "FAIL"}, until + timedelta(microseconds=1)),
            row("revised", "rank(mdl1_x)", "USA", {"LOW_SHARPE": "PASS"}, until),
        ]
        history[1]["failing_checks"] = ["LOW_SHARPE"]
        history[2]["failing_checks"] = []
        history[-1]["failing_checks"] = ["LOW_SHARPE"]
        path = self.write(history)
        with alpha_registry.indexed_registry(path) as index:
            self.assertIsNotNone(index)
            funnel = brief_memory.failure_funnel(path, cutoff, until=until, index=index)
        fallback = brief_memory.failure_funnel(path, cutoff.replace(tzinfo=None), until=until)
        finding, = funnel["killed_by"]
        record, = finding["evidence"]
        with open(record["path"], "rb") as stream:
            stream.seek(record["byte_offset"])
            self.assertEqual(json.loads(stream.read(record["byte_length"]))["alpha_id"], "boundary")
        record.pop("byte_offset")
        record.pop("byte_length")
        self.assertEqual(funnel, fallback)
        self.assertEqual((funnel["arms_with_checks"], funnel["arms_with_failures"],
                          funnel["fail_events"], funnel["arms_with_errors"]), (2, 1, 1, 1))
        self.assertEqual((finding["check"], finding["samples"], finding["share"]), ("A", ["boundary"], 0.5))

    def test_funnel_relabel_does_not_make_an_old_check_recent(self):
        cutoff = datetime(2026, 12, 1, tzinfo=timezone.utc)
        before = row("old-check", "rank(mdl1_x)", "USA", {"LOW_SHARPE": "FAIL"},
                     cutoff - timedelta(days=3))
        path = self.write([before, {**before, "source": "relabel:manual", "recorded_at": cutoff.isoformat()}])
        self.assertEqual(brief_memory.failure_funnel(path, cutoff, until=cutoff)["arms_with_checks"], 0)

    def test_family_comes_from_a_field_not_an_operator(self):
        path = self.write([
            row("A", "ts_delay(mdl110_score,5)", "USA", {}),
            row("B", "rank(ts_mean(vec_avg(fnd42_sale),20))", "USA", {}),
            row("C", "rank(close,5)", "USA", {}),
            row("D", None, "USA", {}),
        ])
        cover = brief_memory.coverage(path)
        self.assertEqual(cover["families"], ["fnd42", "mdl110"])
        self.assertEqual(cover["arms_with_unresolved_fields"], 4)

    def test_coverage_reports_the_crowded_cell_and_the_gap(self):
        rows = [row("A%d" % i, "rank(mdl110_score)", "USA", {}) for i in range(25)]
        rows.append(row("B", "rank(fnd42_sale)", "USA", {}))
        # A second region that never used the mature family is the gap worth naming.
        rows.append(row("C", "rank(pv1_close)", "KOR", {}))
        path = self.write(rows)
        cover = brief_memory.coverage(path, limit=4, thin=3)
        self.assertEqual(cover["by_region"], {"USA": 26, "KOR": 1})
        self.assertEqual(cover["most_crowded"][0]["family"], "mdl110")
        self.assertEqual(
            [(item["region"], item["family"], item["arms"]) for item in cover["thin"]],
            [("KOR", "mdl110", 0)],
        )
        gap = cover["thin"][0]
        self.assertEqual((gap["sample_field"], gap["sample_scope"]["region"]), ("mdl110_score", "USA"))

    def test_coverage_uses_scoped_catalog_ids_and_counts_distinct_arms(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cache = directory / "fields.json"
        cache.touch()
        self.catalog.return_value = [(cache, True)]
        records = [
            {"id": field, "dataset": {"id": dataset}, "region": scope, "universe": "TOP3000", "delay": 1}
            for field, dataset, scope in [
                ("mean_a", "intraday_pv_feats", "USA"),
                ("mean_b", "other_data", "USA"),
                ("mean_c", "intraday_pv_feats", "USA"),
                ("mean_a", "another_scope", "KOR"),
                ("kor_field", "intraday_pv_feats", "KOR"),
            ]
        ]
        arms = [row(f"USA{i}", "x=ts_sum(mean_c,5); group_rank(x+mean_a+mean_b,industry)", "USA", {})
                for i in range(20)]
        arms.append(row("KOR1", "rank(mean_a)", "KOR", {}))
        for arm in arms:
            arm["settings"]["delay"] = 1
        python_arm = row("PY1", "rank(mean_a)", "USA", {})
        python_arm["settings"].update(language="PYTHON", delay=1)
        path = self.write([*arms, arms[0], python_arm])
        with mock.patch.object(ml, "read_cached_field_snapshot", return_value=(records, {})):
            fallback = brief_memory.coverage(path)
            with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
                self.assertIsNotNone(index)
                result = brief_memory.coverage(path, index=index)
        self.assertEqual(result, fallback)
        self.assertEqual((result["arms"], result["arms_with_dataset"], result["arms_with_unresolved_fields"]),
                         (21, 21, 1))
        self.assertEqual((result["cells_possible"], result["cells_tried"]), (4, 2))
        groups = {item["dataset"]: item for item in result["most_crowded"]}
        self.assertEqual(groups["intraday_pv_feats"]["arms"], 20)
        self.assertEqual(groups["other_data"]["sample_field"], "mean_b")
        gap = next(cell for cell in result["thin"] if cell["dataset"] == "intraday_pv_feats")
        self.assertEqual((gap["region"], gap["arms"], gap["target_catalog"]), ("KOR", 0, "listed"))

    def test_claims_reads_newest_first_and_counts_verdicts(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(lambda: os.remove(os.path.join(directory, "claims.jsonl")) or os.rmdir(directory))
        with open(os.path.join(directory, "claims.jsonl"), "w", encoding="utf-8") as stream:
            stream.write(json.dumps({"claim": "first", "verdict": "verified", "date": "2026-12-01"}) + "\n")
            stream.write(json.dumps({"claim": "second", "verdict": "falsified", "date": "2026-12-02"}) + "\n")
        log = brief_memory.claims(directory, limit=2)
        self.assertTrue(log["exists"])
        self.assertEqual(log["counts"], {"verified": 1, "falsified": 1})
        self.assertEqual(log["recent"][0]["claim"], "second")

    def test_claims_absent_is_not_an_error(self):
        directory = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, directory)
        log = brief_memory.claims(directory)
        self.assertFalse(log["exists"])
        self.assertEqual(log["recent"], [])

    def test_claims_focus_resolves_typed_and_legacy_evidence_beyond_recent_slice(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        report = directory / "reports" / "with spaces.md"
        report.parent.mkdir()
        report.write_text("# Raw evidence\n", encoding="utf-8")
        rows = [
            {"claim": "dup", "verdict": " Verified ", "evidence": [
                {"kind": "pnl_pair", "ref": ["Alpha001", "Alpha002"]},
                "alpha Alpha001", "reports/with spaces.md", "reports/missing.md", "reports/../claims.jsonl",
            ]},
            {"claim": "newest", "verdict": 1},
        ]
        with (directory / "claims.jsonl").open("wb") as stream:
            stream.write(("\n".join(json.dumps(r) for r in rows) + "\n").encode())
            stream.write(b"\xff\n")
        result = brief_memory.claims(directory, limit=1, alpha="Alpha001")
        self.assertEqual(result["recent"][0]["claim"], "newest")
        self.assertEqual(result["counts"], {"verified": 1, "open": 1})
        self.assertEqual(result["invalid_rows"], 1)
        matched, = result["alpha_focus"]["items"]
        self.assertEqual(matched["line"], 1)
        pair, alpha, found, missing, escape = matched["evidence_links"]
        self.assertEqual(pair["argv"], ["alpha", "corr", "Alpha001", "Alpha002"])
        self.assertEqual(alpha["argv"], ["alpha", "get", "Alpha001"])
        self.assertEqual((found["path"], found["state"]), (str(report), "available"))
        self.assertEqual(missing["state"], "missing")
        self.assertEqual(escape["kind"], "unknown")


if __name__ == "__main__":
    unittest.main()
