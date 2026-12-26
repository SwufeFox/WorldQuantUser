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
from datetime import datetime, timedelta, timezone, UTC
from pathlib import Path
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from research_app import brief_memory  # noqa: E402
import alpha_registry  # noqa: E402
import machine_lib as ml  # noqa: E402


def row(alpha_id, expression, region, checks, when=None):
    moment = when or datetime.now(UTC) - timedelta(hours=1)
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
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as stream:
            for item in rows:
                stream.write(json.dumps(item) + "\n")
            path = stream.name
        self.addCleanup(os.unlink, path)
        return path

    def test_funnel_counts_failures_only_and_shares_them(self):
        path = self.write([
            row("A", "rank(mdl110_score)", "USA",
                {"LOW_SHARPE": {"result": "FAIL"}, "LOW_FITNESS": {"result": "PASS"}}),
            row("B", "rank(fnd42_x)", "USA", {"LOW_SHARPE": {"result": "FAIL"}}),
            row("C", "rank(pv1_close)", "USA", {"LOW_SHARPE": {"result": "PASS"}}),
        ])
        cutoff = datetime.now(UTC) - timedelta(days=1)
        funnel = brief_memory.failure_funnel(path, cutoff)
        self.assertEqual(funnel["arms_with_checks"], 3)
        self.assertEqual(funnel["share_basis"], "arms_with_checks")
        self.assertEqual(funnel["killed_by"][0]["check"], "LOW_SHARPE")
        self.assertEqual(funnel["killed_by"][0]["count"], 2)
        self.assertAlmostEqual(funnel["killed_by"][0]["share"], 0.667, places=3)

    def test_old_rows_fall_outside_the_window(self):
        old = datetime.now(UTC) - timedelta(days=30)
        path = self.write([row("A", "rank(mdl1_x)", "USA",
                               {"LOW_SHARPE": {"result": "FAIL"}}, when=old)])
        cutoff = datetime.now(UTC) - timedelta(days=1)
        funnel = brief_memory.failure_funnel(path, cutoff)
        self.assertEqual(funnel["arms_with_checks"], 0)
        self.assertEqual(funnel["killed_by"], [])

    def test_funnel_uses_latest_timed_platform_checks_and_resolves_original_record(self):
        cutoff = datetime(2026, 12, 1, tzinfo=UTC)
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
        cutoff = datetime(2026, 12, 1, tzinfo=UTC)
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

    def test_projection_query_plans_avoid_full_ledger_scans_and_temp_btrees(self):
        cutoff = datetime(2026, 12, 1, tzinfo=UTC)
        until = cutoff + timedelta(days=5)
        # Deliberately invert observed_us relative to first_offset across > SAMPLE_ARMS failures.
        path = self.write([
            row("A1", "rank(mdl1_a)", "USA", {"LOW_SHARPE": "FAIL"}, cutoff + timedelta(days=4)),
            row("A2", "rank(fnd2_b)", "KOR", {"LOW_SHARPE": "FAIL"}, cutoff + timedelta(days=1)),
            row("A3", "rank(mdl1_c)", "USA", {"LOW_SHARPE": "FAIL"}, cutoff + timedelta(days=3)),
            row("A4", "rank(fnd2_d)", "KOR", {"LOW_SHARPE": "FAIL"}, cutoff + timedelta(days=2)),
            row("A5", "rank(pv3_e)", "EUR", {"LOW_SHARPE": "FAIL"}, cutoff),
        ])
        with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
            self.assertIsNotNone(index)
            db = index.connection
            ff_plan = [
                step[3] for step in db.execute(
                    "EXPLAIN QUERY PLAN "
                    "SELECT first_offset, key, alpha_id, checks_observed_at, failed_checks, has_error, line_offset, line_size "
                    "FROM registry_brief_checks "
                    "WHERE observed_us >= ? AND observed_us <= ?",
                    (0, 10**16),
                )
            ]
            cov_regions_plan = [
                step[3] for step in db.execute(
                    "EXPLAIN QUERY PLAN SELECT region, arms, arms_with_dataset, arms_with_unresolved "
                    "FROM registry_brief_coverage_regions"
                )
            ]
            cov_cells_plan = [
                step[3] for step in db.execute(
                    "EXPLAIN QUERY PLAN SELECT region, kind, family, arms, sample_universe, sample_delay, sample_field "
                    "FROM registry_brief_coverage_cells"
                )
            ]
            self.assertTrue(any("registry_brief_checks_observed" in step for step in ff_plan), ff_plan)
            for plan in (ff_plan, cov_regions_plan, cov_cells_plan):
                self.assertFalse(any("registry_entries" in step for step in plan), plan)
                self.assertFalse(any("registry_fields" in step for step in plan), plan)
                self.assertFalse(any("TEMP B-TREE" in step for step in plan), plan)
            self.assertTrue(
                any("registry_brief_coverage_regions" in step for step in cov_regions_plan),
                cov_regions_plan,
            )
            self.assertTrue(
                any("registry_brief_coverage_cells" in step for step in cov_cells_plan),
                cov_cells_plan,
            )
            projected = brief_memory.failure_funnel(path, cutoff, until=until, index=index)
        self.assertEqual(projected["killed_by"][0]["samples"], ["A1", "A2", "A3"])
        self.assertEqual(
            projected["killed_by"][0]["samples"],
            brief_memory.failure_funnel(path, cutoff, until=until)["killed_by"][0]["samples"],
        )

    def test_incremental_append_and_key_overwrites_preserve_parity_with_zero_jsonl_rereads(self):
        cutoff = datetime(2026, 12, 1, tzinfo=UTC)
        until = cutoff + timedelta(days=2)

        def make_entry(key, expr, region, checks, when, *, universe="TOP3000", delay=1, status="COMPLETE"):
            item = row(key, expr, region, checks, when)
            item["key"] = key
            item["settings"].update(universe=universe, delay=delay)
            item["status"] = status
            return item

        initial = [
            make_entry("K1", "rank(mdl1_a)", "USA", {"LOW_SHARPE": "FAIL"}, cutoff, delay=1),
            make_entry("K2", "rank(mdl1_b)", "USA", {"LOW_FITNESS": "FAIL"}, cutoff + timedelta(hours=1), delay=1),
            make_entry("K3", "rank(fnd2_x)", "EUR", {"LOW_SHARPE": "ERROR"}, cutoff + timedelta(hours=2), delay=0),
            make_entry("K4", "rank(pv3_z)", "ASI", {"LOW_SHARPE": "PASS"}, cutoff - timedelta(days=5), delay=1),
        ]
        path = self.write(initial)

        def strip_offsets(funnel):
            cleaned = json.loads(json.dumps(funnel))
            for item in cleaned["killed_by"]:
                for ev in item["evidence"]:
                    ev.pop("byte_offset", None)
                    ev.pop("byte_length", None)
            return cleaned

        def prepare_no_jsonl_reads(idx):
            with mock.patch.object(
                idx,
                "_read_raw_entry",
                side_effect=AssertionError("brief_memory.prepare must not re-read raw JSONL lines"),
            ):
                brief_memory.prepare(idx)

        with alpha_registry.indexed_registry(path, prepare=prepare_no_jsonl_reads) as index:
            self.assertIsNotNone(index)
            ff = brief_memory.failure_funnel(path, cutoff, until=until, index=index)
            cov = brief_memory.coverage(path, index=index)
        self.assertEqual(strip_offsets(ff), brief_memory.failure_funnel(path, cutoff, until=until))
        self.assertEqual(cov, brief_memory.coverage(path))
        self.assertEqual(cov["most_crowded"][0]["sample_field"], "mdl1_a")

        # Append: overwrite K1 (previously min sample mdl1_a -> mdl1_z), remove checks & mark K3 QUEUED,
        # move K4 from ASI to USA (emptying ASI), and add a new key K5.
        appended = [
            make_entry("K1", "rank(mdl1_z)", "USA", {"LOW_SHARPE": "PASS"}, cutoff + timedelta(hours=3), delay=1),
            make_entry("K3", "rank(fnd2_x)", "EUR", {}, cutoff + timedelta(hours=4), delay=0, status="QUEUED"),
            make_entry("K4", "rank(pv3_z)", "USA", {"LOW_SHARPE": "FAIL"}, cutoff + timedelta(hours=5), delay=1),
            make_entry("K5", "rank(mdl1_c)", "KOR", {"LOW_TURNOVER": "FAIL"}, cutoff + timedelta(hours=6), delay=1),
        ]
        with open(path, "a", encoding="utf-8") as stream:
            for item in appended:
                stream.write(json.dumps(item) + "\n")

        touched_arms = []
        orig_add = brief_memory._add_arm_to_rollup

        def spy_add(db, key, *args):
            touched_arms.append(key)
            return orig_add(db, key, *args)

        with mock.patch.object(brief_memory, "_add_arm_to_rollup", side_effect=spy_add):
            with alpha_registry.indexed_registry(path, prepare=prepare_no_jsonl_reads) as index:
                self.assertIsNotNone(index)
                ff_after = brief_memory.failure_funnel(path, cutoff, until=until, index=index)
                cov_after = brief_memory.coverage(path, index=index)

        # Unchanged K2 must not be re-added; K3 became QUEUED so only K1, K4, K5 are added.
        self.assertEqual(set(touched_arms), {"K1", "K4", "K5"})
        self.assertNotIn("K2", touched_arms)
        self.assertEqual(strip_offsets(ff_after), brief_memory.failure_funnel(path, cutoff, until=until))
        self.assertEqual(cov_after, brief_memory.coverage(path))
        usa_mdl1 = next(c for c in cov_after["most_crowded"] if c["region"] == "USA" and c["family"] == "mdl1")
        self.assertEqual(usa_mdl1["sample_field"], "mdl1_b")
        self.assertNotIn("EUR", cov_after["by_region"])
        self.assertNotIn("ASI", cov_after["by_region"])

    def test_undated_and_unparseable_check_rows_counted_in_projection_and_fallback(self):
        cutoff = datetime(2026, 12, 1, tzinfo=UTC)
        until = cutoff + timedelta(days=1)
        valid_in = row("IN1", "rank(mdl1_x)", "USA", {"LOW_SHARPE": "FAIL"}, cutoff)
        valid_out = row("OUT1", "rank(mdl1_x)", "USA", {"LOW_SHARPE": "FAIL"}, cutoff - timedelta(days=5))
        missing_ts = row("NODATE", "rank(mdl1_x)", "USA", {"LOW_SHARPE": "FAIL"}, cutoff)
        missing_ts["recorded_at"] = None
        bad_ts = row("BADDATE", "rank(mdl1_x)", "USA", {"LOW_SHARPE": "FAIL"}, cutoff)
        bad_ts["recorded_at"] = "not-a-date"
        bad_ts["checks_observed_at"] = "not-a-date"
        unchecked_nodate = row("NOCHECK", "rank(mdl1_x)", "USA", {}, cutoff)
        unchecked_nodate["recorded_at"] = None

        path = self.write([valid_in, valid_out, missing_ts, bad_ts, unchecked_nodate])
        fallback = brief_memory.failure_funnel(path, cutoff, until=until)
        with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
            self.assertIsNotNone(index)
            projected = brief_memory.failure_funnel(path, cutoff, until=until, index=index)
        for item in projected["killed_by"]:
            for ev in item["evidence"]:
                ev.pop("byte_offset", None)
                ev.pop("byte_length", None)
        self.assertEqual(projected, fallback)
        self.assertEqual(projected["undated_check_rows"], 2)
        self.assertEqual(projected["arms_with_checks"], 1)

    def test_catalog_add_modify_and_remove_invalidates_coverage_rollup(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        cache = directory / "fields.json"
        path = self.write([
            {**row("A1", "rank(mean_a)", "USA", {}), "settings": {"region": "USA", "universe": "TOP3000", "delay": 1}},
            {**row("A2", "rank(mean_b)", "KOR", {}), "settings": {"region": "KOR", "universe": "TOP3000", "delay": 1}},
        ])

        self.catalog.return_value = ()
        with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
            cov0 = brief_memory.coverage(path, index=index)
        self.assertEqual(cov0, brief_memory.coverage(path))
        self.assertEqual(cov0["arms_with_dataset"], 0)

        records_v1 = [
            {"id": "mean_a", "dataset": {"id": "ds_v1"}, "region": "USA", "universe": "TOP3000", "delay": 1},
        ]
        cache.write_text(json.dumps(records_v1), encoding="utf-8")
        self.catalog.return_value = [(cache, True)]
        with mock.patch.object(ml, "read_cached_field_snapshot", return_value=(records_v1, {})):
            with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
                cov1 = brief_memory.coverage(path, index=index)
            fb1 = brief_memory.coverage(path)
        self.assertEqual(cov1, fb1)
        self.assertEqual(cov1["arms_with_dataset"], 1)
        self.assertIn("ds_v1", cov1["families"])

        records_v2 = [
            {"id": "mean_a", "dataset": {"id": "ds_v2"}, "region": "USA", "universe": "TOP3000", "delay": 1},
            {"id": "mean_b", "dataset": {"id": "ds_kor"}, "region": "KOR", "universe": "TOP3000", "delay": 1},
        ]
        cache.write_text(json.dumps(records_v2), encoding="utf-8")
        with mock.patch.object(ml, "read_cached_field_snapshot", return_value=(records_v2, {})):
            with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
                cov2 = brief_memory.coverage(path, index=index)
            fb2 = brief_memory.coverage(path)
        self.assertEqual(cov2, fb2)
        self.assertEqual(cov2["arms_with_dataset"], 2)
        self.assertNotIn("ds_v1", cov2["families"])
        self.assertIn("ds_v2", cov2["families"])
        self.assertIn("ds_kor", cov2["families"])

        cache.unlink()
        self.catalog.return_value = ()
        with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
            cov3 = brief_memory.coverage(path, index=index)
        self.assertEqual(cov3, brief_memory.coverage(path))
        self.assertEqual(cov3["arms_with_dataset"], 0)
        self.assertEqual(cov3["families"], ["mean"])

    def test_unprepared_stale_and_missing_catalog_table_fall_back_safely_with_parity(self):
        cutoff = datetime(2026, 12, 1, tzinfo=UTC)
        until = cutoff + timedelta(days=1)
        path = self.write([
            row("A1", "rank(mdl1_a)", "USA", {"LOW_SHARPE": "FAIL"}, cutoff),
            row("A2", "rank(fnd2_b)", "KOR", {"LOW_FITNESS": "PASS"}, until),
        ])

        def strip_offsets(funnel):
            cleaned = json.loads(json.dumps(funnel))
            for item in cleaned["killed_by"]:
                for ev in item["evidence"]:
                    ev.pop("byte_offset", None)
                    ev.pop("byte_length", None)
            return cleaned

        # 1. Brand-new index opened WITHOUT brief_memory.prepare.
        with alpha_registry.indexed_registry(path) as index:
            self.assertIsNotNone(index)
            ff_unprep = brief_memory.failure_funnel(path, cutoff, until=until, index=index)
            cov_unprep = brief_memory.coverage(path, index=index)
        self.assertEqual(strip_offsets(ff_unprep), brief_memory.failure_funnel(path, cutoff, until=until))
        self.assertEqual(cov_unprep, brief_memory.coverage(path))

        # 2. Prepare once, then drop registry_probe_catalog while cursor matches -> coverage falls back cleanly.
        with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
            self.assertIsNotNone(index)
            with index.connection:
                index.connection.execute("DROP TABLE registry_probe_catalog")
            cov_missing_cat = brief_memory.coverage(path, index=index)
        self.assertEqual(cov_missing_cat, brief_memory.coverage(path))

        # 3. Re-prepare recovers missing tables; appending without prepare (stale cursor) falls back cleanly.
        with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
            self.assertIsNotNone(index)
            with index.connection:
                index.connection.execute("DROP TABLE registry_brief_coverage_regions")
        with alpha_registry.indexed_registry(path, prepare=brief_memory.prepare) as index:
            self.assertIsNotNone(index)
            self.assertEqual(brief_memory.coverage(path, index=index), brief_memory.coverage(path))

        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row("A3", "rank(pv3_c)", "EUR", {"LOW_TURNOVER": "FAIL"}, until)) + "\n")
        with alpha_registry.indexed_registry(path) as index:
            self.assertIsNotNone(index)
            ff_stale = brief_memory.failure_funnel(path, cutoff, until=until, index=index)
            cov_stale = brief_memory.coverage(path, index=index)
        self.assertEqual(strip_offsets(ff_stale), brief_memory.failure_funnel(path, cutoff, until=until))
        self.assertEqual(cov_stale, brief_memory.coverage(path))
        self.assertEqual(ff_stale["arms_with_checks"], 3)
        self.assertIn("EUR", cov_stale["by_region"])


if __name__ == "__main__":
    unittest.main()
