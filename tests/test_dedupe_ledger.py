#!/usr/bin/env python3
"""Tests for batched PnL fetching and duplicate grouping in tools/dedupe_ledger.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import alpha_registry  # noqa: E402
import dedupe_ledger as dl  # noqa: E402
import machine_lib as ml  # noqa: E402
import research_paths  # noqa: E402


class DedupeLedgerTests(unittest.TestCase):
    def test_main_batches_pnl_fetches_and_preserves_duplicate_grouping(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = os.path.join(tmp, "alpha-registry.jsonl")
            entries = [
                {
                    "key": "A1",
                    "alpha_id": "A1",
                    "status": "ACTIVE",
                    "metrics": {"fitness": 1.8},
                    "recorded_at": "2025-01-02T00:00:00Z",
                },
                {
                    "key": "A2",
                    "alpha_id": "A2",
                    "status": "COMPLETE",
                    "metrics": {"fitness": 2.0},
                    "recorded_at": "2025-01-01T00:00:00Z",
                },
                {
                    "key": "A3",
                    "alpha_id": "A3",
                    "status": "COMPLETE",
                    "metrics": {"fitness": 1.6},
                    "recorded_at": "2025-01-01T00:00:00Z",
                },
                {
                    "key": "A4",
                    "alpha_id": "A4",
                    "status": "COMPLETE",
                    "metrics": {"fitness": 1.5},
                    "recorded_at": "2025-01-01T00:00:00Z",
                },
                {
                    "key": "LOW",
                    "alpha_id": "LOW",
                    "status": "COMPLETE",
                    "metrics": {"fitness": 1.0},
                    "recorded_at": "2025-01-01T00:00:00Z",
                },
            ]
            with open(reg, "w", encoding="utf-8") as fh:
                for entry in entries:
                    fh.write(json.dumps(entry) + "\n")

            shared = {f"2024-01-0{d}": float(d) for d in range(1, 7)}
            distinct = {f"2024-01-0{d}": float(-d) for d in range(1, 7)}
            fake_session = object()
            pnl_payload = {
                "A1": shared,
                "A2": dict(shared),
                "A3": distinct,
                "A4": {},
            }

            with mock.patch.object(research_paths, "ensure_dir", return_value=tmp), \
                 mock.patch.object(ml, "load_session", return_value=fake_session), \
                 mock.patch.object(ml, "fetch_daily_pnl", side_effect=AssertionError("unexpected serial fetch")), \
                 mock.patch.object(ml, "fetch_daily_pnls", return_value=pnl_payload) as batch_mock:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = dl.main(["--registry", reg, "--min-overlap", "5"])

            self.assertEqual(rc, 0)
            batch_mock.assert_called_once_with(
                fake_session,
                ["A1", "A2", "A3", "A4"],
                cache_dir=os.path.join(tmp, "pnl"),
                max_wait_seconds=180.0,
            )
            output = buf.getvalue()
            self.assertIn("usable PnL: 3", output)
            self.assertIn("identical-PnL groups: 1", output)
            self.assertIn("A1         (ACTIVE, fitness 1.8) <- A2", output)
            self.assertIn("dry run; pass --write to mark the duplicates", output)

            # Verify --write marks the duplicate in the registry.
            with mock.patch.object(research_paths, "ensure_dir", return_value=tmp), \
                 mock.patch.object(ml, "load_session", return_value=fake_session), \
                 mock.patch.object(ml, "fetch_daily_pnls", return_value=pnl_payload):
                buf_write = io.StringIO()
                with contextlib.redirect_stdout(buf_write):
                    rc_write = dl.main(["--registry", reg, "--min-overlap", "5", "--write"])
            self.assertEqual(rc_write, 0)
            self.assertIn("marked 1 duplicates", buf_write.getvalue())
            loaded = {e["alpha_id"]: e for e in alpha_registry.load_entries(reg)}
            self.assertEqual(loaded["A2"].get("duplicate_of"), "A1")
            self.assertIsNone(loaded["A1"].get("duplicate_of"))

    def test_main_scales_max_wait_seconds_for_large_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            reg = os.path.join(tmp, "alpha-registry.jsonl")
            ids = [f"ALPHA{i:03d}" for i in range(250)]
            with open(reg, "w", encoding="utf-8") as fh:
                for aid in ids:
                    fh.write(json.dumps({
                        "key": aid,
                        "alpha_id": aid,
                        "status": "COMPLETE",
                        "metrics": {"fitness": 1.5},
                        "recorded_at": "2025-01-01T00:00:00Z",
                    }) + "\n")

            fake_session = object()
            with mock.patch.object(research_paths, "ensure_dir", return_value=tmp), \
                 mock.patch.object(ml, "load_session", return_value=fake_session), \
                 mock.patch.object(ml, "fetch_daily_pnls", return_value={}) as batch_mock:
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = dl.main(["--registry", reg])

            self.assertEqual(rc, 0)
            batch_mock.assert_called_once_with(
                fake_session,
                ids,
                cache_dir=os.path.join(tmp, "pnl"),
                max_wait_seconds=500.0,
            )


if __name__ == "__main__":
    unittest.main()
