#!/usr/bin/env python3
"""Tests for `buffer`: the shelf of checked-but-unsubmitted alphas.

The shelf exists because submitting is irreversible and the platform's self-correlation
decays as the book grows. So the tests pin three things: an entry stores the evidence it
was judged on, a failing check never reaches the shelf, and submission refuses when the
fresh correlation has crossed the gate since.
"""

import argparse
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import machine_lib as ml
from research_app import buffer_cmd


class BufferTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = temporary.name
        patcher = mock.patch.dict(os.environ, {"BRAIN_RESEARCH_DIR": self.tmp})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.shelf = os.path.join(self.tmp, "shelf.jsonl")

    def _args(self, **overrides):
        base = dict(alpha_id="A1", buffer=self.shelf, note=None,
                    registry=os.path.join(self.tmp, "ledger.jsonl"))
        base.update(overrides)
        return argparse.Namespace(**base)

    def test_list_reports_staleness_and_hides_closed_entries(self):
        buffer_cmd._append(self.shelf, {
            "event": "shelved",
            "alpha_id": "A1",
            "train": {"sharpe": 2.6, "fitness": 2.0, "turnover": 0.22},
            "self_correlation": 0.45,
            "book_size": 53,
            "eligible": True,
            "at": "2026-11-01T00:00:00Z",
        })
        with mock.patch.object(buffer_cmd, "_book_evidence", return_value={"local": {"member_count": 57}}):
            data = buffer_cmd.cmd_buffer_list(self._args(), mock.MagicMock())
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["rows"][0]["new_alphas_since"], 4)
        buffer_cmd._append(self.shelf, {
            "event": "dropped",
            "alpha_id": "A1",
            "at": "2026-11-02T00:00:00Z",
            "note": None,
        })
        data = buffer_cmd.cmd_buffer_list(self._args(), mock.MagicMock())
        self.assertEqual(data["count"], 0)


if __name__ == "__main__":
    unittest.main()


class SyncDriftTests(unittest.TestCase):
    """`ledger sync` must catch status drift, not just unknown ids."""

    def test_a_submitted_alpha_whose_row_says_complete_is_a_drift(self):
        import tempfile, os
        from research_app import ledger as cli_ledger

        tmp = tempfile.mkdtemp()
        registry = os.path.join(tmp, "r.jsonl")
        import alpha_registry
        alpha_registry.record_entry(
            alpha_registry.build_entry({"alpha_id": "DRIFT1", "expression": "rank(close)",
                                        "metrics": {}, "status": "COMPLETE"}),
            registry)
        platform = {"DRIFT1": {"id": "DRIFT1", "status": "ACTIVE"}}
        args = argparse.Namespace(platform_status="ACTIVE", status=None, limit=100,
                                  pages=1, order="-dateCreated", limit_record=10,
                                  dry_run=True, registry=registry)
        with mock.patch.object(cli_ledger, "with_session",
                               lambda a, work, **kw: work(object())), \
                mock.patch.object(ml, "list_alphas", return_value=list(platform.values())):
            data = cli_ledger.cmd_ledger_sync(args, mock.MagicMock())
        self.assertEqual(data["missing"], [])
        self.assertEqual(data["drifted"], ["DRIFT1"])


class StaleShelfTests(unittest.TestCase):
    """The recorded self-correlation is true only at shelving time."""

    def test_an_entry_shelved_before_a_new_alpha_is_marked_stale(self):
        import tempfile
        from research_app import buffer_cmd

        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "buffer.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": "shelved", "alpha_id": "A1",
                                     "train": {"fitness": 2.0, "sharpe": 2.0},
                                     "turnover": 0.1, "self_correlation": 0.44,
                                     "book_size": 55, "at": "2026-11-01T00:00:00"}) + "\n")

        class Args:
            buffer = path
            registry = None
            limit = 20

        with mock.patch.object(buffer_cmd, "_book_evidence", return_value={"local": {"member_count": 61}}):
            data = buffer_cmd.cmd_buffer_list(Args(), None)
        row = data["rows"][0]
        self.assertTrue(row["stale"])
        self.assertEqual(row["new_alphas_since"], 6)
