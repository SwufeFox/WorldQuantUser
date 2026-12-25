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
import workspace_db
from research_app import buffer_cmd


def _replay_shelf_state(events):
    state = {}
    for event in events:
        workspace_db.apply_shelf_event(state, event)
    return state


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


class ShelfSyncBatchTests(unittest.TestCase):
    """`cmd_shelf_sync` batches SQLite WAL shelf writes into one atomic transaction."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp = temporary.name
        patcher = mock.patch.dict(os.environ, {"BRAIN_RESEARCH_DIR": self.tmp})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.shelf = os.path.join(self.tmp, "submit-buffer.jsonl")

    def _args(self, **overrides):
        base = dict(buffer=self.shelf, registry=os.path.join(self.tmp, "ledger.jsonl"))
        base.update(overrides)
        return argparse.Namespace(**base)

    def _shelve(self, *alpha_ids):
        for alpha_id in alpha_ids:
            buffer_cmd._append(self.shelf, {
                "event": "shelved",
                "alpha_id": alpha_id,
                "status": "UNSUBMITTED",
                "eligible": True,
                "at": "2026-11-01T00:00:00Z",
            })

    def test_multi_alpha_sync_performs_single_sqlite_transaction(self):
        import workspace_db

        self._shelve("ALPHA1", "ALPHA2", "ALPHA3", "ALPHA4")
        payloads = {
            "ALPHA1": {"id": "ALPHA1", "status": "ACTIVE", "dateSubmitted": "2026-11-02T00:00:00Z"},
            "ALPHA2": {"id": "ALPHA2", "status": "UNSUBMITTED"},
            "ALPHA3": {"id": "ALPHA3", "status": "ACTIVE"},
            "ALPHA4": {"id": "ALPHA4", "status": "UNSUBMITTED"},
        }
        with mock.patch.object(buffer_cmd, "with_session", lambda _a, work: work(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=lambda _s, aid: payloads[aid]), \
                mock.patch.object(workspace_db, "immediate_tx", wraps=workspace_db.immediate_tx) as tx_spy:
            result = buffer_cmd.cmd_shelf_sync(self._args(), None)

        self.assertTrue(result["complete"])
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["updated"], 4)
        self.assertEqual(tx_spy.call_count, 1)
        state = _replay_shelf_state(workspace_db.list_shelf_events(self.shelf))
        self.assertEqual(state["ALPHA1"]["state"], "consumed")
        self.assertEqual(state["ALPHA1"]["status"], "SUBMITTED")
        self.assertEqual(state["ALPHA2"]["platform_status"], "UNSUBMITTED")
        self.assertEqual(state["ALPHA3"]["state"], "consumed")
        self.assertEqual(state["ALPHA4"]["platform_status"], "UNSUBMITTED")

    def test_noop_sync_writes_zero_sqlite_rows(self):
        import workspace_db

        self._shelve("ALPHA1", "ALPHA2", "ALPHA3")
        payloads = {
            "ALPHA1": {"id": "ALPHA1", "status": "ACTIVE"},
            "ALPHA2": {"id": "ALPHA2", "status": "UNSUBMITTED"},
            "ALPHA3": {"id": "ALPHA3", "status": "UNSUBMITTED"},
        }
        with mock.patch.object(buffer_cmd, "with_session", lambda _a, work: work(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=lambda _s, aid: payloads[aid]):
            first = buffer_cmd.cmd_shelf_sync(self._args(), None)
        self.assertEqual(first["updated"], 3)
        events_before = workspace_db.list_shelf_events(self.shelf)

        with workspace_db.connect(self.tmp, create=False) as conn:
            ver_before = conn.execute("PRAGMA data_version").fetchone()[0]

        with mock.patch.object(buffer_cmd, "with_session", lambda _a, work: work(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=lambda _s, aid: payloads[aid]):
            second = buffer_cmd.cmd_shelf_sync(self._args(), None)

        self.assertTrue(second["complete"])
        self.assertEqual(second["updated"], 0)
        self.assertEqual(workspace_db.list_shelf_events(self.shelf), events_before)
        with workspace_db.connect(self.tmp, create=False) as conn:
            self.assertEqual(conn.execute("PRAGMA data_version").fetchone()[0], ver_before)

    def test_mixed_changed_and_unchanged_alphas(self):
        import workspace_db

        self._shelve("ALPHA1", "ALPHA2", "ALPHA3")
        initial = {
            "ALPHA1": {"id": "ALPHA1", "status": "UNSUBMITTED"},
            "ALPHA2": {"id": "ALPHA2", "status": "UNSUBMITTED"},
            "ALPHA3": {"id": "ALPHA3", "status": "UNSUBMITTED"},
        }
        with mock.patch.object(buffer_cmd, "with_session", lambda _a, work: work(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=lambda _s, aid: initial[aid]):
            buffer_cmd.cmd_shelf_sync(self._args(), None)

        updated_payloads = {
            "ALPHA1": {"id": "ALPHA1", "status": "ACTIVE"},
            "ALPHA2": {"id": "ALPHA2", "status": "UNSUBMITTED"},
            "ALPHA3": {"id": "ALPHA3", "status": "ACTIVE"},
        }
        with mock.patch.object(buffer_cmd, "with_session", lambda _a, work: work(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=lambda _s, aid: updated_payloads[aid]), \
                mock.patch.object(workspace_db, "immediate_tx", wraps=workspace_db.immediate_tx) as tx_spy:
            result = buffer_cmd.cmd_shelf_sync(self._args(), None)

        self.assertTrue(result["complete"])
        self.assertEqual(result["updated"], 2)
        self.assertEqual(tx_spy.call_count, 1)
        by_id = {row["alpha_id"]: row for row in result["rows"]}
        self.assertTrue(by_id["ALPHA1"]["updated"])
        self.assertFalse(by_id["ALPHA2"]["updated"])
        self.assertTrue(by_id["ALPHA3"]["updated"])

    def test_partial_fetch_errors_preserve_valid_batch_updates(self):
        import workspace_db

        self._shelve("ALPHA1", "ALPHA2", "ALPHA3")
        buffer_cmd._record_platform_status(self.shelf, "ALPHA3", {"id": "ALPHA3", "status": "UNSUBMITTED"})

        def fake_fetch(_session, alpha_id):
            if alpha_id == "ALPHA2":
                raise ml.BrainError("temporary platform error")
            if alpha_id == "ALPHA1":
                return {"id": "ALPHA1", "status": "ACTIVE"}
            return {"id": "ALPHA3", "status": "UNSUBMITTED"}

        with mock.patch.object(buffer_cmd, "with_session", lambda _a, work: work(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_fetch), \
                mock.patch.object(workspace_db, "immediate_tx", wraps=workspace_db.immediate_tx) as tx_spy:
            result = buffer_cmd.cmd_shelf_sync(self._args(), None)

        self.assertFalse(result["complete"])
        self.assertEqual(result["updated"], 1)
        self.assertEqual(tx_spy.call_count, 1)
        by_id = {row["alpha_id"]: row for row in result["rows"]}
        self.assertTrue(by_id["ALPHA1"]["updated"])
        self.assertIn("error", by_id["ALPHA2"])
        self.assertFalse(by_id["ALPHA3"]["updated"])
        state = _replay_shelf_state(workspace_db.list_shelf_events(self.shelf))
        self.assertEqual(state["ALPHA1"]["state"], "consumed")

    def test_batch_write_error_marks_pending_rows_and_leaves_store_untouched(self):
        import sqlite3
        import workspace_db

        self._shelve("ALPHA1", "ALPHA2")
        before = workspace_db.list_shelf_events(self.shelf)
        payloads = {
            "ALPHA1": {"id": "ALPHA1", "status": "ACTIVE"},
            "ALPHA2": {"id": "ALPHA2", "status": "ACTIVE"},
        }
        with mock.patch.object(buffer_cmd, "with_session", lambda _a, work: work(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=lambda _s, aid: payloads[aid]), \
                mock.patch.object(workspace_db, "append_shelf_events", side_effect=sqlite3.OperationalError("database is locked")):
            result = buffer_cmd.cmd_shelf_sync(self._args(), None)

        self.assertFalse(result["complete"])
        self.assertEqual(result["updated"], 0)
        self.assertEqual(len(result["rows"]), 2)
        for row in result["rows"]:
            self.assertIn("error", row)
            self.assertIn("database is locked", row["error"]["message"])
        self.assertEqual(workspace_db.list_shelf_events(self.shelf), before)

    def test_legacy_jsonl_auto_imports_once_and_preserves_history(self):
        with open(self.shelf, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "event": "shelved", "alpha_id": "LEG1", "status": "UNSUBMITTED",
                "eligible": True, "at": "2026-11-01T00:00:00Z",
            }) + "\n")
        self.assertEqual([row["alpha_id"] for row in buffer_cmd.open_shelf(self.shelf)], ["LEG1"])
        self.assertTrue(buffer_cmd._append(self.shelf, {
            "event": "consumed", "alpha_id": "LEG1", "at": "2026-11-02T00:00:00Z",
        }))
        self.assertEqual(buffer_cmd.open_shelf(self.shelf), [])
        events = workspace_db.list_shelf_events(self.shelf)
        self.assertEqual([ev["event"] for ev in events], ["shelved", "consumed"])

    def test_append_batch_matches_sequential_append_event_ids_and_state(self):
        seq_path = os.path.join(self.tmp, "seq.jsonl")
        batch_path = os.path.join(self.tmp, "batch.jsonl")
        seed_events = [
            {"event": "shelved", "alpha_id": "A1", "status": "UNSUBMITTED", "eligible": True, "at": "2026-11-01T00:00:00Z"},
            {"event": "shelved", "alpha_id": "A2", "status": "UNSUBMITTED", "eligible": True, "at": "2026-11-01T00:00:01Z"},
        ]
        for ev in seed_events:
            buffer_cmd._append(seq_path, ev)
            buffer_cmd._append(batch_path, ev)

        batch_events = [
            {"event": "status_synced", "alpha_id": "A1", "platform_status": "UNSUBMITTED", "status": "UNSUBMITTED", "self_correlation": 0.41, "at": "2026-11-02T00:00:00Z"},
            {"event": "status_synced", "alpha_id": "A1", "platform_status": "UNSUBMITTED", "status": "UNSUBMITTED", "self_correlation": 0.41, "at": "2026-11-02T00:00:01Z"},
            {"event": "status_synced", "alpha_id": "A1", "platform_status": "ACTIVE", "status": "SUBMITTED", "date_submitted": "2026-11-02T00:00:02Z", "at": "2026-11-02T00:00:02Z"},
            {"event": "consumed", "alpha_id": "A1", "at": "2026-11-02T00:00:03Z", "selection_id": "sel-1"},
            {"event": "dropped", "alpha_id": "A2", "at": "2026-11-02T00:00:04Z", "note": "redundant"},
            {"event": "dropped", "alpha_id": "A2", "at": "2026-11-02T00:00:05Z", "note": "redundant"},
            {"event": "shelved", "alpha_id": "A3", "status": "UNSUBMITTED", "eligible": True, "at": "2026-11-02T00:00:06Z"},
            {"event": "shelved", "alpha_id": "A3", "status": "UNSUBMITTED", "eligible": True, "at": "2026-11-02T00:00:07Z"},
        ]

        seq_results = [buffer_cmd._append(seq_path, ev) for ev in batch_events]
        batch_results = buffer_cmd._append_batch(batch_path, batch_events)

        self.assertEqual(batch_results, seq_results)
        self.assertEqual(batch_results, [True, False, True, False, True, False, True, False])
        seq_rows = workspace_db.list_shelf_events(seq_path)
        batch_rows = workspace_db.list_shelf_events(batch_path)
        self.assertEqual(batch_rows, seq_rows)
        self.assertEqual(_replay_shelf_state(batch_rows), _replay_shelf_state(seq_rows))

