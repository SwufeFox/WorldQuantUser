"""Offline contracts for durable submission and independently repairable effects."""

import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

import alpha_registry
import cache_store
import machine_lib as ml
from brain_core import alphas as core_alphas, auth as core_auth
from research_app import alphas, buffer_cmd, selection
from research_app.runtime import CliError

SEED_DESCRIPTION = (
    "Idea:\n- Higher quality firms should earn higher subsequent returns.\n\n"
    "Rationale for data used:\n- assets: total reported corporate assets.\n\n"
    "Rationale for operators used:\n- rank: compares firms cross-sectionally."
)


def platform_alpha(alpha_id="CANDIDATE", status="COMPLETE"):
    return {"id": alpha_id, "status": status, "name": "Synthetic candidate",
            "category": "QUALITY",
            "regular": {"code": "rank(close)", "description": SEED_DESCRIPTION},
            "is": {"sharpe": 2.0, "fitness": 1.3, "turnover": 0.2, "margin": 0.001,
                   "checks": [{"name": "SELF_CORRELATION", "result": "PASS", "value": 0.2}]},
            "train": {"sharpe": 2.0, "margin": 0.001, "turnover": 0.2},
            "test": {"sharpe": 1.0},
            "dateSubmitted": "2026-01-02T03:04:05Z" if status == "ACTIVE" else None}


def complete_checks():
    checks = {"SELF_CORRELATION": {"result": "PASS", "value": 0.2},
              "PROD_CORRELATION": {"result": "PASS", "value": 0.3},
              "REGULAR_SUBMISSION": {"result": "PASS"}, "DATA_DIVERSITY": {"result": "PASS"}}
    return {"complete": True, "checks": checks, "self_correlation": checks["SELF_CORRELATION"]}


def complete_pnl(_session, _alpha_id, **kwargs):
    kwargs["report"].update(complete=True, source="fresh", pages=1)
    return {"2025-01-01": 1.0, "2025-01-02": 2.0}


class SubmissionWorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        patcher = mock.patch.dict(os.environ, {"BRAIN_RESEARCH_DIR": temporary.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        for module in (alphas, buffer_cmd):
            patcher = mock.patch.object(module, "with_session", lambda args, work: work(object()))
            patcher.start()
            self.addCleanup(patcher.stop)
        for name, replacement in (("agent_submit_allowed", True), ("fetch_alpha_checks", complete_checks())):
            patcher = mock.patch.object(ml, name, return_value=replacement)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.registry = str(self.root / "ledger.jsonl")
        self.shelf = str(self.root / "shelf.jsonl")
        self.manifest_path = self.root / "selection.json"
        for aid in ("CANDIDATE", "OTHER"):
            buffer_cmd._write_seed(buffer_cmd.seeds_path(),
                                   {"alpha_id": aid, "name": "seed " + aid,
                                    "category": "FUNDAMENTAL", "tags": ["test"],
                                    "description": SEED_DESCRIPTION})
        self.manifest = selection.freeze(self.manifest_path, source="triage",
                                         rows=[{"alpha_id": "CANDIDATE"}, {"alpha_id": "OTHER"}])

    def args(self, **overrides):
        values = {"alpha_id": "CANDIDATE", "registry": self.registry,
                  "name": "seed CANDIDATE", "category": "FUNDAMENTAL", "tags": ["test"],
                  "description": SEED_DESCRIPTION, "seeds": str(buffer_cmd.seeds_path()),
                  "buffer": self.shelf, "selection": str(self.manifest_path),
                  "yes": True, "max_wait": 0, "force": False, "note": None, "cost_bps": [5]}
        values.update(overrides)
        return argparse.Namespace(**values)

    def workflow(self, args, _sink):
        return alphas.with_session(args, lambda session: alphas.submit_workflow(session, args))

    def shelve(self, alpha_id="CANDIDATE"):
        buffer_cmd._append(self.shelf, {"event": "shelved", "alpha_id": alpha_id,
                                        "at": "2026-01-01", "eligible": True})

    def files(self):
        return {str(path.relative_to(self.root)): path.read_bytes()
                for path in self.root.rglob("*") if path.is_file()}

    def test_quick_mode_blocks_both_entrypoints_before_confirmation(self):
        self.shelve()
        quick = {**platform_alpha(), "settings": {"simulationMode": "QUICK"}}
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=quick), \
                mock.patch.object(ml, "fetch_alpha_checks") as checks, \
                mock.patch.object(ml, "submit_alpha") as post:
            for command in (self.workflow,):
                for yes in (False, True):
                    with self.subTest(command=command.__name__, yes=yes):
                        with self.assertRaises(CliError) as caught:
                            command(self.args(yes=yes, force=True), None)
                        self.assertEqual(caught.exception.code, "INVALID_INPUT")
                        self.assertIn("Full Mode", caught.exception.hint)
        checks.assert_not_called()
        post.assert_not_called()
        self.assertFalse(alphas._submission_path("CANDIDATE").exists())

    def test_mode_omitted_from_platform_uses_exact_saved_quick_evidence(self):
        alpha_registry.record_entry(alpha_registry.build_entry({
            "alpha_id": "CANDIDATE", "expression": "rank(close)",
            "settings": {"simulationMode": "QUICK"}}), path=self.registry)
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha()), \
                mock.patch.object(ml, "submit_alpha") as post:
            with self.assertRaises(CliError) as caught:
                self.workflow(self.args(), None)
        self.assertIn("Quick Mode", caught.exception.message)
        post.assert_not_called()

        full_mode = {**platform_alpha(), "settings": {"simulationMode": "FULL"}}
        with mock.patch.object(ml, "fetch_alpha_metrics", side_effect=[platform_alpha("OTHER"), full_mode]), \
                mock.patch.object(ml, "fetch_alpha_checks", return_value=complete_checks()) as precheck, \
                mock.patch.object(ml, "submit_alpha") as post:
            self.workflow(self.args(alpha_id="OTHER", yes=False), None)
            self.workflow(self.args(yes=False), None)
            self.assertEqual(precheck.call_count, 2)
            post.assert_not_called()

    def test_quick_mode_found_on_final_read_records_no_post(self):
        session = mock.Mock()
        legacy = platform_alpha()
        quick = {**legacy, "settings": {"simulationMode": "QUICK"}}
        metrics = mock.Mock(side_effect=[legacy, quick, quick])
        with mock.patch.object(alphas, "with_session", lambda args, work: work(session)), \
                mock.patch.object(core_auth, "agent_submit_allowed", return_value=True), \
                mock.patch.object(ml, "fetch_alpha_metrics", metrics), \
                mock.patch.object(core_alphas, "fetch_alpha_metrics", metrics):
            result = self.workflow(self.args(), None)
        session.post.assert_not_called()
        self.assertFalse(result["post_attempted"])
        self.assertEqual(result["submission"], "NOT_SENT")
        journal, error = cache_store.load_json(alphas._submission_path("CANDIDATE"))
        self.assertIsNone(error)
        self.assertEqual(journal["state"], "NOT_SENT")

    def test_both_entrypoints_reconcile_same_facts_without_record_flag(self):
        records = []
        for command, alpha_id in ((self.workflow, "CANDIDATE"),
                                  (self.workflow, "OTHER")):
            self.shelve(alpha_id)
            state = {"active": False}

            def fetch(_session, requested, _state=state):
                return platform_alpha(requested, "ACTIVE" if _state["active"] else "COMPLETE")

            def submit(_session, requested, _state=state, **kwargs):
                journal, error = cache_store.load_json(alphas._submission_path(requested))
                self.assertIsNone(error)
                self.assertEqual(journal["state"], "INTENT")
                self.assertTrue(kwargs["confirm"])
                _state["active"] = True
                return {"submitted": True, "submission": "CONFIRMED", "status": "ACTIVE",
                        "date_submitted": "2026-01-02T03:04:05Z"}

            with mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fetch), \
                    mock.patch.object(ml, "fetch_alpha_checks", return_value=complete_checks()), \
                    mock.patch.object(ml, "submit_alpha", side_effect=submit) as post, \
                    mock.patch.object(ml, "fetch_daily_pnl", side_effect=complete_pnl):
                args = self.args(alpha_id=alpha_id)
                result = command(args, None)
            post.assert_called_once()
            self.assertTrue(result["reconciled"])
            self.assertTrue(result["reconciliation"]["shelf"]["consumed"])
            self.assertTrue(result["reconciliation"]["pnl"]["complete"])
            records.append(next(row for row in alpha_registry.load_entries(self.registry)
                                if row["alpha_id"] == alpha_id))
        for key in ("status", "metrics", "extra", "source", "expression"):
            self.assertEqual(records[0][key], records[1][key])
        self.assertEqual(records[0]["extra"]["dateSubmitted"], "2026-01-02T03:04:05Z")
        self.assertEqual(records[0]["extra"]["selection_id"], self.manifest["selection_id"])

    def test_ambiguous_transport_is_read_back_and_never_reposted(self):
        def timeout_after_post_boundary(_session, _alpha_id, **kwargs):
            kwargs["on_event"]({"event": "submit_posting"})
            raise requests.Timeout("unknown delivery")

        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha()) as reads, \
                mock.patch.object(ml, "submit_alpha", side_effect=timeout_after_post_boundary) as post:
            first = self.workflow(self.args(), None)
            second = self.workflow(self.args(selection=None), None)
        self.assertEqual(first["submission"], "UNKNOWN")
        self.assertEqual(second["submission"], "UNKNOWN")
        self.assertFalse(second["post_attempted"])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(reads.call_count, 3)

    def test_new_attempt_requires_valid_seed_in_read_only_and_write_modes(self):
        path = buffer_cmd.seeds_path()
        path.write_text(json.dumps({"alpha_id": "CANDIDATE"}) + "\n", encoding="utf-8")
        for yes in (False, True):
            with self.subTest(yes=yes), \
                    mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha()), \
                    mock.patch.object(ml, "submit_alpha") as post:
                with self.assertRaises(CliError) as caught:
                    self.workflow(self.args(yes=yes), None)
                self.assertIn("stored seed missing", caught.exception.message)
                post.assert_not_called()

    def test_new_attempt_requires_alpha_describe_to_match_the_seed_description(self):
        current = platform_alpha()
        current["regular"]["description"] = "Idea:\n- Different platform description."
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=current), \
                mock.patch.object(ml, "submit_alpha") as post:
            with self.assertRaises(CliError) as caught:
                self.workflow(self.args(yes=False), None)
        self.assertIn("alpha describe", caught.exception.hint)
        post.assert_not_called()

    def test_pending_and_confirmed_attempts_do_not_depend_on_seed_store_health(self):
        buffer_cmd.seeds_path().write_text("broken seed JSON\n", encoding="utf-8")
        path = alphas._submission_path("CANDIDATE")
        cache_store.write_json_atomic(path, {"alpha_id": "CANDIDATE", "state": "UNKNOWN"})
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha()), \
                mock.patch.object(ml, "submit_alpha") as post:
            unknown = self.workflow(self.args(yes=False, selection=None), None)
        self.assertEqual(unknown["submission"], "UNKNOWN")
        post.assert_not_called()
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha(status="ACTIVE")), \
                mock.patch.object(alphas, "_reconcile_submission", return_value={}), \
                mock.patch.object(ml, "submit_alpha") as post:
            confirmed = self.workflow(self.args(selection=None), None)
        self.assertTrue(confirmed["submitted"])
        post.assert_not_called()

    def test_custom_seed_store_is_used_and_wrong_request_seed_is_rejected(self):
        path = self.root / "custom-seeds.jsonl"
        seed = {"alpha_id": "CANDIDATE", "name": "Seed", "category": "FUNDAMENTAL",
                "tags": ["quality"], "description": SEED_DESCRIPTION,
                "expression": "rank(close)", "settings": {"region": "USA"}}
        buffer_cmd._write_seed(path, seed)
        current = {**platform_alpha(), "settings": {"region": "USA"}}
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=current), \
                mock.patch.object(ml, "fetch_alpha_checks", return_value=complete_checks()) as precheck:
            result = self.workflow(self.args(yes=False, seeds=str(path)), None)
        self.assertEqual(result["submission"], "NOT_SENT")
        precheck.assert_called_once()
        for changes in ({"expression": "rank(open)"}, {"settings": {"region": "EUR"}}):
            buffer_cmd._write_seed(path, {**seed, **changes})
            with self.subTest(changes=changes), \
                    mock.patch.object(ml, "fetch_alpha_metrics", return_value=current), \
                    mock.patch.object(ml, "submit_alpha") as post:
                with self.assertRaises(CliError):
                    self.workflow(self.args(yes=False, seeds=str(path)), None)
                post.assert_not_called()

    def test_pre_post_metrics_failure_is_not_sent_and_does_not_poison_the_journal(self):
        session = mock.Mock()
        metrics = mock.Mock(side_effect=[
            platform_alpha(), ml.ServiceError("pre-POST GET unavailable"), platform_alpha(),
        ])
        with mock.patch.object(alphas, "with_session", lambda args, work: work(session)), \
                mock.patch.object(core_auth, "agent_submit_allowed", return_value=True), \
                mock.patch.object(ml, "fetch_alpha_metrics", metrics), \
                mock.patch.object(core_alphas, "fetch_alpha_metrics", metrics):
            result = self.workflow(self.args(), None)
        session.post.assert_not_called()
        self.assertEqual(result["submission"], "NOT_SENT")
        self.assertFalse(result["post_attempted"])
        journal, _ = cache_store.load_json(alphas._submission_path("CANDIDATE"))
        self.assertEqual(journal["state"], "NOT_SENT")
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha()), \
                mock.patch.object(ml, "fetch_alpha_checks", return_value=complete_checks()) as check:
            precheck = self.workflow(self.args(yes=False, selection=None), None)
        check.assert_called_once()
        self.assertEqual(precheck["submission"], "NOT_SENT")
        self.assertNotIn("submission_recovery", precheck)

    def test_actual_post_boundary_is_durable_before_transport_and_unsubmitted_does_not_clear_it(self):
        session = mock.Mock()

        def interrupted(*_args, **_kwargs):
            journal, _ = cache_store.load_json(alphas._submission_path("CANDIDATE"))
            self.assertEqual(journal["post_phase"], "STARTED")
            self.assertEqual(journal["state"], "INTENT")
            raise requests.Timeout("response lost after POST started")

        session.post.side_effect = interrupted
        unsubmitted = platform_alpha(status="UNSUBMITTED")
        with mock.patch.object(alphas, "with_session", lambda args, work: work(session)), \
                mock.patch.object(core_auth, "agent_submit_allowed", return_value=True), \
                mock.patch.object(ml, "fetch_alpha_metrics", return_value=unsubmitted), \
                mock.patch.object(core_alphas, "fetch_alpha_metrics", return_value=unsubmitted):
            first = self.workflow(self.args(), None)
            second = self.workflow(self.args(selection=None), None)
        self.assertEqual(first["submission"], "UNKNOWN")
        self.assertTrue(first["post_attempted"])
        self.assertEqual(second["submission"], "UNKNOWN")
        self.assertFalse(second["post_attempted"])
        session.post.assert_called_once()

    def test_interrupted_explicit_preparation_can_be_resolved_without_another_post(self):
        path = alphas._submission_path("CANDIDATE")
        cache_store.write_json_atomic(path, {"alpha_id": "CANDIDATE", "state": "INTENT",
                                            "post_phase": "PREPARING"})
        before = path.read_bytes()
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha()), \
                mock.patch.object(ml, "submit_alpha") as post:
            dry = self.workflow(self.args(yes=False, selection=None), None)
            self.assertEqual(dry["submission"], "INTENT")
            self.assertEqual(path.read_bytes(), before)
            result = self.workflow(self.args(selection=None), None)
        self.assertEqual(result["submission"], "NOT_SENT")
        self.assertTrue(result["reconciled"])
        self.assertFalse(result["post_attempted"])
        post.assert_not_called()

    def test_completed_submission_failure_resolves_uncertainty_without_reposting(self):
        path = alphas._submission_path("CANDIDATE")
        cache_store.write_json_atomic(path, {"alpha_id": "CANDIDATE", "state": "UNCERTAIN"})
        before = path.read_bytes()
        session = mock.Mock()
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"id": "CANDIDATE", "is": {"checks": [
            {"name": "LOW_FITNESS", "result": "FAIL", "value": 0.8, "limit": 1.0}]}}).encode()
        session.get.return_value = response
        with mock.patch.object(alphas, "with_session", lambda args, work: work(session)), \
                mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha(status="UNSUBMITTED")):
            dry = self.workflow(self.args(yes=False, selection=None, max_wait=5), None)
            self.assertEqual(dry["submission"], "REJECTED")
            self.assertEqual(path.read_bytes(), before)
            result = self.workflow(self.args(selection=None, max_wait=5), None)
        self.assertEqual(result["submission"], "REJECTED")
        self.assertTrue(result["reconciled"])
        self.assertFalse(result["post_attempted"])
        self.assertEqual(result["failed_checks"], ["LOW_FITNESS"])
        session.post.assert_not_called()
        self.assertEqual(session.get.call_count, 2)
        journal, _ = cache_store.load_json(path)
        self.assertEqual(journal["state"], "REJECTED")

    def test_submission_recovery_requires_ready_identified_failure_evidence(self):
        failed = {"id": "CANDIDATE", "is": {"checks": [{"name": "LOW_FITNESS", "result": "FAIL"}]}}
        cases = [(404, {}, {}, "unknown"), (200, {}, {}, "unknown"),
                 (200, {**failed, "id": "OTHER"}, {}, "unknown"),
                 (200, {**failed, "status": "PENDING"}, {}, "pending"),
                 (200, failed, {"Retry-After": "300"}, "pending"),
                 (200, {"is": {"checks": [{"name": "FITNESS", "result": "ERROR"}]}}, {}, "unknown"),
                 (200, {"is": "invalid"}, {}, "unknown")]
        for code, body, headers, state in cases:
            with self.subTest(code=code, body=body, headers=headers):
                session = mock.Mock()
                response = requests.Response()
                response.status_code, response._content = code, json.dumps(body).encode()
                response.headers.update(headers)
                session.get.return_value = response
                result = ml.read_alpha_submission_status(session, "CANDIDATE", max_wait_seconds=5)
                self.assertEqual(result["state"], state)
                session.post.assert_not_called()

    def test_failed_post_boundary_checkpoint_prevents_transport(self):
        session = mock.Mock()
        write = cache_store.write_json_atomic

        def fail_boundary(path, document, **kwargs):
            if document.get("state") == "INTENT" and document.get("post_phase") == "STARTED":
                raise OSError("submission journal write failed")
            return write(path, document, **kwargs)

        with mock.patch.object(alphas, "with_session", lambda args, work: work(session)), \
                mock.patch.object(core_auth, "agent_submit_allowed", return_value=True), \
                mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha()), \
                mock.patch.object(core_alphas, "fetch_alpha_metrics", return_value=platform_alpha()), \
                mock.patch.object(cache_store, "write_json_atomic", side_effect=fail_boundary):
            result = self.workflow(self.args(), None)
        session.post.assert_not_called()
        self.assertEqual(result["submission"], "NOT_SENT")
        self.assertFalse(result["post_attempted"])

    def test_gateway_timeout_response_keeps_the_journal_unresolved(self):
        session = mock.Mock()
        response = requests.Response()
        response.status_code = 504
        response.headers["Retry-After"] = "1"
        response._content = b"{}"
        session.post.return_value = response
        args = self.args(max_wait=10)
        with mock.patch.object(alphas, "with_session", lambda args, work: work(session)), \
                mock.patch.object(core_auth, "agent_submit_allowed", return_value=True), \
                mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha()), \
                mock.patch.object(core_alphas, "fetch_alpha_metrics", return_value=platform_alpha()):
            first = self.workflow(args, None)
            second = self.workflow(self.args(selection=None), None)
        self.assertEqual(first["submission"], "UNCERTAIN")
        self.assertEqual(first["status_code"], 504)
        self.assertEqual(second["submission"], "UNCERTAIN")
        self.assertFalse(second["post_attempted"])
        session.post.assert_called_once()
        session.get.assert_not_called()

    def test_status_read_failure_does_not_turn_an_accepted_post_into_a_refusal(self):
        session = mock.Mock()
        accepted = requests.Response()
        accepted.status_code = 201
        accepted.headers["Retry-After"] = "1"
        accepted._content = b"{}"
        missing = requests.Response()
        missing.status_code = 404
        missing._content = b"{}"
        session.post.return_value = accepted
        session.get.return_value = missing
        with mock.patch.object(core_auth, "agent_submit_allowed", return_value=True), \
                mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha()), \
                mock.patch.object(core_alphas, "fetch_alpha_metrics", return_value=platform_alpha()), \
                mock.patch.object(ml.time, "sleep"):
            result = ml.submit_alpha(session, "CANDIDATE", confirm=True, max_wait_seconds=10)
        self.assertEqual(result["submission"], "UNCERTAIN")
        self.assertEqual(result["status_code"], 404)
        session.post.assert_called_once()
        session.get.assert_called_once()

    def test_accepted_and_uncertain_are_not_reposted(self):
        quick = {**platform_alpha(), "settings": {"simulationMode": "QUICK"}}
        for state in ("INTENT", "ACCEPTED", "UNCERTAIN"):
            with self.subTest(state=state):
                cache_store.write_json_atomic(alphas._submission_path("CANDIDATE"),
                                              {"alpha_id": "CANDIDATE", "state": state})
                with mock.patch.object(ml, "fetch_alpha_metrics", return_value=quick), \
                        mock.patch.object(ml, "submit_alpha") as post:
                    result = self.workflow(self.args(selection=None), None)
                post.assert_not_called()
                self.assertEqual(result["submission"], state)

    def test_confirmed_local_failure_is_repaired_idempotently_without_post(self):
        self.shelve()
        active = {**platform_alpha(status="ACTIVE"), "settings": {"simulationMode": "QUICK"}}
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=active), \
                mock.patch.object(ml, "submit_alpha") as post, \
                mock.patch.object(ml, "fetch_daily_pnl", side_effect=complete_pnl):
            with mock.patch.object(alpha_registry, "append_batch", side_effect=OSError("disk unavailable")):
                first = self.workflow(self.args(selection=None), None)
            self.assertEqual(first["submission"], "CONFIRMED")
            self.assertIn("repair ledger", first["repair_actions"])
            journal, _ = cache_store.load_json(alphas._submission_path("CANDIDATE"))
            self.assertEqual(journal["state"], "CONFIRMED")
            second = self.workflow(self.args(selection=None), None)
            ledger_bytes = Path(self.registry).read_bytes()
            third = self.workflow(self.args(selection=None), None)
        post.assert_not_called()
        self.assertTrue(second["reconciled"])
        self.assertTrue(third["reconciled"])
        self.assertEqual(Path(self.registry).read_bytes(), ledger_bytes)
        import workspace_db

        self.assertEqual(sum(row["event"] == "status_synced" for row in workspace_db.list_shelf_events(self.shelf)), 1)

    def test_dry_existing_active_never_changes_any_local_file(self):
        self.shelve()
        before = self.files()
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha(status="ACTIVE")), \
                mock.patch.object(ml, "submit_alpha") as post, \
                mock.patch.object(ml, "fetch_daily_pnl") as pnl:
            for command in (self.workflow,):
                result = command(self.args(yes=False, selection=None), None)
                self.assertTrue(result["dry_run"])
                self.assertFalse(result["reconciled"])
        post.assert_not_called()
        pnl.assert_not_called()
        self.assertEqual(before, self.files())

    def test_precheck_and_submission_work_without_a_local_selection_or_seed(self):
        before = self.files()
        with mock.patch.object(ml, "fetch_alpha_metrics", side_effect=[
                platform_alpha(), platform_alpha(), platform_alpha(status="ACTIVE")]), \
                mock.patch.object(ml, "submit_alpha", return_value={"submission": "ACCEPTED"}) as post, \
                mock.patch.object(ml, "fetch_daily_pnl", side_effect=complete_pnl):
            dry = self.workflow(self.args(yes=False, selection=None, seeds=None), None)
            self.assertTrue(dry["checks_complete"])
            post.assert_not_called()
            self.assertEqual(before, self.files())
            result = self.workflow(self.args(selection=None, seeds=None), None)
        post.assert_called_once()
        self.assertTrue(result["submitted"])
        self.assertEqual(result["reconciliation"]["runs"]["matched"], [])
        self.assertEqual(alpha_registry.load_entries(self.registry)[0]["verdict"], "submitted")

    def test_pnl_partial_does_not_erase_remote_success(self):
        def partial(_session, _alpha_id, **kwargs):
            kwargs["report"].update(complete=False, pages=2, reason="page bound")
            return {"2025-01-01": 1.0}
        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha(status="ACTIVE")), \
                mock.patch.object(ml, "fetch_daily_pnl", side_effect=partial):
            result = self.workflow(self.args(selection=None), None)
        self.assertEqual(result["submission"], "CONFIRMED")
        self.assertTrue(result["reconciliation"]["ledger"]["complete"])
        self.assertFalse(result["reconciliation"]["pnl"]["complete"])
        self.assertIn("repair pnl", result["repair_actions"])

    def test_shelf_events_are_idempotent_and_replace_failure_is_atomic(self):
        import sqlite3
        import workspace_db

        event = {"event": "shelved", "alpha_id": "CANDIDATE", "at": "first"}
        self.assertTrue(buffer_cmd._append(self.shelf, event))
        self.assertFalse(buffer_cmd._append(self.shelf, {**event, "at": "later"}))
        before_events = workspace_db.list_shelf_events(self.shelf)
        before_open = buffer_cmd.open_shelf(self.shelf)
        db_dir = Path(self.shelf).parent
        with workspace_db.immediate_tx(db_dir) as conn:
            conn.execute(
                "CREATE TRIGGER fail_shelf_entry_tx BEFORE INSERT ON shelf_entries "
                "BEGIN SELECT RAISE(ABORT, 'write refused'); END"
            )
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                buffer_cmd.consume_submission(self.args())
            self.assertEqual(before_events, workspace_db.list_shelf_events(self.shelf))
            self.assertEqual(before_open, buffer_cmd.open_shelf(self.shelf))
        finally:
            with workspace_db.immediate_tx(db_dir) as conn:
                conn.execute("DROP TRIGGER IF EXISTS fail_shelf_entry_tx")
        self.assertTrue(buffer_cmd.consume_submission(self.args())["consumed"])
        self.assertFalse(buffer_cmd.consume_submission(self.args())["consumed"])
        self.assertEqual(len(workspace_db.list_shelf_events(self.shelf)), 2)


    def test_per_alpha_lock_serializes_two_real_submit_calls(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        first_post = Event()
        second_started = Event()
        state = {"active": False}

        def fetch(_session, alpha_id):
            return platform_alpha(alpha_id, "ACTIVE" if state["active"] else "COMPLETE")

        def submit(_session, alpha_id, **kwargs):
            first_post.set()
            self.assertTrue(second_started.wait(5), "second caller never started")
            state["active"] = True
            return {"submission": "CONFIRMED", "submitted": True, "status": "ACTIVE",
                    "date_submitted": "2026-01-02T03:04:05Z"}

        def second():
            self.assertTrue(first_post.wait(5), "first caller never submitted")
            second_started.set()
            return self.workflow(self.args(), None)

        with mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fetch), \
                mock.patch.object(ml, "submit_alpha", side_effect=submit) as post, \
                mock.patch.object(ml, "fetch_daily_pnl", side_effect=complete_pnl), \
                ThreadPoolExecutor(max_workers=2) as pool:
            one = pool.submit(self.workflow, self.args(), None)
            two = pool.submit(second)
            self.assertTrue(one.result(timeout=10)["submitted"])
            self.assertTrue(two.result(timeout=10)["submitted"])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(len(alpha_registry.load_entries(self.registry)), 1)

    def test_confirmed_journal_failure_still_reports_remote_success(self):
        path = alphas._submission_path("CANDIDATE")
        cache_store.write_json_atomic(path, {"alpha_id": "CANDIDATE", "state": "ACCEPTED"})
        atomic_write = cache_store.write_json_atomic

        def write(target, payload, **kwargs):
            if Path(target) == path:
                raise OSError("journal volume unavailable")
            return atomic_write(target, payload, **kwargs)

        with mock.patch.object(ml, "fetch_alpha_metrics", return_value=platform_alpha(status="ACTIVE")), \
                mock.patch.object(ml, "submit_alpha") as post, \
                mock.patch.object(ml, "fetch_daily_pnl", side_effect=complete_pnl), \
                mock.patch.object(cache_store, "write_json_atomic", side_effect=write):
            result = self.workflow(self.args(selection=None), None)
        post.assert_not_called()
        self.assertEqual(result["submission"], "CONFIRMED")
        self.assertTrue(result["reconciliation"]["ledger"]["complete"])
        self.assertIn("repair submission journal", result["repair_actions"])
        self.assertFalse(result["reconciled"])

    def test_alpha_readiness_reads_sqlite_native_seeds_without_jsonl_file(self):
        """cmd_alpha_readiness must detect near-duplicate descriptions stored only in SQLite workspace.db."""
        seeds_file = self.root / "seeds.jsonl"
        if seeds_file.exists():
            seeds_file.unlink()
        buffer_cmd._write_seed(seeds_file, {
            "alpha_id": "OTHER_ACTIVE",
            "name": "Existing",
            "category": "FUNDAMENTAL",
            "tags": ["quality"],
            "description": SEED_DESCRIPTION,
        })
        # Confirm SQLite-native workspace has NO seeds.jsonl file on disk.
        self.assertFalse(seeds_file.exists())

        alpha_payload = {
            **platform_alpha(alpha_id="CANDIDATE"),
            "regular": {"code": "rank(close)", "description": SEED_DESCRIPTION, "operatorCount": 1},
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
        }
        readiness_args = argparse.Namespace(
            alpha_id="CANDIDATE",
            seeds=None,
            research_dir=str(self.root),
            track=None,
            relogin=False,
            auth_wait=0.0,
            max_429_retries=0,
            auto_draft=False,
            max_wait=1.0,
        )
        with mock.patch.object(alphas, "with_session", lambda _a, fn: fn(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", return_value=alpha_payload), \
                mock.patch.object(ml, "fetch_alpha_checks", return_value=complete_checks()), \
                mock.patch.object(ml, "get_datafield", return_value={"id": "close", "dataset": {"id": "pv1"}}):
            report = alphas.cmd_alpha_readiness(readiness_args, mock.MagicMock())
        desc_review = report["description_review"]
        all_msgs = list(desc_review.get("errors") or []) + list(desc_review.get("warnings") or [])
        self.assertTrue(
            any("similar" in msg.lower() or "duplicate" in msg.lower() or "overlap" in msg.lower() for msg in all_msgs),
            f"expected near-duplicate description check from SQLite seeds, got: {desc_review}",
        )

    def test_alpha_readiness_overlaps_read_only_requests_and_adapts_sink_events(self):
        """Read-only readiness runs metrics+checks concurrently and forwards 1-arg events to 2-arg sink."""
        import threading

        alpha_payload = {
            **platform_alpha(alpha_id="READ1234"),
            "regular": {"code": "rank(close)", "description": SEED_DESCRIPTION, "operatorCount": 1},
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
        }
        barrier = threading.Barrier(2, timeout=5.0)
        sink_events = []

        def sink(kind, payload):
            sink_events.append((kind, payload))

        def fake_metrics(_session, _alpha_id):
            barrier.wait()
            return alpha_payload

        def fake_checks(_session, _alpha_id, *, max_wait_seconds=180.0, on_event=None):
            barrier.wait()
            if on_event is not None:
                on_event({"event": "check_pending", "alpha_id": "READ1234", "retry_after_seconds": 2})
            return complete_checks()

        readiness_args = argparse.Namespace(
            alpha_id="READ1234",
            seeds=None,
            research_dir=str(self.root),
            track=None,
            relogin=False,
            auth_wait=0.0,
            max_429_retries=0,
            auto_draft=False,
            apply_description=False,
            max_wait=1.0,
        )
        with mock.patch.object(alphas, "with_session", lambda _a, fn: fn(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics), \
                mock.patch.object(ml, "fetch_alpha_checks", side_effect=fake_checks), \
                mock.patch.object(ml, "get_datafield", return_value={"id": "close", "dataset": {"id": "pv1"}}):
            report = alphas.cmd_alpha_readiness(readiness_args, sink)
        self.assertEqual(report["alpha_id"], "READ1234")
        self.assertEqual(len(sink_events), 1)
        self.assertEqual(sink_events[0][0], "check_pending")

    def test_alpha_readiness_apply_description_keeps_patch_before_checks_causal_order(self):
        """--apply-description must finish PATCH set_alpha_metadata before starting fetch_alpha_checks."""
        order = []
        alpha_payload = {
            **platform_alpha(alpha_id="APPLY123"),
            "regular": {"code": "rank(close)", "description": "", "operatorCount": 1},
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
        }

        def fake_metrics(_session, _alpha_id):
            order.append("metrics")
            return alpha_payload

        def fake_patch(_session, _alpha_id, *, description=None):
            order.append("patch")
            return {**alpha_payload, "regular": {**alpha_payload["regular"], "description": description}}

        def fake_checks(_session, _alpha_id, *, max_wait_seconds=180.0, on_event=None):
            order.append("checks")
            return complete_checks()

        readiness_args = argparse.Namespace(
            alpha_id="APPLY123",
            seeds=None,
            research_dir=str(self.root),
            track=None,
            relogin=False,
            auth_wait=0.0,
            max_429_retries=0,
            idea="Cross-sectional close price mean reversion for Power Pool validation.",
            rationale="Close price captures daily liquidity-adjusted valuation.",
            operator_rationale="Cross-sectional rank normalizes outliers.",
            apply_description=True,
            max_wait=1.0,
        )
        with mock.patch.object(alphas, "with_session", lambda _a, fn: fn(object())), \
                mock.patch.object(ml, "fetch_alpha_metrics", side_effect=fake_metrics), \
                mock.patch.object(ml, "set_alpha_metadata", side_effect=fake_patch), \
                mock.patch.object(ml, "fetch_alpha_checks", side_effect=fake_checks), \
                mock.patch.object(ml, "get_datafield", return_value={"id": "close", "dataset": {"id": "pv1"}, "description": "Close price"}), \
                mock.patch.object(ml, "fetch_operators", return_value=[{"name": "rank", "description": "Cross-sectional rank"}]):
            report = alphas.cmd_alpha_readiness(readiness_args, None)
        self.assertTrue(report["description_applied"])
        self.assertEqual(order, ["metrics", "patch", "checks"])

    def test_submission_seed_uses_point_lookup_and_list_alphas_paginates_past_100(self):
        """submission_seed performs a point lookup and _list_alphas_paginated crosses the 100-row cap."""
        seeds_file = self.root / "seeds.jsonl"
        buffer_cmd._write_seed(seeds_file, {
            "alpha_id": "POINT123",
            "name": "Point Seed",
            "category": "FUNDAMENTAL",
            "tags": ["quality"],
            "description": SEED_DESCRIPTION,
        })
        args = argparse.Namespace(alpha_id="POINT123", seeds=str(seeds_file), research_dir=str(self.root))
        with mock.patch.object(buffer_cmd, "read_seeds", side_effect=AssertionError("full seed scan")):
            seed = buffer_cmd.submission_seed(args, platform_alpha(alpha_id="POINT123"))
        self.assertEqual(seed["alpha_id"], "POINT123")

        calls = []

        def fake_list(_session, *, limit, status, alpha_type_not="", offset=0):
            calls.append((limit, offset))
            if offset == 0:
                return [{"id": f"A{i}"} for i in range(100)]
            if offset == 100:
                return [{"id": f"A{i}"} for i in range(100, 200)]
            return [{"id": f"A{i}"} for i in range(200, 230)]

        with mock.patch.object(ml, "list_alphas", side_effect=fake_list):
            rows = alphas._list_alphas_paginated(object(), limit=250, status="ACTIVE")
        self.assertEqual(len(rows), 230)
        self.assertEqual(calls, [(100, 0), (100, 100), (50, 200)])


if __name__ == "__main__":
    unittest.main()
