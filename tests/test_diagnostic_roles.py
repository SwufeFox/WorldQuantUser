"""Offline intent, selection, presentation and scheduling contracts."""

import argparse
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import alpha_registry
import machine_lib as ml
from research_app import alphas, buffer_cmd, exp_compare, exp_probe_recovery, selection
from research_app.runtime import CliError


class DiagnosticRoleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.registry = str(self.root / "registry.jsonl")
        patch = mock.patch.object(alpha_registry, "default_registry_path", return_value=self.registry)
        patch.start()
        self.addCleanup(patch.stop)

    def store(self, role=None):
        entry = alpha_registry.build_entry({"alpha_id": "SYNTHETIC_ROLE", "role": role,
            "expression": "rank(close)", "metrics": {"fitness": 0}, "status": "COMPLETE"})
        return alpha_registry.record_entry(entry, self.registry)[0]

    def test_role_is_explicit_and_survives_rerecord_and_refresh(self):
        self.assertIsNone(alpha_registry.evidence_role({"label": "candidate", "note": "diagnostic only"}))
        self.store("diagnostic")
        refreshed = self.store()
        self.assertEqual(refreshed["role"], "diagnostic")
        self.assertEqual(self.store("candidate")["role"], "diagnostic")
        platform = alphas._platform_entry({"regular": {"code": "rank(close)"}, "is": {"fitness": 0}},
                                         "SYNTHETIC_ROLE", refreshed)
        self.assertEqual(platform["role"], "diagnostic")
        with self.assertRaisesRegex(ValueError, "role"):
            alpha_registry.evidence_role({"role": "control"})

    def test_diagnostic_freeze_and_legacy_manifest_are_guarded(self):
        path = self.root / "selection.json"
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            selection.freeze(path, source="compare", rows=[{"alpha_id": "SYNTHETIC_ROLE", "role": "diagnostic"}])
        manifest = selection.freeze(path, source="compare", rows=[{"alpha_id": "SYNTHETIC_ROLE"}])
        joined = selection.ordered_rows(manifest, [{"alpha_id": "SYNTHETIC_ROLE"}])
        self.assertIsNone(joined[0]["role"])
        self.store("diagnostic")
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            selection.load(path)

    def test_cross_source_diagnostic_cannot_reenter_frozen_order(self):
        manifest = selection.freeze(self.root / "selection.json", source="compare", rows=[
            {"alpha_id": "SYNTHETIC_ROLE", "source_file": "first.json", "role": "candidate"}])
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            selection.ordered_rows(manifest, [
                {"alpha_id": "SYNTHETIC_ROLE", "source_file": "first.json", "role": "candidate"},
                {"alpha_id": "SYNTHETIC_ROLE", "source_file": "other.json", "role": "diagnostic"}])

    def test_selection_rechecks_indexed_ledger_roles_for_legacy_keys(self):
        path = self.root / "selection.json"
        alternate = self.root / "alternate.jsonl"
        rows = [{"alpha_id": "SYNTHETIC_ROLE"}]
        selection.freeze(path, source="compare", rows=rows,
                         inputs={"registry_path": str(alternate)})
        alternate.write_text(
            json.dumps({"key": "legacy-observation", "alpha_id": "SYNTHETIC_ROLE",
                        "role": "diagnostic"}) + "\n", encoding="utf-8")

        with mock.patch.object(alpha_registry, "load_entries",
                               side_effect=AssertionError("unexpected full scan")):
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                selection.load(path)
        with mock.patch.object(alpha_registry, "indexed_registry",
                               return_value=nullcontext(None)):
            with self.assertRaisesRegex(ValueError, "diagnostic"):
                selection.load(path)

    def test_saved_source_intent_invalidates_stale_manifest(self):
        source = self.root / "source.json"
        source.write_text(json.dumps({"results": [{"alpha_id": "SYNTHETIC_ROLE", "role": "candidate"}]}))
        path = self.root / "selection.json"
        selection.freeze(path, source="compare", rows=[{"alpha_id": "SYNTHETIC_ROLE", "source_file": str(source)}],
                         inputs={"files": [str(source)]})
        source.write_text(json.dumps({"results": [{"alpha_id": "SYNTHETIC_ROLE", "role": "diagnostic"}]}))
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            selection.load(path)

    def test_shelf_promotion_and_new_submission_reject_diagnostic(self):
        self.store("diagnostic")
        args = argparse.Namespace(alpha_id="SYNTHETIC_ROLE", registry=self.registry, selection=None)
        with self.assertRaisesRegex(CliError, "diagnostic"):
            alphas._candidate_role(args, {"alpha_id": args.alpha_id, "role": "candidate"})

    def test_compare_markdown_preserves_train_only_rows_and_missing(self):
        source = self.root / "results.json"
        source.write_text(json.dumps({"results": [{"alpha_id": "SYNTHETIC_ROLE", "role": "diagnostic",
            "mechanism": "attribution", "status": "COMPLETE", "metrics": {"fitness": 999},
            "out_of_sample": {"train": {"fitness": 0, "sharpe": 0, "turnover": 0, "margin": 0}}}]}))
        args = argparse.Namespace(files=[str(source)], sort="none", min_fitness=None,
                                  contributions=False, format="markdown", frozen=False)
        result = exp_compare.cmd_compare(args, None)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["rows"][0]["role"], "diagnostic")
        self.assertIn("| 0 | 0 | 0 | 0.0 |", result["table"])
        self.assertNotIn("999", result["table"])
        args.freeze = str(self.root / "freeze.json")
        with self.assertRaisesRegex(CliError, "diagnostic"):
            exp_compare.cmd_compare(args, None)

    def test_checkpoint_event_and_recovery_preserve_role(self):
        batch = self.root / "legacy.json"
        batch.write_text(json.dumps({"rows": [{"label": "C1", "role": "diagnostic", "expression": "rank(close)",
                                               "settings": ml.resolve_settings({}), "status": "QUEUED"}]}))
        _, recovered = exp_probe_recovery._load_probe_batch(batch)
        self.assertEqual(recovered["arms"][0]["role"], "diagnostic")
        self.assertEqual(recovered["records"][0]["role"], "diagnostic")
        self.assertEqual(recovered["rows"][0]["role"], "diagnostic")

    def test_new_submission_cannot_use_manifest_predating_diagnostic_intent(self):
        choice = self.root / "choice.json"
        selection.freeze(choice, source="compare", rows=[{"alpha_id": "SYNTHETIC_ROLE"}])
        self.store("diagnostic")
        args = argparse.Namespace(alpha_id="SYNTHETIC_ROLE", registry=self.registry,
                                  selection=str(choice), yes=True, max_wait=1)
        with mock.patch.object(alphas, "_submission_path", return_value=self.root / "submission.json"), \
                mock.patch.object(ml, "fetch_alpha_metrics", return_value={"status": "UNSUBMITTED"}), \
                mock.patch.object(buffer_cmd, "_book_evidence", return_value={}), \
                mock.patch.object(ml, "submit_alpha") as submit:
            with self.assertRaisesRegex(CliError, "diagnostic"):
                alphas.submit_workflow(object(), args)
        submit.assert_not_called()
