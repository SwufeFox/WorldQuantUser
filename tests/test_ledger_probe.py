"""The probe distinguishes settings, semantic identity, and catalog evidence."""

import json
import os
import sqlite3

import alpha_registry
import registry_index
from test_contract import invoke


def _record(path, alpha_id, expression, *, decay=8, universe="TOP800", status="COMPLETE",
            train=1.2, verdict="watch"):
    alpha = {"alpha_id": alpha_id, "expression": expression, "status": status,
             "settings": {"region": "HKG", "universe": universe, "delay": 1,
                          "decay": decay, "neutralization": "INDUSTRY"},
             "metrics": {"sharpe": 99}, "out_of_sample": {"train": {"sharpe": train}}}
    alpha_registry.record_entry(alpha_registry.build_entry(alpha, verdict=verdict), path)


def _catalog(tmp_path, fields):
    folder = tmp_path / "cache" / "metadata" / "datafields"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "local.json"
    path.write_text(json.dumps({"_cache": {"kind": "datafields"}, "payload": fields}))
    return path


def _field(name, universe="TOP800", dataset="foo"):
    return {"id": name, "dataset": {"id": dataset}, "region": "HKG",
            "universe": universe, "delay": 1}


def _probe(tmp_path, *args):
    code, stdout, stderr = invoke("--research-dir", str(tmp_path), "ledger", "probe", *args)
    assert code == 0, (stdout, stderr)
    return json.loads(stdout)["data"]


def test_probe_scope_counts_settings_and_uses_train_only(tmp_path, monkeypatch):
    path = tmp_path / "alpha-registry.jsonl"
    _record(path, "one", "rank(f1)", train=1.4)
    _record(path, "two", "2*rank(f1)+7", verdict="rejected")
    _record(path, "three", "rank(f1)", decay=9)
    _record(path, "four", "rank(f1)", universe="TOP500")
    _record(path, "invalid", "rank((", status="FAILED")
    _record(path, "queued", "rank(f2)", status="QUEUED")
    _catalog(tmp_path, [_field("f1"), _field("f1", "TOP500"), _field("f2")])
    monkeypatch.setattr(alpha_registry, "load_entries",
                        lambda *_: (_ for _ in ()).throw(AssertionError("full ledger scan")))
    scope = _probe(tmp_path, "--scope", "hkg/top800/d1")
    assert scope["attempts"] == 4 and scope["distinct_semantic_identities"] == 2
    assert scope["identity_unknown_attempts"] == 1
    assert scope["verdicts"] == {"watch": 3, "rejected": 1}
    assert scope["best_train_sharpe"] == 1.4
    assert scope["coverage"]["unknown_attempts"] == 1
    assert scope["coverage"]["field_coverage"] == 0.75
    field = _probe(tmp_path, "--field", "f1")
    assert [(r["scope"], r["attempts"]) for r in field["scopes"]] == [
        ("HKG/TOP500/d1", 1), ("HKG/TOP800/d1", 3),
    ]
    assert {(r["decay"], r["dataset"]) for r in field["shells"]} == {(8, "foo"), (9, "foo")}
    assert "HKG|TOP800|1|8|INDUSTRY|foo|f1" in {row["key"] for row in field["shells"]}
    untried = _probe(tmp_path, "--dataset", "foo", "--untried", "--scope", "HKG/TOP800/d1")
    assert untried["catalog_fields"] == 2 and untried["untried_fields"] == ["f2"]


def test_probe_replays_appends_replacement_and_catalog_changes(tmp_path):
    path = tmp_path / "alpha-registry.jsonl"
    _record(path, "one", "rank(f1)")
    _catalog(tmp_path, [_field("f2")])
    result = _probe(tmp_path, "--field", "f1")
    assert result["shells"][0]["dataset"] == "unknown"
    assert result["coverage"]["mapped_field_occurrences"] == 0
    _catalog(tmp_path, [_field("f1"), _field("f2")])
    _record(path, "two", "rank(f2)")
    assert _probe(tmp_path, "--dataset", "foo", "--untried")["untried_fields"] == []
    assert _probe(tmp_path, "--field", "f1")["shells"][0]["dataset"] == "foo"
    original = path.read_text().splitlines()[0] + "\n"
    replacement = path.with_suffix(".replacement")
    replacement.write_text(original)
    os.replace(replacement, path)
    assert _probe(tmp_path, "--dataset", "foo", "--untried")["untried_fields"] == ["f2"]
    with sqlite3.connect(registry_index.index_path(path)) as db:
        assert db.execute("SELECT size FROM registry_projection_cursors WHERE name='probe-v1'").fetchone() == (
            path.stat().st_size,
        )


def test_probe_reports_conflicting_dataset_mapping_as_unresolved(tmp_path):
    path = tmp_path / "alpha-registry.jsonl"
    _record(path, "one", "rank(f1)")
    _catalog(tmp_path, [_field("f1"), _field("f1", dataset="bar"), _field("f2")])
    query = _probe(tmp_path, "--dataset", "foo", "--untried")
    assert query["tried_fields"] == 0
    assert query["unresolved_fields"] == ["f1"]
    assert query["untried_fields"] == ["f2"]
