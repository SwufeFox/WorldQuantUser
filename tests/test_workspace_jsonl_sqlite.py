"""Tests for SQLite WAL takeover of operational JSONL stores and indexed Labs queries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import alpha_registry
import research_paths
import workspace_db
from research_app import alphas, buffer_cmd, labs, rules_snapshot, themes

VALID_DESC = (
    "Idea:\n- Cross-sectional value spread captures mispricing across liquid equities.\n\n"
    "Rationale for data used:\n- assets: balance sheet scale anchor.\n\n"
    "Rationale for operators used:\n- rank: cross-sectional normalization."
)


def test_view_logs_sqlite_storage_and_legacy_auto_import(tmp_path):
    legacy = tmp_path / "views.jsonl"
    legacy.write_text(
        json.dumps({"ts": "2026-01-01T00:00:00+00:00", "tool": "legacy-tool", "view": "test",
                    "alpha_ids": ["OLD1"], "note": "from-file"}) + "\n"
        "{bad json line\n",
        encoding="utf-8",
    )
    # First read auto-imports legacy file and skips corrupt lines.
    rows = workspace_db.list_view_logs(legacy)
    assert len(rows) == 1
    assert rows[0]["tool"] == "legacy-tool"
    assert rows[0]["alpha_ids"] == ["OLD1"]

    # New log_view persists into workspace.db without appending to legacy views.jsonl.
    before_bytes = legacy.read_bytes()
    entry = research_paths.log_view("inspect", "test", alpha_ids=["NEW1", "OLD1"], note="sql-write",
                                    research_dir=str(tmp_path))
    assert entry is not None
    assert legacy.read_bytes() == before_bytes

    all_rows = workspace_db.list_view_logs(legacy)
    assert [r["tool"] for r in all_rows] == ["legacy-tool", "inspect"]
    assert len(workspace_db.list_view_logs(legacy, alpha="NEW1")) == 1
    assert len(workspace_db.list_view_logs(legacy, alpha="OLD1")) == 2
    assert [r["tool"] for r in workspace_db.list_view_logs(legacy, limit=1)] == ["inspect"]


def test_metadata_logs_sqlite_once_dedup_and_legacy_import(tmp_path):
    legacy = tmp_path / "metadata-log.jsonl"
    legacy.write_text(
        json.dumps({"alpha_id": "A1", "event": "submission_confirmed", "source": "legacy"}) + "\n",
        encoding="utf-8",
    )
    # once=True detects the legacy imported record in O(log N) via SQLite index.
    path, written_dup = alphas._append_metadata_record(
        tmp_path, {"alpha_id": "A1", "event": "submission_confirmed", "source": "new"}, once=True
    )
    assert path == legacy
    assert written_dup is False

    # Different event or alpha_id appends cleanly to SQLite.
    _, written_new = alphas._append_metadata_record(
        tmp_path, {"alpha_id": "A1", "event": "describe", "changed": {"name": "n1"}}, once=True
    )
    assert written_new is True
    _, written_new_dup = alphas._append_metadata_record(
        tmp_path, {"alpha_id": "A1", "event": "describe", "changed": {"name": "n2"}}, once=True
    )
    assert written_new_dup is False

    rows = workspace_db.list_metadata_logs(legacy)
    assert len(rows) == 2
    assert [r["event"] for r in rows] == ["submission_confirmed", "describe"]
    assert len(workspace_db.list_metadata_logs(legacy, alpha_id="A1", event="describe")) == 1


def test_rules_snapshots_and_themes_indexed_sqlite_with_legacy_import(tmp_path):
    legacy = tmp_path / rules_snapshot.SNAPSHOT_FILENAME
    legacy.write_text(
        json.dumps({
            "kind": "themes", "name": "MATCHES_THEMES", "result": "WARNING",
            "observed_at": "2026-11-20T00:00:00Z", "source": "platform_check",
            "scope": {"region": "USA"},
            "themes": [{"id": "th_old", "name": "Legacy Theme", "multiplier": 1.2}],
        }) + "\n",
        encoding="utf-8",
    )
    # Add a new check + new theme via rules_snapshot.record_observed_checks -> SQLite only.
    res1 = rules_snapshot.record_observed_checks(
        {
            "LOW_SHARPE": {"result": "PASS", "value": 1.8, "limit": 1.58},
            "MATCHES_THEMES": {"result": "WARNING", "themes": [{"id": "th_new", "name": "New Theme", "multiplier": 1.5}]},
        },
        scope={"region": "EUR"},
        path=legacy,
        observed_at="2026-11-25T00:00:00Z",
    )
    assert res1["appended"] == 2

    # Repeating identical observation is deduplicated via indexed (name, scope) query.
    res2 = rules_snapshot.record_observed_checks(
        {"LOW_SHARPE": {"result": "PASS", "value": 1.8, "limit": 1.58}},
        scope={"region": "EUR"},
        path=legacy,
        observed_at="2026-11-26T00:00:00Z",
    )
    assert res2["appended"] == 0

    cat = themes.catalog(tmp_path)
    assert cat["scanned_records"] == 2
    assert {row["id"] for row in cat["themes"]} == {"th_old", "th_new"}
    assert len(workspace_db.list_rules_snapshots(legacy)) == 3


def test_description_seeds_sqlite_upsert_legacy_import_and_strict_validation(tmp_path):
    seeds_file = tmp_path / buffer_cmd.SEEDS_FILENAME
    legacy_seed = {
        "alpha_id": "SEED001", "name": "LegacySeed", "category": "FUNDAMENTAL",
        "tags": ["value"], "description": VALID_DESC, "recorded_at": "2026-01-01T00:00:00Z",
    }
    seeds_file.write_text(json.dumps(legacy_seed) + "\n", encoding="utf-8")

    loaded = buffer_cmd.read_seeds(seeds_file)
    assert list(loaded) == ["SEED001"]

    # Upserting same payload (ignoring recorded_at) returns False; changing name returns True.
    assert buffer_cmd._write_seed(seeds_file, {**legacy_seed, "recorded_at": "2026-01-02T00:00:00Z"}) is False
    assert buffer_cmd._write_seed(seeds_file, {**legacy_seed, "name": "UpdatedSeed"}) is True
    assert buffer_cmd.read_seeds(seeds_file)["SEED001"]["name"] == "UpdatedSeed"

    # Malformed legacy file change raises strict ValueError.
    bad_file = tmp_path / "broken-seeds.jsonl"
    bad_file.write_text("{corrupt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON at line 1"):
        buffer_cmd.read_seeds(bad_file)


def test_labs_suggest_delegations_indexed_parity_and_prior_metadata_ingestion(tmp_path):
    reg_path = tmp_path / "alpha-registry.jsonl"
    for idx in range(3):
        entry = {
            "key": f"A{idx}",
            "alpha_id": f"A{idx}",
            "status": "COMPLETE",
            "expression": f"ts_rank(fnd_x, {idx + 5})",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "language": "FASTEXPR"},
            "out_of_sample": {"train": {"sharpe": 1.2, "turnover": 0.85}},
            "checks": {"CONCENTRATED_WEIGHT": {"result": "FAIL"}},
        }
        alpha_registry.record_entry(entry, str(reg_path))

    # Indexed SQLite path (`entries=None`, both skipped=None and skipped={}) matches raw `entries=...`.
    raw_entries = alpha_registry.load_entries(reg_path)
    expected = labs.suggest_delegations(tmp_path, region="USA", entries=raw_entries)
    indexed_no_skip = labs.suggest_delegations(tmp_path, region="USA")
    from collections import defaultdict

    skipped_dd = defaultdict(set)
    indexed_with_skip = labs.suggest_delegations(tmp_path, region="USA", skipped=skipped_dd)
    assert indexed_no_skip == expected
    assert indexed_with_skip == expected
    assert len(indexed_no_skip) == 1
    assert indexed_no_skip[0]["field"] == "fnd_x"
    assert dict(skipped_dd) == {}

    # Verify prior catalog Stage 6 picks up SQLite-only metadata-log entries.
    alphas._append_metadata_record(tmp_path, {"alpha_id": "A0", "event": "describe", "changed": {"name": "a0"}})
    assert not (tmp_path / "metadata-log.jsonl").exists()
    tools_dir = str(Path(__file__).resolve().parent.parent / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import _prior_catalog

    df, stats = _prior_catalog.ingest_all_history(tmp_path, verbose=False)
    assert stats["metadata_log_lines"] == 1
    row_a0 = df.filter(df["alpha_id"] == "A0").to_dicts()[0]
    assert row_a0["has_metadata_desc"] is True


def test_shelf_strict_validation_and_empty_seeds_fresh_dict(tmp_path):
    non_obj_shelf = tmp_path / "non-obj-shelf.jsonl"
    non_obj_shelf.write_text('["not-an-object"]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="shelf contains a non-object event"):
        workspace_db.append_shelf_events(
            non_obj_shelf,
            [{"event": "buffered", "alpha_id": "A1", "at": "2026-01-01T00:00:00Z"}],
        )

    bad_utf8_shelf = tmp_path / "bad-utf8-shelf.jsonl"
    bad_utf8_shelf.write_bytes(b"\xff\xfe{\"event\":\"buffered\"}\n")
    with pytest.raises(UnicodeDecodeError):
        workspace_db.append_shelf_events(
            bad_utf8_shelf,
            [{"event": "buffered", "alpha_id": "A1", "at": "2026-01-01T00:00:00Z"}],
        )

    missing_seeds = tmp_path / "missing-seeds.jsonl"
    first = workspace_db.read_description_seeds(missing_seeds)
    second = workspace_db.read_description_seeds(missing_seeds)
    assert first == {}
    assert second == {}
    assert first is not second


def test_append_only_stores_fallback_to_legacy_when_db_write_fails(tmp_path, monkeypatch):
    import sqlite3

    views_path = tmp_path / "views.jsonl"
    views_path.write_text(
        json.dumps({"tool": "t1", "alpha_ids": ["A1"]}) + "\n"
        + json.dumps({"tool": "t2", "alpha_ids": ["A2"]}) + "\n",
        encoding="utf-8",
    )
    meta_path = tmp_path / "metadata-log.jsonl"
    meta_path.write_text(
        json.dumps({"alpha_id": "A1", "event": "describe"}) + "\n"
        + json.dumps({"alpha_id": "A2", "event": "submit"}) + "\n",
        encoding="utf-8",
    )
    rules_path = tmp_path / "rules-snapshot.jsonl"
    rules_path.write_text(
        json.dumps({"kind": "themes", "name": "MATCHES_THEMES"}) + "\n"
        + json.dumps({"kind": "checks", "name": "LOW_SHARPE"}) + "\n",
        encoding="utf-8",
    )

    def _readonly_tx(*args, **kwargs):
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(workspace_db, "immediate_tx", _readonly_tx)

    assert [r["tool"] for r in workspace_db.list_view_logs(views_path, alpha="A1")] == ["t1"]
    assert [r["tool"] for r in workspace_db.list_view_logs(views_path, limit=1)] == ["t2"]
    assert [r["alpha_id"] for r in workspace_db.list_metadata_logs(meta_path, event="submit")] == ["A2"]
    assert [r["name"] for r in workspace_db.list_rules_snapshots(rules_path, kind="themes")] == ["MATCHES_THEMES"]


def test_labs_suggest_indexed_parity_with_groups_mixed_fields_and_field_overrides(tmp_path):
    """SQLite indexed path matches in-memory entries=... across skipped=None, skipped=dict, and --field."""
    from collections import defaultdict
    from research_app import brief_ledger

    reg_path = tmp_path / "alpha-registry.jsonl"
    # 3 entries with standard group (mixed case), base price/volume, custom group-only, and active field.
    for idx in range(3):
        alpha_registry.record_entry({
            "key": f"S{idx}",
            "alpha_id": f"S{idx}",
            "status": "COMPLETE",
            "expression": f"group_rank(group_neutralize(close + anl4_sig, Industry), custom_grp) + ts_rank(anl4_sig, {idx + 2})",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "language": "FASTEXPR", "decay": idx},
            "out_of_sample": {"train": {"turnover": 0.9}},
        }, str(reg_path))
    # Base price/volume field `volume` used ONLY as group argument in 1 entry and non-group in 2 entries.
    alpha_registry.record_entry({
        "key": "VG0",
        "alpha_id": "VG0",
        "status": "COMPLETE",
        "expression": "group_rank(anl4_sig, volume)",
        "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "language": "FASTEXPR"},
        "out_of_sample": {"train": {"turnover": 0.9}},
    }, str(reg_path))
    for idx in range(2):
        alpha_registry.record_entry({
            "key": f"VN{idx}",
            "alpha_id": f"VN{idx}",
            "status": "COMPLETE",
            "expression": f"ts_rank(volume, {idx + 3})",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "language": "FASTEXPR"},
            "out_of_sample": {"train": {"turnover": 0.9}},
        }, str(reg_path))
    # Mixed custom field: group-only in 2 entries, non-group in 3 entries.
    for idx in range(2):
        alpha_registry.record_entry({
            "key": f"XG{idx}",
            "alpha_id": f"XG{idx}",
            "status": "COMPLETE",
            "expression": f"group_rank(anl4_sig + {idx}, hybrid_grp)",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "language": "FASTEXPR"},
            "out_of_sample": {"train": {"turnover": 0.9}},
        }, str(reg_path))
    for idx in range(3):
        alpha_registry.record_entry({
            "key": f"XN{idx}",
            "alpha_id": f"XN{idx}",
            "status": "COMPLETE",
            "expression": f"ts_rank(hybrid_grp, {idx + 4})",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "language": "FASTEXPR"},
            "out_of_sample": {"train": {"turnover": 0.9}},
        }, str(reg_path))

    raw_entries = alpha_registry.load_entries(reg_path)

    # 1. skipped=None parity
    assert labs.suggest_delegations(tmp_path, region="USA") == labs.suggest_delegations(
        tmp_path, region="USA", entries=raw_entries
    )

    # 2. skipped=defaultdict(set) parity
    exp_skipped = defaultdict(set)
    idx_skipped = defaultdict(set)
    exp_res = labs.suggest_delegations(tmp_path, region="USA", entries=raw_entries, skipped=exp_skipped)
    idx_res = labs.suggest_delegations(tmp_path, region="USA", skipped=idx_skipped)
    assert idx_res == exp_res
    assert dict(idx_skipped) == dict(exp_skipped)
    assert idx_skipped["close"] == {"基础价量字段"}
    assert idx_skipped["Industry"] == {"分组或中性化字段"}
    assert idx_skipped["custom_grp"] == {"分组或中性化字段"}
    assert idx_skipped["hybrid_grp"] == {"分组或中性化字段"}
    assert idx_skipped["volume"] == {"分组或中性化字段", "基础价量字段"}
    # hybrid_grp counts only its 3 non-group observations.
    hybrid = next(item for item in idx_res if item["field"] == "hybrid_grp")
    assert hybrid["attempts"] == 3

    # 3. --field override parity (including case-insensitive match and non-mutated skipped)
    for target in ("close", "CLOSE", "custom_grp", "hybrid_grp"):
        s_exp = defaultdict(set)
        s_idx = defaultdict(set)
        assert labs.suggest_delegations(tmp_path, region="USA", field=target, skipped=s_idx) == (
            labs.suggest_delegations(tmp_path, region="USA", field=target, entries=raw_entries, skipped=s_exp)
        )
        assert dict(s_idx) == dict(s_exp) == {}

    # 4. brief_ledger.delegation_rows remains unfiltered (preserves brief's skipped=None behavior).
    with alpha_registry.indexed_registry(reg_path, prepare=brief_ledger.prepare) as index:
        rollup_fields = {field for _, field, _, _ in brief_ledger.delegation_rows(index)}
    assert {"close", "Industry", "custom_grp", "hybrid_grp", "anl4_sig"} <= rollup_fields


def test_brief_ledger_migrates_brief_v2_to_brief_v3_in_place(tmp_path):
    """Opening a pre-existing brief-v2 SQLite index upgrades registry_brief_labs in place via brief-v3."""
    from collections import defaultdict
    import sqlite3
    from registry_index import index_path

    reg_path = tmp_path / "alpha-registry.jsonl"
    for idx in range(3):
        alpha_registry.record_entry({
            "key": f"M{idx}",
            "alpha_id": f"M{idx}",
            "status": "COMPLETE",
            "expression": f"group_rank(close + anl4_mig, legacy_grp) + {idx}",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "language": "FASTEXPR"},
            "out_of_sample": {"train": {"turnover": 0.9}},
        }, str(reg_path))

    # First initialize the index, then downgrade its schema/cursor to simulate a pre-existing brief-v2 DB.
    labs.suggest_delegations(tmp_path, region="USA")
    db_file = index_path(str(reg_path))
    file_size = reg_path.stat().st_size
    conn = sqlite3.connect(db_file)
    try:
        with conn:
            conn.execute("DROP TABLE IF EXISTS registry_brief_labs_rollup")
            conn.execute("DROP TABLE IF EXISTS registry_brief_labs")
            conn.execute("""CREATE TABLE registry_brief_labs (
                key TEXT, field TEXT, region TEXT, universe TEXT, delay INTEGER, request TEXT,
                concentrated_weight INTEGER, high_turnover INTEGER, low_sub_universe INTEGER,
                PRIMARY KEY (key, field)
            ) WITHOUT ROWID""")
            conn.execute("DELETE FROM registry_projection_cursors WHERE name = 'brief-v3'")
            conn.execute("INSERT OR REPLACE INTO registry_projection_cursors VALUES ('brief-v2', ?)", (file_size,))
    finally:
        conn.close()

    # Running suggest_delegations must migrate in place, replay under brief-v3, and populate group_only.
    skipped = defaultdict(set)
    result = labs.suggest_delegations(tmp_path, region="USA", skipped=skipped)
    raw_entries = alpha_registry.load_entries(reg_path)
    expected_skipped = defaultdict(set)
    expected = labs.suggest_delegations(tmp_path, region="USA", entries=raw_entries, skipped=expected_skipped)

    assert result == expected
    assert dict(skipped) == dict(expected_skipped)
    assert skipped["legacy_grp"] == {"分组或中性化字段"}
    assert skipped["close"] == {"基础价量字段"}

    conn = sqlite3.connect(db_file)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(registry_brief_labs)")}
        assert "group_only" in cols
        cursor_row = conn.execute(
            "SELECT size FROM registry_projection_cursors WHERE name = 'brief-v3'"
        ).fetchone()
        assert cursor_row == (file_size,)
        assert conn.execute(
            "SELECT 1 FROM registry_projection_cursors WHERE name = 'brief-v2'"
        ).fetchone() is None
        flags = dict(conn.execute(
            "SELECT DISTINCT field, group_only FROM registry_brief_labs"
        ).fetchall())
        assert flags["legacy_grp"] == 1
        assert flags["anl4_mig"] == 0
        assert flags["close"] == 0
    finally:
        conn.close()


def test_workspace_db_unicode_line_separators_readonly_seeds_views_and_rules_kind(tmp_path, monkeypatch):
    """Verify U+2028/U+2029 JSONL safety, read-only seeds fallback, non-list alpha_ids, and kind='' parity."""
    import sqlite3
    import pytest

    # 1. U+2028 and U+2029 inside JSON string values must NOT tear lines in half.
    seeds_path = tmp_path / "seeds.jsonl"
    desc_with_ls = "Idea:\n- line\u2028one\u2029two"
    seeds_path.write_text(
        json.dumps({"alpha_id": "A_UNI", "description": desc_with_ls}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    loaded_seeds = workspace_db.read_description_seeds(seeds_path)
    assert loaded_seeds["A_UNI"]["description"] == desc_with_ls

    # 2. Read-only SQLite fallback reads valid legacy seeds cleanly and still rejects corrupt seeds.
    ro_dir = tmp_path / "ro_ws"
    ro_dir.mkdir()
    ro_seeds = ro_dir / "seeds.jsonl"
    ro_seeds.write_text(json.dumps({"alpha_id": "RO1", "name": "ok"}) + "\n", encoding="utf-8")

    def _readonly_tx(*_a, **_kw):
        raise sqlite3.OperationalError("attempt to write a readonly database")

    monkeypatch.setattr(workspace_db, "immediate_tx", _readonly_tx)
    assert workspace_db.read_description_seeds(ro_seeds)["RO1"]["name"] == "ok"

    ro_seeds.write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        workspace_db.read_description_seeds(ro_seeds)

    # 3. Non-list alpha_ids in views.jsonl must not crash legacy fallback or DB import, and must match.
    views_path = ro_dir / "views.jsonl"
    views_path.write_text(
        json.dumps({"tool": "t", "view": "v", "alpha_ids": 123, "note": "bad-int"}) + "\n"
        + json.dumps({"tool": "t", "view": "v", "alpha_ids": "A1", "note": "bad-str"}) + "\n"
        + json.dumps({"tool": "t", "view": "v", "alpha_ids": ["A1"], "note": "good\u2028ok"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    legacy_views = workspace_db.list_view_logs(views_path, alpha="A1")
    assert [v["note"] for v in legacy_views] == ["good\u2028ok"]

    # 4. list_rules_snapshots(..., kind="") matches missing-kind rows consistently in legacy fallback.
    rules_path = ro_dir / "rules-snapshot.jsonl"
    rules_path.write_text(
        json.dumps({"name": "r1"}) + "\n"
        + json.dumps({"kind": "check", "name": "r2"}) + "\n",
        encoding="utf-8",
    )
    assert [r["name"] for r in workspace_db.list_rules_snapshots(rules_path, kind="")] == ["r1"]
    monkeypatch.undo()
    # Now import into writable SQLite and verify exact parity for views & rules kind=""!
    assert [v["note"] for v in workspace_db.list_view_logs(views_path, alpha="A1")] == ["good\u2028ok"]
    assert [r["name"] for r in workspace_db.list_rules_snapshots(rules_path, kind="")] == ["r1"]


