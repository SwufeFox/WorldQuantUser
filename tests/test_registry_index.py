import json
from unittest.mock import patch

import alpha_registry
import machine_lib
import registry_index
from mechanism_identity import mechanism_key
from research_app import mine


def _row(key, **fields):
    return {
        "key": key,
        "alpha_id": key,
        "expression": "rank(close)",
        "settings": {**machine_lib.DEFAULT_SETTINGS, "simulationMode": "FULL"},
        "metrics": {"sharpe": 1.8},
        "status": "COMPLETE",
        **fields,
    }


def _append_raw(path, *rows):
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _snapshot(path):
    with alpha_registry.indexed_registry(path) as index:
        keys = index.connection.execute("SELECT key FROM registry_entries ORDER BY first_offset")
        return [index.entry(key) for (key,) in keys]


def test_projection_replays_append_without_scanning_existing_rows(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(path, _row("A", role="diagnostic"), _row("B"))
    assert _snapshot(path) == alpha_registry.load_entries(path)
    _append_raw(path, _row("A", role="candidate"), _row("C"))
    with patch.object(alpha_registry, "_parse_line", wraps=alpha_registry._parse_line) as parse:
        with alpha_registry.indexed_registry(path) as index:
            assert parse.call_count == 2
            assert index.entry("A")["role"] == "diagnostic"
    with patch.object(alpha_registry, "load_entries", side_effect=AssertionError("full scan")):
        entry, written = alpha_registry.record_entry(_row("A", extra={"value": 1}), path)
        assert written and entry["role"] == "diagnostic"
        _, written = alpha_registry.record_entry(_row("A", extra={"value": 1}), path)
        assert not written
    assert _snapshot(path) == alpha_registry.load_entries(path)


def test_projection_rebuilds_replaced_truncated_and_rewritten_files(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(path, _row("A", role="diagnostic"), _row("B"))
    assert len(_snapshot(path)) == 2

    # A same-size in-place edit removes sticky role history and changes the indexed key.
    path.write_bytes(path.read_bytes().replace(b'"A"', b'"X"'))
    assert _snapshot(path) == alpha_registry.load_entries(path)
    assert _snapshot(path)[0]["key"] == "X"

    replacement = path.with_suffix(".new")
    _append_raw(replacement, _row("A"))
    replacement.replace(path)
    assert _snapshot(path) == alpha_registry.load_entries(path)
    assert _snapshot(path)[0]["role"] is None

    path.write_bytes(b"")
    assert _snapshot(path) == []
    path.unlink()
    assert _snapshot(path) == []


def test_projection_keeps_legacy_tail_semantics_and_reader_snapshot(tmp_path):
    path = tmp_path / "registry.jsonl"
    row = _row("A")
    path.write_text(json.dumps(row), encoding="utf-8")
    assert _snapshot(path) == alpha_registry.load_entries(path)
    alpha_registry.record_entry(_row("B"), path)
    assert _snapshot(path) == alpha_registry.load_entries(path)

    with alpha_registry.indexed_registry(path) as previous:
        alpha_registry.record_entry(_row("A", role="diagnostic"), path)
        assert previous.entry("A")["role"] is None
        with alpha_registry.indexed_registry(path) as current:
            assert current.entry("A")["role"] == "diagnostic"
    assert _snapshot(path) == alpha_registry.load_entries(path)


def test_projection_qualifies_and_previews_novelty_in_legacy_order(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(path,
                _row("first", alpha_id="shared", status="ACTIVE"),
                _row("second", status="ACTIVE"),
                _row("third", alpha_id="shared"),
                _row("partial", settings={"region": "USA"}),
                _row("warning", status="WARNING"),
                _row("pending", status="PENDING"),
                _row("missing", metrics={}),
                _row("first", alpha_id="shared", expression="rank(open)", status="ACTIVE"))
    with alpha_registry.indexed_registry(path) as index:
        identity = registry_index.known_request_identity(_row("x"))
        keys, exact = index.exact_history(identity, limit=1)
        assert keys == ["third", "second", "warning"]
        assert [entry["key"] for entry in exact] == ["third"]
        with patch.object(index, "_read_entry", wraps=index._read_entry) as read:
            count, active, preview = index.mechanism_history(
                mechanism_key("rank(close)"), exclude_keys=keys, limit=2
            )
            assert count == 3 and active == ["second"]
            assert [entry["key"] for entry in preview] == ["partial", "pending"]
            assert read.call_count == 2


def test_corrupt_projection_keeps_ledger_reads_and_writes_available(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(path, _row("A", role="diagnostic"))
    with open(registry_index.index_path(path), "wb") as cache:
        cache.write(b"invalid database")
    with alpha_registry.indexed_registry(path) as index:
        assert index is None
    entry, written = alpha_registry.record_entry(_row("A", note="new"), path)
    assert written and entry["role"] == "diagnostic"
    assert alpha_registry.load_entries(path) == [entry]


def test_indexed_turnover_counts_each_dataset_once_and_tracks_replaced_fields(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(path,
                _row("A", expression="x = close + volume; rank(x + turnover)",
                     out_of_sample={"train": {"turnover": 0.1}}),
                _row("B", expression="rank(volume + turnover)",
                     out_of_sample={"train": {"turnover": 0.3}}),
                _row("C", expression="rank(volume)", metrics={"turnover": 0.9}),
                _row("D", expression="rank(close)", out_of_sample={"train": {"turnover": -0.1}}),
                _row("E", expression="rank(turnover)", out_of_sample={"train": {"turnover": True}}))
    catalog = {"close": {"dataset": "price"}, "volume": {"dataset": "price"},
               "turnover": {"dataset": "activity"}, "x": {"dataset": "local"}}
    field_datasets = {name: meta["dataset"] for name, meta in catalog.items()}
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        actual = index.dataset_turnover(field_datasets)
    assert actual == mine._dataset_turnover(mine._parsed_ledger_fields(alpha_registry.load_entries(path)), catalog)
    assert actual == {
        "price": {"n": 2, "median": 0.2, "missing_train": 2},
        "activity": {"n": 2, "median": 0.2, "missing_train": 1},
    }
    alpha_registry.record_entry(_row("B", expression="rank(turnover)",
                                     out_of_sample={"train": {"turnover": 0.3}}), path)
    price_fields = {name: meta["dataset"] for name, meta in catalog.items() if meta["dataset"] == "price"}
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        assert index.dataset_turnover(price_fields) == {
            "price": {"n": 1, "median": 0.1, "missing_train": 2},
        }


def test_open_missing_registry_creates_no_directory(tmp_path):
    root = tmp_path / "unused"
    with alpha_registry.indexed_registry(root / "registry.jsonl") as index:
        assert index is None
    assert not root.exists()


def test_indexed_lookup_query_plans_avoid_full_table_scans(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(path, _row("A"), _row("B"))
    assert registry_index._INDEX_VERSION == 6
    with alpha_registry.indexed_registry(path) as index:
        batch_plan = [
            detail for *_prefix, detail in index.connection.execute(
                "EXPLAIN QUERY PLAN "
                f"SELECT row.alpha_id, row.first_offset, {registry_index._PAYLOAD} "
                "FROM registry_entries AS row "
                "WHERE row.lookup_key IN (SELECT value FROM json_each(?)) "
                "AND row.alpha_id IS NOT NULL "
                "ORDER BY row.first_offset ASC",
                ('["A","B"]',),
            )
        ]
        assert any("USING INDEX registry_lookup" in step for step in batch_plan), batch_plan
        assert not any("SCAN row" in step or "SCAN registry_entries" in step for step in batch_plan), batch_plan

        point_plan = [
            detail for *_prefix, detail in index.connection.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT first_offset, key, line_offset, line_size, role, evidence_metadata FROM ("
                f"SELECT row.first_offset, {registry_index._PAYLOAD} FROM registry_entries AS row WHERE row.key = ? "
                "UNION ALL "
                f"SELECT row.first_offset, {registry_index._PAYLOAD} FROM registry_entries AS row "
                "WHERE row.lookup_key = ? AND row.alpha_id = ?"
                ") ORDER BY first_offset ASC LIMIT 1",
                ("A", "A", "A"),
            )
        ]
        assert any("sqlite_autoindex_registry_entries_1" in step for step in point_plan), point_plan
        assert any("USING INDEX registry_lookup" in step for step in point_plan), point_plan
        assert not any("SCAN row" in step or "SCAN registry_entries" in step for step in point_plan), point_plan


def test_shared_alpha_id_tie_breaking_and_single_decode(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("older-key", alpha_id="SHARED", note="older"),
        _row("other-key", alpha_id="OTHER", note="other"),
        _row("newer-key", alpha_id="SHARED", note="newer"),
    )
    with alpha_registry.indexed_registry(path) as index:
        with patch.object(index, "_read_entry", wraps=index._read_entry) as read:
            latest = index.latest_by_alpha_ids(["SHARED", "OTHER", "MISSING"])
            assert read.call_count == 2
        assert latest["SHARED"]["key"] == "newer-key"
        assert latest["OTHER"]["key"] == "other-key"
        assert "MISSING" not in latest

        resolved = index.resolve_key_or_alpha_id("SHARED")
        assert resolved["key"] == "older-key"
        assert index.resolve_key_or_alpha_id("newer-key")["key"] == "newer-key"
        assert index.resolve_key_or_alpha_id("MISSING") is None

    with alpha_registry.append_batch(path) as (rows, _append):
        assert alpha_registry.latest_by_alpha_ids(rows, ["SHARED"])["SHARED"]["key"] == "newer-key"
        assert alpha_registry.resolve_entry(rows, "SHARED")["key"] == "older-key"
        assert alpha_registry.resolve_entry(rows, "newer-key")["key"] == "newer-key"


def test_append_batch_mutations_and_deletions_reflected_in_indexed_lookups(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("k1", alpha_id="SHARED", note="first"),
        _row("k2", alpha_id="SHARED", note="second"),
        _row("k3", alpha_id="ALONE", note="third"),
    )
    with alpha_registry.append_batch(path) as (rows, append):
        # Update an existing stored row via append.
        append(_row("k2", alpha_id="SHARED", note="updated-second"))
        assert alpha_registry.latest_by_alpha_ids(rows, ["SHARED"])["SHARED"]["note"] == "updated-second"
        assert alpha_registry.resolve_entry(rows, "SHARED")["key"] == "k1"

        # Append a brand-new key sharing the same alpha_id (_added wins for latest).
        append(_row("k4", alpha_id="SHARED", note="added-fourth"))
        assert alpha_registry.latest_by_alpha_ids(rows, ["SHARED"])["SHARED"]["key"] == "k4"
        assert alpha_registry.resolve_entry(rows, "SHARED")["key"] == "k1"

        # Delete the newest added key and the newer stored key (_excluded).
        del rows["k4"]
        del rows["k2"]
        assert alpha_registry.latest_by_alpha_ids(rows, ["SHARED"])["SHARED"]["key"] == "k1"

        # Delete the oldest key so resolve_entry skips _excluded and returns None when all removed.
        del rows["k1"]
        assert alpha_registry.latest_by_alpha_ids(rows, ["SHARED"]) == {}
        assert alpha_registry.resolve_entry(rows, "SHARED") is None

        # Deleting a stored key and re-adding it places it in _added.
        del rows["k3"]
        assert alpha_registry.resolve_entry(rows, "ALONE") is None
        rows["k3"] = _row("k3", alpha_id="ALONE", note="re-added")
        assert alpha_registry.latest_by_alpha_ids(rows, ["ALONE"])["ALONE"]["note"] == "re-added"
        assert alpha_registry.resolve_entry(rows, "ALONE")["note"] == "re-added"


def test_open_index_none_fallback_matches_indexed_path_and_expression_hashes(tmp_path):
    path = tmp_path / "registry.jsonl"
    py_source = "from brain.alphas import alpha\n@alpha(data=['returns'], store=[])\ndef s(d, st): return d.returns[-1]\n"
    fast_entry = alpha_registry.build_entry({
        "alpha_id": "FAST1",
        "expression": "rank(close / volume)",
        "settings": {**machine_lib.DEFAULT_SETTINGS, "simulationMode": "FULL"},
        "metrics": {"sharpe": 1.5},
        "status": "COMPLETE",
    })
    py_entry = alpha_registry.build_entry({
        "alpha_id": "PY1",
        "expression": py_source,
        "settings": {**machine_lib.DEFAULT_SETTINGS, "language": "PYTHON", "lookback": 0},
        "metrics": {"sharpe": 1.2},
        "status": "COMPLETE",
    })
    _append_raw(
        path,
        _row("older", alpha_id="SHARED", note="older"),
        _row("newer", alpha_id="SHARED", note="newer"),
        fast_entry,
        py_entry,
    )
    fast_hash = fast_entry["expression_hash"]
    py_hash = alpha_registry.expression_hash(py_source, "PYTHON")

    with alpha_registry.append_batch(path) as (indexed_rows, _):
        idx_latest = alpha_registry.latest_by_alpha_ids(indexed_rows, ["SHARED", "FAST1", "MISSING"])
        idx_by_id = alpha_registry.resolve_entry(indexed_rows, "SHARED")
        idx_by_key = alpha_registry.resolve_entry(indexed_rows, "newer")
        idx_by_fast_hash = alpha_registry.resolve_entry(indexed_rows, fast_hash)
        idx_by_py_hash = alpha_registry.resolve_entry(indexed_rows, py_hash)
        idx_missing = alpha_registry.resolve_entry(indexed_rows, "MISSING")

    with patch.object(registry_index, "open_index") as mock_open:
        mock_open.return_value.__enter__.return_value = None
        mock_open.return_value.__exit__.return_value = False
        with alpha_registry.append_batch(path) as (dict_rows, _):
            assert isinstance(dict_rows, dict)
            assert alpha_registry.latest_by_alpha_ids(dict_rows, ["SHARED", "FAST1", "MISSING"]) == idx_latest
            assert alpha_registry.resolve_entry(dict_rows, "SHARED") == idx_by_id
            assert alpha_registry.resolve_entry(dict_rows, "newer") == idx_by_key
            assert alpha_registry.resolve_entry(dict_rows, fast_hash) == idx_by_fast_hash
            assert alpha_registry.resolve_entry(dict_rows, py_hash) == idx_by_py_hash
            assert alpha_registry.resolve_entry(dict_rows, "MISSING") == idx_missing
            assert idx_by_fast_hash["alpha_id"] == "FAST1"
            assert idx_by_py_hash["alpha_id"] == "PY1"


def test_ledger_sync_and_label_select_query_count_regression(tmp_path):
    import argparse
    import sqlite3
    from research_app import ledger
    from research_app.alphas import _platform_entry

    path = tmp_path / "registry.jsonl"
    total = 300
    batch_ids = [f"ALPHA_{i:04d}" for i in range(10)]
    platform_rows = [
        {
            "id": aid,
            "status": "ACTIVE",
            "regular": {"code": "rank(close)"},
            "is": {"sharpe": 1.8},
            "settings": {**machine_lib.DEFAULT_SETTINGS, "simulationMode": "FULL"},
            "dateSubmitted": "2026-01-01T00:00:00Z",
        }
        for aid in batch_ids
    ]
    _append_raw(
        path,
        *[_platform_entry(row, row["id"], {}, source="sync") for row in platform_rows],
        *[
            _row(f"ALPHA_{i:04d}", alpha_id=f"ALPHA_{i:04d}", status="COMPLETE")
            for i in range(10, total)
        ],
    )
    # Warm the index so schema creation / initial replay is excluded from steady-state counts.
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None

    real_connect = sqlite3.connect

    def traced_connect(select_log):
        def _connect(*args, **kwargs):
            conn = real_connect(*args, **kwargs)
            conn.set_trace_callback(
                lambda sql: select_log.append(sql) if "SELECT" in sql.upper() and "registry_entries" in sql else None
            )
            return conn
        return _connect

    # 1. persist_fetched (10-alpha batch) inside cmd_ledger_sync:
    # Sync 10 existing alphas in one batch; assert <= 2 SELECTs on registry_entries.
    sync_selects = []
    args = argparse.Namespace(
        registry=str(path),
        status=None,
        platform_status="ACTIVE",
        limit=100,
        pages=1,
        order="-dateCreated",
        limit_record=10,
        dry_run=False,
        pnl=False,
        hidden=False,
        alpha_type_not=None,
        max_wait_seconds=300.0,
    )
    platform_by_id = {row["id"]: row for row in platform_rows}
    with patch.object(ledger, "with_session", lambda _a, work, **kw: work(object())), \
            patch.object(machine_lib, "list_alphas", return_value=platform_rows), \
            patch.object(machine_lib, "fetch_alpha_metrics",
                         side_effect=lambda _s, aid, **kw: platform_by_id[aid]), \
            patch.object(registry_index.sqlite3, "connect", side_effect=traced_connect(sync_selects)):
        orig_append_batch = alpha_registry.append_batch

        def tracking_append_batch(*a, **kw):
            sync_selects.clear()
            return orig_append_batch(*a, **kw)

        with patch.object(alpha_registry, "append_batch", side_effect=tracking_append_batch):
            result = ledger.cmd_ledger_sync(args, None)

    assert len(result["rows"]) == 10
    assert all(row["complete"] for row in result["rows"]), result["rows"]
    assert len(sync_selects) <= 2, f"Expected <= 2 registry_entries SELECTs, got {len(sync_selects)}: {sync_selects}"

    # 2. cmd_ledger_label by alpha_id and by key:
    _append_raw(path, _row("custom-key-001", alpha_id="ALIAS_001", status="COMPLETE"))
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None

    for ref, note in (("ALPHA_0150", "relabeled-by-alpha-id"), ("custom-key-001", "relabeled-by-key")):
        label_selects = []
        label_args = argparse.Namespace(
            registry=str(path),
            alpha_id=ref,
            family="quality",
            verdict=None,
            mechanism=None,
            idea=None,
            note=note,
        )
        with patch.object(registry_index.sqlite3, "connect", side_effect=traced_connect(label_selects)):
            res = ledger.cmd_ledger_label(label_args, None)
        assert res["written"] is True
        # 1 SELECT for resolve_entry + 1 SELECT in refresh_after_append._project = 2 total.
        assert len(label_selects) <= 2, f"Expected <= 2 registry_entries SELECTs for {ref}, got {len(label_selects)}: {label_selects}"


def test_active_book_meta_partial_index_upgrade_and_status_transitions(tmp_path):
    import sqlite3

    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("k1", alpha_id="A_STAY", status="ACTIVE", settings={"region": "usa"}),
        _row("k2", alpha_id="A_TRANS", status="ACTIVE", settings={"region": "EUR"}),
        _row("k3", alpha_id="A_SUB", status="submitted", settings={}, region="glb"),
        _row("k4", alpha_id="A_COMP", status="COMPLETE", settings={"region": "USA"}),
        _row("k5", alpha_id="A_TRANS", status="UNSUBMITTED", settings={"region": "EUR"}),
    )
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None

    # Simulate an existing v6 index DB created before registry_book_status existed.
    idx_db = registry_index.index_path(path)
    with sqlite3.connect(idx_db) as conn:
        conn.execute("DROP INDEX IF EXISTS registry_book_status")
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 6

    assert registry_index._INDEX_VERSION == 6
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        meta = index.active_book_meta({"ACTIVE", "SUBMITTED"})
        assert meta == {
            "A_STAY": {"alpha_id": "A_STAY", "status": "ACTIVE", "region": "USA"},
            "A_SUB": {"alpha_id": "A_SUB", "status": "SUBMITTED", "region": "GLB"},
        }
        assert "A_TRANS" not in meta
        assert "A_COMP" not in meta

        plan = [
            detail for *_prefix, detail in index.connection.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT row.alpha_id, row.status, row.region, row.key "
                "FROM registry_entries AS row "
                "WHERE row.status IN (?, ?) "
                "AND row.status IN ('ACTIVE', 'SUBMITTED') "
                "AND row.alpha_id IS NOT NULL AND row.alpha_id != '' "
                "AND NOT EXISTS ("
                "    SELECT 1 FROM registry_entries AS newer "
                "    WHERE newer.alpha_id = row.alpha_id "
                "    AND newer.alpha_id IS NOT NULL AND newer.alpha_id != '' "
                "    AND newer.first_offset > row.first_offset"
                ") "
                "ORDER BY row.first_offset ASC",
                ("ACTIVE", "SUBMITTED"),
            )
        ]
        assert any("USING COVERING INDEX registry_book_status" in step for step in plan), plan
        assert not any("SCAN row" in step or "SCAN registry_entries" in step for step in plan), plan


def test_existing_alpha_ids_uses_covering_index_without_decoding(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("k1", alpha_id="A1"),
        _row("k2", alpha_id="A2"),
        _row("k3", alpha_id="A1", note="second"),
    )
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        with patch.object(index, "_read_entry", side_effect=AssertionError("must not decode")):
            found = index.existing_alpha_ids(["A1", "A2", "MISSING", "", None, "A1"])
        assert found == {"A1", "A2"}
        assert index.existing_alpha_ids([]) == set()

        plan = [
            detail for *_prefix, detail in index.connection.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT DISTINCT alpha_id FROM registry_entries "
                "WHERE alpha_id IN (SELECT value FROM json_each(?)) "
                "AND alpha_id IS NOT NULL AND alpha_id != ''",
                ('["A1","MISSING"]',),
            )
        ]
        assert any("USING COVERING INDEX registry_alpha_near" in step for step in plan), plan
        assert not any("SCAN registry_entries" in step for step in plan), plan


def test_field_usage_entry_count_and_entries_without_fields(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("k1", expression="rank(close + volume)", verdict="keep", mechanism="mom"),
        _row("k2", expression="rank(close)", verdict="drop", mechanism="rev"),
        _row("k3", expression="rank(close + open)", verdict="third", mechanism="other"),
        _row("k_bad", expression="rank((close"),
        _row("k_empty", expression=""),
    )
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        assert index.entry_count() == 5
        usage = index.field_usage(["close", "volume", "unused"], limit_per_field=2)
        assert usage == {
            "close": [
                {"field": "close", "key": "k1", "verdict": "keep", "mechanism": "mom"},
                {"field": "close", "key": "k2", "verdict": "drop", "mechanism": "rev"},
            ],
            "volume": [
                {"field": "volume", "key": "k1", "verdict": "keep", "mechanism": "mom"},
            ],
        }
        assert index.field_usage([], limit_per_field=2) == {}
        assert index.field_usage(["close"], limit_per_field=0) == {}
        fieldless = index.entries_without_fields()
        assert [entry["key"] for entry in fieldless] == ["k_bad", "k_empty"]


def test_diagnostic_alpha_ids_uses_partial_index_without_decoding(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("k1", alpha_id="DIAG1", role="diagnostic"),
        _row("k2", alpha_id="CAND1", role="candidate"),
        _row("k3", alpha_id="DIAG2", role="diagnostic"),
        _row("k4", alpha_id="DIAG1", role="candidate"),
        _row("k5", alpha_id=None, role="diagnostic"),
    )
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        with patch.object(index, "_read_entry", side_effect=AssertionError("must not decode")):
            assert index.diagnostic_alpha_ids() == {"DIAG1", "DIAG2"}
            assert index.diagnostic_alpha_ids(["DIAG1", "CAND1", "MISSING", "", None]) == {"DIAG1"}
            assert index.diagnostic_alpha_ids([]) == set()

        plan = [
            detail for *_prefix, detail in index.connection.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT DISTINCT alpha_id FROM registry_entries "
                "WHERE role = 'diagnostic' AND alpha_id IS NOT NULL AND alpha_id != '' "
                "AND alpha_id IN (SELECT value FROM json_each(?))",
                ('["DIAG1","CAND1"]',),
            )
        ]
        assert any("registry_diagnostic_alpha" in step for step in plan), plan
        assert not any("SCAN registry_entries" in step for step in plan), plan


def test_entries_by_status_uses_partial_index_and_handles_duplicate_alpha_ids(tmp_path):
    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("k1", alpha_id="A1", status="ACTIVE", note="first"),
        _row("k2", alpha_id="A2", status="SUBMITTED"),
        _row("k3", alpha_id="A3", status="ACTIVE"),
        _row("k4", alpha_id="A3", status="UNSUBMITTED"),
        _row("k5", alpha_id="A1", status="ACTIVE", note="latest"),
        _row("k6", alpha_id="A4", status="COMPLETE"),
    )
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        book_rows = index.entries_by_status({"ACTIVE", "SUBMITTED"})
        assert [(row["alpha_id"], row["key"], row["status"]) for row in book_rows] == [
            ("A2", "k2", "SUBMITTED"),
            ("A1", "k5", "ACTIVE"),
        ]
        assert index.entries_by_status(set()) == []

        complete_rows = index.entries_by_status({"COMPLETE"})
        assert [row["alpha_id"] for row in complete_rows] == ["A4"]

        plan = [
            detail for *_prefix, detail in index.connection.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT row.key, row.line_offset, row.line_size, row.role, row.evidence_metadata "
                "FROM registry_entries AS row "
                "WHERE row.status IN (?, ?) "
                "AND row.status IN ('ACTIVE', 'SUBMITTED') "
                "AND row.alpha_id IS NOT NULL AND row.alpha_id != '' "
                "AND NOT EXISTS ("
                "    SELECT 1 FROM registry_entries AS newer "
                "    WHERE newer.alpha_id = row.alpha_id "
                "    AND newer.alpha_id IS NOT NULL AND newer.alpha_id != '' "
                "    AND newer.first_offset > row.first_offset"
                ") "
                "ORDER BY row.first_offset ASC",
                ("ACTIVE", "SUBMITTED"),
            )
        ]
        assert any("registry_book_status" in step for step in plan), plan
        assert not any("SCAN row" in step or "SCAN registry_entries" in step for step in plan), plan


def test_entries_for_alpha_id_earliest_expression_hashes_and_ablations(tmp_path):
    import machine_lib as ml

    path = tmp_path / "registry.jsonl"
    settings = ml.resolve_settings({"region": "USA", "universe": "TOP3000", "delay": 1})
    _append_raw(
        path,
        _row("k1", alpha_id="DUP1", status="COMPLETE", expression="rank(close)",
             settings=settings, metrics={"sharpe": 1.1}, mechanism="first-mech",
             role="diagnostic"),
        _row("k2", alpha_id="DUP1", status="COMPLETE", expression="rank(close)",
             settings=settings, metrics={"sharpe": 1.5}, mechanism="second-mech",
             role="candidate"),
        _row("k3", alpha_id="ABL1", status="COMPLETE", expression="rank(volume)",
             settings=settings, metrics={"sharpe": 0.9}, idea="loo:leg1 of DUP1"),
        _row("k4", alpha_id="ABL2", status="COMPLETE", expression="rank(open)",
             settings=settings, metrics={"sharpe": 0.8}, idea="solo:leg2 of DUP1_OTHER"),
    )
    expr_hash = alpha_registry.expression_hash("rank(close)", "FASTEXPR")
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        all_dup = index.entries_for_alpha_id("DUP1")
        assert [row["key"] for row in all_dup] == ["k1", "k2"]
        assert index.entries_for_alpha_id("") == []

        earliest = index.latest_by_alpha_ids(["DUP1"], earliest=True)
        latest = index.latest_by_alpha_ids(["DUP1"], earliest=False)
        assert earliest["DUP1"]["key"] == "k1"
        assert latest["DUP1"]["key"] == "k2"

        earliest_hash = index.latest_by_expression_hashes([expr_hash], earliest=True)
        latest_hash = index.latest_by_expression_hashes([expr_hash], earliest=False)
        assert earliest_hash[expr_hash]["key"] == "k1"
        assert latest_hash[expr_hash]["key"] == "k2"
        assert index.latest_by_expression_hashes([]) == {}

        ablations = index.ablation_entries_for("DUP1")
        assert [row["key"] for row in ablations] == ["k3"]
        assert index.ablation_entries_for("") == []


def test_load_latest_entries_indexed_fallback_and_direct_jsonl(tmp_path):
    import sqlite3
    from contextlib import nullcontext

    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("k1", alpha_id="A_BOOK", status="ACTIVE", note="old"),
        _row("k2", alpha_id="A_BOOK", status="ACTIVE", note="latest"),
        _row("k3", alpha_id="A_POOL", status="COMPLETE", note="pool"),
        _row("k4", alpha_id=None, status="ERROR", note="key-only"),
    )
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        assert index.active_book_meta(set()) == {}

    # Indexed lookup merges include_statuses and alpha_ids without calling load_entries.
    with patch.object(alpha_registry, "load_entries", side_effect=AssertionError("should use index")):
        indexed = registry_index.load_latest_entries(
            path,
            alpha_ids=["A_POOL"],
            include_statuses={"ACTIVE", "SUBMITTED"},
        )
    assert set(indexed) == {"A_BOOK", "A_POOL"}
    assert indexed["A_BOOK"]["note"] == "latest"
    assert indexed["A_POOL"]["note"] == "pool"

    # Direct JSONL path when both filters are None (does not open indexed_registry).
    with patch.object(alpha_registry, "indexed_registry", side_effect=AssertionError("should read JSONL")):
        direct = registry_index.load_latest_entries(path)
    assert set(direct) == {"A_BOOK", "A_POOL", "k4"}
    assert direct["A_BOOK"]["note"] == "latest"
    assert direct["k4"]["note"] == "key-only"

    # Fallback when indexed_registry returns None or raises sqlite3.Error / OSError.
    with patch.object(alpha_registry, "indexed_registry", return_value=nullcontext(None)):
        assert registry_index.load_latest_entries(path, include_statuses={"ACTIVE"}) == direct
    with patch.object(alpha_registry, "indexed_registry", side_effect=sqlite3.OperationalError("locked")):
        assert registry_index.load_latest_entries(path, alpha_ids=["A_POOL"]) == direct
    with patch.object(alpha_registry, "indexed_registry", side_effect=OSError("io error")):
        assert registry_index.load_latest_entries(path, alpha_ids=["A_POOL"]) == direct


def test_exp_common_reexports_registry_index_settings_signature():
    from research_app import exp_common

    assert exp_common._settings_signature is registry_index.settings_signature


def test_large_float_and_int_metrics_parity_and_lineage_overflow_safety(tmp_path):
    """Finite floats > 2**63 match alpha_registry; huge int metrics & thresholds never raise OverflowError."""
    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("big_float", alpha_id="BF1", metrics={"fitness": 1e20, "sharpe": 2.5}, verdict="candidate"),
        _row("big_int", alpha_id="BI1", metrics={"fitness": 2**100, "sharpe": 1.5}, parent="BF1"),
        _row("normal", alpha_id="N1", metrics={"fitness": 1.2, "sharpe": 1.8}, verdict="candidate"),
    )

    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        # Confirm orphaned registry_block_status index is not created.
        idx_names = {
            row[0] for row in index.connection.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            )
        }
        assert "registry_block_status" not in idx_names

        # Finite float 1e20 matches both SQLite index and Python find_entries.
        res_high = index.list_entries(min_fitness=1e19)
        assert [e["alpha_id"] for e in res_high["entries"]] == ["BF1"]

        # Huge int thresholds (2**100, 10**400, -10**400) never raise OverflowError.
        assert index.list_entries(min_fitness=2**100)["matched"] == 0
        assert index.list_entries(min_fitness=10**400)["matched"] == 0
        assert index.list_entries(min_fitness=-(10**400))["matched"] == 2

        # Lineage projection handles 2**100 fitness cleanly without OverflowError.
        index.prepare_lineage_projection()
        row = index.connection.execute(
            "SELECT full_fitness FROM registry_lineage WHERE alpha_id = 'BI1'"
        ).fetchone()
        assert row == (None,)


def test_is_expression_hash_and_resolve_reference_helpers(tmp_path):
    """is_expression_hash, resolve_reference, and resolve_references match across indexed and fallback paths."""
    import sqlite3
    from contextlib import nullcontext

    for prefix in ("expr2:", "expr:", "text:", "py:"):
        assert alpha_registry.is_expression_hash(f"{prefix}abc123") is True
    for non_hash in ("A1", "key-1", "", None, 123, ["expr2:abc"]):
        assert alpha_registry.is_expression_hash(non_hash) is False

    path = tmp_path / "registry.jsonl"
    close_hash = alpha_registry.expression_hash("rank(close)", "FASTEXPR")
    vol_hash = alpha_registry.expression_hash("rank(volume)", "FASTEXPR")
    _append_raw(
        path,
        _row("k1", alpha_id="A1", expression="rank(close)", expression_hash=close_hash, note="first"),
        _row("k2", alpha_id="A1", expression="rank(close)", expression_hash=close_hash, note="second"),
        _row("k3", alpha_id="A2", expression="rank(volume)", expression_hash=vol_hash, note="vol"),
    )

    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        assert index.resolve_reference("k2")["note"] == "second"
        assert index.resolve_reference("A1")["key"] == "k1"
        assert index.resolve_reference(close_hash)["key"] == "k1"
        assert index.resolve_reference(vol_hash)["key"] == "k3"
        assert index.resolve_reference("MISSING") is None
        assert index.resolve_reference("expr2:missing") is None
        assert index.resolve_reference("") is None
        assert index.resolve_reference(None) is None

    # Empty references short-circuit without touching index or JSONL.
    with (
        patch.object(alpha_registry, "indexed_registry", side_effect=AssertionError("should not open index")),
        patch.object(alpha_registry, "load_entries", side_effect=AssertionError("should not read JSONL")),
    ):
        assert registry_index.resolve_references(path, []) == {}
        assert registry_index.resolve_references(path, None) == {}

    # Bare string is treated as a single reference rather than split into characters.
    single = registry_index.resolve_references(path, "A1")
    assert list(single.keys()) == ["A1"]
    assert single["A1"]["key"] == "k1"

    refs = ["k2", "A1", "k2", close_hash, "MISSING", "expr2:missing", "A1"]
    with patch.object(alpha_registry, "load_entries", side_effect=AssertionError("should use index")):
        indexed = registry_index.resolve_references(path, refs)

    assert list(indexed.keys()) == ["k2", "A1", close_hash, "MISSING", "expr2:missing"]
    assert indexed["k2"]["note"] == "second"
    assert indexed["A1"]["key"] == "k1"
    assert indexed[close_hash]["key"] == "k1"
    assert indexed["MISSING"] is None
    assert indexed["expr2:missing"] is None

    with patch.object(alpha_registry, "indexed_registry", return_value=nullcontext(None)):
        assert registry_index.resolve_references(path, refs) == indexed
    with patch.object(alpha_registry, "indexed_registry", side_effect=sqlite3.OperationalError("locked")):
        assert registry_index.resolve_references(path, refs) == indexed
    with patch.object(alpha_registry, "indexed_registry", side_effect=OSError("io error")):
        assert registry_index.resolve_references(path, refs) == indexed


def test_load_latest_entries_require_alpha_id_prevents_key_only_clobber(tmp_path):
    """require_alpha_id=True prevents colliding key-only rows from clobbering alpha_id entries."""
    from contextlib import nullcontext

    path = tmp_path / "registry.jsonl"
    _append_raw(
        path,
        _row("k1", alpha_id="A1", status="ACTIVE", expression="rank(close)", note="real"),
        _row("A1", alpha_id=None, status="ACTIVE", expression="rank(open)", note="key-collision"),
        _row("K_ONLY", alpha_id=None, status="ACTIVE", expression="rank(low)", note="key-only"),
    )

    indexed = registry_index.load_latest_entries(path, include_statuses=("ACTIVE",), require_alpha_id=True)
    direct = registry_index.load_latest_entries(path, require_alpha_id=True)
    with patch.object(alpha_registry, "indexed_registry", return_value=nullcontext(None)):
        fallback = registry_index.load_latest_entries(path, alpha_ids=["A1"], require_alpha_id=True)

    assert list(indexed.keys()) == ["A1"]
    assert indexed["A1"]["note"] == "real"
    assert direct == indexed
    assert fallback == indexed


def test_append_batch_collapses_fsync_to_once_before_refresh_under_lock(tmp_path):
    """append_batch performs a single fsync under lock before refreshing the index."""
    import os

    import cache_store

    path = tmp_path / "registry.jsonl"
    events = []
    real_fsync = os.fsync
    real_refresh = registry_index.RegistryIndex.refresh_after_append
    lock_held = False
    real_lock = cache_store.file_lock

    from contextlib import contextmanager

    @contextmanager
    def tracked_lock(lock_path, *args, **kwargs):
        nonlocal lock_held
        with real_lock(lock_path, *args, **kwargs):
            lock_held = True
            try:
                yield
            finally:
                lock_held = False

    def tracked_fsync(fd):
        events.append(("fsync", lock_held))
        return real_fsync(fd)

    def tracked_refresh(self):
        events.append(("refresh", lock_held))
        return real_refresh(self)

    with patch.object(cache_store, "file_lock", side_effect=tracked_lock), \
         patch.object(os, "fsync", side_effect=tracked_fsync), \
         patch.object(registry_index.RegistryIndex, "refresh_after_append", tracked_refresh):
        with alpha_registry.append_batch(path) as (_, append):
            for i in range(8):
                append(_row(f"k{i}", alpha_id=f"A{i}", expression=f"rank(f{i})"))

    assert events == [("fsync", True), ("refresh", True)]
    assert len(alpha_registry.load_entries(path)) == 8


def test_append_batch_mid_batch_error_still_fsyncs_and_indexes_prior_rows(tmp_path):
    """Rows written before an exception inside append_batch are fsynced and indexed."""
    import os

    path = tmp_path / "registry.jsonl"
    fsync_calls = []
    real_fsync = os.fsync

    def tracked_fsync(fd):
        fsync_calls.append(fd)
        return real_fsync(fd)

    with patch.object(os, "fsync", side_effect=tracked_fsync):
        try:
            with alpha_registry.append_batch(path) as (_, append):
                append(_row("k1", alpha_id="A1", expression="rank(close)"))
                append(_row("k2", alpha_id="A2", expression="rank(open)"))
                raise RuntimeError("boom after two writes")
        except RuntimeError:
            pass

    assert len(fsync_calls) == 1
    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        assert index.existing_alpha_ids(["A1", "A2"]) == {"A1", "A2"}


def test_indexed_registry_uses_lock_free_snapshot_when_current_and_falls_back_when_stale(tmp_path):
    """Clean readers open a read-only WAL snapshot without waiting on the append lock."""
    import cache_store

    path = tmp_path / "registry.jsonl"
    with alpha_registry.append_batch(path) as (_, append):
        append(_row("k1", alpha_id="A1", expression="rank(close)"))

    # Verify open_index configures synchronous = NORMAL (1) on the rebuildable WAL index.
    with cache_store.file_lock(str(path) + ".lock"), registry_index.open_index(path) as idx:
        assert idx is not None
        assert idx.connection.execute("PRAGMA synchronous").fetchone()[0] == 1

    # While another holder owns path + ".lock" without modifying the file yet,
    # a clean reader must succeed via open_index_snapshot without blocking or acquiring the lock.
    with cache_store.file_lock(str(path) + ".lock"):
        with patch.object(
            cache_store,
            "file_lock",
            side_effect=AssertionError("clean snapshot reader must not acquire append lock"),
        ):
            with alpha_registry.indexed_registry(path) as index:
                assert index is not None
                assert index.entry("k1")["alpha_id"] == "A1"

    # Once JSONL advances on disk, indexed_registry must fall back to the locked refresh path.
    _append_raw(path, _row("k2", alpha_id="A2", expression="rank(open)"))
    lock_calls = []
    real_lock = cache_store.file_lock

    def counting_lock(*args, **kwargs):
        lock_calls.append(args[0])
        return real_lock(*args, **kwargs)

    with patch.object(cache_store, "file_lock", side_effect=counting_lock):
        with alpha_registry.indexed_registry(path) as index:
            assert index is not None
            assert index.entry("k2")["alpha_id"] == "A2"
    assert lock_calls == [str(path) + ".lock"]
