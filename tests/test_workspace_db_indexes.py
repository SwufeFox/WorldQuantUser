"""Tests for workspace.db secondary indexes, run_alphas table, and indexed queries."""

from __future__ import annotations

import json
import sqlite3

import workspace_db
from research_app import harvest


def _legacy_runs_for_alpha(conn, alpha_id):
    rows = conn.execute(
        "SELECT doc_json FROM runs WHERE instr(doc_json, ?) > 0",
        (json.dumps(alpha_id, ensure_ascii=False),),
    ).fetchall()
    matches = []
    for row in rows:
        doc = json.loads(row[0])
        full_id = doc.get("full_alpha_id")
        if full_id:
            if full_id == alpha_id:
                matches.append(doc)
            continue
        shelf = doc.get("shelf_entry") or {}
        if doc.get("alpha_id") == alpha_id or shelf.get("alpha_id") == alpha_id or any(
            item.get("alpha_id") == alpha_id
            for key in ("full_records", "records", "rows", "selected_arms")
            for item in (doc.get(key) or [])
            if isinstance(item, dict)
        ):
            matches.append(doc)
    return matches


def _legacy_runs_by_prefix(conn, prefix, *, state=None, limit=None):
    state_filter = "state = :state AND" if state else ""
    rows = conn.execute(
        f"""
        WITH page AS (
            SELECT run_id, updated_at, count(*) OVER () AS total
            FROM runs WHERE {state_filter}
                (instr(run_id, :prefix) = 1 OR instr(json_extract(doc_json, '$.name'), :prefix) = 1)
            ORDER BY updated_at DESC, run_id ASC LIMIT :size
        )
        SELECT page.total, runs.doc_json FROM page JOIN runs USING (run_id)
        ORDER BY page.updated_at DESC, page.run_id ASC
        """,
        {"state": state, "prefix": prefix, "size": limit or -1},
    ).fetchall()
    total = rows[0][0] if rows else 0
    docs = [json.loads(payload) for _, payload in rows]
    return total, docs


def _create_v2_db(research_dir, docs):
    path = workspace_db.db_path(research_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE kv_config (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE runs (
                run_id TEXT PRIMARY KEY,
                name TEXT,
                state TEXT NOT NULL,
                track TEXT,
                request_fingerprint TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                next_wake_at REAL,
                stalled INTEGER NOT NULL DEFAULT 0,
                sched_json TEXT,
                doc_json TEXT NOT NULL
            );
            CREATE INDEX idx_runs_state_updated ON runs(state, updated_at DESC);
            CREATE INDEX idx_runs_fingerprint ON runs(request_fingerprint);
            CREATE TABLE run_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                at TEXT NOT NULL,
                run_id TEXT NOT NULL,
                from_state TEXT,
                to_state TEXT NOT NULL,
                trigger TEXT NOT NULL,
                detail_json TEXT
            );
            CREATE TABLE slot_journals (
                account_fingerprint TEXT PRIMARY KEY,
                journal_json TEXT NOT NULL,
                quota_json TEXT,
                updated_at REAL NOT NULL
            );
            CREATE TABLE labs_tickets (
                ticket_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                trigger_rule TEXT NOT NULL,
                region TEXT NOT NULL,
                universe TEXT NOT NULL,
                delay INTEGER NOT NULL,
                dataset TEXT,
                fields_json TEXT NOT NULL,
                questions_json TEXT NOT NULL,
                expected_metrics_json TEXT NOT NULL,
                branches_json TEXT NOT NULL,
                notebook_snippet TEXT NOT NULL,
                source_run_id TEXT,
                resolution_json TEXT,
                selected_branch TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                resolved_at TEXT
            );
            PRAGMA user_version = 2;
            COMMIT;
            """
        )
        for doc in docs:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, name, state, track, request_fingerprint,
                    created_at, updated_at, next_wake_at, stalled, sched_json, doc_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["run_id"],
                    doc.get("name"),
                    doc["state"],
                    doc.get("track"),
                    doc.get("request_fingerprint"),
                    doc["created_at"],
                    doc["updated_at"],
                    doc.get("next_wake_at"),
                    int(bool(doc.get("stalled", False))),
                    None,
                    json.dumps(doc),
                ),
            )
    finally:
        conn.close()


def test_schema_v2_to_v3_migration_backfills_and_is_idempotent(tmp_path):
    docs = [
        {
            "run_id": "usa-alpha-20261201000000-aaa",
            "name": "USA Momentum",
            "state": "GATE_TRIAGE",
            "created_at": "2026-12-01T00:00:00Z",
            "updated_at": "2026-12-01T01:00:00Z",
            "settings": {"region": "usa"},
            "arms": [{"expression": "rank(close)", "settings": {"region": "USA"}}],
            "rows": [{"label": "arm1", "alpha_id": "USA_A1"}],
        },
        {
            "run_id": "full-alpha-20261201000100-bbb",
            "name": "Full Override",
            "state": "COMPLETED",
            "created_at": "2026-12-01T00:01:00Z",
            "updated_at": "2026-12-01T02:00:00Z",
            "settings": {"region": "GLB"},
            "full_alpha_id": "FULL_OWNER",
            "arms": [{"expression": "rank(open)"}],
            "rows": [{"label": "arm1", "alpha_id": "QUICK_ROW"}],
        },
    ]
    _create_v2_db(tmp_path, docs)

    # First connection migrates v2 -> v4.
    with workspace_db.connect(tmp_path, create=False) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == workspace_db._SCHEMA_VERSION
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
        assert {"name", "region", "sched_json", "summary_json"}.issubset(cols)
        regions = {row["run_id"]: row["region"] for row in conn.execute("SELECT run_id, region FROM runs")}
        assert regions == {
            "usa-alpha-20261201000000-aaa": "USA",
            "full-alpha-20261201000100-bbb": "GLB",
        }
        alpha_rows = conn.execute(
            "SELECT run_id, alpha_id, is_owner, in_rows, row_order, region, label, expression "
            "FROM run_alphas ORDER BY run_id, row_order"
        ).fetchall()
        assert [dict(r) for r in alpha_rows] == [
            {
                "run_id": "full-alpha-20261201000100-bbb",
                "alpha_id": "FULL_OWNER",
                "is_owner": 1,
                "in_rows": 0,
                "row_order": -1,
                "region": "GLB",
                "label": "",
                "expression": "",
            },
            {
                "run_id": "full-alpha-20261201000100-bbb",
                "alpha_id": "QUICK_ROW",
                "is_owner": 0,
                "in_rows": 1,
                "row_order": 0,
                "region": "GLB",
                "label": "arm1",
                "expression": "rank(open)",
            },
            {
                "run_id": "usa-alpha-20261201000000-aaa",
                "alpha_id": "USA_A1",
                "is_owner": 1,
                "in_rows": 1,
                "row_order": 0,
                "region": "usa",
                "label": "arm1",
                "expression": "rank(close)",
            },
        ]

    # Subsequent connection is idempotent.
    with workspace_db.connect(tmp_path, create=False) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == workspace_db._SCHEMA_VERSION
        assert conn.execute("SELECT COUNT(*) FROM run_alphas").fetchone()[0] == 3

    # Foreign key ON DELETE CASCADE cleans up run_alphas when a run is deleted.
    with workspace_db.immediate_tx(tmp_path) as conn:
        conn.execute("DELETE FROM runs WHERE run_id = ?", ("full-alpha-20261201000100-bbb",))
    with workspace_db.connect(tmp_path, create=False) as conn:
        remaining = [row["alpha_id"] for row in conn.execute("SELECT alpha_id FROM run_alphas")]
        assert remaining == ["USA_A1"]


def test_minimal_v0_fixture_upgrades_cleanly_to_v3(tmp_path):
    db_file = tmp_path / "workspace.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        "CREATE TABLE runs (run_id TEXT PRIMARY KEY, state TEXT, created_at TEXT, updated_at TEXT, doc_json TEXT)"
    )
    doc = {
        "name": "Minimal Fixture",
        "settings": {"region": "eur"},
        "arms": [{"expression": "ts_rank(close, 5)"}],
        "rows": [{"label": "a1", "alpha_id": "EUR_MIN1"}],
    }
    conn.execute(
        "INSERT INTO runs VALUES (?, ?, ?, ?, ?)",
        ("min-run-20261201000000-aaa", "GATE_TRIAGE", "2026-12-01T00:00:00Z", "2026-12-01T00:05:00Z", json.dumps(doc)),
    )
    conn.commit()
    conn.close()

    items, active = harvest._scan_workspace_runs(db_file, region="EUR")
    assert active == []
    assert items == [{
        "run": "min-run",
        "region": "eur",
        "label": "a1",
        "alpha_id": "EUR_MIN1",
        "expression": "ts_rank(close, 5)",
    }]
    with workspace_db.connect(tmp_path, create=False) as c2:
        assert c2.execute("PRAGMA user_version").fetchone()[0] == workspace_db._SCHEMA_VERSION
        row = c2.execute("SELECT name, region FROM runs WHERE run_id = ?", ("min-run-20261201000000-aaa",)).fetchone()
        assert row["name"] == "Minimal Fixture"
        assert row["region"] == "EUR"


def test_runs_for_alpha_ownership_and_update_parity(tmp_path):
    docs = [
        {
            "run_id": "run-full-precedence",
            "state": "COMPLETED",
            "created_at": "2026-12-01T00:00:00Z",
            "updated_at": "2026-12-01T00:00:00Z",
            "full_alpha_id": "FULL_ONLY",
            "alpha_id": "SHADOWED_DIRECT",
            "shelf_entry": {"alpha_id": "SHADOWED_SHELF"},
            "full_records": [{"alpha_id": "SHADOWED_FULL_REC"}],
            "records": [{"alpha_id": "SHADOWED_REC"}],
            "rows": [{"label": "a1", "alpha_id": "SHADOWED_ROW"}],
            "selected_arms": [{"alpha_id": "SHADOWED_SEL"}],
        },
        {
            "run_id": "run-multi-sources",
            "state": "GATE_TRIAGE",
            "created_at": "2026-12-01T00:01:00Z",
            "updated_at": "2026-12-01T00:01:00Z",
            "alpha_id": "OWN_DIRECT",
            "shelf_entry": {"alpha_id": "OWN_SHELF"},
            "full_records": [{"alpha_id": "OWN_FULL_REC"}],
            "records": [{"alpha_id": "OWN_REC"}],
            "rows": [{"label": "r1", "alpha_id": "OWN_ROW"}],
            "selected_arms": [{"alpha_id": "OWN_SEL"}],
            "evidence": {"notes": "mentions FULL_ONLY and EVIDENCE_MENTION"},
        },
        {
            "run_id": "run-evidence-only",
            "state": "DROPPED",
            "created_at": "2026-12-01T00:02:00Z",
            "updated_at": "2026-12-01T00:02:00Z",
            "evidence": {"related": ["OWN_ROW", "EVIDENCE_MENTION"]},
        },
    ]
    for doc in docs:
        workspace_db.upsert_run(doc, research_dir=tmp_path)

    probe_ids = [
        "FULL_ONLY",
        "SHADOWED_DIRECT",
        "SHADOWED_SHELF",
        "SHADOWED_FULL_REC",
        "SHADOWED_REC",
        "SHADOWED_ROW",
        "SHADOWED_SEL",
        "OWN_DIRECT",
        "OWN_SHELF",
        "OWN_FULL_REC",
        "OWN_REC",
        "OWN_ROW",
        "OWN_SEL",
        "EVIDENCE_MENTION",
        "MISSING_ID",
    ]
    with workspace_db.connect(tmp_path, create=False) as conn:
        for aid in probe_ids:
            expected = sorted(d["run_id"] for d in _legacy_runs_for_alpha(conn, aid))
            actual = sorted(d["run_id"] for d in workspace_db.runs_for_alpha(aid, research_dir=tmp_path))
            assert actual == expected, f"mismatch for {aid}: {actual} != {expected}"

    # Updating a run replaces its run_alphas entries cleanly.
    updated = dict(docs[1], full_alpha_id="PROMOTED_FULL")
    workspace_db.upsert_run(updated, research_dir=tmp_path)
    assert [d["run_id"] for d in workspace_db.runs_for_alpha("PROMOTED_FULL", research_dir=tmp_path)] == ["run-multi-sources"]
    assert workspace_db.runs_for_alpha("OWN_ROW", research_dir=tmp_path) == []


def test_runs_by_prefix_parity_and_unicode_edge_cases(tmp_path):
    docs = [
        {"run_id": "alpha-01", "name": "Alpha Signal", "state": "GATE_TRIAGE", "created_at": "2026-12-01T00:01:00Z", "updated_at": "2026-12-01T00:05:00Z"},
        {"run_id": "alpha-02", "name": "alpha lower", "state": "COMPLETED", "created_at": "2026-12-01T00:02:00Z", "updated_at": "2026-12-01T00:04:00Z"},
        {"run_id": "beta-01", "name": "Alpha Named Beta", "state": "GATE_TRIAGE", "created_at": "2026-12-01T00:03:00Z", "updated_at": "2026-12-01T00:06:00Z"},
        {"run_id": "gamma-01", "name": None, "state": "GATE_TRIAGE", "created_at": "2026-12-01T00:04:00Z", "updated_at": "2026-12-01T00:07:00Z"},
        {"run_id": "sur-\ud7ff-run", "name": "Surrogate Edge", "state": "COMPLETED", "created_at": "2026-12-01T00:05:00Z", "updated_at": "2026-12-01T00:08:00Z"},
        {"run_id": "max-a\U0010ffff-1", "name": "Max Carry", "state": "COMPLETED", "created_at": "2026-12-01T00:06:00Z", "updated_at": "2026-12-01T00:09:00Z"},
        {"run_id": "\U0010ffff-top", "name": "\U0010ffff-name", "state": "COMPLETED", "created_at": "2026-12-01T00:07:00Z", "updated_at": "2026-12-01T00:10:00Z"},
    ]
    for doc in docs:
        workspace_db.upsert_run(doc, research_dir=tmp_path)

    cases = [
        ("", None, None),
        ("", "GATE_TRIAGE", 2),
        ("alpha", None, None),
        ("Alpha", None, None),
        ("Alpha", "GATE_TRIAGE", 1),
        ("alpha-01", None, None),
        ("sur-\ud7ff", None, None),
        ("max-a\U0010ffff", None, None),
        ("\U0010ffff", None, None),
        ("nonexistent", None, 10),
    ]
    with workspace_db.connect(tmp_path, create=False) as conn:
        for prefix, state, limit in cases:
            exp_total, exp_docs = _legacy_runs_by_prefix(conn, prefix, state=state, limit=limit)
            got_total, got_docs = workspace_db.runs_by_prefix(prefix, state=state, limit=limit, research_dir=tmp_path)
            assert got_total == exp_total, (prefix, state, limit)
            assert [d["run_id"] for d in got_docs] == [d["run_id"] for d in exp_docs], (prefix, state, limit)


def test_harvest_scan_filters_fallback_and_skips_inactive_doc_json(tmp_path, monkeypatch):
    docs = [
        {
            "run_id": "batch-usa-20261201000100-aaa",
            "state": "GATE_TRIAGE",
            "created_at": "2026-12-01T00:01:00Z",
            "updated_at": "2026-12-01T00:10:00Z",
            "settings": {"region": "USA"},
            "arms": [{"expression": "e_usa1"}, {"expression": "e_usa2"}],
            "rows": [
                {"label": "u1", "alpha_id": "USA_1"},
                {"label": "u2", "alpha_id": "USA_2"},
            ],
            "large_blob": "Z" * 2048,
        },
        {
            "run_id": "batch-mixed-20261201000200-bbb",
            "state": "COMPLETED",
            "created_at": "2026-12-01T00:02:00Z",
            "updated_at": "2026-12-01T00:11:00Z",
            "settings": {},
            "arms": [
                {"expression": "e_mix_usa", "settings": {"region": "USA"}},
                {"expression": "e_mix_eur", "settings": {"region": "EUR"}},
                {"expression": "e_mix_none", "settings": {}},
            ],
            "rows": [
                {"label": "m_usa", "alpha_id": "MIX_USA"},
                {"label": "m_eur", "alpha_id": "MIX_EUR"},
                {"label": "m_none", "alpha_id": "MIX_NONE"},
            ],
        },
        {
            "run_id": "batch-cancel-20261201000300-ccc",
            "state": "CANCELLED",
            "created_at": "2026-12-01T00:03:00Z",
            "updated_at": "2026-12-01T00:12:00Z",
            "settings": {"region": "USA"},
            "arms": [{"expression": "e_cancel"}],
            "rows": [{"label": "c1", "alpha_id": "CANCEL_1"}],
        },
        {
            "run_id": "batch-active-20261201000400-ddd",
            "state": "AUTO_QUICK_SIM",
            "created_at": "2026-12-01T00:04:00Z",
            "updated_at": "2026-12-01T00:13:00Z",
            "settings": {"region": "USA"},
            "execution": {"accepted": 4, "finished": 1, "total": 6},
            "arms": [{"expression": "e_act"}],
            "rows": [],
        },
    ]
    for doc in docs:
        workspace_db.upsert_run(doc, research_dir=tmp_path)

    db_file = workspace_db.db_path(tmp_path)

    decoded = []
    real_loads = json.loads

    def spy_loads(raw, *args, **kwargs):
        decoded.append(raw)
        return real_loads(raw, *args, **kwargs)

    monkeypatch.setattr(workspace_db.json, "loads", spy_loads)

    with workspace_db.keepalive(tmp_path):
        items, active = harvest._scan_workspace_runs(db_file, prefix="batch-", region="usa")

    # Only the 1 active run's compact summary_json should have been decoded (not full doc_json).
    assert len(decoded) == 1
    assert '"accepted": 4' in decoded[0]
    assert "e_act" not in decoded[0]
    assert all("large_blob" not in payload for payload in decoded)

    assert [it["alpha_id"] for it in items] == ["MIX_USA", "MIX_NONE", "USA_1", "USA_2"]
    assert [a["run_id"] for a in active] == ["batch-active-20261201000400-ddd"]
    assert active[0]["accepted"] == 4 and active[0]["finished"] == 1 and active[0]["total"] == 6

    # include_cancelled=True brings in CANCEL_1.
    items_all, _ = harvest._scan_workspace_runs(db_file, prefix="batch-", region="USA", include_cancelled=True)
    assert "CANCEL_1" in [it["alpha_id"] for it in items_all]

    # limit_runs caps the number of runs scanned.
    items_limited, active_limited = harvest._scan_workspace_runs(db_file, prefix="batch-", region="USA", limit_runs=1)
    assert items_limited == []
    assert [a["run_id"] for a in active_limited] == ["batch-active-20261201000400-ddd"]


def test_explain_query_plan_uses_index_search_for_all_three_queries(tmp_path):
    for i in range(40):
        reg = ("USA", "EUR", "GLB", "ASI")[i % 4]
        workspace_db.upsert_run(
            {
                "run_id": f"run-{reg.lower()}-{i:03d}-20261201000000-aaa",
                "name": f"Name-{reg}-{i:03d}",
                "state": "GATE_TRIAGE" if i % 5 else "AUTO_QUICK_SIM",
                "created_at": f"2026-12-01T00:{i:02d}:00Z",
                "updated_at": f"2026-12-01T01:{i:02d}:00Z",
                "settings": {"region": reg},
                "arms": [{"expression": f"rank(close) + {i}"}],
                "rows": [{"label": "a1", "alpha_id": f"ALPHA_{i:03d}"}],
            },
            research_dir=tmp_path,
        )

    with workspace_db.connect(tmp_path, create=False) as conn:
        # 1. runs_by_prefix plan
        prefix_plan = [
            row["detail"]
            for row in conn.execute(
                """
                EXPLAIN QUERY PLAN
                WITH matched AS (
                    SELECT run_id, updated_at FROM runs
                    WHERE run_id >= :prefix AND run_id < :upper
                    UNION
                    SELECT run_id, updated_at FROM runs
                    WHERE name >= :prefix AND name < :upper
                ),
                page AS (
                    SELECT run_id, updated_at, count(*) OVER () AS total
                    FROM matched
                    ORDER BY updated_at DESC, run_id ASC LIMIT :size
                )
                SELECT page.total, runs.doc_json FROM page JOIN runs USING (run_id)
                ORDER BY page.updated_at DESC, page.run_id ASC
                """,
                {"prefix": "Name-USA-", "upper": "Name-USA.", "size": 10},
            )
        ]
        assert any("SEARCH runs USING" in line and "idx_runs_name" in line for line in prefix_plan), prefix_plan
        assert not any("SCAN runs" in line for line in prefix_plan), prefix_plan

        # 2. runs_for_alpha plan
        alpha_plan = [
            row["detail"]
            for row in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT r.doc_json
                FROM run_alphas AS ra
                JOIN runs AS r ON r.run_id = ra.run_id
                WHERE ra.alpha_id = ? AND ra.is_owner = 1
                """,
                ("ALPHA_010",),
            )
        ]
        assert any("SEARCH ra USING INDEX idx_run_alphas_alpha_owner" in line for line in alpha_plan), alpha_plan
        assert not any("SCAN runs" in line or "SCAN r " in line for line in alpha_plan), alpha_plan

        # 3. Region-filtered harvest plan
        harvest_plan = [
            row["detail"]
            for row in conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT r.run_id, ra.region, ra.label, ra.alpha_id, ra.expression
                FROM runs AS r
                JOIN run_alphas AS ra ON ra.run_id = r.run_id
                WHERE r.region IN (:region_upper, '') AND r.state != 'CANCELLED'
                  AND ra.in_rows = 1 AND (ra.region = '' OR UPPER(ra.region) = :region_upper)
                ORDER BY r.created_at DESC, r.rowid ASC, ra.row_order ASC
                """,
                {"region_upper": "USA"},
            )
        ]
        assert any("SEARCH r USING" in line and "idx_runs_region_created" in line for line in harvest_plan), harvest_plan
        assert any("SEARCH ra USING" in line and "idx_run_alphas_run_rows" in line for line in harvest_plan), harvest_plan
        assert not any("SCAN r" in line or "SCAN runs" in line for line in harvest_plan), harvest_plan


def _create_v3_db(research_dir, docs):
    path = workspace_db.db_path(research_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.executescript(
            """
            BEGIN IMMEDIATE;
            CREATE TABLE kv_config (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE runs (
                run_id TEXT PRIMARY KEY,
                name TEXT,
                state TEXT NOT NULL,
                track TEXT,
                request_fingerprint TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                next_wake_at REAL,
                stalled INTEGER NOT NULL DEFAULT 0,
                sched_json TEXT,
                region TEXT NOT NULL DEFAULT '',
                doc_json TEXT NOT NULL
            );
            CREATE TABLE run_alphas (
                run_id TEXT NOT NULL,
                alpha_id TEXT NOT NULL,
                is_owner INTEGER NOT NULL DEFAULT 0,
                in_rows INTEGER NOT NULL DEFAULT 0,
                row_order INTEGER NOT NULL DEFAULT -1,
                region TEXT NOT NULL DEFAULT '',
                label TEXT NOT NULL DEFAULT '',
                expression TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (run_id, alpha_id, row_order),
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );
            CREATE INDEX idx_runs_state_updated ON runs(state, updated_at DESC);
            CREATE INDEX idx_runs_fingerprint ON runs(request_fingerprint);
            CREATE INDEX idx_runs_name ON runs(name);
            CREATE INDEX idx_runs_region_created ON runs(region, created_at DESC, run_id, state);
            CREATE INDEX idx_run_alphas_alpha_owner ON run_alphas(alpha_id, is_owner);
            CREATE INDEX idx_run_alphas_run_rows ON run_alphas(run_id, in_rows, row_order, alpha_id, region, label, expression);
            PRAGMA user_version = 3;
            COMMIT;
            """
        )
        for doc in docs:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, name, state, track, request_fingerprint,
                    created_at, updated_at, next_wake_at, stalled, sched_json, region, doc_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["run_id"],
                    doc.get("name"),
                    doc["state"],
                    doc.get("track"),
                    doc.get("request_fingerprint"),
                    doc["created_at"],
                    doc["updated_at"],
                    doc.get("next_wake_at"),
                    int(bool(doc.get("stalled", False))),
                    None,
                    doc.get("region", ""),
                    json.dumps(doc),
                ),
            )
    finally:
        conn.close()


def test_schema_v3_to_v5_upgrade_skips_run_alphas_backfill_and_creates_ordering_indexes(tmp_path, monkeypatch):
    docs = [
        {
            "run_id": "v3-run-b",
            "name": "Run B",
            "state": "GATE_TRIAGE",
            "request_fingerprint": "fp-b",
            "created_at": "2026-12-01T00:00:00Z",
            "updated_at": "2026-12-01T01:00:00Z",
            "region": "USA",
        },
        {
            "run_id": "v3-run-a",
            "name": "Run A",
            "state": "GATE_TRIAGE",
            "request_fingerprint": "fp-a",
            "created_at": "2026-12-01T00:01:00Z",
            "updated_at": "2026-12-01T01:00:00Z",
            "region": "EUR",
        },
    ]
    _create_v3_db(tmp_path, docs)

    run_alphas_calls = []
    real_replace = workspace_db._replace_run_alphas

    def spy_replace(*args, **kwargs):
        run_alphas_calls.append(args)
        return real_replace(*args, **kwargs)

    monkeypatch.setattr(workspace_db, "_replace_run_alphas", spy_replace)

    with workspace_db.connect(tmp_path, create=False) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == workspace_db._SCHEMA_VERSION
        assert run_alphas_calls == [], "v3 -> v5 upgrade must not rebuild run_alphas rows"
        assert conn.execute("SELECT COUNT(*) FROM runs WHERE summary_json IS NULL").fetchone()[0] == 0

        updated_id_cols = [
            (row["name"], row["desc"])
            for row in conn.execute("PRAGMA index_xinfo(idx_runs_updated_id)")
            if row["key"]
        ]
        assert updated_id_cols == [("updated_at", 1), ("run_id", 0)]

        state_updated_cols = [
            (row["name"], row["desc"])
            for row in conn.execute("PRAGMA index_xinfo(idx_runs_state_updated)")
            if row["key"]
        ]
        assert state_updated_cols == [("state", 0), ("updated_at", 1), ("run_id", 0)]

    # Subsequent connection is idempotent and decodes zero doc_json rows.
    decoded = []
    real_loads = json.loads

    def spy_loads(raw, *args, **kwargs):
        decoded.append(raw)
        return real_loads(raw, *args, **kwargs)

    monkeypatch.setattr(workspace_db.json, "loads", spy_loads)
    with workspace_db.connect(tmp_path, create=False) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == workspace_db._SCHEMA_VERSION
        assert decoded == []


def test_list_request_fingerprints_and_explain_query_plans_v4(tmp_path, monkeypatch):
    # Missing DB returns empty list without creating workspace.db.
    assert workspace_db.list_request_fingerprints(research_dir=tmp_path) == []
    assert not workspace_db.db_path(tmp_path).exists()

    docs = [
        {
            "run_id": "run-tie-b",
            "state": "GATE_TRIAGE",
            "request_fingerprint": "fp-1",
            "created_at": "2026-12-01T00:00:00Z",
            "updated_at": "2026-12-01T02:00:00Z",
        },
        {
            "run_id": "run-tie-a",
            "state": "GATE_TRIAGE",
            "request_fingerprint": "fp-1",
            "created_at": "2026-12-01T00:01:00Z",
            "updated_at": "2026-12-01T02:00:00Z",
        },
        {
            "run_id": "run-empty-fp",
            "state": "COMPLETED",
            "request_fingerprint": "",
            "created_at": "2026-12-01T00:02:00Z",
            "updated_at": "2026-12-01T01:00:00Z",
        },
        {
            "run_id": "run-null-fp",
            "state": "COMPLETED",
            "created_at": "2026-12-01T00:03:00Z",
            "updated_at": "2026-12-01T03:00:00Z",
        },
        {
            "run_id": "run-fp-2",
            "state": "ARCHIVED",
            "request_fingerprint": "fp-2",
            "created_at": "2026-12-01T00:04:00Z",
            "updated_at": "2026-12-01T02:00:00Z",
        },
    ]
    for doc in docs:
        workspace_db.upsert_run(doc, research_dir=tmp_path)

    # Deterministic tie-breaking: updated_at DESC, run_id ASC.
    counts, (all_runs, triage_runs) = workspace_db.run_overview(
        groups=[None, ["GATE_TRIAGE"]], limit=50, research_dir=tmp_path
    )
    assert counts == {"ARCHIVED": 1, "COMPLETED": 2, "GATE_TRIAGE": 2}
    assert [d["run_id"] for d in all_runs] == [
        "run-null-fp",
        "run-fp-2",
        "run-tie-a",
        "run-tie-b",
        "run-empty-fp",
    ]
    assert [d["run_id"] for d in triage_runs] == ["run-tie-a", "run-tie-b"]

    # list_request_fingerprints returns distinct non-empty fingerprints without decoding doc_json.
    decoded = []
    real_loads = json.loads

    def spy_loads(raw, *args, **kwargs):
        decoded.append(raw)
        return real_loads(raw, *args, **kwargs)

    monkeypatch.setattr(workspace_db.json, "loads", spy_loads)
    fps = workspace_db.list_request_fingerprints(research_dir=tmp_path)
    assert set(fps) == {"fp-1", "fp-2"}
    assert len(fps) == 2
    assert decoded == []

    # Verify EXPLAIN QUERY PLAN for unfiltered run_overview, single-state run_overview, and list_request_fingerprints.
    with workspace_db.connect(tmp_path, create=False) as conn:
        unfiltered_plan = [
            row["detail"]
            for row in conn.execute(
                "EXPLAIN QUERY PLAN SELECT doc_json FROM runs ORDER BY updated_at DESC, run_id ASC LIMIT ?",
                (50,),
            )
        ]
        assert any("SCAN runs USING INDEX idx_runs_updated_id" in line for line in unfiltered_plan), unfiltered_plan
        assert not any("TEMP B-TREE" in line for line in unfiltered_plan), unfiltered_plan

        single_state_plan = [
            row["detail"]
            for row in conn.execute(
                "EXPLAIN QUERY PLAN SELECT doc_json FROM runs WHERE state IN (?) ORDER BY updated_at DESC, run_id ASC LIMIT ?",
                ("GATE_TRIAGE", 50),
            )
        ]
        assert any("SEARCH runs USING INDEX idx_runs_state_updated (state=?)" in line for line in single_state_plan), single_state_plan
        assert not any("TEMP B-TREE" in line for line in single_state_plan), single_state_plan

        fp_plan = [
            row["detail"]
            for row in conn.execute(
                "EXPLAIN QUERY PLAN SELECT DISTINCT request_fingerprint FROM runs "
                "WHERE request_fingerprint IS NOT NULL AND request_fingerprint != ''"
            )
        ]
        assert any("COVERING INDEX idx_runs_fingerprint" in line for line in fp_plan), fp_plan
        assert not any("TEMP B-TREE" in line for line in fp_plan), fp_plan

