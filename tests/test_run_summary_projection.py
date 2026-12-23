"""Tests for materialized runs.summary_json column (schema v5) and summary-only queries."""

from __future__ import annotations

import json
import sqlite3

import workspace_db
from research_app import labs, state_machine


def _create_v3_db(research_dir, docs):
    """Create a schema v3 workspace.db without the summary_json column."""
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
                    (doc.get("settings") or {}).get("region", "").upper(),
                    json.dumps(doc),
                ),
            )
    finally:
        conn.close()


def _sample_state_matrix():
    """Return run documents covering pre-freeze, post-freeze, GATE_LABS, and GATE_CONFIRM_SUBMIT."""
    return [
        # Pre-freeze AUTO run with preflight_block, last_error, unchanged_defers, stalled=True
        {
            "run_id": "pfx-auto-preflight",
            "name": "Alpha Pre-Freeze Auto",
            "track": "REGULAR",
            "state": "AUTO_PREFLIGHT",
            "selection_frozen": False,
            "created_at": "2026-12-01T00:01:00+00:00",
            "updated_at": "2026-12-01T01:01:00+00:00",
            "next_wake_at": 1796086900.0,
            "unchanged_defers": 2,
            "stalled": True,
            "execution": {"total": 4, "not_submitted": 4, "accepted": 0, "finished": 0, "terminal": 0},
            "preflight_block": {"reason": "catalog_pending", "fields": ["f1"]},
            "last_error": {"code": "RATE_LIMIT", "message": "retry later"},
            # Even if full_* somehow existed pre-freeze, Train/Test firewall must hide them in API response
            "full_alpha_id": "SHOULD_NOT_LEAK_PRE",
            "full_records": [{"status": "COMPLETE"}],
            "full_checks": {"checks": {"PROD_CORRELATION": {"result": "PASS"}}},
            "arms": [{"label": "a0", "expression": "rank(close)", "settings": {"simulationMode": "QUICK"}}],
            "rows": [{"label": "a0", "alpha_id": "Q1", "status": "QUEUED", "train_sharpe": 1.2, "train_turnover": 0.15, "train_margin": 0.001}],
            "large_doc_sentinel": "A" * 4096,
        },
        # Pre-freeze GATE_TRIAGE with selection_frozen=True (still PRE_FREEZE_STATES -> firewall hides full_*)
        {
            "run_id": "pfx-gate-triage",
            "name": "Alpha Gate Triage",
            "track": "REGULAR",
            "state": "GATE_TRIAGE",
            "selection_frozen": True,
            "created_at": "2026-12-01T00:02:00+00:00",
            "updated_at": "2026-12-01T01:02:00+00:00",
            "next_wake_at": None,
            "unchanged_defers": 0,
            "stalled": False,
            "execution": {"total": 2, "not_submitted": 0, "accepted": 2, "finished": 2, "terminal": 2},
            "full_alpha_id": "SHOULD_NOT_LEAK_TRIAGE",
            "full_records": [{"status": "COMPLETE"}],
            "full_checks": {"checks": {"PROD_CORRELATION": {"result": "FAIL"}}},
            "arms": [{"label": "a0", "expression": "rank(open)", "settings": {"simulationMode": "QUICK"}}],
            "rows": [{"label": "a0", "alpha_id": "Q2", "status": "COMPLETE", "train_sharpe": 1.8, "train_turnover": 0.2, "train_margin": 0.0015}],
            "large_doc_sentinel": "B" * 4096,
        },
        # GATE_LABS with labs_ticket_id
        {
            "run_id": "pfx-gate-labs",
            "name": "Alpha Gate Labs",
            "track": "REGULAR",
            "state": "GATE_LABS",
            "selection_frozen": False,
            "labs_ticket_id": "LABS-20261201-XYZ",
            "created_at": "2026-12-01T00:03:00+00:00",
            "updated_at": "2026-12-01T01:03:00+00:00",
            "execution": {"total": 1, "not_submitted": 0, "accepted": 1, "finished": 1, "terminal": 1},
            "large_doc_sentinel": "C" * 4096,
        },
        # Post-freeze GATE_DESCRIBE with selection_frozen=False (firewall still hides full_*)
        {
            "run_id": "pfx-post-unfrozen",
            "name": "Alpha Post Unfrozen",
            "track": "REGULAR",
            "state": "GATE_DESCRIBE",
            "selection_frozen": False,
            "created_at": "2026-12-01T00:04:00+00:00",
            "updated_at": "2026-12-01T01:04:00+00:00",
            "full_alpha_id": "SHOULD_NOT_LEAK_UNFROZEN",
            "full_records": [{"status": "COMPLETE"}],
            "full_checks": {"checks": {"PROD_CORRELATION": {"result": "PASS"}}},
            "large_doc_sentinel": "D" * 4096,
        },
        # Post-freeze GATE_CONFIRM_SUBMIT with selection_frozen=True (full_* exposed + submit action uses full_alpha_id)
        {
            "run_id": "pfx-confirm-submit",
            "name": "Alpha Confirm Submit",
            "track": "REGULAR",
            "state": "GATE_CONFIRM_SUBMIT",
            "selection_frozen": True,
            "created_at": "2026-12-01T00:05:00+00:00",
            "updated_at": "2026-12-01T01:05:00+00:00",
            "unchanged_defers": 1,
            "stalled": False,
            "execution": {"total": 1, "not_submitted": 0, "accepted": 1, "finished": 1, "terminal": 1},
            "full_alpha_id": "FULL_SUBMIT_01",
            "full_records": [{"alpha_id": "FULL_SUBMIT_01", "status": "COMPLETE"}],
            "full_checks": {"checks": {"PROD_CORRELATION": {"result": "PASS"}}},
            "large_doc_sentinel": "E" * 4096,
        },
        # Post-freeze AUTO_FULL_VALIDATE with multiple full_records (full_simulation_status -> None)
        {
            "run_id": "other-full-validate",
            "name": "Beta Full Validate",
            "track": "REGULAR",
            "state": "AUTO_FULL_VALIDATE",
            "selection_frozen": True,
            "created_at": "2026-12-01T00:06:00+00:00",
            "updated_at": "2026-12-01T01:06:00+00:00",
            "execution": {"total": 2, "not_submitted": 0, "accepted": 2, "finished": 1, "terminal": 1},
            "full_alpha_id": "FULL_VAL_02",
            "full_records": [{"status": "COMPLETE"}, {"status": "PENDING"}],
            "full_checks": {"checks": {"PROD_CORRELATION": {"result": "PENDING"}}},
            "large_doc_sentinel": "F" * 4096,
        },
    ]


def test_schema_v3_and_v4_to_v5_migration_adds_and_backfills_summary_json(tmp_path):
    docs = _sample_state_matrix()
    _create_v3_db(tmp_path, docs)

    # First connection upgrades v3 -> v5 and backfills summary_json in one transaction.
    with workspace_db.connect(tmp_path, create=False) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == workspace_db._SCHEMA_VERSION
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
        assert "summary_json" in cols
        rows = {
            row["run_id"]: json.loads(row["summary_json"])
            for row in conn.execute("SELECT run_id, summary_json FROM runs")
        }
        assert set(rows) == {d["run_id"] for d in docs}
        expected_keys = {
            "unchanged_defers",
            "execution",
            "preflight_block",
            "last_error",
            "labs_ticket_id",
            "selection_frozen",
            "full_alpha_id",
            "full_simulation_status",
            "full_prod_correlation_result",
        }
        for run_id, meta in rows.items():
            assert set(meta.keys()) == expected_keys, run_id
        assert rows["pfx-gate-labs"]["labs_ticket_id"] == "LABS-20261201-XYZ"
        assert rows["pfx-confirm-submit"]["full_alpha_id"] == "FULL_SUBMIT_01"
        assert rows["pfx-confirm-submit"]["full_simulation_status"] == "COMPLETE"
        assert rows["pfx-confirm-submit"]["full_prod_correlation_result"] == "PASS"
        assert rows["other-full-validate"]["full_simulation_status"] is None
        assert rows["other-full-validate"]["full_prod_correlation_result"] == "PENDING"

    # Re-opening is idempotent.
    with workspace_db.connect(tmp_path, create=False) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == workspace_db._SCHEMA_VERSION
        assert conn.execute("SELECT COUNT(*) FROM runs WHERE summary_json IS NULL").fetchone()[0] == 0

    # Upgrading an existing schema v4 DB (from PR #46, before summary_json existed) also backfills summary_json.
    v4_dir = tmp_path / "v4_upgrade"
    _create_v3_db(v4_dir, docs)
    raw_conn = sqlite3.connect(str(workspace_db.db_path(v4_dir)))
    try:
        raw_conn.execute("PRAGMA user_version = 4")
        raw_conn.commit()
    finally:
        raw_conn.close()
    with workspace_db.connect(v4_dir, create=False) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == workspace_db._SCHEMA_VERSION
        assert conn.execute("SELECT COUNT(*) FROM runs WHERE summary_json IS NULL").fetchone()[0] == 0


def test_all_write_paths_update_summary_json_atomically(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)

    # 1. engine.propose -> engine.save_run
    run_id = engine.propose({
        "name": "Summary Write Path Test",
        "idea": "Verify all write paths populate summary_json",
        "design": "explore",
        "arms": [{"label": "a", "expression": "rank(close)"}],
    })["run_id"]

    with workspace_db.connect(tmp_path, create=False) as conn:
        row = conn.execute("SELECT summary_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        assert row["summary_json"] is not None
        meta = json.loads(row["summary_json"])
        assert meta["execution"]["total"] == 1
        assert meta["selection_frozen"] is False

    # 2. Direct workspace_db.upsert_run
    direct_doc = {
        "run_id": "direct-upsert-run",
        "name": "Direct Upsert",
        "track": "REGULAR",
        "state": "GATE_CONFIRM_SUBMIT",
        "selection_frozen": True,
        "created_at": "2026-12-01T00:00:00+00:00",
        "updated_at": "2026-12-01T00:05:00+00:00",
        "unchanged_defers": 3,
        "execution": {"total": 1, "finished": 1},
        "full_alpha_id": "DIRECT_FULL_1",
        "full_records": [{"status": "COMPLETE"}],
        "full_checks": {"checks": {"PROD_CORRELATION": {"result": "PASS"}}},
    }
    workspace_db.upsert_run(direct_doc, research_dir=tmp_path)
    with workspace_db.connect(tmp_path, create=False) as conn:
        row = conn.execute("SELECT summary_json FROM runs WHERE run_id = ?", ("direct-upsert-run",)).fetchone()
        meta = json.loads(row["summary_json"])
        assert meta["unchanged_defers"] == 3
        assert meta["full_alpha_id"] == "DIRECT_FULL_1"
        assert meta["full_simulation_status"] == "COMPLETE"
        assert meta["full_prod_correlation_result"] == "PASS"

    # 3. insert_labs_ticket via act(request-labs)
    doc = engine.load_run_raw(run_id)
    doc["state"] = "GATE_TRIAGE"
    engine.save_run(doc)
    engine.act(run_id, "request-labs", {
        "question": ["Check coverage?"],
        "expect": ["coverage"],
        "branch": ["low -> drop"],
    })
    paused = engine.load_run_raw(run_id)
    ticket_id = paused["labs_ticket_id"]
    with workspace_db.connect(tmp_path, create=False) as conn:
        row = conn.execute("SELECT state, summary_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        assert row["state"] == "GATE_LABS"
        meta = json.loads(row["summary_json"])
        assert meta["labs_ticket_id"] == ticket_id

    # 4. close_labs_ticket via labs.resolve_ticket
    labs.resolve_ticket(ticket_id, summary="Coverage is 0.95.", research_dir=tmp_path)
    with workspace_db.connect(tmp_path, create=False) as conn:
        row = conn.execute("SELECT state, summary_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        assert row["state"] == "GATE_TRIAGE"
        assert row["summary_json"] is not None
        meta = json.loads(row["summary_json"])
        assert meta["labs_ticket_id"] == ticket_id


def test_summary_parity_across_inbox_and_list_runs_and_firewall(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    docs = _sample_state_matrix()
    for doc in docs:
        workspace_db.upsert_run(doc, research_dir=tmp_path)

    expected_by_id = {doc["run_id"]: state_machine._run_summary(doc) for doc in docs}

    # Verify firewall expectations explicitly
    assert "full_alpha_id" not in expected_by_id["pfx-auto-preflight"]
    assert "full_alpha_id" not in expected_by_id["pfx-gate-triage"]
    assert "full_alpha_id" not in expected_by_id["pfx-post-unfrozen"]
    assert expected_by_id["pfx-confirm-submit"]["full_alpha_id"] == "FULL_SUBMIT_01"
    assert expected_by_id["pfx-confirm-submit"]["full_simulation_status"] == "COMPLETE"
    assert expected_by_id["pfx-confirm-submit"]["full_prod_correlation_result"] == "PASS"
    assert any(
        "FULL_SUBMIT_01" in a["command"]
        for a in expected_by_id["pfx-confirm-submit"]["allowed_actions"]
    )
    assert any(
        "LABS-20261201-XYZ" in a["command"]
        for a in expected_by_id["pfx-gate-labs"]["allowed_actions"]
    )

    # 1. engine.inbox() parity
    inbox = engine.inbox(limit=20)
    for item in inbox["actionable"] + inbox["active_auto"]:
        assert item == expected_by_id[item["run_id"]], item["run_id"]
    assert {item["run_id"] for item in inbox["actionable"]} == {
        "pfx-gate-triage",
        "pfx-gate-labs",
        "pfx-post-unfrozen",
        "pfx-confirm-submit",
    }
    assert {item["run_id"] for item in inbox["active_auto"]} == {
        "pfx-auto-preflight",
        "other-full-validate",
    }

    # 2. engine.list_runs(flat=False) without filters, with state, with prefix, with both
    for kwargs in (
        {"flat": False},
        {"state": "GATE_CONFIRM_SUBMIT", "flat": False},
        {"prefix": "pfx-", "flat": False},
        {"prefix": "Alpha ", "state": "GATE_LABS", "flat": False},
    ):
        res = engine.list_runs(**kwargs)
        assert res["runs"], kwargs
        for item in res["runs"]:
            assert item == expected_by_id[item["run_id"]], (kwargs, item["run_id"])

    # 3. engine.list_runs(flat=True) still returns arm rows via full doc_json
    for kwargs in ({"flat": True}, {"prefix": "pfx-gate-triage", "flat": True}):
        res = engine.list_runs(**kwargs)
        by_id = {item["run_id"]: item for item in res["runs"]}
        assert "arms" in by_id["pfx-gate-triage"]
        assert by_id["pfx-gate-triage"]["arms"] == state_machine._run_summary(
            docs[1], flat=True
        )["arms"]


def test_inbox_and_list_runs_skip_doc_json_and_fallback_when_null(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    docs = _sample_state_matrix()
    for doc in docs:
        workspace_db.upsert_run(doc, research_dir=tmp_path)

    decoded_payloads = []
    real_loads = json.loads

    def spy_loads(raw, *args, **kwargs):
        decoded_payloads.append(raw)
        return real_loads(raw, *args, **kwargs)

    monkeypatch.setattr(workspace_db.json, "loads", spy_loads)

    # 1. With summary_json populated, neither inbox() nor list_runs(flat=False) decodes doc_json.
    engine.inbox(limit=20)
    engine.list_runs(limit=50, flat=False)
    engine.list_runs(prefix="pfx-", limit=50, flat=False)
    engine.list_runs(prefix="Alpha ", state="GATE_CONFIRM_SUBMIT", limit=50, flat=False)

    assert len(decoded_payloads) > 0
    assert all("large_doc_sentinel" not in str(payload) for payload in decoded_payloads)

    # 2. Null out summary_json on one row and verify safe fallback to doc_json with exact parity.
    with workspace_db.immediate_tx(tmp_path) as conn:
        conn.execute("UPDATE runs SET summary_json = NULL WHERE run_id = ?", ("pfx-confirm-submit",))

    decoded_payloads.clear()
    inbox = engine.inbox(limit=20)
    listed = engine.list_runs(prefix="pfx-confirm-submit", limit=10, flat=False)

    expected = state_machine._run_summary(docs[4])
    inbox_by_id = {item["run_id"]: item for item in inbox["actionable"]}
    assert inbox_by_id["pfx-confirm-submit"] == expected
    assert listed["runs"] == [expected]

    # Fallback decoded doc_json ONLY for pfx-confirm-submit ("E" * 4096), never for other rows.
    sentinel_hits = [p for p in decoded_payloads if "large_doc_sentinel" in str(p)]
    assert len(sentinel_hits) == 2  # once for inbox(), once for list_runs(prefix=...)
    assert all("pfx-confirm-submit" in str(p) for p in sentinel_hits)
