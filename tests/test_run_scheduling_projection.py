"""Tests for materialized run name and scheduling metadata projection columns."""

from __future__ import annotations

import json
import sqlite3
import threading
import time

import workspace_db
from research_app import brief, daemon, labs, state_machine


def _create_v1_db(research_dir, rows):
    """Create a schema v1 workspace.db without name or sched_json columns."""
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
                state TEXT NOT NULL,
                track TEXT,
                request_fingerprint TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                next_wake_at REAL,
                stalled INTEGER NOT NULL DEFAULT 0,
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
            PRAGMA user_version = 1;
            COMMIT;
            """
        )
        for doc in rows:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, state, track, request_fingerprint,
                    created_at, updated_at, next_wake_at, stalled, doc_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["run_id"],
                    doc["state"],
                    doc.get("track"),
                    doc.get("request_fingerprint"),
                    doc["created_at"],
                    doc["updated_at"],
                    doc.get("next_wake_at"),
                    int(bool(doc.get("stalled", False))),
                    json.dumps(doc),
                ),
            )
    finally:
        conn.close()


def test_schema_v1_to_v2_migration_preserves_rows_and_backfills_name(tmp_path):
    legacy_rows = [
        {
            "run_id": "run-named",
            "name": "Alpha Signal One",
            "state": "GATE_TRIAGE",
            "track": "REGULAR",
            "created_at": "2026-10-01T00:00:00+00:00",
            "updated_at": "2026-10-01T01:00:00+00:00",
            "arms": [{"settings": {"simulationMode": "QUICK"}}],
        },
        {
            "run_id": "run-unnamed",
            "state": "AUTO_QUICK_SIM",
            "track": "REGULAR",
            "created_at": "2026-10-01T00:00:00+00:00",
            "updated_at": "2026-10-01T02:00:00+00:00",
            "arms": [{"settings": {"simulationMode": "QUICK"}}],
            "execution": {"not_submitted": 2, "accepted": 0},
        },
    ]
    _create_v1_db(tmp_path, legacy_rows)

    # First connection through keepalive (which does not set row_factory) upgrades v1 -> v2.
    with workspace_db.keepalive(tmp_path):
        pass

    with workspace_db.connect(tmp_path, create=False) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == workspace_db._SCHEMA_VERSION
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
        assert {"name", "sched_json", "summary_json", "region"}.issubset(cols)
        rows = {row["run_id"]: dict(row) for row in conn.execute("SELECT run_id, name, sched_json FROM runs")}
        assert rows["run-named"] == {"run_id": "run-named", "name": "Alpha Signal One", "sched_json": None}
        assert rows["run-unnamed"] == {"run_id": "run-unnamed", "name": None, "sched_json": None}

    # Re-connecting is idempotent and preserves all documents.
    _, run_docs = workspace_db.runs_by_prefix("", research_dir=tmp_path)
    docs = {doc["run_id"]: doc for doc in run_docs}
    assert set(docs) == {"run-named", "run-unnamed"}
    assert docs["run-named"]["name"] == "Alpha Signal One"

    # Brief overview reads backfilled names without decoding doc_json.
    counts, gates = workspace_db.run_brief_overview(
        gate_states=state_machine.GATE_STATES, limit=10, research_dir=tmp_path
    )
    assert counts == {"GATE_TRIAGE": 1, "AUTO_QUICK_SIM": 1}
    assert gates == [{
        "run_id": "run-named",
        "name": "Alpha Signal One",
        "state": "GATE_TRIAGE",
        "track": "REGULAR",
        "updated_at": "2026-10-01T01:00:00+00:00",
    }]


def test_direct_upsert_without_sched_uses_per_row_fallback_and_startup_backfill(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    direct_doc = {
        "run_id": "direct-quick",
        "name": "Direct Quick",
        "state": "AUTO_QUICK_SIM",
        "track": "REGULAR",
        "created_at": "2026-10-01T00:00:00+00:00",
        "updated_at": "2026-10-01T00:05:00+00:00",
        "next_wake_at": time.time() + 3600,
        "arms": [{"settings": {"simulationMode": "QUICK"}}],
        "records": [{"status": "PENDING", "platform_accepted": True}],
        "execution": {"accepted": 1, "not_submitted": 0},
    }
    workspace_db.upsert_run(direct_doc, research_dir=tmp_path)

    with workspace_db.connect(tmp_path, create=False) as conn:
        row = conn.execute("SELECT name, sched_json FROM runs WHERE run_id = ?", ("direct-quick",)).fetchone()
        assert row["name"] == "Direct Quick"
        assert row["sched_json"] is None

    # Per-row fallback returns a schedulable doc with identical scheduling behavior.
    sched_rows = engine.iter_schedulable_runs(states=state_machine.AUTO_STATES)
    assert len(sched_rows) == 1
    assert "sched" not in sched_rows[0]
    assert daemon._work_lane(sched_rows[0]) == "quick_recovery"
    assert daemon._run_priority(sched_rows[0]) == 4

    # Daemon startup backfills AUTO_STATES rows with NULL sched_json.
    srv = daemon.DaemonServer(engine, session_factory=lambda: object())
    srv.start()
    try:
        with workspace_db.connect(tmp_path, create=False) as conn:
            row = conn.execute("SELECT sched_json FROM runs WHERE run_id = ?", ("direct-quick",)).fetchone()
            assert row["sched_json"] is not None
        projected = engine.iter_schedulable_runs(states=state_machine.AUTO_STATES)
        assert len(projected) == 1
        assert "sched" in projected[0]
        assert daemon._work_lane(projected[0]) == "quick_recovery"
        assert daemon._run_priority(projected[0]) == 4
    finally:
        srv.stop()


def test_projected_scheduling_parity_across_all_auto_states():
    full_docs = [
        # AUTO_PREFLIGHT: QUICK vs FULL
        {
            "run_id": "pre-quick", "state": "AUTO_PREFLIGHT",
            "created_at": "2026-10-01T00:01:00Z", "updated_at": "2026-10-01T00:01:00Z",
            "arms": [{"settings": {"simulationMode": "QUICK"}}],
            "execution": {"not_submitted": 5, "accepted": 0},
        },
        {
            "run_id": "pre-full", "state": "AUTO_PREFLIGHT",
            "created_at": "2026-10-01T00:02:00Z", "updated_at": "2026-10-01T00:02:00Z",
            "arms": [{"settings": {"simulationMode": "FULL"}}],
            "execution": {"not_submitted": 1, "accepted": 0},
        },
        # AUTO_QUICK_SIM: QUICK dispatch, QUICK recovery variants, FULL dispatch, FULL maintenance
        {
            "run_id": "q-dispatch", "state": "AUTO_QUICK_SIM",
            "created_at": "2026-10-01T00:03:00Z", "updated_at": "2026-10-01T00:09:00Z",
            "arms": [{"settings": {"simulationMode": "QUICK"}}],
            "records": [{"status": "QUEUED", "submission_attempted": False}],
            "execution": {"not_submitted": 4, "accepted": 0},
        },
        {
            "run_id": "q-rec-progress", "state": "AUTO_QUICK_SIM",
            "created_at": "2026-10-01T00:04:00Z", "updated_at": "2026-10-01T00:08:00Z",
            "arms": [{"settings": {"simulationMode": "QUICK"}}],
            "records": [{"status": "PENDING", "progress_url": "https://api.worldquantbrain.com/simulations/1"}],
            "execution": {"not_submitted": 1, "accepted": 0},
        },
        {
            "run_id": "q-rec-accepted", "state": "AUTO_QUICK_SIM",
            "created_at": "2026-10-01T00:05:00Z", "updated_at": "2026-10-01T00:07:00Z",
            "arms": [{"settings": {"simulationMode": "QUICK"}}],
            "records": [{"status": "PENDING", "platform_accepted": True}],
            "execution": {"not_submitted": 0, "accepted": 1},
        },
        {
            "run_id": "q-rec-metrics", "state": "AUTO_QUICK_SIM",
            "created_at": "2026-10-01T00:06:00Z", "updated_at": "2026-10-01T00:06:00Z",
            "arms": [{"settings": {"simulationMode": "QUICK"}}],
            "records": [{"status": "COMPLETE", "alpha_id": "A1", "metrics_pending": True}],
            "execution": {"not_submitted": 0, "accepted": 1},
        },
        {
            "run_id": "q-full-dispatch", "state": "AUTO_QUICK_SIM",
            "created_at": "2026-10-01T00:07:00Z", "updated_at": "2026-10-01T00:07:00Z",
            "arms": [{"settings": {"simulationMode": "FULL"}}],
            "records": [{"status": "QUEUED"}],
            "execution": {"not_submitted": 2, "accepted": 0},
        },
        {
            "run_id": "q-full-maint", "state": "AUTO_QUICK_SIM",
            "created_at": "2026-10-01T00:08:00Z", "updated_at": "2026-10-01T00:08:00Z",
            "arms": [{"settings": {"simulationMode": "FULL"}}],
            "records": [{"status": "PENDING", "platform_accepted": True}],
            "execution": {"not_submitted": 0, "accepted": 1},
        },
        # AUTO_FULL_VALIDATE: fresh, with full_records, waiting for correlation variants
        {
            "run_id": "fv-fresh", "state": "AUTO_FULL_VALIDATE",
            "created_at": "2026-10-01T00:09:00Z", "updated_at": "2026-10-01T00:12:00Z",
        },
        {
            "run_id": "fv-records", "state": "AUTO_FULL_VALIDATE",
            "created_at": "2026-10-01T00:10:00Z", "updated_at": "2026-10-01T00:11:00Z",
            "full_records": [{"alpha_id": "FULL1"}],
        },
        {
            "run_id": "fv-corr-pending", "state": "AUTO_FULL_VALIDATE",
            "created_at": "2026-10-01T00:11:00Z", "updated_at": "2026-10-01T00:10:00Z",
            "full_records": [{"alpha_id": "FULL2"}],
            "last_error": {"code": "CORRELATION_PENDING"},
        },
        {
            "run_id": "fv-self-corr-empty", "state": "AUTO_FULL_VALIDATE",
            "created_at": "2026-10-01T00:12:00Z", "updated_at": "2026-10-01T00:09:00Z",
            "last_error": {"code": "SERVICE_ERROR", "message": "self-correlation stayed empty after 2 attempts"},
        },
        {
            "run_id": "fv-prod-corr-err", "state": "AUTO_FULL_VALIDATE",
            "created_at": "2026-10-01T00:13:00Z", "updated_at": "2026-10-01T00:08:00Z",
            "validation": {"checks_complete": False},
            "full_checks": {"checks": {"PROD_CORRELATION": {"result": "ERROR"}}},
        },
        # AUTO_HYDRATE_PNL, AUTO_SUBMITTING, AUTO_CANCELLING
        {
            "run_id": "hydrate-1", "state": "AUTO_HYDRATE_PNL",
            "created_at": "2026-10-01T00:14:00Z", "updated_at": "2026-10-01T00:14:00Z",
        },
        {
            "run_id": "submit-1", "state": "AUTO_SUBMITTING",
            "created_at": "2026-10-01T00:15:00Z", "updated_at": "2026-10-01T00:15:00Z",
        },
        {
            "run_id": "cancel-1", "state": "AUTO_CANCELLING",
            "created_at": "2026-10-01T00:16:00Z", "updated_at": "2026-10-01T00:16:00Z",
        },
    ]

    projected_rows = [
        {
            "run_id": doc["run_id"],
            "state": doc["state"],
            "track": doc.get("track"),
            "created_at": doc["created_at"],
            "updated_at": doc["updated_at"],
            "next_wake_at": doc.get("next_wake_at"),
            "stalled": False,
            "sched": state_machine.build_run_sched(doc),
        }
        for doc in full_docs
    ]

    for full, proj in zip(full_docs, projected_rows):
        assert daemon._is_full_simulation(proj) == daemon._is_full_simulation(full), full["run_id"]
        assert daemon._full_waiting_for_correlation(proj) == daemon._full_waiting_for_correlation(full), full["run_id"]
        assert daemon._work_lane(proj) == daemon._work_lane(full), full["run_id"]
        assert daemon._run_priority(proj) == daemon._run_priority(full), full["run_id"]
        assert daemon._run_order(proj) == daemon._run_order(full), full["run_id"]

    full_sorted = [d["run_id"] for d in sorted(full_docs, key=daemon._run_order)]
    proj_sorted = [d["run_id"] for d in sorted(projected_rows, key=daemon._run_order)]
    assert proj_sorted == full_sorted

    for limit in (0, 4, 5, 6, 10):
        assert daemon._preflight_buffer_full(projected_rows, limit) == daemon._preflight_buffer_full(full_docs, limit)


def test_worker_loop_and_brief_do_not_decode_full_doc_json(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    engine.update_config({"reconcile_interval_seconds": 0})
    future_wake = time.time() + 3600

    for idx in range(5):
        doc = {
            "run_id": f"auto-{idx}",
            "name": f"Auto Run {idx}",
            "state": "AUTO_QUICK_SIM" if idx % 2 == 0 else "AUTO_PREFLIGHT",
            "track": "REGULAR",
            "created_at": f"2026-10-01T00:0{idx}:00+00:00",
            "next_wake_at": future_wake,
            "arms": [{"settings": {"simulationMode": "QUICK"}}],
            "records": [{"status": "QUEUED", "submission_attempted": False}],
            "execution": {"not_submitted": 1, "accepted": 0},
            "large_doc_sentinel": "X" * 4096,
        }
        engine.save_run(doc)

    for idx in range(3):
        doc = {
            "run_id": f"gate-{idx}",
            "name": f"Gate Run {idx}",
            "state": "GATE_TRIAGE",
            "track": "REGULAR",
            "created_at": f"2026-10-01T01:0{idx}:00+00:00",
            "arms": [{"settings": {"simulationMode": "QUICK"}}],
            "large_doc_sentinel": "Y" * 4096,
        }
        engine.save_run(doc)

    decoded_payloads = []
    real_loads = json.loads

    def spy_loads(raw, *args, **kwargs):
        decoded_payloads.append(raw)
        return real_loads(raw, *args, **kwargs)

    monkeypatch.setattr(workspace_db.json, "loads", spy_loads)

    # 1. brief._state_machine_summary must not call json.loads at all.
    summary = brief._state_machine_summary(tmp_path, limit=2)
    assert summary["actionable_gates_total"] == 3
    assert summary["active_auto_count"] == 5
    assert len(summary["actionable_gates"]) == 2
    assert {g["name"] for g in summary["actionable_gates"]}.issubset({"Gate Run 0", "Gate Run 1", "Gate Run 2"})
    assert decoded_payloads == []

    # 2. DaemonServer._worker_loop must decode only sched_json, never full doc_json.
    tick_done = threading.Event()
    real_iter = engine.iter_schedulable_runs

    def wrapped_iter(*args, **kwargs):
        rows = real_iter(*args, **kwargs)
        tick_done.set()
        return rows

    monkeypatch.setattr(engine, "iter_schedulable_runs", wrapped_iter)
    srv = daemon.DaemonServer(engine, session_factory=lambda: object())
    srv.start()
    try:
        assert tick_done.wait(timeout=5.0)
    finally:
        srv.stop()

    assert len(decoded_payloads) >= 5
    assert all("large_doc_sentinel" not in str(payload) for payload in decoded_payloads)


def test_labs_ticket_transitions_preserve_name_and_clear_sched_json(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose({
        "name": "Labs Name Check",
        "idea": "Check labs ticket run write behavior",
        "design": "explore",
        "arms": [{"label": "a", "expression": "rank(close)"}],
    })["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "GATE_TRIAGE"
    engine.save_run(doc)

    engine.act(run_id, "request-labs", {
        "question": ["What is the coverage?"],
        "expect": ["coverage"],
        "branch": ["low -> drop"],
    })
    paused = engine.load_run_raw(run_id)
    assert paused["state"] == "GATE_LABS"

    with workspace_db.connect(tmp_path, create=False) as conn:
        row = conn.execute("SELECT name, sched_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        assert row["name"] == "Labs Name Check"
        assert row["sched_json"] is None

    labs.resolve_ticket(paused["labs_ticket_id"], summary="Coverage is 0.95.", research_dir=tmp_path)
    with workspace_db.connect(tmp_path, create=False) as conn:
        row = conn.execute("SELECT name, state, sched_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        assert row["name"] == "Labs Name Check"
        assert row["state"] == "GATE_TRIAGE"
        assert row["sched_json"] is None
