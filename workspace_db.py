"""SQLite WAL operational store for runs, slot journals, Labs tickets, shelf, views, metadata, rules, and seeds."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, UTC
import hashlib
import json
import os
from pathlib import Path
import queue
import sqlite3
import threading
import time

import cache_store
import research_paths

_DB_FILENAME = "workspace.db"
_SCHEMA_VERSION = 7
_READ_POOL_SIZE = 8
_HARVEST_ACTIVE_STATES = ("AUTO_QUICK_SIM", "AUTO_PREFLIGHT", "AUTO_FULL_SIM")
_DB_STATES = {}
_ACTIVE_POOLS = {}
_STATE_GUARD = threading.Lock()


class _DbState:
    __slots__ = ("init_lock", "write_lock")

    def __init__(self):
        self.init_lock = threading.Lock()
        self.write_lock = threading.RLock()


class _KeepalivePool:
    def __init__(self, target, keepalive_conn, *, max_readers=_READ_POOL_SIZE):
        self.target = target
        self._keepalive_conn = keepalive_conn
        self._readers = queue.LifoQueue(maxsize=max_readers)
        self._writer = None
        self._lock = threading.Lock()
        self._closed = False
        self._refcount = 1

    def acquire_reader(self):
        try:
            return self._readers.get_nowait()
        except queue.Empty:
            return _open_connection(self.target, initialize=False)

    def release_reader(self, conn):
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:
            conn.close()
            return
        with self._lock:
            if self._closed:
                conn.close()
                return
            try:
                self._readers.put_nowait(conn)
                return
            except queue.Full:
                pass
        conn.close()

    def get_writer(self):
        if self._writer is None:
            self._writer = _open_connection(self.target, initialize=False)
        return self._writer

    def discard_writer(self):
        conn, self._writer = self._writer, None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def close(self, state):
        with self._lock:
            self._closed = True
            readers = []
            while True:
                try:
                    readers.append(self._readers.get_nowait())
                except queue.Empty:
                    break
        for conn in readers:
            try:
                conn.close()
            except sqlite3.Error:
                pass
        with state.write_lock:
            self.discard_writer()
        try:
            self._keepalive_conn.close()
        except sqlite3.Error:
            pass


def _utc_now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def db_path(research_dir=None):
    """Return the path to ``<research_dir>/workspace.db``."""
    root = Path(research_dir or research_paths.ensure_dir()).expanduser().resolve()
    return root / _DB_FILENAME


def _db_state_for(target):
    key = str(target)
    with _STATE_GUARD:
        state = _DB_STATES.get(key)
        if state is None:
            state = _DbState()
            _DB_STATES[key] = state
        return state


def _active_pool(target):
    key = str(target)
    with _STATE_GUARD:
        return _ACTIVE_POOLS.get(key)


def _configure_connection(conn):
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")


def _open_connection(target, state=None, *, initialize=True):
    conn = sqlite3.connect(str(target), timeout=30.0, isolation_level=None, check_same_thread=False)
    try:
        _configure_connection(conn)
        if initialize and conn.execute("PRAGMA user_version").fetchone()[0] < _SCHEMA_VERSION:
            lock = (state or _db_state_for(target)).init_lock
            with lock:
                _init_schema(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def _extract_run_region(doc):
    settings = doc.get("settings")
    if isinstance(settings, dict):
        reg = settings.get("region")
        if isinstance(reg, str) and reg:
            return reg.upper()
    return ""


def _extract_run_summary(doc):
    """Extract compact non-scalar summary metadata stored in ``runs.summary_json``."""
    full_records = doc.get("full_records") or []
    full_sim_status = (
        full_records[0].get("status")
        if isinstance(full_records, list) and len(full_records) == 1 and isinstance(full_records[0], dict)
        else None
    )
    check_report = doc.get("full_checks") or {}
    checks = check_report.get("checks") if isinstance(check_report, dict) else None
    prod_check = checks.get("PROD_CORRELATION") if isinstance(checks, dict) else None
    full_prod_corr = prod_check.get("result") if isinstance(prod_check, dict) else None
    return {
        "unchanged_defers": doc.get("unchanged_defers", 0),
        "execution": doc.get("execution") or {},
        "preflight_block": doc.get("preflight_block"),
        "last_error": doc.get("last_error"),
        "labs_ticket_id": doc.get("labs_ticket_id"),
        "selection_frozen": bool(doc.get("selection_frozen")),
        "full_alpha_id": doc.get("full_alpha_id"),
        "full_simulation_status": full_sim_status,
        "full_prod_correlation_result": full_prod_corr,
    }


def _extract_run_alphas(doc):
    """Extract normalized ``run_alphas`` rows for a run document.

    Preserves exact ownership semantics for ``runs_for_alpha`` and exact row
    projection fields for harvest scans.
    """
    full_id = doc.get("full_alpha_id")
    if isinstance(full_id, str) and full_id:
        owner_ids = {full_id}
    else:
        owner_ids = set()
        direct_id = doc.get("alpha_id")
        if isinstance(direct_id, str) and direct_id:
            owner_ids.add(direct_id)
        shelf = doc.get("shelf_entry")
        if isinstance(shelf, dict):
            shelf_id = shelf.get("alpha_id")
            if isinstance(shelf_id, str) and shelf_id:
                owner_ids.add(shelf_id)
        for key in ("full_records", "records", "rows", "selected_arms"):
            for item in (doc.get(key) or ()):
                if isinstance(item, dict):
                    item_id = item.get("alpha_id")
                    if isinstance(item_id, str) and item_id:
                        owner_ids.add(item_id)

    settings = doc.get("settings")
    doc_reg = (settings.get("region") or "") if isinstance(settings, dict) else ""
    arms = doc.get("arms") if isinstance(doc.get("arms"), list) else []
    rws = doc.get("rows") if isinstance(doc.get("rows"), list) else []

    entries = []
    seen_owner_ids = set()
    for idx, row in enumerate(rws):
        if not isinstance(row, dict):
            continue
        aid = row.get("alpha_id")
        if not isinstance(aid, str) or not aid:
            continue
        arm = arms[idx] if idx < len(arms) and isinstance(arms[idx], dict) else {}
        arm_settings = arm.get("settings")
        arm_reg = (arm_settings.get("region") or "") if isinstance(arm_settings, dict) else ""
        reg = doc_reg or arm_reg or ""
        is_owner = 1 if (aid in owner_ids and aid not in seen_owner_ids) else 0
        if is_owner:
            seen_owner_ids.add(aid)
        entries.append((
            aid,
            is_owner,
            1,
            idx,
            reg,
            row.get("label") or "",
            arm.get("expression") or "",
        ))

    for aid in sorted(owner_ids - seen_owner_ids):
        entries.append((aid, 1, 0, -1, doc_reg, "", ""))
    return entries


def _replace_run_alphas(conn, run_id, doc):
    entries = _extract_run_alphas(doc)
    existing = [
        tuple(row)
        for row in conn.execute(
            """
            SELECT alpha_id, is_owner, in_rows, row_order, region, label, expression
            FROM run_alphas
            WHERE run_id = ?
            """,
            (run_id,),
        )
    ]
    if existing == entries:
        return
    conn.execute("DELETE FROM run_alphas WHERE run_id = ?", (run_id,))
    if entries:
        conn.executemany(
            """
            INSERT INTO run_alphas (
                run_id, alpha_id, is_owner, in_rows, row_order, region, label, expression
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [(run_id, *entry) for entry in entries],
        )


def _prefix_upper_bound(prefix):
    """Return the exclusive upper bound for a ``COLLATE BINARY`` prefix range, or ``None``."""
    for idx in range(len(prefix) - 1, -1, -1):
        code_point = ord(prefix[idx])
        if code_point < 0x10FFFF:
            next_cp = 0xE000 if code_point == 0xD7FF else code_point + 1
            return prefix[:idx] + chr(next_cp)
    return None


def _init_schema(conn):
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    if conn.execute("PRAGMA user_version").fetchone()[0] >= _SCHEMA_VERSION:
        return
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("BEGIN IMMEDIATE")
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= _SCHEMA_VERSION:
            conn.execute("COMMIT")
            return
        if version < 1:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_config (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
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
                    summary_json TEXT,
                    region TEXT NOT NULL DEFAULT '',
                    doc_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    at TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT NOT NULL,
                    trigger TEXT NOT NULL,
                    detail_json TEXT
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_run_events_run ON run_events(run_id, id)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS slot_journals (
                    account_fingerprint TEXT PRIMARY KEY,
                    journal_json TEXT NOT NULL,
                    quota_json TEXT,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS labs_tickets (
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
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_labs_status_updated ON labs_tickets(status, updated_at DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_labs_scope ON labs_tickets(region, universe, delay, status)")

        cols = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
        for col_name, col_def in (
            ("name", "TEXT"),
            ("track", "TEXT"),
            ("request_fingerprint", "TEXT"),
            ("next_wake_at", "REAL"),
            ("stalled", "INTEGER NOT NULL DEFAULT 0"),
            ("sched_json", "TEXT"),
            ("summary_json", "TEXT"),
            ("region", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col_name not in cols:
                conn.execute(f"ALTER TABLE runs ADD COLUMN {col_name} {col_def}")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS run_alphas (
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
            )
            """
        )

        if version < 4:
            conn.execute("DROP INDEX IF EXISTS idx_runs_state_updated")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_updated_id ON runs(updated_at DESC, run_id ASC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_state_updated ON runs(state, updated_at DESC, run_id ASC)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_fingerprint ON runs(request_fingerprint)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_name ON runs(name)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_region_created ON runs(region, created_at DESC, run_id, state)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_run_alphas_alpha_owner ON run_alphas(alpha_id, is_owner)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_run_alphas_run_rows "
            "ON run_alphas(run_id, in_rows, row_order, alpha_id, region, label, expression)"
        )

        if version < 3:
            existing_rows = conn.execute("SELECT run_id, name, doc_json FROM runs").fetchall()
            for row in existing_rows:
                run_id = row[0]
                existing_name = row[1]
                raw_doc = row[2]
                try:
                    doc = json.loads(raw_doc) if raw_doc else {}
                except ValueError:
                    doc = {}
                if not isinstance(doc, dict):
                    doc = {}
                name_val = existing_name if existing_name is not None else doc.get("name")
                region_val = _extract_run_region(doc)
                summary_blob = json.dumps(_extract_run_summary(doc), ensure_ascii=False)
                conn.execute(
                    "UPDATE runs SET name = ?, region = ?, summary_json = ? WHERE run_id = ?",
                    (name_val, region_val, summary_blob, run_id),
                )
                _replace_run_alphas(conn, run_id, doc)
        elif version < 5:
            existing_rows = conn.execute(
                "SELECT run_id, doc_json FROM runs WHERE summary_json IS NULL"
            ).fetchall()
            for row in existing_rows:
                run_id = row[0]
                raw_doc = row[1]
                try:
                    doc = json.loads(raw_doc) if raw_doc else {}
                except ValueError:
                    doc = {}
                if not isinstance(doc, dict):
                    doc = {}
                summary_blob = json.dumps(_extract_run_summary(doc), ensure_ascii=False)
                conn.execute(
                    "UPDATE runs SET summary_json = ? WHERE run_id = ?",
                    (summary_blob, run_id),
                )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS shelf_events (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                store_key TEXT NOT NULL,
                alpha_id TEXT NOT NULL,
                event_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                at TEXT,
                event_json TEXT NOT NULL,
                UNIQUE (store_key, event_id)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_shelf_events_store_seq ON shelf_events(store_key, seq)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_shelf_events_store_alpha_seq ON shelf_events(store_key, alpha_id, seq)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS shelf_entries (
                store_key TEXT NOT NULL,
                alpha_id TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'open',
                status TEXT,
                platform_status TEXT,
                eligible INTEGER NOT NULL DEFAULT 0,
                last_event_id TEXT NOT NULL,
                last_event_json TEXT NOT NULL,
                entry_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (store_key, alpha_id)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_shelf_entries_store_state "
            "ON shelf_entries(store_key, state, alpha_id)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS shelf_imports (
                store_key TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                source_mtime_ns INTEGER,
                source_size INTEGER,
                imported_at TEXT NOT NULL
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jsonl_imports (
                store_kind TEXT NOT NULL,
                store_key TEXT NOT NULL,
                source_path TEXT NOT NULL,
                source_mtime_ns INTEGER,
                source_size INTEGER,
                imported_at TEXT NOT NULL,
                PRIMARY KEY (store_kind, store_key)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS view_logs (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                store_key TEXT NOT NULL,
                ts TEXT,
                tool TEXT,
                view TEXT,
                note TEXT,
                alpha_ids_json TEXT NOT NULL,
                entry_json TEXT NOT NULL,
                legacy_hash TEXT,
                UNIQUE (store_key, legacy_hash)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_view_logs_store_seq ON view_logs(store_key, seq)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS metadata_logs (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                store_key TEXT NOT NULL,
                alpha_id TEXT,
                event TEXT,
                at TEXT,
                record_json TEXT NOT NULL,
                legacy_hash TEXT,
                UNIQUE (store_key, legacy_hash)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_metadata_logs_store_seq ON metadata_logs(store_key, seq)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_metadata_logs_store_alpha_event "
            "ON metadata_logs(store_key, alpha_id, event)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rules_snapshots (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                store_key TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT '',
                name TEXT NOT NULL DEFAULT '',
                scope_json TEXT NOT NULL DEFAULT '{}',
                observed_at TEXT,
                record_json TEXT NOT NULL,
                legacy_hash TEXT,
                UNIQUE (store_key, legacy_hash)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rules_snapshots_store_seq ON rules_snapshots(store_key, seq)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_rules_snapshots_store_kind_seq "
            "ON rules_snapshots(store_key, kind, seq)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_rules_snapshots_store_name_scope "
            "ON rules_snapshots(store_key, name, scope_json, seq DESC)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS description_seeds (
                store_key TEXT NOT NULL,
                alpha_id TEXT NOT NULL,
                recorded_at TEXT,
                seed_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (store_key, alpha_id)
            )
            """
        )

        conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


@contextmanager
def connect(research_dir=None, *, create=True):
    """Open and cleanly close a SQLite WAL connection to ``workspace.db``."""
    target = db_path(research_dir)
    if not create and not target.exists():
        yield None
        return
    if create:
        target.parent.mkdir(parents=True, exist_ok=True)
    pool = _active_pool(target)
    if pool is not None:
        conn = pool.acquire_reader()
        try:
            yield conn
        finally:
            pool.release_reader(conn)
        return
    state = _db_state_for(target)
    with closing(_open_connection(target, state, initialize=True)) as conn:
        yield conn


@contextmanager
def keepalive(research_dir):
    """Initialize SQLite and keep its WAL open across daemon requests."""
    target = db_path(research_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    key = str(target)
    state = _db_state_for(target)
    with _STATE_GUARD:
        pool = _ACTIVE_POOLS.get(key)
        if pool is not None:
            pool._refcount += 1
    if pool is None:
        conn = _open_connection(target, state, initialize=True)
        with _STATE_GUARD:
            existing = _ACTIVE_POOLS.get(key)
            if existing is not None:
                existing._refcount += 1
                pool = existing
                extra_conn = conn
            else:
                pool = _KeepalivePool(target, conn, max_readers=_READ_POOL_SIZE)
                _ACTIVE_POOLS[key] = pool
                extra_conn = None
        if extra_conn is not None:
            extra_conn.close()
    try:
        yield
    finally:
        to_close = None
        with _STATE_GUARD:
            pool._refcount -= 1
            if pool._refcount <= 0:
                if _ACTIVE_POOLS.get(key) is pool:
                    _ACTIVE_POOLS.pop(key, None)
                to_close = pool
        if to_close is not None:
            to_close.close(state)


@contextmanager
def immediate_tx(research_dir=None, *, durable=False):
    """Execute SQLite statements inside an exclusive ``BEGIN IMMEDIATE`` transaction."""
    target = db_path(research_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    state = _db_state_for(target)
    with state.write_lock:
        pool = _active_pool(target)
        if pool is not None:
            conn = pool.get_writer()
            owned = False
        else:
            conn = _open_connection(target, state, initialize=True)
            owned = True
        sync_elevated = False
        discarded = False
        try:
            if durable:
                conn.execute("PRAGMA synchronous=FULL")
                sync_elevated = True
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        except BaseException:
            if not owned and conn.in_transaction:
                pool.discard_writer()
                discarded = True
            raise
        finally:
            if sync_elevated and not owned and not discarded:
                try:
                    conn.execute("PRAGMA synchronous=NORMAL")
                except sqlite3.Error:
                    pool.discard_writer()
            if owned:
                conn.close()


# ---------------------------------------------------------------------------
# Config & State-Machine Runs
# ---------------------------------------------------------------------------
def get_config(defaults, *, legacy=None, research_dir=None):
    """Load scheduling config merged over *defaults*."""
    cfg = {**defaults, **(legacy or {})}
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return cfg
        for row in conn.execute("SELECT key, value_json FROM kv_config WHERE key LIKE 'daemon.%'"):
            name = row["key"].removeprefix("daemon.")
            if name in cfg:
                try:
                    value = json.loads(row["value_json"])
                except ValueError:
                    continue
                if isinstance(value, (int, float)) and value >= 0:
                    cfg[name] = value
    return cfg


def set_config(cfg, *, research_dir=None):
    """Persist scheduling config key-value pairs into ``kv_config``."""
    now = _utc_now()
    with immediate_tx(research_dir) as conn:
        for key, value in cfg.items():
            conn.execute(
                """
                INSERT INTO kv_config (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at
                """,
                (f"daemon.{key}", json.dumps(value), now),
            )


def upsert_run(doc, *, sched=None, from_state=None, trigger=None, detail=None, durable=False, research_dir=None):
    """Persist a run and its transition event in the same transaction."""
    with immediate_tx(research_dir, durable=durable) as conn:
        _write_run(conn, doc, sched=sched, from_state=from_state, trigger=trigger, detail=detail)


def _write_run(conn, doc, *, sched=None, from_state=None, trigger=None, detail=None):
    now = doc.get("updated_at") or _utc_now()
    created = doc.get("created_at") or now
    blob = json.dumps(doc, ensure_ascii=False)
    sched_blob = None if sched is None else json.dumps(sched, ensure_ascii=False)
    summary_blob = json.dumps(_extract_run_summary(doc), ensure_ascii=False)
    region = _extract_run_region(doc)
    conn.execute(
        """
        INSERT INTO runs (
            run_id, name, state, track, request_fingerprint,
            created_at, updated_at, next_wake_at, stalled, sched_json, summary_json, region, doc_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(run_id) DO UPDATE SET
            name=excluded.name,
            state=excluded.state,
            track=excluded.track,
            request_fingerprint=excluded.request_fingerprint,
            created_at=excluded.created_at,
            updated_at=excluded.updated_at,
            next_wake_at=excluded.next_wake_at,
            stalled=excluded.stalled,
            sched_json=excluded.sched_json,
            summary_json=excluded.summary_json,
            region=excluded.region,
            doc_json=excluded.doc_json
        """,
        (
            doc["run_id"],
            doc.get("name"),
            doc.get("state") or "UNKNOWN",
            doc.get("track"),
            doc.get("request_fingerprint"),
            created,
            now,
            doc.get("next_wake_at"),
            int(bool(doc.get("stalled", False))),
            sched_blob,
            summary_blob,
            region,
            blob,
        ),
    )
    _replace_run_alphas(conn, doc["run_id"], doc)

    if trigger is not None and from_state != doc.get("state"):
        conn.execute(
            """INSERT INTO run_events (at, run_id, from_state, to_state, trigger, detail_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (now, doc["run_id"], from_state, doc["state"], trigger,
             None if detail is None else json.dumps(detail, ensure_ascii=False)),
        )


def get_run(run_id, *, research_dir=None):
    """Return the parsed run dict for *run_id*, or ``None`` if absent."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return None
        row = conn.execute("SELECT doc_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return json.loads(row["doc_json"])


def get_run_state(run_id, *, research_dir=None):
    """Return only the current state string for *run_id*, or ``None`` if absent."""
    if not run_id:
        return None
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return None
        row = conn.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return row["state"] if row is not None else None


def archive_stale_runs(
    *,
    cutoff_iso,
    states=("GATE_TRIAGE", "GATE_PREFLIGHT_BLOCKED", "GATE_APPROVE_FULL", "GATE_CANCELLATION_UNVERIFIED"),
    reason="stale_gate_pruned",
    dry_run=False,
    research_dir=None,
):
    """Archive runs sitting untouched in *states* with ``updated_at < cutoff_iso``."""
    state_tuple = tuple(sorted({str(s).strip().upper() for s in (states or ()) if str(s).strip()}))
    if not state_tuple:
        return {"matched": 0, "archived": 0, "by_state": {}, "sample_run_ids": [], "dry_run": bool(dry_run)}
    placeholders = ",".join("?" for _ in state_tuple)
    if dry_run:
        with connect(research_dir, create=False) as conn:
            if conn is None:
                return {"matched": 0, "archived": 0, "by_state": {}, "sample_run_ids": [], "dry_run": True}
            by_state = {
                row[0]: int(row[1])
                for row in conn.execute(
                    f"SELECT state, COUNT(*) FROM runs WHERE state IN ({placeholders}) AND updated_at < ? GROUP BY state",
                    (*state_tuple, cutoff_iso),
                ).fetchall()
            }
            sample = [
                row[0]
                for row in conn.execute(
                    f"SELECT run_id FROM runs WHERE state IN ({placeholders}) AND updated_at < ? ORDER BY updated_at ASC LIMIT 20",
                    (*state_tuple, cutoff_iso),
                ).fetchall()
            ]
            total = sum(by_state.values())
            return {
                "matched": total,
                "archived": 0,
                "cutoff": cutoff_iso,
                "by_state": by_state,
                "sample_run_ids": sample,
                "dry_run": True,
            }

    now = _utc_now()
    detail_blob = json.dumps({"reason": reason, "cutoff": cutoff_iso}, ensure_ascii=False)
    by_state = {}
    sample = []
    with immediate_tx(research_dir) as conn:
        rows = conn.execute(
            f"SELECT run_id, state, summary_json, doc_json FROM runs WHERE state IN ({placeholders}) AND updated_at < ?",
            (*state_tuple, cutoff_iso),
        ).fetchall()
        updates = []
        events = []
        for run_id, old_state, summary_raw, doc_raw in rows:
            by_state[old_state] = by_state.get(old_state, 0) + 1
            if len(sample) < 20:
                sample.append(run_id)
            try:
                doc = json.loads(doc_raw) if doc_raw else {"run_id": run_id}
            except ValueError:
                doc = {"run_id": run_id}
            doc["state"] = "ARCHIVED"
            doc["archived_reason"] = reason
            doc["archived_from_state"] = old_state
            doc["updated_at"] = now
            doc["next_wake_at"] = None
            doc["stalled"] = False
            try:
                summary = json.loads(summary_raw) if summary_raw else _extract_run_summary(doc)
            except ValueError:
                summary = _extract_run_summary(doc)
            if isinstance(summary, dict):
                summary["state"] = "ARCHIVED"
                summary["updated_at"] = now
                summary["next_wake_at"] = None
                summary["stalled"] = False
                summary["allowed_actions"] = []
            updates.append((
                now,
                json.dumps(summary, ensure_ascii=False),
                json.dumps(doc, ensure_ascii=False),
                run_id,
            ))
            events.append((now, run_id, old_state, "ARCHIVED", "archive_stale_gates", detail_blob))
        if updates:
            conn.executemany(
                "UPDATE runs SET state='ARCHIVED', updated_at=?, next_wake_at=NULL, stalled=0, "
                "summary_json=?, doc_json=? WHERE run_id=?",
                updates,
            )
            conn.executemany(
                "INSERT INTO run_events (at, run_id, from_state, to_state, trigger, detail_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                events,
            )
    total = sum(by_state.values())
    return {
        "matched": total,
        "archived": total,
        "cutoff": cutoff_iso,
        "by_state": by_state,
        "sample_run_ids": sample,
        "dry_run": False,
    }


def run_exists(run_id, *, research_dir=None):
    """Return ``True`` if *run_id* exists in ``runs`` without decoding ``doc_json``."""
    return get_run_state(run_id, research_dir=research_dir) is not None


def has_gate_run(states, *, research_dir=None):
    """Return ``True`` if at least one run exists in *states* without decoding ``doc_json``."""
    target = tuple(sorted({s for s in (states or ()) if s}))
    if not target:
        return False
    placeholders = ",".join("?" for _ in target)
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return False
        row = conn.execute(
            f"SELECT 1 FROM runs WHERE state IN ({placeholders}) LIMIT 1",
            target,
        ).fetchone()
        return row is not None


def find_run_id_for_alpha(alpha_id, *, states=None, research_dir=None):
    """Return one owning ``run_id`` for *alpha_id* (optionally filtered by *states*) without decoding ``doc_json``."""
    if not alpha_id:
        return None
    params = [alpha_id]
    state_clause = ""
    if states is not None:
        target = tuple(sorted({s for s in states if s}))
        if not target:
            return None
        placeholders = ",".join("?" for _ in target)
        state_clause = f" AND r.state IN ({placeholders})"
        params.extend(target)
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return None
        row = conn.execute(
            f"""
            SELECT r.run_id
            FROM run_alphas AS ra
            JOIN runs AS r ON r.run_id = ra.run_id
            WHERE ra.alpha_id = ? AND ra.is_owner = 1{state_clause}
            LIMIT 1
            """,
            params,
        ).fetchone()
        return row["run_id"] if row is not None else None


def runs_for_alpha(alpha_id, *, research_dir=None):
    """Find runs that own this exact alpha ID, ignoring mentions in evidence or notes."""
    if not alpha_id:
        return []
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return []
        rows = conn.execute(
            """
            SELECT r.doc_json
            FROM run_alphas AS ra
            JOIN runs AS r ON r.run_id = ra.run_id
            WHERE ra.alpha_id = ? AND ra.is_owner = 1
            """,
            (alpha_id,),
        ).fetchall()
    return [json.loads(row["doc_json"]) for row in rows]


def _build_runs_query(columns, *, state=None, states=None, limit=None):
    params = [state] if state else list(states or ())
    where = " WHERE state IN (" + ",".join("?" for _ in params) + ")" if params else ""
    sql = f"SELECT {columns} FROM runs{where} ORDER BY updated_at DESC, run_id ASC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    return sql, params


def _run_rows(conn, *, state=None, states=None, limit=None):
    if conn is None:
        return []
    sql, params = _build_runs_query("doc_json", state=state, states=states, limit=limit)
    return [json.loads(row[0]) for row in conn.execute(sql, params)]


def _decode_summary_row(row):
    """Build a projected run summary dict from scalar columns + ``summary_json``, falling back to ``doc_json``."""
    raw_summary = row["summary_json"]
    if raw_summary is not None:
        meta = json.loads(raw_summary)
        return {
            "run_id": row["run_id"],
            "name": row["name"],
            "track": row["track"],
            "state": row["state"],
            "updated_at": row["updated_at"],
            "next_wake_at": row["next_wake_at"],
            "stalled": bool(row["stalled"]),
            "unchanged_defers": meta.get("unchanged_defers", 0),
            "execution": meta.get("execution") or {},
            "preflight_block": meta.get("preflight_block"),
            "last_error": meta.get("last_error"),
            "labs_ticket_id": meta.get("labs_ticket_id"),
            "selection_frozen": bool(meta.get("selection_frozen")),
            "full_alpha_id": meta.get("full_alpha_id"),
            "full_simulation_status": meta.get("full_simulation_status"),
            "full_prod_correlation_result": meta.get("full_prod_correlation_result"),
        }
    doc = json.loads(row["fallback_doc_json"])
    meta = _extract_run_summary(doc)
    return {
        "run_id": doc.get("run_id") if "run_id" in doc else row["run_id"],
        "name": doc.get("name") if "name" in doc else row["name"],
        "track": doc.get("track") if "track" in doc else row["track"],
        "state": doc.get("state") if "state" in doc else row["state"],
        "updated_at": doc.get("updated_at") if "updated_at" in doc else row["updated_at"],
        "next_wake_at": doc.get("next_wake_at") if "next_wake_at" in doc else row["next_wake_at"],
        "stalled": bool(doc.get("stalled", False)),
        **meta,
    }


def _run_summary_rows(conn, *, state=None, states=None, limit=None):
    if conn is None:
        return []
    sql, params = _build_runs_query(
        "run_id, name, state, track, updated_at, next_wake_at, stalled, "
        "summary_json, CASE WHEN summary_json IS NULL THEN doc_json END AS fallback_doc_json",
        state=state,
        states=states,
        limit=limit,
    )
    return [_decode_summary_row(row) for row in conn.execute(sql, params)]


def run_overview(*, groups, limit, summary_only=False, research_dir=None):
    """Read counts and bounded run groups from one consistent workspace snapshot."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return {}, [[] for _ in groups]
        conn.execute("BEGIN")
        try:
            counts = dict(conn.execute("SELECT state, COUNT(*) FROM runs GROUP BY state"))
            fetch = _run_summary_rows if summary_only else _run_rows
            pages = [fetch(conn, states=states, limit=limit) if states is None or states else []
                     for states in groups]
            return counts, pages
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")


def list_run_scheduling_rows(*, states=None, limit=None, research_dir=None):
    """Query compact scheduling rows, falling back to ``doc_json`` only when ``sched_json`` is NULL."""
    if states is not None and not states:
        return []
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return []
        sql, params = _build_runs_query(
            "run_id, state, track, created_at, updated_at, next_wake_at, stalled, "
            "sched_json, CASE WHEN sched_json IS NULL THEN doc_json END AS fallback_doc_json",
            states=states,
            limit=limit,
        )
        results = []
        for row in conn.execute(sql, params):
            if row["sched_json"] is not None:
                results.append({
                    "run_id": row["run_id"],
                    "state": row["state"],
                    "track": row["track"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                    "next_wake_at": row["next_wake_at"],
                    "stalled": bool(row["stalled"]),
                    "sched": json.loads(row["sched_json"]),
                })
            else:
                doc = json.loads(row["fallback_doc_json"])
                if not doc.get("created_at"):
                    doc["created_at"] = row["created_at"]
                if not doc.get("updated_at"):
                    doc["updated_at"] = row["updated_at"]
                if "next_wake_at" not in doc:
                    doc["next_wake_at"] = row["next_wake_at"]
                results.append(doc)
        return results


def backfill_run_sched(states, build_sched, *, research_dir=None):
    """Populate NULL ``sched_json`` columns for runs in *states* using *build_sched*."""
    state_list = list(states or ())
    if not state_list:
        return 0
    placeholders = ",".join("?" for _ in state_list)
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return 0
        probe = conn.execute(
            f"SELECT 1 FROM runs WHERE state IN ({placeholders}) AND sched_json IS NULL LIMIT 1",
            state_list,
        ).fetchone()
        if probe is None:
            return 0
    updated = 0
    with immediate_tx(research_dir) as conn:
        rows = conn.execute(
            f"SELECT run_id, doc_json FROM runs WHERE state IN ({placeholders}) AND sched_json IS NULL",
            state_list,
        ).fetchall()
        for row in rows:
            sched_blob = json.dumps(build_sched(json.loads(row["doc_json"])), ensure_ascii=False)
            conn.execute(
                "UPDATE runs SET sched_json = ? WHERE run_id = ? AND sched_json IS NULL",
                (sched_blob, row["run_id"]),
            )
            updated += 1
    return updated


def run_brief_overview(*, gate_states, limit, research_dir=None):
    """Read state counts and projected gate rows in one transaction without decoding ``doc_json``."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return {}, []
        conn.execute("BEGIN")
        try:
            counts = dict(conn.execute("SELECT state, COUNT(*) FROM runs GROUP BY state"))
            states = list(gate_states or ())
            if not states:
                gates = []
            else:
                placeholders = ",".join("?" for _ in states)
                sql = (
                    "SELECT run_id, name, state, track, updated_at FROM runs "
                    f"WHERE state IN ({placeholders}) ORDER BY updated_at DESC, run_id ASC"
                )
                params = list(states)
                if limit is not None:
                    sql += " LIMIT ?"
                    params.append(int(limit))
                gates = [
                    {
                        "run_id": row["run_id"],
                        "name": row["name"],
                        "state": row["state"],
                        "track": row["track"],
                        "updated_at": row["updated_at"],
                    }
                    for row in conn.execute(sql, params)
                ]
        finally:
            if conn.in_transaction:
                conn.execute("COMMIT")
        return counts, gates


def runs_by_prefix(prefix, *, state=None, limit=None, summary_only=False, research_dir=None):
    """Count exact, case-sensitive name/ID prefixes and decode only the requested page."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return 0, []
        params = {"state": state, "size": limit or -1}
        select_cols = (
            "page.total, runs.run_id, runs.name, runs.state, runs.track, "
            "runs.updated_at, runs.next_wake_at, runs.stalled, runs.summary_json, "
            "CASE WHEN runs.summary_json IS NULL THEN runs.doc_json END AS fallback_doc_json"
            if summary_only
            else "page.total, runs.doc_json"
        )
        if not prefix:
            where_state = "WHERE state = :state" if state else ""
            sql = f"""
                WITH page AS (
                    SELECT run_id, updated_at, count(*) OVER () AS total
                    FROM runs {where_state}
                    ORDER BY updated_at DESC, run_id ASC LIMIT :size
                )
                SELECT {select_cols} FROM page JOIN runs USING (run_id)
                ORDER BY page.updated_at DESC, page.run_id ASC
            """
        else:
            state_filter = "state = :state AND " if state else ""
            upper = _prefix_upper_bound(prefix)
            params["prefix"] = prefix
            if upper is not None:
                params["upper"] = upper
                id_pred = "run_id >= :prefix AND run_id < :upper"
                name_pred = "name >= :prefix AND name < :upper"
            else:
                id_pred = "run_id >= :prefix"
                name_pred = "name >= :prefix"
            sql = f"""
                WITH matched AS (
                    SELECT run_id, updated_at FROM runs
                    WHERE {state_filter}{id_pred}
                    UNION
                    SELECT run_id, updated_at FROM runs
                    WHERE {state_filter}{name_pred}
                ),
                page AS (
                    SELECT run_id, updated_at, count(*) OVER () AS total
                    FROM matched
                    ORDER BY updated_at DESC, run_id ASC LIMIT :size
                )
                SELECT {select_cols} FROM page JOIN runs USING (run_id)
                ORDER BY page.updated_at DESC, page.run_id ASC
            """
        rows = conn.execute(sql, params)
        total, docs = 0, []
        if summary_only:
            for row in rows:
                total = row["total"]
                docs.append(_decode_summary_row(row))
        else:
            for row_total, payload in rows:
                total = row_total
                docs.append(json.loads(payload))
        return total, docs


@contextmanager
def _connect_db_file(db_file):
    target = Path(db_file).expanduser().resolve()
    if not target.exists():
        yield None
        return
    if target.name == _DB_FILENAME:
        with connect(target.parent, create=False) as conn:
            yield conn
        return
    state = _db_state_for(target)
    with closing(_open_connection(target, state, initialize=True)) as conn:
        yield conn


def scan_harvest_runs(
    *,
    research_dir=None,
    db_file=None,
    prefix="",
    region="",
    limit_runs=None,
    include_cancelled=False,
    run_name_fn=None,
):
    """Query harvestable alpha rows and active runs via indexed ``runs`` and ``run_alphas`` scans."""
    ctx = _connect_db_file(db_file) if db_file is not None else connect(research_dir, create=False)
    with ctx as conn:
        if conn is None:
            return [], []

        clauses = []
        params = {}
        if prefix:
            upper = _prefix_upper_bound(prefix)
            params["prefix"] = prefix
            clauses.append("run_id >= :prefix")
            if upper is not None:
                params["upper"] = upper
                clauses.append("run_id < :upper")
        region_upper = region.upper() if region else ""
        if not include_cancelled:
            clauses.append("state != 'CANCELLED'")

        active_placeholders = ",".join(f"'{s}'" for s in _HARVEST_ACTIVE_STATES)

        conn.execute("BEGIN")
        try:
            has_empty_region = False
            if region_upper:
                params["region_upper"] = region_upper
                has_empty_region = conn.execute(
                    "SELECT 1 FROM runs WHERE region = '' LIMIT 1"
                ).fetchone() is not None
                clauses.append(
                    "region IN (:region_upper, '')" if has_empty_region else "region = :region_upper"
                )
            ra_region_filter = (
                " AND (ra.region = '' OR UPPER(ra.region) = :region_upper)"
                if (region_upper and has_empty_region)
                else ""
            )

            where_runs = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            cur = conn.cursor()
            cur.row_factory = None
            if limit_runs:
                params["limit_runs"] = int(limit_runs)
                items_sql = f"""
                    WITH matched AS (
                        SELECT run_id, created_at
                        FROM runs{where_runs}
                        ORDER BY created_at DESC, run_id ASC
                        LIMIT :limit_runs
                    )
                    SELECT matched.run_id, ra.region, ra.label, ra.alpha_id, ra.expression
                    FROM matched
                    JOIN run_alphas AS ra ON ra.run_id = matched.run_id
                    WHERE ra.in_rows = 1{ra_region_filter}
                    ORDER BY matched.created_at DESC, matched.run_id ASC, ra.row_order ASC
                """
                active_sql = f"""
                    WITH matched AS (
                        SELECT run_id, state, updated_at, created_at
                        FROM runs{where_runs}
                        ORDER BY created_at DESC, run_id ASC
                        LIMIT :limit_runs
                    )
                    SELECT m.run_id, m.state, m.updated_at,
                           CASE WHEN r.summary_json IS NOT NULL
                                     AND json_extract(r.summary_json, '$.execution.total') IS NOT NULL
                                THEN r.summary_json ELSE r.doc_json END
                    FROM matched AS m
                    JOIN runs AS r ON r.run_id = m.run_id
                    WHERE m.state IN ({active_placeholders})
                    ORDER BY m.created_at DESC, m.run_id ASC
                """
            else:
                r_clauses = ["r." + clause for clause in clauses]
                r_where = (" WHERE " + " AND ".join(r_clauses)) if r_clauses else ""
                items_sql = f"""
                    SELECT r.run_id, ra.region, ra.label, ra.alpha_id, ra.expression
                    FROM runs AS r
                    JOIN run_alphas AS ra ON ra.run_id = r.run_id
                    {r_where}{" AND " if r_where else " WHERE "}ra.in_rows = 1{ra_region_filter}
                    ORDER BY r.created_at DESC, r.run_id ASC, ra.row_order ASC
                """
                active_base = [c for c in clauses if c != "state != 'CANCELLED'"]
                active_clauses = [*active_base, f"state IN ({active_placeholders})"]
                active_sql = (
                    "SELECT run_id, state, updated_at, "
                    "CASE WHEN summary_json IS NOT NULL "
                    "AND json_extract(summary_json, '$.execution.total') IS NOT NULL "
                    "THEN summary_json ELSE doc_json END FROM runs "
                    "WHERE " + " AND ".join(active_clauses) + " ORDER BY created_at DESC, run_id ASC"
                )

            item_rows = cur.execute(items_sql, params).fetchall()
            active_rows = cur.execute(active_sql, params).fetchall()
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")

    name_cache = {}
    if run_name_fn is not None:
        items = []
        for row in item_rows:
            rid = row[0]
            rname = name_cache.get(rid)
            if rname is None:
                rname = run_name_fn(rid)
                name_cache[rid] = rname
            items.append({
                "run": rname,
                "region": row[1],
                "label": row[2],
                "alpha_id": row[3],
                "expression": row[4],
            })
    else:
        items = [
            {
                "run_id": row[0],
                "region": row[1],
                "label": row[2],
                "alpha_id": row[3],
                "expression": row[4],
            }
            for row in item_rows
        ]
    still_running = []
    for row in active_rows:
        rid, st, up, raw_doc = row[0], row[1], row[2], row[3]
        try:
            doc = json.loads(raw_doc) if raw_doc else {}
        except Exception:
            continue
        if not isinstance(doc, dict):
            doc = {}
        ex = doc.get("execution") or {}
        arms = doc.get("arms") or []
        entry = {
            "run_id": rid,
            "state": st,
            "accepted": ex.get("accepted", 0),
            "finished": ex.get("finished", 0),
            "total": ex.get("total", len(arms)),
            "updated_at": up,
        }
        if run_name_fn is not None:
            rname = name_cache.get(rid)
            if rname is None:
                rname = run_name_fn(rid)
                name_cache[rid] = rname
            entry["name"] = rname
        still_running.append(entry)
    return items, still_running


def list_request_fingerprints(*, research_dir=None):
    """Return distinct non-empty ``request_fingerprint`` values via a covering index scan."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return []
        return [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT request_fingerprint FROM runs "
                "WHERE request_fingerprint IS NOT NULL AND request_fingerprint != ''"
            )
        ]


def find_active_by_fingerprint(fingerprint, active_states, *, research_dir=None, summary_only=False):
    """Return the active run matching *fingerprint*, or ``None``.

    When *summary_only* is ``True``, selects only scalar ``run_id`` and
    ``state`` columns without decoding ``doc_json``.
    """
    if not fingerprint or not active_states:
        return None
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return None
        placeholders = ",".join("?" for _ in active_states)
        if summary_only:
            row = conn.execute(
                f"SELECT run_id, state FROM runs WHERE request_fingerprint = ? AND state IN ({placeholders}) LIMIT 1",
                [fingerprint, *sorted(active_states)],
            ).fetchone()
            return {"run_id": row["run_id"], "state": row["state"]} if row is not None else None
        row = conn.execute(
            f"SELECT doc_json FROM runs WHERE request_fingerprint = ? AND state IN ({placeholders}) LIMIT 1",
            [fingerprint, *sorted(active_states)],
        ).fetchone()
        return json.loads(row["doc_json"]) if row is not None else None


def run_counts(*, research_dir=None):
    """Count runs by state without loading their JSON documents."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return {}
        return dict(conn.execute("SELECT state, COUNT(*) FROM runs GROUP BY state"))


def _is_selection_receipt(path):
    prefix, marker, suffix = path.stem.rpartition("-selection")
    return bool(prefix and marker and (not suffix or (len(suffix) == 7 and suffix.startswith("-"))))


def legacy_run_documents(runs_dir):
    """Read validated legacy run files without creating or updating workspace state."""
    for path in sorted(Path(runs_dir).glob("*.json")):
        if path.name.startswith(".") or _is_selection_receipt(path):
            continue
        doc, err = cache_store.load_json(path)
        if not err and isinstance(doc, dict) and doc.get("run_id") == path.stem and doc.get("state"):
            yield path, doc


# ---------------------------------------------------------------------------
# Simulation Slot Journals & Quota Snapshots
# ---------------------------------------------------------------------------
def load_slot_journal(fingerprint, *, research_dir=None, legacy_path=None):
    """Load the slot journal for *fingerprint* from ``workspace.db`` or legacy JSON."""
    with connect(research_dir, create=False) as conn:
        if conn is not None:
            row = conn.execute(
                "SELECT journal_json FROM slot_journals WHERE account_fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            if row is not None:
                try:
                    return json.loads(row["journal_json"])
                except ValueError as exc:
                    raise cache_store.CacheError("simulation slot journal in SQLite is invalid JSON") from exc
    legacy, error = (cache_store.load_json(legacy_path) if legacy_path is not None else (None, "missing"))
    if not error:
        return legacy
    if error != "missing":
        raise cache_store.CacheError(f"simulation slot journal cannot be read safely: {error}")
    return {"version": 1, "account_fingerprint": fingerprint, "reservations": {}}


def has_slot_reservations(*, research_dir=None):
    """Check whether SQLite contains any active slot reservations."""
    with connect(research_dir, create=False) as conn:
        return conn is not None and conn.execute(
            """
            SELECT 1 FROM slot_journals
            WHERE EXISTS (SELECT 1 FROM json_each(journal_json, '$.reservations'))
            LIMIT 1
            """
        ).fetchone() is not None


def save_slot_journal(fingerprint, journal, *, research_dir=None, import_only=False):
    """Persist *journal* atomically, preserving any current row during legacy import."""
    quota = journal.get("quota")
    with immediate_tx(research_dir, durable=import_only) as conn:
        if import_only and conn.execute(
            "SELECT 1 FROM slot_journals WHERE account_fingerprint = ?", (fingerprint,),
        ).fetchone() is not None:
            return
        conn.execute(
            """
            INSERT INTO slot_journals (account_fingerprint, journal_json, quota_json, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(account_fingerprint) DO UPDATE SET
                journal_json=excluded.journal_json,
                quota_json=excluded.quota_json,
                updated_at=excluded.updated_at
            """,
            (
                fingerprint,
                json.dumps(journal, ensure_ascii=False),
                None if quota is None else json.dumps(quota, ensure_ascii=False),
                time.time(),
            ),
        )


def latest_quota_snapshot(*, research_dir=None, legacy_dir=None):
    """Return the freshest recorded quota snapshot from ``slot_journals`` or legacy files."""
    latest = None
    migrated_accounts = set()
    with connect(research_dir, create=False) as conn:
        if conn is not None:
            for row in conn.execute("SELECT account_fingerprint, quota_json FROM slot_journals"):
                migrated_accounts.add(row["account_fingerprint"])
                if row["quota_json"] is None:
                    continue
                try:
                    quota = json.loads(row["quota_json"])
                except ValueError:
                    continue
                if isinstance(quota, dict) and type(quota.get("observed_at")) in (int, float):
                    if latest is None or quota["observed_at"] > latest["observed_at"]:
                        latest = quota
    slot_dir = Path(legacy_dir) if legacy_dir else (Path(research_dir or research_paths.ensure_dir()) / "simulation-slots")
    try:
        with os.scandir(slot_dir) as entries:
            legacy_files = sorted(
                entry.path for entry in entries
                if entry.name.endswith(".json") and not entry.name.startswith(".") and entry.is_file()
            )
    except OSError:
        legacy_files = []
    for path in legacy_files:
        raw, err = cache_store.load_json(path)
        if err or not isinstance(raw, dict):
            continue
        fingerprint = raw.get("account_fingerprint")
        if not isinstance(fingerprint, str) or fingerprint in migrated_accounts:
            continue
        quota = raw.get("quota")
        if isinstance(quota, dict) and type(quota.get("observed_at")) in (int, float):
            if latest is None or quota["observed_at"] > latest["observed_at"]:
                latest = quota
    return latest


# ---------------------------------------------------------------------------
# Shelf Projection
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# BRAIN Labs Diagnostic Tickets
# ---------------------------------------------------------------------------
def _row_to_ticket(row):
    return {
        "ticket_id": row["ticket_id"],
        "status": row["status"],
        "trigger_rule": row["trigger_rule"],
        "region": row["region"],
        "universe": row["universe"],
        "delay": int(row["delay"]),
        "dataset": row["dataset"],
        "fields": json.loads(row["fields_json"]),
        "questions": json.loads(row["questions_json"]),
        "expected_metrics": json.loads(row["expected_metrics_json"]),
        "branches": json.loads(row["branches_json"]),
        "notebook_snippet": row["notebook_snippet"],
        "source_run_id": row["source_run_id"],
        "resolution": None if row["resolution_json"] is None else json.loads(row["resolution_json"]),
        "selected_branch": row["selected_branch"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "resolved_at": row["resolved_at"],
    }


def insert_labs_ticket(ticket, *, run=None, from_state=None, research_dir=None):
    """Create a ticket and optionally move its associated run into the Labs gate atomically."""
    with immediate_tx(research_dir) as conn:
        conn.execute(
            """
            INSERT INTO labs_tickets (
                ticket_id, status, trigger_rule, region, universe, delay, dataset,
                fields_json, questions_json, expected_metrics_json, branches_json,
                notebook_snippet, source_run_id, resolution_json, selected_branch,
                created_at, updated_at, resolved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket["ticket_id"],
                ticket["status"],
                ticket["trigger_rule"],
                ticket["region"].upper(),
                ticket["universe"].upper(),
                int(ticket["delay"]),
                ticket.get("dataset"),
                json.dumps(ticket["fields"], ensure_ascii=False),
                json.dumps(ticket["questions"], ensure_ascii=False),
                json.dumps(ticket["expected_metrics"], ensure_ascii=False),
                json.dumps(ticket["branches"], ensure_ascii=False),
                ticket["notebook_snippet"],
                ticket.get("source_run_id"),
                None if ticket.get("resolution") is None else json.dumps(ticket["resolution"], ensure_ascii=False),
                ticket.get("selected_branch"),
                ticket["created_at"],
                ticket["updated_at"],
                ticket.get("resolved_at"),
            ),
        )
        if run is not None:
            _write_run(conn, run, from_state=from_state, trigger="act:request-labs",
                       detail={"ticket_id": ticket["ticket_id"]})
    return ticket


def get_labs_ticket(ticket_id, *, research_dir=None):
    """Fetch a single BRAIN Labs ticket by *ticket_id*, or ``None`` if absent."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return None
        row = conn.execute("SELECT * FROM labs_tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        return None if row is None else _row_to_ticket(row)


def close_labs_ticket(ticket_id, updates, *, resumable_states, research_dir=None):
    """Close an OPEN ticket and restore its linked Labs-gate run in one transaction."""
    with immediate_tx(research_dir) as conn:
        row = conn.execute("SELECT * FROM labs_tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        if row is None or row["status"] != "OPEN":
            return (None if row is None else _row_to_ticket(row)), None, False
        merged = {**_row_to_ticket(row), **updates}
        transition = None
        run_id = merged["source_run_id"]
        if run_id:
            run = conn.execute("SELECT doc_json FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            doc = json.loads(run["doc_json"]) if run is not None else {}
            if doc.get("state") == "GATE_LABS" and doc.get("labs_ticket_id") == ticket_id:
                previous = doc.get("pre_labs_state")
                if previous not in resumable_states:
                    raise ValueError(f"unrecognized Labs resume state {previous!r}")
                info = {key: merged[key] for key in
                        ("ticket_id", "status", "resolution", "selected_branch", "resolved_at")}
                doc.update(state=previous, updated_at=merged["updated_at"], labs_resolution=info)
                _write_run(conn, doc, from_state="GATE_LABS", trigger=f"labs:{merged['status'].lower()}",
                           detail={"ticket_id": ticket_id})
                transition = {"run_id": run_id, "state": previous}
        conn.execute(
            """
            UPDATE labs_tickets
            SET status = ?, resolution_json = ?, selected_branch = ?, updated_at = ?, resolved_at = ?
            WHERE ticket_id = ?
            """,
            (
                merged["status"],
                None if merged.get("resolution") is None else json.dumps(merged["resolution"], ensure_ascii=False),
                merged.get("selected_branch"),
                merged["updated_at"],
                merged.get("resolved_at"),
                ticket_id,
            ),
        )
        return merged, transition, True


def list_labs_tickets(*, status=None, field=None, limit=50, research_dir=None):
    """List BRAIN Labs tickets ordered newest first."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return []
        predicates = []
        params = []
        if status:
            predicates.append("status = ?")
            params.append(status.upper())
        if field:
            predicates.append("EXISTS (SELECT 1 FROM json_each(fields_json) WHERE value = ? COLLATE NOCASE)")
            params.append(field)
        where = " WHERE " + " AND ".join(predicates) if predicates else ""
        rows = conn.execute(
            f"SELECT * FROM labs_tickets{where} ORDER BY updated_at DESC, ticket_id ASC LIMIT ?",
            (*params, -1 if limit is None else limit),
        )
        return [_row_to_ticket(row) for row in rows]


def summarize_open_labs_tickets(*, limit, research_dir=None):
    """Return the open ticket count and a bounded projection without reading ticket bodies."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return 0, []
        conn.execute("BEGIN")
        try:
            count = conn.execute("SELECT COUNT(*) FROM labs_tickets WHERE status = 'OPEN'").fetchone()[0]
            rows = conn.execute(
                """SELECT ticket_id, trigger_rule, region, universe, delay, fields_json, source_run_id
                   FROM labs_tickets WHERE status = 'OPEN'
                   ORDER BY updated_at DESC, ticket_id ASC LIMIT ?""",
                (limit,),
            )
            return count, [{"fields": json.loads(row["fields_json"]), **{
                key: row[key] for key in ("ticket_id", "trigger_rule", "region", "universe", "delay", "source_run_id")
            }} for row in rows]
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")


def find_open_blocking_tickets(region, universe, delay, fields, *, limit=20, research_dir=None):
    """Return a bounded result of matching open tickets in a scope without reading ticket bodies."""
    target_fields = {f.casefold(): f for f in fields if f}
    if not target_fields:
        return []
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return []
        rows = conn.execute(
            """
            SELECT ticket_id, trigger_rule, fields_json
            FROM labs_tickets
            WHERE status = 'OPEN' AND region = ? AND universe = ? AND delay = ?
              AND EXISTS (
                SELECT 1 FROM json_each(fields_json) AS ticket_field
                JOIN json_each(?) AS target_field ON ticket_field.value = target_field.value COLLATE NOCASE
              )
            ORDER BY created_at ASC, ticket_id ASC LIMIT ?
            """,
            (str(region).upper(), str(universe).upper(), int(delay), json.dumps(list(target_fields)), limit),
        )
        return [{
            "ticket_id": row["ticket_id"],
            "trigger_rule": row["trigger_rule"],
            "overlapping_fields": sorted({target_fields[field.casefold()]
                                          for field in json.loads(row["fields_json"])
                                          if field.casefold() in target_fields}),
        } for row in rows]


def find_open_blocking_tickets_batch(targets, *, research_dir=None):
    """Return the earliest open blocking ticket ID for each requested ``(region, universe, delay, field)`` target."""
    requested = {
        (str(region).upper(), str(universe).upper(), int(delay), field.casefold())
        for region, universe, delay, field in targets
        if field
    }
    if not requested:
        return {}
    requested_scopes = {(region, universe, delay) for region, universe, delay, _ in requested}
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return {}
        rows = conn.execute(
            """
            SELECT ticket_id, region, universe, delay, fields_json
            FROM labs_tickets
            WHERE status = 'OPEN'
            ORDER BY created_at ASC, ticket_id ASC
            """
        )
        matches = {}
        for row in rows:
            scope = (str(row["region"]).upper(), str(row["universe"]).upper(), int(row["delay"]))
            if scope not in requested_scopes:
                continue
            for field in json.loads(row["fields_json"]):
                if not field:
                    continue
                key = (*scope, field.casefold())
                if key in requested and key not in matches:
                    matches[key] = row["ticket_id"]
                    if len(matches) == len(requested):
                        return matches
        return matches


# ---------------------------------------------------------------------------
# Candidate Shelf (SQLite WAL replacement for submit-buffer.jsonl)
# ---------------------------------------------------------------------------
def apply_shelf_event(state, event):
    """Apply one shelf journal event to ``state`` in place."""
    alpha_id = event.get("alpha_id")
    if not alpha_id:
        return
    kind = event.get("event")
    if kind == "shelved":
        state[alpha_id] = dict(event)
    elif kind == "status_synced":
        entry = state.setdefault(alpha_id, {"alpha_id": alpha_id, "eligible": False})
        entry.update({key: value for key, value in event.items()
                      if key not in {"event", "at", "event_id"}})
        if event.get("platform_status") == "ACTIVE":
            entry.update(state="consumed", closed_at=event.get("date_submitted") or event.get("at"))
    elif kind in {"consumed", "dropped"}:
        entry = state.get(alpha_id)
        if entry is not None:
            entry["state"] = kind
            entry["closed_at"] = event.get("at")


def _shelf_store_ref(path):
    resolved = Path(path).expanduser().resolve()
    return resolved.parent, resolved.name, resolved


def _shelf_entry_row(store_key, alpha_id, entry, last_event_id, last_event_json, updated_at):
    state_val = entry.get("state")
    state_col = state_val if state_val in {"consumed", "dropped"} else "open"
    status_col = entry.get("status") if isinstance(entry.get("status"), str) else None
    platform_status_col = (
        entry.get("platform_status") if isinstance(entry.get("platform_status"), str) else None
    )
    eligible_col = 1 if entry.get("eligible") else 0
    return (
        store_key,
        alpha_id,
        state_col,
        status_col,
        platform_status_col,
        eligible_col,
        last_event_id,
        last_event_json,
        json.dumps(entry, ensure_ascii=False),
        updated_at,
    )


def _upsert_shelf_entries(conn, store_key, state, dirty_entries, updated_at):
    if not dirty_entries:
        return
    conn.executemany(
        """
        INSERT OR REPLACE INTO shelf_entries (
            store_key, alpha_id, state, status, platform_status, eligible,
            last_event_id, last_event_json, entry_json, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            _shelf_entry_row(store_key, aid, state[aid], ev_id, ev_json, updated_at)
            for aid, (ev_id, ev_json) in dirty_entries.items()
        ],
    )


def _legacy_line_hash(line_idx, raw_line):
    digest = hashlib.sha256(f"{line_idx}:{raw_line}".encode()).hexdigest()
    return f"legacy:{digest}"


def _iter_jsonl_lines(text: str) -> list[str]:
    """Split JSONL text strictly on LF/CRLF so embedded U+2028/U+2029/U+0085 stay intact."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [line.rstrip("\r") for line in lines]


def _read_legacy_jsonl_dicts(
    legacy_path,
    *,
    strict=False,
    errors="replace",
    non_dict_error="legacy JSONL contains a non-object row",
):
    rows = []
    text = legacy_path.read_text(encoding="utf-8", errors=errors)
    for line_idx, raw_line in enumerate(_iter_jsonl_lines(text)):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except ValueError:
            if strict:
                raise
            continue
        if not isinstance(item, dict):
            if strict:
                raise ValueError(non_dict_error)
            continue
        rows.append((line_idx, stripped, item))
    return rows


def _ensure_legacy_imported(
    db_dir,
    store_key,
    legacy_path,
    import_tx_fn,
    *,
    store_kind=None,
    strict=False,
):
    if legacy_path is None or not legacy_path.exists():
        return True
    try:
        st = legacy_path.stat()
    except FileNotFoundError:
        return True
    except OSError:
        if strict:
            raise
        return False
    if db_path(db_dir).exists():
        try:
            with connect(db_dir, create=False) as conn:
                if conn is not None:
                    if store_kind is None:
                        recorded = conn.execute(
                            "SELECT source_mtime_ns, source_size FROM shelf_imports WHERE store_key = ?",
                            (store_key,),
                        ).fetchone()
                    else:
                        recorded = conn.execute(
                            "SELECT source_mtime_ns, source_size FROM jsonl_imports WHERE store_kind = ? AND store_key = ?",
                            (store_kind, store_key),
                        ).fetchone()
                    if (recorded is not None
                            and recorded["source_mtime_ns"] == st.st_mtime_ns
                            and recorded["source_size"] == st.st_size):
                        return True
        except sqlite3.Error:
            pass
    try:
        with immediate_tx(db_dir) as conn:
            import_tx_fn(conn, store_key, legacy_path)
        return True
    except (sqlite3.Error, OSError):
        if strict:
            raise
        return False


def _read_jsonl_store(path, *, ensure_imported, from_db, from_legacy=None, empty_factory=list):
    db_dir, store_key, legacy_path = _shelf_store_ref(path)
    if not db_path(db_dir).exists() and not legacy_path.exists():
        return empty_factory()
    if not ensure_imported(db_dir, store_key, legacy_path):
        if from_legacy is not None:
            return from_legacy(legacy_path)
        return empty_factory()
    with connect(db_dir, create=False) as conn:
        if conn is None:
            return empty_factory()
        return from_db(conn, store_key)


def _maybe_import_legacy_shelf_tx(conn, store_key, legacy_path, *, strict=False):
    if legacy_path is None or not legacy_path.exists():
        return False
    st = legacy_path.stat()
    recorded = conn.execute(
        "SELECT source_mtime_ns, source_size FROM shelf_imports WHERE store_key = ?",
        (store_key,),
    ).fetchone()
    if recorded is not None and recorded["source_mtime_ns"] == st.st_mtime_ns and recorded["source_size"] == st.st_size:
        return False

    parsed = _read_legacy_jsonl_dicts(
        legacy_path,
        strict=strict,
        errors="strict",
        non_dict_error="shelf contains a non-object event",
    )
    alpha_ids = sorted({
        str(ev.get("alpha_id"))
        for _, _, ev in parsed
        if isinstance(ev.get("alpha_id"), str) and ev.get("alpha_id")
    })
    state_map = {}
    if alpha_ids:
        rows = conn.execute(
            """
            SELECT alpha_id, entry_json
            FROM shelf_entries
            WHERE store_key = ? AND alpha_id IN (SELECT value FROM json_each(?))
            """,
            (store_key, json.dumps(alpha_ids, separators=(",", ":"))),
        ).fetchall()
        for row in rows:
            state_map[row["alpha_id"]] = json.loads(row["entry_json"])

    now = _utc_now()
    dirty_entries = {}
    for line_idx, raw_line, ev in parsed:
        raw_alpha_id = ev.get("alpha_id")
        alpha_id = raw_alpha_id if isinstance(raw_alpha_id, str) else ""
        explicit_id = ev.get("event_id")
        if isinstance(explicit_id, str) and explicit_id:
            row_event_id = explicit_id
        else:
            row_event_id = _legacy_line_hash(line_idx, raw_line)
        event_json = json.dumps(ev, ensure_ascii=False)
        cursor = conn.execute(
            """
            INSERT OR IGNORE INTO shelf_events (
                store_key, alpha_id, event_id, event_type, at, event_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                store_key,
                alpha_id,
                row_event_id,
                str(ev.get("event") or ""),
                ev.get("at") if isinstance(ev.get("at"), str) else None,
                event_json,
            ),
        )
        if cursor.rowcount == 1 and alpha_id:
            apply_shelf_event(state_map, ev)
            if alpha_id in state_map:
                dirty_entries[alpha_id] = (row_event_id, event_json)

    _upsert_shelf_entries(conn, store_key, state_map, dirty_entries, now)

    conn.execute(
        """
        INSERT OR REPLACE INTO shelf_imports (
            store_key, source_path, source_mtime_ns, source_size, imported_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (store_key, str(legacy_path), st.st_mtime_ns, st.st_size, now),
    )
    return True


def append_shelf_events(path, candidate_events):
    """Atomically validate, deduplicate, and persist a batch of shelf events in SQLite WAL."""
    candidate_events = list(candidate_events)
    if not candidate_events:
        return []
    db_dir, store_key, legacy_path = _shelf_store_ref(path)
    comparable = lambda row: {key: value for key, value in row.items()
                              if key not in {"at", "event_id"}}
    with immediate_tx(db_dir, durable=True) as conn:
        _maybe_import_legacy_shelf_tx(conn, store_key, legacy_path, strict=True)
        alpha_ids = sorted({
            ev.get("alpha_id")
            for ev in candidate_events
            if isinstance(ev.get("alpha_id"), str) and ev.get("alpha_id")
        })
        needs_empty_alpha = any(
            not isinstance(ev.get("alpha_id"), str) or not ev.get("alpha_id")
            for ev in candidate_events
        )
        state = {}
        last_by_alpha = {}
        if alpha_ids:
            rows = conn.execute(
                """
                SELECT alpha_id, last_event_json, entry_json
                FROM shelf_entries
                WHERE store_key = ? AND alpha_id IN (SELECT value FROM json_each(?))
                """,
                (store_key, json.dumps(alpha_ids, separators=(",", ":"))),
            ).fetchall()
            for row in rows:
                aid = row["alpha_id"]
                state[aid] = json.loads(row["entry_json"])
                last_by_alpha[aid] = json.loads(row["last_event_json"])
            missing_ids = [aid for aid in alpha_ids if aid not in last_by_alpha]
            if missing_ids:
                ev_rows = conn.execute(
                    """
                    SELECT alpha_id, event_json
                    FROM shelf_events
                    WHERE store_key = ? AND alpha_id IN (SELECT value FROM json_each(?))
                    ORDER BY seq ASC
                    """,
                    (store_key, json.dumps(missing_ids, separators=(",", ":"))),
                ).fetchall()
                for row in ev_rows:
                    last_by_alpha[row["alpha_id"]] = json.loads(row["event_json"])
        if needs_empty_alpha:
            row = conn.execute(
                """
                SELECT event_json FROM shelf_events
                WHERE store_key = ? AND alpha_id = ''
                ORDER BY seq DESC LIMIT 1
                """,
                (store_key,),
            ).fetchone()
            if row is not None:
                last_by_alpha[None] = json.loads(row["event_json"])

        results = []
        event_inserts = []
        dirty_entries = {}
        now = _utc_now()
        for event in candidate_events:
            alpha_id = event.get("alpha_id")
            lookup_key = alpha_id if isinstance(alpha_id, str) and alpha_id else None
            previous = last_by_alpha.get(lookup_key)
            kind = event.get("event")
            if kind in {"consumed", "dropped"}:
                current = state.get(alpha_id)
                if not current or current.get("state") in {"consumed", "dropped"}:
                    results.append(False)
                    continue
            if kind == "status_synced":
                current = state.get(alpha_id, {})
                if ((current.get("state") == "consumed" or current.get("platform_status") == "ACTIVE")
                        and event.get("platform_status") == "UNSUBMITTED"):
                    results.append(False)
                    continue
                if all(current.get(key) == value for key, value in event.items()
                       if key not in {"event", "at", "selection_id"}):
                    results.append(False)
                    continue
            if previous and comparable(previous) == comparable(event):
                results.append(False)
                continue
            accepted = dict(event)
            event_id = hashlib.sha256(json.dumps(
                {"event": comparable(accepted), "previous": previous}, sort_keys=True,
                separators=(",", ":")).encode("utf-8")).hexdigest()
            accepted["event_id"] = event_id
            event_json = json.dumps(accepted, ensure_ascii=False)
            event_inserts.append((
                store_key,
                lookup_key or "",
                event_id,
                str(kind or ""),
                accepted.get("at") if isinstance(accepted.get("at"), str) else None,
                event_json,
            ))
            last_by_alpha[lookup_key] = accepted
            apply_shelf_event(state, accepted)
            if lookup_key and lookup_key in state:
                dirty_entries[lookup_key] = (event_id, event_json)
            results.append(True)

        if event_inserts:
            conn.executemany(
                """
                INSERT INTO shelf_events (
                    store_key, alpha_id, event_id, event_type, at, event_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                event_inserts,
            )
        _upsert_shelf_entries(conn, store_key, state, dirty_entries, now)
        return results


def _replay_legacy_shelf_state(legacy_path):
    state = {}
    for _, _, ev in _read_legacy_jsonl_dicts(legacy_path, strict=False, errors="strict"):
        apply_shelf_event(state, ev)
    return state


def list_shelf_events(path):
    """Return every shelf event for ``path`` in chronological order."""
    return _read_jsonl_store(
        path,
        ensure_imported=lambda db_dir, store_key, legacy_path: _ensure_legacy_imported(
            db_dir, store_key, legacy_path, _maybe_import_legacy_shelf_tx
        ),
        from_db=lambda conn, store_key: [
            json.loads(row["event_json"])
            for row in conn.execute(
                "SELECT event_json FROM shelf_events WHERE store_key = ? ORDER BY seq ASC",
                (store_key,),
            ).fetchall()
        ],
        from_legacy=lambda legacy_path: [
            ev for _, _, ev in _read_legacy_jsonl_dicts(legacy_path, strict=False, errors="strict")
        ],
        empty_factory=list,
    )


def list_open_shelf_entries(path):
    """Return open (non-consumed, non-dropped) shelf entries sorted by ``alpha_id``."""
    return _read_jsonl_store(
        path,
        ensure_imported=lambda db_dir, store_key, legacy_path: _ensure_legacy_imported(
            db_dir, store_key, legacy_path, _maybe_import_legacy_shelf_tx
        ),
        from_db=lambda conn, store_key: [
            json.loads(row["entry_json"])
            for row in conn.execute(
                """
                SELECT entry_json FROM shelf_entries
                WHERE store_key = ? AND state = 'open'
                ORDER BY alpha_id ASC
                """,
                (store_key,),
            ).fetchall()
        ],
        from_legacy=lambda legacy_path: [
            entry
            for _, entry in sorted(_replay_legacy_shelf_state(legacy_path).items())
            if entry.get("state") not in {"consumed", "dropped"}
        ],
        empty_factory=list,
    )


def list_shelf_alpha_ids(path):
    """Return all known ``alpha_id`` values in the shelf store sorted lexicographically."""
    return _read_jsonl_store(
        path,
        ensure_imported=lambda db_dir, store_key, legacy_path: _ensure_legacy_imported(
            db_dir, store_key, legacy_path, _maybe_import_legacy_shelf_tx
        ),
        from_db=lambda conn, store_key: [
            row["alpha_id"]
            for row in conn.execute(
                "SELECT alpha_id FROM shelf_entries WHERE store_key = ? ORDER BY alpha_id ASC",
                (store_key,),
            ).fetchall()
        ],
        from_legacy=lambda legacy_path: sorted(_replay_legacy_shelf_state(legacy_path)),
        empty_factory=list,
    )


def has_shelf_entries(path):
    """Return True if the shelf store has any entries in SQLite or a legacy JSONL file."""
    db_dir, store_key, legacy_path = _shelf_store_ref(path)
    if legacy_path.exists():
        return True
    if not db_path(db_dir).exists():
        return False
    with connect(db_dir, create=False) as conn:
        if conn is None:
            return False
        row = conn.execute(
            "SELECT 1 FROM shelf_entries WHERE store_key = ? LIMIT 1",
            (store_key,),
        ).fetchone()
        return row is not None


def _jsonl_import_needed(conn, store_kind, store_key, legacy_path):
    if legacy_path is None or not legacy_path.exists():
        return None
    st = legacy_path.stat()
    recorded = conn.execute(
        "SELECT source_mtime_ns, source_size FROM jsonl_imports WHERE store_kind = ? AND store_key = ?",
        (store_kind, store_key),
    ).fetchone()
    if (recorded is not None
            and recorded["source_mtime_ns"] == st.st_mtime_ns
            and recorded["source_size"] == st.st_size):
        return None
    return st


def _record_jsonl_import(conn, store_kind, store_key, legacy_path, st):
    conn.execute(
        """
        INSERT OR REPLACE INTO jsonl_imports (
            store_kind, store_key, source_path, source_mtime_ns, source_size, imported_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (store_kind, store_key, str(legacy_path), st.st_mtime_ns, st.st_size, _utc_now()),
    )


def _maybe_import_legacy_jsonl_tx(conn, store_key, legacy_path, *, store_kind, row_builder, insert_sql):
    st = _jsonl_import_needed(conn, store_kind, store_key, legacy_path)
    if st is None:
        return False
    rows = [
        row_builder(store_key, item, _legacy_line_hash(idx, raw))
        for idx, raw, item in _read_legacy_jsonl_dicts(legacy_path)
    ]
    if rows:
        conn.executemany(insert_sql, rows)
    _record_jsonl_import(conn, store_kind, store_key, legacy_path, st)
    return True


_VIEW_LOG_IMPORT_SQL = """
INSERT OR IGNORE INTO view_logs (
    store_key, ts, tool, view, note, alpha_ids_json, entry_json, legacy_hash
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
"""

_METADATA_LOG_IMPORT_SQL = """
INSERT OR IGNORE INTO metadata_logs (
    store_key, alpha_id, event, at, record_json, legacy_hash
) VALUES (?, ?, ?, ?, ?, ?)
"""

_RULES_SNAPSHOT_IMPORT_SQL = """
INSERT OR IGNORE INTO rules_snapshots (
    store_key, kind, name, scope_json, observed_at, record_json, legacy_hash
) VALUES (?, ?, ?, ?, ?, ?, ?)
"""


def _view_log_row(store_key, entry, legacy_hash=None):
    raw_ids = entry.get("alpha_ids")
    alpha_ids = [val for val in raw_ids if val] if isinstance(raw_ids, (list, tuple)) else []
    return (
        store_key,
        entry.get("ts") if isinstance(entry.get("ts"), str) else None,
        entry.get("tool") if isinstance(entry.get("tool"), str) else None,
        entry.get("view") if isinstance(entry.get("view"), str) else None,
        entry.get("note") if isinstance(entry.get("note"), str) else None,
        json.dumps(alpha_ids, ensure_ascii=False, separators=(",", ":")),
        json.dumps(entry, ensure_ascii=False),
        legacy_hash,
    )


def append_view_log(path, entry):
    """Persist one validation/test-view audit entry into SQLite WAL ``view_logs``."""
    db_dir, store_key, legacy_path = _shelf_store_ref(path)
    with immediate_tx(db_dir) as conn:
        _maybe_import_legacy_jsonl_tx(
            conn,
            store_key,
            legacy_path,
            store_kind="views",
            row_builder=_view_log_row,
            insert_sql=_VIEW_LOG_IMPORT_SQL,
        )
        conn.execute(
            """
            INSERT INTO view_logs (
                store_key, ts, tool, view, note, alpha_ids_json, entry_json, legacy_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            _view_log_row(store_key, entry, None),
        )
    return entry


def list_view_logs(path, *, alpha=None, limit=None):
    """Return recorded view audit entries for ``path`` in chronological order."""
    def _from_legacy(legacy_path):
        items = [item for _, _, item in _read_legacy_jsonl_dicts(legacy_path)]
        if alpha:
            items = [
                item for item in items
                if isinstance(item.get("alpha_ids"), list) and alpha in item["alpha_ids"]
            ]
        return items[-limit:] if isinstance(limit, int) and limit > 0 else items

    def _from_db(conn, store_key):
        if alpha:
            if isinstance(limit, int) and limit > 0:
                rows = conn.execute(
                    """
                    SELECT entry_json FROM (
                        SELECT seq, entry_json FROM view_logs
                        WHERE store_key = ?
                          AND EXISTS (SELECT 1 FROM json_each(alpha_ids_json) WHERE value = ?)
                        ORDER BY seq DESC LIMIT ?
                    ) ORDER BY seq ASC
                    """,
                    (store_key, alpha, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT entry_json FROM view_logs
                    WHERE store_key = ?
                      AND EXISTS (SELECT 1 FROM json_each(alpha_ids_json) WHERE value = ?)
                    ORDER BY seq ASC
                    """,
                    (store_key, alpha),
                ).fetchall()
        elif isinstance(limit, int) and limit > 0:
            rows = conn.execute(
                """
                SELECT entry_json FROM (
                    SELECT seq, entry_json FROM view_logs
                    WHERE store_key = ?
                    ORDER BY seq DESC LIMIT ?
                ) ORDER BY seq ASC
                """,
                (store_key, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT entry_json FROM view_logs WHERE store_key = ? ORDER BY seq ASC",
                (store_key,),
            ).fetchall()
        return [json.loads(row["entry_json"]) for row in rows]

    return _read_jsonl_store(
        path,
        ensure_imported=lambda db_dir, store_key, legacy_path: _ensure_legacy_imported(
            db_dir,
            store_key,
            legacy_path,
            lambda conn, sk, lp: _maybe_import_legacy_jsonl_tx(
                conn,
                sk,
                lp,
                store_kind="views",
                row_builder=_view_log_row,
                insert_sql=_VIEW_LOG_IMPORT_SQL,
            ),
            store_kind="views",
        ),
        from_db=_from_db,
        from_legacy=_from_legacy,
        empty_factory=list,
    )


def _metadata_log_row(store_key, record, legacy_hash=None):
    alpha_id = record.get("alpha_id") if isinstance(record.get("alpha_id"), str) else None
    event = record.get("event") if isinstance(record.get("event"), str) else None
    at = record.get("at") or record.get("recorded_at")
    at_val = at if isinstance(at, str) else None
    return (
        store_key,
        alpha_id,
        event,
        at_val,
        json.dumps(record, ensure_ascii=False, sort_keys=True),
        legacy_hash,
    )


def append_metadata_log(path, record, *, once=False):
    """Persist one alpha metadata/submission journal record in SQLite WAL ``metadata_logs``."""
    db_dir, store_key, legacy_path = _shelf_store_ref(path)
    row = _metadata_log_row(store_key, record, None)
    with immediate_tx(db_dir, durable=True) as conn:
        _maybe_import_legacy_jsonl_tx(
            conn,
            store_key,
            legacy_path,
            store_kind="metadata_log",
            row_builder=_metadata_log_row,
            insert_sql=_METADATA_LOG_IMPORT_SQL,
        )
        if once:
            exists = conn.execute(
                """
                SELECT 1 FROM metadata_logs
                WHERE store_key = ? AND alpha_id IS ? AND event IS ?
                LIMIT 1
                """,
                (store_key, row[1], row[2]),
            ).fetchone()
            if exists is not None:
                return False
        conn.execute(
            """
            INSERT INTO metadata_logs (
                store_key, alpha_id, event, at, record_json, legacy_hash
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            row,
        )
    return True


def list_metadata_logs(path, *, alpha_id=None, event=None):
    """Return metadata journal records for ``path`` in chronological order."""
    def _from_legacy(legacy_path):
        items = [item for _, _, item in _read_legacy_jsonl_dicts(legacy_path)]
        if alpha_id is not None:
            items = [item for item in items if item.get("alpha_id") == alpha_id]
        if event is not None:
            items = [item for item in items if item.get("event") == event]
        return items

    def _from_db(conn, store_key):
        clauses = ["store_key = ?"]
        params = [store_key]
        if alpha_id is not None:
            clauses.append("alpha_id = ?")
            params.append(alpha_id)
        if event is not None:
            clauses.append("event = ?")
            params.append(event)
        rows = conn.execute(
            f"SELECT record_json FROM metadata_logs WHERE {' AND '.join(clauses)} ORDER BY seq ASC",
            params,
        ).fetchall()
        return [json.loads(row["record_json"]) for row in rows]

    return _read_jsonl_store(
        path,
        ensure_imported=lambda db_dir, store_key, legacy_path: _ensure_legacy_imported(
            db_dir,
            store_key,
            legacy_path,
            lambda conn, sk, lp: _maybe_import_legacy_jsonl_tx(
                conn,
                sk,
                lp,
                store_kind="metadata_log",
                row_builder=_metadata_log_row,
                insert_sql=_METADATA_LOG_IMPORT_SQL,
            ),
            store_kind="metadata_log",
        ),
        from_db=_from_db,
        from_legacy=_from_legacy,
        empty_factory=list,
    )


def _rules_snapshot_row(store_key, record, legacy_hash=None):
    scope = record.get("scope") if isinstance(record.get("scope"), dict) else {}
    return (
        store_key,
        str(record.get("kind") or ""),
        str(record.get("name") or ""),
        json.dumps(scope, ensure_ascii=False, sort_keys=True),
        record.get("observed_at") if isinstance(record.get("observed_at"), str) else None,
        json.dumps(record, ensure_ascii=False, sort_keys=True),
        legacy_hash,
    )


def record_observed_rules(path, candidates):
    """Persist only changed rule observations using indexed per-(name, scope) lookups."""
    valid = [record for record in (candidates or ()) if isinstance(record, dict)]
    if not valid:
        return 0
    db_dir, store_key, legacy_path = _shelf_store_ref(path)
    comparable = lambda row: {key: val for key, val in row.items() if key != "observed_at"}
    with immediate_tx(db_dir, durable=True) as conn:
        _maybe_import_legacy_jsonl_tx(
            conn,
            store_key,
            legacy_path,
            store_kind="rules_snapshot",
            row_builder=_rules_snapshot_row,
            insert_sql=_RULES_SNAPSHOT_IMPORT_SQL,
        )
        latest = {}
        changed_rows = []
        for record in valid:
            name = str(record.get("name") or "")
            scope = record.get("scope") if isinstance(record.get("scope"), dict) else {}
            scope_json = json.dumps(scope, ensure_ascii=False, sort_keys=True)
            key = (name, scope_json)
            if key not in latest:
                row = conn.execute(
                    """
                    SELECT record_json FROM rules_snapshots
                    WHERE store_key = ? AND name = ? AND scope_json = ?
                    ORDER BY seq DESC LIMIT 1
                    """,
                    (store_key, name, scope_json),
                ).fetchone()
                latest[key] = comparable(json.loads(row["record_json"])) if row is not None else None
            body = comparable(record)
            if latest[key] != body:
                latest[key] = body
                changed_rows.append(_rules_snapshot_row(store_key, record, None))
        if changed_rows:
            conn.executemany(
                """
                INSERT INTO rules_snapshots (
                    store_key, kind, name, scope_json, observed_at, record_json, legacy_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                changed_rows,
            )
    return len(changed_rows)


def list_rules_snapshots(path, *, kind=None):
    """Return rule snapshot records for ``path`` in chronological order, optionally filtered by ``kind``."""
    def _from_legacy(legacy_path):
        items = [item for _, _, item in _read_legacy_jsonl_dicts(legacy_path)]
        if kind is not None:
            items = [item for item in items if str(item.get("kind") or "") == kind]
        return items

    def _from_db(conn, store_key):
        if kind is not None:
            rows = conn.execute(
                """
                SELECT record_json FROM rules_snapshots
                WHERE store_key = ? AND kind = ?
                ORDER BY seq ASC
                """,
                (store_key, kind),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT record_json FROM rules_snapshots WHERE store_key = ? ORDER BY seq ASC",
                (store_key,),
            ).fetchall()
        return [json.loads(row["record_json"]) for row in rows]

    return _read_jsonl_store(
        path,
        ensure_imported=lambda db_dir, store_key, legacy_path: _ensure_legacy_imported(
            db_dir,
            store_key,
            legacy_path,
            lambda conn, sk, lp: _maybe_import_legacy_jsonl_tx(
                conn,
                sk,
                lp,
                store_kind="rules_snapshot",
                row_builder=_rules_snapshot_row,
                insert_sql=_RULES_SNAPSHOT_IMPORT_SQL,
            ),
            store_kind="rules_snapshot",
        ),
        from_db=_from_db,
        from_legacy=_from_legacy,
        empty_factory=list,
    )


def _parse_legacy_seeds_strict(legacy_path, validate_alpha_id=None):
    state = {}
    for number, line in enumerate(_iter_jsonl_lines(legacy_path.read_text(encoding="utf-8")), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"seed store contains invalid JSON at line {number}") from exc
        aid = row.get("alpha_id") if isinstance(row, dict) else None
        valid_aid = validate_alpha_id(aid) if validate_alpha_id is not None else (isinstance(aid, str) and bool(aid))
        if not isinstance(row, dict) or not valid_aid:
            raise ValueError(f"seed store has no valid Alpha ID at line {number}")
        state[aid] = row
    return state


def _maybe_import_legacy_seeds_tx(conn, store_key, legacy_path, validate_alpha_id=None):
    st = _jsonl_import_needed(conn, "description_seeds", store_key, legacy_path)
    if st is None:
        return False
    parsed = _parse_legacy_seeds_strict(legacy_path, validate_alpha_id=validate_alpha_id)
    now = _utc_now()
    if parsed:
        conn.executemany(
            """
            INSERT OR REPLACE INTO description_seeds (
                store_key, alpha_id, recorded_at, seed_json, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    store_key,
                    aid,
                    row.get("recorded_at") if isinstance(row.get("recorded_at"), str) else None,
                    json.dumps(row, ensure_ascii=False),
                    now,
                )
                for aid, row in parsed.items()
            ],
        )
    _record_jsonl_import(conn, "description_seeds", store_key, legacy_path, st)
    return True


def read_description_seeds(path, *, validate_alpha_id=None):
    """Read validated submission seeds from SQLite WAL ``description_seeds`` (strict on legacy JSONL)."""
    def _from_db(conn, store_key):
        rows = conn.execute(
            "SELECT alpha_id, seed_json FROM description_seeds WHERE store_key = ? ORDER BY rowid ASC",
            (store_key,),
        ).fetchall()
        return {row["alpha_id"]: json.loads(row["seed_json"]) for row in rows}

    return _read_jsonl_store(
        path,
        ensure_imported=lambda db_dir, store_key, legacy_path: _ensure_legacy_imported(
            db_dir,
            store_key,
            legacy_path,
            lambda conn, sk, lp: _maybe_import_legacy_seeds_tx(
                conn, sk, lp, validate_alpha_id=validate_alpha_id
            ),
            store_kind="description_seeds",
            strict=False,
        ),
        from_db=_from_db,
        from_legacy=lambda lp: _parse_legacy_seeds_strict(lp, validate_alpha_id=validate_alpha_id),
        empty_factory=dict,
    )


def get_description_seed(path, alpha_id, *, validate_alpha_id=None):
    """Return one validated submission seed by *alpha_id* from SQLite WAL without decoding all seeds."""
    if not alpha_id:
        return None

    def _from_db(conn, store_key):
        row = conn.execute(
            "SELECT seed_json FROM description_seeds WHERE store_key = ? AND alpha_id = ?",
            (store_key, alpha_id),
        ).fetchone()
        return json.loads(row["seed_json"]) if row is not None else None

    return _read_jsonl_store(
        path,
        ensure_imported=lambda db_dir, store_key, legacy_path: _ensure_legacy_imported(
            db_dir,
            store_key,
            legacy_path,
            lambda conn, sk, lp: _maybe_import_legacy_seeds_tx(
                conn, sk, lp, validate_alpha_id=validate_alpha_id
            ),
            store_kind="description_seeds",
            strict=False,
        ),
        from_db=_from_db,
        from_legacy=lambda lp: _parse_legacy_seeds_strict(lp, validate_alpha_id=validate_alpha_id).get(alpha_id),
        empty_factory=lambda: None,
    )


def upsert_description_seed(path, row, *, validate_alpha_id=None):
    """Merge and persist one submission seed record in SQLite WAL ``description_seeds``."""
    db_dir, store_key, legacy_path = _shelf_store_ref(path)
    alpha_id = row["alpha_id"]
    comparable = lambda value: {key: item for key, item in value.items() if key != "recorded_at"}
    with immediate_tx(db_dir, durable=True) as conn:
        _maybe_import_legacy_seeds_tx(conn, store_key, legacy_path, validate_alpha_id=validate_alpha_id)
        existing_row = conn.execute(
            "SELECT seed_json FROM description_seeds WHERE store_key = ? AND alpha_id = ?",
            (store_key, alpha_id),
        ).fetchone()
        if existing_row is not None:
            existing = json.loads(existing_row["seed_json"])
            merged = {**existing, **row}
            if comparable(existing) == comparable(merged):
                return False
            row = merged
        conn.execute(
            """
            INSERT OR REPLACE INTO description_seeds (
                store_key, alpha_id, recorded_at, seed_json, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                store_key,
                alpha_id,
                row.get("recorded_at") if isinstance(row.get("recorded_at"), str) else None,
                json.dumps(row, ensure_ascii=False),
                _utc_now(),
            ),
        )
        return True


