"""SQLite WAL connection pool, schema initialization, and versioned DDL migrations (v8)."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, UTC
import json
from pathlib import Path
import queue
import sqlite3
import sys
import threading

import research_paths

_DB_FILENAME = "workspace.db"
_SCHEMA_VERSION = 8
_READ_POOL_SIZE = 8
_DB_STATES: dict[str, _DbState] = {}
_ACTIVE_POOLS: dict[str, _KeepalivePool] = {}
_STATE_GUARD = threading.Lock()


def _hook(name: str, default):
    mod = sys.modules.get("workspace_db")
    return getattr(mod, name, default) if mod is not None else default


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


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def db_path(research_dir=None) -> Path:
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
    """Extract normalized ``run_alphas`` rows for a run document."""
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

        replace_fn = _hook("_replace_run_alphas", _replace_run_alphas)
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
                replace_fn(conn, run_id, doc)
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

        # v8: Epistemic Ledger (beliefs) & Multi-Agent Scope Leases (scope_leases)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS beliefs (
                belief_id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                region TEXT NOT NULL DEFAULT '',
                universe TEXT NOT NULL DEFAULT '',
                delay INTEGER NOT NULL DEFAULT -1,
                dataset_id TEXT NOT NULL DEFAULT '',
                skeleton_hash TEXT NOT NULL DEFAULT '',
                skeleton_sample TEXT,
                family TEXT,
                verdict TEXT NOT NULL,
                reason TEXT,
                evidence_run_ids_json TEXT NOT NULL DEFAULT '[]',
                evidence_alpha_ids_json TEXT NOT NULL DEFAULT '[]',
                reopen_when_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'ACTIVE',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (scope, dataset_id, skeleton_hash)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_beliefs_active_lookup "
            "ON beliefs(status, region, dataset_id, skeleton_hash)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_beliefs_family "
            "ON beliefs(status, family)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scope_leases (
                lease_key TEXT PRIMARY KEY,
                region TEXT NOT NULL,
                universe TEXT NOT NULL,
                delay INTEGER NOT NULL,
                dataset_id TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                run_id TEXT,
                acquired_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                note TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_scope_leases_scope_exp "
            "ON scope_leases(region, universe, delay, expires_at)"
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
def _connect_db_file(db_file):
    target = Path(db_file).expanduser().resolve()
    if not target.exists():
        yield None
        return
    if target.name == _DB_FILENAME:
        conn_fn = _hook("connect", connect)
        with conn_fn(target.parent, create=False) as conn:
            yield conn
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
