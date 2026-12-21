"""SQLite WAL operational store for runs, slot journals, and Labs tickets."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import sqlite3
import threading
import time

import cache_store
import research_paths

_DB_FILENAME = "workspace.db"
_READ_POOL_SIZE = 8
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
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
        if initialize and conn.execute("PRAGMA user_version").fetchone()[0] < 2:
            lock = (state or _db_state_for(target)).init_lock
            with lock:
                _init_schema(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def _init_schema(conn):
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    if conn.execute("PRAGMA user_version").fetchone()[0] >= 2:
        return
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("BEGIN IMMEDIATE")
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version >= 2:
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
                    doc_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_state_updated ON runs(state, updated_at DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_fingerprint ON runs(request_fingerprint)")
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
        else:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
            if "name" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN name TEXT")
            if "sched_json" not in cols:
                conn.execute("ALTER TABLE runs ADD COLUMN sched_json TEXT")
            conn.execute("UPDATE runs SET name = json_extract(doc_json, '$.name') WHERE name IS NULL")
        conn.execute("PRAGMA user_version = 2")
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
    conn.execute(
        """
        INSERT INTO runs (
            run_id, name, state, track, request_fingerprint,
            created_at, updated_at, next_wake_at, stalled, sched_json, doc_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            blob,
        ),
    )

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


def runs_for_alpha(alpha_id, *, research_dir=None):
    """Find runs that own this exact alpha ID, ignoring mentions in evidence or notes."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return []
        rows = conn.execute("SELECT doc_json FROM runs WHERE instr(doc_json, ?) > 0",
                            (json.dumps(alpha_id, ensure_ascii=False),)).fetchall()
    matches = []
    for row in rows:
        doc = json.loads(row["doc_json"])
        full_id = doc.get("full_alpha_id")
        if full_id:
            if full_id == alpha_id:
                matches.append(doc)
            continue
        shelf = doc.get("shelf_entry") or {}
        if doc.get("alpha_id") == alpha_id or shelf.get("alpha_id") == alpha_id or any(
                item.get("alpha_id") == alpha_id
                for key in ("full_records", "records", "rows", "selected_arms")
                for item in (doc.get(key) or []) if isinstance(item, dict)):
            matches.append(doc)
    return matches


def list_runs(*, state=None, states=None, limit=None, research_dir=None):
    """Query run documents ordered newest first by ``updated_at``."""
    with connect(research_dir, create=False) as conn:
        return _run_rows(conn, state=state, states=states, limit=limit)


def _run_rows(conn, *, state=None, states=None, limit=None):
    if conn is None:
        return []
    params = [state] if state else list(states or ())
    where = " WHERE state IN (" + ",".join("?" for _ in params) + ")" if params else ""
    sql = f"SELECT doc_json FROM runs{where} ORDER BY updated_at DESC, run_id ASC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    return [json.loads(row[0]) for row in conn.execute(sql, params)]


def run_overview(*, groups, limit, research_dir=None):
    """Read counts and bounded run groups from one consistent workspace snapshot."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return {}, [[] for _ in groups]
        conn.execute("BEGIN")
        try:
            counts = dict(conn.execute("SELECT state, COUNT(*) FROM runs GROUP BY state"))
            pages = [_run_rows(conn, states=states, limit=limit) if states is None or states else []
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
        params = list(states) if states is not None else []
        where = " WHERE state IN (" + ",".join("?" for _ in params) + ")" if params else ""
        sql = (
            "SELECT run_id, state, track, created_at, updated_at, next_wake_at, stalled, "
            "sched_json, CASE WHEN sched_json IS NULL THEN doc_json END AS fallback_doc_json "
            f"FROM runs{where} ORDER BY updated_at DESC, run_id ASC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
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


def runs_by_prefix(prefix, *, state=None, limit=None, research_dir=None):
    """Count exact, case-sensitive name/ID prefixes and decode only the requested page."""
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return 0, []
        state_filter = "state = :state AND" if state else ""
        rows = conn.execute(f"""
            WITH page AS (
                SELECT run_id, updated_at, count(*) OVER () AS total
                FROM runs WHERE {state_filter}
                    (instr(run_id, :prefix) = 1 OR instr(json_extract(doc_json, '$.name'), :prefix) = 1)
                ORDER BY updated_at DESC, run_id ASC LIMIT :size
            )
            SELECT page.total, runs.doc_json FROM page JOIN runs USING (run_id)
            ORDER BY page.updated_at DESC, page.run_id ASC
        """, {"state": state, "prefix": prefix, "size": limit or -1})
        total, docs = 0, []
        for total, payload in rows:
            docs.append(json.loads(payload))
        return total, docs


def find_active_by_fingerprint(fingerprint, active_states, *, research_dir=None):
    """Return the active run matching *fingerprint*, or ``None``."""
    if not fingerprint or not active_states:
        return None
    with connect(research_dir, create=False) as conn:
        if conn is None:
            return None
        placeholders = ",".join("?" for _ in active_states)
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
    for path in sorted(slot_dir.glob("*.json")):
        if path.name.startswith("."):
            continue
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
