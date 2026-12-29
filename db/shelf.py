"""SQLite WAL candidate shelf, view logs, metadata logs, rule snapshots, and description seeds."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3

from db.schema import _hook, _utc_now, connect, db_path, immediate_tx


def _conn_ctx(research_dir=None, *, create=True):
    return _hook("connect", connect)(research_dir, create=create)


def _tx_ctx(research_dir=None, *, durable=False):
    return _hook("immediate_tx", immediate_tx)(research_dir, durable=durable)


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
            with _conn_ctx(db_dir, create=False) as conn:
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
        with _tx_ctx(db_dir) as conn:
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
    with _conn_ctx(db_dir, create=False) as conn:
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
    with _tx_ctx(db_dir, durable=True) as conn:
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
    with _conn_ctx(db_dir, create=False) as conn:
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
    with _tx_ctx(db_dir) as conn:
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
    with _tx_ctx(db_dir, durable=True) as conn:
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
    with _tx_ctx(db_dir, durable=True) as conn:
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
    with _tx_ctx(db_dir, durable=True) as conn:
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
