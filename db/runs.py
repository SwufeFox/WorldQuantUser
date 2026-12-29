"""SQLite WAL config, state-machine runs, run_alphas projection, and slot journal queries."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import cache_store
import research_paths
from db.schema import (
    _connect_db_file,
    _extract_run_region,
    _extract_run_summary,
    _hook,
    _replace_run_alphas,
    _utc_now,
    connect,
    immediate_tx,
)

_HARVEST_ACTIVE_STATES = ("AUTO_QUICK_SIM", "AUTO_PREFLIGHT", "AUTO_FULL_SIM")


def _conn_ctx(research_dir=None, *, create=True):
    return _hook("connect", connect)(research_dir, create=create)


def _tx_ctx(research_dir=None, *, durable=False):
    return _hook("immediate_tx", immediate_tx)(research_dir, durable=durable)


def _prefix_upper_bound(prefix):
    """Return the exclusive upper bound for a ``COLLATE BINARY`` prefix range, or ``None``."""
    for idx in range(len(prefix) - 1, -1, -1):
        code_point = ord(prefix[idx])
        if code_point < 0x10FFFF:
            next_cp = 0xE000 if code_point == 0xD7FF else code_point + 1
            return prefix[:idx] + chr(next_cp)
    return None


def get_config(defaults, *, legacy=None, research_dir=None):
    """Load scheduling config merged over *defaults*."""
    cfg = {**defaults, **(legacy or {})}
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _tx_ctx(research_dir) as conn:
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
    write_fn = _hook("_write_run", _write_run)
    with _tx_ctx(research_dir, durable=durable) as conn:
        write_fn(conn, doc, sched=sched, from_state=from_state, trigger=trigger, detail=detail)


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
    _hook("_replace_run_alphas", _replace_run_alphas)(conn, doc["run_id"], doc)

    if trigger is not None and from_state != doc.get("state"):
        conn.execute(
            """INSERT INTO run_events (at, run_id, from_state, to_state, trigger, detail_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (now, doc["run_id"], from_state, doc["state"], trigger,
             None if detail is None else json.dumps(detail, ensure_ascii=False)),
        )


def get_run(run_id, *, research_dir=None):
    """Return the parsed run dict for *run_id*, or ``None`` if absent."""
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
        if conn is None:
            return None
        row = conn.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return row["state"] if row is not None else None


def archive_stale_runs(
    *,
    cutoff_iso,
    states=("GATE_TRIAGE", "GATE_PREFLIGHT_BLOCKED", "GATE_APPROVE_FULL"),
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
        with _conn_ctx(research_dir, create=False) as conn:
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
    with _tx_ctx(research_dir) as conn:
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
                "sched_json=NULL, summary_json=?, doc_json=? WHERE run_id=?",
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
        if conn is None:
            return {}, [[] for _ in groups]
        conn.execute("BEGIN")
        try:
            counts = dict(conn.execute("SELECT state, COUNT(*) FROM runs GROUP BY state"))
            fetch = _run_summary_rows if summary_only else _hook("_run_rows", _run_rows)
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
        if conn is None:
            return 0
        probe = conn.execute(
            f"SELECT 1 FROM runs WHERE state IN ({placeholders}) AND sched_json IS NULL LIMIT 1",
            state_list,
        ).fetchone()
        if probe is None:
            return 0
    updated = 0
    with _tx_ctx(research_dir) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    ctx = _connect_db_file(db_file) if db_file is not None else _conn_ctx(research_dir, create=False)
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    """Return the active run matching *fingerprint*, or ``None``."""
    if not fingerprint or not active_states:
        return None
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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


def load_slot_journal(fingerprint, *, research_dir=None, legacy_path=None):
    """Load the slot journal for *fingerprint* from ``workspace.db`` or legacy JSON."""
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _tx_ctx(research_dir, durable=import_only) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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
