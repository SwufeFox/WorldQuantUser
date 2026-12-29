"""SQLite WAL BRAIN Labs diagnostic ticket persistence and scope-overlap queries."""

from __future__ import annotations

import json

from db.runs import _write_run
from db.schema import _hook, connect, immediate_tx


def _conn_ctx(research_dir=None, *, create=True):
    return _hook("connect", connect)(research_dir, create=create)


def _tx_ctx(research_dir=None, *, durable=False):
    return _hook("immediate_tx", immediate_tx)(research_dir, durable=durable)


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
    write_fn = _hook("_write_run", _write_run)
    with _tx_ctx(research_dir) as conn:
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
            write_fn(
                conn,
                run,
                from_state=from_state,
                trigger="act:request-labs",
                detail={"ticket_id": ticket["ticket_id"]},
            )
    return ticket


def get_labs_ticket(ticket_id, *, research_dir=None):
    """Fetch a single BRAIN Labs ticket by *ticket_id*, or ``None`` if absent."""
    with _conn_ctx(research_dir, create=False) as conn:
        if conn is None:
            return None
        row = conn.execute("SELECT * FROM labs_tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        return None if row is None else _row_to_ticket(row)


def close_labs_ticket(ticket_id, updates, *, resumable_states, research_dir=None):
    """Close an OPEN ticket and restore its linked Labs-gate run in one transaction."""
    write_fn = _hook("_write_run", _write_run)
    with _tx_ctx(research_dir) as conn:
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
                write_fn(
                    conn,
                    doc,
                    from_state="GATE_LABS",
                    trigger=f"labs:{merged['status'].lower()}",
                    detail={"ticket_id": ticket_id},
                )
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
                merged["resolved_at"],
                ticket_id,
            ),
        )
        return merged, transition, True


def list_labs_tickets(*, status=None, field=None, limit=50, research_dir=None):
    """List BRAIN Labs tickets ordered newest first."""
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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
    with _conn_ctx(research_dir, create=False) as conn:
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
