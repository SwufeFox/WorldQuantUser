"""Test-only helpers for inspecting the SQLite ``shelf_events`` journal."""

from __future__ import annotations

import json
from pathlib import Path

import workspace_db


def read_shelf_events(path):
    """Read raw shelf journal events from SQLite ``shelf_events`` in chronological order."""
    resolved = Path(path).expanduser().resolve()
    db_dir, store_key = resolved.parent, resolved.name
    with workspace_db.connect(db_dir, create=False) as conn:
        if conn is None:
            return []
        rows = conn.execute(
            "SELECT event_json FROM shelf_events WHERE store_key = ? ORDER BY seq ASC",
            (store_key,),
        ).fetchall()
        return [json.loads(row["event_json"]) for row in rows]


def replay_shelf_state(events):
    """Replay shelf journal events into ``{alpha_id: entry}`` via ``workspace_db.apply_shelf_event``."""
    state = {}
    for event in events:
        workspace_db.apply_shelf_event(state, event)
    return state
