"""Rule snapshots: what the platform enforced, when, and for which scope.

Thresholds, quotas and theme multipliers move.  A rule remembered from a forum
post is not evidence about today's account, so every value captured here carries
its ``platform_check`` source (read from ``GET /alphas/{id}/check``), UTC
``observed_at`` timestamp, and ``scope``.  A rule that was never captured stays
absent: callers must treat a missing snapshot as unknown, never as a pass.

Changed observations are persisted atomically in the workspace SQLite WAL
``rules_snapshots`` table via :func:`workspace_db.record_observed_rules` and
read back via :func:`workspace_db.list_rules_snapshots`.
"""

from __future__ import annotations

import os
from pathlib import Path

import cache_store
from check_evidence import CLIENT_PARSE_ERROR, check_observations, normalize_checks
import research_paths
import workspace_db

#: Names that describe a quota rather than a test.
QUOTA_SUFFIX = "_SUBMISSION"
SNAPSHOT_FILENAME = "rules-snapshot.jsonl"


def _now_iso():
    return cache_store._to_iso(cache_store.utc_now())


def default_snapshot_path():
    """Default snapshot store key path under the active research directory."""
    return Path(research_paths.research_dir()) / SNAPSHOT_FILENAME


def extract_check_rules(check, *, scope, observed_at=None):
    """Turn a platform check payload into rule records with provenance.

    ``check`` is either the list the endpoint returns or a name -> record map.
    Only values the payload actually carries are recorded; a missing limit is
    omitted rather than filled with a remembered default.
    """
    records = []
    observed = observed_at or _now_iso()
    if isinstance(check, list):
        items = check
    else:
        normalized = normalize_checks(check)
        items = [
            dict(observation, name=name)
            for name, record in normalized.items()
            if name != CLIENT_PARSE_ERROR
            and not (record.get("source") == "client_parser" and record.get("client_parse_error"))
            for observation in check_observations(record)
        ]
    for item in items:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        base = {
            "name": name,
            "result": item.get("result"),
            "source": "platform_check",
            "observed_at": observed,
            "scope": dict(scope or {}),
        }
        kind = "quota" if name.endswith(QUOTA_SUFFIX) else "check"
        record = dict(base, kind=kind)
        for field in ("value", "limit"):
            if item.get(field) is not None:
                record[field] = item[field]
        if name == "MATCHES_THEMES":
            record["kind"] = "themes"
            record["themes"] = [
                {"id": t.get("id"), "name": t.get("name"), "multiplier": t.get("multiplier")}
                for t in item.get("themes") or [] if isinstance(t, dict)]
        records.append(record)
    return records


def record_observed_checks(check, *, scope, path=None, observed_at=None):
    """Persist changed check/quota/theme observations to the workspace SQLite store."""
    candidates = extract_check_rules(check, scope=scope, observed_at=observed_at)
    target = os.path.abspath(os.fspath(path or default_snapshot_path()))
    if not candidates:
        return {"path": target, "appended": 0}
    count = workspace_db.record_observed_rules(target, candidates)
    return {"path": target, "appended": count}
