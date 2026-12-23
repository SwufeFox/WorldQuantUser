"""Rebuildable SQLite projection of the append-only Alpha registry.

JSONL owns the evidence. The index stores offsets for specific payloads and
the narrow fields used by selection and aggregation. Its cursor and rows are
committed in one transaction after replaying durable ledger bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
from collections.abc import MutableMapping
from contextlib import ExitStack, contextmanager
from functools import lru_cache

import alpha_registry
import fastexpr_ast
import ledger_analytics
import machine_lib as ml
from check_evidence import platform_check_names, summarize_checks
from mechanism_identity import block_of, expression_form, mechanism_key

_INDEX_VERSION = 6
_ANCHOR_BYTES = 4096
_FINISHED = alpha_registry.FINISHED_STATUSES | {"ACTIVE", "SUBMITTED", "UNSUBMITTED"}
_PYTHON_SETTINGS = ml.regular_wire_settings({**ml.DEFAULT_SETTINGS, "language": "PYTHON"})

_SUMMARY_TYPES = {
    "alpha_id": "TEXT",
    "role": "TEXT",
    "status": "TEXT",
    "region": "TEXT",
    "universe": "TEXT",
    "delay": "INTEGER",
    "simulation_mode": "TEXT",
    "neutralization": "TEXT",
    "decay": "INTEGER",
    "track": "TEXT",
    "family": "TEXT",
    "mechanism": "TEXT",
    "idea": "TEXT",
    "batch": "TEXT",
    "verdict": "TEXT",
    "recorded_at": "TEXT",
    "first_recorded_at": "TEXT",
    "first_measurement_observed_at": "TEXT",
    "measurement_observed_at": "TEXT",
    "first_checks_observed_at": "TEXT",
    "checks_observed_at": "TEXT",
    "checks_state": "TEXT",
    "evidence_metadata": "TEXT",
    "train_start": "TEXT",
    "test_start": "TEXT",
    "has_train_split": "INTEGER",
    "train_sharpe": "REAL",
    "train_fitness": "REAL",
    "train_turnover": "REAL",
    "train_margin": "REAL",
    "train_long_count": "REAL",
    "train_short_count": "REAL",
    "check_count": "INTEGER",
    "failed_checks": "TEXT",
    "unresolved_checks": "TEXT",
    "full_sharpe": "REAL",
    "full_fitness": "REAL",
    "is_python": "INTEGER",
    "block_raw": "TEXT",
    "expression_form": "TEXT",
    "expression_hash": "TEXT",
}
_UPSERT_COLUMNS = ("key", "first_offset", "line_offset", "line_size", "lookup_key",
                   "evidence_key", "request_hash", "request_settings",
                   "structural_block", "structural_skeleton", *_SUMMARY_TYPES)
_UPSERT = (
    "INSERT INTO registry_entries (" + ", ".join(_UPSERT_COLUMNS) + ") "
    "VALUES (" + ", ".join("?" for _ in _UPSERT_COLUMNS) + ") "
    "ON CONFLICT(key) DO UPDATE SET " +
    ", ".join(f"{name} = excluded.{name}" for name in _UPSERT_COLUMNS[2:])
)
_LATEST_LOOKUP = """
    NOT EXISTS (
        SELECT 1 FROM registry_entries AS newer
        WHERE newer.lookup_key = row.lookup_key AND newer.first_offset > row.first_offset
    )
"""
_LOOKUP_ORDER = """
    ORDER BY (SELECT MIN(peer.first_offset) FROM registry_entries AS peer
              WHERE peer.lookup_key = row.lookup_key)
"""
_STRUCTURAL = "row.structural_block = ? AND row.structural_skeleton = ? AND " + _LATEST_LOOKUP
_PAYLOAD = "row.key, row.line_offset, row.line_size, row.role, row.evidence_metadata"


class _UnindexableLedger(ValueError):
    """The legacy reader is needed to preserve dictionary semantics."""


def index_path(path):
    """Return the rebuildable SQLite index path alongside a JSONL ledger file."""
    return os.fspath(path) + ".index.sqlite3"


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _text(value):
    return value if isinstance(value, str) else None


def _number(value):
    return value if _finite(value) and -(2**63) <= value < 2**63 else None


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _status(value):
    return str(value or "").upper() or None


def summary_fields(entry):
    """Project recorded metadata and explicit train statistics into SQL columns."""
    settings = _mapping(entry.get("settings"))
    metrics = _mapping(entry.get("metrics"))
    split = _mapping(entry.get("out_of_sample"))
    train = _mapping(split.get("train"))
    test = _mapping(split.get("test"))
    language = alpha_registry.entry_language(entry)
    expression = entry.get("expression")
    checks = alpha_registry._normalize_checks(entry.get("checks"))
    prior = entry.get("last_check_snapshot") or {}
    required = platform_check_names(prior.get("checks")) if entry.get("checks_state") == "partial" else ()
    check_summary = summarize_checks(checks, required=required)
    legacy_failures = entry.get("failing_checks")
    failures = set(alpha_registry._failing_checks(checks))
    if isinstance(legacy_failures, list):
        failures.update(name for name in legacy_failures if isinstance(name, str))
    unresolved = sorted(set(check_summary["pending"]) | set(check_summary["errored"]))

    expr_hash = alpha_registry.entry_expression_hash(entry)
    if not expr_hash and isinstance(expression, str) and expression:
        expr_hash = alpha_registry.expression_hash(expression, language)
    return {
        **{name: _text(entry.get(name)) for name in
           ("alpha_id", "role", "family", "mechanism", "idea", "batch", "verdict", "recorded_at",
            "first_recorded_at", "first_measurement_observed_at", "measurement_observed_at",
            "first_checks_observed_at", "checks_observed_at", "checks_state")},
        "evidence_metadata": json.dumps(alpha_registry.folded_evidence_metadata(entry), sort_keys=True),
        "status": _status(entry.get("status")),
        "region": _status(settings.get("region")),
        "universe": _status(settings.get("universe")),
        "delay": _number(settings.get("delay")),
        "simulation_mode": _status(settings.get("simulationMode")),
        "neutralization": _status(settings.get("neutralization")),
        "decay": _number(settings.get("decay")),
        "track": _text(entry.get("track")),
        "train_start": _text(train.get("startDate")),
        "test_start": _text(test.get("startDate")),
        "has_train_split": int(isinstance(split.get("train"), dict)),
        "train_sharpe": _number(train.get("sharpe")),
        "train_fitness": _number(train.get("fitness")),
        "train_turnover": _number(train.get("turnover")),
        "train_margin": _number(train.get("margin")),
        "train_long_count": _number(train.get("longCount")),
        "train_short_count": _number(train.get("shortCount")),
        "check_count": len(platform_check_names(checks)),
        "failed_checks": json.dumps(sorted(failures)),
        "unresolved_checks": json.dumps(unresolved),
        "full_sharpe": _number(metrics.get("sharpe")),
        "full_fitness": _number(metrics.get("fitness")),
        "is_python": int(ml.is_python_language(language)),
        "block_raw": block_of(expression, language),
        "expression_form": expression_form(expression),
        "expression_hash": _text(expr_hash),
    }


def settings_signature(settings):
    """Canonical compact JSON signature of resolved simulation settings."""
    settings = settings or {}
    if ml.is_python_language(settings.get("language")):
        settings = ml.regular_wire_settings(settings)
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def load_latest_entries(registry_path=None, *, alpha_ids=None, include_statuses=None):
    """Load latest ledger entries keyed by ``alpha_id`` (or ``key``), preferring the SQLite index."""
    if alpha_ids is not None or include_statuses is not None:
        try:
            with alpha_registry.indexed_registry(registry_path) as index:
                if index is not None:
                    latest = {}
                    if include_statuses:
                        for entry in index.entries_by_status(include_statuses):
                            key = entry.get("alpha_id") or entry.get("key")
                            if key:
                                latest[key] = entry
                    if alpha_ids:
                        for alpha_id, entry in index.latest_by_alpha_ids(alpha_ids).items():
                            latest[alpha_id] = entry
                    return latest
        except (sqlite3.Error, OSError):
            pass
    latest = {}
    for entry in alpha_registry.load_entries(registry_path):
        key = entry.get("alpha_id") or entry.get("key")
        if key:
            latest[key] = entry
    return latest


def known_request_identity(entry):
    """Compute the resolved request identity only for a finished, fully known row."""
    expression = entry.get("expression")
    prior = entry.get("settings")
    if not isinstance(expression, str) or not expression or not isinstance(prior, dict):
        return None
    if _status(entry.get("status")) not in _FINISHED:
        return None
    metrics = _mapping(entry.get("metrics") or _mapping(entry.get("out_of_sample")).get("train"))
    if not any(_finite(metrics.get(key)) for key in ("sharpe", "fitness", "returns", "turnover")):
        return None
    defaults = _PYTHON_SETTINGS if ml.is_python_language(ml.alpha_language(entry)) else ml.DEFAULT_SETTINGS
    if any(prior.get(key) is None for key in defaults):
        return None
    try:
        resolved = ml.resolve_settings(prior)
    except (ValueError, TypeError):
        return None
    return (alpha_registry.expression_hash(expression, resolved.get("language")),
            settings_signature(resolved))


def _source_stamp(handle):
    if handle is None:
        return None
    stat = os.fstat(handle.fileno())
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _prefix_anchor(handle, size):
    if not size:
        return ""
    handle.seek(0)
    start = handle.read(min(size, _ANCHOR_BYTES))
    handle.seek(max(len(start), size - _ANCHOR_BYTES))
    end = handle.read(size - handle.tell())
    return hashlib.sha256(start + end).hexdigest()


def _request_lookup(identity):
    expression_hash, signature = identity
    return expression_hash, hashlib.sha256(signature.encode("utf-8")).digest()


@lru_cache(maxsize=4096)
def _expression_structure(expression, language):
    try:
        fields = tuple(fastexpr_ast.field_names(fastexpr_ast.parse_program(expression)))
    except (fastexpr_ast.ParseError, RecursionError):
        fields = ()
    return mechanism_key(expression, language) or (None, None), fields


class RegistryIndex:
    """Locked SQLite projection supporting incremental replay and indexed queries."""

    def __init__(self, path, connection, stack):
        self.path = path
        self.connection = connection
        self._stack = stack
        self._source = None

    def _ensure_secondary_indexes(self):
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS registry_book_status ON registry_entries "
            "(status, alpha_id, first_offset, region, key) "
            "WHERE alpha_id IS NOT NULL AND alpha_id != '' "
            "AND status IN ('ACTIVE', 'SUBMITTED')"
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS registry_block_status ON registry_entries "
            "(block_raw, status, first_offset) "
            "WHERE block_raw IS NOT NULL AND block_raw != 'other'"
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS registry_list_nocase ON registry_entries "
            "(verdict COLLATE NOCASE, family COLLATE NOCASE, full_fitness, full_sharpe, first_offset)"
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS registry_list_family_nocase ON registry_entries "
            "(family COLLATE NOCASE, full_fitness, full_sharpe, first_offset)"
        )

    def _create_schema(self):
        version = self.connection.execute("PRAGMA user_version").fetchone()[0]
        if version == _INDEX_VERSION:
            self._ensure_secondary_indexes()
            return
        summary = ",\n".join(f"{name} {kind}" for name, kind in _SUMMARY_TYPES.items())
        self.connection.executescript(f"""
            BEGIN;
            DROP TABLE IF EXISTS registry_fields;
            DROP TABLE IF EXISTS registry_entries;
            DROP TABLE IF EXISTS registry_source;
            DROP TABLE IF EXISTS registry_projection_cursors;
            CREATE TABLE registry_source (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                stamp TEXT NOT NULL,
                anchor TEXT NOT NULL,
                partial INTEGER NOT NULL
            );
            CREATE TABLE registry_entries (
                key TEXT PRIMARY KEY,
                first_offset INTEGER NOT NULL,
                line_offset INTEGER NOT NULL,
                line_size INTEGER NOT NULL,
                lookup_key TEXT,
                evidence_key TEXT,
                request_hash TEXT,
                request_settings BLOB,
                structural_block TEXT,
                structural_skeleton TEXT,
                {summary}
            );
            CREATE TABLE registry_fields (
                key TEXT NOT NULL,
                field TEXT NOT NULL,
                PRIMARY KEY (key, field)
            ) WITHOUT ROWID;
            CREATE INDEX registry_field_name ON registry_fields (field, key);
            CREATE INDEX registry_entry_order ON registry_entries (first_offset);
            CREATE INDEX registry_lookup ON registry_entries (lookup_key, first_offset);
            CREATE INDEX registry_alpha_near ON registry_entries
                (alpha_id, first_offset, key, is_python, status, structural_skeleton)
                WHERE alpha_id IS NOT NULL AND alpha_id != '';
            CREATE INDEX registry_mechanisms ON registry_entries
                (structural_block, structural_skeleton, first_offset, lookup_key, family, full_fitness);
            CREATE INDEX registry_convergence ON registry_entries
                (first_offset, idea, status, structural_block, structural_skeleton,
                 train_sharpe, recorded_at, lookup_key);
            CREATE INDEX registry_decay_form ON registry_entries
                (lookup_key, first_offset, block_raw, expression_form, is_python,
                 status, train_sharpe, full_sharpe)
                WHERE lookup_key IS NOT NULL AND lookup_key != '';
            CREATE INDEX registry_diagnostic_alpha ON registry_entries (alpha_id)
                WHERE role = 'diagnostic' AND alpha_id IS NOT NULL;
            CREATE INDEX registry_request ON registry_entries (request_hash, request_settings)
                WHERE request_hash IS NOT NULL;
            CREATE INDEX registry_expression_hash ON registry_entries (expression_hash, first_offset)
                WHERE expression_hash IS NOT NULL;
            CREATE INDEX registry_structure ON registry_entries (structural_block, structural_skeleton)
                WHERE structural_block IS NOT NULL;
            CREATE INDEX registry_research_scope ON registry_entries
                (region, universe, delay, simulation_mode, train_sharpe DESC);
            PRAGMA user_version = {_INDEX_VERSION};
            COMMIT;
        """)
        self._ensure_secondary_indexes()

    def _open_source(self):
        # A pinned handle keeps existing readers on the same inode after replacement.
        try:
            return open(self.path, "rb")
        except FileNotFoundError:
            return None

    def refresh(self):
        """Reconcile a stable byte prefix while the registry's append lock is held."""
        if self._source is not None:
            self._source.close()
        source = self._source = self._open_source()
        if source is not None:
            self._stack.callback(source.close)
        stamp = _source_stamp(source)
        checkpoint = self.connection.execute(
            "SELECT stamp, anchor, partial FROM registry_source WHERE id = 1"
        ).fetchone()
        previous_stamp = json.loads(checkpoint[0]) if checkpoint else None
        if checkpoint and stamp == previous_stamp:
            return
        offset = 0
        can_replay = (stamp is not None and previous_stamp is not None
                      and stamp[:2] == previous_stamp[:2] and stamp[2] > previous_stamp[2]
                      and not checkpoint[2] and _prefix_anchor(source, previous_stamp[2]) == checkpoint[1])
        with self.connection:
            if can_replay:
                offset = previous_stamp[2]
            else:
                self.connection.execute("DELETE FROM registry_fields")
                self.connection.execute("DELETE FROM registry_entries")
                self.connection.execute("DROP TABLE IF EXISTS registry_projection_cursors")
            partial = False
            if source is not None:
                source.seek(offset)
                remaining = stamp[2] - offset
                while remaining:
                    line = source.readline(remaining)
                    if not line:
                        raise OSError("registry changed while rebuilding its index")
                    size = len(line)
                    key, entry = alpha_registry._parse_line(line)
                    if entry is not None:
                        self._project(key, entry, offset, size)
                    offset += size
                    remaining -= size
                    partial = not line.endswith(b"\n")
                anchor = _prefix_anchor(source, offset)
            else:
                anchor = ""
            if _source_stamp(source) != stamp:
                raise OSError("registry changed while rebuilding its index")
            self.connection.execute(
                "INSERT OR REPLACE INTO registry_source VALUES (1, ?, ?, ?)",
                (json.dumps(stamp), anchor, partial),
            )

    def _project(self, key, entry, offset, size):
        lookup = entry.get("alpha_id") or entry.get("key")
        evidence = entry.get("key") or entry.get("alpha_id")
        if (entry["key"] != key or not isinstance(key, str)
                or (lookup is not None and not isinstance(lookup, str))):
            raise _UnindexableLedger("nonstandard registry keys require the legacy reader")
        previous = self.connection.execute(
            "SELECT role, evidence_metadata FROM registry_entries WHERE key = ?", (key,)
        ).fetchone()
        entry = alpha_registry.fold_evidence(entry, json.loads(previous[1]) if previous else None)
        entry["role"] = alpha_registry.evidence_role({"role": previous[0]} if previous else None, entry)
        identity = known_request_identity(entry)
        request = _request_lookup(identity) if identity else (None, None)
        expression = entry.get("expression")
        structure, fields = (_expression_structure(expression, ml.alpha_language(entry))
                             if isinstance(expression, str) else ((None, None), ()))
        summary = summary_fields(entry)
        self.connection.execute(_UPSERT, (
            key, offset, offset, size, lookup or None, evidence or None, *request, *structure,
            *(summary[name] for name in _SUMMARY_TYPES),
        ))
        if previous:
            self.connection.execute("DELETE FROM registry_fields WHERE key = ?", (key,))
        self.connection.executemany(
            "INSERT INTO registry_fields (key, field) VALUES (?, ?)",
            ((key, field) for field in fields),
        )

    def begin_snapshot(self):
        """Pin rows before releasing the external append lock."""
        self.connection.execute("BEGIN")
        self.connection.execute("SELECT stamp FROM registry_source").fetchone()

    def update_projection(self, name, *, reset, update, invalidate=None):
        """Replay only changed keys into a derived table under the append lock."""
        db = self.connection
        stamp = json.loads(db.execute("SELECT stamp FROM registry_source WHERE id=1").fetchone()[0])
        size = stamp[2] if stamp else 0
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS registry_projection_cursors "
                       "(name TEXT PRIMARY KEY, size INTEGER NOT NULL)")
            previous = db.execute("SELECT size FROM registry_projection_cursors WHERE name=?",
                                  (name,)).fetchone()
            if previous == (size,):
                return
            if previous is None:
                reset()
            if invalidate is not None:
                invalidate()
            db.execute("CREATE INDEX IF NOT EXISTS registry_latest_offset "
                       "ON registry_entries (line_offset)")
            rows = db.execute("SELECT key,line_offset,line_size,role,checks_state,first_offset,verdict,"
                              "train_sharpe,request_hash "
                              "FROM registry_entries WHERE line_offset >= ? ORDER BY line_offset",
                              (previous[0] if previous else 0,))
            def changes():
                for key, offset, length, role, checks_state, first, verdict, sharpe, request_hash in rows:
                    entry = self._read_raw_entry(key, offset, length)
                    entry.update(role=role, checks_state=checks_state)
                    yield entry, first, verdict, sharpe, request_hash
            update(changes())
            db.execute("INSERT OR REPLACE INTO registry_projection_cursors VALUES (?,?)",
                       (name, size))

    def payloads(self, cursor):
        """Decode selected index rows in canonical key, offset, size, role, evidence order."""
        return [self._read_entry(row) for row in cursor]

    def refresh_after_append(self):
        try:
            self.refresh()
        except (sqlite3.Error, OSError, ValueError):
            # A durable JSONL write succeeds on its own. Reopen and replay on a later read.
            pass

    def _read_raw_entry(self, key, offset, size):
        self._source.seek(offset)
        read_key, entry = alpha_registry._parse_line(self._source.read(size))
        if read_key != key or entry is None:
            raise OSError("registry no longer matches the indexed evidence")
        return entry

    def _read_entry(self, row):
        key, offset, size, role, provenance = row
        entry = self._read_raw_entry(key, offset, size)
        entry = alpha_registry.apply_folded_evidence(entry, json.loads(provenance))
        entry["role"] = role
        return entry

    def entry(self, key):
        row = self.connection.execute(
            f"SELECT {_PAYLOAD} FROM registry_entries AS row WHERE row.key = ?", (key,)
        ).fetchone()
        if row is None:
            raise KeyError(key)
        return self._read_entry(row)

    def _latest_alpha_id_rows(self, ids):
        return self.connection.execute(
            f"SELECT row.alpha_id, row.first_offset, {_PAYLOAD} "
            f"FROM registry_entries AS row "
            f"WHERE row.lookup_key IN (SELECT value FROM json_each(?)) "
            f"AND row.alpha_id IS NOT NULL "
            f"ORDER BY row.first_offset ASC",
            (json.dumps(ids, separators=(",", ":")),),
        )

    def latest_by_alpha_ids(self, alpha_ids, *, earliest=False):
        """Return the highest-offset (or earliest) entry per requested alpha_id in one indexed query."""
        ids = list(dict.fromkeys(aid for aid in alpha_ids if isinstance(aid, str) and aid))
        if not ids:
            return {}
        wanted = set(ids)
        winners = {}
        for alpha_id, _first_offset, *payload in self._latest_alpha_id_rows(ids):
            if alpha_id in wanted:
                if earliest:
                    winners.setdefault(alpha_id, payload)
                else:
                    winners[alpha_id] = payload
        return {alpha_id: self._read_entry(payload) for alpha_id, payload in winners.items()}

    def entries_for_alpha_id(self, alpha_id):
        """Decode all distinct ledger entries with ``alpha_id``, ordered by first appearance."""
        if not isinstance(alpha_id, str) or not alpha_id:
            return []
        rows = self.connection.execute(
            f"SELECT {_PAYLOAD} FROM registry_entries AS row "
            "WHERE row.alpha_id = ? ORDER BY row.first_offset ASC",
            (alpha_id,),
        )
        return self.payloads(rows)

    def diagnostic_alpha_ids(self, alpha_ids=None):
        """Return diagnostic alpha_id values via the ``registry_diagnostic_alpha`` partial index."""
        if alpha_ids is None:
            rows = self.connection.execute(
                "SELECT DISTINCT alpha_id FROM registry_entries "
                "WHERE role = 'diagnostic' AND alpha_id IS NOT NULL AND alpha_id != ''"
            )
            return {alpha_id for (alpha_id,) in rows}
        ids = list(dict.fromkeys(aid for aid in alpha_ids if isinstance(aid, str) and aid))
        if not ids:
            return set()
        rows = self.connection.execute(
            "SELECT DISTINCT alpha_id FROM registry_entries "
            "WHERE role = 'diagnostic' AND alpha_id IS NOT NULL AND alpha_id != '' "
            "AND alpha_id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids, separators=(",", ":")),),
        )
        return {alpha_id for (alpha_id,) in rows}

    def _latest_rows_by_status(self, statuses, select_sql):
        wanted = sorted({str(status).upper() for status in (statuses or ()) if status})
        if not wanted:
            return []
        placeholders = ", ".join("?" for _ in wanted)
        partial_guard = (
            "AND row.status IN ('ACTIVE', 'SUBMITTED') "
            if set(wanted) <= {"ACTIVE", "SUBMITTED"}
            else ""
        )
        return self.connection.execute(
            f"SELECT {select_sql} "
            "FROM registry_entries AS row "
            f"WHERE row.status IN ({placeholders}) "
            f"{partial_guard}"
            "AND row.alpha_id IS NOT NULL AND row.alpha_id != '' "
            "AND NOT EXISTS ("
            "    SELECT 1 FROM registry_entries AS newer "
            "    WHERE newer.alpha_id = row.alpha_id "
            "    AND newer.alpha_id IS NOT NULL AND newer.alpha_id != '' "
            "    AND newer.first_offset > row.first_offset"
            ") "
            "ORDER BY row.first_offset ASC",
            wanted,
        ).fetchall()

    def entries_by_status(self, statuses):
        """Decode the latest ledger entries per alpha_id whose uppercase status is in ``statuses``."""
        rows = self._latest_rows_by_status(statuses, _PAYLOAD)
        return self.payloads(rows) if rows else []

    def latest_by_expression_hashes(self, hashes, *, earliest=False):
        """Decode the latest (or earliest) ledger entry per requested ``expression_hash``."""
        wanted = list(dict.fromkeys(h for h in (hashes or ()) if isinstance(h, str) and h))
        if not wanted:
            return {}
        rows = self.connection.execute(
            f"SELECT row.expression_hash, {_PAYLOAD} "
            "FROM registry_entries AS row "
            "WHERE row.expression_hash IN (SELECT value FROM json_each(?)) "
            "ORDER BY row.first_offset ASC",
            (json.dumps(wanted, separators=(",", ":")),),
        )
        winners = {}
        for digest, *payload in rows:
            if earliest:
                winners.setdefault(digest, payload)
            else:
                winners[digest] = payload
        return {digest: self._read_entry(payload) for digest, payload in winners.items()}

    def ablation_entries_for(self, alpha_id):
        """Decode ledger entries whose ``idea`` marks them as an ablation of ``alpha_id``."""
        if not isinstance(alpha_id, str) or not alpha_id:
            return []
        suffix = f"of {alpha_id}"
        rows = self.connection.execute(
            f"SELECT {_PAYLOAD} FROM registry_entries AS row "
            "WHERE row.idea IS NOT NULL "
            "AND substr(row.idea, -length(?)) = ? "
            "ORDER BY row.first_offset ASC",
            (suffix, suffix),
        )
        return self.payloads(rows)

    def block_trial_summary(self, block, finished_statuses, book_statuses, limit=5):
        """Summarize book exposure, prior-trial counts, and recent trial previews for a block."""
        if not isinstance(block, str) or not block or block == "other":
            return {"ledger_entries": 0, "book_count": 0, "trial_count": 0, "evidence": []}
        finished = sorted({str(status).upper() for status in (finished_statuses or ()) if status})
        book = sorted({str(status).upper() for status in (book_statuses or ()) if status})
        params = []
        if book:
            book_placeholders = ", ".join("?" for _ in book)
            book_expr = f"SUM(CASE WHEN status IN ({book_placeholders}) THEN 1 ELSE 0 END)"
            params.extend(book)
        else:
            book_expr = "0"
        if finished:
            fin_placeholders = ", ".join("?" for _ in finished)
            fin_expr = f"SUM(CASE WHEN status IN ({fin_placeholders}) THEN 1 ELSE 0 END)"
            params.extend(finished)
        else:
            fin_expr = "0"
        params.append(block)
        ledger_entries, book_count, trial_count = self.connection.execute(
            f"SELECT COUNT(*), COALESCE({book_expr}, 0), COALESCE({fin_expr}, 0) "
            "FROM registry_entries "
            "WHERE block_raw = ? AND block_raw IS NOT NULL AND block_raw != 'other'",
            params,
        ).fetchone()
        evidence = []
        preview_limit = max(0, int(limit))
        if finished and trial_count and preview_limit:
            rows = self.connection.execute(
                f"SELECT {_PAYLOAD} FROM registry_entries AS row "
                "WHERE row.block_raw = ? AND row.block_raw IS NOT NULL AND row.block_raw != 'other' "
                f"AND row.status IN ({fin_placeholders}) "
                "ORDER BY row.first_offset DESC LIMIT ?",
                [block, *finished, preview_limit],
            )
            evidence = list(reversed(self.payloads(rows)))
        return {
            "ledger_entries": int(ledger_entries or 0),
            "book_count": int(book_count or 0),
            "trial_count": int(trial_count or 0),
            "evidence": evidence,
        }

    def _resolve_key_or_alpha_id_rows(self, reference, *, limit=None):
        sql = (
            "SELECT first_offset, key, line_offset, line_size, role, evidence_metadata "
            "FROM ("
            f"SELECT row.first_offset, {_PAYLOAD} FROM registry_entries AS row WHERE row.key = ? "
            "UNION ALL "
            f"SELECT row.first_offset, {_PAYLOAD} FROM registry_entries AS row "
            "WHERE row.lookup_key = ? AND row.alpha_id = ?"
            ") ORDER BY first_offset ASC"
        )
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        return self.connection.execute(sql, (reference, reference, reference))

    def resolve_key_or_alpha_id(self, reference):
        """Return the earliest entry matching a ledger key or alpha_id in one indexed query."""
        if not isinstance(reference, str) or not reference:
            return None
        row = self._resolve_key_or_alpha_id_rows(reference, limit=1).fetchone()
        if row is None:
            return None
        return self._read_entry(row[1:])

    def exact_history(self, identity, *, limit=3):
        """Get the complete exact-evidence key list and decode only its preview."""
        rows = self.connection.execute(
            f"SELECT row.evidence_key, {_PAYLOAD} FROM registry_entries AS row "
            f"WHERE row.request_hash = ? AND row.request_settings = ? "
            f"AND {_LATEST_LOOKUP} {_LOOKUP_ORDER}",
            _request_lookup(identity),
        )
        keys, preview = [], []
        for key, *row in rows:
            keys.append(key)
            if len(preview) < limit:
                preview.append(self._read_entry(row))
        return keys, preview

    def mechanism_history(self, key, *, exclude_keys=(), limit=3):
        """Count structural history and decode only the requested preview rows."""
        if key is None:
            return 0, [], []
        base = f" FROM registry_entries AS row WHERE {_STRUCTURAL}"
        others = base + """
            AND NOT EXISTS (SELECT 1 FROM json_each(?) WHERE value IS row.evidence_key)
        """
        args = (*key, json.dumps(list(exclude_keys)))
        count = self.connection.execute("SELECT COUNT(*)" + others, args).fetchone()[0]
        active = self.connection.execute(
            "SELECT row.evidence_key" + base + " AND row.status = 'ACTIVE'" + _LOOKUP_ORDER,
            key,
        )
        preview = self.connection.execute(
            f"SELECT {_PAYLOAD}" + others + _LOOKUP_ORDER + " LIMIT ?", (*args, max(0, limit))
        )
        return count, [row[0] for row in active], [self._read_entry(row) for row in preview]

    def dataset_turnover(self, field_datasets):
        """Aggregate known training turnover once per ledger key and dataset."""
        if not field_datasets:
            return {}
        rows = self.connection.execute("""
            WITH matches AS (
                SELECT DISTINCT fields.key, catalog.value AS dataset
                FROM json_each(?) AS catalog
                CROSS JOIN registry_fields AS fields ON fields.field = catalog.key
            ), evidence AS (
                SELECT matches.dataset, rows.train_turnover AS turnover
                FROM matches JOIN registry_entries AS rows USING (key)
            ), totals AS (
                SELECT dataset, count(*) AS total, count(CASE WHEN turnover >= 0 THEN 1 END) AS n
                FROM evidence GROUP BY dataset
            ), ranked AS (
                SELECT dataset, turnover,
                       row_number() OVER (PARTITION BY dataset ORDER BY turnover) AS position,
                       count(*) OVER (PARTITION BY dataset) AS size
                FROM evidence WHERE turnover >= 0
            ), medians AS (
                SELECT dataset, avg(turnover) AS median
                FROM ranked
                WHERE position IN ((size + 1) / 2, (size + 2) / 2)
                GROUP BY dataset
            )
            SELECT totals.dataset, totals.n, medians.median, totals.total - totals.n
            FROM totals LEFT JOIN medians USING (dataset)
        """, (json.dumps(field_datasets, separators=(",", ":")),))
        return {dataset: {"n": n, "median": median, "missing_train": missing}
                for dataset, n, median, missing in rows}

    def used_fields(self):
        """Return distinct datafield identifiers referenced by indexed latest ledger rows."""
        rows = self.connection.execute("SELECT DISTINCT field FROM registry_fields")
        return {field for (field,) in rows}

    def entry_count(self):
        """Return the total number of distinct indexed ledger entries."""
        return self.connection.execute("SELECT COUNT(*) FROM registry_entries").fetchone()[0]

    def entries_without_fields(self):
        """Decode indexed ledger entries that have zero extracted fields."""
        rows = self.connection.execute(
            f"SELECT {_PAYLOAD} FROM registry_entries AS row "
            "WHERE NOT EXISTS (SELECT 1 FROM registry_fields AS rf WHERE rf.key = row.key) "
            "ORDER BY row.first_offset ASC"
        )
        return self.payloads(rows)

    def field_usage(self, fields, limit_per_field=2):
        """Return up to ``limit_per_field`` earliest usage records per requested field."""
        wanted = list(dict.fromkeys(field for field in (fields or ()) if isinstance(field, str) and field))
        limit = int(limit_per_field)
        if not wanted or limit <= 0:
            return {}
        rows = self.connection.execute(
            "WITH ranked AS ("
            "    SELECT rf.field, re.evidence_key, re.verdict, re.mechanism, "
            "           ROW_NUMBER() OVER (PARTITION BY rf.field ORDER BY re.first_offset ASC) AS rn "
            "    FROM json_each(?) AS wanted "
            "    JOIN registry_fields AS rf ON rf.field = wanted.value "
            "    JOIN registry_entries AS re ON re.key = rf.key"
            ") "
            "SELECT field, evidence_key, verdict, mechanism "
            "FROM ranked WHERE rn <= ? ORDER BY field, rn",
            (json.dumps(wanted, separators=(",", ":")), limit),
        )
        usage = {}
        for field, evidence_key, verdict, mechanism in rows:
            usage.setdefault(field, []).append({
                "field": field,
                "key": evidence_key,
                "verdict": verdict,
                "mechanism": mechanism,
            })
        return usage

    def existing_alpha_ids(self, alpha_ids):
        """Return the subset of requested alpha_id values present in registry_entries."""
        ids = list(dict.fromkeys(aid for aid in (alpha_ids or ()) if isinstance(aid, str) and aid))
        if not ids:
            return set()
        rows = self.connection.execute(
            "SELECT DISTINCT alpha_id FROM registry_entries "
            "WHERE alpha_id IN (SELECT value FROM json_each(?)) "
            "AND alpha_id IS NOT NULL AND alpha_id != ''",
            (json.dumps(ids, separators=(",", ":")),),
        )
        return {alpha_id for (alpha_id,) in rows}

    def active_book_meta(self, statuses):
        """Return latest-row metadata per alpha_id whose uppercase status is in ``statuses``."""
        rows = self._latest_rows_by_status(statuses, "row.alpha_id, row.status, row.region, row.key")
        book_meta = {}
        for alpha_id, status, region, key in rows:
            if region is None:
                entry = self.entry(key)
                settings = entry.get("settings") or {}
                raw_reg = settings.get("region") or entry.get("region")
                region = str(raw_reg).upper() if raw_reg else None
            book_meta[alpha_id] = {
                "alpha_id": alpha_id,
                "status": status,
                "region": region,
            }
        return book_meta

    def alpha_statuses(self):
        """Return lightweight ``{alpha_id, status}`` records ordered by first appearance."""
        rows = self.connection.execute(
            "SELECT alpha_id, status FROM registry_entries "
            "WHERE alpha_id IS NOT NULL AND alpha_id != '' ORDER BY first_offset"
        )
        return [{"alpha_id": alpha_id, "status": status} for alpha_id, status in rows]

    def latest_alpha(self, alpha_id):
        """Decode the latest ledger entry for ``alpha_id``, or ``None`` if absent."""
        row = self.connection.execute(
            f"SELECT {_PAYLOAD}, row.is_python FROM registry_entries AS row "
            "WHERE row.alpha_id = ? ORDER BY row.first_offset DESC LIMIT 1",
            (alpha_id,),
        ).fetchone()
        if row is None:
            return None
        return self._read_entry(row[:5]), bool(row[5])

    def alpha_near_search(self, skeleton, fields, operators, *,
                          exclude_alpha_id=None, status=None, limit=5):
        """Rank structural neighbors using indexed skeletons and fields, decoding only top rows."""
        where = ["c.is_python = 0", "c.structural_skeleton IS NOT NULL"]
        params = []
        if exclude_alpha_id:
            where.append("c.alpha_id != ?")
            params.append(exclude_alpha_id)
        if status:
            wanted = sorted({part.strip().upper() for part in status.split(",")})
            placeholders = ", ".join("?" for _ in wanted)
            where.append(f"COALESCE(c.status, '') IN ({placeholders})")
            params.extend(wanted)

        target_fields = sorted(fields)
        target_count = len(target_fields)
        target_prefix = skeleton[:200]
        needs_full_skeleton_check = len(skeleton) >= 200
        query_params = [json.dumps(target_fields, separators=(",", ":")), *params]

        rows = self.connection.execute(f"""
            WITH shared AS (
                SELECT rf.key, COUNT(*) AS shared_count
                FROM registry_fields AS rf
                JOIN json_each(?) AS tf ON rf.field = tf.value
                GROUP BY rf.key
            ),
            latest_alpha AS (
                SELECT key, alpha_id, structural_skeleton, is_python, status,
                       MAX(first_offset) AS last_offset,
                       COUNT(*) AS versions
                FROM registry_entries
                WHERE alpha_id IS NOT NULL AND alpha_id != ''
                GROUP BY alpha_id
            )
            SELECT c.key, c.alpha_id, c.structural_skeleton, c.last_offset, c.versions,
                   COALESCE(s.shared_count, 0) AS shared_count,
                   CASE WHEN s.shared_count > 0 THEN
                       (SELECT COUNT(*) FROM registry_fields AS rf2 WHERE rf2.key = c.key)
                   ELSE 0 END AS other_count
            FROM latest_alpha AS c
            LEFT JOIN shared AS s ON s.key = c.key
            WHERE {' AND '.join(where)}
        """, query_params).fetchall()

        decoded_cache = {}

        def _decode_and_parse(key):
            if key not in decoded_cache:
                entry = self.entry(key)
                other = " ".join((entry.get("expression") or "").split())
                program = fastexpr_ast.parse(other)
                decoded_cache[key] = (entry, program, fastexpr_ast.skeleton(program))
            return decoded_cache[key]

        ranked = []
        for (key, alpha_id, stored_skeleton, last_offset, versions,
             shared_count, other_count) in rows:
            if stored_skeleton == target_prefix:
                if needs_full_skeleton_check:
                    try:
                        _, _, full_skeleton = _decode_and_parse(key)
                    except Exception:  # noqa: BLE001 - a damaged row must not break the search
                        continue
                    same_skeleton = full_skeleton == skeleton
                else:
                    same_skeleton = True
            else:
                same_skeleton = False

            if shared_count > 0:
                union_count = target_count + other_count - shared_count
                field_jaccard = round(shared_count / union_count, 3) if union_count else 0.0
            else:
                field_jaccard = 0.0
            if versions > 1:
                first_seen = self.connection.execute(
                    "SELECT MIN(first_offset) FROM registry_entries WHERE alpha_id = ?",
                    (alpha_id,),
                ).fetchone()[0]
            else:
                first_seen = last_offset
            ranked.append((not same_skeleton, -field_jaccard, first_seen,
                           alpha_id, same_skeleton, field_jaccard, key))

        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        same = [item[3] for item in ranked if item[4]]

        near = []
        for (_, _, _, alpha_id, same_skeleton, field_jaccard, key) in ranked[:max(0, limit)]:
            entry, other_program, other_skeleton = _decode_and_parse(key)
            other_fields = set(fastexpr_ast.field_names(other_program))
            other_ops = set(fastexpr_ast.operator_names(other_program))
            shared_fields = fields & other_fields
            op_union = operators | other_ops
            near.append({
                "alpha_id": alpha_id,
                "family": entry.get("family"),
                "status": entry.get("status"),
                "fitness": (entry.get("metrics") or {}).get("fitness"),
                "same_skeleton": same_skeleton,
                "field_jaccard": field_jaccard,
                "operator_jaccard": (round(len(operators & other_ops) / len(op_union), 3)
                                     if op_union else 0.0),
                "shared_fields": sorted(shared_fields)[:8],
                "skeleton": other_skeleton[:160],
            })

        return {
            "count": len(ranked),
            "same_skeleton_count": len(same),
            "same_skeleton": same[:10],
            "near": near,
        }

    def mechanisms_summary(self, *, marginals=None, where_clauses=(), where_params=(), statuses=None):
        """Aggregate mechanism groups directly from indexed columns matching ``mechanisms.summarise``."""
        marginals = marginals or {}
        where = list(where_clauses)
        params = list(where_params)
        if statuses:
            wanted = sorted(statuses)
            placeholders = ", ".join("?" for _ in wanted)
            where.append(f"COALESCE(status, '') IN ({placeholders})")
            params.extend(wanted)

        valid_where = ["structural_block IS NOT NULL", "structural_skeleton IS NOT NULL", *where]
        skipped_where = ["(structural_block IS NULL OR structural_skeleton IS NULL)", *where]

        grouped = self.connection.execute(
            "SELECT structural_block, structural_skeleton, COUNT(*), MIN(first_offset), "
            "json_group_array(lookup_key ORDER BY first_offset), json_group_array(DISTINCT family), "
            "json_group_array(full_fitness) "
            f"FROM registry_entries WHERE {' AND '.join(valid_where)} "
            "GROUP BY structural_block, structural_skeleton",
            params,
        ).fetchall()

        skipped = [
            row[0] for row in self.connection.execute(
                f"SELECT lookup_key FROM registry_entries WHERE {' AND '.join(skipped_where)} "
                "ORDER BY first_offset LIMIT 10",
                params,
            )
        ]

        # Preserve insertion order (first_offset ASC) for tie-breaking on (-members, block).
        grouped.sort(key=lambda item: item[3])
        groups = [
            (
                block,
                skeleton,
                json.loads(members_json),
                json.loads(families_json),
                json.loads(fitness_json),
            )
            for block, skeleton, _count, _first_off, members_json, families_json, fitness_json in grouped
        ]
        return ledger_analytics.aggregate_mechanisms(groups, skipped=skipped, marginals=marginals)

    def convergence_summary(self, *, marginals=None, recent_batches=8):
        """Aggregate per-batch convergence signals from indexed columns matching ``mechanisms.convergence``."""
        cursor = self.connection.execute(
            "SELECT idea, status, structural_block, structural_skeleton, "
            "train_sharpe, recorded_at, lookup_key "
            "FROM registry_entries ORDER BY first_offset"
        )
        records = (
            (
                idea,
                status,
                (block, skeleton) if block is not None and skeleton is not None else None,
                train_sharpe,
                recorded_at,
                lookup_key,
            )
            for idea, status, block, skeleton, train_sharpe, recorded_at, lookup_key in cursor
        )
        return ledger_analytics.aggregate_convergence(
            records,
            marginals=marginals,
            recent_batches=recent_batches,
        )

    def decay_summary(self, *, min_train_sharpe=0.8, min_arms=2):
        """Aggregate train-to-full Sharpe decay per information block from indexed latest rows."""
        cursor = self.connection.execute("""
            SELECT lookup_key, block_raw, train_sharpe, full_sharpe, status, last_offset, versions
            FROM (
                SELECT lookup_key, block_raw, train_sharpe, full_sharpe, status, expression_form,
                       MAX(first_offset) AS last_offset, COUNT(*) AS versions
                FROM registry_entries
                WHERE lookup_key IS NOT NULL AND lookup_key != ''
                GROUP BY lookup_key
            )
            WHERE expression_form IS NOT NULL
              AND train_sharpe IS NOT NULL
              AND full_sharpe IS NOT NULL
              AND abs(train_sharpe) >= ?
        """, (min_train_sharpe,))

        rows_by_block = {}
        block_first = {}
        for lookup_key, block, train, full, status, last_offset, versions in cursor:
            if versions > 1:
                first_seen = self.connection.execute(
                    "SELECT MIN(first_offset) FROM registry_entries WHERE lookup_key = ?",
                    (lookup_key,),
                ).fetchone()[0]
            else:
                first_seen = last_offset
            if block not in block_first or first_seen < block_first[block]:
                block_first[block] = first_seen
            rows_by_block.setdefault(block, []).append((float(train), float(full), status))

        ordered_blocks = {
            block: rows_by_block[block]
            for block in sorted(rows_by_block, key=block_first.__getitem__)
        }
        return ledger_analytics.aggregate_decay(ordered_blocks, min_arms=min_arms)

    def form_summary(self, *, min_arms=4, min_per_form=2, include_book=False):
        """Aggregate level-vs-change Sharpe statistics per block from indexed latest rows."""
        book_filter = "" if include_book else "AND (status IS NULL OR status NOT IN ('ACTIVE', 'SUBMITTED'))"
        cursor = self.connection.execute(f"""
            SELECT lookup_key, block_raw, expression_form, full_sharpe, last_offset, versions
            FROM (
                SELECT lookup_key, block_raw, expression_form, full_sharpe, is_python, status,
                       MAX(first_offset) AS last_offset, COUNT(*) AS versions
                FROM registry_entries
                WHERE lookup_key IS NOT NULL AND lookup_key != ''
                GROUP BY lookup_key
            )
            WHERE expression_form IS NOT NULL
              AND full_sharpe IS NOT NULL
              AND is_python = 0
              {book_filter}
        """)

        buckets = {}
        block_first = {}
        for lookup_key, block, form, sharpe, last_offset, versions in cursor:
            if versions > 1:
                first_seen = self.connection.execute(
                    "SELECT MIN(first_offset) FROM registry_entries WHERE lookup_key = ?",
                    (lookup_key,),
                ).fetchone()[0]
            else:
                first_seen = last_offset
            if block not in block_first or first_seen < block_first[block]:
                block_first[block] = first_seen
            bucket = buckets.setdefault(block, {"level": [], "change": []})
            bucket[form].append(float(sharpe))

        ordered_buckets = {
            block: buckets[block]
            for block in sorted(buckets, key=block_first.__getitem__)
        }
        return ledger_analytics.aggregate_form(
            ordered_buckets,
            min_arms=min_arms,
            min_per_form=min_per_form,
        )

    def latest_by_lookup_key(self, lookup_key):
        """Return the latest entry whose ``alpha_id or key`` equals ``lookup_key``, or ``None``."""
        if not isinstance(lookup_key, str) or not lookup_key:
            return None
        row = self.connection.execute(
            f"SELECT {_PAYLOAD} FROM registry_entries AS row "
            "WHERE row.lookup_key = ? ORDER BY row.first_offset DESC LIMIT 1",
            (lookup_key,),
        ).fetchone()
        if row is None:
            return None
        return self._read_entry(row)

    def _build_where_sql(self, where_clauses=(), where_params=(), statuses=None, is_python=None):
        clauses = list(where_clauses)
        params = list(where_params)
        if statuses:
            wanted = sorted({str(status).upper() for status in statuses if status})
            if not wanted:
                return None, None
            placeholders = ", ".join("?" for _ in wanted)
            clauses.append(f"COALESCE(status, '') IN ({placeholders})")
            params.extend(wanted)
        if is_python is not None:
            clauses.append("is_python = ?")
            params.append(1 if is_python else 0)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def select_where(self, *, where_clauses=(), where_params=(), statuses=None, is_python=None):
        """Decode entries matching translated SQL predicates in first-appearance order."""
        where_sql, params = self._build_where_sql(
            where_clauses=where_clauses,
            where_params=where_params,
            statuses=statuses,
            is_python=is_python,
        )
        if where_sql is None:
            return []
        rows = self.connection.execute(
            f"SELECT {_PAYLOAD} FROM registry_entries AS row {where_sql} ORDER BY row.first_offset ASC",
            params,
        )
        return self.payloads(rows)

    def count_where(self, *, where_clauses=(), where_params=(), statuses=None, is_python=None):
        """Count entries matching translated SQL predicates directly from indexed columns."""
        where_sql, params = self._build_where_sql(
            where_clauses=where_clauses,
            where_params=where_params,
            statuses=statuses,
            is_python=is_python,
        )
        if where_sql is None:
            return 0
        return int(self.connection.execute(
            f"SELECT COUNT(*) FROM registry_entries {where_sql}",
            params,
        ).fetchone()[0])

    def alpha_ids_where(self, *, where_clauses=(), where_params=(), statuses=None):
        """Return non-empty ``alpha_id`` values matching translated SQL predicates."""
        where_sql, params = self._build_where_sql(
            where_clauses=where_clauses,
            where_params=where_params,
            statuses=statuses,
        )
        if where_sql is None:
            return []
        extra = "alpha_id IS NOT NULL AND alpha_id != ''"
        full_where = f"{where_sql} AND {extra}" if where_sql else f"WHERE {extra}"
        rows = self.connection.execute(
            f"SELECT alpha_id FROM registry_entries {full_where} ORDER BY first_offset ASC",
            params,
        )
        return [alpha_id for (alpha_id,) in rows]

    def stability_entries(self, *, where_clauses=(), where_params=(), statuses=None,
                          include_all_cutoffs=False):
        """Return lightweight stability records and optional full-ledger test-start cutoffs."""
        where_sql, params = self._build_where_sql(
            where_clauses=where_clauses,
            where_params=where_params,
            statuses=statuses,
        )
        selected = []
        if where_sql is not None:
            extra = "alpha_id IS NOT NULL AND alpha_id != ''"
            full_where = f"{where_sql} AND {extra}" if where_sql else f"WHERE {extra}"
            rows = self.connection.execute(
                f"SELECT alpha_id, status, family, test_start FROM registry_entries "
                f"{full_where} ORDER BY first_offset ASC",
                params,
            )
            selected = [
                {
                    "alpha_id": alpha_id,
                    "status": status,
                    "family": family,
                    "out_of_sample": {"test": {"startDate": test_start}} if test_start is not None else {},
                }
                for alpha_id, status, family, test_start in rows
            ]
        all_cutoffs = None
        if include_all_cutoffs:
            cutoff_rows = self.connection.execute(
                "SELECT alpha_id, test_start FROM registry_entries "
                "WHERE alpha_id IS NOT NULL AND alpha_id != '' ORDER BY first_offset ASC"
            )
            all_cutoffs = {alpha_id: test_start for alpha_id, test_start in cutoff_rows}
        return selected, all_cutoffs

    def coverage_summary(self, *, list_missing=False, limit=None):
        """Compute unlabeled family/mechanism coverage directly from indexed columns."""
        total, missing_family, missing_mechanism = self.connection.execute(
            "SELECT COUNT(*), "
            "COALESCE(SUM(CASE WHEN family IS NULL OR family = '' THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(CASE WHEN mechanism IS NULL OR mechanism = '' THEN 1 ELSE 0 END), 0) "
            "FROM registry_entries"
        ).fetchone()
        total = int(total or 0)
        missing_family = int(missing_family or 0)
        missing_mechanism = int(missing_mechanism or 0)
        data = {
            "summary": {
                "total": total,
                "missing_family": missing_family,
                "missing_mechanism": missing_mechanism,
                "family_coverage": round(1 - missing_family / total, 3) if total else None,
            }
        }
        if list_missing:
            sql = (
                "SELECT key, alpha_id, verdict, full_fitness, mechanism "
                "FROM registry_entries "
                "WHERE family IS NULL OR family = '' "
                "ORDER BY COALESCE(recorded_at, '') DESC, first_offset ASC"
            )
            params = []
            if limit is not None:
                sql += " LIMIT ?"
                params.append(max(0, int(limit)))
            rows = self.connection.execute(sql, params)
            data["missing"] = [
                {
                    "key": key,
                    "alpha_id": alpha_id,
                    "verdict": verdict,
                    "fitness": fitness,
                    "mechanism": mechanism,
                }
                for key, alpha_id, verdict, fitness, mechanism in rows
            ]
        return data

    def list_entries(self, *, field=None, mechanism=None, idea=None,
                     expression=None, regex=False, all_fields=None,
                     verdicts=None, min_fitness=None, family=None,
                     min_sharpe=None, limit=0):
        """Filter ledger entries via SQLite, computing counts from columns and decoding only shown rows."""
        wanted_fields = [part.strip().lower() for part in (all_fields or "").split(",")
                         if part.strip()]
        pattern = None
        if regex and expression:
            try:
                pattern = re.compile(expression, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"bad --regex: {exc}") from exc

        needle_field = (field or "").lower()
        needle_mechanism = (mechanism or "").lower()
        needle_idea = (idea or "").lower()
        needle_expression = (expression or "").lower()
        wanted_verdicts = {str(v).lower() for v in (verdicts or [])}
        wanted_family = (family or "").lower()

        where = []
        params = []
        python_meta_filter = False

        if needle_mechanism:
            if needle_mechanism.isascii():
                where.append("mechanism IS NOT NULL AND instr(lower(mechanism), ?) > 0")
                params.append(needle_mechanism)
            else:
                python_meta_filter = True
        if needle_idea:
            if needle_idea.isascii():
                where.append("idea IS NOT NULL AND instr(lower(idea), ?) > 0")
                params.append(needle_idea)
            else:
                python_meta_filter = True
        if wanted_family:
            if wanted_family.isascii():
                where.append("family IS NOT NULL AND family COLLATE NOCASE = ?")
                params.append(wanted_family)
            else:
                python_meta_filter = True
        if wanted_verdicts:
            if all(v.isascii() for v in wanted_verdicts):
                ordered_v = sorted(wanted_verdicts)
                placeholders = ", ".join("?" for _ in ordered_v)
                if "" in wanted_verdicts:
                    where.append(f"COALESCE(verdict, '') COLLATE NOCASE IN ({placeholders})")
                else:
                    where.append(f"verdict COLLATE NOCASE IN ({placeholders})")
                params.extend(ordered_v)
            else:
                python_meta_filter = True
        if min_fitness is not None:
            where.append("full_fitness IS NOT NULL AND full_fitness >= ?")
            params.append(min_fitness)
        if min_sharpe is not None:
            where.append("full_sharpe IS NOT NULL AND full_sharpe >= ?")
            params.append(min_sharpe)

        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        registry_total = self.entry_count()
        has_expr_filter = bool(needle_field or wanted_fields or pattern is not None or needle_expression)

        if has_expr_filter or python_meta_filter:
            cursor = self.connection.execute(
                f"SELECT {_PAYLOAD} FROM registry_entries AS row {where_sql} ORDER BY row.first_offset ASC",
                params,
            )
            candidates = self.payloads(cursor)
            matched = alpha_registry.find_entries(
                candidates,
                field=field,
                mechanism=mechanism,
                idea=idea,
                expression=expression,
                regex=regex,
                all_fields=all_fields,
                verdicts=verdicts,
                min_fitness=min_fitness,
                family=family,
                min_sharpe=min_sharpe,
            )

            def _fitness_key(entry):
                value = (entry.get("metrics") or {}).get("fitness")
                return value if isinstance(value, (int, float)) else float("-inf")

            matched.sort(key=_fitness_key, reverse=True)
            shown = matched[:limit] if limit else matched
            verdict_counts, mechanism_counts, family_counts = {}, {}, {}
            for entry in matched:
                v = entry.get("verdict") or "unknown"
                verdict_counts[v] = verdict_counts.get(v, 0) + 1
                m = entry.get("mechanism") or "unlabelled"
                mechanism_counts[m] = mechanism_counts.get(m, 0) + 1
                f = entry.get("family") or "unclassified"
                family_counts[f] = family_counts.get(f, 0) + 1
            return {
                "registry_entries": registry_total,
                "matched": len(matched),
                "shown": len(shown),
                "verdict_counts": verdict_counts,
                "mechanism_counts": mechanism_counts,
                "family_counts": family_counts,
                "summary": alpha_registry.summarize(matched),
                "already_tested": bool(matched),
                "entries": shown,
            }

        # Pure indexed SQL path: compute counts and summary without decoding unmatched payloads.
        meta_rows = self.connection.execute(
            f"SELECT verdict, mechanism, family, idea FROM registry_entries {where_sql}",
            params,
        ).fetchall()
        matched_count = len(meta_rows)
        verdict_counts, mechanism_counts, family_counts = {}, {}, {}
        by_verdict = {verdict: 0 for verdict in alpha_registry.VERDICTS}
        by_idea = {}
        by_family = {}
        unclassified = 0
        for verdict, mech, fam, row_idea in meta_rows:
            v_list = verdict or "unknown"
            verdict_counts[v_list] = verdict_counts.get(v_list, 0) + 1
            m_list = mech or "unlabelled"
            mechanism_counts[m_list] = mechanism_counts.get(m_list, 0) + 1
            f_list = fam or "unclassified"
            family_counts[f_list] = family_counts.get(f_list, 0) + 1

            v_sum = verdict or "watch"
            by_verdict[v_sum] = by_verdict.get(v_sum, 0) + 1
            i_sum = row_idea or "unassigned"
            by_idea[i_sum] = by_idea.get(i_sum, 0) + 1
            if fam:
                by_family[fam] = by_family.get(fam, 0) + 1
            else:
                unclassified += 1

        best_rows = self.connection.execute(
            f"SELECT alpha_id, full_sharpe, full_fitness, idea, verdict "
            f"FROM registry_entries {where_sql} "
            "ORDER BY (full_sharpe IS NULL) ASC, full_sharpe DESC, "
            "(full_fitness IS NULL) ASC, full_fitness DESC, first_offset ASC LIMIT 10",
            params,
        ).fetchall()
        summary = {
            "total": matched_count,
            "by_verdict": by_verdict,
            "by_idea": dict(sorted(by_idea.items())),
            "by_family": dict(sorted(by_family.items())),
            "family_count": len(by_family),
            "unclassified_family": unclassified,
            "best": [
                {
                    "alpha_id": alpha_id,
                    "sharpe": sharpe,
                    "fitness": fitness,
                    "idea": row_idea,
                    "verdict": verdict,
                }
                for alpha_id, sharpe, fitness, row_idea, verdict in best_rows
            ],
        }

        limit_sql = " LIMIT ?" if limit else ""
        shown_params = [*params, int(limit)] if limit else params
        shown_cursor = self.connection.execute(
            f"SELECT {_PAYLOAD} FROM registry_entries AS row {where_sql} "
            "ORDER BY (row.full_fitness IS NULL) ASC, row.full_fitness DESC, row.first_offset ASC"
            f"{limit_sql}",
            shown_params,
        )
        shown = self.payloads(shown_cursor)
        return {
            "registry_entries": registry_total,
            "matched": matched_count,
            "shown": len(shown),
            "verdict_counts": verdict_counts,
            "mechanism_counts": mechanism_counts,
            "family_counts": family_counts,
            "summary": summary,
            "already_tested": bool(matched_count),
            "entries": shown,
        }

    def prepare_lineage_projection(self):
        """Incrementally maintain derived parent/child lineage metadata via ``update_projection``."""
        db = self.connection
        db.execute("""
            CREATE TABLE IF NOT EXISTS registry_lineage (
                key TEXT PRIMARY KEY,
                first_offset INTEGER NOT NULL,
                alpha_id TEXT,
                expression_hash TEXT,
                computed_hash TEXT,
                parent TEXT,
                op TEXT,
                verdict TEXT,
                family TEXT,
                full_fitness
            ) WITHOUT ROWID
        """)
        db.execute("CREATE INDEX IF NOT EXISTS registry_lineage_parent "
                   "ON registry_lineage (parent, first_offset)")
        db.execute("CREATE INDEX IF NOT EXISTS registry_lineage_alpha "
                   "ON registry_lineage (alpha_id, first_offset)")
        db.execute("CREATE INDEX IF NOT EXISTS registry_lineage_expr_hash "
                   "ON registry_lineage (expression_hash, first_offset)")
        db.execute("CREATE INDEX IF NOT EXISTS registry_lineage_comp_hash "
                   "ON registry_lineage (computed_hash, first_offset)")

        def reset():
            db.execute("DELETE FROM registry_lineage")

        def update(changes):
            def rows():
                for entry, first_offset, verdict, _sharpe, _request_hash in changes:
                    key = entry["key"]
                    alpha_id = entry.get("alpha_id")
                    expr_hash = entry.get("expression_hash")
                    comp_hash = alpha_registry.entry_expression_hash(entry)
                    parent = entry.get("parent")
                    op = entry.get("op")
                    family = entry.get("family")
                    fitness = (entry.get("metrics") or {}).get("fitness")
                    yield (
                        key,
                        first_offset,
                        alpha_id if isinstance(alpha_id, str) and alpha_id else None,
                        expr_hash if isinstance(expr_hash, str) and expr_hash else None,
                        comp_hash if isinstance(comp_hash, str) and comp_hash else None,
                        parent if isinstance(parent, str) and parent else None,
                        op if isinstance(op, str) else None,
                        verdict if isinstance(verdict, str) else None,
                        family if isinstance(family, str) else None,
                        fitness if isinstance(fitness, (int, float)) and not isinstance(fitness, bool) else None,
                    )
            db.executemany(
                "INSERT OR REPLACE INTO registry_lineage VALUES (?,?,?,?,?,?,?,?,?,?)",
                rows(),
            )

        self.update_projection("lineage-v1", reset=reset, update=update)

    def _resolve_lineage_node(self, reference):
        if not isinstance(reference, str) or not reference:
            return None
        cols = (
            "first_offset, key, alpha_id, expression_hash, computed_hash, "
            "parent, op, verdict, family, full_fitness"
        )
        branches = [
            f"SELECT {cols} FROM registry_lineage WHERE key = ?",
            f"SELECT {cols} FROM registry_lineage WHERE alpha_id = ?",
            f"SELECT {cols} FROM registry_lineage WHERE expression_hash = ?",
        ]
        params = [reference, reference, reference]
        if reference.startswith("py:"):
            branches.append(f"SELECT {cols} FROM registry_lineage WHERE computed_hash = ?")
            params.append(reference)
        sql = f"SELECT * FROM ({' UNION ALL '.join(branches)}) ORDER BY first_offset ASC LIMIT 1"
        row = self.connection.execute(sql, params).fetchone()
        if row is None:
            return None
        return {
            "first_offset": row[0],
            "key": row[1],
            "alpha_id": row[2],
            "expression_hash": row[3],
            "computed_hash": row[4],
            "parent": row[5],
            "op": row[6],
            "verdict": row[7],
            "family": row[8],
            "fitness": row[9],
        }

    def lineage_summary(self, reference, *, max_depth=32):
        """Walk parent chain and direct descendants for ``reference`` using ``registry_lineage``."""
        chain = []
        seen = set()
        current = self._resolve_lineage_node(reference)
        while current is not None and len(chain) < max_depth:
            seen_key = current["key"] or current["alpha_id"]
            if seen_key in seen:
                break
            seen.add(seen_key)
            chain.append({
                "key": current["key"],
                "alpha_id": current["alpha_id"],
                "op": current["op"],
                "verdict": current["verdict"],
                "family": current["family"],
                "fitness": current["fitness"],
            })
            parent = current["parent"]
            current = self._resolve_lineage_node(parent) if parent else None

        if not chain:
            return [], []

        target = self._resolve_lineage_node(reference)
        target_refs = sorted({
            val for val in (
                target["key"],
                target["computed_hash"],
                target["expression_hash"],
                target["alpha_id"],
            )
            if isinstance(val, str) and val
        })
        if not target_refs:
            return chain, []
        placeholders = ", ".join("?" for _ in target_refs)
        child_rows = self.connection.execute(
            f"SELECT key, alpha_id FROM registry_lineage "
            f"WHERE parent IN ({placeholders}) ORDER BY first_offset ASC",
            target_refs,
        ).fetchall()
        children = [{"key": key, "alpha_id": alpha_id} for key, alpha_id in child_rows]
        return chain, children

    def impact_summary(self, reference, *, min_shared=1):
        """Find entries sharing normalized leg bodies with ``reference`` using field prefiltering."""
        target = self.resolve_key_or_alpha_id(reference)
        if target is None:
            if isinstance(reference, str) and reference.startswith(alpha_registry._EXPRESSION_HASH_PREFIXES):
                return None
            return {"found": False}

        bodies = alpha_registry.leg_bodies(target)
        target_key = target.get("key")
        if not bodies and min_shared >= 1:
            return {"found": True, "target": target, "bodies": bodies, "rows": []}

        target_bodies = {body: name for name, body in bodies.items()}
        if min_shared <= 0:
            cursor = self.connection.execute(
                f"SELECT {_PAYLOAD} FROM registry_entries AS row "
                "WHERE row.key != ? ORDER BY row.first_offset ASC",
                (target_key,),
            )
        else:
            try:
                target_prog = fastexpr_ast.parse_program(target.get("expression") or "")
                target_bound = {name for name, _ in target_prog.assignments}
            except (fastexpr_ast.ParseError, RecursionError):
                target_bound = set()
            leg_fields = set()
            all_legs_have_fields = True
            for body in bodies.values():
                try:
                    extracted = fastexpr_ast.field_names(fastexpr_ast.parse_program(body))
                except (fastexpr_ast.ParseError, RecursionError):
                    extracted = ()
                real_fields = [field for field in extracted if field not in target_bound]
                if not real_fields:
                    all_legs_have_fields = False
                    break
                leg_fields.update(real_fields)

            if all_legs_have_fields and leg_fields:
                cursor = self.connection.execute(
                    f"SELECT {_PAYLOAD} FROM registry_entries AS row "
                    "WHERE row.is_python = 0 AND row.key != ? "
                    "AND ("
                    "    row.key IN ("
                    "        SELECT DISTINCT rf.key FROM registry_fields AS rf "
                    "        JOIN json_each(?) AS tf ON rf.field = tf.value"
                    "    ) "
                    "    OR NOT EXISTS (SELECT 1 FROM registry_fields AS rf2 WHERE rf2.key = row.key)"
                    ") "
                    "ORDER BY row.first_offset ASC",
                    (target_key, json.dumps(sorted(leg_fields), separators=(",", ":"))),
                )
            else:
                cursor = self.connection.execute(
                    f"SELECT {_PAYLOAD} FROM registry_entries AS row "
                    "WHERE row.is_python = 0 AND row.key != ? ORDER BY row.first_offset ASC",
                    (target_key,),
                )

        rows = []
        for entry in self.payloads(cursor):
            matched = [body for body in alpha_registry.leg_bodies(entry).values()
                       if body in target_bodies]
            if len(matched) >= min_shared:
                rows.append({
                    "key": entry.get("key"),
                    "alpha_id": entry.get("alpha_id"),
                    "verdict": entry.get("verdict"),
                    "shared_legs": len(matched),
                    "bodies": matched,
                })
        rows.sort(key=lambda row: row["shared_legs"], reverse=True)
        return {"found": True, "target": target, "bodies": bodies, "rows": rows}


@contextmanager
def open_index(path):
    """Open the local projection with its external append lock already held."""
    with ExitStack() as stack:
        try:
            connection = sqlite3.connect(index_path(path), timeout=3)
            stack.callback(connection.close)
            connection.execute("PRAGMA journal_mode = WAL")
            index = RegistryIndex(path, connection, stack)
            index._create_schema()
            index.refresh()
        except (sqlite3.Error, OSError, ValueError):
            index = None
        yield index


class LedgerRows(MutableMapping):
    """Load previous payloads only when an append or a caller needs them."""

    def __init__(self, index):
        self._index = index
        self._cached = {}
        self._misses = set()
        self._excluded = set()
        self._added = {}

    def __getitem__(self, key):
        if key not in self._cached:
            if key in self._excluded or key in self._misses or not isinstance(key, str):
                raise KeyError(key)
            try:
                self._cached[key] = self._index.entry(key)
            except KeyError:
                self._misses.add(key)
                raise
        return self._cached[key]

    def __setitem__(self, key, entry):
        if key not in self:
            self._added[key] = None
        self._cached[key] = entry

    def __delitem__(self, key):
        self[key]
        del self._cached[key]
        if key in self._added:
            del self._added[key]
        else:
            self._excluded.add(key)

    def __iter__(self):
        stored = self._index.connection.execute("SELECT key FROM registry_entries ORDER BY first_offset")
        for (key,) in stored:
            if key not in self._excluded:
                yield key
        yield from self._added

    def __len__(self):
        count = self._index.connection.execute("SELECT COUNT(*) FROM registry_entries").fetchone()[0]
        return count - len(self._excluded) + len(self._added)

    def latest_by_alpha_ids(self, alpha_ids):
        """Return the latest entry per requested alpha_id, merging in-memory batch state."""
        ids = list(dict.fromkeys(aid for aid in alpha_ids if isinstance(aid, str) and aid))
        if not ids:
            return {}
        wanted = set(ids)
        winners = {}
        seen_keys = set()
        for row_alpha_id, first_offset, *payload in self._index._latest_alpha_id_rows(ids):
            key = payload[0]
            if key in self._excluded:
                continue
            seen_keys.add(key)
            if key in self._cached:
                live = self._cached[key]
                live_aid = live.get("alpha_id")
                if isinstance(live_aid, str) and live_aid in wanted:
                    winners[live_aid] = (first_offset, key, live, None)
            elif row_alpha_id in wanted:
                winners[row_alpha_id] = (first_offset, key, None, payload)

        for key, live in self._cached.items():
            if key in self._added or key in self._excluded or key in seen_keys:
                continue
            live_aid = live.get("alpha_id")
            if not (isinstance(live_aid, str) and live_aid in wanted):
                continue
            offset_row = self._index.connection.execute(
                "SELECT first_offset FROM registry_entries WHERE key = ?", (key,)
            ).fetchone()
            if offset_row is not None:
                offset = offset_row[0]
                if live_aid not in winners or offset > winners[live_aid][0]:
                    winners[live_aid] = (offset, key, live, None)

        result = {}
        for alpha_id, (_offset, key, entry, payload) in winners.items():
            if entry is None:
                entry = self._index._read_entry(payload)
                self._cached[key] = entry
            result[alpha_id] = entry

        for key in self._added:
            entry = self._cached[key]
            alpha_id = entry.get("alpha_id")
            if isinstance(alpha_id, str) and alpha_id in wanted:
                result[alpha_id] = entry
        return result

    def resolve_key_or_alpha_id(self, reference):
        """Return the earliest entry matching a key or alpha_id, merging in-memory batch state."""
        if not isinstance(reference, str) or not reference:
            return None
        cached_stored = {
            key: entry for key, entry in self._cached.items()
            if key not in self._added and key not in self._excluded
        }
        if not self._excluded and not cached_stored:
            entry = self._index.resolve_key_or_alpha_id(reference)
            if entry is not None:
                self._cached[entry["key"]] = entry
                return entry
        else:
            best = None
            seen_keys = set()
            for first_offset, *payload in self._index._resolve_key_or_alpha_id_rows(reference):
                key = payload[0]
                if key in self._excluded:
                    continue
                seen_keys.add(key)
                if key in self._cached:
                    live = self._cached[key]
                    if reference in (key, live.get("key"), live.get("alpha_id")):
                        best = (first_offset, key, live, None)
                        break
                else:
                    best = (first_offset, key, None, payload)
                    break

            for key, live in cached_stored.items():
                if key in seen_keys:
                    continue
                if reference not in (key, live.get("key"), live.get("alpha_id")):
                    continue
                offset_row = self._index.connection.execute(
                    "SELECT first_offset FROM registry_entries WHERE key = ?", (key,)
                ).fetchone()
                if offset_row is not None:
                    offset = offset_row[0]
                    if best is None or offset < best[0]:
                        best = (offset, key, live, None)

            if best is not None:
                _offset, key, entry, payload = best
                if entry is None:
                    entry = self._index._read_entry(payload)
                    self._cached[key] = entry
                return entry

        for key in self._added:
            entry = self._cached[key]
            if reference in (key, entry.get("key"), entry.get("alpha_id")):
                return entry
        return None
