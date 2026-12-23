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
import sqlite3
import statistics
from collections import defaultdict
from collections.abc import MutableMapping
from contextlib import ExitStack, contextmanager
from functools import lru_cache

import alpha_registry
import fastexpr_ast
import machine_lib as ml
from check_evidence import platform_check_names, summarize_checks
from mechanism_identity import block_of, expression_form, mechanism_key

_INDEX_VERSION = 5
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

    return {
        **{name: _text(entry.get(name)) for name in
           ("alpha_id", "role", "family", "mechanism", "idea", "batch", "verdict", "recorded_at",
            "first_recorded_at", "first_measurement_observed_at", "measurement_observed_at",
            "first_checks_observed_at", "checks_observed_at", "checks_state")},
        "evidence_metadata": json.dumps(alpha_registry.evidence_state(entry), sort_keys=True),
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
    }


def settings_signature(settings):
    """Canonical compact JSON signature of resolved simulation settings."""
    settings = settings or {}
    if ml.is_python_language(settings.get("language")):
        settings = ml.regular_wire_settings(settings)
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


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
        entry = alpha_registry.fold_evidence(entry, json.loads(provenance))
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

    def entries_by_status(self, statuses):
        """Decode the latest ledger entries per alpha_id whose uppercase status is in ``statuses``."""
        wanted = sorted({str(status).upper() for status in (statuses or ()) if status})
        if not wanted:
            return []
        placeholders = ", ".join("?" for _ in wanted)
        partial_guard = (
            "AND row.status IN ('ACTIVE', 'SUBMITTED') "
            if set(wanted) <= {"ACTIVE", "SUBMITTED"}
            else ""
        )
        rows = self.connection.execute(
            f"SELECT {_PAYLOAD} "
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
        )
        return self.payloads(rows)

    def latest_by_expression_hashes(self, hashes, *, earliest=False):
        """Decode the latest (or earliest) ledger entry per requested ``request_hash``."""
        wanted = list(dict.fromkeys(h for h in (hashes or ()) if isinstance(h, str) and h))
        if not wanted:
            return {}
        rows = self.connection.execute(
            f"SELECT row.request_hash, {_PAYLOAD} "
            "FROM registry_entries AS row "
            "WHERE row.request_hash IN (SELECT value FROM json_each(?)) "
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
        wanted = sorted({str(status).upper() for status in (statuses or ()) if status})
        if not wanted:
            return {}
        placeholders = ", ".join("?" for _ in wanted)
        partial_guard = (
            "AND row.status IN ('ACTIVE', 'SUBMITTED') "
            if set(wanted) <= {"ACTIVE", "SUBMITTED"}
            else ""
        )
        rows = self.connection.execute(
            "SELECT row.alpha_id, row.status, row.region, row.key "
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

        def _median(values):
            if not values:
                return None
            ordered = sorted(values)
            return round(ordered[len(ordered) // 2], 2)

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
        members_total = 0
        rows = []
        for block, skeleton, count, _first_off, members_json, families_json, fitness_json in grouped:
            members_total += count
            member_ids = json.loads(members_json)
            families = sorted(name for name in json.loads(families_json)
                              if name is not None and name != "" and name != "-")
            fitness_vals = [val for val in json.loads(fitness_json) if val is not None]
            marginal_vals = ([marginals[aid] for aid in member_ids if aid in marginals]
                             if marginals else [])
            rows.append({
                "block": block,
                "members": count,
                "alpha_ids": member_ids[:6],
                "families": families,
                "median_fitness": _median(fitness_vals),
                "median_marginal": _median(marginal_vals),
                "skeleton": skeleton[:120],
            })
        rows.sort(key=lambda row: (-row["members"], row["block"]))
        by_block = defaultdict(lambda: {"mechanisms": 0, "members": 0, "marginal": []})
        for row in rows:
            bucket = by_block[row["block"]]
            bucket["mechanisms"] += 1
            bucket["members"] += row["members"]
            if row["median_marginal"] is not None:
                bucket["marginal"].append(row["median_marginal"])
        blocks = [{"block": name, "mechanisms": value["mechanisms"],
                   "members": value["members"],
                   "median_marginal": _median(value["marginal"])}
                  for name, value in by_block.items()]
        blocks.sort(key=lambda row: -row["members"])
        return {"mechanisms": len(rows), "members": members_total,
                "skipped": skipped, "blocks": blocks, "rows": rows}

    def convergence_summary(self, *, marginals=None, recent_batches=8):
        """Aggregate per-batch convergence signals from indexed columns matching ``mechanisms.convergence``."""
        marginals = marginals or {}
        cursor = self.connection.execute(
            "SELECT idea, status, structural_block, structural_skeleton, "
            "train_sharpe, recorded_at, lookup_key "
            "FROM registry_entries ORDER BY first_offset"
        )
        batches = defaultdict(list)
        book_keys = set()
        for idea, status, block, skeleton, train_sharpe, recorded_at, lookup_key in cursor:
            batch_name = (idea or "").strip() or "untagged"
            key = (block, skeleton) if block is not None and skeleton is not None else None
            batches[batch_name].append((key, train_sharpe, recorded_at, lookup_key))
            if status == "ACTIVE" and key is not None:
                book_keys.add(key)

        rows = []
        for idea, members in batches.items():
            keys = [item[0] for item in members if item[0] is not None]
            if not keys:
                continue
            additive = 0
            for _, train_sharpe, _, lookup_key in members:
                marginal = marginals.get(lookup_key)
                if (marginal is not None and marginal >= 0.3
                        and train_sharpe is not None and train_sharpe >= 1.0):
                    additive += 1
            key_set = set(keys)
            rows.append({
                "batch": idea[:30],
                "arms": len(members),
                "mechanisms": len(key_set),
                "new_to_book": len(key_set - book_keys),
                "additive": additive,
                "first_record": min((item[2] or "")[:10] for item in members),
            })
        rows.sort(key=lambda row: row["first_record"])
        tail = rows[-recent_batches:]
        productive = [row for row in tail if row["additive"] > 0]
        return {"batches": len(rows), "recent": tail,
                "recent_productive": len(productive),
                "recent_additive": sum(row["additive"] for row in tail),
                "book_mechanisms": len(book_keys)}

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

        rows = []
        for block in sorted(rows_by_block, key=block_first.__getitem__):
            values = rows_by_block[block]
            if len(values) < min_arms:
                continue
            ratios = [full / train for train, full, _status in values if train]
            book = [ratio for (train, full, status), ratio in zip(values, ratios)
                    if status in ("ACTIVE", "SUBMITTED")]
            rows.append({
                "block": block,
                "n": len(values),
                "median_train": round(statistics.median([v[0] for v in values]), 2),
                "median_full": round(statistics.median([v[1] for v in values]), 2),
                "median_ratio": round(statistics.median(ratios), 3),
                "share_below_80pct": round(
                    sum(1 for r in ratios if r < 0.8) / len(ratios), 2),
                "book_ratio": None if not book else round(statistics.median(book), 3),
            })
        rows.sort(key=lambda row: row["median_ratio"])
        return rows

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

        def _form_stats(values):
            if not values:
                return {"n": 0, "median": None, "net_positive": None}
            positive = sum(1 for value in values if value > 0.5) / len(values)
            negative = sum(1 for value in values if value < -0.5) / len(values)
            return {"n": len(values), "median": round(statistics.median(values), 2),
                    "net_positive": round(positive - negative, 2)}

        rows = []
        for block in sorted(buckets, key=block_first.__getitem__):
            bucket = buckets[block]
            if len(bucket["level"]) + len(bucket["change"]) < min_arms:
                continue
            level, change = _form_stats(bucket["level"]), _form_stats(bucket["change"])
            verdict = "insufficient"
            if level["n"] >= min_per_form and change["n"] >= min_per_form:
                edge = change["net_positive"] - level["net_positive"]
                if abs(edge) >= 0.1:
                    verdict = "change" if edge > 0 else "level"
                else:
                    median_edge = (change["median"] or 0) - (level["median"] or 0)
                    verdict = ("change" if median_edge >= 0.3
                               else "level" if median_edge <= -0.3 else "tie")
            rows.append({"block": block, "level": level, "change": change,
                         "verdict": verdict})
        rows.sort(key=lambda row: -(row["level"]["n"] + row["change"]["n"]))
        return rows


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
