"""Indexed ledger aggregates for the bounded workspace brief."""

from datetime import datetime, UTC

import alpha_registry
from check_evidence import normalize_checks
import machine_lib as ml

from . import book_state, consultant_scope, labs

_PAYLOAD = "r.key, r.line_offset, r.line_size, r.role, r.evidence_metadata"
_SOURCES = "b.source IN ('simulate','record','submit')"
_SETBACKS = "b.verdict IN ('rejected','falsified','no_go')"
_ANOMALIES = ("concentrated_weight", "high_turnover", "low_sub_universe")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def recorded_moment(entry):
    """Interpret the original observation timestamp for brief's time window."""
    try:
        value = datetime.fromisoformat(str(entry.get("recorded_at") or ""))
    except ValueError:
        return None
    return value if value.tzinfo else None


def _microseconds(value):
    difference = value - _EPOCH
    return (difference.days * 86400 + difference.seconds) * 1_000_000 + difference.microseconds


def prepare(index):
    """Maintain recent-run and Labs facts across JSONL appends and replacements."""
    db = index.connection
    db.execute("""CREATE TABLE IF NOT EXISTS registry_brief_facts (
        key TEXT PRIMARY KEY, source TEXT, observed INTEGER, missing_checks INTEGER,
        first_offset INTEGER, verdict TEXT, sharpe REAL, family TEXT, mechanism TEXT
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS registry_brief_labs (
        key TEXT, field TEXT, region TEXT, universe TEXT, delay INTEGER, request TEXT,
        concentrated_weight INTEGER, high_turnover INTEGER, low_sub_universe INTEGER,
        group_only INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (key, field)
    ) WITHOUT ROWID""")
    labs_columns = {row[1] for row in db.execute("PRAGMA table_info(registry_brief_labs)")}
    if "group_only" not in labs_columns:
        db.execute("ALTER TABLE registry_brief_labs ADD COLUMN group_only INTEGER NOT NULL DEFAULT 0")
    db.execute("CREATE INDEX IF NOT EXISTS registry_brief_facts_observed ON registry_brief_facts(observed)")
    db.execute("CREATE INDEX IF NOT EXISTS registry_brief_membership ON registry_entries(alpha_id,first_offset)")

    def reset():
        db.execute("DELETE FROM registry_brief_facts")
        db.execute("DELETE FROM registry_brief_labs")
        db.execute("DELETE FROM registry_projection_cursors WHERE name = 'brief-v2'")

    def invalidate():
        db.execute("DROP TABLE IF EXISTS registry_brief_labs_rollup")

    def update(entries):
        def parsed_fields(key):
            return [field for field, in db.execute("SELECT field FROM registry_fields WHERE key=?", (key,))]

        def rows():
            for entry, first_offset, verdict, sharpe, expression_hash in entries:
                key = entry["key"]
                moment = recorded_moment(entry)
                db.execute("DELETE FROM registry_brief_labs WHERE key=?", (key,))
                facts = labs.delegation_facts(entry, parsed_fields=parsed_fields, expression_hash=expression_hash)
                if facts:
                    scope, fields, request, anomalies = facts
                    flags = tuple(name in anomalies for name in _ANOMALIES)
                    group_only = (
                        labs._group_only_fields(entry["expression"])
                        if not ml.is_python_language(alpha_registry.entry_language(entry))
                        else set()
                    )
                    db.executemany(
                        "INSERT INTO registry_brief_labs "
                        "(key, field, region, universe, delay, request, "
                        "concentrated_weight, high_turnover, low_sub_universe, group_only) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?)",
                        ((key, field, *scope, request, *flags, int(field in group_only)) for field in fields),
                    )
                yield (key, entry.get("source"), _microseconds(moment) if moment else None,
                       bool(entry.get("metrics")) and not bool(normalize_checks(entry.get("checks"))),
                       first_offset, verdict, sharpe, entry.get("family"), entry.get("mechanism"))
        db.executemany("INSERT OR REPLACE INTO registry_brief_facts VALUES (?,?,?,?,?,?,?,?,?)", rows())

    index.update_projection("brief-v3", reset=reset, invalidate=invalidate, update=update)
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS registry_brief_labs_rollup AS
            WITH requests AS (
                SELECT region, universe, delay, field, request, max(concentrated_weight) AS weight,
                       max(high_turnover) AS turnover, max(low_sub_universe) AS sub_univ
                FROM registry_brief_labs GROUP BY region, universe, delay, field, request
            )
            SELECT region, universe, delay, field, count(*), sum(weight), sum(turnover), sum(sub_univ)
            FROM requests GROUP BY region, universe, delay, field HAVING count(*) >= 3
                AND (sum(weight) >= 2 OR sum(turnover) >= 2 OR sum(sub_univ) >= 2)
        """)


def summarize(index, cutoff, limit, *, research_dir=None):
    """Return exact current book payloads and bounded, train-only recent observations."""
    c_state = consultant_scope.load_consultant_state(research_dir)
    db = index.connection
    statuses = tuple(sorted(book_state.BOOK_STATUSES))
    book = index.payloads(db.execute(f"""
        WITH candidate_ids AS (
            SELECT DISTINCT alpha_id
            FROM registry_entries
            WHERE status IN (?,?) AND alpha_id IS NOT NULL AND alpha_id <> ''
        ),
        members AS (
            SELECT e.alpha_id, MIN(e.first_offset) AS original, MAX(e.first_offset) AS latest
            FROM candidate_ids AS c
            JOIN registry_entries AS e ON e.alpha_id = c.alpha_id
            GROUP BY e.alpha_id
        )
        SELECT {_PAYLOAD}
        FROM members
        JOIN registry_entries AS r ON r.alpha_id = members.alpha_id AND r.first_offset = members.latest
        WHERE r.status IN (?,?)
        ORDER BY members.original
    """, statuses + statuses))
    since = _microseconds(cutoff)
    recent = "FROM registry_brief_facts AS b WHERE b.observed >= ?"
    counts = db.execute(f"""
        SELECT COALESCE(NULLIF(b.verdict,''),'unlabeled'), count(*), count(b.sharpe)
        {recent} AND {_SOURCES} GROUP BY 1 ORDER BY MIN(b.first_offset)
    """, (since,)).fetchall()
    best = index.payloads(db.execute(f"""
        SELECT {_PAYLOAD} FROM (
            SELECT b.key,b.sharpe,b.first_offset {recent} AND {_SOURCES} AND b.sharpe IS NOT NULL
            ORDER BY b.sharpe DESC,b.first_offset LIMIT ?
        ) AS best JOIN registry_entries AS r USING (key)
        ORDER BY best.sharpe DESC,best.first_offset
    """, (since, limit)))
    setbacks = db.execute(f"SELECT count(*) {recent} AND {_SETBACKS}", (since,)).fetchone()[0]
    lessons = index.payloads(db.execute(f"""
        SELECT {_PAYLOAD} FROM (
            SELECT key,observed,first_offset FROM (
                SELECT b.key,b.observed,b.first_offset,row_number() OVER (
                    PARTITION BY b.family,COALESCE(NULLIF(b.mechanism,''),b.key),b.verdict
                    ORDER BY b.observed DESC,b.first_offset
                ) AS position {recent} AND {_SETBACKS}
            ) WHERE position=1 ORDER BY observed DESC,first_offset LIMIT ?
        ) AS lessons JOIN registry_entries AS r USING (key)
        ORDER BY lessons.observed DESC,lessons.first_offset
    """, (since, limit)))
    total, missing_checks = db.execute(
        "SELECT count(*), coalesce(sum(missing_checks),0) FROM registry_brief_facts"
    ).fetchone()
    return ({entry["alpha_id"]: entry for entry in book
             if not consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state)}, total, missing_checks,
            sum(count for _, count, _ in counts), {verdict: count for verdict, count, _ in counts},
            sum(count - scored for _, count, scored in counts), best, setbacks, lessons)


def delegation_rows(index):
    """Aggregate distinct request identities before applying the existing Labs policy."""
    rows = index.connection.execute("SELECT * FROM registry_brief_labs_rollup")
    return [((region, universe, delay), field, count,
             [f"{name}({value})" for name, value in zip(_ANOMALIES, counts, strict=True) if value >= 2])
            for region, universe, delay, field, count, *counts in rows]
