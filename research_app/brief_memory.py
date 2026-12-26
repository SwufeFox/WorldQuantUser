"""Evidence-backed failure, coverage and claim summaries for the workspace brief."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from datetime import datetime, UTC
from functools import lru_cache
from itertools import groupby
import json
from pathlib import Path
import re
import sqlite3

import alpha_registry
from check_evidence import summarize_checks
import fastexpr_ast
import machine_lib as ml

from . import ledger_probe, pp_budget
from .brief_ledger import _microseconds

MATURE_FAMILY = 20
SAMPLE_ARMS = 3
_ALPHA = re.compile(r"[A-Za-z0-9]{8}")
_UNATTEMPTED = {"QUEUED", "PENDING", "RUNNING", "SIMULATING"}
_PROJECTION = "brief-memory-v1"
_GROUPING_JSON = json.dumps(sorted(pp_budget.GROUPING_FIELDS))
_UNATTEMPTED_JSON = json.dumps(sorted(_UNATTEMPTED))


def _utc(value):
    """Interpret legacy naive ledger timestamps as UTC."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    try:
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    except (OverflowError, ValueError):
        return None


def _tables_exist(db, *names):
    placeholders = ",".join("?" for _ in names)
    count = db.execute(
        f"SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN ({placeholders})",
        names,
    ).fetchone()[0]
    return count == len(names)


def _projection_ready(db, *tables):
    if not _tables_exist(db, "registry_projection_cursors", *tables):
        return False
    source = db.execute("SELECT stamp FROM registry_source WHERE id=1").fetchone()
    if source is None:
        return False
    stamp = json.loads(source[0])
    size = stamp[2] if stamp else 0
    cursor = db.execute(
        "SELECT size FROM registry_projection_cursors WHERE name=?",
        (_PROJECTION,),
    ).fetchone()
    return cursor == (size,)


def _failure_rows(entries):
    for entry in entries:
        summary = summarize_checks(entry.get("checks"))
        if not summary["available"]:
            continue
        yield (entry.get("key"), entry.get("alpha_id"), entry.get("checks_observed_at"),
               set(summary["failed"]) - set(summary["errored"]), summary["errored"], None, None)


def _build_failure_result(observed, killed, errored, undated, counts, samples, limit):
    ranked = sorted(counts, key=lambda name: (-counts[name], name))
    return {
        "basis": "latest_structured_checks_per_ledger_key",
        "time_basis": "checks_observed_at_utc",
        "share_basis": "arms_with_checks",
        "arms_with_checks": observed, "arms_with_failures": killed,
        "fail_events": counts.total(), "arms_with_errors": errored,
        "undated_check_rows": undated, "distinct_checks": len(ranked),
        "killed_by": [
            {"check": name, "count": counts[name], "share": round(counts[name] / observed, 3),
             "samples": [item["alpha_id"] for item in samples[name] if "argv" in item],
             "evidence": samples[name]}
            for name in ranked[:max(0, limit)]
        ],
    }


def _build_failure_pointer(registry_path, key, alpha, recorded_at, offset, size):
    pointer = {"kind": "ledger_record", "path": str(registry_path),
               "key": key, "alpha_id": alpha, "checks_observed_at": recorded_at}
    if offset is not None:
        pointer.update(byte_offset=offset, byte_length=size)
    if isinstance(alpha, str) and alpha:
        pointer["argv"] = ["alpha", "get", alpha]
    return pointer


def _record_failure_sample(samples, counts, failures, registry_path, key, alpha, recorded_at, offset, size):
    for name in failures:
        counts[name] += 1
        if len(samples[name]) >= SAMPLE_ARMS:
            continue
        samples[name].append(_build_failure_pointer(registry_path, key, alpha, recorded_at, offset, size))


def _failure_summary(rows, registry_path, cutoff, until, limit):
    start, end = _utc(cutoff), _utc(until)
    if start is None or end is None:
        raise ValueError("funnel requires valid observation bounds")
    observed = killed = errored = undated = 0
    counts = Counter()
    samples = defaultdict(list)
    for key, alpha, recorded_at, failures, errors, offset, size in rows:
        moment = _utc(recorded_at)
        if moment is None:
            undated += 1
            continue
        if not start <= moment <= end:
            continue
        observed += 1
        killed += bool(failures)
        errored += bool(errors)
        _record_failure_sample(samples, counts, failures, registry_path, key, alpha, recorded_at, offset, size)
    return _build_failure_result(observed, killed, errored, undated, counts, samples, limit)


def _projected_failure_funnel(db, registry_path, cutoff, until, limit):
    start, end = _utc(cutoff), _utc(until)
    if start is None or end is None:
        raise ValueError("funnel requires valid observation bounds")
    start_us, end_us = _microseconds(start), _microseconds(end)
    undated = db.execute(
        "SELECT count(*) FROM registry_brief_checks WHERE observed_us IS NULL"
    ).fetchone()[0]
    observed = killed = errored = 0
    counts = Counter()
    sample_buckets = defaultdict(list)
    for first_offset, key, alpha, recorded_at, failed_json, has_error, offset, size in db.execute(
        "SELECT first_offset, key, alpha_id, checks_observed_at, failed_checks, has_error, line_offset, line_size "
        "FROM registry_brief_checks "
        "WHERE observed_us >= ? AND observed_us <= ?",
        (start_us, end_us),
    ):
        observed += 1
        if has_error:
            errored += 1
        if failed_json != "[]":
            failures = json.loads(failed_json)
            if failures:
                killed += 1
                pointer = None
                for name in failures:
                    counts[name] += 1
                    bucket = sample_buckets[name]
                    if len(bucket) < SAMPLE_ARMS:
                        if pointer is None:
                            pointer = _build_failure_pointer(registry_path, key, alpha, recorded_at, offset, size)
                        bucket.append((first_offset, pointer))
                        bucket.sort(key=lambda item: item[0])
                    elif first_offset < bucket[-1][0]:
                        if pointer is None:
                            pointer = _build_failure_pointer(registry_path, key, alpha, recorded_at, offset, size)
                        bucket[-1] = (first_offset, pointer)
                        bucket.sort(key=lambda item: item[0])
    samples = defaultdict(
        list,
        {name: [pointer for _, pointer in bucket] for name, bucket in sample_buckets.items()},
    )
    return _build_failure_result(observed, killed, errored, undated, counts, samples, limit)


def failure_funnel(registry_path, cutoff, limit=6, *, until=None, entries=None, index=None):
    """Count observed FAILs on the latest row per key, independently of ERRORs."""
    bound_until = until or datetime.now(UTC)
    if index is None:
        entries = alpha_registry.load_entries(registry_path) if entries is None else entries
        rows = _failure_rows(entries)
        return _failure_summary(rows, registry_path, cutoff, bound_until, limit)
    db = index.connection
    if _projection_ready(db, "registry_brief_checks"):
        return _projected_failure_funnel(db, registry_path, cutoff, bound_until, limit)

    def indexed_rows():
        for key, alpha, at, fail_json, unresolved_json, offset, size in db.execute("""
            SELECT key,alpha_id,checks_observed_at,failed_checks,unresolved_checks,line_offset,line_size
            FROM registry_entries WHERE check_count > 0 ORDER BY first_offset
        """):
            # The canonical ledger fold regenerates failing_checks from structured
            # checks when present. In the index, ERROR is both failed and unresolved.
            failed = set(json.loads(fail_json))
            errors = failed & set(json.loads(unresolved_json))
            yield key, alpha, at, failed - errors, errors, offset, size

    return _failure_summary(indexed_rows(), registry_path, cutoff, bound_until, limit)


@lru_cache(maxsize=4096)
def _parsed_fields(expression):
    try:
        return tuple(pp_budget.data_fields(fastexpr_ast.parse_program(expression)))
    except (fastexpr_ast.ParseError, RecursionError):
        return ()


def _prefix(field):
    return field.split("_", 1)[0].lower() if "_" in field else None


def _resolve_dataset(db, region, universe, delay, field):
    row = db.execute(
        "SELECT dataset FROM registry_probe_catalog_scope "
        "WHERE region=? AND universe=? AND delay=? AND field=?",
        (region, universe, delay, field),
    ).fetchone()
    if row is not None:
        return row[0] if row[0] is not None else "unknown"
    row = db.execute(
        "SELECT dataset FROM registry_probe_catalog_global WHERE field=?",
        (field,),
    ).fetchone()
    return row[0] if row is not None and row[0] is not None else "unknown"


def _create_coverage_rollup_tables(db):
    db.execute("""CREATE TABLE IF NOT EXISTS registry_brief_coverage_regions (
        region TEXT PRIMARY KEY,
        total_arms INTEGER NOT NULL,
        arms INTEGER NOT NULL,
        arms_with_dataset INTEGER NOT NULL,
        arms_with_unresolved INTEGER NOT NULL
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS registry_brief_coverage_cells (
        region TEXT NOT NULL,
        kind TEXT NOT NULL,
        family TEXT NOT NULL,
        arms INTEGER NOT NULL,
        sample_universe TEXT,
        sample_delay INTEGER,
        sample_field TEXT NOT NULL,
        PRIMARY KEY (region, kind, family)
    ) WITHOUT ROWID""")


def _rebuild_coverage_rollup(db):
    with db:
        db.execute("DELETE FROM registry_brief_coverage_arm_cells")
        db.execute("DROP TABLE IF EXISTS registry_brief_coverage_regions")
        db.execute("DROP TABLE IF EXISTS registry_brief_coverage_cells")
        _create_coverage_rollup_tables(db)
        db.execute(
            "UPDATE registry_brief_coverage_arms SET has_family=0, has_dataset=0, has_unresolved=1"
        )
        db.execute(f"""
            WITH resolved AS (
                SELECT p.key, f.field, {ledger_probe._DATASET} AS dataset
                FROM registry_brief_coverage_arms AS p
                JOIN registry_fields AS f
                    ON f.key = p.key AND p.has_skeleton = 1 AND f.field <> ''
                    AND f.field NOT IN (SELECT value FROM json_each(?))
                {ledger_probe._CATALOG_JOINS}
            ),
            arm_flags AS (
                SELECT key,
                       MAX(CASE WHEN dataset <> 'unknown' OR instr(field, '_') > 1 THEN 1 ELSE 0 END) AS has_family,
                       MAX(CASE WHEN dataset <> 'unknown' THEN 1 ELSE 0 END) AS has_dataset,
                       MAX(CASE WHEN dataset = 'unknown' THEN 1 ELSE 0 END) AS has_unknown
                FROM resolved
                GROUP BY key
            )
            UPDATE registry_brief_coverage_arms
            SET has_family = arm_flags.has_family,
                has_dataset = arm_flags.has_dataset,
                has_unresolved = CASE WHEN arm_flags.has_dataset = 0 OR arm_flags.has_unknown = 1 THEN 1 ELSE 0 END
            FROM arm_flags
            WHERE registry_brief_coverage_arms.key = arm_flags.key
        """, (_GROUPING_JSON,))
        db.execute(f"""
            WITH resolved AS (
                SELECT p.key, p.region, p.universe, p.delay, f.field,
                       {ledger_probe._DATASET} AS dataset
                FROM registry_brief_coverage_arms AS p
                JOIN registry_fields AS f
                    ON f.key = p.key AND p.has_skeleton = 1 AND f.field <> ''
                    AND f.field NOT IN (SELECT value FROM json_each(?))
                {ledger_probe._CATALOG_JOINS}
            ),
            classified AS (
                SELECT key, region, universe, delay, field,
                       CASE
                           WHEN dataset <> 'unknown' THEN 'dataset'
                           WHEN instr(field, '_') > 1 THEN 'field_prefix'
                       END AS kind,
                       CASE
                           WHEN dataset <> 'unknown' THEN dataset
                           WHEN instr(field, '_') > 1 THEN lower(substr(field, 1, instr(field, '_') - 1))
                       END AS family
                FROM resolved
            )
            INSERT INTO registry_brief_coverage_arm_cells (key, region, kind, family, universe, delay, field)
            SELECT key, region, kind, family, universe, delay, min(field)
            FROM classified
            WHERE kind IS NOT NULL
            GROUP BY key, kind, family
        """, (_GROUPING_JSON,))
        db.execute("""
            INSERT INTO registry_brief_coverage_regions
                (region, total_arms, arms, arms_with_dataset, arms_with_unresolved)
            SELECT region, count(*), sum(has_family), sum(has_dataset), sum(has_unresolved)
            FROM registry_brief_coverage_arms
            GROUP BY region
        """)
        db.execute("""
            WITH ranked AS (
                SELECT region, kind, family, universe, delay, field,
                       row_number() OVER (
                           PARTITION BY region, kind, family
                           ORDER BY COALESCE(universe, ''), COALESCE(delay, -1), field, key
                       ) AS rn,
                       count(*) OVER (PARTITION BY region, kind, family) AS arms
                FROM registry_brief_coverage_arm_cells
            )
            INSERT INTO registry_brief_coverage_cells
                (region, kind, family, arms, sample_universe, sample_delay, sample_field)
            SELECT region, kind, family, arms, universe, delay, field
            FROM ranked
            WHERE rn = 1
        """)


def _remove_arm_from_rollup(db, key, stale_samples):
    prev_arm = db.execute(
        "SELECT region, has_family, has_dataset, has_unresolved "
        "FROM registry_brief_coverage_arms WHERE key=?",
        (key,),
    ).fetchone()
    if prev_arm is None:
        return
    prev_region, prev_hf, prev_hd, prev_hu = prev_arm
    db.execute(
        "UPDATE registry_brief_coverage_regions "
        "SET total_arms = total_arms - 1, "
        "    arms = arms - ?, "
        "    arms_with_dataset = arms_with_dataset - ?, "
        "    arms_with_unresolved = arms_with_unresolved - ? "
        "WHERE region = ?",
        (prev_hf, prev_hd, prev_hu, prev_region),
    )
    db.execute("DELETE FROM registry_brief_coverage_regions WHERE region=? AND total_arms <= 0", (prev_region,))
    prev_cells = db.execute(
        "SELECT region, kind, family, universe, delay, field "
        "FROM registry_brief_coverage_arm_cells WHERE key=?",
        (key,),
    ).fetchall()
    if prev_cells:
        db.execute("DELETE FROM registry_brief_coverage_arm_cells WHERE key=?", (key,))
        for p_region, p_kind, p_family, p_univ, p_delay, p_field in prev_cells:
            cell_row = db.execute(
                "SELECT arms, sample_universe, sample_delay, sample_field "
                "FROM registry_brief_coverage_cells "
                "WHERE region=? AND kind=? AND family=?",
                (p_region, p_kind, p_family),
            ).fetchone()
            if cell_row is None:
                continue
            cur_arms, cur_univ, cur_delay, cur_field = cell_row
            if cur_arms <= 1:
                db.execute(
                    "DELETE FROM registry_brief_coverage_cells WHERE region=? AND kind=? AND family=?",
                    (p_region, p_kind, p_family),
                )
                stale_samples.discard((p_region, p_kind, p_family))
            else:
                db.execute(
                    "UPDATE registry_brief_coverage_cells SET arms = arms - 1 "
                    "WHERE region=? AND kind=? AND family=?",
                    (p_region, p_kind, p_family),
                )
                if (cur_univ, cur_delay, cur_field) == (p_univ, p_delay, p_field):
                    stale_samples.add((p_region, p_kind, p_family))
    db.execute("DELETE FROM registry_brief_coverage_arms WHERE key=?", (key,))


def _add_arm_to_rollup(db, key, region, universe, delay, has_skeleton):
    fields = (
        [
            field
            for (field,) in db.execute("SELECT field FROM registry_fields WHERE key=?", (key,))
            if field and field not in pp_budget.GROUPING_FIELDS
        ]
        if has_skeleton
        else []
    )
    new_cells = {}
    has_dataset = has_unknown = False
    for field in fields:
        dataset = _resolve_dataset(db, region, universe, delay, field)
        if dataset != "unknown":
            family = ("dataset", dataset)
            has_dataset = True
        else:
            prefix = _prefix(field)
            family = ("field_prefix", prefix) if prefix else None
            has_unknown = True
        if family is not None:
            current = new_cells.get(family)
            if current is None or field < current:
                new_cells[family] = field
    has_family = int(bool(new_cells))
    has_ds = int(has_dataset)
    has_unres = int(not has_dataset or has_unknown)
    db.execute(
        "INSERT INTO registry_brief_coverage_arms "
        "(key, region, universe, delay, has_skeleton, has_family, has_dataset, has_unresolved) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (key, region, universe, delay, has_skeleton, has_family, has_ds, has_unres),
    )
    db.execute(
        "INSERT INTO registry_brief_coverage_regions "
        "(region, total_arms, arms, arms_with_dataset, arms_with_unresolved) "
        "VALUES (?, 1, ?, ?, ?) "
        "ON CONFLICT(region) DO UPDATE SET "
        "total_arms = total_arms + 1, "
        "arms = arms + excluded.arms, "
        "arms_with_dataset = arms_with_dataset + excluded.arms_with_dataset, "
        "arms_with_unresolved = arms_with_unresolved + excluded.arms_with_unresolved",
        (region, has_family, has_ds, has_unres),
    )
    for (kind, ident), min_field in new_cells.items():
        db.execute(
            "INSERT INTO registry_brief_coverage_arm_cells "
            "(key, region, kind, family, universe, delay, field) "
            "VALUES (?,?,?,?,?,?,?)",
            (key, region, kind, ident, universe, delay, min_field),
        )
        existing = db.execute(
            "SELECT sample_universe, sample_delay, sample_field "
            "FROM registry_brief_coverage_cells "
            "WHERE region=? AND kind=? AND family=?",
            (region, kind, ident),
        ).fetchone()
        if existing is None:
            db.execute(
                "INSERT INTO registry_brief_coverage_cells "
                "(region, kind, family, arms, sample_universe, sample_delay, sample_field) "
                "VALUES (?,?,?,1,?,?,?)",
                (region, kind, ident, universe, delay, min_field),
            )
        else:
            cur_univ, cur_delay, cur_field = existing
            if _sample_order((region, universe, delay, min_field)) < _sample_order(
                (region, cur_univ, cur_delay, cur_field)
            ):
                db.execute(
                    "UPDATE registry_brief_coverage_cells "
                    "SET arms = arms + 1, sample_universe=?, sample_delay=?, sample_field=? "
                    "WHERE region=? AND kind=? AND family=?",
                    (universe, delay, min_field, region, kind, ident),
                )
            else:
                db.execute(
                    "UPDATE registry_brief_coverage_cells SET arms = arms + 1 "
                    "WHERE region=? AND kind=? AND family=?",
                    (region, kind, ident),
                )


def _check_projection_tuple(
    key, first_offset, line_offset, line_size, alpha_id,
    checks_observed_at, fail_json, unresolved_json,
):
    moment = _utc(checks_observed_at)
    observed_us = _microseconds(moment) if moment is not None else None
    failed = set(json.loads(fail_json))
    errors = failed & set(json.loads(unresolved_json))
    pure_failed = json.dumps(sorted(failed - errors), separators=(",", ":"))
    return (
        key, first_offset, line_offset, line_size, alpha_id,
        checks_observed_at, observed_us, pure_failed, int(bool(errors)),
    )


def prepare(index):
    """Maintain SQLite-native incremental check and coverage projections plus the offline catalog."""
    db = index.connection
    ledger_probe._catalog(db)
    db.execute("""CREATE TABLE IF NOT EXISTS registry_brief_checks (
        key TEXT PRIMARY KEY,
        first_offset INTEGER NOT NULL,
        line_offset INTEGER NOT NULL,
        line_size INTEGER NOT NULL,
        alpha_id TEXT,
        checks_observed_at TEXT,
        observed_us INTEGER,
        failed_checks TEXT NOT NULL,
        has_error INTEGER NOT NULL
    ) WITHOUT ROWID""")
    db.execute("""CREATE INDEX IF NOT EXISTS registry_brief_checks_observed
                  ON registry_brief_checks (observed_us)""")
    db.execute("""CREATE TABLE IF NOT EXISTS registry_brief_coverage_arms (
        key TEXT PRIMARY KEY,
        region TEXT NOT NULL,
        universe TEXT,
        delay INTEGER,
        has_skeleton INTEGER NOT NULL,
        has_family INTEGER NOT NULL DEFAULT 0,
        has_dataset INTEGER NOT NULL DEFAULT 0,
        has_unresolved INTEGER NOT NULL DEFAULT 0
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS registry_brief_coverage_arm_cells (
        key TEXT NOT NULL,
        region TEXT NOT NULL,
        kind TEXT NOT NULL,
        family TEXT NOT NULL,
        universe TEXT,
        delay INTEGER,
        field TEXT NOT NULL,
        PRIMARY KEY (key, kind, family)
    ) WITHOUT ROWID""")
    db.execute("""CREATE INDEX IF NOT EXISTS registry_brief_coverage_arm_cells_sample
                  ON registry_brief_coverage_arm_cells (
                      region, kind, family,
                      COALESCE(universe, ''), COALESCE(delay, -1), field, key
                  )""")

    source_row = db.execute("SELECT stamp FROM registry_source WHERE id=1").fetchone()
    stamp = json.loads(source_row[0]) if source_row else None
    size = stamp[2] if stamp else 0

    with db:
        db.execute("CREATE TABLE IF NOT EXISTS registry_projection_cursors "
                   "(name TEXT PRIMARY KEY, size INTEGER NOT NULL)")
        previous = db.execute(
            "SELECT size FROM registry_projection_cursors WHERE name=?",
            (_PROJECTION,),
        ).fetchone()
        if previous != (size,):
            db.execute("CREATE INDEX IF NOT EXISTS registry_latest_offset "
                       "ON registry_entries (line_offset)")
            if previous is None or previous[0] > size:
                db.execute("DELETE FROM registry_brief_checks")
                db.execute("DELETE FROM registry_brief_coverage_arms")
                db.execute("DELETE FROM registry_brief_coverage_arm_cells")
                db.execute("DROP TABLE IF EXISTS registry_brief_coverage_regions")
                db.execute("DROP TABLE IF EXISTS registry_brief_coverage_cells")
                check_rows = [
                    _check_projection_tuple(*row)
                    for row in db.execute(
                        "SELECT key, first_offset, line_offset, line_size, alpha_id, "
                        "       checks_observed_at, failed_checks, unresolved_checks "
                        "FROM registry_entries WHERE check_count > 0"
                    )
                ]
                if check_rows:
                    db.executemany(
                        "INSERT INTO registry_brief_checks VALUES (?,?,?,?,?,?,?,?,?)",
                        check_rows,
                    )
                db.execute(
                    "INSERT INTO registry_brief_coverage_arms "
                    "(key, region, universe, delay, has_skeleton, has_family, has_dataset, has_unresolved) "
                    "SELECT key, region, universe, delay, "
                    "       CASE WHEN structural_skeleton IS NOT NULL THEN 1 ELSE 0 END, "
                    "       0, 0, 0 "
                    "FROM registry_entries "
                    "WHERE region IS NOT NULL AND COALESCE(status, '') NOT IN (SELECT value FROM json_each(?))",
                    (_UNATTEMPTED_JSON,),
                )
            else:
                rollup_ready = _tables_exist(
                    db, "registry_brief_coverage_regions", "registry_brief_coverage_cells"
                )
                stale_samples = set()
                changed_rows = db.execute(
                    "SELECT key, first_offset, line_offset, line_size, alpha_id, "
                    "       checks_observed_at, check_count, failed_checks, unresolved_checks, "
                    "       region, universe, delay, status, structural_skeleton "
                    "FROM registry_entries WHERE line_offset >= ? ORDER BY line_offset",
                    (previous[0],),
                ).fetchall()
                for (
                    key, first_offset, line_offset, line_size, alpha_id,
                    checks_observed_at, check_count, fail_json, unresolved_json,
                    region, universe, delay, status, structural_skeleton,
                ) in changed_rows:
                    if check_count and check_count > 0:
                        db.execute(
                            "INSERT OR REPLACE INTO registry_brief_checks VALUES (?,?,?,?,?,?,?,?,?)",
                            _check_projection_tuple(
                                key, first_offset, line_offset, line_size, alpha_id,
                                checks_observed_at, fail_json, unresolved_json,
                            ),
                        )
                    else:
                        db.execute("DELETE FROM registry_brief_checks WHERE key=?", (key,))

                    qualifies = region is not None and (status or "") not in _UNATTEMPTED
                    has_skeleton = int(structural_skeleton is not None)
                    if rollup_ready:
                        _remove_arm_from_rollup(db, key, stale_samples)
                        if qualifies:
                            _add_arm_to_rollup(db, key, region, universe, delay, has_skeleton)
                    elif qualifies:
                        db.execute(
                            "INSERT OR REPLACE INTO registry_brief_coverage_arms "
                            "(key, region, universe, delay, has_skeleton, has_family, has_dataset, has_unresolved) "
                            "VALUES (?,?,?,?,?,0,0,0)",
                            (key, region, universe, delay, has_skeleton),
                        )
                    else:
                        db.execute("DELETE FROM registry_brief_coverage_arms WHERE key=?", (key,))

                for s_region, s_kind, s_family in stale_samples:
                    best = db.execute(
                        "SELECT universe, delay, field FROM registry_brief_coverage_arm_cells "
                        "WHERE region=? AND kind=? AND family=? "
                        "ORDER BY COALESCE(universe, ''), COALESCE(delay, -1), field, key LIMIT 1",
                        (s_region, s_kind, s_family),
                    ).fetchone()
                    if best is not None:
                        db.execute(
                            "UPDATE registry_brief_coverage_cells "
                            "SET sample_universe=?, sample_delay=?, sample_field=? "
                            "WHERE region=? AND kind=? AND family=?",
                            (*best, s_region, s_kind, s_family),
                        )

            db.execute(
                "INSERT OR REPLACE INTO registry_projection_cursors VALUES (?, ?)",
                (_PROJECTION, size),
            )

    if not _tables_exist(db, "registry_brief_coverage_regions", "registry_brief_coverage_cells"):
        _rebuild_coverage_rollup(db)


def _fallback_coverage_rows(entries, db):
    query = f"""
        SELECT {ledger_probe._DATASET}
        FROM (SELECT ? AS region, ? AS universe, ? AS delay) AS p
        CROSS JOIN (SELECT ? AS field) AS f
        {ledger_probe._CATALOG_JOINS}
    """

    @lru_cache(maxsize=16384)
    def dataset(region, universe, delay, field):
        return db.execute(query, (region, universe, delay, field)).fetchone()[0]

    for entry in entries:
        settings = entry.get("settings")
        expression = entry.get("expression")
        if not isinstance(settings, dict) or not ledger_probe._name(settings.get("region")):
            continue
        if str(entry.get("status") or "").upper() in _UNATTEMPTED:
            continue
        scope = (ledger_probe._name(settings.get("region")), ledger_probe._name(settings.get("universe")),
                 ledger_probe._integer(settings.get("delay")))
        fields = (() if ml.is_python_language(alpha_registry.entry_language(entry))
                  or not isinstance(expression, str) else _parsed_fields(expression))
        for field in fields or (None,):
            yield entry["key"], *scope, field, dataset(*scope, field) if field else "unknown"


def _format_coverage(by_region, cells, totals, samples, family_examples,
                     arms, mapped, unmapped, catalog_regions, limit, thin):
    regions = sorted(by_region)
    mature = {family for family, count in totals.items() if count >= MATURE_FAMILY}

    def cell(region, family, count):
        kind, ident = family
        origin, universe, delay, field = samples.get((region, family), family_examples[family])
        result = {"region": region, "family": ident, "dataset": ident if kind == "dataset" else None,
                  "attribution": kind, "arms": count, "sample_field": field,
                  "sample_scope": {"region": origin, "universe": universe, "delay": delay},
                  "evidence": {"kind": "catalog_field", "ref": field, "argv": ["catalog", "field", field]}}
        result["target_catalog"] = ("listed" if kind == "dataset" and (region, ident) in catalog_regions
                                    else "unverified")
        return result

    crowded = sorted(cells, key=lambda key: (-cells[key], key))
    limit = max(0, limit)
    thin_cells = []
    for family in sorted(mature, key=lambda f: (-totals[f], f)):
        for region in sorted(regions, key=lambda r: (cells[(r, family)], r)):
            count = cells[(region, family)]
            if count < thin and len(thin_cells) < limit:
                thin_cells.append({**cell(region, family, count), "family_total": totals[family]})
        if len(thin_cells) >= limit:
            break
    return {"arms": arms, "regions": regions, "families": sorted({name for _, name in totals}),
            "arms_with_dataset": mapped, "arms_with_unresolved_fields": unmapped,
            "cells_known": len(cells),
            "cells_tried": sum(count >= thin and family in mature
                               for (_, family), count in cells.items()),
            "cells_possible": len(regions) * len(mature),
            "most_crowded": [{**cell(region, family, cells[region, family]),
                              "share": round(cells[region, family] / arms, 3)}
                             for region, family in crowded[:limit]],
            "by_region": dict(sorted(by_region.items(), key=lambda item: (-item[1], item[0]))),
            "thin": thin_cells}


def _coverage_summary(rows, catalog_regions, limit, thin):
    by_region, cells, totals = Counter(), Counter(), Counter()
    samples, family_examples = {}, {}
    arms = mapped = unmapped = 0
    for _, group in groupby(rows, key=lambda row: row[0]):
        seen = set()
        has_unknown = has_dataset = False
        for _, region, universe, delay, field, dataset in group:
            if (not field or field in pp_budget.GROUPING_FIELDS):
                continue
            if dataset != "unknown":
                family = ("dataset", dataset)
                has_dataset = True
            else:
                prefix = _prefix(field)
                family = ("field_prefix", prefix) if prefix else None
                has_unknown = True
            if family is None:
                continue
            key = (region, family)
            example = (region, universe, delay, field)
            samples[key] = min(samples.get(key, example), example, key=_sample_order)
            family_examples[family] = min(family_examples.get(family, example), example, key=_sample_order)
            if family not in seen:
                seen.add(family)
                cells[key] += 1
                totals[family] += 1
        by_region.setdefault(region, 0)
        if seen:
            arms += 1
            by_region[region] += 1
        mapped += has_dataset
        unmapped += not has_dataset or has_unknown
    return _format_coverage(
        by_region, cells, totals, samples, family_examples,
        arms, mapped, unmapped, catalog_regions, limit, thin,
    )


def _sample_order(example):
    region, universe, delay, field = example
    return region, universe or "", -1 if delay is None else delay, field


def _projected_coverage(db, limit, thin):
    by_region, cells, totals = Counter(), Counter(), Counter()
    samples, family_examples = {}, {}
    arms = mapped = unmapped = 0
    for region, region_arms, region_mapped, region_unmapped in db.execute(
        "SELECT region, arms, arms_with_dataset, arms_with_unresolved "
        "FROM registry_brief_coverage_regions"
    ):
        by_region[region] = region_arms
        arms += region_arms
        mapped += region_mapped
        unmapped += region_unmapped
    for region, kind, ident, count, universe, delay, field in db.execute(
        "SELECT region, kind, family, arms, sample_universe, sample_delay, sample_field "
        "FROM registry_brief_coverage_cells"
    ):
        family = (kind, ident)
        cells[(region, family)] = count
        totals[family] += count
        example = (region, universe, delay, field)
        samples[(region, family)] = example
        family_examples[family] = min(family_examples.get(family, example), example, key=_sample_order)
    listed = set(db.execute("SELECT DISTINCT region, dataset FROM registry_probe_catalog WHERE region<>''"))
    return _format_coverage(
        by_region, cells, totals, samples, family_examples,
        arms, mapped, unmapped, listed, limit, thin,
    )


def coverage(registry_path, limit=8, thin=3, *, entries=None, index=None):
    """Count each ledger key once per dataset or unresolved field prefix per region."""
    def summarize(db, rows):
        listed = set(db.execute("SELECT DISTINCT region,dataset FROM registry_probe_catalog WHERE region<>''"))
        return _coverage_summary(rows, listed, limit, thin)

    if index is None:
        entries = alpha_registry.load_entries(registry_path) if entries is None else entries
        db = sqlite3.connect(":memory:")
        try:
            ledger_probe._catalog(db)
            return summarize(db, _fallback_coverage_rows(entries, db))
        finally:
            db.close()
    db = index.connection
    if _projection_ready(
        db,
        "registry_brief_coverage_regions",
        "registry_brief_coverage_cells",
        "registry_probe_catalog",
    ):
        return _projected_coverage(db, limit, thin)
    if _tables_exist(db, "registry_probe_catalog", "registry_probe_catalog_scope", "registry_probe_catalog_global"):
        return summarize(db, db.execute(f"""
            SELECT p.key,p.region,p.universe,p.delay,f.field,{ledger_probe._DATASET}
            FROM registry_entries AS p
            LEFT JOIN registry_fields AS f ON f.key=p.key AND p.structural_skeleton IS NOT NULL AND f.field NOT IN (
                SELECT value FROM json_each(?)
            )
            {ledger_probe._CATALOG_JOINS}
            WHERE p.region IS NOT NULL AND COALESCE(p.status,'') NOT IN (
                SELECT value FROM json_each(?)
            )
            ORDER BY p.key,f.field
        """, (_GROUPING_JSON, _UNATTEMPTED_JSON)))
    mem_db = sqlite3.connect(":memory:")
    try:
        ledger_probe._catalog(mem_db)
        query = f"""
            SELECT {ledger_probe._DATASET}
            FROM (SELECT ? AS region, ? AS universe, ? AS delay) AS p
            CROSS JOIN (SELECT ? AS field) AS f
            {ledger_probe._CATALOG_JOINS}
        """

        @lru_cache(maxsize=16384)
        def dataset(region, universe, delay, field):
            return mem_db.execute(query, (region, universe, delay, field)).fetchone()[0]

        def unprepared_rows():
            for key, region, universe, delay, field in db.execute("""
                SELECT p.key,p.region,p.universe,p.delay,f.field
                FROM registry_entries AS p
                LEFT JOIN registry_fields AS f ON f.key=p.key AND p.structural_skeleton IS NOT NULL AND f.field NOT IN (
                    SELECT value FROM json_each(?)
                )
                WHERE p.region IS NOT NULL AND COALESCE(p.status,'') NOT IN (
                    SELECT value FROM json_each(?)
                )
                ORDER BY p.key,f.field
            """, (_GROUPING_JSON, _UNATTEMPTED_JSON)):
                yield key, region, universe, delay, field, dataset(region, universe, delay, field) if field else "unknown"

        return summarize(mem_db, unprepared_rows())
    finally:
        mem_db.close()


def _evidence(value, root):
    if isinstance(value, str):
        if value.startswith("alpha "):
            kind, ref = "alpha", value.removeprefix("alpha ").strip()
        elif value.startswith("reports/"):
            kind, ref = "report", value
        else:
            kind, ref = None, value
    elif isinstance(value, dict):
        kind, ref = value.get("kind"), value.get("ref")
    else:
        kind, ref = None, value
    if kind == "alpha" and isinstance(ref, str) and _ALPHA.fullmatch(ref):
        return {"kind": "alpha", "ref": ref, "argv": ["alpha", "get", ref]}
    if (kind == "pnl_pair" and isinstance(ref, list) and len(ref) == 2
            and all(isinstance(alpha, str) and _ALPHA.fullmatch(alpha) for alpha in ref)
            and ref[0] != ref[1]):
        return {"kind": "pnl_pair", "ref": ref, "argv": ["alpha", "corr", *ref]}
    if kind == "report" and isinstance(ref, str) and ref.startswith("reports/"):
        try:
            path = (root / ref).resolve()
            report_root = (root / "reports").resolve()
            if path.is_relative_to(report_root):
                return {"kind": "report", "ref": ref, "path": str(path),
                        "state": "available" if path.is_file() else "missing"}
        except (OSError, RuntimeError, ValueError):
            pass
    return {"kind": "unknown", "ref": ref}


def _claim_items(raw, root):
    values = raw if isinstance(raw, list) else [] if raw is None else [raw]
    return [_evidence(value, root) for value in values]


def claims(research_dir, limit=5, *, alpha=None):
    """Read brief claims in reverse append order with validated evidence and line pointers."""
    root = Path(research_dir)
    path = root / "claims.jsonl"
    recent = deque(maxlen=max(0, limit))
    selected = deque(maxlen=max(0, limit))
    counts = Counter()
    matches = invalid = 0
    result = {"path": str(path), "exists": True, "counts": counts,
              "recent": [], "invalid_rows": 0}
    if alpha:
        result["alpha_focus"] = {"alpha_id": alpha, "count": 0, "items": []}
    try:
        handle = path.open("rb")
    except FileNotFoundError:
        result["exists"] = False
        return result
    except OSError:
        result["error"] = "unreadable"
        return result
    with handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                invalid += 1
                continue
            if not isinstance(row, dict) or not isinstance(row.get("claim"), str) or not row["claim"].strip():
                invalid += 1
                continue
            verdict = row.get("verdict")
            row["verdict"] = (verdict.strip().lower() if isinstance(verdict, str) else "") or "open"
            counts[row["verdict"]] += 1
            recent.append((line_number, row))
            if alpha:
                for pointer in _claim_items(row.get("evidence"), root):
                    if ((pointer["kind"] == "alpha" and pointer["ref"] == alpha)
                            or (pointer["kind"] == "pnl_pair" and alpha in pointer["ref"])):
                        selected.append((line_number, row))
                        matches += 1
                        break

    def render(items):
        return [{**{key: row.get(key) for key in ("claim", "verdict", "evidence", "date", "topic")},
                 "line": line, "evidence_links": _claim_items(row.get("evidence"), root)}
                for line, row in reversed(items)]

    result.update(recent=render(recent), invalid_rows=invalid)
    if alpha:
        result["alpha_focus"] = {"alpha_id": alpha, "count": matches, "items": render(selected)}
    return result
