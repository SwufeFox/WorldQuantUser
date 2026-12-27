"""Query which research shells the local ledger and scoped field catalog cover."""

from datetime import timedelta
from functools import lru_cache
import json
import re

import alpha_registry
import fastexpr_ast
import machine_lib as ml
import registry_index
import semantic_identity

from .brief_ledger import _EPOCH, _microseconds, recorded_moment
from .runtime import CliError, protect_output

_ATTEMPT_STATUSES = alpha_registry.FINISHED_STATUSES | {
    "ACTIVE", "SUBMITTED", "UNSUBMITTED", "ERROR", "FAIL", "FAILED",
}
_IDENTITY = """CASE WHEN p.region IS NOT NULL AND p.universe IS NOT NULL AND p.delay IS NOT NULL
    AND p.decay IS NOT NULL AND p.neutralization IS NOT NULL AND p.fingerprint IS NOT NULL
    THEN json_array(p.region,p.universe,p.delay,p.decay,p.neutralization,p.fingerprint) END"""
_DATASET = "COALESCE(CASE WHEN scoped.field IS NULL THEN global.dataset ELSE scoped.dataset END,'unknown')"
_CATALOG_JOINS = """
    LEFT JOIN registry_probe_catalog_scope AS scoped
    ON (scoped.region,scoped.universe,scoped.delay,scoped.field)=(p.region,p.universe,p.delay,f.field)
    LEFT JOIN registry_probe_catalog_global AS global ON global.field=f.field
"""
_COVERAGE_QUERY = f"""
    WITH attempts AS (
        SELECT p.region,p.universe,p.delay,count(f.field) AS fields,
               sum(CASE WHEN {_DATASET}<>'unknown' THEN 1 ELSE 0 END) AS mapped
        FROM registry_probe_attempts AS p LEFT JOIN registry_fields AS f
            ON p.key=f.key AND p.fingerprint IS NOT NULL
        {_CATALOG_JOINS} WHERE {{where}} GROUP BY p.key
    )
    SELECT region,universe,delay,count(*) AS tries,sum(fields>0) AS identified,
           sum(fields>0 AND fields=mapped) AS resolved,sum(fields) AS fields,
           sum(mapped) AS mapped FROM attempts GROUP BY region,universe,delay
"""


def _name(value):
    return (value.strip().upper() or None) if isinstance(value, str) else None


def _integer(value):
    return value if type(value) is int and 0 <= value < 2**63 else None


@lru_cache(maxsize=4096)
def _fingerprint(expression, neutralization):
    try:
        return semantic_identity.fingerprint(expression, neutralization=neutralization)
    except (fastexpr_ast.ParseError, ValueError, RecursionError):
        return None


def _observations(index):
    db = index.connection
    db.execute("""CREATE TABLE IF NOT EXISTS registry_probe_attempts (
        key TEXT PRIMARY KEY, region TEXT, universe TEXT, delay INTEGER, decay INTEGER,
        neutralization TEXT, fingerprint TEXT, observed INTEGER
    ) WITHOUT ROWID""")
    db.execute("""CREATE INDEX IF NOT EXISTS registry_probe_scope
                  ON registry_probe_attempts(region,universe,delay,decay,neutralization)""")
    db.execute("CREATE TABLE IF NOT EXISTS registry_probe_dirty_scopes (scope TEXT PRIMARY KEY) WITHOUT ROWID")

    def reset():
        db.execute("DELETE FROM registry_probe_attempts")
        db.execute("DROP TABLE IF EXISTS registry_probe_coverage")

    def update(entries):
        dirty = set()
        for entry, *_ in entries:
            key = entry["key"]
            previous = db.execute("SELECT region,universe,delay FROM registry_probe_attempts WHERE key=?",
                                  (key,)).fetchone()
            if previous is not None:
                dirty.add(previous)
            if _name(entry.get("status")) not in _ATTEMPT_STATUSES or entry.get("metrics_pending"):
                db.execute("DELETE FROM registry_probe_attempts WHERE key=?", (key,))
                continue
            try:
                settings = ml.normalize_setting_keys(entry.get("settings") or {})
            except (TypeError, ValueError):
                settings = {}
            region, universe, neutralization = (_name(settings.get(name)) for name in
                                                ("region", "universe", "neutralization"))
            delay, decay = (_integer(settings.get(name)) for name in ("delay", "decay"))
            dirty.add((region, universe, delay))
            expr = entry.get("expression")
            identity = (_fingerprint(expr, neutralization) if isinstance(expr, str) and expr
                        and not ml.is_python_language(alpha_registry.entry_language(entry)) else None)
            when = recorded_moment(entry)
            db.execute("INSERT OR REPLACE INTO registry_probe_attempts VALUES (?,?,?,?,?,?,?,?)",
                       (key, region, universe, delay, decay, neutralization, identity,
                        _microseconds(when) if when else None))
        db.executemany("INSERT OR IGNORE INTO registry_probe_dirty_scopes VALUES (?)",
                       ((json.dumps(scope),) for scope in dirty))

    index.update_projection("probe-v1", reset=reset, update=update)


def _stamp(path):
    try:
        item = path.stat()
    except OSError:
        return None
    return [item.st_mtime_ns, item.st_size, item.st_ctime_ns]


def _catalog(db):
    db.execute("""CREATE TABLE IF NOT EXISTS registry_probe_catalog_files (
        file TEXT PRIMARY KEY, stamp TEXT NOT NULL
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS registry_probe_catalog (
        file TEXT, field TEXT, dataset TEXT, region TEXT, universe TEXT, delay INTEGER,
        PRIMARY KEY (file,field,dataset,region,universe,delay)
    ) WITHOUT ROWID""")
    db.execute("""CREATE INDEX IF NOT EXISTS registry_probe_dataset
                  ON registry_probe_catalog(dataset,region,universe,delay,field)""")
    db.execute("""CREATE TABLE IF NOT EXISTS registry_probe_catalog_scope (
        region TEXT, universe TEXT, delay INTEGER, field TEXT, dataset TEXT,
        PRIMARY KEY (region,universe,delay,field)
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS registry_probe_catalog_global (
        field TEXT PRIMARY KEY, dataset TEXT
    ) WITHOUT ROWID""")
    db.execute("""CREATE TABLE IF NOT EXISTS registry_probe_catalog_listed (
        region TEXT, dataset TEXT,
        PRIMARY KEY (region, dataset)
    ) WITHOUT ROWID""")

    old = dict(db.execute("SELECT file, stamp FROM registry_probe_catalog_files"))
    inventory = {str(path): (path, json.dumps([_stamp(path.with_suffix(suffix))
                                               for suffix in (".parquet", ".json")]))
                 for path, _ in ml.catalog_field_cache_paths()}
    removed = old.keys() - inventory.keys()
    changed = {file: path for file, (path, stamp) in inventory.items() if old.get(file) != stamp}
    listed_empty = (
        bool(old)
        and db.execute("SELECT 1 FROM registry_probe_catalog_listed LIMIT 1").fetchone() is None
        and db.execute("SELECT 1 FROM registry_probe_catalog WHERE region<>'' LIMIT 1").fetchone() is not None
    )
    if not removed and not changed:
        if listed_empty:
            with db:
                db.execute("""INSERT OR IGNORE INTO registry_probe_catalog_listed
                    SELECT DISTINCT region, dataset FROM registry_probe_catalog WHERE region<>''""")
        return

    with db:
        db.execute("DROP TABLE IF EXISTS registry_probe_coverage")
        db.execute("DROP TABLE IF EXISTS registry_brief_coverage_regions")
        db.execute("DROP TABLE IF EXISTS registry_brief_coverage_cells")
        for file in removed | changed.keys():
            db.execute("DELETE FROM registry_probe_catalog WHERE file=?", (file,))
            db.execute("DELETE FROM registry_probe_catalog_files WHERE file=?", (file,))
        for file, path in changed.items():
            payload, _ = ml.read_cached_field_snapshot(path)
            db.execute("INSERT INTO registry_probe_catalog_files VALUES (?,?)", (file, inventory[file][1]))
            if not isinstance(payload, list):
                continue
            for row in payload:
                if not isinstance(row, dict):
                    continue
                field, dataset = row.get("id"), row.get("dataset")
                dataset = dataset.get("id") if isinstance(dataset, dict) else dataset
                if isinstance(field, str) and field and isinstance(dataset, str) and dataset:
                    delay = _integer(row.get("delay"))
                    db.execute("INSERT OR IGNORE INTO registry_probe_catalog VALUES (?,?,?,?,?,?)",
                               (file, field, dataset, _name(row.get("region")) or "",
                                _name(row.get("universe")) or "", delay if delay is not None else -1))
        db.execute("DELETE FROM registry_probe_catalog_scope")
        db.execute("""INSERT INTO registry_probe_catalog_scope
            SELECT region, universe, delay, field, CASE WHEN min(dataset)=max(dataset) THEN min(dataset) END
            FROM registry_probe_catalog WHERE region<>'' AND universe<>'' AND delay>=0
            GROUP BY region,universe,delay,field""")
        db.execute("DELETE FROM registry_probe_catalog_global")
        db.execute("""INSERT INTO registry_probe_catalog_global
            SELECT field, CASE WHEN min(dataset)=max(dataset) THEN min(dataset) END
            FROM registry_probe_catalog GROUP BY field""")
        db.execute("DELETE FROM registry_probe_catalog_listed")
        db.execute("""INSERT OR IGNORE INTO registry_probe_catalog_listed
            SELECT DISTINCT region, dataset FROM registry_probe_catalog WHERE region<>''""")


def _prepare(index):
    _observations(index)
    _catalog(index.connection)
    db = index.connection
    exists = db.execute("SELECT 1 FROM sqlite_master WHERE name='registry_probe_coverage'").fetchone()
    dirty = db.execute("SELECT scope FROM registry_probe_dirty_scopes").fetchall()
    if exists and not dirty:
        return
    with db:
        if not exists:
            db.execute("CREATE TABLE registry_probe_coverage AS " + _COVERAGE_QUERY.format(where="true"))
        else:
            scoped = _COVERAGE_QUERY.format(where="p.region IS ? AND p.universe IS ? AND p.delay IS ?")
            for value, in dirty:
                scope = json.loads(value)
                db.execute("DELETE FROM registry_probe_coverage WHERE region IS ? AND universe IS ? AND delay IS ?", scope)
                db.execute("INSERT INTO registry_probe_coverage " + scoped, scope)
        db.execute("DELETE FROM registry_probe_dirty_scopes")


def _scope(text):
    if text is None:
        return None
    match = re.fullmatch(r"([^/\s]+)/([^/\s]+)/d(\d{1,18})", text.strip(), re.IGNORECASE)
    if match is None:
        raise CliError("INVALID_INPUT", "invalid --scope", "use REGION/UNIVERSE/dN, e.g. HKG/TOP800/d1")
    region, universe, delay = match.groups()
    return region.upper(), universe.upper(), int(delay)


def _scope_conditions(scope, alias):
    return ((f" AND ({alias}.region,{alias}.universe,{alias}.delay)=(?,?,?)", scope)
            if scope is not None else ("", ()))


def _scope_fields(region, universe, delay):
    return {"scope": f"{region or 'unknown'}/{universe or 'unknown'}/"
                     f"{'d' + str(delay) if delay is not None else 'unknown'}",
            "region": region or "unknown", "universe": universe or "unknown",
            "delay": delay if delay is not None else "unknown"}


def _shell(key, field, counts):
    region, universe, delay, decay, neutralization, dataset = key
    dimensions = _scope_fields(region, universe, delay)
    dimensions.update(decay=decay if decay is not None else "unknown",
                      neutralization=neutralization or "unknown", dataset=dataset, field=field)
    identifier = "|".join(str(dimensions[name]) for name in
                          ("region", "universe", "delay", "decay", "neutralization", "dataset", "field"))
    return {"key": identifier, **dimensions, **counts}


def _counts(db, source, params, dimensions=()):
    columns = ", ".join(dimensions)
    prefix = f"{columns}, " if columns else ""
    group = f" GROUP BY {columns} ORDER BY {columns}" if columns else ""
    facts = db.execute(f"""
        SELECT {prefix}count(*), count(DISTINCT {_IDENTITY}), count({_IDENTITY}),
               max(r.train_sharpe), max(p.observed)
        {source}{group}
    """, params)
    results = {}
    for *key, tried, identities, identified, best, newest in facts:
        results[tuple(key)] = {
            "attempts": tried, "distinct_semantic_identities": identities,
            "identity_unknown_attempts": tried - identified, "verdicts": {},
            "best_train_sharpe": best,
            "latest_at": (_EPOCH + timedelta(microseconds=newest)).isoformat() if newest is not None else None,
        }
    verdict = "COALESCE(NULLIF(r.verdict,''),'unlabeled')"
    for *key, label, count in db.execute(f"""
        SELECT {prefix}{verdict},count(*) {source} GROUP BY {prefix}{verdict}
    """, params):
        results[tuple(key)]["verdicts"][label] = count
    return results


def _coverage(db, scope):
    where, args = _scope_conditions(scope, "p")
    total, with_fields, fully_mapped, fields, mapped = db.execute(f"""
        SELECT coalesce(sum(tries),0),coalesce(sum(identified),0),coalesce(sum(resolved),0),
               coalesce(sum(fields),0),coalesce(sum(mapped),0)
        FROM registry_probe_coverage AS p WHERE true {where}
    """, args).fetchone()
    return {"attempts": total, "with_fields": with_fields, "without_fields": total - with_fields,
            "fully_mapped_attempts": fully_mapped, "unknown_attempts": total - fully_mapped,
            "field_occurrences": fields, "mapped_field_occurrences": mapped,
            "unknown_field_occurrences": fields - mapped,
            "field_coverage": with_fields / total if total else None,
            "dataset_coverage": mapped / fields if fields else None}


def cmd_ledger_probe(args, _sink):
    """Report scoped attempts, field outcomes, or cached dataset fields without attempts."""
    scope = _scope(args.scope)
    if (bool(args.dataset) != args.untried or not (scope or args.field or args.dataset)
            or args.field == "" or args.dataset == ""):
        raise CliError("INVALID_INPUT", "select a probe query", "use --scope, --field, or --dataset ID --untried")
    path = args.registry or alpha_registry.default_registry_path()
    index_path = registry_index.index_path(path)
    protect_output(args, path, index_path, index_path + "-wal", index_path + "-shm")
    with alpha_registry.indexed_registry(path, prepare=_prepare) as index:
        if index is None:
            raise CliError("SERVICE_ERROR", "the ledger index is unavailable",
                           "check that the ledger is readable and its SQLite index directory is writable")
        db = index.connection
        where, params = _scope_conditions(scope, "p")
        answer = {"registry": path, "metrics_scope": "train", "coverage": _coverage(db, scope)}
        if args.dataset:
            catalog_where, catalog_params = _scope_conditions(scope, "c")
            fields = db.execute(f"""
                WITH inventory AS (
                    SELECT DISTINCT c.field FROM registry_probe_catalog AS c
                    WHERE c.dataset=? {catalog_where}
                )
                SELECT inventory.field, (
                    SELECT max(CASE {_DATASET} WHEN ? THEN 2 WHEN 'unknown' THEN 1 ELSE 0 END)
                    FROM registry_fields AS f
                    JOIN registry_probe_attempts AS p ON p.key=f.key AND p.fingerprint IS NOT NULL
                    {_CATALOG_JOINS}
                    WHERE f.field=inventory.field {where}
                ) FROM inventory ORDER BY inventory.field
            """, (args.dataset, *catalog_params, args.dataset, *params)).fetchall()
            answer.update(dataset=args.dataset, scope=_scope_fields(*scope)["scope"] if scope else None,
                          catalog_fields=len(fields), catalog_available=bool(fields),
                          tried_fields=sum(known == 2 for _, known in fields),
                          unresolved_fields=[field for field, known in fields if known == 1],
                          untried_fields=[field for field, known in fields if not known])
        elif args.field:
            source = f"""FROM registry_probe_attempts AS p JOIN registry_entries AS r USING (key)
                JOIN registry_fields AS f ON f.key=p.key AND p.fingerprint IS NOT NULL
                {_CATALOG_JOINS} WHERE f.field=? {where}"""
            args_and_scope = (args.field, *params)
            scopes = _counts(db, source, args_and_scope, ("p.region", "p.universe", "p.delay"))
            shells = _counts(db, source, args_and_scope,
                             ("p.region", "p.universe", "p.delay", "p.decay", "p.neutralization", _DATASET))
            answer.update(field=args.field, scopes=[{**_scope_fields(*key), **facts}
                                                    for key, facts in scopes.items()],
                          shells=[_shell(key, args.field, facts) for key, facts in shells.items()])
        else:
            source = f"""FROM registry_probe_attempts AS p JOIN registry_entries AS r USING (key)
                         WHERE true {where}"""
            answer.update(_scope_fields(*scope), **_counts(db, source, params)[()])
    return answer
