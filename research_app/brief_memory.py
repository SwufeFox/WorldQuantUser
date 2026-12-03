"""Evidence-backed failure, coverage and claim summaries for the workspace brief."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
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

MATURE_FAMILY = 20
SAMPLE_ARMS = 3
_ALPHA = re.compile(r"[A-Za-z0-9]{8}")
_UNATTEMPTED = {"QUEUED", "PENDING", "RUNNING", "SIMULATING"}


def _utc(value):
    """Interpret legacy naive ledger timestamps as UTC."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    try:
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    except (OverflowError, ValueError):
        return None


def _failure_rows(entries):
    for entry in entries:
        summary = summarize_checks(entry.get("checks"))
        if not summary["available"]:
            continue
        yield (entry.get("key"), entry.get("alpha_id"), entry.get("checks_observed_at"),
               set(summary["failed"]) - set(summary["errored"]), summary["errored"], None, None)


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
        for name in failures:
            counts[name] += 1
            if len(samples[name]) >= SAMPLE_ARMS:
                continue
            pointer = {"kind": "ledger_record", "path": str(registry_path),
                       "key": key, "alpha_id": alpha, "checks_observed_at": recorded_at}
            if offset is not None:
                pointer.update(byte_offset=offset, byte_length=size)
            if isinstance(alpha, str) and alpha:
                pointer["argv"] = ["alpha", "get", alpha]
            samples[name].append(pointer)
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


def failure_funnel(registry_path, cutoff, limit=6, *, until=None, entries=None, index=None):
    """Count observed FAILs on the latest row per key, independently of ERRORs."""
    if index is None:
        entries = alpha_registry.load_entries(registry_path) if entries is None else entries
        rows = _failure_rows(entries)
    else:
        def indexed_rows():
            for key, alpha, at, fail_json, unresolved_json, offset, size in index.connection.execute("""
                SELECT key,alpha_id,checks_observed_at,failed_checks,unresolved_checks,line_offset,line_size
                FROM registry_entries WHERE check_count > 0 ORDER BY first_offset
            """):
                # The canonical ledger fold regenerates failing_checks from structured
                # checks when present. In the index, ERROR is both failed and unresolved.
                failed = set(json.loads(fail_json))
                errors = failed & set(json.loads(unresolved_json))
                yield key, alpha, at, failed - errors, errors, offset, size
        rows = indexed_rows()
    return _failure_summary(rows, registry_path, cutoff, until or datetime.now(timezone.utc), limit)


@lru_cache(maxsize=4096)
def _parsed_fields(expression):
    try:
        return tuple(pp_budget.data_fields(fastexpr_ast.parse_program(expression)))
    except (fastexpr_ast.ParseError, RecursionError):
        return ()


def _prefix(field):
    return field.split("_", 1)[0].lower() if "_" in field else None


def prepare(index):
    """Refresh the shared offline catalog projection before taking the brief snapshot."""
    ledger_probe._catalog(index.connection)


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


def _sample_order(example):
    region, universe, delay, field = example
    return region, universe or "", -1 if delay is None else delay, field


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
    """, (json.dumps(sorted(pp_budget.GROUPING_FIELDS)), json.dumps(sorted(_UNATTEMPTED)))))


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
