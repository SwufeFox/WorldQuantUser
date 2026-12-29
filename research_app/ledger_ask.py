"""Read-only filter, group, aggregate, panel, factor, and matrix query verb for the ledger."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from statistics import median

import alpha_registry
import correlation
import research_paths

from . import pnl_snapshot
from .runtime import CliError

_INDEXED_UPPER_WHERE = frozenset({"status", "region", "universe", "neutralization"})
_INDEXED_TEXT_WHERE = frozenset({"verdict", "family"})
_INDEXED_INT_WHERE = frozenset({"delay", "decay"})

#: Aggregations --stat understands. ``floor_share`` is separate from the metric
#: aggregations because it answers a question about the sample rather than about a
#: column: how much of it is paying the ``max(turnover, 0.125)`` tax.
_ASK_STATS = ("n", "floor_share", "median", "mean", "p25", "p75", "min", "max")

_ASK_TURNOVER_FLOOR = 0.125


def _ledger_hook(args):
    from . import ledger as _ledger_mod

    return _ledger_mod._ledger(args)


def _ask_field(entry, field):
    """Read one grouping/filter field off a ledger entry."""
    if field in ("status", "verdict", "family"):
        return entry.get(field)
    if field == "month":
        return (entry.get("recorded_at") or "")[:7] or None
    return (entry.get("settings") or {}).get(field)


def _ask_pnls(entries, factor_ids=()):
    ids = [row["alpha_id"] for row in entries if row.get("alpha_id")]
    ids.extend(factor_ids)
    return pnl_snapshot.load_series_map(Path(research_paths.ensure_dir()) / "pnl", ids)


def _ask_has(entry, what):
    if what == "metrics":
        return bool(entry.get("metrics"))
    if what == "checks":
        return bool(entry.get("checks"))
    if what == "pnl":
        return bool(_ask_pnls([entry]))
    raise CliError("USAGE", f"has={what!r} is not a thing",
                   "use has=metrics, has=checks or has=pnl")


def _ask_filters(text):
    """Parse ``--where`` into ``[(field, op, value)]``.

    Two names carry a colon rather than a value: ``check=SELF_CORRELATION:PENDING``
    and ``has=pnl``. Both exist because the questions that started this command were
    "which rows never had their checks computed" and "which rows have a PnL".
    """
    filters = []
    for item in [piece.strip() for piece in (text or "").split(",") if piece.strip()]:
        op = "!=" if "!=" in item else "="
        field, _, value = item.partition(op)
        field, value = field.strip(), value.strip()
        if field not in alpha_registry.QUERY_FIELDS + ("check", "has"):
            raise CliError("USAGE", f"unknown --where field {field!r}",
                           "supported: " + ", ".join(alpha_registry.QUERY_FIELDS + ("check", "has")))
        filters.append((field, op, value))
    return filters


def _translate_where(where, *, allow_has_pnl=False):
    """Translate ``--where`` into SQL clauses when all predicates hit indexed columns.

    When ``allow_has_pnl=True``, returns ``(clauses, params, pnl_presence)`` where
    ``pnl_presence`` is a list of booleans for ``has=pnl`` / ``has!=pnl`` filters
    to evaluate on the SQL-matched subset.
    """
    filters = _ask_filters(where)
    clauses, params, pnl_presence = [], [], []
    for field, op, value in filters:
        if field == "has" and value == "pnl" and allow_has_pnl:
            pnl_presence.append(op == "=")
            continue
        if field in _INDEXED_TEXT_WHERE:
            column = field
            param = value
        elif field in _INDEXED_UPPER_WHERE:
            if not value:
                return None
            column = field
            param = value.upper()
        elif field in _INDEXED_INT_WHERE:
            if not value or not (value.isdigit() or (value.startswith("-") and value[1:].isdigit())):
                return None
            column = f"CAST({field} AS TEXT)"
            param = value
        elif field == "month":
            column = ("CASE WHEN recorded_at IS NOT NULL AND recorded_at != '' "
                      "THEN substr(recorded_at, 1, 7) END")
            param = value
        else:
            return None
        if op == "=":
            clauses.append(f"{column} IS NOT NULL AND {column} = ?")
        else:
            clauses.append(f"({column} IS NULL OR {column} != ?)")
        params.append(param)
    if allow_has_pnl:
        return clauses, params, pnl_presence
    return clauses, params


def _filter_by_pnl_presence(rows, presence):
    """Filter ``rows`` by ``has=pnl`` / ``has!=pnl`` in bounded batches."""
    if not presence:
        return rows
    selected = []
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        available = _ask_pnls(batch).keys()
        selected.extend(row for row in batch if all((row.get("alpha_id") in available) == wanted
                                                    for wanted in presence))
    return selected


def _ask_passes(entry, filters):
    for field, op, value in filters:
        if field == "check":
            name, _, expected = value.partition(":")
            actual = ((entry.get("checks") or {}).get(name) or {}).get("result")
            hit = str(actual or "") == expected
        elif field == "has":
            hit = _ask_has(entry, value)
        elif field in _INDEXED_UPPER_WHERE:
            actual = _ask_field(entry, field)
            hit = str(actual).upper() == value.upper() if actual is not None else False
        else:
            actual = _ask_field(entry, field)
            hit = str(actual) == value if actual is not None else False
        if hit != (op == "="):
            return False
    return True


def _ask_select(entries, where):
    """Apply cheap filters first, then check usable PnL in bounded batches."""
    filters = _ask_filters(where)
    presence = [op == "=" for field, op, value in filters if field == "has" and value == "pnl"]
    if not presence:
        return [entry for entry in entries if _ask_passes(entry, filters)]
    filters = [item for item in filters if (item[0], item[2]) != ("has", "pnl")]
    rows = [entry for entry in entries if _ask_passes(entry, filters)]
    return _filter_by_pnl_presence(rows, presence)


def _ask_quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _ask_stat(entries, spec):
    """Compute one ``--stat`` term over a group."""
    if spec == "n":
        return len(entries)
    if spec == "floor_share":
        turnovers = [(entry.get("metrics") or {}).get("turnover") for entry in entries]
        turnovers = [value for value in turnovers if isinstance(value, (int, float))]
        if not turnovers:
            return None
        return round(sum(1 for value in turnovers if value < _ASK_TURNOVER_FLOOR)
                     / float(len(turnovers)), 4)
    name, _, metric = spec.partition(":")
    if name not in _ASK_STATS or not metric:
        raise CliError("USAGE", f"unknown --stat {spec!r}",
                       "use n, floor_share or <agg>:<metric>; " + ", ".join(_ASK_STATS))
    values = [(entry.get("metrics") or {}).get(metric) for entry in entries]
    values = [value for value in values if isinstance(value, (int, float))]
    if not values:
        return None
    if name == "median":
        return round(_ask_quantile(values, 0.5), 4)
    if name == "mean":
        return round(sum(values) / float(len(values)), 4)
    if name == "p25":
        return round(_ask_quantile(values, 0.25), 4)
    if name == "p75":
        return round(_ask_quantile(values, 0.75), 4)
    if name == "min":
        return min(values)
    return max(values)


def _ask_panel(entries, axis, metrics):
    """Within-panel slope of ``axis`` against each metric."""
    panels = {}
    for entry in entries:
        settings = entry.get("settings") or {}
        key = (alpha_registry.entry_expression_hash(entry), settings.get("region"),
               settings.get("universe"), settings.get("neutralization"),
               settings.get("truncation"), settings.get("delay"))
        panels.setdefault(key, []).append(entry)
    report = {}
    for metric in [piece.strip() for piece in metrics.split(",") if piece.strip()]:
        slopes = []
        detail = []
        for key, rows in panels.items():
            if len(rows) < 3:
                continue
            xs = [row.get("settings", {}).get(axis) for row in rows]
            ys = [(row.get("metrics") or {}).get(metric) for row in rows]
            if any(not isinstance(x, (int, float)) for x in xs):
                continue
            if any(not isinstance(y, (int, float)) for y in ys):
                continue
            r = correlation.pearson(xs, ys)
            if r is None:
                continue
            slopes.append(r)
            detail.append({"panel": key[0], "n": len(rows), "r": round(r, 4)})
        report[metric] = {
            "panels": len(slopes),
            "median_r": round(_ask_quantile(slopes, 0.5), 4) if slopes else None,
            "detail": sorted(detail, key=lambda item: abs(item["r"]), reverse=True),
        }
    return report


def _ask_matrix(entries, within, min_overlap, *, pnls=None):
    """Pairwise correlation of the matched rows' cached PnL."""
    if pnls is None:
        pnls = _ask_pnls(entries)
    groups = {}
    missing = []
    for entry in entries:
        alpha = entry.get("alpha_id")
        if alpha not in pnls:
            if alpha:
                missing.append(alpha)
            continue
        if within == "none":
            key = None
        elif within == "expr":
            key = alpha_registry.entry_expression_hash(entry)
        elif within == "family":
            key = entry.get("family")
        else:
            key = (entry.get("settings") or {}).get("neutralization")
        groups.setdefault(key, {})[alpha] = pnls[alpha]

    pairs, skipped, per_group = [], [], []
    for key, members in groups.items():
        if len(members) < 2:
            continue
        block = correlation.matrix(members, min_overlap=min_overlap)
        spectrum = correlation.spectrum(block["ids"], block["pairs"])
        per_group.append({"within": key, "n": len(members), **spectrum})
        for pair in block["pairs"]:
            pairs.append({**pair, "within": key})
        for pair in block["skipped"]:
            skipped.append({**pair, "within": key})
    ordered = sorted(pairs, key=lambda item: abs(item["r"]), reverse=True)
    overall = per_group[0] if len(per_group) == 1 else {}
    return {
        "pairs_measured": len(pairs),
        "pairs_skipped": len(skipped),
        "median_abs_r": round(median(abs(p["r"]) for p in pairs), 4) if pairs else None,
        "largest": ordered[0] if ordered else None,
        "effective_bets": overall.get("effective_bets"),
        "pc1_share": overall.get("pc1_share"),
        "groups": per_group,
        "pairs": ordered,
        "skipped": skipped[:20],
        "missing_pnl": missing[:20],
    }


def _ask_factor(entries, factor_ids, min_overlap, threshold=0.8, *, pnls=None):
    """Correlate every matched alpha against the average PnL of ``factor_ids``."""
    if pnls is None:
        pnls = _ask_pnls(entries, factor_ids)
    series = {aid: pnls[aid] for aid in factor_ids if aid in pnls}
    missing = [aid for aid in factor_ids if aid not in series]
    if not series:
        return {"ids": list(factor_ids), "n": 0, "missing_pnl": missing[:20],
                "note": "no cached PnL for any factor member"}
    shared = set(next(iter(series.values())))
    for values in series.values():
        shared.intersection_update(values)
    dates = sorted(shared)
    if len(dates) < max(3, min_overlap):
        return {"ids": list(factor_ids), "n": len(series), "missing_pnl": missing[:20],
                "note": f"factor members overlap only {len(dates)} days"}
    total = [0.0] * len(dates)
    for values in series.values():
        prepared = correlation.center_for_pearson([values[day] for day in dates])
        if prepared is not None:
            centered, norm = prepared
            for i, value in enumerate(centered):
                total[i] += value / norm
    factor = dict(zip(dates, total))
    others = {entry["alpha_id"]: pnls[entry["alpha_id"]] for entry in entries
              if entry.get("alpha_id") in pnls and entry["alpha_id"] not in series}
    scores = correlation.max_against(factor, others, min_overlap=min_overlap)["all"]
    correlations = [{"alpha_id": row["with"], "r": round(row["r"], 4), "n": row["n"]} for row in scores]
    above = [row["with"] for row in scores if abs(row["r"]) >= threshold]
    below = [abs(row["r"]) for row in scores if abs(row["r"]) < threshold]
    return {"ids": list(factor_ids), "n": len(series), "missing_pnl": missing[:20],
            "days": len(dates), "threshold": threshold,
            "correlations": correlations,
            "at_or_above_threshold": above,
            "count_at_or_above_threshold": len(above),
            "median_abs_r_below_threshold": round(median(below), 4) if below else None}


def cmd_ask(args, _sink):
    """Answer one read-only question about the ledger, in the shape it is asked."""
    registry_path = getattr(args, "registry", None) or alpha_registry.default_registry_path()
    translated = _translate_where(args.where, allow_has_pnl=True)
    entries = None
    matched = None
    if translated is not None:
        where_clauses, where_params, pnl_presence = translated
        try:
            with alpha_registry.indexed_registry(registry_path) as index:
                if index is not None:
                    matched = index.select_where(
                        where_clauses=where_clauses,
                        where_params=where_params,
                    )
                    if pnl_presence:
                        matched = _filter_by_pnl_presence(matched, pnl_presence)
        except (sqlite3.Error, OSError):
            matched = None
    if matched is None:
        _path, entries = _ledger_hook(args)
        matched = _ask_select(entries, args.where)

    stats = [piece.strip() for piece in (args.stat or "n").split(",") if piece.strip()]
    document = {
        "query": {"where": args.where, "by": args.by, "stat": args.stat,
                  "matrix_within": args.matrix_within if args.matrix else None},
        "rows_matched": len(matched),
    }
    if args.by:
        if args.by not in alpha_registry.QUERY_FIELDS:
            raise CliError("USAGE", f"unknown --by axis {args.by!r}",
                           "supported: " + ", ".join(alpha_registry.QUERY_FIELDS))
        buckets = {}
        for entry in matched:
            buckets.setdefault(_ask_field(entry, args.by), []).append(entry)
        document["groups"] = [
            {"value": value, "n": len(rows),
             **{name: _ask_stat(rows, name) for name in stats if name != "n"}}
            for value, rows in sorted(buckets.items(),
                                      key=lambda item: -len(item[1]))
        ]
    else:
        document["summary"] = {name: _ask_stat(matched, name) for name in stats}
    if args.panel:
        if not args.by:
            raise CliError("USAGE", "--panel needs --by",
                           "a panel is the grouping axis whose slope you want")
        document["panel"] = _ask_panel(matched, args.by, args.panel)
    factor_ids = None
    if getattr(args, "factor_where", None):
        if entries is None:
            factor_translated = _translate_where(args.factor_where, allow_has_pnl=True)
            if factor_translated is not None:
                f_clauses, f_params, f_pnl_presence = factor_translated
                try:
                    with alpha_registry.indexed_registry(registry_path) as index:
                        if index is not None:
                            if not f_pnl_presence:
                                factor_ids = index.alpha_ids_where(
                                    where_clauses=f_clauses,
                                    where_params=f_params,
                                )
                            else:
                                f_rows = [
                                    {"alpha_id": aid}
                                    for aid in index.alpha_ids_where(
                                        where_clauses=f_clauses,
                                        where_params=f_params,
                                    )
                                ]
                                f_rows = _filter_by_pnl_presence(f_rows, f_pnl_presence)
                                factor_ids = [row["alpha_id"] for row in f_rows]
                except (sqlite3.Error, OSError):
                    factor_ids = None
        if factor_ids is None:
            if entries is None:
                _path, entries = _ledger_hook(args)
            factor_ids = [entry["alpha_id"] for entry in _ask_select(entries, args.factor_where)
                          if entry.get("alpha_id")]
    elif getattr(args, "factor_ids", None):
        factor_ids = [part.strip() for part in str(args.factor_ids).replace(",", " ").split()
                      if part.strip()]
    if args.matrix or factor_ids:
        pnls = _ask_pnls(matched, factor_ids or ())
    if args.matrix:
        document["matrix"] = _ask_matrix(matched, args.matrix_within, args.min_overlap, pnls=pnls)
    if factor_ids:
        document.setdefault("query", {})["factor_where"] = getattr(args, "factor_where", None)
        document["factor"] = _ask_factor(matched, factor_ids, args.min_overlap,
                                         getattr(args, "factor_threshold", 0.8), pnls=pnls)
    if args.list:
        document["rows"] = [
            {"alpha_id": entry.get("alpha_id"), "status": entry.get("status"),
             "verdict": entry.get("verdict"), "family": entry.get("family"),
             "neutralization": (entry.get("settings") or {}).get("neutralization"),
             "decay": (entry.get("settings") or {}).get("decay"),
             "sharpe": (entry.get("metrics") or {}).get("sharpe"),
             "fitness": (entry.get("metrics") or {}).get("fitness")}
            for entry in matched[: args.limit]
        ]
    return document
