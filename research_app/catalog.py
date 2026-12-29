"""Quota-free dataset, field and operator catalog commands."""

from __future__ import annotations

import json
import math
import threading
from collections import Counter
from pathlib import Path

import field_contract
import field_index
import field_search
import machine_lib as ml

from .runtime import CliError, session_reader, with_session
from . import capabilities, incentives


def _catalog_access(args):
    run = session_reader(args)
    access = ml.CatalogAccess(ml.configured_username(), run)
    if getattr(args, "no_cache", False) or getattr(args, "relogin", False):
        run(lambda _session: None)
    return access


def cmd_catalog_operators(args, _sink):
    """List supported operators with ranked local search and optional documentation fetch."""
    cache_report = {}

    def work(session):
        # Fetch the whole list and rank locally for the same reason fields are
        # ranked locally: the endpoint matches one token, so a two-word intent
        # could not be expressed at all.
        catalog = ml.fetch_operators(session, search="", group=args.group, report=cache_report)
        operators = catalog
        scanned = len(operators)
        search_note = None
        if args.search:
            required, excluded = field_search.parse_query(args.search)
            operators = field_search.search_records(
                operators, args.search, limit=args.limit, fuzzy=args.fuzzy,
                match_all=not args.any_term, rank_by_coverage=False)
            absent = field_search.absent_terms(catalog, args.search, fuzzy=args.fuzzy) if not operators else []
            search_note = {
                "query": args.search, "required_terms": required,
                "excluded_terms": excluded, "absent_terms": absent,
                "mode": "any" if args.any_term else "all",
                "fuzzy": bool(args.fuzzy),
            }
            if absent:
                search_note["hint"] = "no operator uses these words"
        elif args.limit:
            operators = operators[: args.limit]
        data = {"count": len(operators), "scanned": scanned,
                "operators": operators, "cache": cache_report}
        if search_note:
            data["search"] = search_note
        if args.docs:
            data["docs"] = {n: ml.fetch_operator_doc(session, n) for n in args.docs}
        return data

    data = with_session(args, work)

    return data


def cmd_catalog_datasets(args, _sink):
    """List accessible datasets for a region, universe, delay and instrument type."""
    cache_report = {}
    datasets = ml.get_datasets(
        _catalog_access(args), instrument_type=args.instrument_type, region=args.region,
        delay=args.delay, universe=args.universe, limit=args.limit,
        report=cache_report,
        theme=None if getattr(args, "theme", None) is None else args.theme == "true",
    )
    if getattr(args, "has_theme", False):
        datasets = [d for d in datasets if d.get("themes")]
    min_cov = getattr(args, "min_cov", None)
    if min_cov is not None:
        datasets = [d for d in datasets if (d.get("coverage") or 0.0) >= float(min_cov)]
    data = {
        "region": args.region, "universe": args.universe, "delay": args.delay,
        "instrument_type": args.instrument_type, "theme": getattr(args, "theme", None),
        "count": len(datasets), "datasets": datasets, "cache": cache_report,
    }
    if not datasets:
        data["hint"] = ("no datasets were returned for this scope; inspect cache freshness and "
                        "enumeration completeness before drawing an access conclusion")

    return incentives.catalog_summary(data, "datasets") if getattr(args, "summary", False) else data


OPPORTUNITY_NOTE = (
    "opportunity = coverage x pyramid multiplier / log(2 + alphaCount); "
    "high coverage with a reported theme bonus and little prior mining first; "
    "categorical or identifier fields can rank high, so read the description before simulating")


def field_opportunity(field):
    """Deterministic mining-priority score; None when coverage is unusable.

    Fields with no reported alphaCount are treated as unmined (0): the catalog
    omits the count when nobody used the field, not when it is crowded.
    """
    coverage = field.get("coverage")
    if type(coverage) not in (int, float) or not 0 < coverage <= 1:
        return None
    multiplier = incentives.reported_multiplier(field.get("pyramidMultiplier"))
    alpha_count = field.get("alphaCount")
    if type(alpha_count) is not int or alpha_count < 0:
        alpha_count = 0
    return coverage * (multiplier if multiplier is not None else 1.0) / math.log(2 + alpha_count)


def cmd_catalog_dataset(args, _sink):
    """Fetch one dataset's metadata directly by dataset id."""
    cache_report = {}
    dataset = ml.get_dataset(_catalog_access(args), args.dataset_id, report=cache_report)
    return {
        "dataset_id": args.dataset_id,
        "dataset": dataset,
        "cache": cache_report,
    }


def cmd_catalog_field(args, _sink):
    """Fetch one datafield's metadata and FASTEXPR wrapper directly by field id."""
    cache_report = {}
    field = ml.get_datafield(_catalog_access(args), args.field_id, report=cache_report)
    snippets = ml.process_datafields([field]) if isinstance(field, dict) else []
    return {
        "field_id": args.field_id,
        "field": field,
        "expression": snippets[0] if snippets else None,
        "cache": cache_report,
    }


def cmd_catalog_fields(args, _sink):
    """List a dataset's fields, with ranked local search.

    Search runs here rather than on the server. The endpoint takes a single
    token, so ``--search cfps count`` used to be a usage error and any multi-word
    intent was impossible to express. Fetching the dataset (cached) and ranking
    locally supports AND terms, exclusions, prefixes and typos, and reports why
    each hit matched.
    """
    dataset_pos = getattr(args, "dataset_pos", None)
    dataset_flag = getattr(args, "dataset", None)
    if dataset_pos and dataset_flag and dataset_pos != dataset_flag:
        raise CliError("USAGE", "conflicting dataset arguments",
                       "pass either `catalog fields DATASET` or `--dataset DATASET`, not two different ids")
    dataset = dataset_flag or dataset_pos
    if not dataset:
        raise CliError("USAGE", "dataset id is required",
                       "pass `catalog fields DATASET` or `catalog fields --dataset DATASET`")
    args.dataset = dataset

    cache_report = {}
    everything = ml.get_datafields(
        _catalog_access(args), instrument_type=args.instrument_type, region=args.region,
        delay=args.delay, universe=args.universe, dataset_id=dataset,
        search="", field_type=args.field_type, limit=None,
        report=cache_report,
    )

    min_cov = getattr(args, "min_cov", None)
    max_alphas = getattr(args, "max_alphas", None)
    underutilized_only = bool(getattr(args, "underutilized", False))
    has_theme_only = bool(getattr(args, "has_theme", False))
    sort_by = getattr(args, "sort_by", None) or "default"
    filtered_pool = everything
    if min_cov is not None:
        filtered_pool = [f for f in filtered_pool if (f.get("coverage") or 0.0) >= float(min_cov)]
    if max_alphas is not None:
        filtered_pool = [f for f in filtered_pool if (f.get("alphaCount") or 0) <= int(max_alphas)]
    if underutilized_only:
        filtered_pool = [f for f in filtered_pool if f.get("underutilized") is True]
    if has_theme_only:
        filtered_pool = [f for f in filtered_pool if f.get("themes")]

    fields = filtered_pool
    search_note = None
    if args.search:
        required, excluded = field_search.parse_query(args.search)
        search_limit = None if sort_by != "default" else args.limit
        fields = field_search.search_records(
            filtered_pool, args.search, limit=search_limit,
            fuzzy=args.fuzzy, match_all=not args.any_term,
        )
        absent = field_search.absent_terms(
            filtered_pool, args.search, fuzzy=args.fuzzy) if not fields else []
        search_note = {
            "query": args.search,
            "required_terms": required,
            "excluded_terms": excluded,
            "absent_terms": absent,
            "mode": "any" if args.any_term else "all",
            "fuzzy": bool(args.fuzzy),
            "note": "ranked locally: exact token > prefix > substring, id beats description",
        }
        if absent:
            search_note["hint"] = (
                "the catalog does not use these words anywhere in this dataset; "
                "try --any-term or different wording")
        elif not fields and len(required) > 1:
            # Every word exists somewhere, just never together in one field. That
            # is the common case when asking for an idea spelled across two
            # naming families, and it deserves a different suggestion than a
            # missing word does.
            search_note["hint"] = (
                "each term appears somewhere in this dataset but no single field "
                "contains all of them; try --any-term, or search the terms one at "
                "a time with `catalog concepts`")

    if sort_by == "alphas":
        fields = sorted(fields, key=lambda f: (f.get("alphaCount") if f.get("alphaCount") is not None else 10**9,
                                               -(f.get("coverage") or 0.0), str(f.get("id") or "")))
    elif sort_by == "users":
        fields = sorted(fields, key=lambda f: (f.get("userCount") if f.get("userCount") is not None else 10**9,
                                               -(f.get("coverage") or 0.0), str(f.get("id") or "")))
    elif sort_by == "coverage":
        fields = sorted(fields, key=lambda f: (-(f.get("coverage") or 0.0),
                                               f.get("alphaCount") if f.get("alphaCount") is not None else 10**9,
                                               str(f.get("id") or "")))
    elif sort_by == "id":
        fields = sorted(fields, key=lambda f: str(f.get("id") or ""))

    if not getattr(args, "opportunity", False) and args.limit and (not args.search or sort_by != "default"):
        fields = fields[: args.limit]

    opportunity = None
    if getattr(args, "opportunity", False):
        scored = []
        for field in fields:
            score = field_opportunity(field)
            if score is None:
                continue
            scored.append({**field, "opportunity": round(score, 4)})
        scored.sort(key=lambda item: item["opportunity"], reverse=True)
        if args.limit:
            scored = scored[: args.limit]
        fields = scored
        opportunity = {"note": OPPORTUNITY_NOTE, "scored": len(scored)}

    type_counts = Counter(field["type"] for field in fields if isinstance(field.get("type"), str))
    data = {
        "dataset": args.dataset, "region": args.region, "universe": args.universe,
        "delay": args.delay, "count": len(fields), "scanned": len(everything),
        "instrument_type": args.instrument_type,
        "type_counts": dict(sorted(type_counts.items())),
        "fields": fields, "cache": cache_report,
    }
    if search_note:
        data["search"] = search_note
    if opportunity:
        data["opportunity"] = opportunity
    if args.expressions:
        selected = fields[:incentives.SUMMARY_LIMIT] if getattr(args, "summary", False) else fields
        data["expressions"] = ml.process_datafields(selected)
        if getattr(args, "summary", False):
            data["expressions_scope"] = "displayed_fields"

    return incentives.catalog_summary(data, "fields") if getattr(args, "summary", False) else data


def _catalog_complete(report):
    return report.get("complete") is True and not any(
        report.get(key) for key in ("stale", "degraded", "error"))


def _find_field_matches(fields, dataset, args, max_alpha_count):
    category = dataset.get("category")
    if isinstance(category, dict):
        category = category.get("name")
    if args.query:
        fields = field_search.search_records(fields, args.query, fuzzy=args.fuzzy,
                                             match_all=not args.any_term)

    matches = []
    unknown_alpha_count = 0
    for field in fields:
        coverage = field.get("coverage")
        if type(coverage) not in (int, float) or not 0 <= coverage <= 1:
            coverage = None
        if args.min_coverage is not None and (coverage is None or coverage < args.min_coverage):
            continue
        alpha_count = field.get("alphaCount")
        if type(alpha_count) is not int or alpha_count < 0:
            alpha_count = None
        if max_alpha_count is not None:
            if alpha_count is None:
                unknown_alpha_count += 1
                continue
            if alpha_count > max_alpha_count:
                continue
        description = field.get("description")
        matches.append({
            "id": field["id"], "dataset": dataset["id"], "category": category,
            "type": field.get("type"), "coverage": coverage, "date_coverage": field.get("dateCoverage"),
            "alpha_count": alpha_count, "user_count": field.get("userCount"),
            "pyramid_multiplier": incentives.reported_multiplier(field.get("pyramidMultiplier")),
            "description": description.strip()[:120] if isinstance(description, str) else "",
        })
    return matches, unknown_alpha_count


def _find_in_dataset(access, scope, dataset, args, filters):
    metadata = {}
    fields = ml.get_datafields(access, **scope, dataset_id=dataset["id"],
                               field_type=filters["field_type"], report=metadata)
    if not isinstance(fields, list) or any(
        not isinstance(field, dict) or not isinstance(field.get("id"), str) or not field["id"]
        for field in fields
    ):
        raise ml.ServiceError("catalog returned an invalid field ID or collection")
    matches, unknown_alpha_count = _find_field_matches(fields, dataset, args, filters["max_alpha_count"])
    complete = _catalog_complete(metadata)
    return matches, {
        "dataset": dataset["id"], "state": "verified" if complete and not metadata.get("hit") else "unknown",
        "complete": complete, "fields_scanned": len(fields), "metadata": metadata,
        "matches": len(matches), "alpha_count_unknown": unknown_alpha_count,
    }


def cmd_catalog_find(args, sink):
    """Search or filter scoped field catalogs and retain per-dataset evidence."""
    query = args.query
    max_alpha_count = getattr(args, "max_alpha_count", None)
    field_type = getattr(args, "field_type", None)
    sort_by = getattr(args, "sort", "relevance")
    if (getattr(args, "subcommand", None) != "inventory" and query is None
            and max_alpha_count is None and args.min_coverage is None and not field_type):
        raise CliError("INVALID_INPUT", "provide a search query or a field filter",
                       "use --max-alpha-count, --min-coverage or --type to scan without a query")
    if max_alpha_count is not None and max_alpha_count < 0:
        raise CliError("INVALID_INPUT", "--max-alpha-count must be zero or greater",
                       "pass 0 for unmined fields or a positive integer")
    if args.min_coverage is not None and not 0 <= args.min_coverage <= 1:
        raise CliError("INVALID_INPUT", "--min-coverage must be between 0 and 1",
                       "pass a fraction between 0.0 and 1.0, e.g. 0.8")

    scope = {"region": args.region, "universe": args.universe, "delay": args.delay,
             "instrument_type": args.instrument_type}
    filters = {"field_type": field_type, "max_alpha_count": max_alpha_count, "min_coverage": args.min_coverage}
    if sink is not None:
        sink("catalog_scope_started", scope)
    cache_report = {}
    access = _catalog_access(args)
    datasets = ml.get_datasets(access, **scope, report=cache_report)
    wanted = dict.fromkeys(part.strip() for part in (args.dataset or "").split(",") if part.strip())
    if not isinstance(datasets, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]
        for row in datasets
    ):
        raise CliError("SERVICE_ERROR", "catalog returned an invalid dataset ID",
                       "retry with --refresh-meta to refresh the dataset catalog",
                       details={"cache": cache_report})
    available = {row["id"] for row in datasets}
    missing = [dataset_id for dataset_id in wanted if dataset_id not in available]
    if wanted:
        datasets = [row for row in datasets if row["id"] in wanted]
    if not datasets and getattr(args, "subcommand", None) != "inventory":
        raise CliError("INVALID_INPUT", f"no datasets for {args.region}/{args.universe}/delay {args.delay}",
                       "verify region/universe/delay via `auth check` or `catalog datasets`",
                       details={"cache": cache_report, "missing_datasets": missing})

    rows, catalogs = [], []
    cancel_event = threading.Event()
    sink_lock = threading.Lock()

    def _emit_event(kind, payload):
        if sink is not None:
            with sink_lock:
                sink(kind, payload)

    def _scan_one(entry):
        index, dataset = entry
        dataset_id = dataset["id"]
        progress = {"dataset": dataset_id, "index": index, "total": len(datasets)}
        _emit_event("catalog_scan_started", progress)
        try:
            matches, evidence = _find_in_dataset(access, scope, dataset, args, filters)
        except ml.AuthError:
            cancel_event.set()
            raise
        except ml.BrainError as exc:
            matches = []
            evidence = {"dataset": dataset_id, "state": "unknown", "error": str(exc),
                        "error_code": exc.code, "fields_scanned": 0, "matches": None}
        metadata = evidence.get("metadata", {})
        error_code = evidence.get("error_code") or metadata.get("error")
        if error_code == "RATE_LIMITED":
            cancel_event.set()
        _emit_event("catalog_scan_finished", {**progress, "fields_scanned": evidence["fields_scanned"],
                                              "matches": evidence["matches"], "cache_hit": bool(metadata.get("hit")),
                                              "error_code": error_code})
        return matches, evidence

    def _cancelled_one(entry):
        _index, dataset = entry
        return [], {"dataset": dataset["id"], "state": "not_scanned", "matches": None,
                    "fields_scanned": 0, "error_code": "RATE_LIMITED"}

    scanned = ml.fetch_catalog_concurrent(
        list(enumerate(datasets, 1)),
        _scan_one,
        cancel_event=cancel_event,
        on_cancelled=_cancelled_one,
        stagger=0.005,
    )
    for matches, evidence in scanned:
        rows.extend(matches)
        catalogs.append(evidence)
    attempted = sum(row["state"] != "not_scanned" for row in catalogs)
    catalogs.extend({"dataset": dataset_id, "state": "unknown", "fields_scanned": 0, "matches": None}
                    for dataset_id in missing)

    lowered = (query or "").strip().lower()
    if sort_by == "pyramid-multiplier":
        rows.sort(key=lambda row: (row["pyramid_multiplier"] is None, -(row["pyramid_multiplier"] or 0),
                                   -(row["coverage"] or 0), row["id"]))
        ranking = "reported pyramid multiplier descending, then coverage, then id"
    else:
        rows.sort(key=lambda row: (row["id"].lower() != lowered, -(row["coverage"] or 0), row["id"]))
        ranking = "exact id, then coverage, then id"

    complete = _catalog_complete(cache_report) and all(row.get("complete") for row in catalogs)
    live_verified = complete and not cache_report.get("hit") and all(row["state"] == "verified" for row in catalogs)
    data = {"query": query, "region": args.region, "universe": args.universe, "delay": args.delay,
            "filters": filters, "datasets_scanned": attempted,
            "fields_scanned": sum(row["fields_scanned"] for row in catalogs), "count": len(rows),
            "fields": rows[:args.limit], "cache": cache_report, "ranking": ranking,
            "discovery": {"state": "verified" if live_verified else "unknown", "complete": complete,
                          "full_scope": not bool(wanted), "catalogs": catalogs, "missing_datasets": missing}}
    if not rows:
        if not complete:
            data["hint"] = "scan incomplete; no matches were observed in the available results"
        elif query:
            data["hint"] = "nothing matched; try --fuzzy or --any-term, or adjust the filters"
        else:
            data["hint"] = "nothing matched the filters in the available catalog records"
    return data


def cmd_catalog_inventory(args, sink):
    """Enumerate a complete, unfiltered scope with coverage and per-dataset evidence."""
    data = cmd_catalog_find(args, sink)
    catalogs = data["discovery"]["catalogs"]
    data["instrument_type"] = args.instrument_type
    data["dataset_count"] = len(catalogs)
    data["unknown_coverage_count"] = sum(row["coverage"] is None for row in data["fields"])
    for catalog in catalogs:
        if catalog.get("complete") and catalog.get("metadata", {}).get("hit"):
            catalog["state"] = "cached"
    return data


def cmd_catalog_concepts(args, _sink):
    """Group fields by shared tokens and show coverage side by side.

    The tool brings no vocabulary of its own: pass ``--ignore-words`` for the
    boilerplate tokens of the family you are looking at, and everything left is
    compared literally. Baking catalog knowledge into the source would encode one
    snapshot of the naming and rot silently, so the judgment stays here at the
    command line.
    """
    evidence = {}
    records = with_session(args, lambda s: capabilities.fetch_fields(
        s, region=args.region, universe=args.universe, delay=args.delay,
        instrument_type=args.instrument_type,
        dataset_ids=[args.dataset] if args.dataset else None,
        report=evidence,
    ))
    concepts = field_index.duplicate_concepts(
        records, ignore_words=args.ignore_words,
        min_members=args.min_members, min_spread=args.min_spread,
        field_type=args.field_type, drop_numeric=args.drop_numeric,
        tail_tokens=args.tail_tokens,
    )
    if args.search:
        # Rank concepts, not raw fields: the concept key is the thing being
        # asked about, and the member ids are folded into the description so a
        # query can hit either the grouping or a specific variant.
        haystack = [
            {
                "id": item["concept"],
                "description": " ".join(member["id"] for member in item["fields"]),
                "coverage": item["best_coverage"],
                "_concept": item,
            }
            for item in concepts
        ]
        ranked = field_search.search_records(
            haystack, args.search, limit=args.limit, fuzzy=args.fuzzy,
            match_all=not args.any_term,
        )
        concepts = []
        for hit in ranked:
            item = dict(hit["_concept"])
            item["score"] = hit["score"]
            item["matched_terms"] = hit["matched_terms"]
            concepts.append(item)
    limit = args.limit or len(concepts)
    data = {
        "region": args.region, "universe": args.universe, "delay": args.delay,
        "dataset": args.dataset,
        "ignore_words": list(args.ignore_words or []),
        "drop_numeric": bool(args.drop_numeric),
        "tail_tokens": args.tail_tokens,
        "capabilities": evidence,
        "fields_scanned": len(records),
        "concepts_with_variants": len(concepts),
        "shown": min(limit, len(concepts)),
        "concepts": concepts[:limit],
        "note": ("grouping is literal token matching after --ignore-words; "
                 "coverage_spread is best minus worst member"),
    }

    return data


def cmd_catalog_verify(args, _sink):
    """Check field identifiers against the live catalog, quota-free.

    This is the check that catches a name typed from memory. Such a name is not
    an operator, so the operator catalog cannot see it, and the first symptom is
    a simulator error after the submission has already been spent.
    """
    wanted = []
    for chunk in args.fields or []:
        for piece in chunk.replace(",", " ").split():
            if piece and piece not in wanted:
                wanted.append(piece)
    if not wanted:
        raise CliError("USAGE", "nothing to verify",
                       "pass --fields with one or more field ids, comma or space separated")

    evidence = {}
    known = with_session(args, lambda s: field_index.field_ids(
        capabilities.fetch_fields(
            s, region=args.region, universe=args.universe, delay=args.delay,
            instrument_type=args.instrument_type, report=evidence,
        )
    ))
    verified = evidence.get("state") == "verified"
    unknown = [name for name in wanted if name not in known] if verified else list(wanted)
    found = [name for name in wanted if name in known] if verified else []
    data = {
        "region": args.region, "universe": args.universe, "delay": args.delay,
        "capabilities": evidence,
        "catalog_size": len(known),
        "checked": len(wanted),
        "found": found,
        "unknown": unknown,
        "verdict": "unverified_catalog" if not verified else "ok" if not unknown else "unknown_fields",
    }
    if unknown and args.strict:
        raise CliError(
            "INVALID_INPUT",
            f"catalog could not verify field name(s): {', '.join(unknown)}",
            "run `catalog concepts --search <word>` to see the real variants for that idea",
            details=data,
        )

    return data


def cmd_catalog_unused(args, _sink):
    """Count cached fields across scopes that the latest ledger has not referenced."""
    from . import mine

    fields = mine.load_catalog(all_scopes=True)
    if not fields:
        raise CliError(
            "INVALID_INPUT", "no cached catalog fields; run `catalog fields` first",
            "run `python research_cli.py catalog fields <DATASET>` to populate the local catalog cache",
        )
    used_fields = mine.used_identifiers(getattr(args, "registry", None)) & fields.keys()
    bound_count = sum(row["source"]["account_state"] == "matched" for row in fields.values())

    by_dataset = {}
    for field_id, row in fields.items():
        dataset = row["dataset"]
        bucket = by_dataset.setdefault(dataset, {"dataset": dataset, "fields": 0,
                                                 "used": 0, "unused": []})
        bucket["fields"] += 1
        if field_id in used_fields:
            bucket["used"] += 1
        else:
            bucket["unused"].append({"id": field_id,
                                     "coverage": row["coverage"],
                                     "description": row["description"][:70]})

    rows = []
    for dataset, bucket in by_dataset.items():
        sample = sorted(bucket["unused"], key=lambda r: -(r["coverage"] or 0))
        rows.append({"dataset": dataset,
                     "fields": bucket["fields"],
                     "used": bucket["used"],
                     "unused": len(bucket["unused"]),
                     "unused_coverage_median": None if not sample else round(
                         sorted([r["coverage"] or 0 for r in sample])[len(sample) // 2], 3),
                     "top_unused": sample[: args.top]})
    rows.sort(key=lambda r: -r["unused"])
    return {"catalog_fields": len(fields), "used_fields": len(used_fields),
            "unused_fields": len(fields) - len(used_fields),
            "catalog_evidence": {"account_matched": bound_count,
                                 "account_unknown": len(fields) - bound_count,
                                 "live_verified": False},
            "datasets": rows}


def cmd_catalog_categories(args, _sink):
    """List data categories with field and alpha counts indicating namespace crowding."""
    cache_report = {}
    categories = ml.fetch_data_categories(
        _catalog_access(args), region=args.region, universe=args.universe, delay=args.delay,
        report=cache_report)
    data = {
        "region": args.region, "universe": args.universe, "delay": args.delay,
        "count": len(categories), "categories": categories, "cache": cache_report,
        "note": "alphaCount is a crowding signal: higher means more mined",
    }

    return data


def _fetch_raw_fields(session, args, dataset=None, search=""):
    return ml.get_datafields(
        session,
        instrument_type=getattr(args, "instrument_type", ml.DEFAULT_SETTINGS["instrumentType"]),
        region=getattr(args, "region", ml.DEFAULT_SETTINGS["region"]),
        delay=getattr(args, "delay", ml.DEFAULT_SETTINGS["delay"]),
        universe=getattr(args, "universe", ml.DEFAULT_SETTINGS["universe"]),
        dataset_id=dataset or "",
        search=search,
        limit=getattr(args, "limit", None),
    )


def _resolve_fields_by_id(session, args, field_ids):
    """Locate raw catalog records for specific field ids.

    Tries ``--dataset`` first, then point-lookups via ``GET /data-fields/{id}``,
    and finally walks the region's datasets if any id remains unresolved.
    """
    wanted = list(field_ids)
    found = []
    if getattr(args, "dataset", None):
        records = _fetch_raw_fields(session, args, dataset=args.dataset)
        by_id = {record.get("id"): record for record in records}
        found = [by_id[field_id] for field_id in wanted if field_id in by_id]
        remaining = [field_id for field_id in wanted if field_id not in by_id]
        if not remaining:
            return found, []
        wanted = remaining

    def _lookup_field(field_id, active_session):
        try:
            record = ml.get_datafield(active_session, field_id)
        except (ml.NotFound, ml.BrainError):
            return None
        if isinstance(record, dict) and record.get("id") == field_id:
            return record
        return None

    still_wanted = []
    with ml.worker_sessions(session, ml.DEFAULT_CATALOG_WORKERS, factory=ml.isolated_session) as get_worker_session:
        looked_up = ml.fetch_catalog_concurrent(wanted, lambda fid: _lookup_field(fid, get_worker_session()))
    for field_id, record in zip(wanted, looked_up):
        if record is not None:
            found.append(record)
        else:
            still_wanted.append(field_id)
    if not still_wanted:
        order = {field_id: index for index, field_id in enumerate(field_ids)}
        found.sort(key=lambda record: order.get(record.get("id"), len(order)))
        return found, []
    wanted = still_wanted

    datasets = ml.get_datasets(
        session,
        instrument_type=getattr(args, "instrument_type", ml.DEFAULT_SETTINGS["instrumentType"]),
        region=getattr(args, "region", ml.DEFAULT_SETTINGS["region"]),
        delay=getattr(args, "delay", ml.DEFAULT_SETTINGS["delay"]),
        universe=getattr(args, "universe", ml.DEFAULT_SETTINGS["universe"]),
    )
    dataset_ids = [dataset.get("id") for dataset in datasets if dataset.get("id")]
    wanted_set = set(wanted)
    seen_ids = set()
    seen_lock = threading.Lock()
    cancel_event = threading.Event()

    def _scan_dataset(dataset_id, active_session):
        records = _fetch_raw_fields(active_session, args, dataset=dataset_id)
        matched = []
        for record in records:
            field_id = record.get("id")
            if field_id in wanted_set:
                matched.append(record)
        if matched:
            with seen_lock:
                seen_ids.update(record["id"] for record in matched)
                if wanted_set.issubset(seen_ids):
                    cancel_event.set()
        return matched

    remaining = set(wanted)
    with ml.worker_sessions(session, ml.DEFAULT_CATALOG_WORKERS, factory=ml.isolated_session) as get_worker_session:
        scanned_batches = ml.fetch_catalog_concurrent(
            dataset_ids,
            lambda ds_id: _scan_dataset(ds_id, get_worker_session()),
            cancel_event=cancel_event,
        )
    for matched in scanned_batches:
        if not matched:
            continue
        for record in matched:
            field_id = record.get("id")
            if field_id in remaining:
                found.append(record)
                remaining.discard(field_id)
        if not remaining:
            break
    order = {field_id: index for index, field_id in enumerate(wanted)}
    found.sort(key=lambda record: order.get(record.get("id"), len(order)))
    return found, sorted(remaining)


def cmd_catalog_field_audit(args, sink):
    """Audit a field set's declared/inferred period, unit, and sign contract."""
    field_ids = [item.strip()
                 for item in (getattr(args, "fields", "") or "").split(",")
                 if item.strip()]
    if not field_ids and not getattr(args, "dataset", None):
        raise CliError(
            "USAGE", "field-audit needs --fields and/or --dataset",
            "e.g. `catalog field-audit --fields fnd6_newa1v1300_capx,"
            "fnd6_newa2v1300_oancf --operation ratio`")

    def work(session):
        if field_ids:
            return _resolve_fields_by_id(session, args, field_ids)
        return _fetch_raw_fields(session, args), []

    raw_records, missing = with_session(args, work)
    if not raw_records:
        raise CliError(
            "NOT_FOUND", "no matching datafields",
            "check the field ids and the region/universe/delay; field listing is "
            "quota-free, so a wrong id costs a retry rather than a simulation")

    document = field_contract.audit_fields(
        raw_records, operation=getattr(args, "operation", None))
    document["catalog"] = {
        "region": getattr(args, "region", ml.DEFAULT_SETTINGS["region"]),
        "universe": getattr(args, "universe", ml.DEFAULT_SETTINGS["universe"]),
        "delay": getattr(args, "delay", ml.DEFAULT_SETTINGS["delay"]),
        "instrument_type": getattr(args, "instrument_type", ml.DEFAULT_SETTINGS["instrumentType"]),
    }
    if field_ids:
        document["requested_fields"] = field_ids
    if missing:
        document["missing_fields"] = missing

    return document


_VIRGIN_META_TOKENS = (
    "cusip", "ric", "isin", "sedol", "name", "country", "sector",
    "industry", "asset_class", "theme", "timestamp", "currency",
)


def _is_virgin_meta_field(field_id: str) -> bool:
    low = str(field_id or "").lower()
    return any(tok in low for tok in _VIRGIN_META_TOKENS)


def rank_virgin_datasets(
    datasets: list[dict],
    *,
    max_ac: int = 100,
    min_cov: float = 0.65,
    exclude_datasets: set[str] | None = None,
    categories: set[str] | None = None,
    region: str | None = None,
    pyramid_snapshot: dict | None = None,
) -> list[dict]:
    """Filter and rank low-crowding virgin datasets by intrinsic fertility, coverage, and official pyramid gap."""
    excluded = {str(x).lower() for x in (exclude_datasets or ())}
    want_cats = {str(x).lower() for x in (categories or ())}
    lit_map = (pyramid_snapshot or {}).get("lit") or {}
    two_map = (pyramid_snapshot or {}).get("two_of_three") or {}
    one_map = (pyramid_snapshot or {}).get("one_of_three") or {}
    mult_map = (pyramid_snapshot or {}).get("multipliers") or {}
    reg_up = str(region or "").upper()
    ranked = []
    for ds in datasets:
        did = str(ds.get("id") or "")
        if not did or did.lower() in excluded:
            continue
        cov = ds.get("coverage")
        ac = ds.get("alphaCount")
        uc = ds.get("userCount")
        fc = ds.get("fieldCount")
        dcov = ds.get("dateCoverage")
        if type(cov) not in (int, float) or cov < min_cov:
            continue
        if type(fc) is int and fc < 1:
            continue
        ac_int = int(ac) if isinstance(ac, int) and ac >= 0 else 0
        uc_int = int(uc) if isinstance(uc, int) and uc >= 0 else None
        if ac_int > max_ac:
            continue
        cat_id = str((ds.get("category") or {}).get("id") or "").lower()
        if want_cats and cat_id not in want_cats:
            continue
        vs = ds.get("valueScore")
        vs_f = float(vs) if isinstance(vs, (int, float)) and vs > 0 else 1.0
        pyr_key = f"{reg_up}/D1/{cat_id.upper()}" if (reg_up and cat_id) else ""
        py = mult_map.get(pyr_key) if (pyr_key and pyr_key in mult_map) else ds.get("pyramidMultiplier")
        py_f = float(py) if isinstance(py, (int, float)) and py > 0 else 1.0
        ypu = round(ac_int / max(1, uc_int), 2) if uc_int is not None else None
        fertility_bonus = (1.0 + 0.12 * min(2.5, math.log1p(ypu))) if (ypu is not None and uc_int and uc_int > 0) else 1.0
        dur_mult = 0.35 if (isinstance(dcov, (int, float)) and 0 < dcov < 0.85) else 1.0
        pyr_status = None
        pyr_gap_bonus = 1.0
        if pyr_key and pyramid_snapshot:
            if pyr_key in two_map:
                pyr_status = "GAP_2/3"
                pyr_gap_bonus = 1.45
            elif pyr_key in one_map:
                pyr_status = "GAP_1/3"
                pyr_gap_bonus = 1.25
            elif pyr_key in lit_map:
                pyr_status = f"LIT({lit_map[pyr_key]})"
                pyr_gap_bonus = 0.72
            else:
                pyr_status = "BLANK_0/3"
                pyr_gap_bonus = 1.10
        base_denom = math.log(2 + ac_int) * (1.0 + 0.10 * math.log1p(uc_int) if uc_int is not None else 1.0)
        score = round(vs_f * py_f * float(cov) * fertility_bonus * dur_mult * pyr_gap_bonus / base_denom, 4)
        entry = {
            "id": did,
            "name": ds.get("name"),
            "category": cat_id,
            "alpha_count": ac_int,
            "user_count": uc_int,
            "yield_per_user": ypu,
            "field_count": fc,
            "coverage": round(float(cov), 3),
            "date_coverage": round(float(dcov), 3) if isinstance(dcov, (int, float)) else None,
            "value_score": vs_f,
            "pyramid_multiplier": py_f,
            **({"pyramid_status": pyr_status} if pyr_status is not None else {}),
            "themes": [t.get("id") for t in (ds.get("themes") or []) if isinstance(t, dict) and t.get("id")],
            "virgin_score": score,
        }
        ranked.append(entry)
    ranked.sort(key=lambda r: (-r["virgin_score"], r["alpha_count"], -r["coverage"]))
    return ranked


def filter_virgin_fields(
    fields: list[dict],
    *,
    min_cov: float = 0.50,
    max_ac: int = 100,
    crowded_ids: set[str] | None = None,
    include_meta: bool = False,
    limit: int = 8,
) -> list[dict]:
    """Keep high-coverage MATRIX/VECTOR virgin fields, dropping ID/categorical and crowded fields."""
    blocked = set(crowded_ids or ())
    out = []
    for f in fields:
        fid = str(f.get("id") or "")
        if not fid or fid in blocked:
            continue
        if not include_meta and _is_virgin_meta_field(fid):
            continue
        tp = str(f.get("type") or "MATRIX").upper()
        if tp not in ("MATRIX", "VECTOR"):
            continue
        cov = f.get("coverage")
        if type(cov) not in (int, float) or cov < min_cov:
            continue
        ac = f.get("alphaCount")
        ac_int = int(ac) if isinstance(ac, int) and ac >= 0 else 0
        if ac_int > max_ac:
            continue
        uc = f.get("userCount")
        uc_int = int(uc) if isinstance(uc, int) and uc >= 0 else None
        dcov = f.get("dateCoverage")
        opp = field_opportunity(f)
        out.append({
            "id": fid,
            "type": tp,
            "coverage": round(float(cov), 3),
            "date_coverage": round(float(dcov), 3) if isinstance(dcov, (int, float)) else None,
            "alpha_count": ac_int,
            "user_count": uc_int,
            "yield_per_user": round(ac_int / max(1, uc_int), 2) if uc_int is not None else None,
            "opportunity": round(float(opp), 4) if opp is not None else None,
            "description": (f.get("description") or "")[:90],
        })
    out.sort(key=lambda r: (-(r["opportunity"] or 0.0), r["alpha_count"], -r["coverage"]))
    return out[: max(0, int(limit))]


def _discover_catalog_datasets(
    args,
    *,
    region: str,
    universe: str,
    exclude_categories: set[str] | None = None,
    min_ac: int = 0,
    max_ac: int,
    min_cov: float,
    exclude_datasets: set[str] | None,
    categories: set[str] | None,
    limit_ds: int,
    fields_per_ds: int,
    with_fields: bool,
    include_meta: bool,
    include_crowded: bool,
    field_cov_offset: float,
    field_fetch_limit: int,
    type_filter: str = "ALL",
):
    """Fetch, filter, rank, and concurrently attach fields for catalog discovery commands."""
    from . import crowded_fields as crowded_mod

    cache_report = {}
    access = _catalog_access(args)
    datasets = ml.get_datasets(
        access,
        instrument_type=args.instrument_type,
        region=region,
        delay=args.delay,
        universe=universe,
        limit=None,
        report=cache_report,
    )
    excl_cats = {str(x).lower() for x in (exclude_categories or ())}
    if excl_cats or min_ac > 0:
        datasets = [
            ds for ds in datasets
            if str((ds.get("category") or {}).get("id") or "").lower() not in excl_cats
            and (int(ds.get("alphaCount") or 0) >= min_ac)
        ]

    pyr_snap = None
    try:
        import cache_store
        import research_paths
        snap_p = Path(research_paths.research_dir()) / "pyramid-gaps-live.json"
        if snap_p.is_file():
            loaded_snap, snap_err = cache_store.load_json(snap_p)
            if not snap_err and isinstance(loaded_snap, dict):
                pyr_snap = loaded_snap
    except Exception:
        pyr_snap = None

    ranked = rank_virgin_datasets(
        datasets,
        max_ac=max_ac,
        min_cov=min_cov,
        exclude_datasets=exclude_datasets,
        categories=categories or None,
        region=region,
        pyramid_snapshot=pyr_snap,
    )
    selected = ranked[:limit_ds]

    crowded_ids: set[str] = set()
    if not include_crowded:
        crowded_ids = set(crowded_mod.load_crowded_fields(region=region).keys())

    if with_fields and selected:
        min_field_cov = max(0.45, min_cov - field_cov_offset)

        def _fetch_fields(ds):
            raw_fields = ml.get_datafields(
                access,
                instrument_type=args.instrument_type,
                region=region,
                delay=args.delay,
                universe=universe,
                dataset_id=ds["id"],
                limit=field_fetch_limit,
            )
            if type_filter != "ALL":
                raw_fields = [f for f in raw_fields if str(f.get("type") or "").upper() == type_filter]
            return filter_virgin_fields(
                raw_fields,
                min_cov=min_field_cov,
                max_ac=max_ac,
                crowded_ids=crowded_ids,
                include_meta=include_meta,
                limit=fields_per_ds,
            )

        for ds, filtered_fields in zip(selected, ml.fetch_catalog_concurrent(selected, _fetch_fields)):
            ds["fields"] = filtered_fields

    return ranked, selected, crowded_ids, cache_report


def cmd_catalog_virgin(args, _sink):
    """Discover low-crowding virgin datasets and high-coverage MATRIX/VECTOR fields."""
    exclude_ds = {x.strip() for x in (getattr(args, "exclude_datasets", None) or []) if x.strip()}
    cats = {x.strip() for x in (getattr(args, "categories", None) or []) if x.strip()}
    max_ac = int(getattr(args, "max_ac", 100) if getattr(args, "max_ac", None) is not None else 100)
    min_cov = float(getattr(args, "min_cov", 0.65) if getattr(args, "min_cov", None) is not None else 0.65)
    limit_ds = int(getattr(args, "limit_datasets", 15) or 15)
    fields_per_ds = int(getattr(args, "fields_per_dataset", 8) or 8)
    with_fields = not bool(getattr(args, "no_fields", False))
    include_meta = bool(getattr(args, "include_meta", False))
    include_crowded = bool(getattr(args, "include_crowded", False))

    ranked, selected, crowded_ids, cache_report = _discover_catalog_datasets(
        args,
        region=args.region,
        universe=args.universe,
        exclude_categories=None,
        min_ac=0,
        max_ac=max_ac,
        min_cov=min_cov,
        exclude_datasets=exclude_ds,
        categories=cats or None,
        limit_ds=limit_ds,
        fields_per_ds=fields_per_ds,
        with_fields=with_fields,
        include_meta=include_meta,
        include_crowded=include_crowded,
        field_cov_offset=0.15,
        field_fetch_limit=50,
        type_filter="ALL",
    )

    return {
        "region": args.region,
        "universe": args.universe,
        "delay": args.delay,
        "max_ac": max_ac,
        "min_cov": min_cov,
        "total_matching_datasets": len(ranked),
        "returned_datasets": len(selected),
        "crowded_fields_excluded": len(crowded_ids),
        "datasets": selected,
        "cache": cache_report,
    }


_DEFAULT_SCOUT_EXCLUDED_CATEGORIES = frozenset({"model", "other"})
_KNOWN_BAD_DATASETS_BY_REGION = {
    "CHN": frozenset({"china_funda_data"}),
    "GLB": frozenset({"techindi_model", "fundamental17"}),
}


def build_scout_spec_arms(
    datasets: list[dict],
    *,
    region: str,
    universe: str,
    delay: int = 1,
    neutralization: str = "SUBINDUSTRY",
    decay: int = 10,
    truncation: float = 0.08,
    backfill_window: int = 63,
    label_prefix: str = "scout",
) -> list[dict]:
    """Build lean zero-centered Stage-1 FASTEXPR exploration arms from scouted fields."""
    reg = str(region or "USA").upper()
    univ = str(universe or "TOP3000").upper()
    neu = str(neutralization or "SUBINDUSTRY").upper()
    arms: list[dict] = []
    seen_ids: set[str] = set()
    for ds in datasets:
        ds_id = str(ds.get("id") or "ds")
        cat = str(ds.get("category") or "cat")
        for field in ds.get("fields") or []:
            fid = str(field.get("id") or "")
            if not fid or fid in seen_ids:
                continue
            seen_ids.add(fid)
            ftype = str(field.get("type") or "MATRIX").upper()
            inner = f"vec_avg({fid})" if ftype == "VECTOR" else fid
            core = f"group_rank(ts_backfill({inner}, {int(backfill_window)}), industry) - 0.5"
            expr = f"group_neutralize({core}, country)" if reg == "GLB" else core
            arms.append({
                "label": f"{label_prefix}_{reg.lower()}_{cat[:3]}_{ds_id[:8]}_{fid[:24]}",
                "dataset": ds_id,
                "category": cat,
                "field_id": fid,
                "field_type": ftype,
                "expression": expr,
                "settings": {
                    "region": reg,
                    "universe": univ,
                    "delay": int(delay),
                    "neutralization": neu,
                    "decay": int(decay),
                    "truncation": float(truncation),
                    "testPeriod": "P1Y",
                },
            })
    return arms


def cmd_catalog_scout(args, _sink):
    """Scout blank-pyramid datasets/fields for Field Scout subagents and optionally emit a lean spec."""
    reg = str(args.region).upper()
    univ = str(args.universe).upper()
    type_filter = str(getattr(args, "type_filter", "ALL") or "ALL").upper()
    if type_filter not in ("ALL", "MATRIX", "VECTOR"):
        raise CliError("INVALID_INPUT", f"invalid --type-filter: {type_filter}",
                       "use ALL, MATRIX, or VECTOR")

    want_cats = {x.strip().lower() for x in (getattr(args, "categories", None) or []) if x.strip()}
    excl_cats = {x.strip().lower() for x in (getattr(args, "exclude_categories", None) or []) if x.strip()}
    if not want_cats and not getattr(args, "include_all_categories", False):
        excl_cats |= set(_DEFAULT_SCOUT_EXCLUDED_CATEGORIES)
    excl_ds = {x.strip().lower() for x in (getattr(args, "exclude_datasets", None) or []) if x.strip()}
    if not getattr(args, "include_known_bad", False):
        excl_ds |= set(_KNOWN_BAD_DATASETS_BY_REGION.get(reg, ()))

    import os as _os
    import research_paths
    import workspace_db

    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    lease_owner = str(getattr(args, "lease_owner", None) or "").strip() or None
    lease_ttl = float(getattr(args, "lease_ttl", 0.0) or 0.0)
    effective_owner = lease_owner or (f"scout:{_os.getpid()}" if lease_ttl > 0 else "")

    closed_datasets_from_beliefs: set[str] = set()
    closed_skeletons_by_ds: dict[str, list[dict]] = {}
    leased_by_peers: set[str] = set()
    if workspace_db.db_path(rdir).exists():
        for bel in workspace_db.list_beliefs(status="ACTIVE", region=reg, evaluate_reopen=True, limit=500, research_dir=rdir):
            if bel.get("reopen_eligible") or bel.get("verdict") not in workspace_db.BLOCKING_BELIEF_VERDICTS:
                continue
            if bel.get("universe") and bel["universe"].upper() != univ:
                continue
            if int(bel.get("delay", -1)) >= 0 and int(bel["delay"]) != int(args.delay):
                continue
            ds_id = str(bel.get("dataset_id") or "").strip().lower()
            skel_h = str(bel.get("skeleton_hash") or "").strip()
            if ds_id and not skel_h:
                closed_datasets_from_beliefs.add(ds_id)
            elif ds_id and skel_h:
                closed_skeletons_by_ds.setdefault(ds_id, []).append({
                    "belief_id": bel["belief_id"],
                    "skeleton_hash": skel_h,
                    "skeleton_sample": bel.get("skeleton_sample"),
                    "verdict": bel["verdict"],
                    "reason": bel.get("reason"),
                })
        for lease in workspace_db.list_scope_leases(
            region=reg, universe=univ, delay=int(args.delay), active_only=True, research_dir=rdir
        ):
            if not effective_owner or lease["owner_id"] != effective_owner:
                leased_by_peers.add(str(lease["dataset_id"]).lower())

    excl_ds |= closed_datasets_from_beliefs | leased_by_peers

    min_ac = int(getattr(args, "min_ac", 0) or 0)
    max_ac = int(getattr(args, "max_ac", 500) if getattr(args, "max_ac", None) is not None else 500)
    min_cov = float(getattr(args, "min_cov", 0.60) if getattr(args, "min_cov", None) is not None else 0.60)
    limit_ds = int(getattr(args, "limit_datasets", 12) or 12)
    fields_per_ds = int(getattr(args, "fields_per_dataset", 10) or 10)
    include_meta = bool(getattr(args, "include_meta", False))
    include_crowded = bool(getattr(args, "include_crowded", False))
    no_fields = bool(getattr(args, "no_fields", False))

    ranked, selected, crowded_ids, cache_report = _discover_catalog_datasets(
        args,
        region=reg,
        universe=univ,
        exclude_categories=excl_cats,
        min_ac=min_ac,
        max_ac=max_ac,
        min_cov=min_cov,
        exclude_datasets=excl_ds,
        categories=want_cats or None,
        limit_ds=limit_ds,
        fields_per_ds=fields_per_ds,
        with_fields=not no_fields,
        include_meta=include_meta,
        include_crowded=include_crowded,
        field_cov_offset=0.10,
        field_fetch_limit=100,
        type_filter=type_filter,
    )

    acquired_leases = []
    if lease_ttl > 0 and selected:
        kept_selected = []
        for ds_row in selected:
            ds_id = str(ds_row.get("id") or "").strip().lower()
            if not ds_id:
                continue
            lres = workspace_db.acquire_scope_lease(
                region=reg,
                universe=univ,
                delay=int(args.delay),
                dataset_id=ds_id,
                owner_id=effective_owner,
                ttl_seconds=lease_ttl,
                note="catalog scout",
                research_dir=rdir,
            )
            if lres.get("acquired"):
                acquired_leases.append(lres["lease"])
                kept_selected.append(ds_row)
            else:
                leased_by_peers.add(ds_id)
        selected = kept_selected

    for ds_row in selected:
        ds_id = str(ds_row.get("id") or "").strip().lower()
        if ds_id in closed_skeletons_by_ds:
            ds_row["closed_skeletons"] = closed_skeletons_by_ds[ds_id]

    emitted_spec = None
    arms = [] if no_fields else build_scout_spec_arms(
        selected,
        region=reg,
        universe=univ,
        delay=args.delay,
        neutralization=getattr(args, "neutralization", "SUBINDUSTRY") or "SUBINDUSTRY",
        decay=int(getattr(args, "decay", 10) or 10),
        truncation=float(getattr(args, "truncation", 0.08) or 0.08),
        backfill_window=int(getattr(args, "backfill_window", 63) or 63),
        label_prefix=getattr(args, "label_prefix", "scout") or "scout",
    )
    emit_path = getattr(args, "emit_spec", None)
    if emit_path:
        if no_fields:
            raise CliError("INVALID_INPUT", "--emit-spec cannot be combined with --no-fields",
                           "omit --no-fields when emitting a starter scout spec")
        out_path = Path(emit_path).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                "generator": "catalog scout",
                "region": reg,
                "universe": univ,
                "delay": int(args.delay),
                "type_filter": type_filter,
                "excluded_categories": sorted(excl_cats),
                "excluded_datasets": sorted(excl_ds),
            },
            "arms": arms,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        emitted_spec = str(out_path)

    return {
        "region": reg,
        "universe": univ,
        "delay": int(args.delay),
        "type_filter": type_filter,
        "with_fields": not no_fields,
        "excluded_categories": sorted(excl_cats),
        "excluded_datasets": sorted(excl_ds),
        "belief_closed_datasets_excluded": sorted(closed_datasets_from_beliefs),
        "peer_leased_datasets_excluded": sorted(leased_by_peers),
        "acquired_leases": acquired_leases,
        "crowded_fields_excluded": len(crowded_ids),
        "total_matching_datasets": len(ranked),
        "returned_datasets": len(selected),
        "candidate_field_count": len(arms),
        "emitted_spec": emitted_spec,
        "datasets": selected,
        "cache": cache_report,
    }
