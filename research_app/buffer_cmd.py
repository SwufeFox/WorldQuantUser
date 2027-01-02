"""A shelf for alphas that passed the submission checks but were not submitted.

Why this exists: a candidate that clears every platform check is finished work, and
submitting it is irreversible. Two things make "hold it" the right default:

* the platform's self-correlation is measured against a snapshot, so a candidate that
  is independent today may collide after a few more submissions - the value of a held
  alpha decays as the book grows;
* a book wants timing. A candidate may offer a return profile the book could need
  later; holding it preserves the choice of when to submit.

So each entry stores the evidence *as it was when the alpha was shelved*, including
the book size at that moment. `shelf list` reports both the stored value and how
stale it is, and `alpha submit` re-checks before spending the irreversible step.

The shelf is stored transactionally in SQLite WAL (`workspace.db` tables
`shelf_events` and `shelf_entries`, keyed by the shelf store name so `--buffer`
still isolates alt shelves) with automatic one-time import of any legacy
`submit-buffer.jsonl` file on disk. Each mutation appends an immutable audit
event (`shelved`, `status_synced`, `consumed`, `dropped`) and updates the
materialized entry row in a single `BEGIN IMMEDIATE` transaction.
"""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import ExitStack
from datetime import datetime, UTC
from pathlib import Path

import alpha_registry
import alpha_unit
import cache_store
from check_evidence import normalize_checks, summarize_checks
import expression_lint
import fastexpr_ast
import machine_lib as ml
import registry_index
import research_paths
import workspace_db

from . import pp_budget
from .runtime import CliError, with_session

BUFFER_FILENAME = "submit-buffer.jsonl"
SEEDS_FILENAME = "seeds.jsonl"
SEED_CATEGORIES = ("ANALYST", "FUNDAMENTAL", "PRICE_VOLUME", "SENTIMENT", "VOLUME")
DEFAULT_BANNED_DATASETS = frozenset({
    "cn_stock_sentiment",
    "china_stock_funda",
    "china_funda_data",
    "shortinterest29",
    "institutions20",
    "option3",
})
_BANNED_FIELD_HINTS: dict[str, tuple[str, ...]] = {
    "cn_stock_sentiment": (
        "cn_stock_sentiment",
        "chinese_word",
        "non_chinese",
        "main_text_word",
        "sentiment_numeric_label",
        "qa_session_",
        "total_emoji",
        "bullish_sentiment",
        "bearish_sentiment",
        "industry_term",
        "effective_word",
        "redistribut",
        "headline_sentiment",
        "headline_word",
    ),
    "china_stock_funda": ("china_stock_funda", "cn_stock_funda"),
    "china_funda_data": ("china_funda_data", "cn_funda_"),
    "shortinterest29": ("shrt29_", "shortinterest29"),
    "institutions20": ("inst20_", "institutions20"),
    "option3": ("opt3_", "option3"),
}

_CATEGORY_TO_SEED: dict[str, str] = {
    "ANALYST": "ANALYST",
    "EARNINGS": "ANALYST",
    "FUNDAMENTAL": "FUNDAMENTAL",
    "MACRO": "FUNDAMENTAL",
    "INSIDERS": "FUNDAMENTAL",
    "INSTITUTIONS": "FUNDAMENTAL",
    "SENTIMENT": "SENTIMENT",
    "NEWS": "SENTIMENT",
    "VOLUME": "VOLUME",
    "SHORTINTEREST": "VOLUME",
    "OPTION": "VOLUME",
    "PRICE_VOLUME": "PRICE_VOLUME",
    "PV": "PRICE_VOLUME",
    "MODEL": "PRICE_VOLUME",
    "OTHER": "PRICE_VOLUME",
    "RISK": "PRICE_VOLUME",
}


def normalize_seed_category(raw_category: str | None, *, pyramid: str | None = None) -> str:
    """Map an arbitrary dataset/pyramid category onto BRAIN's five writable ``SEED_CATEGORIES``."""
    for token in (raw_category, str(pyramid or "").rsplit("/", 1)[-1] if pyramid else None):
        cleaned = str(token or "").strip().upper()
        if cleaned in SEED_CATEGORIES:
            return cleaned
        if cleaned in _CATEGORY_TO_SEED:
            return _CATEGORY_TO_SEED[cleaned]
    return "PRICE_VOLUME"


def _resolve_candidate_train_bounds(entries, latest, candidate_ids, *, strict_on_invalid: bool = False) -> dict[str, str]:
    """Resolve exclusive training cutoff dates from registry ``out_of_sample`` or explicit shelf ``train_end``."""
    from datetime import date
    from . import book_state

    bounds: dict[str, str] = {}
    if latest:
        try:
            bounds, _ = book_state.test_boundaries(latest, candidate_ids)
        except ValueError as exc:
            if strict_on_invalid:
                raise CliError(
                    "INVALID_INPUT",
                    str(exc),
                    "check the recorded test start date in the selected registry",
                ) from exc
    by_id = {
        e.get("alpha_id"): e
        for e in (entries or ())
        if isinstance(e, dict) and isinstance(e.get("alpha_id"), str)
    }
    for aid in candidate_ids:
        if aid in bounds:
            continue
        raw_end = (by_id.get(aid) or {}).get("train_end")
        if isinstance(raw_end, str) and raw_end.strip():
            try:
                bounds[aid] = date.fromisoformat(raw_end.strip()[:10]).isoformat()
            except ValueError:
                pass
    return bounds

#: Above this, the platform would refuse the submission.
GATE = 0.70


def buffer_path(args=None):
    """Resolve the shelf store reference, honouring ``--buffer`` for tests and alt workspaces."""
    explicit = getattr(args, "buffer", None) if args is not None else None
    if explicit:
        return research_paths.resolve_request_path(explicit)
    return Path(research_paths.research_dir()) / BUFFER_FILENAME


def _append_batch(path, candidate_events):
    """Append a batch of shelf events atomically inside one SQLite WAL transaction."""
    return workspace_db.append_shelf_events(path, candidate_events)


def _append(path, event):
    """Append one shelf event atomically under SQLite WAL dedupe/transition guards."""
    return _append_batch(path, [event])[0]


def consume_submission(args, selection_id=None, *, current=None, checks=None):
    """Consume only an open matching shelf entry; repeats have no effect."""
    path = buffer_path(args)
    if current is not None:
        recorded = _record_platform_status(path, args.alpha_id, current, checks=checks,
                                           selection_id=selection_id)
        return {"complete": True, "consumed": recorded, "path": str(path), "status": "SUBMITTED"}
    if not workspace_db.has_shelf_entries(path):
        return {"complete": True, "consumed": False, "reason": "not shelved"}
    written = _append(path, {"event": "consumed", "alpha_id": args.alpha_id,
                             "at": datetime.now(UTC).isoformat(),
                             "selection_id": selection_id})
    return {"complete": True, "consumed": written, "path": str(path)}


def _build_platform_status_event(alpha_id, current, *, checks=None, selection_id=None):
    """Validate platform alpha payload and build a ``status_synced`` event without writing."""
    status = current.get("status")
    if not isinstance(status, str) or not status.strip() or current.get("id") not in (None, alpha_id):
        raise CliError("SERVICE_ERROR", f"cannot verify platform status for {alpha_id}",
                       "re-run shelf sync when BRAIN returns the requested alpha and its status")
    status = status.upper()
    event = {"event": "status_synced", "alpha_id": alpha_id, "platform_status": status,
             "status": "SUBMITTED" if status == "ACTIVE" else status,
             "at": datetime.now(UTC).isoformat()}
    if current.get("dateSubmitted"):
        event["date_submitted"] = current["dateSubmitted"]
    if selection_id:
        event["selection_id"] = selection_id
    observed = {**normalize_checks(ml._extract_checks(current)), **normalize_checks(checks)}
    for name, key in (("SELF_CORRELATION", "self_correlation"), ("PROD_CORRELATION", "production_correlation")):
        value = (observed.get(name) or {}).get("value")
        if value is not None:
            event[key] = value
    return event


def _record_platform_status(path, alpha_id, current, *, checks=None, selection_id=None):
    event = _build_platform_status_event(alpha_id, current, checks=checks, selection_id=selection_id)
    return _append(path, event)


_SHELF_SYNC_LOCK_BATCH = 64


def cmd_shelf_sync(args, _sink):
    """Refresh the shelf's status from BRAIN without submitting anything."""
    from .alphas import _submission_path

    path = buffer_path(args)
    if getattr(args, "all", False):
        ids = workspace_db.list_shelf_alpha_ids(path)
    else:
        ids = [entry["alpha_id"] for entry in open_shelf(path)]

    if not ids:
        return {"path": str(path), "count": 0, "updated": 0, "complete": True, "rows": []}

    results = {}
    valid_ids = []
    for alpha_id in ids:
        if not ml.valid_simulation_id(alpha_id):
            exc = CliError("INVALID_INPUT", "invalid Alpha ID in shelf history",
                           "check the stored shelf entry before retrying")
            results[alpha_id] = {"alpha_id": alpha_id,
                                 "error": {"code": getattr(exc, "code", "SERVICE_ERROR"),
                                           "message": str(exc)}}
        else:
            valid_ids.append(alpha_id)

    def summarize():
        rows = [results[alpha_id] for alpha_id in ids]
        return {"path": str(path), "count": len(ids), "updated": sum(row.get("updated", False) for row in rows),
                "complete": all("error" not in row for row in rows), "rows": rows}

    if not valid_ids:
        return summarize()

    workers = max(1, min(int(getattr(args, "workers", 4) or 4), 8, len(valid_ids)))

    def work(session):
        fetched_raw, fetch_errors, auth_error = ml.run_worker_fanout(
            session,
            ((alpha_id, alpha_id) for alpha_id in valid_ids),
            ml.fetch_alpha_metrics,
            max_workers=workers,
            factory=ml.isolated_session,
            abort_on=ml.AuthError,
            capture_on=(ml.BrainError, CliError, OSError, cache_store.CacheError, ValueError),
        )
        if auth_error is not None:
            raise auth_error
        fetched = {alpha_id: value for alpha_id, value in fetched_raw.items() if value is not None}
        for alpha_id, exc in fetch_errors.items():
            results[alpha_id] = {"alpha_id": alpha_id,
                                 "error": {"code": getattr(exc, "code", "SERVICE_ERROR"),
                                           "message": str(exc)}}

        pending_pairs = []
        for alpha_id in valid_ids:
            if alpha_id not in fetched:
                continue
            current = fetched[alpha_id]
            try:
                event = _build_platform_status_event(alpha_id, current)
            except (ml.BrainError, CliError, OSError, cache_store.CacheError, ValueError) as exc:
                results[alpha_id] = {"alpha_id": alpha_id,
                                     "error": {"code": getattr(exc, "code", "SERVICE_ERROR"),
                                               "message": str(exc)}}
            else:
                pending_pairs.append((alpha_id, event))
                results[alpha_id] = {"alpha_id": alpha_id, "platform_status": current["status"], "updated": False}

        # Lock submission journals in bounded sorted chunks to avoid FD exhaustion on large
        # `--all` syncs and isolate a single busy submission from failing unrelated alphas.
        sorted_pairs = sorted(pending_pairs, key=lambda pair: pair[0])
        for start in range(0, len(sorted_pairs), _SHELF_SYNC_LOCK_BATCH):
            chunk = sorted_pairs[start:start + _SHELF_SYNC_LOCK_BATCH]
            locked_ids = []
            locked_events = []
            with ExitStack() as stack:
                for alpha_id, event in chunk:
                    try:
                        stack.enter_context(cache_store.file_lock(str(_submission_path(alpha_id)) + ".lock"))
                    except (OSError, cache_store.CacheError) as exc:
                        results[alpha_id] = {"alpha_id": alpha_id,
                                             "error": {"code": getattr(exc, "code", "SERVICE_ERROR"),
                                                       "message": str(exc)}}
                    else:
                        locked_ids.append(alpha_id)
                        locked_events.append(event)
                if locked_events:
                    try:
                        written_flags = _append_batch(path, locked_events)
                    except (OSError, cache_store.CacheError, ValueError, sqlite3.Error) as exc:
                        error = {"code": getattr(exc, "code", "SERVICE_ERROR"), "message": str(exc)}
                        for alpha_id in locked_ids:
                            results[alpha_id] = {"alpha_id": alpha_id, "error": dict(error)}
                    else:
                        for alpha_id, written in zip(locked_ids, written_flags):
                            results[alpha_id]["updated"] = written

        return summarize()

    return with_session(args, work)


def _book_evidence(args, entries=None):
    from .book_state import BOOK_STATUSES, describe_book
    registry = getattr(args, "registry", None) or alpha_registry.default_registry_path()
    if entries is None:
        entries = registry_index.load_latest_entries(
            registry, include_statuses=BOOK_STATUSES, require_alpha_id=True
        )
    return describe_book(entries, registry_path=registry)


def _retention(entry):
    """test Sharpe / train Sharpe, or None when either is missing."""
    train = (entry.get("train") or {}).get("sharpe")
    test = (entry.get("test") or {}).get("sharpe")
    if train in (None, 0) or test is None:
        return None
    return round(test / train, 2)


def _checks_summary(checks):
    """Keep the shelf's four-key public shape over the shared check semantics."""
    summary = summarize_checks(checks)
    return {key: summary[key] for key in ("passed", "failed", "pending", "warned")}


def seeds_path(args=None):
    """Resolve the validated submission-seed metadata store path."""
    explicit = getattr(args, "seeds", None) if args is not None else None
    if explicit:
        return research_paths.resolve_request_path(explicit)
    return Path(research_paths.research_dir()) / SEEDS_FILENAME


def read_seeds(path):
    """Read seeds without silently discarding damaged or unrelated state."""
    return workspace_db.read_description_seeds(path, validate_alpha_id=ml.valid_simulation_id)


def validate_seed(name, category, tags, description):
    """Return the list of missing/invalid seed fields; empty means valid."""
    from . import description as description_mod

    problems = []
    if not isinstance(name, str) or not name.strip():
        problems.append("name")
    if category not in SEED_CATEGORIES:
        problems.append(f"category (one of {', '.join(SEED_CATEGORIES)})")
    if (not isinstance(tags, (list, tuple)) or not all(isinstance(t, str) for t in tags)
            or not any(t.strip() for t in tags)):
        problems.append("tags (at least one)")
    description_length = len(description.strip()) if isinstance(description, str) else 0
    if description_length < 100:
        problems.append(f"description (actual={description_length} characters; minimum=100)")
    elif description_length:
        review = description_mod.check(description)
        if not review["required_ok"]:
            problems.append(
                f"description (official Power Pool template: {'; '.join(review['template_errors'] or review['errors'])})"
            )
    return problems


def read_seed(path, alpha_id):
    """Read one validated seed record by *alpha_id* from SQLite WAL without scanning all seeds."""
    return workspace_db.get_description_seed(
        path,
        alpha_id,
        validate_alpha_id=ml.valid_simulation_id,
    )


def submission_seed(args, current):
    """Validate local seed evidence for a new submission, without writing it."""
    path = seeds_path(args)
    try:
        seed = read_seed(path, args.alpha_id)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise CliError("INVALID_INPUT", f"cannot read seed store safely: {exc}",
                       "repair the seed store before starting a new submission") from exc
    if seed is None:
        raise CliError("INVALID_INPUT", f"{args.alpha_id} is not in the seed store",
                       "record its name, category, tags and description via `act <RUN_ID> describe` first")
    problems = validate_seed(seed.get("name"), seed.get("category"),
                             seed.get("tags"), seed.get("description"))
    if problems:
        raise CliError("INVALID_INPUT", "stored seed missing or invalid: " + ", ".join(problems),
                       "refresh seed metadata via `act <RUN_ID> describe`")
    if current.get("id") not in (None, args.alpha_id):
        raise CliError("SERVICE_ERROR", "platform Alpha identity differs from the requested seed",
                       f"verify the Alpha ID with `alpha get {args.alpha_id}`")
    if seed.get("expression") is not None and not isinstance(seed["expression"], str):
        raise CliError("INVALID_INPUT", "stored seed expression must be text",
                       "refresh the seed entry via `act <RUN_ID> describe`")
    expression, live_description, _ops = ml.regular_expression(current)
    if seed.get("expression") and expression:
        language = ml.alpha_language(current)
        if alpha_registry.expression_hash(seed["expression"], language) != alpha_registry.expression_hash(expression, language):
            raise CliError("INVALID_INPUT", "stored seed expression differs from this Alpha ID",
                           "verify you are using the matching Alpha ID and seed store")
    if _normalized_description(seed.get("description")) != _normalized_description(live_description):
        raise CliError(
            "INVALID_INPUT",
            "stored seed description differs from the platform Alpha description",
            "write the exact official-template description with alpha describe before submitting",
        )
    saved_settings, observed_settings = seed.get("settings"), current.get("settings")
    if saved_settings is not None and not isinstance(saved_settings, dict):
        raise CliError("INVALID_INPUT", "stored seed settings must be an object",
                       "refresh the seed entry via `act <RUN_ID> describe`")
    if isinstance(saved_settings, dict) and isinstance(observed_settings, dict):
        if any(saved_settings[key] != observed_settings[key] for key in saved_settings.keys() & observed_settings.keys()):
            raise CliError("INVALID_INPUT", "stored seed settings differ from this Alpha ID",
                           "verify you are using the matching Alpha ID and seed store")
    return seed


def _normalized_description(text):
    return " ".join((text or "").replace("\r\n", "\n").replace("\r", "\n").split())


def _write_seed(path, row):
    if not isinstance(row, dict) or not ml.valid_simulation_id(row.get("alpha_id")):
        raise ValueError("seed requires a valid Alpha ID")
    problems = validate_seed(row.get("name"), row.get("category"), row.get("tags"), row.get("description"))
    if problems:
        raise ValueError("seed missing or invalid: " + ", ".join(problems))
    return workspace_db.upsert_description_seed(path, row, validate_alpha_id=ml.valid_simulation_id)


def open_shelf(path):
    """Return live entries in stable ID order, excluding consumed and dropped alphas."""
    return workspace_db.list_open_shelf_entries(path)


def _measure_live_book_collisions(
    candidate_ids,
    *,
    rdir: Path,
    pnl_dir: Path,
    bounds: dict[str, str],
    explicit_registry=None,
    active_book_entries=None,
):
    """Measure zero-network train-only max correlation of shelf candidates against the current Active Book."""
    import correlation
    from . import book_state, local_corr, pnl_snapshot, stats

    if not candidate_ids or not bounds or not pnl_dir.exists():
        return {}, {}

    cand_cutoffs = {aid: bounds[aid] for aid in candidate_ids if aid in bounds}
    if not cand_cutoffs:
        return {}, {}
    cand_series = pnl_snapshot.load_series_map(pnl_dir, cand_cutoffs, cutoffs=cand_cutoffs)
    if not cand_series:
        return {}, {}

    default_reg = (rdir / "alpha-registry.jsonl").resolve()
    use_custom_reg = (
        explicit_registry is not None
        and Path(explicit_registry).expanduser().resolve() != default_reg
    )
    ref_panel = None
    if not use_custom_reg:
        bundle = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pnl_dir, end_day="2023-01-01")
        ref_panel = bundle.get("panel")
    else:
        book_rows = active_book_entries
        if book_rows is None:
            book_rows = registry_index.load_latest_entries(
                explicit_registry,
                include_statuses=book_state.BOOK_STATUSES,
                require_alpha_id=True,
            )
        rows_iter = book_rows.values() if isinstance(book_rows, dict) else (book_rows or ())
        book_ids = [
            row["alpha_id"]
            for row in rows_iter
            if row.get("alpha_id") and str(row.get("status") or "").upper() in book_state.BOOK_STATUSES
        ]
        if book_ids:
            try:
                b_bounds, _ = book_state.test_boundaries(
                    {row["alpha_id"]: row for row in rows_iter if row.get("alpha_id")},
                    book_ids,
                )
            except ValueError:
                b_bounds = {}
            if b_bounds:
                b_series = pnl_snapshot.load_series_map(pnl_dir, b_bounds, cutoffs=b_bounds)
                if b_series:
                    ref_panel = correlation.ReferencePanel(b_series)

    if not isinstance(ref_panel, correlation.ReferencePanel) or len(ref_panel) == 0:
        return {}, cand_series

    collisions = {}
    for aid, c_ser in cand_series.items():
        if not c_ser or (len(ref_panel) == 1 and aid in ref_panel):
            continue
        measured = ref_panel.max_against(c_ser, min_overlap=stats.MIN_PORTFOLIO_OVERLAP, exclude=aid)
        valid_rows = [
            (abs(float(row["r"])), row["with"], float(row["r"]))
            for row in (measured.get("all") or ())
            if row.get("r") is not None and math.isfinite(row["r"])
        ]
        if valid_rows:
            valid_rows.sort(key=lambda item: (-item[0], item[1]))
            max_abs, peer_id, signed_r = valid_rows[0]
            collisions[aid] = {
                "max_abs_corr": round(max_abs, 4),
                "closest_book_alpha": peer_id,
                "signed_corr": round(signed_r, 4),
            }
    return collisions, cand_series


def _normalize_pyramid_key(raw: str | None) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    head = raw.split("[", 1)[0].strip().upper()
    return head or None


def _entry_datasets(entry: dict, reg_row: dict, field_datasets: dict[str, str]) -> set[str]:
    out: set[str] = set()
    for src in (entry, reg_row, (reg_row.get("extra") or {}) if isinstance(reg_row, dict) else {}):
        if not isinstance(src, dict):
            continue
        ds_one = src.get("dataset")
        if isinstance(ds_one, str) and ds_one.strip():
            out.add(ds_one.strip().lower())
        for ds in src.get("datasets") or ():
            if isinstance(ds, str) and ds.strip():
                out.add(ds.strip().lower())
    expr = str(entry.get("expression") or (reg_row.get("expression") if isinstance(reg_row, dict) else "") or "")
    if expr:
        try:
            prog = fastexpr_ast.parse(expr)
            for fid in pp_budget.data_fields(prog):
                mapped = field_datasets.get(fid)
                if isinstance(mapped, str) and mapped.strip():
                    out.add(mapped.strip().lower())
                fl = fid.lower()
                for ds_name, hints in _BANNED_FIELD_HINTS.items():
                    if any(h in fl for h in hints):
                        out.add(ds_name)
        except (fastexpr_ast.ParseError, RecursionError):
            el = expr.lower()
            for ds_name, hints in _BANNED_FIELD_HINTS.items():
                if any(h in el for h in hints):
                    out.add(ds_name)
    return out


def _entry_expr_shape(entry: dict, reg_row: dict) -> tuple[int | None, bool]:
    """Return ``(raw_operator_count, has_group_usage)`` for a shelved FASTEXPR candidate."""
    expr = str(entry.get("expression") or (reg_row.get("expression") if isinstance(reg_row, dict) else "") or "")
    if not expr:
        op_c = entry.get("operator_count")
        if op_c is None and isinstance(reg_row, dict):
            op_c = reg_row.get("operator_count")
        return (int(op_c) if isinstance(op_c, int) else None), False
    try:
        prog = fastexpr_ast.parse(expr)
        usage = pp_budget.operator_usage(prog)
        has_group_call = any(str(name).lower().startswith("group_") for name in usage["by_name"])
        has_group_field = any(name in pp_budget.GROUPING_FIELDS for name in fastexpr_ast.field_names(prog))
        return int(usage["total"]), bool(has_group_call or has_group_field)
    except (fastexpr_ast.ParseError, RecursionError):
        est = expression_lint.estimate_operator_count(expr)
        has_grp = "group_" in expr.lower()
        return est, has_grp


def _filter_shelf_entries(
    entries: list[dict],
    args,
    *,
    latest: dict[str, dict] | None = None,
    pyr_snap: dict | None = None,
    rdir: Path | None = None,
) -> tuple[list[dict], list[dict]]:
    """Apply optional dataset, open-pyramid, max-ops, and 0G filters to shelved entries."""
    from . import book_marginal, consultant_scope

    raw_excl = getattr(args, "exclude_datasets", None) or []
    exclude_ds = {str(ds).strip().lower() for ds in raw_excl if str(ds).strip()}
    if getattr(args, "exclude_banned", False):
        exclude_ds |= set(DEFAULT_BANNED_DATASETS)
    only_open_pyr = bool(getattr(args, "only_open_pyramids", False))
    max_ops = getattr(args, "max_ops", None)
    no_groups = bool(getattr(args, "no_groups", False))

    if not (exclude_ds or only_open_pyr or max_ops is not None or no_groups):
        return list(entries), []

    field_datasets = alpha_unit.load_field_datasets() or {} if exclude_ds else {}
    snap = pyr_snap
    if only_open_pyr and snap is None and rdir is not None:
        snap_path = consultant_scope.pyramid_snapshot_path(rdir)
        if snap_path.is_file():
            try:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                snap = None
    lit_set = set((snap or {}).get("lit") or ())

    kept: list[dict] = []
    excluded: list[dict] = []
    for entry in entries:
        aid = entry.get("alpha_id")
        reg_row = (latest or {}).get(aid) or {}
        reasons: list[str] = []

        if exclude_ds:
            hit_ds = sorted(_entry_datasets(entry, reg_row, field_datasets) & exclude_ds)
            if hit_ds:
                reasons.append(f"excluded_dataset:{','.join(hit_ds)}")

        if only_open_pyr:
            sett = entry.get("settings") or reg_row.get("settings") or {}
            cat = entry.get("category") or reg_row.get("category")
            explicit_pyr = _normalize_pyramid_key(entry.get("pyramid"))
            if not explicit_pyr:
                reg_pyrs = (reg_row.get("extra") or {}).get("pyramids")
                if isinstance(reg_pyrs, list) and reg_pyrs and isinstance(reg_pyrs[0], dict):
                    explicit_pyr = _normalize_pyramid_key(reg_pyrs[0].get("name"))
            if explicit_pyr and explicit_pyr in lit_set:
                reasons.append(f"pyramid_lit:{explicit_pyr}")
            else:
                pyr_info = book_marginal.resolve_pyramid_status(
                    sett.get("region"),
                    cat,
                    snap,
                    delay=sett.get("delay", 1),
                    explicit_pyramid=explicit_pyr,
                )
                if pyr_info.get("official_status") == "LIT" or (pyr_info.get("current_count") or 0) >= 3:
                    reasons.append(f"pyramid_lit:{pyr_info.get('pyramid') or explicit_pyr}")
                elif not pyr_info.get("pyramid") and not explicit_pyr:
                    reasons.append("pyramid_unknown")

        if max_ops is not None or no_groups:
            op_count, has_group = _entry_expr_shape(entry, reg_row)
            if max_ops is not None and op_count is not None and op_count > int(max_ops):
                reasons.append(f"ops:{op_count}>{int(max_ops)}")
            if no_groups and has_group:
                reasons.append("has_group_op_or_field")

        if reasons:
            excluded.append({"id": aid, "reasons": reasons})
        else:
            kept.append(entry)
    return kept, excluded


def shelf_submission_plan(entries, args, *, registry_entries=None):
    """Plan from unified train-only Delta V_book (or training Sharpe) and pairwise training dates."""
    from . import book_marginal, book_state, consultant_scope, pnl_snapshot, submission_planner

    threshold = getattr(args, "max_correlation", GATE)
    if not 0 < threshold <= 1:
        raise CliError("INVALID_INPUT", "--max-correlation must be in (0, 1]",
                       "choose a positive correlation limit no greater than 1")

    rdir = Path(getattr(args, "research_dir", None) or research_paths.research_dir())
    requested_basis = getattr(args, "weight_basis", None)
    if requested_basis in (None, "auto"):
        has_live_book_ctx = (
            consultant_scope.consultant_state_path(rdir).is_file()
            or consultant_scope.pyramid_snapshot_path(rdir).is_file()
        )
        weight_basis = "delta_v_book" if has_live_book_ctx else "train_sharpe"
    else:
        weight_basis = str(requested_basis)

    daily_quota = getattr(args, "daily_quota", None)
    alpha_type_filter = str(getattr(args, "alpha_type", None) or "REGULAR").upper()
    filtered_entries = [
        entry
        for entry in entries
        if alpha_type_filter == "ALL"
        or str(entry.get("platform_type") or "REGULAR").upper() == alpha_type_filter
    ]
    registry_path = getattr(args, "registry", None)
    candidate_ids = [entry["alpha_id"] for entry in filtered_entries if entry.get("alpha_id")]
    latest = {}
    has_extra_filters = bool(
        getattr(args, "exclude_datasets", None)
        or getattr(args, "exclude_banned", False)
        or getattr(args, "only_open_pyramids", False)
        or getattr(args, "max_ops", None) is not None
        or getattr(args, "no_groups", False)
    )
    if candidate_ids and (len(candidate_ids) >= 2 or weight_basis == "delta_v_book" or registry_path or has_extra_filters):
        if registry_entries is None:
            latest = registry_index.load_latest_entries(
                registry_path, alpha_ids=candidate_ids, require_alpha_id=True
            )
        else:
            source_rows = (registry_entries.values() if isinstance(registry_entries, dict)
                           else registry_entries)
            latest = {row["alpha_id"]: row for row in source_rows
                      if row.get("alpha_id") in set(candidate_ids)}

    bm_ctx = book_marginal.load_book_context(rdir, end_day="2023-01-01") if weight_basis == "delta_v_book" else None
    pyr_snap = bm_ctx.get("pyramid_snapshot") if bm_ctx is not None else None
    filtered_entries, excluded_by_filter = _filter_shelf_entries(
        filtered_entries, args, latest=latest, pyr_snap=pyr_snap, rdir=rdir
    )
    candidate_ids = [entry["alpha_id"] for entry in filtered_entries if entry.get("alpha_id")]

    bounds = _resolve_candidate_train_bounds(
        filtered_entries,
        latest,
        candidate_ids,
        strict_on_invalid=(len(candidate_ids) >= 2),
    )

    pnl_dir = Path(research_paths.resolve("pnl"))
    live_collisions, preloaded_series = _measure_live_book_collisions(
        candidate_ids,
        rdir=rdir,
        pnl_dir=pnl_dir,
        bounds=bounds,
        explicit_registry=registry_path,
        active_book_entries=registry_entries if isinstance(registry_entries, dict) else None,
    )
    series = preloaded_series or (
        pnl_snapshot.load_series_map(pnl_dir, bounds, cutoffs=bounds)
        if (len(bounds) >= 2 or (bounds and weight_basis == "delta_v_book"))
        else {}
    )

    weights = {}
    candidate_meta = {}
    evicted_stale_collisions = []
    for entry in filtered_entries:
        aid = entry.get("alpha_id")
        if not aid:
            continue
        live_c = live_collisions.get(aid)
        if live_c is not None and live_c["max_abs_corr"] >= threshold:
            evicted_stale_collisions.append({
                "id": aid,
                "max_book_corr": live_c["max_abs_corr"],
                "closest_book_alpha": live_c["closest_book_alpha"],
            })
            continue
        tr = entry.get("train") or {}
        sh = tr.get("sharpe")
        if type(sh) not in (int, float) or not math.isfinite(sh) or sh <= 0:
            continue
        reg_row = latest.get(aid) or {}
        sett = entry.get("settings") or reg_row.get("settings") or {}
        cat = entry.get("category") or reg_row.get("category")
        explicit_pyr = _normalize_pyramid_key(entry.get("pyramid"))
        if not explicit_pyr:
            reg_pyrs = (reg_row.get("extra") or {}).get("pyramids")
            if isinstance(reg_pyrs, list) and reg_pyrs and isinstance(reg_pyrs[0], dict):
                explicit_pyr = _normalize_pyramid_key(reg_pyrs[0].get("name"))
        if weight_basis == "delta_v_book" and bm_ctx is not None:
            pyr_info = book_marginal.resolve_pyramid_status(
                sett.get("region"),
                cat,
                pyr_snap,
                delay=sett.get("delay", 1),
                explicit_pyramid=explicit_pyr,
            )
            bm = book_marginal.score_postsim_candidate(
                {
                    "alpha_id": aid,
                    "region": sett.get("region"),
                    "delay": sett.get("delay", 1),
                    "category": cat,
                    "pyramid": pyr_info["pyramid"],
                    "train_sharpe": sh,
                    "train_fitness": tr.get("fitness"),
                    "train_turnover": tr.get("turnover"),
                    "train_margin": tr.get("margin"),
                    "prod_corr": entry.get("production_correlation"),
                    "self_corr": (
                        live_c["max_abs_corr"]
                        if live_c is not None
                        else entry.get("self_correlation")
                    ),
                },
                pnl_series=series.get(aid),
                ctx=bm_ctx,
                end_day=bounds.get(aid) or "2023-01-01",
            )
            dv = bm["delta_v_book"]
            if dv > 0:
                weights[aid] = round(float(dv), 4)
                candidate_meta[aid] = {
                    "pyramid": bm["pyramid"],
                    "pyramid_status": bm["pyramid_status"],
                    "pyramid_initial_count": pyr_info["current_count"],
                    "delta_s_vol": bm["delta_s_vol"],
                }
        else:
            weights[aid] = sh

    pair_series = {aid: s for aid, s in series.items() if aid in weights} if (len(weights) >= 2 or bm_ctx is not None) else {}
    planned = submission_planner.plan_from_pnl(
        weights,
        pair_series,
        max_correlation=threshold,
        weight_basis=weight_basis,
        candidate_meta=candidate_meta or None,
        book_panel=bm_ctx.get("panel") if bm_ctx is not None else None,
        daily_quota=daily_quota,
    )
    if evicted_stale_collisions:
        planned["evicted_stale_collisions"] = evicted_stale_collisions
    if excluded_by_filter:
        planned["excluded_by_filter_count"] = len(excluded_by_filter)
        planned["excluded_by_filter"] = excluded_by_filter
    return planned


def cmd_shelf_plan(args, _sink):
    """Compute a maximum-weight independent submission plan from shelved candidates."""
    path = buffer_path(args)
    entries = open_shelf(path)
    return {"path": str(path), "candidates": len(entries),
            "submission_plan": shelf_submission_plan(entries, args)}


def cmd_buffer_list(args, _sink):
    """What is on the shelf, how good it looked, and how stale that judgement is."""
    from . import book_state

    path = buffer_path(args)
    entries = open_shelf(path)
    registry_path = getattr(args, "registry", None)
    rdir = Path(getattr(args, "research_dir", None) or research_paths.research_dir())
    shelf_ids = [entry["alpha_id"] for entry in entries if entry.get("alpha_id")]
    registry_entries = registry_index.load_latest_entries(
        registry_path,
        alpha_ids=shelf_ids or None,
        include_statuses=book_state.BOOK_STATUSES,
        require_alpha_id=True,
    )
    active_book_entries = {
        aid: row
        for aid, row in registry_entries.items()
        if str(row.get("status") or "").upper() in book_state.BOOK_STATUSES
    }
    current_evidence = _book_evidence(args, active_book_entries)
    current_book = (current_evidence.get("local") or {}).get("member_count")

    entries, excluded_by_filter = _filter_shelf_entries(
        entries, args, latest=registry_entries, rdir=rdir
    )
    shelf_ids = [entry["alpha_id"] for entry in entries if entry.get("alpha_id")]

    bounds = _resolve_candidate_train_bounds(entries, registry_entries, shelf_ids, strict_on_invalid=False)
    live_collisions, _ = _measure_live_book_collisions(
        shelf_ids,
        rdir=rdir,
        pnl_dir=Path(research_paths.resolve("pnl")),
        bounds=bounds,
        explicit_registry=registry_path,
        active_book_entries=active_book_entries,
    )

    from . import costs
    rows = []
    for entry in entries:
        alpha_id = entry["alpha_id"]
        shelved_book = entry.get("book_size")
        stored_digest = ((entry.get("book") or {}).get("local") or {}).get("member_digest")
        cur_digest = (current_evidence.get("local") or {}).get("member_digest")
        stale = (stored_digest != cur_digest
                 if stored_digest else
                 (shelved_book != current_book if shelved_book is not None and current_book is not None
                  else None))
        live_c = live_collisions.get(alpha_id)
        live_self = live_c["max_abs_corr"] if live_c is not None else None
        stale_collision = bool(live_self is not None and live_self >= GATE)
        live_book_clear = bool(live_self is not None and not stale_collision)
        recompute_needed_only = bool(stale is True and live_book_clear)
        if stale_collision:
            is_eligible = False
            eligibility_label = "stale_collision"
        else:
            is_eligible = bool(entry.get("eligible")) and stale is False
            eligibility_label = "eligible" if is_eligible else "unknown"
        rows.append({
            "alpha_id": alpha_id,
            "alpha_type": str(entry.get("platform_type") or "REGULAR").upper(),
            "status": entry.get("status"),
            "pyramid": entry.get("pyramid"),
            "train_fitness": (entry.get("train") or {}).get("fitness"),
            "train_sharpe": (entry.get("train") or {}).get("sharpe"),
            "turnover": (entry.get("train") or {}).get("turnover"),
            "production_correlation": entry.get("production_correlation"),
            "self_correlation": entry.get("self_correlation"),
            "live_local_self_corr": live_self,
            "stale_collision": stale_collision,
            "live_book_clear": live_book_clear,
            "recompute_needed_only": recompute_needed_only,
            **({"stale_collision_with": live_c["closest_book_alpha"]} if stale_collision and live_c else {}),
            "eligible": is_eligible,
            "eligibility": eligibility_label,
            "selection_id": entry.get("selection_id"),
            "costs": costs.evidence(entry.get("train") or {}, "train", getattr(args, "cost_bps", None)),
            "book_evidence_at_shelving": entry.get("book"),
            "retention": _retention(entry),
            "self_correlation_measured": isinstance(entry.get("self_correlation"), (int, float)),
            "above_gate": (isinstance(entry.get("self_correlation"), (int, float))
                           and float(entry["self_correlation"]) > GATE),
            "stale": stale,
            "book_at_shelving": shelved_book,
            "book_now": current_book,
            "new_alphas_since": (None if shelved_book is None or current_book is None
                                 else current_book - shelved_book),
            "shelved_at": entry.get("at"),
            "note": entry.get("note"),
            "expression": entry.get("expression"),
        })
    result = {"path": str(path), "count": len(rows), "gate": GATE, "rows": rows,
              "book": current_evidence, "order": "alpha_id; test metrics never determine order"}
    if excluded_by_filter:
        result["excluded_by_filter_count"] = len(excluded_by_filter)
        result["excluded_by_filter"] = excluded_by_filter
    if len(entries) >= 2:
        result["submission_plan"] = shelf_submission_plan(entries, args, registry_entries=registry_entries)
    return result


def _default_candidate_tags(region: str, universe: str, pyramid: str | None, category: str) -> list[str]:
    """Build canonical submission tags for a verified 1pyr candidate."""
    tags = ["1pyr"]
    for tok in (region, universe, str(pyramid or "").rsplit("/", 1)[-1] if pyramid else category, "low_prod", "lgtm"):
        cleaned = str(tok or "").strip().lower().replace("/", "_")
        if cleaned and cleaned not in tags:
            tags.append(cleaned)
    if str(region or "").upper() == "CHN" and "cac2026" not in tags:
        tags.append("cac2026")
    return tags


def shelve_verified_alpha(
    session,
    alpha_id: str,
    payload: dict,
    *,
    checks_map: dict,
    self_corr: float | None,
    prod_corr: float | None,
    pyramid: str | None,
    pyramid_status: str | None = None,
    delta_v_book: float | None = None,
    pnl_series: dict | None = None,
    args=None,
    note: str | None = None,
) -> dict:
    """Persist a preflight-verified GO candidate into ``workspace.db`` (``shelf_entries`` + ``description_seeds``) and ledger."""
    from . import stats

    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    shelf_file = buffer_path(args)
    seeds_file = seeds_path(args)
    atype = str(payload.get("type") or "REGULAR").upper()
    settings = dict(payload.get("settings") or {})
    region = str(settings.get("region") or "").upper()
    universe = str(settings.get("universe") or "").upper()
    is_blk = dict(payload.get("is") or {})
    split = dict(ml.extract_split(payload) or {})

    explicit_name = getattr(args, "name", None) if args is not None else None
    explicit_cat = getattr(args, "category", None) if args is not None else None
    explicit_tags = getattr(args, "tags", None) if args is not None else None

    name = str(explicit_name or payload.get("name") or f"{region or 'BRAIN'}_{alpha_id}_1pyr").strip()
    category = normalize_seed_category(explicit_cat or payload.get("category"), pyramid=pyramid)
    raw_tags = explicit_tags or payload.get("tags") or _default_candidate_tags(region, universe, pyramid, category)
    if isinstance(raw_tags, str):
        tags = [t.strip() for t in raw_tags.replace(",", " ").split() if t.strip()]
    else:
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    if not tags:
        tags = _default_candidate_tags(region, universe, pyramid, category)

    code, live_desc, op_count = ("", "", None)
    if atype == "SUPER":
        sel_code = (payload.get("selection") or {}).get("code") if isinstance(payload.get("selection"), dict) else payload.get("selection")
        cmb_code = (payload.get("combo") or {}).get("code") if isinstance(payload.get("combo"), dict) else payload.get("combo")
        code = f"/* SELECTION */ {sel_code or ''} /* COMBO */ {cmb_code or ''}".strip()
    else:
        code, live_desc, op_count = ml.regular_expression(payload)

    # Sync name / category / tags to BRAIN if missing or explicitly overridden when a live session is available.
    need_remote_meta = session is not None and (
        bool(explicit_name or explicit_cat or explicit_tags)
        or not payload.get("name")
        or not payload.get("tags")
        or (atype != "SUPER" and payload.get("category") not in SEED_CATEGORIES)
    )
    if need_remote_meta:
        meta_kw = {"name": name, "tags": tags}
        if atype != "SUPER":
            meta_kw["category"] = category
        payload = ml.set_alpha_metadata(session, alpha_id, **meta_kw)
        if atype != "SUPER":
            code, live_desc, op_count = ml.regular_expression(payload)

    test_blk = split.get("test") if isinstance(split.get("test"), dict) else {}
    train_blk = dict(split.get("train") or {})
    train_end = str(test_blk.get("startDate") or "")[:10] or None
    if not train_end and pnl_series:
        max_day = max(str(d)[:10] for d in pnl_series)
        if max_day >= "2023-06-01":
            train_end = f"{max_day[:4]}-01-01"
    if not train_end:
        end_dt = str(settings.get("endDate") or "")[:10]
        if end_dt >= "2023-06-01":
            train_end = f"{end_dt[:4]}-01-01"

    if not train_blk:
        tr_sharpe = is_blk.get("sharpe")
        if pnl_series and train_end:
            tr_vals = [v for d, v in sorted(pnl_series.items()) if str(d)[:10] < train_end]
            s_tr = stats.sharpe(tr_vals)
            if s_tr is not None:
                tr_sharpe = round(s_tr, 4)
        train_blk = {
            "sharpe": tr_sharpe,
            "fitness": is_blk.get("fitness"),
            "turnover": is_blk.get("turnover"),
            "margin": is_blk.get("margin"),
            "returns": is_blk.get("returns"),
            "drawdown": is_blk.get("drawdown"),
        }
    if not test_blk and pnl_series and train_end:
        te_vals = [v for d, v in sorted(pnl_series.items()) if str(d)[:10] >= train_end]
        s_te = stats.sharpe(te_vals)
        if s_te is not None:
            test_blk = {"sharpe": round(s_te, 4), "startDate": train_end}
        else:
            test_blk = {"startDate": train_end}
    elif train_end and "startDate" not in test_blk:
        test_blk = {**test_blk, "startDate": train_end}

    now_iso = datetime.now(UTC).isoformat(timespec="seconds")
    seed_written = False
    seed_problems: list[str] = []
    if atype != "SUPER":
        seed_problems = validate_seed(name, category, tags, live_desc or "")
        if not seed_problems:
            _write_seed(
                seeds_file,
                {
                    "alpha_id": alpha_id,
                    "name": name,
                    "category": category,
                    "tags": tags,
                    "description": live_desc,
                    "expression": code,
                    "settings": settings,
                    "metrics": {"train": train_blk, "test": test_blk or None, "full": is_blk},
                    "recorded_at": now_iso,
                },
            )
            seed_written = True

    book_ev = _book_evidence(args)
    book_sz = (book_ev.get("local") or {}).get("member_count")
    shelf_event = {
        "event": "shelved",
        "alpha_id": alpha_id,
        "platform_type": atype,
        "status": str(payload.get("status") or "UNSUBMITTED").upper(),
        "name": name,
        "category": category,
        "tags": tags,
        "expression": code,
        "settings": settings,
        "pyramid": pyramid,
        "pyramid_status": pyramid_status,
        "delta_v_book": delta_v_book,
        "self_correlation": self_corr,
        "production_correlation": prod_corr,
        "train": train_blk,
        "test": test_blk or None,
        **({"train_end": train_end} if train_end else {}),
        "checks": _checks_summary(checks_map),
        "book": book_ev,
        "book_size": book_sz,
        "eligible": True,
        "note": note if note is not None else (getattr(args, "note", None) if args is not None else None),
        "at": now_iso,
    }
    shelved_written = _append(shelf_file, shelf_event)

    # Ensure alpha-registry.jsonl records the complete candidate & train/test boundary for offline shelf planning.
    reg_path = str(getattr(args, "registry", None) or (rdir / "alpha-registry.jsonl"))
    oos_record = dict(split)
    if test_blk:
        oos_record["test"] = test_blk
    if train_blk:
        oos_record["train"] = train_blk
    try:
        reg_entry = alpha_registry.build_entry(
            {
                "alpha_id": alpha_id,
                "expression": code,
                "settings": settings,
                "language": ml.alpha_language(payload),
                "metrics": is_blk,
                "operator_count": op_count,
                "checks": checks_map,
                "status": str(payload.get("status") or "UNSUBMITTED").upper(),
                "out_of_sample": oos_record,
            },
            verdict="candidate",
            note=shelf_event.get("note") or name,
            source="shelf",
            extra={
                "platform_type": atype,
                **({"pyramids": [{"name": pyramid}]} if pyramid else {}),
                **({"description": live_desc} if live_desc else {}),
            },
        )
        alpha_registry.record_entry(reg_entry, path=reg_path)
    except Exception:
        pass

    return {
        "shelved": True,
        "event_appended": bool(shelved_written),
        "seed_recorded": seed_written,
        "seed_problems": seed_problems,
        "alpha_id": alpha_id,
        "platform_type": atype,
        "pyramid": pyramid,
        "train_end": train_end,
    }


def cmd_shelf_add(args, _sink):
    """Run live preflight + recency gate and shelve passing GO candidates directly into ``workspace.db``."""
    from . import alpha_preflight

    setattr(args, "shelve", True)
    return alpha_preflight.cmd_alpha_preflight(args, _sink)


def cmd_shelf_drop(args, _sink):
    """Drop one or more open candidates from the SQLite shelf without deleting audit history."""
    from .runtime import parse_id_list

    ids = parse_id_list(getattr(args, "alpha_id", None) or [])
    if not ids:
        raise CliError("USAGE", "at least one alpha ID is required", "run `research_cli.py shelf drop <ALPHA_ID>`")
    path = buffer_path(args)
    reason = getattr(args, "reason", None) or getattr(args, "note", None)
    now_iso = datetime.now(UTC).isoformat(timespec="seconds")
    events = [{"event": "dropped", "alpha_id": aid, "note": reason, "at": now_iso} for aid in ids]
    flags = _append_batch(path, events)
    return {
        "path": str(path),
        "requested": len(ids),
        "dropped": sum(1 for f in flags if f),
        "rows": [{"alpha_id": aid, "dropped": bool(flag)} for aid, flag in zip(ids, flags)],
    }


def _scan_wave_ledgers_for_ids(rdir: Path, wanted_ids: set[str]) -> dict[str, dict]:
    """Recover expression and settings for wave/RA alphas from local ``specs/*_ledger.jsonl`` files."""
    import json as _json

    found: dict[str, dict] = {}
    if not wanted_ids:
        return found
    candidates: list[Path] = []
    specs_dir = rdir / "specs"
    if specs_dir.is_dir():
        candidates.extend(sorted(specs_dir.glob("*_ledger.jsonl")))
    ra_ledger = rdir / "ra-ledger.jsonl"
    if ra_ledger.is_file():
        candidates.append(ra_ledger)
    for lp in candidates:
        try:
            text = lp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                row = _json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            aid = row.get("id") or row.get("alpha_id")
            if aid in wanted_ids:
                found[str(aid)] = row
            for ch in row.get("children") or ():
                if isinstance(ch, dict):
                    cid = ch.get("id") or ch.get("alpha_id")
                    if cid in wanted_ids:
                        found[str(cid)] = {**row, **ch, "reg": ch.get("region") or row.get("reg")}
    return found


def cmd_shelf_import_vault(args, _sink):
    """One-shot migration of legacy ``prize-pool-vault.json`` GO candidates into ``workspace.db``."""
    import json as _json
    import shutil
    from . import book_state, consultant_scope, pnl_snapshot, stats

    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    raw_vault = getattr(args, "vault", None)
    vault_path = (
        research_paths.resolve_request_path(raw_vault)
        if raw_vault
        else (rdir / "prize-pool-vault.json")
    )
    if not vault_path.is_file():
        raise CliError(
            "NOT_FOUND",
            f"vault JSON not found: {vault_path}",
            "pass an existing vault JSON path or omit if already migrated into workspace.db",
        )
    try:
        doc = _json.loads(vault_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError("INVALID_INPUT", f"failed to parse vault JSON: {exc}", "check JSON syntax") from exc
    if not isinstance(doc, dict):
        raise CliError("INVALID_INPUT", "vault JSON root must be an object", "check vault schema")

    reg_go = [r for r in (doc.get("regular_go_verified") or ()) if isinstance(r, dict) and r.get("alpha_id")]
    sup_go = [r for r in (doc.get("superalpha_go_verified") or ()) if isinstance(r, dict) and r.get("alpha_id")]
    submitted_hist = {
        str(r.get("alpha_id") if isinstance(r, dict) else r)
        for r in (doc.get("submitted_history") or ())
        if (isinstance(r, dict) and r.get("alpha_id")) or isinstance(r, str)
    }

    all_items = [(r, "REGULAR") for r in reg_go] + [(r, "SUPER") for r in sup_go]
    all_ids = [str(r["alpha_id"]) for r, _ in all_items]

    reg_file = str(getattr(args, "registry", None) or (rdir / "alpha-registry.jsonl"))
    latest = (
        registry_index.load_latest_entries(reg_file, include_statuses=book_state.BOOK_STATUSES, require_alpha_id=True)
        if Path(reg_file).is_file()
        else {}
    )
    active_ids = {
        aid for aid, row in latest.items() if str(row.get("status") or "").upper() in book_state.BOOK_STATUSES
    }
    c_state = consultant_scope.load_consultant_state(rdir)
    if isinstance(c_state, dict):
        for aid in c_state.get("consultant_alpha_ids") or ():
            active_ids.add(str(aid))

    missing_in_reg = {aid for aid in all_ids if aid not in latest}
    wave_recovered = _scan_wave_ledgers_for_ids(rdir, missing_in_reg)

    pnl_dir = rdir / "pnl"
    smap = pnl_snapshot.load_series_map(pnl_dir, all_ids) if pnl_dir.is_dir() else {}

    hydrated_online: list[str] = []
    remote_payloads: dict[str, dict] = {}
    if getattr(args, "fetch_missing_pnl", False):
        need_online = [aid for aid in all_ids if aid not in active_ids and (aid not in smap or (aid not in latest and aid not in wave_recovered))]
        if need_online:
            def _hydrate(session):
                for aid in need_online:
                    try:
                        remote_payloads[aid] = ml.fetch_alpha_metrics(session, aid)
                    except Exception:
                        pass
                    if aid not in smap:
                        try:
                            ser = ml.fetch_daily_pnl(session, aid, cache_dir=pnl_dir, max_age_hours=720.0)
                            if ser:
                                smap[aid] = ser
                                hydrated_online.append(aid)
                        except Exception:
                            pass
            with_session(args, _hydrate)

    book_ev = _book_evidence(args, {aid: latest[aid] for aid in active_ids if aid in latest})
    book_sz = (book_ev.get("local") or {}).get("member_count")
    now_iso = datetime.now(UTC).isoformat(timespec="seconds")

    shelf_events: list[dict] = []
    reg_backfills: list[dict] = []
    skipped_active: list[str] = []
    seeds_written = 0
    seeds_file = seeds_path(args)

    for v_row, atype in all_items:
        aid = str(v_row["alpha_id"])
        if aid in active_ids or aid in submitted_hist:
            skipped_active.append(aid)
            continue
        reg_row = latest.get(aid) or {}
        w_row = wave_recovered.get(aid) or {}
        rem = remote_payloads.get(aid) or {}

        region = str(
            v_row.get("region")
            or (reg_row.get("settings") or {}).get("region")
            or w_row.get("reg")
            or (rem.get("settings") or {}).get("region")
            or ""
        ).upper()
        universe = str(
            v_row.get("universe")
            or (reg_row.get("settings") or {}).get("universe")
            or w_row.get("univ")
            or (rem.get("settings") or {}).get("universe")
            or ""
        ).upper()
        delay_val = int(
            v_row.get("delay")
            if v_row.get("delay") is not None
            else ((reg_row.get("settings") or {}).get("delay") or w_row.get("delay") or 1)
        )
        settings = dict(reg_row.get("settings") or rem.get("settings") or {})
        settings.setdefault("region", region)
        if universe:
            settings.setdefault("universe", universe)
        settings.setdefault("delay", delay_val)
        if v_row.get("neutralization") or w_row.get("neu"):
            settings.setdefault("neutralization", v_row.get("neutralization") or w_row.get("neu"))
        if v_row.get("decay") is not None or w_row.get("dec") is not None:
            settings.setdefault("decay", v_row.get("decay") if v_row.get("decay") is not None else w_row.get("dec"))
        settings.setdefault("simulationMode", "FULL")

        expr = str(
            v_row.get("expression")
            or reg_row.get("expression")
            or w_row.get("expr")
            or w_row.get("expression")
            or (ml.regular_expression(rem)[0] if rem and atype != "SUPER" else "")
            or ""
        )
        pyr = v_row.get("pyramid")
        if not pyr:
            pyrs = (reg_row.get("extra") or {}).get("pyramids")
            if isinstance(pyrs, list) and pyrs and isinstance(pyrs[0], dict):
                pyr = pyrs[0].get("name")
        category = normalize_seed_category(v_row.get("category") or reg_row.get("category"), pyramid=pyr)
        name = str(v_row.get("name") or reg_row.get("name") or rem.get("name") or f"{region or 'BRAIN'}_{aid}_1pyr")
        tags = list(reg_row.get("tags") or rem.get("tags") or _default_candidate_tags(region, universe, pyr, category))

        ser = smap.get(aid)
        train_end = "2023-01-01"
        if ser:
            max_day = max(str(d)[:10] for d in ser)
            if max_day >= "2023-06-01":
                train_end = f"{max_day[:4]}-01-01"

        tr_sh = None
        te_sh = v_row.get("test_2023_sharpe")
        if ser:
            s_tr = stats.sharpe([val for d, val in sorted(ser.items()) if str(d)[:10] < train_end])
            if s_tr is not None:
                tr_sh = round(s_tr, 4)
            if te_sh is None:
                s_te = stats.sharpe([val for d, val in sorted(ser.items()) if str(d)[:10] >= train_end])
                if s_te is not None:
                    te_sh = round(s_te, 4)
        if tr_sh is None:
            tr_sh = (
                ((reg_row.get("out_of_sample") or {}).get("train") or {}).get("sharpe")
                or v_row.get("sharpe")
                or (reg_row.get("metrics") or {}).get("sharpe")
            )
        fit_val = v_row.get("fitness") if v_row.get("fitness") is not None else (reg_row.get("metrics") or {}).get("fitness")
        to_pct = v_row.get("turnover_pct")
        to_frac = (
            round(float(to_pct) / 100.0, 6)
            if isinstance(to_pct, (int, float))
            else (reg_row.get("metrics") or {}).get("turnover")
        )
        mg_bp = v_row.get("margin_bp")
        mg_frac = (
            round(float(mg_bp) / 10000.0, 7)
            if isinstance(mg_bp, (int, float))
            else (reg_row.get("metrics") or {}).get("margin")
        )
        train_blk = {
            "sharpe": tr_sh,
            "fitness": fit_val,
            "turnover": to_frac,
            "margin": mg_frac,
        }
        test_blk = {"startDate": train_end, **({"sharpe": te_sh} if te_sh is not None else {})}
        self_c = v_row.get("live_self") if v_row.get("live_self") is not None else v_row.get("max_peer_r")
        prod_c = v_row.get("live_prod")

        stored_desc = str(
            (reg_row.get("extra") or {}).get("description")
            or reg_row.get("description")
            or (ml.regular_expression(rem)[1] if rem and atype != "SUPER" else "")
            or ""
        )
        if atype != "SUPER" and stored_desc and not validate_seed(name, category, tags, stored_desc):
            _write_seed(
                seeds_file,
                {
                    "alpha_id": aid,
                    "name": name,
                    "category": category,
                    "tags": tags,
                    "description": stored_desc,
                    "expression": expr,
                    "settings": settings,
                    "metrics": {"train": train_blk, "test": test_blk},
                    "recorded_at": v_row.get("verified_at") or now_iso,
                },
            )
            seeds_written += 1

        shelf_events.append({
            "event": "shelved",
            "alpha_id": aid,
            "platform_type": atype,
            "status": "UNSUBMITTED",
            "name": name,
            "category": category,
            "tags": tags,
            "expression": expr,
            "settings": settings,
            "pyramid": pyr,
            "pyramid_status": v_row.get("pyramid_status"),
            "delta_v_book": v_row.get("dV_book"),
            "self_correlation": self_c,
            "production_correlation": prod_c,
            "train": train_blk,
            "test": test_blk,
            "train_end": train_end,
            "checks": {"passed": ["LIVE_PREFLIGHT_GO"], "failed": [], "pending": [], "warned": []},
            "book": book_ev,
            "book_size": book_sz,
            "eligible": True,
            "note": v_row.get("note"),
            "at": v_row.get("verified_at") or now_iso,
        })

        need_boundary_backfill = (
            aid not in latest
            or not (((reg_row.get("out_of_sample") or {}).get("test") or {}).get("startDate"))
        )
        if need_boundary_backfill:
            reg_backfills.append({
                "alpha_id": aid,
                "expression": expr,
                "settings": settings,
                "metrics": {
                    "sharpe": v_row.get("sharpe") or tr_sh,
                    "fitness": fit_val,
                    "turnover": to_frac,
                    "margin": mg_frac,
                },
                "status": "UNSUBMITTED",
                "out_of_sample": {"test_period": "P1Y", "train": train_blk, "test": test_blk},
                "extra": {
                    "platform_type": atype,
                    **({"pyramids": [{"name": pyr}]} if pyr else {}),
                    **({"live_prod": prod_c} if prod_c is not None else {}),
                },
                "note": v_row.get("note") or f"migrated from {vault_path.name}",
            })

    shelf_file = buffer_path(args)
    open_before = {row["alpha_id"] for row in open_shelf(shelf_file)}
    consume_stale = [
        {"event": "consumed", "alpha_id": aid, "at": now_iso}
        for aid in sorted(open_before & (active_ids | submitted_hist))
    ]
    written_flags = _append_batch(shelf_file, consume_stale + shelf_events)

    reg_appended = 0
    if reg_backfills:
        with alpha_registry.append_batch(reg_file) as (existing_map, append):
            for bf in reg_backfills:
                prev = existing_map.get(bf["alpha_id"]) or {}
                entry = alpha_registry.build_entry(
                    {
                        "alpha_id": bf["alpha_id"],
                        "expression": bf["expression"] or prev.get("expression") or "",
                        "settings": {**(prev.get("settings") or {}), **bf["settings"]},
                        "metrics": {**(prev.get("metrics") or {}), **{k: v for k, v in bf["metrics"].items() if v is not None}},
                        "checks": prev.get("checks") or {},
                        "status": prev.get("status") if str(prev.get("status") or "").upper() in book_state.BOOK_STATUSES else "UNSUBMITTED",
                        "out_of_sample": bf["out_of_sample"],
                    },
                    idea=prev.get("idea"),
                    mechanism=prev.get("mechanism"),
                    family=prev.get("family"),
                    verdict=prev.get("verdict") or "candidate",
                    note=prev.get("note") or bf["note"],
                    source="vault_migration",
                    extra={**(prev.get("extra") or {}), **bf["extra"]},
                )
                _, did_write = append(entry)
                if did_write:
                    reg_appended += 1

    archived_files: list[str] = []
    if getattr(args, "archive", False):
        arch_dir = rdir / "archive"
        arch_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        for candidate_legacy in (vault_path, rdir / BUFFER_FILENAME, rdir / SEEDS_FILENAME):
            if candidate_legacy.is_file():
                # Ensure legacy JSONL was imported before archiving
                if candidate_legacy.name == BUFFER_FILENAME:
                    _ = open_shelf(candidate_legacy)
                elif candidate_legacy.name == SEEDS_FILENAME:
                    _ = read_seeds(candidate_legacy)
                dest = arch_dir / f"{candidate_legacy.stem}.{stamp}{candidate_legacy.suffix}"
                shutil.move(str(candidate_legacy), str(dest))
                archived_files.append(str(dest))

    return {
        "vault": str(vault_path),
        "shelf": str(shelf_file),
        "regular_candidates": len(reg_go),
        "superalpha_candidates": len(sup_go),
        "imported_events": len(shelf_events),
        "newly_written_events": sum(1 for f in written_flags[len(consume_stale):] if f),
        "consumed_submitted": len(consume_stale),
        "skipped_already_active": skipped_active,
        "registry_backfilled": reg_appended,
        "seeds_recorded": seeds_written,
        "pnl_cached_count": sum(1 for r, _ in all_items if str(r["alpha_id"]) in smap and str(r["alpha_id"]) not in active_ids),
        "pnl_hydrated_online": hydrated_online,
        "archived_files": archived_files,
        "open_shelf_total": len(open_shelf(shelf_file)),
    }
