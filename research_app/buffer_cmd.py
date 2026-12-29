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

import math
import sqlite3
from contextlib import ExitStack
from datetime import datetime, UTC
from pathlib import Path

import alpha_registry
import cache_store
from check_evidence import normalize_checks, summarize_checks
import machine_lib as ml
import registry_index
import research_paths
import workspace_db

from .runtime import CliError, with_session

BUFFER_FILENAME = "submit-buffer.jsonl"
SEEDS_FILENAME = "seeds.jsonl"
SEED_CATEGORIES = ("ANALYST", "FUNDAMENTAL", "PRICE_VOLUME", "SENTIMENT", "VOLUME")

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
    registry_path = getattr(args, "registry", None)
    candidate_ids = [entry["alpha_id"] for entry in entries if entry.get("alpha_id")]
    latest = {}
    if candidate_ids and (len(candidate_ids) >= 2 or weight_basis == "delta_v_book" or registry_path):
        if registry_entries is None:
            latest = registry_index.load_latest_entries(
                registry_path, alpha_ids=candidate_ids, require_alpha_id=True
            )
        else:
            source_rows = (registry_entries.values() if isinstance(registry_entries, dict)
                           else registry_entries)
            latest = {row["alpha_id"]: row for row in source_rows
                      if row.get("alpha_id") in set(candidate_ids)}

    bounds = {}
    if latest:
        try:
            bounds, _ = book_state.test_boundaries(latest, candidate_ids)
        except ValueError as exc:
            if len(candidate_ids) >= 2:
                raise CliError("INVALID_INPUT", str(exc),
                               "check the recorded test start date in the selected registry") from exc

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
    bm_ctx = book_marginal.load_book_context(rdir, end_day="2023-01-01") if weight_basis == "delta_v_book" else None
    pyr_snap = bm_ctx.get("pyramid_snapshot") if bm_ctx is not None else None
    for entry in entries:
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
        if weight_basis == "delta_v_book" and bm_ctx is not None:
            pyr_info = book_marginal.resolve_pyramid_status(
                sett.get("region"),
                cat,
                pyr_snap,
                delay=sett.get("delay", 1),
            )
            bm = book_marginal.score_postsim_candidate(
                {
                    "alpha_id": aid,
                    "region": sett.get("region"),
                    "delay": sett.get("delay", 1),
                    "category": cat,
                    "train_sharpe": sh,
                    "train_fitness": tr.get("fitness"),
                    "train_turnover": tr.get("turnover"),
                    "train_margin": tr.get("margin"),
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

    bounds = {}
    if shelf_ids and registry_entries:
        try:
            bounds, _ = book_state.test_boundaries(registry_entries, shelf_ids)
        except ValueError:
            bounds = {}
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
        if stale_collision:
            is_eligible = False
            eligibility_label = "stale_collision"
        else:
            is_eligible = bool(entry.get("eligible")) and stale is False
            eligibility_label = "eligible" if is_eligible else "unknown"
        rows.append({
            "alpha_id": alpha_id,
            "status": entry.get("status"),
            "train_fitness": (entry.get("train") or {}).get("fitness"),
            "train_sharpe": (entry.get("train") or {}).get("sharpe"),
            "turnover": (entry.get("train") or {}).get("turnover"),
            "self_correlation": entry.get("self_correlation"),
            "live_local_self_corr": live_self,
            "stale_collision": stale_collision,
            **({"stale_collision_with": live_c["closest_book_alpha"]} if stale_collision and live_c else {}),
            "eligible": is_eligible,
            "eligibility": eligibility_label,
            "selection_id": entry.get("selection_id"),
            "costs": costs.evidence(entry.get("train") or {}, "train", getattr(args, "cost_bps", None)),
            "book_evidence_at_shelving": entry.get("book"),
            "retention": _retention(entry),
            "self_correlation_measured": entry.get("self_correlation") is not None,
            "above_gate": (entry.get("self_correlation") is not None
                           and entry.get("self_correlation") > GATE),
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
    if len(entries) >= 2:
        result["submission_plan"] = shelf_submission_plan(entries, args, registry_entries=registry_entries)
    return result
