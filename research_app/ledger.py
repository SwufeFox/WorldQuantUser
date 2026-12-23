"""Commands for recording, labelling and inspecting the local research ledger."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from shlex import join
from statistics import median

import alpha_registry
import ledger_analytics
import mechanism_identity
import registry_index

from . import stats
import correlation
import machine_lib as ml
import research_paths

from . import exp_compare, mechanisms, pnl_snapshot, styles
from .runtime import CliError, protect_output, with_session


_SYNC_WRITE_BATCH_SIZE = 10
_SYNC_METADATA_WORKERS = 8


def cmd_ledger_record(args, sink):
    """Fetch metrics for an alpha from the platform and record a new entry in the local ledger."""
    alpha_id = getattr(args, "alpha_id", None)
    if not alpha_id:
        raise CliError(
            "USAGE", "ledger record needs an alpha id",
            "use `alpha list` to find one; a record without an alpha id has no "
            "metrics to persist")

    def work(session):
        return ml.fetch_alpha_metrics(session, alpha_id)

    payload = with_session(args, work)
    in_sample = payload.get("is") or {}
    expression, _, _ = ml.regular_expression(payload)
    entry = alpha_registry.build_entry(
        {
            "alpha_id": payload.get("id") or alpha_id,
            "expression": expression,
            "settings": payload.get("settings") or {},
            "language": ml.alpha_language(payload),
            "metrics": in_sample,
            "operator_count": ml.regular_expression(payload)[2],
            "checks": in_sample.get("checks") or {},
            "status": payload.get("status") or "UNSUBMITTED",
            "out_of_sample": ml.extract_split(payload),
        },
        idea=getattr(args, "idea", None),
        mechanism=getattr(args, "mechanism", None),
        verdict=getattr(args, "verdict", "watch"),
        note=getattr(args, "note", None),
        family=getattr(args, "family", None),
        source="record",
    )
    if getattr(args, "verdict", "watch") != "watch":
        # Nondefault CLI judgements are explicit annotations, not automatic
        # evidence that the fetched checks passed.
        entry["verdict_manual"] = True
    registry_path = (getattr(args, "registry", None)
                     or alpha_registry.default_registry_path())
    stored, written = alpha_registry.record_entry(entry, registry_path)
    return {
        "registry": registry_path,
        "appended": written,
        "entry": stored,
    }


def cmd_ledger_list(args, _sink):
    """List and filter ledger entries by field, mechanism, verdict, family or metrics."""
    limit = getattr(args, "limit", 0)
    if limit is not None and limit < 0:
        raise CliError("INVALID_INPUT", "--limit must be zero or positive",
                       "use --limit 0 to show all matching entries")
    registry_path = (getattr(args, "registry", None)
                     or alpha_registry.default_registry_path())
    filter_kwargs = {
        "field": getattr(args, "field", None),
        "mechanism": getattr(args, "mechanism", None),
        "idea": getattr(args, "idea", None),
        "expression": getattr(args, "expression", None),
        "regex": getattr(args, "regex", False),
        "all_fields": getattr(args, "all_fields", None),
        "verdicts": getattr(args, "verdict", None),
        "min_fitness": getattr(args, "min_fitness", None),
        "family": getattr(args, "family", None),
        "min_sharpe": getattr(args, "min_sharpe", None),
    }

    indexed_result = None
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                indexed_result = index.list_entries(**filter_kwargs, limit=limit)
    except sqlite3.Error:
        indexed_result = None

    if indexed_result is not None:
        shown = indexed_result["entries"]
        document = {
            "registry": registry_path,
            "registry_entries": indexed_result["registry_entries"],
            "matched": indexed_result["matched"],
            "shown": indexed_result["shown"],
            "query": {
                "field": filter_kwargs["field"],
                "mechanism": filter_kwargs["mechanism"],
                "idea": filter_kwargs["idea"],
                "expression": filter_kwargs["expression"],
                "verdict": list(filter_kwargs["verdicts"] or []),
                "family": filter_kwargs["family"],
                "min_fitness": filter_kwargs["min_fitness"],
                "min_sharpe": filter_kwargs["min_sharpe"],
            },
            "verdict_counts": indexed_result["verdict_counts"],
            "mechanism_counts": indexed_result["mechanism_counts"],
            "family_counts": indexed_result["family_counts"],
            "summary": indexed_result["summary"],
            "already_tested": indexed_result["already_tested"],
            "entries": shown,
        }
    else:
        registry_path, entries = _ledger(args)
        matched = alpha_registry.find_entries(entries, **filter_kwargs)

        def fitness_key(entry):
            value = (entry.get("metrics") or {}).get("fitness")
            return value if isinstance(value, (int, float)) else float("-inf")

        matched.sort(key=fitness_key, reverse=True)
        shown = matched[:limit] if limit else matched
        verdict_counts, mechanisms, families = {}, {}, {}
        for entry in matched:
            verdict = entry.get("verdict") or "unknown"
            verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
            mechanism = entry.get("mechanism") or "unlabelled"
            mechanisms[mechanism] = mechanisms.get(mechanism, 0) + 1
            family = entry.get("family") or "unclassified"
            families[family] = families.get(family, 0) + 1
        document = {
            "registry": registry_path,
            "registry_entries": len(entries),
            "matched": len(matched),
            "shown": len(shown),
            "query": {
                "field": filter_kwargs["field"],
                "mechanism": filter_kwargs["mechanism"],
                "idea": filter_kwargs["idea"],
                "expression": filter_kwargs["expression"],
                "verdict": list(filter_kwargs["verdicts"] or []),
                "family": filter_kwargs["family"],
                "min_fitness": filter_kwargs["min_fitness"],
                "min_sharpe": filter_kwargs["min_sharpe"],
            },
            "verdict_counts": verdict_counts,
            "mechanism_counts": mechanisms,
            "family_counts": families,
            "summary": alpha_registry.summarize(matched),
            "already_tested": bool(matched),
            "entries": shown,
        }
    if getattr(args, "format", "json") == "markdown":
        document["markdown"] = alpha_registry.render_markdown(shown, title="Research ledger")
    return document


def _ledger(args):
    path = (getattr(args, "registry", None)
            or alpha_registry.default_registry_path())
    return path, alpha_registry.load_entries(path)


def cmd_ledger_label(args, _sink):
    """Rewrite the judgement columns of one entry.

    Appends rather than edits: the ledger is append-only and the newest record for
    a key wins, so a relabel keeps the earlier judgement visible.

    The response contains the stored ``entry`` and whether a new history row was
    ``written``, alongside the changed judgement columns and their earlier values.
    """
    path = getattr(args, "registry", None) or alpha_registry.default_registry_path()
    with alpha_registry.append_batch(path) as (latest, append):
        target = alpha_registry.resolve_entry(latest, args.alpha_id)
        if target is None:
            raise CliError("NOT_FOUND", f"no ledger entry for {args.alpha_id}",
                           "run `ledger list` to see what is recorded")
        if all(getattr(args, name, None) is None
               for name in ("family", "verdict", "mechanism", "idea", "note")):
            raise CliError("USAGE", "nothing to change",
                           "pass at least one of --family/--verdict/--mechanism/"
                           "--idea/--note")
        try:
            updated = alpha_registry.relabel(
                target, family=args.family, verdict=args.verdict,
                mechanism=args.mechanism, idea=args.idea, note=args.note)
        except ValueError as exc:
            raise CliError("INVALID_INPUT", str(exc),
                           "check --family, --verdict, and text arguments via `help ledger label`") from exc
        stored, written = append(updated)
    data = {
        "registry": path,
        "written": written,
        "entry": stored,
        "key": stored.get("key"),
        "alpha_id": stored.get("alpha_id"),
        "family": stored.get("family"),
        "verdict": stored.get("verdict"),
        "mechanism": stored.get("mechanism"),
        "before": {"family": target.get("family"),
                   "verdict": target.get("verdict"),
                   "mechanism": target.get("mechanism")},
    }

    return data


def cmd_ledger_impact(args, _sink):
    """Alphas that share a leg body with the given one."""
    registry_path = (getattr(args, "registry", None)
                     or alpha_registry.default_registry_path())
    indexed = None
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                indexed = index.impact_summary(args.alpha_id, min_shared=args.min_shared)
    except sqlite3.Error:
        indexed = None

    if indexed is not None:
        if not indexed["found"]:
            raise CliError("NOT_FOUND", f"no ledger entry for {args.alpha_id}",
                           f"run `ledger list` to inspect recorded keys or `ledger record {args.alpha_id}` to fetch from BRAIN")
        target = indexed["target"]
        bodies = indexed["bodies"]
        rows = indexed["rows"]
    else:
        _path, entries = _ledger(args)
        target = alpha_registry.resolve(entries, args.alpha_id)
        if target is None:
            raise CliError("NOT_FOUND", f"no ledger entry for {args.alpha_id}",
                           f"run `ledger list` to inspect recorded keys or `ledger record {args.alpha_id}` to fetch from BRAIN")
        bodies = alpha_registry.leg_bodies(target)
        rows = alpha_registry.shared_legs(entries, args.alpha_id,
                                          min_shared=args.min_shared)
    data = {
        "alpha_id": target.get("alpha_id"),
        "key": target.get("key"),
        "legs": [{"name": name, "body": body}
                 for name, body in bodies.items()],
        "shared_count": len(rows),
        "rows": rows[: args.limit],
        "note": ("legs are matched on the sub-expression body; a shared letter "
                 "means nothing on its own"),
    }

    return data


def cmd_ledger_lineage(args, _sink):
    """Parent chain for one alpha."""
    registry_path = (getattr(args, "registry", None)
                     or alpha_registry.default_registry_path())
    indexed = None
    if os.path.exists(registry_path) or os.path.exists(registry_index.index_path(registry_path)):
        try:
            with alpha_registry.indexed_registry(
                registry_path,
                prepare=lambda idx: idx.prepare_lineage_projection(),
            ) as index:
                if index is not None:
                    indexed = index.lineage_summary(args.alpha_id)
        except sqlite3.Error:
            indexed = None

    if indexed is not None:
        chain_rows, children_rows = indexed
        if not chain_rows:
            raise CliError("NOT_FOUND", f"no ledger entry for {args.alpha_id}",
                           "run `ledger list` to verify the Alpha ID or key")
    else:
        _path, entries = _ledger(args)
        chain = alpha_registry.lineage(entries, args.alpha_id)
        if not chain:
            raise CliError("NOT_FOUND", f"no ledger entry for {args.alpha_id}",
                           "run `ledger list` to verify the Alpha ID or key")
        children = alpha_registry.descendants(entries, args.alpha_id)
        chain_rows = [
            {"key": item.get("key"), "alpha_id": item.get("alpha_id"),
             "op": item.get("op"), "verdict": item.get("verdict"),
             "family": item.get("family"),
             "fitness": (item.get("metrics") or {}).get("fitness")}
            for item in chain
        ]
        children_rows = [{"key": item.get("key"), "alpha_id": item.get("alpha_id")}
                         for item in children]

    data = {
        "alpha_id": args.alpha_id,
        "depth": len(chain_rows),
        "chain": chain_rows,
        "children": children_rows,
        "note": ("lineage is recorded, never inferred; an empty op means the "
                 "record predates lineage capture"),
    }

    return data


def cmd_ledger_coverage(args, _sink):
    """How far the ledger is from having a countable family column."""
    registry_path = (getattr(args, "registry", None)
                     or alpha_registry.default_registry_path())
    data = None
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                data = index.coverage_summary(
                    list_missing=bool(args.list_missing),
                    limit=args.limit,
                )
    except sqlite3.Error:
        data = None

    if data is None:
        _path, entries = _ledger(args)
        summary = alpha_registry.unlabeled_summary(entries)
        data = {"summary": summary}
        if args.list_missing:
            missing = [entry for entry in entries if not entry.get("family")]
            missing.sort(key=lambda entry: entry.get("recorded_at") or "", reverse=True)
            data["missing"] = [
                {"key": entry.get("key"), "alpha_id": entry.get("alpha_id"),
                 "verdict": entry.get("verdict"),
                 "fitness": (entry.get("metrics") or {}).get("fitness"),
                 "mechanism": entry.get("mechanism")}
                for entry in missing[: args.limit]
            ]

    return data


def cmd_ledger_sync(args, _sink):
    """Capture a bounded, explicit account scope and report each repair independently."""
    from datetime import datetime, timezone
    from . import book_state
    from .alphas import _platform_entry
    limit = int(args.limit)
    pages = int(args.pages)
    record_limit = int(args.limit_record)
    max_wait = getattr(args, "max_wait_seconds", 300.0)
    if limit <= 0 or pages <= 0 or record_limit < 0:
        raise CliError("USAGE", "page size/pages must be positive and record limit non-negative",
                       "pass --limit >= 1, --pages >= 1, and --limit-record >= 0")
    if not math.isfinite(max_wait) or max_wait <= 0:
        raise CliError("USAGE", "--max-wait-seconds must be finite and positive",
                       "pass a positive wait budget in seconds, e.g. --max-wait-seconds 300")
    started = time.monotonic()
    deadline = started + max_wait
    page_size = min(limit, 100)
    wanted = {part.strip().upper() for part in str(args.status or "").split(",") if part.strip()}
    status_text = getattr(args, "platform_status", "ACTIVE")
    statuses = ([part.strip().upper() for part in str(status_text).split(",") if part.strip()]
                if status_text and str(status_text).upper() not in {"ALL", "NONE"} else [None])
    hidden = bool(getattr(args, "hidden", False))
    excluded_type = getattr(args, "alpha_type_not", None)
    scope = {"statuses": statuses, "hidden": hidden, "alpha_type_not": excluded_type,
             "record_statuses": sorted(wanted) or None,
             "order": args.order, "effective_page_size": page_size}
    registry = str(getattr(args, "registry", None) or alpha_registry.default_registry_path())
    latest = None
    try:
        with alpha_registry.indexed_registry(registry) as index:
            if index is not None:
                latest = {row["alpha_id"]: row for row in index.alpha_statuses()}
    except sqlite3.Error:
        latest = None
    if latest is None:
        registry, entries = _ledger(args)
        registry = str(registry or getattr(args, "registry", None) or alpha_registry.default_registry_path())
        latest = {entry["alpha_id"]: entry for entry in entries if entry.get("alpha_id")}

    def resume_command(record_count, *, pnl=False, budget=max_wait, page_count=pages):
        command = ["python", "research_cli.py", "ledger", "sync", "--limit-record", str(record_count),
                   "--pages", str(page_count), "--limit", str(limit), f"--order={args.order}",
                   "--max-wait-seconds", f"{budget:g}"]
        for flag, value in (("--platform-status", status_text), ("--status", args.status),
                            ("--alpha-type-not", excluded_type), ("--registry", getattr(args, "registry", None)),
                            ("--research-dir", getattr(args, "research_dir", None))):
            if value:
                command.append(f"{flag}={value}")
        if hidden:
            command.append("--hidden")
        if pnl:
            command.append("--pnl")
        return join(command)

    def pnl_skip_notice(member_count):
        return {"code": "PNL_NOT_REQUESTED",
                "message": "未拉取日 PnL（未指定 --pnl）；相关性与组合分析将使用旧缓存或缺数据。",
                "hint": resume_command(max(record_limit, member_count), pnl=True)}

    def work(session):
        platform, page_reports, errors = {}, [], []
        complete = True
        for status in statuses:
            exhausted = False
            seen = set()
            for page in range(pages):
                offset = page * page_size
                if time.monotonic() >= deadline:
                    errors.append({"status": status, "offset": offset,
                                   "error": "ledger sync exceeded its network wait budget"})
                    break
                try:
                    batch = ml.list_alphas(session, limit=page_size, offset=offset,
                                           order=args.order, status=status, hidden=hidden,
                                           alpha_type_not=excluded_type, deadline=deadline)
                except Exception as exc:
                    errors.append({"status": status, "offset": offset, "error": str(exc)})
                    complete = False
                    break
                ids = [row.get("id") for row in batch if row.get("id")]
                duplicate = bool(seen.intersection(ids)) or len(set(ids)) != len(ids)
                if duplicate or len(ids) != len(batch):
                    complete = False
                seen.update(ids)
                platform.update({row["id"]: row for row in batch if row.get("id")})
                page_reports.append({"status": status, "offset": offset,
                                     "count": len(batch), "duplicate_ids": duplicate})
                if len(batch) < page_size:
                    exhausted = True
                    break
            complete = complete and exhausted
        as_of = datetime.now(timezone.utc).isoformat()
        eligible = {alpha_id: row for alpha_id, row in platform.items()
                    if not wanted or str(row.get("status") or "").upper() in wanted}
        missing = sorted(set(eligible) - set(latest))
        drifted = sorted(alpha_id for alpha_id, row in eligible.items()
                         if alpha_id in latest and str(latest[alpha_id].get("status") or "").upper()
                         != str(row.get("status") or "").upper())
        # Absence from a partial/filtered listing is never itself a status change.
        # A complete capture permits individual reads; only those reads update rows.
        absent = sorted(alpha_id for alpha_id, row in latest.items()
                        if complete and alpha_id not in platform
                        and str(row.get("status") or "").upper() in book_state.BOOK_STATUSES
                        and (None in statuses or str(row.get("status") or "").upper() in statuses)
                        and (not wanted or str(row.get("status") or "").upper() in wanted))
        targets = list(dict.fromkeys(missing + drifted + absent + sorted(eligible)))
        member_ids = sorted(alpha_id for alpha_id, row in platform.items()
                            if str(row.get("status") or "").upper() in book_state.BOOK_STATUSES)
        snapshot = {"as_of": as_of, "scope": scope, "complete": complete,
                    "member_ids": member_ids, "member_count": len(member_ids),
                    "member_digest": book_state.member_digest(member_ids),
                    "listed_ids_digest": book_state.member_digest(platform),
                    "listed_count": len(platform), "pages": page_reports,
                    "errors": errors, "invalidated": False,
                    "coverage": "selected status/hidden/type scope only"}
        result = {"platform": len(platform), "ledger_ids": len(latest),
                  "missing": missing, "drifted": drifted, "absent_from_scope": absent,
                  "snapshot": snapshot, "dry_run": bool(args.dry_run),
                  "recorded": 0, "rows": [], "skipped_beyond_limit": max(0, len(targets) - record_limit)}
        if args.dry_run:
            pnl_requested = bool(getattr(args, "pnl", False))
            result.update(membership={"complete": False, "listing_complete": complete,
                                      "repair_planned": missing + drifted + absent,
                                      "reason": "read-only preview; no reconciliation performed"},
                          metadata={"complete": False, "planned": targets[:record_limit]},
                          pnl={"requested": pnl_requested, "complete": False, "reason": "read-only preview",
                               **(pnl_skip_notice(len(member_ids)) if not pnl_requested else {})})
            return result
        rows, repaired, reverse_drift, changed_during_capture = [], set(), [], []
        fetched = []

        def persist_fetched(pending):
            if not pending:
                return
            try:
                with alpha_registry.append_batch(registry) as (stored_by_key, append):
                    locked_latest = alpha_registry.latest_by_alpha_ids(
                        stored_by_key, [row["alpha_id"] for row, _ in pending]
                    )
                    for row, current in pending:
                        alpha_id = row["alpha_id"]
                        previous = locked_latest.get(alpha_id) or {}
                        try:
                            prior_status = (latest.get(alpha_id) or {}).get("status")
                            if previous.get("status") not in {prior_status, current.get("status")}:
                                if alpha_id not in changed_during_capture:
                                    changed_during_capture.append(alpha_id)
                                raise ValueError("local status changed during capture; refresh before writing")
                            entry = _platform_entry(current, alpha_id, previous, source="sync")
                            stored, written = append(entry)
                        except Exception as exc:
                            row.update(complete=False, error=str(exc))
                            continue
                        row.update(complete=True, written=written, status=stored.get("status"))
                        repaired.add(alpha_id)
                        if alpha_id in absent and str(stored.get("status") or "").upper() not in book_state.BOOK_STATUSES:
                            reverse_drift.append(alpha_id)
            except Exception as exc:
                for row, _current in pending:
                    if "complete" not in row:
                        row.update(complete=False, error=str(exc))

        raw_workers = getattr(args, "workers", _SYNC_METADATA_WORKERS)
        if raw_workers is None:
            raw_workers = _SYNC_METADATA_WORKERS
        max_workers = max(1, min(int(raw_workers), _SYNC_METADATA_WORKERS))
        planned_targets = targets[:record_limit]
        batch_size = max(1, int(_SYNC_WRITE_BATCH_SIZE))
        worker_count = min(max_workers, len(planned_targets)) if planned_targets else 0
        use_isolated = False
        if worker_count > 1:
            try:
                import requests
                use_isolated = isinstance(session, requests.Session)
            except ImportError:
                use_isolated = False

        thread_local = threading.local()
        created_sessions = []
        sessions_lock = threading.Lock()
        stop_event = threading.Event()
        fatal_error = None

        def get_worker_session():
            if not use_isolated:
                return session
            sess = getattr(thread_local, "session", None)
            if sess is None:
                sess = ml.isolated_session(session)
                thread_local.session = sess
                with sessions_lock:
                    created_sessions.append(sess)
            return sess

        def fetch_one(alpha_id):
            if stop_event.is_set() or time.monotonic() >= deadline:
                return ("skipped", None)
            try:
                current = ml.fetch_alpha_metrics(get_worker_session(), alpha_id, deadline=deadline)
                return ("ok", current)
            except (ml.AuthError, ml.CaptchaRequired) as exc:
                stop_event.set()
                return ("fatal", exc)
            except Exception as exc:
                return ("error", exc)

        def record_outcome(alpha_id, status, payload):
            row = {"alpha_id": alpha_id}
            rows.append(row)
            if status == "error":
                exc = payload
                row.update(complete=False, error=str(exc),
                           retry_after_seconds=getattr(exc, "retry_after", None))
                if getattr(exc, "details", None) is not None:
                    row["details"] = exc.details
                return
            current = payload
            if current.get("_deferred"):
                row.update(complete=False, error="alpha metrics read deferred",
                           retry_after_seconds=current.get("next_poll_after_seconds"))
                return
            if alpha_id in platform and current.get("status") != platform[alpha_id].get("status"):
                changed_during_capture.append(alpha_id)
            fetched.append((row, current))

        try:
            if worker_count <= 1:
                for start in range(0, len(planned_targets), batch_size):
                    if time.monotonic() >= deadline or fatal_error is not None:
                        break
                    wave = planned_targets[start:start + batch_size]
                    for alpha_id in wave:
                        if time.monotonic() >= deadline:
                            break
                        status, payload = fetch_one(alpha_id)
                        if status == "skipped":
                            break
                        if status == "fatal":
                            fatal_error = payload
                            break
                        record_outcome(alpha_id, status, payload)
                    if fetched and fatal_error is None:
                        pending, fetched = fetched, []
                        persist_fetched(pending)
            else:
                with ThreadPoolExecutor(max_workers=worker_count) as pool:
                    for start in range(0, len(planned_targets), batch_size):
                        if time.monotonic() >= deadline or fatal_error is not None:
                            break
                        wave = planned_targets[start:start + batch_size]
                        futures = [(alpha_id, pool.submit(fetch_one, alpha_id)) for alpha_id in wave]
                        for idx, (alpha_id, fut) in enumerate(futures):
                            try:
                                status, payload = fut.result()
                            except BaseException:
                                stop_event.set()
                                for _, remaining_fut in futures[idx + 1:]:
                                    remaining_fut.cancel()
                                raise
                            if status == "skipped":
                                continue
                            if status == "fatal":
                                fatal_error = payload
                                stop_event.set()
                                for _, remaining_fut in futures[idx + 1:]:
                                    remaining_fut.cancel()
                                break
                            record_outcome(alpha_id, status, payload)
                        if fetched and fatal_error is None:
                            pending, fetched = fetched, []
                            persist_fetched(pending)
        finally:
            persist_fetched(fetched)
            for sess in created_sessions:
                close_fn = getattr(sess, "close", None)
                if callable(close_fn):
                    close_fn()

        if fatal_error is not None:
            raise fatal_error
        metadata_elapsed = time.monotonic() - started
        if changed_during_capture:
            snapshot.update(invalidated=True, invalidation_reason="status changed during account capture",
                            changed_during_capture=changed_during_capture)
        pnl_rows = []
        pnl_requested = bool(getattr(args, "pnl", False))
        if pnl_requested:
            pnl_targets = member_ids[:record_limit]
            pnl_reports = {}
            pnl_errors = {}
            pnl_loaded = ml.fetch_daily_pnls(
                session,
                pnl_targets,
                cache_dir=Path(research_paths.resolve("pnl")),
                max_age_hours=0,
                reports=pnl_reports,
                errors=pnl_errors,
                deadline=deadline,
            )
            for alpha_id in pnl_targets:
                report = pnl_reports.get(alpha_id, {})
                if alpha_id in pnl_errors:
                    pnl_rows.append({**report, "alpha_id": alpha_id, "complete": False,
                                     "error": str(pnl_errors[alpha_id])})
                elif alpha_id in pnl_loaded:
                    series = pnl_loaded[alpha_id]
                    pnl_rows.append({**report, "alpha_id": alpha_id, "points": len(series or {}),
                                     "complete": report.get("complete") is True})
        membership_targets = set(missing + drifted + absent)
        membership_complete = (complete and not changed_during_capture
                               and membership_targets.issubset(repaired))
        result.update(recorded=sum(row.get("written", False) for row in rows), rows=rows,
                      wait_budget_exhausted=time.monotonic() >= deadline,
                      reverse_drift=reverse_drift,
                      membership={"complete": membership_complete, "listing_complete": complete,
                                  "scope": scope, "unrepaired_ids": sorted(membership_targets - repaired)},
                      metadata={"complete": complete and len(repaired) == len(targets),
                                "refreshed": len(repaired), "targets": len(targets),
                                "unrepaired_ids": sorted(set(targets) - repaired)},
                      pnl={"requested": pnl_requested,
                           "complete": pnl_requested and complete and len(pnl_rows) == len(member_ids)
                                       and all(row["complete"] for row in pnl_rows),
                           "rows": pnl_rows, "skipped_beyond_limit":
                               max(0, len(member_ids) - record_limit) if pnl_requested else len(member_ids)})
        if not result["metadata"]["complete"]:
            beyond_limit = max(0, len(targets) - record_limit)
            beyond_budget = min(len(targets), record_limit) - len(rows)
            failed_rows = [row for row in rows if not row.get("complete")]
            budget_exhausted = bool(beyond_budget or failed_rows and metadata_elapsed >= max_wait)
            reasons = []
            if beyond_limit:
                reasons.append(f"--limit-record {record_limit} 上限跳过 {beyond_limit} 条")
            if beyond_budget:
                reasons.append(f"本次 {max_wait:g} 秒预算耗尽，{beyond_budget} 条未发起回读")
            elif budget_exhausted:
                reasons.append(f"本次 {max_wait:g} 秒预算已耗尽")
            if failed_rows:
                reasons.append(f"{len(failed_rows)} 条回读或写入未完成")
            if not complete:
                reasons.append("平台列表范围未读齐")
            retry_after = max((row.get("retry_after_seconds") or 0 for row in failed_rows), default=0)
            message = (f"成员身份已完全对齐（{len(member_ids)}/{len(member_ids)}），"
                       if membership_complete else "成员身份尚未完全对齐，")
            message += (f"指标元数据只刷新 {len(repaired)}/{len(targets)}，"
                        f"其余 {len(targets) - len(repaired)} 条未刷新。" if len(repaired) < len(targets)
                        else f"已刷新已列出范围内的 {len(repaired)} 条指标元数据。")
            message += "原因包括" + "；".join(reasons) + "。"
            if retry_after or budget_exhausted:
                delay = f"服务端建议再等 {retry_after:g} 秒" if retry_after else "服务端未提供建议间隔"
                message += f"已等待 {metadata_elapsed:g} 秒，{delay}，本次等待上限 {max_wait:g} 秒。"
            retry_pages = pages if complete else pages * 2
            hint = resume_command(max(record_limit, len(targets)), page_count=retry_pages,
                                  budget=max_wait * 2 if budget_exhausted else max_wait)
            result["metadata"].update(code="LEDGER_METADATA_INCOMPLETE", message=message,
                                      hint=hint,
                                      details={"record_limit": record_limit, "beyond_record_limit": beyond_limit,
                                               "beyond_wait_budget": beyond_budget, "failed_rows": failed_rows,
                                               "listing_errors": errors, "elapsed_seconds": round(metadata_elapsed, 3),
                                               "max_wait_seconds": max_wait, "retry_after_seconds": retry_after or None})
        if not pnl_requested:
            result["pnl"].update(pnl_skip_notice(len(member_ids)))
        result["fully_reconciled"] = (result["membership"]["complete"] and result["metadata"]["complete"]
                                      and (not pnl_requested or result["pnl"]["complete"]))
        snapshot["reconciliation"] = {key: result[key]["complete"]
                                      for key in ("membership", "metadata", "pnl")}
        try:
            book_state.persist_snapshot(snapshot, registry)
            result["snapshot_persisted"] = True
        except Exception as exc:
            result.update(snapshot_persisted=False, snapshot_error=str(exc), fully_reconciled=False)
        return result

    return with_session(args, work, deadline=deadline)


def cmd_ledger_format(args, _sink):
    """Rewrite the ledger's stored expressions in the book's own multi-line style.

    The ledger is append-only and it is the record of what was actually simulated, so this
    refuses to write unless *every* row keeps its canonical identity: the expression text
    changes, `expression_hash` does not. A formatting pass that altered a hash would
    silently re-key the row and change what future dedupe matches against.

    A timestamped backup is written first; there is no undo otherwise.
    """
    import shutil
    from datetime import datetime, timezone
    import expression_lint

    path, entries = _ledger(args)
    registry = Path(path)
    if not registry.exists():
        raise CliError("INVALID_INPUT", f"no ledger at {registry}",
                       "check `brief` for the active research_dir or pass --registry PATH")
    changed = 0
    rewritten = []
    for entry in entries:
        original = entry.get("expression") or ""
        if not original.strip() or ml.is_python_language(alpha_registry.entry_language(entry)):
            rewritten.append(entry)
            continue
        formatted = expression_lint.pretty_expression(original)
        if formatted != original:
            changed += 1
        entry = dict(entry)
        entry["expression"] = formatted
        rewritten.append(entry)

    # Identity guard: hash both sides *now* rather than trusting the stored field, which
    # rows written before 2026-10-31 carry in the older `expr:` form. Comparing a fresh
    # hash against a legacy one flagged 1208 untouched rows on the first attempt.
    mismatches = []
    for before, after in zip(entries, rewritten):
        old_text = before.get("expression") or ""
        new_text = after.get("expression") or ""
        if not old_text.strip():
            continue
        language = alpha_registry.entry_language(before)
        if alpha_registry.expression_hash(old_text, language) != alpha_registry.expression_hash(new_text, language):
            mismatches.append(after.get("alpha_id") or after.get("key"))
    if mismatches:
        raise CliError("INVALID_INPUT",
                       f"{len(mismatches)} row(s) would change identity: {', '.join(mismatches[:5])}",
                       "formatting must be semantic-preserving; nothing was written")

    if args.dry_run:
        return {"path": str(registry), "rows": len(rewritten), "changed": changed,
                "written": False, "dry_run": True}

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = registry.with_suffix(registry.suffix + f".bak-{stamp}")
    shutil.copy2(registry, backup)
    temporary = registry.with_suffix(registry.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for entry in rewritten:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    temporary.replace(registry)
    return {"path": str(registry), "rows": len(rewritten), "changed": changed,
            "written": True, "backup": str(backup)}


def _book_marginals(entries, window_end="2023-01-01"):
    """Marginal contribution of every alpha with cached PnL, measured against the book.

    Two definitions were wrong before this one, and both looked plausible:

    * leave-one-out over *everything cached* made every dead-end arm look additive, because
      the "portfolio" was hundreds of unrelated alphas;
    * leave-one-out over the book only cannot score a candidate that is not in the book.

    The book is the fixed reference: ``S_own - rho(own, book) * S_book``. A book
    member contributes its own weight to the reference; an outside candidate does
    not. Both are scored against the same portfolio.
    """
    pnl_dir = Path(research_paths.ensure_dir()) / "pnl"

    latest = {row["alpha_id"]: row for row in entries if row.get("alpha_id")}
    series = pnl_snapshot.load_series_map(pnl_dir, latest, end_day=window_end)
    book_ids = [aid for aid in series if str(latest[aid].get("status") or "").upper() == "ACTIVE"]
    if len(book_ids) < 2:
        return {}
    shared = set(series[book_ids[0]])
    for aid in book_ids[1:]:
        shared.intersection_update(series[aid])
    dates = sorted(shared)
    if len(dates) < 200:
        return {}
    book = [sum(series[a][d] for a in book_ids) / len(book_ids) for d in dates]
    book_sharpe = stats.sharpe(book)
    if book_sharpe is None:
        return {}
    marginals = {}
    for alpha_id, values in series.items():
        if any(day not in values for day in dates):
            continue
        own = [values[d] for d in dates]
        rho = correlation.pearson(own, book)
        own_sharpe = stats.sharpe(own)
        if rho is None or own_sharpe is None:
            continue
        marginals[alpha_id] = round(own_sharpe - rho * book_sharpe, 3)
    return marginals


def _cards_path(args):
    explicit = getattr(args, "cards", None)
    if explicit:
        return Path(explicit).expanduser()
    return Path(research_paths.ensure_dir()) / "mechanism-cards.jsonl"


def _known_fields():
    """Field ids the catalog knows, for the card validation. ``None`` when unavailable."""
    try:
        import alpha_unit
        return set(alpha_unit.load_field_datasets() or {})
    except Exception:  # noqa: BLE001 - validation must not fail on a missing cache
        return None


def cmd_ledger_cards(args, _sink):
    """The queue of external knowledge, as mechanism cards.

    Retrieval is deliberately the last thing wired up: a card is the only shape external
    knowledge may enter in, because the fields that make it checkable (falsification
    condition, closest family, a real source) are exactly the ones a paper summary omits.
    Cards that fail validation are reported and *not* stored - a card with an invented
    field id is worse than no card, since it looks actionable.
    """
    path = _cards_path(args)
    known = _known_fields()

    if args.add:
        try:
            payload = json.loads(Path(args.add).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise CliError("INVALID_INPUT", f"cannot read card file: {exc}",
                           "pass a valid JSON mechanism card file") from exc
        incoming = payload if isinstance(payload, list) else [payload]
        accepted, rejected = [], []
        for card in incoming:
            ok, problems = mechanisms.validate_card(card, known_fields=known)
            if ok:
                card.setdefault("status", "UNTESTED")
                accepted.append(card)
            else:
                rejected.append({"mechanism_id": (card or {}).get("mechanism_id"),
                                 "problems": problems})
        if accepted:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                for card in accepted:
                    handle.write(json.dumps(card, ensure_ascii=False) + "\n")
        return {"path": str(path), "accepted": len(accepted), "rejected": rejected,
                "fields_checked_against": None if known is None else len(known)}

    cards = mechanisms.load_cards(path)
    if args.status:
        wanted = {part.strip().upper() for part in args.status.split(",")}
        cards = [card for card in cards
                 if str(card.get("status") or "UNTESTED").upper() in wanted]
    if args.show:
        for card in cards:
            if card.get("mechanism_id") == args.show:
                return {"path": str(path), "card": card,
                        "validation": mechanisms.validate_card(card, known_fields=known)}
        raise CliError("INVALID_INPUT", f"no card {args.show}",
                       "run `ledger cards` without --show to list available mechanism IDs")
    by_status = {}
    for card in cards:
        key = str(card.get("status") or "UNTESTED").upper()
        by_status[key] = by_status.get(key, 0) + 1
    summary = [{"mechanism_id": card.get("mechanism_id"),
                "status": str(card.get("status") or "UNTESTED").upper(),
                "block_guess": mechanisms.block_of(
                    ((card.get("implementation") or {}).get("candidate_expression") or "")),
                "closest_family": ((card.get("novelty") or {}).get("closest_existing_family")),
                "title": ((card.get("source") or {}).get("title") or "")[:60]}
               for card in cards]
    return {"path": str(path), "count": len(cards), "by_status": by_status,
            "cards": summary[: args.limit]}


#: Expressions that read a *change* rather than a level. This is a textual test on
#: purpose: the point is which arms the campaign actually wrote, not a semantic parse.
_CHANGE_MARKERS = mechanism_identity.CHANGE_MARKERS

_INDEXED_UPPER_WHERE = frozenset({"status", "region", "universe", "neutralization"})
_INDEXED_TEXT_WHERE = frozenset({"verdict", "family"})
_INDEXED_INT_WHERE = frozenset({"delay", "decay"})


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
            if value != value.upper():
                return None
            column = field
            param = value
        elif field in _INDEXED_INT_WHERE:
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


def _translate_mechanisms_where(where):
    """Translate ``--where`` into SQL clauses when all predicates hit indexed columns."""
    return _translate_where(where, allow_has_pnl=False)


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


def cmd_ledger_decay(args, _sink):
    """How much of the train-period Sharpe survives to the full window.

    Stability inside training does not guarantee clearing the platform's full-window
    fitness floor. The selection rule reads train-only Sharpe; the submit gate reads
    the full window, which contains the test year. The ratio describes how the
    construction's measured performance changes across those windows.

    ``train`` comes from the ledger's ``out_of_sample.train`` block, ``full`` from
    ``metrics.sharpe``; both are what the platform reported, so this needs no simulation.
    """
    import sqlite3

    registry_path = getattr(args, "registry", None)
    rows = None
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                rows = index.decay_summary(
                    min_train_sharpe=args.min_train_sharpe,
                    min_arms=args.min_arms,
                )
    except sqlite3.Error:
        rows = None

    if rows is None:
        from . import mechanisms

        latest = {}
        for entry in alpha_registry.load_entries(registry_path):
            key = entry.get("alpha_id") or entry.get("key")
            if key:
                latest[key] = entry

        rows_by_block = {}
        for entry in latest.values():
            expression = entry.get("expression") or ""
            split = entry.get("out_of_sample") or {}
            train = (split.get("train") or {}).get("sharpe")
            full = (entry.get("metrics") or {}).get("sharpe")
            if not expression or train is None or full is None:
                continue
            if abs(train) < args.min_train_sharpe:
                continue
            block = mechanisms.block_of(expression, alpha_registry.entry_language(entry))
            rows_by_block.setdefault(block, []).append(
                (float(train), float(full), entry.get("status")))

        rows = ledger_analytics.aggregate_decay(rows_by_block, min_arms=args.min_arms)
    return {
        "min_train_sharpe": args.min_train_sharpe,
        "min_arms": args.min_arms,
        "blocks": rows,
        "note": ("median_ratio = full-window Sharpe / train-period Sharpe. A block well "
                 "below 1 loses its edge in the test year; `book_ratio` is the same ratio "
                 "restricted to members that survived into the book."),
    }


def cmd_ledger_form(args, _sink):
    """Which construction reads better, a level or a change - measured per block.

    Aggregate the ledger by information block to compare arms written as a
    change against the arms written as a level, on median Sharpe *and* on directional
    reliability (share above +0.5 minus share below -0.5), because a block full of
    strongly negative arms is not a block with signal.

    Book members are excluded by default: they are survivors of a selection that this
    comparison is trying to characterise, so including them would count the winners twice.

    Results can change with the record-date split and with how the arms are written,
    as well as with the information itself. Read the verdict as a prior, not a law.
    """
    import sqlite3

    registry_path = getattr(args, "registry", None)
    include_book = getattr(args, "include_book", False)
    rows = None
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                rows = index.form_summary(
                    min_arms=args.min_arms,
                    min_per_form=args.min_per_form,
                    include_book=include_book,
                )
    except sqlite3.Error:
        rows = None

    if rows is None:
        from . import mechanisms

        latest = {}
        for entry in alpha_registry.load_entries(registry_path):
            key = entry.get("alpha_id") or entry.get("key")
            if key:
                latest[key] = entry

        excluded = set()
        if not include_book:
            excluded = {key for key, entry in latest.items()
                        if str(entry.get("status") or "").upper() in ("ACTIVE", "SUBMITTED")}

        buckets = {}
        for key, entry in latest.items():
            if key in excluded:
                continue
            expression = entry.get("expression") or ""
            sharpe = (entry.get("metrics") or {}).get("sharpe")
            if not expression or sharpe is None or ml.is_python_language(alpha_registry.entry_language(entry)):
                continue
            block = mechanisms.block_of(expression)
            form = "change" if any(marker in expression for marker in _CHANGE_MARKERS) else "level"
            bucket = buckets.setdefault(block, {"level": [], "change": []})
            bucket[form].append(float(sharpe))

        rows = ledger_analytics.aggregate_form(
            buckets,
            min_arms=args.min_arms,
            min_per_form=args.min_per_form,
        )
    return {
        "min_arms": args.min_arms,
        "min_per_form": args.min_per_form,
        "book_excluded": not getattr(args, "include_book", False),
        "blocks": rows,
        "note": ("net_positive = share(S>0.5) - share(S<-0.5); the verdict compares that "
                 "reliability, not the median, because a block of strongly negative arms "
                 "is not a block with signal."),
    }


def cmd_ledger_mechanisms(args, _sink):
    """How many independent mechanisms the book (or the ledger) actually holds.

    The campaign counts candidates by mechanism, but the only offline keys were the family
    label (too coarse) and PnL correlation (needs a simulation). This groups by
    ``(economic block, AST skeleton)`` - the definition "100 parameter variants count as
    one" - and reports size and median marginal per mechanism.
    """
    import sqlite3

    registry_path = getattr(args, "registry", None) or alpha_registry.default_registry_path()
    translated = _translate_mechanisms_where(args.where)
    data = None
    if translated is not None:
        where_clauses, where_params = translated
        statuses = ({part.strip().upper() for part in args.status.split(",")}
                    if args.status else None)
        try:
            with alpha_registry.indexed_registry(registry_path) as index:
                if index is not None:
                    marginals = _book_marginals(index.alpha_statuses()) if args.with_marginal else {}
                    data = index.mechanisms_summary(
                        marginals=marginals,
                        where_clauses=where_clauses,
                        where_params=where_params,
                        statuses=statuses,
                    )
        except sqlite3.Error:
            data = None
    if data is None:
        _path, entries = _ledger(args)
        selected = _ask_select(entries, args.where)
        if args.status:
            wanted = {part.strip().upper() for part in args.status.split(",")}
            selected = [entry for entry in selected
                        if str(entry.get("status") or "").upper() in wanted]
        marginals = _book_marginals(entries) if args.with_marginal else {}
        data = mechanisms.summarise(selected, marginals)
    data["filter"] = {"where": args.where, "status": args.status}
    if not args.list:
        data["rows"] = [row for row in data["rows"][: args.limit]]
    return data


def cmd_ledger_convergence(args, _sink):
    """Per-batch signals for "is this line of work exhausted".

    Structural novelty alone does not establish additive performance. Report the
    outcome number next to the structural one so the difference stays visible.
    """
    import sqlite3

    registry_path = getattr(args, "registry", None) or alpha_registry.default_registry_path()
    data = None
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                marginals = _book_marginals(index.alpha_statuses()) if not args.no_marginal else {}
                data = index.convergence_summary(
                    marginals=marginals,
                    recent_batches=args.batches,
                )
    except sqlite3.Error:
        data = None
    if data is None:
        _path, entries = _ledger(args)
        marginals = _book_marginals(entries) if not args.no_marginal else {}
        data = mechanisms.convergence(entries, marginals, recent_batches=args.batches)
    data["thresholds"] = {
        "additive_marginal": ledger_analytics.CONVERGENCE_ADDITIVE_MARGINAL,
        "min_train_sharpe": ledger_analytics.CONVERGENCE_MIN_TRAIN_SHARPE,
        "note": "trigger when recent_productive covers < 2 batches",
    }
    # `brief` must stay a sub-second read, and the marginal pass is the expensive part
    # (hundreds of PnL correlations). So the expensive command writes a snapshot and the
    # digest reads it, reporting how old it is rather than silently trusting it.
    from datetime import datetime, timezone
    snapshot = Path(research_paths.ensure_dir()) / "convergence.json"
    data["snapshot"] = str(snapshot)
    data["as_of"] = datetime.now(timezone.utc).isoformat()
    try:
        snapshot.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        data["snapshot"] = None
    return data


def _parse_cutoff_date(start):
    if isinstance(start, str):
        try:
            return date.fromisoformat(start[:10]).isoformat()
        except ValueError:
            pass
    return None


def _stability_cutoff(entry):
    start = ((entry.get("out_of_sample") or {}).get("test") or {}).get("startDate")
    return _parse_cutoff_date(start)


def cmd_ledger_stability(args, _sink):
    """Which book alphas earn their train Sharpe in only one half of train.

    A single aggregate train Sharpe can hide opposing regimes, and the test year may
    not be used to select. Splitting train in half keeps the evidence inside the
    period selection is allowed to see. A sign flip between halves warns that an
    edge may be regime-bound; stability within train does not rule out future decay.
    """
    registry_path = getattr(args, "registry", None) or alpha_registry.default_registry_path()
    translated = _translate_where(args.where, allow_has_pnl=True)
    statuses = ({part.strip().upper() for part in str(args.status).split(",") if part.strip()}
                if getattr(args, "status", None) else None)
    use_polars = bool(getattr(args, "polars", False))

    registry = registry_path
    latest = None
    all_cutoffs = None
    entries = None
    if translated is not None:
        where_clauses, where_params, pnl_presence = translated
        try:
            with alpha_registry.indexed_registry(registry_path) as index:
                if index is not None:
                    selected, indexed_cutoffs = index.stability_entries(
                        where_clauses=where_clauses,
                        where_params=where_params,
                        statuses=statuses,
                        include_all_cutoffs=use_polars,
                    )
                    if pnl_presence:
                        selected = _filter_by_pnl_presence(selected, pnl_presence)
                    latest = {}
                    for entry in selected:
                        key = entry.get("alpha_id")
                        if key:
                            latest[key] = entry
                    if indexed_cutoffs is not None:
                        all_cutoffs = {
                            alpha_id: _parse_cutoff_date(start)
                            for alpha_id, start in indexed_cutoffs.items()
                            if ml.valid_simulation_id(alpha_id)
                        }
        except sqlite3.Error:
            latest = None
            all_cutoffs = None

    if latest is None:
        registry, entries = _ledger(args)
        selected = _ask_select(entries, args.where)
        if statuses:
            selected = [entry for entry in selected
                        if str(entry.get("status") or "").upper() in statuses]
        latest = {}
        for entry in selected:
            key = entry.get("alpha_id")
            if key:
                latest[key] = entry          # ledger is append-only; last row wins

    pnl_dir = Path(research_paths.ensure_dir()) / "pnl"
    training, snapshot = None, None
    if use_polars:
        path = Path(research_paths.cache_root()) / "pnl-train.parquet"
        cache_paths = (path, path.with_suffix(".json"), path.with_suffix(".lock"))
        protect_output(args, registry, *cache_paths)
        if registry and Path(registry).expanduser().resolve() in {item.resolve() for item in cache_paths}:
            raise CliError("INVALID_INPUT", "--registry conflicts with the training PnL snapshot",
                           "pass a ledger JSONL path distinct from the Parquet snapshot cache")
        if all_cutoffs is not None:
            cutoffs = dict(all_cutoffs)
        else:
            cutoffs = {entry["alpha_id"]: _stability_cutoff(entry) for entry in entries
                       if ml.valid_simulation_id(entry.get("alpha_id"))}
        cutoffs.update({alpha_id: _stability_cutoff(entry) for alpha_id, entry in latest.items()
                        if alpha_id in cutoffs})
        training, state = pnl_snapshot.training_half_sharpes(pnl_dir, path, cutoffs, latest)
        snapshot = {"path": str(path), "state": state}
    fallback_series = None
    if training is None and not (snapshot is not None and snapshot.get("state") == "source_unavailable"):
        valid_ids = [aid for aid in latest if ml.valid_simulation_id(aid)]
        fallback_series = pnl_snapshot.load_series_map(pnl_dir, valid_ids) if valid_ids else {}
    rows = []
    for alpha_id, entry in latest.items():
        if (training is None or not ml.valid_simulation_id(alpha_id)
                or (alpha_id in training and training[alpha_id] is None)):
            if fallback_series is not None and ml.valid_simulation_id(alpha_id):
                pnl = fallback_series.get(alpha_id)
            elif ml.valid_simulation_id(alpha_id):
                import pnl_store

                committed, declared = pnl_store.read_committed(pnl_dir, [alpha_id])
                pnl = committed.get(alpha_id) if alpha_id in declared else pnl_snapshot.read_series(
                    pnl_dir / f"{alpha_id}.json",
                )
            else:
                pnl = None
            values = None if pnl is None else exp_compare.half_split_sharpes(pnl, _stability_cutoff(entry))
        else:
            values = training.get(alpha_id)
        if values is None:
            rows.append({"alpha_id": alpha_id, "status": entry.get("status"),
                         "family": entry.get("family"), "missing_pnl": True})
            continue
        first, second = values
        flip = (first is not None and second is not None
                and first * second < 0 and min(abs(first), abs(second)) >= args.min_move)
        rows.append({"alpha_id": alpha_id, "status": entry.get("status"),
                     "family": entry.get("family"),
                     "h1": None if first is None else round(first, 2),
                     "h2": None if second is None else round(second, 2),
                     "gap": None if first is None or second is None else round(abs(first - second), 2),
                     "flip": flip})
    measured = [row for row in rows if not row.get("missing_pnl")]
    flips = [row for row in measured if row.get("flip")]
    measured.sort(key=lambda row: -(row.get("gap") or 0))
    gaps = sorted(row["gap"] for row in measured if row.get("gap") is not None)
    data = {"count": len(measured), "flips": len(flips),
            "min_move": args.min_move,
            "median_gap": gaps[len(gaps) // 2] if gaps else None,
            "worst": measured[: args.limit]}
    if snapshot is not None:
        data["pnl_snapshot"] = snapshot
    if args.list:
        data["flip_list"] = flips
    return data


def cmd_ledger_styles(args, _sink):
    """What each alpha compares against: other stocks, its own history, or nothing.

    The same variable can behave differently when compared across stocks or against
    its own history. Where a book alpha never reads a field against its own past,
    that comparison is an untested construction choice; where it already does,
    the ledger can report the existing evidence.
    """
    registry_path = getattr(args, "registry", None) or alpha_registry.default_registry_path()
    translated = _translate_where(args.where, allow_has_pnl=True)
    statuses = ({part.strip().upper() for part in str(args.status).split(",") if part.strip()}
                if getattr(args, "status", None) else None)

    fast = None
    python_skipped = 0
    if translated is not None:
        where_clauses, where_params, pnl_presence = translated
        try:
            with alpha_registry.indexed_registry(registry_path) as index:
                if index is not None:
                    if not pnl_presence:
                        fast = index.select_where(
                            where_clauses=where_clauses,
                            where_params=where_params,
                            statuses=statuses,
                            is_python=False,
                        )
                        python_skipped = index.count_where(
                            where_clauses=where_clauses,
                            where_params=where_params,
                            statuses=statuses,
                            is_python=True,
                        )
                    else:
                        selected = index.select_where(
                            where_clauses=where_clauses,
                            where_params=where_params,
                            statuses=statuses,
                        )
                        selected = _filter_by_pnl_presence(selected, pnl_presence)
                        fast = [entry for entry in selected
                                if not ml.is_python_language(ml.alpha_language(entry))]
                        python_skipped = len(selected) - len(fast)
        except sqlite3.Error:
            fast = None

    if fast is None:
        _path, entries = _ledger(args)
        selected = _ask_select(entries, args.where)
        if statuses:
            selected = [entry for entry in selected
                        if str(entry.get("status") or "").upper() in statuses]
        fast = [entry for entry in selected if not ml.is_python_language(ml.alpha_language(entry))]
        python_skipped = len(selected) - len(fast)

    data = styles.summarize(fast)
    if python_skipped:
        data["python_skipped"] = python_skipped
    data["filter"] = {"where": getattr(args, "where", None),
                      "status": getattr(args, "status", None)}
    if args.list:
        data["static"] = [row for row in data["rows"] if row["comparison"] == "static"]
    if not args.list:
        for row in data["rows"]:
            row.pop("expression", None)
    return data


#: Aggregations --stat understands. ``floor_share`` is separate from the metric
#: aggregations because it answers a question about the sample rather than about a
#: column: how much of it is paying the ``max(turnover, 0.125)`` tax.
_ASK_STATS = ("n", "floor_share", "median", "mean", "p25", "p75", "min", "max")

_ASK_TURNOVER_FLOOR = 0.125


def _ask_field(entry, field):
    """Read one grouping/filter field off a ledger entry."""
    if field in ("status", "verdict", "family"):
        return entry.get(field)
    if field == "month":
        return (entry.get("recorded_at") or "")[:7] or None
    return (entry.get("settings") or {}).get(field)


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


def _ask_passes(entry, filters):
    for field, op, value in filters:
        if field == "check":
            name, _, expected = value.partition(":")
            actual = ((entry.get("checks") or {}).get(name) or {}).get("result")
            hit = str(actual or "") == expected
        elif field == "has":
            hit = _ask_has(entry, value)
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
    selected = []
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        available = _ask_pnls(batch).keys()
        selected.extend(row for row in batch if all((row.get("alpha_id") in available) == wanted
                                                    for wanted in presence))
    return selected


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
    """Within-panel slope of ``axis`` against each metric.

    A panel is one construction under one set of settings, so the only thing varying
    inside it is the knob itself. Pooling the corpus instead measures how big alphas
    differ from small ones, which is a different question and a misleading answer.
    """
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


def _ask_pnls(entries, factor_ids=()):
    ids = [row["alpha_id"] for row in entries if row.get("alpha_id")]
    ids.extend(factor_ids)
    return pnl_snapshot.load_series_map(Path(research_paths.ensure_dir()) / "pnl", ids)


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
    """Correlate every matched alpha against the average PnL of ``factor_ids``.

    This is the question a cluster count cannot answer: if a dozen alphas are all a
    re-parameterisation of one price leg, they correlate ~1 with the same factor and
    the book holds one bet, not a dozen. Building the factor from *already measured*
    members is what makes it a decomposition rather than a guess - the members come
    from an ablation that said "this leg carries that alpha".
    """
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
    # Every standardized row has the same sample-size multiplier, which
    # cancels in the final correlation. A constant factor contributes zero.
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
    """Answer one read-only question about the ledger, in the shape it is asked.

    Every analysis in the 2026-11 campaign was the same four moves -- filter, group,
    aggregate, compare -- retyped as an inline script, which meant each one was
    written outside the test suite and re-derived the next time it was needed. This
    verb is that shape once: the filter is ``--where``, the group is ``--by``, the
    aggregate is ``--stat``, and the comparison is ``--panel``/``--matrix``.
    """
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
        except sqlite3.Error:
            matched = None
    if matched is None:
        _path, entries = _ledger(args)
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
        # Build the factor from a query instead of a pasted id list: "correlate every
        # candidate against the book" is `--factor-where status=ACTIVE`. A pasted list
        # of ids becomes stale as the book changes.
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
                except sqlite3.Error:
                    factor_ids = None
        if factor_ids is None:
            if entries is None:
                _path, entries = _ledger(args)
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
