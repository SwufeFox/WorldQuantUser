"""Commands for recording, labelling and inspecting the local research ledger."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from pathlib import Path
from shlex import join

import alpha_registry
import cache_store
import machine_lib as ml
import registry_index
import research_paths

from .runtime import CliError, with_session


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
    raw_verdicts = getattr(args, "verdict", None)
    verdicts = list(raw_verdicts) if raw_verdicts is not None else None
    filter_kwargs = {
        "field": getattr(args, "field", None),
        "mechanism": getattr(args, "mechanism", None),
        "idea": getattr(args, "idea", None),
        "expression": getattr(args, "expression", None),
        "regex": getattr(args, "regex", False),
        "all_fields": getattr(args, "all_fields", None),
        "verdicts": verdicts,
        "min_fitness": getattr(args, "min_fitness", None),
        "family": getattr(args, "family", None),
        "min_sharpe": getattr(args, "min_sharpe", None),
    }

    query = {
        "field": filter_kwargs["field"],
        "mechanism": filter_kwargs["mechanism"],
        "idea": filter_kwargs["idea"],
        "expression": filter_kwargs["expression"],
        "verdict": list(verdicts or []),
        "family": filter_kwargs["family"],
        "min_fitness": filter_kwargs["min_fitness"],
        "min_sharpe": filter_kwargs["min_sharpe"],
    }

    result = None
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                result = index.list_entries(**filter_kwargs, limit=limit)
    except (sqlite3.Error, OSError):
        result = None

    if result is None:
        registry_path, entries = _ledger(args)
        matched = alpha_registry.find_entries(entries, **filter_kwargs)
        result = alpha_registry.build_list_result(
            matched,
            registry_total=len(entries),
            limit=limit,
        )

    shown = result["entries"]
    document = {
        "registry": registry_path,
        "registry_entries": result["registry_entries"],
        "matched": result["matched"],
        "shown": result["shown"],
        "query": query,
        "verdict_counts": result["verdict_counts"],
        "mechanism_counts": result["mechanism_counts"],
        "family_counts": result["family_counts"],
        "summary": result["summary"],
        "already_tested": result["already_tested"],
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
    except (sqlite3.Error, OSError):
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
        except (sqlite3.Error, OSError):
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
    except (sqlite3.Error, OSError):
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
    from datetime import datetime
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
    except (sqlite3.Error, OSError):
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
        from . import consultant_scope

        c_state = consultant_scope.ensure_consultant_state(
            session, research_dir=getattr(args, "research_dir", None)
        )
        filter_cons = bool(
            c_state.get("is_consultant") and not bool(getattr(args, "include_non_consultant", False))
        )
        ignored_non_consultant = []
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
                for row in batch:
                    rid = row.get("id")
                    if not rid:
                        continue
                    if filter_cons and str(row.get("status") or "").upper() in book_state.BOOK_STATUSES:
                        if consultant_scope.is_non_consultant_alpha(row, consultant_state=c_state):
                            ignored_non_consultant.append(rid)
                            continue
                    platform[rid] = row
                page_reports.append({"status": status, "offset": offset,
                                     "count": len(batch), "duplicate_ids": duplicate})
                if len(batch) < page_size:
                    exhausted = True
                    break
            complete = complete and exhausted
        as_of = datetime.now(UTC).isoformat()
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
                        and not (filter_cons and consultant_scope.is_non_consultant_alpha(row, consultant_state=c_state))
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
                  "recorded": 0, "rows": [], "skipped_beyond_limit": max(0, len(targets) - record_limit),
                  **({"consultant_filtered": True,
                      "ignored_non_consultant_count": len(set(ignored_non_consultant))}
                     if filter_cons else {})}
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
                            prev_norm = str(previous.get("status") or "").upper() or None
                            prior_norm = str(prior_status or "").upper() or None
                            curr_norm = str(current.get("status") or "").upper() or None
                            if prev_norm not in {prior_norm, curr_norm}:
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
        stop_event = threading.Event()
        fatal_error = None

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

        with ml.worker_sessions(session, worker_count, factory=ml.isolated_session) as get_worker_session:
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
    """Format a FASTEXPR string/draft spec, or rewrite ledger expressions in multi-line style.

    When a positional ``target`` (FASTEXPR string or draft spec ``.json``) is supplied,
    previews or writes the formatted expression/spec via ``exp_compare.cmd_fmt``.
    When omitted, rewrites ``alpha-registry.jsonl`` while verifying canonical
    ``expression_hash`` identity and saving a timestamped backup first.
    """
    if getattr(args, "target", None):
        from . import exp_compare

        return exp_compare.cmd_fmt(args, _sink)

    import shutil
    from datetime import datetime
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

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = registry.with_suffix(registry.suffix + f".bak-{stamp}")
    shutil.copy2(registry, backup)
    mode = registry.stat().st_mode & 0o777
    with cache_store.atomic_write(registry, mode=mode) as handle:
        for entry in rewritten:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"path": str(registry), "rows": len(rewritten), "changed": changed,
            "written": True, "backup": str(backup)}


from .ledger_ask import (  # noqa: E402
    _ASK_STATS as _ASK_STATS,
    _ASK_TURNOVER_FLOOR as _ASK_TURNOVER_FLOOR,
    _INDEXED_INT_WHERE as _INDEXED_INT_WHERE,
    _INDEXED_TEXT_WHERE as _INDEXED_TEXT_WHERE,
    _INDEXED_UPPER_WHERE as _INDEXED_UPPER_WHERE,
    _ask_factor as _ask_factor,
    _ask_field as _ask_field,
    _ask_filters as _ask_filters,
    _ask_has as _ask_has,
    _ask_matrix as _ask_matrix,
    _ask_panel as _ask_panel,
    _ask_passes as _ask_passes,
    _ask_pnls as _ask_pnls,
    _ask_quantile as _ask_quantile,
    _ask_select as _ask_select,
    _ask_stat as _ask_stat,
    _filter_by_pnl_presence as _filter_by_pnl_presence,
    _translate_where as _translate_where,
    cmd_ask as cmd_ask,
)
from .ledger_reports import (  # noqa: E402
    _CHANGE_MARKERS as _CHANGE_MARKERS,
    _book_marginals as _book_marginals,
    _cards_path as _cards_path,
    _known_fields as _known_fields,
    _parse_cutoff_date as _parse_cutoff_date,
    _stability_cutoff as _stability_cutoff,
    _translate_mechanisms_where as _translate_mechanisms_where,
    cmd_ledger_cards as cmd_ledger_cards,
    cmd_ledger_convergence as cmd_ledger_convergence,
    cmd_ledger_decay as cmd_ledger_decay,
    cmd_ledger_form as cmd_ledger_form,
    cmd_ledger_mechanisms as cmd_ledger_mechanisms,
    cmd_ledger_stability as cmd_ledger_stability,
    cmd_ledger_styles as cmd_ledger_styles,
)
