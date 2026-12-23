"""A shelf for alphas that passed the submission checks but were not submitted.

Why this exists: a candidate that clears every platform check is finished work, and
submitting it is irreversible. Two things make "hold it" the right default:

* the platform's self-correlation is measured against a snapshot, so a candidate that
  is independent today may collide after a few more submissions - the value of a held
  alpha decays as the book grows;
* a book wants timing. A candidate may offer a return profile the book could need
  later; holding it preserves the choice of when to submit.

So each entry stores the evidence *as it was when the alpha was shelved*, including
the book size at that moment. `buffer list` reports both the stored value and how
stale it is, and `buffer submit` re-checks before spending the irreversible step.

The file is append-only JSONL next to the ledger: a shelf entry is an event
(`shelved`, `consumed`, `dropped`), and the current state is the last event per alpha.
Rewriting a single JSON document would lose why an alpha left the shelf.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
import threading

import alpha_registry
import cache_store
from check_evidence import normalize_checks, summarize_checks
import machine_lib as ml
import research_paths

from .runtime import CliError, with_session

BUFFER_FILENAME = "submit-buffer.jsonl"
SEEDS_FILENAME = "seeds.jsonl"
SEED_CATEGORIES = ("ANALYST", "FUNDAMENTAL", "PRICE_VOLUME", "SENTIMENT", "VOLUME")

#: Above this, the platform would refuse the submission.
GATE = 0.70


def buffer_path(args=None):
    """Resolve the shelf file, honouring ``--buffer`` for tests and alt workspaces."""
    explicit = getattr(args, "buffer", None) if args is not None else None
    if explicit:
        return Path(explicit).expanduser()
    return Path(research_paths.research_dir()) / BUFFER_FILENAME


def read_events(path):
    """Every shelf event, oldest first. A malformed line is skipped, not fatal."""
    events = []
    if not Path(path).exists():
        return events
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
            if isinstance(event, dict):
                events.append(event)
        except ValueError:
            continue
    return events


def _apply_shelf_event(state, event):
    """Apply one shelf journal event to ``state`` in place."""
    alpha_id = event.get("alpha_id")
    if not alpha_id:
        return
    kind = event.get("event")
    if kind == "shelved":
        state[alpha_id] = dict(event)
    elif kind == "status_synced":
        entry = state.setdefault(alpha_id, {"alpha_id": alpha_id, "eligible": False})
        entry.update({key: value for key, value in event.items()
                      if key not in {"event", "at", "event_id"}})
        if event.get("platform_status") == "ACTIVE":
            entry.update(state="consumed", closed_at=event.get("date_submitted") or event.get("at"))
    elif kind in {"consumed", "dropped"}:
        entry = state.get(alpha_id)
        if entry is not None:
            entry["state"] = kind
            entry["closed_at"] = event.get("at")


def shelf_state(events):
    """Current shelf: ``{alpha_id: entry}`` for the last event of each alpha."""
    state = {}
    for event in events:
        _apply_shelf_event(state, event)
    return state


def _append_batch(path, candidate_events):
    """Append a batch of shelf events atomically under one lock, parse, and rewrite."""
    candidate_events = list(candidate_events)
    if not candidate_events:
        return []
    path = Path(path)
    with cache_store.file_lock(str(path) + ".lock"):
        events = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    event_row = json.loads(line)
                    if not isinstance(event_row, dict):
                        raise ValueError("shelf contains a non-object event")
                    events.append(event_row)
        state = shelf_state(events)
        last_by_alpha = {}
        for row in events:
            last_by_alpha[row.get("alpha_id")] = row
        comparable = lambda row: {key: value for key, value in row.items()
                                  if key not in {"at", "event_id"}}
        results = []
        changed = False
        for event in candidate_events:
            alpha_id = event.get("alpha_id")
            previous = last_by_alpha.get(alpha_id)
            kind = event.get("event")
            if kind in {"consumed", "dropped"}:
                current = state.get(alpha_id)
                if not current or current.get("state") in {"consumed", "dropped"}:
                    results.append(False)
                    continue
            if kind == "status_synced":
                current = state.get(alpha_id, {})
                if all(current.get(key) == value for key, value in event.items()
                       if key not in {"event", "at", "selection_id"}):
                    results.append(False)
                    continue
            if previous and comparable(previous) == comparable(event):
                results.append(False)
                continue
            accepted = dict(event)
            accepted["event_id"] = hashlib.sha256(json.dumps(
                {"event": comparable(accepted), "previous": previous}, sort_keys=True,
                separators=(",", ":")).encode("utf-8")).hexdigest()
            events.append(accepted)
            last_by_alpha[alpha_id] = accepted
            _apply_shelf_event(state, accepted)
            changed = True
            results.append(True)
        if not changed:
            return results
        fd, temporary = tempfile.mkstemp(prefix="." + path.name, suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                for row in events:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return results


def _append(path, event):
    """Replace the event stream atomically under one dedupe/transition lock."""
    return _append_batch(path, [event])[0]


def consume_submission(args, selection_id=None, *, current=None, checks=None):
    """Consume only an open matching shelf entry; repeats have no effect."""
    path = buffer_path(args)
    if current is not None:
        recorded = _record_platform_status(path, args.alpha_id, current, checks=checks,
                                           selection_id=selection_id)
        return {"complete": True, "consumed": recorded, "path": str(path), "status": "SUBMITTED"}
    if not path.exists():
        return {"complete": True, "consumed": False, "reason": "not shelved"}
    written = _append(path, {"event": "consumed", "alpha_id": args.alpha_id,
                             "at": datetime.now(timezone.utc).isoformat(),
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
             "at": datetime.now(timezone.utc).isoformat()}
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


def cmd_shelf_sync(args, _sink):
    """Refresh the shelf's status from BRAIN without submitting anything."""
    from .alphas import _submission_path

    path = buffer_path(args)
    if getattr(args, "all", False):
        ids = sorted(shelf_state(read_events(path)))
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
        fetched = {}
        if workers == 1:
            for alpha_id in valid_ids:
                try:
                    fetched[alpha_id] = ml.fetch_alpha_metrics(session, alpha_id)
                except ml.AuthError:
                    raise
                except (ml.BrainError, CliError, OSError, cache_store.CacheError, ValueError) as exc:
                    results[alpha_id] = {"alpha_id": alpha_id,
                                         "error": {"code": getattr(exc, "code", "SERVICE_ERROR"),
                                                   "message": str(exc)}}
        else:
            abort = threading.Event()

            def fetch_one(alpha_id):
                if abort.is_set():
                    return None
                return ml.fetch_alpha_metrics(session, alpha_id)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_id = {pool.submit(fetch_one, alpha_id): alpha_id for alpha_id in valid_ids}
                try:
                    for fut in as_completed(future_to_id):
                        alpha_id = future_to_id[fut]
                        try:
                            fetched[alpha_id] = fut.result()
                        except ml.AuthError:
                            abort.set()
                            for pending in future_to_id:
                                pending.cancel()
                            raise
                        except (ml.BrainError, CliError, OSError, cache_store.CacheError, ValueError) as exc:
                            results[alpha_id] = {"alpha_id": alpha_id,
                                                 "error": {"code": getattr(exc, "code", "SERVICE_ERROR"),
                                                           "message": str(exc)}}
                except BaseException:
                    abort.set()
                    for pending in future_to_id:
                        pending.cancel()
                    raise

        pending_ids = []
        pending_events = []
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
                pending_ids.append(alpha_id)
                pending_events.append(event)
                results[alpha_id] = {"alpha_id": alpha_id, "platform_status": current["status"], "updated": False}

        if pending_events:
            try:
                with ExitStack() as stack:
                    for alpha_id in sorted(pending_ids):
                        stack.enter_context(cache_store.file_lock(str(_submission_path(alpha_id)) + ".lock"))
                    written_flags = _append_batch(path, pending_events)
            except (OSError, cache_store.CacheError, ValueError) as exc:
                error = {"code": getattr(exc, "code", "SERVICE_ERROR"), "message": str(exc)}
                for alpha_id in pending_ids:
                    results[alpha_id] = {"alpha_id": alpha_id, "error": dict(error)}
            else:
                for alpha_id, written in zip(pending_ids, written_flags):
                    results[alpha_id]["updated"] = written

        return summarize()

    return with_session(args, work)


def _book_evidence(args, entries=None):
    from .book_state import BOOK_STATUSES, describe_book
    registry = getattr(args, "registry", None) or alpha_registry.default_registry_path()
    if entries is None:
        try:
            with alpha_registry.indexed_registry(registry) as index:
                if index is not None:
                    entries = index.entries_by_status(BOOK_STATUSES)
        except (sqlite3.Error, OSError):
            entries = None
        if entries is None:
            entries = alpha_registry.load_entries(registry)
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
        return Path(explicit).expanduser()
    return Path(research_paths.research_dir()) / SEEDS_FILENAME


def read_seeds(path):
    """Read seeds without silently discarding damaged or unrelated state."""
    state = {}
    if not Path(path).exists():
        return state
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError("seed store contains invalid JSON at line %d" % number) from exc
        if not isinstance(row, dict) or not ml.valid_simulation_id(row.get("alpha_id")):
            raise ValueError("seed store has no valid Alpha ID at line %d" % number)
        state[row["alpha_id"]] = row
    return state


def validate_seed(name, category, tags, description):
    """Return the list of missing/invalid seed fields; empty means valid."""
    from . import description as description_mod

    problems = []
    if not isinstance(name, str) or not name.strip():
        problems.append("name")
    if category not in SEED_CATEGORIES:
        problems.append("category (one of %s)" % ", ".join(SEED_CATEGORIES))
    if (not isinstance(tags, (list, tuple)) or not all(isinstance(t, str) for t in tags)
            or not any(t.strip() for t in tags)):
        problems.append("tags (at least one)")
    description_length = len(description.strip()) if isinstance(description, str) else 0
    if description_length < 100:
        problems.append("description (actual=%d characters; minimum=100)" % description_length)
    elif description_length:
        review = description_mod.check(description)
        if not review["required_ok"]:
            problems.append(
                "description (official Power Pool template: %s)"
                % "; ".join(review["template_errors"] or review["errors"])
            )
    return problems


def submission_seed(args, current):
    """Validate local seed evidence for a new submission, without writing it."""
    path = seeds_path(args)
    try:
        seed = read_seeds(path).get(args.alpha_id)
    except (OSError, ValueError) as exc:
        raise CliError("INVALID_INPUT", "cannot read seed store safely: %s" % exc,
                       "repair the seed store before starting a new submission") from exc
    if seed is None:
        raise CliError("INVALID_INPUT", "%s is not in the seed store" % args.alpha_id,
                       "add it with buffer add and its name, category, tags and description first")
    problems = validate_seed(seed.get("name"), seed.get("category"),
                             seed.get("tags"), seed.get("description"))
    if problems:
        raise CliError("INVALID_INPUT", "stored seed missing or invalid: " + ", ".join(problems),
                       "refresh it with buffer add and complete seed metadata")
    if current.get("id") not in (None, args.alpha_id):
        raise CliError("SERVICE_ERROR", "platform Alpha identity differs from the requested seed",
                       "verify the Alpha ID with `alpha get %s`" % args.alpha_id)
    if seed.get("expression") is not None and not isinstance(seed["expression"], str):
        raise CliError("INVALID_INPUT", "stored seed expression must be text",
                       "refresh the seed entry with `buffer add`")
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
                       "refresh the seed entry with `buffer add`")
    if isinstance(saved_settings, dict) and isinstance(observed_settings, dict):
        if any(saved_settings[key] != observed_settings[key] for key in saved_settings.keys() & observed_settings.keys()):
            raise CliError("INVALID_INPUT", "stored seed settings differ from this Alpha ID",
                           "verify you are using the matching Alpha ID and seed store")
    return seed


def _normalized_description(text):
    return " ".join((text or "").replace("\r\n", "\n").replace("\r", "\n").split())


def _write_seed(path, row):
    path = Path(path)
    if not isinstance(row, dict) or not ml.valid_simulation_id(row.get("alpha_id")):
        raise ValueError("seed requires a valid Alpha ID")
    problems = validate_seed(row.get("name"), row.get("category"), row.get("tags"), row.get("description"))
    if problems:
        raise ValueError("seed missing or invalid: " + ", ".join(problems))
    with cache_store.file_lock(str(path) + ".lock"):
        existing = read_seeds(path)
        if row["alpha_id"] in existing:
            merged = {**existing[row["alpha_id"]], **row}
            row = merged
            comparable = lambda value: {key: item for key, item in value.items() if key != "recorded_at"}
            if comparable(existing[row["alpha_id"]]) == comparable(row):
                return False
        lines = [json.dumps(r, ensure_ascii=False) for r in existing.values()
                 if r.get("alpha_id") != row["alpha_id"]]
        lines.append(json.dumps(row, ensure_ascii=False))
        cache_store.write_text_atomic(path, "\n".join(lines) + "\n")
        return True


def open_shelf(path):
    """Return live entries in stable ID order, excluding consumed and dropped alphas."""
    state = shelf_state(read_events(path))
    return [entry for _, entry in sorted(state.items())
            if entry.get("state") not in {"consumed", "dropped"}]


def shelf_submission_plan(entries, args, *, registry_entries=None):
    """Plan from training Sharpe and the intersection of each pair's training dates."""
    from . import book_state, pnl_snapshot, submission_planner

    threshold = getattr(args, "max_correlation", GATE)
    if not 0 < threshold <= 1:
        raise CliError("INVALID_INPUT", "--max-correlation must be in (0, 1]",
                       "choose a positive correlation limit no greater than 1")
    weights = {}
    for entry in entries:
        weight = (entry.get("train") or {}).get("sharpe")
        if type(weight) in (int, float) and math.isfinite(weight) and weight > 0:
            weights[entry["alpha_id"]] = weight

    series = {}
    if len(weights) >= 2:
        if registry_entries is None:
            registry_path = getattr(args, "registry", None)
            latest = None
            try:
                with alpha_registry.indexed_registry(registry_path) as index:
                    if index is not None:
                        latest = index.latest_by_alpha_ids(list(weights))
            except (sqlite3.Error, OSError):
                latest = None
            if latest is None:
                registry_entries = alpha_registry.load_entries(registry_path)
                latest = {row["alpha_id"]: row for row in registry_entries
                          if row.get("alpha_id") in weights}
        else:
            source_rows = (registry_entries.values() if isinstance(registry_entries, dict)
                           else registry_entries)
            latest = {row["alpha_id"]: row for row in source_rows
                      if row.get("alpha_id") in weights}
        try:
            bounds, _ = book_state.test_boundaries(latest, weights)
        except ValueError as exc:
            raise CliError("INVALID_INPUT", str(exc),
                           "check the recorded test start date in the selected registry") from exc
        # Clipping each series once gives every pair the earlier exclusive end.
        # IDs without a boundary stay in weights, with all their pairs unknown.
        if len(bounds) >= 2:
            series = pnl_snapshot.load_series_map(research_paths.resolve("pnl"), bounds, cutoffs=bounds)
    return submission_planner.plan_from_pnl(weights, series, max_correlation=threshold,
                                            weight_basis="train_sharpe")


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
    book_entries = None
    shelf_entries = None
    shelf_ids = [entry["alpha_id"] for entry in entries if entry.get("alpha_id")]
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                book_entries = index.entries_by_status(book_state.BOOK_STATUSES)
                shelf_entries = (index.latest_by_alpha_ids(shelf_ids)
                                 if len(entries) >= 2 else {})
    except (sqlite3.Error, OSError):
        book_entries = None
        shelf_entries = None
    if book_entries is None:
        registry_entries = alpha_registry.load_entries(registry_path)
        book_entries = registry_entries
        shelf_entries = registry_entries
    current_evidence = _book_evidence(args, book_entries)
    current_book = current_evidence["local"]["member_count"]
    from . import costs
    rows = []
    for entry in entries:
        alpha_id = entry["alpha_id"]
        shelved_book = entry.get("book_size")
        stored_digest = ((entry.get("book") or {}).get("local") or {}).get("member_digest")
        stale = (stored_digest != current_evidence["local"]["member_digest"]
                 if stored_digest else
                 (shelved_book != current_book if shelved_book is not None and current_book is not None
                  else None))
        rows.append({
            "alpha_id": alpha_id,
            "status": entry.get("status"),
            "train_fitness": (entry.get("train") or {}).get("fitness"),
            "train_sharpe": (entry.get("train") or {}).get("sharpe"),
            "turnover": (entry.get("train") or {}).get("turnover"),
            "self_correlation": entry.get("self_correlation"),
            "eligible": bool(entry.get("eligible")) and stale is False,
            "eligibility": "eligible" if entry.get("eligible") and stale is False else "unknown",
            "selection_id": entry.get("selection_id"),
            "costs": costs.evidence(entry.get("train") or {}, "train", getattr(args, "cost_bps", None)),
            "book_evidence_at_shelving": entry.get("book"),
            # How much of the train-period Sharpe survives the test year. The submit gate
            # reads the full window, which is four-fifths train, so a candidate can pass
            # while its out-of-sample behaviour is poor. Shown here, not used to rank:
            # selecting on it would be selecting on test.
            "retention": _retention(entry),
            # A pending check is not a failure, but it is also not a measurement. The
            # submit path re-checks anyway; the flag stops a null being read as "passed".
            "self_correlation_measured": entry.get("self_correlation") is not None,
            # The platform can pass a check above the gate through its exception rule.
            # A shelf that stays quiet about that invites a mistake at submit time.
            "above_gate": (entry.get("self_correlation") is not None
                           and entry.get("self_correlation") > GATE),
            # The recorded number was true when the alpha was shelved. Every submission
            # since then can change it, especially when a similar alpha is submitted.
            # A shelf that prints the old number without saying so invites a decision
            # on stale evidence.
            "stale": stale,
            "book_at_shelving": shelved_book,
            "book_now": current_book,
            # The gate is measured against a snapshot: every alpha added since shifts it.
            "new_alphas_since": (None if shelved_book is None or current_book is None
                                 else current_book - shelved_book),
            "shelved_at": entry.get("at"),
            "note": entry.get("note"),
            "expression": entry.get("expression"),
        })
    result = {"path": str(path), "count": len(rows), "gate": GATE, "rows": rows,
              "book": current_evidence, "order": "alpha_id; test metrics never determine order"}
    if len(entries) >= 2:
        result["submission_plan"] = shelf_submission_plan(entries, args, registry_entries=shelf_entries)
    return result
