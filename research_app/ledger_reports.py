"""Structural, stability, decay, form, convergence, style, and card reports over the local ledger."""

from __future__ import annotations

from datetime import UTC, date, datetime
import json
from pathlib import Path
import sqlite3

import alpha_registry
import correlation
import ledger_analytics
import machine_lib as ml
import mechanism_identity
import registry_index
import research_paths

from . import exp_compare, mechanisms, pnl_snapshot, stats, styles
from .ledger_ask import _ask_select, _filter_by_pnl_presence, _translate_where
from .runtime import CliError, protect_output

_CHANGE_MARKERS = mechanism_identity.CHANGE_MARKERS


def _ledger_hook(args):
    from . import ledger as _ledger_mod

    return _ledger_mod._ledger(args)


def _book_marginals(entries, window_end="2023-01-01"):
    """Marginal contribution of every alpha with cached PnL, measured against the book."""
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
    """Field ids the catalog knows, for card validation. ``None`` when unavailable."""
    try:
        import alpha_unit
        return set(alpha_unit.load_field_datasets() or {})
    except Exception:  # noqa: BLE001
        return None


def cmd_ledger_cards(args, _sink):
    """The queue of external knowledge, as mechanism cards."""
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
                    (card.get("implementation") or {}).get("candidate_expression") or ""),
                "closest_family": ((card.get("novelty") or {}).get("closest_existing_family")),
                "title": ((card.get("source") or {}).get("title") or "")[:60]}
               for card in cards]
    return {"path": str(path), "count": len(cards), "by_status": by_status,
            "cards": summary[: args.limit]}


def _translate_mechanisms_where(where):
    """Translate ``--where`` into SQL clauses when all predicates hit indexed columns."""
    return _translate_where(where, allow_has_pnl=False)


def cmd_ledger_decay(args, _sink):
    """How much of the train-period Sharpe survives to the full window."""
    registry_path = getattr(args, "registry", None)
    rows = None
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                rows = index.decay_summary(
                    min_train_sharpe=args.min_train_sharpe,
                    min_arms=args.min_arms,
                )
    except (sqlite3.Error, OSError):
        rows = None

    if rows is None:
        latest = registry_index.load_latest_entries(registry_path)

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
    """Which construction reads better, a level or a change - measured per block."""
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
    except (sqlite3.Error, OSError):
        rows = None

    if rows is None:
        latest = registry_index.load_latest_entries(registry_path)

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
    """How many independent mechanisms the book (or the ledger) actually holds."""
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
        except (sqlite3.Error, OSError):
            data = None
    if data is None:
        _path, entries = _ledger_hook(args)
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
    """Per-batch signals for whether a line of work is exhausted."""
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
    except (sqlite3.Error, OSError):
        data = None
    if data is None:
        _path, entries = _ledger_hook(args)
        marginals = _book_marginals(entries) if not args.no_marginal else {}
        data = mechanisms.convergence(entries, marginals, recent_batches=args.batches)
    data["thresholds"] = {
        "additive_marginal": ledger_analytics.CONVERGENCE_ADDITIVE_MARGINAL,
        "min_train_sharpe": ledger_analytics.CONVERGENCE_MIN_TRAIN_SHARPE,
        "note": "trigger when recent_productive covers < 2 batches",
    }
    snapshot = Path(research_paths.ensure_dir()) / "convergence.json"
    data["snapshot"] = str(snapshot)
    data["as_of"] = datetime.now(UTC).isoformat()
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
    """Which book alphas earn their train Sharpe in only one half of train."""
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
        except (sqlite3.Error, OSError):
            latest = None
            all_cutoffs = None

    if latest is None:
        registry, entries = _ledger_hook(args)
        selected = _ask_select(entries, args.where)
        if statuses:
            selected = [entry for entry in selected
                        if str(entry.get("status") or "").upper() in statuses]
        latest = {}
        for entry in selected:
            key = entry.get("alpha_id")
            if key:
                latest[key] = entry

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
    """What each alpha compares against: other stocks, its own history, or nothing."""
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
        except (sqlite3.Error, OSError):
            fast = None

    if fast is None:
        _path, entries = _ledger_hook(args)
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
