"""Book correlation, local self-correlation reproduction, and active-book marginal impact commands."""

from __future__ import annotations

from datetime import datetime, timedelta, UTC
import json
from pathlib import Path
import sqlite3

import alpha_registry
import correlation
import machine_lib as ml
import pnl_panel
import pnl_store
import research_paths

from . import book_marginal, consultant_scope, local_corr
from .runtime import CliError, parse_id_list

_series_stats_np = pnl_panel.series_sample_stats
_pearson_np = pnl_panel.pearson_1d
_peer_correlations_np = pnl_panel.peer_correlations


def _rank_peers(scored):
    """Order peers by absolute correlation, largest first.

    The platform's limit is on ``|r|``: a candidate that mirrors an existing alpha
    has a large negative correlation and is blocked exactly as hard as a positive
    one. Sorting on the signed value put such a peer last and reported the
    runner-up as the counterpart.
    """
    return sorted(scored, key=lambda item: -abs(item.get("correlation") or 0.0))


def _independence_state(flagged, skipped, measured):
    """Three states, because "no measured pair cleared the line" is not independence.

    A pair whose overlap is too short lands in ``skipped``. Treating that as a pass
    is absence of evidence read as evidence of absence, and the unmeasurable pair is
    the one most likely to be a duplicate.
    """
    if flagged:
        return "dependent"
    if skipped or not measured:
        return "unknown"
    return "independent"


def _verdict_with_gaps(verdict, gaps):
    """A gap can only hide a block, never a clear.

    ``clear`` means every peer was measured and none came close. When a peer's
    PnL is missing, too short, or flat, that statement is not supported: the
    pair nobody could measure is the likeliest duplicate, so ``clear`` degrades
    to ``unknown`` instead of surviving on the pairs that did work.

    ``blocked`` and ``borderline`` already mean do not submit, and a missing
    measurement can only add a reason, never remove one, so they stand.

    Returns ``(verdict, note)``; the note names the gaps whenever there are any,
    including when the verdict was already ``unknown`` because nothing at all
    could be measured - that case is a gap too, and the least informative one.
    """
    if not gaps:
        return verdict, None
    counts = {}
    for gap in gaps:
        counts[gap["reason"]] = counts.get(gap["reason"], 0) + 1
    gap_summary = ", ".join(f"{reason} {count}" for reason, count in sorted(counts.items()))
    note = f"{len(gaps)} peer(s) could not be measured ({gap_summary})"
    if verdict == "clear":
        return "unknown", (note + "; an unmeasured pair is the one most likely to be a "
                                   "duplicate, so `clear` is not claimed")
    return verdict, note


def _list_alphas_paginated(session, *, limit, status, alpha_type_not=""):
    """Fetch up to *limit* alphas across BRAIN's 100-row page cap without extra calls on small books."""
    target = max(1, int(limit))
    if target <= 100:
        return ml.list_alphas(session, limit=target, status=status, alpha_type_not=alpha_type_not)
    rows = []
    offset = 0
    while len(rows) < target:
        page_limit = min(100, target - len(rows))
        kwargs = {"limit": page_limit, "status": status, "alpha_type_not": alpha_type_not}
        if offset:
            kwargs["offset"] = offset
        page = ml.list_alphas(session, **kwargs) or []
        rows.extend(page)
        if len(page) < page_limit:
            break
        offset += len(page)
    return rows[:target]


def cmd_alpha_self_check(args, sink):
    """Reproduce the platform's self-correlation check locally, and better.

    Three measured facts shape this command.

    Daily Pearson is the decision measure; weekly and monthly aggregates remain
    diagnostics because aggregation changes the comparison.

    The platform compares against a periodically refreshed snapshot of the book.
    A local check using only ACTIVE alphas can miss in-flight submissions, so recent
    submissions, including ones not submitted yet, are included by default.

    A published platform value is historical. ``--as-of`` restricts peers to the book
    at that timestamp; peers submitted later can otherwise change the comparison.

    Every peer that yields no number is named with a reason - no PnL, too little overlap,
    or an undefined Pearson because one series is flat. A flat series is the sharp case:
    ``round(None, 4)`` used to be a TypeError, and the tempting fix, dropping the pair,
    would read as a measured zero. ``_verdict_with_gaps`` says why a gap downgrades
    ``clear`` to ``unknown`` and leaves ``blocked`` alone.
    """
    from . import alphas as _alphas

    def parse(moment):
        if not moment:
            return None
        try:
            parsed = datetime.fromisoformat(str(moment))
        except ValueError:
            return None
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

    cutoff = parse(args.as_of) if args.as_of else None
    if args.as_of and cutoff is None:
        raise CliError("INVALID_INPUT", f"cannot read --as-of {args.as_of!r}",
                       "use an ISO timestamp such as 2026-10-23T00:15:00+08:00")
    horizon = (datetime.now(UTC)
               - timedelta(hours=max(0.0, args.include_unsent_hours)))

    pnl_dir = Path(research_paths.ensure_dir()) / "pnl"

    def collect(session):
        c_state = consultant_scope.ensure_consultant_state(session)
        candidate = ml.fetch_daily_pnl(session, args.alpha_id, cache_dir=pnl_dir,
                                       max_age_hours=args.max_age_hours)
        if not candidate:
            raise CliError("NOT_FOUND", f"no daily PnL for {args.alpha_id}",
                           "the alpha must have finished simulating")
        record = ml.fetch_alpha_metrics(session, args.alpha_id)
        peers, excluded = [], []
        seen = set()
        statuses = ["ACTIVE"]
        if args.include_unsent_hours > 0:
            statuses.append("UNSUBMITTED")
        for status in statuses:
            for entry in _list_alphas_paginated(
                session, limit=args.peer_limit, status=status, alpha_type_not=""
            ):
                peer_id = entry.get("id")
                if not peer_id or peer_id == args.alpha_id:
                    continue
                if consultant_scope.is_non_book_container(entry):
                    continue
                if status == "ACTIVE" and consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state):
                    continue
                when = parse(entry.get("dateSubmitted")) or parse(entry.get("dateCreated"))
                if cutoff is not None and when is not None and when > cutoff:
                    excluded.append({"alpha_id": peer_id, "when": entry.get("dateSubmitted")
                                     or entry.get("dateCreated")})
                    continue
                if status == "UNSUBMITTED" and when is not None and when < horizon:
                    continue
                if peer_id in seen:
                    continue
                seen.add(peer_id)
                peers.append({"alpha_id": peer_id, "when": when,
                              "status": status})
        peer_ids = [peer["alpha_id"] for peer in peers]
        peer_errors = {}
        loaded = ml.fetch_daily_pnls(
            session, peer_ids, cache_dir=pnl_dir, max_age_hours=args.max_age_hours,
            errors=peer_errors,
        )
        series = {aid: data for aid, data in loaded.items() if data}
        return candidate, record, peers, series, excluded

    candidate, record, peers, series, excluded = _alphas.with_session(args, collect)

    gaps = []
    usable = []
    for peer in peers:
        if series.get(peer["alpha_id"]):
            usable.append(peer)
        else:
            gaps.append({"alpha_id": peer["alpha_id"], "reason": "no_pnl", "n": 0})

    broadcast = {}
    for frequency in ("d", "w", "m"):
        target = correlation.aggregate(candidate, frequency)
        minimum = args.min_overlap if frequency == "d" else 12
        scored = []
        for peer in usable:
            left, right, _ = correlation.align(
                target, correlation.aggregate(series[peer["alpha_id"]], frequency),
                minimum)
            if len(left) < minimum:
                if frequency == "d":
                    gaps.append({"alpha_id": peer["alpha_id"],
                                 "reason": "short_overlap", "n": len(left)})
                continue
            value = correlation.pearson(left, right)
            if value is None:
                if frequency == "d":
                    gaps.append({"alpha_id": peer["alpha_id"],
                                 "reason": "undefined", "n": len(left)})
                continue
            scored.append({"alpha_id": peer["alpha_id"],
                           "correlation": round(value, 4),
                           "when": peer["when"].isoformat() if peer["when"] else None,
                           "status": peer["status"]})
        scored[:] = _rank_peers(scored)
        broadcast[frequency] = scored

    daily = broadcast["d"]
    best = daily[0] if daily else {"alpha_id": None, "correlation": None}
    verdict, estimate = correlation.classify(best["correlation"], args.threshold,
                                              args.platform_bias)
    verdict, verdict_note = _verdict_with_gaps(verdict, gaps)

    submitted = parse(record.get("dateSubmitted")) or parse(record.get("dateCreated"))
    counterpart_when = parse(best.get("when"))
    newer = bool(submitted and counterpart_when and counterpart_when > submitted)

    local_prod = None
    try:
        reg = (record.get("settings") or {}).get("region") if isinstance(record, dict) else None
        rdir = Path(research_paths.ensure_dir())
        lc = local_corr.score_pnl_local_corr(
            args.alpha_id, candidate, region=reg, research_dir=rdir, pnl_dir=pnl_dir,
        )
        if lc is not None:
            local_prod = lc.get("local_prod")
    except Exception:
        local_prod = None

    return {
        "alpha_id": args.alpha_id,
        "candidate_submitted": record.get("dateSubmitted"),
        "as_of": args.as_of,
        "peers_considered": len(peers),
        "peers_measured": len(daily),
        "peers_unmeasured": gaps,
        "peers_excluded_as_newer": [item["alpha_id"] for item in excluded],
        "threshold": args.threshold,
        "platform_bias": args.platform_bias,
        "max_daily": best["correlation"],
        "estimated_platform": estimate,
        "counterpart": best["alpha_id"],
        "counterpart_submitted": best.get("when"),
        "counterpart_entered_after_candidate": newer,
        "verdict": verdict,
        "verdict_note": verdict_note,
        "frequencies": {name: (items[0]["correlation"] if items else None)
                        for name, items in broadcast.items()},
        "top": daily[:args.top],
        **({"local_prod": local_prod} if local_prod is not None else {}),
        "note": ("the counterpart entered after this alpha, so the platform could not have "
                 "seen it - set --as-of to reproduce the original check"
                 if newer else None),
    }


def cmd_alpha_corr(args, sink):
    """Correlation on daily PnL: the evidence independence claims need."""
    from . import alphas as _alphas

    ids = []
    for value in args.alpha_id:
        for part in str(value).replace(",", " ").split():
            if part and part not in ids:
                ids.append(part)
    if len(ids) < 2 and not args.vs_book:
        raise CliError("USAGE", "at least two alpha ids are needed",
                       "pass two or more ids, or one id with --vs-book")

    pnl_dir = Path(research_paths.ensure_dir()) / "pnl"

    def load(session):
        c_state = consultant_scope.ensure_consultant_state(session)
        book_ids = []
        if args.vs_book:
            seen_ids = set(ids)
            for entry in _list_alphas_paginated(
                session, limit=200, status="ACTIVE", alpha_type_not=""
            ):
                if consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state):
                    continue
                book_id = entry.get("id")
                if book_id and book_id not in seen_ids and book_id not in book_ids:
                    book_ids.append(book_id)
        primary_ids = list(dict.fromkeys([*ids, *([args.control] if args.control else [])]))
        loaded = ml.fetch_daily_pnls(
            session, primary_ids, cache_dir=pnl_dir, max_age_hours=args.max_age_hours
        )
        if book_ids:
            book_errors = {}
            loaded_book = ml.fetch_daily_pnls(
                session, book_ids, cache_dir=pnl_dir, max_age_hours=args.max_age_hours,
                errors=book_errors,
            )
            loaded = {**loaded_book, **loaded}
        series = {alpha_id: loaded.get(alpha_id) for alpha_id in ids}
        book = {book_id: loaded.get(book_id) for book_id in book_ids if loaded.get(book_id)}
        control = loaded.get(args.control) if args.control else None
        return series, book, control

    series, book, control = _alphas.with_session(args, load)

    empty = [name for name, data in series.items() if not data]
    if empty:
        raise CliError(
            "NOT_FOUND",
            f"no daily PnL for {', '.join(sorted(empty))}",
            "the recordset is only populated for alphas that completed a "
            "simulation; check the id with `alpha get`")

    dates = sorted(set.intersection(*(set(v) for v in series.values())))
    matrix = correlation.matrix(series, min_overlap=args.min_overlap)
    high = [p for p in matrix["pairs"] if abs(p["r"]) >= args.threshold]
    skipped = matrix.get("skipped") or []
    measured = len(matrix["pairs"])
    total_pairs = measured + len(skipped)
    independence = _independence_state(high, skipped, measured)
    data = {
        "ids": ids,
        "window": {
            "start": dates[0] if dates else None,
            "end": dates[-1] if dates else None,
            "shared_days": len(dates),
        },
        "matrix": matrix,
        "flagged": high,
        "threshold": args.threshold,
        "independence": independence,
        "independent": independence == "independent",
        "coverage": {
            "measured_pairs": measured,
            "skipped_pairs": len(skipped),
            "ratio": round(measured / total_pairs, 4) if total_pairs else None,
            "note": ("unmeasurable pairs make independence unknowable"
                     if skipped else None),
        },
    }

    if book:
        data["vs_book"] = {
            "book_size": len(book),
            "per_alpha": correlation.matrix_against_refs(series, book, min_overlap=args.min_overlap),
        }

    if control:
        residuals = {}
        for alpha_id, values in series.items():
            if values:
                residuals[alpha_id] = correlation.residualize(
                    values, control, min_overlap=args.min_overlap)
        residual_matrix = correlation.matrix(residuals,
                                             min_overlap=args.min_overlap)
        data["residual"] = {
            "control": args.control,
            "matrix": residual_matrix,
        }

    return data


def cmd_alpha_book(args, sink):
    """Inspect currently submitted/ACTIVE alphas joined with local ledger mechanisms and families."""
    from . import alphas as _alphas

    if getattr(args, "income", False):
        from . import book_state

        return _alphas.with_session(args, book_state.income_readiness)

    registry_path = (getattr(args, "registry", None)
                     or alpha_registry.default_registry_path())

    def load(session):
        c_state = consultant_scope.ensure_consultant_state(session)
        req_limit = int(getattr(args, "limit", 50))
        fetch_limit = req_limit + 80 if c_state.get("is_consultant") else req_limit
        rows = _list_alphas_paginated(session, limit=fetch_limit, status="ACTIVE", alpha_type_not="")
        if c_state.get("is_consultant") and not bool(getattr(args, "include_non_consultant", False)):
            rows = [r for r in rows if not consultant_scope.is_non_consultant_alpha(r, consultant_state=c_state)]
        return rows[:req_limit]

    alphas = _alphas.with_session(args, load)

    by_id = None
    by_hash = {}
    alpha_ids = [alpha.get("id") for alpha in alphas if alpha.get("id")]
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                by_id = index.latest_by_alpha_ids(alpha_ids, earliest=True)
                missing_hashes = []
                for alpha in alphas:
                    alpha_id = alpha.get("id")
                    if alpha_id not in by_id:
                        code, _, _ = ml.regular_expression(alpha)
                        if code:
                            language = ml.alpha_language(alpha)
                            missing_hashes.append(alpha_registry.expression_hash(code, language))
                if missing_hashes:
                    by_hash = index.latest_by_expression_hashes(missing_hashes, earliest=True)
    except (sqlite3.Error, OSError):
        by_id = None

    if by_id is None:
        entries = alpha_registry.load_entries(registry_path)
        by_id = {}
        by_hash = {}
        for entry in entries:
            alpha_id = entry.get("alpha_id")
            if alpha_id:
                by_id.setdefault(alpha_id, entry)
            digest = alpha_registry.entry_expression_hash(entry)
            if digest:
                by_hash.setdefault(digest, entry)

    items = []
    unknown = []
    mechanism_counts = {}
    family_counts = {}
    unclassified = 0
    for alpha in alphas:
        alpha_id = alpha.get("id")
        metrics = alpha.get("is") or {}
        code, _, _ = ml.regular_expression(alpha)
        language = ml.alpha_language(alpha)
        entry = by_id.get(alpha_id)
        if entry is None and code:
            entry = by_hash.get(alpha_registry.expression_hash(code, language))
        mechanism = (entry or {}).get("mechanism")
        family = (entry or {}).get("family")
        if not mechanism:
            unknown.append(alpha_id)
            mechanism = None
        else:
            mechanism_counts[mechanism] = mechanism_counts.get(mechanism, 0) + 1
        if family:
            family_counts[family] = family_counts.get(family, 0) + 1
        else:
            unclassified += 1
        items.append({
            "alpha_id": alpha_id,
            "status": alpha.get("status"),
            "sharpe": metrics.get("sharpe"),
            "fitness": metrics.get("fitness"),
            "turnover": metrics.get("turnover"),
            "mechanism": mechanism,
            "family": family,
            "idea": (entry or {}).get("idea"),
            "expression": code,
            "language": language,
        })

    document = {
        "registry": registry_path,
        "book_size": len(items),
        "mechanism_count": len(mechanism_counts),
        "mechanism_counts": mechanism_counts,
        "family_count": len(family_counts),
        "family_counts": family_counts,
        "unclassified_family": unclassified,
        "unlabelled": unknown,
        "alphas": items,
    }

    candidate_id = getattr(args, "check", None)
    if candidate_id:
        checks = _alphas.with_session(args, lambda s: ml.fetch_alpha_checks(
            s, candidate_id,
            max_wait_seconds=getattr(args, "max_wait", 180) or 180))
        self_correlation = checks.get("self_correlation") or {}
        document["candidate"] = {
            "alpha_id": candidate_id,
            "self_correlation": self_correlation,
            "clear": (self_correlation.get("value") is not None
                      and self_correlation.get("limit") is not None
                      and self_correlation["value"] <= self_correlation["limit"]),
        }

    return document


def _compute_book_impact_np(book_ids, book_dates, date_idx, cands, vs_ids, series, min_overlap, joint):
    """Compute book-impact statistics and correlations using vectorized NumPy operations."""
    import numpy as np

    panel = pnl_panel.build_book_panel(book_ids, series, dates=book_dates, date_idx=date_idx)
    n_book = len(panel.book_ids)
    n_dates = len(panel.dates)
    book_mat = panel.raw.T
    b_centered_full = None if panel.centered is None else panel.centered.T
    b_norms_full = panel.norms
    port_raw = panel.port_raw
    port_vol = panel.port_vol
    base_s_vol = panel.base_sharpe_vol
    base_s_raw = panel.base_sharpe_raw

    rows = []
    missing_cands = []
    for cid in cands:
        cmap = series.get(cid) or {}
        if not cmap:
            missing_cands.append(cid)
            continue
        common_dates = [d for d in book_dates if d in cmap]
        if len(common_dates) < min_overlap:
            missing_cands.append(cid)
            continue
        full_overlap = len(common_dates) == n_dates
        c_vec = np.fromiter((float(cmap[d]) for d in common_dates), dtype=np.float64, count=len(common_dates))
        _, c_std, c_sharpe = _series_stats_np(c_vec)
        if full_overlap:
            pv = port_vol
            pr = port_raw
            b_sub = book_mat
            peer_corrs = _peer_correlations_np(
                c_vec, b_sub, b_centered=b_centered_full, b_norms=b_norms_full
            )
        else:
            idxs_arr = np.fromiter((date_idx[d] for d in common_dates), dtype=np.intp, count=len(common_dates))
            pv = port_vol[idxs_arr]
            pr = port_raw[idxs_arr]
            b_sub = book_mat[:, idxs_arr]
            peer_corrs = _peer_correlations_np(c_vec, b_sub)

        _, _, sv0 = _series_stats_np(pv)
        _, _, sr0 = _series_stats_np(pr)
        c_vol = (c_vec / c_std) if c_std > 0.0 else np.zeros_like(c_vec)
        new_pv = (n_book * pv + c_vol) / (n_book + 1)
        new_pr = (n_book * pr + c_vec) / (n_book + 1)
        _, _, sv1 = _series_stats_np(new_pv)
        _, _, sr1 = _series_stats_np(new_pr)
        rho_b = _pearson_np(c_vol, pv)

        peers = [(bid, float(r)) for bid, r in zip(book_ids, peer_corrs)]
        peers.sort(key=lambda item: abs(item[1]), reverse=True)
        top3 = [{"alpha_id": bid, "r": round(r, 4)} for bid, r in peers[:3]]

        vs_corrs = {}
        for vid in vs_ids:
            vmap = series.get(vid) or {}
            v_dates = [d for d in common_dates if d in vmap]
            if len(v_dates) >= min_overlap:
                v_c = np.fromiter((float(cmap[d]) for d in v_dates), dtype=np.float64, count=len(v_dates))
                v_v = np.fromiter((float(vmap[d]) for d in v_dates), dtype=np.float64, count=len(v_dates))
                vs_corrs[vid] = round(_pearson_np(v_c, v_v), 4)

        rows.append({
            "alpha_id": cid,
            "overlap_days": len(common_dates),
            "pnl_sharpe": round(c_sharpe, 2),
            "delta_s_vol": round(sv1 - sv0, 4),
            "new_s_vol": round(sv1, 4),
            "delta_s_raw": round(sr1 - sr0, 4),
            "new_s_raw": round(sr1, 4),
            "rho_book_vol": round(rho_b, 4),
            "max_peer_id": peers[0][0] if peers else None,
            "max_peer_r": round(peers[0][1], 4) if peers else None,
            "top3_peers": top3,
            **({"vs_corrs": vs_corrs} if vs_corrs else {}),
        })

    rows.sort(key=lambda r: r["delta_s_vol"], reverse=True)

    joint_report = None
    valid_cands = [r["alpha_id"] for r in rows]
    if joint and len(valid_cands) >= 2:
        j_dates = [d for d in book_dates if all(d in (series.get(cid) or {}) for cid in valid_cands)]
        if len(j_dates) >= min_overlap:
            if len(j_dates) == n_dates:
                pv = port_vol
                pr = port_raw
            else:
                j_idxs = np.fromiter((date_idx[d] for d in j_dates), dtype=np.intp, count=len(j_dates))
                pv = port_vol[j_idxs]
                pr = port_raw[j_idxs]
            _, _, sv0 = _series_stats_np(pv)
            _, _, sr0 = _series_stats_np(pr)
            k = len(valid_cands)
            sum_c_vol = np.zeros(len(j_dates), dtype=np.float64)
            sum_c_vec = np.zeros(len(j_dates), dtype=np.float64)
            for cid in valid_cands:
                cmap = series[cid]
                vec = np.fromiter((float(cmap[d]) for d in j_dates), dtype=np.float64, count=len(j_dates))
                _, std, _ = _series_stats_np(vec)
                sum_c_vec += vec
                if std > 0.0:
                    sum_c_vol += vec / std
            new_pv = (n_book * pv + sum_c_vol) / (n_book + k)
            new_pr = (n_book * pr + sum_c_vec) / (n_book + k)
            _, _, sv_j = _series_stats_np(new_pv)
            _, _, sr_j = _series_stats_np(new_pr)
            joint_report = {
                "alpha_ids": valid_cands,
                "overlap_days": len(j_dates),
                "base_s_vol": round(sv0, 4),
                "joint_s_vol": round(sv_j, 4),
                "delta_s_vol": round(sv_j - sv0, 4),
                "base_s_raw": round(sr0, 4),
                "joint_s_raw": round(sr_j, 4),
                "delta_s_raw": round(sr_j - sr0, 4),
            }

    return base_s_vol, base_s_raw, rows, missing_cands, joint_report


def _is_challenge_alpha(entry):
    """Return True if an ACTIVE alpha metadata record appears to be a Challenge alpha."""
    if str(entry.get("grade") or "").upper() == "CHALLENGE":
        return True
    tags = entry.get("tags") or []
    if any("challenge" in str(t).lower() for t in tags):
        return True
    for key in ("classifications", "pyramids", "category", "name"):
        val = entry.get(key)
        if val and "challenge" in json.dumps(val, ensure_ascii=False).lower():
            return True
    return False


def cmd_alpha_book_impact(args, _sink):
    """Measure each candidate's marginal Sharpe (dS_vol, dS_raw) and correlation vs the ACTIVE book.

    Reuses the local Parquet PnL cache (``pnl_store``) and only queries BRAIN for
    missing or stale series. Never queries PROD or Power Pool correlation endpoints.
    """
    from . import alphas as _alphas

    cands = parse_id_list(args.alpha_id)
    if not cands:
        raise CliError("USAGE", "at least one candidate alpha id is required",
                       "pass one or more candidate ids to `alpha book-impact`")
    vs_ids = parse_id_list(getattr(args, "vs_ids", None) or [])
    book_override = parse_id_list(getattr(args, "book_ids", None) or [])
    exclude_challenge = bool(getattr(args, "exclude_challenge", False))
    min_book_days_arg = getattr(args, "min_book_days", None)
    min_book_days = int(min_book_days_arg) if min_book_days_arg is not None else (1800 if exclude_challenge else 200)
    min_overlap = int(getattr(args, "min_overlap", 200))
    max_age_hours = float(getattr(args, "max_age_hours", 720.0))
    joint = bool(getattr(args, "joint", False))

    pnl_dir = Path(research_paths.ensure_dir()) / "pnl"
    local_needed = list(dict.fromkeys([*cands, *vs_ids, *book_override]))
    cached = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=local_needed) if local_needed else {}

    def _missing_ids(target_ids, existing):
        return [aid for aid in target_ids if not existing.get(aid)]

    if book_override:
        book_ids = [aid for aid in book_override if aid not in set(cands)]
        missing = _missing_ids([*cands, *vs_ids, *book_ids], cached)
        series = dict(cached)
        if missing:
            def load_missing(session):
                return ml.fetch_daily_pnls(
                    session, missing, cache_dir=pnl_dir, max_age_hours=max_age_hours
                )
            series.update(_alphas.with_session(args, load_missing))
    else:
        def load_with_book(session):
            c_state = consultant_scope.ensure_consultant_state(session)
            include_non_cons = bool(getattr(args, "include_non_consultant", False))
            active = _list_alphas_paginated(session, limit=250, status="ACTIVE", alpha_type_not="")
            selected = []
            for entry in active:
                aid = entry.get("id") or entry.get("alpha_id")
                if not aid:
                    continue
                if consultant_scope.is_non_book_container(entry):
                    continue
                if not include_non_cons and consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state):
                    continue
                if exclude_challenge and _is_challenge_alpha(entry):
                    continue
                selected.append(aid)
            all_ids = list(dict.fromkeys([*cands, *vs_ids, *selected]))
            local = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=all_ids)
            out = dict(local)
            missing_ids = [aid for aid in all_ids if not out.get(aid)]
            if missing_ids:
                pnl_errors = {}
                out.update(ml.fetch_daily_pnls(
                    session, missing_ids, cache_dir=pnl_dir, max_age_hours=max_age_hours,
                    errors=pnl_errors,
                ))
            return selected, out

        raw_book_ids, series = _alphas.with_session(args, load_with_book)
        book_ids = [aid for aid in raw_book_ids if len(series.get(aid) or {}) >= min_book_days]

    if not book_ids:
        raise CliError(
            "NOT_FOUND",
            "no ACTIVE book alphas matched the filter",
            "lower --min-book-days, omit --exclude-challenge, or pass explicit --book-ids",
        )

    book_dates = sorted({d for aid in book_ids for d in (series.get(aid) or {})})
    if len(book_dates) < min_overlap:
        raise CliError("NOT_FOUND", "insufficient book PnL history",
                       "check cached PnL series or lower --min-overlap")

    date_idx = {d: i for i, d in enumerate(book_dates)}
    n_book = len(book_ids)
    base_s_vol, base_s_raw, rows, missing_cands, joint_report = _compute_book_impact_np(
        book_ids, book_dates, date_idx, cands, vs_ids, series, min_overlap, joint
    )

    try:
        rdir = pnl_dir.parent
        reg_path = rdir / "alpha-registry.jsonl"
        meta_by_id = {}
        if reg_path.is_file() and rows:
            import registry_index
            meta_by_id = registry_index.load_latest_entries(
                str(reg_path), alpha_ids=[r["alpha_id"] for r in rows], require_alpha_id=True
            )
        bm_ctx = book_marginal.load_book_context(rdir, include_pnl_panel=False)
        for r in rows:
            entry = meta_by_id.get(r["alpha_id"]) or {}
            m = entry.get("metrics") or {}
            s_cfg = entry.get("settings") or {}
            extra = entry.get("extra") if isinstance(entry.get("extra"), dict) else {}
            pyrs = extra.get("pyramids") if isinstance(extra.get("pyramids"), list) else []
            first_pyr = pyrs[0].get("name") if (pyrs and isinstance(pyrs[0], dict)) else None
            lc = local_corr.score_pnl_local_corr(
                r["alpha_id"], series.get(r["alpha_id"]),
                region=s_cfg.get("region"), research_dir=rdir, pnl_dir=pnl_dir,
            )
            lc_flat = local_corr.compact_summary(lc)
            bm = book_marginal.score_postsim_candidate(
                {
                    "region": s_cfg.get("region"),
                    "delay": s_cfg.get("delay", 1),
                    "pyramid": first_pyr,
                    "sharpe": m.get("sharpe") if m.get("sharpe") is not None else r["pnl_sharpe"],
                    "fitness": m.get("fitness") if m.get("fitness") is not None else max(1.0, r["pnl_sharpe"] * 0.75),
                    "turnover": m.get("turnover"),
                    "margin": m.get("margin"),
                    "ops": entry.get("operator_count"),
                    "nfail": len(entry.get("failing_checks") or ()),
                    "delta_s_vol": r["delta_s_vol"],
                    "rho_book_vol": r["rho_book_vol"],
                    "max_peer_r": r["max_peer_r"],
                    **lc_flat,
                },
                ctx=bm_ctx,
            )
            r["local_prod_est"] = lc_flat.get("local_prod_est")
            r["delta_v_book"] = bm["delta_v_book"]
            r["delta_v_tier"] = bm["tier"]
        rows.sort(key=lambda r: (r.get("delta_v_book", -999.0), r["delta_s_vol"]), reverse=True)
    except Exception:
        pass

    return {
        "book": {
            "count": n_book,
            "exclude_challenge": exclude_challenge,
            "min_book_days": min_book_days,
            "base_s_vol": round(base_s_vol, 4),
            "base_s_raw": round(base_s_raw, 4),
            "window": {"start": book_dates[0], "end": book_dates[-1], "days": len(book_dates)},
        },
        "candidates": rows,
        "missing": missing_cands,
        **({"joint": joint_report} if joint_report is not None else {}),
    }
