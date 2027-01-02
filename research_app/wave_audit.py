"""One-shot post-wave triage (`wave audit <ledger.jsonl>`).

Consolidates full-period `expected_result` check auditing, statistical recency/LOYO
rigor, active-book correlation (`vs_book`), `SphericalProdModel` crowding with
unanchored-dataset canary warnings (`|nearest_anchor_r| < threshold`), intra-wave
pairwise de-cloning, and `delta_v_book` ranking into a single zero-`/check`-quota
command.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from typing import Any

import requests

from check_evidence import ADVISORY_CHECK_NAMES, normalize_checks
import correlation
import machine_lib as ml
import registry_index
import research_paths

from . import alphas as _alphas
from . import book_marginal, local_corr, pnl_snapshot, stats
from .runtime import CliError, parse_id_list

DEFAULT_UNANCHORED_ANCHOR_R = 0.40


def _load_ledger_rows(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        raise CliError(
            "NOT_FOUND",
            f"wave ledger not found: {ledger_path}",
            "pass an existing *_ledger.jsonl produced by `wave run`",
        )
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for raw in ledger_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        aid = row.get("id") or row.get("alpha_id")
        if not isinstance(aid, str) or not aid.strip():
            continue
        if aid not in by_id:
            order.append(aid)
        by_id[aid] = row
    return [by_id[aid] for aid in order]


def _select_ledger_candidates(
    rows: list[dict[str, Any]],
    *,
    region: str = "",
    max_fails: int = 1,
    min_sharpe: float = 1.20,
    top: int = 15,
) -> list[dict[str, Any]]:
    reg_filter = str(region or "").strip().upper()
    selected: list[dict[str, Any]] = []
    for r in rows:
        r_reg = str(r.get("reg") or r.get("region") or "").upper()
        if reg_filter and r_reg != reg_filter:
            continue
        nf = r.get("nfail")
        nfail = int(nf) if isinstance(nf, int) else 99
        sh = r.get("S") if r.get("S") is not None else r.get("sharpe")
        sh_f = float(sh) if isinstance(sh, (int, float)) and math.isfinite(sh) else 0.0
        if nfail > max_fails:
            continue
        if nfail > 0 and abs(sh_f) < min_sharpe:
            continue
        selected.append(r)

    def _sort_key(r: dict[str, Any]) -> tuple:
        nf = int(r["nfail"]) if isinstance(r.get("nfail"), int) else 99
        fit = float(r["F"]) if isinstance(r.get("F"), (int, float)) and math.isfinite(r["F"]) else -999.0
        sh = float(r["S"]) if isinstance(r.get("S"), (int, float)) and math.isfinite(r["S"]) else -999.0
        return (nf, -fit, -sh)

    selected.sort(key=_sort_key)
    return selected[: max(1, int(top))] if top and top > 0 else selected


def _compute_wave_peer_matrix(
    series_map: dict[str, dict[str, float]],
    ids: list[str],
    *,
    threshold: float = 0.70,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Compute pairwise correlations among audited wave candidates to spot intra-wave clones."""
    valid_ids = [aid for aid in ids if isinstance(series_map.get(aid), dict) and len(series_map[aid]) >= stats.MIN_POINTS]
    max_peer: dict[str, dict[str, Any]] = {}
    flagged: list[dict[str, Any]] = []
    if len(valid_ids) < 2:
        return max_peer, flagged

    dates_by_id = {aid: set(series_map[aid].keys()) for aid in valid_ids}
    for i, a in enumerate(valid_ids):
        sa = series_map[a]
        da = dates_by_id[a]
        for b in valid_ids[i + 1 :]:
            common = sorted(da & dates_by_id[b])
            if len(common) < stats.MIN_POINTS:
                continue
            sb = series_map[b]
            rho = correlation.pearson([sa[d] for d in common], [sb[d] for d in common], min_points=stats.MIN_POINTS)
            if rho is None or not math.isfinite(rho):
                continue
            r_round = round(float(rho), 4)
            abs_r = abs(r_round)
            prev_a = max_peer.get(a)
            if prev_a is None or abs_r > abs(prev_a["r"]):
                max_peer[a] = {"with": b, "r": r_round, "n": len(common)}
            prev_b = max_peer.get(b)
            if prev_b is None or abs_r > abs(prev_b["r"]):
                max_peer[b] = {"with": a, "r": r_round, "n": len(common)}
            if abs_r >= threshold:
                flagged.append({"a": a, "b": b, "r": r_round, "n": len(common)})
    flagged.sort(key=lambda row: -abs(row["r"]))
    return max_peer, flagged


def _classify_verdict(
    *,
    full_nfail: int,
    rigor: dict[str, Any],
    min_retention: float,
    max_book_r: float | None,
    tri_prod: float | None,
    max_proj_prod: float | None,
    nearest_anchor_r: float | None,
    unanchored_r: float,
    has_pnl: bool,
) -> tuple[str, bool]:
    """Return ``(triage_verdict, unanchored_canary_needed)``."""
    unanchored = nearest_anchor_r is None or abs(float(nearest_anchor_r)) < float(unanchored_r)
    if rigor.get("dead_recent_feed"):
        return "DEAD_FEED", unanchored
    if full_nfail > 0:
        return f"FAIL_FULL({full_nfail})", unanchored
    if not has_pnl:
        return "NO_PNL", unanchored
    if min_retention > 0 and rigor.get("available"):
        ly_s = rigor.get("last_year_sharpe")
        ret = rigor.get("last_year_retention")
        if (isinstance(ly_s, (int, float)) and ly_s <= 0) or (
            isinstance(ret, (int, float)) and ret < min_retention
        ):
            return "LOW_RETENTION", unanchored
    if isinstance(max_book_r, (int, float)) and abs(float(max_book_r)) >= 0.70:
        return "BOOK_COLLISION", unanchored
    if (isinstance(max_proj_prod, (int, float)) and float(max_proj_prod) >= 0.70) or (
        not unanchored and isinstance(tri_prod, (int, float)) and float(tri_prod) >= 0.72
    ):
        return "CROWDED_PROXY", unanchored
    if unanchored:
        return "READY_LIVE_CANARY", True
    return "READY_LIVE_CHECK", False


def _format_audit_table(rows: list[dict[str, Any]], flagged_pairs: list[dict[str, Any]]) -> str:
    if not rows:
        return "No qualifying wave candidates found."
    header = (
        f"{'ID':9s} {'REG/PYR':20s} {'F':>5s} {'S':>5s} {'TO%':>6s} {'Mbp':>6s} "
        f"{'2Y':>5s} {'2023(ret)':>12s} {'vsBk':>6s} {'tri/mp(nr)':>18s} "
        f"{'dV':>6s} {'VERDICT':18s} {'NOTES'}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        pyr = str(r.get("pyramid") or f"{r.get('region') or '?'}/D{r.get('delay', 1)}")[:20]
        f_s = f"{r['fitness']:.2f}" if isinstance(r.get("fitness"), (int, float)) else "-"
        s_s = f"{r['sharpe']:.2f}" if isinstance(r.get("sharpe"), (int, float)) else "-"
        to_s = f"{r['turnover_pct']:.1f}" if isinstance(r.get("turnover_pct"), (int, float)) else "-"
        m_s = f"{r['margin_bp']:.1f}" if isinstance(r.get("margin_bp"), (int, float)) else "-"
        s2y_s = f"{r['s2y']:.2f}" if isinstance(r.get("s2y"), (int, float)) else "-"
        ly_s = r.get("last_year_sharpe")
        ret = r.get("last_year_retention")
        ret_s = (
            f"{ly_s:.2f}({ret*100:.0f}%)"
            if isinstance(ly_s, (int, float)) and isinstance(ret, (int, float))
            else (f"{ly_s:.2f}(-)" if isinstance(ly_s, (int, float)) else "-")
        )
        bk = r.get("max_book_r")
        bk_s = f"{bk:+.2f}" if isinstance(bk, (int, float)) else "-"
        tri = r.get("triangulated_prod")
        mp = r.get("max_projected_prod")
        nr = r.get("nearest_anchor_r")
        tri_s = f"{tri:.2f}" if isinstance(tri, (int, float)) else "-"
        mp_s = f"{mp:.2f}" if isinstance(mp, (int, float)) else "-"
        nr_s = f"{abs(nr):.2f}" if isinstance(nr, (int, float)) else "-"
        crowd_s = f"{tri_s}/{mp_s}({nr_s})"
        dv = r.get("delta_v_book")
        dv_s = f"{dv:+.2f}" if isinstance(dv, (int, float)) else "-"
        notes: list[str] = []
        if r.get("unanchored_canary_needed") and r.get("verdict") == "READY_LIVE_CANARY":
            notes.append("UNANCHORED:1-canary-first")
        if r.get("full_fails"):
            notes.append(",".join(r["full_fails"][:2]))
        if r.get("max_wave_peer_r") is not None and abs(r["max_wave_peer_r"]) >= 0.70:
            notes.append(f"clone:{r['closest_wave_peer']}({r['max_wave_peer_r']:.2f})")
        lines.append(
            f"{r['alpha_id']:9s} {pyr:20s} {f_s:>5s} {s_s:>5s} {to_s:>6s} {m_s:>6s} "
            f"{s2y_s:>5s} {ret_s:>12s} {bk_s:>6s} {crowd_s:>18s} "
            f"{dv_s:>6s} {r['verdict']:18s} {' | '.join(notes)}"
        )
    if flagged_pairs:
        pairs_txt = ", ".join(f"{p['a']}~{p['b']}({p['r']:.2f})" for p in flagged_pairs[:8])
        lines.append(f"Intra-wave clones (|r|>=0.70): {pairs_txt}")
    return "\n".join(lines)


def _audit_record_from_payload(
    alpha_id: str,
    *,
    payload: dict[str, Any] | None,
    ledger_row: dict[str, Any] | None,
    pnl_series: dict[str, float] | None,
    rdir: Path,
    pnl_dir: Path,
    bm_ctx: dict[str, Any],
    min_retention: float,
    unanchored_r: float,
) -> dict[str, Any]:
    lrow = ledger_row or {}
    p = payload or {}
    settings = p.get("settings") if isinstance(p.get("settings"), dict) else {}
    is_blk = p.get("is") if isinstance(p.get("is"), dict) else {}
    raw_metrics = p.get("metrics") if isinstance(p.get("metrics"), dict) else is_blk
    if isinstance(raw_metrics.get("full"), dict) and raw_metrics["full"].get("sharpe") is not None:
        raw_metrics = raw_metrics["full"]

    region = str(settings.get("region") or p.get("region") or lrow.get("reg") or "").upper()
    universe = str(settings.get("universe") or lrow.get("univ") or "").upper()
    delay = int(settings.get("delay") if settings.get("delay") is not None else (lrow.get("delay") if lrow.get("delay") is not None else 1))
    neutralization = settings.get("neutralization") or lrow.get("neu")
    decay = settings.get("decay") if settings.get("decay") is not None else lrow.get("dec")

    expr, _desc, op_count = ml.regular_expression(p) if p else ("", "", None)
    if not expr:
        expr = str(p.get("expression") or lrow.get("expr") or "")
    if op_count is None:
        op_count = p.get("operator_count") if p.get("operator_count") is not None else lrow.get("ops")

    reconciled_checks: dict[str, Any] = {}
    if isinstance(p.get("is"), dict) and p["is"].get("checks") is not None:
        reconciled_checks = ml._extract_checks(p) or {}
    elif p.get("checks") is not None:
        reconciled_checks = normalize_checks(p.get("checks"))
        for cname, cinfo in reconciled_checks.items():
            if isinstance(cinfo, dict) and "expected_result" not in cinfo:
                verdict = ml.reconcile_check(cname, cinfo)
                if verdict is not None:
                    cinfo["expected_result"] = verdict["expected"]
                    cinfo["value_consistent"] = verdict["consistent"]

    if reconciled_checks:
        full_fails, info_fails = stats.partition_check_fails(reconciled_checks, ignore_names=ADVISORY_CHECK_NAMES)
    else:
        full_fails = list(lrow.get("fails") or [])
        info_fails = list(lrow.get("info_fails") or [])

    if raw_metrics:
        is_audit = stats.audit_is_metrics(raw_metrics)
    else:
        is_audit = {
            "sharpe": lrow.get("S"),
            "fitness": lrow.get("F"),
            "turnover_pct": lrow.get("TO"),
            "margin_bp": lrow.get("M"),
            "returns_pct": None,
            "drawdown_pct": None,
            "net_sharpe_5bp": stats.net_sharpe_bps(lrow.get("S"), lrow.get("M"), 5.0),
            "net_sharpe_10bp": stats.net_sharpe_bps(lrow.get("S"), lrow.get("M"), 10.0),
            "net_sharpe_20bp": stats.net_sharpe_bps(lrow.get("S"), lrow.get("M"), 20.0),
        }

    def _chk_val(name: str) -> Any:
        rec = reconciled_checks.get(name)
        return rec.get("value") if isinstance(rec, dict) else None

    s2y = _chk_val("LOW_2Y_SHARPE")
    subu = _chk_val("LOW_SUB_UNIVERSE_SHARPE")
    robust = _chk_val("LOW_ROBUST_UNIVERSE_SHARPE")
    clust = _chk_val("CLUSTER_TEST")
    concw = (reconciled_checks.get("CONCENTRATED_WEIGHT") or {}).get("result") if isinstance(reconciled_checks.get("CONCENTRATED_WEIGHT"), dict) else None

    pyrs = p.get("pyramids") if isinstance(p.get("pyramids"), list) else []
    if not pyrs and isinstance(p.get("extra"), dict) and isinstance(p["extra"].get("pyramids"), list):
        pyrs = p["extra"]["pyramids"]
    mp_chk = reconciled_checks.get("MATCHES_PYRAMID") if isinstance(reconciled_checks.get("MATCHES_PYRAMID"), dict) else {}
    if not pyrs and isinstance(mp_chk.get("pyramids"), list):
        pyrs = mp_chk["pyramids"]
    first_pyr = pyrs[0].get("name") if (pyrs and isinstance(pyrs[0], dict)) else None
    pyr_eff = mp_chk.get("effective") if mp_chk.get("effective") is not None else lrow.get("pyr_eff")

    rigor = stats.series_rigor_stats(pnl_series) if pnl_series else {"available": False}
    lc_raw = None
    lc_flat: dict[str, Any] = {}
    if pnl_series and len(pnl_series) >= stats.MIN_POINTS:
        try:
            lc_raw = local_corr.score_pnl_local_corr(
                alpha_id,
                pnl_series,
                region=region or None,
                research_dir=rdir,
                pnl_dir=pnl_dir,
            )
            lc_flat = local_corr.compact_summary(lc_raw)
        except Exception:
            lc_raw = None
            lc_flat = {}

    bm = book_marginal.score_postsim_candidate(
        {
            "alpha_id": alpha_id,
            "region": region,
            "delay": delay,
            "category": p.get("category"),
            "pyramid": first_pyr,
            "pyr_eff": pyr_eff,
            "sharpe": is_audit.get("sharpe"),
            "fitness": is_audit.get("fitness"),
            "turnover": (is_audit["turnover_pct"] / 100.0) if isinstance(is_audit.get("turnover_pct"), (int, float)) else None,
            "margin": (is_audit["margin_bp"] / 10000.0) if isinstance(is_audit.get("margin_bp"), (int, float)) else None,
            "ops": op_count,
            "nfail": len(full_fails),
            **lc_flat,
        },
        pnl_series=pnl_series,
        ctx=bm_ctx,
    )

    max_book_r = bm.get("max_peer_r")
    if max_book_r is None:
        max_book_r = lc_flat.get("local_self_max")
    tri_prod = lc_flat.get("local_prod_est")
    max_proj_prod = lc_flat.get("local_prod_proj")
    nearest_anchor_r = lc_flat.get("local_prod_nearest_r")

    verdict, unanchored_canary = _classify_verdict(
        full_nfail=len(full_fails),
        rigor=rigor,
        min_retention=min_retention,
        max_book_r=max_book_r,
        tri_prod=tri_prod,
        max_proj_prod=max_proj_prod,
        nearest_anchor_r=nearest_anchor_r,
        unanchored_r=unanchored_r,
        has_pnl=bool(pnl_series and len(pnl_series) >= stats.MIN_POINTS),
    )

    return {
        "alpha_id": alpha_id,
        "tag": lrow.get("tag"),
        "region": region,
        "universe": universe,
        "delay": delay,
        "neutralization": neutralization,
        "decay": decay,
        "pyramid": bm.get("pyramid") or first_pyr,
        "pyramid_status": bm.get("pyramid_status"),
        "pyr_eff": pyr_eff,
        "ops": op_count,
        "sharpe": is_audit.get("sharpe"),
        "fitness": is_audit.get("fitness"),
        "turnover_pct": is_audit.get("turnover_pct"),
        "margin_bp": is_audit.get("margin_bp"),
        "margin_be": bm.get("margin_be"),
        "net_sharpe_5bp": is_audit.get("net_sharpe_5bp"),
        "net_sharpe_10bp": is_audit.get("net_sharpe_10bp"),
        "net_sharpe_20bp": is_audit.get("net_sharpe_20bp"),
        "s2y": s2y,
        "subu": subu,
        "robust": robust,
        "clust": clust,
        "concw": concw,
        "full_nfail": len(full_fails),
        "full_fails": full_fails,
        "info_fails": info_fails,
        "prev_year_sharpe": rigor.get("prev_year_sharpe"),
        "last_year_sharpe": rigor.get("last_year_sharpe"),
        "last_year_retention": rigor.get("last_year_retention"),
        "loyo_retention": rigor.get("loyo_retention"),
        "dead_recent_feed": bool(rigor.get("dead_recent_feed")),
        "max_book_r": max_book_r,
        "closest_book_alpha": lc_flat.get("local_self_closest"),
        "triangulated_prod": tri_prod,
        "max_projected_prod": max_proj_prod,
        "prod_tier": lc_flat.get("local_prod_tier"),
        "prod_coverage": lc_flat.get("local_prod_coverage"),
        "nearest_anchor": lc_flat.get("local_prod_nearest"),
        "nearest_anchor_r": nearest_anchor_r,
        "unanchored_canary_needed": unanchored_canary,
        "delta_v_book": bm.get("delta_v_book"),
        "delta_v_tier": bm.get("tier"),
        "delta_s_vol": bm.get("delta_s_vol"),
        "verdict": verdict,
        "expression": expr,
    }


def cmd_wave_audit(args, _sink=None) -> dict[str, Any]:
    """One-shot post-wave triage: full expected_result checks, 2023 retention, vs-book, crowd-proxy, and clones."""
    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    pnl_dir = rdir / "pnl"
    offline = bool(getattr(args, "offline", False))
    max_fails = int(getattr(args, "max_fails", 1) if getattr(args, "max_fails", None) is not None else 1)
    min_sharpe = float(getattr(args, "min_sharpe", 1.20) if getattr(args, "min_sharpe", None) is not None else 1.20)
    min_retention = float(getattr(args, "min_retention", 0.60) if getattr(args, "min_retention", None) is not None else 0.60)
    unanchored_r = float(getattr(args, "unanchored_r", DEFAULT_UNANCHORED_ANCHOR_R) or DEFAULT_UNANCHORED_ANCHOR_R)
    top = int(getattr(args, "top", 15) if getattr(args, "top", None) is not None else 15)
    region = str(getattr(args, "region", "") or "").upper()
    workers = max(1, min(int(getattr(args, "workers", 6) or 6), 8))

    ledger_arg = getattr(args, "ledger", None)
    explicit_ids = parse_id_list(getattr(args, "ids", None) or [])
    ledger_by_id: dict[str, dict[str, Any]] = {}
    selected_ids: list[str] = []
    ledger_total = 0

    if ledger_arg:
        lpath = Path(research_paths.resolve_request_path(ledger_arg))
        all_rows = _load_ledger_rows(lpath)
        ledger_total = len(all_rows)
        for r in all_rows:
            aid = r.get("id") or r.get("alpha_id")
            if isinstance(aid, str) and aid:
                ledger_by_id[aid] = r
        picked = _select_ledger_candidates(
            all_rows, region=region, max_fails=max_fails, min_sharpe=min_sharpe, top=top
        )
        selected_ids.extend(
            str(r.get("id") or r.get("alpha_id"))
            for r in picked
            if (r.get("id") or r.get("alpha_id"))
        )
    for aid in explicit_ids:
        if aid not in selected_ids:
            selected_ids.append(aid)

    if not selected_ids:
        return {
            "ledger": str(ledger_arg) if ledger_arg else None,
            "ledger_total": ledger_total,
            "audited_count": 0,
            "ready_count": 0,
            "canary_count": 0,
            "results": [],
            "pairwise_flags": [],
            "errors": [],
            "formatted_text": "No qualifying wave candidates found.",
        }

    payloads: dict[str, dict[str, Any]] = {}
    series_map: dict[str, dict[str, float]] = {}
    errors: list[dict[str, str]] = []

    if offline:
        reg_path = rdir / "alpha-registry.jsonl"
        if reg_path.is_file():
            payloads = registry_index.load_latest_entries(
                str(reg_path), alpha_ids=selected_ids, require_alpha_id=True
            )
        if pnl_dir.is_dir():
            series_map = pnl_snapshot.load_series_map(pnl_dir, selected_ids)
    else:
        cached_pnl = pnl_snapshot.load_series_map(pnl_dir, selected_ids) if pnl_dir.is_dir() else {}
        series_map.update(cached_pnl)
        pnl_dir.mkdir(parents=True, exist_ok=True)

        def _fetch_all(session):
            w = min(workers, len(selected_ids))

            def _fetch_one(aid: str):
                p = ml.fetch_alpha_metrics(session, aid)
                pnl = series_map.get(aid)
                if not pnl or len(pnl) < stats.MIN_POINTS:
                    pnl = ml.fetch_daily_pnl(
                        session, aid, cache_dir=pnl_dir, max_age_hours=24.0, max_wait_seconds=25.0
                    )
                return aid, p, pnl

            if w == 1:
                for aid in selected_ids:
                    try:
                        _, p, pnl = _fetch_one(aid)
                        payloads[aid] = p
                        if isinstance(pnl, dict) and pnl:
                            series_map[aid] = pnl
                    except (ml.BrainError, requests.RequestException) as exc:
                        if isinstance(exc, ml.AuthError):
                            raise
                        errors.append({"alpha_id": aid, "error": str(exc)})
            else:
                with ThreadPoolExecutor(max_workers=w) as pool:
                    futs = [(aid, pool.submit(_fetch_one, aid)) for aid in selected_ids]
                    for aid, fut in futs:
                        try:
                            _, p, pnl = fut.result()
                            payloads[aid] = p
                            if isinstance(pnl, dict) and pnl:
                                series_map[aid] = pnl
                        except (ml.BrainError, requests.RequestException) as exc:
                            if isinstance(exc, ml.AuthError):
                                raise
                            errors.append({"alpha_id": aid, "error": str(exc)})

        _alphas.with_session(args, _fetch_all)

    bm_ctx = book_marginal.load_book_context(rdir)
    results: list[dict[str, Any]] = []
    for aid in selected_ids:
        if aid not in payloads and aid not in ledger_by_id:
            continue
        rec = _audit_record_from_payload(
            aid,
            payload=payloads.get(aid),
            ledger_row=ledger_by_id.get(aid),
            pnl_series=series_map.get(aid),
            rdir=rdir,
            pnl_dir=pnl_dir,
            bm_ctx=bm_ctx,
            min_retention=min_retention,
            unanchored_r=unanchored_r,
        )
        results.append(rec)

    max_peer_map, flagged_pairs = _compute_wave_peer_matrix(series_map, [r["alpha_id"] for r in results])
    for rec in results:
        peer = max_peer_map.get(rec["alpha_id"])
        rec["max_wave_peer_r"] = peer["r"] if peer else None
        rec["closest_wave_peer"] = peer["with"] if peer else None

    verdict_rank = {
        "READY_LIVE_CHECK": 0,
        "READY_LIVE_CANARY": 1,
        "LOW_RETENTION": 2,
        "CROWDED_PROXY": 3,
        "BOOK_COLLISION": 4,
        "NO_PNL": 5,
        "DEAD_FEED": 6,
    }
    results.sort(
        key=lambda r: (
            verdict_rank.get(r["verdict"], 10 + int(r.get("full_nfail") or 0)),
            -float(r["delta_v_book"]) if isinstance(r.get("delta_v_book"), (int, float)) else 999.0,
            -float(r["sharpe"]) if isinstance(r.get("sharpe"), (int, float)) else 999.0,
        )
    )

    formatted = _format_audit_table(results, flagged_pairs)
    return {
        "ledger": str(ledger_arg) if ledger_arg else None,
        "mode": "offline" if offline else "online_zero_check",
        "ledger_total": ledger_total,
        "audited_count": len(results),
        "ready_count": sum(1 for r in results if r["verdict"] == "READY_LIVE_CHECK"),
        "canary_count": sum(1 for r in results if r["verdict"] == "READY_LIVE_CANARY"),
        "unanchored_r_threshold": unanchored_r,
        "min_retention": min_retention,
        "results": results,
        "pairwise_flags": flagged_pairs,
        "errors": errors,
        "formatted_text": formatted,
    }
