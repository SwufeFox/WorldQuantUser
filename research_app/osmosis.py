"""First-class Combined Osmosis Performance (COP) inventory, return-priority planner, and atomic applier."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Any

import cache_store
import correlation
import machine_lib as ml
import research_paths

from . import consultant_scope, pnl_snapshot
from .runtime import with_session

SCOPE_POINTS_TARGET = 100_000
MIN_ALPHAS_PER_SCOPE = 10
MIN_COMPLIANT_SCOPES = 3


def _sf(val: Any, default: float = math.nan) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _norm_margin_bps(val: Any) -> float:
    m = _sf(val)
    if not math.isfinite(m):
        return math.nan
    return m * 10000.0 if abs(m) < 0.2 else m


def _fetch_all_active_consultant_and_points(
    session,
    *,
    research_dir: Path,
    workers: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch all visible+hidden ACTIVE alphas and hydrate full metrics (osmosisPoints + IC)."""
    c_state = consultant_scope.ensure_consultant_state(session, research_dir=research_dir)
    listed: dict[str, dict[str, Any]] = {}
    for hidden in (False, True):
        offset = 0
        while True:
            page = ml.list_alphas(
                session,
                status="ACTIVE",
                order="-dateSubmitted",
                hidden=hidden,
                alpha_type_not=None,
                offset=offset,
                limit=100,
            )
            for row in page:
                aid = row.get("id")
                if isinstance(aid, str) and aid:
                    listed.setdefault(aid, row)
            if len(page) < 100:
                break
            offset += len(page)

    # Identify alphas needing full detail read-back:
    # - all Consultant ACTIVE alphas (need `osmosisPoints` + `is.investabilityConstrained`)
    # - any non-Consultant alpha whose list payload shows `osmosisPoints` set
    to_hydrate: list[str] = []
    for aid, row in listed.items():
        is_non_cons = consultant_scope.is_non_consultant_alpha(row, consultant_state=c_state)
        is_blk = row.get("is") if isinstance(row.get("is"), dict) else {}
        has_ic = isinstance(is_blk.get("investabilityConstrained"), dict)
        has_pts_key = "osmosisPoints" in row
        if (not is_non_cons and (not has_ic or not has_pts_key)) or (is_non_cons and row.get("osmosisPoints")):
            to_hydrate.append(aid)

    if to_hydrate:
        fetched, _, auth_err = ml.run_worker_fanout(
            session,
            ((aid, aid) for aid in to_hydrate),
            ml.fetch_alpha_metrics,
            max_workers=max(1, min(int(workers), 8, len(to_hydrate))),
            factory=ml.isolated_session,
            abort_on=ml.AuthError,
            capture_on=(ml.BrainError, OSError, ValueError),
        )
        if auth_err is not None:
            raise auth_err
        for aid, detail in fetched.items():
            if isinstance(detail, dict) and detail.get("id") == aid:
                listed[aid] = detail

    rows: list[dict[str, Any]] = []
    for aid, raw in listed.items():
        sett = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
        region = str(sett.get("region") or raw.get("region") or "").upper()
        delay = sett.get("delay") if isinstance(sett.get("delay"), int) else 1
        atype = str(raw.get("type") or "REGULAR").upper()
        is_non_cons = consultant_scope.is_non_consultant_alpha(raw, consultant_state=c_state)
        pts_raw = raw.get("osmosisPoints")
        pts = int(pts_raw) if isinstance(pts_raw, (int, float)) and not isinstance(pts_raw, bool) and pts_raw > 0 else 0

        is_blk = raw.get("is") if isinstance(raw.get("is"), dict) else {}
        ic_blk = is_blk.get("investabilityConstrained") if isinstance(is_blk.get("investabilityConstrained"), dict) else {}
        os_blk = raw.get("os") if isinstance(raw.get("os"), dict) else {}

        sh = _sf(is_blk.get("sharpe"))
        fit = _sf(is_blk.get("fitness"))
        to = _sf(is_blk.get("turnover"))
        ret = _sf(is_blk.get("returns"))
        m_bps = _norm_margin_bps(is_blk.get("margin"))

        ic_sh = _sf(ic_blk.get("sharpe"))
        ic_ret_ann = _sf(ic_blk.get("returns"))
        ic_fit = _sf(ic_blk.get("fitness"))
        ic_retention = (ic_sh / sh) if (math.isfinite(ic_sh) and math.isfinite(sh) and abs(sh) > 0.1) else math.nan
        os_sh = _sf(os_blk.get("sharpe"))

        # 10bp net Sharpe estimate
        net10_sh = sh
        if math.isfinite(sh):
            if math.isfinite(m_bps) and m_bps > 0:
                net10_sh = sh * max(-0.5, 1.0 - 10.0 / max(m_bps, 2.0))
            elif math.isfinite(to) and math.isfinite(ret) and abs(ret) > 1e-4:
                net10_sh = sh * max(-0.5, 1.0 - (0.0010 * to * 252.0) / abs(ret))

        rows.append({
            "alpha_id": aid,
            "region": region,
            "delay": delay,
            "scope": f"{region}/D{delay}",
            "universe": sett.get("universe"),
            "neutralization": sett.get("neutralization"),
            "type": atype,
            "is_consultant": not is_non_cons,
            "date_submitted": raw.get("dateSubmitted"),
            "osmosis_points": pts,
            "sharpe": round(sh, 4) if math.isfinite(sh) else None,
            "fitness": round(fit, 4) if math.isfinite(fit) else None,
            "turnover": round(to, 4) if math.isfinite(to) else None,
            "returns": round(ret, 4) if math.isfinite(ret) else None,
            "margin_bps": round(m_bps, 2) if math.isfinite(m_bps) else None,
            "net10_sharpe": round(net10_sh, 4) if math.isfinite(net10_sh) else None,
            "ic_sharpe": round(ic_sh, 4) if math.isfinite(ic_sh) else None,
            "ic_returns": round(ic_ret_ann, 4) if math.isfinite(ic_ret_ann) else None,
            "ic_fitness": round(ic_fit, 4) if math.isfinite(ic_fit) else None,
            "ic_retention": round(ic_retention, 4) if math.isfinite(ic_retention) else None,
            "os_sharpe": round(os_sh, 4) if math.isfinite(os_sh) else None,
        })
    return rows, c_state


def summarize_osmosis_status(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit live Osmosis point compliance across all scopes."""
    by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
    non_consultant_funded: list[dict[str, Any]] = []
    for r in rows:
        if not r["is_consultant"]:
            if r["osmosis_points"] > 0:
                non_consultant_funded.append(r)
            continue
        if r["region"] and r["region"] != "ALL":
            by_scope[r["scope"]].append(r)

    scope_reports: list[dict[str, Any]] = []
    compliant_scopes = 0
    eligible_scopes = 0
    for scope, items in sorted(by_scope.items()):
        regular_cnt = sum(1 for x in items if x["type"] != "SUPER")
        funded = [x for x in items if x["osmosis_points"] > 0]
        total_pts = sum(x["osmosis_points"] for x in funded)
        high_to_funded = [x["alpha_id"] for x in funded if (x["turnover"] or 0.0) > 0.20]
        collapse_ic_funded = [
            x["alpha_id"] for x in funded
            if (x["ic_retention"] is not None and x["ic_retention"] < 0.40)
            or (x["ic_sharpe"] is not None and x["ic_sharpe"] <= 0.0)
        ]
        is_eligible_scope = len(items) >= MIN_ALPHAS_PER_SCOPE
        if is_eligible_scope:
            eligible_scopes += 1
        is_compliant = (
            total_pts == SCOPE_POINTS_TARGET
            and len(funded) >= MIN_ALPHAS_PER_SCOPE
        )
        if is_compliant:
            compliant_scopes += 1

        w_ret = w_ic_sh = w_net_sh = w_to = 0.0
        if total_pts > 0:
            for x in funded:
                w = x["osmosis_points"] / total_pts
                w_ret += w * float(x["ic_returns"] if x["ic_returns"] is not None else (x["returns"] or 0.0))
                w_ic_sh += w * float(x["ic_sharpe"] if x["ic_sharpe"] is not None else (x["net10_sharpe"] or x["sharpe"] or 0.0))
                w_net_sh += w * float(x["net10_sharpe"] if x["net10_sharpe"] is not None else (x["sharpe"] or 0.0))
                w_to += w * float(x["turnover"] or 0.0)

        issues: list[str] = []
        if is_eligible_scope and total_pts != SCOPE_POINTS_TARGET:
            issues.append(f"points={total_pts} != 100000")
        if is_eligible_scope and len(funded) < MIN_ALPHAS_PER_SCOPE:
            issues.append(f"funded={len(funded)} < 10")
        if not is_eligible_scope and total_pts > 0:
            issues.append(f"sub_10_scope_has_points={total_pts}")
        if high_to_funded:
            issues.append(f"turnover>20%:{','.join(high_to_funded)}")
        if collapse_ic_funded:
            issues.append(f"ic_collapse:{','.join(collapse_ic_funded)}")

        scope_reports.append({
            "scope": scope,
            "consultant_active": len(items),
            "consultant_regular": regular_cnt,
            "eligible_for_100k": is_eligible_scope,
            "funded_count": len(funded),
            "total_points": total_pts,
            "compliant": is_compliant,
            "weighted_expected_return": round(w_ret, 4) if total_pts > 0 else None,
            "weighted_ic_sharpe": round(w_ic_sh, 4) if total_pts > 0 else None,
            "weighted_net10_sharpe": round(w_net_sh, 4) if total_pts > 0 else None,
            "weighted_turnover": round(w_to, 4) if total_pts > 0 else None,
            "issues": issues,
            "funded_alphas": sorted(funded, key=lambda z: (-z["osmosis_points"], z["alpha_id"])),
        })

    return {
        "compliant_scopes": compliant_scopes,
        "eligible_scopes": eligible_scopes,
        "minimum_scopes_required": MIN_COMPLIANT_SCOPES,
        "cop_lock_ready": compliant_scopes >= MIN_COMPLIANT_SCOPES and not non_consultant_funded,
        "non_consultant_funded": non_consultant_funded,
        "scopes": scope_reports,
    }


def _candidate_osmosis_score(row: dict[str, Any]) -> float:
    """Return-and-post-cost-Sharpe utility score for Osmosis allocation."""
    sh = _sf(row.get("sharpe"), 0.0)
    net10 = _sf(row.get("net10_sharpe"), sh)
    ic_sh = _sf(row.get("ic_sharpe"), net10)
    ret = _sf(row.get("returns"), 0.04)
    ic_ret = _sf(row.get("ic_returns"), ret)
    ic_ratio = _sf(row.get("ic_retention"), 0.85)
    to = _sf(row.get("turnover"), 0.10)
    m_bps = _sf(row.get("margin_bps"), 12.0)

    # Hard quality rejections receive <= 0
    if ic_sh <= 0.05 or net10 <= 0.10:
        return -1.0
    if ic_ratio < 0.35:
        return -0.5

    eff_sharpe = 0.65 * ic_sh + 0.35 * net10
    eff_ret_pct = max(1.0, 100.0 * (0.60 * ic_ret + 0.40 * ret))
    # Return-priority post-cost utility: eff_sharpe * (eff_ret_pct ^ 0.65)
    score = eff_sharpe * (eff_ret_pct ** 0.65)
    if to > 0.20 and not (ic_sh >= 3.5 and to <= 0.30):
        score *= max(0.25, 1.0 - 3.0 * (to - 0.20))
    if m_bps < 8.0:
        score *= 0.80
    if ic_ratio < 0.60:
        score *= 0.75
    return round(float(score), 4)


def _allocate_exact_100k(scored: list[tuple[dict[str, Any], float]]) -> dict[str, int]:
    """Allocate exact 100,000 integer points across >=10 selected candidates with bounded tilt."""
    n = len(scored)
    if n == 0:
        return {}
    eq = SCOPE_POINTS_TARGET / n
    min_pts = max(4000, int(round(eq * 0.55 / 100.0)) * 100)
    max_pts = min(16000, int(round(eq * 1.65 / 100.0)) * 100)
    if min_pts * n > SCOPE_POINTS_TARGET:
        min_pts = SCOPE_POINTS_TARGET // n

    weights = [max(0.1, float(sc)) for _, sc in scored]
    w_sum = sum(weights)
    raw = [SCOPE_POINTS_TARGET * (w / w_sum) for w in weights]
    # Project onto [min_pts, max_pts] in multiples of 100
    pts = [max(min_pts, min(max_pts, int(round(v / 100.0)) * 100)) for v in raw]

    diff = SCOPE_POINTS_TARGET - sum(pts)
    step = 100 if diff > 0 else -100
    guard = 0
    while diff != 0 and guard < 5000:
        guard += 1
        moved = False
        indices = range(n) if diff > 0 else reversed(range(n))
        for idx in indices:
            if diff == 0:
                break
            if abs(diff) < 100:
                # Final sub-100 remainder goes to top alpha within bounds
                cand = pts[0] + diff
                if min_pts <= cand <= max_pts:
                    pts[0] = cand
                    diff = 0
                    moved = True
                    break
            nxt = pts[idx] + step
            if min_pts <= nxt <= max_pts:
                pts[idx] = nxt
                diff -= step
                moved = True
        if not moved:
            pts[0] += diff
            diff = 0
            break

    assert sum(pts) == SCOPE_POINTS_TARGET, f"allocation sum mismatch: {sum(pts)}"
    return {scored[i][0]["alpha_id"]: int(pts[i]) for i in range(n)}


def build_osmosis_plan(
    rows: list[dict[str, Any]],
    *,
    research_dir: Path,
    allow_super: bool = False,
    max_per_scope: int = 12,
    max_turnover: float = 0.20,
    dedup_corr: float = 0.72,
) -> dict[str, Any]:
    """Compute optimal return-and-post-cost-Sharpe 100,000-point allocations per eligible scope."""
    pnl_dir = research_dir / "pnl"
    by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
    to_clear_global: list[dict[str, Any]] = []

    for r in rows:
        if not r["is_consultant"]:
            if r["osmosis_points"] > 0:
                to_clear_global.append({
                    "alpha_id": r["alpha_id"],
                    "scope": r["scope"],
                    "old_points": r["osmosis_points"],
                    "reason": "non_consultant_alpha",
                })
            continue
        if r["region"] and r["region"] != "ALL":
            by_scope[r["scope"]].append(r)

    scope_plans: list[dict[str, Any]] = []
    all_mutations: list[dict[str, Any]] = [
        {"alpha_id": x["alpha_id"], "scope": x["scope"], "action": "clear",
         "old_points": x["old_points"], "new_points": None, "reason": x["reason"]}
        for x in to_clear_global
    ]

    for scope, items in sorted(by_scope.items()):
        pool = [x for x in items if allow_super or x["type"] != "SUPER"]
        if len(pool) < MIN_ALPHAS_PER_SCOPE and not allow_super and len(items) >= MIN_ALPHAS_PER_SCOPE:
            # Top up with SuperAlphas only when Regular count < 10 but Consultant total >= 10
            pool = list(items)

        if len(pool) < MIN_ALPHAS_PER_SCOPE:
            # Clear any stray points in sub-10 scopes
            clears = [x for x in items if x["osmosis_points"] > 0]
            for c in clears:
                all_mutations.append({
                    "alpha_id": c["alpha_id"],
                    "scope": scope,
                    "action": "clear",
                    "old_points": c["osmosis_points"],
                    "new_points": None,
                    "reason": "scope_below_10_alphas",
                })
            scope_plans.append({
                "scope": scope,
                "eligible": False,
                "pool_size": len(pool),
                "selected_count": 0,
                "target_points": 0,
                "clears": len(clears),
                "updates": 0,
                "selected": [],
            })
            continue

        scored_all = sorted(
            ((x, _candidate_osmosis_score(x)) for x in pool),
            key=lambda pair: (-pair[1], -(pair[0].get("ic_sharpe") or -9.0), pair[0]["alpha_id"]),
        )
        # Strict tier: positive score & turnover <= max_turnover (or high-IC >=3.5 with TO <= 30%)
        strict = [
            (x, sc) for x, sc in scored_all
            if sc > 0 and (
                (x["turnover"] or 0.0) <= max_turnover
                or ((x.get("ic_sharpe") or 0.0) >= 3.5 and (x["turnover"] or 0.0) <= 0.30)
            )
        ]

        # Optional PnL deduplication while preserving at least MIN_ALPHAS_PER_SCOPE
        cand_ids = [x["alpha_id"] for x, _ in scored_all[:25]]
        smap = pnl_snapshot.load_series_map(pnl_dir, cand_ids) if pnl_dir.is_dir() else {}

        chosen: list[tuple[dict[str, Any], float]] = []
        chosen_ids: set[str] = set()
        remaining_slots = len(strict)
        for x, sc in strict:
            if len(chosen) >= max_per_scope:
                break
            aid = x["alpha_id"]
            # Check correlation against already chosen if skipping still leaves >= 10 candidates
            is_dup = False
            if aid in smap and (len(chosen) + remaining_slots - 1) >= MIN_ALPHAS_PER_SCOPE:
                for prev_row, _ in chosen:
                    pid = prev_row["alpha_id"]
                    if pid in smap:
                        xs, ys, days = correlation.align(smap[aid], smap[pid], min_overlap=180)
                        if len(days) >= 180:
                            r_val = correlation.pearson(xs, ys)
                            if r_val is not None and abs(r_val) >= dedup_corr:
                                is_dup = True
                                break
            remaining_slots -= 1
            if not is_dup:
                chosen.append((x, sc))
                chosen_ids.add(aid)

        # Top up to MIN_ALPHAS_PER_SCOPE if strict + dedup left fewer than 10
        if len(chosen) < MIN_ALPHAS_PER_SCOPE:
            for x, sc in scored_all:
                if len(chosen) >= MIN_ALPHAS_PER_SCOPE:
                    break
                if x["alpha_id"] not in chosen_ids:
                    chosen.append((x, max(0.15, sc)))
                    chosen_ids.add(x["alpha_id"])

        alloc = _allocate_exact_100k(chosen)
        clears = 0
        updates = 0
        for x in items:
            aid = x["alpha_id"]
            old_pts = x["osmosis_points"]
            new_pts = alloc.get(aid)
            if new_pts is None:
                if old_pts > 0:
                    clears += 1
                    all_mutations.append({
                        "alpha_id": aid,
                        "scope": scope,
                        "action": "clear",
                        "old_points": old_pts,
                        "new_points": None,
                        "reason": "evicted_by_higher_utility_or_ic_filter",
                    })
            elif old_pts != new_pts:
                updates += 1
                all_mutations.append({
                    "alpha_id": aid,
                    "scope": scope,
                    "action": "set",
                    "old_points": old_pts,
                    "new_points": new_pts,
                    "reason": "return_postcost_optimal_rebalance",
                })

        selected_rows = []
        w_ret = w_ic_sh = w_net_sh = w_to = 0.0
        for x, sc in chosen:
            pts = alloc[x["alpha_id"]]
            w = pts / SCOPE_POINTS_TARGET
            w_ret += w * float(x["ic_returns"] if x["ic_returns"] is not None else (x["returns"] or 0.0))
            w_ic_sh += w * float(x["ic_sharpe"] if x["ic_sharpe"] is not None else (x["net10_sharpe"] or x["sharpe"] or 0.0))
            w_net_sh += w * float(x["net10_sharpe"] if x["net10_sharpe"] is not None else (x["sharpe"] or 0.0))
            w_to += w * float(x["turnover"] or 0.0)
            selected_rows.append({
                "alpha_id": x["alpha_id"],
                "old_points": x["osmosis_points"],
                "target_points": pts,
                "utility_score": sc,
                "sharpe": x["sharpe"],
                "net10_sharpe": x["net10_sharpe"],
                "ic_sharpe": x["ic_sharpe"],
                "ic_retention": x["ic_retention"],
                "returns": x["returns"],
                "ic_returns": x["ic_returns"],
                "turnover": x["turnover"],
                "margin_bps": x["margin_bps"],
                "type": x["type"],
            })

        scope_plans.append({
            "scope": scope,
            "eligible": True,
            "pool_size": len(pool),
            "selected_count": len(selected_rows),
            "target_points": sum(alloc.values()),
            "clears": clears,
            "updates": updates,
            "expected_weighted_return": round(w_ret, 4),
            "expected_weighted_ic_sharpe": round(w_ic_sh, 4),
            "expected_weighted_net10_sharpe": round(w_net_sh, 4),
            "expected_weighted_turnover": round(w_to, 4),
            "selected": selected_rows,
        })

    return {
        "eligible_scopes_planned": sum(1 for s in scope_plans if s["eligible"]),
        "total_clears": sum(1 for m in all_mutations if m["action"] == "clear"),
        "total_sets": sum(1 for m in all_mutations if m["action"] == "set"),
        "scopes": scope_plans,
        "mutations": all_mutations,
    }


def format_osmosis_text(payload: dict[str, Any], *, mode: str = "status") -> str:
    """Render concise tabular text for `osmosis status` or `osmosis plan`."""
    lines: list[str] = []
    if mode == "status":
        ready = payload.get("cop_lock_ready")
        lines.append(
            f"=== OSMOSIS LIVE STATUS (compliant_scopes={payload.get('compliant_scopes')}/"
            f"{payload.get('eligible_scopes')} | min_req={payload.get('minimum_scopes_required')} | "
            f"LOCK_READY={ready}) ==="
        )
        nc = payload.get("non_consultant_funded") or []
        if nc:
            lines.append(
                "  [!] NON-CONSULTANT ALPHAS HOLDING POINTS: "
                + ", ".join(f"{x['alpha_id']}({x['scope']}:{x['osmosis_points']})" for x in nc)
            )
        for s in payload.get("scopes") or []:
            if not s["eligible_for_100k"] and s["total_points"] == 0:
                continue
            lines.append(
                f"  {s['scope']:<8} active={s['consultant_active']:>2} (reg={s['consultant_regular']:>2}) | "
                f"funded={s['funded_count']:>2} | pts={s['total_points']:>6} | "
                f"E[Ret]={((s['weighted_expected_return'] or 0)*100):>5.2f}% | "
                f"IC_S={(s['weighted_ic_sharpe'] or 0):>4.2f} | "
                f"Net10_S={(s['weighted_net10_sharpe'] or 0):>4.2f} | "
                f"TO={((s['weighted_turnover'] or 0)*100):>4.1f}% | "
                f"{'OK' if s['compliant'] and not s['issues'] else 'ISSUES: ' + '; '.join(s['issues'])}"
            )
    else:
        lines.append(
            f"=== OSMOSIS OPTIMAL PLAN (scopes={payload.get('eligible_scopes_planned')} | "
            f"clears={payload.get('total_clears')} | sets={payload.get('total_sets')}) ==="
        )
        for s in payload.get("scopes") or []:
            if not s["eligible"]:
                continue
            lines.append(
                f"\n  [{s['scope']}] selected={s['selected_count']}/{s['pool_size']} | "
                f"sum={s['target_points']} | clears={s['clears']} sets={s['updates']} | "
                f"E[Ret]={s['expected_weighted_return']*100:.2f}% | "
                f"E[IC_S]={s['expected_weighted_ic_sharpe']:.2f} | "
                f"E[Net10_S]={s['expected_weighted_net10_sharpe']:.2f} | "
                f"E[TO]={s['expected_weighted_turnover']*100:.1f}%"
            )
            for r in s["selected"]:
                lines.append(
                    f"    {r['alpha_id']}  {r['old_points']:>5} -> {r['target_points']:>5}  "
                    f"util={r['utility_score']:>5.2f}  S={r['sharpe'] or 0:>4.2f}  "
                    f"IC_S={r['ic_sharpe'] if r['ic_sharpe'] is not None else -1:>5.2f} "
                    f"(ret={((r['ic_retention'] or 0)*100):>3.0f}%)  "
                    f"Ret={((r['returns'] or 0)*100):>5.1f}%  TO={((r['turnover'] or 0)*100):>4.1f}%  "
                    f"M={r['margin_bps'] or 0:>5.1f}bp"
                )
    return "\n".join(lines)


def cmd_osmosis_status(args, _sink):
    """Inspect live Combined Osmosis Performance point allocations across all Consultant scopes."""
    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    workers = int(getattr(args, "workers", 8) or 8)
    rows, c_state = with_session(
        args,
        lambda s: _fetch_all_active_consultant_and_points(s, research_dir=rdir, workers=workers),
    )
    summary = summarize_osmosis_status(rows)
    summary["is_consultant"] = bool(c_state.get("is_consultant"))
    if getattr(args, "text", False):
        summary["formatted_text"] = format_osmosis_text(summary, mode="status")
    return summary


def cmd_osmosis_plan(args, _sink):
    """Plan return-and-post-cost-Sharpe optimal 100,000-point allocations per eligible scope."""
    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    workers = int(getattr(args, "workers", 8) or 8)
    rows, _ = with_session(
        args,
        lambda s: _fetch_all_active_consultant_and_points(s, research_dir=rdir, workers=workers),
    )
    plan = build_osmosis_plan(
        rows,
        research_dir=rdir,
        allow_super=bool(getattr(args, "allow_super", False)),
        max_per_scope=int(getattr(args, "max_per_scope", 12) or 12),
        max_turnover=float(getattr(args, "max_turnover", 0.20) or 0.20),
        dedup_corr=float(getattr(args, "dedup_corr", 0.72) or 0.72),
    )
    cache_store.write_json_atomic(rdir / "osmosis-plan-latest.json", plan, indent=2)
    if getattr(args, "text", False):
        plan["formatted_text"] = format_osmosis_text(plan, mode="plan")
    return plan


def cmd_osmosis_apply(args, _sink):
    """Apply optimal Osmosis allocations atomically (clears via null first, then sets, then verifies)."""
    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    workers = int(getattr(args, "workers", 8) or 8)
    yes = bool(getattr(args, "yes", False))

    def work(session):
        rows, _ = _fetch_all_active_consultant_and_points(session, research_dir=rdir, workers=workers)
        plan = build_osmosis_plan(
            rows,
            research_dir=rdir,
            allow_super=bool(getattr(args, "allow_super", False)),
            max_per_scope=int(getattr(args, "max_per_scope", 12) or 12),
            max_turnover=float(getattr(args, "max_turnover", 0.20) or 0.20),
            dedup_corr=float(getattr(args, "dedup_corr", 0.72) or 0.72),
        )
        mutations = plan["mutations"]
        if not yes:
            return {
                "applied": False,
                "dry_run": True,
                "hint": "re-run with `research_cli.py osmosis apply --yes` to execute PATCH updates",
                "plan": plan,
            }

        # Step 1: Execute all clears (`{"osmosisPoints": null}`) FIRST so no scope ever exceeds 100,000
        clears = [m for m in mutations if m["action"] == "clear"]
        sets = [m for m in mutations if m["action"] == "set"]
        applied_clears = []
        applied_sets = []
        errors = []

        from datetime import datetime, UTC
        import workspace_db

        log_path = rdir / "metadata-log.jsonl"
        for m in clears:
            try:
                ml.set_alpha_metadata(session, m["alpha_id"], osmosis_points=None)
                applied_clears.append(m["alpha_id"])
                workspace_db.append_metadata_log(
                    log_path,
                    {"at": datetime.now(UTC).isoformat(), "alpha_id": m["alpha_id"],
                     "changed": {"osmosisPoints": None}, "source": "osmosis apply"},
                )
            except Exception as exc:
                errors.append({"alpha_id": m["alpha_id"], "action": "clear", "error": str(exc)})

        # Step 2: Execute decreases before increases within `sets` so intermediate scope totals stay <= 100,000
        sets_ordered = sorted(sets, key=lambda m: (int(m["new_points"]) - int(m["old_points"])))
        for m in sets_ordered:
            try:
                pts_val = int(m["new_points"])
                ml.set_alpha_metadata(session, m["alpha_id"], osmosis_points=pts_val)
                applied_sets.append({"alpha_id": m["alpha_id"], "points": pts_val})
                workspace_db.append_metadata_log(
                    log_path,
                    {"at": datetime.now(UTC).isoformat(), "alpha_id": m["alpha_id"],
                     "changed": {"osmosisPoints": pts_val}, "source": "osmosis apply"},
                )
            except Exception as exc:
                errors.append({"alpha_id": m["alpha_id"], "action": "set", "points": m["new_points"], "error": str(exc)})

        # Step 3: Live post-apply verification
        verify_rows, _ = _fetch_all_active_consultant_and_points(session, research_dir=rdir, workers=workers)
        post_status = summarize_osmosis_status(verify_rows)
        return {
            "applied": True,
            "dry_run": False,
            "cleared_count": len(applied_clears),
            "set_count": len(applied_sets),
            "errors": errors,
            "post_status": post_status,
        }

    return with_session(args, work)
