"""Unified one-step pre-submission screening & live hard-gate preflight (`alpha preflight`).

Consolidates the entire pre-submission audit pipeline into one command:
  - `--offline`: 100% zero-HTTP local screening over `alpha-registry.jsonl` and cached
    Parquet daily PnL (IS metrics, 5/10/20 bps cost-adjusted net Sharpe, expected FAIL gates,
    active-book correlation & marginal Sharpe, local PROD crowding proxy, Power Pool budget,
    and unified Book-Marginal Value `delta_v_book`);
  - `--audit-only`: online batch IS metrics & expected FAIL check without calling `/check`
    or correlation endpoints;
  - default (live): concurrent `alpha get` + `alpha check` + `alpha self-corr` + pure `1pyr`
    + `delta_v_book`, plus optional `--idea` / `--apply-description` official 3-part Power Pool
    description composition and Power Pool structural budget verification.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from typing import Any

import requests

from check_evidence import ADVISORY_CHECK_NAMES, normalize_checks
import machine_lib as ml
import registry_index
import research_paths

from . import alpha_readiness, book_marginal, description as desc_mod, local_corr, pnl_snapshot, pp_budget, stats
from .runtime import CliError, parse_id_list

_PREFLIGHT_INFO_BADGE_WARNINGS = frozenset({
    "POOL_ORTHOGONAL",
    "MATCHES_PYRAMID",
    "MATCHES_THEMES",
    "MATCHES_COMPETITION",
    "OSMOSIS_ALLOCATION",
})
_PREFLIGHT_CLUSTER_THEME_REGIONS = frozenset({"GLB"})


def _audit_alpha_payload(alpha):
    """Summarize one fetched alpha snapshot without touching correlation endpoints."""
    alpha_id = alpha.get("id") or alpha.get("alpha_id")
    is_block = alpha.get("is") or {}
    raw_metrics = alpha.get("metrics") or is_block
    settings = alpha.get("settings") or {}
    code, _, _ = ml.regular_expression(alpha)
    raw_checks = alpha.get("checks")
    checks = raw_checks if isinstance(raw_checks, dict) else (ml._extract_checks(alpha) or {})

    submission_fails, informational_fails = stats.partition_check_fails(
        checks, ignore_names=ADVISORY_CHECK_NAMES
    )

    def _chk_val(key):
        rec = checks.get(key)
        return rec.get("value") if isinstance(rec, dict) else None

    return {
        "alpha_id": alpha_id,
        "status": alpha.get("status"),
        "region": settings.get("region"),
        "universe": settings.get("universe"),
        "delay": settings.get("delay"),
        "decay": settings.get("decay"),
        "neutralization": settings.get("neutralization"),
        "simulation_mode": settings.get("simulationMode"),
        **stats.audit_is_metrics(raw_metrics),
        "checks_summary": {
            "2Y": _chk_val("LOW_2Y_SHARPE"),
            "SUBU": _chk_val("LOW_SUB_UNIVERSE_SHARPE"),
            "AMER": _chk_val("LOW_GLB_AMER_SHARPE"),
            "EMEA": _chk_val("LOW_GLB_EMEA_SHARPE"),
            "APAC": _chk_val("LOW_GLB_APAC_SHARPE"),
            "CLUST": _chk_val("CLUSTER_TEST"),
            "CONCW": (checks.get("CONCENTRATED_WEIGHT") or {}).get("result")
            if isinstance(checks.get("CONCENTRATED_WEIGHT"), dict) else None,
        },
        "n_submission_fails": len(submission_fails),
        "submission_expected_fails": submission_fails,
        "informational_fails": informational_fails,
        "expression": code,
    }


def cmd_alpha_audit(args, _sink):
    """Batch-audit alphas for IS metrics, 5/10/20 bps net Sharpe, and expected FAIL gates."""
    from . import alphas as _alphas

    ids = parse_id_list(args.alpha_id)
    if not ids:
        raise CliError("USAGE", "at least one alpha id is required",
                       "pass one or more alpha ids to `alpha preflight --audit-only`")
    workers = max(1, min(int(getattr(args, "workers", 4) or 4), 8, len(ids)))

    def load(session):
        rows, errors = [], []

        def fetch_one(alpha_id):
            return alpha_id, ml.fetch_alpha_metrics(session, alpha_id)

        if workers == 1:
            for alpha_id in ids:
                try:
                    _, payload = fetch_one(alpha_id)
                    rows.append(_audit_alpha_payload(payload))
                except (ml.BrainError, requests.RequestException) as exc:
                    if isinstance(exc, ml.AuthError):
                        raise
                    errors.append({"alpha_id": alpha_id, "error": str(exc)})
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [(aid, pool.submit(fetch_one, aid)) for aid in ids]
                for aid, fut in futures:
                    try:
                        _, payload = fut.result()
                        rows.append(_audit_alpha_payload(payload))
                    except (ml.BrainError, requests.RequestException) as exc:
                        if isinstance(exc, ml.AuthError):
                            raise
                        errors.append({"alpha_id": aid, "error": str(exc)})
        return rows, errors

    rows, errors = _alphas.with_session(args, load)
    rows.sort(key=lambda r: (
        r["n_submission_fails"],
        -(r["sharpe"] if isinstance(r["sharpe"], (int, float)) else -999.0),
    ))
    return {
        "count": len(rows),
        "zero_fail_count": sum(1 for r in rows if r["n_submission_fails"] == 0),
        "alphas": rows,
        "errors": errors,
    }


def _apply_pnl_recency_gates(
    rigor_info: dict[str, Any],
    nogo: list[dict[str, str]],
    *,
    min_retention: float | None = None,
    source: str = "pnl_recency",
) -> None:
    """Enforce non-zero recent feed activity and optional recent-year Sharpe retention."""
    if not isinstance(rigor_info, dict) or not rigor_info.get("available"):
        return
    if rigor_info.get("dead_recent_feed"):
        nogo.append({
            "name": "DEAD_RECENT_FEED",
            "source": source,
            "detail": (
                f"<20 active PnL days in {rigor_info.get('prev_year')} or {rigor_info.get('last_year')} "
                "(discontinued or stale feed)"
            ),
        })
        return
    if min_retention is not None and min_retention > 0:
        ly = rigor_info.get("last_year")
        ly_s = rigor_info.get("last_year_sharpe")
        ret = rigor_info.get("last_year_retention")
        if isinstance(ly_s, (int, float)) and ly_s <= 0:
            nogo.append({
                "name": "NONPOSITIVE_RECENT_SHARPE",
                "source": source,
                "detail": f"{ly} Sharpe={ly_s} <= 0 (min_retention={min_retention})",
            })
        elif isinstance(ret, (int, float)) and ret < min_retention:
            nogo.append({
                "name": "LOW_RECENT_RETENTION",
                "source": source,
                "detail": f"{ly}/prior retention={ret:.2f} < {min_retention:.2f} ({ly}_S={ly_s})",
            })


def _preflight_offline(
    raw_ids: list[str],
    *,
    research_dir: Path,
    bm_ctx: dict[str, Any],
    enforce_ht: bool = False,
    require_1pyr: bool = False,
    require_description: bool = False,
    min_retention: float | None = None,
) -> dict[str, Any]:
    """Run 100% offline zero-quota local preflight over registry entries and cached Parquet PnL."""
    reg_path = research_dir / "alpha-registry.jsonl"
    latest_by_id = (
        registry_index.load_latest_entries(str(reg_path), alpha_ids=raw_ids, require_alpha_id=True)
        if reg_path.is_file()
        else {}
    )
    pnl_dir = research_dir / "pnl"
    series_map = pnl_snapshot.load_series_map(pnl_dir, raw_ids) if pnl_dir.is_dir() else {}

    results: list[dict[str, Any]] = []
    for alpha_id in raw_ids:
        entry = latest_by_id.get(alpha_id)
        pnl_series = series_map.get(alpha_id)
        nogo: list[dict[str, str]] = []
        undecided: list[dict[str, str]] = []
        info: list[dict[str, str]] = []

        if entry is None:
            undecided.append({
                "name": "LOCAL_REGISTRY_MISSING",
                "source": "offline_registry",
                "detail": f"{alpha_id} not found in alpha-registry.jsonl",
            })
            entry = {}

        settings = entry.get("settings") if isinstance(entry.get("settings"), dict) else {}
        raw_metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        if isinstance(raw_metrics.get("full"), dict) and raw_metrics["full"].get("sharpe") is not None:
            metrics = raw_metrics["full"]
        elif isinstance(raw_metrics.get("train"), dict):
            metrics = raw_metrics["train"]
        else:
            metrics = raw_metrics
        extra = entry.get("extra") if isinstance(entry.get("extra"), dict) else {}
        region = str(settings.get("region") or entry.get("region") or "").upper()
        delay = int(settings.get("delay") if settings.get("delay") is not None else 1)
        expr = str(entry.get("expression") or "")
        op_count = entry.get("operator_count")
        checks = normalize_checks(entry.get("checks"))

        ignore = frozenset() if enforce_ht else ADVISORY_CHECK_NAMES
        sub_fails, info_fails = stats.partition_check_fails(checks, ignore_names=ignore)
        for fail_name in sub_fails:
            nogo.append({"name": fail_name, "source": "offline_registry", "detail": "stored FAIL in ledger"})
        for info_name in info_fails:
            info.append({"name": info_name, "source": "offline_registry", "detail": "advisory warning"})

        pyrs = extra.get("pyramids") if isinstance(extra.get("pyramids"), list) else []
        first_pyr = pyrs[0].get("name") if (pyrs and isinstance(pyrs[0], dict)) else None
        mp_chk = checks.get("MATCHES_PYRAMID") if isinstance(checks.get("MATCHES_PYRAMID"), dict) else {}
        pyr_eff = mp_chk.get("effective")
        if require_1pyr and pyr_eff is not None and int(pyr_eff) == 0:
            nogo.append({
                "name": "BROKEN_PYRAMID_1PYR",
                "source": "offline_registry",
                "detail": f"effective={pyr_eff}",
            })

        stored_desc = str(extra.get("description") or entry.get("description") or "")
        desc_problems = desc_mod.check(stored_desc)["errors"] if stored_desc else ["missing stored description"]
        desc_ready = len(desc_problems) == 0
        if require_description and not desc_ready:
            nogo.append({
                "name": "DESCRIPTION_TEMPLATE",
                "source": "offline_registry",
                "detail": "; ".join(desc_problems),
            })

        if not pnl_series:
            undecided.append({
                "name": "CACHED_PNL_MISSING",
                "source": "offline_pnl",
                "detail": "no cached daily PnL in pnl_store",
            })

        lc_flat: dict[str, Any] = {}
        lc_prod_detail: dict[str, Any] | None = None
        if pnl_series:
            try:
                lc = local_corr.score_pnl_local_corr(
                    alpha_id, pnl_series, region=region or None, research_dir=research_dir, pnl_dir=pnl_dir
                )
                lc_flat = local_corr.compact_summary(lc)
                lc_prod_detail = lc.get("local_prod") if isinstance(lc, dict) else None
            except Exception:
                lc_flat = {}

        rigor_info = stats.series_rigor_stats(pnl_series) if pnl_series else {"available": False}
        _apply_pnl_recency_gates(rigor_info, nogo, min_retention=min_retention, source="offline_pnl")
        if rigor_info.get("available"):
            t5 = rigor_info.get("top5_day_share")
            if isinstance(t5, (int, float)) and t5 > 0.55:
                info.append({
                    "name": "HIGH_TAIL_CONCENTRATION",
                    "source": "offline_pnl",
                    "detail": f"top5_day_share={t5} > 0.55 (single-event concentration risk)",
                })
            loyo_r = rigor_info.get("loyo_retention")
            if isinstance(loyo_r, (int, float)) and loyo_r < 0.45:
                info.append({
                    "name": "LOW_LOYO_RETENTION",
                    "source": "offline_pnl",
                    "detail": f"loyo_retention={loyo_r} < 0.45 (single-year regime dependence)",
                })

        is_audit = stats.audit_is_metrics(metrics)
        bm = book_marginal.score_postsim_candidate(
            {
                "alpha_id": alpha_id,
                "region": region,
                "delay": delay,
                "pyramid": first_pyr,
                "pyr_eff": pyr_eff,
                "sharpe": metrics.get("sharpe"),
                "fitness": metrics.get("fitness"),
                "turnover": metrics.get("turnover"),
                "margin": metrics.get("margin"),
                "ops": op_count,
                "nfail": len(nogo),
                **lc_flat,
            },
            pnl_series=pnl_series,
            ctx=bm_ctx,
        )
        if isinstance(bm.get("max_peer_r"), (int, float)) and abs(float(bm["max_peer_r"])) >= 0.70:
            nogo.append({
                "name": "LOCAL_SELF_CORRELATION",
                "source": "offline_pnl",
                "detail": f"max_peer_r={bm['max_peer_r']} >= 0.70",
            })

        pp_struct = (
            pp_budget.pp_budget(expr, platform_operator_count=op_count)
            if expr and not ml.is_python_language(settings.get("language"))
            else None
        )

        if nogo:
            verdict, exit_code = "NO-GO", 1
        elif undecided:
            verdict, exit_code = "BLOCKED", 2
        else:
            verdict, exit_code = "GO", 0

        text = (
            f"[OFFLINE] alpha {alpha_id}  region={region or '?'}/D{delay}  "
            f"S={is_audit.get('sharpe')}  F={is_audit.get('fitness')}  TO={is_audit.get('turnover_pct')}%  "
            f"M={is_audit.get('margin_bps')}bp ({bm['margin_be']}x BE)  "
            f"net5/10/20={is_audit.get('net_sharpe_5bp')}/{is_audit.get('net_sharpe_10bp')}/{is_audit.get('net_sharpe_20bp')}  "
            f"dV_book={bm['delta_v_book']}({bm['tier']})  dS_vol={bm['delta_s_vol']}  "
            f"max_peer_r={bm['max_peer_r']}  lPC={bm['prod_est']}  verdict={verdict}"
        )
        results.append({
            "alpha_id": alpha_id,
            "mode": "offline",
            "status": entry.get("status"),
            "region": region,
            "delay": delay,
            "verdict": verdict,
            "exit_code": exit_code,
            "ready": exit_code == 0,
            "metrics": is_audit,
            "statistical_rigor": rigor_info,
            "book_marginal": bm,
            "local_corr": lc_flat,
            "local_prod_detail": lc_prod_detail,
            "power_pool_structural": pp_struct,
            "description_ready": desc_ready,
            "description_problems": desc_problems,
            "nogo": nogo,
            "undecided": undecided,
            "info": info,
            "formatted_text": text,
        })

    results.sort(
        key=lambda r: (
            r["exit_code"],
            -float(r["book_marginal"].get("delta_v_book") or -999.0),
        )
    )
    overall_code = 1 if any(r["exit_code"] == 1 for r in results) else (
        2 if any(r["exit_code"] == 2 for r in results) else 0
    )
    return {
        "mode": "offline",
        "verdict": {0: "GO", 1: "NO-GO", 2: "BLOCKED"}[overall_code],
        "exit_code": overall_code,
        "ready": overall_code == 0,
        "count": len(results),
        "results": results,
        "formatted_text": "\n".join(r["formatted_text"] for r in results),
    }


def _preflight_one_alpha(
    session,
    alpha_id: str,
    *,
    research_dir: Path,
    bm_ctx: dict,
    enforce_ht: bool = False,
    require_cluster: bool = False,
    require_1pyr: bool = False,
    require_description: bool = False,
    max_wait: float = 180.0,
    idea: str | None = None,
    rationale: str | None = None,
    operator_rationale: str | None = None,
    apply_description: bool = False,
    requested_track: str | None = None,
    min_retention: float | None = None,
    shelve: bool = False,
    args: Any = None,
) -> dict:
    """Run concurrent `alpha get` + `alpha check` + `alpha self-corr` + readiness + Book-Marginal preflight."""
    nogo: list[dict] = []
    undecided: list[dict] = []
    passed: list[dict] = []
    info: list[dict] = []

    field_datasets: dict[str, str] | None = None
    draft: dict[str, Any] | None = None
    applied = False

    if apply_description:
        # Compose and write the official description BEFORE launching live platform checks.
        current = ml.fetch_alpha_metrics(session, alpha_id)
        current, field_datasets, draft, applied = alpha_readiness.resolve_catalog_and_draft_description(
            session,
            alpha_id,
            current,
            idea=idea,
            rationale=rationale,
            operator_rationale=operator_rationale,
            apply_description=True,
        )
        res_map = ml.run_concurrent_reads(
            session,
            {
                "check": lambda s: ml.fetch_alpha_checks(s, alpha_id, max_wait_seconds=max_wait),
                "sc": lambda s: ml.fetch_self_correlation(s, alpha_id, max_wait_seconds=min(60.0, max_wait)),
            },
            max_workers=2,
            factory=ml.isolated_session,
        )
        chk_res, chk_exc = res_map["check"]
        sc_res, sc_exc = res_map["sc"]
    else:
        res_map = ml.run_concurrent_reads(
            session,
            {
                "get": lambda s: ml.fetch_alpha_metrics(s, alpha_id),
                "check": lambda s: ml.fetch_alpha_checks(s, alpha_id, max_wait_seconds=max_wait),
                "sc": lambda s: ml.fetch_self_correlation(s, alpha_id, max_wait_seconds=min(60.0, max_wait)),
            },
            max_workers=3,
            factory=ml.isolated_session,
        )
        current, get_exc = res_map["get"]
        if get_exc is not None:
            raise get_exc
        chk_res, chk_exc = res_map["check"]
        sc_res, sc_exc = res_map["sc"]
        if idea or requested_track:
            current, field_datasets, draft, applied = alpha_readiness.resolve_catalog_and_draft_description(
                session,
                alpha_id,
                current,
                idea=idea,
                rationale=rationale,
                operator_rationale=operator_rationale,
                apply_description=False,
            )

    status = current.get("status")
    settings = current.get("settings") or {}
    region = str(settings.get("region") or "").upper()
    delay = int(settings.get("delay") if settings.get("delay") is not None else 1)
    is_blk = current.get("is") or {}
    ic_blk = is_blk.get("investabilityConstrained") if isinstance(is_blk.get("investabilityConstrained"), dict) else {}
    _code, live_desc, op_count = ml.regular_expression(current)
    atype = str(current.get("type") or "REGULAR").upper()

    if atype == "SUPER":
        sel_d = ((current.get("selection") or {}).get("description") or "").strip()
        cmb_d = ((current.get("combo") or {}).get("description") or "").strip()
        desc_problems = []
        if len(sel_d) < 100:
            desc_problems.append("selection.description < 100 chars")
        if len(cmb_d) < 100:
            desc_problems.append("combo.description < 100 chars")
    else:
        desc_problems = desc_mod.check(live_desc or "")["errors"]
    desc_ready = len(desc_problems) == 0
    if require_description and not desc_ready:
        nogo.append({
            "name": "DESCRIPTION_TEMPLATE",
            "source": "alpha_get",
            "detail": "; ".join(desc_problems),
        })

    get_checks = normalize_checks(ml._extract_checks(current))
    get_state: dict[str, str] = {}
    require_pp = str(requested_track or "").strip().upper() in ("PP", "POWER_POOL")
    pyr_eff = None
    matched_pyramids: list[str] = []
    matched_theme_mult = 1.0

    for name, c in get_checks.items():
        exp, res = c.get("expected_result"), c.get("result")
        detail = f"result={res} expected={exp} value={c.get('value')} limit={c.get('limit')}"
        if name == "MATCHES_PYRAMID":
            pyr_eff = c.get("effective")
            for p_item in c.get("pyramids") or ():
                p_name = p_item.get("name") if isinstance(p_item, dict) else str(p_item)
                if p_name:
                    matched_pyramids.append(p_name)
        elif name == "MATCHES_THEMES":
            for t_item in c.get("themes") or ():
                if isinstance(t_item, dict) and isinstance(t_item.get("multiplier"), (int, float)):
                    matched_theme_mult = max(matched_theme_mult, float(t_item["multiplier"]))

        if (name.startswith("HT_") and not enforce_ht) or (name in _PREFLIGHT_INFO_BADGE_WARNINGS and res != "FAIL"):
            info.append({"name": name, "source": "alpha_get", "detail": detail})
            get_state[name] = "info"
        elif name in ("POWER_POOL_CORRELATION", "POWER_POOL_DESCRIPTION_LENGTH") and res == "WARNING" and not require_pp:
            info.append({"name": name, "source": "alpha_get", "detail": f"{detail} (non-PP Regular warning)"})
            get_state[name] = "info"
        elif name == "CLUSTER_TEST" and res != "FAIL":
            if res == "PASS" and exp in (None, "PASS"):
                passed.append({"name": name, "source": "alpha_get", "detail": detail})
                get_state[name] = "pass"
            elif require_cluster:
                nogo.append({"name": name, "source": "alpha_get", "detail": f"{detail} (require_cluster=True)"})
                get_state[name] = "nogo"
            else:
                note_txt = (
                    "GLB PBVkxVD 主题需>=1.58，常规不阻断"
                    if region in _PREFLIGHT_CLUSTER_THEME_REGIONS
                    else f"{region or 'NON-GLB'} 非阻断 WARNING"
                )
                info.append({"name": name, "source": "alpha_get", "detail": f"{detail} ({note_txt})"})
                get_state[name] = "info"
        elif exp == "FAIL" or res == "FAIL":
            nogo.append({"name": name, "source": "alpha_get", "detail": detail})
            get_state[name] = "nogo"
        elif res == "PASS" and exp in (None, "PASS"):
            passed.append({"name": name, "source": "alpha_get", "detail": detail})
            get_state[name] = "pass"
        else:
            undecided.append({"name": name, "source": "alpha_get", "detail": f"result={res}"})
            get_state[name] = "pending"

    live_checks = {}
    live_complete = False
    live_err = str(chk_exc) if chk_exc is not None else None
    if chk_exc is None and isinstance(chk_res, dict):
        live_complete = bool(chk_res.get("complete", True))
        live_checks = normalize_checks(chk_res.get("checks"))
        mp_live = live_checks.get("MATCHES_PYRAMID")
        if isinstance(mp_live, dict):
            if mp_live.get("effective") is not None:
                pyr_eff = mp_live.get("effective")
            if not matched_pyramids:
                for p_item in mp_live.get("pyramids") or ():
                    p_name = p_item.get("name") if isinstance(p_item, dict) else str(p_item)
                    if p_name:
                        matched_pyramids.append(p_name)

    live_prod_val = None
    for name, c in live_checks.items():
        res = c.get("result")
        exp = c.get("expected_result")
        val = c.get("value")
        lim = c.get("limit")
        detail = f"result={res} value={val} limit={lim}"
        if name == "PROD_CORRELATION" and isinstance(val, (int, float)):
            live_prod_val = float(val)
        if (name.startswith("HT_") and not enforce_ht) or (name in _PREFLIGHT_INFO_BADGE_WARNINGS and res != "FAIL"):
            info.append({"name": name, "source": "alpha_check", "detail": detail})
            undecided[:] = [u for u in undecided if u["name"] != name]
            continue
        if name in ("POWER_POOL_CORRELATION", "POWER_POOL_DESCRIPTION_LENGTH") and res == "WARNING" and not require_pp:
            info.append({"name": name, "source": "alpha_check", "detail": f"{detail} (non-PP Regular warning)"})
            undecided[:] = [u for u in undecided if u["name"] != name]
            continue
        if name == "CLUSTER_TEST" and res != "FAIL" and not require_cluster:
            note_txt = (
                "GLB PBVkxVD 主题需>=1.58，常规不阻断"
                if region in _PREFLIGHT_CLUSTER_THEME_REGIONS
                else f"{region or 'NON-GLB'} 非阻断 WARNING"
            )
            info.append({"name": name, "source": "alpha_check", "detail": f"{detail} ({note_txt})"})
            undecided[:] = [u for u in undecided if u["name"] != name]
            continue
        if (
            res == "FAIL"
            or (res == "WARNING" and exp == "FAIL")
            or (
                name == "PROD_CORRELATION"
                and isinstance(val, (int, float))
                and isinstance(lim, (int, float))
                and float(val) > float(lim)
            )
        ):
            nogo.append({"name": name, "source": "alpha_check", "detail": f"{detail} expected={exp}"})
            undecided[:] = [u for u in undecided if u["name"] != name]
        elif res == "PASS":
            if get_state.get(name) != "pass":
                passed.append({"name": name, "source": "alpha_check", "detail": detail})
            undecided[:] = [u for u in undecided if u["name"] != name]

    if (
        atype == "SUPER"
        and (live_checks.get("SUPER_SUBMISSION") or {}).get("result") == "PASS"
        and "NON_SELF_SUPER_ALPHA" not in live_checks
    ):
        undecided[:] = [u for u in undecided if u["name"] != "NON_SELF_SUPER_ALPHA"]
        info.append({
            "name": "NON_SELF_SUPER_ALPHA",
            "source": "alpha_check",
            "detail": "omitted by live /check (own-only component pool)",
        })

    if require_1pyr and atype != "SUPER" and pyr_eff is not None and int(pyr_eff) == 0:
        nogo.append({
            "name": "BROKEN_PYRAMID_1PYR",
            "source": "alpha_check",
            "detail": f"effective={pyr_eff} pyramids={matched_pyramids} (require_1pyr=True)",
        })

    sc_err = str(sc_exc) if sc_exc is not None else None
    sc_val = None
    if sc_exc is None and isinstance(sc_res, dict):
        sc_verdict = ml.self_correlation_verdict(sc_res, limit=0.70, sharpe_margin=1.10)
        raw_max = sc_res.get("max")
        if isinstance(raw_max, (int, float)) and not isinstance(raw_max, bool):
            sc_val = float(raw_max)
        elif sc_verdict.get("counterparts"):
            peer_corrs = [
                abs(float(c["correlation"]))
                for c in sc_verdict["counterparts"]
                if isinstance(c, dict) and isinstance(c.get("correlation"), (int, float))
            ]
            if peer_corrs:
                sc_val = max(peer_corrs)
        if not sc_verdict.get("known") and sc_val is None:
            if not any(u["name"] == "SELF_CORRELATION" for u in undecided) and not any(
                p["name"] == "SELF_CORRELATION" for p in passed
            ):
                undecided.append({
                    "name": "SELF_CORRELATION",
                    "source": "alpha_self_corr",
                    "detail": sc_verdict.get("reason") or "no correlation records: not scored yet",
                })
        else:
            limit = 0.70
            sharpe_v = is_blk.get("sharpe")
            needed = sc_verdict.get("sharpe_needed")
            qualifies = bool(
                sc_verdict.get("blocked")
                and needed is not None
                and isinstance(sharpe_v, (int, float))
                and sharpe_v >= needed
            )
            top_peer = (
                (sc_verdict.get("counterparts") or [{}])[0].get("alpha_id")
                if sc_verdict.get("counterparts")
                else None
            )
            detail = f"max_correlation={sc_val} limit={limit} with={top_peer} qualifies_via_sharpe={qualifies}"
            if sc_verdict.get("blocked") and not qualifies:
                nogo.append({"name": "SELF_CORRELATION", "source": "alpha_self_corr", "detail": detail})
            else:
                passed.append({"name": "SELF_CORRELATION", "source": "alpha_self_corr", "detail": detail})
            undecided[:] = [u for u in undecided if u["name"] != "SELF_CORRELATION"]
    elif sc_exc is not None and not any(
        item["name"] == "SELF_CORRELATION" for group in (nogo, passed, undecided) for item in group
    ):
        undecided.append({
            "name": "SELF_CORRELATION",
            "source": "alpha_self_corr",
            "detail": f"error: {sc_err[:120]}",
        })

    pnl_dir = research_dir / "pnl"
    smap = pnl_snapshot.load_series_map(pnl_dir, [alpha_id]) if pnl_dir.is_dir() else {}
    pnl_series = smap.get(alpha_id)
    if not pnl_series:
        try:
            pnl_series = ml.fetch_daily_pnl(session, alpha_id, cache_dir=pnl_dir, max_age_hours=720.0)
        except Exception:
            pnl_series = None

    rigor_info = stats.series_rigor_stats(pnl_series) if pnl_series else {"available": False}
    _apply_pnl_recency_gates(rigor_info, nogo, min_retention=min_retention, source="pnl_recency")

    sh = is_blk.get("sharpe")
    ic_sh = ic_blk.get("sharpe")
    ic_ret = (float(ic_sh) / float(sh)) if (isinstance(ic_sh, (int, float)) and isinstance(sh, (int, float)) and abs(sh) > 0.1) else None
    bm = book_marginal.score_postsim_candidate(
        {
            "alpha_id": alpha_id,
            "region": region,
            "delay": delay,
            "pyramid": matched_pyramids[0] if matched_pyramids else None,
            "pyr_eff": pyr_eff,
            "theme_mult": matched_theme_mult,
            "sharpe": sh,
            "fitness": is_blk.get("fitness"),
            "turnover": is_blk.get("turnover"),
            "margin": is_blk.get("margin"),
            "ops": op_count,
            "nfail": len(nogo),
            "prod_corr": live_prod_val,
            "self_corr": sc_val,
            "ic_retention": ic_ret,
        },
        pnl_series=pnl_series,
        ctx=bm_ctx,
    )

    merged_checks = {**get_checks, **live_checks}
    shelf_info = None
    if shelve and not nogo and not undecided:
        from . import buffer_cmd

        if atype != "SUPER" and not desc_ready:
            resolved_idea = idea
            if not resolved_idea:
                reg_file = research_dir / "alpha-registry.jsonl"
                if reg_file.is_file():
                    reg_map = registry_index.load_latest_entries(str(reg_file), alpha_ids=[alpha_id], require_alpha_id=True)
                    reg_hit = reg_map.get(alpha_id) or {}
                    resolved_idea = reg_hit.get("idea") or reg_hit.get("mechanism")
            if resolved_idea:
                try:
                    current, field_datasets, draft, applied = alpha_readiness.resolve_catalog_and_draft_description(
                        session,
                        alpha_id,
                        current,
                        idea=resolved_idea,
                        rationale=rationale,
                        operator_rationale=operator_rationale,
                        apply_description=True,
                    )
                    _code, live_desc, op_count = ml.regular_expression(current)
                    desc_problems = desc_mod.check(live_desc or "")["errors"]
                    desc_ready = len(desc_problems) == 0
                except Exception:
                    pass
        shelf_info = buffer_cmd.shelve_verified_alpha(
            session,
            alpha_id,
            current,
            checks_map=merged_checks,
            self_corr=sc_val if sc_val is not None else bm.get("max_peer_r"),
            prod_corr=live_prod_val,
            pyramid=bm.get("pyramid"),
            pyramid_status=bm.get("pyramid_status"),
            delta_v_book=bm.get("delta_v_book"),
            pnl_series=pnl_series,
            args=args,
        )

    readiness = alpha_readiness.evaluate_readiness_gates(
        alpha_id,
        current,
        checks=merged_checks,
        checks_complete=bool(live_complete or (not live_err and merged_checks)),
        field_datasets=field_datasets,
        draft=draft,
        applied=applied,
        requested_track=requested_track,
        args=args,
    )

    if nogo:
        verdict, exit_code = "NO-GO", 1
    elif undecided:
        verdict, exit_code = "BLOCKED", 2
    else:
        verdict, exit_code = "GO", 0

    lines = [
        f"alpha {alpha_id}  status={status}  region={region}/D{delay}  "
        f"sharpe={sh}  fitness={is_blk.get('fitness')}  turnover={is_blk.get('turnover')}  "
        f"margin_be={bm['margin_be']}x  net10_S={bm['net_s_10bp']}",
        f"  来源: alpha_get={'ok' if get_checks else 'empty'} "
        f"alpha_check={'ok' if live_checks else ('error: ' + str(live_err)[:80] if live_err else 'empty')} "
        f"alpha_self_corr={'ok' if sc_err is None else 'error: ' + str(sc_err)[:80]}",
        f"  账本边际: dV_book={bm['delta_v_book']} ({bm['tier']}) | pyr={bm['pyramid']} [{bm['pyramid_status']}, eff={pyr_eff}] | "
        f"dS_vol={bm['delta_s_vol']} | max_peer_r={bm['max_peer_r']} | prod={bm['prod_est']} | "
        f"PP_desc={'ok' if desc_ready else 'MISSING(' + ', '.join(desc_problems) + ')'}",
    ]
    if rigor_info.get("available") and rigor_info.get("last_year"):
        lines.append(
            f"  近期留存: {rigor_info['last_year']}_S={rigor_info.get('last_year_sharpe')} "
            f"(retention={rigor_info.get('last_year_retention')}, LOYO={rigor_info.get('loyo_retention')})"
        )
    for item in nogo:
        lines.append(f"  NO-GO  {item['name']:32s} [{item['source']}] {item['detail']}")
    for item in undecided:
        lines.append(f"  未定   {item['name']:32s} [{item['source']}] {item['detail']}")
    for item in info:
        lines.append(f"  信息   {item['name']:32s} [{item['source']}] {item['detail']}")
    if shelf_info and shelf_info.get("shelved"):
        lines.append(
            f"  入库: SHELVED -> workspace.db (seed={'ok' if shelf_info.get('seed_recorded') else 'pending_desc'}, "
            f"train_end={shelf_info.get('train_end')})"
        )
    lines.append(f"判定: {verdict}   (GO=exit0 / NO-GO=exit1 / BLOCKED=exit2)")
    if exit_code == 2:
        lines.append("  BLOCKED 含义: 仍有未定项，且其中多为 POST 后才判的平台项；先补测/补描述，不许硬发。")

    return {
        "alpha_id": alpha_id,
        "status": status,
        "region": region,
        "delay": delay,
        "verdict": verdict,
        "exit_code": exit_code,
        **readiness,
        "metrics": {
            "sharpe": sh,
            "fitness": is_blk.get("fitness"),
            "turnover": is_blk.get("turnover"),
            "margin": is_blk.get("margin"),
            "ic_sharpe": ic_sh,
            "ic_retention": round(ic_ret, 4) if ic_ret is not None else None,
            "operator_count": op_count,
        },
        "statistical_rigor": rigor_info,
        "pyramid": {
            "effective": pyr_eff,
            "matched": matched_pyramids,
            "official_status": bm["pyramid_status"],
            "eff_mult": bm["eff_mult"],
        },
        "description_ready": desc_ready,
        "description_problems": desc_problems,
        "book_marginal": bm,
        **({"shelf": shelf_info} if shelf_info is not None else {}),
        "nogo": nogo,
        "undecided": undecided,
        "info": info,
        "passed_count": len(passed),
        "formatted_text": "\n".join(lines),
    }


def cmd_alpha_preflight(args, _sink):
    """Run unified pre-submission screening (`--offline` / `--audit-only`) or live hard-gate preflight."""
    from . import alphas as _alphas

    raw_ids = parse_id_list(getattr(args, "alpha_id", None) or [])
    if not raw_ids:
        raise CliError("USAGE", "at least one alpha ID is required", "pass `alpha preflight <ALPHA_ID>`")

    shelve = bool(getattr(args, "shelve", False))
    if shelve and (getattr(args, "offline", False) or getattr(args, "audit_only", False)):
        raise CliError(
            "USAGE",
            "--shelve requires live platform checks and cannot be combined with --offline or --audit-only",
            "run `alpha preflight <ID> --shelve` (online) or `shelf import-vault` for pre-verified vaults",
        )
    if getattr(args, "audit_only", False):
        return cmd_alpha_audit(args, _sink)

    min_ret_raw = getattr(args, "min_retention", None)
    if min_ret_raw is not None and (not math.isfinite(min_ret_raw) or min_ret_raw < 0):
        raise CliError("USAGE", "--min-retention must be finite and non-negative",
                       "pass a non-negative retention ratio such as 0.60, or 0 to disable")
    min_ret = float(min_ret_raw) if min_ret_raw is not None else (0.50 if shelve else None)

    max_wait_raw = getattr(args, "max_wait", 180.0)
    if max_wait_raw is not None and (not math.isfinite(max_wait_raw) or max_wait_raw < 0):
        raise CliError("USAGE", "--max-wait must be finite and non-negative",
                       "pass a finite number of seconds >= 0, or omit the flag for the default")
    max_wait = float(max_wait_raw if max_wait_raw is not None else 180.0)

    apply_desc = bool(getattr(args, "apply_description", False))
    idea = getattr(args, "idea", None)
    if apply_desc and not idea:
        raise CliError("USAGE", "--apply-description requires --idea",
                       "supply --idea \"...\" so the description can be composed from verified catalog metadata")
    if shelve and idea:
        apply_desc = True

    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    bm_ctx = book_marginal.load_book_context(rdir)
    enforce_ht = bool(getattr(args, "high_turnover", False))
    req_clust = bool(getattr(args, "require_cluster", False))
    req_1pyr = bool(getattr(args, "require_1pyr", False) or shelve)
    req_desc = bool(getattr(args, "require_description", False))

    if getattr(args, "offline", False):
        return _preflight_offline(
            raw_ids,
            research_dir=rdir,
            bm_ctx=bm_ctx,
            enforce_ht=enforce_ht,
            require_1pyr=req_1pyr,
            require_description=req_desc,
            min_retention=min_ret,
        )

    # Zero-HTTP pre-filter when --shelve is active: reject already-cached dead feeds,
    # collapsed recent retention, or >=0.70 active-book collisions before spending /check quota.
    pre_rejected_by_id: dict[str, dict[str, Any]] = {}
    live_ids = list(raw_ids)
    if shelve and (rdir / "pnl").is_dir():
        cached_map = pnl_snapshot.load_series_map(rdir / "pnl", raw_ids)
        surviving: list[str] = []
        for aid in raw_ids:
            c_ser = cached_map.get(aid)
            if not c_ser:
                surviving.append(aid)
                continue
            local_nogo: list[dict[str, str]] = []
            rig = stats.series_rigor_stats(c_ser)
            _apply_pnl_recency_gates(rig, local_nogo, min_retention=min_ret, source="offline_pnl_prefilter")
            bm_pre = book_marginal.score_postsim_candidate({"alpha_id": aid, "sharpe": rig.get("sharpe")}, pnl_series=c_ser, ctx=bm_ctx)
            if isinstance(bm_pre.get("max_peer_r"), (int, float)) and abs(float(bm_pre["max_peer_r"])) >= 0.70:
                local_nogo.append({
                    "name": "LOCAL_SELF_CORRELATION",
                    "source": "offline_pnl_prefilter",
                    "detail": f"max_peer_r={bm_pre['max_peer_r']} >= 0.70 (skipped live /check)",
                })
            if local_nogo:
                pre_rejected_by_id[aid] = {
                    "alpha_id": aid,
                    "status": "UNSUBMITTED",
                    "verdict": "NO-GO",
                    "exit_code": 1,
                    "ready": False,
                    "statistical_rigor": rig,
                    "book_marginal": bm_pre,
                    "shelf": {"shelved": False, "reason": local_nogo[0]["name"]},
                    "nogo": local_nogo,
                    "undecided": [],
                    "info": [],
                    "passed_count": 0,
                    "formatted_text": (
                        f"alpha {aid}  [SKIPPED LIVE /check: offline pre-filter NO-GO]\n"
                        + "\n".join(f"  NO-GO  {it['name']:32s} [{it['source']}] {it['detail']}" for it in local_nogo)
                        + "\n判定: NO-GO   (GO=exit0 / NO-GO=exit1 / BLOCKED=exit2)"
                    ),
                }
            else:
                surviving.append(aid)
        live_ids = surviving

    rationale = getattr(args, "rationale", None)
    op_rationale = getattr(args, "operator_rationale", None)
    req_track = getattr(args, "track", None)
    has_extra_opts = bool(
        idea or apply_desc or req_track or rationale or op_rationale or shelve or (min_ret is not None)
    )

    def work(session):
        extra_kw = (
            {
                "idea": idea,
                "rationale": rationale,
                "operator_rationale": op_rationale,
                "apply_description": apply_desc,
                "requested_track": req_track,
                "min_retention": min_ret,
                "shelve": shelve,
                "args": args,
            }
            if has_extra_opts
            else {}
        )
        live_by_id = {
            aid: _alphas._preflight_one_alpha(
                session,
                aid,
                research_dir=rdir,
                bm_ctx=bm_ctx,
                enforce_ht=enforce_ht,
                require_cluster=req_clust,
                require_1pyr=req_1pyr,
                require_description=req_desc,
                max_wait=max_wait,
                **extra_kw,
            )
            for aid in live_ids
        }
        results = [pre_rejected_by_id[aid] if aid in pre_rejected_by_id else live_by_id[aid] for aid in raw_ids]
        overall_code = 1 if any(r["exit_code"] == 1 for r in results) else (
            2 if any(r["exit_code"] == 2 for r in results) else 0
        )
        overall_verdict = {0: "GO", 1: "NO-GO", 2: "BLOCKED"}[overall_code]
        research_paths.log_view("alpha preflight", "validation", raw_ids, research_dir=rdir)
        shelved_ids = [r["alpha_id"] for r in results if (r.get("shelf") or {}).get("shelved")]
        out = {
            "verdict": overall_verdict,
            "exit_code": overall_code,
            "count": len(results),
            **({"shelved_count": len(shelved_ids), "shelved_ids": shelved_ids} if shelve else {}),
            "results": results,
            "formatted_text": "\n\n".join(r["formatted_text"] for r in results),
        }
        if len(results) == 1:
            single = results[0]
            for key in (
                "track", "ready", "blocking", "unknown", "expression",
                "expression_description", "power_pool_budget", "description_review",
                "draft_description", "description_applied", "next_action", "shelf",
            ):
                if key in single:
                    out[key] = single[key]
        return out

    if not live_ids and pre_rejected_by_id:
        results = [pre_rejected_by_id[aid] for aid in raw_ids]
        return {
            "verdict": "NO-GO",
            "exit_code": 1,
            "count": len(results),
            "shelved_count": 0,
            "shelved_ids": [],
            "results": results,
            "formatted_text": "\n\n".join(r["formatted_text"] for r in results),
        }
    return _alphas.with_session(args, work)
