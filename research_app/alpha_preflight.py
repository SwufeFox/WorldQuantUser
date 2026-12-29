"""Batch IS audit and concurrent pre-submission hard-gate preflight (`alpha audit` & `alpha preflight`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from check_evidence import ADVISORY_CHECK_NAMES, normalize_checks
import machine_lib as ml
import research_paths

from . import book_marginal, description as desc_mod, pnl_snapshot, stats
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
    """Batch-audit alphas for IS metrics, 5/10/20 bps net Sharpe, and expected FAIL gates.

    Never queries PROD or Power Pool correlation endpoints. Separates real
    submission FAIL gates from informational High-Turnover Theme (``HT_*``) checks.
    """
    from . import alphas as _alphas

    ids = parse_id_list(args.alpha_id)
    if not ids:
        raise CliError("USAGE", "at least one alpha id is required",
                       "pass one or more alpha ids to `alpha audit`")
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
) -> dict:
    """Run concurrent `alpha get` + `alpha check` + `alpha self-corr` + Book-Marginal preflight."""
    nogo: list[dict] = []
    undecided: list[dict] = []
    passed: list[dict] = []
    info: list[dict] = []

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
    live_err = str(chk_exc) if chk_exc is not None else None
    if chk_exc is None and isinstance(chk_res, dict):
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
        detail = f"result={res} value={c.get('value')} limit={c.get('limit')}"
        if name == "PROD_CORRELATION" and isinstance(c.get("value"), (int, float)):
            live_prod_val = float(c["value"])
        if (name.startswith("HT_") and not enforce_ht) or (name in _PREFLIGHT_INFO_BADGE_WARNINGS and res != "FAIL"):
            info.append({"name": name, "source": "alpha_check", "detail": detail})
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
        if res == "FAIL":
            nogo.append({"name": name, "source": "alpha_check", "detail": detail})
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
    for item in nogo:
        lines.append(f"  NO-GO  {item['name']:32s} [{item['source']}] {item['detail']}")
    for item in undecided:
        lines.append(f"  未定   {item['name']:32s} [{item['source']}] {item['detail']}")
    for item in info:
        lines.append(f"  信息   {item['name']:32s} [{item['source']}] {item['detail']}")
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
        "metrics": {
            "sharpe": sh,
            "fitness": is_blk.get("fitness"),
            "turnover": is_blk.get("turnover"),
            "margin": is_blk.get("margin"),
            "ic_sharpe": ic_sh,
            "ic_retention": round(ic_ret, 4) if ic_ret is not None else None,
            "operator_count": op_count,
        },
        "pyramid": {
            "effective": pyr_eff,
            "matched": matched_pyramids,
            "official_status": bm["pyramid_status"],
            "eff_mult": bm["eff_mult"],
        },
        "description_ready": desc_ready,
        "description_problems": desc_problems,
        "book_marginal": bm,
        "nogo": nogo,
        "undecided": undecided,
        "info": info,
        "passed_count": len(passed),
        "formatted_text": "\n".join(lines),
    }


def cmd_alpha_preflight(args, _sink):
    """Run concurrent pre-submit hard gate (`alpha get` + `check` + `self-corr` + `delta_v_book` + `1pyr`)."""
    from . import alphas as _alphas

    raw_ids = parse_id_list(getattr(args, "alpha_id", None) or [])
    if not raw_ids:
        raise CliError("USAGE", "at least one alpha ID is required", "pass `alpha preflight <ALPHA_ID>`")
    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    bm_ctx = book_marginal.load_book_context(rdir)
    enforce_ht = bool(getattr(args, "high_turnover", False))
    req_clust = bool(getattr(args, "require_cluster", False))
    req_1pyr = bool(getattr(args, "require_1pyr", False))
    req_desc = bool(getattr(args, "require_description", False))
    max_wait = float(getattr(args, "max_wait", 180.0) or 180.0)

    def work(session):
        results = [
            _alphas._preflight_one_alpha(
                session,
                aid,
                research_dir=rdir,
                bm_ctx=bm_ctx,
                enforce_ht=enforce_ht,
                require_cluster=req_clust,
                require_1pyr=req_1pyr,
                require_description=req_desc,
                max_wait=max_wait,
            )
            for aid in raw_ids
        ]
        overall_code = 1 if any(r["exit_code"] == 1 for r in results) else (
            2 if any(r["exit_code"] == 2 for r in results) else 0
        )
        overall_verdict = {0: "GO", 1: "NO-GO", 2: "BLOCKED"}[overall_code]
        return {
            "verdict": overall_verdict,
            "exit_code": overall_code,
            "count": len(results),
            "results": results,
            "formatted_text": "\n\n".join(r["formatted_text"] for r in results),
        }

    return _alphas.with_session(args, work)
