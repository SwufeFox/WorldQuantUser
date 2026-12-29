"""SuperAlpha (type=SUPER) discovery, simulation, dual IS/OS activation, and audit commands."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import time
from datetime import datetime, UTC
from pathlib import Path

import numpy as np

import cache_store
import correlation
import machine_lib as ml
import pnl_panel
import registry_index
import research_paths
import workspace_db
from check_evidence import normalize_checks

from . import book_marginal, consultant_scope, crowd_proxy, local_corr, pnl_snapshot, stats, wave_lineage
from .runtime import CliError, TERMINAL_SIM_STATUSES, note, parse_retry_after, poll_simulation_location, with_session
from .sim_settings import normalize_brain_sim_settings

BRAIN_API_BASE = "https://api.worldquantbrain.com"
VALID_SELECTION_HANDLING = ("POSITIVE", "NON_ZERO", "NON_NAN")
VALID_COMPONENT_ACTIVATION = ("IS", "OS")
VALID_MAX_TRADE = ("OFF", "ON")
MIN_SELECTION_LIMIT = 10
MAX_SELECTION_LIMIT = 1000

DEFAULT_SUPER_SETTINGS = {
    "instrumentType": "EQUITY",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "decay": 0,
    "neutralization": "SUBINDUSTRY",
    "truncation": 0.08,
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "OFF",
    "selectionLimit": 100,
    "selectionHandling": "POSITIVE",
    "componentActivation": "IS",
    "maxTrade": "OFF",
    "language": "FASTEXPR",
    "visualization": False,
    "testPeriod": "P0Y0M",
}

DEFAULT_UNIVERSE_BY_REGION = {
    "USA": "TOP3000",
    "EUR": "TOP2500",
    "GLB": "MINVOL1M",
    "ASI": "MINVOL1M",
    "CHN": "TOP2000U",
}

DEFAULT_NEUT_BY_REGION = {
    "USA": "SUBINDUSTRY",
    "EUR": "STATISTICAL",
    "GLB": "COUNTRY",
    "ASI": "COUNTRY",
    "CHN": "STATISTICAL",
}


def build_super_payload(selection: str, combo: str, settings: dict | None = None) -> dict:
    """Validate and construct a canonical BRAIN POST /simulations payload for type=SUPER."""
    sel = str(selection or "").strip()
    cmb = str(combo or "").strip()
    if not sel:
        raise CliError("INVALID_INPUT", "selection expression cannot be empty",
                       "pass --selection or include 'selection' in each spec arm")
    if not cmb:
        raise CliError("INVALID_INPUT", "combo expression cannot be empty",
                       "pass --combo or include 'combo' in each spec arm")

    merged = normalize_brain_sim_settings(
        DEFAULT_SUPER_SETTINGS,
        settings,
        extra_upper_keys=("selectionHandling", "componentActivation"),
    )

    try:
        sel_limit = int(merged.get("selectionLimit", 100))
    except (TypeError, ValueError) as exc:
        raise CliError("INVALID_INPUT", f"invalid selectionLimit: {merged.get('selectionLimit')}",
                       f"selectionLimit must be an integer between {MIN_SELECTION_LIMIT} and {MAX_SELECTION_LIMIT}") from exc
    if not (MIN_SELECTION_LIMIT <= sel_limit <= MAX_SELECTION_LIMIT):
        raise CliError(
            "INVALID_INPUT",
            f"selectionLimit={sel_limit} out of range [{MIN_SELECTION_LIMIT}, {MAX_SELECTION_LIMIT}]",
            f"set --selection-limit between {MIN_SELECTION_LIMIT} and {MAX_SELECTION_LIMIT}",
        )
    merged["selectionLimit"] = sel_limit

    if merged["selectionHandling"] not in VALID_SELECTION_HANDLING:
        raise CliError(
            "INVALID_INPUT",
            f"invalid selectionHandling={merged['selectionHandling']!r}",
            f"choose one of {', '.join(VALID_SELECTION_HANDLING)}",
        )
    if merged["componentActivation"] not in VALID_COMPONENT_ACTIVATION:
        raise CliError(
            "INVALID_INPUT",
            f"invalid componentActivation={merged['componentActivation']!r}",
            f"choose one of {', '.join(VALID_COMPONENT_ACTIVATION)}",
        )
    if merged["maxTrade"] not in VALID_MAX_TRADE:
        raise CliError(
            "INVALID_INPUT",
            f"invalid maxTrade={merged['maxTrade']!r}",
            f"choose one of {', '.join(VALID_MAX_TRADE)}",
        )

    return {
        "type": "SUPER",
        "selection": sel,
        "combo": cmb,
        "settings": merged,
    }


def summarize_super_alpha(raw: dict) -> dict:
    """Summarize a BRAIN SUPER alpha JSON object into consistent audit metrics."""
    settings = raw.get("settings") or {}
    is_block = raw.get("is") or {}
    sel_block = raw.get("selection") or {}
    cmb_block = raw.get("combo") or {}
    sel_code = sel_block.get("code") if isinstance(sel_block, dict) else sel_block
    cmb_code = cmb_block.get("code") if isinstance(cmb_block, dict) else cmb_block

    raw_checks = is_block.get("checks") or []
    norm_checks = (
        normalize_checks(raw_checks)
        if isinstance(raw_checks, list)
        else (raw_checks if isinstance(raw_checks, dict) else {})
    )
    sub_fails, info_fails = stats.partition_check_fails(norm_checks)
    checks_summary = {}
    for name, info in norm_checks.items():
        if not isinstance(info, dict):
            continue
        val = info.get("value")
        if name == "LOW_2Y_SHARPE":
            checks_summary["2Y"] = val
        elif name == "IS_LADDER_SHARPE":
            checks_summary["LADDER"] = val
        elif name == "LOW_SUB_UNIVERSE_SHARPE":
            checks_summary["SUBU"] = val
        elif name == "CLUSTER_TEST":
            checks_summary["CLUST"] = val
        elif name == "CONCENTRATED_WEIGHT":
            checks_summary["CONCW"] = info.get("result")
        elif name == "PROD_CORRELATION":
            checks_summary["PROD"] = val

    return {
        "alpha_id": raw.get("id"),
        "type": raw.get("type"),
        "status": raw.get("status"),
        "name": raw.get("name"),
        "region": settings.get("region"),
        "universe": settings.get("universe"),
        "delay": settings.get("delay"),
        "decay": settings.get("decay"),
        "neutralization": settings.get("neutralization"),
        "selection_limit": settings.get("selectionLimit"),
        "selection_handling": settings.get("selectionHandling"),
        "component_activation": settings.get("componentActivation"),
        "max_trade": settings.get("maxTrade"),
        **stats.audit_is_metrics(is_block),
        "checks_summary": checks_summary,
        "n_submission_fails": len(sub_fails),
        "submission_expected_fails": sub_fails,
        "informational_fails": info_fails,
        "selection": sel_code,
        "combo": cmb_code,
        "selection_count": sel_block.get("selectionCount") if isinstance(sel_block, dict) else None,
        "date_created": raw.get("dateCreated"),
    }


def super_ledger_path() -> Path:
    """Return the canonical Path to <research_dir>/superalpha-ledger.jsonl."""
    return Path(research_paths.research_dir()) / "superalpha-ledger.jsonl"


def append_super_ledger(record: dict) -> Path:
    """Append one SuperAlpha simulation record to <research_dir>/superalpha-ledger.jsonl."""
    path = super_ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(record)
    entry.setdefault("recorded_at", datetime.now(UTC).isoformat())
    line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
    with cache_store.file_lock(str(path) + ".lock"):
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
    return path


def _post_and_poll_super(session, payload: dict, *, max_wait_seconds: float = 300.0) -> tuple[str | None, dict]:
    """Submit one SUPER simulation to POST /simulations and poll until terminal state."""
    base = BRAIN_API_BASE
    deadline = time.monotonic() + max(10.0, float(max_wait_seconds))

    # Retry transient 429 on POST
    post_resp = None
    for _ in range(8):
        post_resp = session.post(f"{base}/simulations", json=payload, timeout=30)
        if post_resp.status_code == 429:
            wait = parse_retry_after(post_resp.headers.get("Retry-After"), 5.0, (1.0, 15.0))
            if time.monotonic() + wait > deadline:
                raise CliError("RATE_LIMITED", "POST /simulations rate-limited past wait budget",
                               "retry later or increase --max-wait-seconds")
            time.sleep(wait)
            continue
        break

    if post_resp is None or post_resp.status_code not in (200, 201, 202):
        detail = post_resp.text[:400] if post_resp is not None else "no response"
        code = post_resp.status_code if post_resp is not None else None
        raise CliError("SIMULATION_FAILED", f"POST /simulations failed (HTTP {code}): {detail}",
                       "check selection/combo syntax, settings, and daily simulation quota")

    loc = post_resp.headers.get("Location")
    if not loc:
        body = post_resp.json() if post_resp.text else {}
        return body.get("alpha"), body

    _, data = poll_simulation_location(
        session, loc, timeout=30, deadline=deadline, retry_after_429_default=5.0,
        retry_after_429_bounds=(1.0, 15.0), retry_after_200_bounds=(1.0, 15.0),
        fallback_sleep=2.0, catch_exceptions=(), raise_on_non_200=True, sleep_fn=time.sleep,
    )
    status = str(data.get("status") or "").upper()
    if status in TERMINAL_SIM_STATUSES:
        if status in ("COMPLETE", "WARNING"):
            return data.get("alpha"), data
        msg = data.get("message") or json.dumps(data)[:300]
        raise CliError("SIMULATION_FAILED", f"SuperAlpha simulation failed ({status}): {msg}",
                       "check selection/combo syntax and whether your account has eligible component alphas")
    raise CliError("SIMULATION_FAILED", f"SuperAlpha simulation timed out after {max_wait_seconds}s",
                   f"simulation URL: {ml._validated_progress_url(loc)}")


def cmd_super_ops(args, _sink):
    """List official BRAIN SuperAlpha COMBO and SELECTION operators."""
    scope_filter = str(getattr(args, "scope", "ALL") or "ALL").upper()
    search = str(getattr(args, "search", "") or "").strip().lower()
    limit = int(getattr(args, "limit", 120) or 120)
    def _work(sess):
        r = sess.get(f"{BRAIN_API_BASE}/operators", timeout=30)
        if r.status_code != 200:
            raise CliError("SERVICE_ERROR", f"GET /operators failed (HTTP {r.status_code})",
                           "retry after confirming your BRAIN session is authenticated")
        return r.json()

    raw_ops = with_session(args, _work)

    rows = []
    for o in raw_ops:
        scopes = [str(s).upper() for s in (o.get("scope") or [])]
        if scope_filter == "ALL":
            if "COMBO" not in scopes and "SELECTION" not in scopes:
                continue
        elif scope_filter not in scopes:
            continue
        name = str(o.get("name") or "")
        desc = str(o.get("description") or "")
        cat = str(o.get("category") or "")
        if search and (search not in name.lower() and search not in desc.lower() and search not in cat.lower()):
            continue
        rows.append({
            "name": name,
            "category": cat,
            "scope": scopes,
            "definition": o.get("definition"),
            "description": desc[:160],
        })
    rows.sort(key=lambda x: (x["category"], x["name"]))
    return {
        "scope_filter": scope_filter,
        "total_matched": len(rows),
        "operators": rows[:limit] if limit > 0 else [],
    }


def cmd_super_templates(args, _sink):
    """Return battle-tested SuperAlpha Selection + Combo starter templates (offline)."""
    region = str(getattr(args, "region", "USA") or "USA").upper()
    universe = DEFAULT_UNIVERSE_BY_REGION.get(region, "TOP3000")
    neut = DEFAULT_NEUT_BY_REGION.get(region, "SUBINDUSTRY")
    use_own = not bool(getattr(args, "not_own", False))

    own_clause = "own" if use_own else "!own"
    glb_extra = " && neutralization == 'COUNTRY'" if region == "GLB" else ""
    max_trade = "ON" if region == "GLB" else "OFF"

    templates = [
        {
            "name": "equal_weight_dead_filter",
            "description": "Most robust baseline (community consensus): equal-weight active alphas while zeroing dead/flat alphas.",
            "selection": f"{own_clause} && turnover < 0.15{glb_extra}",
            "combo": "stats = generate_stats(alpha); if_else(ts_std_dev(stats.returns, 250) > 0, 1, 0)",
            "settings": {
                "region": region, "universe": universe, "delay": 1, "decay": 0,
                "neutralization": neut, "selectionLimit": 100, "selectionHandling": "POSITIVE",
                "componentActivation": "IS", "maxTrade": max_trade,
            },
        },
        {
            "name": "inverse_vol_risk_parity",
            "description": "Inverse-volatility risk parity with dead-alpha filter; avoids Sharpe-chasing overfitting.",
            "selection": f"{own_clause} && turnover < 0.15 && prod_correlation < 0.65{glb_extra}",
            "combo": "stats = generate_stats(alpha); if_else(ts_std_dev(stats.returns, 250) > 0, 1 / ts_std_dev(stats.returns, 252), 0)",
            "settings": {
                "region": region, "universe": universe, "delay": 1, "decay": 0,
                "neutralization": neut, "selectionLimit": 100, "selectionHandling": "POSITIVE",
                "componentActivation": "IS", "maxTrade": max_trade,
            },
        },
        {
            "name": "combo_a_multi_horizon",
            "description": "Official combo_a ensemble across short/medium/long windows (best on diversified component pools).",
            "selection": f"{own_clause} && (in(classifications, 'POWER_POOL') || in(classifications, 'ATOM') || turnover < 0.12){glb_extra}",
            "combo": "stats = generate_stats(alpha); if_else(ts_std_dev(stats.returns, 250) > 0, scale(combo_a(alpha, mode='algo1', nlength=60)) + scale(combo_a(alpha, mode='algo1', nlength=250)), 0)",
            "settings": {
                "region": region, "universe": universe, "delay": 1, "decay": 0,
                "neutralization": neut, "selectionLimit": 100, "selectionHandling": "POSITIVE",
                "componentActivation": "IS", "maxTrade": max_trade,
            },
        },
    ]
    return {
        "region": region,
        "universe": universe,
        "neutralization": neut,
        "ownership": "own" if use_own else "not_own",
        "workflow_hint": "Run with --dual-activation to compare IS vs OS Component Activation before submission; enable --max-trade ON for GLB MINVOL1M.",
        "templates": templates,
    }


def _load_super_arms(args) -> list[dict]:
    """Load one inline SuperAlpha arm or a batch of arms from --spec JSON."""
    spec_path = getattr(args, "spec", None)
    if spec_path:
        p = Path(spec_path)
        if not p.exists():
            raise CliError("NOT_FOUND", f"spec file not found: {p}", "check --spec path")
        raw = json.loads(p.read_text(encoding="utf-8"))
        base_settings = raw.get("settings") or {}
        arms_raw = raw.get("arms") or []
        if not isinstance(arms_raw, list) or not arms_raw:
            raise CliError("INVALID_INPUT", "spec JSON must contain a non-empty 'arms' list",
                           "each arm requires 'selection' and 'combo'")
        arms = []
        for idx, arm in enumerate(arms_raw):
            st = dict(base_settings)
            st.update(arm.get("settings") or {})
            arms.append({
                "label": str(arm.get("label") or f"sa_{idx}"),
                "selection": arm.get("selection"),
                "combo": arm.get("combo"),
                "settings": st,
            })
        return arms

    region = str(getattr(args, "region", "USA") or "USA").upper()
    universe = getattr(args, "universe", None) or DEFAULT_UNIVERSE_BY_REGION.get(region, "TOP3000")
    neut = getattr(args, "neutralization", None) or DEFAULT_NEUT_BY_REGION.get(region, "SUBINDUSTRY")
    settings = {
        "region": region,
        "universe": universe,
        "delay": getattr(args, "delay", 1),
        "decay": getattr(args, "decay", 0),
        "neutralization": neut,
        "truncation": getattr(args, "truncation", 0.08),
        "selectionLimit": getattr(args, "selection_limit", 100),
        "selectionHandling": getattr(args, "selection_handling", "POSITIVE"),
        "componentActivation": getattr(args, "component_activation", "IS"),
        "maxTrade": getattr(args, "max_trade", "OFF"),
        "testPeriod": getattr(args, "test_period", "P0Y0M"),
    }
    return [{
        "label": str(getattr(args, "label", None) or "sa_0"),
        "selection": getattr(args, "selection", None),
        "combo": getattr(args, "combo", None),
        "settings": settings,
    }]


@contextlib.contextmanager
def _super_sim_lock(research_dir=None):
    """Enforce BRAIN's 1-concurrent SuperAlpha simulation limit across threads and processes."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    rdir.mkdir(parents=True, exist_ok=True)
    lock_path = rdir / ".superalpha-sim.lock"
    with cache_store.file_lock(lock_path, timeout=3600.0):
        yield


def _attach_super_local_corr(sess, summary: dict, *, research_dir=None) -> dict:
    """Force-attach offline local_self + local_prod correlation alongside SuperAlpha PnL."""
    aid = summary.get("alpha_id")
    if not aid:
        return summary
    region = summary.get("region")
    try:
        _, lc = local_corr.fetch_pnl_and_local_corr(
            sess,
            aid,
            region=region,
            research_dir=research_dir,
            max_wait_seconds=20.0,
        )
        if lc is not None:
            summary["local_corr"] = lc
            summary.update(local_corr.compact_summary(lc))
    except Exception:
        pass
    return summary


def cmd_super_simulate(args, _sink):
    """Simulate one or a batch of SuperAlphas, optionally comparing IS vs OS Component Activation."""
    arms = _load_super_arms(args)
    dual = bool(getattr(args, "dual_activation", False))
    dry_run = bool(getattr(args, "dry_run", False))
    max_wait = float(getattr(args, "max_wait_seconds", 300.0) or 300.0)

    jobs = []
    for arm in arms:
        if dual:
            for mode in ("IS", "OS"):
                st = dict(arm["settings"])
                st["componentActivation"] = mode
                payload = build_super_payload(arm["selection"], arm["combo"], st)
                jobs.append({"label": f"{arm['label']}_{mode}", "base_label": arm["label"], "activation": mode, "payload": payload})
        else:
            payload = build_super_payload(arm["selection"], arm["combo"], arm["settings"])
            jobs.append({"label": arm["label"], "base_label": arm["label"], "activation": payload["settings"]["componentActivation"], "payload": payload})

    if dry_run:
        return {
            "dry_run": True,
            "count": len(jobs),
            "dual_activation": dual,
            "jobs": jobs,
        }

    results = []
    registry_items = []
    errors = []
    def _run_jobs(sess):
        base = BRAIN_API_BASE
        for job in jobs:
            note(f"simulating SuperAlpha {job['label']} ({job['payload']['settings']['region']}/{job['payload']['settings']['universe']} activation={job['activation']})")
            try:
                with _super_sim_lock():
                    alpha_id, sim_data = _post_and_poll_super(sess, job["payload"], max_wait_seconds=max_wait)
                if not alpha_id:
                    raise CliError("SIMULATION_FAILED", f"simulation completed without alpha id: {json.dumps(sim_data)[:240]}",
                                   "inspect the simulation in BRAIN UI or superalpha-ledger.jsonl before retrying")
                r_alpha = sess.get(f"{base}/alphas/{alpha_id}", timeout=30)
                if r_alpha.status_code != 200:
                    raise CliError("SERVICE_ERROR", f"GET /alphas/{alpha_id} failed (HTTP {r_alpha.status_code})",
                                   f"fetch alpha {alpha_id} directly once BRAIN API recovers")
                alpha_doc = r_alpha.json()
                summary = summarize_super_alpha(alpha_doc)
                summary["label"] = job["label"]
                summary["base_label"] = job["base_label"]
                summary["simulation_status"] = sim_data.get("status")
                summary["simulation_message"] = sim_data.get("message")
                _attach_super_local_corr(sess, summary)
                append_super_ledger(summary)
                results.append(summary)
                reg_item = wave_lineage.build_registry_item_from_alpha_payload(alpha_doc, label=job["label"])
                if reg_item is not None:
                    registry_items.append(reg_item)
            except CliError as exc:
                errors.append({"label": job["label"], "code": exc.code, "message": exc.message})

    with_session(args, _run_jobs)

    # If dual_activation, build IS vs OS retention comparison
    dual_summary = []
    if dual:
        by_base = {}
        for r in results:
            by_base.setdefault(r["base_label"], {})[r.get("component_activation")] = r
        for bl, pair in by_base.items():
            is_r = pair.get("IS")
            os_r = pair.get("OS")
            is_s = is_r.get("sharpe") if is_r else None
            os_s = os_r.get("sharpe") if os_r else None
            ratio = round(os_s / is_s, 3) if (is_s and os_s is not None and abs(is_s) > 1e-6) else None
            dual_summary.append({
                "label": bl,
                "is_alpha_id": is_r.get("alpha_id") if is_r else None,
                "os_alpha_id": os_r.get("alpha_id") if os_r else None,
                "is_sharpe": is_s,
                "os_sharpe": os_s,
                "os_is_ratio": ratio,
                "is_fails": is_r.get("n_submission_fails") if is_r else None,
                "os_fails": os_r.get("n_submission_fails") if os_r else None,
            })

    spec_name = Path(args.spec).stem if getattr(args, "spec", None) else (getattr(args, "label", None) or "super")
    lineage = None
    if results:
        run_arms = [
            {
                "label": r.get("label") or "sa",
                "expression": f"/* SELECTION */ {r.get('selection') or ''} /* COMBO */ {r.get('combo') or ''}",
                "settings": {"region": r.get("region"), "universe": r.get("universe"), "componentActivation": r.get("component_activation")},
            }
            for r in results
        ]
        run_rows = [
            {
                "label": r.get("label"),
                "alpha_id": r.get("alpha_id"),
                "region": r.get("region"),
                "status": r.get("simulation_status") or "COMPLETE",
                "sharpe": r.get("sharpe"),
                "fitness": r.get("fitness"),
                "nfail": r.get("n_submission_fails"),
            }
            for r in results if r.get("alpha_id")
        ]
        lineage = wave_lineage.record_completed_run(
            track="SUPER",
            name=spec_name,
            arms=run_arms,
            rows=run_rows,
            registry_items=registry_items,
            batch_label=spec_name,
            source="super",
        )

    return {
        "count": len(results),
        "zero_fail_count": sum(1 for r in results if r.get("n_submission_fails") == 0),
        "dual_activation": dual,
        "dual_comparison": dual_summary,
        **({"lineage": lineage} if lineage is not None else {}),
        "results": results,
        "errors": errors,
        "ledger_path": str(super_ledger_path()),
    }


def _parse_id_list(raw_ids) -> list[str]:
    if not raw_ids:
        return []
    if isinstance(raw_ids, (list, tuple)):
        parts = [str(x).strip() for x in raw_ids]
    else:
        parts = [p.strip() for chunk in str(raw_ids).split(",") for p in chunk.split()]
    return list(dict.fromkeys(p for p in parts if p))


def _project_box_simplex(v: np.ndarray, low: float, high: float) -> np.ndarray:
    """Euclidean projection onto `{w in R^m : low <= w_i <= high, sum(w) == 1}` via bisection."""
    m = int(v.shape[0])
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if m == 1:
        return np.ones(1, dtype=np.float64)
    low = max(0.0, min(float(low), 1.0 / m))
    high = min(1.0, max(float(high), 1.0 / m))
    if low * m >= 1.0 - 1e-12 or high * m <= 1.0 + 1e-12:
        return np.full(m, 1.0 / m, dtype=np.float64)
    lo = float(np.min(v) - high)
    hi = float(np.max(v) - low)
    for _ in range(54):
        mid = 0.5 * (lo + hi)
        if float(np.clip(v - mid, low, high).sum()) > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - 0.5 * (lo + hi), low, high)
    s = float(w.sum())
    return (w / s) if s > 0.0 else np.full(m, 1.0 / m, dtype=np.float64)


def _extract_leg_meta(entry: dict | None) -> tuple[float, float | None]:
    """Extract `(turnover_fraction, sharpe)` from a registry record."""
    if not isinstance(entry, dict):
        return 0.20, None
    metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
    train_d = entry.get("train") if isinstance(entry.get("train"), dict) else {}
    is_d = entry.get("is") if isinstance(entry.get("is"), dict) else {}
    raw_to = None
    for cand in (
        entry.get("turnover"),
        metrics.get("turnover"),
        train_d.get("turnover"),
        is_d.get("turnover"),
        entry.get("TO"),
    ):
        if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(float(cand)):
            raw_to = float(cand)
            break
    if raw_to is None:
        to_frac = 0.20
    elif raw_to > 2.5:
        to_frac = raw_to / 100.0
    else:
        to_frac = max(0.0, raw_to)

    raw_sh = None
    for cand in (
        entry.get("sharpe"),
        metrics.get("sharpe"),
        train_d.get("sharpe"),
        is_d.get("sharpe"),
        entry.get("S"),
    ):
        if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(float(cand)):
            raw_sh = float(cand)
            break
    return to_frac, raw_sh


_SELECTION_TAG_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _resolve_selection_tag(tag: str | None, region: str) -> str:
    raw = str(tag or "").strip()
    if not raw or raw.upper() == "AUTO":
        reg_slug = re.sub(r"[^a-z0-9]+", "_", str(region or "usa").strip().lower()).strip("_") or "usa"
        raw = f"sa_opt_{reg_slug}"
    if not _SELECTION_TAG_RE.fullmatch(raw):
        raise CliError(
            "INVALID_INPUT",
            f"invalid SuperAlpha selection tag {raw!r}",
            "use 1..64 characters from [A-Za-z0-9_.-], e.g. sa_opt_usa",
        )
    return raw


def optimize_super_combo(
    candidate_ids: list[str] | None = None,
    *,
    region: str = "USA",
    research_dir=None,
    pnl_dir=None,
    end_day: str | None = None,
    min_days: int = 60,
    min_legs: int = MIN_SELECTION_LIMIT,
    selection_limit: int = 100,
    target_prod: float = 0.65,
    prod_threshold: float = 0.70,
    max_turnover: float = 0.25,
    selection_tag: str | None = None,
) -> dict:
    """Solve projected crowding- and turnover-constrained SuperAlpha combo weights offline (pure NumPy)."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    pdir = Path(pnl_dir) if pnl_dir is not None else (rdir / "pnl")
    reg = str(region or "USA").upper()
    tag_name = _resolve_selection_tag(selection_tag, reg)
    book_bundle = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pdir, min_days=min_days, end_day=end_day)
    book_meta = book_bundle.get("meta") or {}

    reg_path = rdir / "alpha-registry.jsonl"
    c_state = consultant_scope.load_consultant_state(rdir)
    super_id_set = frozenset(c_state.get("super_ids") or ())

    explicit_ids = _parse_id_list(candidate_ids)
    if explicit_ids:
        pool_ids = explicit_ids
    else:
        pool_ids = [
            aid
            for aid, m in sorted(book_meta.items())
            if str((m or {}).get("region") or "").upper() == reg and aid not in super_id_set
        ]

    entries_by_id: dict[str, dict] = {}
    if reg_path.exists() and pool_ids:
        entries_by_id = registry_index.load_latest_entries(
            str(reg_path), alpha_ids=pool_ids, require_alpha_id=True
        )
    if not explicit_ids and entries_by_id:
        filtered = []
        for aid in pool_ids:
            entry = entries_by_id.get(aid) or {}
            extra = entry.get("extra") if isinstance(entry.get("extra"), dict) else {}
            atype = str(
                entry.get("type")
                or extra.get("platform_type")
                or (entry.get("alpha") or {}).get("type")
                or "REGULAR"
            ).upper()
            if atype != "SUPER":
                filtered.append(aid)
        pool_ids = filtered

    if not pool_ids:
        return {
            "region": reg,
            "verdict": "NO_PNL_COVERAGE",
            "candidate_count": 0,
            "active_leg_count": 0,
            "min_legs_required": int(min_legs),
            "target_prod": float(target_prod),
            "max_turnover": float(max_turnover),
            "selected_legs": [],
            "dropped_crowded_legs": [],
        }

    raw_series = pnl_snapshot.load_series_map(pdir, pool_ids, end_day=end_day)
    series_map = {aid: s for aid, s in raw_series.items() if len(s) >= min_days}
    valid_ids = [aid for aid in pool_ids if aid in series_map]
    k = len(valid_ids)
    if k == 0:
        return {
            "region": reg,
            "verdict": "NO_PNL_COVERAGE",
            "candidate_count": len(pool_ids),
            "active_leg_count": 0,
            "min_legs_required": int(min_legs),
            "target_prod": float(target_prod),
            "max_turnover": float(max_turnover),
            "selected_legs": [],
            "dropped_crowded_legs": [],
        }

    panel = pnl_panel.build_book_panel(valid_ids, series_map, compute_standardized=True)
    n_days = len(panel.dates)
    raw_mat = np.asarray(panel.raw, dtype=np.float64)
    v_mat = np.asarray(panel.vol if panel.vol is not None else panel.raw, dtype=np.float64)
    v_means = v_mat.mean(axis=0)
    v_centered = v_mat - v_means[None, :]
    sigma_v = v_centered.T @ v_centered
    ann_scale = math.sqrt(252.0 * max(1, n_days - 1))

    turnovers = np.empty(k, dtype=np.float64)
    reg_sharpes = np.empty(k, dtype=np.float64)
    for idx, aid in enumerate(valid_ids):
        to_f, sh_f = _extract_leg_meta(entries_by_id.get(aid))
        turnovers[idx] = to_f
        reg_sharpes[idx] = sh_f if sh_f is not None else float(panel.sharpes[idx])
    to_excess = np.maximum(0.0, turnovers - float(max_turnover))

    anchor_bundle = local_corr.load_anchor_bundle_cached(
        region=reg, research_dir=rdir, pnl_dir=pdir, min_days=min_days, end_day=end_day
    )
    anchors_meta = (anchor_bundle or {}).get("anchors") or {}
    anchors_series = (anchor_bundle or {}).get("series") or {}
    sph_model = (anchor_bundle or {}).get("model")
    if sph_model is not None and getattr(sph_model, "anchor_ids", None):
        anchor_ids = [aid for aid in sph_model.anchor_ids if aid in anchors_series]
    else:
        anchor_ids = sorted(anchors_series.keys())

    c_av = np.zeros((len(anchor_ids), k), dtype=np.float64)
    anchor_max_prod = np.zeros(len(anchor_ids), dtype=np.float64)
    anchor_min_prod = np.zeros(len(anchor_ids), dtype=np.float64)
    has_min_prod = np.zeros(len(anchor_ids), dtype=bool)
    for m_idx, a_id in enumerate(anchor_ids):
        s_anch = anchors_series[a_id]
        a_vec = np.fromiter((float(s_anch.get(d, 0.0)) for d in panel.dates), dtype=np.float64, count=n_days)
        a_cent = a_vec - float(a_vec.mean())
        a_norm = math.sqrt(float(np.dot(a_cent, a_cent)))
        if a_norm > 1e-12:
            c_av[m_idx, :] = (a_cent / a_norm) @ v_centered
        info = anchors_meta.get(a_id) or {}
        anchor_max_prod[m_idx] = float(info.get("max_prod") or 0.0)
        if info.get("min_prod") is not None:
            anchor_min_prod[m_idx] = float(info["min_prod"])
            has_min_prod[m_idx] = True

    book_ctx = book_marginal.load_book_context(rdir, end_day=end_day)
    book_panel_obj = book_ctx.get("panel")
    b_corr_vec = np.zeros(k, dtype=np.float64)
    if book_panel_obj is not None and getattr(book_panel_obj, "book_ids", None):
        b_map = book_panel_obj.date_to_idx
        b_pv = np.fromiter(
            (float(book_panel_obj.port_vol[b_map[d]]) if d in b_map else 0.0 for d in panel.dates),
            dtype=np.float64,
            count=n_days,
        )
        b_cent = b_pv - float(b_pv.mean())
        b_norm = math.sqrt(float(np.dot(b_cent, b_cent)))
        if b_norm > 1e-12:
            b_corr_vec = (b_cent / b_norm) @ v_centered

    # Per-leg crowding estimate for diagnostic reporting & smart initialization
    leg_prod_est = np.zeros(k, dtype=np.float64)
    for j in range(k):
        v_norm_j = math.sqrt(max(float(sigma_v[j, j]), 1e-18))
        if len(anchor_ids) and v_norm_j > 1e-12:
            rj = np.clip(c_av[:, j] / v_norm_j, -1.0, 1.0)
            pos_proj = np.maximum(0.0, rj) * anchor_max_prod
            neg_proj = np.where(has_min_prod, np.maximum(0.0, -rj) * np.abs(anchor_min_prod), 0.0)
            leg_prod_est[j] = float(np.max(np.maximum(pos_proj, neg_proj)))

    min_active = min(k, max(1, int(min_legs)))
    sel_cap = max(min_active, min(k, int(selection_limit or 100)))
    upper_cap = 1.0 if k == 1 else min(1.0, max(1.0 / min_active, 1.8 / max(min_active, 2)))

    def _eval_and_grad(w: np.ndarray, lam_prod: float, prod_offset: float) -> tuple[float, np.ndarray, float]:
        quad = float(w @ (sigma_v @ w))
        c_norm = math.sqrt(max(quad, 1e-16))
        sig_w = sigma_v @ w
        grad_norm = sig_w / c_norm

        mu_w = float(v_means @ w)
        sharpe = ann_scale * mu_w / c_norm
        grad_sharpe = ann_scale * (v_means / c_norm - (mu_w / (c_norm**2)) * grad_norm)

        # Book orthogonality term (-0.30 * rho_book)
        rho_book = float(b_corr_vec @ w) / c_norm
        grad_rho_book = b_corr_vec / c_norm - (rho_book / c_norm) * grad_norm

        # Smooth log-sum-exp directional anchor crowding upper proxy
        crowd_proxy_val = 0.0
        grad_crowd = np.zeros(k, dtype=np.float64)
        if len(anchor_ids):
            r_vec = np.clip((c_av @ w) / c_norm, -0.999999, 0.999999)
            # Directional projection + high-anchor spread buffer
            spread_buf = 0.22 * np.sqrt(np.maximum(0.0, 1.0 - anchor_max_prod**2))
            dir_scores = anchor_max_prod * r_vec + spread_buf * np.maximum(0.0, r_vec)
            ds_dr = anchor_max_prod + spread_buf * (r_vec > 0.0).astype(np.float64)
            if np.any(has_min_prod):
                neg_scores = (-anchor_min_prod) * (-r_vec)
                use_neg = has_min_prod & (neg_scores > dir_scores)
                dir_scores = np.where(use_neg, neg_scores, dir_scores)
                ds_dr = np.where(use_neg, anchor_min_prod, ds_dr)
            tau = 0.04
            m_max = float(np.max(dir_scores))
            exps = np.exp((dir_scores - m_max) / tau)
            sum_exps = float(np.sum(exps))
            soft_weights = exps / max(sum_exps, 1e-18)
            crowd_proxy_val = m_max + tau * math.log(max(sum_exps, 1e-18)) + prod_offset
            # d(crowd)/dw = sum_m soft_m * ds_dr_m * d(r_m)/dw
            coeff_r = soft_weights * ds_dr
            grad_crowd = (coeff_r @ c_av) / c_norm - (float(coeff_r @ r_vec) / c_norm) * grad_norm

        over_prod = max(0.0, crowd_proxy_val - float(target_prod))
        pen_prod = lam_prod * (over_prod**2)
        grad_pen_prod = (2.0 * lam_prod * over_prod) * grad_crowd if over_prod > 0.0 else np.zeros(k, dtype=np.float64)

        lam_to = 3.0
        pen_to = lam_to * float(to_excess @ w) + 0.45 * float(turnovers @ w)
        grad_pen_to = lam_to * to_excess + 0.45 * turnovers

        lam_hhi = 0.65
        pen_hhi = lam_hhi * float(np.dot(w, w))
        grad_pen_hhi = (2.0 * lam_hhi) * w

        obj = sharpe - 0.30 * rho_book - pen_prod - pen_to - pen_hhi
        grad = grad_sharpe - 0.30 * grad_rho_book - grad_pen_prod - grad_pen_to - grad_pen_hhi
        return obj, grad, crowd_proxy_val

    def _triangulate_weights(w: np.ndarray) -> dict | None:
        c_vec = v_mat @ w
        c_series = {d: float(val) for d, val in zip(panel.dates, c_vec)}
        return crowd_proxy.triangulate_series(
            None, c_series, anchor_bundle, min_overlap=min_days, prod_threshold=prod_threshold
        )

    # Smart warm start favoring positive Sharpe & lower single-leg crowding
    init_score = np.clip(panel.sharpes, -1.0, 4.0) - 2.5 * leg_prod_est - 1.5 * to_excess
    w = _project_box_simplex(0.15 * init_score + (1.0 / k), 0.0, upper_cap)

    lam_prod = 18.0
    prod_offset = 0.0
    for _outer in range(3):
        step = 0.08
        best_obj = -1e18
        best_w = w.copy()
        for it in range(85):
            obj, grad, smooth_p = _eval_and_grad(w, lam_prod, prod_offset)
            if obj > best_obj:
                best_obj = obj
                best_w = w.copy()
            lr = step / math.sqrt(1.0 + 0.08 * it)
            w_next = _project_box_simplex(w + lr * grad, 0.0, upper_cap)
            if float(np.max(np.abs(w_next - w))) < 1e-7:
                w = w_next
                break
            w = w_next
        w = best_w
        tri = _triangulate_weights(w)
        if tri is not None and tri.get("prod_coverage_status") != "VIRGIN_UNEXPLORED":
            tri_upper = max(
                float(tri["triangulated_prod"]) if isinstance(tri.get("triangulated_prod"), (int, float)) else 0.0,
                float(tri["pred_high_90"]) if isinstance(tri.get("pred_high_90"), (int, float)) else 0.0,
            )
            _, _, smooth_now = _eval_and_grad(w, lam_prod, 0.0)
            # Calibrate offset between smooth directional proxy and SphericalProdModel upper interval
            prod_offset = max(0.0, tri_upper - smooth_now)
            if tri_upper > float(target_prod) + 0.005:
                lam_prod *= 3.5
                continue
        break

    # Enforce SuperAlpha active leg cardinality: min_active <= |S| <= sel_cap
    w_floor = 0.0 if min_active <= 1 else min(0.025, 0.5 / min_active)
    active_mask = w >= max(w_floor, 1e-4)
    active_count = int(np.sum(active_mask))
    if active_count < min_active or active_count > sel_cap:
        _, grad_final, _ = _eval_and_grad(w, lam_prod, prod_offset)
        rank_key = w + 1e-3 * grad_final - 1e-2 * leg_prod_est
        order = np.argsort(-rank_key, kind="stable")
        target_card = min(max(active_count, min_active), sel_cap)
        support = order[:target_card]
    else:
        support = np.flatnonzero(active_mask)

    m_sup = int(support.shape[0])
    floor_sup = 0.0 if m_sup <= 1 else min(0.02, 0.5 / m_sup)
    cap_sup = 1.0 if m_sup <= 1 else max(upper_cap, 1.0 / m_sup)
    w_sub = _project_box_simplex(w[support], floor_sup, cap_sup)
    for it in range(55):
        w_full = np.zeros(k, dtype=np.float64)
        w_full[support] = w_sub
        _, grad_full, _ = _eval_and_grad(w_full, lam_prod, prod_offset)
        lr = 0.04 / math.sqrt(1.0 + 0.1 * it)
        w_sub_next = _project_box_simplex(w_sub + lr * grad_full[support], floor_sup, cap_sup)
        if float(np.max(np.abs(w_sub_next - w_sub))) < 1e-7:
            w_sub = w_sub_next
            break
        w_sub = w_sub_next

    w_opt = np.zeros(k, dtype=np.float64)
    w_opt[support] = w_sub

    def _summarize_combo(weights: np.ndarray, *, mat: np.ndarray = v_mat) -> dict:
        c_vec = mat @ weights
        _, _, c_sharpe = pnl_panel.series_sample_stats(c_vec)
        c_series = {d: float(val) for d, val in zip(panel.dates, c_vec)}
        tri_res = crowd_proxy.triangulate_series(
            None, c_series, anchor_bundle, min_overlap=min_days, prod_threshold=prod_threshold
        ) or {}
        bm_delta = book_marginal._compute_panel_delta(
            c_series, book_panel_obj, end_day=end_day, min_overlap=min(min_days, 120)
        )
        hhi = float(np.dot(weights, weights))
        return {
            "combo_sharpe": round(float(c_sharpe), 4),
            "expected_turnover": round(float(turnovers @ weights), 4),
            "triangulated_prod": tri_res.get("triangulated_prod"),
            "pred_high_90": tri_res.get("pred_high_90"),
            "exact_upper": tri_res.get("exact_upper"),
            "max_projected_prod": tri_res.get("max_projected_prod"),
            "prod_risk_tier": tri_res.get("prod_risk_tier"),
            "prod_coverage_status": tri_res.get("prod_coverage_status"),
            "delta_s_vol": bm_delta.get("delta_s_vol"),
            "rho_book_vol": bm_delta.get("rho_book_vol"),
            "hhi": round(hhi, 5),
            "effective_n": round(1.0 / hhi, 2) if hhi > 0 else 0.0,
        }

    opt_metrics = _summarize_combo(w_opt, mat=v_mat)
    ew_weights = np.full(k, 1.0 / k, dtype=np.float64)
    ew_metrics = _summarize_combo(ew_weights, mat=v_mat)

    sub_uniform = np.zeros(k, dtype=np.float64)
    sub_uniform[support] = 1.0 / max(1, m_sup)
    subset_ew_metrics = _summarize_combo(sub_uniform, mat=raw_mat)
    subset_iv_metrics = _summarize_combo(sub_uniform, mat=v_mat)

    selected_legs = []
    dropped_legs = []
    for idx in np.argsort(-w_opt, kind="stable"):
        wt = float(w_opt[idx])
        item = {
            "alpha_id": valid_ids[idx],
            "weight": round(wt, 5),
            "sharpe": round(float(reg_sharpes[idx]), 3),
            "turnover": round(float(turnovers[idx]), 4),
            "local_prod_est": round(float(leg_prod_est[idx]), 4),
        }
        if wt > 1e-5:
            selected_legs.append(item)
        else:
            dropped_legs.append(item)

    opt_tp = opt_metrics.get("triangulated_prod")
    opt_hi = opt_metrics.get("pred_high_90")
    ew_tp = ew_metrics.get("triangulated_prod")
    ew_hi = ew_metrics.get("pred_high_90")
    upper_est = opt_hi if isinstance(opt_hi, (int, float)) else opt_tp
    if k < int(min_legs):
        verdict = "BLOCKED_MIN_COMPONENTS"
    elif (
        isinstance(opt_tp, (int, float))
        and opt_tp > float(target_prod)
        and opt_metrics.get("prod_coverage_status") != "VIRGIN_UNEXPLORED"
    ):
        verdict = "CROWDING_ABOVE_TARGET"
    else:
        verdict = "READY_OPTIMIZED"

    to_cap_str = f"{max(0.10, min(0.80, float(max_turnover) + 0.10)):.2f}"
    prod_cap_str = f"{min(0.70, float(target_prod) + 0.05):.2f}"
    return {
        "region": reg,
        "verdict": verdict,
        "candidate_count": k,
        "active_leg_count": len(selected_legs),
        "min_legs_required": int(min_legs),
        "target_prod": float(target_prod),
        "max_turnover": float(max_turnover),
        "upper_prod_bound_used": upper_est,
        "optimized_metrics": opt_metrics,
        "selected_subset_equal_weight": subset_ew_metrics,
        "selected_subset_inverse_vol": subset_iv_metrics,
        "equal_weight_baseline": ew_metrics,
        "crowding_reduction": {
            "delta_triangulated_prod": (
                round(float(opt_tp) - float(ew_tp), 4)
                if isinstance(opt_tp, (int, float)) and isinstance(ew_tp, (int, float))
                else None
            ),
            "delta_pred_high_90": (
                round(float(opt_hi) - float(ew_hi), 4)
                if isinstance(opt_hi, (int, float)) and isinstance(ew_hi, (int, float))
                else None
            ),
            "delta_turnover": round(
                float(opt_metrics["expected_turnover"]) - float(ew_metrics["expected_turnover"]), 4
            ),
        },
        "selected_legs": selected_legs,
        "dropped_crowded_legs": dropped_legs,
        "recommended_superalpha": {
            "selected_ids": [row["alpha_id"] for row in selected_legs],
            "selection_limit": len(selected_legs),
            "selection_tag": tag_name,
            "selection": f'own && in(tag, "{tag_name}")',
            "fallback_filter_selection": (
                f"own && (prod_correlation < {prod_cap_str}) && (turnover < {to_cap_str}) && (sharpe > 1.0)"
            ),
            "combo": "combo_a(alpha, nlength = 252, mode = 'algo1')",
            "apply_tag_command": f"wq super selection --region {reg} --optimize --apply-tag {tag_name}",
        },
    }


def apply_super_selection_tag(
    session,
    *,
    selected_ids: list[str],
    region: str = "USA",
    tag: str | None = None,
    candidate_ids: list[str] | None = None,
    research_dir=None,
) -> dict:
    """Deterministically sync a SuperAlpha selection tag onto BRAIN for `selected_ids` and strip stale regional tags."""
    reg = str(region or "USA").upper()
    tag_name = _resolve_selection_tag(tag, reg)
    sel_list = _parse_id_list(selected_ids)
    if not sel_list:
        raise CliError(
            "INVALID_INPUT",
            f"cannot apply tag {tag_name!r}: selected_ids is empty",
            "ensure candidate Regular Alphas have >= min_days of cached daily PnL before applying selection tags",
        )
    sel_set = set(sel_list)
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    log_path = rdir / "metadata-log.jsonl"

    # Discover any regional alphas currently carrying `tag_name` so evicted legs lose the stale tag.
    stale_ids: list[str] = []
    seen_stale: set[str] = set()
    offset = 0
    while True:
        resp = session.get(
            f"{BRAIN_API_BASE}/users/self/alphas",
            params={"tag": tag_name, "settings.region": reg, "limit": 100, "offset": offset},
            timeout=30,
        )
        if resp.status_code != 200:
            break
        body = resp.json() or {}
        rows = body.get("results") or []
        for row in rows:
            aid = str(row.get("id") or "").strip()
            if aid and aid not in sel_set and aid not in seen_stale:
                seen_stale.add(aid)
                stale_ids.append(aid)
        total = int(body.get("count") or 0)
        offset += len(rows)
        if not rows or offset >= total:
            break

    for aid in _parse_id_list(candidate_ids):
        if aid not in sel_set and aid not in seen_stale:
            seen_stale.add(aid)
            stale_ids.append(aid)

    def _fetch_tags(aid: str) -> list[str]:
        r = session.get(f"{BRAIN_API_BASE}/alphas/{aid}", timeout=30)
        if r.status_code != 200:
            raise RuntimeError(f"GET /alphas/{aid} failed (HTTP {r.status_code}): {r.text[:160]}")
        raw_tags = (r.json() or {}).get("tags") or []
        return [str(t).strip() for t in raw_tags if str(t).strip()]

    untagged_stale: list[str] = []
    tagged: list[str] = []
    already_tagged: list[str] = []
    errors: list[dict] = []

    for aid in stale_ids:
        try:
            cur_tags = _fetch_tags(aid)
            if tag_name not in cur_tags:
                continue
            new_tags = [t for t in cur_tags if t != tag_name]
            ml.set_alpha_metadata(session, aid, tags=new_tags)
            untagged_stale.append(aid)
            workspace_db.append_metadata_log(
                log_path,
                {
                    "at": datetime.now(UTC).isoformat(),
                    "alpha_id": aid,
                    "changed": {"tags": new_tags},
                    "source": "super selection --apply-tag",
                },
            )
        except Exception as exc:
            errors.append({"alpha_id": aid, "action": "untag_stale", "error": str(exc)})

    for aid in sel_list:
        try:
            cur_tags = _fetch_tags(aid)
            if tag_name in cur_tags:
                already_tagged.append(aid)
                continue
            new_tags = [*cur_tags, tag_name]
            ml.set_alpha_metadata(session, aid, tags=new_tags)
            tagged.append(aid)
            workspace_db.append_metadata_log(
                log_path,
                {
                    "at": datetime.now(UTC).isoformat(),
                    "alpha_id": aid,
                    "changed": {"tags": new_tags},
                    "source": "super selection --apply-tag",
                },
            )
        except Exception as exc:
            errors.append({"alpha_id": aid, "action": "tag_selected", "error": str(exc)})

    return {
        "tag": tag_name,
        "region": reg,
        "selection": f'own && in(tag, "{tag_name}")',
        "selected_count": len(sel_list),
        "tagged": tagged,
        "already_tagged": already_tagged,
        "untagged_stale": untagged_stale,
        "errors": errors,
    }


def cmd_super_selection(args, _sink):
    """Search the platform Alpha pool that SuperAlpha selection draws from (with optional crowding-constrained optimization)."""
    raw_apply_tag = getattr(args, "apply_tag", None)
    do_opt = bool(getattr(args, "optimize", False)) or (raw_apply_tag is not None)
    offline = bool(getattr(args, "offline", False))
    if raw_apply_tag is not None and offline:
        raise CliError(
            "INVALID_INPUT",
            "--apply-tag requires an online BRAIN session to PATCH alpha tags",
            "omit --offline when passing --apply-tag, or run offline first and apply tags online",
        )
    explicit_ids = _parse_id_list(getattr(args, "ids", None))
    reg = str(getattr(args, "region", None) or "USA").upper()
    min_days = int(getattr(args, "min_days", 60) or 60)
    target_prod = float(getattr(args, "target_prod", 0.65) or 0.65)
    max_to = float(getattr(args, "max_turnover", 0.25) or 0.25)
    sel_lim = int(getattr(args, "selection_limit", None) or 100)
    resolved_tag = _resolve_selection_tag(raw_apply_tag, reg) if raw_apply_tag is not None else None

    if offline or explicit_ids:
        opt = optimize_super_combo(
            explicit_ids or None,
            region=reg,
            min_days=min_days,
            selection_limit=sel_lim,
            target_prod=target_prod,
            max_turnover=max_to,
            selection_tag=resolved_tag,
        )
        out = {
            "offline": raw_apply_tag is None,
            "total_count": opt["candidate_count"],
            "alphas": [{"id": row["alpha_id"], "weight": row["weight"]} for row in opt["selected_legs"]],
            "optimization": opt,
        }
        if resolved_tag is not None:
            sel_ids = [row["alpha_id"] for row in opt["selected_legs"]]
            out["tag_sync"] = with_session(
                args,
                lambda sess: apply_super_selection_tag(
                    sess,
                    selected_ids=sel_ids,
                    region=reg,
                    tag=resolved_tag,
                    candidate_ids=explicit_ids or None,
                ),
            )
        return out

    limit = min(int(getattr(args, "limit", 50) or 50), 100)
    params = {"limit": limit, "offset": 0}
    if getattr(args, "selection", None):
        params["selection"] = args.selection
    for param_key, arg_name in (("settings.region", "region"), ("settings.delay", "delay")):
        value = getattr(args, arg_name, None)
        if value not in (None, ""):
            params[param_key] = value
    if getattr(args, "selection_limit", None):
        params["selectionLimit"] = int(args.selection_limit)
    if getattr(args, "selection_handling", None):
        params["selectionHandling"] = str(args.selection_handling).upper()

    def _search_and_tag_work(sess):
        r = sess.get(f"{BRAIN_API_BASE}/simulations/super-selection", params=params, timeout=60)
        if r.status_code != 200:
            raise CliError("SERVICE_ERROR",
                           f"GET /simulations/super-selection failed (HTTP {r.status_code}): {r.text[:240]}",
                           "retry after checking BRAIN API availability and authentication")
        payload = r.json()
        rows = payload.get("results") or []
        alphas = [{key: row.get(key) for key in ("id", "type", "status", "dateCreated") if key in row}
                  for row in rows]
        res = {"total_count": payload.get("count", len(alphas)), "params": params, "alphas": alphas}
        if do_opt:
            cand_ids = [a["id"] for a in alphas if a.get("id")]
            opt = optimize_super_combo(
                cand_ids,
                region=reg,
                min_days=min_days,
                selection_limit=sel_lim,
                target_prod=target_prod,
                max_turnover=max_to,
                selection_tag=resolved_tag,
            )
            res["optimization"] = opt
            if resolved_tag is not None:
                sel_ids = [row["alpha_id"] for row in opt["selected_legs"]]
                res["tag_sync"] = apply_super_selection_tag(
                    sess,
                    selected_ids=sel_ids,
                    region=reg,
                    tag=resolved_tag,
                    candidate_ids=cand_ids,
                )
        return res

    return with_session(args, _search_and_tag_work)


def cmd_super_list(args, _sink):
    """List SuperAlphas (type=SUPER) on the account."""
    limit = int(getattr(args, "limit", 50) or 50)
    status = getattr(args, "status", None)
    region = getattr(args, "region", None)
    params = {"type": "SUPER", "limit": min(limit, 100), "offset": 0, "order": "-dateCreated"}
    if status:
        params["status"] = str(status).upper()
    if region:
        params["settings.region"] = str(region).upper()

    def _list_work(sess):
        r = sess.get(f"{BRAIN_API_BASE}/users/self/alphas", params=params, timeout=30)
        if r.status_code != 200:
            raise CliError("SERVICE_ERROR", f"GET /users/self/alphas?type=SUPER failed (HTTP {r.status_code}): {r.text[:240]}",
                           "retry after checking BRAIN API availability and authentication")
        return r.json()

    payload = with_session(args, _list_work)

    alphas = [summarize_super_alpha(item) for item in (payload.get("results") or [])[:limit]]
    return {
        "total_count": payload.get("count", len(alphas)),
        "returned": len(alphas),
        "alphas": alphas,
    }


def cmd_super_audit(args, _sink):
    """Batch-audit one or more SuperAlpha IDs (with optional live PROD and Self-Corr checks)."""
    alpha_ids = list(getattr(args, "alpha_id", None) or [])
    if not alpha_ids:
        raise CliError("INVALID_INPUT", "provide at least one SuperAlpha ID",
                       "example: research_cli.py super audit ALPHA_ID")
    check_prod = bool(getattr(args, "prod_corr", False))
    check_self = bool(getattr(args, "self_corr", False))

    alphas = []
    errors = []
    def _audit_work(sess):
        base = BRAIN_API_BASE
        for aid in alpha_ids:
            r = sess.get(f"{base}/alphas/{aid}", timeout=30)
            if r.status_code != 200:
                errors.append({"alpha_id": aid, "http_status": r.status_code, "message": r.text[:200]})
                continue
            row = summarize_super_alpha(r.json())
            _attach_super_local_corr(sess, row)
            if check_prod:
                rp = sess.get(f"{base}/alphas/{aid}/correlations/prod", timeout=30)
                if rp.status_code == 200 and rp.text:
                    pd_json = rp.json()
                    row["live_prod_max"] = pd_json.get("max")
                    row["live_prod_min"] = pd_json.get("min")
                    if pd_json.get("max") is not None:
                        try:
                            crowd_proxy.record_prod_capture(
                                aid, pd_json, region=row.get("region"),
                                note="auto-recorded from super audit",
                            )
                        except Exception:
                            pass
            if check_self:
                rs = sess.get(f"{base}/alphas/{aid}/correlations/self", timeout=30)
                if rs.status_code == 200 and rs.text:
                    sd_json = rs.json()
                    row["live_self_max"] = sd_json.get("max")
            alphas.append(row)

    with_session(args, _audit_work)

    return {
        "count": len(alphas),
        "zero_fail_count": sum(1 for a in alphas if a.get("n_submission_fails") == 0),
        "alphas": alphas,
        "errors": errors,
    }


def _synthesize_pool_series(series_map: dict[str, dict[str, float]], *, inv_vol: bool = False) -> dict[str, float]:
    """Build equal-weight or inverse-volatility synthetic composite daily PnL from component series."""
    if not series_map:
        return {}
    weights: dict[str, float] = {}
    for aid, s in series_map.items():
        vals = list(s.values())
        if len(vals) < 2:
            continue
        if inv_vol:
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
            std = math.sqrt(var) if var > 0 else 0.0
            weights[aid] = (1.0 / std) if std > 1e-12 else 0.0
        else:
            weights[aid] = 1.0
    if not any(w > 0 for w in weights.values()):
        return {}
    by_day: dict[str, list[tuple[float, float]]] = {}
    for aid, s in series_map.items():
        w = weights.get(aid, 0.0)
        if w <= 0:
            continue
        for day, val in s.items():
            if isinstance(val, (int, float)) and math.isfinite(val):
                by_day.setdefault(day, []).append((w, float(val)))
    out: dict[str, float] = {}
    for day in sorted(by_day):
        items = by_day[day]
        wsum = sum(w for w, _ in items)
        if wsum > 0:
            out[day] = sum(w * v for w, v in items) / wsum
    return out


def assess_super_readiness(
    regions: list[str],
    *,
    research_dir=None,
    pnl_dir=None,
    min_days: int = 60,
    prod_threshold: float = 0.70,
    optimize: bool = False,
    target_prod: float = 0.65,
    max_turnover: float = 0.25,
) -> dict:
    """Zero-quota offline SuperAlpha readiness & pool-crowding forecast per region."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    pdir = Path(pnl_dir) if pnl_dir is not None else (rdir / "pnl")
    book_bundle = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pdir, min_days=min_days)
    book_meta = book_bundle.get("meta") or {}
    book_series = book_bundle.get("series") or {}

    reg_path = rdir / "alpha-registry.jsonl"
    c_state = consultant_scope.load_consultant_state(rdir)
    super_id_set = frozenset(c_state.get("super_ids") or ())
    type_by_id: dict[str, str] = {}
    book_ids = list(book_meta.keys())
    if reg_path.exists() and book_ids:
        entries = registry_index.load_latest_entries(
            str(reg_path), alpha_ids=book_ids, require_alpha_id=True
        ).values()
        for entry in entries:
            aid = entry.get("alpha_id")
            if aid:
                extra = entry.get("extra") if isinstance(entry.get("extra"), dict) else {}
                atype = str(
                    entry.get("type")
                    or extra.get("platform_type")
                    or (entry.get("alpha") or {}).get("type")
                    or ("SUPER" if aid in super_id_set else "REGULAR")
                ).upper()
                type_by_id[aid] = atype
    for aid in super_id_set:
        type_by_id[aid] = "SUPER"

    reports = []
    for raw_reg in regions:
        reg = str(raw_reg).upper()
        reg_regulars = [
            aid for aid, m in book_meta.items()
            if m.get("region") == reg and type_by_id.get(aid, "REGULAR") != "SUPER"
        ]
        reg_supers = [
            aid for aid, m in book_meta.items()
            if m.get("region") == reg and type_by_id.get(aid, "REGULAR") == "SUPER"
        ]
        reg_count = len(reg_regulars)
        needed = max(0, MIN_SELECTION_LIMIT - reg_count)

        comp_series = {aid: book_series[aid] for aid in reg_regulars if aid in book_series}
        anchor_bundle = local_corr.load_anchor_bundle_cached(
            region=reg, research_dir=rdir, pnl_dir=pdir, min_days=min_days
        )

        ew_synth = _synthesize_pool_series(comp_series, inv_vol=False)
        iv_synth = _synthesize_pool_series(comp_series, inv_vol=True)
        ew_lc = local_corr.score_pnl_local_corr(
            None, ew_synth, region=reg, research_dir=rdir, pnl_dir=pdir,
            min_overlap=min_days, prod_threshold=prod_threshold,
            book_bundle=book_bundle, anchor_bundle=anchor_bundle,
        ) if len(ew_synth) >= min_days else None
        iv_lc = local_corr.score_pnl_local_corr(
            None, iv_synth, region=reg, research_dir=rdir, pnl_dir=pdir,
            min_overlap=min_days, prod_threshold=prod_threshold,
            book_bundle=book_bundle, anchor_bundle=anchor_bundle,
        ) if len(iv_synth) >= min_days else None

        ew_sum = local_corr.compact_summary(ew_lc)
        iv_sum = local_corr.compact_summary(iv_lc)

        # Pairwise internal correlation among cached component regulars
        mean_pair_r = max_pair_r = None
        if len(comp_series) >= 2:
            mat = correlation.matrix(comp_series, min_overlap=min_days)
            rs = [abs(p["r"]) for p in mat.get("pairs") or [] if isinstance(p.get("r"), (int, float))]
            if rs:
                mean_pair_r = round(sum(rs) / len(rs), 4)
                max_pair_r = round(max(rs), 4)

        # Per-component local_prod estimate to identify crowded bottlenecks
        comp_rows = []
        for aid in sorted(comp_series):
            clc = local_corr.score_pnl_local_corr(
                aid, comp_series[aid], region=reg, research_dir=rdir, pnl_dir=pdir,
                min_overlap=min_days, prod_threshold=prod_threshold,
                book_bundle=book_bundle, anchor_bundle=anchor_bundle,
            )
            cs = local_corr.compact_summary(clc)
            comp_rows.append({
                "alpha_id": aid,
                "local_prod_est": cs.get("local_prod_est"),
                "local_prod_proj": cs.get("local_prod_proj"),
                "local_prod_coverage": cs.get("local_prod_coverage"),
            })
        crowded_ge70 = sum(
            1 for r in comp_rows
            if isinstance(r.get("local_prod_est"), (int, float))
            and r["local_prod_est"] >= prod_threshold
            and r.get("local_prod_coverage") != "VIRGIN_UNEXPLORED"
        )

        ew_pc = ew_sum.get("local_prod_est")
        ew_proj = ew_sum.get("local_prod_proj")
        ew_cov = ew_sum.get("local_prod_coverage")
        if reg_count < MIN_SELECTION_LIMIT:
            verdict = "BLOCKED_MIN_COMPONENTS"
        elif (
            isinstance(ew_pc, (int, float))
            and ew_pc >= prod_threshold
            and ew_cov != "VIRGIN_UNEXPLORED"
            and (ew_proj is None or ew_proj >= 0.50)
        ):
            verdict = "POOL_TOO_CROWDED"
        else:
            verdict = "READY_LOW_PC"

        opt_block = None
        if optimize and reg_regulars:
            opt_block = optimize_super_combo(
                reg_regulars,
                region=reg,
                research_dir=rdir,
                pnl_dir=pdir,
                min_days=min_days,
                target_prod=target_prod,
                prod_threshold=prod_threshold,
                max_turnover=max_turnover,
            )
            if verdict == "POOL_TOO_CROWDED" and opt_block.get("verdict") == "READY_OPTIMIZED":
                verdict = "READY_VIA_OPTIMIZED_SUBSET"

        row_report = {
            "region": reg,
            "verdict": verdict,
            "active_regular_count": reg_count,
            "active_super_count": len(reg_supers),
            "min_components_required": MIN_SELECTION_LIMIT,
            "regulars_needed": needed,
            "cached_component_pnls": len(comp_series),
            "mean_component_pairwise_abs_r": mean_pair_r,
            "max_component_pairwise_abs_r": max_pair_r,
            "crowded_components_ge_threshold": crowded_ge70,
            "equal_weight_forecast": {
                "local_prod_est": ew_pc,
                "local_prod_proj": ew_proj,
                "local_prod_nearest_r": ew_sum.get("local_prod_nearest_r"),
                "local_prod_coverage": ew_cov,
                "local_prod_tier": ew_sum.get("local_prod_tier"),
            },
            "inverse_vol_forecast": {
                "local_prod_est": iv_sum.get("local_prod_est"),
                "local_prod_proj": iv_sum.get("local_prod_proj"),
                "local_prod_nearest_r": iv_sum.get("local_prod_nearest_r"),
                "local_prod_coverage": iv_sum.get("local_prod_coverage"),
                "local_prod_tier": iv_sum.get("local_prod_tier"),
            },
            **({"optimized_combo": opt_block} if opt_block is not None else {}),
            "components": comp_rows,
        }
        reports.append(row_report)

    return {"regions": reports, "prod_threshold": prod_threshold}


def cmd_super_readiness(args, _sink):
    """Offline zero-quota SuperAlpha pool readiness & crowding forecast."""
    regions = list(getattr(args, "regions", None) or ["EUR", "CHN", "GLB"])
    min_days = int(getattr(args, "min_days", 60) or 60)
    threshold = float(getattr(args, "prod_threshold", 0.70) or 0.70)
    do_opt = bool(getattr(args, "optimize", False))
    target_prod = float(getattr(args, "target_prod", 0.65) or 0.65)
    max_to = float(getattr(args, "max_turnover", 0.25) or 0.25)
    return assess_super_readiness(
        regions,
        min_days=min_days,
        prod_threshold=threshold,
        optimize=do_opt,
        target_prod=target_prod,
        max_turnover=max_to,
    )
