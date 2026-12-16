"""SuperAlpha (type=SUPER) discovery, simulation, dual IS/OS activation, and audit commands."""

from __future__ import annotations

import contextlib
import json
import math
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

import alpha_registry
import correlation
import machine_lib as ml
import research_paths
from check_evidence import normalize_checks

from . import crowd_proxy, local_corr
from .runtime import CliError, note, with_session

_SUPER_SIM_THREAD_LOCK = threading.Lock()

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

    merged = dict(DEFAULT_SUPER_SETTINGS)
    if settings:
        for k, v in settings.items():
            if v is not None:
                merged[k] = v

    # Normalize casing
    merged["instrumentType"] = str(merged.get("instrumentType", "EQUITY")).upper()
    merged["region"] = str(merged.get("region", "USA")).upper()
    merged["universe"] = str(merged.get("universe", "TOP3000")).upper()
    merged["neutralization"] = str(merged.get("neutralization", "SUBINDUSTRY")).upper()
    merged["pasteurization"] = str(merged.get("pasteurization", "ON")).upper()
    merged["unitHandling"] = str(merged.get("unitHandling", "VERIFY")).upper()
    merged["nanHandling"] = str(merged.get("nanHandling", "OFF")).upper()
    merged["selectionHandling"] = str(merged.get("selectionHandling", "POSITIVE")).upper()
    merged["componentActivation"] = str(merged.get("componentActivation", "IS")).upper()
    merged["maxTrade"] = str(merged.get("maxTrade", "OFF")).upper()
    merged["language"] = str(merged.get("language", "FASTEXPR")).upper()
    merged["delay"] = int(merged.get("delay", 1))
    merged["decay"] = int(merged.get("decay", 0))
    merged["truncation"] = float(merged.get("truncation", 0.08))
    merged["visualization"] = bool(merged.get("visualization", False))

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


def _net_sharpe(gross_sharpe, margin_bp, cost_bp: float):
    if gross_sharpe is None or margin_bp is None or margin_bp <= 0:
        return None
    return round(float(gross_sharpe) * (1.0 - cost_bp / float(margin_bp)), 2)


def summarize_super_alpha(raw: dict) -> dict:
    """Summarize a BRAIN SUPER alpha JSON object into consistent audit metrics."""
    settings = raw.get("settings") or {}
    is_block = raw.get("is") or {}
    sel_block = raw.get("selection") or {}
    cmb_block = raw.get("combo") or {}
    sel_code = sel_block.get("code") if isinstance(sel_block, dict) else sel_block
    cmb_code = cmb_block.get("code") if isinstance(cmb_block, dict) else cmb_block

    sharpe = is_block.get("sharpe")
    fitness = is_block.get("fitness")
    turnover = is_block.get("turnover")
    margin = is_block.get("margin")
    returns = is_block.get("returns")
    drawdown = is_block.get("drawdown")
    margin_bp = round(float(margin) * 10000.0, 2) if margin is not None else None

    raw_checks = is_block.get("checks") or []
    norm_checks = normalize_checks(raw_checks) if isinstance(raw_checks, list) else (raw_checks if isinstance(raw_checks, dict) else {})
    sub_fails = []
    info_fails = []
    checks_summary = {}
    for name, info in norm_checks.items():
        if not isinstance(info, dict):
            continue
        er = info.get("expected_result") or info.get("result")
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
        if er == "FAIL":
            entry = f"{name}({val})" if val is not None else name
            if name.startswith("HT_"):
                info_fails.append(entry)
            else:
                sub_fails.append(entry)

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
        "sharpe": sharpe,
        "fitness": fitness,
        "turnover_pct": round(float(turnover) * 100.0, 2) if turnover is not None else None,
        "margin_bp": margin_bp,
        "returns_pct": round(float(returns) * 100.0, 2) if returns is not None else None,
        "drawdown_pct": round(float(drawdown) * 100.0, 2) if drawdown is not None else None,
        "net_sharpe_5bp": _net_sharpe(sharpe, margin_bp, 5.0),
        "net_sharpe_10bp": _net_sharpe(sharpe, margin_bp, 10.0),
        "net_sharpe_20bp": _net_sharpe(sharpe, margin_bp, 20.0),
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
    entry.setdefault("recorded_at", datetime.now(timezone.utc).isoformat())
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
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
            wait = float(post_resp.headers.get("Retry-After") or 5.0)
            if time.monotonic() + wait > deadline:
                raise CliError("RATE_LIMITED", "POST /simulations rate-limited past wait budget",
                               "retry later or increase --max-wait-seconds")
            time.sleep(min(wait, 15.0))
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

    while True:
        if time.monotonic() > deadline:
            raise CliError("SIMULATION_FAILED", f"SuperAlpha simulation timed out after {max_wait_seconds}s",
                           f"simulation URL: {loc}")
        poll = session.get(loc, timeout=30)
        if poll.status_code == 429:
            time.sleep(min(float(poll.headers.get("Retry-After") or 5.0), 15.0))
            continue
        if poll.status_code != 200:
            raise CliError("SIMULATION_FAILED", f"polling {loc} failed (HTTP {poll.status_code}): {poll.text[:300]}",
                           f"check simulation status at {loc} before retrying")
        retry_after = poll.headers.get("Retry-After")
        data = poll.json() if poll.text else {}
        status = str(data.get("status") or "").upper()
        if retry_after and float(retry_after) > 0 and status not in ("COMPLETE", "WARNING", "ERROR", "FAIL", "FAILED"):
            time.sleep(min(float(retry_after), 15.0))
            continue
        if status in ("COMPLETE", "WARNING"):
            return data.get("alpha"), data
        if status in ("ERROR", "FAIL", "FAILED"):
            msg = data.get("message") or json.dumps(data)[:300]
            raise CliError("SIMULATION_FAILED", f"SuperAlpha simulation failed ({status}): {msg}",
                           "check selection/combo syntax and whether your account has eligible component alphas")
        time.sleep(2.0)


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
    with _SUPER_SIM_THREAD_LOCK:
        if fcntl is None:
            yield
            return
        with lock_path.open("a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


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
    errors = []
    def _run_jobs(sess):
        base = BRAIN_API_BASE
        with _super_sim_lock():
            for job in jobs:
                note(f"simulating SuperAlpha {job['label']} ({job['payload']['settings']['region']}/{job['payload']['settings']['universe']} activation={job['activation']})")
                try:
                    alpha_id, sim_data = _post_and_poll_super(sess, job["payload"], max_wait_seconds=max_wait)
                    if not alpha_id:
                        raise CliError("SIMULATION_FAILED", f"simulation completed without alpha id: {json.dumps(sim_data)[:240]}",
                                       "inspect the simulation in BRAIN UI or superalpha-ledger.jsonl before retrying")
                    r_alpha = sess.get(f"{base}/alphas/{alpha_id}", timeout=30)
                    if r_alpha.status_code != 200:
                        raise CliError("SERVICE_ERROR", f"GET /alphas/{alpha_id} failed (HTTP {r_alpha.status_code})",
                                       f"fetch alpha {alpha_id} directly once BRAIN API recovers")
                    summary = summarize_super_alpha(r_alpha.json())
                    summary["label"] = job["label"]
                    summary["base_label"] = job["base_label"]
                    summary["simulation_status"] = sim_data.get("status")
                    summary["simulation_message"] = sim_data.get("message")
                    _attach_super_local_corr(sess, summary)
                    append_super_ledger(summary)
                    results.append(summary)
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

    return {
        "count": len(results),
        "zero_fail_count": sum(1 for r in results if r.get("n_submission_fails") == 0),
        "dual_activation": dual,
        "dual_comparison": dual_summary,
        "results": results,
        "errors": errors,
        "ledger_path": str(super_ledger_path()),
    }


def cmd_super_selection(args, _sink):
    """Search the platform Alpha pool that SuperAlpha selection draws from."""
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

    def _search_work(sess):
        r = sess.get(f"{BRAIN_API_BASE}/simulations/super-selection", params=params, timeout=60)
        if r.status_code != 200:
            raise CliError("SERVICE_ERROR",
                           f"GET /simulations/super-selection failed (HTTP {r.status_code}): {r.text[:240]}",
                           "retry after checking BRAIN API availability and authentication")
        return r.json()

    payload = with_session(args, _search_work)
    rows = payload.get("results") or []
    alphas = [{key: row.get(key) for key in ("id", "type", "status", "dateCreated") if key in row}
              for row in rows]
    return {"total_count": payload.get("count", len(alphas)), "params": params,
            "alphas": alphas}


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
) -> dict:
    """Zero-quota offline SuperAlpha readiness & pool-crowding forecast per region."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    pdir = Path(pnl_dir) if pnl_dir is not None else (rdir / "pnl")
    reg_path = rdir / "alpha-registry.jsonl"
    type_by_id: dict[str, str] = {}
    if reg_path.exists():
        for entry in alpha_registry.load_entries(str(reg_path)):
            aid = entry.get("alpha_id")
            if aid:
                atype = str(entry.get("type") or (entry.get("alpha") or {}).get("type") or "REGULAR").upper()
                type_by_id[aid] = atype

    book_bundle = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pdir, min_days=min_days)
    book_meta = book_bundle.get("meta") or {}
    book_series = book_bundle.get("series") or {}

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

        reports.append({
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
            "components": comp_rows,
        })

    return {"regions": reports, "prod_threshold": prod_threshold}


def cmd_super_readiness(args, _sink):
    """Offline zero-quota SuperAlpha pool readiness & crowding forecast."""
    regions = list(getattr(args, "regions", None) or ["EUR", "CHN", "GLB"])
    min_days = int(getattr(args, "min_days", 60) or 60)
    threshold = float(getattr(args, "prod_threshold", 0.70) or 0.70)
    return assess_super_readiness(regions, min_days=min_days, prod_threshold=threshold)
