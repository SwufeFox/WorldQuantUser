"""Native Region Agnostic Alpha (type=REGION_AGNOSTIC, region=ALL) simulation, triage, and audit."""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import machine_lib as ml
import research_paths

from .runtime import CliError, note, with_session

BRAIN_API_BASE = "https://api.worldquantbrain.com"
VALID_RA_UNIVERSES = ("SMALL", "MEDIUM", "LARGE")
VALID_RA_NEUTRALIZATIONS = (
    "NONE",
    "REVERSION_AND_MOMENTUM",
    "STATISTICAL",
    "CROWDING",
    "FAST",
    "SLOW",
    "MARKET",
    "SECTOR",
    "INDUSTRY",
    "SUBINDUSTRY",
    "SLOW_AND_FAST",
)
RA_UNIVERSE_MAPPING = {
    "LARGE": {"ASI": "MINVOL1M", "EUR": "TOP2500", "GLB": "MINVOL1M", "USA": "TOP3000"},
    "MEDIUM": {"ASI": "MINVOL10M", "EUR": "TOP1200", "GLB": "MINVOL10M", "USA": "TOP2000"},
    "SMALL": {"ASI": "TOP500", "EUR": "TOP800", "GLB": "TOPDIV3000", "USA": "TOP1000"},
}

DEFAULT_RA_SETTINGS = {
    "instrumentType": "EQUITY",
    "region": "ALL",
    "universe": "LARGE",
    "delay": 1,
    "decay": 6,
    "neutralization": "STATISTICAL",
    "truncation": 0.08,
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "OFF",
    "language": "FASTEXPR",
    "maxTrade": "OFF",
    "testPeriod": "P0Y0M",
    "visualization": False,
}

_LEDGER_LOCK = threading.Lock()


def build_ra_payload(expression: str, settings: dict | None = None) -> dict:
    """Validate and construct a canonical BRAIN POST /simulations payload for type=REGION_AGNOSTIC."""
    expr = str(expression or "").strip()
    if not expr:
        raise CliError(
            "INVALID_INPUT",
            "expression cannot be empty",
            "pass --expression or include 'expression' in each spec arm",
        )

    merged = dict(DEFAULT_RA_SETTINGS)
    if settings:
        for k, v in settings.items():
            if v is not None:
                merged[k] = v

    merged["instrumentType"] = str(merged.get("instrumentType", "EQUITY")).upper()
    merged["region"] = str(merged.get("region", "ALL")).upper()
    merged["universe"] = str(merged.get("universe", "LARGE")).upper()
    merged["neutralization"] = str(merged.get("neutralization", "STATISTICAL")).upper()
    merged["pasteurization"] = str(merged.get("pasteurization", "ON")).upper()
    merged["unitHandling"] = str(merged.get("unitHandling", "VERIFY")).upper()
    merged["nanHandling"] = str(merged.get("nanHandling", "OFF")).upper()
    merged["language"] = str(merged.get("language", "FASTEXPR")).upper()
    merged["maxTrade"] = str(merged.get("maxTrade", "OFF")).upper()
    merged["delay"] = int(merged.get("delay", 1))
    merged["decay"] = int(merged.get("decay", 6))
    merged["truncation"] = float(merged.get("truncation", 0.08))
    merged["visualization"] = bool(merged.get("visualization", False))

    if merged["region"] != "ALL":
        raise CliError(
            "INVALID_INPUT",
            f"region={merged['region']!r} invalid for REGION_AGNOSTIC",
            "REGION_AGNOSTIC simulations require region='ALL'",
        )
    if merged["delay"] != 1:
        raise CliError(
            "INVALID_INPUT",
            f"delay={merged['delay']} invalid for REGION_AGNOSTIC",
            "REGION_AGNOSTIC simulations only support delay=1",
        )
    if merged["universe"] not in VALID_RA_UNIVERSES:
        raise CliError(
            "INVALID_INPUT",
            f"universe={merged['universe']!r} invalid for REGION_AGNOSTIC",
            f"choose one of {', '.join(VALID_RA_UNIVERSES)}",
        )
    if merged["neutralization"] not in VALID_RA_NEUTRALIZATIONS:
        raise CliError(
            "INVALID_INPUT",
            f"neutralization={merged['neutralization']!r} unsupported on region=ALL",
            f"choose one of {', '.join(VALID_RA_NEUTRALIZATIONS)}",
        )

    return {
        "type": "REGION_AGNOSTIC",
        "settings": merged,
        "regular": expr,
    }


def parse_ra_child(child_doc: dict) -> dict:
    """Normalize a BRAIN RA Child Alpha document into a compact summary dict."""
    ism = child_doc.get("is") or {}
    st = child_doc.get("settings") or {}
    checks = ism.get("checks") or []
    fails = [ch["name"] for ch in checks if ch.get("result") == "FAIL"]

    def _check_val(name: str):
        for ch in checks:
            if ch.get("name") == name:
                return ch.get("value")
        return None

    pyr = next((ch for ch in checks if ch.get("name") == "MATCHES_PYRAMID"), None)
    return {
        "id": child_doc.get("id"),
        "region": st.get("region"),
        "universe": st.get("universe"),
        "neutralization": st.get("neutralization"),
        "fitness": ism.get("fitness"),
        "sharpe": ism.get("sharpe"),
        "returns_pct": round((ism.get("returns") or 0.0) * 100.0, 2),
        "turnover_pct": round((ism.get("turnover") or 0.0) * 100.0, 2),
        "margin_bp": round((ism.get("margin") or 0.0) * 10000.0, 1),
        "drawdown_pct": round((ism.get("drawdown") or 0.0) * 100.0, 2),
        "cluster_test": _check_val("CLUSTER_TEST"),
        "subu": _check_val("LOW_SUB_UNIVERSE_SHARPE"),
        "s2y": _check_val("LOW_2Y_SHARPE") or _check_val("IS_LADDER_SHARPE"),
        "pyramid": (pyr or {}).get("result"),
        "n_fails": len(fails),
        "fails": fails,
    }


def _get_json_retry(sess, url: str, retries: int = 8) -> dict:
    for _ in range(retries):
        resp = sess.get(url, timeout=30)
        if resp.status_code == 200 and resp.text.strip():
            return resp.json()
        if resp.status_code == 401:
            sess = ml.login()
            continue
        ra = float(resp.headers.get("Retry-After") or 2.0)
        time.sleep(min(max(ra, 1.0), 8.0))
    return {}


def _simulate_one_ra(
    sess,
    label: str,
    payload: dict,
    ledger_path: Path,
    max_wait_seconds: float = 900.0,
) -> dict:
    """POST one REGION_AGNOSTIC simulation, poll to completion, harvest children, append ledger."""
    loc = None
    post_err = None
    for _ in range(120):
        try:
            resp = sess.post(f"{BRAIN_API_BASE}/simulations", json=payload, timeout=30)
        except Exception as exc:
            post_err = str(exc)
            time.sleep(5.0)
            continue
        if resp.status_code in (200, 201):
            loc = resp.headers.get("Location")
            break
        if resp.status_code == 429:
            ra = float(resp.headers.get("Retry-After") or 8.0)
            time.sleep(min(max(ra, 5.0), 20.0))
            continue
        if resp.status_code == 401:
            sess = ml.login()
            continue
        post_err = f"HTTP {resp.status_code}: {resp.text[:250]}"
        break

    if not loc:
        rec = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "label": label,
            "status": "POST_FAILED",
            "error": post_err,
            "parent_id": None,
            "settings": payload["settings"],
            "expression": payload["regular"],
            "children": [],
        }
        with _LEDGER_LOCK:
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with ledger_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        return rec

    sim_j: dict = {}
    deadline = time.time() + max(30.0, float(max_wait_seconds))
    while time.time() < deadline:
        try:
            pr = sess.get(loc, timeout=30)
            if pr.status_code == 429:
                time.sleep(5.0)
                continue
            if pr.status_code == 401:
                sess = ml.login()
                continue
            if pr.text.strip():
                sim_j = pr.json()
                if sim_j.get("status") in ("COMPLETE", "WARNING", "ERROR", "FAILED"):
                    break
            ra = float(pr.headers.get("Retry-After") or 4.0)
            time.sleep(min(max(ra, 3.0), 8.0))
        except Exception:
            time.sleep(5.0)

    sim_status = sim_j.get("status", "TIMEOUT")
    parent_id = sim_j.get("alpha")
    children_summary: list[dict] = []
    if parent_id:
        p_alpha = _get_json_retry(sess, f"{BRAIN_API_BASE}/alphas/{parent_id}")
        cids = list(p_alpha.get("children") or [])
        if not cids and sim_j.get("children"):
            for c_sim_id in sim_j["children"]:
                cs = _get_json_retry(sess, f"{BRAIN_API_BASE}/simulations/{c_sim_id}")
                if cs.get("alpha"):
                    cids.append(cs["alpha"])
        for cid in cids:
            ca = _get_json_retry(sess, f"{BRAIN_API_BASE}/alphas/{cid}")
            if ca:
                children_summary.append(parse_ra_child(ca))

    rec = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": label,
        "status": sim_status,
        "message": sim_j.get("message"),
        "parent_id": parent_id,
        "settings": payload["settings"],
        "expression": payload["regular"],
        "children": children_summary,
    }
    with _LEDGER_LOCK:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
    return rec


def _default_ra_ledger_path() -> Path:
    rdir = Path(research_paths.research_dir())
    preferred = rdir / "ra-ledger.jsonl"
    legacy = rdir / "ra_path2_ledger.jsonl"
    if preferred.exists() or not legacy.exists():
        return preferred
    return legacy


def cmd_ra_simulate(args, sink):
    """Simulate one inline or a batch spec of native REGION_AGNOSTIC alphas."""
    arms_spec: list[tuple[str, dict]] = []
    if getattr(args, "spec", None):
        spec_path = Path(args.spec).expanduser().resolve()
        if not spec_path.exists():
            raise CliError("INVALID_INPUT", f"spec file not found: {spec_path}", "pass a valid --spec JSON path")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        defaults = dict(spec.get("settings") or {})
        raw_arms = spec.get("arms") or []
        if not raw_arms:
            raise CliError("INVALID_INPUT", "spec contains no arms", "add at least one item under 'arms'")
        for idx, arm in enumerate(raw_arms):
            st = dict(defaults)
            st.update(arm.get("settings") or {})
            label = str(arm.get("label") or f"ra_{idx}")
            payload = build_ra_payload(arm.get("expression"), st)
            arms_spec.append((label, payload))
    else:
        st = {
            "universe": args.universe,
            "decay": args.decay,
            "neutralization": args.neutralization,
            "truncation": args.truncation,
            "maxTrade": args.max_trade,
            "testPeriod": args.test_period,
        }
        payload = build_ra_payload(args.expression, st)
        arms_spec.append((args.label, payload))

    if args.dry_run:
        return {
            "dry_run": True,
            "count": len(arms_spec),
            "universe_mapping": RA_UNIVERSE_MAPPING,
            "payloads": [{"label": lbl, "payload": pl} for lbl, pl in arms_spec],
        }

    ledger_path = Path(args.ledger).expanduser().resolve() if getattr(args, "ledger", None) else (Path(research_paths.research_dir()) / "ra-ledger.jsonl")
    workers = max(1, min(int(getattr(args, "workers", 2) or 2), 4))

    def _run(sess):
        results: list[dict] = []
        if workers == 1 or len(arms_spec) == 1:
            for lbl, pl in arms_spec:
                rec = _simulate_one_ra(sess, lbl, pl, ledger_path, max_wait_seconds=args.max_wait_seconds)
                results.append(rec)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(_simulate_one_ra, sess, lbl, pl, ledger_path, args.max_wait_seconds)
                    for lbl, pl in arms_spec
                ]
                for fut in concurrent.futures.as_completed(futs):
                    results.append(fut.result())
        return {
            "count": len(results),
            "ledger_path": str(ledger_path),
            "results": results,
        }

    return with_session(_run)


def triage_ra_records(
    records: list[dict],
    *,
    target_region: str = "GLB",
    min_fitness: float = 1.0,
    min_cluster: float | None = None,
    min_pass_regions: int = 2,
    exclude_regions: list[str] | None = None,
    prod_cache: dict[str, dict] | None = None,
) -> list[dict]:
    """Filter and rank RA ledger records purely from provided arguments (no hardcoded defaults)."""
    target_reg = target_region.upper()
    excluded = {r.upper() for r in (exclude_regions or []) if r}
    prod_map = prod_cache or {}
    seen_parents: set[str] = set()
    out: list[dict] = []

    for rec in records:
        pid = rec.get("parent_id")
        if not pid or pid in seen_parents:
            continue
        raw_kids = rec.get("children") or []
        kmap = {c["region"]: c for c in raw_kids if isinstance(c, dict) and c.get("region")} if isinstance(raw_kids, list) else raw_kids
        target = kmap.get(target_reg)
        if not target:
            continue
        if len(target.get("fails") or []) > 0:
            continue
        fitness = float(target.get("fitness") or 0.0)
        cluster = target.get("cluster_test")
        if fitness < min_fitness:
            continue
        if min_cluster is not None and (cluster is None or float(cluster) < min_cluster):
            continue
        pass_regions = sorted(reg for reg, c in kmap.items() if len(c.get("fails") or []) == 0)
        if len(pass_regions) < min_pass_regions:
            continue
        if excluded and any(r in excluded for r in pass_regions):
            continue

        seen_parents.add(pid)
        gid = target.get("id")
        prod_entry = prod_map.get(gid) if gid else None
        out.append({
            "label": rec.get("label"),
            "parent_id": pid,
            "target_region": target_reg,
            "target_alpha_id": gid,
            "fitness": fitness,
            "sharpe": float(target.get("sharpe") or 0.0),
            "cluster_test": cluster,
            "margin_bp": target.get("margin_bp"),
            "pass_regions": pass_regions,
            "neutralization": (rec.get("settings") or {}).get("neutralization"),
            "prod": prod_entry,
        })

    out.sort(key=lambda x: (
        float((x.get("prod") or {}).get("max")) if (x.get("prod") and x["prod"].get("max") is not None) else 9.9,
        -x["fitness"],
    ))
    return out


def cmd_ra_triage(args, sink):
    """Filter and rank Region Agnostic parents from an RA JSONL ledger."""
    ledger_path = Path(args.ledger).expanduser().resolve() if getattr(args, "ledger", None) else _default_ra_ledger_path()
    if not ledger_path.exists():
        raise CliError("INVALID_INPUT", f"RA ledger not found: {ledger_path}", "run `ra simulate` first or pass --ledger")
    records = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prod_cache: dict[str, dict] = {}
    cache_path = Path(args.prod_cache).expanduser().resolve() if getattr(args, "prod_cache", None) else (ledger_path.parent / "ra_prod_corr_cache.json")
    if cache_path.exists():
        try:
            prod_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            prod_cache = {}

    ranked = triage_ra_records(
        records,
        target_region=args.target_region,
        min_fitness=args.min_fitness,
        min_cluster=args.min_cluster,
        min_pass_regions=args.min_pass_regions,
        exclude_regions=args.exclude_region or [],
        prod_cache=prod_cache,
    )
    limit = args.limit if args.limit is not None else len(ranked)
    return {
        "ledger_path": str(ledger_path),
        "total_records": len(records),
        "matched": len(ranked),
        "candidates": ranked[:limit],
    }


def cmd_ra_check(args, sink):
    """Audit one or more RA Parent Alphas (parent /check + all child alpha metrics/checks)."""
    def _run(sess):
        out = []
        for pid in args.parent_id:
            parent_doc = _get_json_retry(sess, f"{BRAIN_API_BASE}/alphas/{pid}", retries=4)
            cids = list(parent_doc.get("children") or [])
            children = []
            for cid in cids:
                cdoc = _get_json_retry(sess, f"{BRAIN_API_BASE}/alphas/{cid}", retries=4)
                if cdoc:
                    children.append(parse_ra_child(cdoc))

            pcheck = None
            if args.live_check:
                deadline = time.time() + max(5.0, float(args.max_wait_seconds))
                while time.time() < deadline:
                    resp = sess.get(f"{BRAIN_API_BASE}/alphas/{pid}/check", timeout=30)
                    if resp.status_code == 200 and resp.text.strip():
                        pcheck = resp.json()
                        break
                    ra = float(resp.headers.get("Retry-After") or 2.0)
                    time.sleep(min(max(ra, 1.5), 5.0))

            out.append({
                "parent_id": pid,
                "type": parent_doc.get("type"),
                "status": parent_doc.get("status"),
                "pass_regions": sorted(c["region"] for c in children if c.get("n_fails") == 0 and c.get("region")),
                "children": children,
                "parent_checks": ((pcheck or {}).get("is") or {}).get("checks") if pcheck else None,
            })
        return {"count": len(out), "parents": out}

    return with_session(_run)
