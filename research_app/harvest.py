"""Fast parallel batch-harvest and audit command reading workspace.db directly."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sqlite3

_RUN_SUFFIX_RE = re.compile(r"-\d{14}-[0-9a-fA-F]+$")

import machine_lib as ml

from .runtime import CliError, with_session


def _extract_theme_pass(themes_check):
    """Return (best_multiplier, theme_names) for PASS observations in MATCHES_THEMES."""
    if not isinstance(themes_check, dict):
        return None, []
    best_mult = None
    best_names = []

    def _consider(entry):
        nonlocal best_mult, best_names
        if not isinstance(entry, dict) or entry.get("result") != "PASS":
            return
        mult = entry.get("multiplier")
        names = [
            "%s(%sx)" % (t.get("name"), t.get("multiplier"))
            for t in (entry.get("themes") or [])
            if isinstance(t, dict)
        ]
        if best_mult is None or (mult is not None and mult > best_mult):
            best_mult = mult
            best_names = names

    _consider(themes_check)
    for obs in themes_check.get("observations") or []:
        _consider(obs)
    return best_mult, best_names


def summarize_alpha_payload(raw, *, run_name="", region="", label="", expression=""):
    """Normalize a raw BRAIN alpha payload into a compact audit record."""
    is_m = raw.get("is") if isinstance(raw.get("is"), dict) else {}
    checks_list = is_m.get("checks") if isinstance(is_m.get("checks"), list) else []
    checks = {
        c.get("name"): c for c in checks_list
        if isinstance(c, dict) and c.get("name")
    }
    fails = [
        name for name, c in checks.items()
        if not str(name).startswith("HT_")
        and (
            c.get("expected_result") == "FAIL"
            or (c.get("expected_result") is None and c.get("result") == "FAIL")
        )
    ]
    cl = (checks.get("CLUSTER_TEST") or {}).get("value")
    s2y = (checks.get("LOW_2Y_SHARPE") or {}).get("value")
    pyr = checks.get("MATCHES_PYRAMID") or {}
    pyr_str = (
        "%s(e%s)" % (pyr.get("multiplier"), pyr.get("effective"))
        if pyr.get("multiplier") is not None
        else None
    )
    th_mult, th_names = _extract_theme_pass(checks.get("MATCHES_THEMES"))
    margin = is_m.get("margin")
    settings = raw.get("settings") if isinstance(raw.get("settings"), dict) else {}
    reg = region or settings.get("region") or ""
    reg_code = (raw.get("regular") or {}).get("code") if isinstance(raw.get("regular"), dict) else None
    ops = (raw.get("regular") or {}).get("operatorCount") if isinstance(raw.get("regular"), dict) else None
    return {
        "run": run_name,
        "region": reg,
        "label": label,
        "alpha_id": raw.get("id"),
        "ops": ops,
        "sharpe": is_m.get("sharpe"),
        "fitness": is_m.get("fitness"),
        "returns": is_m.get("returns"),
        "turnover": is_m.get("turnover"),
        "margin_bps": round(margin * 10000.0, 2) if isinstance(margin, (int, float)) else None,
        "low_2y_sharpe": s2y,
        "cluster_test": cl,
        "pyramid": pyr_str,
        "theme_pass_multiplier": th_mult,
        "theme_pass_names": th_names,
        "fails": fails,
        "expression": expression or reg_code or "",
    }


def _load_seen_ids(paths):
    seen = set()
    for p in paths or []:
        path = Path(p)
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = payload if isinstance(payload, list) else (
            payload.get("audited") or payload.get("hits") or payload.get("data", {}).get("audited") or []
        )
        for item in rows:
            if isinstance(item, dict):
                aid = item.get("alpha_id") or item.get("aid")
                if aid:
                    seen.add(aid)
    return seen


def _scan_workspace_runs(db_path, *, prefix="", region="", limit_runs=None, include_cancelled=False):
    if not Path(db_path).exists():
        raise CliError("NOT_FOUND", "workspace.db not found at %s" % db_path,
                       "pass --research-dir pointing to an initialized research workspace")
    conn = sqlite3.connect(str(db_path))
    try:
        sql = "SELECT run_id, state, updated_at, doc_json FROM runs"
        clauses = []
        params = []
        if prefix:
            clauses.append("run_id LIKE ?")
            params.append(prefix + "%")
        if not include_cancelled:
            clauses.append("state != 'CANCELLED'")
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC"
        if limit_runs:
            sql += " LIMIT ?"
            params.append(int(limit_runs))
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    items = []
    still_running = []
    for rid, st, up, ds in rows:
        try:
            doc = json.loads(ds) if ds else {}
        except Exception:
            continue
        rname = _RUN_SUFFIX_RE.sub("", rid)
        ex = doc.get("execution") or {}
        arms = doc.get("arms") or []
        rws = doc.get("rows") or []
        doc_reg = (doc.get("settings") or {}).get("region") or ""
        if region and doc_reg and doc_reg.upper() != region.upper():
            continue
        if st in ("AUTO_QUICK_SIM", "AUTO_PREFLIGHT", "AUTO_FULL_SIM"):
            still_running.append({
                "run_id": rid,
                "name": rname,
                "state": st,
                "accepted": ex.get("accepted", 0),
                "finished": ex.get("finished", 0),
                "total": ex.get("total", len(arms)),
                "updated_at": up,
            })
        for i, r in enumerate(rws):
            aid = r.get("alpha_id")
            if not aid:
                continue
            arm = arms[i] if i < len(arms) else {}
            reg = doc_reg or (arm.get("settings") or {}).get("region") or ""
            if region and reg and reg.upper() != region.upper():
                continue
            items.append({
                "run": rname,
                "region": reg,
                "label": r.get("label") or "",
                "alpha_id": aid,
                "expression": arm.get("expression") or "",
            })
    return items, still_running


def cmd_harvest(args, _sink):
    """Harvest completed alphas from workspace.db matching --prefix and audit them in parallel."""
    db_path = Path(getattr(args, "research_dir", None) or ml.research_dir()) / "workspace.db"
    seen = _load_seen_ids(getattr(args, "exclude_seen", None))
    raw_items, still_running = _scan_workspace_runs(
        db_path,
        prefix=getattr(args, "prefix", "") or "",
        region=getattr(args, "region", "") or "",
        limit_runs=getattr(args, "limit_runs", None),
        include_cancelled=bool(getattr(args, "include_cancelled", False)),
    )
    items = []
    dedup = set(seen)
    for it in raw_items:
        if it["alpha_id"] not in dedup:
            dedup.add(it["alpha_id"])
            items.append(it)

    workers = max(1, min(int(getattr(args, "workers", 12) or 12), 24))
    min_fitness = float(getattr(args, "min_fitness", 2.0))
    min_glb_cluster_raw = getattr(args, "min_glb_cluster", None)
    min_glb_cluster = float(min_glb_cluster_raw) if min_glb_cluster_raw is not None else None
    abs_fitness = bool(getattr(args, "abs_fitness", False))

    def _work(session):
        def _fetch_one(it):
            try:
                resp = session.get("%s/alphas/%s" % (ml.BRAIN_API_URL, it["alpha_id"]), timeout=30)
                if resp.status_code != 200:
                    return {**it, "error": "HTTP %s" % resp.status_code}
                return summarize_alpha_payload(
                    resp.json(),
                    run_name=it["run"],
                    region=it["region"],
                    label=it["label"],
                    expression=it["expression"],
                )
            except Exception as exc:
                return {**it, "error": str(exc)}

        if not items:
            return []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_fetch_one, items))

    audited = with_session(args, _work) if items else []

    hits = []
    flippable_leads = []
    by_run = {}
    errors = 0
    for row in audited:
        if row.get("error"):
            errors += 1
            continue
        by_run.setdefault(row["run"], []).append(row)
        fit = row.get("fitness")
        if isinstance(fit, (int, float)):
            if abs_fitness and fit <= -min_fitness:
                flippable_leads.append(row)
            if not row.get("fails") and fit >= min_fitness:
                if min_glb_cluster is not None and row.get("region") == "GLB":
                    cl = row.get("cluster_test")
                    if not isinstance(cl, (int, float)) or cl < min_glb_cluster:
                        continue
                hits.append(row)

    hits.sort(key=lambda r: -(r.get("fitness") or -1e9))
    flippable_leads.sort(key=lambda r: (r.get("fitness") or 1e9))

    # Offline local self-correlation + PROD triangulation alongside PnL (auto-fetching missing PnL for hits).
    try:
        import pnl_store
        from . import crowd_proxy, local_corr

        rdir = db_path.parent
        target_rows = hits + flippable_leads
        if getattr(args, "include_all", False):
            seen_ids = {r.get("alpha_id") for r in target_rows}
            target_rows = target_rows + [r for r in audited if not r.get("error") and r.get("alpha_id") not in seen_ids]
        target_ids = sorted({r["alpha_id"] for r in target_rows if r.get("alpha_id")})
        pnl_dir = rdir / "pnl"
        pnl_dir.mkdir(parents=True, exist_ok=True)
        if target_ids:
            cand_map = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=target_ids)
            missing_ids = [aid for aid in target_ids if not cand_map.get(aid)]
            if missing_ids and not getattr(args, "no_fetch_pnl", False):
                def _hydrate_missing(session):
                    out = {}
                    for aid in missing_ids:
                        try:
                            s = ml.fetch_daily_pnl(session, aid, cache_dir=pnl_dir, max_wait_seconds=15.0)
                            if s:
                                out[aid] = s
                        except Exception:
                            pass
                    return out
                try:
                    fetched = with_session(args, _hydrate_missing)
                    cand_map.update(fetched or {})
                except Exception:
                    pass

            book_bundle = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pnl_dir)
            bundles = {}
            for r in target_rows:
                aid = r.get("alpha_id")
                c_series = cand_map.get(aid)
                if not c_series:
                    continue
                reg_key = str(r.get("region") or "").upper() or None
                if reg_key not in bundles:
                    bundles[reg_key] = local_corr.load_anchor_bundle_cached(
                        region=reg_key, research_dir=rdir, pnl_dir=pnl_dir
                    )
                tri = crowd_proxy.triangulate_series(aid, c_series, bundles[reg_key])
                if tri is not None:
                    r["prod_triangulation"] = tri
                lc = local_corr.score_pnl_local_corr(
                    aid, c_series, region=reg_key, research_dir=rdir, pnl_dir=pnl_dir,
                    book_bundle=book_bundle, anchor_bundle=bundles[reg_key],
                )
                if lc is not None:
                    r["local_corr"] = lc
                    r.update(local_corr.compact_summary(lc))
    except Exception:
        pass

    best_per_run = []
    for rname, lst in sorted(by_run.items()):
        best = max(lst, key=lambda r: r.get("fitness") if isinstance(r.get("fitness"), (int, float)) else -1e9)
        best_abs = max(lst, key=lambda r: abs(r.get("fitness")) if isinstance(r.get("fitness"), (int, float)) else -1e9)
        entry = {
            "run": rname,
            "arms": len(lst),
            "best_alpha_id": best.get("alpha_id"),
            "sharpe": best.get("sharpe"),
            "fitness": best.get("fitness"),
            "best_abs_alpha_id": best_abs.get("alpha_id"),
            "best_abs_fitness": best_abs.get("fitness"),
            "cluster_test": best.get("cluster_test"),
            "theme_pass_multiplier": best.get("theme_pass_multiplier"),
            "fails": best.get("fails"),
        }
        if best.get("local_corr"):
            from . import local_corr as _lc
            entry.update(_lc.compact_summary(best["local_corr"]))
        best_per_run.append(entry)

    return {
        "prefix": getattr(args, "prefix", "") or "",
        "region": getattr(args, "region", "") or None,
        "audited_count": len(audited),
        "error_count": errors,
        "hit_count": len(hits),
        "flippable_count": len(flippable_leads),
        "still_running_count": len(still_running),
        "still_running": still_running,
        "hits": hits,
        "flippable_leads": flippable_leads,
        "best_per_run": best_per_run,
        "audited": audited if getattr(args, "include_all", False) else [],
    }
