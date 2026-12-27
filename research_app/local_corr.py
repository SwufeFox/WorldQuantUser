"""Unified 100%-offline local self-correlation and local PROD-correlation callback.

Designed to run automatically alongside every PnL fetch / simulation callback so
that researchers see PnL metrics, calibrated local self-correlation (same-region
and full-book), and SphericalProdModel local production-correlation estimates
together in one place without touching BRAIN's rate-limited correlation endpoints.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
import threading

import alpha_registry
import correlation
import machine_lib as ml
import research_paths

from . import book_state, consultant_scope, crowd_proxy, pnl_snapshot


_CACHE_LOCK = threading.Lock()
_BOOK_CACHE = {}
_ANCHOR_CACHE = {}
_UNSET = object()


def _mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _read_snapshot_items(snap_path: Path) -> list[tuple[str, str | None]]:
    items: list[tuple[str, str | None]] = []
    if not snap_path.exists():
        return items
    try:
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return items
    if not isinstance(snap, dict):
        return items
    for key in ("alpha_ids", "active_ids", "confirmed_alpha_ids"):
        for item in snap.get(key) or ():
            aid = item.get("id") if isinstance(item, dict) else item
            if isinstance(aid, str) and aid:
                item_reg = item.get("region") if isinstance(item, dict) else None
                items.append((aid, item_reg))
    return items


def _read_active_book_meta(research_dir: Path) -> dict[str, dict]:
    """Read ACTIVE/SUBMITTED Consultant book alpha IDs and their regions from local state."""
    reg_path = research_dir / "alpha-registry.jsonl"
    snap_path = book_state.snapshot_path(str(reg_path))
    c_state = consultant_scope.load_consultant_state(research_dir)
    snap_items = [
        (aid, item_reg)
        for aid, item_reg in _read_snapshot_items(snap_path)
        if not consultant_scope.is_non_consultant_alpha(aid, consultant_state=c_state)
        and str(item_reg or "").upper() != "ALL"
    ]

    if reg_path.exists():
        try:
            with alpha_registry.indexed_registry(str(reg_path)) as index:
                if index is not None:
                    raw_book_meta = index.active_book_meta(book_state.BOOK_STATUSES)
                    book_meta = {}
                    check_ids = [
                        aid for aid in raw_book_meta
                        if not consultant_scope.is_non_consultant_alpha(aid, consultant_state=c_state)
                    ]
                    entries_for_check = (
                        index.latest_by_alpha_ids(check_ids)
                        if (c_state.get("is_consultant") and not c_state.get("complete_os_capture") and check_ids)
                        else {}
                    )
                    for aid in check_ids:
                        info = raw_book_meta[aid]
                        if str(info.get("region") or "").upper() == "ALL":
                            continue
                        full_entry = entries_for_check.get(aid)
                        if full_entry and consultant_scope.is_non_consultant_alpha(full_entry, consultant_state=c_state):
                            continue
                        book_meta[aid] = info
                    missing_region_ids = [
                        aid for aid, item_reg in snap_items
                        if aid not in book_meta and not item_reg
                    ]
                    backfill = (
                        index.latest_by_alpha_ids(missing_region_ids)
                        if missing_region_ids
                        else {}
                    )
                    for aid, item_reg in snap_items:
                        if aid not in book_meta:
                            entry = backfill.get(aid) or {}
                            if entry and consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state):
                                continue
                            settings = entry.get("settings") or {}
                            reg = item_reg or settings.get("region") or entry.get("region")
                            if str(reg or "").upper() == "ALL":
                                continue
                            book_meta[aid] = {
                                "alpha_id": aid,
                                "status": "ACTIVE",
                                "region": str(reg).upper() if reg else None,
                            }
                    return book_meta
        except sqlite3.Error:
            pass

    latest = {}
    if reg_path.exists():
        for entry in alpha_registry.load_entries(str(reg_path)):
            aid = entry.get("alpha_id")
            if aid:
                latest[aid] = entry

    book_meta = {}
    for aid, entry in latest.items():
        status = str(entry.get("status") or "").upper()
        if status in book_state.BOOK_STATUSES:
            if consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state):
                continue
            settings = entry.get("settings") or {}
            reg = settings.get("region") or entry.get("region")
            if str(reg or "").upper() == "ALL":
                continue
            book_meta[aid] = {
                "alpha_id": aid,
                "status": status,
                "region": str(reg).upper() if reg else None,
            }

    # Include any confirmed ACTIVE IDs recorded in the platform book snapshot sidecar.
    for aid, item_reg in snap_items:
        if aid not in book_meta:
            entry = latest.get(aid) or {}
            if entry and consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state):
                continue
            settings = entry.get("settings") or {}
            reg = item_reg or settings.get("region") or entry.get("region")
            if str(reg or "").upper() == "ALL":
                continue
            book_meta[aid] = {
                "alpha_id": aid,
                "status": "ACTIVE",
                "region": str(reg).upper() if reg else None,
            }
    return book_meta


def load_book_bundle(
    *,
    research_dir=None,
    pnl_dir=None,
    min_days: int = 60,
    end_day: str | None = None,
) -> dict:
    """Load cached daily PnLs for all ACTIVE/SUBMITTED book alphas (book-signature cached)."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    pdir = Path(pnl_dir) if pnl_dir is not None else (rdir / "pnl")
    reg_path = rdir / "alpha-registry.jsonl"
    snap_path = book_state.snapshot_path(str(reg_path))
    meta = _read_active_book_meta(rdir)
    book_sig = tuple(
        sorted(
            (aid, info.get("status"), info.get("region"))
            for aid, info in meta.items()
        )
    )
    cache_key = (
        str(rdir.resolve()),
        str(pdir.resolve()),
        int(min_days),
        end_day,
        book_sig,
        _mtime_ns(snap_path),
        _mtime_ns(consultant_scope.consultant_state_path(rdir)),
    )
    with _CACHE_LOCK:
        cached = _BOOK_CACHE.get(cache_key)
        if cached is not None:
            return cached

    if not meta or not pdir.exists():
        bundle = {"meta": meta, "series": {}, "panel": correlation.prepare_panel({})}
    else:
        raw_map = pnl_snapshot.load_series_map(pdir, sorted(meta), end_day=end_day)
        series = {
            aid: vals for aid, vals in raw_map.items()
            if isinstance(vals, dict) and len(vals) >= min_days
        }
        bundle = {"meta": meta, "series": series, "panel": correlation.prepare_panel(series)}

    with _CACHE_LOCK:
        if len(_BOOK_CACHE) > 24:
            _BOOK_CACHE.clear()
        _BOOK_CACHE[cache_key] = bundle
    return bundle


def load_anchor_bundle_cached(
    *,
    region: str | None = None,
    research_dir=None,
    pnl_dir=None,
    min_days: int = 60,
    end_day: str | None = None,
) -> dict:
    """Load and cache the regional SphericalProdModel anchor bundle (100% offline)."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    pdir = Path(pnl_dir) if pnl_dir is not None else (rdir / "pnl")
    reg_key = str(region).upper() if region else None
    anc_path = crowd_proxy.anchors_path(rdir)
    cache_key = (
        str(rdir.resolve()),
        str(pdir.resolve()),
        reg_key,
        int(min_days),
        end_day,
        _mtime_ns(anc_path),
    )
    with _CACHE_LOCK:
        cached = _ANCHOR_CACHE.get(cache_key)
        if cached is not None:
            return cached

    bundle = crowd_proxy.load_anchor_bundle(
        region=reg_key,
        research_dir=rdir,
        min_days=min_days,
        pnl_dir=pdir,
        end_day=end_day,
    )
    with _CACHE_LOCK:
        if len(_ANCHOR_CACHE) > 32:
            _ANCHOR_CACHE.clear()
        _ANCHOR_CACHE[cache_key] = bundle
    return bundle


def clear_caches() -> None:
    """Clear in-memory bundle caches (useful for tests or after bulk anchor updates)."""
    with _CACHE_LOCK:
        _BOOK_CACHE.clear()
        _ANCHOR_CACHE.clear()


def _slice_series(series: dict | None, end_day: str | None) -> dict:
    if not isinstance(series, dict) or not series:
        return {}
    if not end_day:
        return series
    return {day: val for day, val in series.items() if day < end_day}


def _empty_local_self() -> dict:
    return {
        "available": False,
        "same_region_max": None,
        "same_region_est_platform": None,
        "same_region_closest": None,
        "same_region_peers": 0,
        "all_book_max": None,
        "all_book_est_platform": None,
        "all_book_closest": None,
        "peers_measured": 0,
        "top_same_region": [],
        "top_all": [],
    }


def _score_local_self(
    alpha_id: str | None,
    candidate: dict,
    book_bundle: dict,
    *,
    region: str | None = None,
    min_overlap: int = 60,
    platform_bias: float = 0.015,
    top_n: int = 3,
) -> dict:
    meta = book_bundle.get("meta") or {}
    series = book_bundle.get("series") or {}
    panel = book_bundle.get("panel")
    if not candidate:
        return _empty_local_self()

    if isinstance(panel, correlation.ReferencePanel):
        if len(panel) == 0 or (len(panel) == 1 and alpha_id in panel):
            return _empty_local_self()
        measured = panel.max_against(candidate, min_overlap=min_overlap, exclude=alpha_id)
    else:
        if not series:
            return _empty_local_self()
        peers = {aid: s for aid, s in series.items() if aid != alpha_id}
        if not peers:
            return _empty_local_self()
        measured = correlation.max_against(candidate, peers, min_overlap=min_overlap)
    rows = []
    for row in measured.get("all") or ():
        r_val = row.get("r")
        if r_val is None or not math.isfinite(r_val):
            continue
        pid = row["with"]
        p_reg = (meta.get(pid) or {}).get("region")
        rows.append({
            "alpha_id": pid,
            "region": p_reg,
            "corr": round(float(r_val), 4),
            "abs_corr": abs(float(r_val)),
            "overlap": row.get("n"),
        })

    rows.sort(key=lambda x: (-x["abs_corr"], x["alpha_id"]))
    reg_key = str(region).upper() if region else None
    same_rows = [r for r in rows if reg_key and r["region"] == reg_key]

    def _pack(sub):
        if not sub:
            return None, None, None, []
        top = sub[0]
        mx = round(top["abs_corr"], 4)
        est = round(min(1.0, mx + platform_bias), 4)
        compact = [
            {"alpha_id": r["alpha_id"], "region": r["region"], "corr": r["corr"]}
            for r in sub[:top_n]
        ]
        return mx, est, top["alpha_id"], compact

    all_max, all_est, all_cid, top_all = _pack(rows)
    sr_max, sr_est, sr_cid, top_sr = _pack(same_rows)

    return {
        "available": bool(rows),
        "same_region_max": sr_max,
        "same_region_est_platform": sr_est,
        "same_region_closest": sr_cid,
        "same_region_peers": len(same_rows),
        "all_book_max": all_max,
        "all_book_est_platform": all_est,
        "all_book_closest": all_cid,
        "peers_measured": len(rows),
        "top_same_region": top_sr,
        "top_all": top_all,
    }


def _r4(val):
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return round(float(val), 4)
    return val


def _compact_prod(tri: dict | None) -> dict:
    if not isinstance(tri, dict):
        return {
            "available": False,
            "triangulated_prod": None,
            "exact_lower": None,
            "exact_upper": None,
            "pred_low_90": None,
            "pred_high_90": None,
            "max_projected_prod": None,
            "prod_risk_tier": None,
            "virgin_unexplored": None,
            "prod_coverage_status": "NO_ANCHORS",
            "provably_dead": None,
            "provably_safe": None,
            "nearest_anchor": None,
            "nearest_r": None,
            "anchors_matched": 0,
        }
    return {
        "available": True,
        "triangulated_prod": _r4(tri.get("triangulated_prod")),
        "exact_lower": _r4(tri.get("exact_lower")),
        "exact_upper": _r4(tri.get("exact_upper")),
        "pred_low_90": _r4(tri.get("pred_low_90")),
        "pred_high_90": _r4(tri.get("pred_high_90")),
        "max_projected_prod": _r4(tri.get("max_projected_prod")),
        "prod_risk_tier": tri.get("prod_risk_tier"),
        "virgin_unexplored": tri.get("virgin_unexplored"),
        "prod_coverage_status": tri.get("prod_coverage_status"),
        "provably_dead": tri.get("provably_dead"),
        "provably_safe": tri.get("provably_safe"),
        "nearest_anchor": tri.get("nearest_anchor"),
        "nearest_r": _r4(tri.get("nearest_r")),
        "anchors_matched": tri.get("anchors_matched", 0),
        "top_anchors": tri.get("top_anchors") or [],
    }


def score_pnl_local_corr(
    alpha_id: str | None,
    pnl_series: dict | None,
    *,
    region: str | None = None,
    research_dir=None,
    pnl_dir=None,
    end_day: str | None = None,
    min_overlap: int = 60,
    prod_threshold: float = 0.70,
    platform_bias: float = 0.015,
    book_bundle: dict | None = None,
    anchor_bundle: dict | None = None,
    prod_triangulation=_UNSET,
) -> dict | None:
    """Compute local self-correlation and local PROD-correlation from a daily PnL series.

    Strictly honors ``end_day`` (exclusive) when provided so pre-freeze training views
    never touch test-period PnL. Runs 100% offline with zero network calls.
    When ``prod_triangulation`` is supplied and ``end_day`` is ``None``, the precomputed
    triangulation result (including ``None``) is reused without re-running triangulation.
    """
    candidate = _slice_series(pnl_series, end_day)
    if len(candidate) < min_overlap:
        return None

    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    pdir = Path(pnl_dir) if pnl_dir is not None else (rdir / "pnl")
    reg_key = str(region).upper() if region else None

    if book_bundle is None:
        book_bundle = load_book_bundle(
            research_dir=rdir,
            pnl_dir=pdir,
            min_days=min_overlap,
            end_day=end_day,
        )
    use_precomputed_tri = (prod_triangulation is not _UNSET) and (end_day is None)
    if not use_precomputed_tri and anchor_bundle is None:
        anchor_bundle = load_anchor_bundle_cached(
            region=reg_key,
            research_dir=rdir,
            pnl_dir=pdir,
            min_days=min_overlap,
            end_day=end_day,
        )

    local_self = _score_local_self(
        alpha_id,
        candidate,
        book_bundle,
        region=reg_key,
        min_overlap=min_overlap,
        platform_bias=platform_bias,
    )
    if use_precomputed_tri:
        tri = prod_triangulation
    else:
        tri = crowd_proxy.triangulate_series(
            alpha_id,
            candidate,
            anchor_bundle,
            min_overlap=min_overlap,
            prod_threshold=prod_threshold,
        )
    local_prod = _compact_prod(tri)
    return {
        "alpha_id": alpha_id,
        "region": reg_key,
        "scope": "train" if end_day else "full",
        **({"end_day": end_day} if end_day else {}),
        "pnl_points": len(candidate),
        "local_self": local_self,
        "local_prod": local_prod,
    }


def score_cached_local_corr(
    alpha_id: str,
    *,
    region: str | None = None,
    research_dir=None,
    pnl_dir=None,
    end_day: str | None = None,
    min_overlap: int = 60,
    prod_threshold: float = 0.70,
) -> dict | None:
    """Score one alpha strictly from local cached PnL (0 network calls)."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    pdir = Path(pnl_dir) if pnl_dir is not None else (rdir / "pnl")
    if not pdir.exists():
        return None
    smap = pnl_snapshot.load_series_map(pdir, [alpha_id], end_day=end_day)
    series = smap.get(alpha_id)
    if not series:
        return None
    return score_pnl_local_corr(
        alpha_id,
        series,
        region=region,
        research_dir=rdir,
        pnl_dir=pdir,
        end_day=end_day,
        min_overlap=min_overlap,
        prod_threshold=prod_threshold,
    )


def fetch_pnl_and_local_corr(
    session,
    alpha_id: str,
    *,
    region: str | None = None,
    research_dir=None,
    pnl_dir=None,
    end_day: str | None = None,
    max_age_hours: float = 24.0,
    max_wait_seconds: float = 25.0,
    report: dict | None = None,
    deadline=None,
    min_overlap: int = 60,
    prod_threshold: float = 0.70,
):
    """Fetch daily PnL (using local cache first) and immediately compute local self & prod corr.

    Returns ``(pnl_series, local_corr_dict)``. Never touches BRAIN's correlation endpoints.
    """
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    pdir = Path(pnl_dir) if pnl_dir is not None else (rdir / "pnl")
    pdir.mkdir(parents=True, exist_ok=True)
    pnl = ml.fetch_daily_pnl(
        session,
        alpha_id,
        cache_dir=pdir,
        max_age_hours=max_age_hours,
        report=report,
        max_wait_seconds=max_wait_seconds,
        deadline=deadline,
    )
    lc = None
    if isinstance(pnl, dict) and len(pnl) >= min_overlap:
        try:
            lc = score_pnl_local_corr(
                alpha_id,
                pnl,
                region=region,
                research_dir=rdir,
                pnl_dir=pdir,
                end_day=end_day,
                min_overlap=min_overlap,
                prod_threshold=prod_threshold,
            )
        except Exception:
            lc = None
    if isinstance(report, dict) and lc is not None:
        report["local_corr"] = lc
    return pnl, lc


def compact_summary(lc: dict | None) -> dict:
    """Extract flat display fields for summary tables (runs --flat, harvest best_per_run)."""
    if not isinstance(lc, dict):
        return {}
    ls = lc.get("local_self") or {}
    lp = lc.get("local_prod") or {}
    self_val = ls.get("same_region_max") if ls.get("same_region_max") is not None else ls.get("all_book_max")
    return {
        "local_self_same_region": ls.get("same_region_max"),
        "local_self_all": ls.get("all_book_max"),
        "local_self_max": self_val,
        "local_self_closest": ls.get("same_region_closest") or ls.get("all_book_closest"),
        "local_prod_est": lp.get("triangulated_prod"),
        "local_prod_proj": lp.get("max_projected_prod"),
        "local_prod_low_90": lp.get("pred_low_90"),
        "local_prod_high_90": lp.get("pred_high_90"),
        "local_prod_tier": lp.get("prod_risk_tier"),
        "local_prod_virgin": lp.get("virgin_unexplored"),
        "local_prod_coverage": lp.get("prod_coverage_status"),
        "local_prod_nearest": lp.get("nearest_anchor"),
        "local_prod_nearest_r": lp.get("nearest_r"),
    }
