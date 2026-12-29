"""Unified offline Book-Marginal Value (Delta V_book) kernel for pre-sim and post-sim decisions.

Replaces single-alpha pass-bar heuristics (isolated ``Sharpe >= 1.58``) with an explicit,
100%-offline marginal contribution score against the live Consultant book across 5 axes:
  1. Official BRAIN Pyramid Gap & Theme Multiplier (``GAP_2/3 > GAP_1/3 > BLANK_0/3 > LIT``,
     penalizing broken ``effective == 0`` pyramids, reading ``pyramid-gaps-live.json``);
  2. GrandMaster OOS Survival & Cost Robustness (``margin / breakeven`` tier + ``10bp`` net Sharpe);
  3. Consultant-Book Portfolio Marginal Sharpe & Subspace Orthogonality (``delta_s_vol``, ``rho_book``,
     ``max_peer_r`` against cached Consultant-only book PnL);
  4. Account ``meanProdCorrelation`` Pull (``leaderboard.meanProdCorrelation - prod_est``, rewarding
     candidates that pull down account crowding and penalizing ``> mean_prod`` / ``>= 0.70``);
  5. Osmosis & Value-Factor ``IC/IS`` Retention Gain (``turnover <= 20%`` and ``ic_ret >= 0.70``).

Zero network calls. Respects ``end_day`` training cutoffs whenever the Train/Test firewall is closed.
"""

from __future__ import annotations

import math
from pathlib import Path
import threading
from typing import Any

import numpy as np

import cache_store
import pnl_panel
import research_paths

from . import consultant_scope, local_corr

BREAKEVEN_BP: dict[str, float] = {
    "USA": 10.8,
    "EUR": 10.8,
    "GLB": 16.2,
    "CHN": 16.2,
    "ASI": 16.2,
    "JPN": 16.2,
    "IND": 16.2,
    "KOR": 16.2,
    "TWN": 16.2,
    "HKG": 16.2,
}
DEFAULT_BREAKEVEN_BP = 16.2
DEFAULT_ACCOUNT_MEAN_PROD = 0.62

_CTX_LOCK = threading.Lock()
_CTX_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def _mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def _finite(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fv = float(val)
    return fv if math.isfinite(fv) else None


def clear_caches() -> None:
    """Clear in-memory cached book marginal contexts."""
    with _CTX_LOCK:
        _CTX_CACHE.clear()


def resolve_pyramid_status(
    region: str | None,
    category: str | None,
    pyramid_snapshot: dict[str, Any] | None,
    *,
    delay: int = 1,
    explicit_pyramid: str | None = None,
) -> dict[str, Any]:
    """Classify target pyramid into ``GAP_2/3``, ``GAP_1/3``, ``BLANK_0/3``, or ``LIT`` from official snapshot."""
    snap = pyramid_snapshot if isinstance(pyramid_snapshot, dict) else {}
    lit_map = snap.get("lit") or {}
    two_map = snap.get("two_of_three") or {}
    one_map = snap.get("one_of_three") or {}
    mult_map = snap.get("multipliers") or {}

    if explicit_pyramid and "/" in str(explicit_pyramid):
        pyr_key = str(explicit_pyramid).strip().upper().replace("-", "/")
    else:
        reg = str(region or "").strip().upper()
        cat = str(category or "").strip().upper()
        pyr_key = f"{reg}/D{int(delay)}/{cat}" if (reg and cat and cat != "UNKNOWN") else ""

    if not pyr_key or not snap:
        return {
            "pyramid": pyr_key or None,
            "status": "UNKNOWN",
            "current_count": None,
            "official_multiplier": None,
            "gap_bonus": 0.0,
            "gap_mult": 1.0,
        }

    off_mult = _finite(mult_map.get(pyr_key))
    if pyr_key in two_map:
        return {
            "pyramid": pyr_key,
            "status": "GAP_2/3",
            "current_count": 2,
            "official_multiplier": off_mult,
            "gap_bonus": 0.65,
            "gap_mult": 1.45,
        }
    if pyr_key in one_map:
        return {
            "pyramid": pyr_key,
            "status": "GAP_1/3",
            "current_count": 1,
            "official_multiplier": off_mult,
            "gap_bonus": 0.35,
            "gap_mult": 1.24,
        }
    if pyr_key in lit_map:
        cnt = int(lit_map[pyr_key])
        return {
            "pyramid": pyr_key,
            "status": f"LIT({cnt})",
            "current_count": cnt,
            "official_multiplier": off_mult,
            "gap_bonus": 0.0,
            "gap_mult": 0.85,
        }
    return {
        "pyramid": pyr_key,
        "status": "BLANK_0/3",
        "current_count": 0,
        "official_multiplier": off_mult,
        "gap_bonus": 0.22,
        "gap_mult": 1.12,
    }


def _first_finite(*values: Any) -> float | None:
    """Return the first finite numeric value (preserving ``0.0``), or ``None``."""
    for val in values:
        fv = _finite(val)
        if fv is not None:
            return fv
    return None


def _resolve_turnover_pct(cand: dict[str, Any]) -> tuple[float | None, float]:
    """Return ``(observed_turnover_pct_or_None, effective_turnover_pct)`` without double-scaling."""
    pct_val = _first_finite(cand.get("turnover_pct"), cand.get("TO"))
    if pct_val is not None:
        return pct_val, pct_val
    dec_val = _first_finite(cand.get("turnover"), cand.get("train_turnover"))
    if dec_val is not None:
        scaled = dec_val * 100.0 if abs(dec_val) <= 2.0 else dec_val
        return scaled, scaled
    return None, 20.0


def _resolve_margin_bps(cand: dict[str, Any]) -> float:
    """Return margin in basis points without double-scaling fractional bp values."""
    bps_val = _first_finite(cand.get("margin_bps"), cand.get("M"))
    if bps_val is not None:
        return bps_val
    dec_val = _first_finite(cand.get("margin"), cand.get("train_margin"))
    if dec_val is not None:
        return dec_val * 10000.0 if abs(dec_val) < 0.5 else dec_val
    return 10.0


def load_book_context(
    research_dir: str | Path | None = None,
    *,
    end_day: str | None = None,
    include_pnl_panel: bool = True,
) -> dict[str, Any]:
    """Load and mtime-cache Consultant state, official pyramid gaps, and active book PnL panel."""
    rdir = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    cons_path = consultant_scope.consultant_state_path(rdir)
    pyr_path = consultant_scope.pyramid_snapshot_path(rdir)
    reg_path = rdir / "alpha-registry.jsonl"
    snap_path = rdir / "alpha-registry.jsonl.platform.json"
    pnl_meta_path = rdir / "pnl" / "meta.sqlite"
    key = (
        str(rdir),
        end_day,
        include_pnl_panel,
        _mtime_ns(cons_path),
        _mtime_ns(pyr_path),
        _mtime_ns(reg_path) if include_pnl_panel else 0,
        _mtime_ns(snap_path) if include_pnl_panel else 0,
        _mtime_ns(pnl_meta_path) if include_pnl_panel else 0,
    )
    with _CTX_LOCK:
        hit = _CTX_CACHE.get(key)
        if hit is not None:
            return hit

    c_state = consultant_scope.load_consultant_state(rdir)
    pyr_snap, pyr_err = cache_store.load_json(pyr_path)
    if pyr_err or not isinstance(pyr_snap, dict):
        pyr_snap = {}

    book_bundle = (
        local_corr.load_book_bundle(research_dir=rdir, pnl_dir=rdir / "pnl", end_day=end_day)
        if include_pnl_panel
        else {"meta": {}, "series": {}}
    )
    series_map = book_bundle.get("series") or {}
    book_ids = sorted(series_map.keys())

    panel = None
    if include_pnl_panel and book_ids:
        try:
            panel = pnl_panel.build_book_panel(book_ids, series_map)
        except Exception:
            panel = None

    lb = c_state.get("leaderboard") if isinstance(c_state.get("leaderboard"), dict) else {}
    mean_prod = _first_finite(lb.get("meanProdCorrelation"))
    if mean_prod is None:
        mean_prod = DEFAULT_ACCOUNT_MEAN_PROD
    reg_counts: dict[str, int] = {}
    for info in (book_bundle.get("meta") or {}).values():
        reg = str((info or {}).get("region") or "").upper()
        if reg:
            reg_counts[reg] = reg_counts.get(reg, 0) + 1

    ctx = {
        "research_dir": rdir,
        "end_day": end_day,
        "consultant_state": c_state,
        "pyramid_snapshot": pyr_snap,
        "account_mean_prod": mean_prod,
        "book_region_counts": reg_counts,
        "book_ids": book_ids,
        "panel": panel,
    }
    with _CTX_LOCK:
        if len(_CTX_CACHE) > 16:
            _CTX_CACHE.clear()
        _CTX_CACHE[key] = ctx
    return ctx


def _compute_panel_delta(
    pnl_series: dict[str, float] | None,
    panel: Any,
    *,
    end_day: str | None = None,
    min_overlap: int = 120,
) -> dict[str, float | None]:
    """Compute exact vol-weighted portfolio Sharpe delta and peer correlation against BookPanel."""
    if not pnl_series or panel is None or not getattr(panel, "book_ids", None):
        return {"delta_s_vol": None, "rho_book_vol": None, "max_peer_r": None}
    dates = panel.dates
    date_idx = panel.date_to_idx
    common = [d for d in dates if d in pnl_series and (not end_day or d < end_day)]
    if len(common) < min_overlap:
        return {"delta_s_vol": None, "rho_book_vol": None, "max_peer_r": None}

    c_vec = np.fromiter((float(pnl_series[d]) for d in common), dtype=np.float64, count=len(common))
    _, c_std, _ = pnl_panel.series_sample_stats(c_vec)
    if c_std <= 0.0:
        return {"delta_s_vol": None, "rho_book_vol": None, "max_peer_r": None}

    n_book = len(panel.book_ids)
    if len(common) == len(dates):
        pv = panel.port_vol
        b_sub = panel.raw.T
        peer_corrs = pnl_panel.peer_correlations(
            c_vec,
            b_sub,
            b_centered=None if panel.centered is None else panel.centered.T,
            b_norms=panel.norms,
        )
    else:
        idxs = np.fromiter((date_idx[d] for d in common), dtype=np.intp, count=len(common))
        pv = panel.port_vol[idxs]
        b_sub = panel.raw.T[:, idxs]
        peer_corrs = pnl_panel.peer_correlations(c_vec, b_sub)

    _, _, sv0 = pnl_panel.series_sample_stats(pv)
    c_vol = c_vec / c_std
    new_pv = (n_book * pv + c_vol) / (n_book + 1)
    _, _, sv1 = pnl_panel.series_sample_stats(new_pv)
    rho_b = pnl_panel.pearson_1d(c_vol, pv)
    max_peer = float(np.max(np.abs(peer_corrs))) if len(peer_corrs) else None
    return {
        "delta_s_vol": round(float(sv1 - sv0), 5),
        "rho_book_vol": round(float(rho_b), 4),
        "max_peer_r": round(max_peer, 4) if max_peer is not None else None,
    }


def score_postsim_candidate(
    cand: dict[str, Any],
    *,
    pnl_series: dict[str, float] | None = None,
    ctx: dict[str, Any] | None = None,
    research_dir: str | Path | None = None,
    end_day: str | None = None,
) -> dict[str, Any]:
    """Compute unified post-simulation ``delta_v_book`` and 5-axis breakdown for one candidate."""
    c_ctx = ctx if ctx is not None else load_book_context(research_dir, end_day=end_day)
    reg = str(cand.get("region") or cand.get("reg") or "USA").strip().upper()
    delay = int(cand.get("delay") if cand.get("delay") is not None else 1)
    cat = cand.get("category") or cand.get("ds_category")
    explicit_pyr = cand.get("pyramid")

    sharpe_v = _first_finite(cand.get("sharpe"), cand.get("S"), cand.get("train_sharpe"))
    sharpe = sharpe_v if sharpe_v is not None else 0.0
    fitness_v = _first_finite(cand.get("fitness"), cand.get("F"), cand.get("train_fitness"))
    fitness = fitness_v if fitness_v is not None else 0.0
    observed_to_pct, turnover_pct = _resolve_turnover_pct(cand)
    margin_bps = _resolve_margin_bps(cand)

    ops = _first_finite(cand.get("ops"), cand.get("operator_count"))
    nfail = int(cand.get("nfail") if cand.get("nfail") is not None else (cand.get("n_submission_fails") or 0))

    # 1. Pyramid Gap & Incentive Multiplier
    pyr_info = resolve_pyramid_status(
        reg, cat, c_ctx.get("pyramid_snapshot"), delay=delay, explicit_pyramid=explicit_pyr
    )
    pyr_eff = cand.get("pyr_eff")
    theme_mult = _first_finite(cand.get("theme_mult"))
    if theme_mult is None:
        theme_mult = 1.0
    pyr_mult = _first_finite(cand.get("pyr_mult"), pyr_info["official_multiplier"])
    if pyr_mult is None:
        pyr_mult = 1.0
    eff_mult = max(theme_mult, pyr_mult, 1.0)
    pp_bonus = 0.16 if (ops is not None and ops <= 8 and delay == 1) else 0.0
    broken_pyr_pen = -0.80 if (pyr_eff is not None and int(pyr_eff) == 0) else 0.0
    incentive_comp = 0.45 * (eff_mult - 1.0) + pyr_info["gap_bonus"] + pp_bonus + broken_pyr_pen

    # 2. GM OOS Margin/Breakeven Survival & Net 10bp Sharpe
    be = BREAKEVEN_BP.get(reg, DEFAULT_BREAKEVEN_BP)
    margin_be = margin_bps / be if be > 0 else 1.0
    net_s_10bp = sharpe * (1.0 - 10.0 / margin_bps) if margin_bps > 0 else -1.0
    if margin_be < 1.0:
        oos_comp = -0.55 + 0.35 * max(0.0, margin_be)
    elif margin_be < 2.0:
        oos_comp = 0.15 + 0.45 * (margin_be - 1.0)
    else:
        oos_comp = 0.60 + 0.12 * min(2.0, margin_be - 2.0)
    oos_comp += 0.18 * min(2.5, max(-1.0, (net_s_10bp - 1.0)))

    reg_s_bar = 2.08 if reg == "CHN" else 1.58
    gate_pen = 0.0
    if nfail > 0:
        gate_pen -= min(1.40, 0.45 * nfail)
    if sharpe < reg_s_bar or fitness < 1.0:
        gate_pen -= 0.40

    # 3. Consultant-Book Portfolio Marginal Sharpe & Orthogonality
    delta_s_vol = _finite(cand.get("delta_s_vol"))
    rho_book = _finite(cand.get("rho_book_vol"))
    max_peer_r = _first_finite(
        cand.get("max_peer_r"),
        cand.get("local_self_same_region"),
        cand.get("local_self_max"),
        cand.get("self_corr"),
    )

    if delta_s_vol is None and pnl_series is not None:
        p_res = _compute_panel_delta(pnl_series, c_ctx.get("panel"), end_day=end_day)
        delta_s_vol = p_res["delta_s_vol"]
        rho_book = p_res["rho_book_vol"]
        if max_peer_r is None:
            max_peer_r = p_res["max_peer_r"]

    if delta_s_vol is not None:
        # With ~100 book members, +0.010 dS_vol is strong, +0.025 is stellar
        orth_comp = max(-0.70, min(1.05, 32.0 * delta_s_vol))
    elif max_peer_r is not None:
        orth_est = math.sqrt(max(0.0, 1.0 - min(1.0, max_peer_r) ** 2))
        orth_comp = 0.45 * (orth_est - 0.65) * max(0.5, min(2.0, sharpe / 1.8))
    else:
        orth_comp = 0.0

    if max_peer_r is not None and abs(max_peer_r) >= 0.70:
        orth_comp -= 1.15
    elif max_peer_r is not None and abs(max_peer_r) >= 0.62:
        orth_comp -= 0.30

    # 4. Account meanProdCorrelation Pull + SphericalProdModel Kriging Bounds
    provably_dead = bool(cand.get("provably_dead"))
    provably_safe = bool(cand.get("provably_safe"))
    prod_est = _first_finite(
        cand.get("prod_corr"),
        cand.get("live_prod_max"),
        cand.get("triangulated_prod"),
        cand.get("local_prod_est"),
        cand.get("pred_prod"),
    )
    if prod_est is None and pnl_series is not None:
        try:
            from . import crowd_proxy
            ab = local_corr.load_anchor_bundle_cached(
                region=reg,
                research_dir=c_ctx.get("research_dir"),
                pnl_dir=Path(c_ctx["research_dir"]) / "pnl",
                end_day=end_day,
            )
            sliced = {d: v for d, v in pnl_series.items() if not end_day or d < end_day}
            tri = crowd_proxy.triangulate_series(cand.get("alpha_id") or cand.get("id"), sliced, ab)
            if isinstance(tri, dict):
                prod_est = _first_finite(tri.get("triangulated_prod"), tri.get("max_projected_prod"))
                provably_dead = provably_dead or bool(tri.get("provably_dead"))
                provably_safe = provably_safe or bool(tri.get("provably_safe"))
        except Exception:
            pass
    acc_mean_prod = _first_finite(c_ctx.get("account_mean_prod"))
    if acc_mean_prod is None:
        acc_mean_prod = DEFAULT_ACCOUNT_MEAN_PROD
    if provably_dead or (prod_est is not None and prod_est >= 0.70):
        prod_comp = -1.55
    elif prod_est is None:
        prod_comp = 0.0
    elif prod_est <= acc_mean_prod:
        prod_comp = min(0.65, 1.80 * (acc_mean_prod - prod_est)) + (0.10 if provably_safe else 0.0)
    else:
        # Above account mean_prod (0.6226..0.70): drags Value Factor unless unlocking a gap pyramid
        gap_relief = 0.55 if pyr_info["status"] in {"GAP_2/3", "GAP_1/3", "BLANK_0/3"} and prod_est < 0.65 else 1.0
        prod_comp = -2.40 * (prod_est - acc_mean_prod) * gap_relief + (0.06 if provably_safe else 0.0)

    # 5. Osmosis Basket & IC/IS Retention Gain
    ic_ret = _first_finite(cand.get("ic_ret"), cand.get("ic_retention"))
    osm_comp = 0.0
    if observed_to_pct is not None:
        if observed_to_pct <= 20.0:
            osm_comp += 0.14
        elif observed_to_pct > 35.0:
            osm_comp -= 0.15
    if ic_ret is not None:
        if ic_ret >= 0.75:
            osm_comp += 0.18
        elif ic_ret < 0.45:
            osm_comp -= 0.25
    reg_cnt = int((c_ctx.get("book_region_counts") or {}).get(reg, 0))
    if reg in {"CHN", "ASI", "JPN", "IND"} and reg_cnt < 15:
        osm_comp += 0.12

    total = round(1.0 + incentive_comp + oos_comp + orth_comp + prod_comp + osm_comp + gate_pen, 4)

    if (
        gate_pen <= -0.45
        or provably_dead
        or (prod_est is not None and prod_est >= 0.70)
        or (max_peer_r is not None and abs(max_peer_r) >= 0.70)
    ):
        tier = "BOOK_DILUTIVE_OR_BLOCKED"
    elif total >= 2.10:
        tier = "BOOK_STAR"
    elif total >= 1.45:
        tier = "BOOK_ADDITIVE"
    elif pyr_info["status"] in {"GAP_2/3", "GAP_1/3"} and total >= 1.05:
        tier = "PYRAMID_FILLER"
    else:
        tier = "MARGINAL_WEAK"

    return {
        "delta_v_book": total,
        "tier": tier,
        "pyramid": pyr_info["pyramid"],
        "pyramid_status": pyr_info["status"],
        "eff_mult": round(eff_mult, 2),
        "margin_be": round(margin_be, 2),
        "net_s_10bp": round(net_s_10bp, 2),
        "delta_s_vol": delta_s_vol,
        "rho_book_vol": rho_book,
        "max_peer_r": max_peer_r,
        "prod_est": round(prod_est, 4) if prod_est is not None else None,
        "account_mean_prod": round(acc_mean_prod, 4),
        "components": {
            "incentive_and_pyramid": round(incentive_comp, 4),
            "oos_margin_survival": round(oos_comp, 4),
            "book_orthogonality": round(orth_comp, 4),
            "mean_prod_pull": round(prod_comp, 4),
            "osmosis_ic_gain": round(osm_comp, 4),
            "gate_penalty": round(gate_pen, 4),
        },
    }


def compute_presim_book_multiplier(
    *,
    region: str,
    category: str | None,
    pred_prod: float,
    delay: int = 1,
    explicit_pyramid: str | None = None,
    dataset_prior: dict[str, Any] | None = None,
    ctx: dict[str, Any] | None = None,
    research_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute pre-simulation book-marginal multiplier combining official pyramid gap,
    Consultant ``meanProdCorrelation`` pull, and dataset empirical IS/OS & Margin/BE priors."""
    c_ctx = ctx if ctx is not None else load_book_context(research_dir, include_pnl_panel=False)
    pyr_info = resolve_pyramid_status(
        region, category, c_ctx.get("pyramid_snapshot"), delay=delay, explicit_pyramid=explicit_pyramid
    )
    acc_mean_prod = float(c_ctx.get("account_mean_prod") or DEFAULT_ACCOUNT_MEAN_PROD)
    if math.isfinite(pred_prod):
        if pred_prod <= acc_mean_prod:
            prod_pull_mult = 1.0 + min(0.32, 0.90 * (acc_mean_prod - pred_prod))
        else:
            prod_pull_mult = max(0.30, 1.0 - 1.80 * (pred_prod - acc_mean_prod))
    else:
        prod_pull_mult = 1.0

    emp = dataset_prior or {}
    emp_mult = 1.0
    if emp.get("low_duration_blocked"):
        emp_mult *= 0.20
    os_ret = _finite(emp.get("mean_os_retention"))
    if os_ret is not None:
        emp_mult *= max(0.55, min(1.28, 0.80 + 0.38 * os_ret))
    mbe = _finite(emp.get("mean_margin_be"))
    if mbe is not None:
        emp_mult *= 0.65 if mbe < 0.95 else (1.14 if mbe >= 1.8 else 1.0)

    book_mult = float(pyr_info["gap_mult"]) * prod_pull_mult * emp_mult
    return {
        "pyramid": pyr_info["pyramid"],
        "pyramid_status": pyr_info["status"],
        "official_pyramid_mult": pyr_info["official_multiplier"],
        "pyramid_gap_mult": round(float(pyr_info["gap_mult"]), 3),
        "prod_pull_mult": round(prod_pull_mult, 3),
        "dataset_prior_mult": round(emp_mult, 3),
        "book_marginal_mult": round(book_mult, 4),
    }
