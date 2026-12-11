"""Offline PROD-crowding proxy (regional PnL PCA + PROD anchors) and dead-signal resurrection."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

import machine_lib as ml
import pnl_store
import research_paths

from .runtime import CliError, with_session


ANCHORS_FILENAME = "prod-anchors.json"


def anchors_path(research_dir=None):
    """Return path to the workspace-local PROD anchor calibration file."""
    base = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    return base / ANCHORS_FILENAME


def load_prod_anchors(research_dir=None):
    """Load recorded UI/API PROD correlation anchors from the research directory."""
    path = anchors_path(research_dir)
    if not path.exists():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    anchors = doc.get("anchors") if isinstance(doc, dict) else None
    return dict(anchors) if isinstance(anchors, dict) else {}


def save_prod_anchors(anchors, research_dir=None):
    """Persist PROD correlation anchors atomically into the research directory."""
    path = anchors_path(research_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "anchors": dict(sorted(anchors.items())),
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def spherical_prod_lower_bound(r_xy, prod_y):
    """Exact spherical triangle-inequality LOWER bound on PROD(x) from anchor y.

    In unit-normalized PnL space, correlation r = cos(theta). If anchor y has
    max correlation `prod_y` with some prod alpha q*, then:
        theta(x, q*) <= arccos(|r_xy|) + arccos(prod_y)
    so PROD(x) >= cos(min(pi, theta_x + theta_y)).
    """
    r_abs = min(1.0, max(0.0, abs(float(r_xy))))
    p_val = min(1.0, max(0.0, float(prod_y)))
    theta = math.acos(r_abs) + math.acos(p_val)
    if theta >= math.pi:
        return -1.0
    return math.cos(theta)


def spherical_prod_upper_bound(r_xy, prod_y):
    """Exact spherical triangle-inequality UPPER bound on PROD(x) from anchor y.

    Because PROD(x) = max_{q in P} <x, q> is 1-Lipschitz in geodesic distance on
    the unit sphere, for every q in P:
        theta(x, q) >= max(0, theta(y, q) - theta(x, y)) >= max(0, arccos(prod_y) - arccos(|r_xy|))
    so PROD(x) <= cos(max(0, arccos(prod_y) - arccos(|r_xy|))).
    """
    r_abs = min(1.0, max(0.0, abs(float(r_xy))))
    p_val = min(1.0, max(0.0, float(prod_y)))
    theta = max(0.0, math.acos(p_val) - math.acos(r_abs))
    return math.cos(theta)


class SphericalProdModel:
    """Self-calibrating Spherical Gaussian Process + Exact Triangle-Inequality PROD interval model.

    Combines:
      1. Exact theorem-guaranteed interval ``[exact_lower, exact_upper]`` via symmetrical
         spherical triangle inequalities across all regional anchors.
      2. Anchor-subspace projection ``R^2_anc = r^T G^+ r`` measuring how much of the
         candidate lies in the already-mapped anchor span.
      3. Spherical Matérn-1/2 (exponential geodesic) Gaussian Process regression over the
         anchor Gram matrix ``K_ij = exp(-arccos(|G_ij|) / ell)`` (automatically de-duplicating
         collinear anchors!), yielding a calibrated 90% predictive interval ``[pred_low, pred_high]``
         clamped to ``[exact_lower, exact_upper]``.
    """

    def __init__(self, anchor_ids, gram, y_prod, tail_densities=None, *, length_scale=0.65, noise_var=0.0025):
        self.anchor_ids = list(anchor_ids)
        self.gram = np.asarray(gram, dtype=np.float64)
        self.y_prod = np.asarray(y_prod, dtype=np.float64)
        self.tail_densities = list(tail_densities) if tail_densities is not None else [None] * len(self.anchor_ids)
        self.m = len(self.anchor_ids)
        self.prior_mean = float(np.mean(self.y_prod)) if self.m > 0 else 0.70
        self.prior_var = max(0.005, float(np.var(self.y_prod))) if self.m > 1 else 0.0225
        self.length_scale = float(length_scale)
        self.noise_var = float(noise_var)

        # Calibrate (length_scale, noise_var) via analytic Leave-One-Out CV when m >= 5.
        self.loo_rmse = None
        self.loo_coverage_90 = None
        if self.m >= 2:
            self._fit()

    def _kernel_matrix(self, abs_corr_mat, ell):
        clipped = np.clip(abs_corr_mat, 0.0, 1.0)
        theta = np.arccos(clipped)
        return self.prior_var * np.exp(-theta / max(0.10, float(ell)))

    def _fit(self):
        abs_g = np.abs(self.gram)
        y_centered = self.y_prod - self.prior_mean
        best_score = float("inf")
        best_params = (self.length_scale, self.noise_var)
        best_loo = (None, None)

        grid_ell = (0.35, 0.55, 0.80, 1.15) if self.m >= 5 else (self.length_scale,)
        grid_nv = (0.001, 0.0025, 0.006, 0.015) if self.m >= 5 else (self.noise_var,)

        for ell in grid_ell:
            K = self._kernel_matrix(abs_g, ell)
            for nv in grid_nv:
                C = K + (nv + 1e-6) * np.eye(self.m)
                try:
                    C_inv = np.linalg.inv(C)
                except np.linalg.LinAlgError:
                    continue
                alpha = C_inv @ y_centered
                diag = np.diag(C_inv)
                if np.any(diag <= 1e-12):
                    continue
                # Exact analytic GP Leave-One-Out residuals & predictive variances.
                loo_err = alpha / diag
                loo_var = np.maximum(1e-6, 1.0 / diag)
                rmse = float(np.sqrt(np.mean(loo_err ** 2)))
                z_scores = np.abs(loo_err) / np.sqrt(loo_var)
                cov90 = float(np.mean(z_scores <= 1.645))
                if rmse < best_score:
                    best_score = rmse
                    best_params = (ell, nv)
                    best_loo = (round(rmse, 4), round(cov90, 3))

        self.length_scale, self.noise_var = best_params
        self.loo_rmse, self.loo_coverage_90 = best_loo
        K = self._kernel_matrix(abs_g, self.length_scale)
        C = K + (self.noise_var + 1e-6) * np.eye(self.m)
        self._C_inv = np.linalg.inv(C)
        self._alpha = self._C_inv @ y_centered
        # Regularized pseudoinverse of anchor Gram matrix for subspace R^2.
        self._G_pinv = np.linalg.pinv(self.gram, rcond=1e-3)

    def predict(self, corr_vec, *, r2_pca=None, prod_threshold=0.70, exclude_index=None):
        """Estimate exact bounds and calibrated 90% GP predictive interval for a candidate."""
        r = np.asarray(corr_vec, dtype=np.float64)
        mask = np.ones(self.m, dtype=bool)
        if exclude_index is not None and 0 <= exclude_index < self.m:
            mask[exclude_index] = False
        idx = np.where(mask)[0]
        if idx.size == 0:
            return summarize_anchor_hits([], r2_pca=r2_pca, prod_threshold=prod_threshold)

        r_sub = np.clip(r[idx], -1.0, 1.0)
        y_sub = self.y_prod[idx]
        abs_r = np.abs(r_sub)

        # 1. Exact symmetrical spherical triangle-inequality bounds.
        lbs = np.array([spherical_prod_lower_bound(rv, pv) for rv, pv in zip(r_sub, y_sub)])
        ubs = np.array([spherical_prod_upper_bound(rv, pv) for rv, pv in zip(r_sub, y_sub)])
        exact_lb = float(np.max(lbs))
        exact_ub = float(np.min(ubs))
        if exact_lb > exact_ub:
            # Tiny numerical slack if two anchors have minor sample-window mismatch.
            mid = 0.5 * (exact_lb + exact_ub)
            exact_lb = min(exact_lb, mid)
            exact_ub = max(exact_ub, mid)

        # 2. Subspace projection R^2 onto anchor span.
        if exclude_index is None and self.m >= 2:
            subspace_r2 = float(np.clip(r @ self._G_pinv @ r, 0.0, 1.0))
        elif idx.size >= 1:
            g_sub = self.gram[np.ix_(idx, idx)]
            subspace_r2 = float(np.clip(r_sub @ np.linalg.pinv(g_sub, rcond=1e-3) @ r_sub, 0.0, 1.0))
        else:
            subspace_r2 = 0.0

        # 3. Spherical GP posterior mean and std.
        if self.m >= 2 and exclude_index is None:
            k_star = self.prior_var * np.exp(-np.arccos(abs_r) / max(0.10, self.length_scale))
            gp_mean = self.prior_mean + float(k_star @ self._alpha)
            gp_var = max(1e-6, self.prior_var + self.noise_var - float(k_star @ self._C_inv @ k_star))
        elif idx.size >= 2:
            g_sub = np.abs(self.gram[np.ix_(idx, idx)])
            K_sub = self._kernel_matrix(g_sub, self.length_scale)
            C_sub = K_sub + (self.noise_var + 1e-6) * np.eye(idx.size)
            C_inv = np.linalg.inv(C_sub)
            k_star = self.prior_var * np.exp(-np.arccos(abs_r) / max(0.10, self.length_scale))
            gp_mean = self.prior_mean + float(k_star @ (C_inv @ (y_sub - self.prior_mean)))
            gp_var = max(1e-6, self.prior_var + self.noise_var - float(k_star @ C_inv @ k_star))
        else:
            gp_mean = float(y_sub[0]) * float(abs_r[0]) + self.prior_mean * (1.0 - float(abs_r[0]))
            gp_var = self.prior_var

        gp_std = math.sqrt(gp_var)
        point = float(np.clip(gp_mean, max(0.0, exact_lb), exact_ub))
        pred_low = float(np.clip(gp_mean - 1.645 * gp_std, max(0.0, exact_lb), point))
        pred_high = float(np.clip(gp_mean + 1.645 * gp_std, point, exact_ub))

        # Backwards-compatible summary fields + interval verdict.
        projs = abs_r * y_sub
        max_proj = float(np.max(projs))
        nearest_pos = int(np.argmax(abs_r))
        nearest_global = int(idx[nearest_pos])
        max_abs_r = float(abs_r[nearest_pos])

        provably_dead = exact_lb >= float(prod_threshold)
        provably_safe = exact_ub < float(prod_threshold)
        if provably_dead or (max_proj >= 0.72) or (r2_pca is not None and r2_pca >= 0.55) or (pred_low >= 0.68):
            tier = "HIGH"
        elif provably_safe:
            tier = "LOW"
        elif (max_proj >= 0.55) or (r2_pca is not None and r2_pca >= 0.25) or (point >= 0.62 and max_abs_r >= 0.45):
            tier = "MEDIUM"
        else:
            tier = "LOW"

        return {
            "anchors_matched": int(idx.size),
            "exact_lower": round(exact_lb, 4),
            "exact_upper": round(exact_ub, 4),
            "max_lower_bound": round(exact_lb, 4),
            "pred_low_90": round(pred_low, 4),
            "pred_high_90": round(pred_high, 4),
            "triangulated_prod": round(point, 4),
            "uncertainty_std": round(gp_std, 4),
            "subspace_r2": round(subspace_r2, 4),
            "provably_dead": provably_dead,
            "provably_safe": provably_safe,
            "max_projected_prod": round(max_proj, 4),
            "nearest_anchor": self.anchor_ids[nearest_global],
            "nearest_r": round(float(r_sub[nearest_pos]), 4),
            "nearest_tail_density": self.tail_densities[nearest_global],
            "prod_risk_tier": tier,
            "model_loo_rmse": self.loo_rmse,
            "model_loo_cov90": self.loo_coverage_90,
        }


def _normalize_histogram_records(records):
    """Normalize raw BRAIN prod-correlation bin records ``[[lo, hi, count], ...]``."""
    histogram = []
    tail_bins = {}
    tail_06 = 0
    tail_07 = 0
    for row in records or ():
        if isinstance(row, dict):
            lo, hi, cnt = row.get("lower"), row.get("upper"), row.get("count")
        elif isinstance(row, (list, tuple)) and len(row) == 3:
            lo, hi, cnt = row
        else:
            continue
        if (isinstance(lo, (int, float)) and isinstance(hi, (int, float))
                and isinstance(cnt, int) and not isinstance(cnt, bool) and cnt >= 0):
            lo_f, hi_f = round(float(lo), 4), round(float(hi), 4)
            histogram.append({"lower": lo_f, "upper": hi_f, "count": cnt})
            if lo_f >= 0.599:
                tail_06 += cnt
                tail_bins[f"{lo_f:.1f}..{hi_f:.1f}"] = cnt
            if lo_f >= 0.699:
                tail_07 += cnt
    return histogram, tail_bins, tail_06, tail_07


def _anchor_tail_density(anch_info):
    """Compute log10(1 + N_{>=0.6}) tail density from an anchor's distribution."""
    if not isinstance(anch_info, dict):
        return None
    if isinstance(anch_info.get("tail_count_06"), int):
        return round(math.log10(1.0 + max(0, anch_info["tail_count_06"])), 3)
    hist = anch_info.get("histogram")
    if isinstance(hist, list) and hist:
        _, _, t06, _ = _normalize_histogram_records(hist)
        return round(math.log10(1.0 + t06), 3)
    tb = anch_info.get("tail_bins")
    if isinstance(tb, dict) and tb:
        total = sum(int(v) for v in tb.values() if isinstance(v, (int, float)) and v > 0)
        return round(math.log10(1.0 + total), 3)
    return None


def record_prod_anchor(
    alpha_id,
    max_prod,
    *,
    min_prod=None,
    tail_bins=None,
    histogram=None,
    region=None,
    note=None,
    research_dir=None,
):
    """Record or update one observed PROD correlation anchor (from UI, API, or archive)."""
    if not alpha_id or not str(alpha_id).strip():
        raise CliError("USAGE", "alpha_id is required when recording a PROD anchor",
                       "use `--record ALPHA_ID=0.8424`")
    try:
        max_val = float(max_prod)
    except (TypeError, ValueError) as exc:
        raise CliError("USAGE", f"invalid max_prod value {max_prod!r}",
                       "pass a float in [-1, 1], e.g. `--record RR92rlvz=0.8424`") from exc
    if not math.isfinite(max_val) or not (-1.0 <= max_val <= 1.0):
        raise CliError("USAGE", f"max_prod out of range: {max_val}",
                       "pass a correlation value between -1.0 and 1.0")
    anchors = load_prod_anchors(research_dir)
    entry = dict(anchors.get(alpha_id) or {})
    entry["max_prod"] = round(max_val, 4)
    if min_prod is not None:
        entry["min_prod"] = round(float(min_prod), 4)
    if histogram is not None:
        norm_hist, derived_tail, t06, t07 = _normalize_histogram_records(histogram)
        if norm_hist:
            entry["histogram"] = norm_hist
            entry["tail_count_06"] = t06
            entry["tail_count_07"] = t07
            if tail_bins is None and derived_tail:
                tail_bins = derived_tail
    if tail_bins is not None:
        entry["tail_bins"] = dict(tail_bins)
    if region:
        entry["region"] = str(region).upper()
    if note:
        entry["note"] = str(note)
    entry["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    anchors[str(alpha_id)] = entry
    save_prod_anchors(anchors, research_dir)
    return entry


def record_prod_capture(
    alpha_id,
    capture,
    *,
    region=None,
    note=None,
    research_dir=None,
):
    """Persist one live ``fetch_prod_correlation`` capture into ``prod-anchors.json``."""
    if not isinstance(capture, dict):
        return None
    max_val = capture.get("max")
    if max_val is None:
        return None
    records = capture.get("records")
    if not records and isinstance(capture.get("raw_json_response"), dict):
        records = capture["raw_json_response"].get("records")
    return record_prod_anchor(
        alpha_id,
        max_val,
        min_prod=capture.get("min"),
        histogram=records or None,
        region=region,
        note=note or "auto-recorded from alpha prod-corr",
        research_dir=research_dir,
    )


def summarize_anchor_hits(anchor_hits, *, r2_pca=None, prod_threshold=0.70):
    """Aggregate per-anchor correlations into spherical lower bound + multi-anchor triangulation."""
    if not anchor_hits:
        tier = _classify_prod_risk(r2_pca or 0.0, None)
        return {
            "anchors_matched": 0,
            "max_lower_bound": None,
            "provably_dead": False,
            "max_projected_prod": None,
            "triangulated_prod": None,
            "nearest_anchor": None,
            "nearest_r": None,
            "nearest_tail_density": None,
            "prod_risk_tier": tier,
        }

    by_proj = sorted(anchor_hits, key=lambda h: h["projected_prod"], reverse=True)
    by_lb = sorted(anchor_hits, key=lambda h: h["lower_bound"], reverse=True)
    by_r = sorted(anchor_hits, key=lambda h: abs(h["r"]), reverse=True)

    max_lb = float(by_lb[0]["lower_bound"])
    max_proj = float(by_proj[0]["projected_prod"])
    nearest = by_r[0]
    max_abs_r = abs(float(nearest["r"]))

    # Angular-RBF weighted triangulation across all informative anchors (|r| >= 0.25).
    num = 0.0
    den = 0.0
    tau = 0.55
    for hit in anchor_hits:
        r_abs = min(1.0, abs(float(hit["r"])))
        if r_abs < 0.25:
            continue
        theta = math.acos(r_abs)
        w = math.exp(-((theta / tau) ** 2))
        # Up-weight anchors whose histogram shows dense high-corr crowding.
        td = hit.get("tail_density")
        if td is not None and td > 0:
            w *= (1.0 + 0.25 * td)
        num += w * float(hit["anchor_max_prod"])
        den += w
    tri_est = None
    if den > 0 and max_abs_r >= 0.35:
        tri_est = round(max(max_lb, num / den), 4)

    provably_dead = max_lb >= float(prod_threshold)
    if provably_dead or (max_proj >= 0.72) or (r2_pca is not None and r2_pca >= 0.55) or (tri_est is not None and tri_est >= 0.72 and max_abs_r >= 0.65):
        tier = "HIGH"
    elif (max_proj >= 0.55) or (r2_pca is not None and r2_pca >= 0.25) or (tri_est is not None and tri_est >= 0.58 and max_abs_r >= 0.50):
        tier = "MEDIUM"
    else:
        tier = "LOW"

    return {
        "anchors_matched": len(anchor_hits),
        "max_lower_bound": round(max_lb, 4),
        "provably_dead": provably_dead,
        "max_projected_prod": round(max_proj, 4),
        "triangulated_prod": tri_est,
        "nearest_anchor": nearest["anchor_id"],
        "nearest_r": nearest["r"],
        "nearest_tail_density": nearest.get("tail_density"),
        "prod_risk_tier": tier,
    }


def load_anchor_bundle(*, region=None, research_dir=None, min_days=60):
    """Load recorded PROD anchors, their cached daily PnL, and fitted SphericalProdModel once."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    anchors = load_prod_anchors(rdir)
    if region:
        reg_u = str(region).upper()
        anchors = {
            aid: info for aid, info in anchors.items()
            if not info.get("region") or str(info.get("region")).upper() == reg_u
        }
    if not anchors:
        return {"anchors": {}, "series": {}, "model": None}
    pnl_dir = rdir / "pnl"
    if not pnl_dir.exists():
        return {"anchors": anchors, "series": {}, "model": None}
    raw_map = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=sorted(anchors.keys()))
    series = {
        aid: vals for aid, vals in raw_map.items()
        if len(vals) >= min_days and anchors.get(aid, {}).get("max_prod") is not None
    }
    model = None
    if len(series) >= 2:
        aids = sorted(series.keys())
        m = len(aids)
        gram = np.eye(m, dtype=np.float64)
        for i in range(m):
            for j in range(i + 1, m):
                c = _series_corr(series[aids[i]], series[aids[j]], min_overlap=min_days)
                val = 0.0 if c is None else float(c)
                gram[i, j] = val
                gram[j, i] = val
        y_prod = [float(anchors[a]["max_prod"]) for a in aids]
        tds = [_anchor_tail_density(anchors[a]) for a in aids]
        model = SphericalProdModel(aids, gram, y_prod, tail_densities=tds)
    return {"anchors": anchors, "series": series, "model": model}


def _series_corr(series_a, series_b, *, min_overlap=60):
    """Pearson correlation between two `{date: pnl}` mappings."""
    common = [d for d in series_a if d in series_b]
    n = len(common)
    if n < min_overlap:
        return None
    xs = np.fromiter((float(series_a[d]) for d in common), dtype=np.float64, count=n)
    ys = np.fromiter((float(series_b[d]) for d in common), dtype=np.float64, count=n)
    xm = xs - xs.mean()
    ym = ys - ys.mean()
    denom = float(np.linalg.norm(xm) * np.linalg.norm(ym))
    if denom <= 1e-12:
        return None
    return max(-1.0, min(1.0, float(np.dot(xm, ym) / denom)))


def triangulate_series(alpha_id, candidate_series, anchor_bundle, *, min_overlap=60, prod_threshold=0.70):
    """Score one candidate `{date: pnl}` series against a preloaded anchor bundle (100% offline)."""
    if not candidate_series or not anchor_bundle:
        return None
    anchors = anchor_bundle.get("anchors") or {}
    anchor_series = anchor_bundle.get("series") or {}
    model = anchor_bundle.get("model")
    if not anchor_series:
        return None

    if model is not None and model.m >= 2:
        corr_vec = []
        valid_any = False
        exclude_idx = None
        hits = []
        for idx, anch_id in enumerate(model.anchor_ids):
            if anch_id == alpha_id:
                exclude_idx = idx
                corr_vec.append(1.0)
                continue
            r_val = _series_corr(candidate_series, anchor_series[anch_id], min_overlap=min_overlap)
            if r_val is None:
                corr_vec.append(0.0)
                continue
            valid_any = True
            corr_vec.append(r_val)
            prod_v = float(anchors[anch_id]["max_prod"])
            hits.append({
                "anchor_id": anch_id,
                "r": round(r_val, 4),
                "anchor_max_prod": prod_v,
                "projected_prod": round(abs(r_val) * prod_v, 4),
                "lower_bound": round(spherical_prod_lower_bound(r_val, prod_v), 4),
                "upper_bound": round(spherical_prod_upper_bound(r_val, prod_v), 4),
                "tail_density": _anchor_tail_density(anchors[anch_id]),
            })
        if not valid_any:
            return None
        summary = model.predict(corr_vec, prod_threshold=prod_threshold, exclude_index=exclude_idx)
        hits.sort(key=lambda item: abs(item["r"]), reverse=True)
        summary["top_anchors"] = hits[:3]
        return summary

    hits = []
    for anch_id, anch_series in anchor_series.items():
        if anch_id == alpha_id:
            continue
        info = anchors.get(anch_id)
        if not info or info.get("max_prod") is None:
            continue
        r_val = _series_corr(candidate_series, anch_series, min_overlap=min_overlap)
        if r_val is None:
            continue
        prod_v = float(info["max_prod"])
        lb = spherical_prod_lower_bound(r_val, prod_v)
        ub = spherical_prod_upper_bound(r_val, prod_v)
        hits.append({
            "anchor_id": anch_id,
            "r": round(r_val, 4),
            "anchor_max_prod": prod_v,
            "projected_prod": round(abs(r_val) * prod_v, 4),
            "lower_bound": round(lb, 4),
            "upper_bound": round(ub, 4),
            "tail_density": _anchor_tail_density(info),
        })
    if not hits:
        return None
    summary = summarize_anchor_hits(hits, prod_threshold=prod_threshold)
    summary["exact_lower"] = summary["max_lower_bound"]
    summary["exact_upper"] = round(min(h["upper_bound"] for h in hits), 4)
    summary["provably_safe"] = summary["exact_upper"] < float(prod_threshold)
    hits.sort(key=lambda item: abs(item["r"]), reverse=True)
    summary["top_anchors"] = hits[:3]
    return summary


def import_prod_archive(archive_path, *, region=None, research_dir=None):
    """Import one ``build_prod_correlation_archive`` JSON capture into ``prod-anchors.json``."""
    path = Path(archive_path)
    if not path.exists():
        raise CliError("NOT_FOUND", f"archive file not found: {path}",
                       "pass a valid JSON path saved by `alpha prod-corr --save-archive`")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError("INVALID_INPUT", f"could not parse JSON archive: {path}",
                       "ensure the file is valid JSON from `alpha prod-corr --save-archive`") from exc

    results = doc.get("results") if isinstance(doc, dict) else None
    if not isinstance(results, dict):
        raise CliError("INVALID_INPUT", "archive missing top-level `results` map",
                       "use an archive produced by `alpha prod-corr --save-archive`")

    imported = {}
    for alpha_id, captures in results.items():
        if not isinstance(captures, list) or not captures:
            continue
        raw = captures[-1].get("raw_json_response") if isinstance(captures[-1], dict) else None
        if not isinstance(raw, dict) or raw.get("max") is None:
            continue
        tail = {}
        for row in raw.get("records") or ():
            if isinstance(row, (list, tuple)) and len(row) == 3:
                lo, hi, cnt = row
                if isinstance(lo, (int, float)) and lo >= 0.699:
                    tail[f"{lo:.1f}..{hi:.1f}"] = int(cnt)
        imported[alpha_id] = record_prod_anchor(
            alpha_id,
            raw["max"],
            min_prod=raw.get("min"),
            tail_bins=tail or None,
            histogram=raw.get("records") or None,
            region=region,
            note=f"imported from {path.name}",
            research_dir=research_dir,
        )
    return imported


def _parse_id_list(values):
    """Split space- or comma-separated IDs while preserving order."""
    out = []
    for value in values or ():
        for part in str(value).replace(",", " ").split():
            if part and part not in out:
                out.append(part)
    return out


def _read_registry_meta(research_dir, candidate_ids, *, region=None):
    """Read compact metadata from ``alpha-registry.jsonl`` for candidate PnL IDs."""
    reg_path = Path(research_dir) / "alpha-registry.jsonl"
    meta = {}
    if not reg_path.exists():
        return meta
    reg_upper = str(region).upper() if region else None
    with reg_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except ValueError:
                continue
            aid = doc.get("alpha_id")
            if not aid or aid not in candidate_ids or aid in meta:
                continue
            settings = doc.get("settings") or {}
            row_region = str(settings.get("region") or doc.get("region") or "").upper()
            if reg_upper and row_region != reg_upper:
                continue
            metrics = doc.get("metrics") or {}
            expr = doc.get("expression") or (doc.get("regular") or {}).get("code") or ""
            meta[aid] = {
                "region": row_region or None,
                "universe": settings.get("universe") or doc.get("universe"),
                "neutralization": settings.get("neutralization"),
                "decay": settings.get("decay"),
                "sharpe": metrics.get("sharpe") if metrics.get("sharpe") is not None else doc.get("sharpe"),
                "fitness": metrics.get("fitness") if metrics.get("fitness") is not None else doc.get("fitness"),
                "turnover": metrics.get("turnover") if metrics.get("turnover") is not None else doc.get("turnover"),
                "margin": metrics.get("margin") if metrics.get("margin") is not None else doc.get("margin"),
                "family": doc.get("family"),
                "expression": expr,
            }
    return meta


def _cached_pnl_ids(pnl_dir, *, min_days=1800):
    """Return alpha IDs with complete cached daily PnL of at least ``min_days`` points."""
    db_path = Path(pnl_dir) / "meta.sqlite"
    if not db_path.exists():
        return set()
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT alpha_id FROM pnl_evidence WHERE complete = 1 AND COALESCE(points, 0) >= ?",
            (int(min_days),),
        ).fetchall()
    return {str(row[0]) for row in rows if row and row[0]}


def build_regional_pca_model(
    research_dir,
    *,
    region="GLB",
    min_days=1800,
    pcs=10,
    extra_ids=(),
    series_override=None,
    meta_override=None,
):
    """Build a regional Top-K PnL PCA crowding model from local Parquet PnL cache.

    Returns a dictionary containing the aligned standardized unit matrix, Top-K
    singular vectors, variance ratios, per-alpha ``r2_pca``, ``local_clones_70``,
    ``pnl_sharpe``, and registry metadata.
    """
    rdir = Path(research_dir)
    pnl_dir = rdir / "pnl"
    extra_set = set(extra_ids or ())

    if series_override is not None:
        smap = {aid: dict(vals) for aid, vals in series_override.items() if len(vals) >= min_days}
        meta = dict(meta_override or {})
    else:
        cached_ids = _cached_pnl_ids(pnl_dir, min_days=min_days)
        meta = _read_registry_meta(rdir, cached_ids, region=region)
        load_ids = sorted(set(meta.keys()) | extra_set)
        if not load_ids:
            raise CliError(
                "NOT_FOUND",
                f"no cached PnL series found for region {region} with >= {min_days} days",
                "lower --min-days or hydrate daily PnL via `alpha corr` / `act ... hydrate-pnl` first",
            )
        raw_map = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=load_ids)
        smap = {aid: vals for aid, vals in raw_map.items() if len(vals) >= min_days}
        # Backfill metadata for extra_ids that may not have been matched under the region filter.
        missing_meta = [aid for aid in extra_set if aid in smap and aid not in meta]
        if missing_meta:
            meta.update(_read_registry_meta(rdir, set(missing_meta), region=None))

    if len(smap) < 2:
        raise CliError(
            "NOT_FOUND",
            f"need at least 2 cached PnL series (>= {min_days} days) to build a crowding subspace",
            "lower --min-days or inspect another region with more cached PnL history",
        )

    # Build a common trading calendar across dates present in >= 70% of series.
    date_counts = {}
    for vals in smap.values():
        for day in vals:
            date_counts[day] = date_counts.get(day, 0) + 1
    threshold = max(2, int(math.ceil(len(smap) * 0.70)))
    dates = sorted(day for day, cnt in date_counts.items() if cnt >= threshold)
    if len(dates) < max(20, min(200, min_days)):
        dates = sorted(date_counts.keys())

    cols = sorted(smap.keys())
    mat = np.zeros((len(dates), len(cols)), dtype=np.float64)
    for j, aid in enumerate(cols):
        vals = smap[aid]
        for i, day in enumerate(dates):
            v = vals.get(day)
            if v is not None:
                mat[i, j] = float(v)

    means = mat.mean(axis=0)
    stds = mat.std(axis=0, ddof=1)
    keep = stds > 1e-12
    if int(keep.sum()) < 2:
        raise CliError("NOT_FOUND", "cached PnL series have zero variance",
                       "check cached PnL files under the research directory")
    mat = mat[:, keep]
    means = means[keep]
    stds = stds[keep]
    cols = [c for c, ok in zip(cols, keep) if ok]

    sharpes = (means / stds) * math.sqrt(252.0)
    z = (mat - means) / stds
    norms = np.linalg.norm(z, axis=0, keepdims=True)
    z_unit = z / np.where(norms > 0, norms, 1.0)

    k = max(1, min(int(pcs), len(cols) - 1, len(dates) - 1))
    u, s_vals, _ = np.linalg.svd(z / math.sqrt(max(1, len(dates) - 1)), full_matrices=False)
    total_var = float((s_vals ** 2).sum()) or 1.0
    var_explained = [round(float((sv ** 2) / total_var), 4) for sv in s_vals[:k]]
    u_k = u[:, :k]
    proj = u_k.T @ z_unit
    r2_pca = (proj ** 2).sum(axis=0)

    corr_mat = z_unit.T @ z_unit
    np.clip(corr_mat, -1.0, 1.0, out=corr_mat)
    clones_70 = (np.abs(corr_mat) >= 0.70).sum(axis=1) - 1
    col_idx = {aid: idx for idx, aid in enumerate(cols)}

    return {
        "region": str(region).upper(),
        "n_days": len(dates),
        "n_alphas": len(cols),
        "pcs": k,
        "var_explained": var_explained,
        "cum_var_explained": round(sum(var_explained), 4),
        "cols": cols,
        "col_idx": col_idx,
        "sharpes": sharpes,
        "r2_pca": r2_pca,
        "clones_70": clones_70,
        "corr_mat": corr_mat,
        "meta": meta,
    }


def _classify_prod_risk(r2_val, max_proj_prod):
    """Classify estimated PROD collision risk from PCA R^2 and anchor projection."""
    if (max_proj_prod is not None and max_proj_prod >= 0.72) or r2_val >= 0.55:
        return "HIGH"
    if (max_proj_prod is not None and max_proj_prod >= 0.55) or r2_val >= 0.25:
        return "MEDIUM"
    return "LOW"


def cmd_alpha_crowd_proxy(args, _sink):
    """Score candidates on local regional PnL PCA crowding and recorded PROD anchors.

    Runs 100% offline against cached Parquet PnL unless ``--fetch-missing`` is
    explicitly enabled. Never queries BRAIN's PROD or Power Pool endpoints.
    """
    rdir = Path(research_paths.ensure_dir())
    region = str(getattr(args, "region", "GLB") or "GLB").upper()
    recorded = {}

    for item in getattr(args, "record", None) or ():
        if "=" not in str(item):
            raise CliError("USAGE", f"invalid --record entry {item!r}",
                           "use `--record ALPHA_ID=0.8424`")
        aid, raw_val = str(item).split("=", 1)
        recorded[aid.strip()] = record_prod_anchor(
            aid.strip(), raw_val.strip(),
            region=region,
            note=getattr(args, "note", None),
            research_dir=rdir,
        )

    archive_path = getattr(args, "import_archive", None)
    if archive_path:
        recorded.update(import_prod_archive(archive_path, region=region, research_dir=rdir))

    anchors = load_prod_anchors(rdir)
    target_ids = _parse_id_list(getattr(args, "alpha_id", None) or [])
    if not target_ids:
        return {
            "anchors_file": str(anchors_path(rdir)),
            "recorded_now": recorded,
            "anchors_count": len(anchors),
            "anchors": anchors,
        }

    min_days = int(getattr(args, "min_days", 1800) or 1800)
    pcs = int(getattr(args, "pcs", 10) or 10)
    suggest_partners = not bool(getattr(args, "no_partners", False))
    fetch_missing = bool(getattr(args, "fetch_missing", False))

    pnl_dir = rdir / "pnl"
    if fetch_missing:
        needed = list(dict.fromkeys([*target_ids, *anchors.keys()]))
        cached = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=needed)
        missing = [aid for aid in needed if len(cached.get(aid) or {}) < min_days]
        if missing:
            def _fetch(session):
                for aid in missing:
                    ml.fetch_daily_pnl(session, aid, cache_dir=pnl_dir, max_age_hours=720.0)
            with_session(args, _fetch)

    model = build_regional_pca_model(
        rdir,
        region=region,
        min_days=min_days,
        pcs=pcs,
        extra_ids=[*target_ids, *anchors.keys()],
    )

    col_idx = model["col_idx"]
    corr_mat = model["corr_mat"]
    r2_pca = model["r2_pca"]
    clones_70 = model["clones_70"]
    sharpes = model["sharpes"]
    cols = model["cols"]
    meta = model["meta"]

    # Pre-select low-crowding pool for de-crowding partner suggestions.
    partner_pool = [
        j for j in range(len(cols))
        if float(r2_pca[j]) <= 0.22 and abs(float(sharpes[j])) >= 1.0 and int(clones_70[j]) <= 5
    ]

    # Build SphericalProdModel once from all anchors present in the regional correlation matrix.
    present_anchor_ids = sorted(
        anch_id for anch_id, anch_info in anchors.items()
        if anch_id in col_idx and anch_info.get("max_prod") is not None
    )
    anchor_pos_map = {aid: idx for idx, aid in enumerate(present_anchor_ids)}
    spherical_model = None
    if len(present_anchor_ids) >= 2:
        a_col_indices = [col_idx[aid] for aid in present_anchor_ids]
        a_gram = corr_mat[np.ix_(a_col_indices, a_col_indices)]
        a_y = [float(anchors[aid]["max_prod"]) for aid in present_anchor_ids]
        a_td = [_anchor_tail_density(anchors[aid]) for aid in present_anchor_ids]
        spherical_model = SphericalProdModel(present_anchor_ids, a_gram, a_y, tail_densities=a_td)

    results = []
    missing_targets = []
    for aid in target_ids:
        if aid not in col_idx:
            missing_targets.append(aid)
            continue
        i = col_idx[aid]
        s_i = float(sharpes[i])
        r2_i = float(r2_pca[i])

        anchor_hits = []
        for anch_id in present_anchor_ids:
            anch_info = anchors[anch_id]
            r_val = float(corr_mat[i, col_idx[anch_id]])
            prod_v = float(anch_info["max_prod"])
            lb_val = spherical_prod_lower_bound(r_val, prod_v)
            ub_val = spherical_prod_upper_bound(r_val, prod_v)
            anchor_hits.append({
                "anchor_id": anch_id,
                "r": round(r_val, 4),
                "anchor_max_prod": prod_v,
                "projected_prod": round(abs(r_val) * prod_v, 4),
                "lower_bound": round(lb_val, 4),
                "upper_bound": round(ub_val, 4),
                "tail_density": _anchor_tail_density(anch_info),
            })
        anchor_hits.sort(key=lambda item: item["projected_prod"], reverse=True)
        top_anchor = anchor_hits[0] if anchor_hits else None
        if spherical_model is not None:
            r_vec = [float(corr_mat[i, col_idx[anch_id]]) for anch_id in present_anchor_ids]
            tri = spherical_model.predict(
                r_vec, r2_pca=r2_i, exclude_index=anchor_pos_map.get(aid)
            )
        else:
            tri = summarize_anchor_hits(anchor_hits, r2_pca=r2_i)
        max_proj = tri["max_projected_prod"]

        partners = []
        if suggest_partners:
            cand_p = []
            for j in partner_pool:
                if j == i:
                    continue
                r_ij = float(corr_mat[i, j])
                if abs(r_ij) > 0.30:
                    continue
                cand_p.append((j, r_ij))
            # combo_sharpe_50_50 and projected_prod_after_blend are display-only
            # during their phase-out. Select by absolute leg correlation.
            cand_p.sort(key=lambda item: (abs(item[1]), cols[item[0]]))
            for j, r_ij in cand_p[:3]:
                pid = cols[j]
                pmeta = meta.get(pid) or {}
                s_j = float(sharpes[j])
                sign_j = 1.0 if s_j >= 0 else -1.0
                eff_r = r_ij * sign_j
                blend_norm = math.sqrt(max(1e-9, 2.0 + 2.0 * eff_r))
                s_combo = (s_i + sign_j * s_j) / blend_norm
                r_ct = (1.0 + eff_r) / blend_norm
                # Combine both signed correlations on the same anchor before taking the magnitude.
                blend_projections = []
                for hit in anchor_hits:
                    k = col_idx[hit["anchor_id"]]
                    blend_r = (float(corr_mat[i, k]) + sign_j * float(corr_mat[j, k])) / blend_norm
                    blend_projections.append(abs(blend_r) * hit["anchor_max_prod"])
                blend_proj = max(blend_projections, default=None)
                partners.append({
                    "partner_id": pid,
                    "sign_flip": sign_j < 0,
                    "partner_sharpe": round(s_j, 2),
                    "partner_r2_pca": round(float(r2_pca[j]), 4),
                    "r_with_target": round(r_ij, 4),
                    "combo_sharpe_50_50": round(s_combo, 2),
                    "combo_r_with_target": round(r_ct, 4),
                    "projected_prod_after_blend": round(blend_proj, 4) if blend_proj is not None else None,
                    "expression": (pmeta.get("expression") or "")[:120],
                })

        results.append({
            "alpha_id": aid,
            "pnl_sharpe": round(s_i, 2),
            "r2_pca": round(r2_i, 4),
            "local_clones_70": int(clones_70[i]),
            "prod_risk_tier": tri["prod_risk_tier"],
            "provably_dead": tri["provably_dead"],
            "provably_safe": tri.get("provably_safe", False),
            "exact_lower": tri.get("exact_lower", tri["max_lower_bound"]),
            "exact_upper": tri.get("exact_upper"),
            "pred_low_90": tri.get("pred_low_90"),
            "pred_high_90": tri.get("pred_high_90"),
            "max_lower_bound": tri["max_lower_bound"],
            "triangulated_prod": tri["triangulated_prod"],
            "uncertainty_std": tri.get("uncertainty_std"),
            "subspace_r2": tri.get("subspace_r2"),
            "max_projected_prod": max_proj,
            "anchors_matched": tri["anchors_matched"],
            "model_loo_rmse": tri.get("model_loo_rmse"),
            "model_loo_cov90": tri.get("model_loo_cov90"),
            "closest_anchor": top_anchor,
            "anchor_corrs": anchor_hits[:5],
            **({"de_crowd_partners": partners} if suggest_partners else {}),
        })

    return {
        "region": model["region"],
        "subspace": {
            "n_alphas": model["n_alphas"],
            "n_days": model["n_days"],
            "pcs": model["pcs"],
            "cum_var_explained": model["cum_var_explained"],
            "var_explained": model["var_explained"],
        },
        "anchors_file": str(anchors_path(rdir)),
        "anchors_count": len(anchors),
        **({"recorded_now": recorded} if recorded else {}),
        "candidates": results,
        "missing": missing_targets,
    }


def _upgrade_hint(meta_row, sharpe_val):
    """Suggest the highest-leverage structural upgrade for a low-crowding dead signal."""
    hints = []
    if sharpe_val < 0:
        hints.append("flip sign (-expr)")
    univ = str((meta_row or {}).get("universe") or "").upper()
    neut = str((meta_row or {}).get("neutralization") or "").upper()
    region = str((meta_row or {}).get("region") or "").upper()
    if region == "GLB" and univ and univ != "MINVOL1M":
        hints.append("upgrade universe -> MINVOL1M")
    if neut and neut != "STATISTICAL":
        hints.append("test subindustry + STATISTICAL neut")
    if not hints:
        hints.append("test ts_av_diff / decay smoothing or pair with orthogonal leg")
    return "; ".join(hints)


def cmd_alpha_resurrect(args, _sink):
    """Mine low-crowding dead/weak/flipped signals and orthogonal resurrection pairs from local PnL.

    Runs 100% offline against cached Parquet PnL and ``alpha-registry.jsonl``.
    """
    rdir = Path(research_paths.ensure_dir())
    region = str(getattr(args, "region", "GLB") or "GLB").upper()
    min_days = int(getattr(args, "min_days", 1800) or 1800)
    pcs = int(getattr(args, "pcs", 10) or 10)
    min_abs_s = float(getattr(args, "min_abs_sharpe", 0.7) or 0.7)
    max_abs_s = float(getattr(args, "max_abs_sharpe", 1.9) or 1.9)
    max_r2 = float(getattr(args, "max_r2", 0.20) or 0.20)
    max_clones = int(getattr(args, "max_clones", 5) if getattr(args, "max_clones", None) is not None else 5)
    limit = int(getattr(args, "limit", 15) or 15)
    find_pairs = bool(getattr(args, "pairs", False))
    min_combo_s = float(getattr(args, "min_combo_sharpe", 1.90) or 1.90)
    vs_ids = _parse_id_list(getattr(args, "vs_ids", None) or [])

    model = build_regional_pca_model(
        rdir,
        region=region,
        min_days=min_days,
        pcs=pcs,
        extra_ids=vs_ids,
    )
    cols = model["cols"]
    col_idx = model["col_idx"]
    sharpes = model["sharpes"]
    r2_pca = model["r2_pca"]
    clones_70 = model["clones_70"]
    corr_mat = model["corr_mat"]
    meta = model["meta"]

    solo_idxs = []
    for i, aid in enumerate(cols):
        if aid in set(vs_ids) and aid not in meta:
            continue
        s_val = float(sharpes[i])
        if min_abs_s <= abs(s_val) <= max_abs_s and float(r2_pca[i]) <= max_r2 and int(clones_70[i]) <= max_clones:
            solo_idxs.append(i)

    solo_rows = []
    for i in solo_idxs:
        aid = cols[i]
        s_val = float(sharpes[i])
        r2_val = float(r2_pca[i])
        mrow = meta.get(aid) or {}
        score = abs(s_val) / (0.10 + r2_val)
        vs_corrs = {
            vid: round(float(corr_mat[i, col_idx[vid]]), 4)
            for vid in vs_ids if vid in col_idx
        }
        solo_rows.append({
            "alpha_id": aid,
            "resurrection_score": round(score, 2),
            "pnl_sharpe": round(s_val, 2),
            "sign_flip": s_val < 0,
            "r2_pca": round(r2_val, 4),
            "local_clones_70": int(clones_70[i]),
            "universe": mrow.get("universe"),
            "neutralization": mrow.get("neutralization"),
            "decay": mrow.get("decay"),
            "margin_bp": round(float(mrow["margin"]) * 10000.0, 2) if mrow.get("margin") is not None else None,
            "upgrade_hint": _upgrade_hint(mrow, s_val),
            **({"vs_corrs": vs_corrs} if vs_corrs else {}),
            "expression": (mrow.get("expression") or "")[:160],
        })
    solo_rows.sort(key=lambda r: r["resurrection_score"], reverse=True)

    pair_rows = []
    if find_pairs and len(solo_idxs) >= 2:
        raw_pairs = []
        # Cap pair scan pool to top 200 lowest-crowding dead signals for instant execution.
        pool = sorted(solo_idxs, key=lambda idx: abs(float(sharpes[idx])) / (0.10 + float(r2_pca[idx])), reverse=True)[:200]
        for p_a in range(len(pool)):
            ia = pool[p_a]
            sa = float(sharpes[ia])
            sgn_a = 1.0 if sa >= 0 else -1.0
            for p_b in range(p_a + 1, len(pool)):
                ib = pool[p_b]
                sb = float(sharpes[ib])
                sgn_b = 1.0 if sb >= 0 else -1.0
                r_eff = float(corr_mat[ia, ib]) * sgn_a * sgn_b
                if r_eff > 0.20:
                    continue
                s_combo = (abs(sa) + abs(sb)) / math.sqrt(max(1e-9, 2.0 + 2.0 * r_eff))
                if s_combo >= min_combo_s:
                    raw_pairs.append((s_combo, ia, sa, sgn_a, ib, sb, sgn_b, r_eff))
        raw_pairs.sort(reverse=True)
        used = set()
        for s_combo, ia, sa, sgn_a, ib, sb, sgn_b, r_eff in raw_pairs:
            a_id, b_id = cols[ia], cols[ib]
            if a_id in used or b_id in used:
                continue
            used.add(a_id)
            used.add(b_id)
            ma = meta.get(a_id) or {}
            mb = meta.get(b_id) or {}
            pair_rows.append({
                "combo_sharpe": round(s_combo, 2),
                "effective_r": round(r_eff, 4),
                "leg_a": {
                    "alpha_id": a_id, "pnl_sharpe": round(sa, 2), "sign_flip": sgn_a < 0,
                    "r2_pca": round(float(r2_pca[ia]), 4), "expression": (ma.get("expression") or "")[:120],
                },
                "leg_b": {
                    "alpha_id": b_id, "pnl_sharpe": round(sb, 2), "sign_flip": sgn_b < 0,
                    "r2_pca": round(float(r2_pca[ib]), 4), "expression": (mb.get("expression") or "")[:120],
                },
            })
            if len(pair_rows) >= limit:
                break

    return {
        "region": model["region"],
        "subspace": {
            "n_alphas": model["n_alphas"],
            "n_days": model["n_days"],
            "pcs": model["pcs"],
            "cum_var_explained": model["cum_var_explained"],
        },
        "filters": {
            "min_abs_sharpe": min_abs_s,
            "max_abs_sharpe": max_abs_s,
            "max_r2": max_r2,
            "max_clones": max_clones,
        },
        "matched_solo_count": len(solo_rows),
        "solo_candidates": solo_rows[:limit],
        **({"pair_resurrections": pair_rows} if find_pairs else {}),
    }
