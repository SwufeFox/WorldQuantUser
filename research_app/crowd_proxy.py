"""Offline PROD-crowding proxy (regional PnL PCA + PROD anchors) and dead-signal resurrection."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

import alpha_registry
import correlation
import machine_lib as ml
import pnl_store
import research_paths

from . import pnl_snapshot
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


def _bounds(r, maximum, minimum=None):
    # For production vector q and z = <anchor, q>, the orthogonal contribution
    # to <target, q> is bounded by sqrt((1-r²)(1-z²)). Both extrema are attained.
    r = min(1.0, max(-1.0, float(r)))
    perpendicular = math.sqrt(max(0.0, (1.0 - r) * (1.0 + r)))

    def spread(z):
        return perpendicular * math.sqrt(max(0.0, (1.0 - z) * (1.0 + z)))

    lower = r * maximum - spread(maximum)
    if minimum is not None:
        lower = max(lower, r * minimum - spread(minimum))
    # The upper envelope is maximized at z=r, clipped to the known range.
    z = min(maximum, max(-1.0 if minimum is None else minimum, r))
    upper = 1.0 if z == r else r * z + spread(z)
    return max(-1.0, lower), min(1.0, upper)


def spherical_prod_lower_bound(r_xy, prod_y, min_prod=None):
    """Lower bound for the signed maximum on a shared period and production pool."""
    return _bounds(r_xy, prod_y, min_prod)[0]


def spherical_prod_upper_bound(r_xy, prod_y, min_prod=None):
    """Upper bound for the signed maximum on a shared period and production pool."""
    return _bounds(r_xy, prod_y, min_prod)[1]


def _anchor_hit(aid, r, maximum, minimum, tail):
    lower, upper = _bounds(r, maximum, minimum)
    endpoint = maximum if r >= 0 else minimum
    return {"anchor_id": aid, "r": r, "anchor_max_prod": maximum, "anchor_min_prod": minimum,
            "projected_prod": r * endpoint if endpoint is not None else None,
            "lower_bound": lower, "upper_bound": upper, "tail_density": tail}


class SphericalProdModel:
    """Ordinary kriging on signed unit PnLs with leave-one-anchor-out calibration.

    A measured minimum for y supplies a second observation, max PROD(-y).
    Both observations are held out together. The default covariance combines
    a cubed arc-cosine kernel with a regularized slope along the mean anchor
    direction. An explicit length scale selects a fixed Gaussian kernel.
    """

    def __init__(self, anchor_ids, gram, y_prod, tail_densities=None, *, min_prod=None,
                 length_scale=None, noise_var=0.0025):
        self.anchor_ids = list(anchor_ids)
        self.m = len(self.anchor_ids)
        self.gram = np.asarray(gram, dtype=np.float64)
        self.y_prod = np.asarray(y_prod, dtype=np.float64)
        self.min_prod = ([float(value) if value is not None else None for value in min_prod]
                         if min_prod is not None else [None] * self.m)
        self.tail_densities = list(tail_densities) if tail_densities is not None else [None] * self.m
        self.length_scale = float(length_scale) if length_scale is not None else None
        self.noise_var = float(noise_var)
        if self.length_scale is not None and not 0 < self.length_scale < math.inf:
            raise ValueError("length_scale must be finite and positive")
        if not 0 < self.noise_var < math.inf:
            raise ValueError("noise_var must be finite and positive")
        if self.m >= 2:
            self._fit()

    def _fit(self):
        self._mirrored = np.array([i for i, v in enumerate(self.min_prod) if v is not None], dtype=int)
        mirror = self._mirrored
        self._labels = np.concatenate((self.y_prod, [-self.min_prod[i] for i in mirror]))
        self._sines = np.sqrt((1.0 - self._labels) * (1.0 + self._labels))
        gram = self.gram
        if mirror.size:
            gram = np.block([[gram, -gram[:, mirror]],
                             [-gram[mirror], gram[np.ix_(mirror, mirror)]]])
        self._directions = np.clip(gram, -1.0, 1.0)
        eigen, basis = np.linalg.eigh(self.gram)
        keep = eigen > max(1.0, eigen[-1]) * 1e-12
        self._basis = basis[:, keep]
        self._axes = eigen[keep]
        norms = np.sqrt(1.0 - self._directions**2)
        self._coherent = eigen[0] >= -1e-9 and self._prepare_caps(norms)

        kernel = self._kernel(self._directions, norms)
        if eigen[0] < -1e-9:
            # Different observation windows can give an indefinite Gram matrix.
            values, vectors = np.linalg.eigh(kernel)
            kernel = (vectors * np.maximum(values, 0.0)) @ vectors.T
        kernel.flat[::len(kernel) + 1] += self.noise_var
        # Project out the unknown constant intercept once for all predictions.
        precision = np.linalg.inv(kernel)
        ones = precision.sum(axis=1)
        mass = float(ones.sum())
        self._bias = ones / mass
        self._prior_var = 1.0 + self.noise_var + 1.0 / mass
        precision -= np.outer(ones, self._bias)
        self._precision = precision
        self._calibrate()

    def _calibrate(self):
        """Compute grouped deletion residuals and variances from one factorization."""
        m, mirror = self.m, self._mirrored
        diagonal = self._precision.diagonal()
        # Invert the 1x1 or 2x2 diagonal block for each omitted alpha.
        scale = 1.0 / diagonal
        if mirror.size:
            cross = self._precision[mirror, m + np.arange(mirror.size)]
            det = diagonal[mirror] * diagonal[m:] - cross**2
            scale[mirror], scale[m:] = diagonal[m:] / det, diagonal[mirror] / det
            off = -cross / det

        def solve_blocks(rhs):
            result = scale * rhs
            if mirror.size:
                result[mirror] += off * rhs[m:]
                result[m:] += off * rhs[mirror]
            return result

        alpha = self._precision @ self._labels
        errors = solve_blocks(alpha)
        variance = scale[:m]
        if self.length_scale is None:
            # Rank-one covariance f f.T, f(a) = a dot mean(original anchors).
            # Recompute that direction inside each fold, excluding both signs.
            directions = self._directions[:, :m]
            axis = directions.mean(axis=1)
            self._slope_var = 1.0 / (1.0 + axis @ self._precision @ axis)
            self._slope = self._slope_var * (axis @ alpha)
            folds = (m * axis[:, None] - directions) / (m - 1)
            projected = self._precision @ folds
            groups = np.concatenate((np.arange(m), mirror))
            held = projected[np.arange(len(groups)), groups]
            adjustment = solve_blocks(held)
            # Schur complement of each held block, then a rank-one update.
            numerator = folds.T @ alpha - np.bincount(groups, weights=held * errors)
            denominator = (1.0 + np.einsum("ij,ij->j", folds, projected)
                           - np.bincount(groups, weights=held * adjustment))
            self._fold_slopes = numerator / denominator
            errors -= adjustment * self._fold_slopes[groups]
            variance += adjustment[:m]**2 / denominator

        self._errors = errors
        self._abs_errors = np.abs(errors[:m])
        self.loo_rmse = float(np.sqrt(np.mean(self._abs_errors**2)))
        standardized = self._abs_errors / np.sqrt(variance)
        self._sigma = float(np.sqrt(np.mean(standardized**2)))
        # Jackknife+ at 5% per tail needs at least 19 independent groups
        # for a finite order statistic. Use a Gaussian estimate below that.
        self._tail_rank = (self.m + 1) // 20
        if not self._tail_rank:
            self._sigma = max(self._sigma, math.sqrt(0.005))
        # Diagnostic coverage uses the other residuals to estimate each scale.
        variances = np.maximum(0.0, (standardized @ standardized - standardized**2) / (self.m - 1))
        self.loo_coverage_90 = float(np.mean(standardized <= 1.645 * np.sqrt(variances)))

    def _kernel(self, r, sines):
        if self.length_scale is not None:
            return np.exp((r - 1.0) / self.length_scale**2)
        # Normalized ReLU covariance on the unit sphere, cubed entrywise.
        return ((sines + r * np.arccos(-r)) / math.pi)**3

    def _prepare_caps(self, norms):
        # Every maximum y_i needs a production vector q with a_i.q = y_i.
        # In the plane perpendicular to a_i, each a_j.q <= y_j cuts a cap.
        # Store its angle once. Parallel directions have no projected axis.
        caps = self._labels - self._directions * self._labels[:, None]
        radii = norms * self._sines[:, None]
        if np.any(caps < -radii - 1e-10):
            return False
        self._norms = np.maximum(norms, 1e-7)
        cosines = np.ones_like(caps)
        np.divide(caps + 1e-14, radii, out=cosines, where=(norms > 1e-7) & (radii > 1e-12))
        self._cap_angles = np.arccos(np.clip(cosines, -1.0, 1.0))
        return True

    def _joint_bounds(self, signed, spreads, products):
        widths = spreads * self._sines
        lower = products - widths
        upper = products + widths
        upper[signed <= self._labels] = 1.0
        i, j = int(lower.argmax()), int(upper.argmin())
        lo, hi = float(lower[i]), float(upper[j])

        def gain(index, sign):
            if widths[index] < 1e-9:
                return 0.0
            # Project +/- target into the same plane. The largest angular
            # shortfall over the caps bounds the best achievable dot product.
            projected = sign * (signed - self._directions[index] * signed[index])
            cosine = (projected - 1e-14) / (spreads[index] * self._norms[index])
            angles = np.arccos(np.clip(cosine, -1.0, 1.0))
            gap = float((self._cap_angles[index] - angles).max(initial=0.0))
            # Round improvements outward, retaining exact single-anchor ties.
            return max(0.0, float(widths[index]) * (1.0 - math.cos(gap)) - 1e-9)

        # A witness for i gives a lower bound. For the upper bound, pair the
        # tightest cap j with each other cap. If j were slack, the other cap
        # alone would give a tighter bound, contradicting the choice of j.
        lo += gain(i, -1)
        if hi < 1.0:
            hi -= gain(j, 1)
        return max(-1.0, lo), min(1.0, hi)

    def predict(self, corr_vec, *, r2_pca=None, prod_threshold=0.70, exclude_index=None):
        """Estimate signed maximum production correlation from the measured anchors only."""
        r = np.asarray(corr_vec, dtype=np.float64)
        mask = np.isfinite(r)
        if exclude_index is not None and 0 <= exclude_index < self.m:
            mask[exclude_index] = False
        if not mask.all():
            # Omit the candidate from the trend direction and calibration too.
            idx = np.flatnonzero(mask)
            subset = SphericalProdModel([self.anchor_ids[i] for i in idx], self.gram[np.ix_(idx, idx)],
                                        self.y_prod[idx], [self.tail_densities[i] for i in idx],
                                        min_prod=[self.min_prod[i] for i in idx],
                                        length_scale=self.length_scale, noise_var=self.noise_var)
            return subset.predict(r[idx], r2_pca=r2_pca, prod_threshold=prod_threshold)
        r = np.clip(r, -1.0, 1.0)

        def hit(i):
            return _anchor_hit(self.anchor_ids[i], float(r[i]), float(self.y_prod[i]),
                               self.min_prod[i], self.tail_densities[i])

        if self.m < 2:
            return summarize_anchor_hits([hit(0)] if self.m else [], r2_pca=r2_pca, prod_threshold=prod_threshold)
        mirror = self._mirrored
        signed = np.concatenate((r, -r[mirror])) if mirror.size else r
        spreads = np.sqrt((1.0 - signed) * (1.0 + signed))
        kernel = self._kernel(signed, spreads)
        weights = self._precision @ kernel + self._bias
        base = float(weights @ self._labels)
        mean = base
        variance = self._prior_var - kernel @ (weights + self._bias)
        if self.length_scale is None:
            residual = r - weights @ self._directions[:, :self.m]
            gap = residual.mean()
            mean += float(gap * self._slope)
            variance += gap**2 * self._slope_var
        scale = math.sqrt(max(0.0, float(variance)))
        if self._tail_rank:
            held_out = base - weights[:self.m] * self._errors[:self.m]
            if mirror.size:
                held_out[mirror] -= weights[self.m:] * self._errors[self.m:]
            if self.length_scale is None:
                held_out += self._fold_slopes * (self.m * gap - residual) / (self.m - 1)
            lo, hi = self._tail_rank - 1, self.m - self._tail_rank
            interval = (float(np.partition(held_out - self._abs_errors, lo)[lo]),
                        float(np.partition(held_out + self._abs_errors, hi)[hi]))
        else:
            width = 1.645 * self._sigma * scale
            interval = (mean - width, mean + width)
        coordinates = self._basis.T @ r
        r2 = float((coordinates**2 / self._axes).sum())
        coherent = (self._coherent and r2 <= 1.0 + 1e-8
                    and (len(self._axes) == self.m or np.max(np.abs(self._basis @ coordinates - r)) < 1e-8))
        products = signed * self._labels
        projected = float(products.max(where=signed >= 0.0, initial=-np.inf))
        lower, upper = self._joint_bounds(signed, spreads, products) if coherent else (-1.0, 1.0)
        ranked = [hit(i) for i in np.argsort(-np.abs(r), kind="stable")[:5]]
        summary = _summarize_predictions(ranked, mean, interval, r2_pca, prod_threshold,
                                         count=self.m, projected=projected if math.isfinite(projected) else None,
                                         lower=lower, upper=upper, coherent=coherent)
        summary.update(uncertainty_std=round(self._sigma * scale, 6),
                       subspace_r2=round(min(r2, 1.0), 6),
                       model_kernel="arc_cosine_cubed" if self.length_scale is None else "gaussian",
                       model_loo_rmse=round(self.loo_rmse, 6), model_loo_cov90=round(self.loo_coverage_90, 4),
                       interval_method="grouped_jackknife_plus" if self._tail_rank else "gaussian_small_sample")
        return summary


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
    entry["max_prod"] = max_val
    for key in ("min_prod", "histogram", "tail_bins", "tail_count_06", "tail_count_07"):
        entry.pop(key, None)
    if min_prod is not None:
        try:
            minimum = float(min_prod)
        except (TypeError, ValueError) as exc:
            raise CliError("INVALID_INPUT", "invalid PROD minimum", "use a finite correlation") from exc
        if not -1.0 <= minimum <= max_val:
            raise CliError("INVALID_INPUT", "inconsistent PROD extrema", "require -1 <= min <= max <= 1")
        entry["min_prod"] = minimum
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


def _summarize_predictions(ranked, estimate, interval, r2_pca, threshold, *,
                           count, projected, lower, upper, coherent=True):
    nearest = ranked[0] if ranked else {}
    consistent = bool(coherent and lower <= upper + 1e-12)
    if not consistent:
        # Contradictory snapshots cannot certify either side of the gate.
        lower, upper = -1.0, 1.0
    elif lower > upper:
        lower = upper = (lower + upper) / 2
    point = min(upper, max(lower, estimate)) if estimate is not None else None
    low = max(lower, min(point, interval[0])) if interval is not None else None
    high = min(upper, max(point, interval[1])) if interval is not None else None
    report_bounds = bool(count) and consistent
    dead, safe = report_bounds and lower >= threshold, report_bounds and upper < threshold
    nearest_r = round(nearest["r"], 4) if nearest else None
    virgin_unexplored = bool(
        count > 0
        and nearest_r is not None
        and abs(nearest_r) < 0.25
        and (projected is None or projected < 0.20)
        and not dead
        and not safe
    )
    tier = _classify_prod_risk(r2_pca or 0.0, projected)
    if dead or (low is not None and low >= threshold):
        tier = "HIGH"
    elif safe or virgin_unexplored:
        tier = "LOW"
    elif not consistent or (point is not None and point >= threshold):
        tier = "HIGH" if tier == "HIGH" else "MEDIUM"
    coverage_status = (
        "NO_ANCHORS" if count == 0
        else "VIRGIN_UNEXPLORED" if virgin_unexplored
        else "ANCHORED"
    )
    return {
        "anchors_matched": count, "top_anchors": ranked[:5],
        "bounds_consistent": consistent if count else None,
        "exact_lower": lower if report_bounds else None, "exact_upper": upper if report_bounds else None,
        "max_lower_bound": lower if report_bounds else None,
        "provably_dead": dead, "provably_safe": safe,
        "max_projected_prod": projected, "triangulated_prod": point,
        "pred_low_90": low, "pred_high_90": high,
        "nearest_anchor": nearest.get("anchor_id"),
        "nearest_r": nearest_r,
        "nearest_tail_density": nearest.get("tail_density"),
        "prod_risk_tier": tier,
        "virgin_unexplored": virgin_unexplored,
        "prod_coverage_status": coverage_status,
    }


def summarize_anchor_hits(anchor_hits, *, r2_pca=None, prod_threshold=0.70):
    """Use measured directional endpoints when a full joint fit is unavailable."""
    weighted, total = 0.0, 0.0
    for hit in anchor_hits:
        r = hit["r"]
        if abs(r) < 0.35 or (r < 0 and hit.get("anchor_min_prod") is None):
            continue
        value = hit["anchor_max_prod"] if r >= 0 else -hit["anchor_min_prod"]
        weight = math.exp(-((math.acos(min(1.0, abs(r))) / 0.55) ** 2))
        weighted += weight * value
        total += weight
    estimate = weighted / total if total else None
    ranked = sorted(anchor_hits, key=lambda h: abs(h["r"]), reverse=True)
    projected = max((h["projected_prod"] for h in ranked if h["projected_prod"] is not None), default=None)
    return _summarize_predictions(ranked, estimate, None, r2_pca, prod_threshold,
                                  count=len(ranked), projected=projected,
                                  lower=max((h["lower_bound"] for h in ranked), default=-1.0),
                                  upper=min((h["upper_bound"] for h in ranked), default=1.0))


def _regional_anchors(anchors, region):
    return {aid: info for aid, info in anchors.items() if info.get("max_prod") is not None
            and (not region or not info.get("region") or str(info["region"]).upper() == region.upper())}


def _fit_anchors(anchors, aids, gram):
    return SphericalProdModel(aids, gram, [anchors[aid]["max_prod"] for aid in aids],
                              tail_densities=[_anchor_tail_density(anchors[aid]) for aid in aids],
                              min_prod=[anchors[aid].get("min_prod") for aid in aids])


def load_anchor_bundle(*, region=None, research_dir=None, min_days=60, pnl_dir=None, end_day=None):
    """Fit the anchor model on cached observations before the exclusive end day."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    anchors = _regional_anchors(load_prod_anchors(rdir), region)
    if not anchors:
        return {"anchors": {}, "series": {}, "model": None, "panel": correlation.prepare_panel({})}
    raw_map = pnl_snapshot.load_series_map(pnl_dir or rdir / "pnl", sorted(anchors), end_day=end_day)
    series = {
        aid: vals for aid, vals in raw_map.items()
        if len(vals) >= min_days and anchors.get(aid, {}).get("max_prod") is not None
    }
    panel = correlation.prepare_panel(series)
    model = None
    if len(series) >= 2:
        aids = sorted(series.keys())
        m = len(aids)
        pairs = correlation.matrix(series, min_overlap=min_days)
        if pairs["skipped"]:
            # A missing entry in the Gram matrix is not an orthogonal direction.
            return {"anchors": anchors, "series": series, "model": None, "panel": panel}
        gram = np.eye(m, dtype=np.float64)
        index = {aid: i for i, aid in enumerate(aids)}
        for pair in pairs["pairs"]:
            i, j = index[pair["a"]], index[pair["b"]]
            gram[i, j] = gram[j, i] = pair["r"]
        model = _fit_anchors(anchors, aids, gram)
    return {"anchors": anchors, "series": series, "model": model, "panel": panel}


def triangulate_series(alpha_id, candidate_series, anchor_bundle, *, min_overlap=60, prod_threshold=0.70):
    """Score one candidate `{date: pnl}` series against a preloaded anchor bundle (100% offline)."""
    if not candidate_series or not anchor_bundle:
        return None
    anchors = anchor_bundle.get("anchors") or {}
    anchor_series = anchor_bundle.get("series") or {}
    panel = anchor_bundle.get("panel")
    model = anchor_bundle.get("model")
    if isinstance(panel, correlation.ReferencePanel):
        if len(panel) == 0:
            return None
        measured = panel.max_against(candidate_series, min_overlap=min_overlap, exclude=alpha_id)
    else:
        if not anchor_series:
            return None
        measured = correlation.max_against(candidate_series, anchor_series, min_overlap=min_overlap)
    by_anchor = {row["with"]: row["r"] for row in measured["all"] if row["with"] != alpha_id}
    if not by_anchor:
        return None
    if model is not None:
        summary = model.predict([by_anchor.get(aid, math.nan) for aid in model.anchor_ids],
                                prod_threshold=prod_threshold)
    else:
        hits = [_anchor_hit(aid, r, anchors[aid]["max_prod"], anchors[aid].get("min_prod"),
                            _anchor_tail_density(anchors[aid])) for aid, r in by_anchor.items()]
        summary = summarize_anchor_hits(hits, prod_threshold=prod_threshold)
    summary["top_anchors"] = summary["top_anchors"][:3]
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


def _compact_registry_meta(doc, reg_upper):
    settings = doc.get("settings") or {}
    row_region = str(settings.get("region") or doc.get("region") or "").upper()
    if reg_upper and row_region != reg_upper:
        return None
    metrics = doc.get("metrics") or {}
    expr = doc.get("expression") or (doc.get("regular") or {}).get("code") or ""
    return {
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


def _read_registry_meta(research_dir, candidate_ids, *, region=None):
    """Read compact metadata from ``alpha-registry.jsonl`` for candidate PnL IDs."""
    reg_path = Path(research_dir) / "alpha-registry.jsonl"
    meta = {}
    if not candidate_ids or not reg_path.exists():
        return meta
    reg_upper = str(region).upper() if region else None
    try:
        with alpha_registry.indexed_registry(str(reg_path)) as index:
            if index is not None:
                rows = index.latest_by_alpha_ids(candidate_ids)
                for aid, doc in rows.items():
                    compact = _compact_registry_meta(doc, reg_upper)
                    if compact is not None:
                        meta[aid] = compact
                return meta
    except sqlite3.Error:
        pass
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
            compact = _compact_registry_meta(doc, reg_upper)
            if compact is not None:
                meta[aid] = compact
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
    mat = np.empty((len(dates), len(cols)), dtype=np.float64, order="F")
    for j, aid in enumerate(cols):
        mat[:, j] = np.fromiter(map(smap[aid].get, dates), dtype=np.float64, count=len(dates))
    observed = np.isfinite(mat)
    counts = observed.sum(axis=0)
    low = mat.min(axis=0, where=observed, initial=np.inf)
    high = mat.max(axis=0, where=observed, initial=-np.inf)
    mat[~observed] = 0.0
    magnitude = np.maximum(np.abs(low), np.abs(high))
    magnitude[(counts == 0) | (magnitude == 0.0)] = 1.0
    mat /= magnitude
    means = mat.sum(axis=0) / np.maximum(counts, 1)
    # Mean imputation gives missing dates zero centered exposure, not zero raw PnL.
    np.subtract(mat, means, out=mat, where=observed)
    norms = np.sqrt(np.einsum("ij,ij->j", mat, mat))
    keep = (counts >= 2) & (high > low) & (norms > 0.0)
    if int(keep.sum()) < 2:
        raise CliError("NOT_FOUND", "cached PnL series have zero variance",
                       "check cached PnL files under the research directory")
    cols = [c for c, ok in zip(cols, keep) if ok]
    sharpes = means[keep] / norms[keep] * np.sqrt(252.0 * (counts[keep] - 1))
    z_unit = mat if keep.all() else mat[:, keep]
    z_unit /= norms[keep]
    k = max(1, min(int(pcs), len(cols) - 1, len(dates) - 1))
    corr_mat = z_unit.T @ z_unit
    # The correlation matrix is already needed for peers. Diagonalize the
    # smaller Gram matrix instead of computing both sides of a full SVD.
    if len(cols) <= len(dates):
        eigen, vectors = np.linalg.eigh(corr_mat)
        r2_pca = (vectors[:, -k:] ** 2) @ np.maximum(0.0, eigen[-k:])
    else:
        eigen, vectors = np.linalg.eigh(z_unit @ z_unit.T)
        r2_pca = ((vectors[:, -k:].T @ z_unit) ** 2).sum(axis=0)
    np.clip(r2_pca, 0.0, 1.0, out=r2_pca)
    var_explained = [round(float(value / len(cols)), 4) for value in eigen[:-k-1:-1]]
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
        "observed": None if observed.all() else observed[:, keep],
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

    anchors = _regional_anchors(anchors, region)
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
                ml.fetch_daily_pnls(session, missing, cache_dir=pnl_dir, max_age_hours=720.0)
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
    a_col_indices = [col_idx[aid] for aid in present_anchor_ids]
    spherical_model = _fit_anchors(anchors, present_anchor_ids, corr_mat[np.ix_(a_col_indices, a_col_indices)])
    observed = model["observed"]

    results = []
    missing_targets = []
    for aid in target_ids:
        if aid not in col_idx:
            missing_targets.append(aid)
            continue
        i = col_idx[aid]
        s_i = float(sharpes[i])
        r2_i = float(r2_pca[i])

        r_vec = corr_mat[i, a_col_indices]
        if observed is not None:
            overlap = (observed[:, i, None] & observed[:, a_col_indices]).sum(axis=0)
            r_vec[overlap < max(3, min(60, min_days))] = np.nan
        tri = spherical_model.predict(r_vec, r2_pca=r2_i, exclude_index=anchor_pos_map.get(aid))
        anchor_hits = tri["top_anchors"]
        top_anchor = anchor_hits[0] if anchor_hits else None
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
                # Project the signed blend against the matching production extreme.
                blend_projections = []
                for pos, anch_id in enumerate(present_anchor_ids):
                    if anch_id == aid or not math.isfinite(r_vec[pos]):
                        continue
                    blend_r = (r_vec[pos] + sign_j * corr_mat[j, a_col_indices[pos]]) / blend_norm
                    endpoint = anchors[anch_id].get("max_prod" if blend_r >= 0 else "min_prod")
                    if endpoint is not None:
                        blend_projections.append(float(blend_r * endpoint))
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
            "model_kernel": tri.get("model_kernel"),
            "model_loo_cov90": tri.get("model_loo_cov90"),
            "interval_method": tri.get("interval_method"),
            "bounds_consistent": tri["bounds_consistent"],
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
