#!/usr/bin/env python3
"""Correlation maths for daily PnL series.

Why this is a module and not a script: the same handful of calculations came up
every time an alpha was judged, and each time they were rewritten by hand. That
is where mistakes come from. Two in particular were made repeatedly and are now
encoded once, with the trap named:

1. **Two alphas that each look independent of the existing pool can still be
   correlated with each other.** Judging a pair only against the book hides
   shared exposures. :func:`matrix` therefore reports every pair, not just
   each candidate's maximum.

2. **A shared factor makes unrelated signals look alike.** If two alphas load on
   the same leg, their raw correlation is mostly that leg.
   :func:`residualize` strips a chosen control series first, and the honest
   question is whether correlation survives that.

Everything here is pure: no network, no files, no globals. Dates are compared as
strings (``YYYY-MM-DD``), which is how the API returns them and sorts correctly.
"""

from __future__ import annotations

import math
from itertools import chain
from operator import mul
from statistics import median

__all__ = [
    "align",
    "spectrum",
    "pearson",
    "center_for_pearson",
    "pearson_centered",
    "matrix",
    "max_against",
    "matrix_against_refs",
    "ReferencePanel",
    "prepare_panel",
    "residualize",
    "beta",
]


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def align(left, right, min_overlap=200):
    """Return ``(x, y, dates)`` on the dates both series share.

    ``min_overlap`` guards against the classic mistake of correlating two series
    that overlap for a few weeks during an unusual stretch and treating the
    result as a property of the strategies.
    """
    smaller, other = (left, right) if len(left) <= len(right) else (right, left)
    shared = [day for day, value in smaller.items()
              if day in other and _finite(value) and _finite(other[day])]
    if len(shared) < min_overlap:
        return [], [], []
    shared.sort()
    return ([left[d] for d in shared], [right[d] for d in shared], shared)


def pearson(x, y, *, min_points=3):
    """Pearson correlation, or ``None`` when it is not defined.

    A constant series has no correlation with anything; returning ``None`` rather
    than 0.0 keeps that distinct from "measured as uncorrelated".
    """
    n = len(x)
    if n < min_points or n != len(y):
        return None
    return pearson_centered(center_for_pearson(x, min_points=min_points),
                            center_for_pearson(y, min_points=min_points))


def center_for_pearson(values, *, min_points=3):
    """Center a rescaled series and compute its norm once for reuse."""
    if len(values) < max(2, min_points) or not all(map(math.isfinite, values)):
        return None
    low, high = min(values), max(values)
    if low == high:
        return None
    # Subtract the midpoint before scaling to preserve variation on large offsets.
    # Halving first also keeps the range finite for values near +/- DBL_MAX.
    origin = low * 0.5 + high * 0.5
    scale = max(high - origin, origin - low)
    centered = [(value - origin) / scale for value in values]
    mean = math.fsum(centered) / len(centered)
    for i, value in enumerate(centered):
        centered[i] = value - mean
    return centered, math.sqrt(math.fsum(map(mul, centered, centered)))


def _bounded(r):
    # Preserve the inclusive |r| == 1 gate after dot-product roundoff.
    return math.copysign(1.0, r) if abs(r) >= 1.0 - 1e-15 else r


def pearson_centered(left, right):
    """Correlate two prepared series with the same observations in the same order."""
    if left is None or right is None:
        return None
    x, x_norm = left
    y, y_norm = right
    if len(x) != len(y):
        return None
    return _bounded(math.fsum(map(mul, x, y)) / (x_norm * y_norm))


def beta(target, control, min_overlap=200):
    """OLS slope of ``target`` on ``control``, or ``None`` if undefined."""
    x, y, _ = align(control, target, min_overlap)
    if not x:
        return None
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    sxx = sum((v - mean_x) ** 2 for v in x)
    if sxx <= 0:
        return None
    sxy = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
    return sxy / sxx


def residualize(target, controls, min_overlap=200):
    """Remove the projection of ``target`` onto ``controls``, returning a series.

    ``controls`` may be a single series or a list. Each is removed in turn from
    the running residual, which is the usual sequential projection and is exact
    for orthogonal controls and approximate otherwise. The point is not perfect
    econometrics; it is answering "does this correlation survive removing the
    factor we both load on".
    """
    if isinstance(controls, dict):
        controls = [controls]
    series = dict(target)
    dates = sorted(series)
    for control in controls:
        shared = [d for d in dates if d in control]
        if len(shared) < min_overlap:
            continue
        # beta() works on date-keyed dicts, not bare lists: passing the extracted
        # values would make it try to index a list with a date.
        slope = beta({d: series[d] for d in shared},
                     {d: control[d] for d in shared}, min_overlap=1)
        if slope is None:
            continue
        for d in shared:
            series[d] = series[d] - slope * control[d]
    return series


def _import_numpy():
    try:
        import numpy as np
        return np
    except ImportError:
        return None


def _encode_panel(rows, np, *, return_index=False):
    """Center rows in place, using a mask only when the panel has gaps."""
    days = tuple(rows[0])
    aligned = all(tuple(row) == days for row in rows)
    if not aligned:
        columns = {day: i for i, day in enumerate(dict.fromkeys(chain.from_iterable(rows)))}
        days = tuple(columns)
    elif return_index:
        columns = {day: i for i, day in enumerate(days)}
    width = len(days)
    values = np.empty((len(rows), width), dtype=np.float64)
    if not aligned:
        values.fill(np.nan)
    for i, row in enumerate(rows):
        data = np.fromiter((v if type(v) in (int, float) else math.nan for v in row.values()),
                           dtype=np.float64, count=len(row))
        if aligned:
            values[i] = data
        else:
            indices = np.fromiter(map(columns.__getitem__, row), dtype=np.intp, count=len(row))
            values[i, indices] = data

    valid = np.isfinite(values)
    if valid.all():
        mask = None
        low, high = values.min(axis=1), values.max(axis=1)
    else:
        mask = valid.astype(np.float64)
        low = values.min(axis=1, where=valid, initial=np.inf)
        high = values.max(axis=1, where=valid, initial=-np.inf)
        empty = low > high
        low[empty] = high[empty] = 0.0
        values[~valid] = 0.0

    origin = low * 0.5 + high * 0.5
    scale = np.maximum(high - origin, origin - low)
    scale[scale == 0.0] = 1.0
    np.subtract(values, origin[:, None], out=values, where=valid)
    values /= scale[:, None]
    if mask is None:
        values -= values.mean(axis=1, keepdims=True)
    else:
        means = values.sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)
        np.subtract(values, means[:, None], out=values, where=valid)
    if return_index:
        return values, mask, low == high, days, columns
    return values, mask, low == high


def _pair_correlations(rows, min_overlap, split=None):
    """Yield (i, j, n, r) for the upper triangle or a target/reference rectangle."""
    size = len(rows)
    stop = size if split is None else split
    count = size * (size - 1) // 2 if split is None else split * (size - split)
    np = _import_numpy() if count >= 6 else None
    if np is None or not any(rows):
        for i in range(stop):
            for j in range(i + 1 if split is None else split, size):
                x, y, dates = align(rows[i], rows[j], min_overlap)
                yield i, j, len(dates), pearson(x, y)
        return

    values, mask, flat = _encode_panel(rows, np)
    start = 0 if split is None else split
    left, right = values[:stop], values[start:]
    if mask is None:
        n = values.shape[1]
        norms = np.sqrt(np.einsum("ij,ij->i", values, values))
        norms[flat] = 1.0
        values /= norms[:, None]
        products = left @ right.T if n >= max(min_overlap, 3) else None
        for i in range(stop):
            for j in range(i + 1 if split is None else start, size):
                r = (None if products is None or flat[i] or flat[j]
                     else _bounded(float(products[i, j - start])))
                yield i, j, n if n >= min_overlap else 0, r
        return

    # A missing day must be removed from *both* means and both sums of squares.
    ml, mr = mask[:stop], mask[start:]
    counts = ml @ mr.T
    sx = left @ mr.T
    xx = (left * left) @ mr.T
    sy = sx.T if split is None else ml @ right.T
    yy = xx.T if split is None else ml @ (right * right).T
    xy = left @ right.T
    for i in range(stop):
        for j in range(i + 1 if split is None else start, size):
            k = j - start
            n = int(counts[i, k])
            if n < max(min_overlap, 3) or flat[i] or flat[j]:
                yield i, j, n if n >= min_overlap else 0, None
                continue
            x, y = float(sx[i, k]), float(sy[i, k])
            x2, y2 = float(xx[i, k]), float(yy[i, k])
            vx, vy = x2 - x * x / n, y2 - y * y / n
            # Nearly constant on just the intersection: subtracting two similar
            # moments loses precision. Recenter that pair on its actual dates.
            if vx <= 1e-6 * max(x2, 1.0) or vy <= 1e-6 * max(y2, 1.0):
                a, b, _ = align(rows[i], rows[j], min_overlap)
                r = pearson(a, b)
            else:
                r = _bounded((float(xy[i, k]) - x * y / n) / math.sqrt(vx * vy))
            yield i, j, n, r


def matrix(pnls, min_overlap=200):
    """Pairwise correlation for ``{name: series}``.

    Returns ``{"ids", "pairs", "measured", "skipped"}``. Pairs whose overlap is
    too short are listed in ``skipped`` rather than silently dropped, because a
    missing pair and a zero pair mean different things. Each skip carries a
    ``reason``: ``short_overlap`` is a data problem that waiting can fix, while
    ``undefined`` means one series is flat, which is a property of the alpha and
    will not improve.
    """
    ids = sorted(pnls)
    pairs = []
    skipped = []
    rows = [pnls[name] or {} for name in ids]
    for i, j, n, r in _pair_correlations(rows, min_overlap):
        if r is None:
            skipped.append({"a": ids[i], "b": ids[j], "n": n,
                            "reason": "short_overlap" if not n else "undefined"})
        else:
            pairs.append({"a": ids[i], "b": ids[j], "r": r, "n": n})
    return {"ids": ids, "pairs": pairs, "measured": len(pairs),
            "skipped": skipped}


def matrix_against_refs(targets, refs, min_overlap=200):
    """Compute signed correlations against a shared reference panel for all targets."""
    target_ids, ref_ids = list(targets), list(refs)
    results = {tid: {"max": None, "all": []} for tid in target_ids}
    if not target_ids or not ref_ids:
        return results
    rows = [row or {} for row in chain(targets.values(), refs.values())]
    split = len(target_ids)
    for i, j, n, r in _pair_correlations(rows, min_overlap, split):
        if r is not None:
            results[target_ids[i]]["all"].append({"with": ref_ids[j - split], "r": r, "n": n})
    for result in results.values():
        scores = result["all"]
        scores.sort(key=lambda row: abs(row["r"]), reverse=True)
        if scores:
            result["max"] = scores[0]
    return results


def max_against(target, refs, min_overlap=200):
    """Highest absolute correlation of ``target`` against each reference.

    Returns ``{"max": {...} or None, "all": [...]}`` sorted by absolute value, so
    the caller can see the runner-up and tell a single near-duplicate apart from
    a broad resemblance.
    """
    return matrix_against_refs({0: target}, refs, min_overlap=min_overlap)[0]


def _sorted_finite_days(row):
    """Return a sorted tuple of dates in ``row`` that have finite numeric values."""
    if not row:
        return ()
    if all(_finite(v) for v in row.values()):
        keys = tuple(row)
        if all(a <= b for a, b in zip(keys, keys[1:])):
            return keys
        return tuple(sorted(keys))
    return tuple(sorted(d for d, v in row.items() if _finite(v)))


class ReferencePanel:
    """Immutable pre-encoded reference panel for repeated ``max_against`` queries.

    Encodes a mapping of ``{ref_id: {date: value}}`` once so callers scoring many
    candidate series against the same book or anchor set only project each target
    series onto the panel's date index. Supports both NumPy vectorized scoring
    and pure-Python stdlib fast-path scoring, and retains raw reference dicts for
    exact near-constant intersection and unaligned fallbacks.
    """

    __slots__ = (
        "_ref_ids",
        "_id_to_index",
        "_raw_rows",
        "_width",
        "_np",
        "_days",
        "_columns",
        "_values",
        "_values_sq",
        "_mask",
        "_mask_counts",
        "_values_sum",
        "_values_sq_sum",
        "_flat",
        "_unit_values",
        "_common_days",
        "_by_days",
        "_ref_centered",
    )

    def __init__(self, refs):
        """Construct an immutable pre-encoded panel from ``{ref_id: series}``."""
        refs = refs or {}
        ref_ids = tuple(refs)
        id_to_index = {rid: i for i, rid in enumerate(ref_ids)}
        raw_rows = tuple(row or {} for row in refs.values())

        set_attr = object.__setattr__
        set_attr(self, "_ref_ids", ref_ids)
        set_attr(self, "_id_to_index", id_to_index)
        set_attr(self, "_raw_rows", raw_rows)
        set_attr(self, "_days", ())
        set_attr(self, "_columns", {})
        set_attr(self, "_values", None)
        set_attr(self, "_values_sq", None)
        set_attr(self, "_mask", None)
        set_attr(self, "_mask_counts", None)
        set_attr(self, "_values_sum", None)
        set_attr(self, "_values_sq_sum", None)
        set_attr(self, "_flat", None)
        set_attr(self, "_unit_values", None)
        set_attr(self, "_common_days", None)
        set_attr(self, "_by_days", {})
        set_attr(self, "_ref_centered", ())

        if not ref_ids or not any(raw_rows):
            set_attr(self, "_width", 0)
            set_attr(self, "_np", None)
            return

        np = _import_numpy()
        set_attr(self, "_np", np)
        if np is not None:
            values, mask, flat, days, columns = _encode_panel(raw_rows, np, return_index=True)
            values_sq = values * values
            if mask is None:
                norms = np.sqrt(np.einsum("ij,ij->i", values, values))
                norms[flat] = 1.0
                unit_values = values / norms[:, None]
                mask_counts = None
                values_sum = None
                values_sq_sum = None
            else:
                unit_values = None
                mask_counts = mask.sum(axis=1)
                values_sum = values.sum(axis=1)
                values_sq_sum = values_sq.sum(axis=1)

            for arr in (values, values_sq, mask, mask_counts, values_sum, values_sq_sum, flat, unit_values):
                if arr is not None:
                    arr.flags.writeable = False

            set_attr(self, "_width", len(days))
            set_attr(self, "_days", days)
            set_attr(self, "_columns", columns)
            set_attr(self, "_values", values)
            set_attr(self, "_values_sq", values_sq)
            set_attr(self, "_mask", mask)
            set_attr(self, "_mask_counts", mask_counts)
            set_attr(self, "_values_sum", values_sum)
            set_attr(self, "_values_sq_sum", values_sq_sum)
            set_attr(self, "_flat", flat)
            set_attr(self, "_unit_values", unit_values)
            return

        # Pure-Python stdlib path: pre-compute sorted finite date tuples and centered vectors.
        by_days = {}
        ref_centered = []
        width = 0
        for idx, row in enumerate(raw_rows):
            d_tuple = _sorted_finite_days(row)
            if len(d_tuple) > width:
                width = len(d_tuple)
            by_days.setdefault(d_tuple, []).append(idx)
            if len(d_tuple) >= 3:
                ref_centered.append(center_for_pearson([row[d] for d in d_tuple]))
            else:
                ref_centered.append(None)

        frozen_by_days = {k: tuple(v) for k, v in by_days.items()}
        common_days = next(iter(frozen_by_days)) if len(frozen_by_days) == 1 else None
        set_attr(self, "_width", width)
        set_attr(self, "_common_days", common_days)
        set_attr(self, "_by_days", frozen_by_days)
        set_attr(self, "_ref_centered", tuple(ref_centered))

    def __setattr__(self, name, value):
        """Prevent mutation after construction."""
        raise AttributeError("ReferencePanel is immutable")

    def __delattr__(self, name):
        """Prevent attribute deletion after construction."""
        raise AttributeError("ReferencePanel is immutable")

    @property
    def ref_ids(self):
        """Ordered tuple of reference IDs stored in this panel."""
        return self._ref_ids

    def __len__(self):
        """Return the number of reference series in this panel."""
        return len(self._ref_ids)

    def __contains__(self, ref_id):
        """Return whether ``ref_id`` is present in this panel."""
        return ref_id in self._id_to_index

    def _max_against_numpy(self, target, min_overlap, exclude_idx):
        np = self._np
        width = self._width
        min_n = max(min_overlap, 3)

        if len(target) == width and tuple(target) == self._days:
            t_vals = np.fromiter(
                (v if type(v) in (int, float) else math.nan for v in target.values()),
                dtype=np.float64,
                count=width,
            )
            t_valid = np.isfinite(t_vals)
            t_all_valid = bool(t_valid.all())
            if t_all_valid:
                if width < min_n:
                    return {"max": None, "all": []}
            else:
                t_count = int(t_valid.sum())
                if t_count < min_n:
                    return {"max": None, "all": []}
                t_vals[~t_valid] = 0.0
        else:
            cols_get = self._columns.get
            t_indices = []
            t_data = []
            for day, v in target.items():
                idx = cols_get(day)
                if idx is not None and type(v) in (int, float) and math.isfinite(v):
                    t_indices.append(idx)
                    t_data.append(v)
            t_count = len(t_indices)
            if t_count < min_n:
                return {"max": None, "all": []}
            t_all_valid = t_count == width
            if t_all_valid:
                t_vals = np.empty(width, dtype=np.float64)
                t_vals[t_indices] = t_data
                t_valid = None
            else:
                t_vals = np.zeros(width, dtype=np.float64)
                t_valid = np.zeros(width, dtype=bool)
                idx_arr = np.asarray(t_indices, dtype=np.intp)
                t_vals[idx_arr] = t_data
                t_valid[idx_arr] = True

        # Center and rescale target using the exact midpoint formula from _encode_panel.
        if t_all_valid:
            low = float(t_vals.min())
            high = float(t_vals.max())
            if low == high:
                return {"max": None, "all": []}
            origin = low * 0.5 + high * 0.5
            scale = max(high - origin, origin - low)
            t_vals = (t_vals - origin) / scale
            t_vals -= t_vals.mean()
        else:
            valid_slice = t_vals[t_valid]
            low = float(valid_slice.min())
            high = float(valid_slice.max())
            if low == high:
                return {"max": None, "all": []}
            origin = low * 0.5 + high * 0.5
            scale = max(high - origin, origin - low)
            np.subtract(t_vals, origin, out=t_vals, where=t_valid)
            t_vals /= scale
            mean = float(t_vals.sum()) / float(t_count)
            np.subtract(t_vals, mean, out=t_vals, where=t_valid)

        ref_ids = self._ref_ids
        flat = self._flat
        scores = []

        # Fast path: gap-free panel and gap-free target.
        if self._mask is None and t_all_valid:
            t_norm = math.sqrt(float(np.dot(t_vals, t_vals)))
            if t_norm == 0.0:
                return {"max": None, "all": []}
            products = self._unit_values @ (t_vals / t_norm)
            for j, rid in enumerate(ref_ids):
                if j == exclude_idx or flat[j]:
                    continue
                scores.append({"with": rid, "r": _bounded(float(products[j])), "n": width})
            scores.sort(key=lambda row: abs(row["r"]), reverse=True)
            return {"max": scores[0] if scores else None, "all": scores}

        # Masked path: remove missing days from both means and both sums of squares.
        raw_rows = self._raw_rows
        if self._mask is not None and not t_all_valid:
            t_mask = t_valid.astype(np.float64)
            counts = self._mask @ t_mask
            sx = self._mask @ t_vals
            xx = self._mask @ (t_vals * t_vals)
            sy = self._values @ t_mask
            yy = self._values_sq @ t_mask
            xy = self._values @ t_vals
            for j, rid in enumerate(ref_ids):
                if j == exclude_idx or flat[j]:
                    continue
                n = int(counts[j])
                if n < min_n:
                    continue
                x, y = float(sx[j]), float(sy[j])
                x2, y2 = float(xx[j]), float(yy[j])
                vx, vy = x2 - x * x / n, y2 - y * y / n
                if vx <= 1e-6 * max(x2, 1.0) or vy <= 1e-6 * max(y2, 1.0):
                    a, b, _ = align(target, raw_rows[j], min_overlap)
                    r = pearson(a, b)
                    if r is None:
                        continue
                else:
                    r = _bounded((float(xy[j]) - x * y / n) / math.sqrt(vx * vy))
                scores.append({"with": rid, "r": r, "n": n})
        elif self._mask is not None:
            # Panel has gaps, target is valid on every panel column.
            counts = self._mask_counts
            sx = self._mask @ t_vals
            xx = self._mask @ (t_vals * t_vals)
            sy = self._values_sum
            yy = self._values_sq_sum
            xy = self._values @ t_vals
            for j, rid in enumerate(ref_ids):
                if j == exclude_idx or flat[j]:
                    continue
                n = int(counts[j])
                if n < min_n:
                    continue
                x, y = float(sx[j]), float(sy[j])
                x2, y2 = float(xx[j]), float(yy[j])
                vx, vy = x2 - x * x / n, y2 - y * y / n
                if vx <= 1e-6 * max(x2, 1.0) or vy <= 1e-6 * max(y2, 1.0):
                    a, b, _ = align(target, raw_rows[j], min_overlap)
                    r = pearson(a, b)
                    if r is None:
                        continue
                else:
                    r = _bounded((float(xy[j]) - x * y / n) / math.sqrt(vx * vy))
                scores.append({"with": rid, "r": r, "n": n})
        else:
            # Panel is gap-free, target has gaps (t_count >= min_n already checked).
            t_mask = t_valid.astype(np.float64)
            x = float(t_vals.sum())
            x2 = float(np.dot(t_vals, t_vals))
            vx = x2 - x * x / t_count
            sy = self._values @ t_mask
            yy = self._values_sq @ t_mask
            xy = self._values @ t_vals
            x_low_var = vx <= 1e-6 * max(x2, 1.0)
            for j, rid in enumerate(ref_ids):
                if j == exclude_idx or flat[j]:
                    continue
                y, y2 = float(sy[j]), float(yy[j])
                vy = y2 - y * y / t_count
                if x_low_var or vy <= 1e-6 * max(y2, 1.0):
                    a, b, _ = align(target, raw_rows[j], min_overlap)
                    r = pearson(a, b)
                    if r is None:
                        continue
                else:
                    r = _bounded((float(xy[j]) - x * y / t_count) / math.sqrt(vx * vy))
                scores.append({"with": rid, "r": r, "n": t_count})

        scores.sort(key=lambda row: abs(row["r"]), reverse=True)
        return {"max": scores[0] if scores else None, "all": scores}

    def _max_against_stdlib(self, target, min_overlap, exclude_idx):
        ref_ids = self._ref_ids
        raw_rows = self._raw_rows
        ref_centered = self._ref_centered
        common_days = self._common_days
        min_n = max(min_overlap, 3)

        # Ultra-fast aligned check when all refs share one sorted date tuple.
        if common_days is not None and len(target) == len(common_days) and tuple(target) == common_days:
            t_values = list(target.values())
            if all(_finite(v) for v in t_values):
                n = len(common_days)
                if n < min_n:
                    return {"max": None, "all": []}
                t_centered = center_for_pearson(t_values)
                if t_centered is None:
                    return {"max": None, "all": []}
                scores = []
                for j, rid in enumerate(ref_ids):
                    if j == exclude_idx:
                        continue
                    r = pearson_centered(t_centered, ref_centered[j])
                    if r is not None:
                        scores.append({"with": rid, "r": r, "n": n})
                scores.sort(key=lambda row: abs(row["r"]), reverse=True)
                return {"max": scores[0] if scores else None, "all": scores}

        t_days = _sorted_finite_days(target)
        if len(t_days) < min_n:
            return {"max": None, "all": []}

        aligned_indices = self._by_days.get(t_days)
        if aligned_indices is not None:
            t_centered = center_for_pearson([target[d] for d in t_days])
            aligned_set = set(aligned_indices)
        else:
            t_centered = None
            aligned_set = None

        n_aligned = len(t_days)
        scores = []
        for j, rid in enumerate(ref_ids):
            if j == exclude_idx:
                continue
            if aligned_set is not None and j in aligned_set:
                r = pearson_centered(t_centered, ref_centered[j])
                if r is not None:
                    scores.append({"with": rid, "r": r, "n": n_aligned})
            else:
                x, y, dates = align(target, raw_rows[j], min_overlap)
                r = pearson(x, y)
                if r is not None:
                    scores.append({"with": rid, "r": r, "n": len(dates)})

        scores.sort(key=lambda row: abs(row["r"]), reverse=True)
        return {"max": scores[0] if scores else None, "all": scores}

    def max_against(self, target, min_overlap=200, *, exclude=None):
        """Compute signed correlations of ``target`` against all references in this panel.

        Returns ``{"max": {...} or None, "all": [...]}`` sorted by ``|r|`` descending,
        matching :func:`max_against`. When ``exclude`` matches a reference ID in the
        panel, that reference is skipped without copying the panel.
        """
        if not target or not self._ref_ids or self._width == 0:
            return {"max": None, "all": []}
        exclude_idx = self._id_to_index.get(exclude) if exclude is not None else None
        if self._np is not None:
            return self._max_against_numpy(target, min_overlap, exclude_idx)
        return self._max_against_stdlib(target, min_overlap, exclude_idx)


def prepare_panel(refs):
    """Pre-encode ``{ref_id: series}`` into an immutable :class:`ReferencePanel`."""
    if isinstance(refs, ReferencePanel):
        return refs
    return ReferencePanel(refs)


def aggregate(series, frequency="d"):
    """Aggregate a daily PnL series to weekly or monthly buckets.

    Daily values are used for correlation decisions. Weekly and monthly aggregates
    are diagnostics for distinguishing slower shared exposure from identical daily
    behavior; aggregation changes the statistic being compared.

    Buckets are keyed by calendar period, so two series only line up when they share the
    bucket - which is what ``align`` needs.
    """
    if frequency == "d":
        return dict(series or {})
    out = {}
    for key, value in (series or {}).items():
        if not isinstance(key, str) or len(key) < 10:
            continue
        if frequency == "m":
            bucket = key[:7]
        else:
            try:
                day = int(key[8:10])
            except ValueError:
                continue
            bucket = "%s-w%02d" % (key[:7], (day - 1) // 7 + 1)
        out[bucket] = out.get(bucket, 0.0) + float(value)
    return out


#: Screening adjustment for local daily Pearson. Differences in peer sets and
#: timestamps can exceed this adjustment, so it cannot replace the platform check.
PLATFORM_BIAS = 0.015

#: How close to the limit counts as undecided rather than clear. A candidate sitting just
#: under the line is worth submitting, but not worth trusting as a new bet.
BORDERLINE_BAND = 0.03


def classify(daily_correlation, threshold=0.7, platform_bias=PLATFORM_BIAS):
    """Turn a daily correlation into the verdict the platform will probably reach.

    Returns ``(verdict, estimated_platform)``. The estimate *adds* the measured bias, which
    is why an alpha at 0.66 locally is worth trying and one at 0.70 is not. Getting the sign
    wrong here is expensive in one direction only: it spends submissions on alphas that were
    always going to be refused.

    The limit is on ``|r|``. The platform blocks a candidate that mirrors an existing alpha
    whatever the direction, so a peer at -0.95 blocks exactly as hard as one at +0.95; an
    earlier version compared the signed value and called a perfect mirror ``clear``.
    ``None`` means nothing was measured, which is ``unknown`` rather than ``clear``.
    """
    if daily_correlation is None or not math.isfinite(daily_correlation):
        return "unknown", None
    estimate = round(min(1.0, abs(daily_correlation) + platform_bias), 4)
    if estimate >= threshold:
        return "blocked", estimate
    if estimate >= threshold - BORDERLINE_BAND:
        return "borderline", estimate
    return "clear", estimate


def spectrum(ids, pairs):
    """How many *independent* bets a correlated set really is.

    ``effective_bets`` is the squared trace divided by the squared Frobenius
    norm. ``pc1_share`` uses the largest symmetric eigenvalue, including when
    its eigenvector is orthogonal to an equal-weight portfolio. Both need a
    complete set of measurements.

    The cluster count answers a different question. Diffuse correlation can leave
    most pairs below a clustering threshold while substantially reducing the
    number of effective bets.
    """
    n = len(ids)
    if not isinstance(pairs, (list, tuple)):
        pairs = list(pairs)
    off = [abs(pair["r"]) for pair in pairs]
    summary = {"effective_bets": None, "pc1_share": None,
               "median_abs_r": round(median(off), 3) if off else None,
               "pairs_measured": len(off)}
    if n < 2 or len(off) != n * (n - 1) // 2:
        return summary

    import numpy as np

    index = {name: position for position, name in enumerate(ids)}
    matrix = np.eye(n)
    for pair in pairs:
        i, j = index[pair["a"]], index[pair["b"]]
        matrix[i, j] = matrix[j, i] = pair["r"]
    frobenius = n + 2.0 * math.fsum(map(mul, off, off))
    summary["effective_bets"] = round(n * n / frobenius, 2)
    summary["pc1_share"] = round(float(np.linalg.eigvalsh(matrix)[-1]) / n, 3)
    return summary
