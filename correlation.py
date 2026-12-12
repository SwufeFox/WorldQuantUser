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


def _encode_panel(rows, np):
    """Center rows in place, using a mask only when the panel has gaps."""
    days = tuple(rows[0])
    aligned = all(tuple(row) == days for row in rows)
    if not aligned:
        columns = {day: i for i, day in enumerate(dict.fromkeys(chain.from_iterable(rows)))}
    width = len(days) if aligned else len(columns)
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
    return values, mask, low == high


def _pair_correlations(rows, min_overlap, split=None):
    """Yield (i, j, n, r) for the upper triangle or a target/reference rectangle."""
    size = len(rows)
    stop = size if split is None else split
    count = size * (size - 1) // 2 if split is None else split * (size - split)
    np = None
    if count >= 6:
        try:
            import numpy as np
        except ImportError:
            pass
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
