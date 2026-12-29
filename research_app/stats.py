"""One Sharpe, one correlation, one place.

There were four Sharpe implementations in this repo: ``ledger`` and the half-split in
``experiments`` divided the variance by ``n``, ``legs`` divided by ``n-1`` and required at
least 30 points, and ``pairs`` / ``independence`` leaned on numpy's ``ddof=1``. On a
1236-day series the difference is 0.04% and nobody notices; on a half-split of 600 days or
a short window it is a silent fork in the numbers two commands report for the same alpha.

The convention here is the population form (divide by ``n``), because that is what the
ledger and the half-split already used and those are the numbers every decision was made
on. Changing the convention would move historical reports; unifying the code does not.
"""

import math

from correlation import pearson

#: Below this many points a Sharpe is not reported, it is guessed.
MIN_POINTS = 30
MIN_PORTFOLIO_OVERLAP = 120
FITNESS_TURNOVER_FLOOR = 0.125
# Recheck decisive comparisons with the scalar kernel within this band.
CORRELATION_ROUNDOFF = 1e-10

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


def breakeven_bp(region: str | None) -> float:
    """Return empirical OOS margin breakeven in basis points for *region*."""
    return BREAKEVEN_BP.get(str(region or "").strip().upper(), DEFAULT_BREAKEVEN_BP)


def regular_sharpe_bar(region: str | None) -> float:
    """Return the Regular-alpha IS Sharpe submission bar for *region* (2.08 on CHN, 1.58 elsewhere)."""
    return 2.08 if str(region or "").strip().upper() == "CHN" else 1.58


def is_finite_number(value):
    """True when ``value`` is a finite ``int`` or ``float`` (excluding ``bool``)."""
    return type(value) in (int, float) and math.isfinite(value)


def platform_fitness(sharpe, returns, turnover):
    """BRAIN Fitness for a complete set of reported metrics."""
    return sharpe * math.sqrt(abs(returns) / max(turnover, FITNESS_TURNOVER_FLOOR))


def net_sharpe_bps(sharpe, margin_bp, cost_bps):
    """Compute BRAIN cost-adjusted net Sharpe: ``sharpe * (1 - cost_bps / margin_bp)``."""
    if not is_finite_number(sharpe) or not is_finite_number(margin_bp) or not is_finite_number(cost_bps) or margin_bp <= 0:
        return None
    return round(float(sharpe) * (1.0 - float(cost_bps) / float(margin_bp)), 2)


def audit_is_metrics(raw_metrics):
    """Scale IS metrics into audit units (pct/bp) plus 5/10/20 bps net Sharpe."""
    metrics = raw_metrics or {}
    sharpe_val = metrics.get("sharpe")
    turnover = metrics.get("turnover")
    margin = metrics.get("margin")
    returns = metrics.get("returns")
    drawdown = metrics.get("drawdown")
    margin_bp = round(float(margin) * 10000.0, 2) if margin is not None else None
    return {
        "sharpe": sharpe_val,
        "fitness": metrics.get("fitness"),
        "turnover_pct": round(float(turnover) * 100.0, 2) if turnover is not None else None,
        "margin_bp": margin_bp,
        "returns_pct": round(float(returns) * 100.0, 2) if returns is not None else None,
        "drawdown_pct": round(float(drawdown) * 100.0, 2) if drawdown is not None else None,
        "net_sharpe_5bp": net_sharpe_bps(sharpe_val, margin_bp, 5.0),
        "net_sharpe_10bp": net_sharpe_bps(sharpe_val, margin_bp, 10.0),
        "net_sharpe_20bp": net_sharpe_bps(sharpe_val, margin_bp, 20.0),
    }


NON_BLOCKING_WARNING_CHECKS = frozenset({"CLUSTER_TEST", "POOL_ORTHOGONAL"})


def partition_check_fails(checks, *, ignore_names=()):
    """Partition failed checks into ``(submission_fails, informational_fails)``.

    Separates ``HT_*`` high-turnover theme checks and non-blocking platform
    ``WARNING`` notices on ``CLUSTER_TEST`` / ``POOL_ORTHOGONAL`` (where
    ``reconcile_check`` may set ``expected_result='FAIL'`` even though BRAIN's
    formal ``result`` is ``WARNING``) into ``informational_fails``, and skips
    any check name present in ``ignore_names``. Accepts either a dict keyed by
    check name or a raw list of check dicts.
    """
    submission_fails = []
    informational_fails = []
    if isinstance(checks, list):
        items = [(c.get("name"), c) for c in checks if isinstance(c, dict) and c.get("name")]
    elif isinstance(checks, dict):
        items = list(checks.items())
    else:
        items = []
    for name, record in items:
        if not isinstance(record, dict) or not name or name in ignore_names:
            continue
        expected = str(record.get("expected_result") or "").upper()
        result = str(record.get("result") or "").upper()
        is_fail = expected == "FAIL" or (not expected and result == "FAIL")
        if not is_fail:
            continue
        value = record.get("value")
        label = f"{name}({value})" if value is not None else str(name)
        if str(name).startswith("HT_") or (name in NON_BLOCKING_WARNING_CHECKS and result == "WARNING"):
            informational_fails.append(label)
        else:
            submission_fails.append(label)
    return submission_fails, informational_fails


def sharpe(values, min_points=MIN_POINTS):
    """Annualised Sharpe of a daily PnL series, ``None`` when it cannot be measured."""
    cleaned = [float(v) for v in values if v is not None]
    n = len(cleaned)
    if n < min_points:
        return None
    mean = sum(cleaned) / n
    centered = [value - mean for value in cleaned]
    variance = math.sumprod(centered, centered) / n
    if variance <= 0:
        return None
    return mean / math.sqrt(variance) * math.sqrt(252)


def sharpe_rows(matrix, min_points=MIN_POINTS):
    """Annualised population Sharpe per row of a 2D numeric array (``nan`` when unmeasurable)."""
    import numpy as np

    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("sharpe_rows expects a 2D array")
    n_rows, n_cols = arr.shape
    out = np.full(n_rows, np.nan, dtype=np.float64)
    if n_cols < min_points or n_rows == 0:
        return out
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        means = arr.mean(axis=1)
        centered = arr - means[:, None]
        variances = np.einsum("ij,ij->i", centered, centered) / n_cols
        valid = np.isfinite(means) & np.isfinite(variances) & (variances > 0.0)
        if np.any(valid):
            out[valid] = means[valid] / np.sqrt(variances[valid]) * math.sqrt(252.0)
    return out


def correlation(a, b, min_points=MIN_POINTS):
    """Pearson correlation of two equal-length series, aligned by position."""
    return pearson(a, b, min_points=min_points)


def unit_correlation_rows(rows):
    """Center and normalize aligned rows so dot products give Pearson r.

    Return None when the scalar kernel is needed for constant or numerically
    sensitive rows.
    """
    import numpy as np
    try:
        values = np.asarray(rows)
    except (TypeError, ValueError, OverflowError):
        return None
    if values.ndim != 2 or values.shape[1] < MIN_POINTS or values.dtype.kind not in "biuf":
        return None
    if values.dtype.kind in "iu" and (values.max() > 2**53 or values.min() < -(2**53)):
        return None
    values = values.astype(np.float64, copy=False)
    if not np.isfinite(values).all():
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        low, high = values.min(axis=1), values.max(axis=1)
        if not ((high - low) > 1e-5 * np.maximum(abs(low), abs(high))).all():
            return None
        centered = values - values.mean(axis=1, keepdims=True)
        norms = np.sqrt(np.einsum("ij,ij->i", centered, centered))
        # Keep extreme scales on the scalar path.
        if not ((norms > 1e-70) & (norms < 1e70)).all():
            return None
        return centered / norms[:, None]


def member_correlations(values, series, dates, unit_book=None, min_points=MIN_POINTS):
    """Return the measured count and strongest signed correlation to a member."""
    if len(dates) < min_points:
        return 0, None
    members = list(series.items())
    unit_candidate = unit_correlation_rows([values]) if unit_book is not None else None
    if unit_candidate is not None:
        approximate = abs((unit_book * unit_candidate[0]).sum(axis=1))
        maximum = approximate.max()
        members_to_check = [member for member, rho in zip(members, approximate)
                            if maximum - rho <= CORRELATION_ROUNDOFF]
    else:
        members_to_check = members
    # Recompute close contenders with the scalar kernel, including ties.
    measured = []
    for member, member_values in members_to_check:
        rho = correlation(values, [member_values[day] for day in dates], min_points=min_points)
        if rho is not None:
            measured.append((rho, member))
    count = len(members) if unit_candidate is not None else len(measured)
    return count, max(measured, key=lambda item: abs(item[0]), default=None)
