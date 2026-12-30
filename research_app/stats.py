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
    """Center and normalize aligned rows so dot products give Pearson r."""
    import correlation as _corr

    return _corr.unit_correlation_rows(rows, min_points=MIN_POINTS)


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


_EULER_MASCHERONI = 0.5772156649015329


def _norm_cdf(z: float) -> float:
    """Standard normal CDF via ``math.erf``."""
    if not math.isfinite(z):
        return 0.5
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Standard normal quantile (inverse CDF) via Peter Acklam's rational approximation (<1.15e-9 error)."""
    p_clamped = min(max(float(p), 1e-15), 1.0 - 1e-15)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p_clamped < p_low:
        q = math.sqrt(-2.0 * math.log(p_clamped))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        )
    if p_clamped <= p_high:
        q = p_clamped - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p_clamped))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    )


def effective_trial_count(corr_matrix) -> float:
    """Compute participation-ratio effective independent trials ``N_eff = M^2 / ||R||_F^2`` in O(M^2)."""
    import numpy as np

    r_mat = np.asarray(corr_matrix, dtype=np.float64)
    if r_mat.ndim != 2 or r_mat.shape[0] != r_mat.shape[1]:
        raise ValueError("effective_trial_count expects a square 2D correlation matrix")
    m = int(r_mat.shape[0])
    if m <= 1:
        return 1.0
    clean = np.where(np.isfinite(r_mat), np.clip(r_mat, -1.0, 1.0), 0.0)
    np.fill_diagonal(clean, 1.0)
    frob_sq = float(np.einsum("ij,ij->", clean, clean))
    if frob_sq <= 0.0 or not math.isfinite(frob_sq):
        return float(m)
    return float(min(float(m), max(1.0, (m * m) / frob_sq)))


def series_rigor_stats(
    series_or_values,
    *,
    n_eff: float = 1.0,
    benchmark_sharpe: float = 0.0,
    top_k_days: int = 5,
    min_points: int = MIN_POINTS,
) -> dict:
    """Compute PSR, DSR, autocorrelation-adjusted ``T_eff``, Top-K day concentration, and LOYO retention."""
    import numpy as np

    dated_pairs: list[tuple[str, float]] = []
    if isinstance(series_or_values, dict):
        for day in sorted(series_or_values):
            val = series_or_values[day]
            if is_finite_number(val):
                dated_pairs.append((str(day)[:10], float(val)))
        vals = np.fromiter((v for _, v in dated_pairs), dtype=np.float64, count=len(dated_pairs))
    else:
        cleaned = [float(v) for v in (series_or_values or ()) if is_finite_number(v)]
        vals = np.asarray(cleaned, dtype=np.float64)

    n = int(vals.shape[0])
    eff_trials = max(1.0, float(n_eff) if is_finite_number(n_eff) else 1.0)
    if n < min_points:
        return {"available": False, "n_days": n, "n_eff": round(eff_trials, 3)}

    low = float(vals.min())
    high = float(vals.max())
    if low == high:
        return {"available": False, "n_days": n, "n_eff": round(eff_trials, 3), "reason": "constant_series"}

    mean = float(vals.mean())
    centered = vals - mean
    m2 = float(np.dot(centered, centered) / n)
    if m2 <= 0.0 or not math.isfinite(m2):
        return {"available": False, "n_days": n, "n_eff": round(eff_trials, 3), "reason": "zero_variance"}

    sd = math.sqrt(m2)
    sr_daily = mean / sd
    sr_ann = sr_daily * math.sqrt(252.0)

    z = centered / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    # Lag-1 autocorrelation & effective sample size T_eff (Lo 2002)
    rho1 = 0.0
    if n >= 4:
        x0 = centered[:-1]
        x1 = centered[1:]
        d0 = float(np.dot(x0, x0))
        d1 = float(np.dot(x1, x1))
        if d0 > 0.0 and d1 > 0.0:
            raw_r1 = float(np.dot(x0, x1) / math.sqrt(d0 * d1))
            if math.isfinite(raw_r1):
                rho1 = min(max(raw_r1, -0.85), 0.90)
    t_eff = float(n) * min(max((1.0 - rho1) / max(1e-6, 1.0 + rho1), 0.15), 2.50)

    # Non-normal Sharpe standard error (Bailey & Lopez de Prado 2014)
    numer_var = max(1e-8, 1.0 - skew * sr_daily + 0.25 * (kurt - 1.0) * (sr_daily**2))
    se_daily = math.sqrt(numer_var / max(1.0, t_eff - 1.0))

    bench_daily = float(benchmark_sharpe) / math.sqrt(252.0)
    psr = _norm_cdf((sr_daily - bench_daily) / se_daily)

    if eff_trials > 1.0001:
        z1 = _norm_ppf(1.0 - 1.0 / eff_trials)
        z2 = _norm_ppf(1.0 - 1.0 / (eff_trials * math.e))
        z_max = (1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2
        s0_daily = max(0.0, z_max) / math.sqrt(max(1.0, t_eff - 1.0))
    else:
        s0_daily = 0.0
    dsr_cut_daily = max(bench_daily, s0_daily)
    dsr = _norm_cdf((sr_daily - dsr_cut_daily) / se_daily)

    total_pnl = float(vals.sum())
    top_share = None
    if total_pnl > 0.0 and top_k_days > 0:
        k_eff = min(int(top_k_days), n)
        top_sum = float(np.partition(vals, n - k_eff)[n - k_eff :].sum())
        top_share = round(max(0.0, top_sum / total_pnl), 4)

    min_loyo = None
    loyo_ret = None
    last_yr = None
    prev_yr = None
    last_yr_sharpe = None
    prev_yr_sharpe = None
    prior_tr_sharpe = None
    last_yr_retention = None
    dead_recent_feed = False
    if dated_pairs:
        by_year: dict[str, list[float]] = {}
        for day, v in dated_pairs:
            if len(day) >= 4 and day[:4].isdigit():
                by_year.setdefault(day[:4], []).append(v)
        qualifying_years = [yr for yr, pts in sorted(by_year.items()) if len(pts) >= 60]
        if len(qualifying_years) >= 2:
            last_yr = qualifying_years[-1]
            prev_yr = qualifying_years[-2]
            last_nonzero = sum(1 for v in by_year[last_yr] if abs(v) > 1e-12)
            prev_nonzero = sum(1 for v in by_year[prev_yr] if abs(v) > 1e-12)
            dead_recent_feed = bool(last_nonzero < 20 or prev_nonzero < 20)
            s_last = sharpe(by_year[last_yr], min_points=min_points)
            s_prev = sharpe(by_year[prev_yr], min_points=min_points)
            if s_last is not None:
                last_yr_sharpe = round(s_last, 4)
            if s_prev is not None:
                prev_yr_sharpe = round(s_prev, 4)
            prior_pts = [v for day, v in dated_pairs if len(day) >= 4 and day[:4] < last_yr]
            if len(prior_pts) >= min_points:
                s_pr = sharpe(prior_pts, min_points=min_points)
                if s_pr is not None:
                    prior_tr_sharpe = round(s_pr, 4)
                    if last_yr_sharpe is not None and abs(s_pr) > 0.10:
                        last_yr_retention = round(last_yr_sharpe / s_pr, 4)
        if len(qualifying_years) >= 3:
            loyo_scores = []
            for drop_yr in qualifying_years:
                rem = [v for day, v in dated_pairs if day[:4] != drop_yr]
                if len(rem) >= min_points:
                    s_rem = sharpe(rem, min_points=min_points)
                    if s_rem is not None:
                        loyo_scores.append(s_rem)
            if loyo_scores:
                min_loyo = round(min(loyo_scores), 4)
                if sr_ann > 0.10:
                    loyo_ret = round(min_loyo / sr_ann, 4)

    return {
        "available": True,
        "n_days": n,
        "t_eff": round(t_eff, 1),
        "n_eff": round(eff_trials, 3),
        "sharpe": round(sr_ann, 4),
        "skewness": round(skew, 4),
        "kurtosis": round(kurt, 4),
        "lag1_autocorr": round(rho1, 4),
        "psr": round(psr, 4),
        "dsr": round(dsr, 4),
        "expected_max_null_sharpe": round(s0_daily * math.sqrt(252.0), 4),
        "top5_day_share": top_share,
        "min_loyo_sharpe": min_loyo,
        "loyo_retention": loyo_ret,
        "prev_year": prev_yr,
        "last_year": last_yr,
        "prev_year_sharpe": prev_yr_sharpe,
        "last_year_sharpe": last_yr_sharpe,
        "prior_train_sharpe": prior_tr_sharpe,
        "last_year_retention": last_yr_retention,
        "dead_recent_feed": dead_recent_feed,
    }
