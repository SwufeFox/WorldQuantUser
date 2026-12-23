"""Did the composite behave like the sum of its legs?

Strong standalone legs with low correlation can still produce a weak composite.
The composite is re-neutralised and re-decayed as one expression, so the legs do
not enter the portfolio the way the separate alphas did.

Once both legs *and* the composite are simulated, that gap is measurable rather than
arguable: sum the cached daily PnL of the legs with the chosen weights and compare its
Sharpe to the composite's. Both series are dollars on the same book, so the sum is the
leg model exactly, and the ratio is how much the platform's per-expression treatment took
away.

The ratio is worth recording per leg-pair: a pair that collapses once will collapse again,
and the shape of the legs (level transforms, autocorrelations, ranks) is visible in the
expression.
"""

import math
import os
import sqlite3

import alpha_registry
import cache_store
import pnl_store
import research_paths

from . import stats


def _read_legacy_pnl(directory, alpha_id):
    path = os.path.join(directory, f"{alpha_id}.json")
    payload, error = cache_store.load_json(path)
    if error is not None or not isinstance(payload, dict):
        return {}
    normalized = {}
    for day, value in payload.items():
        if not isinstance(day, str) or not day:
            return {}
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return {}
        try:
            number = float(value)
        except OverflowError:
            return {}
        if not math.isfinite(number):
            return {}
        normalized[day] = number
    return normalized


def load_pnl(alpha_id, pnl_dir=None):
    """``{date: pnl}`` for one alpha from Delta-Parquet or legacy JSON, or ``{}`` when absent."""
    directory = pnl_dir or os.path.join(research_paths.ensure_dir(), "pnl")
    series = pnl_store.read_pnl(directory, alpha_id)
    return series if isinstance(series, dict) else {}


def load_pnls(alpha_ids, pnl_dir=None):
    """``{alpha_id: {date: pnl}}`` for multiple alphas from one committed snapshot or legacy JSON."""
    ids = list(dict.fromkeys(alpha_id for alpha_id in alpha_ids if isinstance(alpha_id, str) and alpha_id))
    if not ids:
        return {}
    directory = pnl_dir or os.path.join(research_paths.ensure_dir(), "pnl")
    committed, declared = pnl_store.read_committed(directory, ids)
    result = {}
    for alpha_id in ids:
        if alpha_id in declared:
            values = committed.get(alpha_id)
            result[alpha_id] = values if isinstance(values, dict) else {}
        else:
            result[alpha_id] = _read_legacy_pnl(directory, alpha_id)
    return result


def sharpe_of(series):
    """Annualised Sharpe of a daily PnL series (see ``stats.sharpe`` for the convention)."""
    return stats.sharpe(series)


def correlation(a, b):
    """Return Pearson correlation between two aligned numeric series."""
    return stats.correlation(a, b)


def combine(legs, pnl_dir=None, *, series=None):
    """Align the legs on shared dates and return ``(dates, {id: series}, summed series)``."""
    if series is None:
        series = load_pnls(legs, pnl_dir)
    else:
        series = {alpha_id: series.get(alpha_id) or {} for alpha_id in legs}
    shared = None
    for values in series.values():
        dates = set(values)
        shared = dates if shared is None else (shared & dates)
    shared = sorted(shared or [])
    if len(shared) < 30:
        return shared, series, []
    aligned = {alpha_id: [values[d] for d in shared] for alpha_id, values in series.items()}
    summed = [0.0] * len(shared)
    for alpha_id, weight in legs.items():
        for index, value in enumerate(aligned[alpha_id]):
            summed[index] += weight * value
    return shared, aligned, summed


def cmd_legs(args, _sink):
    """Compare a weighted sum of leg PnLs with the composite that was actually simulated.

    Weights default to equal. ``--composite`` is optional: without it the command reports
    the legs' own Sharpe and the pairwise correlations, which is enough to see whether the
    arithmetic promises anything before spending a simulation on the composite.
    """
    from .runtime import CliError

    legs = {}
    for spec in args.leg or ():
        if ":" in spec:
            alpha_id, weight = spec.split(":", 1)
            try:
                legs[alpha_id] = float(weight)
            except ValueError as exc:
                raise CliError("INVALID_INPUT", f"invalid leg weight in {spec!r}",
                               "pass ID or ID:WEIGHT, e.g. --leg ABC123:0.5") from exc
        else:
            legs[spec] = 1.0
    if not legs:
        raise CliError("USAGE", "--leg is required, e.g. --leg ABC123:0.5",
                       "pass two or more --leg ALPHA_ID[:WEIGHT] arguments")
    total = sum(legs.values())
    if total <= 0:
        raise CliError("INVALID_INPUT", f"the weights sum to {total}",
                       "pass positive leg weights")
    legs = {k: v / total for k, v in legs.items()}

    pnl_dir = os.path.join(research_paths.ensure_dir(), "pnl")
    composite = getattr(args, "composite", None)
    loaded = load_pnls(list(legs) + ([composite] if composite else []), pnl_dir)
    dates, aligned, summed = combine(legs, pnl_dir, series=loaded)
    if not dates:
        raise CliError("INVALID_INPUT", "no cached PnL overlaps; simulate the legs first",
                       "run `alpha corr` or `ledger sync --pnl` to fetch daily PnL into the cache")

    per_leg = {}
    insufficient = []
    for alpha_id, series in aligned.items():
        measured = sharpe_of(series)
        per_leg[alpha_id] = {"weight": legs[alpha_id], "sharpe": measured,
                             "points": len(series)}
        if measured is None:
            # A null in the table is not "no signal", it is "not measurable". Say which.
            insufficient.append({"alpha_id": alpha_id, "points": len(series),
                                 "needed": stats.MIN_POINTS})
    pairs = []
    ids = list(aligned)
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            pairs.append({"a": first, "b": second,
                          "r": correlation(aligned[first], aligned[second])})

    predicted = sharpe_of(summed)

    payload = {
        "window": {"start": dates[0], "end": dates[-1], "days": len(dates)},
        "legs": per_leg,
        "insufficient": insufficient,
        "pairs": pairs,
        "predicted_sharpe": predicted,
        "note": None if not insufficient else (
            f"some legs have fewer than {stats.MIN_POINTS} shared days; their Sharpe is null because it "
            "was not measurable, not because it was zero"),
    }

    if composite and getattr(args, "residual", False):
        try:
            return residual_report(composite, legs, pnl_dir, series=loaded)
        except ValueError as exc:
            raise CliError(
                "INVALID_INPUT", str(exc),
                "ensure the composite and every leg have cached daily PnL over the same window",
            ) from exc
    if composite:
        actual_series = loaded.get(composite) or {}
        actual = None
        if actual_series:
            common = [d for d in dates if d in actual_series]
            if len(common) >= 30:
                actual = sharpe_of([actual_series[d] for d in common])
        registry_path = getattr(args, "registry", None)
        entry = None
        indexed_used = False
        try:
            with alpha_registry.indexed_registry(registry_path) as index:
                if index is not None:
                    entry = index.latest_by_lookup_key(composite)
                    indexed_used = True
        except (sqlite3.Error, OSError):
            indexed_used = False
        if not indexed_used:
            latest = {}
            for row in alpha_registry.load_entries(registry_path):
                key = row.get("alpha_id") or row.get("key")
                if key:
                    latest[key] = row
            entry = latest.get(composite)
        entry = entry or {}
        metrics = entry.get("metrics") or {}
        ratio = None
        if predicted not in (None, 0) and actual is not None:
            ratio = actual / predicted
        verdict = None
        if ratio is not None:
            if ratio < 0.85:
                verdict = "collapsed: the composite gave back %.0f%% of the leg model" % (
                    (1 - ratio) * 100)
            elif ratio > 1.15:
                verdict = "amplified by %.0f%%" % ((ratio - 1) * 100)
            else:
                verdict = "additive within 15%"
        payload["composite"] = {
            "alpha_id": composite,
            "predicted_sharpe": predicted,
            "actual_sharpe": actual,
            "ledger_sharpe": metrics.get("sharpe"),
            "ledger_fitness": metrics.get("fitness"),
            "ratio": ratio,
            "verdict": verdict,
        }
    return payload

def residual_report(composite, leg_weights, pnl_dir=None, *, series=None):
    """Where the leg sum misses, after calibrating the scale.

    The plain ratio "actual / predicted" mixes two failures: the composite may be a
    different *magnitude* of the same bet (normalisation), or a different bet entirely.
    Fitting ``r_C ~ a*r_A + b*r_B`` separates them: coefficients near the nominal weights
    mean the scale is right and the residual is the real deviation; coefficients far from
    it mean the legs entered the composite with different sizes, and comparing without
    calibration would blame the wrong layer.

    The date coverage is reported alongside because a residual computed on the wrong
    overlap looks exactly like a structural break.
    """
    import numpy as np

    directory = pnl_dir or os.path.join(research_paths.ensure_dir(), "pnl")
    ids = list(leg_weights)
    loaded = load_pnls(ids + [composite], directory) if series is None else series
    series = {}
    coverage = {}
    for alpha_id in ids + [composite]:
        values = loaded.get(alpha_id) or {}
        series[alpha_id] = values
        if values:
            dates = sorted(values)
            coverage[alpha_id] = {"days": len(dates), "start": dates[0], "end": dates[-1]}
        else:
            coverage[alpha_id] = {"days": 0, "start": None, "end": None}
    if not series.get(composite):
        raise ValueError(f"{composite} has no cached PnL")

    shared = set(series[composite])
    for alpha_id in ids:
        if not series[alpha_id]:
            raise ValueError(f"{alpha_id} has no cached PnL")
        shared &= set(series[alpha_id])
    dates = sorted(shared)
    if len(dates) < 120:
        raise ValueError(f"only {len(dates)} shared days; the arms may not cover the same window")

    design = np.array([[series[alpha_id][d] for alpha_id in ids] for d in dates])
    target = np.array([series[composite][d] for d in dates])
    coefficients, _residuals, rank, _singular = np.linalg.lstsq(design, target, rcond=None)
    fitted = design @ coefficients
    residual = target - fitted
    ss_res = float((residual ** 2).sum())
    ss_tot = float(((target - target.mean()) ** 2).sum())
    r_squared = 1 - ss_res / ss_tot if ss_tot else None

    # The uncalibrated comparison, kept so the two numbers are not confused.
    nominal = design @ np.array([leg_weights[alpha_id] for alpha_id in ids])
    nominal_residual = target - nominal

    return {
        "composite": composite,
        "legs": ids,
        "window": {"start": dates[0], "end": dates[-1], "days": len(dates)},
        "coverage": coverage,
        "coefficients": {alpha_id: round(float(value), 3)
                         for alpha_id, value in zip(ids, coefficients)},
        "nominal_weights": {alpha_id: leg_weights[alpha_id] for alpha_id in ids},
        "r_squared": None if r_squared is None else round(float(r_squared), 4),
        "residual_sharpe": None if sharpe_of(list(residual)) is None
        else round(sharpe_of(list(residual)), 3),
        "residual_vol_share": round(float(residual.std() / target.std()), 4) if target.std() else None,
        "nominal_residual_sharpe": None if sharpe_of(list(nominal_residual)) is None
        else round(sharpe_of(list(nominal_residual)), 3),
        "reading": ("coefficients near the nominal weights mean the scale is right and the "
                    "residual is structure; far from them means the legs entered at "
                    "different sizes and the raw ratio was measuring scale, not structure."),
    }
