"""Is the book one bet or sixty? And what does adding an alpha actually do?

Two questions the campaign kept answering with approximations.

**Marginal contribution.** ``M = S_a - rho * S_B`` is a slope: the first-order change in
portfolio Sharpe per unit of the new signal's weight, under standardisation and a linear
combination. It is not the Sharpe the book gains by adding the alpha, because the book is
an equal-weight sum of already-neutralised alphas and the new member arrives with its own
scaling. Both numbers are reported here, side by side, because quoting only the first as
"the marginal" overstates what the reader thinks happened.

**Independence.** Counting mechanisms counts *categories*. Two alphas can use different
economic inputs, look different, and still be one bet in a crisis: full-sample correlation
is measured over a period where both the calm and the stressed days are averaged together.
The honest test splits the sample by the book's own returns and asks whether the pairs
that were independent in calm markets stay independent when the book is losing.
"""

import math
import os
from statistics import median

import registry_index
import research_paths

from . import book_state, consultant_scope, pnl_snapshot, stats


def _aligned(series):
    dates = None
    for values in series.values():
        if dates is None:
            dates = set(values)
        else:
            dates.intersection_update(values)
    return sorted(dates or [])


def _near_rounding_boundary(value, places, tolerance=stats.CORRELATION_ROUNDOFF):
    if not math.isfinite(value):
        return False
    scale = 10 ** places
    scaled = value * scale
    return (abs(value) <= tolerance
            or abs(abs(scaled - round(scaled)) - 0.5) <= tolerance * scale)


def marginal_report(alpha_id, registry_path=None, pnl_dir=None):
    """Theoretical marginal, actual book change, and the gap between them."""
    import numpy as np

    latest = registry_index.load_latest_entries(
        registry_path,
        include_statuses=book_state.BOOK_STATUSES,
    )
    rdir = os.path.dirname(os.path.abspath(registry_path)) if registry_path else research_paths.ensure_dir()
    c_state = consultant_scope.load_consultant_state(rdir)
    directory = pnl_dir or os.path.join(research_paths.ensure_dir(), "pnl")
    book = [aid for aid, entry in latest.items()
            if str(entry.get("status") or "").upper() in book_state.BOOK_STATUSES
            and not consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state)
            and aid != alpha_id]
    series = pnl_snapshot.load_series_map(directory, book + [alpha_id])
    if alpha_id not in series:
        raise ValueError(f"{alpha_id} has no cached PnL")
    book = [aid for aid in book if aid in series]
    if not book:
        raise ValueError("no book members with cached PnL to compare against")
    dates = _aligned(series)
    if len(dates) < stats.MIN_PORTFOLIO_OVERLAP:
        raise ValueError(f"only {len(dates)} shared days")

    book_daily = np.array([[series[aid][d] for d in dates] for aid in book], dtype=np.float64).sum(axis=0)
    candidate = np.fromiter((series[alpha_id][d] for d in dates), dtype=np.float64, count=len(dates))
    n = len(book)
    with_member = (book_daily + candidate) / (n + 1)
    book_sharpe, candidate_sharpe, combined_sharpe = stats.sharpe_rows(
        np.vstack((book_daily, candidate, with_member)),
    )
    rho = stats.correlation(candidate, book_daily)
    if math.isnan(book_sharpe) or math.isnan(candidate_sharpe) or rho is None:
        raise ValueError("book and candidate PnL must both vary over the shared window")
    theoretical = candidate_sharpe - rho * book_sharpe
    if math.isnan(combined_sharpe):
        raise ValueError("combined book PnL is constant over the shared window")
    actual = combined_sharpe - book_sharpe

    return {
        "alpha_id": alpha_id,
        "book_members": n,
        "book": book_state.describe_book(latest, series=series, registry_path=registry_path,
                                           pnl_dir=directory),
        "window": {"start": dates[0], "end": dates[-1], "days": len(dates)},
        "book_sharpe": round(float(book_sharpe), 3),
        "candidate_sharpe": round(float(candidate_sharpe), 3),
        "correlation": round(rho, 3),
        "theoretical_marginal": round(float(theoretical), 3),
        "actual_book_change": round(float(actual), 4),
        "note": ("theoretical = S_a - rho*S_B (first-order slope); actual = Sharpe after "
                 "adding the alpha equal-weight. The second is what the book does."),
    }


def independence_report(registry_path=None, pnl_dir=None, threshold=0.7):
    """Pairwise correlation in calm vs stressed days, plus an effective-bet count."""
    import numpy as np

    latest = registry_index.load_latest_entries(
        registry_path,
        include_statuses=book_state.BOOK_STATUSES,
    )
    rdir = os.path.dirname(os.path.abspath(registry_path)) if registry_path else research_paths.ensure_dir()
    c_state = consultant_scope.load_consultant_state(rdir)
    book = [aid for aid, entry in latest.items()
            if str(entry.get("status") or "").upper() in book_state.BOOK_STATUSES
            and not consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state)]
    directory = pnl_dir or os.path.join(research_paths.ensure_dir(), "pnl")
    series = pnl_snapshot.load_series_map(directory, book)
    book = sorted(series)
    dates = _aligned(series)
    if len(dates) < 250:
        raise ValueError(f"only {len(dates)} shared days")

    all_mat = np.array([[series[aid][day] for day in dates] for aid in book], dtype=np.float64)
    book_daily = all_mat.sum(axis=0)
    ordered = np.argsort(book_daily, kind="mergesort")
    cut = max(10, len(ordered) // 10)
    stressed = np.sort(ordered[:cut])
    calm = np.sort(ordered[-cut:])
    stress_mat = all_mat[:, stressed]
    calm_mat = all_mat[:, calm]

    def corr_on(values, *, scalar=False):
        if values.shape[1] < stats.MIN_POINTS:
            return [], False
        units = stats.unit_correlation_rows(values) if not scalar else None
        matrix = units @ units.T if units is not None else None
        pairs = []
        for i, first in enumerate(book):
            for j in range(i + 1, len(book)):
                if matrix is None:
                    rho = stats.correlation(values[i], values[j])
                else:
                    rho = float(matrix[i, j])
                    # The report rounds the quantiles and compares the raw
                    # values to a threshold. Keep scalar arithmetic at either boundary.
                    if (abs(rho - threshold) <= stats.CORRELATION_ROUNDOFF
                            or _near_rounding_boundary(rho, 3)):
                        rho = stats.correlation(values[i], values[j])
                if rho is not None:
                    pairs.append({"a": first, "b": book[j], "r": rho})
        return pairs, matrix is not None

    full, full_vectorized = corr_on(all_mat)
    stress, stress_vectorized = corr_on(stress_mat)
    calm_pairs, calm_vectorized = corr_on(calm_mat)

    def summary(pairs, rows, vectorized):
        if not pairs:
            return {"pairs": 0}
        values = sorted(p["r"] for p in pairs)
        mean = sum(values) / len(values)
        effective = len(book) / (1 + (len(book) - 1) * max(mean, 0))
        effective_tolerance = stats.CORRELATION_ROUNDOFF * len(book) ** 2
        if vectorized and (_near_rounding_boundary(mean, 3)
                           or _near_rounding_boundary(effective, 2, effective_tolerance)):
            exact, _ = corr_on(rows, scalar=True)
            return summary(exact, rows, False)
        high = [p for p in pairs if p["r"] >= threshold]
        return {
            "pairs": len(pairs),
            "mean": round(mean, 3),
            "median": round(median(values), 3),
            "p90": round(values[int(0.9 * (len(values) - 1))], 3),
            "above_threshold": len(high),
            "effective_bets": round(effective, 2),
        }

    full_map = {(p["a"], p["b"]): p["r"] for p in full}
    stress_map = {(p["a"], p["b"]): p["r"] for p in stress}
    shifted = [(a, b, value, stress_map[(a, b)])
               for (a, b), value in full_map.items() if (a, b) in stress_map]
    # The interesting number: how much higher does correlation get when the book bleeds?
    positions = {aid: index for index, aid in enumerate(book)}
    jumps = []
    for a, b, fr, sr in shifted:
        if (full_vectorized or stress_vectorized) and _near_rounding_boundary(
                sr - fr, 3, 2 * stats.CORRELATION_ROUNDOFF):
            left, right = positions[a], positions[b]
            fr = stats.correlation(all_mat[left], all_mat[right])
            sr = stats.correlation(stress_mat[left], stress_mat[right])
        jumps.append({"a": a, "b": b, "full": round(fr, 3), "stressed": round(sr, 3),
                      "jump": round(sr - fr, 3)})
    jumps.sort(key=lambda row: -row["jump"])

    return {
        "book_members": len(book),
        "book": book_state.describe_book(latest, series=series, registry_path=registry_path,
                                           pnl_dir=directory),
        "window": {"start": dates[0], "end": dates[-1], "days": len(dates)},
        "stress_days": len(stressed),
        "calm_days": len(calm),
        "full_sample": summary(full, all_mat, full_vectorized),
        "stressed": summary(stress, stress_mat, stress_vectorized),
        "calm": summary(calm_pairs, calm_mat, calm_vectorized),
        "largest_correlation_jumps": jumps[:10],
        "note": ("effective_bets uses the average pairwise correlation over the full "
                 "sample; the stress block is the worst decile of book days, where the "
                 "diversification that the full sample advertises is what matters."),
    }


def cmd_marginal(args, _sink):
    """CLI handler for ``marginal``: compare theoretical vs actual book Sharpe change."""
    from .runtime import CliError

    try:
        return marginal_report(args.alpha_id, getattr(args, "registry", None))
    except ValueError as exc:
        raise CliError(
            "INVALID_INPUT", str(exc),
            "ensure the alpha and book have cached daily PnL (run `ledger sync --pnl` or `alpha get ID`)",
        ) from exc


def cmd_independence(args, _sink):
    """CLI handler for ``independence``: calm vs stressed book correlation summary."""
    from .runtime import CliError

    try:
        return independence_report(getattr(args, "registry", None),
                                   threshold=getattr(args, "threshold", 0.7))
    except ValueError as exc:
        raise CliError(
            "INVALID_INPUT", str(exc),
            "warm cached daily PnL for ACTIVE book alphas with `ledger sync --pnl` first",
        ) from exc
