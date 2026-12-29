"""Shared NumPy matrix builders for aligned Active Book and regional PnL panels.

Centralizes dense date-aligned PnL matrix construction, constant/non-finite-safe
sample statistics (``ddof=1``), equal-weight raw and volatility-scaled portfolio
vectors, vectorized candidate-vs-book Pearson correlations, and mean-imputed
unit-norm panels used across ``alpha book-impact``, ``svd_orth_audit``, and
``crowd_proxy``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(slots=True)
class BookPanel:
    """Dense union-of-dates Active Book PnL panel in column-major (T x M) layout.

    ``raw`` and ``centered`` are allocated Fortran-contiguous (``order="F"``), so
    ``raw`` is contiguous by alpha column ``(n_days, n_book)`` while ``raw.T`` is
    zero-copy C-contiguous by alpha row ``(n_book, n_days)``.
    """

    book_ids: list[str]
    dates: list[str]
    date_to_idx: dict[str, int]
    common_dates: list[str]
    common_idx: Any
    raw: Any
    mask: Any
    means: Any
    stds: Any
    sharpes: Any
    centered: Any
    norms: Any
    vol: Any
    std: Any
    port_raw: Any
    port_vol: Any
    base_sharpe_raw: float
    base_sharpe_vol: float


@dataclass(slots=True)
class ObservedUnitPanel:
    """Mean-imputed unit-L2-norm PnL panel over a coverage-filtered trading calendar."""

    dates: list[str]
    cols: list[str]
    z_unit: Any
    observed: Any
    sharpes: Any


def series_sample_stats(arr, *, std_eps: float = 0.0) -> tuple[float, float, float]:
    """Return ``(mean, sample_std, annualized_sharpe)`` (``ddof=1``) for a 1D float64 array."""
    n = arr.shape[0]
    if n < 2:
        return 0.0, 0.0, 0.0
    low = float(arr.min())
    high = float(arr.max())
    if low == high:
        return low, 0.0, 0.0
    with np.errstate(invalid="ignore", over="ignore"):
        mean = float(arr.mean())
        diff = arr - mean
        var = float(np.dot(diff, diff) / (n - 1))
    std = math.sqrt(var) if (var > 0.0 and math.isfinite(var)) else 0.0
    sharpe = (mean / std) * math.sqrt(252.0) if (std > std_eps and math.isfinite(mean)) else 0.0
    return (mean if math.isfinite(mean) else 0.0), std, (sharpe if math.isfinite(sharpe) else 0.0)


def pearson_1d(x, y) -> float:
    """Return sample Pearson correlation between two equal-length 1D float64 arrays."""
    if x.shape[0] < 2:
        return 0.0
    if float(x.min()) == float(x.max()) or float(y.min()) == float(y.max()):
        return 0.0
    with np.errstate(invalid="ignore", over="ignore"):
        dx = x - x.mean()
        dy = y - y.mean()
        dx2 = float(np.dot(dx, dx))
        dy2 = float(np.dot(dy, dy))
    denom = math.sqrt(dx2 * dy2) if dx2 > 0.0 and dy2 > 0.0 else 0.0
    if not (denom > 0.0 and math.isfinite(denom)):
        return 0.0
    r = float(np.dot(dx, dy)) / denom
    return r if math.isfinite(r) else 0.0


def peer_correlations(c_vec, b_sub, *, b_centered=None, b_norms=None):
    """Return 1D float64 Pearson correlations between ``c_vec`` and each row of ``b_sub``."""
    n_book = b_sub.shape[0]
    if c_vec.shape[0] < 2 or n_book == 0:
        return np.zeros(n_book, dtype=np.float64)
    if float(c_vec.min()) == float(c_vec.max()):
        return np.zeros(n_book, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        c_centered = c_vec - c_vec.mean()
        c_norm = math.sqrt(float(np.dot(c_centered, c_centered)))
        if not (c_norm > 0.0 and math.isfinite(c_norm)):
            return np.zeros(n_book, dtype=np.float64)
        if b_centered is None or b_norms is None:
            b_const = b_sub.min(axis=1) == b_sub.max(axis=1)
            b_centered = b_sub - b_sub.mean(axis=1, keepdims=True)
            b_sq = np.where(b_const, 0.0, np.einsum("ij,ij->i", b_centered, b_centered))
            b_sq_ok = np.isfinite(b_sq) & (b_sq > 0.0)
            b_norms = np.where(b_sq_ok, np.sqrt(np.where(b_sq_ok, b_sq, 0.0)), 0.0)
        denoms = c_norm * b_norms
        nums = b_centered @ c_centered
        valid = (denoms > 0.0) & np.isfinite(denoms) & np.isfinite(nums)
        corrs = np.zeros(n_book, dtype=np.float64)
        if np.any(valid):
            corrs[valid] = nums[valid] / denoms[valid]
            corrs[~np.isfinite(corrs)] = 0.0
    return corrs


def _finalize_book_panel(
    ids: list[str],
    all_dates: list[str],
    idx_map: dict[str, int],
    raw: np.ndarray,
    mask: np.ndarray | None,
    *,
    std_eps: float = 0.0,
    compute_common: bool = False,
    compute_standardized: bool = False,
) -> BookPanel:
    """Compute column-wise stats and equal/volatility-weighted portfolio vectors for an aligned ``raw`` matrix."""
    n_days = len(all_dates)
    n_book = len(ids)
    kept_mask = mask if compute_common else None
    if compute_common and kept_mask is not None and n_book > 0:
        common_idx = np.flatnonzero(kept_mask.all(axis=1)).astype(np.int32)
        common_dates = [all_dates[int(i)] for i in common_idx]
    else:
        common_idx = np.empty(0, dtype=np.int32)
        common_dates = []

    if n_days >= 2 and n_book > 0:
        with np.errstate(invalid="ignore", over="ignore"):
            b_const = raw.min(axis=0) == raw.max(axis=0)
            means = raw.mean(axis=0)
            centered = np.asfortranarray(raw - means[None, :])
            b_sq = np.where(b_const, 0.0, np.einsum("ij,ij->j", centered, centered))
            b_sq_ok = np.isfinite(b_sq) & (b_sq > 0.0)
            b_vars = np.where(b_sq_ok, b_sq / (n_days - 1), 0.0)
            stds = np.where(b_sq_ok, np.sqrt(b_vars), 0.0)
            norms = np.where(b_sq_ok, np.sqrt(np.where(b_sq_ok, b_sq, 0.0)), 0.0)
            valid_std = stds > std_eps
            inv_stds = np.where(valid_std, 1.0 / np.where(valid_std, stds, 1.0), 0.0)
            sharpes = np.where(valid_std & np.isfinite(means), means * inv_stds * math.sqrt(252.0), 0.0)
    else:
        means = np.zeros(n_book, dtype=np.float64)
        stds = np.zeros(n_book, dtype=np.float64)
        sharpes = np.zeros(n_book, dtype=np.float64)
        inv_stds = np.zeros(n_book, dtype=np.float64)
        centered = None
        norms = None

    vol = np.asfortranarray(raw * inv_stds[None, :]) if (compute_standardized and n_book > 0) else None
    std_mat = (
        np.asfortranarray(centered * inv_stds[None, :])
        if (compute_standardized and centered is not None)
        else (np.zeros_like(raw) if compute_standardized else None)
    )

    if n_book > 0:
        port_raw = raw.sum(axis=1) / n_book
        port_vol = (vol.sum(axis=1) / n_book) if vol is not None else ((raw * inv_stds[None, :]).sum(axis=1) / n_book)
        _, _, base_sharpe_raw = series_sample_stats(port_raw, std_eps=std_eps)
        _, _, base_sharpe_vol = series_sample_stats(port_vol, std_eps=std_eps)
    else:
        port_raw = np.zeros(n_days, dtype=np.float64)
        port_vol = np.zeros(n_days, dtype=np.float64)
        base_sharpe_raw = 0.0
        base_sharpe_vol = 0.0

    return BookPanel(
        book_ids=ids,
        dates=all_dates,
        date_to_idx=idx_map,
        common_dates=common_dates,
        common_idx=common_idx,
        raw=raw,
        mask=kept_mask,
        means=means,
        stds=stds,
        sharpes=sharpes,
        centered=centered,
        norms=norms,
        vol=vol,
        std=std_mat,
        port_raw=port_raw,
        port_vol=port_vol,
        base_sharpe_raw=base_sharpe_raw,
        base_sharpe_vol=base_sharpe_vol,
    )


def build_book_panel_from_matrix(
    book_ids: list[str],
    dates: list[str],
    raw: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    date_idx: dict[str, int] | None = None,
    std_eps: float = 0.0,
    compute_common: bool = False,
    compute_standardized: bool = False,
) -> BookPanel:
    """Build a ``BookPanel`` directly from pre-aligned ``(n_days, n_book)`` NumPy arrays (zero dict overhead)."""
    ids = list(book_ids)
    all_dates = list(dates)
    idx_map = {d: i for i, d in enumerate(all_dates)} if date_idx is None else date_idx
    raw_f = np.asfortranarray(raw, dtype=np.float64)
    if compute_common and mask is None:
        mask_f = np.asfortranarray(raw_f != 0.0)
    elif mask is not None and compute_common:
        mask_f = np.asfortranarray(mask, dtype=bool)
    else:
        mask_f = None
    return _finalize_book_panel(
        ids,
        all_dates,
        idx_map,
        raw_f,
        mask_f,
        std_eps=std_eps,
        compute_common=compute_common,
        compute_standardized=compute_standardized,
    )


def build_book_panel(
    book_ids: list[str],
    series_map: dict[str, dict[str, float]],
    *,
    dates: list[str] | None = None,
    date_idx: dict[str, int] | None = None,
    std_eps: float = 0.0,
    compute_common: bool = False,
    compute_standardized: bool = False,
) -> BookPanel:
    """Build a dense zero-filled union-of-dates Active Book panel with portfolio stats."""
    ids = list(book_ids)
    n_book = len(ids)
    if dates is None:
        all_dates = sorted({d for aid in ids for d in (series_map.get(aid) or {})})
    else:
        all_dates = list(dates)
    idx_map = {d: i for i, d in enumerate(all_dates)} if date_idx is None else date_idx
    n_days = len(all_dates)

    raw = np.zeros((n_days, n_book), dtype=np.float64, order="F")
    mask = np.zeros((n_days, n_book), dtype=bool, order="F") if compute_common else None
    for col_idx, aid in enumerate(ids):
        smap = series_map.get(aid) or {}
        if not smap:
            continue
        pairs = [(idx_map[d], float(v)) for d, v in smap.items() if d in idx_map]
        if not pairs:
            continue
        row_idxs = np.fromiter((idx for idx, _ in pairs), dtype=np.intp, count=len(pairs))
        row_vals = np.fromiter((val for _, val in pairs), dtype=np.float64, count=len(pairs))
        raw[row_idxs, col_idx] = row_vals
        if mask is not None:
            mask[row_idxs, col_idx] = True

    return _finalize_book_panel(
        ids,
        all_dates,
        idx_map,
        raw,
        mask,
        std_eps=std_eps,
        compute_common=compute_common,
        compute_standardized=compute_standardized,
    )


def build_observed_unit_panel(
    series_map: dict[str, dict[str, float]],
    *,
    min_date_coverage: float = 0.70,
    min_dates_floor: int = 20,
) -> ObservedUnitPanel:
    """Build a scale-safe, mean-imputed, unit-L2-norm ``(n_days, n_valid)`` PnL matrix."""
    date_counts: dict[str, int] = {}
    for vals in series_map.values():
        for day in vals:
            date_counts[day] = date_counts.get(day, 0) + 1
    threshold = max(2, int(math.ceil(len(series_map) * min_date_coverage)))
    dates = sorted(day for day, cnt in date_counts.items() if cnt >= threshold)
    if len(dates) < min_dates_floor:
        dates = sorted(date_counts.keys())

    cols = sorted(series_map.keys())
    mat = np.empty((len(dates), len(cols)), dtype=np.float64, order="F")
    for j, aid in enumerate(cols):
        mat[:, j] = np.fromiter(map(series_map[aid].get, dates), dtype=np.float64, count=len(dates))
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
    kept_cols = [c for c, ok in zip(cols, keep) if ok]
    if not kept_cols:
        return ObservedUnitPanel(
            dates=dates,
            cols=[],
            z_unit=np.empty((len(dates), 0), dtype=np.float64, order="F"),
            observed=None,
            sharpes=np.empty(0, dtype=np.float64),
        )
    sharpes = means[keep] / norms[keep] * np.sqrt(252.0 * (counts[keep] - 1))
    z_unit = mat if keep.all() else mat[:, keep]
    z_unit /= norms[keep]
    obs_out = None if observed.all() else observed[:, keep]
    return ObservedUnitPanel(dates=dates, cols=kept_cols, z_unit=z_unit, observed=obs_out, sharpes=sharpes)
