"""Unit tests for shared pnl_panel Active Book and observed unit PnL matrix builders."""

from __future__ import annotations

import math
import sys
from pathlib import Path
import warnings

import numpy as np

import pnl_panel
from research_app import alphas

_TOOLS_DIR = str(Path(__file__).resolve().parents[1] / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
import svd_orth_audit  # noqa: E402


def _make_series(days: list[str], phase: float, scale: float = 0.004, drift: float = 0.0003) -> dict[str, float]:
    return {d: math.sin(i * 0.17 + phase) * scale + drift for i, d in enumerate(days)}


def test_book_panel_layout_stats_and_svd_book_impact_parity():
    """BookPanel yields zero-copy F/C views and identical portfolio stats for book-impact and BookSVDEngine."""
    days = [f"2020-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(260)]
    b1 = _make_series(days, 0.0)
    b2 = {d: v for i, (d, v) in enumerate(_make_series(days, 1.3).items()) if not (60 <= i < 95)}
    b_flat = {d: 0.25 for d in days}
    cand = _make_series(days, 0.4, scale=0.005, drift=0.0005)
    series = {"B1": b1, "B2": b2, "B_FLAT": b_flat, "C1": cand}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        panel = pnl_panel.build_book_panel(
            ["B1", "B2", "B_FLAT"],
            series,
            std_eps=1e-12,
            compute_common=True,
            compute_standardized=True,
        )
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert panel.raw.shape == (260, 3)
    assert panel.raw.flags["F_CONTIGUOUS"]
    assert panel.raw.T.flags["C_CONTIGUOUS"]
    assert len(panel.common_dates) == 260 - 35
    assert panel.stds[2] == 0.0 and panel.inv_stds[2] == 0.0 and panel.sharpes[2] == 0.0

    # Cross-check BookSVDEngine and alpha book-impact use identical portfolio baselines
    meta = {aid: {"alpha_id": aid, "region": "USA", "status": "ACTIVE"} for aid in ("B1", "B2", "B_FLAT")}
    engine = svd_orth_audit.BookSVDEngine(["B1", "B2", "B_FLAT"], meta, series, min_book_days=60)
    base_sv, base_sr, rows, missing, _ = alphas._compute_book_impact_np(
        engine.book_ids, engine.dates, engine.date_to_idx, ["C1"], [], series, 200, False
    )
    assert missing == []
    assert abs(base_sv - engine.base_sharpe_vol) <= 1e-12
    assert abs(base_sr - engine.base_sharpe_raw) <= 1e-12
    audit = engine.audit_candidate("C1", cand, min_overlap=200)
    assert abs(rows[0]["delta_s_vol"] - audit["dS_port_vol"]) <= 1e-4
    assert abs(rows[0]["delta_s_raw"] - audit["dS_port_raw"]) <= 1e-4


def test_observed_unit_panel_handles_missing_and_constant_series():
    """ObservedUnitPanel filters flat series, mean-imputes missing days, and produces unit-L2 columns."""
    days = [f"2021-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(120)]
    s1 = _make_series(days, 0.2)
    s2 = {d: v for i, (d, v) in enumerate(_make_series(days, 2.1).items()) if i >= 15}
    s3 = _make_series(days, 3.7)
    s_flat = {d: 1.0 for d in days}

    # With 4 series, threshold=ceil(4*0.70)=3 keeps the first 15 days -> A2 has genuine missing mask
    panel = pnl_panel.build_observed_unit_panel(
        {"A1": s1, "A2": s2, "A3": s3, "FLAT": s_flat}, min_date_coverage=0.70
    )
    assert panel.cols == ["A1", "A2", "A3"]
    assert panel.z_unit.shape == (120, 3)
    np.testing.assert_allclose(np.linalg.norm(panel.z_unit, axis=0), [1.0, 1.0, 1.0], atol=1e-12)
    assert panel.observed is not None and panel.observed.shape == (120, 3)
    assert int(panel.observed[:, 1].sum()) == 105

    # When all kept dates are observed across every series, observed collapses to None
    dense = pnl_panel.build_observed_unit_panel({"A1": s1, "A3": s3})
    assert dense.observed is None

    empty = pnl_panel.build_observed_unit_panel({"FLAT": s_flat})
    assert empty.cols == []
    assert empty.z_unit.shape[1] == 0
