#!/usr/bin/env python3
"""Focused unit tests for QuadraticRSM, run_rsm_optimization, BookSVDEngine NPZ cache, and _get_engine_cached."""

from __future__ import annotations

import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rsm_optimizer  # noqa: E402
import svd_orth_audit  # noqa: E402


def _make_series(days: list[str], phase: float, scale: float = 0.004, drift: float = 0.0003) -> dict[str, float]:
    return {d: math.sin(i * 0.19 + phase) * scale + drift for i, d in enumerate(days)}


# ---------------------------------------------------------------------------
# tools/rsm_optimizer.py tests
# ---------------------------------------------------------------------------

def test_quadratic_rsm_fit_predict_degree1_and_degree2():
    """QuadraticRSM fits degree-1 and degree-2 surfaces without unread integer_params or term_names_."""
    with pytest.raises(TypeError):
        rsm_optimizer.QuadraticRSM(["x1", "x2"], integer_params={"x2"})  # type: ignore[call-arg]

    # Degree-1 fallback when n < d + 3 (d=2 -> n=4 < 5)
    X_lin = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    y_lin = 1.5 + 2.0 * X_lin[:, 0] - 0.5 * X_lin[:, 1]
    m1 = rsm_optimizer.QuadraticRSM(["x1", "x2"]).fit(X_lin, y_lin)
    assert m1.degree_ == 1
    assert not hasattr(m1, "integer_params")
    assert not hasattr(m1, "term_names_")

    Phi1, pen1 = m1._basis(m1._code(X_lin), degree=1)
    assert Phi1.shape == (4, 3)
    np.testing.assert_allclose(pen1, [0.0, 0.20, 0.20])

    pred1, std1 = m1.predict(X_lin, return_std=True)
    np.testing.assert_allclose(pred1, y_lin, atol=1e-2)
    assert std1.shape == (4,) and np.all(std1 >= 0.0)
    np.testing.assert_allclose(m1.predict(X_lin, return_std=False), pred1)

    # Full degree-2 model when n >= d + 3 (d=2 -> n=9 >= 5)
    grid = np.array([[x1, x2] for x1 in (-1.0, 0.0, 1.0) for x2 in (-1.0, 0.0, 1.0)], dtype=np.float64)
    y_quad = 2.0 + 0.8 * grid[:, 0] - 0.4 * grid[:, 1] - 0.5 * (grid[:, 0] ** 2) + 0.3 * grid[:, 0] * grid[:, 1]
    m2 = rsm_optimizer.QuadraticRSM(["x1", "x2"]).fit(grid, y_quad)
    assert m2.degree_ == 2
    assert not hasattr(m2, "integer_params")
    assert not hasattr(m2, "term_names_")

    Phi2, pen2 = m2._basis(m2._code(grid), degree=2)
    assert Phi2.shape == (9, 6)
    np.testing.assert_allclose(pen2, [0.0, 0.20, 0.20, 1.0, 1.0, 1.0])

    pred2, std2 = m2.predict(grid, return_std=True)
    np.testing.assert_allclose(pred2, y_quad, atol=5e-2)
    assert std2.shape == (9,) and np.all(np.isfinite(std2)) and np.all(std2 >= 0.0)
    sens = m2.linear_sensitivities()
    assert set(sens.keys()) == {"x1", "x2"}
    assert sens["x1"] > 0.0 and sens["x2"] < 0.0


def test_run_rsm_optimization_preserves_integer_rounding():
    """run_rsm_optimization snaps integer_params to ints while keeping continuous params rounded floats."""
    points = []
    idx = 0
    for sp in (1.0, 1.5, 2.0, 2.5):
        for decay in (4, 8, 12):
            idx += 1
            points.append({
                "alpha_id": f"A{idx:02d}",
                "tag": f"t{idx}",
                "sp": sp,
                "decay": decay,
                "S": 1.70 + 0.15 * sp - 0.04 * (sp - 1.8) ** 2 - 0.01 * abs(decay - 8),
                "F": 1.15 + 0.10 * sp - 0.02 * (sp - 1.7) ** 2,
                "TO": 14.0 - 0.25 * decay + 0.5 * sp,
                "CLUST": 1.72 + 0.03 * sp,
                "PROD": 0.54 - 0.01 * sp + 0.002 * decay,
            })

    res = rsm_optimizer.run_rsm_optimization(
        points,
        ["sp", "decay"],
        integer_params={"decay"},
        n_lhs=400,
        n_recommend=5,
        seed=7,
    )
    assert res["n_observed"] == len(points)
    assert len(res["recommendations"]) > 0
    for rec in res["recommendations"]:
        params = rec["params"]
        assert isinstance(params["decay"], int)
        assert isinstance(params["sp"], float)
        assert round(params["sp"], 2) == params["sp"]


# ---------------------------------------------------------------------------
# tools/svd_orth_audit.py tests
# ---------------------------------------------------------------------------

def test_book_svd_engine_npz_cache_round_trip_and_no_book_meta(tmp_path):
    """BookSVDEngine does not store book_meta and round-trips cleanly through NPZ cache."""
    days = [f"2022-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(240)]
    series_map = {
        "B1": _make_series(days, 0.1),
        "B2": _make_series(days, 1.2),
        "B3": _make_series(days, 2.5),
    }
    book_meta = {
        "B1": {"alpha_id": "B1", "region": "USA", "status": "ACTIVE"},
        "B2": {"alpha_id": "B2", "region": "USA", "status": "ACTIVE"},
        "B3": {"alpha_id": "B3", "region": "EUR", "status": "ACTIVE"},
    }

    engine = svd_orth_audit.BookSVDEngine(
        ["B1", "B2", "B3"], book_meta, series_map, min_book_days=60, region_filter="USA"
    )
    assert not hasattr(engine, "book_meta")
    assert engine.book_ids == ["B1", "B2"]
    assert engine.book_regions == ["USA", "USA"]

    npz_path = tmp_path / "book_cache.npz"
    sig_str = '{"book_ids":["B1","B2","B3"],"pnl_meta":[1,2]}'
    engine.save_npz_cache(npz_path, sig_str)

    # Signature and region mismatch return None
    assert svd_orth_audit.BookSVDEngine.from_npz_cache(npz_path, "wrong-sig", region_filter="USA") is None
    assert svd_orth_audit.BookSVDEngine.from_npz_cache(npz_path, sig_str, region_filter="EUR") is None

    # Exact match loads cleanly without book_meta argument or attribute
    loaded = svd_orth_audit.BookSVDEngine.from_npz_cache(npz_path, sig_str, region_filter="USA")
    assert loaded is not None
    assert not hasattr(loaded, "book_meta")
    assert loaded.book_ids == engine.book_ids
    assert loaded.book_regions == engine.book_regions
    assert loaded.region_filter == "USA"
    np.testing.assert_allclose(loaded.P_raw, engine.P_raw)
    np.testing.assert_allclose(loaded.P_std, engine.P_std)
    assert loaded.svd_summary(use_common_window=False) == engine.svd_summary(use_common_window=False)

    cand = _make_series(days, 0.7, scale=0.005, drift=0.0004)
    assert loaded.audit_candidate("C1", cand, min_overlap=180, cand_region="USA") == engine.audit_candidate(
        "C1", cand, min_overlap=180, cand_region="USA"
    )


def test_get_engine_cached_returns_two_tuple_across_cache_tiers(tmp_path):
    """_get_engine_cached returns (engine, sig_str) on cold build, memory hit, and NPZ cache reload."""
    days = [f"2023-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(100)]
    book_meta = {
        "B1": {"alpha_id": "B1", "region": "USA", "status": "ACTIVE"},
        "B2": {"alpha_id": "B2", "region": "EUR", "status": "ACTIVE"},
    }
    book_series = {
        "B1": _make_series(days, 0.2),
        "B2": _make_series(days, 1.9),
    }

    rdir = tmp_path / "research"
    (rdir / "pnl").mkdir(parents=True)
    svd_orth_audit.clear_memory_caches()
    try:
        with (
            patch.object(svd_orth_audit, "load_active_book_meta_fast", return_value=book_meta),
            patch.object(
                svd_orth_audit.pnl_store, "read_parquet_series_map", return_value=book_series
            ) as mock_read,
        ):
            # 1. Cold build: populates NPZ and in-memory caches
            res1 = svd_orth_audit._get_engine_cached(rdir, None)
            assert isinstance(res1, tuple) and len(res1) == 2
            eng1, sig1 = res1
            assert isinstance(eng1, svd_orth_audit.BookSVDEngine)
            assert isinstance(sig1, str) and '"B1"' in sig1
            assert not hasattr(eng1, "book_meta")
            assert eng1.book_regions == ["USA", "EUR"]
            assert mock_read.call_count == 1
            assert mock_read.call_args.kwargs.get("verify_digest") is False

            # 2. In-memory cache hit
            eng2, sig2 = svd_orth_audit._get_engine_cached(rdir, None)
            assert eng2 is eng1
            assert sig2 == sig1
            assert mock_read.call_count == 1

            # 3. Clear in-memory cache -> loads from NPZ cache without re-reading PnL manifest
            svd_orth_audit.clear_memory_caches()
            eng3, sig3 = svd_orth_audit._get_engine_cached(rdir, None)
            assert eng3 is not eng1
            assert sig3 == sig1
            assert eng3.book_ids == ["B1", "B2"]
            assert eng3.book_regions == ["USA", "EUR"]
            assert not hasattr(eng3, "book_meta")
            assert mock_read.call_count == 1

            # 4. warm_memory_caches still succeeds
            svd_orth_audit.clear_memory_caches()
            svd_orth_audit.warm_memory_caches(rdir)
    finally:
        svd_orth_audit.clear_memory_caches()
