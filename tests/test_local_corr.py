"""Tests for unified offline local self-correlation and local PROD-correlation callback."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta

import pnl_store
from research_app import crowd_proxy, local_corr


def _make_series(seed_offset: float, n_days: int = 120, start: date = date(2022, 1, 3)):
    out = {}
    d = start
    for i in range(n_days):
        # Simple deterministic non-constant daily PnL curve
        val = math.sin(0.17 * i + seed_offset) + 0.35 * math.cos(0.41 * i - seed_offset * 0.5)
        out[d.isoformat()] = round(val * 1000.0, 4)
        d += timedelta(days=1)
    return out


def test_score_pnl_local_corr_separates_same_region_and_triangulates_prod(tmp_path):
    local_corr.clear_caches()
    rdir = tmp_path / "research"
    pnl_dir = rdir / "pnl"
    pnl_dir.mkdir(parents=True)

    s_cand = _make_series(0.0, 120)
    s_same = _make_series(0.05, 120)     # High corr with candidate, same region (EUR)
    s_other = _make_series(0.01, 120)    # Even higher corr, different region (USA)
    s_anc1 = _make_series(0.10, 120)
    s_anc2 = _make_series(1.40, 120)

    for aid, s in [
        ("BOOK_EUR1", s_same),
        ("BOOK_USA1", s_other),
        ("ANC_EUR1", s_anc1),
        ("ANC_EUR2", s_anc2),
    ]:
        pnl_store.write_pnl(pnl_dir, aid, s, {"complete": True, "points": len(s)})

    reg_rows = [
        {"alpha_id": "BOOK_EUR1", "status": "ACTIVE", "settings": {"region": "EUR"}},
        {"alpha_id": "BOOK_USA1", "status": "ACTIVE", "settings": {"region": "USA"}},
    ]
    (rdir / "alpha-registry.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reg_rows) + "\n", encoding="utf-8"
    )
    crowd_proxy.record_prod_anchor("ANC_EUR1", 0.72, min_prod=-0.35, region="EUR", research_dir=rdir)
    crowd_proxy.record_prod_anchor("ANC_EUR2", 0.42, min_prod=-0.28, region="EUR", research_dir=rdir)

    lc = local_corr.score_pnl_local_corr(
        "CAND_EUR", s_cand, region="EUR", research_dir=rdir, pnl_dir=pnl_dir, min_overlap=60
    )
    assert lc is not None
    assert lc["scope"] == "full"
    assert lc["pnl_points"] == 120

    ls = lc["local_self"]
    assert ls["available"] is True
    assert ls["same_region_closest"] == "BOOK_EUR1"
    assert ls["all_book_closest"] == "BOOK_USA1"
    assert ls["same_region_peers"] == 1
    assert ls["peers_measured"] == 2
    assert ls["all_book_max"] > ls["same_region_max"] > 0.90

    lp = lc["local_prod"]
    assert lp["available"] is True
    assert lp["anchors_matched"] == 2
    assert lp["nearest_anchor"] == "ANC_EUR1"
    assert lp["triangulated_prod"] is not None
    assert 0.50 <= lp["triangulated_prod"] <= 0.90

    flat = local_corr.compact_summary(lc)
    assert flat["local_self_same_region"] == ls["same_region_max"]
    assert flat["local_self_all"] == ls["all_book_max"]
    assert flat["local_self_max"] == ls["same_region_max"]
    assert flat["local_prod_est"] == lp["triangulated_prod"]


def test_score_pnl_local_corr_respects_train_end_day_firewall(tmp_path):
    local_corr.clear_caches()
    rdir = tmp_path / "research"
    pnl_dir = rdir / "pnl"
    pnl_dir.mkdir(parents=True)

    # First 90 days identical to BOOK_GLB1, last 40 days inverted (test period).
    base = _make_series(0.3, 130)
    days = sorted(base)
    cutoff = days[90]
    cand = {d: (base[d] if d < cutoff else -base[d] * 5.0) for d in days}

    pnl_store.write_pnl(pnl_dir, "BOOK_GLB1", base, {"complete": True, "points": len(base)})
    (rdir / "alpha-registry.jsonl").write_text(
        json.dumps({"alpha_id": "BOOK_GLB1", "status": "ACTIVE", "settings": {"region": "GLB"}}) + "\n",
        encoding="utf-8",
    )

    lc_train = local_corr.score_pnl_local_corr(
        "CAND_GLB", cand, region="GLB", research_dir=rdir, pnl_dir=pnl_dir, end_day=cutoff, min_overlap=60
    )
    assert lc_train is not None
    assert lc_train["scope"] == "train"
    assert lc_train["end_day"] == cutoff
    assert lc_train["pnl_points"] == 90
    # Strictly train-only: correlation must be 1.0 despite opposite test-period PnL.
    assert lc_train["local_self"]["same_region_max"] == 1.0


def test_fetch_pnl_and_local_corr_populates_report(tmp_path, monkeypatch):
    local_corr.clear_caches()
    rdir = tmp_path / "research"
    pnl_dir = rdir / "pnl"
    pnl_dir.mkdir(parents=True)

    s_book = _make_series(0.2, 100)
    s_cand = _make_series(0.25, 100)
    pnl_store.write_pnl(pnl_dir, "BOOK_CHN1", s_book, {"complete": True, "points": len(s_book)})
    (rdir / "alpha-registry.jsonl").write_text(
        json.dumps({"alpha_id": "BOOK_CHN1", "status": "ACTIVE", "settings": {"region": "CHN"}}) + "\n",
        encoding="utf-8",
    )

    def _fake_fetch(session, alpha_id, **kwargs):
        rep = kwargs.get("report")
        if isinstance(rep, dict):
            rep.update({"source": "platform", "complete": True, "points": len(s_cand)})
        return dict(s_cand)

    monkeypatch.setattr(local_corr.ml, "fetch_daily_pnl", _fake_fetch)
    report = {}
    pnl, lc = local_corr.fetch_pnl_and_local_corr(
        object(), "CAND_CHN", region="CHN", research_dir=rdir, pnl_dir=pnl_dir, report=report
    )
    assert len(pnl) == 100
    assert lc is not None
    assert report["local_corr"] is lc
    assert lc["local_self"]["same_region_closest"] == "BOOK_CHN1"


def test_virgin_unexplored_tier_avoids_kriging_mean_false_medium(tmp_path):
    """Orthogonal candidates far from all anchors must be flagged VIRGIN_UNEXPLORED and stay LOW."""
    import numpy as np

    rng = np.random.default_rng(7)
    n_days = 260
    days = [f"2021-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_days)]
    pnl_dir = tmp_path / "pnl"
    f_crowd = rng.normal(0.001, 0.005, n_days)
    # Build two crowded anchors with high PROD (>0.75) so Kriging anchor mean > 0.70
    for aid, prod_val in (("ANCH_A", 0.78), ("ANCH_B", 0.82)):
        arr = f_crowd + rng.normal(0.0, 0.0005, n_days)
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})
        crowd_proxy.record_prod_anchor(aid, prod_val, region="EUR", research_dir=tmp_path)

    # Strictly orthogonal virgin series via Gram-Schmidt against f_crowd
    raw = rng.normal(0.0015, 0.005, n_days)
    f_c = f_crowd - f_crowd.mean()
    raw_c = raw - raw.mean()
    virgin = raw_c - (np.dot(raw_c, f_c) / np.dot(f_c, f_c)) * f_c + 0.0015
    v_series = {d: float(v) for d, v in zip(days, virgin)}

    lc = local_corr.score_pnl_local_corr("VIRGIN_1", v_series, region="EUR", research_dir=tmp_path)
    assert lc is not None
    lp = lc["local_prod"]
    assert lp["virgin_unexplored"] is True
    assert lp["prod_coverage_status"] == "VIRGIN_UNEXPLORED"
    assert lp["prod_risk_tier"] == "LOW"
    summary = local_corr.compact_summary(lc)
    assert summary["local_prod_virgin"] is True
    assert summary["local_prod_coverage"] == "VIRGIN_UNEXPLORED"


def test_alpha_check_auto_records_prod_anchor(tmp_path, monkeypatch):
    """_check_result must persist numeric PROD_CORRELATION values into prod-anchors.json."""
    from research_app import alphas
    import research_paths

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    reg_path = tmp_path / "alpha-registry.jsonl"
    reg_path.write_text(
        json.dumps({"alpha_id": "CHK_PROD_1", "settings": {"region": "CHN"}}) + "\n",
        encoding="utf-8",
    )
    res = alphas._check_result("CHK_PROD_1", {
        "complete": True,
        "checks": [
            {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.4123, "limit": 0.7},
            {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.15, "limit": 0.7},
        ],
    })
    assert res["production_correlation_evidence"]["formal"]["value"] == 0.4123
    anchors = crowd_proxy.load_prod_anchors(tmp_path)
    assert "CHK_PROD_1" in anchors
    assert anchors["CHK_PROD_1"]["max_prod"] == 0.4123
    assert anchors["CHK_PROD_1"]["region"] == "CHN"


def test_load_book_bundle_skips_reload_on_non_book_append_and_invalidates_on_book_change(tmp_path, monkeypatch):
    """Non-book appends must not reload PnL series; book status transitions must invalidate cache."""
    import alpha_registry
    from research_app import pnl_snapshot

    local_corr.clear_caches()
    rdir = tmp_path / "research"
    pnl_dir = rdir / "pnl"
    pnl_dir.mkdir(parents=True)

    s_b1 = _make_series(0.1, 100)
    s_b2 = _make_series(0.5, 100)
    pnl_store.write_pnl(pnl_dir, "BOOK_1", s_b1, {"complete": True, "points": len(s_b1)})
    pnl_store.write_pnl(pnl_dir, "BOOK_2", s_b2, {"complete": True, "points": len(s_b2)})

    reg_path = rdir / "alpha-registry.jsonl"
    alpha_registry.record_entry(
        {"key": "BOOK_1", "alpha_id": "BOOK_1", "status": "ACTIVE", "settings": {"region": "EUR"}},
        path=str(reg_path),
    )

    load_calls = 0
    orig_load = pnl_snapshot.load_series_map

    def _counting_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)

    monkeypatch.setattr(pnl_snapshot, "load_series_map", _counting_load)

    bundle1 = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pnl_dir, min_days=60)
    assert load_calls == 1
    assert set(bundle1["meta"]) == {"BOOK_1"}

    # Append a non-book simulation record: must NOT reload PnL series.
    alpha_registry.record_entry(
        {"key": "SIM_NONBOOK", "alpha_id": "SIM_NONBOOK", "status": "COMPLETE", "settings": {"region": "EUR"}},
        path=str(reg_path),
    )
    bundle2 = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pnl_dir, min_days=60)
    assert load_calls == 1
    assert bundle2 is bundle1

    # Append a new ACTIVE book alpha: MUST invalidate cache and reload.
    alpha_registry.record_entry(
        {"key": "BOOK_2", "alpha_id": "BOOK_2", "status": "ACTIVE", "settings": {"region": "USA"}},
        path=str(reg_path),
    )
    bundle3 = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pnl_dir, min_days=60)
    assert load_calls == 2
    assert set(bundle3["meta"]) == {"BOOK_1", "BOOK_2"}

    # Transition BOOK_1 from ACTIVE to UNSUBMITTED: MUST invalidate cache and drop BOOK_1.
    alpha_registry.record_entry(
        {"key": "BOOK_1_DEMOTED", "alpha_id": "BOOK_1", "status": "UNSUBMITTED", "settings": {"region": "EUR"}},
        path=str(reg_path),
    )
    bundle4 = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pnl_dir, min_days=60)
    assert load_calls == 3
    assert set(bundle4["meta"]) == {"BOOK_2"}


def test_read_active_book_meta_indexed_fallback_parity_and_no_load_entries(tmp_path, monkeypatch):
    """Indexed _read_active_book_meta must match fallback exactly without calling load_entries."""
    from contextlib import contextmanager
    import sqlite3
    import alpha_registry
    from research_app import book_state

    local_corr.clear_caches()
    rdir = tmp_path / "research"
    rdir.mkdir(parents=True)
    reg_path = rdir / "alpha-registry.jsonl"
    rows = [
        {"key": "k1", "alpha_id": "ACT1", "status": "ACTIVE", "settings": {"region": "eur"}},
        {"key": "k2", "alpha_id": "DEM1", "status": "ACTIVE", "settings": {"region": "USA"}},
        {"key": "k3", "alpha_id": "DEM1", "status": "COMPLETE", "settings": {"region": "USA"}},
        {"key": "k4", "alpha_id": "SNAP_ONLY", "status": "COMPLETE", "settings": {"region": "chn"}},
        {"key": "k5", "alpha_id": "TOP_REG", "status": "SUBMITTED", "region": "glb"},
    ]
    reg_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    snap_path = book_state.snapshot_path(str(reg_path))
    snap_path.write_text(
        json.dumps({"alpha_ids": ["SNAP_ONLY", {"id": "SNAP_DIRECT", "region": "usa"}]}),
        encoding="utf-8",
    )

    # Indexed path must not call load_entries.
    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "load_entries", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("full scan")))
        indexed_meta = local_corr._read_active_book_meta(rdir)

    # Fallback path when indexed_registry yields None.
    @contextmanager
    def _no_index(*_a, **_kw):
        yield None

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", _no_index)
        fallback_meta = local_corr._read_active_book_meta(rdir)

    # Fallback path when indexed_registry raises sqlite3.Error.
    @contextmanager
    def _broken_index(*_a, **_kw):
        raise sqlite3.OperationalError("boom")
        yield  # pragma: no cover

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", _broken_index)
        error_fallback_meta = local_corr._read_active_book_meta(rdir)

    assert indexed_meta == fallback_meta == error_fallback_meta
    assert indexed_meta == {
        "ACT1": {"alpha_id": "ACT1", "status": "ACTIVE", "region": "EUR"},
        "TOP_REG": {"alpha_id": "TOP_REG", "status": "SUBMITTED", "region": "GLB"},
        "SNAP_ONLY": {"alpha_id": "SNAP_ONLY", "status": "ACTIVE", "region": "CHN"},
        "SNAP_DIRECT": {"alpha_id": "SNAP_DIRECT", "status": "ACTIVE", "region": "USA"},
    }


def test_score_pnl_local_corr_reuses_cached_reference_panel_and_supports_raw_bundle_fallback(tmp_path, monkeypatch):
    from unittest import mock
    import correlation

    local_corr.clear_caches()
    rdir = tmp_path / "research"
    pnl_dir = rdir / "pnl"
    pnl_dir.mkdir(parents=True)

    # Create >=6 book peers and >=6 anchors so NumPy panel encoding is exercised.
    reg_rows = []
    for i in range(6):
        bid = f"BOOK_EUR{i}"
        s_book = _make_series(0.1 * (i + 1), 120)
        pnl_store.write_pnl(pnl_dir, bid, s_book, {"complete": True, "points": len(s_book)})
        reg_rows.append({"alpha_id": bid, "status": "ACTIVE", "settings": {"region": "EUR"}})

        aid = f"ANC_EUR{i}"
        s_anc = _make_series(0.25 * (i + 1), 120)
        pnl_store.write_pnl(pnl_dir, aid, s_anc, {"complete": True, "points": len(s_anc)})
        crowd_proxy.record_prod_anchor(aid, 0.35 + 0.05 * i, min_prod=-0.25, region="EUR", research_dir=rdir)

    (rdir / "alpha-registry.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reg_rows) + "\n", encoding="utf-8"
    )

    cands = [(f"CAND_{i}", _make_series(0.05 * i + 0.02, 120)) for i in range(5)]

    with mock.patch.object(correlation, "_encode_panel", wraps=correlation._encode_panel) as encode_spy:
        first = local_corr.score_pnl_local_corr(
            cands[0][0], cands[0][1], region="EUR", research_dir=rdir, pnl_dir=pnl_dir, min_overlap=60
        )
        assert first is not None
        calls_after_first = encode_spy.call_count
        assert calls_after_first >= 2  # book panel + anchor panel (and anchor Gram matrix)

        subsequent = [
            local_corr.score_pnl_local_corr(
                cid, c_series, region="EUR", research_dir=rdir, pnl_dir=pnl_dir, min_overlap=60
            )
            for cid, c_series in cands[1:]
        ]
        # Subsequent candidates reuse cached ReferencePanels without re-encoding.
        assert encode_spy.call_count == calls_after_first

    book_bundle = local_corr.load_book_bundle(research_dir=rdir, pnl_dir=pnl_dir, min_days=60)
    anchor_bundle = local_corr.load_anchor_bundle_cached(region="EUR", research_dir=rdir, pnl_dir=pnl_dir, min_days=60)
    assert isinstance(book_bundle.get("panel"), correlation.ReferencePanel)
    assert isinstance(anchor_bundle.get("panel"), correlation.ReferencePanel)

    # Hand-built bundle dicts without "panel" fall back to raw "series" with identical outputs.
    raw_book = {"meta": book_bundle["meta"], "series": book_bundle["series"]}
    raw_anchor = {
        "anchors": anchor_bundle["anchors"],
        "series": anchor_bundle["series"],
        "model": anchor_bundle["model"],
    }
    import pytest

    for (cid, c_series), cached_res in zip(cands[1:], subsequent):
        raw_res = local_corr.score_pnl_local_corr(
            cid,
            c_series,
            region="EUR",
            research_dir=rdir,
            pnl_dir=pnl_dir,
            min_overlap=60,
            book_bundle=raw_book,
            anchor_bundle=raw_anchor,
        )
        assert cached_res["local_self"] == raw_res["local_self"]
        assert {k: v for k, v in cached_res["local_prod"].items() if k != "top_anchors"} == {
            k: v for k, v in raw_res["local_prod"].items() if k != "top_anchors"
        }
        assert len(cached_res["local_prod"]["top_anchors"]) == len(raw_res["local_prod"]["top_anchors"])
        for c_anc, r_anc in zip(cached_res["local_prod"]["top_anchors"], raw_res["local_prod"]["top_anchors"]):
            assert c_anc["anchor_id"] == r_anc["anchor_id"]
            assert c_anc["r"] == pytest.approx(r_anc["r"], abs=1e-12)
            assert c_anc["projected_prod"] == pytest.approx(r_anc["projected_prod"], abs=1e-12)
            assert c_anc["lower_bound"] == pytest.approx(r_anc["lower_bound"], abs=1e-12)
            assert c_anc["upper_bound"] == pytest.approx(r_anc["upper_bound"], abs=1e-12)


def test_score_pnl_local_corr_reuses_precomputed_prod_triangulation(tmp_path, monkeypatch):
    """Passing prod_triangulation with end_day=None skips anchor load and triangulation with identical output."""
    local_corr.clear_caches()
    rdir = tmp_path / "research"
    pnl_dir = rdir / "pnl"
    pnl_dir.mkdir(parents=True)

    s_cand = _make_series(0.0, 120)
    s_book = _make_series(0.05, 120)
    s_anc1 = _make_series(0.10, 120)
    s_anc2 = _make_series(1.40, 120)
    for aid, s in [("BOOK_EUR1", s_book), ("ANC_EUR1", s_anc1), ("ANC_EUR2", s_anc2)]:
        pnl_store.write_pnl(pnl_dir, aid, s, {"complete": True, "points": len(s)})

    (rdir / "alpha-registry.jsonl").write_text(
        json.dumps({"alpha_id": "BOOK_EUR1", "status": "ACTIVE", "settings": {"region": "EUR"}}) + "\n",
        encoding="utf-8",
    )
    crowd_proxy.record_prod_anchor("ANC_EUR1", 0.72, min_prod=-0.35, region="EUR", research_dir=rdir)
    crowd_proxy.record_prod_anchor("ANC_EUR2", 0.42, min_prod=-0.28, region="EUR", research_dir=rdir)

    lc_baseline = local_corr.score_pnl_local_corr(
        "CAND_EUR", s_cand, region="EUR", research_dir=rdir, pnl_dir=pnl_dir, min_overlap=60
    )
    anchor_bundle = local_corr.load_anchor_bundle_cached(region="EUR", research_dir=rdir, pnl_dir=pnl_dir, min_days=60)
    precomputed_tri = crowd_proxy.triangulate_series("CAND_EUR", s_cand, anchor_bundle, min_overlap=60)
    assert precomputed_tri is not None

    monkeypatch.setattr(
        local_corr,
        "load_anchor_bundle_cached",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("load_anchor_bundle_cached must not be called")),
    )
    monkeypatch.setattr(
        crowd_proxy,
        "triangulate_series",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("triangulate_series must not be called")),
    )

    lc_reused = local_corr.score_pnl_local_corr(
        "CAND_EUR",
        s_cand,
        region="EUR",
        research_dir=rdir,
        pnl_dir=pnl_dir,
        min_overlap=60,
        prod_triangulation=precomputed_tri,
    )
    assert lc_reused == lc_baseline


def test_score_pnl_local_corr_handles_precomputed_none_without_recomputing(tmp_path, monkeypatch):
    """Passing prod_triangulation=None must not fall back to calling triangulate_series."""
    local_corr.clear_caches()
    rdir = tmp_path / "research"
    pnl_dir = rdir / "pnl"
    pnl_dir.mkdir(parents=True)

    s_cand = _make_series(0.0, 120)
    s_book = _make_series(0.05, 120)
    pnl_store.write_pnl(pnl_dir, "BOOK_EUR1", s_book, {"complete": True, "points": len(s_book)})
    (rdir / "alpha-registry.jsonl").write_text(
        json.dumps({"alpha_id": "BOOK_EUR1", "status": "ACTIVE", "settings": {"region": "EUR"}}) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        local_corr,
        "load_anchor_bundle_cached",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("load_anchor_bundle_cached must not be called")),
    )
    monkeypatch.setattr(
        crowd_proxy,
        "triangulate_series",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("triangulate_series must not be called")),
    )

    lc = local_corr.score_pnl_local_corr(
        "CAND_EUR",
        s_cand,
        region="EUR",
        research_dir=rdir,
        pnl_dir=pnl_dir,
        min_overlap=60,
        prod_triangulation=None,
    )
    assert lc is not None
    assert lc["local_self"]["available"] is True
    assert lc["local_prod"] == local_corr._compact_prod(None)
    assert lc["local_prod"]["available"] is False


def test_score_pnl_local_corr_end_day_firewall_ignores_precomputed_prod_triangulation(tmp_path):
    """When end_day is set, prod_triangulation must be ignored so test-period PnL never leaks."""
    from unittest import mock

    local_corr.clear_caches()
    rdir = tmp_path / "research"
    pnl_dir = rdir / "pnl"
    pnl_dir.mkdir(parents=True)

    base = _make_series(0.3, 130)
    days = sorted(base)
    cutoff = days[90]
    cand = {d: (base[d] if d < cutoff else -base[d] * 5.0) for d in days}
    anc2 = _make_series(1.7, 130)

    pnl_store.write_pnl(pnl_dir, "ANC_GLB1", base, {"complete": True, "points": len(base)})
    pnl_store.write_pnl(pnl_dir, "ANC_GLB2", anc2, {"complete": True, "points": len(anc2)})
    crowd_proxy.record_prod_anchor("ANC_GLB1", 0.80, min_prod=-0.30, region="GLB", research_dir=rdir)
    crowd_proxy.record_prod_anchor("ANC_GLB2", 0.35, min_prod=-0.25, region="GLB", research_dir=rdir)

    full_anchor_bundle = local_corr.load_anchor_bundle_cached(region="GLB", research_dir=rdir, pnl_dir=pnl_dir, min_days=60)
    full_tri = crowd_proxy.triangulate_series("CAND_GLB", cand, full_anchor_bundle, min_overlap=60)
    assert full_tri is not None

    lc_train_expected = local_corr.score_pnl_local_corr(
        "CAND_GLB", cand, region="GLB", research_dir=rdir, pnl_dir=pnl_dir, end_day=cutoff, min_overlap=60
    )
    assert lc_train_expected is not None

    with mock.patch.object(crowd_proxy, "triangulate_series", wraps=crowd_proxy.triangulate_series) as tri_spy:
        lc_train_with_pre = local_corr.score_pnl_local_corr(
            "CAND_GLB",
            cand,
            region="GLB",
            research_dir=rdir,
            pnl_dir=pnl_dir,
            end_day=cutoff,
            min_overlap=60,
            prod_triangulation=full_tri,
        )
        assert tri_spy.call_count == 1

    assert lc_train_with_pre == lc_train_expected
    assert lc_train_with_pre["local_prod"]["nearest_r"] == 1.0
    assert lc_train_with_pre["local_prod"] != local_corr._compact_prod(full_tri)


