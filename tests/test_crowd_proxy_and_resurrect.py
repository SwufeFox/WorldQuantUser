"""Offline unit tests for `alpha crowd-proxy` (PROD anchor store + PCA) and `alpha resurrect`."""

from __future__ import annotations

import io
import json
import math
from contextlib import redirect_stdout

import numpy as np
import pytest

import pnl_store
from research_app import app, crowd_proxy


def _invoke(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = app.main(list(argv))
    return code, json.loads(buf.getvalue())


def _seed_synthetic_workspace(tmp_path):
    """Create a deterministic 300-day regional workspace with crowded clones & orthogonal dead signals."""
    rng = np.random.default_rng(42)
    n_days = 300
    days = [f"2020-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_days)]
    pnl_dir = tmp_path / "pnl"

    # Common crowded factor f1 shared by 6 clones + 1 high-PROD anchor
    f1 = rng.normal(0.0012, 0.005, n_days)
    # Orthogonal independent directions for low-crowding / dead signals
    f_ortho = rng.normal(0.0018, 0.005, n_days)
    f_dead_pos = rng.normal(0.0005, 0.006, n_days)
    f_dead_neg = -rng.normal(0.00055, 0.006, n_days)

    series = {}
    reg_rows = []

    def add(aid, arr, *, univ="TOP3000", neut="MARKET", expr="rank(close)"):
        smap = {d: float(v) for d, v in zip(days, arr)}
        pnl_store.write_pnl(pnl_dir, aid, smap, {"alpha_id": aid, "complete": True})
        series[aid] = smap
        reg_rows.append({
            "alpha_id": aid,
            "expression": expr,
            "settings": {"region": "GLB", "universe": univ, "neutralization": neut, "decay": 8},
            "metrics": {"sharpe": round(float(arr.mean() / arr.std(ddof=1) * math.sqrt(252)), 2), "margin": 0.0020},
        })

    add("ANCH_HIGH", f1, univ="MINVOL1M", neut="COUNTRY", expr="rank(crowd_a)")
    for idx in range(6):
        add(f"CLONE_{idx}", f1 + rng.normal(0, 0.0005, n_days), univ="MINVOL1M", neut="COUNTRY", expr=f"rank(c_{idx})")
    add("CAND_CROWD", f1 + rng.normal(0, 0.0004, n_days), univ="MINVOL1M", neut="COUNTRY", expr="rank(cand_c)")
    add("CAND_ORTHO", f_ortho, univ="MINVOL1M", neut="STATISTICAL", expr="ts_av_diff(x,20)")
    add("DEAD_POS", f_dead_pos, univ="TOP3000", neut="MARKET", expr="dead_pos_feat")
    add("DEAD_NEG", f_dead_neg, univ="TOP3000", neut="MARKET", expr="dead_neg_feat")
    # Add 6 small noise series so PCA has enough ambient dimensions
    for idx in range(6):
        add(f"NOISE_{idx}", rng.normal(0.0, 0.008, n_days), expr=f"noise_{idx}")

    reg_path = tmp_path / "alpha-registry.jsonl"
    reg_path.write_text("\n".join(json.dumps(r) for r in reg_rows) + "\n", encoding="utf-8")
    return series


def test_record_and_import_prod_anchors(tmp_path):
    """PROD anchors must persist atomically and parse histogram tail bins from prod-corr archives."""
    code, out = _invoke(
        "--research-dir", str(tmp_path), "alpha", "crowd-proxy",
        "--record", "RR92rlvz=0.8424", "--region", "GLB", "--note", "UI check",
    )
    assert code == 0 and out["ok"] is True
    assert out["data"]["anchors"]["RR92rlvz"]["max_prod"] == 0.8424

    archive = tmp_path / "prod_archive.json"
    archive.write_text(json.dumps({
        "source": "GET /alphas/{id}/correlations/prod",
        "results": {
            "ARC1": [{
                "captured_at": "2026-12-08T17:00:00Z",
                "raw_json_response": {
                    "max": 0.8424,
                    "min": -0.39,
                    "records": [[0.6, 0.7, 500], [0.7, 0.8, 108], [0.8, 0.9, 3], [0.9, 1.0, 0]],
                },
            }],
        },
    }), encoding="utf-8")

    code2, out2 = _invoke(
        "--research-dir", str(tmp_path), "alpha", "crowd-proxy",
        "--import-archive", str(archive), "--region", "GLB",
    )
    assert code2 == 0 and out2["ok"] is True
    arc_entry = out2["data"]["anchors"]["ARC1"]
    assert arc_entry["max_prod"] == 0.8424
    assert arc_entry["min_prod"] == -0.39
    assert arc_entry["tail_bins"] == {"0.7..0.8": 108, "0.8..0.9": 3, "0.9..1.0": 0}


def test_crowd_proxy_separates_crowded_vs_orthogonal_and_suggests_partners(tmp_path):
    """alpha crowd-proxy must flag crowded clones HIGH and orthogonal candidates LOW offline."""
    _seed_synthetic_workspace(tmp_path)
    code, out = _invoke(
        "--research-dir", str(tmp_path), "alpha", "crowd-proxy",
        "CAND_CROWD", "CAND_ORTHO",
        "--region", "GLB", "--min-days", "200", "--pcs", "1",
        "--record", "ANCH_HIGH=0.95",
    )
    assert code == 0 and out["ok"] is True
    by_id = {row["alpha_id"]: row for row in out["data"]["candidates"]}
    crowded = by_id["CAND_CROWD"]
    ortho = by_id["CAND_ORTHO"]

    assert crowded["prod_risk_tier"] == "HIGH"
    assert crowded["r2_pca"] > 0.80
    assert crowded["local_clones_70"] >= 6
    assert crowded["max_projected_prod"] > 0.85
    assert any(p["partner_id"] in {"CAND_ORTHO", "DEAD_POS", "DEAD_NEG"} for p in crowded["de_crowd_partners"])

    assert ortho["prod_risk_tier"] == "LOW"
    assert ortho["r2_pca"] < 0.25
    assert ortho["local_clones_70"] == 0


@pytest.fixture
def blend_candidate(tmp_path):
    target = np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=float)
    partner = np.array([1, 1, -1, -1, 1, 1, -1, -1], dtype=float)
    pca_factor = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=float)
    rows = []

    def add(alpha_id, returns, sharpe=0.0):
        offset = sharpe * returns.std(ddof=1) / math.sqrt(252)
        series = {f"2020-01-{day:02d}": float(value + offset) for day, value in enumerate(returns, 1)}
        pnl_store.write_pnl(tmp_path / "pnl", alpha_id, series, {"alpha_id": alpha_id, "complete": True})
        rows.append({"alpha_id": alpha_id, "settings": {"region": "GLB"}})

    add("TARGET", target, -1.4)
    add("PARTNER", partner, 1.1)
    add("PROD", 0.8 * target + 0.6 * partner)
    add("NEAR_1", 0.1 * target + math.sqrt(0.99) * partner, 1.1)
    add("NEAR_2", 0.2 * target + math.sqrt(0.96) * partner, 1.1)
    # This leg has the highest combo Sharpe and lowest blended PROD projection.
    add("DISTRACTOR", 0.25 * target - math.sqrt(1 - 0.25**2) * partner, 3.0)
    # Make the first principal component independent of the blend regression inputs.
    for i in range(6):
        add(f"PCA_{i}", pca_factor)
    (tmp_path / "alpha-registry.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8",
    )
    code, out = _invoke(
        "--research-dir", str(tmp_path), "alpha", "crowd-proxy", "TARGET",
        "--min-days", "8", "--pcs", "1", "--record", "PROD=1.0",
    )
    assert code == 0 and out["ok"] is True
    return out["data"]["candidates"][0]


def test_blend_prod_includes_production_correlation_of_orthogonal_partner(blend_candidate):
    partner = next(row for row in blend_candidate["de_crowd_partners"] if row["partner_id"] == "PARTNER")
    assert partner["r_with_target"] == pytest.approx(0.0)
    assert blend_candidate["max_projected_prod"] == pytest.approx(0.8)
    assert partner["projected_prod_after_blend"] == pytest.approx((0.8 + 0.6) / math.sqrt(2), abs=5e-5)


def test_blend_sharpe_keeps_the_negative_target_direction(blend_candidate):
    partner = next(row for row in blend_candidate["de_crowd_partners"] if row["partner_id"] == "PARTNER")
    assert blend_candidate["pnl_sharpe"] == pytest.approx(-1.4)
    assert partner["partner_sharpe"] == pytest.approx(1.1)
    assert partner["r_with_target"] == pytest.approx(0.0)
    assert partner["combo_sharpe_50_50"] == pytest.approx(-0.21)


def test_partner_selection_uses_leg_correlation_without_blend_metrics(blend_candidate):
    assert [row["partner_id"] for row in blend_candidate["de_crowd_partners"]] == ["PARTNER", "NEAR_1", "NEAR_2"]


def test_resurrect_finds_low_crowding_dead_sign_flips_and_pairs(tmp_path):
    """alpha resurrect --pairs must surface sign-flipped dead signals and orthogonal combos."""
    _seed_synthetic_workspace(tmp_path)
    code, out = _invoke(
        "--research-dir", str(tmp_path), "alpha", "resurrect",
        "--region", "GLB", "--min-days", "200", "--pcs", "2",
        "--min-abs-sharpe", "0.5", "--max-abs-sharpe", "3.0",
        "--max-r2", "0.35", "--pairs", "--min-combo-sharpe", "1.5",
        "--vs-ids", "ANCH_HIGH",
    )
    assert code == 0 and out["ok"] is True
    data = out["data"]
    by_id = {row["alpha_id"]: row for row in data["solo_candidates"]}
    assert "DEAD_NEG" in by_id and by_id["DEAD_NEG"]["sign_flip"] is True
    assert "flip sign" in by_id["DEAD_NEG"]["upgrade_hint"]
    assert "MINVOL1M" in by_id["DEAD_NEG"]["upgrade_hint"]
    assert "ANCH_HIGH" in by_id["DEAD_NEG"]["vs_corrs"]
    assert len(data["pair_resurrections"]) >= 1
    assert data["pair_resurrections"][0]["combo_sharpe"] >= 1.5


def test_spherical_prod_bounds_prove_dead_and_safe():
    """Exact spherical triangle inequalities must prove dead (>=0.70) and safe (<0.70)."""
    from research_app import crowd_proxy

    # High-PROD anchor (0.95) at r=0.98 -> exact lower bound > 0.70
    lb, _ = crowd_proxy._bounds(0.98, 0.95)
    assert lb > 0.85
    # Low-PROD anchor (0.45) at r=0.97 -> exact upper bound < 0.70
    _, ub = crowd_proxy._bounds(0.97, 0.45)
    assert ub < 0.68

    gram = np.array([[1.0, 0.1], [0.1, 1.0]])
    model = crowd_proxy.SphericalProdModel(["A_HIGH", "A_LOW"], gram, [0.95, 0.45])
    near_high = model.predict([0.98, 0.1])
    assert near_high["provably_dead"] is True
    assert near_high["exact_lower"] >= 0.70
    assert near_high["pred_low_90"] <= near_high["triangulated_prod"] <= near_high["pred_high_90"]

    near_low = model.predict([0.1, 0.97])
    assert near_low["provably_safe"] is True
    assert near_low["exact_upper"] < 0.70
    assert near_low["prod_risk_tier"] == "LOW"


def test_short_anchor_overlap_is_excluded_from_prediction(tmp_path):
    anchors = {"LONG": {"max_prod": 0.8}, "LATE": {"max_prod": 0.95}}
    crowd_proxy.save_prod_anchors(anchors, tmp_path)
    series = {f"d{i:03d}": (-1.0) ** i for i in range(140)}
    late = {day: value for day, value in series.items() if day >= "d080"}
    pnl_store.write_pnl_many(tmp_path / "pnl", [("LONG", series, {}), ("LATE", late, {})])
    bundle = crowd_proxy.load_anchor_bundle(research_dir=tmp_path)
    target = {day: value for day, value in series.items() if day < "d080"}
    report = crowd_proxy.triangulate_series("OTHER", target, bundle)
    assert report["anchors_matched"] == 1
    assert report["nearest_anchor"] == "LONG"
    assert report["exact_lower"] == report["exact_upper"] == 0.8
    assert report["provably_dead"] is True


def test_record_prod_capture_persists_histogram_and_tail_counts(tmp_path):
    """record_prod_capture must persist full histogram bins and derived tail counts."""
    from research_app import crowd_proxy

    capture = {
        "max": 0.8424,
        "min": -0.39,
        "records": [
            [-0.4, -0.3, 2],
            [0.5, 0.6, 50],
            [0.6, 0.7, 12],
            [0.7, 0.8, 3],
            [0.8, 0.9, 1],
        ],
    }
    entry = crowd_proxy.record_prod_capture("TEST_A1", capture, region="GLB", research_dir=tmp_path)
    assert entry["max_prod"] == 0.8424
    assert entry["tail_count_06"] == 16
    assert entry["tail_count_07"] == 4
    assert len(entry["histogram"]) == 5
    reloaded = crowd_proxy.load_prod_anchors(tmp_path)
    assert reloaded["TEST_A1"]["tail_count_07"] == 4


def test_signed_mirror_bound_and_unrounded_threshold(tmp_path):
    observation = crowd_proxy.record_prod_anchor("A", 0.9473216, min_prod=-0.699997,
                                                 research_dir=tmp_path)
    assert observation["max_prod"] == 0.9473216
    assert observation["min_prod"] == -0.699997
    one = crowd_proxy.SphericalProdModel(["A"], [[1]], [0.9473216], min_prod=[-0.699997])
    mirror = one.predict([-1.0])
    assert mirror["triangulated_prod"] == mirror["exact_lower"] == mirror["exact_upper"] == 0.699997
    assert mirror["provably_safe"] and not mirror["provably_dead"]
    assert one.predict([1.0])["provably_dead"]
    refreshed = crowd_proxy.record_prod_anchor("A", 0.95, research_dir=tmp_path)
    assert "min_prod" not in refreshed
    unknown = crowd_proxy.SphericalProdModel(["A"], [[1]], [0.95]).predict([-1.0])
    assert unknown["triangulated_prod"] is None
    assert not unknown["provably_dead"] and not unknown["provably_safe"]
    with pytest.raises(crowd_proxy.CliError, match="inconsistent PROD extrema"):
        crowd_proxy.record_prod_anchor("A", 0.2, min_prod=0.3, research_dir=tmp_path)
    assert crowd_proxy.load_prod_anchors(tmp_path)["A"] == refreshed


def test_incompatible_duplicate_anchors_cannot_certify_a_production_gate():
    model = crowd_proxy.SphericalProdModel(["A", "B"], np.ones((2, 2)), [0.4, 0.9])
    report = model.predict([1.0, 1.0])
    assert report["bounds_consistent"] is False
    assert report["exact_lower"] is None and report["exact_upper"] is None
    assert not report["provably_dead"] and not report["provably_safe"]


def test_joint_caps_settle_both_sides_of_the_production_threshold():
    # An equal blend of two orthogonal signals cannot exceed the blend of
    # their maxima. A shared production vector attaining both gives equality.
    equal = 1 / math.sqrt(2)
    safe = crowd_proxy.SphericalProdModel(["A", "B"], np.eye(2), [0.4, 0.4]).predict([equal, equal])
    assert min(hit["upper_bound"] for hit in safe["top_anchors"]) > 0.70
    assert 0.8 * equal <= safe["exact_upper"] < 0.8 * equal + 1e-6
    assert safe["provably_safe"] and not safe["provably_dead"]

    # At the production vector attaining A's maximum, B also contributes
    # at least its known minimum. The bound is attained at (0.8, 0.4, sqrt(0.2)).
    model = crowd_proxy.SphericalProdModel(["A", "B"], np.eye(2), [0.8, 0.65], min_prod=[None, 0.4])
    dead = model.predict([0.8, 0.6])
    assert max(hit["lower_bound"] for hit in dead["top_anchors"]) < 0.70
    assert 0.88 - 1e-6 < dead["exact_lower"] <= 0.88
    assert dead["provably_dead"] and not dead["provably_safe"]


@pytest.mark.parametrize("gram, maxima, correlations", [
    (np.eye(2), [-0.8, -0.8], [0.0, 0.0]),  # no common unit production vector
    (np.eye(2), [0.99, 0.99], [0.9, 0.9]),  # target projection has squared norm > 1
    (np.ones((2, 2)), [0.95, 0.95], [0.98, 0.96]),  # target disagrees with duplicate anchors
    ([[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]], [0.99] * 3, [0.98, 0.9, 0.9]),
])
def test_infeasible_geometry_with_overlapping_single_bounds_abstains(gram, maxima, correlations):
    result = crowd_proxy.SphericalProdModel(range(len(maxima)), gram, maxima).predict(correlations)
    assert result["bounds_consistent"] is False
    assert result["exact_lower"] is result["exact_upper"] is None
    assert not result["provably_safe"] and not result["provably_dead"]
    assert math.isfinite(result["triangulated_prod"])


def test_near_clone_keeps_uncertainty_until_the_correlation_is_exact():
    for count in (1, 2):
        model = crowd_proxy.SphericalProdModel(range(count), np.eye(count), [0.69999999] * count)
        result = model.predict([1.0 - 5e-15] + [0.0] * (count - 1))
        assert result["exact_lower"] < 0.70 < result["exact_upper"]
        assert not result["provably_safe"] and not result["provably_dead"]
        assert model.predict([1.0] + [0.0] * (count - 1))["provably_safe"]


def test_report_keeps_strongest_projection_outside_displayed_anchors():
    model = crowd_proxy.SphericalProdModel(range(6), np.eye(6), [0.05] * 5 + [0.9])
    result = model.predict([0.4] * 5 + [0.35])
    assert [hit["anchor_id"] for hit in result["top_anchors"]] == list(range(5))
    assert result["max_projected_prod"] == pytest.approx(0.35 * 0.9)
    assert model.predict([-0.4] * 6)["max_projected_prod"] is None


def test_excluded_labels_cannot_shift_prediction_or_calibration():
    ids = list("abcdef")
    correlations = [1.0, 0.12, -0.3, 0.15, 0.4, 0.25]
    estimates = []
    for maximum, minimum in [(0.99, -0.81), (0.12, -0.04)]:
        model = crowd_proxy.SphericalProdModel(ids, np.eye(6), [maximum, 0.4, 0.5, 0.55, 0.3, 0.61],
                                              min_prod=[minimum, None, -0.7, None, -0.4, -0.65])
        estimates.append(model.predict(correlations, exclude_index=0))
    assert estimates[0] == estimates[1]
    assert estimates[0]["anchors_matched"] == 5
    assert all(hit["anchor_id"] != "a" for hit in estimates[0]["top_anchors"])


@pytest.mark.parametrize("count, minima_mode, length_scale", [
    (2, "both", None), (10, "maximum", None), (19, "mixed", None),
    (20, "both", None), (20, "mixed", 0.65), (20, "both", 0.65),
])
def test_grouped_intervals_match_direct_kriging_refits(count, minima_mode, length_scale):
    rng = np.random.default_rng(802)
    vectors = rng.normal(size=(35, 7))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    x, anchors, pool = vectors[0], vectors[1:count + 1], vectors[21:]
    actual = anchors @ pool.T
    maxima = actual.max(axis=1)
    minima = [v if minima_mode == "both" or (minima_mode == "mixed" and i % 3) else None
              for i, v in enumerate(actual.min(axis=1))]
    model = crowd_proxy.SphericalProdModel(range(count), anchors @ anchors.T, maxima, min_prod=minima,
                                          length_scale=length_scale)
    result = model.predict(anchors @ x)
    target = (pool @ x).max()
    assert result["exact_lower"] <= target <= result["exact_upper"]

    # Independent reference with an explicit unknown intercept and one solve per omitted ID.
    def predict_without(held_out):
        rows, y = [], []
        for i, (anchor, hi, lo) in enumerate(zip(anchors, maxima, minima)):
            if i == held_out:
                continue
            rows.append(anchor)
            y.append(hi)
            if lo is not None:
                rows.append(-anchor)
                y.append(-lo)
        design = np.array(rows)
        axis = anchors.mean(axis=0) if held_out is None else np.delete(anchors, held_out, axis=0).mean(axis=0)

        def covariance(left, right):
            cosine = np.clip(left @ right.T, -1, 1)
            if length_scale is not None:
                return np.exp((cosine - 1) / length_scale**2)
            angle = np.arccos(cosine)
            arc = (np.sin(angle) + (math.pi - angle) * cosine) / math.pi
            return arc**3 + np.outer(left @ axis, right @ axis)

        system = np.ones((len(rows) + 1, len(rows) + 1))
        system[-1, -1] = 0.0
        system[:-1, :-1] = covariance(design, design) + model.noise_var * np.eye(len(rows))
        queries = x[None, :] if held_out is None else np.array([x, anchors[held_out]])
        rhs = np.c_[covariance(queries, design), np.ones(len(queries))]
        weights = np.linalg.solve(system, rhs.T)
        variance = np.diag(covariance(queries, queries) - rhs @ weights) + model.noise_var
        return weights[:-1].T @ y, variance

    (full,), (variance,) = predict_without(None)
    point = np.clip(full, result["exact_lower"], result["exact_upper"])
    assert result["triangulated_prod"] == pytest.approx(point)
    estimates, variances = zip(*(predict_without(i) for i in range(count)))
    predictions, loo = np.array(estimates).T
    errors = abs(loo - maxima)
    assert result["model_loo_rmse"] == pytest.approx(np.sqrt(np.mean(errors**2)), abs=1e-6)
    sigma2 = np.mean(errors**2 / np.array(variances)[:, 1])
    if count >= 19:
        assert result["interval_method"] == "grouped_jackknife_plus"
        low, high = min(predictions - errors), max(predictions + errors)
    else:
        assert result["interval_method"] == "gaussian_small_sample"
        sigma2 = max(0.005, sigma2)
        width = 1.645 * math.sqrt(variance * sigma2)
        low, high = full - width, full + width
    assert result["uncertainty_std"] == pytest.approx(math.sqrt(variance * sigma2), abs=1e-6)
    assert result["pred_low_90"] == pytest.approx(max(result["exact_lower"], min(point, low)))
    assert result["pred_high_90"] == pytest.approx(min(result["exact_upper"], max(point, high)))


def test_crowd_proxy_uses_other_regional_anchors_only(tmp_path):
    first = {f"d{i:03}": (-1.0)**i for i in range(80)}
    mirror = {day: -value for day, value in first.items()}
    pnl_store.write_pnl_many(tmp_path / "pnl", [("A", first, {"complete": True}),
                                               ("B", mirror, {"complete": True}),
                                               ("C", first, {"complete": True})])
    crowd_proxy.save_prod_anchors({"A": {"region": "GLB", "max_prod": 0.97},
                                   "B": {"region": "GLB", "max_prod": 0.83, "min_prod": -0.37},
                                   "C": {"region": "USA", "max_prod": 0.91}}, tmp_path)
    code, payload = _invoke("--research-dir", str(tmp_path), "alpha", "crowd-proxy", "A",
                            "--region", "GLB", "--min-days", "60")
    assert code == 0, payload
    [report] = payload["data"]["candidates"]
    assert report["anchors_matched"] == 1
    assert report["closest_anchor"]["anchor_id"] == "B"
    assert report["triangulated_prod"] == pytest.approx(0.37)


def test_sparse_pca_ignores_missing_returns_and_filters_constant_members(tmp_path):
    def series(start, offset):
        return {f"d{i:03}": offset + (-1.0)**i for i in range(start, start + 80)}

    data = {"X": series(0, 1.0), "Y": series(20, 50.0), "Z": {d: 0.1 for d in series(0, 0)}}
    model = crowd_proxy.build_regional_pca_model(tmp_path, min_days=80, pcs=1, series_override=data)
    assert model["cols"] == ["X", "Y"]
    assert model["sharpes"][1] == pytest.approx(math.sqrt(252 * 79 / 80) * 50.0)
    assert model["corr_mat"][0, 1] == pytest.approx(60 / 80)


def test_read_registry_meta_indexed_fallback_parity_and_no_full_scan(tmp_path, monkeypatch):
    """_read_registry_meta must use RegistryIndex when available and match fallback output."""
    from contextlib import contextmanager
    import sqlite3
    import alpha_registry

    reg_path = tmp_path / "alpha-registry.jsonl"
    rows = [
        {
            "key": "A1",
            "alpha_id": "A1",
            "expression": "rank(close)",
            "settings": {"region": "GLB", "universe": "MINVOL1M", "neutralization": "COUNTRY", "decay": 8},
            "metrics": {"sharpe": 1.85, "fitness": 1.2, "turnover": 0.14, "margin": 0.0021},
            "family": "quality",
        },
        {
            "key": "A2",
            "alpha_id": "A2",
            "regular": {"code": "rank(volume)"},
            "region": "usa",
            "universe": "TOP3000",
            "sharpe": 1.1,
            "fitness": 0.8,
            "turnover": 0.22,
            "margin": 0.0015,
            "family": "liquidity",
        },
        {
            "key": "A3",
            "alpha_id": "A3",
            "expression": "rank(open)",
            "settings": {"region": "EUR", "universe": "TOP2500"},
        },
    ]
    reg_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Warm index first, then verify neither load_entries nor fallback json.loads is called.
    with alpha_registry.indexed_registry(str(reg_path)) as idx:
        assert idx is not None

    from pathlib import Path
    orig_open = Path.open

    def _forbid_jsonl_text_open(self, mode="r", *args, **kwargs):
        if self == reg_path and "b" not in mode:
            raise AssertionError("fallback jsonl scan")
        return orig_open(self, mode, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "load_entries", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("full scan")))
        mp.setattr(Path, "open", _forbid_jsonl_text_open)
        indexed_all = crowd_proxy._read_registry_meta(tmp_path, {"A1", "A2", "MISSING"})
        indexed_glb = crowd_proxy._read_registry_meta(tmp_path, {"A1", "A2"}, region="glb")

    @contextmanager
    def _no_index(*_a, **_kw):
        yield None

    @contextmanager
    def _broken_index(*_a, **_kw):
        raise sqlite3.OperationalError("boom")
        yield  # pragma: no cover

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", _no_index)
        fallback_all = crowd_proxy._read_registry_meta(tmp_path, {"A1", "A2", "MISSING"})
        fallback_glb = crowd_proxy._read_registry_meta(tmp_path, {"A1", "A2"}, region="glb")

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", _broken_index)
        err_all = crowd_proxy._read_registry_meta(tmp_path, {"A1", "A2", "MISSING"})

    assert indexed_all == fallback_all == err_all
    assert indexed_glb == fallback_glb
    assert set(indexed_all) == {"A1", "A2"}
    assert set(indexed_glb) == {"A1"}
    assert indexed_all["A2"]["expression"] == "rank(volume)"
    assert indexed_all["A2"]["region"] == "USA"


def test_save_prod_anchors_delegates_to_cache_store_with_0600_default_and_preserves_existing_mode(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    import cache_store

    calls = []
    real_write = cache_store.write_json_atomic

    def spy_write(path, payload, mode=0o600, indent=None):
        calls.append((Path(path), mode, indent))
        return real_write(path, payload, mode=mode, indent=indent)

    monkeypatch.setattr(cache_store, "write_json_atomic", spy_write)

    returned = crowd_proxy.save_prod_anchors({"A1": {"max_prod": 0.5}}, tmp_path)
    assert isinstance(returned, Path)
    assert returned == tmp_path / crowd_proxy.ANCHORS_FILENAME
    assert calls == [(returned, 0o600, 2)]
    assert not returned.with_suffix(".json.tmp").exists()
    assert not list(tmp_path.glob("*.tmp"))
    if os.name != "nt":
        assert (returned.stat().st_mode & 0o777) == 0o600
        returned.chmod(0o640)

    returned_again = crowd_proxy.save_prod_anchors({"A2": {"max_prod": 0.7}}, tmp_path)
    assert isinstance(returned_again, Path)
    assert len(calls) == 2
    if os.name != "nt":
        assert calls[1] == (returned_again, 0o640, 2)
        assert (returned_again.stat().st_mode & 0o777) == 0o640
    assert crowd_proxy.load_prod_anchors(tmp_path) == {"A2": {"max_prod": 0.7}}
    assert not returned_again.with_suffix(".json.tmp").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_read_registry_meta_duplicate_alpha_id_generator_and_key_collision_parity(tmp_path, monkeypatch):
    """Duplicate alpha_id rows, generator inputs, and colliding key-only rows return identical latest metadata."""
    from contextlib import contextmanager
    import sqlite3
    import alpha_registry

    reg_path = tmp_path / "alpha-registry.jsonl"
    rows = [
        {
            "key": "k1",
            "alpha_id": "A1",
            "expression": "rank(close)",
            "settings": {"region": "USA", "universe": "TOP3000", "decay": 4},
            "metrics": {"sharpe": 1.0, "fitness": 0.7, "turnover": 0.2},
            "family": "old_family",
        },
        {
            "key": "k2",
            "alpha_id": "A1",
            "expression": "rank(close)",
            "settings": {"region": "USA", "universe": "TOP3000", "decay": 8},
            "metrics": {"sharpe": 2.1, "fitness": 1.6, "turnover": 0.12},
            "family": "latest_family",
        },
        {
            # Colliding key-only row after A1 must NOT clobber alpha_id="A1".
            "key": "A1",
            "alpha_id": None,
            "expression": "rank(low)",
            "settings": {"region": "EUR", "universe": "TOP2500"},
            "metrics": {"sharpe": 0.1},
            "family": "key_only_clobber",
        },
        {
            "key": "K_ONLY",
            "alpha_id": None,
            "expression": "rank(low)",
            "settings": {"region": "USA", "universe": "TOP3000"},
            "metrics": {"sharpe": 0.9},
            "family": "key_only",
        },
    ]
    reg_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with alpha_registry.indexed_registry(str(reg_path)) as idx:
        assert idx is not None

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "load_entries", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("full scan")))
        indexed = crowd_proxy._read_registry_meta(tmp_path, (x for x in ("A1", "K_ONLY", "MISSING")))

    @contextmanager
    def _no_index(*_a, **_kw):
        yield None

    @contextmanager
    def _sqlite_error(*_a, **_kw):
        raise sqlite3.OperationalError("locked")
        yield  # pragma: no cover

    @contextmanager
    def _os_error(*_a, **_kw):
        raise OSError("permission denied")
        yield  # pragma: no cover

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", _no_index)
        fb_none = crowd_proxy._read_registry_meta(tmp_path, (x for x in ("A1", "K_ONLY", "MISSING")))

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", _sqlite_error)
        fb_sqlite = crowd_proxy._read_registry_meta(tmp_path, {"A1", "K_ONLY", "MISSING"})

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", _os_error)
        fb_os = crowd_proxy._read_registry_meta(tmp_path, {"A1", "K_ONLY", "MISSING"})

    assert indexed == fb_none == fb_sqlite == fb_os
    assert set(indexed) == {"A1"}
    assert indexed["A1"]["family"] == "latest_family"
    assert indexed["A1"]["sharpe"] == 2.1
    assert indexed["A1"]["decay"] == 8



