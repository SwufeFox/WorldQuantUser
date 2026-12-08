"""Offline unit tests for `alpha crowd-proxy` (PROD anchor store + PCA) and `alpha resurrect`."""

from __future__ import annotations

import io
import json
import math
from contextlib import redirect_stdout

import numpy as np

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
