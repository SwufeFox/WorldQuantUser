"""Offline unit tests for `catalog virgin` ranking/filtering and `wave run --dry-run`."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout

from research_app import app, catalog, crowded_fields, fast_wave


def _invoke(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = app.main(list(argv))
    return code, json.loads(buf.getvalue())


def test_rank_virgin_datasets_and_filter_fields():
    datasets = [
        {"id": "crowded_ds", "alphaCount": 5000, "fieldCount": 10, "coverage": 0.99, "valueScore": 6.0, "pyramidMultiplier": 1.8, "category": {"id": "other"}},
        {"id": "low_cov_ds", "alphaCount": 1, "fieldCount": 10, "coverage": 0.30, "valueScore": 6.0, "pyramidMultiplier": 1.8, "category": {"id": "other"}},
        {"id": "virgin_gem", "alphaCount": 2, "fieldCount": 20, "coverage": 0.95, "valueScore": 6.0, "pyramidMultiplier": 1.5, "category": {"id": "other"}, "themes": [{"id": "PBVkxVD"}]},
        {"id": "virgin_ok", "alphaCount": 40, "fieldCount": 5, "coverage": 0.80, "valueScore": 3.0, "pyramidMultiplier": 1.2, "category": {"id": "model"}},
    ]
    ranked = catalog.rank_virgin_datasets(datasets, max_ac=100, min_cov=0.65, exclude_datasets={"virgin_ok"})
    assert [d["id"] for d in ranked] == ["virgin_gem"]
    assert ranked[0]["themes"] == ["PBVkxVD"]

    fields = [
        {"id": "mdl_cusip_id", "type": "VECTOR", "coverage": 1.0, "alphaCount": 0},
        {"id": "crowded_f", "type": "MATRIX", "coverage": 1.0, "alphaCount": 1},
        {"id": "good_f1", "type": "MATRIX", "coverage": 0.95, "alphaCount": 0, "pyramidMultiplier": 1.5},
        {"id": "good_f2", "type": "VECTOR", "coverage": 0.80, "alphaCount": 5, "pyramidMultiplier": 1.2},
        {"id": "group_f", "type": "GROUP", "coverage": 1.0, "alphaCount": 0},
    ]
    kept = catalog.filter_virgin_fields(fields, min_cov=0.50, max_ac=100, crowded_ids={"crowded_f"}, limit=5)
    assert [f["id"] for f in kept] == ["good_f1", "good_f2"]


def test_wave_run_dry_run_packs_homogeneous_and_caps_heavy_glb(tmp_path):
    crowded_fields.record_crowded_field(
        "blocked_field", region="CHN", prod=0.79, reason="too crowded", severity="block", research_dir=tmp_path
    )
    heavy_glb_expr = " + ".join(f"rank(ts_mean(ts_backfill(f_{i}, 10), 21))" for i in range(9))
    arms = [
        {"label": f"eur_{i}", "expression": f"group_rank(ts_mean(e_{i}, 21), industry) - 0.5",
         "settings": {"region": "EUR", "universe": "TOP1200", "neutralization": "INDUSTRY", "decay": 12}}
        for i in range(12)
    ] + [
        {"label": f"glb_heavy_{i}", "expression": heavy_glb_expr,
         "settings": {"region": "GLB", "universe": "MINVOL1M", "neutralization": "STATISTICAL", "decay": 12}}
        for i in range(3)
    ] + [
        {"label": "chn_blocked", "expression": "rank(blocked_field)",
         "settings": {"region": "CHN", "universe": "TOP2000U", "neutralization": "INDUSTRY", "decay": 12}},
        {"label": "eur_done", "expression": "group_rank(ts_mean(e_0, 21), industry) - 0.5",
         "settings": {"region": "EUR", "universe": "TOP1200", "neutralization": "INDUSTRY", "decay": 12}},
    ]
    # Pre-seed ledger with eur_0 so both eur_0 and eur_done are skipped
    ledger = tmp_path / "wave_ledger.jsonl"
    ledger.write_text(json.dumps({
        "reg": "EUR", "univ": "TOP1200", "neu": "INDUSTRY", "dec": 12, "trunc": 0.08,
        "expr": "group_rank(ts_mean(e_0, 21), industry) - 0.5",
    }) + "\n", encoding="utf-8")

    spec = tmp_path / "wave_spec.json"
    spec.write_text(json.dumps({"arms": arms}), encoding="utf-8")

    code, out = _invoke(
        "--research-dir", str(tmp_path), "wave", "run", str(spec),
        "--ledger", str(ledger), "--dry-run",
    )
    assert code == 0 and out["ok"] is True
    data = out["data"]
    assert data["skipped_done"] == 2
    assert len(data["lint_rejected"]) == 1
    assert data["lint_rejected"][0]["label"] == "chn_blocked"
    # 11 remaining EUR arms -> 2 batches (10 + 1); 3 heavy GLB arms -> 2 batches (2 + 1)
    assert data["scheduled_arms"] == 14
    eur_batches = [b for b in data["batches"] if b["region"] == "EUR"]
    glb_batches = [b for b in data["batches"] if b["region"] == "GLB"]
    assert sorted(b["arm_count"] for b in eur_batches) == [1, 10]
    assert sorted(b["arm_count"] for b in glb_batches) == [1, 2]
    assert all(b["tier"] == "heavy" for b in glb_batches)
