"""Offline unit tests for `catalog virgin` ranking/filtering and `wave run --dry-run`."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout

from research_app import app, catalog, fast_wave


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
    (tmp_path / "crowded-fields.json").write_text(
        json.dumps({
            "CHN": {
                "blocked_field": {
                    "region": "CHN",
                    "severity": "block",
                    "reason": "too crowded",
                    "prod": 0.79,
                },
            },
        }),
        encoding="utf-8",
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


def test_glb_expression_tiering_and_scheduler_cap():
    assert fast_wave.is_glb_expensive_expr("group_rank(ts_backfill(x, 63), country) - 0.5") is True
    assert fast_wave.is_glb_expensive_expr("signed_power(zscore(ts_av_diff(a - b, 63)), 2.0)") is False

    # Lean GLB MARKET -> chunk 10; GLB CROWDING -> chunk 2; GLB group_rank -> chunk 2; CHN SUBINDUSTRY -> chunk 10
    assert fast_wave.resolve_batch_chunk_size("GLB", "MARKET", "std", chunk_size=10) == 10
    assert fast_wave.resolve_batch_chunk_size("GLB", "CROWDING", "std", chunk_size=10) == 2
    assert fast_wave.resolve_batch_chunk_size("GLB", "COUNTRY", "grp", chunk_size=10) == 2
    assert fast_wave.resolve_batch_chunk_size("CHN", "SUBINDUSTRY", "std", chunk_size=10) == 10

    batches = [
        {"batch_id": f"g{i}", "region": "GLB", "arms": []} for i in range(6)
    ] + [
        {"batch_id": f"c{i}", "region": "CHN", "arms": []} for i in range(4)
    ]
    sched = fast_wave._BatchScheduler(batches, max_glb_concurrent=4, max_slots=8)
    # Hybrid wave: 2 GLB (4 slots) + 4 CHN (4 slots) = exact 8/8 slots, zero 429 overflow!
    first_two_glb = [sched.acquire(timeout=0.05) for _ in range(2)]
    assert all(b is not None and b["region"] == "GLB" for b in first_two_glb)
    next_four_chn = [sched.acquire(timeout=0.05) for _ in range(4)]
    assert all(b is not None and b["region"] == "CHN" for b in next_four_chn)
    # 8/8 slots full -> 7th worker cannot acquire yet (no HTTP 429 storm!)
    with sched._cond:
        assert sched._try_pop_locked() is None
    # Once fast queue is empty and 2 CHN finish (2 slots freed), a 3rd GLB can scale up!
    sched.done(next_four_chn[0])
    sched.done(next_four_chn[1])
    third_glb = sched.acquire(timeout=0.05)
    assert third_glb is not None and third_glb["batch_id"] == "g2"
    # Release remaining and verify pure-GLB reaches 4 concurrent GLB (8/8 slots) + requeue works
    for b in first_two_glb + next_four_chn[2:] + [third_glb]:
        sched.done(b)
    pure_glb = [sched.acquire(timeout=0.05) for _ in range(3)]
    assert [b["batch_id"] for b in pure_glb] == ["g3", "g4", "g5"]
    sched.requeue([{"batch_id": "g5a", "region": "GLB", "arms": []}])
    for b in pure_glb:
        sched.done(b)
    bisected = sched.acquire(timeout=0.05)
    assert bisected is not None and bisected["batch_id"] == "g5a"
    sched.done(bisected)
    assert sched.acquire(timeout=0.05) is None
