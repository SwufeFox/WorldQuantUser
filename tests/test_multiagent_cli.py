"""Offline unit tests for multi-agent CLI upgrades: wave auto-chunking, catalog scout, forum digest."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from unittest.mock import patch

from research_app import app, catalog, fast_wave, reference


def _invoke(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = app.main(list(argv))
    return code, json.loads(buf.getvalue())


def test_wave_auto_chunking_by_region_and_neutralization(tmp_path):
    assert fast_wave.resolve_batch_chunk_size("CHN", "SUBINDUSTRY", "std") == 10
    assert fast_wave.resolve_batch_chunk_size("EUR", "INDUSTRY", "std") == 10
    assert fast_wave.resolve_batch_chunk_size("EUR", "FAST", "std") == 6
    assert fast_wave.resolve_batch_chunk_size("EUR", "STATISTICAL", "std") == 6
    assert fast_wave.resolve_batch_chunk_size("GLB", "SUBINDUSTRY", "std") == fast_wave.DEFAULT_GLB_CHUNK_SIZE
    assert fast_wave.resolve_batch_chunk_size("GLB", "STATISTICAL", "std") == fast_wave.DEFAULT_GLB_RISK_CHUNK_SIZE
    assert fast_wave.resolve_batch_chunk_size("GLB", "COUNTRY", "grp") == fast_wave.DEFAULT_GLB_GROUP_CHUNK_SIZE
    assert fast_wave.resolve_batch_chunk_size("GLB", "FAST", "heavy", glb_heavy_chunk=2) == 2

    arms = (
        [
            {"label": f"eur_fast_{i}", "expression": f"group_rank(ts_backfill(ef_{i}, 63), industry) - 0.5",
             "settings": {"region": "EUR", "universe": "TOP2500", "neutralization": "FAST", "decay": 10}}
            for i in range(8)
        ]
        + [
            {"label": f"glb_stat_{i}", "expression": f"group_neutralize(group_rank(ts_backfill(gs_{i}, 63), industry) - 0.5, country)",
             "settings": {"region": "GLB", "universe": "MINVOL1M", "neutralization": "STATISTICAL", "decay": 10}}
            for i in range(5)
        ]
    )
    spec = tmp_path / "chunk_spec.json"
    spec.write_text(json.dumps({"arms": arms}), encoding="utf-8")
    code, out = _invoke("--research-dir", str(tmp_path), "wave", "run", str(spec), "--dry-run")
    assert code == 0 and out["ok"] is True
    eur_counts = sorted(b["arm_count"] for b in out["data"]["batches"] if b["region"] == "EUR")
    glb_counts = sorted(b["arm_count"] for b in out["data"]["batches"] if b["region"] == "GLB")
    assert eur_counts == [2, 6]
    assert glb_counts == [1, 2, 2]


def test_catalog_scout_filters_and_emits_lean_spec(tmp_path):
    fake_datasets = [
        {"id": "mdl_bad", "alphaCount": 5, "fieldCount": 10, "coverage": 0.95, "valueScore": 5.0,
         "pyramidMultiplier": 1.8, "category": {"id": "model"}},
        {"id": "fundamental17", "alphaCount": 50, "fieldCount": 30, "coverage": 0.95, "valueScore": 5.0,
         "pyramidMultiplier": 1.4, "category": {"id": "fundamental"}},
        {"id": "analyst10", "alphaCount": 80, "fieldCount": 20, "coverage": 0.90, "valueScore": 4.0,
         "pyramidMultiplier": 1.6, "category": {"id": "analyst"}},
    ]
    fake_fields = [
        {"id": "anl10_matrix_sig", "type": "MATRIX", "coverage": 0.88, "alphaCount": 12, "pyramidMultiplier": 1.6},
        {"id": "anl10_vec_sig", "type": "VECTOR", "coverage": 0.85, "alphaCount": 10, "pyramidMultiplier": 1.6},
    ]
    spec_out = tmp_path / "scout_glb.json"
    with patch("machine_lib.get_datasets", return_value=fake_datasets), \
         patch("machine_lib.get_datafields", return_value=fake_fields), \
         patch("machine_lib.configured_username", return_value="tester"):
        code, out = _invoke(
            "--research-dir", str(tmp_path),
            "catalog", "scout",
            "--region", "GLB", "--universe", "MINVOL1M",
            "--type-filter", "MATRIX",
            "--neutralization", "SUBINDUSTRY",
            "--emit-spec", str(spec_out),
        )
    assert code == 0 and out["ok"] is True
    data = out["data"]
    assert [d["id"] for d in data["datasets"]] == ["analyst10"]
    assert [f["id"] for f in data["datasets"][0]["fields"]] == ["anl10_matrix_sig"]
    assert data["candidate_field_count"] == 1
    assert spec_out.exists()
    spec_data = json.loads(spec_out.read_text(encoding="utf-8"))
    assert len(spec_data["arms"]) == 1
    assert "group_neutralize(group_rank(ts_backfill(anl10_matrix_sig, 63), industry) - 0.5, country)" == spec_data["arms"][0]["expression"]


def test_catalog_virgin_no_fields_and_scout_type_filter(tmp_path):
    fake_datasets = [
        {"id": "analyst10", "alphaCount": 20, "fieldCount": 20, "coverage": 0.90, "valueScore": 4.0,
         "pyramidMultiplier": 1.6, "category": {"id": "analyst"}},
    ]
    fake_fields = [
        {"id": "anl10_matrix_sig", "type": "MATRIX", "coverage": 0.88, "alphaCount": 12, "pyramidMultiplier": 1.6},
        {"id": "anl10_vec_sig", "type": "VECTOR", "coverage": 0.85, "alphaCount": 10, "pyramidMultiplier": 1.6},
    ]

    with patch("machine_lib.get_datasets", return_value=fake_datasets), \
         patch("machine_lib.get_datafields") as mock_fields, \
         patch("machine_lib.configured_username", return_value="tester"):
        code, out = _invoke(
            "--research-dir", str(tmp_path),
            "catalog", "virgin",
            "--region", "USA", "--universe", "TOP3000",
            "--no-fields",
        )
    assert code == 0 and out["ok"] is True
    assert [d["id"] for d in out["data"]["datasets"]] == ["analyst10"]
    assert "fields" not in out["data"]["datasets"][0]
    mock_fields.assert_not_called()

    with patch("machine_lib.get_datasets", return_value=fake_datasets), \
         patch("machine_lib.get_datafields", return_value=fake_fields), \
         patch("machine_lib.configured_username", return_value="tester"):
        code, out = _invoke(
            "--research-dir", str(tmp_path),
            "catalog", "scout",
            "--region", "GLB", "--universe", "MINVOL1M",
            "--type-filter", "VECTOR",
        )
    assert code == 0 and out["ok"] is True
    assert out["data"]["type_filter"] == "VECTOR"
    assert [f["id"] for f in out["data"]["datasets"][0]["fields"]] == ["anl10_vec_sig"]

    with patch("machine_lib.get_datasets") as mock_datasets, \
         patch("machine_lib.configured_username", return_value="tester"):
        code, out = _invoke(
            "--research-dir", str(tmp_path),
            "catalog", "scout",
            "--region", "GLB", "--universe", "MINVOL1M",
            "--type-filter", "BOGUS",
        )
    assert code != 0 and out["ok"] is False
    assert out["error"]["code"] == "INVALID_INPUT"
    mock_datasets.assert_not_called()


def test_forum_digest_strips_html_and_deduplicates(tmp_path):
    assert reference.strip_html_text("<p>Hello &amp; <b>world</b></p>") == "Hello & world"
    digest_path = tmp_path / "intel" / "forum-digest.jsonl"
    batch1 = [
        {"post_id": "101", "title": "Cluster Alphas", "snippet": "A"},
        {"post_id": "102", "title": "SuperAlpha Tips", "snippet": "B"},
    ]
    r1 = reference.upsert_forum_digest(batch1, digest_path)
    assert r1["new_count"] == 2
    assert r1["already_seen_count"] == 0
    assert r1["total_digest_count"] == 2

    batch2 = [
        {"post_id": "102", "title": "SuperAlpha Tips", "snippet": "B"},
        {"post_id": "103", "title": "EUR Neutralization", "snippet": "C"},
    ]
    r2 = reference.upsert_forum_digest(batch2, digest_path)
    assert r2["new_count"] == 1
    assert r2["already_seen_count"] == 1
    assert r2["total_digest_count"] == 3
    lines = [json.loads(x) for x in digest_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert [x["post_id"] for x in lines] == ["101", "102", "103"]
