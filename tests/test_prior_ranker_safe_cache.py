#!/usr/bin/env python3
"""Offline regression tests for safe (non-pickle) cache serialization in tools/prior_ranker.py."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import prior_ranker
from research_app import runtime as cli_runtime


class _InertCanary:
    """Pickle payload that creates a canary directory via os.mkdir if ever unpickled."""

    def __init__(self, target_dir: str) -> None:
        self.target_dir = target_dir

    def __reduce__(self):
        return (os.mkdir, (self.target_dir,))


def _write_canary_pickle(path: Path, canary_dir: Path) -> None:
    """Write a malicious pickle payload pointing at canary_dir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(_InertCanary(str(canary_dir)), fh)


def _seed_sample_metadata(rdir: Path) -> None:
    """Populate minimal cache/metadata/ datasets JSON and datafields Parquet."""
    ds_dir = rdir / "cache" / "metadata" / "datasets"
    df_dir = rdir / "cache" / "metadata" / "datafields"
    ds_dir.mkdir(parents=True, exist_ok=True)
    df_dir.mkdir(parents=True, exist_ok=True)

    ds_payload = {
        "payload": {
            "results": [
                {
                    "id": "fundamental6",
                    "name": "Fundamental 6",
                    "region": "USA",
                    "universe": "TOP3000",
                    "delay": 1,
                    "category": {"id": "fundamental"},
                    "underutilized": True,
                    "themes": [{"id": "PBVkxVD"}],
                    "alphaCount": 120,
                    "userCount": 45,
                    "fieldCount": 2,
                    "coverage": 0.92,
                    "dateCoverage": None,
                    "pyramidMultiplier": 1.5,
                    "valueScore": 3.2,
                },
                {
                    "id": "model26",
                    "name": "Model 26",
                    "region": "GLB",
                    "universe": "MINVOL1M",
                    "delay": 1,
                    "category": "model",
                    "underutilized": False,
                    "themes": [],
                    "alphaCount": 5,
                    "userCount": 2,
                    "fieldCount": 1,
                    "coverage": None,
                    "dateCoverage": 0.85,
                    "pyramidMultiplier": 3.4,
                    "valueScore": 5.0,
                },
            ]
        }
    }
    (ds_dir / "datasets.json").write_text(json.dumps(ds_payload), encoding="utf-8")

    df = pl.DataFrame(
        {
            "id": ["fnd6_assets", "fnd6_vec_metric", "mdl26_score"],
            "dataset": ["fundamental6", "fundamental6", "model26"],
            "category": ["fundamental", "fundamental", "model"],
            "region": ["USA", "USA", "GLB"],
            "universe": ["TOP3000", "TOP3000", "MINVOL1M"],
            "delay": [1, 1, 1],
            "type": ["MATRIX", "VECTOR", "MATRIX"],
            "coverage": [0.95, None, 0.88],
            "dateCoverage": [0.99, 0.75, None],
            "alphaCount": [12.0, 3.0, 1.0],
            "userCount": [4.0, 1.0, 1.0],
            "themes": [["PBVkxVD"], [], ["PBVkxVD"]],
        }
    )
    df.write_parquet(df_dir / "fields.parquet")


def _build_synthetic_bundle() -> tuple[dict, np.ndarray]:
    """Train a small synthetic bundle with all 6 ensembles and 4 HierarchicalEB tables."""
    rng = np.random.default_rng(7)
    n = 120
    d = 6
    X = rng.normal(size=(n, d))
    X[0, 1] = np.nan
    X[5, 3] = np.nan
    y_cls = (X[:, 0] + 0.5 * X[:, 2] > 0.0).astype(np.float64)
    y_reg = 0.4 + 0.2 * X[:, 0] - 0.1 * X[:, 1]
    y_reg = np.where(np.isfinite(y_reg), y_reg, 0.4)

    rows = {
        "region": ["USA" if i % 2 == 0 else "GLB" for i in range(n)],
        "ds_category": ["fundamental" if i % 3 == 0 else "model" for i in range(n)],
        "neutralization": ["SUBINDUSTRY" if i % 2 == 0 else "MARKET" for i in range(n)],
        "skeleton_family": ["group_rank" if i % 2 == 0 else "plain" for i in range(n)],
        "primary_dataset": ["fundamental6" if i % 2 == 0 else "model26" for i in range(n)],
    }

    eb_pass = prior_ranker.HierarchicalEB(prior_m=10.0).fit(rows, y_cls)
    eb_prod = prior_ranker.HierarchicalEB(prior_m=8.0).fit(rows, y_reg)
    eb_clust = prior_ranker.HierarchicalEB(prior_m=8.0).fit(rows, y_reg + 1.0)
    eb_cc = prior_ranker.HierarchicalEB(prior_m=5.0).fit(rows, y_reg + 1.2)

    m_pass = prior_ranker.BootstrapPhysicsEnsemble(
        task="classification", n_models=2, n_estimators=6, max_depth=3, min_leaf=5, n_bins=11, seed=11
    ).fit(X, y_cls)
    m_prod_pre = prior_ranker.BootstrapPhysicsEnsemble(
        task="regression", n_models=2, n_estimators=6, max_depth=3, min_leaf=5, n_bins=11, seed=21
    ).fit(X, y_reg)
    m_prod_post = prior_ranker.BootstrapPhysicsEnsemble(
        task="regression", n_models=2, n_estimators=6, max_depth=3, min_leaf=5, n_bins=11, seed=31
    ).fit(X, y_reg)
    m_clust_pre = prior_ranker.BootstrapPhysicsEnsemble(
        task="regression", n_models=2, n_estimators=6, max_depth=3, min_leaf=5, n_bins=11, seed=41
    ).fit(X, y_reg + 1.0)
    m_clust_post = prior_ranker.BootstrapPhysicsEnsemble(
        task="regression", n_models=2, n_estimators=6, max_depth=3, min_leaf=5, n_bins=11, seed=51
    ).fit(X, y_reg + 1.0)
    m_clust_cond = prior_ranker.BootstrapPhysicsEnsemble(
        task="regression", n_models=2, n_estimators=6, max_depth=3, min_leaf=5, n_bins=11, seed=61
    ).fit(X, y_reg + 1.2)

    bundle = {
        "version": 3,
        "built_at": "2026-12-21T00:00:00Z",
        "fnames_pre": [f"f{i}" for i in range(d)],
        "fnames_post": [f"f{i}" for i in range(d)],
        "eb_pass": eb_pass,
        "eb_prod": eb_prod,
        "eb_clust": eb_clust,
        "eb_clust_cond": eb_cc,
        "model_pass": m_pass,
        "model_prod_pre": m_prod_pre,
        "model_prod_post": m_prod_post,
        "model_clust_pre": m_clust_pre,
        "model_clust_post": m_clust_post,
        "model_clust_cond": m_clust_cond,
        "cell_rds": {("USA", "fundamental6", "group_rank"): {"n": 10, "passes": 3, "max_s": 2.1, "max_f": 1.4, "sum_s": 12.5}},
        "cell_rdsn": {("USA", "fundamental6", "group_rank", "SUBINDUSTRY"): {"n": 6, "passes": 2, "max_s": 2.1, "max_f": 1.4, "sum_s": 8.0}},
        "ds_region_counts": {("USA", "fundamental6"): {"n": 10, "passes": 3, "max_s": 2.1, "max_f": 1.4, "sum_s": 12.5}},
        "cv_metrics": {"pass": {"n": n, "auc": 0.81, "nan_check": math.nan}},
        "feature_importance": {
            "pass": [("f0", 0.6), ("f2", 0.4)],
            "prod_pre": [("f0", 0.7), ("f1", 0.3)],
        },
        "ingest_stats": {"unique_alpha_ids": n},
    }
    return bundle, X


def test_prior_ranker_has_no_pickle_import() -> None:
    """Verify tools/prior_ranker.py no longer imports pickle anywhere."""
    src = (REPO_ROOT / "tools" / "prior_ranker.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "pickle" not in imported
    assert not hasattr(prior_ranker, "_CompatUnpickler")


def test_malicious_pickles_never_executed_by_loaders(tmp_path: Path) -> None:
    """Malicious .pkl files at all 3 cache paths must never execute callables."""
    prior_ranker.clear_memory_caches()
    _seed_sample_metadata(tmp_path)

    canary_summary = tmp_path / "canary_summary"
    canary_index = tmp_path / "canary_index"
    canary_models = tmp_path / "canary_models"

    _write_canary_pickle(tmp_path / "cache" / "catalog_ds_summary.pkl", canary_summary)
    _write_canary_pickle(tmp_path / "cache" / "catalog_index_cache.pkl", canary_index)
    _write_canary_pickle(tmp_path / "cache" / "prior_models.pkl", canary_models)

    idx_full = prior_ranker.CatalogIndex.load(tmp_path)
    idx_fast = prior_ranker.CatalogIndex.load_fast(tmp_path)

    assert not canary_index.exists()
    assert not canary_summary.exists()
    assert (tmp_path / "cache" / "catalog_index_cache.json").is_file()
    assert (tmp_path / "cache" / "catalog_ds_summary.json").is_file()
    assert idx_full.lookup_dataset("fundamental6", "USA", "TOP3000", 1) is not None
    assert idx_fast.lookup_dataset("fundamental6", "USA", "TOP3000", 1) is not None

    with pytest.raises(FileNotFoundError, match="prior build"):
        prior_ranker._load_bundle(tmp_path)
    assert not canary_models.exists()


def test_cli_score_spec_with_malicious_pickles_creates_zero_canaries(tmp_path: Path) -> None:
    """End-to-end CLI proof: score-spec against malicious .pkl files executes zero callables."""
    canary_models = tmp_path / "canary_cli_models"
    canary_summary = tmp_path / "canary_cli_summary"
    canary_index = tmp_path / "canary_cli_index"

    _write_canary_pickle(tmp_path / "cache" / "prior_models.pkl", canary_models)
    _write_canary_pickle(tmp_path / "cache" / "catalog_ds_summary.pkl", canary_summary)
    _write_canary_pickle(tmp_path / "cache" / "catalog_index_cache.pkl", canary_index)

    empty_spec = tmp_path / "empty_spec.json"
    empty_spec.write_text('{"arms": []}', encoding="utf-8")

    for argv in (
        [
            sys.executable,
            str(REPO_ROOT / "research_cli.py"),
            "--no-daemon",
            "--research-dir",
            str(tmp_path),
            "prior",
            "score-spec",
            str(empty_spec),
        ],
        [
            sys.executable,
            str(REPO_ROOT / "research_cli.py"),
            "prior",
            "--research-dir",
            str(tmp_path),
            "score-spec",
            str(empty_spec),
        ],
    ):
        proc = subprocess.run(argv, capture_output=True, text=True, check=False)
        assert proc.returncode != 0
        assert not canary_models.exists()
        assert not canary_summary.exists()
        assert not canary_index.exists()


def test_crafted_object_array_npz_is_rejected_with_allow_pickle_false(tmp_path: Path) -> None:
    """A crafted .npz containing pickled object arrays must be rejected by allow_pickle=False."""
    prior_ranker.clear_memory_caches()
    bundle, _ = _build_synthetic_bundle()
    _, npz_path = prior_ranker._save_bundle(tmp_path, bundle)

    canary = tmp_path / "canary_npz"
    arr = np.empty(1, dtype=object)
    arr[0] = _InertCanary(str(canary))
    np.savez(npz_path, **{"model_pass__m0__edge_0": arr})

    prior_ranker.clear_memory_caches()
    with pytest.raises(ValueError, match="allow_pickle"):
        prior_ranker._load_bundle(tmp_path)
    assert not canary.exists()


def test_catalog_index_json_roundtrip_preserves_tuples_and_nonfinite_floats(tmp_path: Path) -> None:
    """CatalogIndex.load and load_fast round-trip tuple keys, NaN, and Inf losslessly."""
    _seed_sample_metadata(tmp_path)

    # First load builds from cache/metadata/ and writes JSON + SQLite caches
    idx_built = prior_ranker.CatalogIndex.load(tmp_path)
    # Inject inf / -inf / nan into a synthetic fast cache round-trip as well
    idx_built.ds_global["inf_test"] = {
        "id": "inf_test",
        "coverage": math.nan,
        "dateCoverage": math.inf,
        "valueScore": -math.inf,
    }
    meta_root = tmp_path / "cache" / "metadata"
    sig = (
        (meta_root / "datasets").stat().st_mtime_ns,
        (meta_root / "datafields").stat().st_mtime_ns,
    )
    prior_ranker.CatalogIndex._write_fast_caches(tmp_path, sig, idx_built)

    # Ensure strict JSON (no bare NaN/Infinity tokens)
    raw_text = (tmp_path / "cache" / "catalog_ds_summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_text
    assert "Infinity" not in raw_text

    # Reload via load_fast (reads catalog_ds_summary.json + catalog_fields.sqlite)
    idx_fast = prior_ranker.CatalogIndex.load_fast(tmp_path)
    assert idx_fast.ds_by_scope.keys() == idx_built.ds_by_scope.keys()
    assert idx_fast.ds_by_reg.keys() == idx_built.ds_by_reg.keys()
    assert idx_fast.ds_field_stats == idx_built.ds_field_stats

    inf_rec = idx_fast.ds_global["inf_test"]
    assert math.isnan(inf_rec["coverage"])
    assert math.isinf(inf_rec["dateCoverage"]) and inf_rec["dateCoverage"] > 0
    assert math.isinf(inf_rec["valueScore"]) and inf_rec["valueScore"] < 0

    fnd_rec = idx_fast.lookup_dataset("fundamental6", "USA", "TOP3000", 1)
    assert fnd_rec is not None
    assert math.isnan(fnd_rec["dateCoverage"])
    assert fnd_rec["coverage"] == pytest.approx(0.92)

    fld = idx_fast.lookup_field("fnd6_vec_metric", "USA", "TOP3000", 1)
    assert fld is not None
    assert fld["type"] == "VECTOR"
    assert math.isnan(fld["coverage"])

    # Reload full index from catalog_index_cache.json
    idx_cached = prior_ranker.CatalogIndex.load(tmp_path)
    assert idx_cached.field_by_scope.keys() == idx_built.field_by_scope.keys()
    assert idx_cached.field_by_reg.keys() == idx_built.field_by_reg.keys()
    assert math.isnan(idx_cached.field_by_scope[("USA", "TOP3000", 1, "fnd6_vec_metric")]["coverage"])


def test_model_bundle_json_npz_roundtrip_identical_predictions(tmp_path: Path) -> None:
    """Full model bundle round-trips via JSON + NPZ (allow_pickle=False) with identical predictions."""
    prior_ranker.clear_memory_caches()
    bundle, X = _build_synthetic_bundle()

    meta_path, npz_path = prior_ranker._save_bundle(tmp_path, bundle)
    assert meta_path.is_file()
    assert npz_path.is_file()
    assert not (tmp_path / "cache" / "prior_models.pkl").exists()

    # Verify strict JSON (no bare NaN/Infinity) and allow_pickle=False NPZ readability
    raw_json = meta_path.read_text(encoding="utf-8")
    assert "NaN" not in raw_json
    with np.load(npz_path, allow_pickle=False) as loaded_npz:
        assert len(loaded_npz.files) > 0

    prior_ranker.clear_memory_caches()
    restored = prior_ranker._load_bundle(tmp_path)

    assert restored["version"] == bundle["version"]
    assert restored["fnames_pre"] == bundle["fnames_pre"]
    assert restored["cell_rds"] == bundle["cell_rds"]
    assert restored["cell_rdsn"] == bundle["cell_rdsn"]
    assert restored["ds_region_counts"] == bundle["ds_region_counts"]
    assert restored["feature_importance"] == bundle["feature_importance"]
    assert math.isnan(restored["cv_metrics"]["pass"]["nan_check"])

    # Verify HierarchicalEB round-trip
    for ek in ("eb_pass", "eb_prod", "eb_clust", "eb_clust_cond"):
        orig_eb = bundle[ek]
        rest_eb = restored[ek]
        np.testing.assert_array_equal(
            rest_eb.transform_batch(["USA"], ["fundamental"], ["SUBINDUSTRY"], ["group_rank"], ["fundamental6"]),
            orig_eb.transform_batch(["USA"], ["fundamental"], ["SUBINDUSTRY"], ["group_rank"], ["fundamental6"]),
        )
        assert rest_eb.reg_ds_stats == orig_eb.reg_ds_stats

    # Verify all 6 ensemble models produce identical mean and std predictions
    for mk in (
        "model_pass",
        "model_prod_pre",
        "model_prod_post",
        "model_clust_pre",
        "model_clust_post",
        "model_clust_cond",
    ):
        m_orig, s_orig = bundle[mk].predict_with_std(X)
        m_rest, s_rest = restored[mk].predict_with_std(X)
        np.testing.assert_allclose(m_rest, m_orig, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s_rest, s_orig, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            restored[mk].feature_importances_, bundle[mk].feature_importances_, rtol=1e-12, atol=1e-12
        )


def test_protect_output_blocks_cache_model_and_catalog_files(tmp_path: Path) -> None:
    """protect_output must reject --save targeting any file inside cache/."""
    protected_targets = [
        tmp_path / "cache" / "prior_models.json",
        tmp_path / "cache" / "prior_models.npz",
        tmp_path / "cache" / "prior_models.pkl",
        tmp_path / "cache" / "catalog_ds_summary.json",
        tmp_path / "cache" / "catalog_index_cache.json",
        tmp_path / "cache" / "catalog_fields.sqlite",
        tmp_path / "cache" / "metadata" / "datasets" / "us.json",
    ]
    for target in protected_targets:
        args = argparse.Namespace(save=str(target), research_dir=str(tmp_path))
        with pytest.raises(cli_runtime.OutputConflict):
            cli_runtime.protect_output(args)

    safe_target = tmp_path / "reports" / "prior_scores.json"
    safe_args = argparse.Namespace(save=str(safe_target), research_dir=str(tmp_path))
    cli_runtime.protect_output(safe_args)


def test_cold_load_fast_writes_fast_caches_at_most_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold CatalogIndex.load_fast must invoke _write_fast_caches at most once."""
    _seed_sample_metadata(tmp_path)
    calls: list[tuple[int, int]] = []
    orig_write_fast = prior_ranker.CatalogIndex._write_fast_caches

    def _spy_write_fast(research_dir: Path, sig: tuple[int, int], idx: prior_ranker.CatalogIndex) -> None:
        calls.append(sig)
        orig_write_fast(research_dir, sig, idx)

    monkeypatch.setattr(prior_ranker.CatalogIndex, "_write_fast_caches", staticmethod(_spy_write_fast))

    # Cold start: neither catalog_index_cache.json nor fast caches exist yet
    idx_cold = prior_ranker.CatalogIndex.load_fast(tmp_path)
    assert len(calls) == 1
    assert (tmp_path / "cache" / "catalog_index_cache.json").is_file()
    assert (tmp_path / "cache" / "catalog_ds_summary.json").is_file()
    assert (tmp_path / "cache" / "catalog_fields.sqlite").is_file()
    assert idx_cold.lookup_field("fnd6_assets", "USA", "TOP3000", 1) is not None

    # Warm start: fast caches already match sig -> zero writes
    idx_warm = prior_ranker.CatalogIndex.load_fast(tmp_path)
    assert len(calls) == 1
    assert idx_warm.lookup_field("fnd6_assets", "USA", "TOP3000", 1) is not None

    # Missing SQLite while catalog_index_cache.json is warm -> writes fast caches once
    (tmp_path / "cache" / "catalog_fields.sqlite").unlink()
    idx_rebuilt_fast = prior_ranker.CatalogIndex.load_fast(tmp_path)
    assert len(calls) == 2
    assert (tmp_path / "cache" / "catalog_fields.sqlite").is_file()
    assert idx_rebuilt_fast.lookup_field("fnd6_assets", "USA", "TOP3000", 1) is not None


def test_deduplicated_catalog_json_rebuilds_priority_views_and_upgrades_v1(tmp_path: Path) -> None:
    """Catalog JSON omits duplicated views, preserves delay==1 / reg=='GLB' priorities, and upgrades v1."""
    ds_dir = tmp_path / "cache" / "metadata" / "datasets"
    df_dir = tmp_path / "cache" / "metadata" / "datafields"
    ds_dir.mkdir(parents=True, exist_ok=True)
    df_dir.mkdir(parents=True, exist_ok=True)

    ds_payload = {
        "payload": {
            "results": [
                {"id": "shared_ds", "name": "USA D0", "region": "USA", "universe": "TOP3000", "delay": 0, "coverage": 0.5},
                {"id": "shared_ds", "name": "USA D1", "region": "USA", "universe": "TOP3000", "delay": 1, "coverage": 0.8},
                {"id": "shared_ds", "name": "GLB D1", "region": "GLB", "universe": "MINVOL1M", "delay": 1, "coverage": 0.9},
            ]
        }
    }
    (ds_dir / "datasets.json").write_text(json.dumps(ds_payload), encoding="utf-8")

    df = pl.DataFrame(
        {
            "id": ["shared_fld", "shared_fld", "shared_fld"],
            "dataset": ["shared_ds", "shared_ds", "shared_ds"],
            "category": ["fundamental", "fundamental", "fundamental"],
            "region": ["USA", "USA", "GLB"],
            "universe": ["TOP3000", "TOP3000", "MINVOL1M"],
            "delay": [0, 1, 1],
            "type": ["MATRIX", "VECTOR", "MATRIX"],
            "coverage": [0.5, 0.8, 0.9],
            "dateCoverage": [0.5, 0.8, 0.9],
            "alphaCount": [1.0, 2.0, 3.0],
            "userCount": [1.0, 2.0, 3.0],
            "themes": [[], [], []],
        }
    )
    df.write_parquet(df_dir / "fields.parquet")

    # Seed a stale v1 catalog_index_cache.json to verify automatic rebuild to v2
    cache_json = tmp_path / "cache" / "catalog_index_cache.json"
    sig = [ds_dir.stat().st_mtime_ns, df_dir.stat().st_mtime_ns]
    cache_json.write_text(json.dumps({"format_version": 1, "sig": sig}), encoding="utf-8")

    idx_built = prior_ranker.CatalogIndex.load(tmp_path)
    raw_idx = json.loads(cache_json.read_text(encoding="utf-8"))
    assert raw_idx["format_version"] == prior_ranker._CATALOG_CACHE_FORMAT_VERSION
    for omitted in ("ds_by_reg", "ds_global", "field_by_reg", "field_global"):
        assert omitted not in raw_idx

    raw_summary = json.loads((tmp_path / "cache" / "catalog_ds_summary.json").read_text(encoding="utf-8"))
    assert raw_summary["format_version"] == prior_ranker._CATALOG_CACHE_FORMAT_VERSION
    assert "ds_by_reg" not in raw_summary
    assert "ds_global" not in raw_summary

    idx_reloaded = prior_ranker.CatalogIndex.load(tmp_path)
    # Priority rule: delay == 1 wins for *_by_reg, reg == "GLB" wins for *_global
    assert idx_reloaded.ds_by_reg[("USA", "shared_ds")]["name"] == "USA D1"
    assert idx_reloaded.ds_global["shared_ds"]["name"] == "GLB D1"
    assert idx_reloaded.field_by_reg[("USA", "shared_fld")]["type"] == "VECTOR"
    assert idx_reloaded.field_global["shared_fld"]["coverage"] == pytest.approx(0.9)
    assert idx_reloaded.lookup_dataset("shared_ds", "USA", "OTHER", 0)["name"] == "USA D1"
    assert idx_reloaded.lookup_dataset("shared_ds", "EUR", "OTHER", 0)["name"] == "GLB D1"
    assert idx_reloaded.lookup_field("shared_fld", "USA", "OTHER", 0)["type"] == "VECTOR"
    assert idx_reloaded.lookup_field("shared_fld", "EUR", "OTHER", 0)["coverage"] == pytest.approx(0.9)
    assert idx_reloaded.ds_by_reg == idx_built.ds_by_reg
    assert idx_reloaded.ds_global == idx_built.ds_global
    assert idx_reloaded.field_by_reg == idx_built.field_by_reg
    assert idx_reloaded.field_global == idx_built.field_global


def test_gbdt_bundle_omits_nested_trees_and_loads_compiled_arrays_directly(tmp_path: Path) -> None:
    """prior_models.json omits nested trees_ when saved with NPZ and matches predictions within 1e-12."""
    prior_ranker.clear_memory_caches()
    bundle, X = _build_synthetic_bundle()
    orig_preds = {
        mk: bundle[mk].predict_with_std(X) for mk in prior_ranker._MODEL_ENSEMBLE_KEYS
    }

    meta_path, _ = prior_ranker._save_bundle(tmp_path, bundle)
    raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert raw_meta["format_version"] == prior_ranker._MODEL_BUNDLE_FORMAT_VERSION
    for mk in prior_ranker._MODEL_ENSEMBLE_KEYS:
        for m_meta in raw_meta[mk]["models_"]:
            assert "trees_" not in m_meta
            assert "compiled_keys" in m_meta
            assert m_meta["compiled_len_"] > 0
            assert "compiled_depth_" in m_meta

    prior_ranker.clear_memory_caches()
    restored = prior_ranker._load_bundle(tmp_path)
    for mk in prior_ranker._MODEL_ENSEMBLE_KEYS:
        for m in restored[mk].models_:
            assert m.trees_ == []
            assert m._compiled_len_ > 0
        m_o, s_o = orig_preds[mk]
        m_r, s_r = restored[mk].predict_with_std(X)
        np.testing.assert_allclose(m_r, m_o, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s_r, s_o, rtol=1e-12, atol=1e-12)

    # Re-saving an already-loaded compiled bundle must also preserve predictions identically
    resave_dir = tmp_path / "resaved"
    prior_ranker._save_bundle(resave_dir, restored)
    prior_ranker.clear_memory_caches()
    restored2 = prior_ranker._load_bundle(resave_dir)
    for mk in prior_ranker._MODEL_ENSEMBLE_KEYS:
        m_o, s_o = orig_preds[mk]
        m_r2, s_r2 = restored2[mk].predict_with_std(X)
        np.testing.assert_allclose(m_r2, m_o, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s_r2, s_o, rtol=1e-12, atol=1e-12)


def test_load_bundle_supports_legacy_v1_trees_json_format(tmp_path: Path) -> None:
    """_load_bundle remains backward-compatible with legacy format_version 1 trees_ JSON bundles."""
    prior_ranker.clear_memory_caches()
    bundle, X = _build_synthetic_bundle()
    orig_preds = {
        mk: bundle[mk].predict_with_std(X) for mk in prior_ranker._MODEL_ENSEMBLE_KEYS
    }

    # Manually construct a legacy v1 JSON + NPZ bundle containing nested trees_ and edge_keys
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {
        "format_version": 1,
        "version": 3,
        "built_at": bundle["built_at"],
        "fnames_pre": bundle["fnames_pre"],
        "fnames_post": bundle["fnames_post"],
        "cell_rds": prior_ranker._encode_tuple_dict(bundle["cell_rds"]),
        "cell_rdsn": prior_ranker._encode_tuple_dict(bundle["cell_rdsn"]),
        "ds_region_counts": prior_ranker._encode_tuple_dict(bundle["ds_region_counts"]),
        "cv_metrics": bundle["cv_metrics"],
        "feature_importance": {
            k: [[fn, float(v)] for fn, v in pairs]
            for k, pairs in bundle["feature_importance"].items()
        },
        "ingest_stats": bundle["ingest_stats"],
    }
    for ek in prior_ranker._EB_KEYS:
        meta[ek] = bundle[ek].to_dict()
    for mk in prior_ranker._MODEL_ENSEMBLE_KEYS:
        ens = bundle[mk]
        models_meta = []
        for i, m in enumerate(ens.models_):
            md = m.to_dict(arrays=None)
            fi_key = f"{mk}__m{i}__fi"
            arrays[fi_key] = np.asarray(m.feature_importances_, dtype=np.float64)
            md["feature_importances_key"] = fi_key
            md.pop("feature_importances_", None)
            edge_keys = []
            for j, edge in enumerate(m.edges_):
                ek = f"{mk}__m{i}__edge_{j}"
                arrays[ek] = np.asarray(edge, dtype=np.float64)
                edge_keys.append(ek)
            md["edge_keys"] = edge_keys
            md.pop("edges_", None)
            models_meta.append(md)
        ens_fi_key = f"{mk}__fi"
        arrays[ens_fi_key] = np.asarray(ens.feature_importances_, dtype=np.float64)
        meta[mk] = {
            "task": ens.task,
            "n_models": ens.n_models,
            "kwargs": dict(ens.kwargs),
            "models_": models_meta,
            "feature_importances_key": ens_fi_key,
        }

    np.savez(cache_dir / "prior_models.npz", **arrays)
    prior_ranker._write_json_atomic(cache_dir / "prior_models.json", meta)

    prior_ranker.clear_memory_caches()
    loaded_v1 = prior_ranker._load_bundle(tmp_path)
    for mk in prior_ranker._MODEL_ENSEMBLE_KEYS:
        m_o, s_o = orig_preds[mk]
        m_l, s_l = loaded_v1[mk].predict_with_std(X)
        np.testing.assert_allclose(m_l, m_o, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s_l, s_o, rtol=1e-12, atol=1e-12)


def test_singular_dataset_loading_respects_scope_skip_and_setdefault_precedence(tmp_path: Path) -> None:
    """Singular dataset/*.json skips existing scopes, uses setdefault on reg/global, and parses new datasets."""
    ds_dir = tmp_path / "cache" / "metadata" / "datasets"
    sing_dir = tmp_path / "cache" / "metadata" / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    sing_dir.mkdir(parents=True, exist_ok=True)

    # Plural datasets.json seeds:
    # - fundamental6 at (USA, TOP3000, 1)
    # - shared_ds at (USA, TOP3000, 0) (delay=0, non-GLB)
    plural_payload = {
        "payload": {
            "results": [
                {
                    "id": "fundamental6",
                    "name": "Plural Fundamental 6",
                    "region": "usa",
                    "universe": "top3000",
                    "delay": 1,
                    "category": {"id": "Fundamental"},
                    "themes": [{"id": "PBVkxVD"}],
                    "valueScore": 3.0,
                },
                {
                    "id": "shared_ds",
                    "name": "Plural Shared USA D0",
                    "region": "USA",
                    "universe": "TOP3000",
                    "delay": 0,
                    "category": "model",
                    "coverage": 0.6,
                },
            ]
        }
    }
    (ds_dir / "datasets.json").write_text(json.dumps(plural_payload), encoding="utf-8")

    # 1) Same scope as existing plural fundamental6 -> must be skipped completely
    (sing_dir / "01_dup_scope.json").write_text(
        json.dumps(
            {
                "payload": {
                    "id": "fundamental6",
                    "name": "Singular Overwrite Attempt",
                    "region": "USA",
                    "universe": "TOP3000",
                    "delay": 1,
                    "valueScore": 99.0,
                }
            }
        ),
        encoding="utf-8",
    )

    # 2) Same region & id as shared_ds but delay=1 -> added to ds_by_scope,
    #    must NOT overwrite ds_by_reg[(USA, shared_ds)] or ds_global[shared_ds]
    (sing_dir / "02_same_reg_d1.json").write_text(
        json.dumps(
            {
                "payload": {
                    "id": "shared_ds",
                    "name": "Singular Shared USA D1",
                    "region": "USA",
                    "universe": "TOP3000",
                    "delay": 1,
                    "coverage": 0.95,
                }
            }
        ),
        encoding="utf-8",
    )

    # 3) Same id as shared_ds but GLB region -> added to ds_by_scope and ds_by_reg[(GLB, shared_ds)],
    #    must NOT overwrite ds_global[shared_ds] (singular uses setdefault, unlike plural)
    (sing_dir / "03_glb_setdefault.json").write_text(
        json.dumps(
            {
                "payload": {
                    "id": "shared_ds",
                    "name": "Singular Shared GLB D1",
                    "region": "glb",
                    "universe": "minvol1m",
                    "delay": 1,
                }
            }
        ),
        encoding="utf-8",
    )

    # 4) Brand-new singular-only dataset (unwrapped JSON, default delay/category/pyramidMultiplier, null coverage)
    (sing_dir / "04_new_unwrapped.json").write_text(
        json.dumps(
            {
                "id": "alt_only",
                "region": "eur",
                "universe": "top2500",
                "delay": None,
                "category": None,
                "underutilized": True,
                "themes": ["PBVkxVD", {"id": "other_theme"}],
                "alphaCount": 7,
                "userCount": 3,
                "fieldCount": 11,
                "coverage": None,
                "dateCoverage": 0.0,
            }
        ),
        encoding="utf-8",
    )

    idx = prior_ranker.CatalogIndex.load(tmp_path, force=True)

    # Duplicate scope was skipped
    fnd_rec = idx.ds_by_scope[("USA", "TOP3000", 1, "fundamental6")]
    assert fnd_rec["name"] == "Plural Fundamental 6"
    assert fnd_rec["valueScore"] == pytest.approx(3.0)

    # Singular new scopes were inserted, but setdefault preserved plural ds_by_reg and ds_global
    assert idx.ds_by_scope[("USA", "TOP3000", 1, "shared_ds")]["name"] == "Singular Shared USA D1"
    assert idx.ds_by_scope[("GLB", "MINVOL1M", 1, "shared_ds")]["name"] == "Singular Shared GLB D1"
    assert idx.ds_by_reg[("USA", "shared_ds")]["name"] == "Plural Shared USA D0"
    assert idx.ds_by_reg[("GLB", "shared_ds")]["name"] == "Singular Shared GLB D1"
    assert idx.ds_global["shared_ds"]["name"] == "Plural Shared USA D0"

    # Brand-new singular dataset normalized all 16 keys correctly
    alt_rec = idx.ds_by_scope[("EUR", "TOP2500", 1, "alt_only")]
    assert alt_rec["id"] == "alt_only"
    assert alt_rec["name"] == "alt_only"
    assert alt_rec["region"] == "EUR"
    assert alt_rec["universe"] == "TOP2500"
    assert alt_rec["delay"] == 1
    assert alt_rec["category"] == "unknown"
    assert alt_rec["underutilized"] is True
    assert alt_rec["pbvkxvd"] is True
    assert alt_rec["themes"] == ["PBVkxVD", "other_theme"]
    assert alt_rec["alphaCount"] == pytest.approx(7.0)
    assert alt_rec["userCount"] == pytest.approx(3.0)
    assert alt_rec["fieldCount"] == 11
    assert math.isnan(alt_rec["coverage"])
    assert alt_rec["dateCoverage"] == pytest.approx(0.0)
    assert alt_rec["pyramidMultiplier"] == pytest.approx(1.0)
    assert alt_rec["valueScore"] == pytest.approx(0.0)
    assert idx.ds_by_reg[("EUR", "alt_only")] == alt_rec
    assert idx.ds_global["alt_only"] == alt_rec


def test_decode_field_rows_into_both_sentinel_modes() -> None:
    """_decode_field_rows_into restores float sentinels when enabled and preserves index precedence in both modes."""
    nan_s = prior_ranker._NAN_SENTINEL
    pinf_s = prior_ranker._POS_INF_SENTINEL
    ninf_s = prior_ranker._NEG_INF_SENTINEL
    rows_with_sentinels = [
        ["USA", "TOP3000", 0, "f_shared", "ds1", "fundamental", "MATRIX", nan_s, pinf_s, ninf_s, 2.0, False],
        ["USA", "TOP3000", 1, "f_shared", "ds1", "fundamental", "VECTOR", 0.75, 0.85, 5.0, nan_s, True],
        ["GLB", "MINVOL1M", 1, "f_shared", "ds1", "fundamental", "MATRIX", 0.9, 0.95, 10.0, 4.0, True],
    ]
    idx_s = prior_ranker.CatalogIndex()
    prior_ranker.CatalogIndex._decode_field_rows_into(rows_with_sentinels, idx_s, has_sentinels=True)

    rec_d0 = idx_s.field_by_scope[("USA", "TOP3000", 0, "f_shared")]
    assert math.isnan(rec_d0["coverage"])
    assert math.isinf(rec_d0["dateCoverage"]) and rec_d0["dateCoverage"] > 0
    assert math.isinf(rec_d0["alphaCount"]) and rec_d0["alphaCount"] < 0
    assert rec_d0["userCount"] == pytest.approx(2.0)

    rec_d1 = idx_s.field_by_reg[("USA", "f_shared")]
    assert rec_d1["type"] == "VECTOR"
    assert math.isnan(rec_d1["userCount"])
    assert idx_s.field_global["f_shared"]["coverage"] == pytest.approx(0.9)

    rows_plain = [
        ["USA", "TOP3000", 0, "f_plain", "ds1", "model", "MATRIX", 0.4, 0.5, 1.0, 1.0, False],
        ["USA", "TOP3000", 1, "f_plain", "ds1", "model", "VECTOR", 0.8, 0.9, 3.0, 2.0, True],
        ["GLB", "MINVOL1M", 1, "f_plain", "ds1", "model", "MATRIX", 0.95, 0.99, 6.0, 3.0, False],
    ]
    idx_p = prior_ranker.CatalogIndex()
    prior_ranker.CatalogIndex._decode_field_rows_into(rows_plain, idx_p, has_sentinels=False)

    assert idx_p.field_by_reg[("USA", "f_plain")]["type"] == "VECTOR"
    assert idx_p.field_global["f_plain"]["coverage"] == pytest.approx(0.95)
    assert idx_p.field_by_scope[("USA", "TOP3000", 0, "f_plain")] == {
        "id": "f_plain",
        "dataset": "ds1",
        "category": "model",
        "type": "MATRIX",
        "coverage": 0.4,
        "dateCoverage": 0.5,
        "alphaCount": 1.0,
        "userCount": 1.0,
        "pbvkxvd": False,
    }


def test_fill_eb_cols_updates_slice_and_applies_fallback_defaults() -> None:
    """Shared _fill_eb_cols copies X_mat[sub_idx], fills 8 EB columns, and preserves None/empty fallback defaults."""
    fit_rows = {
        "region": ["USA", "GLB", "OTHER", "USA", "OTHER"],
        "ds_category": ["fundamental", "model", "unknown", "fundamental", "unknown"],
        "neutralization": ["SUBINDUSTRY", "MARKET", "OTHER", "SUBINDUSTRY", "OTHER"],
        "skeleton_family": ["group_rank", "plain", "plain", "group_rank", "plain"],
        "primary_dataset": ["fundamental6", "model26", "unknown", "fundamental6", "unknown"],
    }
    y = np.array([1.0, 0.0, 0.25, 1.0, 0.75], dtype=np.float64)
    eb = prior_ranker.HierarchicalEB(prior_m=4.0).fit(fit_rows, y)

    col_dict = {
        "region": ["usa", None, "", "glb"],
        "ds_category": ["FUNDAMENTAL", None, "", "Model"],
        "neutralization": ["subindustry", None, "", "market"],
        "skeleton_family": ["group_rank", None, "", "plain"],
        "primary_dataset": ["fundamental6", None, "", "model26"],
    }
    eb_start_col = 2
    X_mat = np.full((4, eb_start_col + 8 + 1), -7.5, dtype=np.float64)
    for r in range(4):
        X_mat[r, 0] = float(r + 10)
        X_mat[r, 1] = float(r + 20)
        X_mat[r, -1] = float(r + 30)
    X_orig = X_mat.copy()

    sub_idx = np.array([0, 1, 2], dtype=np.int64)
    out = prior_ranker._fill_eb_cols(X_mat, sub_idx, col_dict, eb, eb_start_col)

    # Original matrix is not mutated
    np.testing.assert_array_equal(X_mat, X_orig)
    assert out.shape == (3, X_mat.shape[1])

    # Non-EB columns are preserved
    np.testing.assert_array_equal(out[:, :eb_start_col], X_orig[sub_idx, :eb_start_col])
    np.testing.assert_array_equal(out[:, eb_start_col + 8 :], X_orig[sub_idx, eb_start_col + 8 :])

    # Independent closed-form oracle (global_mean = 3.0 / 5 = 0.6, prior_m = 4.0, rds_m = 6.0):
    # Row 0 (USA, fundamental, SUBINDUSTRY, group_rank, fundamental6): s=2.0, n=2 at every level.
    p_usa = (2.0 + 4.0 * 0.6) / 6.0  # 11/15
    p_usa_xds = (2.0 + 4.0 * p_usa) / 6.0  # 37/45
    p_usa_rds = (2.0 + 6.0 * p_usa_xds) / 8.0  # 13/15
    # Rows 1-2 (OTHER, unknown, OTHER, plain, unknown): s=1.0, n=2 (plain skel has s=1.0, n=3).
    p_oth = (1.0 + 4.0 * 0.6) / 6.0  # 17/30
    p_plain = (1.0 + 4.0 * 0.6) / 7.0  # 17/35
    p_oth_xds = (1.0 + 4.0 * p_oth) / 6.0  # 49/90
    p_oth_rds = (1.0 + 6.0 * p_oth_xds) / 8.0  # 8/15
    log1p_2 = float(np.log1p(2.0))
    closed_form = np.array(
        [
            [p_usa, p_usa, p_usa, p_usa, p_usa_xds, p_usa_rds, log1p_2, log1p_2],
            [p_oth, p_oth, p_oth, p_plain, p_oth_xds, p_oth_rds, log1p_2, log1p_2],
            [p_oth, p_oth, p_oth, p_plain, p_oth_xds, p_oth_rds, log1p_2, log1p_2],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(out[:, eb_start_col : eb_start_col + 8], closed_form, rtol=1e-12, atol=1e-12)


def test_vectorized_roc_auc_and_hierarchical_eb_edge_cases() -> None:
    """Vectorized roc_auc_score handles ties/single-class and Polars HierarchicalEB handles all-NaN targets."""
    # Exact tie handling across start, middle, and end runs
    y_true = np.array([0, 1, 0, 1, 1, 0], dtype=np.float64)
    y_score = np.array([0.2, 0.2, 0.5, 0.5, 0.9, 0.9], dtype=np.float64)
    # Ranks: 0.2->1.5 (0,1), 0.5->3.5 (0,1), 0.9->5.5 (1,0); pos sum = 10.5 => (10.5 - 6) / 9 = 0.5
    assert prior_ranker.roc_auc_score(y_true, y_score) == pytest.approx(0.5)
    assert prior_ranker.roc_auc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])) == pytest.approx(1.0)
    assert prior_ranker.roc_auc_score(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert np.isnan(prior_ranker.roc_auc_score(np.array([1, 1, 1]), np.array([0.1, 0.2, 0.3])))

    empty_eb = prior_ranker.HierarchicalEB(prior_m=5.0).fit(
        {"region": ["USA"], "ds_category": ["model"], "neutralization": ["MARKET"],
         "skeleton_family": ["plain"], "primary_dataset": ["model1"]},
        np.array([np.nan]),
    )
    assert empty_eb.global_mean == 0.0
    assert empty_eb.reg_stats == {}


def test_build_feature_matrix_polars_dict_parity_and_train_prior_models() -> None:
    """Polars-native build_feature_matrix matches dict path exactly and train_prior_models works end-to-end."""
    import polars as pl

    n = 60
    rng = np.random.default_rng(123)
    ac_vals = [-5.0, 0.0, 99.9, 100.0, 999.9, 1000.0, 4999.9, 5000.0, 19999.9, 20000.0, float("nan"), float("inf"), None]
    rows: dict[str, list] = {
        "alpha_id": [f"A{i}" for i in range(n)],
        "region": [None if i == 0 else ("" if i == 1 else ("UNKNOWN_REG" if i == 2 else prior_ranker.REGION_LIST[i % 4])) for i in range(n)],
        "universe": ["TOP3000"] * n,
        "neutralization": [None if i == 0 else ("" if i == 1 else prior_ranker.NEU_LIST[i % 5]) for i in range(n)],
        "decay": [None if i == 3 else float(i % 10) for i in range(n)],
        "truncation": [float("nan") if i == 4 else 0.08 for i in range(n)],
        "nan_handling": [None if i == 0 else ("on" if i % 2 == 0 else "OFF") for i in range(n)],
        "mode": [None if i == 1 else ("full" if i % 3 == 0 else "FAST") for i in range(n)],
        "sharpe": [float(rng.normal(1.7, 0.6)) for _ in range(n)],
        "fitness": [float(rng.normal(1.1, 0.4)) for _ in range(n)],
        "turnover_pct": [float(rng.uniform(4.0, 25.0)) for _ in range(n)],
        "margin_bps": [float(rng.uniform(5.0, 30.0)) for _ in range(n)],
        "local_prod_est": [float(rng.uniform(0.2, 0.8)) for _ in range(n)],
        "local_self_max": [float(rng.uniform(0.1, 0.7)) for _ in range(n)],
        "prod_corr": [float(rng.uniform(0.2, 0.8)) for _ in range(n)],
        "cluster_test": [float(rng.normal(1.6, 0.5)) for _ in range(n)],
        "skeleton_family": [None if i == 0 else ("" if i == 1 else f"sk{i % 4}") for i in range(n)],
        "primary_dataset": [None if i == 0 else ("" if i == 1 else f"ds{i % 5}") for i in range(n)],
        "ds_category": [None if i == 0 else ("" if i == 1 else ("MYSTERY" if i == 2 else prior_ranker.CAT_LIST[i % 5])) for i in range(n)],
        "ds_alpha_count": [ac_vals[i % len(ac_vals)] for i in range(n)],
        "ds_user_count": [None if i == 5 else float(i * 3) for i in range(n)],
        "ds_coverage": [0.85] * n,
        "ds_date_coverage": [0.95] * n,
        "ds_underutilized": [i % 2 for i in range(n)],
        "ds_pbvkxvd": [i % 3 == 0 for i in range(n)],
        "ds_pyramid_mult": [1.5] * n,
        "field_alpha_count_max": [float(i * 10) for i in range(n)],
        "field_coverage_min": [0.9] * n,
        "field_date_coverage_min": [0.9] * n,
        "field_has_vector": [i % 4 == 0 for i in range(n)],
        "n_ops": [5] * n, "n_charged_ops": [4] * n, "n_unique_ops": [3] * n,
        "n_fields": [2] * n, "n_total_fields_genius": [2] * n,
        "n_datasets": [1] * n, "is_single_dataset": [1] * n, "is_pp_eligible_struct": [1] * n,
        "has_group_rank": [1] * n, "has_group_zscore": [0] * n, "has_zscore": [0] * n,
        "has_rank": [1] * n, "has_signed_power": [0] * n, "has_surp": [0] * n,
        "has_ts_decay": [1] * n, "has_if_else": [0] * n, "has_vec_avg": [0] * n,
        "has_ts_backfill": [1] * n, "has_group_backfill": [0] * n, "has_group_mean": [0] * n,
        "has_winsorize": [0] * n, "has_ts_rank": [0] * n, "has_ts_zscore": [0] * n, "has_ts_delta": [0] * n,
    }
    # Ensure enough positive pass rows for Model 3b (sharpe >= 1.58 & fitness >= 1.0)
    for i in range(25):
        rows["sharpe"][i] = 2.0 + 0.05 * i
        rows["fitness"][i] = 1.4 + 0.02 * i

    df = pl.DataFrame(rows)
    y = np.array([1.0 if i < 25 else 0.0 for i in range(n)], dtype=np.float64)
    eb_dict = prior_ranker.HierarchicalEB(prior_m=8.0).fit(rows, y)
    eb_df = prior_ranker.HierarchicalEB(prior_m=8.0).fit(df, y)
    assert eb_dict.to_dict() == eb_df.to_dict()

    X_dict, fnames_d = prior_ranker.build_feature_matrix(rows, eb_dict, include_postsim=True)
    X_df, fnames_df = prior_ranker.build_feature_matrix(df, eb_df, include_postsim=True)
    assert fnames_d == fnames_df
    np.testing.assert_allclose(X_df, X_dict, rtol=1e-14, atol=1e-14, equal_nan=True)
    # Check alpha_count bucket boundaries explicitly
    expected_buckets = [-1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, -1.0, -1.0, -1.0]
    np.testing.assert_array_equal(X_df[: len(expected_buckets), 1], expected_buckets)

    # Empty input handling
    X_empty, _ = prior_ranker.build_feature_matrix(df.head(0), eb_df, include_postsim=False)
    assert X_empty.shape == (0, len(prior_ranker.BASE_PHYSICS_FEATURES))

    # Full training pipeline end-to-end
    bundle = prior_ranker.train_prior_models(df, verbose=False)
    assert bundle["version"] == 3
    assert bundle["cv_metrics"]["pass"]["n"] == n
    assert bundle["cell_rds"][("OTHER", "unknown", "plain")]["n"] == 2
    for key in prior_ranker._MODEL_ENSEMBLE_KEYS:
        assert key in bundle
    for key in prior_ranker._EB_KEYS:
        assert key in bundle


def test_ingest_all_history_reads_specs_and_root_ledgers_without_breadth_dir(tmp_path: Path) -> None:
    """Wave ledgers under specs/ and root must be ingested even when breadth-20261123 is absent."""
    specs_dir = tmp_path / "specs" / "wave1"
    specs_dir.mkdir(parents=True)
    (specs_dir / "wave1-ledger.jsonl").write_text(
        json.dumps({"id": "SPEC1", "expr": "rank(close)", "reg": "USA", "univ": "TOP3000", "S": 1.8, "F": 1.2}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "root-ledger.jsonl").write_text(
        json.dumps({"id": "ROOT1", "expr": "rank(volume)", "reg": "EUR", "univ": "TOP1200", "S": 1.6, "F": 1.1}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "superalpha-ledger.jsonl").write_text(
        json.dumps({"id": "SKIP_SA", "expr": "rank(open)", "reg": "USA"}) + "\n",
        encoding="utf-8",
    )
    df, stats = prior_ranker.ingest_all_history(tmp_path, verbose=False)
    assert stats["ledger_files"] == 2
    assert set(df["alpha_id"].to_list()) == {"SPEC1", "ROOT1"}


def test_numpy_hist_gbdt_sibling_subtraction_and_ensemble_shared_binning() -> None:
    """Optimized sibling-subtraction HistGBDT and shared-bin ensemble match exact reference math."""
    rng = np.random.default_rng(77)
    n, d = 400, 12
    X = rng.normal(size=(n, d))
    X[rng.random((n, d)) < 0.08] = np.nan
    y_reg = 0.8 * np.nan_to_num(X[:, 0]) - 0.6 * np.nan_to_num(X[:, 1]) + rng.normal(0, 0.3, n)
    y_cls = (y_reg > 0.0).astype(np.float64)
    weights = rng.uniform(0.5, 2.0, size=n)

    # 1. uint8 default vs int16 fallback (n_bins >= 255)
    m_cls = prior_ranker.NumpyHistGBDT(task="classification", n_estimators=15, max_depth=4, min_leaf=10, seed=7)
    Xb_u8 = m_cls._fit_bins(X)
    assert Xb_u8.dtype == np.uint8 and Xb_u8.flags.f_contiguous
    m_cls.fit(X, y_cls)
    p_cls = m_cls.predict(X)
    assert np.all((p_cls > 0.0) & (p_cls < 1.0))

    m_wide = prior_ranker.NumpyHistGBDT(task="regression", n_estimators=8, max_depth=3, n_bins=260, min_leaf=10, seed=7)
    Xb_i16 = m_wide._fit_bins(X)
    assert Xb_i16.dtype == np.int16 and Xb_i16.flags.f_contiguous
    m_wide.fit(X, y_reg, sample_weight=weights)
    assert np.all(np.isfinite(m_wide.predict(X)))

    # 2. Verify unit-weight fast path (sample_weight=None) matches explicit ones weights exactly
    m_unw = prior_ranker.NumpyHistGBDT(task="regression", n_estimators=15, max_depth=4, min_leaf=10, subsample=1.0, seed=11)
    m_one = prior_ranker.NumpyHistGBDT(task="regression", n_estimators=15, max_depth=4, min_leaf=10, subsample=1.0, seed=11)
    m_unw.fit(X, y_reg)
    m_one.fit(X, y_reg, sample_weight=np.ones(n, dtype=np.float64))
    np.testing.assert_allclose(m_unw.predict(X), m_one.predict(X), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(m_unw.feature_importances_, m_one.feature_importances_, rtol=1e-12, atol=1e-12)

    # 3. BootstrapPhysicsEnsemble shared binning matches per-model predictions exactly
    ens = prior_ranker.BootstrapPhysicsEnsemble(
        task="classification", n_models=3, n_estimators=12, max_depth=3, min_leaf=10, seed=42,
    ).fit(X, y_cls)
    mean_fast, std_fast = ens.predict_with_std(X)
    indiv = np.stack([m.predict(X) for m in ens.models_], axis=0)
    np.testing.assert_allclose(mean_fast, indiv.mean(axis=0), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(std_fast, indiv.std(axis=0), rtol=1e-14, atol=1e-14)


def test_native_c99_hist_gbdt_matches_pure_numpy_fallback_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Optional C99+OpenMP HistGBDT kernel must produce bit-identical bins and 1e-12 identical trees/predictions."""
    import _prior_models as pm

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(pm, "_NATIVE_CHECKED", False)
    monkeypatch.setattr(pm, "_NATIVE_LIB", None)
    lib = pm._load_native_gbdt()
    if lib is None:
        pytest.skip("gcc not available for native HistGBDT kernel test")

    rng = np.random.default_rng(2026)
    n, d = 600, 14
    X = rng.normal(size=(n, d))
    y_reg = 0.9 * X[:, 0] - 0.5 * X[:, 2] + rng.normal(0, 0.35, n)
    y_cls = (y_reg > 0.0).astype(np.float64)
    X[rng.random((n, d)) < 0.07] = np.nan
    X[0, 0] = np.inf
    X[1, 1] = -np.inf
    weights = rng.uniform(0.5, 2.0, size=n)

    for task, y, sw, sub in (
        ("classification", y_cls, None, 0.8),
        ("regression", y_reg, None, 1.0),
        ("regression", y_reg, weights, 0.8),
    ):
        m_native = pm.NumpyHistGBDT(task=task, n_estimators=20, max_depth=4, min_leaf=10, subsample=sub, seed=19)
        Xb_native = m_native._fit_bins(X)
        m_native.fit(X, y, sample_weight=sw)
        p_native = m_native.predict(X)

        monkeypatch.setattr(pm, "_load_native_gbdt", lambda: None)
        m_numpy = pm.NumpyHistGBDT(task=task, n_estimators=20, max_depth=4, min_leaf=10, subsample=sub, seed=19)
        Xb_numpy = m_numpy._fit_bins(X)
        m_numpy.fit(X, y, sample_weight=sw)
        p_numpy = m_numpy.predict(X)
        monkeypatch.undo()

        np.testing.assert_array_equal(Xb_native, Xb_numpy)
        np.testing.assert_allclose(p_native, p_numpy, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(m_native.feature_importances_, m_numpy.feature_importances_, rtol=1e-12, atol=1e-12)


def test_hierarchical_eb_transform_batch_and_transform_frame_parity() -> None:
    """HierarchicalEB.transform_batch and transform_frame produce identical outputs via _shrinkage_tables."""
    import polars as pl

    fit_df = pl.DataFrame({
        "region": ["USA", "USA", "EUR", "ASI", "USA", "EUR"],
        "ds_category": ["fundamental", "fundamental", "analyst", "pv", "analyst", "fundamental"],
        "neutralization": ["SUBINDUSTRY", "INDUSTRY", "MARKET", "SUBINDUSTRY", "SECTOR", "MARKET"],
        "skeleton_family": ["group_rank", "plain", "ts_rank", "group_rank", "plain", "ts_rank"],
        "primary_dataset": ["fundamental6", "fundamental6", "analyst4", "pv1", "analyst4", "fundamental2"],
    })
    y = np.array([1.0, 0.0, 1.0, 0.5, 0.25, 0.75], dtype=np.float64)
    eb = prior_ranker.HierarchicalEB(prior_m=12.0).fit(fit_df, y)

    query_cols = {
        "region": ["USA", "EUR", "CHN", "ASI", "USA"],
        "ds_category": ["fundamental", "analyst", "unknown", "pv", "fundamental"],
        "neutralization": ["SUBINDUSTRY", "MARKET", "OTHER", "INDUSTRY", "SECTOR"],
        "skeleton_family": ["group_rank", "ts_rank", "plain", "unseen_skel", "plain"],
        "primary_dataset": ["fundamental6", "analyst4", "unseen_ds", "pv1", "analyst4"],
    }
    query_df = pl.DataFrame(query_cols)
    batch_out = eb.transform_batch(
        query_cols["region"],
        query_cols["ds_category"],
        query_cols["neutralization"],
        query_cols["skeleton_family"],
        query_cols["primary_dataset"],
    )
    frame_out = eb.transform_frame(query_df)
    np.testing.assert_allclose(frame_out, batch_out, rtol=1e-12, atol=1e-12)

    # Empty input parity
    assert eb.transform_batch([], [], [], [], []).shape == (0, 8)
    assert eb.transform_frame(query_df.head(0)).shape == (0, 8)

    # Non-string keys in stats must be filtered by _shrinkage_tables(str_keys_only=True) for Polars replace_strict
    eb.reg_stats[None] = (1.0, 2)  # type: ignore[index]
    eb.xreg_ds_stats[123] = (0.5, 1)  # type: ignore[index]
    reg_all, _, _, _, xds_s_all, _ = eb._shrinkage_tables(str_keys_only=False)
    reg_str, _, _, _, xds_s_str, _ = eb._shrinkage_tables(str_keys_only=True)
    assert None in reg_all and None not in reg_str
    assert 123 in xds_s_all and 123 not in xds_s_str
    np.testing.assert_allclose(eb.transform_frame(query_df), batch_out, rtol=1e-12, atol=1e-12)


def test_train_prior_models_deterministic_parity() -> None:
    """train_prior_models produces bit-identical metrics, importances, EB tables, and ensemble predictions."""
    import polars as pl

    n = 80
    rng = np.random.default_rng(2026)
    rows: dict[str, list] = {
        "alpha_id": [f"A{i}" for i in range(n)],
        "region": [None if i == 0 else ("" if i == 1 else ("UNKNOWN_REG" if i == 2 else prior_ranker.REGION_LIST[i % 4])) for i in range(n)],
        "universe": ["TOP3000"] * n,
        "neutralization": [None if i == 0 else ("" if i == 1 else prior_ranker.NEU_LIST[i % 5]) for i in range(n)],
        "decay": [None if i == 3 else float(i % 10) for i in range(n)],
        "truncation": [float("nan") if i == 4 else 0.08 for i in range(n)],
        "nan_handling": [None if i == 0 else ("on" if i % 2 == 0 else "OFF") for i in range(n)],
        "mode": [None if i == 1 else ("full" if i % 3 == 0 else "FAST") for i in range(n)],
        "sharpe": [float(rng.normal(1.7, 0.6)) for _ in range(n)],
        "fitness": [float(rng.normal(1.1, 0.4)) for _ in range(n)],
        "turnover_pct": [float(rng.uniform(4.0, 25.0)) for _ in range(n)],
        "margin_bps": [float(rng.uniform(5.0, 30.0)) for _ in range(n)],
        "local_prod_est": [float(rng.uniform(0.2, 0.8)) for _ in range(n)],
        "local_self_max": [float(rng.uniform(0.1, 0.7)) for _ in range(n)],
        "prod_corr": [float(rng.uniform(0.2, 0.8)) for _ in range(n)],
        "cluster_test": [float(rng.normal(1.6, 0.5)) for _ in range(n)],
        "skeleton_family": [None if i == 0 else ("" if i == 1 else f"sk{i % 4}") for i in range(n)],
        "primary_dataset": [None if i == 0 else ("" if i == 1 else f"ds{i % 5}") for i in range(n)],
        "ds_category": [None if i == 0 else ("" if i == 1 else ("MYSTERY" if i == 2 else prior_ranker.CAT_LIST[i % 5])) for i in range(n)],
        "ds_alpha_count": [float(i * 150) for i in range(n)],
        "ds_user_count": [None if i == 5 else float(i * 3) for i in range(n)],
        "ds_coverage": [0.85] * n,
        "ds_date_coverage": [0.95] * n,
        "ds_underutilized": [i % 2 for i in range(n)],
        "ds_pbvkxvd": [i % 3 == 0 for i in range(n)],
        "ds_pyramid_mult": [1.5] * n,
        "field_alpha_count_max": [float(i * 10) for i in range(n)],
        "field_coverage_min": [0.9] * n,
        "field_date_coverage_min": [0.9] * n,
        "field_has_vector": [i % 4 == 0 for i in range(n)],
        "n_ops": [5] * n, "n_charged_ops": [4] * n, "n_unique_ops": [3] * n,
        "n_fields": [2] * n, "n_total_fields_genius": [2] * n,
        "n_datasets": [1] * n, "is_single_dataset": [1] * n, "is_pp_eligible_struct": [1] * n,
        "has_group_rank": [1] * n, "has_group_zscore": [0] * n, "has_zscore": [0] * n,
        "has_rank": [1] * n, "has_signed_power": [0] * n, "has_surp": [0] * n,
        "has_ts_decay": [1] * n, "has_if_else": [0] * n, "has_vec_avg": [0] * n,
        "has_ts_backfill": [1] * n, "has_group_backfill": [0] * n, "has_group_mean": [0] * n,
        "has_winsorize": [0] * n, "has_ts_rank": [0] * n, "has_ts_zscore": [0] * n, "has_ts_delta": [0] * n,
    }
    for i in range(30):
        rows["sharpe"][i] = 2.0 + 0.05 * i
        rows["fitness"][i] = 1.4 + 0.02 * i

    df = pl.DataFrame(rows)
    b1 = prior_ranker.train_prior_models(df, verbose=False)
    b2 = prior_ranker.train_prior_models(df, verbose=False)

    assert b1["cv_metrics"] == b2["cv_metrics"]
    assert b1["feature_importance"] == b2["feature_importance"]
    assert b1["cell_rds"] == b2["cell_rds"]
    assert b1["cell_rdsn"] == b2["cell_rdsn"]
    assert b1["ds_region_counts"] == b2["ds_region_counts"]
    for eb_key, expected_m in (
        ("eb_pass", 25.0),
        ("eb_prod", 10.0),
        ("eb_clust", 10.0),
        ("eb_clust_cond", 10.0),
    ):
        assert b1[eb_key].prior_m == expected_m
        assert b1[eb_key].to_dict() == b2[eb_key].to_dict()

    # Verify exact seeds and default n_bins preservation for Model 2
    assert b1["model_pass"].kwargs["seed"] == 42
    assert b1["model_pass"].kwargs["n_bins"] == 23
    assert b1["model_prod_pre"].kwargs["seed"] == 142
    assert "n_bins" not in b1["model_prod_pre"].kwargs
    assert b1["model_prod_post"].kwargs["seed"] == 242
    assert "n_bins" not in b1["model_prod_post"].kwargs
    assert b1["model_clust_pre"].kwargs["seed"] == 342
    assert b1["model_clust_pre"].kwargs["n_bins"] == 23
    assert b1["model_clust_post"].kwargs["seed"] == 442
    assert b1["model_clust_cond"].kwargs["seed"] == 542

    X_pre, _ = prior_ranker.build_feature_matrix(df, b1["eb_pass"], include_postsim=False)
    X_post, _ = prior_ranker.build_feature_matrix(df, b1["eb_prod"], include_postsim=True)
    for mkey in ("model_pass", "model_prod_pre", "model_clust_pre", "model_clust_cond"):
        m1, s1 = b1[mkey].predict_with_std(X_pre)
        m2, s2 = b2[mkey].predict_with_std(X_pre)
        np.testing.assert_allclose(m1, m2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s1, s2, rtol=1e-12, atol=1e-12)
    for mkey in ("model_prod_post", "model_clust_post"):
        m1, s1 = b1[mkey].predict_with_std(X_post)
        m2, s2 = b2[mkey].predict_with_std(X_post)
        np.testing.assert_allclose(m1, m2, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s1, s2, rtol=1e-12, atol=1e-12)


def _build_constructor_marker_so(tmp_path: Path, marker: Path) -> Path:
    import shutil
    import subprocess

    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not available for native cache hardening tests")
    src = tmp_path / "marker.c"
    so = tmp_path / "marker.so"
    src.write_text(
        '#include <stdio.h>\n'
        '__attribute__((constructor)) static void touch_marker(void) {\n'
        f'    FILE *f = fopen("{marker}", "w");\n'
        '    if (f) { fputs("loaded", f); fclose(f); }\n'
        '}\n',
        encoding="utf-8",
    )
    proc = subprocess.run([gcc, "-shared", "-fPIC", str(src), "-o", str(so)], capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    return so


def _reset_native_cache(monkeypatch: pytest.MonkeyPatch, rdir: Path) -> tuple[object, str]:
    import hashlib
    import _prior_models as pm

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(rdir))
    monkeypatch.delenv("WQ_DISABLE_NATIVE_GBDT", raising=False)
    monkeypatch.setattr(pm, "_NATIVE_CHECKED", False)
    monkeypatch.setattr(pm, "_NATIVE_LIB", None)
    monkeypatch.setattr(pm, "_NATIVE_FALLBACK_DIR", None)
    digest = hashlib.sha256(pm._NATIVE_C_SRC.read_bytes()).hexdigest()[:12]
    return pm, digest


def test_native_gbdt_builds_private_0700_dir_and_0600_so_and_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import stat

    if shutil.which("gcc") is None:
        pytest.skip("gcc not available")
    pm, digest = _reset_native_cache(monkeypatch, tmp_path)
    lib1 = pm._load_native_gbdt()
    assert lib1 is not None

    cache_dir = tmp_path / "cache" / "native"
    so_path = cache_dir / f"hist_gbdt_{digest}.so"
    assert (stat.S_IMODE(cache_dir.lstat().st_mode) & 0o077) == 0
    assert (stat.S_IMODE(so_path.lstat().st_mode) & 0o077) == 0

    # Reset in-memory cache and confirm cached reuse without invoking gcc again.
    monkeypatch.setattr(pm, "_NATIVE_CHECKED", False)
    monkeypatch.setattr(pm, "_NATIVE_LIB", None)
    monkeypatch.setattr(pm.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("recompiled")))
    lib2 = pm._load_native_gbdt()
    assert lib2 is not None


def test_native_gbdt_safely_upgrades_legacy_0755_cache_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing user-owned 0o755 cache dirs/libs must tighten to 0o700/0o600 without losing C99 acceleration."""
    import shutil
    import stat

    if shutil.which("gcc") is None:
        pytest.skip("gcc not available")
    pm, digest = _reset_native_cache(monkeypatch, tmp_path)
    assert pm._load_native_gbdt() is not None

    cache_dir = tmp_path / "cache" / "native"
    so_path = cache_dir / f"hist_gbdt_{digest}.so"
    os.chmod(cache_dir, 0o755)
    os.chmod(so_path, 0o755)

    monkeypatch.setattr(pm, "_NATIVE_CHECKED", False)
    monkeypatch.setattr(pm, "_NATIVE_LIB", None)
    lib = pm._load_native_gbdt()
    assert lib is not None
    assert (stat.S_IMODE(cache_dir.lstat().st_mode) & 0o077) == 0
    assert (stat.S_IMODE(so_path.lstat().st_mode) & 0o077) == 0


def test_native_gbdt_rejects_symlinked_so_and_symlinked_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rdir1 = tmp_path / "ws1"
    pm, digest = _reset_native_cache(monkeypatch, rdir1)
    marker = tmp_path / "ctor_hit.txt"
    marker_so = _build_constructor_marker_so(tmp_path, marker)
    os.chmod(marker_so, 0o600)

    cache_dir = rdir1 / "cache" / "native"
    cache_dir.mkdir(parents=True, mode=0o700)
    os.chmod(cache_dir, 0o700)
    (cache_dir / f"hist_gbdt_{digest}.so").symlink_to(marker_so)

    assert pm._load_native_gbdt() is None
    assert not marker.exists()
    assert "native GBDT cache rejected" in capsys.readouterr().err

    # Also reject symlinked cache/native directory.
    rdir2 = tmp_path / "ws2"
    pm, digest = _reset_native_cache(monkeypatch, rdir2)
    real_dir = tmp_path / "real_native"
    real_dir.mkdir(mode=0o700)
    os.chmod(real_dir, 0o700)
    shutil_target = real_dir / f"hist_gbdt_{digest}.so"
    shutil_target.write_bytes(marker_so.read_bytes())
    os.chmod(shutil_target, 0o600)
    (rdir2 / "cache").mkdir(parents=True)
    (rdir2 / "cache" / "native").symlink_to(real_dir)

    assert pm._load_native_gbdt() is None
    assert not marker.exists()
    assert "native GBDT cache rejected" in capsys.readouterr().err


@pytest.mark.parametrize("dir_mode", [0o777, 0o775, 0o770])
def test_native_gbdt_rejects_writable_cache_dir_modes_with_real_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dir_mode: int
) -> None:
    """Use a real 0o600 regular .so so only the group/world-writable directory mode triggers rejection."""
    rdir = tmp_path / f"ws_{oct(dir_mode)}"
    pm, digest = _reset_native_cache(monkeypatch, rdir)
    marker = tmp_path / f"hit_dir_{oct(dir_mode)}.txt"
    marker_so = _build_constructor_marker_so(tmp_path, marker)

    cache_dir = rdir / "cache" / "native"
    cache_dir.mkdir(parents=True)
    real_so = cache_dir / f"hist_gbdt_{digest}.so"
    real_so.write_bytes(marker_so.read_bytes())
    os.chmod(real_so, 0o600)
    os.chmod(cache_dir, dir_mode)

    assert pm._load_native_gbdt() is None
    assert not marker.exists()


@pytest.mark.parametrize("so_mode", [0o666, 0o660, 0o775])
def test_native_gbdt_rejects_writable_so_modes_in_private_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, so_mode: int
) -> None:
    rdir = tmp_path / f"ws_so_{oct(so_mode)}"
    pm, digest = _reset_native_cache(monkeypatch, rdir)
    marker = tmp_path / f"hit_so_{oct(so_mode)}.txt"
    marker_so = _build_constructor_marker_so(tmp_path, marker)

    cache_dir = rdir / "cache" / "native"
    cache_dir.mkdir(parents=True)
    os.chmod(cache_dir, 0o700)
    real_so = cache_dir / f"hist_gbdt_{digest}.so"
    real_so.write_bytes(marker_so.read_bytes())
    os.chmod(real_so, so_mode)

    assert pm._load_native_gbdt() is None
    assert not marker.exists()


def test_native_gbdt_rejects_non_owner_uid_on_dir_and_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pm, digest = _reset_native_cache(monkeypatch, tmp_path)
    marker = tmp_path / "hit_uid.txt"
    marker_so = _build_constructor_marker_so(tmp_path, marker)

    cache_dir = tmp_path / "cache" / "native"
    cache_dir.mkdir(parents=True)
    os.chmod(cache_dir, 0o700)
    real_so = cache_dir / f"hist_gbdt_{digest}.so"
    real_so.write_bytes(marker_so.read_bytes())
    os.chmod(real_so, 0o600)

    monkeypatch.setattr(pm._os, "getuid", lambda: os.getuid() + 1)
    assert pm._load_native_gbdt() is None
    assert not marker.exists()


def test_native_cache_dir_fallback_uses_private_mkdtemp_and_ignores_predictable_tmp_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import builtins
    import stat

    pm, _ = _reset_native_cache(monkeypatch, tmp_path / "unused")
    fake_tmp = tmp_path / "tmp_root"
    fake_tmp.mkdir()
    decoy = fake_tmp / f"wq_native_{os.getuid()}"
    decoy.symlink_to(tmp_path)
    monkeypatch.setenv("TMPDIR", str(fake_tmp))
    monkeypatch.setattr(pm.tempfile, "tempdir", str(fake_tmp))

    real_import = builtins.__import__

    def _block_research_paths(name, *args, **kwargs):
        if name == "research_paths":
            raise ImportError("blocked for fallback test")
        return real_import(name, *args, **kwargs)

    registered: list[tuple] = []
    monkeypatch.setattr(builtins, "__import__", _block_research_paths)
    monkeypatch.setattr(pm.atexit, "register", lambda fn, *a, **k: registered.append((fn, a, k)))

    fallback = pm._native_cache_dir()
    assert fallback != decoy
    assert fallback.parent == fake_tmp
    assert fallback.name.startswith("wq_native_")
    assert (stat.S_IMODE(fallback.lstat().st_mode) & 0o077) == 0
    assert any(a and a[0] == str(fallback) for _, a, _ in registered)


def test_load_native_gbdt_concurrent_callers_wait_instead_of_observing_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Double-checked locking must not publish _NATIVE_CHECKED=True before _NATIVE_LIB is ready."""
    import shutil
    import threading

    if shutil.which("gcc") is None:
        pytest.skip("gcc not available")
    pm, _ = _reset_native_cache(monkeypatch, tmp_path)

    compiling = threading.Event()
    release = threading.Event()
    real_run = pm.subprocess.run

    def _slow_run(*args, **kwargs):
        compiling.set()
        assert release.wait(timeout=5.0)
        return real_run(*args, **kwargs)

    monkeypatch.setattr(pm.subprocess, "run", _slow_run)

    import time

    results: list[object] = [None, None]
    t2_entered = threading.Event()

    def _run_t2() -> None:
        t2_entered.set()
        results[1] = pm._load_native_gbdt()

    t1 = threading.Thread(target=lambda: results.__setitem__(0, pm._load_native_gbdt()))
    t2 = threading.Thread(target=_run_t2)
    t1.start()
    assert compiling.wait(timeout=5.0)
    t2.start()
    assert t2_entered.wait(timeout=5.0)
    time.sleep(0.05)
    release.set()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    assert results[0] is not None
    assert results[1] is results[0]


def test_catalog_index_load_fast_cross_thread_lookup_and_bounded_lru(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CatalogIndex warmed on one thread must serve concurrent lookup_field calls across worker threads safely."""
    from concurrent.futures import ThreadPoolExecutor
    import _prior_catalog

    _seed_sample_metadata(tmp_path)
    monkeypatch.setattr(_prior_catalog, "_MAX_FIELD_LRU", 3)

    # First call builds fast caches; second call loads SQLite-only fast index on main thread.
    prior_ranker.CatalogIndex.load_fast(tmp_path).close()
    idx = prior_ranker.CatalogIndex.load_fast(tmp_path)
    assert not idx.field_by_scope
    assert idx._sqlite_conn is not None

    def _worker(tid: int) -> list[str]:
        found = []
        for i in range(25):
            rec = idx.lookup_field("fnd6_assets", "USA", "TOP3000", 1)
            assert rec is not None and rec["dataset"] == "fundamental6"
            # Also query distinct missing keys to exercise bounded LRU eviction under concurrency.
            assert idx.lookup_field(f"missing_{tid}_{i}", "USA", "TOP3000", 1) is None
            found.append(rec["id"])
        return found

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_worker, tid) for tid in range(4)]
            for fut in futs:
                assert len(fut.result(timeout=5.0)) == 25
        assert len(idx._field_lru) <= 3
    finally:
        idx.close()
        assert idx._sqlite_conn is None


def test_book_svd_engine_concurrent_memo_and_distinct_date_masks() -> None:
    """BookSVDEngine._svd_memo must distinguish identical-sum date masks and remain thread-safe and bounded."""
    from concurrent.futures import ThreadPoolExecutor
    import svd_orth_audit

    rng = np.random.default_rng(7)
    n_days = 260
    dates = [f"2023-{(i // 22) + 1:02d}-{(i % 22) + 1:02d}" for i in range(n_days)]
    book_ids = [f"B{j}" for j in range(5)]
    book_meta = {bid: {"region": "USA"} for bid in book_ids}
    series_map = {
        bid: {d: float(v) for d, v in zip(dates, rng.normal(0.0, 1.0, size=n_days))}
        for bid in book_ids
    }
    engine = svd_orth_audit.BookSVDEngine(book_ids, book_meta, series_map, min_book_days=60)

    # Construct two distinct 200-day subsets with identical (T=200, first=0, last=259, sum(idxs)):
    # A includes {200, 205}, B includes {201, 204}: both sum to 405, T=200, first=0, last=259.
    common_prefix = list(range(197))
    idxs_a = common_prefix + [200, 205, 259]
    idxs_b = common_prefix + [201, 204, 259]
    assert len(idxs_a) == len(idxs_b) == 200
    assert idxs_a[0] == idxs_b[0] == 0 and idxs_a[-1] == idxs_b[-1] == 259
    assert sum(idxs_a) == sum(idxs_b)

    cand_vals = rng.normal(0.0, 1.0, size=n_days)
    cand_a = {dates[i]: float(cand_vals[i]) for i in idxs_a}
    cand_b = {dates[i]: float(cand_vals[i]) for i in idxs_b}

    res_a = engine.audit_candidate("CAND_A", cand_a, min_overlap=100)
    res_b = engine.audit_candidate("CAND_B", cand_b, min_overlap=100)
    assert res_a["status"] == "OK" and res_b["status"] == "OK"
    assert len(engine._svd_memo) == 2

    # Concurrent stress across > _MAX_SVD_MEMO distinct masks verifies thread-safety and LRU bound.
    def _run_mask(offset: int) -> dict[str, object]:
        subset = common_prefix[:195] + [200 + offset, 259]
        series = {dates[i]: float(cand_vals[i]) for i in subset}
        return engine.audit_candidate(f"C_{offset}", series, min_overlap=100)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_mask, k) for k in range(45)]
        for fut in futs:
            assert fut.result(timeout=10.0)["status"] == "OK"

    assert len(engine._svd_memo) <= svd_orth_audit._MAX_SVD_MEMO


def test_r2_rmse_spearman_handles_empty_and_constant_ties() -> None:
    """r2_rmse_spearman must return NaN on empty arrays and constant predictions (never 1.0)."""
    import warnings
    import _prior_models as pm

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        empty = pm.r2_rmse_spearman(np.array([]), np.array([]))
        assert all(math.isnan(v) for v in empty.values())

        const_pred = pm.r2_rmse_spearman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([5.0, 5.0, 5.0, 5.0]))
        assert math.isnan(const_pred["spearman"])

        single = pm.r2_rmse_spearman(np.array([2.0]), np.array([2.0]))
        assert math.isnan(single["spearman"]) and single["rmse"] == 0.0

        # Perfect monotone ordering yields 1.0; reversed yields -1.0.
        mono = pm.r2_rmse_spearman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0, 40.0]))
        assert mono["spearman"] == pytest.approx(1.0)
        rev = pm.r2_rmse_spearman(np.array([1.0, 2.0, 3.0, 4.0]), np.array([40.0, 30.0, 20.0, 10.0]))
        assert rev["spearman"] == pytest.approx(-1.0)
    assert not caught


def test_prior_models_eb_normalization_small_n_and_nonfinite_targets() -> None:
    """HierarchicalEB, NumpyHistGBDT, BootstrapPhysicsEnsemble, and train_prior_models handle casing, NaNs, and n<=2."""
    import polars as pl
    import _prior_models as pm

    # 1. HierarchicalEB normalizes mixed-case region/neutralization/category consistently between fit and transform.
    eb = pm.HierarchicalEB(prior_m=2.0).fit(
        {
            "region": ["usa", "USA", "eur"],
            "ds_category": ["FUNDAMENTAL", "fundamental", "Sentiment"],
            "neutralization": ["subindustry", "SUBINDUSTRY", "market"],
            "skeleton_family": ["grk", "grk", "rk"],
            "primary_dataset": ["fnd6", "fnd6", "sent1"],
        },
        np.array([1.0, 1.0, 0.0]),
    )
    assert "USA" in eb.reg_stats and "usa" not in eb.reg_stats
    assert "fundamental" in eb.cat_stats and "FUNDAMENTAL" not in eb.cat_stats
    assert "SUBINDUSTRY" in eb.neu_stats and "subindustry" not in eb.neu_stats
    out_batch = eb.transform_batch(["USA"], ["fundamental"], ["SUBINDUSTRY"], ["grk"], ["fnd6"])
    assert out_batch[0, 0] > eb.global_mean

    # 2. NumpyHistGBDT and BootstrapPhysicsEnsemble handle empty/NaN targets and n_models=0 without crashing.
    X_small = np.array([[1.0, 2.0], [3.0, 4.0]])
    m_empty = pm.NumpyHistGBDT(task="regression", n_estimators=5).fit(np.empty((0, 2)), np.array([]))
    assert m_empty.trees_ == [] and m_empty.feature_importances_.shape == (2,)
    m_nan = pm.NumpyHistGBDT(task="regression", n_estimators=5).fit(X_small, np.array([math.nan, math.inf]))
    assert m_nan.trees_ == [] and np.all(np.isfinite(m_nan.predict(X_small)))
    ens_zero = pm.BootstrapPhysicsEnsemble(task="regression", n_models=0).fit(X_small, np.array([1.0, 2.0]))
    assert ens_zero.feature_importances_.shape == (2,)

    # 3. train_prior_models survives tiny datasets with NaN/Inf targets, empty prod/clust subsets, and lowercase labels.
    df = pl.DataFrame({
        "region": ["usa", "eur", "usa"],
        "universe": ["TOP3000", "TOP2500", "TOP3000"],
        "neutralization": ["subindustry", "market", "subindustry"],
        "decay": [4.0, 6.0, 4.0],
        "truncation": [0.08, 0.08, 0.08],
        "nan_handling": ["OFF", "OFF", "OFF"],
        "mode": ["FULL", "FULL", "FULL"],
        "n_ops": [3, 4, 3],
        "n_charged_ops": [3, 4, 3],
        "n_unique_ops": [3, 3, 3],
        "n_fields": [1, 2, 1],
        "n_total_fields_genius": [1, 2, 1],
        "skeleton_family": ["grk", "rk", "grk"],
        "has_group_rank": [1, 0, 1],
        "has_group_zscore": [0, 0, 0],
        "has_zscore": [0, 0, 0],
        "has_rank": [0, 1, 0],
        "has_signed_power": [0, 0, 0],
        "has_surp": [0, 0, 0],
        "has_ts_decay": [0, 0, 0],
        "has_if_else": [0, 0, 0],
        "has_vec_avg": [0, 0, 0],
        "has_ts_backfill": [0, 0, 0],
        "has_group_backfill": [0, 0, 0],
        "has_group_mean": [0, 0, 0],
        "has_winsorize": [0, 0, 0],
        "has_ts_rank": [0, 0, 0],
        "has_ts_zscore": [0, 0, 0],
        "has_ts_delta": [0, 0, 0],
        "is_pp_eligible_struct": [1, 1, 1],
        "primary_dataset": ["fnd6", "sent1", "fnd6"],
        "n_datasets": [1, 1, 1],
        "is_single_dataset": [1, 1, 1],
        "ds_category": ["FUNDAMENTAL", "Sentiment", "FUNDAMENTAL"],
        "ds_alpha_count": [100.0, 50.0, 100.0],
        "ds_user_count": [10.0, 5.0, 10.0],
        "ds_coverage": [0.9, 0.8, 0.9],
        "ds_date_coverage": [0.95, 0.9, 0.95],
        "ds_underutilized": [1, 1, 1],
        "ds_pbvkxvd": [0, 0, 0],
        "ds_pyramid_mult": [1.0, 1.0, 1.0],
        "field_alpha_count_max": [10.0, 5.0, 10.0],
        "field_coverage_min": [0.9, 0.8, 0.9],
        "field_date_coverage_min": [0.95, 0.9, 0.95],
        "field_has_vector": [0, 0, 0],
        "sharpe": [2.0, 0.5, float("nan")],
        "fitness": [1.5, 0.3, 2.0],
        "turnover_pct": [10.0, 15.0, 12.0],
        "margin_bps": [12.0, 8.0, 11.0],
        "te_sharpe": [1.8, 0.4, 1.2],
        "local_prod_est": [0.4, 0.5, 0.3],
        "local_self_max": [0.2, 0.3, 0.1],
        "prod_corr": [0.45, float("nan"), float("inf")],
        "cluster_test": [float("nan"), None, None],
    })
    bundle = pm.train_prior_models(df, verbose=False)
    assert ("USA", "fnd6", "grk") in bundle["cell_rds"]
    assert ("USA", "fnd6", "grk", "SUBINDUSTRY") in bundle["cell_rdsn"]
    assert bundle["cv_metrics"]["pass"]["n"] == 2
    assert bundle["cv_metrics"]["prod_pre"]["n"] == 1
    assert bundle["cv_metrics"]["clust_pre"]["n"] == 0
    assert bundle["cv_metrics"]["clust_cond"]["n"] == 0


def test_predict_ensemble_bundle_conditional_and_legacy_fallback() -> None:
    """_predict_ensemble_bundle fills EB cols per model and falls back cleanly when conditional cluster keys are absent."""
    fit_rows = {
        "region": ["USA", "GLB", "USA", "GLB"],
        "ds_category": ["fundamental", "model", "fundamental", "model"],
        "neutralization": ["SUBINDUSTRY", "COUNTRY", "SUBINDUSTRY", "COUNTRY"],
        "skeleton_family": ["grk+surp+dec", "grk+surp+vec", "grk+surp+dec", "grk+surp+vec"],
        "primary_dataset": ["fnd6", "mdl26", "fnd6", "mdl26"],
    }
    eb_pass = prior_ranker.HierarchicalEB(prior_m=4.0).fit(fit_rows, np.array([1.0, 0.0, 1.0, 0.0]))
    eb_prod = prior_ranker.HierarchicalEB(prior_m=4.0).fit(fit_rows, np.array([0.3, 0.7, 0.4, 0.6]))
    eb_clust = prior_ranker.HierarchicalEB(prior_m=4.0).fit(fit_rows, np.array([1.1, 1.9, 1.2, 1.8]))
    eb_clust_cond = prior_ranker.HierarchicalEB(prior_m=4.0).fit(fit_rows, np.array([2.1, 2.9, 2.2, 2.8]))

    rows = {
        "region": ["USA", "GLB"],
        "universe": ["TOP3000", "MINVOL1M"],
        "neutralization": ["SUBINDUSTRY", "COUNTRY"],
        "decay": [4.0, 8.0],
        "truncation": [0.08, 0.08],
        "nan_handling": ["OFF", "ON"],
        "mode": ["FULL", "FULL"],
        "n_ops": [4, 5],
        "n_charged_ops": [4, 5],
        "n_unique_ops": [3, 4],
        "n_fields": [1, 2],
        "n_total_fields_genius": [1, 3],
        "skeleton_family": ["grk+surp+dec", "grk+surp+vec"],
        "has_group_rank": [1, 1],
        "has_group_zscore": [0, 0],
        "has_zscore": [0, 0],
        "has_rank": [0, 0],
        "has_signed_power": [0, 0],
        "has_surp": [1, 1],
        "has_ts_decay": [1, 0],
        "has_if_else": [0, 0],
        "has_vec_avg": [0, 1],
        "has_ts_backfill": [1, 1],
        "has_group_backfill": [0, 0],
        "has_group_mean": [0, 0],
        "has_winsorize": [0, 0],
        "has_ts_rank": [0, 0],
        "has_ts_zscore": [0, 0],
        "has_ts_delta": [0, 0],
        "is_pp_eligible_struct": [1, 1],
        "primary_dataset": ["fnd6", "mdl26"],
        "n_datasets": [1, 1],
        "is_single_dataset": [1, 1],
        "ds_category": ["fundamental", "model"],
        "ds_alpha_count": [120.0, 5.0],
        "ds_user_count": [45.0, 2.0],
        "ds_coverage": [0.92, 0.85],
        "ds_date_coverage": [0.95, 0.85],
        "ds_underutilized": [1, 0],
        "ds_pbvkxvd": [1, 0],
        "ds_pyramid_mult": [1.5, 3.4],
        "field_alpha_count_max": [12.0, 1.0],
        "field_coverage_min": [0.95, 0.88],
        "field_date_coverage_min": [0.99, 0.85],
        "field_has_vector": [0, 1],
    }

    class _StubEnsemble:
        def __init__(self, offset: float) -> None:
            self.offset = offset
            self.last_X: np.ndarray | None = None

        def predict_with_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            self.last_X = X.copy()
            mean = np.nanmean(X[:, -8:], axis=1) + self.offset
            std = np.full(len(X), 0.1 + abs(self.offset) * 0.01, dtype=np.float64)
            return mean, std

    m_pass = _StubEnsemble(0.0)
    m_prod = _StubEnsemble(1.0)
    m_clust_pre = _StubEnsemble(2.0)
    m_clust_cond = _StubEnsemble(10.0)

    bundle_cond = {
        "eb_pass": eb_pass,
        "eb_prod": eb_prod,
        "eb_clust": eb_clust,
        "eb_clust_cond": eb_clust_cond,
        "model_pass": m_pass,
        "model_prod_pre": m_prod,
        "model_clust_pre": m_clust_pre,
        "model_clust_cond": m_clust_cond,
    }

    eb_start = len(prior_ranker.BASE_PHYSICS_FEATURES) - 8
    X_pass_exp, _ = prior_ranker.build_feature_matrix(rows, eb_pass, include_postsim=False)
    X_prod_exp = prior_ranker._fill_eb_cols(X_pass_exp, None, rows, eb_prod, eb_start)
    X_cl_cond_exp = prior_ranker._fill_eb_cols(X_pass_exp, None, rows, eb_clust_cond, eb_start)
    X_cl_pre_exp = prior_ranker._fill_eb_cols(X_pass_exp, None, rows, eb_clust, eb_start)

    out_cond = prior_ranker._predict_ensemble_bundle(rows, bundle_cond)
    assert m_pass.last_X is not None and m_prod.last_X is not None and m_clust_cond.last_X is not None
    assert m_clust_pre.last_X is None
    np.testing.assert_allclose(m_pass.last_X, X_pass_exp)
    np.testing.assert_allclose(m_prod.last_X, X_prod_exp)
    np.testing.assert_allclose(m_clust_cond.last_X, X_cl_cond_exp)
    np.testing.assert_allclose(out_cond[0], m_pass.predict_with_std(X_pass_exp)[0])
    np.testing.assert_allclose(out_cond[2], m_prod.predict_with_std(X_prod_exp)[0])
    np.testing.assert_allclose(out_cond[4], m_clust_cond.predict_with_std(X_cl_cond_exp)[0])

    # Legacy v1 bundle (conditional keys omitted or None) falls back to eb_clust and model_clust_pre
    for legacy_bundle in (
        {
            "eb_pass": eb_pass,
            "eb_prod": eb_prod,
            "eb_clust": eb_clust,
            "model_pass": m_pass,
            "model_prod_pre": m_prod,
            "model_clust_pre": m_clust_pre,
        },
        {
            "eb_pass": eb_pass,
            "eb_prod": eb_prod,
            "eb_clust": eb_clust,
            "eb_clust_cond": None,
            "model_pass": m_pass,
            "model_prod_pre": m_prod,
            "model_clust_pre": m_clust_pre,
            "model_clust_cond": None,
        },
    ):
        m_clust_pre.last_X = None
        out_legacy = prior_ranker._predict_ensemble_bundle(rows, legacy_bundle)
        assert m_clust_pre.last_X is not None
        np.testing.assert_allclose(m_clust_pre.last_X, X_cl_pre_exp)
        np.testing.assert_allclose(out_legacy[4], m_clust_pre.predict_with_std(X_cl_pre_exp)[0])
        assert not np.allclose(out_legacy[4], out_cond[4])


def test_catalog_index_get_ds_field_stats_populated_fallback_and_empty(tmp_path: Path) -> None:
    """CatalogIndex.get_ds_field_stats filters populated stats, falls back without mutating, and handles empty state."""
    _seed_sample_metadata(tmp_path)
    idx = prior_ranker.CatalogIndex.load(tmp_path)

    # 1. Populated ds_field_stats: scoped lookup returns plain dict for matching scope only
    usa_stats = idx.get_ds_field_stats("USA", "TOP3000", delay=1)
    assert type(usa_stats) is dict
    assert set(usa_stats.keys()) == {"fundamental6"}
    assert usa_stats["fundamental6"]["n_matrix"] == 1
    assert usa_stats["fundamental6"]["n_vector"] == 1
    assert usa_stats["fundamental6"]["max_cov"] == pytest.approx(0.95)
    assert usa_stats["fundamental6"]["min_ac"] == pytest.approx(3.0)
    assert idx.get_ds_field_stats("USA", "TOP3000", delay=0) == {}

    glb_stats = idx.get_ds_field_stats("GLB", "MINVOL1M", delay=1)
    assert type(glb_stats) is dict
    assert set(glb_stats.keys()) == {"model26"}
    assert glb_stats["model26"]["n_matrix"] == 1
    assert glb_stats["model26"]["n_vector"] == 0

    # 2. Fallback when ds_field_stats is empty: aggregates from field_by_scope without mutating cached instance
    idx_fallback = prior_ranker.CatalogIndex()
    idx_fallback.field_by_scope = dict(idx.field_by_scope)
    assert idx_fallback.ds_field_stats == {}

    fb_usa = idx_fallback.get_ds_field_stats("USA", "TOP3000", delay=1)
    assert type(fb_usa) is dict
    assert fb_usa == usa_stats
    assert fb_usa.get("missing_dataset") is None
    assert idx_fallback.ds_field_stats == {}

    # 3. Empty state: both ds_field_stats and field_by_scope empty
    idx_empty = prior_ranker.CatalogIndex()
    empty_stats = idx_empty.get_ds_field_stats("GLB", "MINVOL1M", delay=1)
    assert type(empty_stats) is dict
    assert empty_stats == {}
    assert idx_empty.ds_field_stats == {}


def test_prior_common_write_json_atomic_streams_via_cache_store(tmp_path: Path, monkeypatch) -> None:
    """_prior_common._write_json_atomic streams compact NaN-safe JSON via cache_store.atomic_write."""
    import cache_store
    import _prior_common

    calls: list[Path] = []
    real_atomic = cache_store.atomic_write

    def spy_atomic(path, mode=0o600, **kwargs):
        calls.append(Path(path))
        return real_atomic(path, mode=mode, **kwargs)

    monkeypatch.setattr(cache_store, "atomic_write", spy_atomic)

    target = tmp_path / "cache" / "sample.json"
    _prior_common._write_json_atomic(target, {"a": 1.0, "nan": float("nan")})
    assert calls == [target]
    raw = target.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert _prior_common._read_json_safe(target)["a"] == 1.0
    assert math.isnan(_prior_common._read_json_safe(target)["nan"])


def test_svd_orth_audit_write_text_atomic_delegates_and_suppresses_oserror(tmp_path: Path, monkeypatch) -> None:
    """svd_orth_audit._write_text_atomic delegates to cache_store and suppresses OSError."""
    import cache_store
    import svd_orth_audit

    calls: list[tuple[Path, str]] = []
    real_write = cache_store.write_text_atomic

    def spy_write(path, data, mode=0o600):
        calls.append((Path(path), data))
        return real_write(path, data, mode=mode)

    monkeypatch.setattr(cache_store, "write_text_atomic", spy_write)

    target = tmp_path / "cache" / "meta.json"
    svd_orth_audit._write_text_atomic(target, '{"ok":true}')
    assert calls == [(target, '{"ok":true}')]
    assert target.read_text(encoding="utf-8") == '{"ok":true}'

    monkeypatch.setattr(
        cache_store,
        "write_text_atomic",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("read-only cache")),
    )
    svd_orth_audit._write_text_atomic(target, '{"ignored":true}')
    assert target.read_text(encoding="utf-8") == '{"ok":true}'
