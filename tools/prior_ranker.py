#!/usr/bin/env python3
"""Offline Historical Alpha Mining, Low-Dim Physics Prior Ranker (UCB + 70/30), & Cross-Region Recommender.

Scans all local WorldQuant BRAIN simulation history under BRAIN_RESEARCH_DIR:
  - alpha-registry.jsonl (140k+ records)
  - specs/**/*ledger*.jsonl and other *ledger*.jsonl
  - specs/**/*check*.json and other live check JSONs
  - prod-anchors.json (live PROD_CORRELATION anchors)
  - metadata-log.jsonl & alpha-registry.jsonl.platform.json
  - cache/metadata/datasets/*.json & cache/metadata/datafields/*.parquet

Builds a deduplicated unified Parquet table (`cache/sim_history_unified.parquet`),
trains pure-NumPy low-dimensional platform-physics + Empirical Bayes ensemble models
(with 5-fold CV & feature importance) saved to `cache/prior_models.json` + `cache/prior_models.npz`, and provides:
  - `build`      : Build unified parquet, train 3 models (P_pass, PROD, CLUST), report CV + feature importance
  - `score-spec` : Score & rank wave spec arms using UCB + 70/30 Exploit/Explore (never hard-kills new libs)
  - `recommend`  : Cross-region transfer + UCB recommender for undeveloped GLB 3.3x-3.4x PBVkxVD single-datasets
  - `gems`       : Zero-cost historical treasure hunt for already-simulated unsubmitted GLB PBVkxVD + PP gems

100% offline. Zero HTTP calls. Zero simulations launched.
"""

from __future__ import annotations

try:
    from ._gm_common import (
        fast_loads as _fast_loads,
        safe_float as _safe_float,
        try_dispatch_tool as _try_dispatch_tool,
    )
except ImportError:
    from _gm_common import (
        fast_loads as _fast_loads,
        safe_float as _safe_float,
        try_dispatch_tool as _try_dispatch_tool,
    )

# Ultra-fast Unix-socket shortcut to the unified main CLI app daemon BEFORE importing numpy/polars
if __name__ == "__main__":
    _try_dispatch_tool("prior_ranker", __file__, timeout=30.0, skip_first_args=("build",))

import argparse
from collections import Counter, defaultdict
import json
import math
import os as _os
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import research_paths

try:
    from ._prior_catalog import (
        CatalogIndex as CatalogIndex,
        ingest_all_history as ingest_all_history,
    )
    from ._prior_common import (
        CAT_LIST as CAT_LIST,
        CLUSTER_FRIENDLY_NEU as CLUSTER_FRIENDLY_NEU,
        NEU_LIST as NEU_LIST,
        PV_DATASETS as PV_DATASETS,
        REGION_LIST as REGION_LIST,
        _CATALOG_CACHE_FORMAT_VERSION as _CATALOG_CACHE_FORMAT_VERSION,
        _EB_KEYS as _EB_KEYS,
        _MODEL_BUNDLE_FORMAT_VERSION as _MODEL_BUNDLE_FORMAT_VERSION,
        _MODEL_ENSEMBLE_KEYS as _MODEL_ENSEMBLE_KEYS,
        _NAN_SENTINEL as _NAN_SENTINEL,
        _NEG_INF_SENTINEL as _NEG_INF_SENTINEL,
        _POS_INF_SENTINEL as _POS_INF_SENTINEL,
        _decode_tuple_dict as _decode_tuple_dict,
        _encode_tuple_dict as _encode_tuple_dict,
        _read_json_safe as _read_json_safe,
        _write_json_atomic as _write_json_atomic,
        load_known_operators as load_known_operators,
        parse_fastexpr as parse_fastexpr,
    )
    from ._prior_models import (
        BASE_PHYSICS_FEATURES as BASE_PHYSICS_FEATURES,
        BootstrapPhysicsEnsemble as BootstrapPhysicsEnsemble,
        HierarchicalEB as HierarchicalEB,
        NumpyHistGBDT as NumpyHistGBDT,
        _fill_eb_cols as _fill_eb_cols,
        build_feature_matrix as build_feature_matrix,
        compute_gm_utility_and_ucb as compute_gm_utility_and_ucb,
        roc_auc_score as roc_auc_score,
        train_prior_models as train_prior_models,
    )
except ImportError:
    from _prior_catalog import (
        CatalogIndex as CatalogIndex,
        ingest_all_history as ingest_all_history,
    )
    from _prior_common import (
        CAT_LIST as CAT_LIST,
        CLUSTER_FRIENDLY_NEU as CLUSTER_FRIENDLY_NEU,
        NEU_LIST as NEU_LIST,
        PV_DATASETS as PV_DATASETS,
        REGION_LIST as REGION_LIST,
        _CATALOG_CACHE_FORMAT_VERSION as _CATALOG_CACHE_FORMAT_VERSION,
        _EB_KEYS as _EB_KEYS,
        _MODEL_BUNDLE_FORMAT_VERSION as _MODEL_BUNDLE_FORMAT_VERSION,
        _MODEL_ENSEMBLE_KEYS as _MODEL_ENSEMBLE_KEYS,
        _NAN_SENTINEL as _NAN_SENTINEL,
        _NEG_INF_SENTINEL as _NEG_INF_SENTINEL,
        _POS_INF_SENTINEL as _POS_INF_SENTINEL,
        _decode_tuple_dict as _decode_tuple_dict,
        _encode_tuple_dict as _encode_tuple_dict,
        _read_json_safe as _read_json_safe,
        _write_json_atomic as _write_json_atomic,
        load_known_operators as load_known_operators,
        parse_fastexpr as parse_fastexpr,
    )
    from _prior_models import (
        BASE_PHYSICS_FEATURES as BASE_PHYSICS_FEATURES,
        BootstrapPhysicsEnsemble as BootstrapPhysicsEnsemble,
        HierarchicalEB as HierarchicalEB,
        NumpyHistGBDT as NumpyHistGBDT,
        _fill_eb_cols as _fill_eb_cols,
        build_feature_matrix as build_feature_matrix,
        compute_gm_utility_and_ucb as compute_gm_utility_and_ucb,
        roc_auc_score as roc_auc_score,
        train_prior_models as train_prior_models,
    )


def cmd_build(args: argparse.Namespace) -> int:
    rdir = Path(research_paths.ensure_dir())
    parquet_path = rdir / "cache" / "sim_history_unified.parquet"

    if parquet_path.exists() and not args.force and args.reuse_parquet:
        print(f"[build] Reusing existing {parquet_path}")
        df = pl.read_parquet(parquet_path)
        ingest_stats = {"unique_alpha_ids": len(df), "reused": True}
    else:
        df, ingest_stats = ingest_all_history(rdir, verbose=True)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(parquet_path)
        print(f"[build] Saved unified history to {parquet_path} ({parquet_path.stat().st_size / 1e6:.2f} MB)")

    bundle = train_prior_models(df, verbose=True)
    bundle["ingest_stats"] = ingest_stats
    meta_path, npz_path = _save_bundle(rdir, bundle)
    total_mb = (meta_path.stat().st_size + npz_path.stat().st_size) / 1e6
    print(f"[build] Saved models to {meta_path} + {npz_path.name} ({total_mb:.2f} MB)")

    # Print rich summary
    print("\n=== UNIFIED HISTORY SUMMARY ===")
    print(f"Total unique alpha_ids : {len(df):,}")
    print(f"With Sharpe & Fitness  : {df.filter(pl.col('sharpe').is_not_null() & pl.col('fitness').is_not_null()).height:,}")
    print(f"Submitted / ACTIVE     : {df.filter(pl.col('is_submitted')).height:,}")
    print(f"With live PROD_CORR    : {df.filter(pl.col('prod_corr').is_not_null()).height:,}")
    print(f"With live SELF_CORR    : {df.filter(pl.col('self_corr').is_not_null()).height:,}")
    print(f"With live CLUSTER_TEST : {df.filter(pl.col('cluster_test').is_not_null()).height:,}")
    print(f"With local lPC proxy   : {df.filter(pl.col('local_prod_est').is_not_null()).height:,}")

    print("\nRegion distribution:")
    reg_df = df.group_by("region").agg(
        pl.len().alias("n"),
        (pl.col("sharpe") >= 1.58).and_(pl.col("fitness") >= 1.0).sum().alias("n_pass"),
        pl.col("prod_corr").is_not_null().sum().alias("n_prod"),
        pl.col("cluster_test").is_not_null().sum().alias("n_clust"),
    ).sort("n", descending=True)
    for row in reg_df.to_dicts():
        rate = row["n_pass"] / max(1, row["n"])
        print(f"  {row['region']:<8} n={row['n']:>7,} | pass={row['n_pass']:>6,} ({rate:>5.1%}) | prod={row['n_prod']:>4,} | clust={row['n_clust']:>4,}")

    print("\nTop Feature Importances (Platform Physics):")
    for mname in ("pass", "prod_pre", "prod_post", "clust_pre", "clust_cond", "clust_post"):
        if mname in bundle["feature_importance"]:
            top = bundle["feature_importance"][mname][:6]
            s = ", ".join(f"{k}={v:.3f}" for k, v in top)
            print(f"  {mname:<10}: {s}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: score-spec
# ---------------------------------------------------------------------------

_MEM_CACHE_LOCK = threading.RLock()
_MEM_CACHE: dict[Any, Any] = {}
_MAX_CACHED_WORKSPACES = 8


def _close_cached_value(val: Any) -> None:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], CatalogIndex):
        val[1].close()


def _evict_cache_if_needed() -> None:
    if len(_MEM_CACHE) > _MAX_CACHED_WORKSPACES * 6:
        for k in list(_MEM_CACHE.keys())[: len(_MEM_CACHE) - _MAX_CACHED_WORKSPACES * 4]:
            _close_cached_value(_MEM_CACHE.pop(k, None))


def clear_memory_caches() -> None:
    """Clear process-local cached model bundles, catalog indexes, and Parquet frames."""
    with _MEM_CACHE_LOCK:
        values = list(_MEM_CACHE.values())
        _MEM_CACHE.clear()
    for val in values:
        _close_cached_value(val)


def _file_sig(p: Path) -> tuple[int, int]:
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def _save_bundle(rdir: Path, bundle: dict[str, Any]) -> tuple[Path, Path]:
    """Persist a trained prior model bundle as strict UTF-8 JSON metadata plus an NPZ array archive."""
    cache_dir = rdir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "prior_models.json"
    npz_path = cache_dir / "prior_models.npz"

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {
        "format_version": _MODEL_BUNDLE_FORMAT_VERSION,
        "version": int(bundle.get("version", 3)),
        "built_at": str(bundle.get("built_at", "")),
        "fnames_pre": list(bundle.get("fnames_pre") or []),
        "fnames_post": list(bundle.get("fnames_post") or []),
        "cell_rds": _encode_tuple_dict(bundle.get("cell_rds") or {}),
        "cell_rdsn": _encode_tuple_dict(bundle.get("cell_rdsn") or {}),
        "ds_region_counts": _encode_tuple_dict(bundle.get("ds_region_counts") or {}),
        "cv_metrics": bundle.get("cv_metrics") or {},
        "feature_importance": {
            str(k): [[str(name), float(val)] for name, val in pairs]
            for k, pairs in (bundle.get("feature_importance") or {}).items()
        },
        "ingest_stats": bundle.get("ingest_stats") or {},
    }
    for ek in _EB_KEYS:
        eb = bundle.get(ek)
        meta[ek] = eb.to_dict() if eb is not None else None
    for mk in _MODEL_ENSEMBLE_KEYS:
        ens = bundle.get(mk)
        meta[mk] = ens.to_dict(arrays=arrays, prefix=mk) if ens is not None else None

    import tempfile

    fd, tmp_npz_name = tempfile.mkstemp(prefix=f".{npz_path.name}.", suffix=".npz", dir=str(cache_dir))
    _os.close(fd)
    tmp_npz = Path(tmp_npz_name)
    try:
        with open(tmp_npz, "wb") as fh:
            np.savez(fh, **arrays)
        tmp_npz.replace(npz_path)
    except Exception:
        tmp_npz.unlink(missing_ok=True)
        raise

    _write_json_atomic(meta_path, meta)
    return meta_path, npz_path


def _load_bundle(rdir: Path) -> dict[str, Any]:
    """Load the trained prior model bundle from safe JSON + NPZ (`allow_pickle=False`)."""
    rdir_key = str(rdir.resolve())
    cache_dir = rdir / "cache"
    meta_path = cache_dir / "prior_models.json"
    npz_path = cache_dir / "prior_models.npz"
    legacy_pkl = cache_dir / "prior_models.pkl"

    if not meta_path.is_file() or not npz_path.is_file():
        if legacy_pkl.is_file():
            raise FileNotFoundError(
                f"Legacy pickle model file {legacy_pkl} is no longer supported; "
                f"safe model bundle ({meta_path.name} + {npz_path.name}) not found. "
                "Run `prior build` (or `prior_ranker.py build`) to regenerate safe model files."
            )
        raise FileNotFoundError(
            f"Model file not found: {meta_path}. Run `prior build` (or `prior_ranker.py build`) first."
        )

    cache_key = ("bundle", rdir_key)
    sig = (rdir_key, _file_sig(meta_path), _file_sig(npz_path))
    with _MEM_CACHE_LOCK:
        hit = _MEM_CACHE.get(cache_key)
        if hit is not None and hit[0] == sig:
            return hit[1]

    meta = _read_json_safe(meta_path)
    if not isinstance(meta, dict) or meta.get("format_version") not in (1, _MODEL_BUNDLE_FORMAT_VERSION):
        raise ValueError(
            f"Unsupported model bundle metadata format in {meta_path}. "
            "Run `prior build` (or `prior_ranker.py build`) to regenerate."
        )

    with np.load(npz_path, allow_pickle=False) as arrays:
        bundle: dict[str, Any] = {
            "version": int(meta.get("version", 3)),
            "built_at": str(meta.get("built_at", "")),
            "fnames_pre": list(meta.get("fnames_pre") or []),
            "fnames_post": list(meta.get("fnames_post") or []),
            "cell_rds": _decode_tuple_dict(meta.get("cell_rds") or [], (str, str, str)),
            "cell_rdsn": _decode_tuple_dict(meta.get("cell_rdsn") or [], (str, str, str, str)),
            "ds_region_counts": _decode_tuple_dict(meta.get("ds_region_counts") or [], (str, str)),
            "cv_metrics": meta.get("cv_metrics") or {},
            "feature_importance": {
                str(k): [(str(pair[0]), float(pair[1])) for pair in pairs]
                for k, pairs in (meta.get("feature_importance") or {}).items()
            },
            "ingest_stats": meta.get("ingest_stats") or {},
        }
        for ek in _EB_KEYS:
            eb_data = meta.get(ek)
            bundle[ek] = HierarchicalEB.from_dict(eb_data) if eb_data is not None else None
        try:
            for mk in _MODEL_ENSEMBLE_KEYS:
                ens_data = meta.get(mk)
                bundle[mk] = BootstrapPhysicsEnsemble.from_dict(ens_data, arrays=arrays) if ens_data is not None else None
        except KeyError:
            # If the NPZ archive is missing expected keys, still validate all present entries
            # under allow_pickle=False so crafted object-array archives are rejected explicitly.
            for k in arrays.files:
                _ = arrays[k]
            raise

    for mk in _MODEL_ENSEMBLE_KEYS:
        ens = bundle.get(mk)
        if ens is not None and hasattr(ens, "models_"):
            for m in ens.models_:
                if hasattr(m, "_compile_trees"):
                    m._compile_trees()
    with _MEM_CACHE_LOCK:
        _MEM_CACHE[cache_key] = (sig, bundle)
        _evict_cache_if_needed()
    return bundle


def _load_catalog_fast_cached(rdir: Path) -> CatalogIndex:
    rdir_key = str(rdir.resolve())
    meta_root = rdir / "cache" / "metadata"
    sig = (rdir_key, _file_sig(meta_root / "datasets"), _file_sig(meta_root / "datafields"))
    cache_key = ("catalog_fast", rdir_key)
    with _MEM_CACHE_LOCK:
        hit = _MEM_CACHE.get(cache_key)
        if hit is not None and hit[0] == sig:
            return hit[1]
    cat = CatalogIndex.load_fast(rdir)
    old_val = None
    with _MEM_CACHE_LOCK:
        old_val = _MEM_CACHE.get(cache_key)
        _MEM_CACHE[cache_key] = (sig, cat)
        _evict_cache_if_needed()
    if old_val is not None and old_val[1] is not cat:
        _close_cached_value(old_val)
    return cat


def _load_known_ops_cached(rdir: Path) -> frozenset[str]:
    rdir_key = str(rdir.resolve())
    ops_dir = rdir / "cache" / "metadata" / "operators"
    sig = (rdir_key, _file_sig(ops_dir))
    cache_key = ("known_ops", rdir_key)
    with _MEM_CACHE_LOCK:
        hit = _MEM_CACHE.get(cache_key)
        if hit is not None and hit[0] == sig:
            return hit[1]
    ops = load_known_operators(rdir)
    with _MEM_CACHE_LOCK:
        _MEM_CACHE[cache_key] = (sig, ops)
        _evict_cache_if_needed()
    return ops


def _load_parquet_with_sig(rdir: Path) -> tuple[pl.DataFrame, tuple[Any, ...]]:
    rdir_key = str(rdir.resolve())
    pp = rdir / "cache" / "sim_history_unified.parquet"
    if not pp.is_file():
        raise FileNotFoundError(f"Unified parquet not found: {pp}. Run `prior_ranker.py build` first.")
    sig = (rdir_key, _file_sig(pp))
    cache_key = ("parquet_df", rdir_key)
    with _MEM_CACHE_LOCK:
        hit = _MEM_CACHE.get(cache_key)
        if hit is not None and hit[0] == sig:
            return hit[1], sig
    df = pl.read_parquet(pp)
    with _MEM_CACHE_LOCK:
        _MEM_CACHE[cache_key] = (sig, df)
        for stale_key in [
            k for k in _MEM_CACHE
            if isinstance(k, tuple) and len(k) >= 2 and k[0] == "rec_agg" and k[1] == rdir_key and k != ("rec_agg", rdir_key, sig)
        ]:
            _MEM_CACHE.pop(stale_key, None)
        _evict_cache_if_needed()
    return df, sig


def _load_parquet_cached(rdir: Path) -> pl.DataFrame:
    return _load_parquet_with_sig(rdir)[0]


def warm_memory_caches(rdir: Path) -> None:
    """Pre-load native GBDT kernel, model bundle, fast catalog, operators, and parquet."""
    try:
        from ._prior_models import _load_native_gbdt
    except ImportError:
        from _prior_models import _load_native_gbdt
    _load_native_gbdt()
    _load_bundle(rdir)
    _load_catalog_fast_cached(rdir)
    _load_known_ops_cached(rdir)
    _load_parquet_cached(rdir)


def cmd_score_spec(args: argparse.Namespace) -> int:
    """Score and rank wave spec arms offline using the trained physics prior ensemble."""
    rdir = Path(research_paths.ensure_dir())
    bundle = _load_bundle(rdir)
    known_ops = _load_known_ops_cached(rdir)
    catalog = _load_catalog_fast_cached(rdir)

    spec_path = research_paths.resolve_request_path(args.spec)
    doc = _fast_loads(spec_path.read_bytes())
    if isinstance(doc, list):
        arms = doc
        shared = {}
    elif isinstance(doc, dict):
        arms = doc.get("arms") or []
        shared = doc.get("settings") or {}
    else:
        raise ValueError("Unsupported spec JSON format")

    if not arms:
        print("No arms found in spec.")
        return 0

    rows_dict: dict[str, list[Any]] = defaultdict(list)
    arm_meta: list[dict[str, Any]] = []
    for idx, arm in enumerate(arms):
        sett = {**shared, **(arm.get("settings") or {})}
        expr = arm.get("expression") or arm.get("expr") or ""
        reg = str(sett.get("region") or arm.get("region") or arm.get("reg") or "GLB").upper()
        univ = str(sett.get("universe") or arm.get("universe") or arm.get("univ") or ("MINVOL1M" if reg == "GLB" else "TOP3000")).upper()
        delay = int(sett.get("delay") if sett.get("delay") is not None else 1)
        neu = str(sett.get("neutralization") or arm.get("neutralization") or arm.get("neu") or "SUBINDUSTRY").upper()
        dec = _safe_float(arm.get("decay") if "decay" in arm else (sett.get("decay") if "decay" in sett else arm.get("dec", 4)))
        trunc = _safe_float(sett.get("truncation") if "truncation" in sett else arm.get("trunc", 0.08))
        nan_h = str(sett.get("nanHandling") or arm.get("nanHandling") or "OFF").upper()
        mode = str(arm.get("mode") or "FULL").upper()
        label = str(arm.get("label") or arm.get("tag") or f"arm_{idx+1}")

        parsed = parse_fastexpr(expr, known_ops)
        cmeta = catalog.resolve_expression_meta(parsed["fields"], reg, univ, delay)
        is_pp = int(parsed["n_charged_ops"] <= 8 and 1 <= parsed["n_fields"] <= 3 and delay == 1)

        rec = {
            "region": reg, "universe": univ, "neutralization": neu, "decay": dec,
            "truncation": trunc, "nan_handling": nan_h, "mode": mode,
            "n_ops": parsed["n_ops"], "n_charged_ops": parsed["n_charged_ops"],
            "n_unique_ops": parsed["n_unique_ops"], "n_fields": parsed["n_fields"],
            "n_total_fields_genius": parsed["n_total_fields_genius"],
            "skeleton_family": parsed["skeleton_family"],
            "has_group_rank": parsed["has_group_rank"], "has_group_zscore": parsed["has_group_zscore"],
            "has_zscore": parsed["has_zscore"], "has_rank": parsed["has_rank"],
            "has_signed_power": parsed["has_signed_power"], "has_surp": parsed["has_surp"],
            "has_ts_decay": parsed["has_ts_decay"], "has_if_else": parsed["has_if_else"],
            "has_vec_avg": parsed["has_vec_avg"], "has_ts_backfill": parsed["has_ts_backfill"],
            "has_group_backfill": parsed["has_group_backfill"], "has_group_mean": parsed["has_group_mean"],
            "has_winsorize": parsed["has_winsorize"], "has_ts_rank": parsed["has_ts_rank"],
            "has_ts_zscore": parsed["has_ts_zscore"], "has_ts_delta": parsed["has_ts_delta"],
            "is_pp_eligible_struct": is_pp,
            **cmeta,
        }
        for k, v in rec.items():
            rows_dict[k].append(v)
        arm_meta.append({"label": label, "expr": expr, **rec})

    eb_start_col = len(BASE_PHYSICS_FEATURES) - 8
    X_pass, _ = build_feature_matrix(rows_dict, bundle["eb_pass"], include_postsim=False)
    X_prod = _fill_eb_cols(X_pass, None, rows_dict, bundle["eb_prod"], eb_start_col)
    eb_cl = bundle.get("eb_clust_cond") or bundle["eb_clust"]
    m_cl = bundle.get("model_clust_cond") or bundle["model_clust_pre"]
    X_clust = _fill_eb_cols(X_pass, None, rows_dict, eb_cl, eb_start_col)

    p_pass_m, p_pass_s = bundle["model_pass"].predict_with_std(X_pass)
    p_prod_m, p_prod_s = bundle["model_prod_pre"].predict_with_std(X_prod)
    p_clust_m, p_clust_s = m_cl.predict_with_std(X_clust)

    scored = []
    for i, m in enumerate(arm_meta):
        key_rds = (m["region"], m["primary_dataset"], m["skeleton_family"])
        key_rdsn = (m["region"], m["primary_dataset"], m["skeleton_family"], m["neutralization"])
        st_rds = bundle["cell_rds"].get(key_rds)
        st_rdsn = bundle["cell_rdsn"].get(key_rdsn)
        cell_n = int(st_rds["n"]) if st_rds else 0

        u = compute_gm_utility_and_ucb(
            float(p_pass_m[i]), float(p_pass_s[i]),
            float(p_prod_m[i]), float(p_prod_s[i]),
            float(p_clust_m[i]), float(p_clust_s[i]),
            m["region"], m["is_single_dataset"], m["ds_underutilized"],
            m["ds_pbvkxvd"], m["ds_pyramid_mult"], m["is_pp_eligible_struct"],
            cell_n, st_rdsn, beta=args.beta,
        )
        scored.append({
            "label": m["label"],
            "region": m["region"],
            "dataset": m["primary_dataset"],
            "neu": m["neutralization"],
            "skel": m["skeleton_family"],
            "ops_c": m["n_charged_ops"],
            "n_f": m["n_fields"],
            "pp_ok": bool(m["is_pp_eligible_struct"] and m["ds_underutilized"]),
            "cell_n": cell_n,
            "p_pass": round(float(p_pass_m[i]), 4),
            "pred_prod": round(float(p_prod_m[i]), 4),
            "pred_clust": round(float(p_clust_m[i]), 3),
            "gm_utility": u["pred_mean"],
            "uncertainty": u["uncertainty"],
            "ucb_score": u["ucb_score"],
            "mult_eff": u["mult_eff"],
            "action_tag": u["action_tag"],
        })

    # 70/30 Exploit/Explore ranking: sort primarily by ucb_score, tag top Exploit & Explore slots
    scored.sort(key=lambda r: r["ucb_score"], reverse=True)
    n_tot = len(scored)
    n_explore_quota = max(1, int(round(0.30 * n_tot)))
    n_exploit_quota = n_tot - n_explore_quota

    if args.json:
        print(json.dumps({
            "spec": str(spec_path), "beta": args.beta, "n_arms": n_tot,
            "quota_70_30": {"exploit": n_exploit_quota, "explore": n_explore_quota},
            "arms": scored[:args.top] if args.top else scored,
        }, ensure_ascii=False, indent=2))
        return 0

    tag_counts = Counter(r["action_tag"] for r in scored)
    print(f"Spec: {spec_path.name} | arms={n_tot} | beta={args.beta:.2f} | "
          f"70/30 target={n_exploit_quota}/{n_explore_quota} | tags={dict(tag_counts)}")
    print(f"{'Rank':>4} {'Label':<32} {'DS':<20} {'Neu':<10} {'Op/F':>5} {'n':>4} "
          f"{'P_pass':>6} {'PROD':>6} {'CLUST':>5} {'Mean':>6} {'Unc':>6} {'UCB':>6} {'Tag'}")
    print("-" * 135)
    show = scored[:args.top] if args.top else scored
    for rank, r in enumerate(show, 1):
        print(f"{rank:>4} {r['label'][:32]:<32} {r['dataset'][:20]:<20} {r['neu'][:10]:<10} "
              f"{r['ops_c']:>2}/{r['n_f']:<2} {r['cell_n']:>4} "
              f"{r['p_pass']:>6.3f} {r['pred_prod']:>6.3f} {r['pred_clust']:>5.2f} "
              f"{r['gm_utility']:>6.3f} {r['uncertainty']:>6.3f} {r['ucb_score']:>6.3f} {r['action_tag']}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: recommend (Cross-Region Transfer + UCB for GLB 3.3x-3.4x PBVkxVD)
# ---------------------------------------------------------------------------

def cmd_recommend(args: argparse.Namespace) -> int:
    """Recommend underexplored high-utility single-datasets using cross-region evidence and UCB."""
    rdir = Path(research_paths.ensure_dir())
    bundle = _load_bundle(rdir)
    df, parquet_sig = _load_parquet_with_sig(rdir)
    catalog = _load_catalog_fast_cached(rdir)

    target_reg = args.region.upper()
    target_univ = (args.universe or ("MINVOL1M" if target_reg == "GLB" else "TOP3000")).upper()
    exclude_ds = set(x.strip() for x in (args.exclude_datasets or "").split(",") if x.strip())

    # 1. Candidate datasets from catalog in target (region, universe, delay=1)
    cand_ds: list[dict[str, Any]] = []
    for (reg, univ, delay, did), meta in catalog.ds_by_scope.items():
        if reg != target_reg or univ != target_univ or delay != 1:
            continue
        if did in exclude_ds or did in PV_DATASETS:
            continue
        if args.pbvkxvd and not meta["pbvkxvd"]:
            continue
        if args.pp and not meta["underutilized"]:
            continue
        dcov = meta["dateCoverage"]
        if math.isfinite(dcov) and dcov < args.min_date_cov:
            continue
        cov = meta["coverage"]
        if math.isfinite(cov) and cov < args.min_cov:
            continue
        cand_ds.append(meta)

    # 2. Aggregate historical performance per dataset (cached per (rdir, parquet_sig, target_reg))
    rdir_key = str(rdir.resolve())
    rec_cache_key = ("rec_agg", rdir_key, parquet_sig)
    with _MEM_CACHE_LOCK:
        rec_cache = _MEM_CACHE.get(rec_cache_key)
        rec_hit = rec_cache.get(target_reg) if isinstance(rec_cache, dict) else None
    if rec_hit is not None:
        xreg_map, best_xskel, treg_map = rec_hit
    else:
        valid_df = df.filter(pl.col("sharpe").is_not_null() & pl.col("fitness").is_not_null() & (pl.col("is_single_dataset") == 1))

        xreg_df = (
            valid_df.filter(pl.col("region") != target_reg)
            .group_by("primary_dataset")
            .agg(
                pl.len().alias("x_n"),
                ((pl.col("sharpe") >= 1.58) & (pl.col("fitness") >= 1.0)).sum().alias("x_pass"),
                ((pl.col("sharpe") >= 1.8) & (pl.col("fitness") >= 1.5)).sum().alias("x_strong"),
                pl.col("sharpe").max().alias("x_max_s"),
                pl.col("fitness").max().alias("x_max_f"),
                pl.col("prod_corr").mean().alias("x_mean_prod"),
                pl.col("local_prod_est").mean().alias("x_mean_lpc"),
                pl.col("region").unique().sort().str.join(",").alias("x_regions"),
            )
        )
        xreg_map = {r["primary_dataset"]: r for r in xreg_df.to_dicts()}

        xskel_df = (
            valid_df.filter((pl.col("region") != target_reg) & (pl.col("sharpe") >= 1.58) & (pl.col("fitness") >= 1.0))
            .group_by(["primary_dataset", "skeleton_family"])
            .agg(pl.len().alias("cnt"), pl.col("fitness").max().alias("max_f"), pl.col("sharpe").max().alias("max_s"))
            .sort(["primary_dataset", "cnt", "max_f"], descending=[False, True, True])
        )
        best_xskel: dict[str, dict[str, Any]] = {}
        for r in xskel_df.to_dicts():
            best_xskel.setdefault(r["primary_dataset"], r)

        treg_df = (
            valid_df.filter(pl.col("region") == target_reg)
            .group_by("primary_dataset")
            .agg(
                pl.len().alias("t_n"),
                ((pl.col("sharpe") >= 1.58) & (pl.col("fitness") >= 1.0)).sum().alias("t_pass"),
                pl.col("sharpe").max().alias("t_max_s"),
                pl.col("fitness").max().alias("t_max_f"),
                pl.col("is_submitted").sum().alias("t_sub"),
                pl.col("neutralization").is_in(["COUNTRY", "MARKET"]).sum().alias("t_n_cm_neu"),
                pl.col("cluster_test").max().alias("t_max_clust"),
                pl.col("prod_corr").min().alias("t_min_prod"),
                pl.col("local_prod_est").median().alias("t_med_lpc"),
            )
        )
        treg_map = {r["primary_dataset"]: r for r in treg_df.to_dicts()}
        with _MEM_CACHE_LOCK:
            cur_pq = _MEM_CACHE.get(("parquet_df", rdir_key))
            if cur_pq is not None and cur_pq[0] == parquet_sig:
                rec_cache = _MEM_CACHE.setdefault(rec_cache_key, {})
                rec_cache[target_reg] = (xreg_map, best_xskel, treg_map)
                _evict_cache_if_needed()

    # Pre-aggregated MATRIX/VECTOR field stats in target scope (~0.0001s from catalog_ds_summary.json)
    ds_field_stats: dict[str, dict[str, Any]] = {}
    if catalog.ds_field_stats:
        for (reg, univ, delay, did), st in catalog.ds_field_stats.items():
            if reg == target_reg and univ == target_univ and delay == 1:
                ds_field_stats[did] = st
    else:
        ds_field_stats = defaultdict(lambda: {"n_matrix": 0, "n_vector": 0, "max_cov": 0.0, "min_ac": 1e9})
        for (reg, univ, delay, _), fm in catalog.field_by_scope.items():
            if reg == target_reg and univ == target_univ and delay == 1:
                did = fm.get("dataset") or ""
                if not did:
                    continue
                st = ds_field_stats[did]
                if fm.get("type") == "MATRIX":
                    st["n_matrix"] += 1
                elif fm.get("type") == "VECTOR":
                    st["n_vector"] += 1
                c = fm.get("coverage")
                if c is not None and math.isfinite(c) and c > st["max_cov"]:
                    st["max_cov"] = c
                ac = fm.get("alphaCount")
                if ac is not None and math.isfinite(ac) and ac < st["min_ac"]:
                    st["min_ac"] = ac

    # 3. Vectorized batch scoring of ALL candidate datasets in ONE pass (50x faster than per-row inference)
    syn_batch: dict[str, list[Any]] = defaultdict(list)
    pre_rows: list[dict[str, Any]] = []
    for meta in cand_ds:
        did = meta["id"]
        xr = xreg_map.get(did) or {}
        tr = treg_map.get(did) or {}
        fst = ds_field_stats.get(did) or {"n_matrix": 0, "n_vector": 0, "max_cov": 0.0, "min_ac": 1e9}

        x_n = int(xr.get("x_n") or 0)
        x_pass = int(xr.get("x_pass") or 0)
        x_max_s = _safe_float(xr.get("x_max_s"))
        x_max_f = _safe_float(xr.get("x_max_f"))
        x_prod = _safe_float(xr.get("x_mean_prod"))
        if not math.isfinite(x_prod):
            x_prod = _safe_float(xr.get("x_mean_lpc"))

        t_n = int(tr.get("t_n") or 0)
        t_pass = int(tr.get("t_pass") or 0)
        t_sub = int(tr.get("t_sub") or 0)
        t_cm = int(tr.get("t_n_cm_neu") or 0)

        if did in best_xskel:
            rec_skel = best_xskel[did]["skeleton_family"]
        elif fst["n_matrix"] == 0 and fst["n_vector"] > 0:
            rec_skel = "grk+surp+vec"
        else:
            rec_skel = "grk+surp+dec"

        has_vec = int(fst["n_matrix"] == 0 and fst["n_vector"] > 0)
        nan_h = "ON" if has_vec else "OFF"

        row_vals = {
            "region": target_reg, "universe": target_univ, "neutralization": "COUNTRY",
            "decay": 8.0, "truncation": 0.08, "nan_handling": nan_h, "mode": "FULL",
            "n_ops": 5, "n_charged_ops": 5, "n_unique_ops": 4,
            "n_fields": 2, "n_total_fields_genius": 3,
            "skeleton_family": rec_skel,
            "has_group_rank": int("grk" in rec_skel),
            "has_group_zscore": int("gzsc" in rec_skel),
            "has_zscore": int("zsc" in rec_skel and "gzsc" not in rec_skel),
            "has_rank": int("rk" in rec_skel and "grk" not in rec_skel),
            "has_signed_power": int("sp" in rec_skel),
            "has_surp": int("surp" in rec_skel),
            "has_ts_decay": int("dec" in rec_skel),
            "has_if_else": int("cond" in rec_skel),
            "has_vec_avg": has_vec or int("vec" in rec_skel),
            "has_ts_backfill": 1, "has_group_backfill": 0,
            "has_group_mean": 0, "has_winsorize": 0,
            "has_ts_rank": int("tsrk" in rec_skel), "has_ts_zscore": 0, "has_ts_delta": 0,
            "is_pp_eligible_struct": 1,
            "primary_dataset": did, "n_datasets": 1, "is_single_dataset": 1,
            "ds_category": meta["category"],
            "ds_alpha_count": meta["alphaCount"],
            "ds_user_count": meta["userCount"],
            "ds_coverage": meta["coverage"],
            "ds_date_coverage": meta["dateCoverage"],
            "ds_underutilized": int(meta["underutilized"]),
            "ds_pbvkxvd": int(meta["pbvkxvd"]),
            "ds_pyramid_mult": meta["pyramidMultiplier"],
            "field_alpha_count_max": fst["min_ac"] if fst["min_ac"] < 1e8 else meta["alphaCount"] / max(1, meta["fieldCount"]),
            "field_coverage_min": fst["max_cov"] if fst["max_cov"] > 0 else meta["coverage"],
            "field_date_coverage_min": meta["dateCoverage"],
            "field_has_vector": has_vec,
        }
        for k, v in row_vals.items():
            syn_batch[k].append(v)
        pre_rows.append({
            "meta": meta, "xr": xr, "fst": fst,
            "x_n": x_n, "x_pass": x_pass, "x_max_s": x_max_s, "x_max_f": x_max_f, "x_prod": x_prod,
            "t_n": t_n, "t_pass": t_pass, "t_sub": t_sub, "t_cm": t_cm,
            "rec_skel": rec_skel, "nan_h": nan_h,
        })

    recs: list[dict[str, Any]] = []
    if pre_rows:
        eb_start_col = len(BASE_PHYSICS_FEATURES) - 8
        Xp, _ = build_feature_matrix(syn_batch, bundle["eb_pass"], include_postsim=False)
        Xpr = _fill_eb_cols(Xp, None, syn_batch, bundle["eb_prod"], eb_start_col)
        eb_cl = bundle.get("eb_clust_cond") or bundle["eb_clust"]
        m_cl = bundle.get("model_clust_cond") or bundle["model_clust_pre"]
        Xc = _fill_eb_cols(Xp, None, syn_batch, eb_cl, eb_start_col)

        p_pass_m, p_pass_s = bundle["model_pass"].predict_with_std(Xp)
        p_prod_m, p_prod_s = bundle["model_prod_pre"].predict_with_std(Xpr)
        p_clust_m, p_clust_s = m_cl.predict_with_std(Xc)

        for i, pr in enumerate(pre_rows):
            meta = pr["meta"]
            did = meta["id"]
            xr = pr["xr"]
            fst = pr["fst"]
            x_n, x_pass, x_max_s, x_max_f, x_prod = pr["x_n"], pr["x_pass"], pr["x_max_s"], pr["x_max_f"], pr["x_prod"]
            t_n, t_pass, t_sub, t_cm = pr["t_n"], pr["t_pass"], pr["t_sub"], pr["t_cm"]
            rec_skel, nan_h = pr["rec_skel"], pr["nan_h"]

            u = compute_gm_utility_and_ucb(
                float(p_pass_m[i]), float(p_pass_s[i]),
                float(p_prod_m[i]), float(p_prod_s[i]),
                float(p_clust_m[i]), float(p_clust_s[i]),
                target_reg, 1, int(meta["underutilized"]), int(meta["pbvkxvd"]),
                meta["pyramidMultiplier"], 1, t_cm, None, beta=args.beta,
            )

            x_eb_rate = (x_pass + 2.0 * 0.08) / (x_n + 2.0)
            transfer_score = 0.0
            if x_n > 0 and x_pass > 0:
                s_bonus = min(1.0, max(0.0, (x_max_s - 1.58) / 2.0)) if math.isfinite(x_max_s) else 0.0
                low_prod_bonus = max(0.3, 1.2 - max(0.0, x_prod - 0.45)) if math.isfinite(x_prod) else 0.85
                transfer_score = (x_eb_rate * (1.0 + s_bonus) * low_prod_bonus)

            if t_n == 0:
                gap_status = "UNTOUCHED_IN_GLB"
                gap_mult = 1.35
            elif t_cm < 5 and t_sub == 0:
                gap_status = f"UNDEREXPLORED_CM({t_cm}/{t_n})"
                gap_mult = 1.22
            elif t_sub == 0:
                gap_status = f"UNSUBMITTED({t_pass}/{t_n})"
                gap_mult = 1.05
            else:
                gap_status = f"HAS_ACTIVE({t_sub})"
                gap_mult = 0.72

            ac = meta["alphaCount"]
            low_ac_bonus = 1.0 + 0.18 * max(0.0, 1.0 - math.log1p(ac) / 10.5)
            matrix_bonus = 1.08 if fst["n_matrix"] >= 3 else (0.95 if fst["n_vector"] >= 3 else 0.88)

            rank_score = (u["ucb_score"] + 1.8 * transfer_score * (u["mult_eff"] / 3.4)) * gap_mult * low_ac_bonus * matrix_bonus

            recs.append({
                "dataset": did,
                "category": meta["category"],
                "mult_eff": u["mult_eff"],
                "alphaCount": int(ac),
                "coverage": round(meta["coverage"], 3) if math.isfinite(meta["coverage"]) else None,
                "dateCoverage": round(meta["dateCoverage"], 3) if math.isfinite(meta["dateCoverage"]) else None,
                "n_mat_vec": f"{fst['n_matrix']}M/{fst['n_vector']}V",
                "gap_status": gap_status,
                "x_regions": xr.get("x_regions") or "-",
                "x_pass_n": f"{x_pass}/{x_n}",
                "x_max_s": round(x_max_s, 2) if math.isfinite(x_max_s) else None,
                "x_max_f": round(x_max_f, 2) if math.isfinite(x_max_f) else None,
                "x_prod": round(x_prod, 3) if math.isfinite(x_prod) else None,
                "t_pass_n": f"{t_pass}/{t_n}",
                "rec_skel": rec_skel,
                "rec_nan": nan_h,
                "p_pass": round(float(p_pass_m[i]), 3),
                "pred_prod": round(float(p_prod_m[i]), 3),
                "pred_clust": round(float(p_clust_m[i]), 2),
                "gm_utility": u["pred_mean"],
                "uncertainty": u["uncertainty"],
                "ucb_score": u["ucb_score"],
                "rank_score": round(rank_score, 4),
            })

    recs.sort(key=lambda r: r["rank_score"], reverse=True)
    top_recs = recs[:args.top]

    if args.json:
        print(json.dumps(top_recs, ensure_ascii=False, indent=2))
        return 0

    print(f"=== TOP {len(top_recs)} UNDEVELOPED {target_reg}/{target_univ} "
          f"{'PBVkxVD ' if args.pbvkxvd else ''}{'PP-UU ' if args.pp else ''}SINGLE-DATASET RECOMMENDATIONS ===")
    print(f"{'#':>2} {'Dataset':<24} {'Cat':<11} {'Mult':>4} {'AC':>6} {'Cov':>5} {'M/V':<7} "
          f"{'GapStatus':<21} {'XReg(pass/n)':<14} {'xMaxS/F':<10} {'xPROD':>5} "
          f"{'P_p':>5} {'pPR':>5} {'pCL':>4} {'UCB':>5} {'Score':>5} {'RecSkel'}")
    print("-" * 165)
    for i, r in enumerate(top_recs, 1):
        sf = f"{r['x_max_s']:.2f}/{r['x_max_f']:.2f}" if r["x_max_s"] is not None else "-"
        xp = f"{r['x_prod']:.3f}" if r["x_prod"] is not None else "-"
        cov = f"{r['coverage']:.2f}" if r["coverage"] is not None else "-"
        print(f"{i:>2} {r['dataset'][:24]:<24} {r['category'][:11]:<11} {r['mult_eff']:>4.1f} {r['alphaCount']:>6} {cov:>5} "
              f"{r['n_mat_vec']:<7} {r['gap_status'][:21]:<21} {r['x_pass_n']:<14} {sf:<10} {xp:>5} "
              f"{r['p_pass']:>5.3f} {r['pred_prod']:>5.3f} {r['pred_clust']:>4.2f} "
              f"{r['ucb_score']:>5.2f} {r['rank_score']:>5.2f} {r['rec_skel']}({r['rec_nan']})")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: gems (Zero-Cost Historical Treasure Hunt)
# ---------------------------------------------------------------------------

def cmd_gems(args: argparse.Namespace) -> int:
    """Rank unsubmitted historical Power Pool / PBVkxVD candidates from unified parquet."""
    rdir = Path(research_paths.ensure_dir())
    df = _load_parquet_cached(rdir)

    exclude_ds = [x.strip() for x in (args.exclude_datasets or "techindi_model").split(",") if x.strip()]
    target_reg = args.region.upper()
    target_univ = (args.universe or "MINVOL1M").upper()

    filt = (
        (~pl.col("is_submitted"))
        & (pl.col("region") == target_reg)
        & (pl.col("universe") == target_univ)
        & (pl.col("delay") == 1)
        & (pl.col("is_single_dataset") == 1)
        & (~pl.col("primary_dataset").is_in(exclude_ds))
        & (~pl.col("primary_dataset").is_in(list(PV_DATASETS)))
        & (pl.col("n_charged_ops") <= args.max_ops)
        & (pl.col("n_fields") >= 1)
        & (pl.col("n_fields") <= args.max_fields)
        & (
            ((pl.col("sharpe") >= 1.58) & (pl.col("fitness") >= 1.10))
            | ((pl.col("sharpe") >= 1.70) & (pl.col("fitness") >= 1.00))
        )
    )
    if args.pbvkxvd:
        filt = filt & ((pl.col("ds_pbvkxvd") == 1) | (pl.col("ds_underutilized") == 1))
    if args.strict_pbv_tag:
        filt = filt & (pl.col("ds_pbvkxvd") == 1)
    if args.full_only:
        filt = filt & (pl.col("mode") == "FULL")
    # Exclude known short-duration traps (dateCoverage < 0.85, e.g. other699 dcov=0.73)
    filt = filt & (pl.col("ds_date_coverage").is_null() | (pl.col("ds_date_coverage") >= 0.85))

    gems_df = df.filter(filt)

    # Filter out known hard-fail PROD > 0.70 if live PROD is already known
    if not args.include_high_prod:
        gems_df = gems_df.filter(pl.col("prod_corr").is_null() | (pl.col("prod_corr") < 0.70))

    # Score gems: prioritize high multiplier (3.3x-3.4x), CLUSTER-friendly neu or high live CLUST, low PROD/lPC, high F & S
    rows = gems_df.to_dicts()
    scored = []
    for r in rows:
        mult = 3.0 + max(0.0, float(r.get("ds_pyramid_mult") or 1.0) - 1.0)
        prod_v = r["prod_corr"] if r["prod_corr"] is not None else (r["local_prod_est"] if r["local_prod_est"] is not None else 0.58)
        clust_v = r["cluster_test"]
        neu = str(r.get("neutralization") or "")
        s = float(r["sharpe"])
        f = float(r["fitness"])
        to = float(r["turnover_pct"]) if r["turnover_pct"] is not None else 15.0
        te = r["te_sharpe"]

        clust_bonus = 1.25 if (clust_v is not None and clust_v >= 1.58) else (
            0.70 if (clust_v is not None and clust_v < 1.35) else (1.10 if neu in CLUSTER_FRIENDLY_NEU else 0.92)
        )
        prod_bonus = max(0.25, 1.25 - 1.5 * max(0.0, prod_v - 0.45))
        to_bonus = 1.05 if to <= 20.0 else (0.90 if to <= 35.0 else 0.75)
        te_bonus = 1.08 if (te is not None and te >= 1.58) else 1.0
        mode_bonus = 1.0 if r.get("mode") == "FULL" else 0.35
        score = f * math.sqrt(max(0.1, s)) * (mult / 3.0) * clust_bonus * prod_bonus * to_bonus * te_bonus * mode_bonus

        r["mult_eff"] = round(mult, 2)
        r["gem_score"] = round(score, 4)
        scored.append(r)

    scored.sort(key=lambda x: x["gem_score"], reverse=True)

    # Deduplicate by (primary_dataset, fields_str, neutralization) if requested so Top 20 shows diverse gems
    if args.dedupe_mech:
        deduped = []
        seen_keys: Counter = Counter()
        for r in scored:
            k = (r["primary_dataset"], r["fields_str"], r["neutralization"])
            if seen_keys[k] < args.max_per_mech:
                seen_keys[k] += 1
                deduped.append(r)
        out_rows = deduped[:args.top]
    else:
        out_rows = scored[:args.top]

    if args.json:
        print(json.dumps({
            "total_matching_unsubmitted": len(scored),
            "shown": len(out_rows),
            "gems": [{
                "alpha_id": r["alpha_id"], "dataset": r["primary_dataset"], "category": r["ds_category"],
                "mult_eff": r["mult_eff"], "neu": r["neutralization"], "dec": r["decay"],
                "mode": r["mode"], "ops_c": r["n_charged_ops"], "n_f": r["n_fields"],
                "S": r["sharpe"], "F": r["fitness"], "TO": r["turnover_pct"],
                "M": r["margin_bps"], "TE": r["te_sharpe"],
                "CLUST": r["cluster_test"], "PROD": r["prod_corr"], "SELF": r["self_corr"],
                "lPC": r["local_prod_est"], "lSelf": r["local_self_max"],
                "gem_score": r["gem_score"], "expr": r["expression"],
            } for r in out_rows],
        }, ensure_ascii=False, indent=2))
        return 0

    print(f"=== ZERO-COST HISTORICAL GEMS ({target_reg}/{target_univ} PBVkxVD Single-DS, non-{exclude_ds}, "
          f"<={args.max_ops} ops, <={args.max_fields} fields) ===")
    print(f"Total qualifying unsubmitted alphas: {len(scored):,} | Showing Top {len(out_rows)} (dedupe_mech={args.dedupe_mech})")
    print(f"{'#':>2} {'AlphaID':<10} {'Dataset':<22} {'Mult':>4} {'Neu':<11} {'Op/F':>4} {'S':>5} {'F':>5} "
          f"{'TO%':>5} {'Mbp':>5} {'TE':>5} {'CLUST':>5} {'PROD':>6} {'lPC':>5} {'lSlf':>5} {'Mode'}")
    print("-" * 130)
    for i, r in enumerate(out_rows, 1):
        def _fmt(v: Any, w: int, p: int) -> str:
            return f"{v:{w}.{p}f}" if (v is not None and math.isfinite(float(v))) else f"{'-':>{w}}"
        print(f"{i:>2} {r['alpha_id']:<10} {r['primary_dataset'][:22]:<22} {r['mult_eff']:>4.1f} "
              f"{str(r['neutralization'])[:11]:<11} {r['n_charged_ops']:>2}/{r['n_fields']:<1} "
              f"{_fmt(r['sharpe'],5,2)} {_fmt(r['fitness'],5,2)} {_fmt(r['turnover_pct'],5,1)} "
              f"{_fmt(r['margin_bps'],5,1)} {_fmt(r['te_sharpe'],5,2)} {_fmt(r['cluster_test'],5,2)} "
              f"{_fmt(r['prod_corr'],6,4)} {_fmt(r['local_prod_est'],5,3)} {_fmt(r['local_self_max'],5,3)} {r['mode']}")
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for prior_ranker."""
    p = argparse.ArgumentParser(
        prog="prior_ranker.py",
        description="Offline WorldQuant BRAIN historical feature warehouse, UCB low-dim physics prior ranker & cross-region recommender.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Scan all local history, build sim_history_unified.parquet, train 3 models with 5-fold CV.")
    pb.add_argument("--force", action="store_true", help="Force full rebuild from raw files.")
    pb.add_argument("--reuse-parquet", action="store_true", help="Reuse existing unified parquet and only retrain models.")
    pb.set_defaults(func=cmd_build)

    ps = sub.add_parser("score-spec", help="Score and rank arms in a wave spec JSON using UCB + 70/30 Exploit/Explore.")
    ps.add_argument("spec", help="Path to wave spec JSON.")
    ps.add_argument("--beta", type=float, default=0.50, help="UCB exploration coefficient (default: 0.50).")
    ps.add_argument("--top", type=int, default=0, help="Show top N arms (0 = all).")
    ps.add_argument("--json", action="store_true", help="Output JSON.")
    ps.set_defaults(func=cmd_score_spec)

    pr = sub.add_parser("recommend", help="Recommend undeveloped high-utility single-datasets using cross-region evidence + UCB.")
    pr.add_argument("--region", default="GLB", help="Target region (default: GLB).")
    pr.add_argument("--universe", default="", help="Target universe (default: MINVOL1M for GLB).")
    pr.add_argument("--pbvkxvd", action="store_true", help="Filter to PBVkxVD theme datasets.")
    pr.add_argument("--pp", action="store_true", help="Filter to Power Pool underutilized datasets.")
    pr.add_argument("--top", type=int, default=20, help="Number of recommendations (default: 20).")
    pr.add_argument("--beta", type=float, default=0.50, help="UCB exploration coefficient.")
    pr.add_argument("--min-date-cov", type=float, default=0.85, help="Minimum dataset dateCoverage (default: 0.85).")
    pr.add_argument("--min-cov", type=float, default=0.50, help="Minimum dataset cross-sectional coverage (default: 0.50).")
    pr.add_argument("--exclude-datasets", default="techindi_model", help="Comma-separated datasets to exclude.")
    pr.add_argument("--json", action="store_true", help="Output JSON.")
    pr.set_defaults(func=cmd_recommend)

    pg = sub.add_parser("gems", help="Zero-cost historical treasure hunt for unsubmitted GLB PBVkxVD + PP gems.")
    pg.add_argument("--region", default="GLB", help="Target region (default: GLB).")
    pg.add_argument("--universe", default="MINVOL1M", help="Target universe (default: MINVOL1M).")
    pg.add_argument("--pbvkxvd", action="store_true", default=True, help="Filter to PBVkxVD/underutilized single-datasets (default: True).")
    pg.add_argument("--strict-pbv-tag", action="store_true", help="Require explicit PBVkxVD tag in dataset metadata.")
    pg.add_argument("--no-pbvkxvd", dest="pbvkxvd", action="store_false")
    pg.add_argument("--exclude-datasets", default="techindi_model", help="Comma-separated datasets to exclude.")
    pg.add_argument("--max-ops", type=int, default=8, help="Max Power Pool charged operators (default: 8).")
    pg.add_argument("--max-fields", type=int, default=3, help="Max Power Pool data fields (default: 3).")
    pg.add_argument("--full-only", action="store_true", help="Only FULL simulations.")
    pg.add_argument("--include-high-prod", action="store_true", help="Include alphas with known live PROD >= 0.70.")
    pg.add_argument("--dedupe-mech", action="store_true", default=True, help="Deduplicate by (dataset, fields, neu).")
    pg.add_argument("--no-dedupe-mech", dest="dedupe_mech", action="store_false")
    pg.add_argument("--max-per-mech", type=int, default=1, help="Max gems per (dataset, fields, neu) key (default: 1).")
    pg.add_argument("--top", type=int, default=20, help="Top N gems to output (default: 20).")
    pg.add_argument("--json", action="store_true", help="Output JSON.")
    pg.set_defaults(func=cmd_gems)

    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline prior warehouse build, scoring, recommendations, and gems."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
