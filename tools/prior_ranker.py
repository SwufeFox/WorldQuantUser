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
    from ._gm_common import fast_loads as _fast_loads, safe_float as _safe_float, try_dispatch_tool as _try_dispatch_tool
except ImportError:
    from _gm_common import fast_loads as _fast_loads, safe_float as _safe_float, try_dispatch_tool as _try_dispatch_tool

# Ultra-fast Unix-socket shortcut to the unified main CLI app daemon BEFORE importing numpy/polars
if __name__ == "__main__":
    _try_dispatch_tool("prior_ranker", __file__, timeout=30.0, skip_first_args=("build",))

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os as _os
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

import numpy as np
import polars as pl

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import research_paths


# ---------------------------------------------------------------------------
# Safe JSON Serialization Helpers (Strict RFC 8259, No Pickle)
# ---------------------------------------------------------------------------

_CATALOG_CACHE_FORMAT_VERSION = 2
_MODEL_BUNDLE_FORMAT_VERSION = 2
_FLOAT_SENTINEL_KEY = "__float__"
_FLOAT_SENTINEL_BYTES = b'"__float__"'
_NAN_SENTINEL: dict[str, str] = {_FLOAT_SENTINEL_KEY: "nan"}
_POS_INF_SENTINEL: dict[str, str] = {_FLOAT_SENTINEL_KEY: "inf"}
_NEG_INF_SENTINEL: dict[str, str] = {_FLOAT_SENTINEL_KEY: "-inf"}
_SENTINEL_TO_FLOAT: dict[str, float] = {
    "nan": math.nan,
    "inf": math.inf,
    "-inf": -math.inf,
}
_MODEL_ENSEMBLE_KEYS = (
    "model_pass",
    "model_prod_pre",
    "model_prod_post",
    "model_clust_pre",
    "model_clust_post",
    "model_clust_cond",
)
_EB_KEYS = ("eb_pass", "eb_prod", "eb_clust", "eb_clust_cond")


def _encode_float_val(val: Any) -> Any:
    """Encode a potentially non-finite float into a strict RFC 8259 JSON value."""
    if type(val) is float:
        if math.isfinite(val):
            return val
        if math.isnan(val):
            return {_FLOAT_SENTINEL_KEY: "nan"}
        return {_FLOAT_SENTINEL_KEY: "inf" if val > 0 else "-inf"}
    if isinstance(val, np.floating):
        fv = float(val)
        if math.isfinite(fv):
            return fv
        if math.isnan(fv):
            return {_FLOAT_SENTINEL_KEY: "nan"}
        return {_FLOAT_SENTINEL_KEY: "inf" if fv > 0 else "-inf"}
    return val


def _sanitize_record_floats(rec: dict[str, Any]) -> dict[str, Any]:
    """Return rec unchanged if all float values are finite, else a shallow copy with sentinels."""
    out: dict[str, Any] | None = None
    for k, v in rec.items():
        if type(v) is float:
            if not math.isfinite(v):
                if out is None:
                    out = rec.copy()
                out[k] = _encode_float_val(v)
        elif isinstance(v, np.floating):
            if out is None:
                out = rec.copy()
            out[k] = _encode_float_val(v)
        elif isinstance(v, np.integer):
            if out is None:
                out = rec.copy()
            out[k] = int(v)
        elif isinstance(v, np.bool_):
            if out is None:
                out = rec.copy()
            out[k] = bool(v)
    return rec if out is None else out


def _restore_record_floats_inplace(rec: dict[str, Any]) -> dict[str, Any]:
    """Restore any non-finite float sentinels in a freshly parsed JSON dict in-place."""
    for k, v in rec.items():
        if type(v) is dict and len(v) == 1:
            tag = v.get(_FLOAT_SENTINEL_KEY)
            if tag in _SENTINEL_TO_FLOAT:
                rec[k] = _SENTINEL_TO_FLOAT[tag]
    return rec


def _encode_json_safe(obj: Any) -> Any:
    """Recursively convert Python/NumPy values into strict RFC 8259 JSON-compatible structures."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v):
            return {_FLOAT_SENTINEL_KEY: "nan"}
        if math.isinf(v):
            return {_FLOAT_SENTINEL_KEY: "inf" if v > 0 else "-inf"}
        return v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _encode_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _encode_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_json_safe(v) for v in obj]
    raise TypeError(f"Unsupported type for safe JSON serialization: {type(obj).__name__}")


def _decode_json_safe_inplace(obj: Any) -> Any:
    """Restore non-finite float sentinels in-place on a freshly parsed JSON object."""
    if type(obj) is dict:
        if len(obj) == 1 and _FLOAT_SENTINEL_KEY in obj:
            tag = obj[_FLOAT_SENTINEL_KEY]
            if tag in _SENTINEL_TO_FLOAT:
                return _SENTINEL_TO_FLOAT[tag]
        for k, v in obj.items():
            if type(v) is dict or type(v) is list:
                obj[k] = _decode_json_safe_inplace(v)
        return obj
    if type(obj) is list:
        for i, v in enumerate(obj):
            if type(v) is dict or type(v) is list:
                obj[i] = _decode_json_safe_inplace(v)
        return obj
    return obj


def _write_json_atomic(path: Path, payload: Any, *, pre_sanitized: bool = False) -> None:
    """Atomically write a strict UTF-8 JSON file with no bare NaN/Infinity tokens."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{_os.getpid()}.tmp")
    encoded = payload if pre_sanitized else _encode_json_safe(payload)
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            json.dump(encoded, fh, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _read_json_safe(path: Path) -> Any:
    """Read a UTF-8 JSON file and decode any non-finite float sentinels."""
    raw = path.read_bytes()
    parsed = _fast_loads(raw)
    if _FLOAT_SENTINEL_BYTES not in raw:
        return parsed
    return _decode_json_safe_inplace(parsed)


def _encode_tuple_dict(mapping: dict[tuple[Any, ...], Any]) -> list[list[Any]]:
    """Deterministically encode a tuple-keyed dict as a list of [key_list, value] pairs."""
    return [[list(k), v] for k, v in mapping.items()]


def _decode_tuple_dict(
    entries: Any,
    key_types: tuple[type, ...],
) -> dict[tuple[Any, ...], Any]:
    """Decode a list of [key_list, value] pairs back into a tuple-keyed dict."""
    if not isinstance(entries, list):
        raise ValueError("Expected list for encoded tuple-keyed mapping")
    out: dict[tuple[Any, ...], Any] = {}
    expected_len = len(key_types)
    for item in entries:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError("Invalid entry in encoded tuple-keyed mapping")
        raw_key, val = item
        if not isinstance(raw_key, list) or len(raw_key) != expected_len:
            raise ValueError("Invalid tuple key in encoded mapping")
        key = tuple(kt(elem) for kt, elem in zip(key_types, raw_key))
        out[key] = val
    return out


# ---------------------------------------------------------------------------
# Constants & FASTEXPR Lightweight Parser
# ---------------------------------------------------------------------------

AUX_GROUP_FIELDS = frozenset({
    "industry", "sector", "country", "subindustry", "market", "exchange",
    "currency", "split", "adjfactor", "pv1_industry", "pv1_sector",
})

EXEMPT_BACKFILL_OPS = frozenset({"ts_backfill", "group_backfill"})

KEYWORDS_AND_LITERALS = frozenset({
    "true", "false", "nan", "inf", "null", "none",
    "uniform", "gaussian", "cauchy", "all", "both", "left", "right",
    "standard", "linear", "log", "sqrt", "min", "max",
})

VEC_OPS = frozenset({
    "vec_avg", "vec_sum", "vec_max", "vec_min", "vec_stddev", "vec_count",
    "vec_ir", "vec_skewness", "vec_kurtosis", "vec_percentage", "vec_norm",
    "vec_powersum", "vec_range", "vec_choose",
})

PV_DATASETS = frozenset({"pv1", "pv13", "pv29", "pv30", "pv_base", "pricevolume"})

CLUSTER_FRIENDLY_NEU = frozenset({"COUNTRY", "MARKET", "NONE", "SECTOR"})

DEFAULT_OPERATORS = frozenset({
    "abs", "add", "and", "arc_cos", "arc_sin", "arc_tan", "bucket", "ceiling",
    "clamp", "clip", "cos", "days_from_last_change", "densify", "divide", "equal",
    "exp", "fill", "filter", "floor", "fraction", "greater", "greater_equal",
    "group_backfill", "group_cartesian_product", "group_count", "group_extra",
    "group_max", "group_mean", "group_median", "group_min", "group_neutralize",
    "group_normalize", "group_percentage", "group_rank", "group_scale", "group_std_dev",
    "group_sum", "group_vector_neut", "group_vector_proj", "group_zscore", "hump",
    "hump_decay", "if_else", "inst_tvr", "inverse", "is_finite", "is_nan", "is_not_finite",
    "is_not_nan", "keep", "kth_element", "last_diff_value", "left_tail", "less",
    "less_equal", "log", "log_diff", "max", "min", "multiply", "nan_mask", "nan_out",
    "normalize", "not", "not_equal", "one_side", "or", "pasteurize", "power",
    "purify", "quantile", "rank", "rank_by_side", "rank_gmean_amean_diff",
    "regression_neut", "regression_proj", "replace", "reverse", "right_tail", "round",
    "round_down", "s_log_1p", "scale", "scale_down", "sigmoid", "sign", "signed_power",
    "sin", "sinh", "sqrt", "subtract", "tail", "tan", "tanh", "to_nan", "trade_when",
    "truncate", "ts_arg_max", "ts_arg_min", "ts_av_diff", "ts_backfill", "ts_co_kurtosis",
    "ts_co_skewness", "ts_corr", "ts_count_nans", "ts_covariance", "ts_decay_exp_window",
    "ts_decay_linear", "ts_delay", "ts_delta", "ts_ir", "ts_kurtosis", "ts_max",
    "ts_max_diff", "ts_mean", "ts_median", "ts_min", "ts_min_diff", "ts_min_max_cps",
    "ts_min_max_diff", "ts_moment", "ts_partial_corr", "ts_percentage", "ts_poly_regression",
    "ts_product", "ts_quantile", "ts_rank", "ts_regression", "ts_returns", "ts_scale",
    "ts_skewness", "ts_std_dev", "ts_step", "ts_sum", "ts_target_tvr_decay",
    "ts_target_tvr_delta_limit", "ts_target_tvr_hump", "ts_theilsen", "ts_triple_corr",
    "ts_weighted_decay", "ts_zscore", "vector_neut", "vector_proj", "winsorize", "zscore",
    *VEC_OPS,
})

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"(//|#).*$", re.MULTILINE)
_RE_STRING = re.compile(r'"[^"]*"|\'[^\']*\'')
_RE_ASSIGN = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)", re.MULTILINE)
_RE_TOKEN = re.compile(
    r"""
    (?P<sci>\b\d+(?:\.\d+)?[eE][+-]?\d+\b)
    |(?P<num>\b\d+(?:\.\d+)?\b)
    |(?P<ident>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<op2>==|!=|<=|>=|&&|\|\|)
    |(?P<op1>[+\-*/^?<>])
    |(?P<punc>[(),;=])
    """,
    re.VERBOSE,
)
_RE_SURP_PATTERN = re.compile(
    r"(?:-\s*(?:0?\.\d+\s*\*\s*)?ts_(?:mean|median|decay_linear|decay_exp_window))"
    r"|(?:subtract\s*\([^)]*ts_(?:mean|median|decay))"
    r"|(?:ts_av_diff|ts_zscore|ts_delta)\s*\(",
    re.IGNORECASE,
)

REGION_LIST = ["GLB", "USA", "EUR", "CHN", "ASI", "JPN", "IND", "KOR", "TWN", "HKG", "AMR", "OTHER"]
NEU_LIST = [
    "SUBINDUSTRY", "INDUSTRY", "SECTOR", "MARKET", "COUNTRY",
    "STATISTICAL", "CROWDING", "FAST", "SLOW", "NONE", "REVERSION_AND_MOMENTUM",
    "SLOW_AND_FAST", "OTHER",
]
CAT_LIST = [
    "analyst", "fundamental", "model", "news", "other", "pv", "risk",
    "sentiment", "shortinterest", "earnings", "institutions", "insiders",
    "macro", "option", "imbalance", "socialmedia", "unknown",
]
_REGION_IDX = {v: float(i) for i, v in enumerate(REGION_LIST)}
_NEU_IDX = {v: float(i) for i, v in enumerate(NEU_LIST)}
_CAT_IDX = {v: float(i) for i, v in enumerate(CAT_LIST)}
_ALPHA_BUCKET_EDGES = np.array([100.0, 1000.0, 5000.0, 20000.0], dtype=np.float64)


def load_known_operators(research_dir: Path) -> frozenset[str]:
    ops = set(DEFAULT_OPERATORS)
    op_dir = research_dir / "cache" / "metadata" / "operators"
    if op_dir.is_dir():
        for p in sorted(op_dir.glob("*.json")):
            try:
                obj = _fast_loads(p.read_bytes())
                pay = obj.get("payload", obj)
                items = pay.get("results", []) if isinstance(pay, dict) else (pay if isinstance(pay, list) else [])
                for it in items:
                    if isinstance(it, dict) and it.get("name"):
                        ops.add(str(it["name"]))
            except Exception:
                continue
    return frozenset(ops)


def parse_fastexpr(expr: str, known_ops: frozenset[str] = DEFAULT_OPERATORS) -> dict[str, Any]:
    """Fast structural parser for FASTEXPR matching BRAIN's charged op & PP field rules."""
    if not expr or not isinstance(expr, str):
        return {
            "n_ops": 0, "n_charged_ops": 0, "n_unique_ops": 0,
            "n_fields": 0, "n_total_fields_genius": 0,
            "fields": [], "aux_fields": [], "ops_used": [],
            "skeleton_family": "empty",
            "has_group_rank": 0, "has_group_zscore": 0, "has_zscore": 0, "has_rank": 0,
            "has_signed_power": 0, "has_surp": 0, "has_ts_decay": 0, "has_if_else": 0,
            "has_vec_avg": 0, "has_ts_backfill": 0, "has_group_backfill": 0,
            "has_group_mean": 0, "has_winsorize": 0, "has_ts_rank": 0, "has_ts_zscore": 0,
            "has_ts_delta": 0,
        }

    cleaned = _RE_BLOCK_COMMENT.sub(" ", expr)
    cleaned = _RE_LINE_COMMENT.sub("", cleaned)
    cleaned = _RE_STRING.sub('""', cleaned)

    local_vars: set[str] = set()
    for stmt in cleaned.split(";"):
        m = _RE_ASSIGN.match(stmt)
        if m:
            local_vars.add(m.group(1))

    tokens = list(_RE_TOKEN.finditer(cleaned))
    n_tok = len(tokens)

    total_ops = 0
    backfill_ops = 0
    ops_used: list[str] = []
    data_fields: list[str] = []
    aux_fields: list[str] = []
    seen_data: set[str] = set()
    seen_aux: set[str] = set()

    for idx, tok in enumerate(tokens):
        kind = tok.lastgroup
        val = tok.group()
        nxt_val = tokens[idx + 1].group() if idx + 1 < n_tok else ""

        if kind in ("op1", "op2"):
            total_ops += 1
            ops_used.append(val)
        elif kind == "ident":
            # Function call?
            if nxt_val == "(":
                total_ops += 1
                ops_used.append(val)
                if val in EXEMPT_BACKFILL_OPS:
                    backfill_ops += 1
            # Assignment LHS or keyword argument (e.g. dense=false, std=4.0)?
            elif nxt_val == "=":
                continue
            else:
                low = val.lower()
                if val in local_vars or low in KEYWORDS_AND_LITERALS or val in known_ops:
                    continue
                if low in AUX_GROUP_FIELDS:
                    if low not in seen_aux:
                        seen_aux.add(low)
                        aux_fields.append(low)
                else:
                    if val not in seen_data:
                        seen_data.add(val)
                        data_fields.append(val)

    op_set = set(ops_used)
    unique_charged_ops = {o for o in op_set if o not in EXEMPT_BACKFILL_OPS}

    has_group_rank = int("group_rank" in op_set)
    has_group_zscore = int("group_zscore" in op_set or "group_neutralize" in op_set)
    has_zscore = int("zscore" in op_set or "normalize" in op_set)
    has_rank = int("rank" in op_set)
    has_signed_power = int("signed_power" in op_set or "power" in op_set)
    has_surp = int(bool(_RE_SURP_PATTERN.search(cleaned)))
    has_ts_decay = int("ts_decay_linear" in op_set or "ts_decay_exp_window" in op_set)
    has_if_else = int("if_else" in op_set or "?" in op_set or "trade_when" in op_set)
    has_vec_avg = int(bool(op_set & VEC_OPS))
    has_ts_backfill = int("ts_backfill" in op_set)
    has_group_backfill = int("group_backfill" in op_set)
    has_group_mean = int("group_mean" in op_set)
    has_winsorize = int("winsorize" in op_set or "truncate" in op_set or "clamp" in op_set)
    has_ts_rank = int("ts_rank" in op_set)
    has_ts_zscore = int("ts_zscore" in op_set or "ts_av_diff" in op_set)
    has_ts_delta = int("ts_delta" in op_set)

    skel_parts = []
    if has_group_rank:
        skel_parts.append("grk")
    if has_group_zscore:
        skel_parts.append("gzsc")
    if has_zscore:
        skel_parts.append("zsc")
    if has_rank:
        skel_parts.append("rk")
    if has_signed_power:
        skel_parts.append("sp")
    if has_surp:
        skel_parts.append("surp")
    if has_ts_decay:
        skel_parts.append("dec")
    if has_if_else:
        skel_parts.append("cond")
    if has_vec_avg:
        skel_parts.append("vec")
    if has_group_mean:
        skel_parts.append("gmean")
    if has_ts_rank:
        skel_parts.append("tsrk")
    if has_winsorize:
        skel_parts.append("win")
    skeleton_family = "+".join(skel_parts) if skel_parts else "plain"

    return {
        "n_ops": total_ops,
        "n_charged_ops": max(0, total_ops - backfill_ops),
        "n_unique_ops": len(unique_charged_ops),
        "n_fields": len(data_fields),
        "n_total_fields_genius": len(data_fields) + len(aux_fields),
        "fields": data_fields,
        "aux_fields": aux_fields,
        "ops_used": ops_used,
        "skeleton_family": skeleton_family,
        "has_group_rank": has_group_rank,
        "has_group_zscore": has_group_zscore,
        "has_zscore": has_zscore,
        "has_rank": has_rank,
        "has_signed_power": has_signed_power,
        "has_surp": has_surp,
        "has_ts_decay": has_ts_decay,
        "has_if_else": has_if_else,
        "has_vec_avg": has_vec_avg,
        "has_ts_backfill": has_ts_backfill,
        "has_group_backfill": has_group_backfill,
        "has_group_mean": has_group_mean,
        "has_winsorize": has_winsorize,
        "has_ts_rank": has_ts_rank,
        "has_ts_zscore": has_ts_zscore,
        "has_ts_delta": has_ts_delta,
    }


# ---------------------------------------------------------------------------
# Catalog Metadata Loader (datasets JSON + datafields Parquet)
# ---------------------------------------------------------------------------

class CatalogIndex:
    """Fast in-memory index of BRAIN datasets and datafields from local cache."""

    def __init__(self) -> None:
        self.ds_by_scope: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        self.ds_by_reg: dict[tuple[str, str], dict[str, Any]] = {}
        self.ds_global: dict[str, dict[str, Any]] = {}
        self.ds_field_stats: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        self.field_by_scope: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        self.field_by_reg: dict[tuple[str, str], dict[str, Any]] = {}
        self.field_global: dict[str, dict[str, Any]] = {}
        self._sqlite_conn: sqlite3.Connection | None = None
        self._field_lru: dict[tuple[str, str, int, str], dict[str, Any] | None] = {}
        self._fast_caches_sig: tuple[int, int] | None = None

    @staticmethod
    def _rebuild_ds_views(
        ds_by_scope: dict[tuple[str, str, int, str], dict[str, Any]],
    ) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
        """Rebuild ds_by_reg and ds_global views from canonical ds_by_scope entries."""
        ds_by_reg: dict[tuple[str, str], dict[str, Any]] = {}
        ds_global: dict[str, dict[str, Any]] = {}
        for (reg, _univ, delay, did), rec in ds_by_scope.items():
            if (reg, did) not in ds_by_reg or delay == 1:
                ds_by_reg[(reg, did)] = rec
            if did not in ds_global or reg == "GLB":
                ds_global[did] = rec
        return ds_by_reg, ds_global

    @staticmethod
    def _encode_scoped_records(
        mapping: dict[tuple[str, str, int, str], dict[str, Any]],
    ) -> list[list[Any]]:
        """Encode a scoped record dict as [[reg, univ, delay, id], sanitized_rec] entries."""
        return [
            [[reg, univ, int(delay), item_id], _sanitize_record_floats(rec)]
            for (reg, univ, delay, item_id), rec in mapping.items()
        ]

    @staticmethod
    def _decode_scoped_records(
        entries: Any,
        *,
        restore_floats: bool = True,
    ) -> dict[tuple[str, str, int, str], dict[str, Any]]:
        """Decode [[reg, univ, delay, id], rec] entries into a scoped record dict."""
        if not isinstance(entries, list):
            raise ValueError("Expected list for encoded scoped records")
        out: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        for item in entries:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("Invalid entry in encoded scoped records")
            raw_key, rec = item
            if not isinstance(raw_key, list) or len(raw_key) != 4 or not isinstance(rec, dict):
                raise ValueError("Invalid key or record in encoded scoped records")
            key = (str(raw_key[0]), str(raw_key[1]), int(raw_key[2]), str(raw_key[3]))
            out[key] = _restore_record_floats_inplace(rec) if restore_floats else rec
        return out

    @staticmethod
    def _encode_field_rows(
        field_by_scope: dict[tuple[str, str, int, str], dict[str, Any]],
    ) -> list[list[Any]]:
        """Encode field_by_scope as compact positional rows with sanitized non-finite floats."""
        isfinite = math.isfinite
        isnan = math.isnan
        nan_s = _NAN_SENTINEL
        pinf_s = _POS_INF_SENTINEL
        ninf_s = _NEG_INF_SENTINEL
        rows: list[list[Any]] = []
        append = rows.append
        for (reg, univ, delay, fid), rec in field_by_scope.items():
            cov = rec["coverage"]
            if not isfinite(cov):
                cov = nan_s if isnan(cov) else (pinf_s if cov > 0 else ninf_s)
            dcov = rec["dateCoverage"]
            if not isfinite(dcov):
                dcov = nan_s if isnan(dcov) else (pinf_s if dcov > 0 else ninf_s)
            ac = rec["alphaCount"]
            if not isfinite(ac):
                ac = nan_s if isnan(ac) else (pinf_s if ac > 0 else ninf_s)
            uc = rec["userCount"]
            if not isfinite(uc):
                uc = nan_s if isnan(uc) else (pinf_s if uc > 0 else ninf_s)
            append([
                reg, univ, delay, fid,
                rec["dataset"], rec["category"], rec["type"],
                cov, dcov, ac, uc, rec["pbvkxvd"],
            ])
        return rows

    @staticmethod
    def _decode_field_rows_into(
        rows: Any,
        idx: CatalogIndex,
        *,
        has_sentinels: bool = True,
    ) -> None:
        """Unpack compact field rows directly into field_by_scope, field_by_reg, and field_global."""
        if not isinstance(rows, list):
            raise ValueError("Expected list for encoded field rows")
        by_scope = idx.field_by_scope
        by_reg = idx.field_by_reg
        by_global = idx.field_global
        s2f = _SENTINEL_TO_FLOAT
        skey = _FLOAT_SENTINEL_KEY
        for row in rows:
            reg, univ, delay, fid, did, cat, ftype, cov, dcov, ac, uc, pbv = row
            if has_sentinels:
                if type(cov) is dict:
                    cov = s2f[cov[skey]]
                if type(dcov) is dict:
                    dcov = s2f[dcov[skey]]
                if type(ac) is dict:
                    ac = s2f[ac[skey]]
                if type(uc) is dict:
                    uc = s2f[uc[skey]]
            rec = {
                "id": fid,
                "dataset": did,
                "category": cat,
                "type": ftype,
                "coverage": cov,
                "dateCoverage": dcov,
                "alphaCount": ac,
                "userCount": uc,
                "pbvkxvd": pbv,
            }
            by_scope[(reg, univ, delay, fid)] = rec
            if (reg, fid) not in by_reg or delay == 1:
                by_reg[(reg, fid)] = rec
            if fid not in by_global or reg == "GLB":
                by_global[fid] = rec

    @staticmethod
    def _build_ds_field_stats(field_by_scope: dict[tuple[str, str, int, str], dict[str, Any]]) -> dict[tuple[str, str, int, str], dict[str, Any]]:
        stats: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        for (reg, univ, delay, _fid), fm in field_by_scope.items():
            did = fm.get("dataset") or ""
            if not did:
                continue
            key = (reg, univ, delay, did)
            st = stats.get(key)
            if st is None:
                st = {"n_matrix": 0, "n_vector": 0, "max_cov": 0.0, "min_ac": 1e9}
                stats[key] = st
            ftype = fm.get("type")
            if ftype == "MATRIX":
                st["n_matrix"] += 1
            elif ftype == "VECTOR":
                st["n_vector"] += 1
            c = fm.get("coverage")
            if c is not None and math.isfinite(c) and c > st["max_cov"]:
                st["max_cov"] = c
            ac = fm.get("alphaCount")
            if ac is not None and math.isfinite(ac) and ac < st["min_ac"]:
                st["min_ac"] = ac
        return stats

    @staticmethod
    def _write_fast_caches(research_dir: Path, sig: tuple[int, int], idx: CatalogIndex) -> None:
        """Persist dataset summary JSON + indexed SQLite field lookup table."""
        ds_summary_json = research_dir / "cache" / "catalog_ds_summary.json"
        fields_db = research_dir / "cache" / "catalog_fields.sqlite"
        if not idx.ds_field_stats and idx.field_by_scope:
            idx.ds_field_stats = CatalogIndex._build_ds_field_stats(idx.field_by_scope)
        scoped_dids = {did for (_reg, _univ, _delay, did) in idx.ds_by_scope}
        extra_ds_global = {
            str(did): _sanitize_record_floats(rec)
            for did, rec in idx.ds_global.items()
            if did not in scoped_dids and isinstance(rec, dict)
        }
        summary_payload: dict[str, Any] = {
            "format_version": _CATALOG_CACHE_FORMAT_VERSION,
            "sig": [int(sig[0]), int(sig[1])],
            "ds_by_scope": CatalogIndex._encode_scoped_records(idx.ds_by_scope),
            "ds_field_stats": CatalogIndex._encode_scoped_records(idx.ds_field_stats),
        }
        if extra_ds_global:
            summary_payload["ds_global_extra"] = extra_ds_global
        try:
            _write_json_atomic(ds_summary_json, summary_payload, pre_sanitized=True)
        except OSError:
            pass

        if idx.field_by_scope:
            tmp_db = fields_db.with_suffix(".sqlite.tmp")
            try:
                tmp_db.unlink(missing_ok=True)
                con = sqlite3.connect(str(tmp_db))
                con.execute("PRAGMA synchronous=OFF")
                con.execute("PRAGMA journal_mode=OFF")
                con.execute(
                    "CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)"
                )
                con.execute(
                    "CREATE TABLE fields ("
                    "field_id TEXT NOT NULL, region TEXT NOT NULL, universe TEXT NOT NULL, delay INTEGER NOT NULL,"
                    "dataset TEXT, category TEXT, type TEXT, coverage REAL, date_coverage REAL,"
                    "alpha_count REAL, user_count REAL, pbvkxvd INTEGER)"
                )
                con.execute("INSERT INTO meta VALUES ('sig', ?)", (f"{sig[0]}:{sig[1]}",))
                rows = [
                    (
                        fid, reg, univ, int(delay),
                        fm.get("dataset") or "", fm.get("category") or "", fm.get("type") or "",
                        None if not math.isfinite(fm.get("coverage", math.nan)) else float(fm["coverage"]),
                        None if not math.isfinite(fm.get("dateCoverage", math.nan)) else float(fm["dateCoverage"]),
                        float(fm.get("alphaCount") or 0.0),
                        float(fm.get("userCount") or 0.0),
                        1 if fm.get("pbvkxvd") else 0,
                    )
                    for (reg, univ, delay, fid), fm in idx.field_by_scope.items()
                ]
                con.executemany("INSERT INTO fields VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
                con.execute("CREATE INDEX idx_fields_fid ON fields(field_id)")
                con.commit()
                con.close()
                tmp_db.replace(fields_db)
            except Exception:
                tmp_db.unlink(missing_ok=True)
        idx._fast_caches_sig = sig

    @classmethod
    def load_fast(cls, research_dir: Path) -> CatalogIndex:
        """Ultra-fast (<0.01s) catalog loader for score-spec / recommend using summary JSON + SQLite."""
        meta_root = research_dir / "cache" / "metadata"
        ds_dir = meta_root / "datasets"
        df_dir = meta_root / "datafields"
        sig = (
            ds_dir.stat().st_mtime_ns if ds_dir.is_dir() else 0,
            df_dir.stat().st_mtime_ns if df_dir.is_dir() else 0,
        )
        ds_summary_json = research_dir / "cache" / "catalog_ds_summary.json"
        fields_db = research_dir / "cache" / "catalog_fields.sqlite"
        if ds_summary_json.is_file() and fields_db.is_file():
            try:
                raw = ds_summary_json.read_bytes()
                has_sentinels = _FLOAT_SENTINEL_BYTES in raw
                obj = _fast_loads(raw)
                if (
                    isinstance(obj, dict)
                    and obj.get("format_version") == _CATALOG_CACHE_FORMAT_VERSION
                    and isinstance(obj.get("sig"), list)
                    and tuple(obj["sig"]) == sig
                ):
                    idx = cls()
                    idx.ds_by_scope = cls._decode_scoped_records(
                        obj["ds_by_scope"], restore_floats=has_sentinels
                    )
                    idx.ds_by_reg, idx.ds_global = cls._rebuild_ds_views(idx.ds_by_scope)
                    extra_global = obj.get("ds_global_extra")
                    if isinstance(extra_global, dict):
                        for did, rec in extra_global.items():
                            if isinstance(rec, dict):
                                idx.ds_global[str(did)] = (
                                    _restore_record_floats_inplace(rec) if has_sentinels else rec
                                )
                    idx.ds_field_stats = cls._decode_scoped_records(
                        obj.get("ds_field_stats") or [], restore_floats=has_sentinels
                    )
                    idx._fast_caches_sig = sig
                    idx._sqlite_conn = sqlite3.connect(f"file:{fields_db}?mode=ro", uri=True, timeout=10)
                    return idx
            except Exception:
                pass
        # One-time build of fast caches from full index
        full_idx = cls.load(research_dir)
        if full_idx._fast_caches_sig != sig:
            cls._write_fast_caches(research_dir, sig, full_idx)
        if fields_db.is_file():
            full_idx._sqlite_conn = sqlite3.connect(f"file:{fields_db}?mode=ro", uri=True, timeout=10)
        return full_idx

    @staticmethod
    def _parse_dataset_record(it: Any) -> tuple[tuple[str, str, int, str], dict[str, Any]] | None:
        """Normalize a raw dataset JSON item into ``((reg, univ, delay, did), rec)``."""
        if not isinstance(it, dict) or not it.get("id"):
            return None
        did = str(it["id"])
        reg = str(it.get("region") or "").upper()
        univ = str(it.get("universe") or "").upper()
        delay = int(it.get("delay") if it.get("delay") is not None else 1)
        cat_raw = it.get("category")
        cat = str(cat_raw.get("id") if isinstance(cat_raw, dict) else (cat_raw or "unknown")).lower()
        themes = [
            str(t.get("id") if isinstance(t, dict) else t)
            for t in (it.get("themes") or [])
        ]
        rec = {
            "id": did,
            "name": str(it.get("name") or did),
            "region": reg,
            "universe": univ,
            "delay": delay,
            "category": cat,
            "underutilized": bool(it.get("underutilized")),
            "pbvkxvd": "PBVkxVD" in themes,
            "themes": themes,
            "alphaCount": float(it.get("alphaCount") or 0),
            "userCount": float(it.get("userCount") or 0),
            "fieldCount": int(it.get("fieldCount") or 0),
            "coverage": float(it.get("coverage")) if it.get("coverage") is not None else math.nan,
            "dateCoverage": float(it.get("dateCoverage")) if it.get("dateCoverage") is not None else math.nan,
            "pyramidMultiplier": float(it.get("pyramidMultiplier") or 1.0),
            "valueScore": float(it.get("valueScore") or 0.0),
        }
        return (reg, univ, delay, did), rec

    @classmethod
    def load(cls, research_dir: Path, force: bool = False) -> CatalogIndex:
        """Load full catalog index from safe JSON cache or rebuild from `cache/metadata/`."""
        meta_root = research_dir / "cache" / "metadata"
        cache_json = research_dir / "cache" / "catalog_index_cache.json"
        ds_dir = meta_root / "datasets"
        df_dir = meta_root / "datafields"
        sig = (
            ds_dir.stat().st_mtime_ns if ds_dir.is_dir() else 0,
            df_dir.stat().st_mtime_ns if df_dir.is_dir() else 0,
        )
        if not force and cache_json.is_file():
            try:
                raw = cache_json.read_bytes()
                has_sentinels = _FLOAT_SENTINEL_BYTES in raw
                cached = _fast_loads(raw)
                del raw
                if (
                    isinstance(cached, dict)
                    and cached.get("format_version") == _CATALOG_CACHE_FORMAT_VERSION
                    and isinstance(cached.get("sig"), list)
                    and tuple(cached["sig"]) == sig
                ):
                    idx = cls()
                    idx.ds_by_scope = cls._decode_scoped_records(
                        cached["ds_by_scope"], restore_floats=has_sentinels
                    )
                    idx.ds_by_reg, idx.ds_global = cls._rebuild_ds_views(idx.ds_by_scope)
                    idx.ds_field_stats = cls._decode_scoped_records(
                        cached.get("ds_field_stats") or [], restore_floats=has_sentinels
                    )
                    field_rows = cached.pop("field_by_scope")
                    del cached
                    cls._decode_field_rows_into(field_rows, idx, has_sentinels=has_sentinels)
                    del field_rows
                    return idx
            except Exception:
                pass

        idx = cls()

        # 1. Datasets JSONs
        if ds_dir.is_dir():
            for f in sorted(ds_dir.glob("*.json")):
                try:
                    obj = _fast_loads(f.read_bytes())
                except Exception:
                    continue
                pay = obj.get("payload")
                items = pay.get("results", []) if isinstance(pay, dict) else (pay if isinstance(pay, list) else [])
                for it in items:
                    parsed = cls._parse_dataset_record(it)
                    if parsed is None:
                        continue
                    scope_key, rec = parsed
                    reg, _univ, delay, did = scope_key
                    idx.ds_by_scope[scope_key] = rec
                    if (reg, did) not in idx.ds_by_reg or delay == 1:
                        idx.ds_by_reg[(reg, did)] = rec
                    if did not in idx.ds_global or reg == "GLB":
                        idx.ds_global[did] = rec

        # Also check singular dataset/ files
        ds_sing = meta_root / "dataset"
        if ds_sing.is_dir():
            for f in sorted(ds_sing.glob("*.json")):
                try:
                    obj = _fast_loads(f.read_bytes())
                    it = obj.get("payload", obj)
                    parsed = cls._parse_dataset_record(it)
                    if parsed is None:
                        continue
                    scope_key, rec = parsed
                    if scope_key in idx.ds_by_scope:
                        continue
                    reg, _univ, _delay, did = scope_key
                    idx.ds_by_scope[scope_key] = rec
                    idx.ds_by_reg.setdefault((reg, did), rec)
                    idx.ds_global.setdefault(did, rec)
                except Exception:
                    continue

        # 2. Datafields Parquets
        df_dir = meta_root / "datafields"
        if df_dir.is_dir():
            for p in sorted(df_dir.glob("*.parquet")):
                try:
                    schema = pl.read_parquet_schema(p)
                    if "id" not in schema:
                        continue
                    want = [c for c in ("id", "dataset", "category", "region", "delay", "universe",
                                        "type", "dateCoverage", "coverage", "userCount", "alphaCount", "themes")
                            if c in schema]
                    frame = pl.read_parquet(p, columns=want)
                    if frame.is_empty():
                        continue
                    cols = frame.to_dict(as_series=False)
                    n = len(cols["id"])
                    ids = cols["id"]
                    dss = cols.get("dataset") or [None] * n
                    cats = cols.get("category") or [None] * n
                    regs = cols.get("region") or [""] * n
                    univs = cols.get("universe") or [""] * n
                    delays = cols.get("delay") or [1] * n
                    types = cols.get("type") or [""] * n
                    dcovs = cols.get("dateCoverage") or [None] * n
                    covs = cols.get("coverage") or [None] * n
                    acnts = cols.get("alphaCount") or [0] * n
                    ucnts = cols.get("userCount") or [0] * n
                    thms = cols.get("themes") or [None] * n

                    for i in range(n):
                        fid = ids[i]
                        if not fid:
                            continue
                        ds_v = dss[i]
                        did = ds_v.get("id") if isinstance(ds_v, dict) else (str(ds_v) if ds_v else "")
                        cat_v = cats[i]
                        cat = str(cat_v.get("id") if isinstance(cat_v, dict) else (cat_v or "")).lower()
                        reg = str(regs[i] or "").upper()
                        univ = str(univs[i] or "").upper()
                        delay = int(delays[i]) if delays[i] is not None else 1
                        ftype = str(types[i] or "").upper()
                        tlist = thms[i] or []
                        has_pbv = any((t.get("id") if isinstance(t, dict) else t) == "PBVkxVD" for t in tlist) if isinstance(tlist, list) else False
                        rec = {
                            "id": fid,
                            "dataset": did,
                            "category": cat,
                            "type": ftype,
                            "coverage": float(covs[i]) if covs[i] is not None else math.nan,
                            "dateCoverage": float(dcovs[i]) if dcovs[i] is not None else math.nan,
                            "alphaCount": float(acnts[i]) if acnts[i] is not None else 0.0,
                            "userCount": float(ucnts[i]) if ucnts[i] is not None else 0.0,
                            "pbvkxvd": has_pbv,
                        }
                        idx.field_by_scope[(reg, univ, delay, fid)] = rec
                        if (reg, fid) not in idx.field_by_reg or delay == 1:
                            idx.field_by_reg[(reg, fid)] = rec
                        if fid not in idx.field_global or reg == "GLB":
                            idx.field_global[fid] = rec
                except Exception:
                    continue

        try:
            idx.ds_field_stats = cls._build_ds_field_stats(idx.field_by_scope)
            _write_json_atomic(
                cache_json,
                {
                    "format_version": _CATALOG_CACHE_FORMAT_VERSION,
                    "sig": [int(sig[0]), int(sig[1])],
                    "ds_by_scope": cls._encode_scoped_records(idx.ds_by_scope),
                    "ds_field_stats": cls._encode_scoped_records(idx.ds_field_stats),
                    "field_by_scope": cls._encode_field_rows(idx.field_by_scope),
                },
                pre_sanitized=True,
            )
            cls._write_fast_caches(research_dir, sig, idx)
            idx._fast_caches_sig = sig
        except OSError:
            pass
        return idx

    def lookup_field(self, field_id: str, region: str = "", universe: str = "", delay: int = 1) -> dict[str, Any] | None:
        r = (region or "").upper()
        u = (universe or "").upper()
        if self.field_by_scope:
            return (
                self.field_by_scope.get((r, u, delay, field_id))
                or self.field_by_reg.get((r, field_id))
                or self.field_global.get(field_id)
            )
        if self._sqlite_conn is not None:
            ckey = (r, u, int(delay), field_id)
            if ckey in self._field_lru:
                return self._field_lru[ckey]
            rows = self._sqlite_conn.execute(
                "SELECT region, universe, delay, dataset, category, type, coverage, date_coverage, alpha_count, user_count, pbvkxvd "
                "FROM fields WHERE field_id = ?",
                (field_id,),
            ).fetchall()
            best = None
            best_prio = -1
            for row in rows:
                rr, ru, rd = row[0], row[1], int(row[2])
                if rr == r and ru == u and rd == int(delay):
                    prio = 5
                elif rr == r and rd == 1:
                    prio = 4
                elif rr == r:
                    prio = 3
                elif rr == "GLB":
                    prio = 2
                else:
                    prio = 1
                if prio > best_prio:
                    best_prio = prio
                    best = {
                        "id": field_id,
                        "dataset": row[3] or "",
                        "category": row[4] or "",
                        "type": row[5] or "",
                        "coverage": float(row[6]) if row[6] is not None else math.nan,
                        "dateCoverage": float(row[7]) if row[7] is not None else math.nan,
                        "alphaCount": float(row[8]) if row[8] is not None else 0.0,
                        "userCount": float(row[9]) if row[9] is not None else 0.0,
                        "pbvkxvd": bool(row[10]),
                    }
            self._field_lru[ckey] = best
            return best
        return None

    def lookup_dataset(self, ds_id: str, region: str = "", universe: str = "", delay: int = 1) -> dict[str, Any] | None:
        if not ds_id:
            return None
        r = (region or "").upper()
        u = (universe or "").upper()
        return (
            self.ds_by_scope.get((r, u, delay, ds_id))
            or self.ds_by_reg.get((r, ds_id))
            or self.ds_global.get(ds_id)
        )

    def resolve_expression_meta(
        self, fields: list[str], region: str, universe: str, delay: int = 1
    ) -> dict[str, Any]:
        datasets: list[str] = []
        seen_ds: set[str] = set()
        f_ac: list[float] = []
        f_cov: list[float] = []
        f_dcov: list[float] = []
        has_vec = 0
        f_pbv = False

        for fid in fields:
            meta = self.lookup_field(fid, region, universe, delay)
            if meta:
                did = meta.get("dataset") or ""
                if did and did not in seen_ds:
                    seen_ds.add(did)
                    datasets.append(did)
                if meta.get("alphaCount") is not None:
                    f_ac.append(float(meta["alphaCount"]))
                if meta.get("coverage") is not None and math.isfinite(meta["coverage"]):
                    f_cov.append(float(meta["coverage"]))
                if meta.get("dateCoverage") is not None and math.isfinite(meta["dateCoverage"]):
                    f_dcov.append(float(meta["dateCoverage"]))
                if meta.get("type") == "VECTOR":
                    has_vec = 1
                if meta.get("pbvkxvd"):
                    f_pbv = True
            else:
                # Fallback heuristic prefix mapping for common families when uncached
                did = _infer_dataset_from_field(fid)
                if did and did not in seen_ds:
                    seen_ds.add(did)
                    datasets.append(did)

        non_pv_ds = [d for d in datasets if d not in PV_DATASETS]
        primary_ds = non_pv_ds[0] if non_pv_ds else (datasets[0] if datasets else "unknown")
        n_datasets = len(datasets)
        is_single_dataset = int(n_datasets == 1 and primary_ds != "unknown")

        ds_meta = self.lookup_dataset(primary_ds, region, universe, delay)
        if ds_meta:
            ds_cat = ds_meta["category"]
            ds_ac = ds_meta["alphaCount"]
            ds_uc = ds_meta["userCount"]
            ds_cov = ds_meta["coverage"]
            ds_dcov = ds_meta["dateCoverage"]
            ds_uu = int(ds_meta["underutilized"])
            ds_pbv = int(ds_meta["pbvkxvd"] or f_pbv)
            ds_pmult = ds_meta["pyramidMultiplier"]
            ds_vscore = ds_meta["valueScore"]
        else:
            ds_cat = "unknown"
            ds_ac = math.nan
            ds_uc = math.nan
            ds_cov = math.nan
            ds_dcov = math.nan
            ds_uu = 0
            ds_pbv = int(f_pbv)
            ds_pmult = 1.0
            ds_vscore = 0.0

        return {
            "primary_dataset": primary_ds,
            "datasets_str": ",".join(datasets),
            "n_datasets": n_datasets,
            "is_single_dataset": is_single_dataset,
            "ds_category": ds_cat,
            "ds_alpha_count": ds_ac,
            "ds_user_count": ds_uc,
            "ds_coverage": ds_cov,
            "ds_date_coverage": ds_dcov,
            "ds_underutilized": ds_uu,
            "ds_pbvkxvd": ds_pbv,
            "ds_pyramid_mult": ds_pmult,
            "ds_value_score": ds_vscore,
            "field_alpha_count_max": max(f_ac) if f_ac else math.nan,
            "field_alpha_count_mean": float(np.mean(f_ac)) if f_ac else math.nan,
            "field_coverage_min": min(f_cov) if f_cov else math.nan,
            "field_date_coverage_min": min(f_dcov) if f_dcov else math.nan,
            "field_has_vector": has_vec,
        }


_PREFIX_DS_MAP = [
    ("tm_", "techindi_model"),
    ("anl10_", "analyst10"), ("anl11_", "analyst11"), ("anl14_", "analyst14"),
    ("anl4_", "analyst4"), ("anl45_", "analyst45"), ("anl47_", "analyst47"),
    ("anl69_", "analyst69"), ("anl93_", "analyst93"),
    ("fnd2_", "fundamental2"), ("fnd6_", "fundamental6"), ("fnd17_", "fundamental17"),
    ("fnd21_", "fundamental21"), ("fnd23_", "fundamental23"), ("fnd27_", "fundamental27"),
    ("fnd28_", "fundamental28"), ("fnd72_", "fundamental72"), ("fnd90_", "fundamental90"),
    ("fnd94_", "fundamental94"),
    ("mdl26_", "model26"), ("mdl28_", "model28"), ("mdl29_", "model29"),
    ("mdl30_", "model30"), ("mdl31_", "model31"), ("mdl36_", "model36"),
    ("mdl50_", "model50"), ("mdl77_", "model77"), ("mdl109_", "model109"),
    ("mdl110_", "model110"), ("mdl175_", "model175"), ("mdl264_", "model264"),
    ("nws7_", "news7"), ("nws29_", "news29"), ("nws31_", "news31"),
    ("nws46_", "news46"), ("nws48_", "news48"), ("nws50_", "news50"),
    ("nws79_", "news79"), ("nws84_", "news84"), ("nws85_", "news85"),
    ("snt21_", "sentiment21"), ("snt22_", "sentiment22"), ("snt23_", "sentiment23"),
    ("snt27_", "sentiment27"),
    ("rsk60_", "risk60"), ("rsk62_", "risk62"), ("rsk68_", "risk68"),
    ("rsk70_", "risk70"), ("rsk72_", "risk72"),
    ("oth419_", "other419"), ("oth432_", "other432"), ("oth455_", "other455"),
    ("oth460_", "other460"), ("oth466_", "other466"), ("oth496_", "other496"),
    ("oth551_", "other551"), ("oth561_", "other561"),
    ("ins", "institutions6"),
]
_PV_FIELDS = frozenset({
    "close", "open", "high", "low", "volume", "vwap", "returns", "adv20", "adv60",
    "cap", "sharesout", "dividend", "historical_volatility_10", "historical_volatility_20",
    "historical_volatility_60", "historical_volatility_120", "historical_volatility_180",
})


def _infer_dataset_from_field(fid: str) -> str:
    fl = fid.lower()
    if fl in _PV_FIELDS:
        return "pv1"
    for pfx, ds in _PREFIX_DS_MAP:
        if fl.startswith(pfx):
            return ds
    return ""


# ---------------------------------------------------------------------------
# Data Normalization & Multi-Source Unified Ingestion
# ---------------------------------------------------------------------------

def _norm_turnover_pct(v: Any) -> float:
    x = _safe_float(v)
    if not math.isfinite(x):
        return math.nan
    # alpha-registry stores fraction (0.15 = 15%), ledgers store percent (15.0)
    return x * 100.0 if abs(x) <= 1.5 else x


def _norm_margin_bps(v: Any) -> float:
    x = _safe_float(v)
    if not math.isfinite(x):
        return math.nan
    # alpha-registry stores fraction (0.0012 = 12 bps), ledgers store bps (12.0)
    if x == 0.0:
        return 0.0
    return x * 10000.0 if abs(x) < 0.25 else x


def _extract_checks_dict(checks: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(checks, list):
        tmp = {}
        for item in checks:
            if isinstance(item, dict) and item.get("name"):
                tmp[item["name"]] = item
        checks = tmp
    if not isinstance(checks, dict):
        return out

    def _val(name: str) -> float:
        c = checks.get(name)
        if isinstance(c, dict):
            return _safe_float(c.get("value"))
        return math.nan

    def _res(name: str) -> str:
        c = checks.get(name)
        if isinstance(c, dict):
            return str(c.get("expected_result") or c.get("result") or "").upper()
        return ""

    out["prod_corr"] = _val("PROD_CORRELATION")
    out["self_corr"] = _val("SELF_CORRELATION")
    out["cluster_test"] = _val("CLUSTER_TEST")
    out["pool_orth"] = _val("POOL_ORTHOGONAL")
    out["sharpe_2y"] = _val("LOW_2Y_SHARPE")
    out["sub_univ_sharpe"] = _val("LOW_SUB_UNIVERSE_SHARPE")
    out["glb_amer_sharpe"] = _val("LOW_GLB_AMER_SHARPE")
    out["glb_emea_sharpe"] = _val("LOW_GLB_EMEA_SHARPE")
    out["glb_apac_sharpe"] = _val("LOW_GLB_APAC_SHARPE")
    out["prod_res"] = _res("PROD_CORRELATION")
    out["clust_res"] = _res("CLUSTER_TEST")

    mt = checks.get("MATCHES_THEMES")
    if isinstance(mt, dict):
        tids = []
        max_mult = 1.0
        for th in mt.get("themes") or []:
            if isinstance(th, dict) and th.get("id"):
                tids.append(str(th["id"]))
                m = _safe_float(th.get("multiplier"))
                if math.isfinite(m) and m > max_mult:
                    max_mult = m
        out["matched_themes"] = ",".join(sorted(set(tids)))
        out["matched_theme_mult"] = max_mult
    return out


def _merge_record(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Merge src into dst, preserving richest/non-null metrics, checks, and submitted status."""
    # Status priority: ACTIVE > SUBMITTED > UNSUBMITTED
    st_prio = {"ACTIVE": 3, "SUBMITTED": 2, "UNSUBMITTED": 1, "": 0}
    s_old = str(dst.get("status") or "").upper()
    s_new = str(src.get("status") or "").upper()
    if st_prio.get(s_new, 0) > st_prio.get(s_old, 0):
        dst["status"] = s_new
    if src.get("is_submitted"):
        dst["is_submitted"] = True

    # Prefer non-empty expression & settings
    for k in ("expression", "region", "universe", "neutralization", "nan_handling", "tag", "mode", "ts"):
        if src.get(k) and not dst.get(k):
            dst[k] = src[k]
    if src.get("mode") == "FULL" and dst.get("mode") != "FULL":
        dst["mode"] = "FULL"
    if src.get("expression") and len(str(src["expression"])) > len(str(dst.get("expression") or "")):
        dst["expression"] = src["expression"]

    # Prefer finite numeric metrics (update if dst is NaN or src is FULL replacing QUICK)
    for k in ("delay", "decay", "truncation", "sharpe", "fitness", "turnover_pct", "margin_bps",
              "te_sharpe", "te_pct", "local_prod_est", "local_prod_proj", "local_self_max",
              "local_self_same_region", "nfail"):
        sv = src.get(k)
        if sv is not None and not (isinstance(sv, float) and not math.isfinite(sv)):
            dv = dst.get(k)
            if dv is None or (isinstance(dv, float) and not math.isfinite(dv)):
                dst[k] = sv

    # Live checks: always fill if missing, or overwrite with newer live check
    for k in ("prod_corr", "self_corr", "cluster_test", "pool_orth", "sharpe_2y",
              "sub_univ_sharpe", "glb_amer_sharpe", "glb_emea_sharpe", "glb_apac_sharpe",
              "matched_theme_mult"):
        sv = src.get(k)
        if sv is not None and isinstance(sv, (int, float)) and math.isfinite(float(sv)):
            if dst.get(k) is None or not math.isfinite(float(dst.get(k, math.nan))) or src.get("_is_live_check"):
                dst[k] = float(sv)

    for k in ("matched_themes", "prod_res", "clust_res", "fails_str"):
        if src.get(k):
            if not dst.get(k) or src.get("_is_live_check"):
                dst[k] = src[k]
    if src.get("has_metadata_desc"):
        dst["has_metadata_desc"] = True
    if src.get("source"):
        dst["sources"].add(src["source"])


def ingest_all_history(research_dir: Path, verbose: bool = True) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Scan all historical sources, deduplicate by alpha_id, parse FASTEXPR, join catalog."""
    t0 = time.time()
    known_ops = load_known_operators(research_dir)
    if verbose:
        print(f"[build] Loading catalog metadata ({research_dir / 'cache' / 'metadata'})...")
    catalog = CatalogIndex.load(research_dir)
    if verbose:
        print(f"[build] Catalog loaded in {time.time()-t0:.1f}s: "
              f"{len(catalog.ds_by_scope)} scoped datasets, {len(catalog.field_by_scope)} scoped datafields")

    records: dict[str, dict[str, Any]] = {}
    stats = Counter()

    def _get_or_init(aid: str) -> dict[str, Any]:
        rec = records.get(aid)
        if rec is None:
            rec = {
                "alpha_id": aid, "status": "UNSUBMITTED", "is_submitted": False,
                "expression": "", "region": "", "universe": "", "delay": 1,
                "neutralization": "", "decay": math.nan, "truncation": math.nan,
                "nan_handling": "", "mode": "", "tag": "", "ts": "",
                "sharpe": math.nan, "fitness": math.nan, "turnover_pct": math.nan,
                "margin_bps": math.nan, "te_sharpe": math.nan, "te_pct": math.nan,
                "nfail": -1, "fails_str": "",
                "local_prod_est": math.nan, "local_prod_proj": math.nan,
                "local_self_max": math.nan, "local_self_same_region": math.nan,
                "prod_corr": math.nan, "self_corr": math.nan, "cluster_test": math.nan,
                "pool_orth": math.nan, "sharpe_2y": math.nan, "sub_univ_sharpe": math.nan,
                "glb_amer_sharpe": math.nan, "glb_emea_sharpe": math.nan, "glb_apac_sharpe": math.nan,
                "prod_res": "", "clust_res": "", "matched_themes": "", "matched_theme_mult": 1.0,
                "has_metadata_desc": False, "sources": set(),
            }
            records[aid] = rec
        return rec

    # 1. alpha-registry.jsonl (streamed)
    reg_path = research_dir / "alpha-registry.jsonl"
    if reg_path.is_file():
        with open(reg_path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                stats["raw_registry_lines"] += 1
                try:
                    obj = _fast_loads(line)
                except Exception:
                    continue
                aid = obj.get("alpha_id") or obj.get("id")
                if not aid or not isinstance(aid, str):
                    continue
                st = str(obj.get("status") or "UNSUBMITTED").upper()
                sett = obj.get("settings") or {}
                met = obj.get("metrics") or {}
                chk = _extract_checks_dict(obj.get("checks"))
                fails = obj.get("failing_checks") or []
                tp = str(sett.get("testPeriod") or "")
                mode = "QUICK" if tp and tp.upper() not in ("P0Y0M", "P0Y", "NONE") else "FULL"
                src = {
                    "status": st,
                    "is_submitted": st in ("ACTIVE", "SUBMITTED"),
                    "expression": obj.get("expression") or "",
                    "region": str(sett.get("region") or obj.get("region") or "").upper(),
                    "universe": str(sett.get("universe") or "").upper(),
                    "delay": int(sett.get("delay")) if sett.get("delay") is not None else 1,
                    "neutralization": str(sett.get("neutralization") or "").upper(),
                    "decay": _safe_float(sett.get("decay")),
                    "truncation": _safe_float(sett.get("truncation")),
                    "nan_handling": str(sett.get("nanHandling") or "").upper(),
                    "mode": mode,
                    "ts": str(obj.get("recorded_at") or ""),
                    "sharpe": _safe_float(met.get("sharpe")),
                    "fitness": _safe_float(met.get("fitness")),
                    "turnover_pct": _norm_turnover_pct(met.get("turnover")),
                    "margin_bps": _norm_margin_bps(met.get("margin")),
                    "nfail": len(fails) if isinstance(fails, list) else -1,
                    "fails_str": ",".join(str(x) for x in fails) if isinstance(fails, list) else "",
                    "source": "registry",
                    **chk,
                }
                _merge_record(_get_or_init(aid), src)

    # 2. Platform snapshot sidecar (confirmed ACTIVE IDs)
    snap_path = research_dir / "alpha-registry.jsonl.platform.json"
    if snap_path.is_file():
        try:
            snap = _fast_loads(snap_path.read_bytes())
            for key in ("member_ids", "confirmed_alpha_ids", "active_ids"):
                for item in snap.get(key) or []:
                    aid = item.get("id") if isinstance(item, dict) else item
                    if isinstance(aid, str) and aid:
                        rec = _get_or_init(aid)
                        rec["status"] = "ACTIVE"
                        rec["is_submitted"] = True
                        stats["platform_active_marks"] += 1
        except Exception:
            pass

    # 3. All wave ledgers (`specs/**/*ledger*.jsonl` + top-level `*ledger*.jsonl`)
    ledger_set: set[Path] = set()
    if (research_dir / "specs").is_dir():
        ledger_set.update((research_dir / "specs").rglob("*ledger*.jsonl"))
    ledger_set.update(research_dir.glob("*ledger*.jsonl"))
    if (research_dir / "breadth-20261123").is_dir():
        ledger_set.update((research_dir / "breadth-20261123").rglob("*ledger*.jsonl"))
    ledger_files = sorted(p for p in ledger_set if p.name != "superalpha-ledger.jsonl")
    stats["ledger_files"] = len(ledger_files)
    for lp in ledger_files:
        try:
            with open(lp, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    stats["raw_ledger_lines"] += 1
                    try:
                        r = _fast_loads(line)
                    except Exception:
                        continue
                    aid = r.get("id") or r.get("alpha_id")
                    if not aid or not isinstance(aid, str):
                        continue
                    fails = r.get("fails") or []
                    src = {
                        "expression": r.get("expr") or r.get("expression") or "",
                        "region": str(r.get("reg") or r.get("region") or "").upper(),
                        "universe": str(r.get("univ") or r.get("universe") or "").upper(),
                        "delay": int(r.get("delay")) if r.get("delay") is not None else 1,
                        "neutralization": str(r.get("neu") or r.get("neutralization") or "").upper(),
                        "decay": _safe_float(r.get("dec") if "dec" in r else r.get("decay")),
                        "truncation": _safe_float(r.get("trunc") if "trunc" in r else r.get("truncation")),
                        "nan_handling": str(r.get("nanHandling") or "").upper(),
                        "mode": str(r.get("mode") or "").upper(),
                        "tag": str(r.get("tag") or r.get("label") or ""),
                        "ts": str(r.get("ts") or ""),
                        "sharpe": _safe_float(r.get("S") if "S" in r else r.get("sharpe")),
                        "fitness": _safe_float(r.get("F") if "F" in r else r.get("fitness")),
                        "turnover_pct": _norm_turnover_pct(r.get("TO") if "TO" in r else r.get("turnover")),
                        "margin_bps": _norm_margin_bps(r.get("M") if "M" in r else r.get("margin")),
                        "te_sharpe": _safe_float(r.get("TE")),
                        "te_pct": _safe_float(r.get("TE_pct")),
                        "nfail": int(r["nfail"]) if isinstance(r.get("nfail"), int) else -1,
                        "fails_str": ",".join(str(x) for x in fails) if isinstance(fails, list) else "",
                        "local_prod_est": _safe_float(r.get("local_prod_est")),
                        "local_prod_proj": _safe_float(r.get("local_prod_proj")),
                        "local_self_max": _safe_float(r.get("local_self_max")),
                        "local_self_same_region": _safe_float(r.get("local_self_same_region")),
                        "source": "ledger",
                    }
                    _merge_record(_get_or_init(aid), src)
        except Exception:
            continue

    # 4. Live check JSONs (`specs/**/*check*.json` + `night-*/*check*.json` + top-level `*check*.json`)
    check_files: list[Path] = []
    if (research_dir / "specs").is_dir():
        check_files.extend((research_dir / "specs").rglob("*check*.json"))
    check_files.extend(research_dir.glob("*check*.json"))
    for nd in research_dir.glob("night-*"):
        if nd.is_dir():
            check_files.extend(nd.glob("*check*.json"))
    check_files = sorted(set(check_files))
    stats["check_files"] = len(check_files)
    for cp in check_files:
        try:
            obj = _fast_loads(cp.read_bytes())
        except Exception:
            continue
        items_to_process: list[tuple[str, dict[str, Any]]] = []
        if isinstance(obj, dict) and isinstance(obj.get("data"), dict) and isinstance(obj["data"].get("results"), list):
            for res in obj["data"]["results"]:
                if isinstance(res, dict) and res.get("alpha_id"):
                    items_to_process.append((str(res["alpha_id"]), res))
        elif isinstance(obj, dict) and obj.get("alpha_id") and isinstance(obj.get("checks"), (dict, list)):
            items_to_process.append((str(obj["alpha_id"]), obj))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, dict) and isinstance(k, str) and len(k) in (7, 8, 9):
                    if "checks" in v or "PROD_CORRELATION" in v or "prod" in v:
                        items_to_process.append((k, v))
        elif isinstance(obj, list):
            for res in obj:
                if isinstance(res, dict) and (res.get("alpha_id") or res.get("id")):
                    items_to_process.append((str(res.get("alpha_id") or res.get("id")), res))

        for aid, res in items_to_process:
            stats["raw_check_entries"] += 1
            chk = _extract_checks_dict(res.get("checks") if "checks" in res else res)
            if not any(math.isfinite(chk.get(k, math.nan)) for k in ("prod_corr", "self_corr", "cluster_test", "pool_orth")):
                # Also check shorthand keys
                for sk, dk in (("prod", "prod_corr"), ("self", "self_corr"), ("clust", "cluster_test"),
                               ("cluster", "cluster_test"), ("max_prod", "prod_corr")):
                    v = _safe_float(res.get(sk))
                    if math.isfinite(v):
                        chk[dk] = v
            chk["_is_live_check"] = True
            chk["source"] = "live_check"
            if res.get("region"):
                chk["region"] = str(res["region"]).upper()
            _merge_record(_get_or_init(aid), chk)

    # 5. prod-anchors.json
    pa_path = research_dir / "prod-anchors.json"
    if pa_path.is_file():
        try:
            pa = _fast_loads(pa_path.read_bytes())
            anchors = pa.get("anchors") if isinstance(pa, dict) else {}
            if isinstance(anchors, dict):
                for aid, info in anchors.items():
                    if not isinstance(info, dict):
                        continue
                    mp = _safe_float(info.get("max_prod"))
                    if math.isfinite(mp):
                        stats["prod_anchors_merged"] += 1
                        _merge_record(_get_or_init(aid), {"prod_corr": mp, "source": "prod_anchors"})
        except Exception:
            pass

    # 6. metadata-log.jsonl
    ml_path = research_dir / "metadata-log.jsonl"
    if ml_path.is_file():
        try:
            with open(ml_path, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    o = _fast_loads(line)
                    aid = o.get("alpha_id")
                    if aid:
                        stats["metadata_log_lines"] += 1
                        _merge_record(_get_or_init(aid), {"has_metadata_desc": True, "source": "metadata_log"})
        except Exception:
            pass

    if verbose:
        print(f"[build] Merged {stats['raw_registry_lines']} registry + {stats['raw_ledger_lines']} ledger + "
              f"{stats['raw_check_entries']} check + {stats['prod_anchors_merged']} prod-anchor entries "
              f"-> {len(records)} unique alpha_ids in {time.time()-t0:.1f}s")

    # 7. Parse FASTEXPR & join catalog metadata (cache parse per unique expression string!)
    expr_cache: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for aid, r in records.items():
        expr = r["expression"]
        parsed = expr_cache.get(expr)
        if parsed is None:
            parsed = parse_fastexpr(expr, known_ops)
            expr_cache[expr] = parsed

        meta = catalog.resolve_expression_meta(
            parsed["fields"], r["region"], r["universe"], int(r["delay"] or 1)
        )
        is_pp_struct = int(
            parsed["n_charged_ops"] <= 8
            and 1 <= parsed["n_fields"] <= 3
            and int(r["delay"] or 1) == 1
        )
        rows.append({
            "alpha_id": aid,
            "status": r["status"],
            "is_submitted": bool(r["is_submitted"]),
            "region": r["region"] or "OTHER",
            "universe": r["universe"] or "",
            "delay": int(r["delay"] or 1),
            "neutralization": r["neutralization"] or "OTHER",
            "decay": float(r["decay"]) if math.isfinite(r["decay"]) else None,
            "truncation": float(r["truncation"]) if math.isfinite(r["truncation"]) else None,
            "nan_handling": r["nan_handling"] or "OFF",
            "mode": r["mode"] or "FULL",
            "tag": r["tag"],
            "ts": r["ts"],
            "expression": expr,
            "sharpe": float(r["sharpe"]) if math.isfinite(r["sharpe"]) else None,
            "fitness": float(r["fitness"]) if math.isfinite(r["fitness"]) else None,
            "turnover_pct": float(r["turnover_pct"]) if math.isfinite(r["turnover_pct"]) else None,
            "margin_bps": float(r["margin_bps"]) if math.isfinite(r["margin_bps"]) else None,
            "te_sharpe": float(r["te_sharpe"]) if math.isfinite(r["te_sharpe"]) else None,
            "te_pct": float(r["te_pct"]) if math.isfinite(r["te_pct"]) else None,
            "nfail": int(r["nfail"]),
            "fails_str": r["fails_str"],
            "local_prod_est": float(r["local_prod_est"]) if math.isfinite(r["local_prod_est"]) else None,
            "local_prod_proj": float(r["local_prod_proj"]) if math.isfinite(r["local_prod_proj"]) else None,
            "local_self_max": float(r["local_self_max"]) if math.isfinite(r["local_self_max"]) else None,
            "local_self_same_region": float(r["local_self_same_region"]) if math.isfinite(r["local_self_same_region"]) else None,
            "prod_corr": float(r["prod_corr"]) if math.isfinite(r["prod_corr"]) else None,
            "self_corr": float(r["self_corr"]) if math.isfinite(r["self_corr"]) else None,
            "cluster_test": float(r["cluster_test"]) if math.isfinite(r["cluster_test"]) else None,
            "pool_orth": float(r["pool_orth"]) if math.isfinite(r["pool_orth"]) else None,
            "sharpe_2y": float(r["sharpe_2y"]) if math.isfinite(r["sharpe_2y"]) else None,
            "sub_univ_sharpe": float(r["sub_univ_sharpe"]) if math.isfinite(r["sub_univ_sharpe"]) else None,
            "glb_amer_sharpe": float(r["glb_amer_sharpe"]) if math.isfinite(r["glb_amer_sharpe"]) else None,
            "glb_emea_sharpe": float(r["glb_emea_sharpe"]) if math.isfinite(r["glb_emea_sharpe"]) else None,
            "glb_apac_sharpe": float(r["glb_apac_sharpe"]) if math.isfinite(r["glb_apac_sharpe"]) else None,
            "matched_themes": r["matched_themes"],
            "matched_theme_mult": float(r["matched_theme_mult"]),
            "has_metadata_desc": bool(r["has_metadata_desc"]),
            "sources": ",".join(sorted(r["sources"])),
            # Structural features
            "n_ops": parsed["n_ops"],
            "n_charged_ops": parsed["n_charged_ops"],
            "n_unique_ops": parsed["n_unique_ops"],
            "n_fields": parsed["n_fields"],
            "n_total_fields_genius": parsed["n_total_fields_genius"],
            "fields_str": ",".join(parsed["fields"][:10]),
            "skeleton_family": parsed["skeleton_family"],
            "has_group_rank": parsed["has_group_rank"],
            "has_group_zscore": parsed["has_group_zscore"],
            "has_zscore": parsed["has_zscore"],
            "has_rank": parsed["has_rank"],
            "has_signed_power": parsed["has_signed_power"],
            "has_surp": parsed["has_surp"],
            "has_ts_decay": parsed["has_ts_decay"],
            "has_if_else": parsed["has_if_else"],
            "has_vec_avg": parsed["has_vec_avg"],
            "has_ts_backfill": parsed["has_ts_backfill"],
            "has_group_backfill": parsed["has_group_backfill"],
            "has_group_mean": parsed["has_group_mean"],
            "has_winsorize": parsed["has_winsorize"],
            "has_ts_rank": parsed["has_ts_rank"],
            "has_ts_zscore": parsed["has_ts_zscore"],
            "has_ts_delta": parsed["has_ts_delta"],
            "is_pp_eligible_struct": is_pp_struct,
            # Catalog metadata
            "primary_dataset": meta["primary_dataset"],
            "datasets_str": meta["datasets_str"],
            "n_datasets": meta["n_datasets"],
            "is_single_dataset": meta["is_single_dataset"],
            "ds_category": meta["ds_category"],
            "ds_alpha_count": float(meta["ds_alpha_count"]) if math.isfinite(meta["ds_alpha_count"]) else None,
            "ds_user_count": float(meta["ds_user_count"]) if math.isfinite(meta["ds_user_count"]) else None,
            "ds_coverage": float(meta["ds_coverage"]) if math.isfinite(meta["ds_coverage"]) else None,
            "ds_date_coverage": float(meta["ds_date_coverage"]) if math.isfinite(meta["ds_date_coverage"]) else None,
            "ds_underutilized": meta["ds_underutilized"],
            "ds_pbvkxvd": meta["ds_pbvkxvd"],
            "ds_pyramid_mult": float(meta["ds_pyramid_mult"]),
            "ds_value_score": float(meta["ds_value_score"]),
            "field_alpha_count_max": float(meta["field_alpha_count_max"]) if math.isfinite(meta["field_alpha_count_max"]) else None,
            "field_alpha_count_mean": float(meta["field_alpha_count_mean"]) if math.isfinite(meta["field_alpha_count_mean"]) else None,
            "field_coverage_min": float(meta["field_coverage_min"]) if math.isfinite(meta["field_coverage_min"]) else None,
            "field_date_coverage_min": float(meta["field_date_coverage_min"]) if math.isfinite(meta["field_date_coverage_min"]) else None,
            "field_has_vector": meta["field_has_vector"],
        })

    unified_schema = {
        "alpha_id": pl.String, "status": pl.String, "is_submitted": pl.Boolean,
        "region": pl.String, "universe": pl.String, "delay": pl.Int32,
        "neutralization": pl.String, "decay": pl.Float64, "truncation": pl.Float64,
        "nan_handling": pl.String, "mode": pl.String, "tag": pl.String, "ts": pl.String,
        "expression": pl.String,
        "sharpe": pl.Float64, "fitness": pl.Float64, "turnover_pct": pl.Float64,
        "margin_bps": pl.Float64, "te_sharpe": pl.Float64, "te_pct": pl.Float64,
        "nfail": pl.Int32, "fails_str": pl.String,
        "local_prod_est": pl.Float64, "local_prod_proj": pl.Float64,
        "local_self_max": pl.Float64, "local_self_same_region": pl.Float64,
        "prod_corr": pl.Float64, "self_corr": pl.Float64, "cluster_test": pl.Float64,
        "pool_orth": pl.Float64, "sharpe_2y": pl.Float64, "sub_univ_sharpe": pl.Float64,
        "glb_amer_sharpe": pl.Float64, "glb_emea_sharpe": pl.Float64, "glb_apac_sharpe": pl.Float64,
        "matched_themes": pl.String, "matched_theme_mult": pl.Float64,
        "has_metadata_desc": pl.Boolean, "sources": pl.String,
        "n_ops": pl.Int32, "n_charged_ops": pl.Int32, "n_unique_ops": pl.Int32,
        "n_fields": pl.Int32, "n_total_fields_genius": pl.Int32,
        "fields_str": pl.String, "skeleton_family": pl.String,
        "has_group_rank": pl.Int8, "has_group_zscore": pl.Int8, "has_zscore": pl.Int8, "has_rank": pl.Int8,
        "has_signed_power": pl.Int8, "has_surp": pl.Int8, "has_ts_decay": pl.Int8, "has_if_else": pl.Int8,
        "has_vec_avg": pl.Int8, "has_ts_backfill": pl.Int8, "has_group_backfill": pl.Int8,
        "has_group_mean": pl.Int8, "has_winsorize": pl.Int8, "has_ts_rank": pl.Int8,
        "has_ts_zscore": pl.Int8, "has_ts_delta": pl.Int8, "is_pp_eligible_struct": pl.Int8,
        "primary_dataset": pl.String, "datasets_str": pl.String, "n_datasets": pl.Int32,
        "is_single_dataset": pl.Int8, "ds_category": pl.String,
        "ds_alpha_count": pl.Float64, "ds_user_count": pl.Float64,
        "ds_coverage": pl.Float64, "ds_date_coverage": pl.Float64,
        "ds_underutilized": pl.Int8, "ds_pbvkxvd": pl.Int8,
        "ds_pyramid_mult": pl.Float64, "ds_value_score": pl.Float64,
        "field_alpha_count_max": pl.Float64, "field_alpha_count_mean": pl.Float64,
        "field_coverage_min": pl.Float64, "field_date_coverage_min": pl.Float64,
        "field_has_vector": pl.Int8,
    }
    df = pl.DataFrame(rows, schema=unified_schema)
    stats["unique_alpha_ids"] = len(df)
    stats["unique_expressions"] = len(expr_cache)
    stats["build_seconds"] = round(time.time() - t0, 2)
    return df, dict(stats)


# ---------------------------------------------------------------------------
# Pure-NumPy Histogram Gradient Boosted Trees (with Sub-Ensemble Variance & Feature Importance)
# ---------------------------------------------------------------------------

class _HistTree:
    """Compact depth-bounded histogram decision tree with exact L2 Newton leaf weights."""

    __slots__ = ("feat", "thresh", "left", "right", "val", "gain")

    def __init__(self, feat: int = -1, thresh: int = 0, left: Any = None, right: Any = None,
                 val: float = 0.0, gain: float = 0.0):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.val = val
        self.gain = gain

    def to_dict(self) -> dict[str, Any]:
        """Serialize this histogram tree node recursively into a JSON-safe dict."""
        data: dict[str, Any] = {
            "feat": int(self.feat),
            "thresh": int(self.thresh),
            "val": float(self.val),
            "gain": float(self.gain),
        }
        if self.left is not None:
            data["left"] = self.left.to_dict()
        if self.right is not None:
            data["right"] = self.right.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _HistTree:
        """Reconstruct a histogram tree node recursively from a dict."""
        return cls(
            feat=int(data["feat"]),
            thresh=int(data["thresh"]),
            left=cls.from_dict(data["left"]) if data.get("left") is not None else None,
            right=cls.from_dict(data["right"]) if data.get("right") is not None else None,
            val=float(data["val"]),
            gain=float(data.get("gain", 0.0)),
        )


def _build_node_hists(
    Xb_cols: list[np.ndarray],
    sub_g: np.ndarray,
    sub_h: np.ndarray | None,
    idx: np.ndarray,
    n_bins: int,
    full_slice: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-feature (grad, hess, count) histograms for a tree node."""
    n_cols = len(Xb_cols)
    g_hists = np.empty((n_cols, n_bins), dtype=np.float64)
    c_hists = np.empty((n_cols, n_bins), dtype=np.int64)
    if sub_h is None:
        for ci, col in enumerate(Xb_cols):
            b = col if full_slice else col[idx]
            g_hists[ci] = np.bincount(b, weights=sub_g, minlength=n_bins)
            c_hists[ci] = np.bincount(b, minlength=n_bins)
        h_hists = c_hists.astype(np.float64)
    else:
        h_hists = np.empty((n_cols, n_bins), dtype=np.float64)
        for ci, col in enumerate(Xb_cols):
            b = col if full_slice else col[idx]
            g_hists[ci] = np.bincount(b, weights=sub_g, minlength=n_bins)
            h_hists[ci] = np.bincount(b, weights=sub_h, minlength=n_bins)
            c_hists[ci] = np.bincount(b, minlength=n_bins)
    return g_hists, h_hists, c_hists


def _fit_hist_tree(
    Xb_cols: list[np.ndarray], g: np.ndarray, h: np.ndarray | None, idx: np.ndarray,
    n_bins: int, max_depth: int, min_leaf: int, reg_lambda: float,
    col_mask: np.ndarray, gain_acc: np.ndarray, depth: int = 0,
    hists: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    full_slice: bool = False,
) -> _HistTree:
    n_node = len(idx)
    sub_g = g if full_slice else g[idx]
    G = float(sub_g.sum())
    if h is None:
        sub_h = None
        H = float(n_node)
    else:
        sub_h = h if full_slice else h[idx]
        H = float(sub_h.sum())
    leaf_val = -G / (H + reg_lambda)
    if depth >= max_depth or n_node < 2 * min_leaf or H <= 1e-12:
        return _HistTree(val=leaf_val)

    if hists is None:
        g_hists, h_hists, c_hists = _build_node_hists(
            Xb_cols, sub_g, sub_h, idx, n_bins, full_slice=full_slice,
        )
    else:
        g_hists, h_hists, c_hists = hists

    parent_score = (G * G) / (H + reg_lambda)
    GL = np.cumsum(g_hists, axis=1)[:, :-1]
    HL = np.cumsum(h_hists, axis=1)[:, :-1]
    CL = np.cumsum(c_hists, axis=1)[:, :-1]
    GR = G - GL
    HR = H - HL
    CR = n_node - CL

    valid = (CL >= min_leaf) & (CR >= min_leaf) & (HL > 1e-12) & (HR > 1e-12)
    if not valid.any():
        return _HistTree(val=leaf_val)

    gains = (GL * GL) / (HL + reg_lambda) + (GR * GR) / (HR + reg_lambda) - parent_score
    gains = np.where(valid, gains, -1.0)
    flat_best = int(np.argmax(gains))
    best_ci, best_bin = divmod(flat_best, n_bins - 1)
    best_gain = float(gains[best_ci, best_bin])
    if best_gain <= 1e-7:
        return _HistTree(val=leaf_val)

    best_feat = int(col_mask[best_ci])
    gain_acc[best_feat] += best_gain
    split_col = Xb_cols[best_ci]
    mask_l = (split_col <= best_bin) if full_slice else (split_col[idx] <= best_bin)
    idx_l = idx[mask_l]
    idx_r = idx[~mask_l]

    next_depth = depth + 1
    can_split_l = next_depth < max_depth and len(idx_l) >= 2 * min_leaf
    can_split_r = next_depth < max_depth and len(idx_r) >= 2 * min_leaf

    hists_l: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    hists_r: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if can_split_l or can_split_r:
        # Sibling histogram subtraction: build only the smaller child and subtract from parent.
        if len(idx_l) <= len(idx_r):
            hists_l = _build_node_hists(
                Xb_cols, g[idx_l], None if h is None else h[idx_l], idx_l, n_bins,
            )
            if can_split_r:
                hists_r = (
                    g_hists - hists_l[0],
                    np.maximum(h_hists - hists_l[1], 0.0),
                    np.maximum(c_hists - hists_l[2], 0),
                )
        else:
            hists_r = _build_node_hists(
                Xb_cols, g[idx_r], None if h is None else h[idx_r], idx_r, n_bins,
            )
            if can_split_l:
                hists_l = (
                    g_hists - hists_r[0],
                    np.maximum(h_hists - hists_r[1], 0.0),
                    np.maximum(c_hists - hists_r[2], 0),
                )

    left = _fit_hist_tree(
        Xb_cols, g, h, idx_l, n_bins, max_depth, min_leaf, reg_lambda,
        col_mask, gain_acc, next_depth, hists=hists_l,
    )
    right = _fit_hist_tree(
        Xb_cols, g, h, idx_r, n_bins, max_depth, min_leaf, reg_lambda,
        col_mask, gain_acc, next_depth, hists=hists_r,
    )
    return _HistTree(feat=best_feat, thresh=best_bin, left=left, right=right, val=leaf_val, gain=best_gain)


def _predict_hist_tree(tree: _HistTree, Xb: np.ndarray | list[np.ndarray], n_rows: int | None = None) -> np.ndarray:
    cols = Xb if isinstance(Xb, list) else None
    n = n_rows if n_rows is not None else (len(cols[0]) if cols else Xb.shape[0])
    out = np.empty(n, dtype=np.float64)
    stack = [(tree, np.arange(n, dtype=np.int32))]
    while stack:
        node, idx = stack.pop()
        if node.feat < 0 or len(idx) == 0:
            out[idx] = node.val
        else:
            m = (cols[node.feat][idx] <= node.thresh) if cols is not None else (Xb[idx, node.feat] <= node.thresh)
            if m.any():
                stack.append((node.left, idx[m]))
            if (~m).any():
                stack.append((node.right, idx[~m]))
    return out


class NumpyHistGBDT:
    """Fast Pure-NumPy Histogram GBDT supporting LogLoss classification and MSE regression,
    with split-gain feature importance and split-ensemble epistemic variance estimation."""

    def __init__(
        self,
        task: str = "regression",
        n_estimators: int = 80,
        max_depth: int = 4,
        lr: float = 0.08,
        reg_lambda: float = 5.0,
        min_leaf: int = 25,
        n_bins: int = 31,
        subsample: float = 0.8,
        colsample: float = 0.8,
        seed: int = 42,
    ):
        self.task = task
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.min_leaf = min_leaf
        self.n_bins = n_bins
        self.subsample = subsample
        self.colsample = colsample
        self.seed = seed
        self.edges_: list[np.ndarray] = []
        self.init_score_: float = 0.0
        self.trees_: list[_HistTree] = []
        self.feature_importances_: np.ndarray = np.array([])
        self._compiled_len_: int = -1
        self._c_depth: int = 0
        self._c_F: np.ndarray | None = None
        self._c_TH: np.ndarray | None = None
        self._c_L: np.ndarray | None = None
        self._c_R: np.ndarray | None = None
        self._c_V: np.ndarray | None = None
        self._c_tidx: np.ndarray | None = None

    def _bin_dtype(self) -> np.dtype:
        return np.dtype(np.uint8) if self.n_bins < 255 else np.dtype(np.int16)

    def _fit_bins(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        Xb = np.empty((n, d), dtype=self._bin_dtype(), order="F")
        self.edges_ = []
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        for j in range(d):
            col = X[:, j]
            fin = col[np.isfinite(col)]
            if len(fin) == 0:
                edges = np.array([0.0], dtype=np.float64)
            else:
                edges = np.unique(np.quantile(fin, qs))
                if len(edges) == 0:
                    edges = np.array([float(fin[0])], dtype=np.float64)
            self.edges_.append(edges)
            Xb[:, j] = self._apply_bin_col(col, edges)
        return Xb

    def _apply_bin_col(self, col: np.ndarray, edges: np.ndarray) -> np.ndarray:
        # Missing values get dedicated last bin (n_bins)
        fin = np.isfinite(col)
        b = np.searchsorted(edges, np.where(fin, col, 0.0), side="right")
        b = np.where(fin, b, len(edges) + 1)
        return np.clip(b, 0, self.n_bins).astype(self._bin_dtype(), copy=False)

    def _transform_bins(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        Xb = np.empty((n, d), dtype=self._bin_dtype())
        for j in range(d):
            Xb[:, j] = self._apply_bin_col(X[:, j], self.edges_[j])
        return Xb

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        *,
        _prebinned: tuple[np.ndarray, list[np.ndarray]] | None = None,
    ) -> NumpyHistGBDT:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        unit_weight = sample_weight is None
        w = np.ones(n, dtype=np.float64) if unit_weight else np.asarray(sample_weight, dtype=np.float64)
        if _prebinned is not None:
            Xb, pre_edges = _prebinned
            self.edges_ = list(pre_edges)
        else:
            Xb = self._fit_bins(X)
        all_cols = [Xb[:, j] for j in range(d)]
        rng = np.random.default_rng(self.seed)

        if self.task == "classification":
            p0 = float(np.clip(np.average(y, weights=w), 1e-5, 1.0 - 1e-5))
            self.init_score_ = math.log(p0 / (1.0 - p0))
        else:
            self.init_score_ = float(np.average(y, weights=w))

        raw = np.full(n, self.init_score_, dtype=np.float64)
        gain_acc = np.zeros(d, dtype=np.float64)
        self.trees_ = []
        self._compiled_len_ = -1
        self._c_F = None
        n_sub = max(10, int(n * self.subsample))
        n_col = max(1, int(round(d * self.colsample)))
        full_idx = np.arange(n, dtype=np.int32)
        all_feat_idx = np.arange(d, dtype=np.int32)
        use_unit_h = self.task != "classification" and unit_weight

        for _ in range(self.n_estimators):
            if self.task == "classification":
                p = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
                g = (p - y) * w
                h: np.ndarray | None = np.maximum(p * (1.0 - p), 1e-5) * w
            elif use_unit_h:
                g = raw - y
                h = None
            else:
                g = (raw - y) * w
                h = w

            if n_sub < n:
                idx = rng.choice(n, size=n_sub, replace=False)
                idx.sort()
                is_full = False
            else:
                idx = full_idx
                is_full = True
            cols = rng.choice(d, size=n_col, replace=False) if n_col < d else all_feat_idx
            sel_cols = [all_cols[int(c)] for c in cols]
            tree = _fit_hist_tree(
                sel_cols, g, h, idx, self.n_bins + 1, self.max_depth, self.min_leaf,
                self.reg_lambda, cols, gain_acc, full_slice=is_full,
            )
            self.trees_.append(tree)
            raw += self.lr * _predict_hist_tree(tree, all_cols, n_rows=n)

        tot = float(gain_acc.sum())
        self.feature_importances_ = (gain_acc / tot) if tot > 0 else np.zeros(d, dtype=np.float64)
        return self

    def _compile_trees(self) -> None:
        """Flatten tree ensemble into contiguous 2D NumPy arrays for branchless vectorized inference."""
        if (
            self._c_F is not None
            and self._compiled_len_ >= 0
            and (not self.trees_ or self._compiled_len_ == len(self.trees_))
        ):
            return
        feats_all: list[np.ndarray] = []
        thresh_all: list[np.ndarray] = []
        left_all: list[np.ndarray] = []
        right_all: list[np.ndarray] = []
        val_all: list[np.ndarray] = []
        max_depth = 0

        def _walk(
            node: _HistTree,
            d: int,
            f_l: list[int],
            t_l: list[int],
            l_l: list[int],
            r_l: list[int],
            v_l: list[float],
        ) -> int:
            nonlocal max_depth
            if d > max_depth:
                max_depth = d
            nid = len(f_l)
            f_l.append(node.feat)
            t_l.append(node.thresh)
            l_l.append(nid)
            r_l.append(nid)
            v_l.append(node.val)
            if node.feat >= 0:
                l_l[nid] = _walk(node.left, d + 1, f_l, t_l, l_l, r_l, v_l)
                r_l[nid] = _walk(node.right, d + 1, f_l, t_l, l_l, r_l, v_l)
            return nid

        for tree in self.trees_:
            f_l, t_l, l_l, r_l, v_l = [], [], [], [], []
            _walk(tree, 0, f_l, t_l, l_l, r_l, v_l)
            feats_all.append(np.array(f_l, dtype=np.int16))
            thresh_all.append(np.array(t_l, dtype=np.int16))
            left_all.append(np.array(l_l, dtype=np.int32))
            right_all.append(np.array(r_l, dtype=np.int32))
            val_all.append(np.array(v_l, dtype=np.float64))
        n_trees = len(feats_all)
        max_nodes = max((len(a) for a in feats_all), default=1)
        F = np.full((n_trees, max_nodes), -1, dtype=np.int16)
        TH = np.zeros((n_trees, max_nodes), dtype=np.int16)
        L = np.zeros((n_trees, max_nodes), dtype=np.int32)
        R = np.zeros((n_trees, max_nodes), dtype=np.int32)
        V = np.zeros((n_trees, max_nodes), dtype=np.float64)
        for ti in range(n_trees):
            m = len(feats_all[ti])
            F[ti, :m] = feats_all[ti]
            TH[ti, :m] = thresh_all[ti]
            L[ti, :m] = left_all[ti]
            R[ti, :m] = right_all[ti]
            V[ti, :m] = val_all[ti]
        self._c_F = F
        self._c_TH = TH
        self._c_L = L
        self._c_R = R
        self._c_V = V
        self._c_depth = max_depth
        self._c_tidx = np.arange(n_trees, dtype=np.int32)[None, :]
        self._compiled_len_ = n_trees

    def _predict_raw_binned(self, Xb: np.ndarray) -> np.ndarray:
        n = Xb.shape[0]
        if n == 0 or (not self.trees_ and self._compiled_len_ <= 0):
            return np.full(n, self.init_score_, dtype=np.float64)
        self._compile_trees()
        n_trees = self._compiled_len_
        if n_trees <= 0:
            return np.full(n, self.init_score_, dtype=np.float64)
        nodes = np.zeros((n, n_trees), dtype=np.int32)
        tidx = self._c_tidx
        F, TH, L, R, V = self._c_F, self._c_TH, self._c_L, self._c_R, self._c_V
        ridx = np.arange(n, dtype=np.int32)[:, None]
        for _ in range(self._c_depth):
            feat = F[tidx, nodes]
            is_split = feat >= 0
            if not is_split.any():
                break
            safe_f = np.where(is_split, feat, 0)
            go_left = Xb[ridx, safe_f] <= TH[tidx, nodes]
            next_n = np.where(go_left, L[tidx, nodes], R[tidx, nodes])
            nodes = np.where(is_split, next_n, nodes)
        return self.init_score_ + self.lr * V[tidx, nodes].sum(axis=1)

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        Xb = self._transform_bins(np.asarray(X, dtype=np.float64))
        return self._predict_raw_binned(Xb)

    def predict(self, X: np.ndarray) -> np.ndarray:
        raw = self.predict_raw(X)
        if self.task == "classification":
            return 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
        return raw

    def to_dict(
        self,
        arrays: dict[str, np.ndarray] | None = None,
        prefix: str = "",
    ) -> dict[str, Any]:
        """Serialize model parameters, compiled tree arrays (or trees), and bin edges."""
        data: dict[str, Any] = {
            "task": str(self.task),
            "n_estimators": int(self.n_estimators),
            "max_depth": int(self.max_depth),
            "lr": float(self.lr),
            "reg_lambda": float(self.reg_lambda),
            "min_leaf": int(self.min_leaf),
            "n_bins": int(self.n_bins),
            "subsample": float(self.subsample),
            "colsample": float(self.colsample),
            "seed": int(self.seed),
            "init_score_": float(self.init_score_),
        }
        if arrays is not None:
            self._compile_trees()
            ft_key = f"{prefix}__c_FT"
            lr_key = f"{prefix}__c_LR"
            v_key = f"{prefix}__c_V"
            arrays[ft_key] = np.stack(
                (np.asarray(self._c_F, dtype=np.int16), np.asarray(self._c_TH, dtype=np.int16)),
                axis=0,
            )
            arrays[lr_key] = np.stack(
                (np.asarray(self._c_L, dtype=np.int32), np.asarray(self._c_R, dtype=np.int32)),
                axis=0,
            )
            arrays[v_key] = np.asarray(self._c_V, dtype=np.float64)
            data["compiled_keys"] = {
                "FT": ft_key,
                "LR": lr_key,
                "V": v_key,
            }
            data["compiled_depth_"] = int(self._c_depth)
            data["compiled_len_"] = int(self._compiled_len_)

            fi_arr = np.asarray(self.feature_importances_, dtype=np.float64).ravel()
            edge_arrs = [np.asarray(edge, dtype=np.float64).ravel() for edge in self.edges_]
            vec_key = f"{prefix}__vec"
            arrays[vec_key] = np.concatenate([fi_arr, *edge_arrs]) if (len(fi_arr) or edge_arrs) else np.empty(0, dtype=np.float64)
            data["vec_key"] = vec_key
            data["fi_len"] = int(len(fi_arr))
            data["edge_lens"] = [int(len(e)) for e in edge_arrs]
        else:
            data["trees_"] = [t.to_dict() for t in self.trees_]
            data["feature_importances_"] = np.asarray(self.feature_importances_, dtype=np.float64).tolist()
            data["edges_"] = [np.asarray(edge, dtype=np.float64).tolist() for edge in self.edges_]
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        arrays: Any = None,
    ) -> NumpyHistGBDT:
        """Reconstruct a NumpyHistGBDT from JSON metadata and optional NPZ array mapping."""
        obj = cls(
            task=str(data["task"]),
            n_estimators=int(data["n_estimators"]),
            max_depth=int(data["max_depth"]),
            lr=float(data["lr"]),
            reg_lambda=float(data["reg_lambda"]),
            min_leaf=int(data["min_leaf"]),
            n_bins=int(data["n_bins"]),
            subsample=float(data["subsample"]),
            colsample=float(data["colsample"]),
            seed=int(data["seed"]),
        )
        obj.init_score_ = float(data["init_score_"])
        if "vec_key" in data:
            if arrays is None:
                raise ValueError("Missing NPZ array archive required to load NumpyHistGBDT vectors")
            vec = np.asarray(arrays[data["vec_key"]], dtype=np.float64)
            fi_len = int(data["fi_len"])
            obj.feature_importances_ = vec[:fi_len]
            pos = fi_len
            edges: list[np.ndarray] = []
            for ln in data["edge_lens"]:
                ln_i = int(ln)
                edges.append(vec[pos : pos + ln_i])
                pos += ln_i
            obj.edges_ = edges
        else:
            if "edges_flat_key" in data:
                if arrays is None:
                    raise ValueError("Missing NPZ array archive required to load NumpyHistGBDT edges")
                flat = np.asarray(arrays[data["edges_flat_key"]], dtype=np.float64)
                edges = []
                pos = 0
                for ln in data["edge_lens"]:
                    ln_i = int(ln)
                    edges.append(flat[pos : pos + ln_i])
                    pos += ln_i
                obj.edges_ = edges
            elif "edge_keys" in data:
                if arrays is None:
                    raise ValueError("Missing NPZ array archive required to load NumpyHistGBDT edges")
                obj.edges_ = [np.asarray(arrays[ek], dtype=np.float64) for ek in data["edge_keys"]]
            else:
                obj.edges_ = [np.asarray(e, dtype=np.float64) for e in data.get("edges_", [])]
            if "feature_importances_key" in data:
                if arrays is None:
                    raise ValueError("Missing NPZ array archive required to load NumpyHistGBDT feature_importances")
                obj.feature_importances_ = np.asarray(
                    arrays[data["feature_importances_key"]], dtype=np.float64
                )
            else:
                obj.feature_importances_ = np.asarray(data.get("feature_importances_", []), dtype=np.float64)
        compiled_keys = data.get("compiled_keys")
        if compiled_keys is not None:
            if arrays is None:
                raise ValueError("Missing NPZ array archive required to load compiled NumpyHistGBDT arrays")
            if "FT" in compiled_keys:
                ft = np.asarray(arrays[compiled_keys["FT"]], dtype=np.int16)
                lr_arr = np.asarray(arrays[compiled_keys["LR"]], dtype=np.int32)
                obj._c_F = ft[0]
                obj._c_TH = ft[1]
                obj._c_L = lr_arr[0]
                obj._c_R = lr_arr[1]
            else:
                obj._c_F = np.asarray(arrays[compiled_keys["F"]], dtype=np.int16)
                obj._c_TH = np.asarray(arrays[compiled_keys["TH"]], dtype=np.int16)
                obj._c_L = np.asarray(arrays[compiled_keys["L"]], dtype=np.int32)
                obj._c_R = np.asarray(arrays[compiled_keys["R"]], dtype=np.int32)
            obj._c_V = np.asarray(arrays[compiled_keys["V"]], dtype=np.float64)
            obj._c_depth = int(data["compiled_depth_"])
            obj._compiled_len_ = int(data["compiled_len_"])
            obj._c_tidx = np.arange(obj._compiled_len_, dtype=np.int32)[None, :]
            obj.trees_ = []
        else:
            obj.trees_ = [_HistTree.from_dict(t) for t in data.get("trees_", [])]
        return obj


class BootstrapPhysicsEnsemble:
    """3-seed bootstrap ensemble of NumpyHistGBDT for mean + epistemic variance prediction."""

    def __init__(self, task: str = "regression", n_models: int = 3, **kwargs: Any):
        self.task = task
        self.n_models = n_models
        self.kwargs = kwargs
        self.models_: list[NumpyHistGBDT] = []
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> BootstrapPhysicsEnsemble:
        X_arr = np.asarray(X, dtype=np.float64)
        base_seed = int(self.kwargs.get("seed", 42))
        # Quantile bin edges depend solely on X, so bin once and share the read-only F-order uint8 matrix.
        binner = NumpyHistGBDT(task=self.task, **dict(self.kwargs))
        Xb = binner._fit_bins(X_arr)
        prebinned = (Xb, binner.edges_)

        def _train_one(k: int) -> NumpyHistGBDT:
            kw = dict(self.kwargs)
            kw["seed"] = base_seed + 101 * k
            m = NumpyHistGBDT(task=self.task, **kw)
            m.fit(X_arr, y, _prebinned=prebinned)
            return m

        if self.n_models >= 2 and X_arr.shape[0] >= 2000:
            workers = min(self.n_models, max(2, min(4, _os.cpu_count() or 2)))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                self.models_ = list(ex.map(_train_one, range(self.n_models)))
        else:
            self.models_ = [_train_one(k) for k in range(self.n_models)]
        self.feature_importances_ = np.mean([m.feature_importances_ for m in self.models_], axis=0)
        return self

    def predict_with_std(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float64)
        if not self.models_:
            z = np.zeros(X_arr.shape[0], dtype=np.float64)
            return z, z
        m0 = self.models_[0]
        shared_edges = all(
            m.n_bins == m0.n_bins
            and len(m.edges_) == len(m0.edges_)
            and all(np.array_equal(a, b) for a, b in zip(m.edges_, m0.edges_))
            for m in self.models_[1:]
        )
        if shared_edges:
            Xb = m0._transform_bins(X_arr)
            pred_list = []
            for m in self.models_:
                raw = m._predict_raw_binned(Xb)
                pred_list.append(
                    1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
                    if m.task == "classification"
                    else raw
                )
            preds = np.stack(pred_list, axis=0)
        else:
            preds = np.stack([m.predict(X_arr) for m in self.models_], axis=0)
        return preds.mean(axis=0), preds.std(axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        mean, _ = self.predict_with_std(X)
        return mean

    def to_dict(
        self,
        arrays: dict[str, np.ndarray] | None = None,
        prefix: str = "",
    ) -> dict[str, Any]:
        """Serialize bootstrap ensemble metadata and constituent models."""
        data: dict[str, Any] = {
            "task": str(self.task),
            "n_models": int(self.n_models),
            "kwargs": dict(self.kwargs),
            "models_": [
                m.to_dict(arrays=arrays, prefix=f"{prefix}__m{i}")
                for i, m in enumerate(self.models_)
            ],
        }
        if arrays is not None:
            fi_key = f"{prefix}__fi"
            arrays[fi_key] = np.asarray(self.feature_importances_, dtype=np.float64)
            data["feature_importances_key"] = fi_key
        else:
            data["feature_importances_"] = np.asarray(self.feature_importances_, dtype=np.float64).tolist()
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        arrays: Any = None,
    ) -> BootstrapPhysicsEnsemble:
        """Reconstruct a BootstrapPhysicsEnsemble from JSON metadata and optional NPZ arrays."""
        obj = cls(
            task=str(data["task"]),
            n_models=int(data["n_models"]),
            **dict(data.get("kwargs") or {}),
        )
        obj.models_ = [NumpyHistGBDT.from_dict(md, arrays=arrays) for md in data.get("models_", [])]
        if "feature_importances_key" in data:
            if arrays is None:
                raise ValueError("Missing NPZ array archive required to load ensemble feature_importances")
            obj.feature_importances_ = np.array(
                arrays[data["feature_importances_key"]], dtype=np.float64, copy=True
            )
        else:
            obj.feature_importances_ = np.asarray(data.get("feature_importances_", []), dtype=np.float64)
        return obj


# ---------------------------------------------------------------------------
# Empirical Bayes Hierarchical Shrinkage (Out-of-Fold Safe, Low-Dim Physics)
# ---------------------------------------------------------------------------

class HierarchicalEB:
    """Empirical Bayes Beta-Binomial / Normal-Normal shrinkage tables.

    Strictly avoids sparse field-ID memorization: aggregates only on well-populated
    structural dimensions (category, dataset cross-region, skeleton_family, neutralization,
    region) with strong shrinkage prior strength `m`.
    """

    def __init__(self, prior_m: float = 20.0):
        self.prior_m = prior_m
        self.global_mean: float = 0.0
        self.reg_stats: dict[str, tuple[float, int]] = {}
        self.cat_stats: dict[str, tuple[float, int]] = {}
        self.neu_stats: dict[str, tuple[float, int]] = {}
        self.skel_stats: dict[str, tuple[float, int]] = {}
        self.xreg_ds_stats: dict[str, tuple[float, int]] = {}
        self.reg_ds_stats: dict[tuple[str, str], tuple[float, int]] = {}

    def fit(self, rows: dict[str, list[Any]] | pl.DataFrame, y: np.ndarray) -> HierarchicalEB:
        valid = np.isfinite(y)
        yv = y[valid]
        self.global_mean = float(yv.mean()) if len(yv) else 0.0
        if not len(yv):
            self.reg_stats = {}
            self.cat_stats = {}
            self.neu_stats = {}
            self.skel_stats = {}
            self.xreg_ds_stats = {}
            self.reg_ds_stats = {}
            return self

        if isinstance(rows, pl.DataFrame):
            df = rows.select(
                "region", "ds_category", "neutralization", "skeleton_family", "primary_dataset"
            ).with_columns(pl.Series("_y", y, dtype=pl.Float64)).filter(pl.col("_y").is_finite())
        else:
            df = pl.DataFrame({
                "region": rows["region"],
                "ds_category": rows["ds_category"],
                "neutralization": rows["neutralization"],
                "skeleton_family": rows["skeleton_family"],
                "primary_dataset": rows["primary_dataset"],
                "_y": y,
            }).filter(pl.col("_y").is_finite())

        def _agg(col: str) -> dict[Any, tuple[float, int]]:
            g = df.group_by(col).agg(pl.col("_y").sum().alias("_s"), pl.len().alias("_c"))
            return dict(zip(g[col].to_list(), zip(g["_s"].to_list(), g["_c"].to_list())))

        self.reg_stats = _agg("region")
        self.cat_stats = _agg("ds_category")
        self.neu_stats = _agg("neutralization")
        self.skel_stats = _agg("skeleton_family")
        self.xreg_ds_stats = _agg("primary_dataset")
        g_rds = df.group_by(["region", "primary_dataset"]).agg(
            pl.col("_y").sum().alias("_s"), pl.len().alias("_c")
        )
        self.reg_ds_stats = dict(
            zip(
                zip(g_rds["region"].to_list(), g_rds["primary_dataset"].to_list()),
                zip(g_rds["_s"].to_list(), g_rds["_c"].to_list()),
            )
        )
        return self

    def _shrink(self, stats: dict[Any, tuple[float, int]], key: Any, parent: float, m: float) -> tuple[float, int]:
        st = stats.get(key)
        if st is None:
            return parent, 0
        s, n = st
        return (s + m * parent) / (n + m), n

    def transform_one(self, region: str, ds_cat: str, neu: str, skel: str, ds: str) -> dict[str, float]:
        g = self.global_mean
        p_reg, _ = self._shrink(self.reg_stats, region, g, self.prior_m)
        p_cat, _ = self._shrink(self.cat_stats, ds_cat, g, self.prior_m)
        p_neu, _ = self._shrink(self.neu_stats, neu, g, self.prior_m)
        p_skel, _ = self._shrink(self.skel_stats, skel, g, self.prior_m)
        p_xds, n_xds = self._shrink(self.xreg_ds_stats, ds, p_cat, self.prior_m)
        p_rds, n_rds = self._shrink(self.reg_ds_stats, (region, ds), p_xds, self.prior_m * 1.5)
        return {
            "eb_reg": p_reg,
            "eb_cat": p_cat,
            "eb_neu": p_neu,
            "eb_skel": p_skel,
            "eb_xds": p_xds,
            "eb_rds": p_rds,
            "eb_xds_logn": math.log1p(n_xds),
            "eb_rds_logn": math.log1p(n_rds),
        }

    def transform_batch(
        self,
        regions: list[str],
        ds_cats: list[str],
        neus: list[str],
        skels: list[str],
        dss: list[str],
    ) -> np.ndarray:
        """Vectorized batch equivalent of ``transform_one`` returning shape ``(n, 8)``."""
        n = len(regions)
        out = np.empty((n, 8), dtype=np.float64)
        if n == 0:
            return out
        g = self.global_mean
        m = self.prior_m
        m_rds = m * 1.5
        reg_tbl = {k: (s + m * g) / (c + m) for k, (s, c) in self.reg_stats.items()}
        cat_tbl = {k: (s + m * g) / (c + m) for k, (s, c) in self.cat_stats.items()}
        neu_tbl = {k: (s + m * g) / (c + m) for k, (s, c) in self.neu_stats.items()}
        skel_tbl = {k: (s + m * g) / (c + m) for k, (s, c) in self.skel_stats.items()}
        xds_s_tbl = {k: s for k, (s, _) in self.xreg_ds_stats.items()}
        xds_n_tbl = {k: float(c) for k, (_, c) in self.xreg_ds_stats.items()}
        rds_s_tbl = {k: s for k, (s, _) in self.reg_ds_stats.items()}
        rds_n_tbl = {k: float(c) for k, (_, c) in self.reg_ds_stats.items()}

        reg_get, cat_get, neu_get, skel_get = reg_tbl.get, cat_tbl.get, neu_tbl.get, skel_tbl.get
        out[:, 0] = np.fromiter((reg_get(r, g) for r in regions), dtype=np.float64, count=n)
        p_cat = np.fromiter((cat_get(c, g) for c in ds_cats), dtype=np.float64, count=n)
        out[:, 1] = p_cat
        out[:, 2] = np.fromiter((neu_get(u, g) for u in neus), dtype=np.float64, count=n)
        out[:, 3] = np.fromiter((skel_get(s, g) for s in skels), dtype=np.float64, count=n)

        xs_get, xn_get = xds_s_tbl.get, xds_n_tbl.get
        xs = np.fromiter((xs_get(d, 0.0) for d in dss), dtype=np.float64, count=n)
        xn = np.fromiter((xn_get(d, -1.0) for d in dss), dtype=np.float64, count=n)
        has_x = xn >= 0.0
        xn_safe = np.where(has_x, xn, 0.0)
        p_xds = np.where(has_x, (xs + m * p_cat) / (xn_safe + m), p_cat)
        out[:, 4] = p_xds
        out[:, 6] = np.log1p(xn_safe)

        rs_get, rn_get = rds_s_tbl.get, rds_n_tbl.get
        rs = np.fromiter((rs_get(k, 0.0) for k in zip(regions, dss)), dtype=np.float64, count=n)
        rn = np.fromiter((rn_get(k, -1.0) for k in zip(regions, dss)), dtype=np.float64, count=n)
        has_r = rn >= 0.0
        rn_safe = np.where(has_r, rn, 0.0)
        out[:, 5] = np.where(has_r, (rs + m_rds * p_xds) / (rn_safe + m_rds), p_xds)
        out[:, 7] = np.log1p(rn_safe)
        return out

    def transform_frame(self, norm_df: pl.DataFrame) -> np.ndarray:
        """Polars-native equivalent of ``transform_batch`` on an already-normalized 5-column frame."""
        if norm_df.is_empty():
            return np.empty((0, 8), dtype=np.float64)
        g = self.global_mean
        m = self.prior_m
        m_rds = m * 1.5
        reg_tbl = {k: (s + m * g) / (c + m) for k, (s, c) in self.reg_stats.items() if isinstance(k, str)}
        cat_tbl = {k: (s + m * g) / (c + m) for k, (s, c) in self.cat_stats.items() if isinstance(k, str)}
        neu_tbl = {k: (s + m * g) / (c + m) for k, (s, c) in self.neu_stats.items() if isinstance(k, str)}
        skel_tbl = {k: (s + m * g) / (c + m) for k, (s, c) in self.skel_stats.items() if isinstance(k, str)}
        xds_s = {k: float(s) for k, (s, _) in self.xreg_ds_stats.items() if isinstance(k, str)}
        xds_n = {k: float(c) for k, (_, c) in self.xreg_ds_stats.items() if isinstance(k, str)}

        p_reg = pl.col("region").replace_strict(reg_tbl, default=g, return_dtype=pl.Float64)
        p_cat = pl.col("ds_category").replace_strict(cat_tbl, default=g, return_dtype=pl.Float64)
        p_neu = pl.col("neutralization").replace_strict(neu_tbl, default=g, return_dtype=pl.Float64)
        p_skel = pl.col("skeleton_family").replace_strict(skel_tbl, default=g, return_dtype=pl.Float64)
        xs = pl.col("primary_dataset").replace_strict(xds_s, default=0.0, return_dtype=pl.Float64)
        xn = pl.col("primary_dataset").replace_strict(xds_n, default=-1.0, return_dtype=pl.Float64)
        xn_safe = pl.when(xn >= 0.0).then(xn).otherwise(0.0)
        p_xds = pl.when(xn >= 0.0).then((xs + m * p_cat) / (xn_safe + m)).otherwise(p_cat)

        base = norm_df.select(
            "region",
            "primary_dataset",
            p_reg.alias("_eb0"),
            p_cat.alias("_eb1"),
            p_neu.alias("_eb2"),
            p_skel.alias("_eb3"),
            p_xds.alias("_eb4"),
            xn_safe.log1p().alias("_eb6"),
        )
        rds_items = [
            (k[0], k[1], float(s), float(c))
            for k, (s, c) in self.reg_ds_stats.items()
            if isinstance(k[0], str) and isinstance(k[1], str)
        ]
        if rds_items:
            rds_df = pl.DataFrame(
                rds_items,
                schema={"region": pl.String, "primary_dataset": pl.String, "_rs": pl.Float64, "_rn": pl.Float64},
                orient="row",
            )
            base = base.join(rds_df, on=["region", "primary_dataset"], how="left")
            p_rds = (
                pl.when(pl.col("_rn").is_not_null())
                .then((pl.col("_rs") + m_rds * pl.col("_eb4")) / (pl.col("_rn") + m_rds))
                .otherwise(pl.col("_eb4"))
            )
            rn_log = pl.col("_rn").fill_null(0.0).log1p()
        else:
            p_rds = pl.col("_eb4")
            rn_log = pl.lit(0.0)
        return base.select(
            "_eb0", "_eb1", "_eb2", "_eb3", "_eb4", p_rds.alias("_eb5"), "_eb6", rn_log.alias("_eb7")
        ).to_numpy()

    def to_dict(self) -> dict[str, Any]:
        """Serialize hierarchical Empirical Bayes shrinkage tables to a JSON-safe dict."""
        return {
            "prior_m": float(self.prior_m),
            "global_mean": float(self.global_mean),
            "reg_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.reg_stats.items()},
            "cat_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.cat_stats.items()},
            "neu_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.neu_stats.items()},
            "skel_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.skel_stats.items()},
            "xreg_ds_stats": {str(k): [float(s), int(c)] for k, (s, c) in self.xreg_ds_stats.items()},
            "reg_ds_stats": [
                [str(k[0]), str(k[1]), float(s), int(c)]
                for k, (s, c) in sorted(self.reg_ds_stats.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HierarchicalEB:
        """Reconstruct a HierarchicalEB instance from a serialized dict."""
        obj = cls(prior_m=float(data["prior_m"]))
        obj.global_mean = float(data["global_mean"])
        obj.reg_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("reg_stats") or {}).items()}
        obj.cat_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("cat_stats") or {}).items()}
        obj.neu_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("neu_stats") or {}).items()}
        obj.skel_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("skel_stats") or {}).items()}
        obj.xreg_ds_stats = {str(k): (float(v[0]), int(v[1])) for k, v in (data.get("xreg_ds_stats") or {}).items()}
        obj.reg_ds_stats = {
            (str(item[0]), str(item[1])): (float(item[2]), int(item[3]))
            for item in (data.get("reg_ds_stats") or [])
        }
        return obj


# ---------------------------------------------------------------------------
# Feature Matrix Construction (Low-Dim Platform Physics Only!)
# ---------------------------------------------------------------------------

BASE_PHYSICS_FEATURES = [
    # Catalog & crowding physics
    "ds_alpha_count_log", "ds_alpha_count_bucket", "ds_user_count_log",
    "ds_coverage", "ds_date_coverage", "ds_underutilized", "ds_pbvkxvd", "ds_pyramid_mult",
    "field_alpha_count_max_log", "field_coverage_min", "field_date_coverage_min", "field_has_vector",
    # Expression structural physics
    "n_ops", "n_charged_ops", "n_unique_ops", "n_fields", "n_total_fields_genius",
    "n_datasets", "is_single_dataset", "is_pp_eligible_struct",
    "has_group_rank", "has_group_zscore", "has_zscore", "has_rank",
    "has_signed_power", "has_surp", "has_ts_decay", "has_if_else",
    "has_vec_avg", "has_ts_backfill", "has_group_backfill",
    "has_group_mean", "has_winsorize", "has_ts_rank", "has_ts_zscore", "has_ts_delta",
    # Simulation settings physics
    "region_idx", "neu_idx", "neu_cluster_friendly", "cat_idx",
    "decay_log", "truncation", "nan_handling_on", "mode_is_full",
    # Low-dim Empirical Bayes physics priors (out-of-fold safe)
    "eb_reg", "eb_cat", "eb_neu", "eb_skel", "eb_xds", "eb_rds", "eb_xds_logn", "eb_rds_logn",
]

POSTSIM_EXTRA_FEATURES = ["sharpe", "fitness", "turnover_pct", "margin_bps", "local_prod_est", "local_self_max"]

_ZERO_DEFAULT_STRUCT_COLS = (
    "field_has_vector",
    "n_ops", "n_charged_ops", "n_unique_ops", "n_fields", "n_total_fields_genius",
    "n_datasets", "is_single_dataset", "is_pp_eligible_struct",
    "has_group_rank", "has_group_zscore", "has_zscore", "has_rank",
    "has_signed_power", "has_surp", "has_ts_decay", "has_if_else",
    "has_vec_avg", "has_ts_backfill", "has_group_backfill",
    "has_group_mean", "has_winsorize", "has_ts_rank", "has_ts_zscore", "has_ts_delta",
)


def _col_float(values: list[Any]) -> np.ndarray:
    """Coerce a column list to float64 with non-finite/bool/None mapped to NaN."""
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if not any(type(v) is bool for v in values):
        try:
            arr = np.asarray(values, dtype=np.float64)
            if arr.ndim == 1:
                nonfinite = ~np.isfinite(arr)
                if np.any(nonfinite):
                    arr = arr.copy()
                    arr[nonfinite] = np.nan
                return arr
        except (TypeError, ValueError):
            pass
    return np.fromiter((_safe_float(v) for v in values), dtype=np.float64, count=n)


def _col_float_zero(values: list[Any]) -> np.ndarray:
    """Coerce a column list matching ``float(v or 0)`` semantics."""
    n = len(values)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    return np.fromiter((float(v) if v else 0.0 for v in values), dtype=np.float64, count=n)


def _log1p_nonneg(arr: np.ndarray) -> np.ndarray:
    """Vectorized ``math.log1p(max(0.0, x))`` for finite entries, else ``NaN``."""
    finite = np.isfinite(arr)
    safe = np.where(finite, np.maximum(0.0, arr), 0.0)
    return np.where(finite, np.log1p(safe), np.nan)


_EB_SOURCE_COLS = ("region", "ds_category", "neutralization", "skeleton_family", "primary_dataset")


def _normalize_eb_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Return a 5-column Polars DataFrame with normalized Empirical Bayes key columns."""
    def _norm_e(col: str, default: str, *, upper: bool = False, lower: bool = False) -> pl.Expr:
        s = pl.col(col).cast(pl.String).fill_null(default)
        s = pl.when(s == "").then(pl.lit(default)).otherwise(s)
        if upper:
            s = s.str.to_uppercase()
        elif lower:
            s = s.str.to_lowercase()
        return s.alias(col)

    return df.select(
        _norm_e("region", "OTHER", upper=True),
        _norm_e("ds_category", "unknown", lower=True),
        _norm_e("neutralization", "OTHER", upper=True),
        _norm_e("skeleton_family", "plain"),
        _norm_e("primary_dataset", "unknown"),
    )


def _normalize_eb_columns(
    col_dict: dict[str, list[Any]],
    sub_idx: np.ndarray | None = None,
) -> tuple[list[str], list[str], list[str], list[str], list[str]]:
    """Normalize the 5 Empirical Bayes categorical key columns, optionally sliced by ``sub_idx``."""
    raw_reg = col_dict["region"]
    raw_cat = col_dict["ds_category"]
    raw_neu = col_dict["neutralization"]
    raw_skel = col_dict["skeleton_family"]
    raw_ds = col_dict["primary_dataset"]
    if sub_idx is None:
        regs = [str(v or "OTHER").upper() for v in raw_reg]
        cats = [str(v or "unknown").lower() for v in raw_cat]
        neus = [str(v or "OTHER").upper() for v in raw_neu]
        skels = [str(v or "plain") for v in raw_skel]
        dss = [str(v or "unknown") for v in raw_ds]
    else:
        idxs = sub_idx.tolist()
        regs = [str(raw_reg[i] or "OTHER").upper() for i in idxs]
        cats = [str(raw_cat[i] or "unknown").lower() for i in idxs]
        neus = [str(raw_neu[i] or "OTHER").upper() for i in idxs]
        skels = [str(raw_skel[i] or "plain") for i in idxs]
        dss = [str(raw_ds[i] or "unknown") for i in idxs]
    return regs, cats, neus, skels, dss


def _build_feature_matrix_polars(
    df: pl.DataFrame,
    eb: HierarchicalEB,
    include_postsim: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Fast Polars-native feature extraction avoiding Python list boxing on large DataFrames."""
    n = len(df)
    feat_names = list(BASE_PHYSICS_FEATURES) + (list(POSTSIM_EXTRA_FEATURES) if include_postsim else [])
    X = np.empty((n, len(feat_names)), dtype=np.float64)
    if n == 0:
        return X, feat_names

    schema = df.schema

    def _pl_finite(col: str) -> pl.Expr:
        if schema.get(col) == pl.Boolean:
            return pl.lit(float("nan"))
        e = pl.col(col).cast(pl.Float64, strict=False)
        return pl.when(e.is_finite()).then(e).otherwise(pl.lit(float("nan")))

    def _pl_log1p(col: str) -> pl.Expr:
        e = _pl_finite(col)
        return pl.when(e.is_finite()).then(e.clip(lower_bound=0.0).log1p()).otherwise(pl.lit(float("nan")))

    def _pl_zero(col: str) -> pl.Expr:
        return pl.col(col).cast(pl.Float64, strict=False).fill_null(0.0)

    def _pl_norm_str(col: str, default: str, *, upper: bool = False, lower: bool = False) -> pl.Expr:
        s = pl.col(col).cast(pl.String).fill_null(default)
        s = pl.when(s == "").then(pl.lit(default)).otherwise(s)
        if upper:
            s = s.str.to_uppercase()
        elif lower:
            s = s.str.to_lowercase()
        return s

    reg_e = _pl_norm_str("region", "OTHER", upper=True)
    cat_e = _pl_norm_str("ds_category", "unknown", lower=True)
    neu_e = _pl_norm_str("neutralization", "OTHER", upper=True)
    ac_e = _pl_finite("ds_alpha_count")
    ac_bucket = (
        pl.when(~ac_e.is_finite() | (ac_e < 0)).then(-1.0)
        .when(ac_e < 100).then(0.0)
        .when(ac_e < 1000).then(1.0)
        .when(ac_e < 5000).then(2.0)
        .when(ac_e < 20000).then(3.0)
        .otherwise(4.0)
    )
    exprs = [
        _pl_log1p("ds_alpha_count").alias("_c0"),
        ac_bucket.alias("_c1"),
        _pl_log1p("ds_user_count").alias("_c2"),
        _pl_finite("ds_coverage").alias("_c3"),
        _pl_finite("ds_date_coverage").alias("_c4"),
        _pl_zero("ds_underutilized").alias("_c5"),
        _pl_zero("ds_pbvkxvd").alias("_c6"),
        _pl_finite("ds_pyramid_mult").alias("_c7"),
        _pl_log1p("field_alpha_count_max").alias("_c8"),
        _pl_finite("field_coverage_min").alias("_c9"),
        _pl_finite("field_date_coverage_min").alias("_c10"),
        *[_pl_zero(c).alias(f"_s{i}") for i, c in enumerate(_ZERO_DEFAULT_STRUCT_COLS)],
        reg_e.replace_strict(_REGION_IDX, default=float(len(REGION_LIST) - 1), return_dtype=pl.Float64).alias("_c36"),
        neu_e.replace_strict(_NEU_IDX, default=float(len(NEU_LIST) - 1), return_dtype=pl.Float64).alias("_c37"),
        neu_e.is_in(list(CLUSTER_FRIENDLY_NEU)).cast(pl.Float64).alias("_c38"),
        cat_e.replace_strict(_CAT_IDX, default=float(len(CAT_LIST) - 1), return_dtype=pl.Float64).alias("_c39"),
        _pl_log1p("decay").alias("_c40"),
        _pl_finite("truncation").alias("_c41"),
        (pl.col("nan_handling").cast(pl.String).fill_null("").str.to_uppercase() == "ON").cast(pl.Float64).alias("_c42"),
        (pl.col("mode").cast(pl.String).fill_null("").str.to_uppercase() == "FULL").cast(pl.Float64).alias("_c43"),
    ]
    if include_postsim:
        exprs.extend(_pl_finite(c).alias(f"_p{i}") for i, c in enumerate(POSTSIM_EXTRA_FEATURES))

    non_eb = df.select(exprs).to_numpy()
    X[:, :44] = non_eb[:, :44]
    X[:, 44:52] = eb.transform_frame(_normalize_eb_frame(df))
    if include_postsim:
        X[:, 52:] = non_eb[:, 44:]
    return X, feat_names


def build_feature_matrix(
    rows: dict[str, list[Any]] | pl.DataFrame,
    eb: HierarchicalEB,
    include_postsim: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Construct the vectorized float64 physics + EB feature matrix."""
    if isinstance(rows, pl.DataFrame):
        return _build_feature_matrix_polars(rows, eb, include_postsim=include_postsim)
    n = len(rows["region"])
    feat_names = list(BASE_PHYSICS_FEATURES) + (list(POSTSIM_EXTRA_FEATURES) if include_postsim else [])
    X = np.empty((n, len(feat_names)), dtype=np.float64)
    if n == 0:
        return X, feat_names

    regs, cats, neus, skels, dss = _normalize_eb_columns(rows)

    ac = _col_float(rows["ds_alpha_count"])
    uc = _col_float(rows["ds_user_count"])
    fac = _col_float(rows["field_alpha_count_max"])
    dec = _col_float(rows["decay"])

    X[:, 0] = _log1p_nonneg(ac)
    ac_valid = np.isfinite(ac) & (ac >= 0.0)
    X[:, 1] = np.where(
        ac_valid,
        np.searchsorted(_ALPHA_BUCKET_EDGES, np.where(ac_valid, ac, 0.0), side="right").astype(np.float64),
        -1.0,
    )
    X[:, 2] = _log1p_nonneg(uc)
    X[:, 3] = _col_float(rows["ds_coverage"])
    X[:, 4] = _col_float(rows["ds_date_coverage"])
    X[:, 5] = _col_float_zero(rows["ds_underutilized"])
    X[:, 6] = _col_float_zero(rows["ds_pbvkxvd"])
    X[:, 7] = _col_float(rows["ds_pyramid_mult"])
    X[:, 8] = _log1p_nonneg(fac)
    X[:, 9] = _col_float(rows["field_coverage_min"])
    X[:, 10] = _col_float(rows["field_date_coverage_min"])
    for offset, col_name in enumerate(_ZERO_DEFAULT_STRUCT_COLS, start=11):
        X[:, offset] = _col_float_zero(rows[col_name])

    reg_default = float(len(REGION_LIST) - 1)
    neu_default = float(len(NEU_LIST) - 1)
    cat_default = float(len(CAT_LIST) - 1)
    reg_get, neu_get, cat_get = _REGION_IDX.get, _NEU_IDX.get, _CAT_IDX.get
    X[:, 36] = np.fromiter((reg_get(r, reg_default) for r in regs), dtype=np.float64, count=n)
    X[:, 37] = np.fromiter((neu_get(u, neu_default) for u in neus), dtype=np.float64, count=n)
    X[:, 38] = np.fromiter((1.0 if u in CLUSTER_FRIENDLY_NEU else 0.0 for u in neus), dtype=np.float64, count=n)
    X[:, 39] = np.fromiter((cat_get(c, cat_default) for c in cats), dtype=np.float64, count=n)
    X[:, 40] = _log1p_nonneg(dec)
    X[:, 41] = _col_float(rows["truncation"])
    X[:, 42] = np.fromiter(
        (1.0 if str(v or "").upper() == "ON" else 0.0 for v in rows["nan_handling"]),
        dtype=np.float64,
        count=n,
    )
    X[:, 43] = np.fromiter(
        (1.0 if str(v or "").upper() == "FULL" else 0.0 for v in rows["mode"]),
        dtype=np.float64,
        count=n,
    )
    X[:, 44:52] = eb.transform_batch(regs, cats, neus, skels, dss)

    if include_postsim:
        for offset, col_name in enumerate(POSTSIM_EXTRA_FEATURES, start=52):
            X[:, offset] = _col_float(rows[col_name])
    return X, feat_names


# ---------------------------------------------------------------------------
# Evaluation Metrics (Pure NumPy)
# ---------------------------------------------------------------------------

def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(y_score, kind="mergesort")
    s_sorted = y_score[order]
    n = len(s_sorted)
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    diff[1:-1] = s_sorted[1:] != s_sorted[:-1]
    edges = np.flatnonzero(diff)
    starts, ends = edges[:-1], edges[1:]
    avg_ranks = 0.5 * (starts + ends - 1) + 1.0
    ranks_sorted = np.repeat(avg_ranks, ends - starts)
    return float((ranks_sorted[pos[order]].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def r2_rmse_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else math.nan
    rmse = math.sqrt(ss_res / max(1, len(y_true)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    # Spearman
    rt = np.argsort(np.argsort(y_true)).astype(np.float64)
    rp = np.argsort(np.argsort(y_pred)).astype(np.float64)
    rt -= rt.mean()
    rp -= rp.mean()
    denom = float(np.linalg.norm(rt) * np.linalg.norm(rp))
    rho = float(np.dot(rt, rp) / denom) if denom > 1e-12 else math.nan
    return {"r2": round(r2, 4), "rmse": round(rmse, 4), "mae": round(mae, 4), "spearman": round(rho, 4)}


def _stratified_or_random_folds(y: np.ndarray, k: int = 5, stratify: bool = False, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    folds = np.zeros(n, dtype=np.int32)
    if stratify:
        for cls in (0, 1):
            cidx = np.where((y > 0.5) == bool(cls))[0]
            rng.shuffle(cidx)
            folds[cidx] = np.arange(len(cidx), dtype=np.int32) % k
    else:
        perm = rng.permutation(n)
        folds[perm] = np.arange(n, dtype=np.int32) % k
    return folds


def _top_importances(feat_names: list[str], imps: np.ndarray, top_k: int = 12) -> list[tuple[str, float]]:
    pairs = [(fn, round(float(v), 4)) for fn, v in zip(feat_names, imps)]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


def _fill_eb_cols(
    X_mat: np.ndarray,
    sub_idx: np.ndarray | None,
    col_dict: dict[str, list[Any]] | pl.DataFrame,
    eb_obj: HierarchicalEB,
    eb_start_col: int,
    *,
    normalized_frame: bool = False,
) -> np.ndarray:
    """Copy ``X_mat[sub_idx]`` (or all rows if ``sub_idx is None``) and overwrite its 8 EB columns."""
    out = X_mat.copy() if sub_idx is None else X_mat[sub_idx].copy()
    if out.shape[0] == 0:
        return out
    if isinstance(col_dict, pl.DataFrame):
        frame = col_dict if sub_idx is None else col_dict[sub_idx]
        if not normalized_frame:
            frame = _normalize_eb_frame(frame)
        out[:, eb_start_col : eb_start_col + 8] = eb_obj.transform_frame(frame)
        return out
    regs, cats, neus, skels, dss = _normalize_eb_columns(col_dict, sub_idx)
    out[:, eb_start_col : eb_start_col + 8] = eb_obj.transform_batch(regs, cats, neus, skels, dss)
    return out


# ---------------------------------------------------------------------------
# Model Training Pipeline (5-Fold Out-of-Fold EB + Pure-NumPy HistGBDT Ensemble)
# ---------------------------------------------------------------------------

def train_prior_models(df: pl.DataFrame, verbose: bool = True) -> dict[str, Any]:
    """Train 3 models (P_pass, PROD_CORRELATION, CLUSTER_TEST) + cell evidence tables."""
    t0 = time.time()
    # --- Build Cell Evidence Counts for UCB & Safe HIGH_RISK_DEAD Tagging ---
    # Track exact sample counts for (region, dataset, skeleton_family) and (region, dataset, skeleton_family, neu)
    valid_df = df.filter(pl.col("sharpe").is_not_null() & pl.col("fitness").is_not_null())
    n_valid = len(valid_df)

    def _norm_str(col: str, default: str) -> pl.Expr:
        s = pl.col(col).cast(pl.String).fill_null(default)
        return pl.when(s == "").then(pl.lit(default)).otherwise(s).alias(f"_{col}")

    def _agg_cells(frame: pl.DataFrame, group_cols: list[str]) -> dict[tuple[str, ...], dict[str, float]]:
        if frame.is_empty():
            return {}
        g = frame.group_by(group_cols).agg(
            pl.len().alias("_n"),
            pl.col("_passed").sum().alias("_passes"),
            pl.col("_s").max().alias("_max_s"),
            pl.col("_f").max().alias("_max_f"),
            pl.col("_s").sum().alias("_sum_s"),
        )
        key_cols = [g[c].to_list() for c in group_cols]
        ns = g["_n"].to_list()
        passes_l = g["_passes"].to_list()
        max_s_l = g["_max_s"].to_list()
        max_f_l = g["_max_f"].to_list()
        sum_s_l = g["_sum_s"].to_list()
        return {
            key: {
                "n": int(n_val),
                "passes": int(p_val),
                "max_s": float(ms) if (ms is not None and math.isfinite(ms)) else -99.0,
                "max_f": float(mf) if (mf is not None and math.isfinite(mf)) else -99.0,
                "sum_s": float(ss),
            }
            for key, n_val, p_val, ms, mf, ss in zip(
                zip(*key_cols), ns, passes_l, max_s_l, max_f_l, sum_s_l
            )
        }

    cell_frame = valid_df.select(
        _norm_str("region", "OTHER"),
        _norm_str("primary_dataset", "unknown"),
        _norm_str("skeleton_family", "plain"),
        _norm_str("neutralization", "OTHER"),
        pl.col("sharpe").cast(pl.Float64).alias("_s"),
        pl.col("fitness").cast(pl.Float64).alias("_f"),
    ).with_columns(
        ((pl.col("_s") >= 1.58) & (pl.col("_f") >= 1.0)).cast(pl.Int64).alias("_passed")
    )
    cell_rds: dict[tuple[str, str, str], dict[str, float]] = _agg_cells(
        cell_frame, ["_region", "_primary_dataset", "_skeleton_family"]
    )
    cell_rdsn: dict[tuple[str, str, str, str], dict[str, float]] = _agg_cells(
        cell_frame, ["_region", "_primary_dataset", "_skeleton_family", "_neutralization"]
    )
    ds_region_counts: dict[tuple[str, str], dict[str, float]] = _agg_cells(
        cell_frame, ["_region", "_primary_dataset"]
    )

    # --- Model 1: Signal Pass Rate P(S >= 1.58 & F >= 1.0) ---
    y_pass = cell_frame["_passed"].to_numpy().astype(np.float64, copy=False)
    folds_pass = _stratified_or_random_folds(y_pass, k=5, stratify=True, seed=42)
    oof_pass = np.zeros(n_valid, dtype=np.float64)

    # Vectorize static (non-EB) feature extraction ONCE outside the CV loop directly on Polars DataFrames.
    valid_eb_df = valid_df.select(_EB_SOURCE_COLS)
    valid_eb_norm = _normalize_eb_frame(valid_eb_df)
    eb_dummy = HierarchicalEB(prior_m=25.0).fit(valid_eb_df, y_pass)
    X_base_all, fnames_pre = build_feature_matrix(valid_df, eb_dummy, include_postsim=False)
    eb_start_col = len(BASE_PHYSICS_FEATURES) - 8

    pass_sub = 0.20 if n_valid > 50000 else (0.50 if n_valid > 15000 else 0.80)
    for fold in range(5):
        tr = np.where(folds_pass != fold)[0]
        va = np.where(folds_pass == fold)[0]
        eb_f = HierarchicalEB(prior_m=25.0).fit(valid_eb_df[tr], y_pass[tr])
        X_tr = _fill_eb_cols(X_base_all, tr, valid_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        X_va = _fill_eb_cols(X_base_all, va, valid_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        clf = NumpyHistGBDT(
            task="classification", n_estimators=40, max_depth=4, lr=0.10,
            reg_lambda=8.0, min_leaf=50, n_bins=23, subsample=pass_sub, colsample=0.65, seed=42 + fold,
        ).fit(X_tr, y_pass[tr])
        oof_pass[va] = clf.predict(X_va)

    auc_pass = roc_auc_score(y_pass, oof_pass)
    brier_pass = float(np.mean((y_pass - oof_pass) ** 2))
    eps = 1e-6
    logloss_pass = float(-np.mean(y_pass * np.log(np.clip(oof_pass, eps, 1 - eps)) +
                                  (1 - y_pass) * np.log(np.clip(1 - oof_pass, eps, 1 - eps))))

    # Full fit ensemble for Model 1
    eb_pass = eb_dummy
    X_pass_full = X_base_all
    model_pass = BootstrapPhysicsEnsemble(
        task="classification", n_models=3, n_estimators=40, max_depth=4, lr=0.10,
        reg_lambda=8.0, min_leaf=50, n_bins=23, subsample=pass_sub, colsample=0.65, seed=42,
    ).fit(X_pass_full, y_pass)
    imp_pass = _top_importances(fnames_pre, model_pass.feature_importances_, 12)

    if verbose:
        print(f"[build] Model 1 P(S>=1.58 & F>=1.0): n={n_valid} (pos={int(y_pass.sum())}, rate={y_pass.mean():.3%}) | "
              f"5-fold CV AUC={auc_pass:.4f}, Brier={brier_pass:.4f}, LogLoss={logloss_pass:.4f}", flush=True)

    # --- Model 2: Production Crowding E[PROD_CORRELATION] (Pre-Sim & Post-Sim+lPC) ---
    prod_df = df.filter(pl.col("prod_corr").is_not_null())
    n_prod = len(prod_df)
    y_prod = prod_df["prod_corr"].cast(pl.Float64).to_numpy().astype(np.float64, copy=False)
    folds_prod = _stratified_or_random_folds(y_prod, k=5, stratify=False, seed=43)
    oof_prod_pre = np.zeros(n_prod, dtype=np.float64)
    oof_prod_post = np.zeros(n_prod, dtype=np.float64)

    prod_eb_df = prod_df.select(_EB_SOURCE_COLS)
    prod_eb_norm = _normalize_eb_frame(prod_eb_df)
    eb_prod = HierarchicalEB(prior_m=10.0).fit(prod_eb_df, y_prod)
    X_prod_post, fnames_post = build_feature_matrix(prod_df, eb_prod, include_postsim=True)
    X_prod_pre = X_prod_post[:, : len(BASE_PHYSICS_FEATURES)]

    for fold in range(5):
        tr = np.where(folds_prod != fold)[0]
        va = np.where(folds_prod == fold)[0]
        eb_f = HierarchicalEB(prior_m=10.0).fit(prod_eb_df[tr], y_prod[tr])
        # Pre-sim (no lPC / no S,F,TO)
        Xtr_pre = _fill_eb_cols(X_prod_pre, tr, prod_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        Xva_pre = _fill_eb_cols(X_prod_pre, va, prod_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        m_pre = NumpyHistGBDT(
            task="regression", n_estimators=65, max_depth=3, lr=0.06,
            reg_lambda=8.0, min_leaf=12, subsample=0.8, colsample=0.8, seed=142 + fold,
        ).fit(Xtr_pre, y_prod[tr])
        oof_prod_pre[va] = m_pre.predict(Xva_pre)

        # Post-sim (with lPC + S,F,TO,M,lSelf)
        Xtr_post = _fill_eb_cols(X_prod_post, tr, prod_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        Xva_post = _fill_eb_cols(X_prod_post, va, prod_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        m_post = NumpyHistGBDT(
            task="regression", n_estimators=65, max_depth=3, lr=0.06,
            reg_lambda=8.0, min_leaf=12, subsample=0.8, colsample=0.8, seed=242 + fold,
        ).fit(Xtr_post, y_prod[tr])
        oof_prod_post[va] = m_post.predict(Xva_post)

    cv_prod_pre = r2_rmse_spearman(y_prod, oof_prod_pre)
    cv_prod_post = r2_rmse_spearman(y_prod, oof_prod_post)

    model_prod_pre = BootstrapPhysicsEnsemble(
        task="regression", n_models=3, n_estimators=65, max_depth=3, lr=0.06,
        reg_lambda=8.0, min_leaf=12, subsample=0.8, colsample=0.8, seed=142,
    ).fit(X_prod_pre, y_prod)
    model_prod_post = BootstrapPhysicsEnsemble(
        task="regression", n_models=3, n_estimators=65, max_depth=3, lr=0.06,
        reg_lambda=8.0, min_leaf=12, subsample=0.8, colsample=0.8, seed=242,
    ).fit(X_prod_post, y_prod)
    imp_prod_pre = _top_importances(fnames_pre, model_prod_pre.feature_importances_, 12)
    imp_prod_post = _top_importances(fnames_post, model_prod_post.feature_importances_, 12)

    if verbose:
        print(f"[build] Model 2 E[PROD_CORRELATION]: n={n_prod} (mean={y_prod.mean():.4f}) | "
              f"Pre-Sim CV R2={cv_prod_pre['r2']:.4f}, RMSE={cv_prod_pre['rmse']:.4f}, rho={cv_prod_pre['spearman']:.4f} | "
              f"Post-Sim(+lPC) CV R2={cv_prod_post['r2']:.4f}, RMSE={cv_prod_post['rmse']:.4f}, rho={cv_prod_post['spearman']:.4f}")

    # --- Model 3: Cluster Sharpe E[CLUSTER_TEST] (Pre-Sim & Post-Sim) ---
    clust_df = df.filter(pl.col("cluster_test").is_not_null())
    n_clust = len(clust_df)
    y_clust = clust_df["cluster_test"].cast(pl.Float64).to_numpy().astype(np.float64, copy=False)
    folds_clust = _stratified_or_random_folds(y_clust, k=5, stratify=False, seed=44)
    oof_clust_pre = np.zeros(n_clust, dtype=np.float64)
    oof_clust_post = np.zeros(n_clust, dtype=np.float64)

    clust_eb_df = clust_df.select(_EB_SOURCE_COLS)
    clust_eb_norm = _normalize_eb_frame(clust_eb_df)
    eb_clust_full = HierarchicalEB(prior_m=10.0).fit(clust_eb_df, y_clust)
    Xc_post_all, _ = build_feature_matrix(clust_df, eb_clust_full, include_postsim=True)
    Xc_pre_all = Xc_post_all[:, : len(BASE_PHYSICS_FEATURES)]

    clust_sub = 0.45 if n_clust > 10000 else 0.80
    for fold in range(5):
        tr = np.where(folds_clust != fold)[0]
        va = np.where(folds_clust == fold)[0]
        eb_f = HierarchicalEB(prior_m=10.0).fit(clust_eb_df[tr], y_clust[tr])
        Xtr_pre = _fill_eb_cols(Xc_pre_all, tr, clust_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        Xva_pre = _fill_eb_cols(Xc_pre_all, va, clust_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        m_pre = NumpyHistGBDT(
            task="regression", n_estimators=45, max_depth=3, lr=0.08,
            reg_lambda=8.0, min_leaf=20, n_bins=23, subsample=clust_sub, colsample=0.65, seed=342 + fold,
        ).fit(Xtr_pre, y_clust[tr])
        oof_clust_pre[va] = m_pre.predict(Xva_pre)

        Xtr_post = _fill_eb_cols(Xc_post_all, tr, clust_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        Xva_post = _fill_eb_cols(Xc_post_all, va, clust_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        m_post = NumpyHistGBDT(
            task="regression", n_estimators=45, max_depth=3, lr=0.08,
            reg_lambda=8.0, min_leaf=20, n_bins=23, subsample=clust_sub, colsample=0.65, seed=442 + fold,
        ).fit(Xtr_post, y_clust[tr])
        oof_clust_post[va] = m_post.predict(Xva_post)

    cv_clust_pre = r2_rmse_spearman(y_clust, oof_clust_pre)
    cv_clust_post = r2_rmse_spearman(y_clust, oof_clust_post)
    auc_clust_pre = roc_auc_score((y_clust >= 1.58).astype(np.float64), oof_clust_pre)
    auc_clust_post = roc_auc_score((y_clust >= 1.58).astype(np.float64), oof_clust_post)

    eb_clust = eb_clust_full
    model_clust_pre = BootstrapPhysicsEnsemble(
        task="regression", n_models=3, n_estimators=45, max_depth=3, lr=0.08,
        reg_lambda=8.0, min_leaf=20, n_bins=23, subsample=clust_sub, colsample=0.65, seed=342,
    ).fit(Xc_pre_all, y_clust)
    model_clust_post = BootstrapPhysicsEnsemble(
        task="regression", n_models=3, n_estimators=45, max_depth=3, lr=0.08,
        reg_lambda=8.0, min_leaf=20, n_bins=23, subsample=clust_sub, colsample=0.65, seed=442,
    ).fit(Xc_post_all, y_clust)
    imp_clust_pre = _top_importances(fnames_pre, model_clust_pre.feature_importances_, 12)
    imp_clust_post = _top_importances(fnames_post, model_clust_post.feature_importances_, 12)

    if verbose:
        print(f"[build] Model 3a E[CLUSTER_TEST] (all): n={n_clust} (mean={y_clust.mean():.4f}, pass>=1.58={(y_clust>=1.58).mean():.1%}) | "
              f"Pre-Sim CV R2={cv_clust_pre['r2']:.4f}, RMSE={cv_clust_pre['rmse']:.4f}, AUC(>=1.58)={auc_clust_pre:.4f} | "
              f"Post-Sim CV R2={cv_clust_post['r2']:.4f}, RMSE={cv_clust_post['rmse']:.4f}, AUC(>=1.58)={auc_clust_post:.4f}", flush=True)

    # --- Model 3b: Conditional Cluster Sharpe E[CLUSTER_TEST | S>=1.58 & F>=1.0] ---
    # Mathematically required so P(pass & CLUST>=1.58) = P(pass) * P(CLUST>=1.58 | pass) without double-counting!
    clust_cond_df = df.filter(
        pl.col("cluster_test").is_not_null() & (pl.col("sharpe") >= 1.58) & (pl.col("fitness") >= 1.0)
    )
    n_cc = len(clust_cond_df)
    y_cc = clust_cond_df["cluster_test"].cast(pl.Float64).to_numpy().astype(np.float64, copy=False)
    folds_cc = _stratified_or_random_folds(y_cc, k=5, stratify=False, seed=45)
    oof_cc_pre = np.zeros(n_cc, dtype=np.float64)
    cc_eb_df = clust_cond_df.select(_EB_SOURCE_COLS)
    cc_eb_norm = _normalize_eb_frame(cc_eb_df)
    eb_cc_full = HierarchicalEB(prior_m=10.0).fit(cc_eb_df, y_cc)
    Xcc_pre_all, _ = build_feature_matrix(clust_cond_df, eb_cc_full, include_postsim=False)
    for fold in range(5):
        tr = np.where(folds_cc != fold)[0]
        va = np.where(folds_cc == fold)[0]
        eb_f = HierarchicalEB(prior_m=10.0).fit(cc_eb_df[tr], y_cc[tr])
        Xtr_cc = _fill_eb_cols(Xcc_pre_all, tr, cc_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        Xva_cc = _fill_eb_cols(Xcc_pre_all, va, cc_eb_norm, eb_f, eb_start_col, normalized_frame=True)
        m_cc = NumpyHistGBDT(
            task="regression", n_estimators=50, max_depth=3, lr=0.07,
            reg_lambda=8.0, min_leaf=15, n_bins=23, subsample=0.8, colsample=0.7, seed=542 + fold,
        ).fit(Xtr_cc, y_cc[tr])
        oof_cc_pre[va] = m_cc.predict(Xva_cc)
    cv_cc_pre = r2_rmse_spearman(y_cc, oof_cc_pre)
    auc_cc_pre = roc_auc_score((y_cc >= 1.58).astype(np.float64), oof_cc_pre)
    model_clust_cond = BootstrapPhysicsEnsemble(
        task="regression", n_models=3, n_estimators=50, max_depth=3, lr=0.07,
        reg_lambda=8.0, min_leaf=15, n_bins=23, subsample=0.8, colsample=0.7, seed=542,
    ).fit(Xcc_pre_all, y_cc)
    imp_clust_cond = _top_importances(fnames_pre, model_clust_cond.feature_importances_, 12)

    if verbose:
        print(f"[build] Model 3b E[CLUSTER_TEST | pass]: n={n_cc} (mean={y_cc.mean():.4f}, pass>=1.58={(y_cc>=1.58).mean():.1%}) | "
              f"Pre-Sim CV R2={cv_cc_pre['r2']:.4f}, RMSE={cv_cc_pre['rmse']:.4f}, AUC(>=1.58)={auc_cc_pre:.4f}", flush=True)
        print(f"[build] Training finished in {time.time()-t0:.1f}s", flush=True)

    return {
        "version": 3,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fnames_pre": fnames_pre,
        "fnames_post": fnames_post,
        "eb_pass": eb_pass,
        "eb_prod": eb_prod,
        "eb_clust": eb_clust,
        "eb_clust_cond": eb_cc_full,
        "model_pass": model_pass,
        "model_prod_pre": model_prod_pre,
        "model_prod_post": model_prod_post,
        "model_clust_pre": model_clust_pre,
        "model_clust_post": model_clust_post,
        "model_clust_cond": model_clust_cond,
        "cell_rds": cell_rds,
        "cell_rdsn": cell_rdsn,
        "ds_region_counts": ds_region_counts,
        "cv_metrics": {
            "pass": {
                "n": n_valid, "pos": int(y_pass.sum()), "pos_rate": round(float(y_pass.mean()), 5),
                "auc": round(auc_pass, 4), "brier": round(brier_pass, 4), "logloss": round(logloss_pass, 4),
            },
            "prod_pre": {"n": n_prod, "mean": round(float(y_prod.mean()), 4), **cv_prod_pre},
            "prod_post": {"n": n_prod, "mean": round(float(y_prod.mean()), 4), **cv_prod_post},
            "clust_pre": {"n": n_clust, "mean": round(float(y_clust.mean()), 4), "auc_158": round(auc_clust_pre, 4), **cv_clust_pre},
            "clust_post": {"n": n_clust, "mean": round(float(y_clust.mean()), 4), "auc_158": round(auc_clust_post, 4), **cv_clust_post},
            "clust_cond": {"n": n_cc, "mean": round(float(y_cc.mean()), 4), "auc_158": round(auc_cc_pre, 4), **cv_cc_pre},
        },
        "feature_importance": {
            "pass": imp_pass,
            "prod_pre": imp_prod_pre,
            "prod_post": imp_prod_post,
            "clust_pre": imp_clust_pre,
            "clust_post": imp_clust_post,
            "clust_cond": imp_clust_cond,
        },
    }


# ---------------------------------------------------------------------------
# GrandMaster Utility + UCB + 70/30 Exploit/Explore Scoring
# ---------------------------------------------------------------------------

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def compute_gm_utility_and_ucb(
    p_pass: float,
    p_pass_std: float,
    pred_prod: float,
    pred_prod_std: float,
    pred_clust: float,
    pred_clust_std: float,
    region: str,
    is_single_dataset: int,
    ds_underutilized: int,
    ds_pbvkxvd: int,
    ds_pyramid_mult: float,
    is_pp_eligible: int,
    cell_n_rds: int,
    cell_rdsn_stats: dict[str, float] | None,
    beta: float = 0.50,
) -> dict[str, Any]:
    """Compute GrandMaster expected utility (pred_mean), epistemic uncertainty, UCB score,
    and MNAR-safe action tag (never hard-kills under-explored libraries)."""
    # Effective multiplier: GLB single-dataset + UU + PBVkxVD => 3.0 + (pyr - 1.0) = 3.0..3.4x
    if region == "GLB" and is_single_dataset and (ds_pbvkxvd or ds_underutilized):
        mult_eff = 3.0 + max(0.0, (ds_pyramid_mult - 1.0))
    else:
        mult_eff = max(1.0, ds_pyramid_mult)

    # Cluster test probability proxy (only active for GLB PBVkxVD or EUR/CHN)
    p_clust_ok = _sigmoid((pred_clust - 1.58) / 0.16)
    # Quality Factor penalty for high PROD_CORRELATION (steep decay above 0.55)
    prod_pen = max(0.05, 1.0 - 2.2 * (max(0.0, pred_prod - 0.35) ** 2))
    # Dual [Power Pool + Regular] bonus (EygJeO4: D1 + uu + <=8 ops + <=3 fields)
    pp_bonus = 1.15 if (is_pp_eligible and ds_underutilized) else 1.0

    pred_mean = float(p_pass * mult_eff * p_clust_ok * prod_pen * pp_bonus)

    # Epistemic uncertainty: combines finite-sample radius 1/sqrt(n+1) + tree ensemble variance
    count_unc = 1.0 / math.sqrt(cell_n_rds + 1.0)
    ens_unc = float(p_pass_std + 0.5 * pred_prod_std + 0.25 * pred_clust_std)
    # Scale uncertainty to utility units so beta ~ 0.5 gives sensible Exploit/Explore balance
    uncertainty = float(mult_eff * (0.28 * count_unc + 0.60 * ens_unc))
    ucb_score = float(pred_mean + beta * uncertainty)

    # MNAR-safe tagging: NEVER hard-kill new or under-explored combinations!
    if cell_n_rds < 5:
        action_tag = "EXPLORE_HIGH_UNCERTAINTY"
    elif (
        cell_rdsn_stats is not None
        and cell_rdsn_stats["n"] >= 8
        and cell_rdsn_stats["passes"] == 0
        and cell_rdsn_stats["max_s"] < 1.25
    ):
        action_tag = "HIGH_RISK_DEAD"
    elif pred_mean >= 0.35:
        action_tag = "EXPLOIT_TOP"
    else:
        action_tag = "NEUTRAL"

    return {
        "mult_eff": round(mult_eff, 2),
        "pred_mean": round(pred_mean, 4),
        "uncertainty": round(uncertainty, 4),
        "ucb_score": round(ucb_score, 4),
        "count_unc": round(count_unc, 4),
        "ens_unc": round(ens_unc, 4),
        "action_tag": action_tag,
    }


# ---------------------------------------------------------------------------
# Subcommand: build
# ---------------------------------------------------------------------------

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

_MEM_CACHE: dict[str, Any] = {}


def clear_memory_caches() -> None:
    """Clear process-local cached model bundles, catalog indexes, and Parquet frames."""
    _MEM_CACHE.clear()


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
            str(k): [[str(fname), float(val)] for fname, val in pairs]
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

    tmp_npz = npz_path.with_name(f"{npz_path.stem}.{_os.getpid()}.tmp.npz")
    try:
        np.savez(tmp_npz, **arrays)
        tmp_npz.replace(npz_path)
    except Exception:
        tmp_npz.unlink(missing_ok=True)
        raise

    _write_json_atomic(meta_path, meta)
    return meta_path, npz_path


def _load_bundle(rdir: Path) -> dict[str, Any]:
    """Load the trained prior model bundle from safe JSON + NPZ (`allow_pickle=False`)."""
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

    sig = (str(rdir.resolve()), _file_sig(meta_path), _file_sig(npz_path))
    hit = _MEM_CACHE.get("bundle")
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
    _MEM_CACHE["bundle"] = (sig, bundle)
    return bundle


def _load_catalog_fast_cached(rdir: Path) -> CatalogIndex:
    meta_root = rdir / "cache" / "metadata"
    sig = (_file_sig(meta_root / "datasets"), _file_sig(meta_root / "datafields"))
    hit = _MEM_CACHE.get("catalog_fast")
    if hit is not None and hit[0] == sig:
        return hit[1]
    cat = CatalogIndex.load_fast(rdir)
    _MEM_CACHE["catalog_fast"] = (sig, cat)
    return cat


def _load_known_ops_cached(rdir: Path) -> frozenset[str]:
    hit = _MEM_CACHE.get("known_ops")
    if hit is not None:
        return hit
    ops = load_known_operators(rdir)
    _MEM_CACHE["known_ops"] = ops
    return ops


def _load_parquet_cached(rdir: Path) -> pl.DataFrame:
    pp = rdir / "cache" / "sim_history_unified.parquet"
    if not pp.is_file():
        raise FileNotFoundError(f"Unified parquet not found: {pp}. Run `prior_ranker.py build` first.")
    sig = _file_sig(pp)
    hit = _MEM_CACHE.get("parquet_df")
    if hit is not None and hit[0] == sig:
        return hit[1]
    df = pl.read_parquet(pp)
    _MEM_CACHE["parquet_df"] = (sig, df)
    _MEM_CACHE.pop("rec_agg", None)
    return df


def warm_memory_caches(rdir: Path) -> None:
    _load_bundle(rdir)
    _load_catalog_fast_cached(rdir)
    _load_known_ops_cached(rdir)
    _load_parquet_cached(rdir)


def cmd_score_spec(args: argparse.Namespace) -> int:
    rdir = Path(research_paths.ensure_dir())
    bundle = _load_bundle(rdir)
    known_ops = _load_known_ops_cached(rdir)
    catalog = _load_catalog_fast_cached(rdir)

    spec_path = Path(args.spec).expanduser().resolve()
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
    rdir = Path(research_paths.ensure_dir())
    bundle = _load_bundle(rdir)
    df = _load_parquet_cached(rdir)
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

    # 2. Aggregate historical performance per dataset (cached per target_reg while parquet unchanged!)
    rec_cache = _MEM_CACHE.setdefault("rec_agg", {})
    if target_reg in rec_cache:
        xreg_map, best_xskel, treg_map = rec_cache[target_reg]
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
        rec_cache[target_reg] = (xreg_map, best_xskel, treg_map)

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
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
