"""Shared JSON float-sentinel codecs, vocabularies, and FASTEXPR parser for prior_ranker."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

if not __package__:
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

import cache_store

try:
    from ._gm_common import fast_loads as _fast_loads
except ImportError:
    from _gm_common import fast_loads as _fast_loads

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
    encoded = payload if pre_sanitized else _encode_json_safe(payload)
    with cache_store.atomic_write(path, newline="") as fh:
        json.dump(encoded, fh, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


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
# Constants & Unified AST-First FASTEXPR Parser
# ---------------------------------------------------------------------------

import fastexpr_ast
from research_app import pp_budget

AUX_GROUP_FIELDS = pp_budget.GROUPING_FIELDS | frozenset({
    "split", "adjfactor", "pv1_industry", "pv1_sector",
})

EXEMPT_BACKFILL_OPS = pp_budget.FREE_OPERATORS

KEYWORDS_AND_LITERALS = frozenset({
    "true", "false", "nan", "inf", "null", "none",
    "uniform", "gaussian", "cauchy", "constant", "all", "both", "left", "right",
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


def _parse_fastexpr_regex_fallback(cleaned: str, known_ops: frozenset[str]) -> tuple[int, int, list[str], list[str], list[str]]:
    """Fallback tokenizer used only for malformed historical ledger expressions."""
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
            if nxt_val == "(":
                total_ops += 1
                ops_used.append(val)
                if val in EXEMPT_BACKFILL_OPS:
                    backfill_ops += 1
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
                elif val not in seen_data:
                    seen_data.add(val)
                    data_fields.append(val)
    return total_ops, max(0, total_ops - backfill_ops), ops_used, data_fields, aux_fields


def parse_fastexpr(expr: str, known_ops: frozenset[str] = DEFAULT_OPERATORS) -> dict[str, Any]:
    """Structural parser for FASTEXPR delegating to ``fastexpr_ast`` and ``pp_budget``."""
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

    try:
        program = fastexpr_ast.parse(expr)
    except (fastexpr_ast.ParseError, RecursionError):
        total_ops, charged_ops, ops_used, data_fields, aux_fields = _parse_fastexpr_regex_fallback(
            cleaned, known_ops
        )
    else:
        usage = pp_budget.operator_usage(program)
        total_ops = int(usage["total"])
        charged_ops = int(usage["charged"])
        ops_used = []
        for node in program.walk():
            if isinstance(node, fastexpr_ast.Call):
                ops_used.append(node.name)
            elif isinstance(node, (fastexpr_ast.BinOp, fastexpr_ast.UnaryOp)):
                ops_used.append(node.op)
            elif isinstance(node, fastexpr_ast.Ternary):
                ops_used.append("?")
        data_fields = []
        aux_fields = []
        seen_data: set[str] = set()
        seen_aux: set[str] = set()
        for val in fastexpr_ast.field_names(program):
            low = val.lower()
            if low in KEYWORDS_AND_LITERALS or val in known_ops:
                continue
            if low in AUX_GROUP_FIELDS:
                if low not in seen_aux:
                    seen_aux.add(low)
                    aux_fields.append(low)
            elif val not in seen_data:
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
        "n_charged_ops": charged_ops,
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
