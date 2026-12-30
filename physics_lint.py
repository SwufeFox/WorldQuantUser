"""Track-aware compile-time physics IR for FASTEXPR expressions.

Unifies AST field/cadence propagation (``fastexpr_ast`` + ``field_contract``),
type/boundedness tracking (``expression_types``), and track-specific physical
invariants (``REGULAR``, ``PYRAMID``, ``POWER_POOL``/``PP``, ``OSMOSIS``, ``SUPER``)
into a single bottom-up pass with zero network calls.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re

import expression_types
import fastexpr_ast
import field_contract

GROUPING_FIELDS = frozenset({
    "country", "industry", "subindustry", "currency", "market", "sector", "exchange",
})
PP_FREE_OPERATORS = frozenset({"ts_backfill", "group_backfill"})
PP_MAX_OPERATORS = 8
PP_MAX_FIELDS = 3

TRACK_ALIASES: dict[str, str] = {
    "REGULAR": "REGULAR",
    "PP": "POWER_POOL",
    "POWER_POOL": "POWER_POOL",
    "POWERPOOL": "POWER_POOL",
    "PYRAMID": "PYRAMID",
    "1PYR": "PYRAMID",
    "OSMOSIS": "OSMOSIS",
    "SUPER": "SUPER",
    "SUPERALPHA": "SUPER",
    "ATOM": "ATOM",
    "SPC": "SPC",
}

#: Rolling change / variance / rank operators that degenerate into step-zero spikes
#: or 0/0 NaNs when applied with a window shorter than the underlying filing cadence.
_SHORT_WINDOW_SENSITIVE_OPS: dict[str, int] = {
    "ts_delta": 1,
    "ts_returns": 1,
    "ts_zscore": 1,
    "ts_av_diff": 1,
    "ts_std_dev": 1,
    "ts_rank": 1,
    "ts_ir": 1,
    "ts_skewness": 1,
    "ts_kurtosis": 1,
    "ts_corr": 2,
    "ts_regression": 2,
}

_BOUNDED_RANK_OPS = frozenset({
    "rank",
    "group_rank",
    "ts_rank",
    "quantile",
    "ts_quantile",
    "sign",
    "zscore",
    "group_zscore",
    "ts_zscore",
    "winsorize",
    "scale",
    "normalize",
    "rank_by_side",
    "sigmoid",
    "tanh",
    "arc_tan",
})

_DAILY_DATASETS = frozenset({"pv1", "pv13", "pv29", "pv30", "pricevolume"})
_DAILY_FIELDS = frozenset({
    "open", "high", "low", "close", "vwap", "volume", "returns",
    "adv20", "cap", "sharesout", "split", "dividend",
})
_DENSE_LEGACY_CATEGORIES = frozenset({
    "fundamental", "pv", "analyst", "model", "macro", "option",
})
_SPARSE_EVENT_CATEGORIES = frozenset({"news", "insiders", "sentiment"})
_TAIL_MAGNITUDE_DATASETS = frozenset({"option23", "fundamental94", "shortinterest3"})
_TAIL_MAGNITUDE_PREFIX_RE = re.compile(r"^(?:opt23|fnd94|si3|snt_si3)_", re.IGNORECASE)
_DENSE_FIELD_PREFIX_RE = re.compile(r"^(?:fnd\d+|fn_|anl\d+|mdl\d+|opt\d+|pv\d+)_", re.IGNORECASE)
_SUPER_COMPONENT_TOKENS = frozenset({
    "self_corr", "prod_corr", "turnover", "returns", "sharpe", "fitness",
    "margin", "drawdown", "weight", "pnl", "long_count", "short_count",
})


@dataclass(frozen=True)
class FieldPhysicsMeta:
    """Offline physical metadata for one datafield in a ``(region, universe, delay)`` scope."""

    field_id: str
    dataset: str = ""
    category: str = ""
    field_type: str = ""
    coverage: float | None = None
    alpha_count: int | None = None
    pyramid_multiplier: float | None = None
    cadence: str = "unknown"


@dataclass(frozen=True)
class SubtreeIR:
    """Synthesized physical attributes for an AST subtree."""

    expr_type: str = expression_types.UNKNOWN
    fields: frozenset[str] = frozenset()
    datasets: frozenset[str] = frozenset()
    categories: frozenset[str] = frozenset()
    cadence: str = "unknown"
    is_bounded_rank: bool = False
    min_coverage: float | None = None
    has_sparse_vector: bool = False


def normalize_track(track: str | None) -> str | None:
    """Normalize a CLI or spec track token into its canonical uppercase identifier."""
    if track is None:
        return None
    cleaned = "_".join(str(track).strip().upper().replace("-", " ").split())
    if not cleaned:
        return None
    if cleaned not in TRACK_ALIASES:
        raise ValueError(f"unsupported track {track!r}; expected one of {sorted(set(TRACK_ALIASES.values()))}")
    return TRACK_ALIASES[cleaned]


def _extract_id(val: object) -> str:
    if isinstance(val, Mapping):
        return str(val.get("id") or val.get("name") or "").strip()
    if isinstance(val, str):
        return val.strip()
    return ""


def infer_field_cadence(
    field_id: str,
    *,
    dataset: str = "",
    category: str = "",
    field_type: str = "",
    coverage: float | None = None,
) -> str:
    """Infer ``'daily' | 'quarterly' | 'annual' | 'event' | 'unknown'`` for *field_id*."""
    fid_low = str(field_id or "").strip().lower()
    if not fid_low or fid_low in GROUPING_FIELDS:
        return "unknown"
    if fid_low in _DAILY_FIELDS:
        return "daily"
    period = field_contract.infer_period(fid_low)
    if period.get("state") == "inferred" and period.get("value") in {"quarterly", "annual"}:
        return str(period["value"])
    ftype = str(field_type or "").upper()
    cat_low = str(category or "").lower()
    ds_low = str(dataset or "").lower()
    if ftype == "VECTOR":
        return "event"
    if cat_low in _SPARSE_EVENT_CATEGORIES and (coverage is not None and coverage < 0.55):
        return "event"
    if cat_low in {"pv", "option"} or ds_low in _DAILY_DATASETS:
        return "daily"
    return "unknown"


def build_field_physics_map(
    records: list[Mapping[str, object]] | tuple[Mapping[str, object], ...],
    *,
    region: str = "",
    delay: int = 1,
    pyramid_multipliers: Mapping[str, float] | None = None,
) -> dict[str, FieldPhysicsMeta]:
    """Build a ``{field_id: FieldPhysicsMeta}`` lookup from raw catalog records."""
    reg_up = str(region or "").strip().upper()
    try:
        d_int = int(delay) if delay is not None else 1
    except (TypeError, ValueError):
        d_int = 1
    pyr_map = pyramid_multipliers or {}
    out: dict[str, FieldPhysicsMeta] = {}
    for row in records or ():
        if not isinstance(row, Mapping):
            continue
        fid = str(row.get("id") or row.get("field_id") or "").strip()
        if not fid:
            continue
        ds = _extract_id(row.get("dataset")).lower()
        cat = _extract_id(row.get("category")).lower()
        ftype = str(row.get("type") or "").strip().upper()
        cov_raw = row.get("coverage")
        cov = float(cov_raw) if isinstance(cov_raw, (int, float)) else None
        ac_raw = row.get("alphaCount") if "alphaCount" in row else row.get("alpha_count")
        ac = int(ac_raw) if isinstance(ac_raw, (int, float)) else None

        mult: float | None = None
        if reg_up and cat:
            pyr_key = f"{reg_up}/D{d_int}/{cat.upper()}"
            if pyr_key in pyr_map and isinstance(pyr_map[pyr_key], (int, float)):
                mult = float(pyr_map[pyr_key])
        if mult is None:
            raw_mult = row.get("pyramidMultiplier") if "pyramidMultiplier" in row else row.get("pyramid_multiplier")
            if isinstance(raw_mult, (int, float)):
                mult = float(raw_mult)

        cadence = infer_field_cadence(fid, dataset=ds, category=cat, field_type=ftype, coverage=cov)
        out[fid] = FieldPhysicsMeta(
            field_id=fid,
            dataset=ds,
            category=cat,
            field_type=ftype,
            coverage=cov,
            alpha_count=ac,
            pyramid_multiplier=mult,
            cadence=cadence,
        )
    return out


def _merge_cadences(cadences: list[str]) -> str:
    known = [c for c in cadences if c and c != "unknown"]
    if not known:
        return "unknown"
    # Mixing a daily or event carrier (e.g. `atq / close`) introduces daily variation.
    if "daily" in known:
        return "daily"
    if "event" in known:
        return "event"
    if "quarterly" in known:
        return "quarterly"
    if "annual" in known:
        return "annual"
    return "unknown"


def _combine_ir(children: list[SubtreeIR], *, expr_type: str = expression_types.UNKNOWN, bounded: bool = False) -> SubtreeIR:
    fields: set[str] = set()
    datasets: set[str] = set()
    categories: set[str] = set()
    covs: list[float] = []
    sparse = False
    cads: list[str] = []
    for ch in children:
        fields.update(ch.fields)
        datasets.update(ch.datasets)
        categories.update(ch.categories)
        if ch.min_coverage is not None:
            covs.append(ch.min_coverage)
        if ch.has_sparse_vector:
            sparse = True
        cads.append(ch.cadence)
    return SubtreeIR(
        expr_type=expr_type,
        fields=frozenset(fields),
        datasets=frozenset(datasets),
        categories=frozenset(categories),
        cadence=_merge_cadences(cads),
        is_bounded_rank=bounded,
        min_coverage=min(covs) if covs else None,
        has_sparse_vector=sparse,
    )


def _call_window(node: fastexpr_ast.Call, arg_index: int) -> float | None:
    if len(node.args) > arg_index:
        val = fastexpr_ast.numeric_value(node.args[arg_index])
        if val is not None:
            return val
    for k, v in node.kwargs:
        if k.lower() in {"d", "days", "window", "lookback"}:
            val = fastexpr_ast.numeric_value(v)
            if val is not None:
                return val
    return None


def _count_pp_operators(program: fastexpr_ast.Program) -> dict[str, int]:
    total = 0
    free = 0
    roots: list[fastexpr_ast.Node] = [value for _, value in program.assignments]
    if program.signal is not None:
        roots.append(program.signal)
    for root in roots:
        for node in root.walk():
            if isinstance(node, fastexpr_ast.Call):
                total += 1
                if node.name.lower() in PP_FREE_OPERATORS:
                    free += 1
            elif isinstance(node, (fastexpr_ast.BinOp, fastexpr_ast.UnaryOp)):
                total += 1
            elif isinstance(node, fastexpr_ast.Ternary):
                total += 2
    return {"total": total, "free": free, "charged": total - free}


def _check_heavy_tail_power(
    op_label: str,
    exponent: float,
    base_ir: SubtreeIR,
    field_meta: Mapping[str, FieldPhysicsMeta],
    warnings: list[dict],
) -> None:
    if exponent <= 1.0 or base_ir.is_bounded_rank or not base_ir.fields:
        return
    metas = [field_meta.get(fid) for fid in sorted(base_ir.fields)]
    known_metas = [m for m in metas if m is not None]
    if known_metas:
        all_sparse = all(
            m.field_type == "VECTOR"
            or (m.coverage is not None and m.coverage < 0.50)
            or (m.category in _SPARSE_EVENT_CATEGORIES and (m.coverage is None or m.coverage < 0.65))
            for m in known_metas
        )
        if all_sparse:
            return
        dense_hits = [
            m for m in known_metas
            if (
                (m.coverage is None or m.coverage >= 0.65)
                and (
                    m.category in _DENSE_LEGACY_CATEGORIES
                    or (m.alpha_count is not None and m.alpha_count >= 300)
                )
            )
        ]
        if dense_hits:
            hit = dense_hits[0]
            ds_label = hit.dataset or hit.category or hit.field_id
            cov_txt = f", coverage={hit.coverage:.2f}" if hit.coverage is not None else ""
            warnings.append({
                "code": "pp_dense_heavy_tail_power",
                "severity": "warning",
                "operator": op_label,
                "field": hit.field_id,
                "exponent": exponent,
                "message": (
                    f"{op_label} with exponent {exponent:g} > 1 on unranked dense field '{hit.field_id}' "
                    f"({ds_label}{cov_txt}) amplifies heavy-tail extremes toward crowded outliers; "
                    f"wrap in rank()/zscore()/winsorize() first or keep exponent <= 1"
                ),
            })
            return
    else:
        for fid in sorted(base_ir.fields):
            if _DENSE_FIELD_PREFIX_RE.match(fid):
                warnings.append({
                    "code": "pp_dense_heavy_tail_power",
                    "severity": "warning",
                    "operator": op_label,
                    "field": fid,
                    "exponent": exponent,
                    "message": (
                        f"{op_label} with exponent {exponent:g} > 1 on unranked dense legacy field '{fid}' "
                        f"amplifies heavy-tail kurtosis; rank or winsorize before applying p > 1"
                    ),
                })
                return


def build_physics_ir(
    program: fastexpr_ast.Program,
    *,
    field_meta: Mapping[str, FieldPhysicsMeta] | None = None,
    field_types: Mapping[str, str] | None = None,
    track: str | None = None,
    decay: int | float | None = None,
    region: str = "",
    delay: int = 1,
    pyramid_multipliers: Mapping[str, float] | None = None,
) -> tuple[SubtreeIR, list[dict], list[dict]]:
    """Synthesize root :class:`SubtreeIR` and collect ``(errors, warnings)`` in one AST pass."""
    norm_track = normalize_track(track)
    fmeta = field_meta or {}
    ftypes = field_types or {}
    errors: list[dict] = []
    warnings: list[dict] = []
    env: dict[str, SubtreeIR] = {}

    def eval_node(node: fastexpr_ast.Node | None) -> SubtreeIR:
        if node is None:
            return SubtreeIR()
        if isinstance(node, fastexpr_ast.Number):
            return SubtreeIR(expr_type=expression_types.SCALAR, is_bounded_rank=True)
        if isinstance(node, fastexpr_ast.String):
            return SubtreeIR(expr_type=expression_types.SCALAR)
        if isinstance(node, fastexpr_ast.Field):
            name = node.name
            if name in env:
                return env[name]
            low = name.lower()
            if low in {"true", "false", "nan", "inf", "null", "none"}:
                return SubtreeIR(expr_type=expression_types.SCALAR)
            if low in GROUPING_FIELDS:
                return SubtreeIR(expr_type=expression_types.GROUP)
            meta = fmeta.get(name)
            ftype = (
                meta.field_type
                if (meta and meta.field_type)
                else str(ftypes.get(name) or expression_types.UNKNOWN).upper()
            )
            cad = (
                meta.cadence
                if (meta and meta.cadence != "unknown")
                else infer_field_cadence(
                    name,
                    dataset=meta.dataset if meta else "",
                    category=meta.category if meta else "",
                    field_type=ftype,
                    coverage=meta.coverage if meta else None,
                )
            )
            ds_set = frozenset({meta.dataset}) if (meta and meta.dataset) else frozenset()
            cat_set = frozenset({meta.category}) if (meta and meta.category) else frozenset()
            cov = meta.coverage if meta else None
            sparse = bool(ftype == "VECTOR" or (cov is not None and cov < 0.50))
            return SubtreeIR(
                expr_type=ftype,
                fields=frozenset({name}),
                datasets=ds_set,
                categories=cat_set,
                cadence=cad,
                is_bounded_rank=False,
                min_coverage=cov,
                has_sparse_vector=sparse,
            )
        if isinstance(node, fastexpr_ast.UnaryOp):
            sub = eval_node(node.operand)
            if node.op == "-" and isinstance(node.operand, fastexpr_ast.Call):
                inner_op = node.operand.name.lower()
                if inner_op in {"ts_delta", "ts_returns"} and node.operand.args:
                    win = _call_window(node.operand, 1)
                    if win is not None and win <= 5 and sub.cadence not in {"quarterly", "annual"}:
                        drift_fields = []
                        for fid in sorted(sub.fields):
                            m = fmeta.get(fid)
                            beh = field_contract.infer_behavioral_regime(
                                fid,
                                dataset=m.dataset if m else "",
                                category=m.category if m else "",
                            )
                            if beh.get("value") == "underreaction_drift":
                                drift_fields.append(fid)
                        if drift_fields:
                            warnings.append({
                                "code": "behavioral_underreaction_short_reversal",
                                "severity": "warning",
                                "operator": f"-{node.operand.name}",
                                "window": win,
                                "fields": drift_fields,
                                "message": (
                                    f"reversing post-event/revision field(s) {drift_fields} over ultra-short window "
                                    f"{win:g}d fights behavioral underreaction drift (typical continuation 15..90d)"
                                ),
                            })
            return _combine_ir([sub], expr_type=sub.expr_type, bounded=sub.is_bounded_rank)
        if isinstance(node, fastexpr_ast.BinOp):
            left = eval_node(node.left)
            right = eval_node(node.right)
            if node.op == "^" and norm_track == "POWER_POOL":
                exp_val = fastexpr_ast.numeric_value(node.right)
                if exp_val is not None and exp_val > 1.0:
                    _check_heavy_tail_power("^", exp_val, left, fmeta, warnings)
            bounded = False
            if node.op in {"+", "-"}:
                if (left.is_bounded_rank and right.expr_type == expression_types.SCALAR) or (
                    right.is_bounded_rank and left.expr_type == expression_types.SCALAR
                ):
                    bounded = True
            elif node.op == "*":
                if (
                    (left.is_bounded_rank and right.expr_type == expression_types.SCALAR)
                    or (right.is_bounded_rank and left.expr_type == expression_types.SCALAR)
                    or (left.is_bounded_rank and right.is_bounded_rank)
                ):
                    bounded = True
            elif node.op == "/":
                if left.is_bounded_rank and right.expr_type == expression_types.SCALAR:
                    bounded = True
            return _combine_ir([left, right], expr_type=expression_types.MATRIX, bounded=bounded)
        if isinstance(node, fastexpr_ast.Ternary):
            c_ir = eval_node(node.condition)
            t_ir = eval_node(node.when_true)
            f_ir = eval_node(node.when_false)
            return _combine_ir(
                [c_ir, t_ir, f_ir],
                expr_type=t_ir.expr_type,
                bounded=bool(t_ir.is_bounded_rank and f_ir.is_bounded_rank),
            )
        if isinstance(node, fastexpr_ast.Call):
            op_low = node.name.lower()
            arg_irs = [eval_node(a) for a in node.args]
            kw_irs = [eval_node(v) for _, v in node.kwargs]

            # 1. Cadence x Window check across ALL tracks
            if op_low in _SHORT_WINDOW_SENSITIVE_OPS and arg_irs:
                win_idx = _SHORT_WINDOW_SENSITIVE_OPS[op_low]
                window = _call_window(node, win_idx)
                target_irs = arg_irs[:win_idx]
                eff_cad = _merge_cadences([ir.cadence for ir in target_irs])
                if window is not None and eff_cad in {"quarterly", "annual"}:
                    min_win = 20 if eff_cad == "quarterly" else 60
                    rec_win = 63 if eff_cad == "quarterly" else 252
                    if window < min_win:
                        slow_fields = sorted({f for ir in target_irs for f in ir.fields})
                        errors.append({
                            "code": "cadence_window_mismatch",
                            "severity": "error",
                            "operator": node.name,
                            "cadence": eff_cad,
                            "window": window,
                            "min_window": min_win,
                            "fields": slow_fields,
                            "message": (
                                f"{node.name}(..., {window:g}) on {eff_cad} field(s) {slow_fields} "
                                f"is shorter than the {eff_cad} reporting cadence (min {min_win}d, recommended >={rec_win}d) "
                                f"and produces step-zero / NaN noise"
                            ),
                        })

            # 1b. Market behavioral overreaction shock smoothed over excessive >=252d horizon
            if op_low in {"ts_mean", "ts_decay_linear"} and arg_irs:
                win_smooth = _call_window(node, 1)
                sub_fields = sorted(arg_irs[0].fields)
                is_micro_shock = bool(sub_fields) and all(
                    f.lower() == "returns"
                    or f.lower().startswith(("imb_", "imbalance"))
                    or (f in fmeta and (fmeta[f].category == "imbalance" or fmeta[f].dataset.startswith("imbalance")))
                    for f in sub_fields
                )
                if (
                    win_smooth is not None
                    and win_smooth >= 252
                    and is_micro_shock
                    and not arg_irs[0].is_bounded_rank
                ):
                    warnings.append({
                        "code": "behavioral_overreaction_excess_horizon",
                        "severity": "warning",
                        "operator": node.name,
                        "window": win_smooth,
                        "fields": sub_fields,
                        "message": (
                            f"{node.name}({', '.join(sub_fields)}, {win_smooth:g}) smooths daily microstructure/flow shock "
                            f"over >=252d (diluting short-horizon overreaction); isolate horizon or condition by volatility"
                        ),
                    })

            # 1c. Uniform rank/group_rank compression on continuous tail-carry datasets
            if op_low in {"rank", "group_rank"} and arg_irs and not arg_irs[0].is_bounded_rank:
                tail_fields = sorted(
                    f for f in arg_irs[0].fields
                    if (f in fmeta and fmeta[f].dataset in _TAIL_MAGNITUDE_DATASETS)
                    or _TAIL_MAGNITUDE_PREFIX_RE.match(f)
                )
                if tail_fields:
                    warnings.append({
                        "code": "tail_signal_uniform_rank_compression",
                        "severity": "warning",
                        "operator": node.name,
                        "fields": tail_fields,
                        "message": (
                            f"{node.name}(...) flattens extreme tail magnitude on continuous skew/ratio field(s) "
                            f"{tail_fields}; prefer group_zscore(..., grp) + concave signed_power(..., p<1)"
                        ),
                    })

            # 2. Power Pool heavy-tail power operator check
            if norm_track == "POWER_POOL" and op_low in {"signed_power", "power"} and len(node.args) >= 2:
                exp_val = fastexpr_ast.numeric_value(node.args[1])
                if exp_val is not None and exp_val > 1.0:
                    _check_heavy_tail_power(node.name, exp_val, arg_irs[0], fmeta, warnings)

            sig = expression_types.SIGNATURES.get(op_low)
            ret_type = sig[1] if sig is not None else expression_types.UNKNOWN
            bounded = op_low in _BOUNDED_RANK_OPS or (
                op_low in {"ts_mean", "ts_decay_linear", "group_neutralize", "hump"}
                and bool(arg_irs)
                and arg_irs[0].is_bounded_rank
            )
            return _combine_ir([*arg_irs, *kw_irs], expr_type=ret_type, bounded=bounded)
        return SubtreeIR()

    for var_name, rhs in program.assignments:
        env[var_name] = eval_node(rhs)
    root_ir = eval_node(program.signal)

    # Whole-expression track invariants (include all referenced datafields across assignments & signal)
    all_fields = sorted(
        f for f in fastexpr_ast.field_names(program)
        if f.lower() not in GROUPING_FIELDS
    )

    if norm_track == "PYRAMID":
        cats = sorted({
            fmeta[f].category
            for f in all_fields
            if f in fmeta and fmeta[f].category
        })
        if len(cats) >= 3:
            errors.append({
                "code": "pyramid_category_overflow",
                "severity": "error",
                "categories": cats,
                "message": (
                    f"pyramid track expression crosses {len(cats)} dataset categories ({', '.join(cats)}); "
                    f"BRAIN sets MATCHES_PYRAMID effective=0 when crossing >=3 categories"
                ),
            })
        elif len(cats) == 2:
            warnings.append({
                "code": "pyramid_category_split",
                "severity": "warning",
                "categories": cats,
                "message": f"expression mixes 2 dataset categories ({', '.join(cats)}), splitting single-pyramid purity",
            })

        reg_up = str(region or "").strip().upper()
        try:
            d_int = int(delay) if delay is not None else 1
        except (TypeError, ValueError):
            d_int = 1
        pyr_map = pyramid_multipliers or {}
        for fid in all_fields:
            meta = fmeta.get(fid)
            mult = meta.pyramid_multiplier if meta is not None else None
            if mult is None and meta is not None and reg_up and meta.category:
                pkey = f"{reg_up}/D{d_int}/{meta.category.upper()}"
                if pkey in pyr_map:
                    mult = float(pyr_map[pkey])
            if mult is not None and mult <= 1.100001:
                errors.append({
                    "code": "pyramid_low_multiplier_dilution",
                    "severity": "error",
                    "field": fid,
                    "category": meta.category if meta else "",
                    "multiplier": round(mult, 3),
                    "message": (
                        f"field '{fid}' belongs to low-multiplier pyramid ({mult:.2f}x <= 1.1x), "
                        f"diluting pyramid multiplier value"
                    ),
                })

    elif norm_track == "OSMOSIS":
        known_covs = [(f, fmeta[f]) for f in all_fields if f in fmeta]
        has_dense_carrier = any(
            m.coverage is not None and m.coverage >= 0.75 and m.field_type == "MATRIX"
            for _, m in known_covs
        )
        for fid, meta in known_covs:
            is_low_cov = meta.coverage is not None and meta.coverage < 0.50
            is_sparse_vec = meta.field_type == "VECTOR" and (meta.coverage is None or meta.coverage < 0.65)
            if (is_low_cov or is_sparse_vec) and not has_dense_carrier:
                cov_txt = f"{meta.coverage:.2f}" if meta.coverage is not None else "unknown"
                warnings.append({
                    "code": "osmosis_sparse_event_liquidity",
                    "severity": "warning",
                    "field": fid,
                    "coverage": meta.coverage,
                    "message": (
                        f"osmosis track: sparse/low-coverage field '{fid}' (type={meta.field_type or 'MATRIX'}, "
                        f"coverage={cov_txt}) without a dense carrier risks severe investabilityConstrained (IC) liquidity decay"
                    ),
                })
        if decay is not None and float(decay) < 4 and root_ir.cadence in {"daily", "event"}:
            warnings.append({
                "code": "osmosis_turnover_decay_risk",
                "severity": "warning",
                "decay": decay,
                "message": (
                    f"osmosis track: fast {root_ir.cadence} signal with decay={decay} (<4) risks high turnover "
                    f"(>0.20) and reduced Osmosis weight retention"
                ),
            })

    elif norm_track == "POWER_POOL":
        op_counts = _count_pp_operators(program)
        if op_counts["charged"] > PP_MAX_OPERATORS:
            errors.append({
                "code": "pp_operator_budget",
                "severity": "error",
                "charged_operators": op_counts["charged"],
                "limit": PP_MAX_OPERATORS,
                "message": (
                    f"Power Pool charges {op_counts['charged']} operators (limit {PP_MAX_OPERATORS}; "
                    f"ts_backfill/group_backfill exempt)"
                ),
            })
        if len(all_fields) > PP_MAX_FIELDS:
            errors.append({
                "code": "pp_field_budget",
                "severity": "error",
                "field_count": len(all_fields),
                "limit": PP_MAX_FIELDS,
                "fields": all_fields,
                "message": f"Power Pool allows at most {PP_MAX_FIELDS} non-grouping datafields (found {len(all_fields)}: {all_fields})",
            })
        ds_set = sorted({fmeta[f].dataset for f in all_fields if f in fmeta and fmeta[f].dataset})
        if len(ds_set) > 1:
            errors.append({
                "code": "pp_multi_dataset",
                "severity": "error",
                "datasets": ds_set,
                "message": f"Power Pool requires single-dataset purity where possible; expression spans {len(ds_set)} datasets ({', '.join(ds_set)})",
            })

    elif norm_track == "SUPER":
        illegal_fields = [
            f for f in all_fields
            if (f in fmeta or _DENSE_FIELD_PREFIX_RE.match(f))
            and f.lower() not in _SUPER_COMPONENT_TOKENS
            and not f.lower().startswith(("stats.", "alpha."))
        ]
        if illegal_fields:
            errors.append({
                "code": "super_regular_datafield_in_combo",
                "severity": "error",
                "fields": illegal_fields,
                "message": (
                    f"SuperAlpha selection/combo expressions cannot reference raw regular datafields {illegal_fields}; "
                    f"use component alpha properties (e.g. prod_corr, self_corr, turnover, stats.returns)"
                ),
            })

    return root_ir, errors, warnings


def physics_findings(
    program: fastexpr_ast.Program | None,
    *,
    field_meta: Mapping[str, FieldPhysicsMeta] | None = None,
    field_types: Mapping[str, str] | None = None,
    track: str | None = None,
    decay: int | float | None = None,
    region: str = "",
    delay: int = 1,
    pyramid_multipliers: Mapping[str, float] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Return ``(errors, warnings)`` from the Track-Aware Physics Lint IR for *program*."""
    if program is None:
        return [], []
    _, errs, warns = build_physics_ir(
        program,
        field_meta=field_meta,
        field_types=field_types,
        track=track,
        decay=decay,
        region=region,
        delay=delay,
        pyramid_multipliers=pyramid_multipliers,
    )
    return errs, warns
