#!/usr/bin/env python3
"""GrandMaster (GM) offline pre-sim spec guard, post-sim ledger triage, and pyramid gap auditor.

Implements the empirical GrandMaster rules (BRAIN posts 45175503669271 & 46082878784919):
  - `spec`:
      1. Exact platform operator count via `expression_lint.estimate_operator_count`
         (target <=6 ops, hard block >8 unless `--allow-over-8`).
      2. Full offline FASTEXPR lint (`expression_lint.lint_expression`) against the
         workspace's cached live operator index (catches invalid ops like `regression_neut`,
         unbalanced parens, reserved assignment targets, arity mismatches).
      3. AST field extraction via `fastexpr_ast.field_names`: default 1 data field;
         any arm with >=2 data fields requires a non-empty `economic_relation` string.
      4. `vec_*` + `nanHandling="OFF"` trap warning.
      5. Target pyramid classification against `<research_dir>/pyramid-gaps-live.json`
         (`LIT(>=3)`, `GAP_2/3(1_away)`, `GAP_1/3(2_away)`, `BLANK_0/3`).
  - `ledger`:
      1. Separates Regular-bar `0-FAIL` (`S>=2.08` for `CHN`, `S>=1.58` elsewhere, `F>=1.0`)
         from `PP_ONLY` passes.
      2. Computes GM OOS survival metric `margin / breakeven` (`USA/EUR=10.8bp`,
         other=`16.2bp`): `GM_GOLD (>=2.0x)`, `OK (1.5-2.0x)`, `THIN (1.0-1.5x)`, `BLOCK (<1.0x)`.
      3. Computes `5 / 10 / 20 bps` cost-adjusted net Sharpe for every candidate.
      4. Surfaces Stage-1 mothers (`|S|>=0.9`, `nfail>0`, `margin>=1.0x BE`).
  - `pyramids`:
      1. Reports live pyramid gap buckets (`LIT`, `GAP_2/3`, `GAP_1/3`) vs GM 65+ buffer.
      2. Optional `--xray` scans `ACTIVE` alphas in `<research_dir>/alpha-registry.jsonl`
         for 6-dim GM hygiene (`avg_ops`, `% <=6 ops`, `% >=2.0x BE`, `% <1.0x BE`).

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

# Ultra-fast Unix-socket shortcut to the unified main CLI app daemon BEFORE heavy imports
if __name__ == "__main__":
    _try_dispatch_tool("gm_audit", __file__, timeout=30.0)

import argparse
import collections
import json
import math
from pathlib import Path
import re
import statistics
import sys
import threading
from typing import Any

if not __package__:
    _REPO_ROOT = str(Path(__file__).resolve().parents[1])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

import expression_lint
import fastexpr_ast
import registry_index
import research_paths
from research_app import book_marginal, consultant_scope

__all__ = [
    "BREAKEVEN_BP",
    "GM_PYRAMID_BUFFER_TARGET",
    "analyze_expression",
    "audit_ledger",
    "audit_pyramids",
    "audit_spec",
    "clear_memory_caches",
    "load_cached_operator_index",
    "main",
    "net_sharpe_bps",
    "warm_memory_caches",
]

BREAKEVEN_BP: dict[str, float] = {
    "USA": 10.8,
    "EUR": 10.8,
    "GLB": 16.2,
    "CHN": 16.2,
    "ASI": 16.2,
    "JPN": 16.2,
    "IND": 16.2,
    "KOR": 16.2,
    "TWN": 16.2,
    "HKG": 16.2,
}
DEFAULT_BREAKEVEN_BP = 16.2
GM_PYRAMID_BUFFER_TARGET = 65

GROUP_TOKENS = frozenset({
    "market", "sector", "industry", "subindustry", "country", "exchange", "currency",
    "densify", "true", "false", "gaussian", "uniform", "cauchy", "std", "driver",
    "sigma", "hump", "filter", "dense", "constant", "range", "mode", "nlength",
    "lag", "rettype", "bucket", "buckets", "skip", "nan",
})
_VEC_OP_RE = re.compile(r"\bvec_[a-z0-9_]+\s*\(", re.IGNORECASE)

_CACHE_LOCK = threading.RLock()
_OP_INDEX_CACHE: dict[str, tuple[tuple[str, int] | None, dict[str, dict[str, Any]] | None]] = {}
_CATALOG_CACHE: dict[str, tuple[tuple[str, int] | None, expression_lint.LintCatalog]] = {}


def clear_memory_caches() -> None:
    """Clear workspace-scoped cached operator indices and lint catalogs."""
    with _CACHE_LOCK:
        _OP_INDEX_CACHE.clear()
        _CATALOG_CACHE.clear()


def _resolve_rdir(research_dir: str | Path | None = None) -> Path:
    if research_dir is not None:
        return Path(research_dir).expanduser().resolve()
    return Path(research_paths.ensure_dir()).resolve()


def _latest_operator_cache_file(rdir: Path) -> tuple[Path, tuple[str, int]] | None:
    op_dir = rdir / "cache" / "metadata" / "operators"
    if not op_dir.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for path in op_dir.glob("*.json"):
        try:
            st = path.stat()
        except OSError:
            continue
        if best is None or st.st_mtime_ns > best[0]:
            best = (st.st_mtime_ns, path)
    if best is None:
        return None
    return best[1], (str(best[1]), best[0])


def load_cached_operator_index(research_dir: str | Path | None = None) -> dict[str, dict[str, Any]] | None:
    """Load the workspace's cached BRAIN operator index offline, or ``None`` if absent."""
    rdir = _resolve_rdir(research_dir)
    key = str(rdir)
    latest = _latest_operator_cache_file(rdir)
    sig = latest[1] if latest is not None else None
    with _CACHE_LOCK:
        cached = _OP_INDEX_CACHE.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]
    op_index: dict[str, dict[str, Any]] | None = None
    if latest is not None:
        try:
            raw = _fast_loads(latest[0].read_bytes())
            records = raw.get("payload") if isinstance(raw, dict) else raw
            if isinstance(records, list) and records:
                op_index = expression_lint.build_operator_index(records)
        except Exception:
            op_index = None
    with _CACHE_LOCK:
        _OP_INDEX_CACHE[key] = (sig, op_index)
    return op_index


def _load_lint_catalog(research_dir: str | Path | None = None) -> expression_lint.LintCatalog:
    rdir = _resolve_rdir(research_dir)
    key = str(rdir)
    latest = _latest_operator_cache_file(rdir)
    sig = latest[1] if latest is not None else None
    with _CACHE_LOCK:
        cached = _CATALOG_CACHE.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]
    op_index = load_cached_operator_index(rdir)
    catalog = expression_lint.prepare_catalog(operator_index=op_index)
    with _CACHE_LOCK:
        _CATALOG_CACHE[key] = (sig, catalog)
    return catalog


def warm_memory_caches(research_dir: str | Path | None = None) -> dict[str, Any]:
    """Preload cached operator index and lint catalog into RAM for fast warm serving."""
    rdir = _resolve_rdir(research_dir)
    op_index = load_cached_operator_index(rdir)
    _load_lint_catalog(rdir)
    return {
        "research_dir": str(rdir),
        "cached_operators": len(op_index) if op_index else 0,
    }


def _extract_data_fields(expr: str) -> tuple[list[str], str | None]:
    """Return non-group datafield identifiers in first-use order using ``fastexpr_ast``."""
    try:
        parsed = fastexpr_ast.parse(expr)
    except fastexpr_ast.ParseError as exc:
        return [], str(exc)
    fields: list[str] = []
    for name in fastexpr_ast.field_names(parsed):
        if name.lower() in GROUP_TOKENS:
            continue
        if name not in fields:
            fields.append(name)
    return fields, None


def analyze_expression(
    expr: str,
    *,
    catalog: expression_lint.LintCatalog | None = None,
    research_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute exact platform operator estimate, data fields, and offline lint findings."""
    cat = catalog if catalog is not None else _load_lint_catalog(research_dir)
    lint_rep = expression_lint.lint_expression(expr, catalog=cat)
    fields, parse_err = _extract_data_fields(expr)
    ops = int(lint_rep.get("operator_estimate") or expression_lint.estimate_operator_count(expr))
    errors = list(lint_rep.get("errors") or [])
    if parse_err and not errors:
        errors.append({"code": "parse_error", "message": parse_err})
    return {
        "ops": ops,
        "distinct_ops": int(lint_rep.get("operator_count") or 0),
        "fields": fields,
        "uses_vec": bool(_VEC_OP_RE.search(expr or "")),
        "lint_ok": not errors,
        "lint_errors": errors,
        "lint_warnings": list(lint_rep.get("warnings") or []),
    }


def net_sharpe_bps(sharpe: float, margin_bp: float, cost_bp: float) -> float | None:
    """Cost-adjusted net Sharpe assuming linear transaction cost drag against margin."""
    if not (math.isfinite(sharpe) and math.isfinite(margin_bp)) or margin_bp <= 0.0:
        return None
    return round(sharpe * (1.0 - cost_bp / margin_bp), 2)


def _margin_tier(mx: float) -> str:
    if mx >= 2.0:
        return "GM_GOLD(>=2xBE)"
    if mx >= 1.5:
        return "OK(1.5-2xBE)"
    if mx >= 1.0:
        return "THIN(1-1.5xBE)"
    return "BLOCK(<1xBE)"


def _load_pyramid_snapshot(rdir: Path) -> dict[str, Any]:
    snap_path = rdir / "pyramid-gaps-live.json"
    if not snap_path.exists():
        return {}
    try:
        data = _fast_loads(snap_path.read_bytes())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def audit_spec(
    spec_path: str | Path,
    *,
    allow_over_6: bool = False,
    allow_over_8: bool = False,
    allow_lit: bool = False,
    research_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Audit a wave spec JSON file against GrandMaster complexity, lint, and pyramid rules."""
    rdir = _resolve_rdir(research_dir)
    path = research_paths.resolve_request_path(spec_path)
    doc = _fast_loads(path.read_bytes())
    shared_settings = doc.get("settings") if isinstance(doc, dict) and isinstance(doc.get("settings"), dict) else {}
    arms = doc["arms"] if isinstance(doc, dict) else doc
    if not isinstance(arms, list):
        raise ValueError(f"Spec {path} must contain an `arms` list or top-level JSON list")

    pyr_data = _load_pyramid_snapshot(rdir)
    lit_pyrs = set((pyr_data.get("lit") or {}).keys())
    two_pyrs = set((pyr_data.get("two_of_three") or {}).keys())
    one_pyrs = set((pyr_data.get("one_of_three") or {}).keys())

    catalog = _load_lint_catalog(rdir)
    cached_ops_count = len(catalog.operator_index) if catalog.operator_index else 0

    ops_dist: collections.Counter[int] = collections.Counter()
    field_dist: collections.Counter[int] = collections.Counter()
    pyr_buckets: collections.Counter[str] = collections.Counter()
    over_6: list[dict[str, Any]] = []
    over_8: list[dict[str, Any]] = []
    missing_econ: list[dict[str, Any]] = []
    lint_errors: list[dict[str, Any]] = []
    vec_nan_warnings: list[dict[str, Any]] = []
    lit_hits: list[dict[str, Any]] = []

    for idx, arm in enumerate(arms):
        if not isinstance(arm, dict):
            continue
        lbl = str(arm.get("label") or arm.get("tag") or f"arm_{idx}")
        expr = str(arm.get("expression") or arm.get("regular") or arm.get("expr") or "")
        settings = dict(shared_settings)
        if isinstance(arm.get("settings"), dict):
            settings.update(arm["settings"])
        lang = str(settings.get("language") or "FASTEXPR").upper()
        if lang == "PYTHON":
            continue

        info = analyze_expression(expr, catalog=catalog, research_dir=rdir)
        ops = info["ops"]
        fields = info["fields"]
        ops_dist[ops] += 1
        field_dist[len(fields)] += 1

        if ops > 6:
            over_6.append({"label": lbl, "ops": ops})
        if ops > 8:
            over_8.append({"label": lbl, "ops": ops})
        if len(fields) >= 2 and not str(arm.get("economic_relation") or "").strip():
            missing_econ.append({"label": lbl, "fields": fields})
        if not info["lint_ok"]:
            lint_errors.append({
                "label": lbl,
                "errors": [
                    f"{e.get('code', 'err')}: {e.get('message', '')}"
                    for e in info["lint_errors"]
                ],
            })
        nan_h = str(settings.get("nanHandling") or "OFF").upper()
        if info["uses_vec"] and nan_h == "OFF":
            vec_nan_warnings.append({"label": lbl, "nanHandling": nan_h})

        pyr = str(arm.get("pyramid") or "").upper()
        if pyr:
            if pyr in lit_pyrs:
                pyr_buckets["LIT(>=3)"] += 1
                lit_hits.append({"label": lbl, "pyramid": pyr})
            elif pyr in two_pyrs:
                pyr_buckets["GAP_2/3(1_away)"] += 1
            elif pyr in one_pyrs:
                pyr_buckets["GAP_1/3(2_away)"] += 1
            else:
                pyr_buckets["BLANK_0/3"] += 1
        else:
            pyr_buckets["UNSPECIFIED"] += 1

    n = len(arms)
    le6 = sum(v for k, v in ops_dist.items() if k <= 6)
    blocked_reasons: list[str] = []
    if over_8 and not allow_over_8:
        blocked_reasons.append(f"{len(over_8)} arm(s) exceed 8 platform ops")
    if missing_econ:
        blocked_reasons.append(f"{len(missing_econ)} multi-field arm(s) missing `economic_relation`")
    if lint_errors:
        blocked_reasons.append(f"{len(lint_errors)} arm(s) failed offline FASTEXPR lint")
    if lit_hits and not allow_lit and not pyr_buckets.get("GAP_2/3(1_away)") and not pyr_buckets.get("GAP_1/3(2_away)") and not pyr_buckets.get("BLANK_0/3"):
        # Soft warning by default unless all arms are lit and caller cares; do not hard-block lit pyramids
        pass

    verdict = "FAIL" if blocked_reasons else "PASS"
    return {
        "spec_path": str(path),
        "arm_count": n,
        "cached_operators": cached_ops_count,
        "ops_dist": {str(k): v for k, v in sorted(ops_dist.items())},
        "le6_count": le6,
        "le6_pct": round(100.0 * le6 / max(1, n), 1),
        "field_dist": {str(k): v for k, v in sorted(field_dist.items())},
        "pyramid_targets": dict(pyr_buckets),
        "over_8": over_8,
        "over_6": [] if allow_over_6 else over_6,
        "missing_economic_relation": missing_econ,
        "lint_errors": lint_errors,
        "vec_nan_warnings": vec_nan_warnings,
        "lit_pyramid_hits": [] if allow_lit else lit_hits,
        "blocked_reasons": blocked_reasons,
        "verdict": verdict,
    }


def _format_spec_report(rep: dict[str, Any]) -> str:
    lines = [
        f"=== GM SPEC AUDIT: {rep['spec_path']} ({rep['arm_count']} arms, op_catalog={rep['cached_operators']}) ===",
        f"  Estimated ops dist: {rep['ops_dist']} | <=6 ops: {rep['le6_count']}/{rep['arm_count']} ({rep['le6_pct']:.1f}%)",
        f"  Data fields dist:   {rep['field_dist']}",
        f"  Pyramid targets:    {rep['pyramid_targets']}",
    ]
    if rep["lint_errors"]:
        preview = [(x["label"], x["errors"][:1]) for x in rep["lint_errors"][:5]]
        lines.append(f"  [BLOCK] FASTEXPR lint errors ({len(rep['lint_errors'])}): {preview}")
    if rep["over_8"]:
        preview = [(x["label"], x["ops"]) for x in rep["over_8"][:5]]
        lines.append(f"  [BLOCK] >8 ops ({len(rep['over_8'])}): {preview}")
    if rep["over_6"]:
        preview = [(x["label"], x["ops"]) for x in rep["over_6"][:5]]
        lines.append(f"  [WARN]  >6 ops ({len(rep['over_6'])}): {preview}")
    if rep["missing_economic_relation"]:
        preview = [(x["label"], x["fields"]) for x in rep["missing_economic_relation"][:5]]
        lines.append(f"  [BLOCK] >=2 fields without `economic_relation` ({len(rep['missing_economic_relation'])}): {preview}")
    if rep["vec_nan_warnings"]:
        preview = [x["label"] for x in rep["vec_nan_warnings"][:5]]
        lines.append(f"  [WARN]  vec_* with nanHandling=OFF ({len(rep['vec_nan_warnings'])}): {preview}")
    if rep["lit_pyramid_hits"]:
        preview = [(x["label"], x["pyramid"]) for x in rep["lit_pyramid_hits"][:5]]
        lines.append(f"  [WARN]  Targeting ALREADY-LIT (>=3) pyramid ({len(rep['lit_pyramid_hits'])}): {preview}")
    if rep["verdict"] == "FAIL":
        lines.append(f"VERDICT: FAIL ({'; '.join(rep['blocked_reasons'])})")
    else:
        lines.append("VERDICT: PASS (GM-compliant)")
    return "\n".join(lines)


def audit_ledger(
    ledger_paths: list[str | Path],
    *,
    top: int = 20,
    research_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Triage one or more wave JSONL ledgers by GM Margin/BE tiers, Regular bar, and net Sharpe."""
    resolved = [research_paths.resolve_request_path(p) for p in ledger_paths]
    rows: list[dict[str, Any]] = []
    for path in resolved:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = _fast_loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                rows.append(rec)

    by_reg: collections.Counter[str] = collections.Counter()
    zf_reg: collections.Counter[str] = collections.Counter()
    reg_bar_reg: collections.Counter[str] = collections.Counter()
    be_tiers: collections.Counter[str] = collections.Counter()
    zf: list[dict[str, Any]] = []
    stage1: list[dict[str, Any]] = []
    bm_ctx = book_marginal.load_book_context(research_dir, include_pnl_panel=False)

    for r in rows:
        reg = str(r.get("reg") or r.get("region") or "?").upper()
        by_reg[reg] += 1
        s = _safe_float(r.get("S"))
        f = _safe_float(r.get("F"))
        m = _safe_float(r.get("M"))
        to = _safe_float(r.get("TO"))
        s_val = 0.0 if math.isnan(s) else s
        f_val = 0.0 if math.isnan(f) else f
        m_val = 0.0 if math.isnan(m) else m
        to_val = 0.0 if math.isnan(to) else to
        ops = int(r.get("ops") or 0)
        nfail = int(r.get("nfail") if r.get("nfail") is not None else 9)
        aid = r.get("id")
        be = BREAKEVEN_BP.get(reg, DEFAULT_BREAKEVEN_BP)
        mx = round(m_val / be, 2) if be > 0 else 0.0
        reg_s_bar = 2.08 if reg == "CHN" else 1.58
        is_reg_pass = s_val >= reg_s_bar and f_val >= 1.0
        base_tier = _margin_tier(mx)

        entry = {
            "id": aid,
            "reg": reg,
            "tag": r.get("tag"),
            "neu": r.get("neu"),
            "dec": r.get("dec"),
            "ops": ops,
            "F": round(f_val, 2),
            "S": round(s_val, 2),
            "TO": round(to_val, 2),
            "M": round(m_val, 1),
            "margin_x": mx,
            "net_S_5bp": net_sharpe_bps(s_val, m_val, 5.0),
            "net_S_10bp": net_sharpe_bps(s_val, m_val, 10.0),
            "net_S_20bp": net_sharpe_bps(s_val, m_val, 20.0),
            "nfail": nfail,
            "fails": r.get("fails") or [],
            "local_self": r.get("local_self_same_region") if r.get("local_self_same_region") is not None else r.get("local_self_max"),
            "local_prod": r.get("local_prod_est"),
            "regular_bar": is_reg_pass,
            "tier": base_tier if is_reg_pass else f"PP_ONLY/{base_tier}",
        }
        bm = book_marginal.score_postsim_candidate(
            {
                **r,
                "region": reg,
                "sharpe": s_val,
                "fitness": f_val,
                "turnover_pct": to_val,
                "margin_bps": m_val,
                "ops": ops,
                "nfail": nfail,
                "delta_s_vol": r.get("dS_vol"),
            },
            ctx=bm_ctx,
        )
        entry["dV_book"] = r.get("dV_book") if isinstance(r.get("dV_book"), (int, float)) else bm["delta_v_book"]
        entry["dV_tier"] = r.get("dV_tier") or bm["tier"]

        if aid and abs(s_val) >= 0.9:
            stage1.append(entry)
        if aid and nfail == 0:
            zf_reg[reg] += 1
            if is_reg_pass:
                reg_bar_reg[reg] += 1
            be_tiers[entry["tier"]] += 1
            zf.append(entry)

    zf.sort(key=lambda x: (0 if x["regular_bar"] else 1, -float(x.get("dV_book") or 0.0), -1 if x["margin_x"] >= 1.5 else 0, -x["F"], -x["S"]))
    mothers = [x for x in stage1 if x["nfail"] > 0 and x["margin_x"] >= 1.0]
    mothers.sort(key=lambda x: (-abs(x["S"]), -x["margin_x"]))

    per_region = {
        reg: {
            "done": by_reg[reg],
            "zero_fail": zf_reg[reg],
            "regular_bar_zero_fail": reg_bar_reg[reg],
            "zero_fail_pct": round(100.0 * zf_reg[reg] / max(1, by_reg[reg]), 1),
        }
        for reg in sorted(by_reg)
    }
    return {
        "ledger_paths": [str(p) for p in resolved],
        "done": len(rows),
        "zero_fail_count": len(zf),
        "regular_bar_count": sum(1 for x in zf if x["regular_bar"]),
        "stage1_count": len(stage1),
        "per_region": per_region,
        "margin_tiers": dict(be_tiers),
        "top_zero_fail": zf[: max(0, int(top))],
        "top_stage1_mothers": mothers[:15],
    }


def _format_ledger_report(rep: dict[str, Any]) -> str:
    label = ", ".join(rep["ledger_paths"])
    lines = [
        f"=== GM LEDGER TRIAGE: {label} ===",
        f"  Done: {rep['done']} | 0-FAIL: {rep['zero_fail_count']} "
        f"(Regular-bar S>=1.58/CHN>=2.08 & F>=1.0: {rep['regular_bar_count']}) | "
        f"Stage-1 |S|>=0.9: {rep['stage1_count']}",
    ]
    for reg, stats in rep["per_region"].items():
        lines.append(
            f"    {reg:3s}: {stats['done']:3d} done, {stats['zero_fail']:3d} 0F "
            f"(Reg={stats['regular_bar_zero_fail']:3d}, {stats['zero_fail_pct']:.1f}%)"
        )
    lines.append(f"  0-FAIL Margin/BE tiers: {rep['margin_tiers']}")

    lines.append(f"\n  Top {len(rep['top_zero_fail'])} 0-FAIL (Regular-bar & GM Margin/BE >= 1.5x prioritized):")
    for x in rep["top_zero_fail"]:
        ls = f"{x['local_self']:.2f}" if isinstance(x["local_self"], (int, float)) else "None"
        lp = f"{x['local_prod']:.2f}" if isinstance(x["local_prod"], (int, float)) else "None"
        net = f"{x['net_S_5bp']}/{x['net_S_10bp']}/{x['net_S_20bp']}"
        lines.append(
            f"    {x['id']} | {x['reg']:3s} | dV={x.get('dV_book', 0.0):5.2f}({x.get('dV_tier', '')[:12]:12s}) "
            f"| ops={x['ops']:2d} | F={x['F']:5.2f} S={x['S']:5.2f} "
            f"TO={x['TO']:5.2f}% M={x['M']:5.1f}bp ({x['margin_x']:.2f}x BE {x['tier']:22s}) "
            f"| net5/10/20={net} | lS={ls} lP={lp} | {x['tag']}"
        )

    lines.append(f"\n  Top {len(rep['top_stage1_mothers'])} Stage-1 Mothers (|S|>=0.9, M>=1x BE, needs setting traversal):")
    for x in rep["top_stage1_mothers"]:
        lines.append(
            f"    {x['id']} | {x['reg']:3s} | ops={x['ops']:2d} | S={x['S']:5.2f} F={x['F']:5.2f} "
            f"TO={x['TO']:5.2f}% M={x['M']:5.1f}bp ({x['margin_x']:.2f}x BE) nF={x['nfail']} | {x['tag']}"
        )
    return "\n".join(lines)


def _compute_active_xray(rdir: Path) -> dict[str, Any]:
    reg_path = rdir / "alpha-registry.jsonl"
    if not reg_path.exists():
        return {"available": False, "reason": f"registry not found: {reg_path}"}
    c_state = consultant_scope.load_consultant_state(rdir)
    latest_by_id = registry_index.load_latest_entries(
        reg_path,
        include_statuses=("ACTIVE",),
        require_alpha_id=True,
    )
    active = [
        r for r in latest_by_id.values()
        if str(r.get("status") or "").upper() == "ACTIVE"
        and not consultant_scope.is_non_consultant_alpha(r, consultant_state=c_state)
    ]
    ops_list: list[int] = []
    mx_list: list[float] = []
    by_reg: collections.Counter[str] = collections.Counter()
    ge2 = 0
    lt1 = 0
    le6 = 0
    for rec in active:
        setg = rec.get("settings") or {}
        reg = str(setg.get("region") or rec.get("region") or "?").upper()
        by_reg[reg] += 1
        expr = str(rec.get("expression") or "")
        lang = str(setg.get("language") or "FASTEXPR").upper()
        if expr and lang != "PYTHON":
            ops = expression_lint.estimate_operator_count(expr)
            ops_list.append(ops)
            if ops <= 6:
                le6 += 1
        metrics = rec.get("metrics") or {}
        margin = _safe_float(metrics.get("margin"))
        if not math.isnan(margin) and margin > 0:
            margin_bp = margin * 10000.0 if margin < 1.0 else margin
            be = BREAKEVEN_BP.get(reg, DEFAULT_BREAKEVEN_BP)
            mx = margin_bp / be
            mx_list.append(mx)
            if mx >= 2.0:
                ge2 += 1
            elif mx < 1.0:
                lt1 += 1

    return {
        "available": True,
        "active_count": len(active),
        "by_region": dict(sorted(by_reg.items())),
        "ops_measured": len(ops_list),
        "avg_ops": round(statistics.fmean(ops_list), 2) if ops_list else None,
        "median_ops": round(statistics.median(ops_list), 1) if ops_list else None,
        "pct_le6_ops": round(100.0 * le6 / max(1, len(ops_list)), 1) if ops_list else None,
        "margin_measured": len(mx_list),
        "median_margin_x": round(statistics.median(mx_list), 2) if mx_list else None,
        "pct_ge2x_be": round(100.0 * ge2 / max(1, len(mx_list)), 1) if mx_list else None,
        "pct_lt1x_be": round(100.0 * lt1 / max(1, len(mx_list)), 1) if mx_list else None,
    }


def audit_pyramids(
    *,
    xray: bool = False,
    research_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Summarize live pyramid gap progress toward GM 65+ buffer and optional active-book X-ray."""
    rdir = _resolve_rdir(research_dir)
    snap_path = rdir / "pyramid-gaps-live.json"
    pyr_data = _load_pyramid_snapshot(rdir)
    lit = dict(sorted((pyr_data.get("lit") or {}).items(), key=lambda kv: (-kv[1], kv[0])))
    two = dict(sorted((pyr_data.get("two_of_three") or {}).items()))
    one = dict(sorted((pyr_data.get("one_of_three") or {}).items()))
    mults = pyr_data.get("multipliers") or {}
    rep: dict[str, Any] = {
        "snapshot_path": str(snap_path),
        "snapshot_exists": snap_path.exists(),
        "source": pyr_data.get("source", "legacy_local"),
        "primary_endpoint": pyr_data.get("primary_endpoint"),
        "as_of": pyr_data.get("as_of"),
        "lit_count": len(lit),
        "gm_target": GM_PYRAMID_BUFFER_TARGET,
        "gap_to_gm_target": max(0, GM_PYRAMID_BUFFER_TARGET - len(lit)),
        "two_of_three_count": len(two),
        "one_of_three_count": len(one),
        "two_of_three": two,
        "one_of_three": one,
        "two_of_three_multipliers": {k: mults.get(k) for k in two if k in mults},
        "one_of_three_multipliers": {k: mults.get(k) for k in one if k in mults},
        "lit": lit,
    }
    if xray:
        rep["xray"] = _compute_active_xray(rdir)
    return rep


def _format_pyramids_report(rep: dict[str, Any]) -> str:
    two_mults = rep.get("two_of_three_multipliers") or {}
    one_mults = rep.get("one_of_three_multipliers") or {}
    two_fmt = [f"{k}({two_mults[k]}x)" if k in two_mults else k for k in rep["two_of_three"].keys()]
    one_fmt = [f"{k}({one_mults[k]}x)" if k in one_mults else k for k in rep["one_of_three"].keys()]
    lines = [
        f"=== GM PYRAMID GAP AUDIT ({rep['snapshot_path']} | src={rep.get('source')}) ===",
        f"  LIT (>=3): {rep['lit_count']} / {rep['gm_target']} GM buffer target (gap: {rep['gap_to_gm_target']})",
        f"  GAP 2/3 (1 away, highest priority) [{rep['two_of_three_count']}]: {', '.join(two_fmt) or '(none)'}",
        f"  GAP 1/3 (2 away) [{rep['one_of_three_count']}]: {', '.join(one_fmt) or '(none)'}",
    ]
    xr = rep.get("xray")
    if isinstance(xr, dict):
        if xr.get("available"):
            lines.append(
                f"  ACTIVE 6-DIM X-RAY (n={xr['active_count']}): "
                f"avg_ops={xr['avg_ops']} (<=6: {xr['pct_le6_ops']}%) | "
                f"med_margin={xr['median_margin_x']}x BE (>=2x: {xr['pct_ge2x_be']}%, <1x: {xr['pct_lt1x_be']}%)"
            )
            lines.append(f"  Active by region: {xr['by_region']}")
        else:
            lines.append(f"  ACTIVE 6-DIM X-RAY: unavailable ({xr.get('reason')})")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="gm_audit.py", description="GrandMaster offline spec, ledger, and pyramid auditor.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_spec = sub.add_parser("spec", help="Audit a wave spec JSON against GM complexity, lint, and pyramid rules.")
    p_spec.add_argument("path", help="Path to wave spec JSON file.")
    p_spec.add_argument("--allow-over-6", action="store_true", help="Suppress >6 ops warnings.")
    p_spec.add_argument("--allow-over-8", action="store_true", help="Do not block arms with >8 ops.")
    p_spec.add_argument("--allow-lit", action="store_true", help="Suppress already-lit (>=3) pyramid warnings.")
    p_spec.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_spec.add_argument("--research-dir", default=None, help="Override BRAIN_RESEARCH_DIR.")

    p_led = sub.add_parser("ledger", help="Triage one or more wave JSONL ledgers by GM Margin/BE and net Sharpe.")
    p_led.add_argument("paths", nargs="+", help="Path(s) to wave JSONL ledger file(s).")
    p_led.add_argument("--top", type=int, default=20, help="Number of top 0-FAIL arms to show (default 20).")
    p_led.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_led.add_argument("--research-dir", default=None, help="Override BRAIN_RESEARCH_DIR.")

    p_pyr = sub.add_parser("pyramids", help="Inspect live pyramid gaps (2/3, 1/3, LIT) and optional active-book X-ray.")
    p_pyr.add_argument("--xray", action="store_true", help="Also compute GM 6-dim active-book X-ray from alpha-registry.jsonl.")
    p_pyr.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_pyr.add_argument("--research-dir", default=None, help="Override BRAIN_RESEARCH_DIR.")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    rdir = getattr(args, "research_dir", None)
    if args.cmd == "spec":
        rep = audit_spec(
            args.path,
            allow_over_6=args.allow_over_6,
            allow_over_8=args.allow_over_8,
            allow_lit=args.allow_lit,
            research_dir=rdir,
        )
        if args.json:
            print(json.dumps(rep, ensure_ascii=False))
        else:
            print(_format_spec_report(rep))
        return 0 if rep["verdict"] == "PASS" else 1
    if args.cmd == "ledger":
        rep = audit_ledger(args.paths, top=args.top, research_dir=rdir)
        if args.json:
            print(json.dumps(rep, ensure_ascii=False))
        else:
            print(_format_ledger_report(rep))
        return 0
    if args.cmd == "pyramids":
        rep = audit_pyramids(xray=args.xray, research_dir=rdir)
        if args.json:
            print(json.dumps(rep, ensure_ascii=False))
        else:
            print(_format_pyramids_report(rep))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
