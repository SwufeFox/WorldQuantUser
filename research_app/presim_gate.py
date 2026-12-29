"""Unified one-step pre-simulation offline gate and prior ranker for `wave` and `propose`.

Combines four previously separate offline steps into a single in-memory pass
without writing intermediate `arms.allowed.json` files:
  1. Cached-operator & crowded-field AST lint (`expression_lint` / `validation.lint_python_source`);
  2. GrandMaster structural rules (charged operators `<= max_ops`, `>= 2` datafields require
     `economic_relation`, `vec_*` + `nanHandling="OFF"` warning, official pyramid gap bucket);
  3. Historical `prior_gate` PnL-duplicate & zero-promising prior skip check (when
     `<research_dir>/derived/prior-state.sqlite3` is present);
  4. Trained GBDT + Book-Marginal (`compute_presim_book_multiplier`) UCB ranking and
     optional `--top N` slicing.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

import alpha_registry
import cache_store
import expression_lint
import fastexpr_ast
import machine_lib as ml
import prior_gate
import registry_index
import research_paths

from . import book_marginal, crowded_fields, gm_suite, pp_budget, validation
from .runtime import CliError, protect_output

_UNQUOTED_ENUM_TOKENS = frozenset({"gaussian", "uniform", "cauchy", "constant"})
_VEC_OP_RE = re.compile(r"\bvec_[a-z0-9_]+\s*\(", re.IGNORECASE)


def _arm_exact_sig(expr: str, eff: dict[str, Any]) -> tuple[Any, ...]:
    lang = "PYTHON" if ml.is_python_language(eff.get("language")) else "FASTEXPR"
    return (
        alpha_registry.expression_hash(expr, lang),
        str(eff.get("region") or "USA").upper(),
        str(eff.get("universe") or "TOP3000").upper(),
        int(eff.get("delay") if eff.get("delay") is not None else 1),
        str(eff.get("neutralization") or "NONE").upper(),
        int(eff.get("decay") if eff.get("decay") is not None else 0),
        round(float(eff.get("truncation") if eff.get("truncation") is not None else 0.0), 6),
    )


def _load_ledger_exact_sigs(rdir: Path) -> set[tuple[Any, ...]]:
    reg_path = rdir / "alpha-registry.jsonl"
    if not reg_path.is_file():
        return set()
    sigs: set[tuple[Any, ...]] = set()
    try:
        entries = registry_index.load_latest_entries(str(reg_path), require_alpha_id=False)
        rows = entries.values() if isinstance(entries, dict) else entries
        for entry in rows:
            if not isinstance(entry, dict):
                continue
            status = str(entry.get("status") or "").upper()
            if status in {"ERROR", "FAILED", "CANCELLED"} or str(entry.get("key") or "").startswith("failure:"):
                continue
            expr = str(entry.get("expression") or "").strip()
            if not expr:
                continue
            st = {**ml.DEFAULT_SETTINGS, **(entry.get("settings") or {})}
            sigs.add(_arm_exact_sig(expr, st))
    except Exception:
        return set()
    return sigs


def _extract_fields(expr: str) -> tuple[list[str], str | None]:
    try:
        parsed = fastexpr_ast.parse(expr)
    except (fastexpr_ast.ParseError, RecursionError) as exc:
        return [], str(exc)
    out: list[str] = []
    for name in pp_budget.data_fields(parsed):
        low = name.lower()
        if low in pp_budget.GROUPING_FIELDS or low in _UNQUOTED_ENUM_TOKENS:
            continue
        if name not in out:
            out.append(name)
    return out, None


def _prior_gate_verdicts(
    raw_arms: list[dict[str, Any]],
    shared_settings: dict[str, Any],
    rdir: Path,
) -> tuple[dict[int, dict[str, Any]], bool]:
    """Run ``prior_gate.check_batch`` in memory when ``derived/prior-state.sqlite3`` exists."""
    db_path = rdir / "derived" / "prior-state.sqlite3"
    if not db_path.is_file():
        return {}, False
    inputs: list[tuple[int, dict[str, Any]]] = []
    for idx, arm in enumerate(raw_arms):
        if not isinstance(arm, dict):
            continue
        eff = {**shared_settings, **(arm.get("settings") or {})}
        if ml.is_python_language(eff.get("language")):
            continue
        expr = arm.get("expression") or arm.get("expr")
        if not isinstance(expr, str) or not expr.strip():
            continue
        merged = {**arm, "expression": expr.strip(), "settings": eff}
        if "decay" in arm and "decay" not in eff:
            merged["settings"] = {**eff, "decay": arm["decay"]}
        inputs.append((idx, merged))
    if not inputs:
        return {}, True
    try:
        res = prior_gate.check_batch([item for _, item in inputs], rdir)
        verdicts = res.get("arms") or []
        return {idx: v for (idx, _), v in zip(inputs, verdicts, strict=False)}, True
    except Exception:
        return {}, False


def gate_and_rank_document(
    document: dict[str, Any] | list[Any],
    *,
    spec_dir: Path | None = None,
    research_dir: str | Path | None = None,
    max_ops: int = 8,
    require_economic_relation: bool = False,
    block_lit_pyramids: bool = False,
    check_prior_gate: bool = True,
    rank_by_prior: bool = True,
    top: int | None = None,
    preserve_controls: bool = True,
) -> dict[str, Any]:
    """Filter and rank spec arms in memory, returning the gated document and audit summary."""
    rdir = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    if isinstance(document, dict):
        raw_arms = document.get("arms")
        shared_settings = document.get("settings") if isinstance(document.get("settings"), dict) else {}
    elif isinstance(document, list):
        raw_arms = document
        shared_settings = {}
    else:
        raise CliError("INVALID_INPUT", "spec must be a JSON object with `arms` or an array of arms",
                       "pass a valid SPEC.json file")

    if not isinstance(raw_arms, list) or not raw_arms:
        raise CliError("INVALID_INPUT", "spec must contain a non-empty `arms` list",
                       'example: {"arms": [{"label": "a1", "expression": "...", "settings": {...}}]}')

    op_index = gm_suite.load_cached_operator_index(rdir)
    catalog_by_reg: dict[str, expression_lint.LintCatalog] = {}
    bm_ctx = book_marginal.load_book_context(rdir, include_pnl_panel=False)

    pg_verdicts, pg_available = (
        _prior_gate_verdicts(raw_arms, shared_settings, rdir)
        if check_prior_gate
        else ({}, False)
    )
    ledger_sigs = _load_ledger_exact_sigs(rdir) if check_prior_gate else set()
    seen_spec_sigs: set[tuple[Any, ...]] = set()

    kept_entries: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    pyramid_targets: Counter[str] = Counter()
    skip_reasons: Counter[str] = Counter()

    for idx, arm in enumerate(raw_arms):
        if not isinstance(arm, dict):
            rejected.append({"label": f"arm_{idx}", "reason": "invalid_arm_object"})
            skip_reasons["invalid_arm_object"] += 1
            continue
        label = str(arm.get("label") or arm.get("tag") or f"arm_{idx}")
        is_control = preserve_controls and str(arm.get("design") or "").lower() == "control"
        eff = {**ml.DEFAULT_SETTINGS, **shared_settings, **(arm.get("settings") or {})}
        if "decay" in arm and "decay" not in (arm.get("settings") or {}):
            eff["decay"] = arm["decay"]
        reg = str(eff.get("region") or "USA").upper()
        delay = int(eff.get("delay") if eff.get("delay") is not None else 1)
        is_py = ml.is_python_language(eff.get("language"))

        expr = arm.get("expression") if arm.get("expression") is not None else arm.get("expr")
        if expr is None and arm.get("source_file") and spec_dir is not None:
            sf = (spec_dir / str(arm["source_file"])).resolve()
            if sf.is_file():
                expr = sf.read_text(encoding="utf-8")
        expr_str = str(expr or "").strip()
        if not expr_str:
            rejected.append({"label": label, "reason": "empty_expression"})
            skip_reasons["empty_expression"] += 1
            continue

        if is_py:
            py_rep = validation.lint_python_source(expr_str, lookback=eff.get("lookback"))
            if not py_rep["ok"]:
                rejected.append({"label": label, "reason": "python_lint_error", "errors": py_rep["errors"]})
                skip_reasons["python_lint_error"] += 1
                continue
            if py_rep["warnings"]:
                warnings.append({"label": label, "warnings": py_rep["warnings"]})
            ops = 0
            fields: list[str] = []
        else:
            if reg not in catalog_by_reg:
                crowded_map = crowded_fields.load_crowded_fields(region=reg, research_dir=rdir)
                catalog_by_reg[reg] = expression_lint.prepare_catalog(
                    operator_index=op_index,
                    crowded_fields=crowded_map,
                )
            lint_rep = expression_lint.lint_expression(expr_str, catalog=catalog_by_reg[reg])
            fields, parse_err = _extract_fields(expr_str)
            errs = list(lint_rep.get("errors") or [])
            if parse_err and not errs:
                errs.append({"code": "parse_error", "message": parse_err})
            if errs:
                rejected.append({"label": label, "reason": "lint_error", "errors": errs})
                skip_reasons["lint_error"] += 1
                continue
            if lint_rep.get("warnings"):
                warnings.append({"label": label, "warnings": list(lint_rep["warnings"])})

            ops = int(lint_rep.get("operator_estimate") or expression_lint.estimate_operator_count(expr_str))
            if not is_control and max_ops > 0 and ops > max_ops:
                rejected.append({"label": label, "reason": "over_max_ops", "ops": ops, "max_ops": max_ops})
                skip_reasons["over_max_ops"] += 1
                continue
            econ = str(
                arm.get("economic_relation")
                or arm.get("mechanism")
                or arm.get("hypothesis")
                or ""
            ).strip()
            if (
                not is_control
                and require_economic_relation
                and len(fields) >= 2
                and not econ
            ):
                rejected.append({"label": label, "reason": "missing_economic_relation", "fields": fields})
                skip_reasons["missing_economic_relation"] += 1
                continue
            nan_h = str(eff.get("nanHandling") or "OFF").upper()
            if _VEC_OP_RE.search(expr_str) and nan_h == "OFF":
                warnings.append({
                    "label": label,
                    "warnings": [{"code": "vec_nan_off", "message": "vec_* with nanHandling=OFF risks NaN collapse"}],
                })

        arm_sig = _arm_exact_sig(expr_str, eff)
        if not is_control and check_prior_gate:
            if arm_sig in seen_spec_sigs:
                rejected.append({"label": label, "reason": "within_spec_duplicate"})
                skip_reasons["within_spec_duplicate"] += 1
                continue
            if arm_sig in ledger_sigs:
                rejected.append({"label": label, "reason": "ledger_exact_repeat"})
                skip_reasons["ledger_exact_repeat"] += 1
                continue
        seen_spec_sigs.add(arm_sig)

        if not is_control and idx in pg_verdicts and pg_verdicts[idx].get("decision") == "skip":
            pg_reason = str(pg_verdicts[idx].get("reason") or "prior_gate_skip")
            rejected.append({"label": label, "reason": pg_reason})
            skip_reasons[pg_reason] += 1
            continue

        pyr_info = book_marginal.resolve_pyramid_status(
            reg,
            arm.get("category"),
            bm_ctx.get("pyramid_snapshot"),
            delay=delay,
            explicit_pyramid=arm.get("pyramid"),
        )
        if not is_control and block_lit_pyramids and str(pyr_info["status"]).startswith("LIT"):
            rejected.append({"label": label, "reason": "lit_pyramid_blocked", "pyramid": pyr_info["pyramid"]})
            skip_reasons["lit_pyramid_blocked"] += 1
            continue

        pyramid_targets[pyr_info["status"]] += 1
        bm_pre = book_marginal.compute_presim_book_multiplier(
            region=reg,
            category=arm.get("category"),
            pred_prod=float(bm_ctx.get("account_mean_prod") or 0.55),
            delay=delay,
            explicit_pyramid=arm.get("pyramid"),
            ctx=bm_ctx,
        )
        meta = {
            "label": label,
            "is_control": is_control,
            "region": reg,
            "ops": ops,
            "fields": fields,
            "pyramid": pyr_info["pyramid"],
            "pyramid_status": pyr_info["status"],
            "book_marginal_mult": bm_pre["book_marginal_mult"],
            "ucb_score": bm_pre["book_marginal_mult"],
            "rank_source": "book_marginal_fallback",
        }
        kept_entries.append((idx, arm, meta))

    prior_used = False
    if rank_by_prior and kept_entries:
        prior_scores = gm_suite.score_arms_prior(
            [arm for _, arm, _ in kept_entries],
            shared=shared_settings,
            research_dir=rdir,
        )
        if prior_scores:
            by_label = {row["label"]: row for row in prior_scores if isinstance(row, dict) and row.get("label")}
            for _, _, meta in kept_entries:
                hit = by_label.get(meta["label"])
                if hit is not None:
                    meta["ucb_score"] = float(hit.get("ucb_score") or meta["ucb_score"])
                    meta["p_pass"] = hit.get("p_pass")
                    meta["pred_prod"] = hit.get("pred_prod")
                    meta["action_tag"] = hit.get("action_tag")
                    meta["dataset"] = hit.get("dataset")
                    meta["pyramid"] = hit.get("pyramid") or meta["pyramid"]
                    meta["pyramid_status"] = hit.get("pyramid_status") or meta["pyramid_status"]
                    meta["book_marginal_mult"] = hit.get("book_marginal_mult") or meta["book_marginal_mult"]
                    meta["rank_source"] = "prior_ranker_gbdt"
                    prior_used = True
        kept_entries.sort(
            key=lambda item: (
                0 if item[2]["is_control"] else 1,
                -float(item[2]["ucb_score"]),
                item[0],
            )
        )

    sliced_count = 0
    if top is not None and top > 0:
        controls = [e for e in kept_entries if e[2]["is_control"]]
        non_controls = [e for e in kept_entries if not e[2]["is_control"]]
        if len(non_controls) > int(top):
            kept_after_top = controls + non_controls[: int(top)]
            sliced_count = len(kept_entries) - len(kept_after_top)
            kept_entries = kept_after_top

    allowed_arms = [arm for _, arm, _ in kept_entries]
    if isinstance(document, dict):
        gated_doc: dict[str, Any] | list[Any] = {**document, "arms": allowed_arms}
        if "arm_order" in document and isinstance(document["arm_order"], list):
            allowed_labels = {str(a.get("label") or "") for a in allowed_arms if isinstance(a, dict)}
            gated_doc["arm_order"] = [lbl for lbl in document["arm_order"] if lbl in allowed_labels]
    else:
        gated_doc = allowed_arms

    return {
        "gated_document": gated_doc,
        "allowed_arms": allowed_arms,
        "summary": {
            "input_arms": len(raw_arms),
            "allowed_arms": len(allowed_arms),
            "rejected_arms": len(rejected),
            "top_sliced_arms": sliced_count,
            "max_ops": max_ops,
            "cached_operators": len(op_index) if op_index else 0,
            "prior_gate_checked": pg_available,
            "prior_ranker_used": prior_used,
            "skip_reasons": dict(skip_reasons),
            "pyramid_targets": dict(pyramid_targets),
            "warnings_count": len(warnings),
        },
        "ranked": [meta for _, _, meta in kept_entries],
        "rejected": rejected,
        "warnings": warnings,
    }


def cmd_wave_gate(args, _sink=None) -> dict[str, Any]:
    """Run unified offline GM + prior_gate + Book-Marginal/GBDT ranking on a spec JSON."""
    rdir = Path(getattr(args, "research_dir", None) or research_paths.research_dir()).expanduser().resolve()
    spec_path = research_paths.resolve_request_path(args.spec)
    if not spec_path.is_file():
        raise CliError("NOT_FOUND", f"spec file not found: {spec_path}",
                       "pass a valid JSON spec file to `wave gate SPEC.json`")
    try:
        doc = json.loads(spec_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise CliError("INVALID_INPUT", f"failed to parse spec JSON: {exc}",
                       "ensure the spec file is valid UTF-8 JSON") from exc

    require_econ = bool(getattr(args, "require_econ", False))
    if not require_econ and hasattr(args, "no_econ") and not bool(getattr(args, "no_econ", False)):
        require_econ = True
    skip_pg = bool(getattr(args, "no_prior_gate", False) or getattr(args, "allow_duplicate", False))

    rep = gate_and_rank_document(
        doc,
        spec_dir=spec_path.parent,
        research_dir=rdir,
        max_ops=int(getattr(args, "max_ops", 8) if getattr(args, "max_ops", None) is not None else 8),
        require_economic_relation=require_econ,
        block_lit_pyramids=bool(getattr(args, "block_lit", False)),
        check_prior_gate=not skip_pg,
        rank_by_prior=not bool(getattr(args, "no_rank", False)),
        top=getattr(args, "top", None),
    )
    out_arg = getattr(args, "emit", None) or getattr(args, "out", None)
    out_written = None
    if out_arg:
        out_path = Path(out_arg).expanduser().resolve()
        protect_output(args, spec_path)
        if out_path == spec_path.resolve():
            raise CliError("INVALID_INPUT", "--emit must not overwrite input spec",
                           "choose a separate output path for the gated spec")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cache_store.write_json_atomic(out_path, rep["gated_document"], indent=2)
        out_written = str(out_path)

    return {
        "spec": str(spec_path),
        "emitted": out_written,
        **rep["summary"],
        "ranked": rep["ranked"][:25],
        "rejected": rep["rejected"][:25],
        "warnings": rep["warnings"][:25],
    }
