"""Unified offline pre-simulation gate: Track-Aware Physics IR, epistemic beliefs, prior_gate, and GBDT/dV_book ranker.

Combines four historically separate pre-sim steps into one zero-HTTP, in-memory pipeline:
1. Track-Aware Physics & GM Guard (`<=max_ops`, AST/operator/crowded-field lint, cadence x window
   checks, `--track pyramid|pp|osmosis|super` invariants, and economic hypothesis check).
2. SQLite Epistemic Ledger (`beliefs` compile-time falsification block + `reopen_when` trigger
   check, plus `scope_leases` peer-collision check).
3. `prior_gate` + ledger & within-spec exact-repeat deduplication.
4. `prior_ranker` GBDT / Book-Marginal (`delta_v_book`) UCB ranking and `--top N` slicing.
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
import expression_units
import fastexpr_ast
import machine_lib as ml
import physics_lint
import prior_gate
import registry_index
import research_paths

from . import book_marginal, crowded_fields, gm_suite, pp_budget, validation
from .runtime import CliError, protect_output

_UNQUOTED_ENUM_TOKENS = frozenset({"gaussian", "uniform", "cauchy", "constant"})
VEC_OP_RE = re.compile(r"\bvec_[a-z0-9_]+\s*\(", re.IGNORECASE)


def _arm_exact_sig(expr: str, eff: dict[str, Any]) -> tuple[Any, ...]:
    lang = "PYTHON" if ml.is_python_language(eff.get("language")) else "FASTEXPR"
    sim_mode = str(eff.get("simulationMode") or "FULL").strip().upper() or "FULL"
    return (
        alpha_registry.expression_hash(expr, lang),
        str(eff.get("region") or "USA").upper(),
        str(eff.get("universe") or "TOP3000").upper(),
        int(eff.get("delay") if eff.get("delay") is not None else 1),
        str(eff.get("neutralization") or "NONE").upper(),
        int(eff.get("decay") if eff.get("decay") is not None else 0),
        round(float(eff.get("truncation") if eff.get("truncation") is not None else 0.0), 6),
        sim_mode,
    )


def _load_ledger_exact_sigs(
    rdir: Path,
    candidate_hashes: set[str] | frozenset[str] | None = None,
) -> set[tuple[Any, ...]]:
    reg_path = rdir / "alpha-registry.jsonl"
    if not reg_path.is_file():
        return set()
    if candidate_hashes is not None and not candidate_hashes:
        return set()
    sigs: set[tuple[Any, ...]] = set()
    try:
        if candidate_hashes:
            with alpha_registry.indexed_registry(str(reg_path)) as index:
                if index is not None:
                    rows = index.connection.execute(
                        "SELECT row.key, row.line_offset, row.line_size, row.role, row.evidence_metadata "
                        "FROM registry_entries AS row "
                        "WHERE row.expression_hash IN (SELECT value FROM json_each(?)) "
                        "AND NOT EXISTS ("
                        "  SELECT 1 FROM registry_entries AS newer "
                        "  WHERE newer.lookup_key = row.lookup_key AND newer.first_offset > row.first_offset"
                        ")",
                        (json.dumps(sorted(candidate_hashes), separators=(",", ":")),),
                    ).fetchall()
                    for payload in rows:
                        entry = index._read_entry(payload)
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
                    return sigs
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
    except Exception:  # noqa: BLE001
        return set()
    return sigs


def extract_data_fields(expr: str) -> tuple[list[str], str | None]:
    """Return non-grouping datafield identifiers in first-use order using ``pp_budget.data_fields``."""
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
    except Exception:  # noqa: BLE001
        return {}, False


def gate_and_rank_document(
    document: dict[str, Any] | list[Any],
    *,
    spec_dir: Path | None = None,
    research_dir: str | Path | None = None,
    track: str | None = None,
    max_ops: int = 8,
    require_economic_relation: bool = False,
    block_lit_pyramids: bool = False,
    check_prior_gate: bool = True,
    check_beliefs: bool = True,
    respect_leases: bool = False,
    lease_owner: str | None = None,
    holdout_exact_sigs: set[tuple[Any, ...]] | None = None,
    rank_by_prior: bool = True,
    prior_asof: str | None = None,
    prior_exclude_ids: set[str] | frozenset[str] | None = None,
    prior_registry_path: str | Path | None = None,
    top: int | None = None,
    preserve_controls: bool = True,
    max_clones_per_mechanism: int = 0,
    max_cold_dataset_arms: int = 0,
) -> dict[str, Any]:
    """Filter and rank spec arms in memory, returning the gated document and audit summary."""
    rdir = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    if isinstance(document, dict):
        raw_arms = document.get("arms")
        shared_settings = document.get("settings") if isinstance(document.get("settings"), dict) else {}
        doc_track = document.get("track")
        doc_family = str(document.get("family") or "").strip()
    elif isinstance(document, list):
        raw_arms = document
        shared_settings = {}
        doc_track = None
        doc_family = ""
    else:
        raise CliError("INVALID_INPUT", "spec must be a JSON object with `arms` or an array of arms",
                       "pass a valid SPEC.json file")

    if not isinstance(raw_arms, list) or not raw_arms:
        raise CliError("INVALID_INPUT", "spec must contain a non-empty `arms` list",
                       'example: {"arms": [{"label": "a1", "expression": "...", "settings": {...}}]}')

    try:
        effective_track = physics_lint.normalize_track(track or (str(doc_track) if doc_track else None))
    except ValueError as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "use --track REGULAR, POWER_POOL (or PP), PYRAMID, OSMOSIS, or SUPER") from exc

    op_index = gm_suite.load_cached_operator_index(rdir)
    denylist = expression_lint.load_denylist()
    field_units = expression_units.load_field_units()
    catalog_by_scope: dict[tuple[str, str, int, str | None], tuple[expression_lint.LintCatalog, dict[str, Any]]] = {}
    bm_ctx = book_marginal.load_book_context(rdir, include_pnl_panel=False)

    ep_ctx = validation.load_epistemic_context(rdir, check_beliefs=check_beliefs)
    spec_simple_fields: set[str] = set()
    for cand_arm in raw_arms:
        if not isinstance(cand_arm, dict):
            continue
        if str(cand_arm.get("design") or "").lower() == "control":
            c_expr = str(cand_arm.get("expression") or cand_arm.get("expr") or "").strip()
            if c_expr:
                c_fields, _ = extract_data_fields(c_expr)
                spec_simple_fields.update(c_fields)
            continue
        c_expr = str(cand_arm.get("expression") or cand_arm.get("expr") or "").strip()
        if not c_expr:
            continue
        try:
            c_prog = fastexpr_ast.parse(c_expr)
            if int(pp_budget.operator_usage(c_prog)["charged"]) <= 3:
                spec_simple_fields.update(pp_budget.data_fields(c_prog))
        except (fastexpr_ast.ParseError, RecursionError):
            pass

    pg_verdicts, pg_available = (
        _prior_gate_verdicts(raw_arms, shared_settings, rdir)
        if check_prior_gate
        else ({}, False)
    )
    cand_hashes: set[str] = set()
    if check_prior_gate:
        for cand_arm in raw_arms:
            if not isinstance(cand_arm, dict):
                continue
            c_expr = cand_arm.get("expression") if cand_arm.get("expression") is not None else cand_arm.get("expr")
            if c_expr is None and cand_arm.get("source_file") and spec_dir is not None:
                sf = (spec_dir / str(cand_arm["source_file"])).resolve()
                if sf.is_file():
                    c_expr = sf.read_text(encoding="utf-8")
            c_expr_str = str(c_expr or "").strip()
            if not c_expr_str:
                continue
            c_eff = {**ml.DEFAULT_SETTINGS, **shared_settings, **(cand_arm.get("settings") or {})}
            c_lang = "PYTHON" if ml.is_python_language(c_eff.get("language")) else "FASTEXPR"
            cand_hashes.add(alpha_registry.expression_hash(c_expr_str, c_lang))
    ledger_sigs = _load_ledger_exact_sigs(rdir, candidate_hashes=cand_hashes) if check_prior_gate else set()
    if holdout_exact_sigs:
        ledger_sigs = ledger_sigs - holdout_exact_sigs
    seen_spec_sigs: set[tuple[Any, ...]] = set()

    kept_entries: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    pyramid_targets: Counter[str] = Counter()
    skip_reasons: Counter[str] = Counter()

    scope_datasets: dict[tuple[str, str, int, str | None], set[str]] = {}
    scope_fields: dict[tuple[str, str, int, str | None], set[str]] = {}
    for cand_arm in raw_arms:
        if not isinstance(cand_arm, dict):
            continue
        c_eff = {**ml.DEFAULT_SETTINGS, **shared_settings, **(cand_arm.get("settings") or {})}
        if ml.is_python_language(c_eff.get("language")):
            continue
        c_reg = str(c_eff.get("region") or "USA").upper()
        c_univ = str(c_eff.get("universe") or "TOP3000").upper()
        c_delay = int(c_eff.get("delay") if c_eff.get("delay") is not None else 1)
        c_track = effective_track
        if cand_arm.get("track") and track is None:
            try:
                c_track = physics_lint.normalize_track(str(cand_arm["track"]))
            except ValueError:
                c_track = effective_track
        c_key = (c_reg, c_univ, c_delay, c_track)
        if cand_arm.get("dataset"):
            scope_datasets.setdefault(c_key, set()).add(str(cand_arm["dataset"]).strip().lower())
        c_expr = cand_arm.get("expression") if cand_arm.get("expression") is not None else cand_arm.get("expr")
        if c_expr is None and cand_arm.get("source_file") and spec_dir is not None:
            sf = (spec_dir / str(cand_arm["source_file"])).resolve()
            if sf.is_file():
                c_expr = sf.read_text(encoding="utf-8")
        c_expr_str = str(c_expr or "").strip()
        if c_expr_str:
            c_flds, _ = extract_data_fields(c_expr_str)
            scope_fields.setdefault(c_key, set()).update(c_flds)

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
        univ = str(eff.get("universe") or "TOP3000").upper()
        delay = int(eff.get("delay") if eff.get("delay") is not None else 1)
        decay_val = eff.get("decay")
        is_py = ml.is_python_language(eff.get("language"))

        arm_track = effective_track
        if arm.get("track") and track is None:
            try:
                arm_track = physics_lint.normalize_track(str(arm["track"]))
            except ValueError:
                arm_track = effective_track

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

        arm_datasets: set[str] = set()
        if arm.get("dataset"):
            arm_datasets.add(str(arm["dataset"]).strip().lower())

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
            scope_key = (reg, univ, delay, arm_track)
            if scope_key not in catalog_by_scope:
                crowded_map = crowded_fields.load_crowded_fields(region=reg, research_dir=rdir)
                phys_ctx = validation.load_offline_physics_context(
                    eff,
                    dataset_ids=scope_datasets.get(scope_key),
                    field_ids=scope_fields.get(scope_key),
                    research_dir=rdir,
                )
                prepared_cat = expression_lint.prepare_catalog(
                    operator_index=op_index,
                    denylist=denylist,
                    field_types=phys_ctx["field_types"] or None,
                    field_units=field_units,
                    crowded_fields=crowded_map,
                    field_meta=phys_ctx["field_meta"] or None,
                    pyramid_multipliers=phys_ctx["pyramid_multipliers"] or None,
                    track=arm_track,
                    region=reg,
                    delay=delay,
                )
                catalog_by_scope[scope_key] = (prepared_cat, phys_ctx)
            prepared_cat, phys_ctx = catalog_by_scope[scope_key]
            lint_rep = expression_lint.lint_expression(expr_str, catalog=prepared_cat, decay=decay_val)
            fields, parse_err = extract_data_fields(expr_str)
            arm_datasets.update(
                validation.infer_datasets_for_fields(
                    fields,
                    field_meta=phys_ctx["field_meta"],
                    explicit_dataset=arm.get("dataset"),
                )
            )

            errs = list(lint_rep.get("errors") or [])
            if parse_err and not errs:
                errs.append({"code": "parse_error", "message": parse_err})
            if errs:
                first_code = str(errs[0].get("code") or "lint_error")
                reason_tag = first_code if first_code.startswith(("cadence_", "pyramid_", "pp_", "super_")) else "lint_error"
                rejected.append({"label": label, "reason": reason_tag, "errors": errs})
                skip_reasons[reason_tag] += 1
                continue
            if lint_rep.get("warnings"):
                warnings.append({"label": label, "warnings": list(lint_rep["warnings"])})

            if arm_track == "POWER_POOL":
                try:
                    ops = int(pp_budget.operator_usage(fastexpr_ast.parse(expr_str))["charged"])
                except fastexpr_ast.ParseError:
                    ops = int(lint_rep.get("operator_estimate") or expression_lint.estimate_operator_count(expr_str))
            else:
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
            if VEC_OP_RE.search(expr_str) and nan_h == "OFF":
                warnings.append({
                    "label": label,
                    "warnings": [{"code": "vec_nan_off", "message": "vec_* with nanHandling=OFF risks NaN collapse"}],
                })

        # Unified epistemic belief, scope lease, and behavioral cooling / Occam baseline guard
        if not is_control:
            arm_fam = str(arm.get("family") or doc_family or "").strip()
            fmeta_for_guard = (
                catalog_by_scope[(reg, univ, delay, arm_track)][1]["field_meta"]
                if not is_py and (reg, univ, delay, arm_track) in catalog_by_scope
                else None
            )
            has_peer_base = bool(fields) and all(f in spec_simple_fields for f in fields)
            ep_res = validation.evaluate_epistemic_guard(
                expr_str,
                eff,
                explicit_dataset=arm_datasets or arm.get("dataset"),
                family=arm_fam,
                is_control=is_control,
                field_meta=fmeta_for_guard,
                declared_fields=fields if fields else None,
                epistemic_ctx=ep_ctx,
                ignore_beliefs=not check_beliefs,
                respect_leases=respect_leases,
                lease_owner=lease_owner,
                has_simple_peer=has_peer_base,
                research_dir=rdir,
            )
            if ep_res["warnings"]:
                warnings.append({"label": label, "warnings": ep_res["warnings"]})
            if ep_res["errors"]:
                err0 = ep_res["errors"][0]
                code0 = str(err0.get("code") or "epistemic_guard_blocked")
                rej_item: dict[str, Any] = {"label": label, "reason": code0}
                for k_extra in (
                    "belief_id",
                    "verdict",
                    "belief_reason",
                    "evidence_run_ids",
                    "reopen_when",
                    "dataset",
                    "holder",
                    "ttl_remaining_seconds",
                    "n_trials",
                    "max_sharpe",
                    "recent_gain",
                ):
                    if k_extra in err0:
                        rej_item[k_extra] = err0[k_extra]
                rejected.append(rej_item)
                skip_reasons[code0] += 1
                continue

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
            if holdout_exact_sigs and arm_sig in holdout_exact_sigs and pg_reason in {"exact_duplicate", "pnl_duplicate"}:
                pass
            else:
                rejected.append({"label": label, "reason": pg_reason})
                skip_reasons[pg_reason] += 1
                continue

        arm_cat = arm.get("category")
        if not arm_cat and not is_py:
            fmeta_map = catalog_by_scope[(reg, univ, delay, arm_track)][1]["field_meta"]
            inferred_cats = sorted({fmeta_map[f].category for f in fields if f in fmeta_map and fmeta_map[f].category})
            if len(inferred_cats) == 1:
                arm_cat = inferred_cats[0]

        pyr_info = book_marginal.resolve_pyramid_status(
            reg,
            arm_cat,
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
            category=arm_cat,
            pred_prod=float(bm_ctx.get("account_mean_prod") or 0.55),
            delay=delay,
            explicit_pyramid=arm.get("pyramid"),
            ctx=bm_ctx,
        )
        skel_str = ""
        if not is_py:
            try:
                skel_str = fastexpr_ast.skeleton(fastexpr_ast.parse(expr_str))
            except (fastexpr_ast.ParseError, RecursionError):
                skel_str = expr_str
        meta = {
            "label": label,
            "is_control": is_control,
            "is_python": is_py,
            "region": reg,
            "track": arm_track or "REGULAR",
            "ops": ops,
            "fields": fields,
            "skeleton": skel_str,
            "datasets": sorted(arm_datasets),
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
            asof=prior_asof,
            exclude_alpha_ids=prior_exclude_ids,
            registry_path=prior_registry_path,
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

    # Intra-wave diversity & cold-dataset canary caps (applied after prior ranking so best variants win).
    beh_info = ep_ctx.get("behavioral") or {}
    proven_scopes: set[tuple[str, str]] = set(beh_info.get("proven_scopes") or set())
    has_rich_history = int(beh_info.get("completed_count") or 0) >= 50
    mech_counts: Counter[tuple[Any, ...]] = Counter()
    cold_ds_counts: Counter[tuple[str, str]] = Counter()
    diversity_kept: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for idx_k, arm_k, meta_k in kept_entries:
        if meta_k["is_control"]:
            diversity_kept.append((idx_k, arm_k, meta_k))
            continue
        reg_k = meta_k["region"]
        if max_clones_per_mechanism and max_clones_per_mechanism > 0 and not meta_k.get("is_python"):
            f_tuple = tuple(sorted(f.lower() for f in (meta_k.get("fields") or ())))
            m_key = (reg_k, f_tuple, meta_k.get("skeleton") or "")
            if f_tuple and mech_counts[m_key] >= int(max_clones_per_mechanism):
                rejected.append({
                    "label": meta_k["label"],
                    "reason": "mechanism_clone_cap",
                    "max_clones": int(max_clones_per_mechanism),
                    "fields": list(f_tuple),
                })
                skip_reasons["mechanism_clone_cap"] += 1
                continue
            mech_counts[m_key] += 1

        if max_cold_dataset_arms and max_cold_dataset_arms > 0 and has_rich_history:
            arm_ds_list = meta_k.get("datasets") or []
            cold_tags: list[tuple[str, str]] = []
            for ds_id in arm_ds_list:
                tag = f"ds:{str(ds_id).lower()}"
                if (reg_k, tag) not in proven_scopes:
                    cold_tags.append((reg_k, str(ds_id).lower()))
            if cold_tags and any(cold_ds_counts[ct] >= int(max_cold_dataset_arms) for ct in cold_tags):
                capped_ds = next(ct[1] for ct in cold_tags if cold_ds_counts[ct] >= int(max_cold_dataset_arms))
                rejected.append({
                    "label": meta_k["label"],
                    "reason": "cold_dataset_canary_cap",
                    "dataset": capped_ds,
                    "region": reg_k,
                    "max_cold_arms": int(max_cold_dataset_arms),
                })
                skip_reasons["cold_dataset_canary_cap"] += 1
                continue
            for ct in cold_tags:
                cold_ds_counts[ct] += 1

        diversity_kept.append((idx_k, arm_k, meta_k))
    kept_entries = diversity_kept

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
        if effective_track and "track" not in gated_doc and effective_track in {"REGULAR", "POWER_POOL", "PYRAMID", "OSMOSIS"}:
            gated_doc["track"] = effective_track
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
            "track": effective_track or "REGULAR",
            "max_ops": max_ops,
            "cached_operators": len(op_index) if op_index else 0,
            "epistemic_beliefs_checked": len(ep_ctx["active_beliefs"]),
            "active_leases_checked": len(ep_ctx["active_leases_by_key"]),
            "cooling_cells_checked": len((ep_ctx.get("behavioral") or {}).get("cooling_cells") or {}),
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
    """Run unified offline Physics/GM + beliefs + prior_gate + Book-Marginal/GBDT ranking on a spec JSON."""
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

    max_clones_raw = getattr(args, "max_clones", 3)
    max_clones = 3 if max_clones_raw is None else max(0, int(max_clones_raw))
    max_cold_raw = getattr(args, "max_cold_arms", 4)
    max_cold = 4 if max_cold_raw is None else max(0, int(max_cold_raw))

    rep = gate_and_rank_document(
        doc,
        spec_dir=spec_path.parent,
        research_dir=rdir,
        track=getattr(args, "track", None),
        max_ops=int(getattr(args, "max_ops", 8) if getattr(args, "max_ops", None) is not None else 8),
        require_economic_relation=require_econ,
        block_lit_pyramids=bool(getattr(args, "block_lit", False)),
        check_prior_gate=not skip_pg,
        check_beliefs=not bool(getattr(args, "ignore_beliefs", False)),
        respect_leases=bool(getattr(args, "respect_leases", False)),
        lease_owner=getattr(args, "lease_owner", None),
        rank_by_prior=not bool(getattr(args, "no_rank", False)),
        top=getattr(args, "top", None),
        max_clones_per_mechanism=max_clones,
        max_cold_dataset_arms=max_cold,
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
