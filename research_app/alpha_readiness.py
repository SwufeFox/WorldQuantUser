"""One-shot Regular & Power Pool submission readiness check and catalog-backed description builder."""

from __future__ import annotations

import math
import sqlite3

from check_evidence import summarize_checks
import fastexpr_ast
import machine_lib as ml
import research_paths

from . import capabilities, description, pp_budget, rules_snapshot
from .runtime import CliError, METRIC_KEYS


def cmd_alpha_readiness(args, _sink):
    """One-shot submission readiness check, Power Pool gate evaluation and description builder."""
    from . import alphas as _alphas

    if not ml.valid_simulation_id(args.alpha_id):
        raise CliError("INVALID_INPUT", "invalid Alpha ID",
                       "pass a valid alphanumeric Alpha ID (see `alpha list` or `ledger list`)")
    max_wait = getattr(args, "max_wait", 180.0)
    if max_wait is not None and (not math.isfinite(max_wait) or max_wait < 0):
        raise CliError("USAGE", "--max-wait must be finite and non-negative",
                       "pass a finite number of seconds >= 0, or omit the flag for the default")
    apply_description = bool(getattr(args, "apply_description", False))
    if apply_description and not getattr(args, "idea", None):
        raise CliError("USAGE", "--apply-description requires --idea",
                       "supply --idea \"...\" so the description can be composed from verified catalog metadata")

    check_event = _alphas._event_adapter(_sink, "check")

    def work(session):
        if apply_description:
            payload = ml.fetch_alpha_metrics(session, args.alpha_id)
            live = None
        else:
            def _fetch_primary(worker_session, kind):
                if kind == "metrics":
                    return ml.fetch_alpha_metrics(worker_session, args.alpha_id)
                return ml.fetch_alpha_checks(
                    worker_session, args.alpha_id, max_wait_seconds=max_wait, on_event=check_event
                )

            primary, _, abort_error = ml.run_worker_fanout(
                session,
                [("metrics", "metrics"), ("checks", "checks")],
                _fetch_primary,
                max_workers=2,
                factory=ml.isolated_session,
                abort_on=Exception,
            )
            if abort_error is not None:
                raise abort_error
            payload = primary["metrics"]
            live = primary["checks"]

        code, _current_desc, _operator_count = ml.regular_expression(payload)
        language = ml.alpha_language(payload)
        settings = payload.get("settings") or {}
        scoped = capabilities.cached_field_scope(settings)
        field_datasets = pp_budget.field_datasets_from_records(scoped.get("records"))
        field_notes = {
            row["id"]: row.get("description", "")
            for row in (scoped.get("records") or ())
            if isinstance(row, dict) and isinstance(row.get("id"), str) and row.get("description")
        }
        ast_fields, ast_operators = [], []
        if code and not ml.is_python_language(language):
            try:
                program = fastexpr_ast.parse(code)
                ast_fields = pp_budget.data_fields(program)
                ast_operators = fastexpr_ast.operator_names(program)
            except (fastexpr_ast.ParseError, RecursionError):
                pass
        need_notes = bool(getattr(args, "idea", None))
        missing_fields = [
            fid for fid in dict.fromkeys(ast_fields)
            if fid not in field_datasets or (need_notes and not field_notes.get(fid))
        ]
        catalog_tasks = [(("field", fid), ("field", fid)) for fid in missing_fields]
        if need_notes and ast_operators:
            catalog_tasks.append((("operators", None), ("operators", None)))
        operator_notes = {}
        if catalog_tasks:
            def _fetch_catalog_item(worker_session, item):
                kind, target = item
                if kind == "field":
                    return ml.get_datafield(worker_session, target)
                return ml.fetch_operators(worker_session)

            fetched, _, cat_abort = ml.run_worker_fanout(
                session,
                catalog_tasks,
                _fetch_catalog_item,
                max_workers=min(4, len(catalog_tasks)),
                factory=ml.isolated_session,
                abort_on=(ml.AuthError, ml.CaptchaRequired),
                capture_on=(ml.BrainError,),
            )
            if cat_abort is not None:
                raise cat_abort
            for fid in missing_fields:
                record = fetched.get(("field", fid))
                if isinstance(record, dict):
                    ds = record.get("dataset")
                    ds_id = ds.get("id") if isinstance(ds, dict) else ds
                    if isinstance(ds_id, str) and ds_id:
                        field_datasets[fid] = ds_id
                    if isinstance(record.get("description"), str) and record["description"].strip():
                        field_notes[fid] = record["description"]
            op_catalog = fetched.get(("operators", None))
            if op_catalog:
                by_name = {
                    row["name"]: row.get("description", "")
                    for row in op_catalog
                    if isinstance(row, dict) and isinstance(row.get("name"), str)
                }
                for op in ast_operators:
                    if by_name.get(op):
                        operator_notes[op] = by_name[op]
        draft = None
        applied = False
        if need_notes:
            draft = description.compose(
                args.idea,
                ast_fields,
                ast_operators,
                field_notes=field_notes,
                operator_notes=operator_notes,
                rationale=getattr(args, "rationale", None),
                operator_rationale=getattr(args, "operator_rationale", None),
            )
            if apply_description:
                if not draft["ok"]:
                    raise CliError(
                        "INVALID_INPUT",
                        "cannot apply incomplete description: "
                        + (draft.get("reason") or ", ".join((draft.get("check") or {}).get("errors") or [])),
                        "ensure --idea is descriptive and field/operator notes are resolved, or supply --rationale / --operator-rationale",
                        details={"draft_description": draft},
                    )
                payload = ml.set_alpha_metadata(session, args.alpha_id, description=draft["text"])
                applied = True
        if live is None:
            live = ml.fetch_alpha_checks(session, args.alpha_id, max_wait_seconds=max_wait, on_event=check_event)
        return payload, live, field_datasets, draft, applied

    payload, live, field_datasets, draft, applied = _alphas.with_session(args, work)
    code, current_desc, operator_count = ml.regular_expression(payload)
    language = ml.alpha_language(payload)
    settings = payload.get("settings") or {}
    checked = _alphas._check_result(args.alpha_id, live)
    checks = checked["checks"] or {}

    if checked["complete"]:
        try:
            rules_snapshot.record_observed_checks(
                checks, scope=capabilities.scope_settings(settings)
            )
        except Exception:  # noqa: BLE001
            pass
    research_paths.log_view("alpha readiness", "validation", [args.alpha_id])

    from . import buffer_cmd
    try:
        seeds_file = buffer_cmd.seeds_path(args)
        existing_seeds = buffer_cmd.read_seeds(seeds_file)
    except (OSError, ValueError, sqlite3.Error):
        existing_seeds = {}
    other_descriptions = [
        item.get("description", "")
        for aid, item in existing_seeds.items()
        if aid != args.alpha_id and isinstance(item.get("description"), str)
    ]
    effective_desc = (draft["text"] if draft and draft.get("ok") and not current_desc else current_desc)
    desc_review = description.check(effective_desc, others=other_descriptions)

    pp_summary = None
    if code and not ml.is_python_language(language):
        pp_summary = pp_budget.alpha_budget(
            code, settings, checks=checks,
            platform_operator_count=operator_count,
            field_datasets=field_datasets,
        )

    track = (getattr(args, "track", None) or (
        "POWER_POOL" if "POWER_POOL_CORRELATION" in checks else "REGULAR"
    )).upper()

    blocking = []
    unknown = []
    if ml.is_quick_simulation(payload):
        blocking.append("quick_simulation_mode")
    summary = summarize_checks(checks)
    failed_checks = sorted(set(summary["failed"]) - set(summary["errored"]))
    blocking.extend(f"check:{name}" for name in failed_checks)
    if not checked["complete"] or not summary["resolved"]:
        unknown.append("platform_checks_unresolved")
    missing_meta = [field for field in ("name", "category") if not payload.get(field)]
    if missing_meta:
        blocking.extend(f"missing_{field}" for field in missing_meta)

    if track == "POWER_POOL":
        if pp_summary is None:
            unknown.append("power_pool_budget_unavailable")
        else:
            gates = pp_summary["gates"]
            for gate_name in gates["blocking"]:
                tag = f"pp:{gate_name}"
                if tag not in blocking:
                    blocking.append(tag)
            for gate_name in gates["unknown"]:
                tag = f"pp:{gate_name}"
                if tag not in unknown:
                    unknown.append(tag)
        if not desc_review["ok"]:
            blocking.append("description_invalid")

    ready = not blocking and not unknown
    if "quick_simulation_mode" in blocking:
        next_action = "Rerun the expression in FULL simulation mode before candidate validation."
    elif draft and draft.get("ok") and not applied and not current_desc:
        next_action = f"Apply the verified description with `alpha readiness {args.alpha_id} --idea ... --apply-description`."
    elif missing_meta:
        next_action = f"Set {', '.join(missing_meta)} with `alpha describe {args.alpha_id}`."
    elif blocking:
        next_action = "Resolve blocking checks/gates before promotion or submission."
    elif unknown:
        next_action = "Re-run once pending platform checks or unresolved metadata finish."
    else:
        next_action = (
            f"Candidate clears live {track} readiness checks; proceed via "
            f"`alpha submit {args.alpha_id} --yes` (optionally with `--selection SELECTION.json`)."
        )

    in_sample = payload.get("is") or {}
    return {
        "alpha_id": args.alpha_id,
        "track": track,
        "ready": ready,
        "blocking": blocking,
        "unknown": unknown,
        "status": payload.get("status"),
        "name": payload.get("name"),
        "category": payload.get("category"),
        "tags": payload.get("tags") or [],
        "expression": code,
        "expression_description": current_desc,
        "metrics": {k: in_sample.get(k) for k in METRIC_KEYS if k in in_sample},
        "checks_complete": checked["complete"],
        "checks": checks,
        "self_correlation": checked["self_correlation"],
        "production_correlation_evidence": checked["production_correlation_evidence"],
        "incentives": checked["incentives"],
        "power_pool_budget": pp_summary,
        "description_review": desc_review,
        "draft_description": draft,
        "description_applied": applied,
        "next_action": next_action,
    }
