"""Alpha inspection, submission, explanations and portfolio correlation commands."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, UTC
import json
import hashlib
import math
from pathlib import Path
from shlex import quote
import sqlite3
from zoneinfo import ZoneInfo

import requests

import alpha_registry
import cache_store
from check_evidence import ADVISORY_CHECK_NAMES, normalize_checks, summarize_checks
import correlation
import machine_lib as ml
import pnl_panel
import pnl_store
import research_paths

from .runtime import CliError, METRIC_KEYS, parse_id_list, parse_tags, protect_output, with_session
from . import book_marginal, consultant_scope, incentives, local_corr, pnl_snapshot, stats


_ALPHA_GET_MAX_WORKERS = 4


def _merged_performance_view(result, detail):
    payload = result.get("payload")
    report = {key: value for key, value in result.items() if key != "payload"}
    report.update(view=detail, metrics_scope="platform_merged", train_only_verified=False)
    if payload is None:
        report.update(data=None, delta_after_minus_before={}, unavailable_deltas=[], omitted_sections=[])
        return report
    stats = payload.get("stats") or {}
    before, after = stats.get("before") or {}, stats.get("after") or {}
    deltas, unavailable = {}, []
    for key in sorted(set(before) | set(after)):
        left, right = before.get(key), after.get(key)
        try:
            if type(left) not in (int, float) or type(right) not in (int, float) or not (
                math.isfinite(left) and math.isfinite(right)
            ):
                unavailable.append(key)
                continue
            difference = right - left
            if math.isfinite(difference):
                deltas[key] = difference
            else:
                unavailable.append(key)
        except OverflowError:
            unavailable.append(key)
    visible = payload if detail == "full" else {
        key: payload[key] for key in ("partition", "partitionName", "stats", "score") if key in payload}
    report.update(data=visible, delta_after_minus_before=deltas, unavailable_deltas=unavailable,
                  omitted_sections=[key for key in payload if key not in visible])
    return report


def cmd_alpha_get(args, _sink):
    """Read the Alpha snapshot and any explicitly requested platform evidence."""
    detail = getattr(args, "performance", None)
    recordset_names = getattr(args, "recordsets", None)
    corr_kinds = getattr(args, "correlations", None)
    if corr_kinds is not None and len(corr_kinds) == 0:
        corr_kinds = ["self", "prod", "power-pool"]
    max_wait = getattr(args, "max_wait", 180.0)
    team_id, competition_id = getattr(args, "team_id", None), getattr(args, "competition_id", None)
    if detail is None and (team_id is not None or competition_id is not None):
        raise CliError("INVALID_INPUT", "--team and --competition require --performance",
                       "add --performance summary or --performance full")
    if detail is not None:
        if detail not in {"summary", "full"}:
            raise CliError("INVALID_INPUT", "performance detail must be summary or full",
                           "pass --performance summary or --performance full")
        try:
            ml._performance_request(args.alpha_id, team_id, competition_id)
        except ValueError as exc:
            raise CliError("INVALID_INPUT", str(exc),
                           "check the Alpha ID and use at most one of --team or --competition") from exc
    if recordset_names is not None:
        try:
            ml._recordset_paths(args.alpha_id, recordset_names)
        except ValueError as exc:
            raise CliError("INVALID_INPUT", str(exc),
                           "run `alpha get ALPHA_ID --recordsets` without names to list available recordsets") from exc

    def _fetch_one_correlation(session, kind):
        fetchers = {
            "self": lambda: ml.fetch_self_correlation(session, args.alpha_id, max_wait_seconds=max_wait),
            "prod": lambda: ml.fetch_prod_correlation(session, args.alpha_id, max_wait_seconds=max_wait),
            "power-pool": lambda: ml.fetch_power_pool_correlation(session, args.alpha_id, max_wait_seconds=max_wait),
        }
        return fetchers[kind]()

    def read(session):
        unique_corrs = list(dict.fromkeys(corr_kinds or []))
        tasks = {
            "alpha": lambda s: ml.fetch_alpha_metrics(s, args.alpha_id),
        }
        if detail is not None:
            tasks["comparison"] = lambda s: ml.fetch_merged_performance(
                s, args.alpha_id, team_id=team_id, competition_id=competition_id,
                max_wait_seconds=max_wait, on_event=_sink,
            )
        if recordset_names is not None:
            tasks["recordsets"] = lambda s: ml.fetch_alpha_recordsets(
                s, args.alpha_id, recordset_names, max_wait_seconds=max_wait,
            )
        if corr_kinds is not None:
            for kind in unique_corrs:
                tasks[("corr", kind)] = lambda s, k=kind: _fetch_one_correlation(s, k)

        if len(tasks) == 1:
            alpha = tasks["alpha"](session)
            return alpha, None, None, ({} if corr_kinds is not None else None)

        outcomes = ml.run_concurrent_reads(
            session, tasks, max_workers=_ALPHA_GET_MAX_WORKERS, factory=ml.isolated_session,
        )

        priority_exc = None
        for _, exc in outcomes.values():
            priority_exc = ml.pick_priority_error(priority_exc, exc)
        if isinstance(priority_exc, ml.AuthError):
            raise priority_exc

        alpha, alpha_exc = outcomes["alpha"]
        if alpha_exc is not None:
            raise alpha_exc

        comparison = recordsets = correlations = None
        if detail is not None:
            comparison, comp_exc = outcomes["comparison"]
            if comp_exc is not None:
                raise comp_exc
        if recordset_names is not None:
            recordsets, rs_exc = outcomes["recordsets"]
            if rs_exc is not None:
                raise rs_exc
        if corr_kinds is not None:
            alpha_region = (alpha.get("settings") or {}).get("region") if isinstance(alpha, dict) else None
            correlations = {}
            for kind in unique_corrs:
                data, exc = outcomes[("corr", kind)]
                if exc is not None:
                    if isinstance(exc, ml.PermissionDenied):
                        correlations[kind] = {"state": "level_gated", "error": _check_error(exc)}
                    elif isinstance(exc, (ml.BrainError, requests.RequestException)):
                        if isinstance(exc, ml.AuthError):
                            raise exc
                        correlations[kind] = {"state": "unavailable", "error": _check_error(exc)}
                    else:
                        raise exc
                else:
                    if kind == "prod":
                        _record_prod_anchor_best_effort(args.alpha_id, data, region=alpha_region)
                    correlations[kind] = {k: v for k, v in data.items() if k != "raw_json_response"}
                    correlations[kind]["state"] = "available"
        return alpha, comparison, recordsets, correlations

    if detail is None and recordset_names is None and corr_kinds is None:
        payload = with_session(args, lambda s: ml.fetch_alpha_metrics(s, args.alpha_id))
        comparison = recordsets = correlations = None
    else:
        payload, comparison, recordsets, correlations = with_session(args, read)
    in_sample = payload.get("is") or {}
    code, description, operator_count = ml.regular_expression(payload)
    document = {
        "alpha_id": payload.get("id", args.alpha_id),
        # Keep the metadata needed to diagnose submission readiness.
        "name": payload.get("name"),
        "category": payload.get("category"),
        "color": payload.get("color"),
        "hidden": payload.get("hidden"),
        "tags": payload.get("tags") or [],
        "expression": code,
        "expression_description": description,
        "operator_count": operator_count,
        "language": ml.alpha_language(payload),
        "settings": payload.get("settings"),
        "status": payload.get("status"),
        "date_created": payload.get("dateCreated"),
        "grade": payload.get("grade"),
        "metrics": {k: in_sample.get(k) for k in METRIC_KEYS if k in in_sample},
        "checks": ml._extract_checks(payload),
        "classification_ids": ml.alpha_classification_ids(payload),
    }
    document["incentives"] = incentives.check_summary(document["checks"])
    if code and not ml.is_python_language(document["language"]):
        from . import pp_budget

        pp_summary = pp_budget.alpha_budget(
            code, payload.get("settings"),
            checks=document["checks"],
            platform_operator_count=operator_count,
        )
        if pp_summary is not None:
            document["power_pool_budget"] = pp_summary
    split = ml.extract_split(payload)
    if split:
        document["out_of_sample"] = split
    if detail is not None:
        document["merged_performance"] = _merged_performance_view(comparison, detail)
        if comparison.get("complete"):
            research_paths.log_view("alpha get --performance", "validation", [args.alpha_id])
    if recordsets is not None:
        document["recordsets"] = recordsets
        # Native series have no verified training boundary.
        viewed = [name for name, entry in recordsets["series"].items() if entry["records"]]
        if viewed:
            research_paths.log_view("alpha get --recordsets", "validation", [args.alpha_id],
                                    note=", ".join(viewed))
    if correlations is not None:
        document["correlations"] = correlations
        viewed_corrs = [name for name, entry in correlations.items() if entry.get("state") == "available"]
        if viewed_corrs:
            research_paths.log_view("alpha get --correlations", "validation", [args.alpha_id],
                                    note=", ".join(viewed_corrs))

    # Best-effort offline local self & PROD correlation callback from cached/fetched PnL (0 extra API calls).
    try:
        from . import local_corr

        reg = (payload.get("settings") or {}).get("region") if isinstance(payload, dict) else None
        rdir = Path(research_paths.ensure_dir())
        pnl_series = None
        if isinstance(recordsets, dict):
            dp = ((recordsets.get("series") or {}).get("daily-pnl") or {})
            recs = dp.get("records") or []
            if recs:
                props = (dp.get("schema") or {}).get("properties") or []
                cols = {p.get("name"): i for i, p in enumerate(props) if isinstance(p, dict)}
                di, pi = cols.get("date", 0), cols.get("pnl", 1)
                pnl_series = {
                    str(r[di])[:10]: float(r[pi])
                    for r in recs
                    if isinstance(r, (list, tuple)) and len(r) > max(di, pi) and r[pi] is not None
                }
        lc = (
            local_corr.score_pnl_local_corr(document["alpha_id"], pnl_series, region=reg, research_dir=rdir)
            if pnl_series
            else local_corr.score_cached_local_corr(document["alpha_id"], region=reg, research_dir=rdir)
        )
        if lc is not None:
            document["local_corr"] = lc
    except Exception:
        pass

    return document


def _parse_near_query(raw_expression):
    import fastexpr_ast

    expression = " ".join((raw_expression or "").split())
    if not expression:
        raise CliError("INVALID_INPUT", "empty expression",
                       "pass a non-empty FASTEXPR expression or --alpha-id")
    try:
        program = fastexpr_ast.parse(expression)
    except Exception as exc:  # noqa: BLE001 - unparseable input is a usage error
        raise CliError("INVALID_INPUT", f"cannot parse expression: {exc}",
                       "check the syntax, or pass --alpha-id for a stored alpha") from exc

    skeleton = fastexpr_ast.skeleton(program)
    fields = set(fastexpr_ast.field_names(program))
    operators = set(fastexpr_ast.operator_names(program))
    return expression, skeleton, fields, operators


def cmd_alpha_near(args, _sink):
    """Find the book alphas closest in *structure* to an expression, before simulating.

    PnL correlation requires spending a simulation first, while manual inspection does
    not scale across a large book. Comparing structure catches near-duplicate variants
    before any quota is spent.

    Structure is compared with the AST skeleton (fields blanked) plus the field set:
    an identical skeleton means "same construction, different grid point", which is the
    definition of a structural duplicate. Overlapping fields with a different skeleton
    is a weaker signal and is reported separately.
    """
    import fastexpr_ast
    import sqlite3

    target = getattr(args, "target", None)
    alpha_id_arg = args.alpha_id
    expression_arg = args.expression
    if sum(bool(x) for x in (target, alpha_id_arg, expression_arg)) > 1:
        raise CliError("USAGE", "pass one target (positional, --alpha-id, or --expression), not multiple",
                       "provide a single Alpha ID or expression")
    registry = args.registry or alpha_registry.default_registry_path()

    try:
        with alpha_registry.indexed_registry(registry) as index:
            if index is not None:
                resolved_alpha_id = alpha_id_arg
                resolved_expression = expression_arg
                found = None
                if target:
                    found = index.latest_alpha(target)
                    if found is not None:
                        resolved_alpha_id = target
                    elif "(" not in target and ml.valid_simulation_id(target):
                        raise CliError("INVALID_INPUT", f"{target} is not in the ledger",
                                       "pass a stored Alpha ID, or wrap an expression such as 'rank(close)'")
                    else:
                        resolved_expression = target

                if resolved_alpha_id:
                    if found is None:
                        found = index.latest_alpha(resolved_alpha_id)
                    if found is None:
                        raise CliError("INVALID_INPUT", f"{resolved_alpha_id} is not in the ledger",
                                       f"run `ledger record {resolved_alpha_id}` or `ledger list` to inspect stored entries")
                    entry, is_python = found
                    if is_python:
                        raise CliError("INVALID_INPUT", "alpha near compares FastExpr structure",
                                       "use alpha get to inspect the stored Python source")
                    expression = entry.get("expression") or ""
                else:
                    expression = resolved_expression or ""
                args.alpha_id = resolved_alpha_id
                expression, skeleton, fields, operators = _parse_near_query(expression)
                result = index.alpha_near_search(
                    skeleton, fields, operators,
                    exclude_alpha_id=args.alpha_id,
                    status=args.status,
                    limit=args.limit,
                )
                return {"expression": expression[:200], "skeleton": skeleton[:300],
                        "fields": sorted(fields), "operators": sorted(operators),
                        **result}
    except sqlite3.Error:
        pass

    entries = alpha_registry.load_entries(registry)
    latest = {}
    for entry in entries:
        alpha_id = entry.get("alpha_id")
        if alpha_id:
            latest[alpha_id] = entry

    if target:
        if target in latest:
            alpha_id_arg = target
        elif "(" not in target and ml.valid_simulation_id(target):
            raise CliError("INVALID_INPUT", f"{target} is not in the ledger",
                           "pass a stored Alpha ID, or wrap an expression such as 'rank(close)'")
        else:
            expression_arg = target

    if alpha_id_arg:
        entry = latest.get(alpha_id_arg)
        if entry is None:
            raise CliError("INVALID_INPUT", f"{alpha_id_arg} is not in the ledger",
                           f"run `ledger record {alpha_id_arg}` or `ledger list` to inspect stored entries")
        if ml.is_python_language(alpha_registry.entry_language(entry)):
            raise CliError("INVALID_INPUT", "alpha near compares FastExpr structure",
                           "use alpha get to inspect the stored Python source")
        expression = entry.get("expression") or ""
    else:
        expression = expression_arg or ""
    args.alpha_id = alpha_id_arg
    expression, skeleton, fields, operators = _parse_near_query(expression)
    wanted = {part.strip().upper() for part in args.status.split(",")} if args.status else None

    rows = []
    for alpha_id, entry in latest.items():
        if args.alpha_id and alpha_id == args.alpha_id:
            continue
        if ml.is_python_language(alpha_registry.entry_language(entry)):
            continue
        if wanted is not None:
            if str(entry.get("status") or "").upper() not in wanted:
                continue
        other = " ".join((entry.get("expression") or "").split())
        if not other:
            continue
        try:
            other_program = fastexpr_ast.parse(other)
        except Exception:  # noqa: BLE001 - a damaged row must not break the search
            continue
        other_skeleton = fastexpr_ast.skeleton(other_program)
        other_fields = set(fastexpr_ast.field_names(other_program))
        other_ops = set(fastexpr_ast.operator_names(other_program))
        shared = fields & other_fields
        union = fields | other_fields
        rows.append({
            "alpha_id": alpha_id,
            "family": entry.get("family"),
            "status": entry.get("status"),
            "fitness": (entry.get("metrics") or {}).get("fitness"),
            "same_skeleton": other_skeleton == skeleton,
            "field_jaccard": round(len(shared) / len(union), 3) if union else 0.0,
            "operator_jaccard": (round(len(operators & other_ops) / len(operators | other_ops), 3)
                                 if (operators | other_ops) else 0.0),
            "shared_fields": sorted(shared)[:8],
            "skeleton": other_skeleton[:160],
        })
    rows.sort(key=lambda row: (not row["same_skeleton"], -row["field_jaccard"]))
    limited = rows[: args.limit]
    same = [row["alpha_id"] for row in rows if row["same_skeleton"]]
    return {"expression": expression[:200], "skeleton": skeleton[:300],
            "fields": sorted(fields), "operators": sorted(operators),
            "count": len(rows), "same_skeleton_count": len(same),
            "same_skeleton": same[:10], "near": limited}


def _check_error(exc):
    if isinstance(exc, requests.RequestException):
        return {"code": "SERVICE_ERROR", "message": f"check request failed ({type(exc).__name__})",
                "hint": "Retry this alpha when the platform is reachable."}
    retry_after = getattr(exc, "retry_after", None)
    details = getattr(exc, "details", None)
    return {"code": exc.code, "message": str(exc), "hint": getattr(exc, "hint", None),
            **({"retry_after_seconds": retry_after} if retry_after else {}),
            **({"details": details} if details is not None else {})}


def _correlation_number(value):
    return type(value) in (int, float) and -1 <= value <= 1


def production_correlation_evidence(alpha_id, checks, *, basis, captured_at=None):
    """Keep the BRAIN verdict apart from the numeric ceiling."""
    check = checks.get("PROD_CORRELATION") or {}
    result, value, limit = (check.get(key) for key in ("result", "value", "limit"))
    relation = None
    if _correlation_number(value) and _correlation_number(limit):
        relation = "above" if value > limit else "below" if value < limit else "at"
    return {
        "formal": {"source": f"GET /alphas/{alpha_id}/check", "basis": basis,
                   "captured_at": captured_at, "result": result, "value": value, "limit": limit,
                   "resolved": result in ("PASS", "FAIL"), "value_vs_limit": relation},
        "sharpe_exception": {"state": "unavailable",
                             "reason": "complete_production_peer_sharpes_not_verified"},
    }


def _submission_quota_notice(alpha_id, checks, *, now):
    quota = checks.get("REGULAR_SUBMISSION") or {}
    used, limit = quota.get("value"), quota.get("limit")
    if (quota.get("result") != "FAIL" or type(used) not in (int, float)
            or type(limit) not in (int, float) or not (0 < limit <= used < math.inf)):
        return None
    eastern = ZoneInfo("America/New_York")
    reset = (now.astimezone(eastern) + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    reset_utc = reset.astimezone(UTC)
    command = f"python research_cli.py alpha check {quote(alpha_id)}"
    other = {name: check for name, check in checks.items() if name != "REGULAR_SUBMISSION"}
    quality = {name: check for name, check in other.items() if name not in ADVISORY_CHECK_NAMES
               and name not in {"SELF_CORRELATION", "PROD_CORRELATION", "DATA_DIVERSITY"}}
    message = (f"今日提交名额已用尽（{used:g}/{limit:g}），按 America/New_York 零点刷新，"
               f"下次可用时间 {reset.isoformat()}（{reset_utc:%Y-%m-%d %H:%M UTC}）。")
    if quality and all(check.get("result") == "PASS" for check in quality.values()):
        message += "已返回的质量检查全部通过。"
    if {"SELF_CORRELATION", "PROD_CORRELATION"} <= other.keys() and all(
            check.get("result") == "PASS" for check in other.values()):
        message += "留到刷新后复查并提交。"
    else:
        message += "刷新后复查其余检查项。"
    return {"code": "REGULAR_SUBMISSION", "message": message,
            "hint": command,
            "details": {"platform_check": quota, "next_reset_at": reset.isoformat(),
                        "seconds_until_reset": (reset_utc - now).total_seconds()}}


def _check_result(alpha_id, payload=None, error=None):
    payload = payload or {}
    checks = normalize_checks(payload.get("checks"))
    summary = summarize_checks(checks)
    resolved = summary["resolved"]
    complete = error is None and bool(payload.get("complete")) and resolved
    status = "error" if error else "complete" if complete else "pending"
    failures = set(summary["failed"]) - set(summary["errored"])
    outcome = ("error" if error else "failed" if failures else
               "pending" if not complete else "warning" if summary["warned"] else "passed")
    received = bool(payload.get("payload_received", checks))
    now = datetime.now(UTC)
    quota = _submission_quota_notice(alpha_id, checks, now=now)
    prod_ev = production_correlation_evidence(
        alpha_id, checks, basis="live_check_endpoint",
        captured_at=now.isoformat() if received else None)
    formal_prod_val = (prod_ev.get("formal") or {}).get("value")
    if _correlation_number(formal_prod_val):
        _record_prod_anchor_best_effort(
            alpha_id,
            {"max": formal_prod_val},
            note="auto-recorded from alpha check",
        )
    return {"alpha_id": alpha_id, "status": status, "outcome": outcome,
            "complete": complete, "payload_received": received,
            "checks_resolved": resolved, "checks": checks,
            "self_correlation": payload.get("self_correlation"), "error": error,
            "production_correlation_evidence": prod_ev,
            **({"notices": [quota]} if quota else {}),
            "incentives": incentives.check_summary(checks, basis="live_check_endpoint")}


def cmd_alpha_check(args, _sink):
    """Compute live checks for ordered unique IDs, preserving every partial outcome."""
    if args.max_wait is not None and (not math.isfinite(args.max_wait) or args.max_wait < 0):
        raise CliError("USAGE", "--max-wait must be finite and non-negative",
                       "pass a number of seconds, or omit the flag for the default")
    if args.workers not in (1, 2, 3):
        raise CliError("USAGE", "--workers must be 1, 2 or 3",
                       "choose --workers 1, 2, or 3")
    alpha_ids = list(dict.fromkeys(args.alpha_ids))
    results, auth_failed = {}, set()
    attempts = 0

    def work(session):
        nonlocal attempts
        attempts += 1
        remaining = [alpha_id for alpha_id in alpha_ids
                     if alpha_id not in results or alpha_id in auth_failed]
        auth_failed.clear()

        def fetch(alpha_id):
            try:
                if args.workers == 1:
                    payload = ml.fetch_alpha_checks(session, alpha_id, max_wait_seconds=args.max_wait)
                else:
                    with ml.isolated_session(session) as isolated:
                        payload = ml.fetch_alpha_checks(isolated, alpha_id, max_wait_seconds=args.max_wait)
                return _check_result(alpha_id, payload), None
            except (ml.BrainError, requests.RequestException) as exc:
                return _check_result(alpha_id, error=_check_error(exc)), exc

        def collect(outcomes):
            first_auth_error = None
            for alpha_id, (result, exc) in zip(remaining, outcomes):
                results[alpha_id] = result
                if isinstance(exc, ml.AuthError):
                    auth_failed.add(alpha_id)
                    first_auth_error = first_auth_error or exc
            return first_auth_error

        if args.workers == 1 or not remaining:
            auth_error = collect(map(fetch, remaining))
        else:
            with ThreadPoolExecutor(max_workers=min(args.workers, len(remaining))) as executor:
                auth_error = collect(executor.map(fetch, remaining))
        if auth_error is not None and attempts == 1:
            # with_session owns the single refresh. Its second call only retries
            # rejected authentication work; successful and pending peers stay put.
            raise auth_error

    try:
        with_session(args, work)
    except (ml.BrainError, requests.RequestException) as exc:
        if not results:
            raise
        # A failed refresh must not erase the first pass's successful evidence.
        for alpha_id in auth_failed:
            results[alpha_id] = _check_result(alpha_id, error=_check_error(exc))
    ordered = [results[alpha_id] for alpha_id in alpha_ids]
    summary = {status: sum(row["status"] == status for row in ordered)
               for status in ("complete", "pending", "error")}
    summary.update({outcome: sum(row["outcome"] == outcome for row in ordered)
                    for outcome in ("passed", "failed", "warning")})
    research_paths.log_view("alpha check", "validation", alpha_ids)
    return {"count": len(ordered), "complete": all(row["complete"] for row in ordered),
            "results": ordered, "summary": summary}


def cmd_alpha_submit(args, _sink):
    """Precheck, or submit and independently reconcile each local side effect."""
    if getattr(args, "max_wait", None) is not None and args.max_wait < 0:
        raise CliError("USAGE", "--max-wait must be non-negative",
                       "pass 0 for a single probe or a positive wait budget in seconds")
    if not ml.valid_simulation_id(args.alpha_id):
        raise CliError("INVALID_INPUT", "invalid Alpha ID", "pass the Alpha ID reported by BRAIN")
    if getattr(args, "yes", False):
        _check_submission_policy()
    data = with_session(args, lambda session: submit_workflow(session, args))
    if getattr(args, "yes", False) and not data["submitted"]:
        if data.get("confirmation_required") == "unverified_prod":
            raise CliError("CONFIRM_REQUIRED", data["reason"],
                           "review the checks and add --confirm-unverified-prod to --yes --force only if intended",
                           details=data)
        blocked_checks = data.get("submission") == "NOT_SENT" and data.get("blocking")
        raise CliError("INVALID_INPUT" if blocked_checks else "SERVICE_ERROR",
                       data.get("reason") or "submission was not verified ACTIVE",
                       "run `alpha submit` without --yes to inspect live checks and the existing receipt",
                       details=data)
    return data


def _entries_for_alpha_id(registry_path, alpha_id):
    matching = None
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                matching = index.entries_for_alpha_id(alpha_id)
    except (sqlite3.Error, OSError):
        matching = None
    if matching is None:
        entries = alpha_registry.load_entries(registry_path)
        matching = [row for row in entries if row.get("alpha_id") == alpha_id]
    return matching


def _candidate_role(args, evidence=None):
    matching = _entries_for_alpha_id(getattr(args, "registry", None), args.alpha_id)
    supplied = evidence or {"alpha_id": args.alpha_id}
    try:
        alpha_registry.require_candidate_eligible([supplied], entries=matching)
        return alpha_registry.evidence_role(supplied, *matching)
    except ValueError as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "diagnostic arms are retained for attribution and cannot be promoted or submitted") from exc


def _reject_quick_simulation(args, payload):
    quick = ml.is_quick_simulation(payload)
    settings = payload.get("settings")
    if not quick and (not isinstance(settings, dict) or settings.get("simulationMode") is None):
        # Some older Alpha responses omit the mode. Only use saved evidence
        # for this exact ID, since identical expressions can be run in either mode.
        matching = _entries_for_alpha_id(getattr(args, "registry", None), args.alpha_id)
        quick = any(ml.is_quick_simulation(entry) for entry in matching)
    if quick:
        raise CliError("INVALID_INPUT", f"{args.alpha_id} was simulated in Quick Mode",
                       "rerun the expression in Full Mode and use the resulting Alpha ID")


def _selection_id(args):
    path = getattr(args, "selection", None)
    if not path:
        return None
    from . import selection
    try:
        manifest = selection.load(path)
    except ValueError as exc:
        raise CliError("INVALID_INPUT", str(exc), "use a valid frozen training selection") from exc
    if not any(row.get("alpha_id") == args.alpha_id for row in manifest.get("rows", [])):
        raise CliError("INVALID_INPUT", "alpha is absent from the frozen selection",
                       "submit a candidate included in the training selection")
    for row in manifest["rows"]:
        if row.get("alpha_id") == args.alpha_id:
            _candidate_role(args, row)
    return manifest["selection_id"]


def _submission_path(alpha_id):
    identity = hashlib.sha256(alpha_id.encode("utf-8")).hexdigest()
    return Path(research_paths.resolve("submissions", identity + ".json"))


def _confirmed(current):
    return str(current.get("status") or "").upper() == "ACTIVE"


def _platform_entry(current, alpha_id, existing=None, selection_id=None, source="submit"):
    """Refresh platform facts while preserving research labels and provenance."""
    existing = existing or {}
    code, _description, _count = ml.regular_expression(current)
    checks = ml._extract_checks(current)
    extra = dict(existing.get("extra") or {})
    extra.update({"dateSubmitted": current.get("dateSubmitted") or extra.get("dateSubmitted"),
                  "dateCreated": current.get("dateCreated") or extra.get("dateCreated"),
                  "platform_status": current.get("status"),
                  "platform_stage": current.get("stage") or extra.get("platform_stage"),
                  "platform_hidden": current.get("hidden"),
                  "platform_type": current.get("type")})
    if current.get("pyramids") is not None:
        extra["pyramids"] = current.get("pyramids")
    if current.get("pyramidThemes") is not None:
        extra["pyramidThemes"] = current.get("pyramidThemes")
    ic_block = (current.get("is") or {}).get("investabilityConstrained")
    if isinstance(ic_block, dict):
        extra["investabilityConstrained"] = ic_block
    if selection_id:
        extra["selection_id"] = selection_id
    facts = {"alpha_id": alpha_id, "expression": code,
             "role": alpha_registry.evidence_role(existing),
             "settings": current.get("settings") or {},
             "language": ml.alpha_language(current),
             "metrics": current.get("is") or {}, "checks": checks,
             "status": current.get("status"),
             "out_of_sample": ml.extract_split(current) or {}}
    verdict = existing.get("verdict") if existing.get("verdict_manual") else None
    entry = alpha_registry.build_entry(
        facts, verdict=verdict or alpha_registry.auto_verdict(facts), source=source,
        idea=existing.get("idea"), mechanism=existing.get("mechanism"),
        family=existing.get("family"), batch=existing.get("batch"),
        note=existing.get("note"), extra=extra)
    return {**existing, **entry}


def _append_metadata_record(root, record, *, once=False):
    import workspace_db

    path = Path(root) / "metadata-log.jsonl"
    written = workspace_db.append_metadata_log(path, record, once=once)
    return path, written


def _reconcile_submission(session, args, current, selection_id, *, checks=None, unverified_checks=None):
    from . import book_state, buffer_cmd, state_machine

    if not _confirmed(current):
        raise ValueError("submission reconciliation requires an ACTIVE platform read-back")
    root = Path(getattr(args, "research_dir", None) or research_paths.research_dir())
    registry = str(getattr(args, "registry", None) or alpha_registry.default_registry_path())
    observed = normalize_checks(ml._extract_checks(current))
    for name, check in normalize_checks(checks).items():
        if (observed.get(name) or {}).get("result") in (None, "PENDING"):
            observed[name] = check
    current = {**current, "status": "ACTIVE", "is": {**(current.get("is") or {}), "checks": observed}}
    report = {}
    try:
        with alpha_registry.append_batch(registry) as (entries, append):
            existing = entries.get(args.alpha_id)
            entry = _platform_entry(current, args.alpha_id, existing, selection_id)
            entry["verdict"] = "submitted"
            stored, written = append(entry)
        report["ledger"] = {"complete": True, "written": written,
                            "key": stored.get("key"), "status": stored.get("status"),
                            "date_submitted": current.get("dateSubmitted")}
    except Exception as exc:
        report["ledger"] = {"complete": False, "error": str(exc)}
    try:
        report["shelf"] = buffer_cmd.consume_submission(args, selection_id, current=current, checks=observed)
    except Exception as exc:
        report["shelf"] = {"complete": False, "error": str(exc)}
    try:
        path, written = _append_metadata_record(root, {
            "event": "submission_confirmed", "source": "alpha submit", "alpha_id": args.alpha_id,
            "at": datetime.now(UTC).isoformat(), "status": "ACTIVE",
            "date_submitted": current.get("dateSubmitted"), "selection_id": selection_id,
            "changed": {"status": "ACTIVE"},
            **({"unverified_checks": unverified_checks} if unverified_checks else {}),
        }, once=True)
        report["metadata_log"] = {"complete": True, "written": written, "path": str(path)}
    except Exception as exc:
        report["metadata_log"] = {"complete": False, "error": str(exc)}
    try:
        report["runs"] = state_machine.StateMachineEngine(root).reconcile_submitted_alpha(
            args.alpha_id, current.get("dateSubmitted"), unverified_checks=unverified_checks)
    except Exception as exc:
        report["runs"] = {"complete": False, "error": str(exc)}
    try:
        book_state.invalidate_snapshot(args.alpha_id, registry)
        report["book_snapshot"] = {"complete": True, "freshness": "invalidated"}
    except Exception as exc:
        report["book_snapshot"] = {"complete": False, "error": str(exc)}
    pnl_report = {}
    try:
        series = ml.fetch_daily_pnl(session, args.alpha_id,
                                    cache_dir=root / "pnl",
                                    max_age_hours=0, report=pnl_report)
        report["pnl"] = {**pnl_report, "points": len(series or {}),
                         "complete": pnl_report.get("complete") is True}
    except Exception as exc:
        report["pnl"] = {**pnl_report, "complete": False, "error": str(exc)}
    return report


SUBMISSION_CHECKS = ("SELF_CORRELATION", "PROD_CORRELATION", "REGULAR_SUBMISSION", "DATA_DIVERSITY")


def _submission_checks(checked):
    checks = normalize_checks(checked.get("checks"))
    # Only an explicit FAIL, including one among multiple observations, makes
    # an advisory check a gate. Missing or pending metadata is still displayed.
    gate_checks = {name: record for name, record in checks.items()
                   if name not in ADVISORY_CHECK_NAMES
                   or str(record.get("result") or "").strip().upper() == "FAIL"}
    evidence = summarize_checks(gate_checks, required=SUBMISSION_CHECKS)
    complete = checked.get("complete") is True and not checked.get("error") and evidence["resolved"]
    blocking = sorted(set(evidence["failed"]) | set(evidence["pending"]))
    if not complete and not blocking:
        blocking.append("CHECKS_INCOMPLETE")
    return {"checks": checks, "checks_complete": complete, "blocking": blocking,
            "submission_checks": {name: checks.get(name, {"result": None}) for name in SUBMISSION_CHECKS},
            "self_correlation": checks.get("SELF_CORRELATION")}


def _check_submission_policy():
    if not ml.agent_submit_allowed():
        raise ml.SubmissionDisabled(f"submission is disabled: {ml.SUBMIT_UNLOCK_ENV} must be 'true'")


def _validate_submission_identity(current, alpha_id):
    if current.get("id") not in (None, alpha_id):
        raise CliError("SERVICE_ERROR", "platform Alpha identity differs from the requested submission",
                       f"verify the Alpha ID with `alpha get {alpha_id}` before retrying")


def _read_submission_checks(session, alpha_id, max_wait):
    live = ml.fetch_alpha_checks(session, alpha_id, max_wait_seconds=max_wait)
    _validate_submission_identity({"id": live.get("alpha_id")}, alpha_id)
    return _submission_checks(live)


def _submission_conflict(root, alpha_id):
    import workspace_db

    return workspace_db.find_run_id_for_alpha(
        alpha_id, states=("AUTO_SUBMITTING",), research_dir=root
    )


def submit_workflow(session, args, shelf_entry=None):
    """Check one alpha, submit once after an explicit confirmation, and reconcile local facts."""
    max_wait = getattr(args, "max_wait", None)
    max_wait = 180 if max_wait is None else max_wait
    yes = bool(getattr(args, "yes", False))
    forced = bool(getattr(args, "force", False))
    confirm_unverified_prod = bool(getattr(args, "confirm_unverified_prod", False))
    if confirm_unverified_prod and not (yes and forced):
        raise CliError("USAGE", "--confirm-unverified-prod requires --yes --force",
                       "review the live checks before explicitly confirming an unverified submission")
    alpha_id = args.alpha_id
    path = _submission_path(alpha_id)
    now = lambda: datetime.now(UTC).isoformat()

    def run():
        prior, error = cache_store.load_json(path)
        if (error and error != "missing") or (prior is not None and not isinstance(prior, dict)):
            raise CliError("INVALID_INPUT", "submission journal is unreadable",
                           f"inspect or recover {path} before retrying")
        prior = prior or {}
        current = ml.fetch_alpha_metrics(session, alpha_id)
        _validate_submission_identity(current, alpha_id)
        status = current.get("status")
        if not isinstance(status, str) or not status.strip():
            raise CliError("SERVICE_ERROR", "platform Alpha read-back is missing its status",
                           f"re-run `alpha get {alpha_id}` when BRAIN can verify the status")
        selection_id = prior.get("selection_id")
        result = {"alpha_id": alpha_id, "status": status, "submitted": False,
                  "post_attempted": False, "dry_run": not yes, "reconciled": False}
        checks = prior.get("precheck") or {}
        journal = dict(prior)
        active = _confirmed(current)
        prior_state = prior.get("state")
        pending = prior_state in {"INTENT", "ACCEPTED", "UNCERTAIN", "UNKNOWN"}
        if (active or pending or prior_state == "CONFIRMED") and prior.get("unverified_checks"):
            result["unverified_checks"] = prior["unverified_checks"]
        if active:
            result.update(already_active=True, reason="already ACTIVE")
            if not yes:
                checks = _read_submission_checks(session, alpha_id, max_wait)
        else:
            legacy_run = _submission_conflict(research_paths.research_dir(), alpha_id)
            if not pending and not legacy_run and prior_state != "CONFIRMED":
                _reject_quick_simulation(args, current)
                _candidate_role(args, shelf_entry)
                if shelf_entry and shelf_entry.get("state") in {"dropped", "consumed"}:
                    raise CliError("INVALID_INPUT", "candidate is no longer on the shelf",
                                   "inspect shelf status before attempting a new submission")
                if getattr(args, "seeds", None) or shelf_entry is not None:
                    from .buffer_cmd import submission_seed
                    submission_seed(args, current)
                selection_id = _selection_id(args) or selection_id
            checks = _read_submission_checks(session, alpha_id, max_wait)
            result.update(checks)

            if prior_state == "CONFIRMED" or legacy_run:
                result.update(submission="UNCERTAIN", run_id=legacy_run,
                              reason="previous submission exists but the current platform status is not ACTIVE")
                return result
            if pending:
                if prior_state == "INTENT" and prior.get("post_phase") == "PREPARING":
                    result.update(submission="NOT_SENT" if yes else "INTENT",
                                  reason="the previous preparation stopped before the POST boundary")
                    if yes:
                        cache_store.write_json_atomic(path, {**prior, "state": "NOT_SENT", "result": result})
                        result["reconciled"] = True
                    return result
                old_retry = (prior.get("recovery") or {}).get("retry_at")
                recovery = {"state": "pending", "retry_at": old_retry}
                if not isinstance(old_retry, (int, float)) or old_retry <= datetime.now(UTC).timestamp():
                    try:
                        recovery = ml.read_alpha_submission_status(session, alpha_id, max_wait_seconds=max_wait)
                    except (ml.BrainError, requests.RequestException) as exc:
                        recovery = {"state": "unknown", "error": str(exc)}
                rejected = recovery.get("state") == "rejected"
                result.update(submission="REJECTED" if rejected else prior_state,
                              submission_recovery=recovery, reconciled=bool(yes and rejected),
                              reason="the earlier POST must be reconciled before another submission")
                if rejected:
                    result["failed_checks"] = recovery.get("failed_checks")
                if yes:
                    cache_store.write_json_atomic(path, {**prior, "state": result["submission"],
                                                         "recovery": recovery, "result": result})
                return result
            if not yes or (not forced and (not checks["checks_complete"] or checks["blocking"])):
                result.update(submission="NOT_SENT",
                              reason="live submission checks are incomplete or blocking" if checks["blocking"]
                              else "confirmation required: rerun with --yes")
                return result
            if forced and (not checks["checks_complete"] or checks["blocking"]):
                result["forced"] = True
                result["forced_blocking"] = list(checks["blocking"])
                result["forced_checks_complete"] = checks["checks_complete"]
                prod = checks["submission_checks"]["PROD_CORRELATION"]
                verdict = str(prod.get("result") or "").strip().upper()
                if verdict not in {"PASS", "FAIL", "WARNING"}:
                    result["unverified_checks"] = {"PROD_CORRELATION": verdict or "PENDING"}
                    if not confirm_unverified_prod:
                        result.update(submission="NOT_SENT", confirmation_required="unverified_prod",
                                      reason="production correlation is unverified and requires a separate confirmation")
                        return result

            journal = {"alpha_id": alpha_id, "state": "INTENT", "post_phase": "PREPARING",
                       "started_at": now(), "selection_id": selection_id, "precheck": checks}
            if "unverified_checks" in result:
                journal["unverified_checks"] = result["unverified_checks"]
            cache_store.write_json_atomic(path, journal)

            def submission_event(event):
                if event.get("event") == "submit_posting":
                    started = {"post_phase": "STARTED", "post_started_at": now()}
                    cache_store.write_json_atomic(path, {**journal, **started})
                    journal.update(started)
                    result["post_attempted"] = True
                elif event.get("event") == "submit_sent":
                    journal["post_response"] = event
                    cache_store.write_json_atomic(path, journal)

            try:
                response = ml.submit_alpha(session, alpha_id, confirm=True,
                                            max_wait_seconds=max_wait, on_event=submission_event)
                result["submit_response"] = response
                for key in ("submission", "status_code", "reason"):
                    if key in response:
                        result[key] = response[key]
                result["post_attempted"] |= bool(response.get("post_attempted"))
            except ml.SubmissionDisabled:
                cache_store.write_json_atomic(path, {**journal, "state": "NOT_SENT"})
                raise
            except Exception as exc:
                result.update(submission="UNKNOWN" if result["post_attempted"] else "NOT_SENT", error=str(exc))
            try:
                refreshed = ml.fetch_alpha_metrics(session, alpha_id)
                _validate_submission_identity(refreshed, alpha_id)
                current = refreshed
            except (ml.BrainError, CliError, requests.RequestException) as exc:
                result["readback_error"] = str(exc)
            result["status"] = current.get("status")
            if not _confirmed(current):
                state = result.get("submission")
                if state not in {"REJECTED", "NOT_SENT", "ACCEPTED", "UNCERTAIN", "UNKNOWN"}:
                    state = "UNCERTAIN" if result["post_attempted"] else "NOT_SENT"
                result.update(submission=state, reason=result.get("reason") or "platform read-back is not ACTIVE")
                cache_store.write_json_atomic(path, {**journal, "state": state, "result": result})
                return result

        result.update(submitted=True, submission="CONFIRMED", status="ACTIVE", selection_id=selection_id,
                      confirmation_evidence="platform_readback",
                      date_submitted=current.get("dateSubmitted"))
        if not checks:
            checks = _submission_checks({"checks": ml._extract_checks(current)})
        result.update(checks)
        if not yes:
            return result
        journal.update(alpha_id=alpha_id, state="CONFIRMED", platform=current, selection_id=selection_id,
                       precheck=checks, result=dict(result))
        try:
            cache_store.write_json_atomic(path, journal)
        except (OSError, cache_store.CacheError) as exc:
            result["journal_error"] = str(exc)
        result["reconciliation"] = _reconcile_submission(
            session, args, current, selection_id, checks=checks["checks"],
            unverified_checks=result.get("unverified_checks"))
        result["repair_actions"] = ["repair " + name for name, value in result["reconciliation"].items()
                                    if not value.get("complete")]
        if result.get("journal_error"):
            result["repair_actions"].append("repair submission journal")
        result["reconciled"] = not result["repair_actions"]
        try:
            cache_store.write_json_atomic(path, {**journal, "result": result})
        except (OSError, cache_store.CacheError) as exc:
            result.update(journal_error=str(exc), reconciled=False)
            if "repair submission journal" not in result["repair_actions"]:
                result["repair_actions"].append("repair submission journal")
        return result

    if not yes:
        return run()
    with cache_store.file_lock(str(path) + ".lock", timeout=max(30, max_wait + 30)):
        return run()


def _alpha_list_page(session, args):
    """Merge both hidden scopes before applying the requested global offset.

    BRAIN's hidden=true is a selector, not an include-hidden flag. Each sorted
    source contributes its prefix, including earlier pages when offset is nonzero;
    otherwise a globally earlier hidden record would shift every later page.
    """
    limit, offset = min(args.limit, 100), args.offset
    if limit < 1 or offset < 0:
        raise CliError("USAGE", "--limit must be positive and --offset non-negative",
                       "pass --limit >= 1 and --offset >= 0")
    filters = dict(
        order=args.order, status=args.status, region=args.region,
        universe=args.universe, min_sharpe=args.min_sharpe,
        min_fitness=args.min_fitness, search=args.search,
        delay=getattr(args, "delay", None),
        instrument_type=getattr(args, "instrument_type", None),
        category=getattr(args, "category", None),
        color=getattr(args, "color", None),
        tag=getattr(args, "tag", None),
        max_turnover=getattr(args, "max_turnover", None),
        date_created_from=getattr(args, "since", None),
        alpha_type_not="" if args.all else "SUPER",
    )
    scope = {"hidden": [False, True] if args.all else [False],
             "alpha_type_not": None if args.all else "SUPER",
             "status": args.status, "order": args.order,
             "complete_listing": False}
    c_state = consultant_scope.ensure_consultant_state(session)
    include_non_cons = bool(getattr(args, "include_non_consultant", False))
    filter_cons = bool(c_state.get("is_consultant") and not include_non_cons)
    if not args.all and not filter_cons:
        return ml.list_alphas(session, limit=limit, offset=offset,
                              hidden=False, **filters), scope
    if not args.all and filter_cons:
        # Only ACTIVE/SUBMITTED rows can be pre-Consultant Challenge alphas; fetch extra prefix if needed.
        raw_page = ml.list_alphas(session, limit=min(100, limit + offset + 40) if str(args.status or "").upper() in {"ACTIVE", "SUBMITTED", ""} else limit,
                                  offset=0 if str(args.status or "").upper() in {"ACTIVE", "SUBMITTED", ""} else offset,
                                  hidden=False, **filters)
        if str(args.status or "").upper() in {"ACTIVE", "SUBMITTED", ""}:
            filtered = [
                row for row in raw_page
                if str(row.get("status") or "").upper() not in {"ACTIVE", "SUBMITTED"}
                or not consultant_scope.is_non_consultant_alpha(row, consultant_state=c_state)
            ]
            scope["consultant_filtered"] = True
            return filtered[offset:offset + limit], scope
        return raw_page, scope

    order = args.order or ""
    field = order.lstrip("-")
    if not field or not all(part.isidentifier() for part in field.split(".")):
        raise CliError("USAGE", "--all requires one sortable --order field",
                       "use e.g. -is.sharpe, is.fitness, or -dateCreated")
    prefix = offset + limit
    records, counts = {}, {}
    for hidden in (False, True):
        fetched = 0
        while fetched < prefix:
            page_size = min(100, prefix - fetched)
            page = ml.list_alphas(session, limit=page_size, offset=fetched,
                                  hidden=hidden, **filters)
            for row in page:
                alpha_id = row.get("id")
                if not isinstance(alpha_id, str) or not alpha_id:
                    raise ml.ServiceError("alpha listing returned a record without an id")
                records.setdefault(alpha_id, row)
            fetched += len(page)
            if len(page) < page_size:
                break
        counts["hidden" if hidden else "visible"] = fetched

    def value(row):
        result = row
        for part in field.split("."):
            result = result.get(part) if isinstance(result, dict) else None
        return result

    # Preserve each API prefix's tie order, visible before hidden. Sorting tied
    # records by id here could pull an unfetched later record ahead of the prefix.
    # Absent sort values are always last.
    ordered = list(records.values())
    present = [row for row in ordered if value(row) is not None]
    try:
        present.sort(key=value, reverse=order.startswith("-"))
    except TypeError as exc:
        raise ml.ServiceError("alpha listing returned incomparable sort values") from exc
    ordered = present + [row for row in ordered if value(row) is None]
    if filter_cons:
        ordered = [
            row for row in ordered
            if str(row.get("status") or "").upper() not in {"ACTIVE", "SUBMITTED"}
            or not consultant_scope.is_non_consultant_alpha(row, consultant_state=c_state)
        ]
        scope["consultant_filtered"] = True
    scope["source_prefix_counts"] = counts
    scope["pagination"] = "global offset after sorted visible/hidden union; prefixes only"
    return ordered[offset:offset + limit], scope


def cmd_alpha_list(args, _sink):
    """List platform alphas matching filters such as status, region, universe or minimum Sharpe."""
    alphas, scope = with_session(args, lambda s: _alpha_list_page(s, args))
    compact = []
    for alpha in alphas:
        in_sample = alpha.get("is") or {}
        settings = alpha.get("settings") or {}
        code, description, operator_count = ml.regular_expression(alpha)
        compact.append({
            "alpha_id": alpha.get("id"),
            "expression": code,
            "expression_description": description,
            "operator_count": operator_count,
            "language": ml.alpha_language(alpha),
            "sharpe": in_sample.get("sharpe"),
            "fitness": in_sample.get("fitness"),
            "turnover": in_sample.get("turnover"),
            "region": settings.get("region"),
            "universe": settings.get("universe"),
            "delay": settings.get("delay"),
            "neutralization": settings.get("neutralization"),
            "category": alpha.get("category"),
            "color": alpha.get("color"),
            "status": alpha.get("status"),
            "grade": alpha.get("grade"),
            "date_created": alpha.get("dateCreated"),
        })
    document = {"count": len(compact), "offset": args.offset, "alphas": compact,
                "scope": scope}

    return document


def cmd_alpha_explain(args, _sink):
    """Explain one alpha: what each leg computes, and what the evidence says.

    Three layers, kept apart on purpose, because mixing them is how a description
    starts to sound like a justification:

    * **construction** -- what the expression does, leg by leg, in words. Read off the
      tree, so it cannot drift from the formula.
    * **evidence** -- the metrics, where the Fitness comes from arithmetically, the
      measured ablations if any were run, and the local correlation with the book.
    * **risk** -- whether the family is on the closed list, and what the leg weights do
      *not* tell you (a weight is a multiplier, not a contribution).
    """
    import alpha_unit as au

    registry_path = getattr(args, "registry", None)
    used_index = False
    target = None
    ablation_entries = []
    book_entries = []
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                used_index = True
                target = index.resolve_reference(args.alpha_id)
                if target is not None:
                    ablation_entries = index.ablation_entries_for(args.alpha_id)
                    if not args.no_corr:
                        book_entries = index.entries_by_status(("ACTIVE",))
    except (sqlite3.Error, OSError):
        used_index = False
    if not used_index:
        entries = alpha_registry.load_entries(registry_path)
        target = alpha_registry.resolve(entries, args.alpha_id)
        ablation_entries = entries
        book_entries = entries
    if target is None:
        raise CliError("NOT_FOUND", f"no ledger entry for {args.alpha_id}",
                       "run `alpha list` or `alpha get` to find the id")

    language = alpha_registry.entry_language(target)
    if ml.is_python_language(language):
        explanation = {"available": False, "reason": "FastExpr leg analysis is unavailable for Python source"}
    else:
        point = au.split(target.get("expression") or "", datasets=au.load_field_datasets())
        if point is None:
            raise CliError("INVALID_INPUT", f"{args.alpha_id} does not parse",
                           "the ledger row may be damaged; `alpha get` shows the raw text")
        explanation = au.explain(point)
    metrics = target.get("metrics") or {}
    settings = target.get("settings") or {}

    # The arithmetic that decides whether the score is earned or borrowed.
    sharpe, turnover = metrics.get("sharpe"), metrics.get("turnover")
    returns, fitness = metrics.get("returns"), metrics.get("fitness")
    denominator = None
    if isinstance(turnover, (int, float)):
        denominator = max(turnover, stats.FITNESS_TURNOVER_FLOOR)
    implied = None
    if isinstance(sharpe, (int, float)) and isinstance(returns, (int, float)) and denominator:
        implied = round(stats.platform_fitness(sharpe, returns, turnover), 3)

    ablations = []
    for entry in ablation_entries:
        idea = entry.get("idea") or ""
        if idea.endswith(f" of {args.alpha_id}") or idea.endswith(f"of {args.alpha_id}"):
            m = entry.get("metrics") or {}
            ablations.append({"label": idea.split(":")[-1].split(" of ")[0].strip(),
                              "alpha_id": entry.get("alpha_id"),
                              "sharpe": m.get("sharpe"), "fitness": m.get("fitness")})

    gate = None if args.no_corr else _local_book_gate(args.alpha_id, book_entries)

    document = {
        "alpha_id": args.alpha_id,
        "status": target.get("status"),
        "family": target.get("family"),
        "language": language,
        "settings": {k: settings.get(k) for k in
                     ("universe", "neutralization", "decay", "truncation", "delay")},
        "construction": explanation,
        "metrics": {k: metrics.get(k) for k in
                    ("sharpe", "fitness", "turnover", "returns", "drawdown")},
        "fitness_arithmetic": {
            "formula": f"sharpe * sqrt(abs(returns) / max(turnover, {stats.FITNESS_TURNOVER_FLOOR}))",
            "denominator_used": denominator,
            "below_turnover_floor": bool(isinstance(turnover, (int, float))
                                         and turnover < stats.FITNESS_TURNOVER_FLOOR),
            "implied_fitness": implied,
            # The gap is the integrity check this block exists for: a row whose
            # stored Fitness cannot be rebuilt from its own Sharpe/returns/turnover
            # is stale or damaged, and every ranking built on it inherits that.
            "reported_fitness": fitness,
            "gap": (round(fitness - implied, 3)
                    if isinstance(fitness, (int, float)) and implied is not None
                    else None),
        },
        "ablations_measured": ablations,
        "book_correlation": gate,
        "closed_family": _closed_reason(target.get("family")),
        "caveat": "a leg weight is a multiplier, not a contribution; which leg carries "
                  "the alpha is only known if an ablation was run",
    }

    return document


def _local_book_gate(alpha_id, entries):
    """Daily-correlation of one alpha against the book, computed from cached PnL.

    Local correlations screen candidates; the platform makes the submission decision.
    Values near the gate require the platform's own check.
    """
    c_state = consultant_scope.load_consultant_state()
    book = sorted({e["alpha_id"] for e in entries if e.get("alpha_id")
                   and (e.get("status") or "").upper() == "ACTIVE"
                   and not consultant_scope.is_non_consultant_alpha(e, consultant_state=c_state)} - {alpha_id})
    peers = pnl_snapshot.load_series_map(Path(research_paths.ensure_dir()) / "pnl", [alpha_id, *book])
    target = peers.pop(alpha_id, None)
    if not target:
        return {"available": False, "reason": "no cached PnL for this alpha"}
    scores = correlation.max_against(target, peers)
    best = scores["max"]
    if best is None:
        return {"available": False, "reason": "no overlapping book PnL"}
    unmeasured = len(book) - len(scores["all"])
    verdict = "verify on the platform (>= 0.67)" if abs(best["r"]) >= 0.67 else "clear"
    if unmeasured and verdict == "clear":
        verdict = "unknown"
    return {"available": True, "max": round(best["r"], 4), "peer": best["with"],
            "peers": len(scores["all"]), "missing_pnl": len(book) - len(peers),
            "unmeasured": unmeasured, "verdict": verdict, "method": "daily Pearson on cached PnL"}


def _closed_reason(family):
    try:
        import closed_families
        reason = closed_families.reason(family) if family else None
    except Exception:  # noqa: BLE001 - an explain must work without the file
        return None
    return reason


def cmd_alpha_self_corr(args, _sink):
    """Report the platform's self-correlation and the substitute route's bar."""
    receipts = []

    def on_event(event):
        receipts.append(event)
        if _sink:
            _sink(event)

    payload = with_session(args, lambda s: ml.fetch_self_correlation(
        s, args.alpha_id, max_wait_seconds=args.max_wait, on_event=on_event))
    verdict = ml.self_correlation_verdict(payload, limit=args.limit,
                                          sharpe_margin=args.sharpe_margin)
    current = with_session(args, lambda s: ml.fetch_alpha_metrics(s, args.alpha_id))
    sharpe = (current.get("is") or {}).get("sharpe")
    needed = verdict.get("sharpe_needed")
    qualifies = None
    if verdict["blocked"] and needed is not None and isinstance(sharpe, (int, float)):
        qualifies = sharpe >= needed
    data = {
        "alpha_id": args.alpha_id,
        "sharpe": sharpe,
        "max_correlation": payload.get("max"),
        "limit": args.limit,
        "sharpe_margin": args.sharpe_margin,
        "sharpe_needed": needed,
        "qualifies_via_sharpe": qualifies,
        "verdict": ("clear" if not verdict["blocked"]
                    else ("sharpe route" if qualifies else "blocked")),
        "counterparts": verdict["counterparts"],
        "attempts": receipts,
    }

    return data


def _record_prod_anchor_best_effort(alpha_id, capture, *, region=None, note=None):
    """Persist a live PROD correlation capture into prod-anchors.json without failing the caller."""
    try:
        from . import crowd_proxy

        rdir = Path(research_paths.ensure_dir())
        if not region:
            meta = crowd_proxy._read_registry_meta(rdir, {alpha_id})
            region = (meta.get(alpha_id) or {}).get("region")
        return crowd_proxy.record_prod_capture(
            alpha_id,
            capture,
            region=region,
            note=note,
            research_dir=rdir,
        ) is not None
    except Exception:
        return False


def _event_adapter(sink, default_kind="event"):
    """Adapt single-dict ``on_event(event)`` callbacks to ``sink(kind, payload)``."""
    if not callable(sink):
        return None

    def emit(event):
        if isinstance(event, dict):
            sink(event.get("event") or default_kind, event)
        else:
            sink(default_kind, {"detail": event})

    return emit


def cmd_alpha_prod_corr(args, _sink):
    """Fetch production correlation detail and optionally save a promote-compatible archive."""
    protect_output(args)
    max_wait = getattr(args, "max_wait", 60.0)
    if max_wait is not None and (not math.isfinite(max_wait) or max_wait < 0):
        raise CliError("USAGE", "--max-wait must be finite and non-negative",
                       "pass a finite number of seconds >= 0, or omit the flag for the default")
    on_event = _event_adapter(_sink, "correlation")
    try:
        capture = with_session(
            args,
            lambda s: ml.fetch_prod_correlation(
                s, args.alpha_id, max_wait_seconds=max_wait, on_event=on_event
            ),
        )
    except (ml.CorrelationPending, ml.CorrelationComputationError, ml.RateLimited) as exc:
        raise CliError(exc.code, str(exc), exc.hint, details={
            "alpha_id": args.alpha_id,
            "retry_after_seconds": getattr(exc, "retry_after", None),
            **getattr(exc, "details", {}),
        }) from exc
    bins = []
    for row in capture.get("records") or []:
        if (isinstance(row, (list, tuple)) and len(row) == 3
                and _correlation_number(row[0]) and _correlation_number(row[1])
                and type(row[2]) is int and row[2] >= 0):
            bins.append({"lower": row[0], "upper": row[1], "count": row[2]})
    count_above = (
        sum(item["count"] for item in bins if item["lower"] >= args.limit)
        if bins and _correlation_number(args.limit)
        else None
    )
    archive_path = None
    if getattr(args, "save_archive", None):
        target = Path(args.save_archive).expanduser().resolve()
        archive = ml.build_prod_correlation_archive(args.alpha_id, capture)
        cache_store.write_json_atomic(target, archive)
        archive_path = str(target)
    anchor_recorded = _record_prod_anchor_best_effort(args.alpha_id, capture)
    research_paths.log_view("alpha prod-corr", "validation", [args.alpha_id])
    return {
        "alpha_id": args.alpha_id,
        "source": capture["source"],
        "captured_at": capture["captured_at"],
        "max_correlation": capture.get("max"),
        "min_correlation": capture.get("min"),
        "limit": args.limit,
        "bins": bins,
        "records": capture.get("records") or [],
        "count_in_bins_at_or_above_limit": count_above,
        "archive_path": archive_path,
        "anchor_recorded": anchor_recorded,
    }


def cmd_alpha_pp_corr(args, _sink):
    """Fetch Power Pool correlation detail and evaluate the strict < 0.5 ceiling."""
    max_wait = getattr(args, "max_wait", 60.0)
    if max_wait is not None and (not math.isfinite(max_wait) or max_wait < 0):
        raise CliError("USAGE", "--max-wait must be finite and non-negative",
                       "pass a finite number of seconds >= 0, or omit the flag for the default")
    on_event = _event_adapter(_sink, "correlation")
    capture = with_session(
        args,
        lambda s: ml.fetch_power_pool_correlation(
            s, args.alpha_id, max_wait_seconds=max_wait, on_event=on_event
        ),
    )
    verdict = ml.power_pool_correlation_verdict(capture, limit=args.limit)
    research_paths.log_view("alpha pp-corr", "validation", [args.alpha_id])
    return {
        "alpha_id": args.alpha_id,
        "source": capture["source"],
        "captured_at": capture["captured_at"],
        "max_correlation": capture.get("max"),
        "min_correlation": capture.get("min"),
        "limit": args.limit,
        "verdict": "blocked" if verdict["blocked"] else ("clear" if verdict["known"] else "unknown"),
        "blocked": verdict["blocked"],
        "known": verdict["known"],
        "reason": verdict["reason"],
        "counterparts": verdict["counterparts"],
        "bins_at_or_above_limit": verdict["bins_at_or_above_limit"],
    }


def cmd_alpha_readiness(args, _sink):
    """One-shot submission readiness check, Power Pool gate evaluation and description builder."""
    import fastexpr_ast
    from . import capabilities, description, pp_budget, rules_snapshot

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

    check_event = _event_adapter(_sink, "check")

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

    payload, live, field_datasets, draft, applied = with_session(args, work)
    code, current_desc, operator_count = ml.regular_expression(payload)
    language = ml.alpha_language(payload)
    settings = payload.get("settings") or {}
    checked = _check_result(args.alpha_id, live)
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


def cmd_alpha_describe(args, _sink):
    """Write an alpha's metadata and verify it stuck."""
    if args.description is not None:
        from . import description
        review = description.check(args.description)
        if not review["required_ok"]:
            raise CliError(
                "INVALID_INPUT",
                "description does not follow the official Power Pool template: "
                + "; ".join(review["template_errors"] or review["errors"]),
                "use the exact Idea: / Rationale for data used: / Rationale for operators used: "
                "headings, each followed by a '- ' bullet list",
                details={"description_review": review},
            )
    tags = parse_tags(args.tags)
    color_arg = getattr(args, "color", None)
    color = ml._UNSET if color_arg is None else (None if color_arg.upper() == "NONE" else color_arg.upper())
    hidden = True if getattr(args, "hide", False) else (False if getattr(args, "unhide", False) else None)
    selection_description = getattr(args, "selection_description", None)
    combo_description = getattr(args, "combo_description", None)
    os_arg = getattr(args, "osmosis_points", None)
    if os_arg is None:
        osmosis_points = ml._UNSET
    elif str(os_arg).strip().upper() in ("NONE", "NULL", "CLEAR"):
        osmosis_points = None
    else:
        try:
            osmosis_points = int(str(os_arg).strip())
        except ValueError as exc:
            raise CliError("INVALID_INPUT", f"invalid --osmosis-points: {os_arg!r}",
                           "pass a positive integer or NONE/NULL to clear") from exc
        if osmosis_points <= 0:
            raise CliError("INVALID_INPUT", f"--osmosis-points must be > 0 or NONE/NULL, got {osmosis_points}",
                           "use NONE/NULL to clear points (BRAIN rejects 0 with HTTP 400)")
    if (args.name is None and args.category is None and not tags
            and args.description is None and selection_description is None
            and combo_description is None and color is ml._UNSET and hidden is None
            and osmosis_points is ml._UNSET):
        raise CliError("USAGE", "nothing to set",
                       "pass --name, --category, --tags, --description, --selection-description, "
                       "--combo-description, --color, --hide, --unhide or --osmosis-points")

    def work(session):
        extra = {}
        if selection_description is not None:
            extra["selection_description"] = selection_description
        if combo_description is not None:
            extra["combo_description"] = combo_description
        if osmosis_points is not ml._UNSET:
            extra["osmosis_points"] = osmosis_points
        return ml.set_alpha_metadata(session, args.alpha_id, name=args.name,
                                     category=args.category,
                                     tags=tags if tags else None,
                                     description=args.description,
                                     color=color,
                                     hidden=hidden,
                                     **extra)

    current = with_session(args, work)
    data = {
        "alpha_id": current.get("id"),
        "name": current.get("name"),
        "category": current.get("category"),
        "tags": current.get("tags"),
        "color": current.get("color"),
        "hidden": current.get("hidden"),
        "osmosisPoints": current.get("osmosisPoints"),
        "verified": True,
        "description": (current.get("regular") or {}).get("description"),
        "note": "name, category, tags, color, hidden and osmosisPoints are top-level; description is nested under `regular` (or `selection`/`combo` for SuperAlphas)",
    }
    if current.get("selection") is not None or selection_description is not None:
        data["selection_description"] = (current.get("selection") or {}).get("description")
    if current.get("combo") is not None or combo_description is not None:
        data["combo_description"] = (current.get("combo") or {}).get("description")
    changed = {
        key: value
        for key, value in {
            "name": args.name,
            "category": args.category,
            "tags": tags,
            "description": args.description,
            "selection_description": selection_description,
            "combo_description": combo_description,
            "hidden": hidden,
        }.items()
        if value is not None
    }
    if osmosis_points is not ml._UNSET:
        changed["osmosisPoints"] = osmosis_points
    record = {"at": datetime.now(UTC).isoformat(), "alpha_id": args.alpha_id,
              "changed": changed,
              "source": "alpha describe"}
    log_path, _ = _append_metadata_record(research_paths.research_dir(), record)
    data["metadata_log"] = str(log_path)
    return data


def _rank_peers(scored):
    """Order peers by absolute correlation, largest first.

    The platform's limit is on ``|r|``: a candidate that mirrors an existing alpha
    has a large negative correlation and is blocked exactly as hard as a positive
    one. Sorting on the signed value put such a peer last and reported the
    runner-up as the counterpart.
    """
    return sorted(scored, key=lambda item: -abs(item.get("correlation") or 0.0))


def _independence_state(flagged, skipped, measured):
    """Three states, because "no measured pair cleared the line" is not independence.

    A pair whose overlap is too short lands in ``skipped``. Treating that as a pass
    is absence of evidence read as evidence of absence, and the unmeasurable pair is
    the one most likely to be a duplicate.
    """
    if flagged:
        return "dependent"
    if skipped or not measured:
        return "unknown"
    return "independent"


def _verdict_with_gaps(verdict, gaps):
    """A gap can only hide a block, never a clear.

    ``clear`` means every peer was measured and none came close. When a peer's
    PnL is missing, too short, or flat, that statement is not supported: the
    pair nobody could measure is the likeliest duplicate, so ``clear`` degrades
    to ``unknown`` instead of surviving on the pairs that did work.

    ``blocked`` and ``borderline`` already mean do not submit, and a missing
    measurement can only add a reason, never remove one, so they stand.

    Returns ``(verdict, note)``; the note names the gaps whenever there are any,
    including when the verdict was already ``unknown`` because nothing at all
    could be measured - that case is a gap too, and the least informative one.
    """
    if not gaps:
        return verdict, None
    counts = {}
    for gap in gaps:
        counts[gap["reason"]] = counts.get(gap["reason"], 0) + 1
    gap_summary = ", ".join(f"{reason} {count}" for reason, count in sorted(counts.items()))
    note = f"{len(gaps)} peer(s) could not be measured ({gap_summary})"
    if verdict == "clear":
        return "unknown", (note + "; an unmeasured pair is the one most likely to be a "
                                   "duplicate, so `clear` is not claimed")
    return verdict, note


def _list_alphas_paginated(session, *, limit, status, alpha_type_not=""):
    """Fetch up to *limit* alphas across BRAIN's 100-row page cap without extra calls on small books."""
    target = max(1, int(limit))
    if target <= 100:
        return ml.list_alphas(session, limit=target, status=status, alpha_type_not=alpha_type_not)
    rows = []
    offset = 0
    while len(rows) < target:
        page_limit = min(100, target - len(rows))
        kwargs = {"limit": page_limit, "status": status, "alpha_type_not": alpha_type_not}
        if offset:
            kwargs["offset"] = offset
        page = ml.list_alphas(session, **kwargs) or []
        rows.extend(page)
        if len(page) < page_limit:
            break
        offset += len(page)
    return rows[:target]


def cmd_alpha_self_check(args, sink):
    """Reproduce the platform's self-correlation check locally, and better.

    Three measured facts shape this command.

    Daily Pearson is the decision measure; weekly and monthly aggregates remain
    diagnostics because aggregation changes the comparison.

    The platform compares against a periodically refreshed snapshot of the book.
    A local check using only ACTIVE alphas can miss in-flight submissions, so recent
    submissions, including ones not submitted yet, are included by default.

    A published platform value is historical. ``--as-of`` restricts peers to the book
    at that timestamp; peers submitted later can otherwise change the comparison.

    Every peer that yields no number is named with a reason - no PnL, too little overlap,
    or an undefined Pearson because one series is flat. A flat series is the sharp case:
    ``round(None, 4)`` used to be a TypeError, and the tempting fix, dropping the pair,
    would read as a measured zero. ``_verdict_with_gaps`` says why a gap downgrades
    ``clear`` to ``unknown`` and leaves ``blocked`` alone.
    """
    def parse(moment):
        if not moment:
            return None
        try:
            parsed = datetime.fromisoformat(str(moment))
        except ValueError:
            return None
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)

    cutoff = parse(args.as_of) if args.as_of else None
    if args.as_of and cutoff is None:
        raise CliError("INVALID_INPUT", f"cannot read --as-of {args.as_of!r}",
                       "use an ISO timestamp such as 2026-10-23T00:15:00+08:00")
    horizon = (datetime.now(UTC)
               - timedelta(hours=max(0.0, args.include_unsent_hours)))

    pnl_dir = Path(research_paths.ensure_dir()) / "pnl"

    def collect(session):
        c_state = consultant_scope.ensure_consultant_state(session)
        candidate = ml.fetch_daily_pnl(session, args.alpha_id, cache_dir=pnl_dir,
                                       max_age_hours=args.max_age_hours)
        if not candidate:
            raise CliError("NOT_FOUND", f"no daily PnL for {args.alpha_id}",
                           "the alpha must have finished simulating")
        record = ml.fetch_alpha_metrics(session, args.alpha_id)
        peers, excluded = [], []
        seen = set()
        statuses = ["ACTIVE"]
        if args.include_unsent_hours > 0:
            statuses.append("UNSUBMITTED")
        for status in statuses:
            for entry in _list_alphas_paginated(
                session, limit=args.peer_limit, status=status, alpha_type_not=""
            ):
                peer_id = entry.get("id")
                if not peer_id or peer_id == args.alpha_id:
                    continue
                if consultant_scope.is_non_book_container(entry):
                    continue
                if status == "ACTIVE" and consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state):
                    continue
                when = parse(entry.get("dateSubmitted")) or parse(entry.get("dateCreated"))
                if cutoff is not None and when is not None and when > cutoff:
                    excluded.append({"alpha_id": peer_id, "when": entry.get("dateSubmitted")
                                     or entry.get("dateCreated")})
                    continue
                if status == "UNSUBMITTED" and when is not None and when < horizon:
                    continue
                if peer_id in seen:
                    # An alpha submitted minutes ago is ACTIVE and was also created
                    # inside the unsubmitted window, so it arrives twice and would be
                    # counted, correlated and gap-reported twice.
                    continue
                seen.add(peer_id)
                peers.append({"alpha_id": peer_id, "when": when,
                              "status": status})
        peer_ids = [peer["alpha_id"] for peer in peers]
        peer_errors = {}
        loaded = ml.fetch_daily_pnls(
            session, peer_ids, cache_dir=pnl_dir, max_age_hours=args.max_age_hours,
            errors=peer_errors,
        )
        series = {aid: data for aid, data in loaded.items() if data}
        return candidate, record, peers, series, excluded

    candidate, record, peers, series, excluded = with_session(args, collect)

    # Every peer that produced no number is named with a reason. The crash this
    # replaces was `round(None, 4)` on a flat PnL series; the quieter defect was
    # that a peer with no PnL at all was skipped without a word, so the maximum
    # was a maximum over whatever happened to be measurable.
    gaps = []
    usable = []
    for peer in peers:
        if series.get(peer["alpha_id"]):
            usable.append(peer)
        else:
            gaps.append({"alpha_id": peer["alpha_id"], "reason": "no_pnl", "n": 0})

    broadcast = {}
    for frequency in ("d", "w", "m"):
        target = correlation.aggregate(candidate, frequency)
        minimum = args.min_overlap if frequency == "d" else 12
        scored = []
        for peer in usable:
            left, right, _ = correlation.align(
                target, correlation.aggregate(series[peer["alpha_id"]], frequency),
                minimum)
            if len(left) < minimum:
                if frequency == "d":
                    gaps.append({"alpha_id": peer["alpha_id"],
                                 "reason": "short_overlap", "n": len(left)})
                continue
            value = correlation.pearson(left, right)
            if value is None:
                if frequency == "d":
                    gaps.append({"alpha_id": peer["alpha_id"],
                                 "reason": "undefined", "n": len(left)})
                continue
            scored.append({"alpha_id": peer["alpha_id"],
                           "correlation": round(value, 4),
                           "when": peer["when"].isoformat() if peer["when"] else None,
                           "status": peer["status"]})
        scored[:] = _rank_peers(scored)
        broadcast[frequency] = scored

    daily = broadcast["d"]
    best = daily[0] if daily else {"alpha_id": None, "correlation": None}
    # The platform reads a little lower than daily Pearson; the offset is measured, not
    # assumed, and it is what makes `borderline` a useful verdict instead of a shrug.
    verdict, estimate = correlation.classify(best["correlation"], args.threshold,
                                              args.platform_bias)
    verdict, verdict_note = _verdict_with_gaps(verdict, gaps)

    submitted = parse(record.get("dateSubmitted")) or parse(record.get("dateCreated"))
    counterpart_when = parse(best.get("when"))
    newer = bool(submitted and counterpart_when and counterpart_when > submitted)

    local_prod = None
    try:
        from . import local_corr

        reg = (record.get("settings") or {}).get("region") if isinstance(record, dict) else None
        rdir = Path(research_paths.ensure_dir())
        lc = local_corr.score_pnl_local_corr(
            args.alpha_id, candidate, region=reg, research_dir=rdir, pnl_dir=pnl_dir,
        )
        if lc is not None:
            local_prod = lc.get("local_prod")
    except Exception:
        local_prod = None

    return {
        "alpha_id": args.alpha_id,
        "candidate_submitted": record.get("dateSubmitted"),
        "as_of": args.as_of,
        "peers_considered": len(peers),
        "peers_measured": len(daily),
        "peers_unmeasured": gaps,
        "peers_excluded_as_newer": [item["alpha_id"] for item in excluded],
        "threshold": args.threshold,
        "platform_bias": args.platform_bias,
        "max_daily": best["correlation"],
        "estimated_platform": estimate,
        "counterpart": best["alpha_id"],
        "counterpart_submitted": best.get("when"),
        "counterpart_entered_after_candidate": newer,
        "verdict": verdict,
        "verdict_note": verdict_note,
        "frequencies": {name: (items[0]["correlation"] if items else None)
                        for name, items in broadcast.items()},
        "top": daily[:args.top],
        **({"local_prod": local_prod} if local_prod is not None else {}),
        "note": ("the counterpart entered after this alpha, so the platform could not have "
                 "seen it - set --as-of to reproduce the original check"
                 if newer else None),
    }


def cmd_alpha_corr(args, sink):
    """Correlation on daily PnL: the evidence independence claims need.

    Three questions this answers that nothing else in the toolkit could:
    whether a pair is really two bets, whether a candidate matches anything in
    the submitted book, and whether a resemblance survives removing the leg both
    sides share.
    """
    ids = []
    for value in args.alpha_id:
        for part in str(value).replace(",", " ").split():
            if part and part not in ids:
                ids.append(part)
    if len(ids) < 2 and not args.vs_book:
        raise CliError("USAGE", "at least two alpha ids are needed",
                       "pass two or more ids, or one id with --vs-book")

    pnl_dir = Path(research_paths.ensure_dir()) / "pnl"

    def load(session):
        c_state = consultant_scope.ensure_consultant_state(session)
        book_ids = []
        if args.vs_book:
            seen_ids = set(ids)
            for entry in _list_alphas_paginated(
                session, limit=200, status="ACTIVE", alpha_type_not=""
            ):
                if consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state):
                    continue
                book_id = entry.get("id")
                if book_id and book_id not in seen_ids and book_id not in book_ids:
                    book_ids.append(book_id)
        primary_ids = list(dict.fromkeys([*ids, *([args.control] if args.control else [])]))
        loaded = ml.fetch_daily_pnls(
            session, primary_ids, cache_dir=pnl_dir, max_age_hours=args.max_age_hours
        )
        if book_ids:
            book_errors = {}
            loaded_book = ml.fetch_daily_pnls(
                session, book_ids, cache_dir=pnl_dir, max_age_hours=args.max_age_hours,
                errors=book_errors,
            )
            loaded = {**loaded_book, **loaded}
        series = {alpha_id: loaded.get(alpha_id) for alpha_id in ids}
        book = {book_id: loaded.get(book_id) for book_id in book_ids if loaded.get(book_id)}
        control = loaded.get(args.control) if args.control else None
        return series, book, control

    series, book, control = with_session(args, load)

    empty = [name for name, data in series.items() if not data]
    if empty:
        raise CliError(
            "NOT_FOUND",
            f"no daily PnL for {', '.join(sorted(empty))}",
            "the recordset is only populated for alphas that completed a "
            "simulation; check the id with `alpha get`")

    dates = sorted(set.intersection(*(set(v) for v in series.values())))
    matrix = correlation.matrix(series, min_overlap=args.min_overlap)
    high = [p for p in matrix["pairs"] if abs(p["r"]) >= args.threshold]
    # Absence of evidence is not evidence of absence. A pair whose overlap is too
    # short lands in `skipped`, and an earlier version then reported `independent`
    # because no measured pair cleared the threshold -- exactly backwards: the
    # unmeasurable pair is the one most likely to be a duplicate.
    skipped = matrix.get("skipped") or []
    measured = len(matrix["pairs"])
    total_pairs = measured + len(skipped)
    independence = _independence_state(high, skipped, measured)
    data = {
        "ids": ids,
        "window": {
            "start": dates[0] if dates else None,
            "end": dates[-1] if dates else None,
            "shared_days": len(dates),
        },
        "matrix": matrix,
        "flagged": high,
        "threshold": args.threshold,
        "independence": independence,
        "independent": independence == "independent",
        "coverage": {
            "measured_pairs": measured,
            "skipped_pairs": len(skipped),
            "ratio": round(measured / total_pairs, 4) if total_pairs else None,
            "note": ("unmeasurable pairs make independence unknowable"
                     if skipped else None),
        },
    }

    if book:
        data["vs_book"] = {
            "book_size": len(book),
            "per_alpha": correlation.matrix_against_refs(series, book, min_overlap=args.min_overlap),
        }

    if control:
        residuals = {}
        for alpha_id, values in series.items():
            if values:
                residuals[alpha_id] = correlation.residualize(
                    values, control, min_overlap=args.min_overlap)
        residual_matrix = correlation.matrix(residuals,
                                             min_overlap=args.min_overlap)
        data["residual"] = {
            "control": args.control,
            "matrix": residual_matrix,
        }


    return data


def cmd_alpha_book(args, sink):
    """Inspect currently submitted/ACTIVE alphas joined with local ledger mechanisms and families."""
    if getattr(args, "income", False):
        from . import book_state

        return with_session(args, book_state.income_readiness)

    registry_path = (getattr(args, "registry", None)
                     or alpha_registry.default_registry_path())

    def load(session):
        c_state = consultant_scope.ensure_consultant_state(session)
        req_limit = int(getattr(args, "limit", 50))
        fetch_limit = req_limit + 80 if c_state.get("is_consultant") else req_limit
        rows = _list_alphas_paginated(session, limit=fetch_limit, status="ACTIVE", alpha_type_not="")
        if c_state.get("is_consultant") and not bool(getattr(args, "include_non_consultant", False)):
            rows = [r for r in rows if not consultant_scope.is_non_consultant_alpha(r, consultant_state=c_state)]
        return rows[:req_limit]

    alphas = with_session(args, load)

    by_id = None
    by_hash = {}
    alpha_ids = [alpha.get("id") for alpha in alphas if alpha.get("id")]
    try:
        with alpha_registry.indexed_registry(registry_path) as index:
            if index is not None:
                by_id = index.latest_by_alpha_ids(alpha_ids, earliest=True)
                missing_hashes = []
                for alpha in alphas:
                    alpha_id = alpha.get("id")
                    if alpha_id not in by_id:
                        code, _, _ = ml.regular_expression(alpha)
                        if code:
                            language = ml.alpha_language(alpha)
                            missing_hashes.append(alpha_registry.expression_hash(code, language))
                if missing_hashes:
                    by_hash = index.latest_by_expression_hashes(missing_hashes, earliest=True)
    except (sqlite3.Error, OSError):
        by_id = None

    if by_id is None:
        entries = alpha_registry.load_entries(registry_path)
        by_id = {}
        by_hash = {}
        for entry in entries:
            alpha_id = entry.get("alpha_id")
            if alpha_id:
                by_id.setdefault(alpha_id, entry)
            digest = alpha_registry.entry_expression_hash(entry)
            if digest:
                by_hash.setdefault(digest, entry)

    items = []
    unknown = []
    mechanism_counts = {}
    family_counts = {}
    unclassified = 0
    for alpha in alphas:
        alpha_id = alpha.get("id")
        metrics = alpha.get("is") or {}
        code, _, _ = ml.regular_expression(alpha)
        language = ml.alpha_language(alpha)
        entry = by_id.get(alpha_id)
        if entry is None and code:
            entry = by_hash.get(alpha_registry.expression_hash(code, language))
        mechanism = (entry or {}).get("mechanism")
        family = (entry or {}).get("family")
        if not mechanism:
            unknown.append(alpha_id)
            mechanism = None
        else:
            mechanism_counts[mechanism] = mechanism_counts.get(mechanism, 0) + 1
        if family:
            family_counts[family] = family_counts.get(family, 0) + 1
        else:
            unclassified += 1
        items.append({
            "alpha_id": alpha_id,
            "status": alpha.get("status"),
            "sharpe": metrics.get("sharpe"),
            "fitness": metrics.get("fitness"),
            "turnover": metrics.get("turnover"),
            "mechanism": mechanism,
            "family": family,
            "idea": (entry or {}).get("idea"),
            "expression": code,
            "language": language,
        })

    document = {
        "registry": registry_path,
        "book_size": len(items),
        "mechanism_count": len(mechanism_counts),
        "mechanism_counts": mechanism_counts,
        "family_count": len(family_counts),
        "family_counts": family_counts,
        "unclassified_family": unclassified,
        "unlabelled": unknown,
        "alphas": items,
    }

    candidate_id = getattr(args, "check", None)
    if candidate_id:
        checks = with_session(args, lambda s: ml.fetch_alpha_checks(
            s, candidate_id,
            max_wait_seconds=getattr(args, "max_wait", 180) or 180))
        self_correlation = checks.get("self_correlation") or {}
        document["candidate"] = {
            "alpha_id": candidate_id,
            "self_correlation": self_correlation,
            "clear": (self_correlation.get("value") is not None
                      and self_correlation.get("limit") is not None
                      and self_correlation["value"] <= self_correlation["limit"]),
        }


    return document


def _audit_alpha_payload(alpha):
    """Summarize one fetched alpha snapshot without touching correlation endpoints."""
    alpha_id = alpha.get("id") or alpha.get("alpha_id")
    is_block = alpha.get("is") or {}
    raw_metrics = alpha.get("metrics") or is_block
    settings = alpha.get("settings") or {}
    code, _, _ = ml.regular_expression(alpha)
    raw_checks = alpha.get("checks")
    checks = raw_checks if isinstance(raw_checks, dict) else (ml._extract_checks(alpha) or {})

    submission_fails, informational_fails = stats.partition_check_fails(
        checks, ignore_names=ADVISORY_CHECK_NAMES
    )

    def _chk_val(key):
        rec = checks.get(key)
        return rec.get("value") if isinstance(rec, dict) else None

    return {
        "alpha_id": alpha_id,
        "status": alpha.get("status"),
        "region": settings.get("region"),
        "universe": settings.get("universe"),
        "delay": settings.get("delay"),
        "decay": settings.get("decay"),
        "neutralization": settings.get("neutralization"),
        "simulation_mode": settings.get("simulationMode"),
        **stats.audit_is_metrics(raw_metrics),
        "checks_summary": {
            "2Y": _chk_val("LOW_2Y_SHARPE"),
            "SUBU": _chk_val("LOW_SUB_UNIVERSE_SHARPE"),
            "AMER": _chk_val("LOW_GLB_AMER_SHARPE"),
            "EMEA": _chk_val("LOW_GLB_EMEA_SHARPE"),
            "APAC": _chk_val("LOW_GLB_APAC_SHARPE"),
            "CLUST": _chk_val("CLUSTER_TEST"),
            "CONCW": (checks.get("CONCENTRATED_WEIGHT") or {}).get("result")
            if isinstance(checks.get("CONCENTRATED_WEIGHT"), dict) else None,
        },
        "n_submission_fails": len(submission_fails),
        "submission_expected_fails": submission_fails,
        "informational_fails": informational_fails,
        "expression": code,
    }


def cmd_alpha_audit(args, _sink):
    """Batch-audit alphas for IS metrics, 5/10/20 bps net Sharpe, and expected FAIL gates.

    Never queries PROD or Power Pool correlation endpoints. Separates real
    submission FAIL gates from informational High-Turnover Theme (``HT_*``) checks.
    """
    ids = parse_id_list(args.alpha_id)
    if not ids:
        raise CliError("USAGE", "at least one alpha id is required",
                       "pass one or more alpha ids to `alpha audit`")
    workers = max(1, min(int(getattr(args, "workers", 4) or 4), 8, len(ids)))

    def load(session):
        rows, errors = [], []

        def fetch_one(alpha_id):
            return alpha_id, ml.fetch_alpha_metrics(session, alpha_id)

        if workers == 1:
            for alpha_id in ids:
                try:
                    _, payload = fetch_one(alpha_id)
                    rows.append(_audit_alpha_payload(payload))
                except (ml.BrainError, requests.RequestException) as exc:
                    if isinstance(exc, ml.AuthError):
                        raise
                    errors.append({"alpha_id": alpha_id, "error": str(exc)})
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [(aid, pool.submit(fetch_one, aid)) for aid in ids]
                for aid, fut in futures:
                    try:
                        _, payload = fut.result()
                        rows.append(_audit_alpha_payload(payload))
                    except (ml.BrainError, requests.RequestException) as exc:
                        if isinstance(exc, ml.AuthError):
                            raise
                        errors.append({"alpha_id": aid, "error": str(exc)})
        return rows, errors

    rows, errors = with_session(args, load)
    rows.sort(key=lambda r: (
        r["n_submission_fails"],
        -(r["sharpe"] if isinstance(r["sharpe"], (int, float)) else -999.0),
    ))
    return {
        "count": len(rows),
        "zero_fail_count": sum(1 for r in rows if r["n_submission_fails"] == 0),
        "alphas": rows,
        "errors": errors,
    }


_series_stats_np = pnl_panel.series_sample_stats
_pearson_np = pnl_panel.pearson_1d
_peer_correlations_np = pnl_panel.peer_correlations


def _compute_book_impact_np(book_ids, book_dates, date_idx, cands, vs_ids, series, min_overlap, joint):
    """Compute book-impact statistics and correlations using vectorized NumPy operations."""
    import numpy as np

    panel = pnl_panel.build_book_panel(book_ids, series, dates=book_dates, date_idx=date_idx)
    n_book = len(panel.book_ids)
    n_dates = len(panel.dates)
    book_mat = panel.raw.T
    b_centered_full = None if panel.centered is None else panel.centered.T
    b_norms_full = panel.norms
    port_raw = panel.port_raw
    port_vol = panel.port_vol
    base_s_vol = panel.base_sharpe_vol
    base_s_raw = panel.base_sharpe_raw

    rows = []
    missing_cands = []
    for cid in cands:
        cmap = series.get(cid) or {}
        if not cmap:
            missing_cands.append(cid)
            continue
        common_dates = [d for d in book_dates if d in cmap]
        if len(common_dates) < min_overlap:
            missing_cands.append(cid)
            continue
        full_overlap = len(common_dates) == n_dates
        c_vec = np.fromiter((float(cmap[d]) for d in common_dates), dtype=np.float64, count=len(common_dates))
        _, c_std, c_sharpe = _series_stats_np(c_vec)
        if full_overlap:
            pv = port_vol
            pr = port_raw
            b_sub = book_mat
            peer_corrs = _peer_correlations_np(
                c_vec, b_sub, b_centered=b_centered_full, b_norms=b_norms_full
            )
        else:
            idxs_arr = np.fromiter((date_idx[d] for d in common_dates), dtype=np.intp, count=len(common_dates))
            pv = port_vol[idxs_arr]
            pr = port_raw[idxs_arr]
            b_sub = book_mat[:, idxs_arr]
            peer_corrs = _peer_correlations_np(c_vec, b_sub)

        _, _, sv0 = _series_stats_np(pv)
        _, _, sr0 = _series_stats_np(pr)
        c_vol = (c_vec / c_std) if c_std > 0.0 else np.zeros_like(c_vec)
        new_pv = (n_book * pv + c_vol) / (n_book + 1)
        new_pr = (n_book * pr + c_vec) / (n_book + 1)
        _, _, sv1 = _series_stats_np(new_pv)
        _, _, sr1 = _series_stats_np(new_pr)
        rho_b = _pearson_np(c_vol, pv)

        peers = [(bid, float(r)) for bid, r in zip(book_ids, peer_corrs)]
        peers.sort(key=lambda item: abs(item[1]), reverse=True)
        top3 = [{"alpha_id": bid, "r": round(r, 4)} for bid, r in peers[:3]]

        vs_corrs = {}
        for vid in vs_ids:
            vmap = series.get(vid) or {}
            v_dates = [d for d in common_dates if d in vmap]
            if len(v_dates) >= min_overlap:
                v_c = np.fromiter((float(cmap[d]) for d in v_dates), dtype=np.float64, count=len(v_dates))
                v_v = np.fromiter((float(vmap[d]) for d in v_dates), dtype=np.float64, count=len(v_dates))
                vs_corrs[vid] = round(_pearson_np(v_c, v_v), 4)

        rows.append({
            "alpha_id": cid,
            "overlap_days": len(common_dates),
            "pnl_sharpe": round(c_sharpe, 2),
            "delta_s_vol": round(sv1 - sv0, 4),
            "new_s_vol": round(sv1, 4),
            "delta_s_raw": round(sr1 - sr0, 4),
            "new_s_raw": round(sr1, 4),
            "rho_book_vol": round(rho_b, 4),
            "max_peer_id": peers[0][0] if peers else None,
            "max_peer_r": round(peers[0][1], 4) if peers else None,
            "top3_peers": top3,
            **({"vs_corrs": vs_corrs} if vs_corrs else {}),
        })

    rows.sort(key=lambda r: r["delta_s_vol"], reverse=True)

    joint_report = None
    valid_cands = [r["alpha_id"] for r in rows]
    if joint and len(valid_cands) >= 2:
        j_dates = [d for d in book_dates if all(d in (series.get(cid) or {}) for cid in valid_cands)]
        if len(j_dates) >= min_overlap:
            if len(j_dates) == n_dates:
                pv = port_vol
                pr = port_raw
            else:
                j_idxs = np.fromiter((date_idx[d] for d in j_dates), dtype=np.intp, count=len(j_dates))
                pv = port_vol[j_idxs]
                pr = port_raw[j_idxs]
            _, _, sv0 = _series_stats_np(pv)
            _, _, sr0 = _series_stats_np(pr)
            k = len(valid_cands)
            sum_c_vol = np.zeros(len(j_dates), dtype=np.float64)
            sum_c_vec = np.zeros(len(j_dates), dtype=np.float64)
            for cid in valid_cands:
                cmap = series[cid]
                vec = np.fromiter((float(cmap[d]) for d in j_dates), dtype=np.float64, count=len(j_dates))
                _, std, _ = _series_stats_np(vec)
                sum_c_vec += vec
                if std > 0.0:
                    sum_c_vol += vec / std
            new_pv = (n_book * pv + sum_c_vol) / (n_book + k)
            new_pr = (n_book * pr + sum_c_vec) / (n_book + k)
            _, _, sv_j = _series_stats_np(new_pv)
            _, _, sr_j = _series_stats_np(new_pr)
            joint_report = {
                "alpha_ids": valid_cands,
                "overlap_days": len(j_dates),
                "base_s_vol": round(sv0, 4),
                "joint_s_vol": round(sv_j, 4),
                "delta_s_vol": round(sv_j - sv0, 4),
                "base_s_raw": round(sr0, 4),
                "joint_s_raw": round(sr_j, 4),
                "delta_s_raw": round(sr_j - sr0, 4),
            }

    return base_s_vol, base_s_raw, rows, missing_cands, joint_report


def _is_challenge_alpha(entry):
    """Return True if an ACTIVE alpha metadata record appears to be a Challenge alpha."""
    if str(entry.get("grade") or "").upper() == "CHALLENGE":
        return True
    tags = entry.get("tags") or []
    if any("challenge" in str(t).lower() for t in tags):
        return True
    for key in ("classifications", "pyramids", "category", "name"):
        val = entry.get(key)
        if val and "challenge" in json.dumps(val, ensure_ascii=False).lower():
            return True
    return False


def cmd_alpha_book_impact(args, _sink):
    """Measure each candidate's marginal Sharpe (dS_vol, dS_raw) and correlation vs the ACTIVE book.

    Reuses the local Parquet PnL cache (``pnl_store``) and only queries BRAIN for
    missing or stale series. Never queries PROD or Power Pool correlation endpoints.
    """
    cands = parse_id_list(args.alpha_id)
    if not cands:
        raise CliError("USAGE", "at least one candidate alpha id is required",
                       "pass one or more candidate ids to `alpha book-impact`")
    vs_ids = parse_id_list(getattr(args, "vs_ids", None) or [])
    book_override = parse_id_list(getattr(args, "book_ids", None) or [])
    exclude_challenge = bool(getattr(args, "exclude_challenge", False))
    min_book_days_arg = getattr(args, "min_book_days", None)
    min_book_days = int(min_book_days_arg) if min_book_days_arg is not None else (1800 if exclude_challenge else 200)
    min_overlap = int(getattr(args, "min_overlap", 200))
    max_age_hours = float(getattr(args, "max_age_hours", 720.0))
    joint = bool(getattr(args, "joint", False))

    pnl_dir = Path(research_paths.ensure_dir()) / "pnl"
    local_needed = list(dict.fromkeys([*cands, *vs_ids, *book_override]))
    cached = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=local_needed) if local_needed else {}

    def _missing_ids(target_ids, existing):
        return [aid for aid in target_ids if not existing.get(aid)]

    if book_override:
        book_ids = [aid for aid in book_override if aid not in set(cands)]
        missing = _missing_ids([*cands, *vs_ids, *book_ids], cached)
        series = dict(cached)
        if missing:
            def load_missing(session):
                return ml.fetch_daily_pnls(
                    session, missing, cache_dir=pnl_dir, max_age_hours=max_age_hours
                )
            series.update(with_session(args, load_missing))
    else:
        def load_with_book(session):
            c_state = consultant_scope.ensure_consultant_state(session)
            include_non_cons = bool(getattr(args, "include_non_consultant", False))
            active = _list_alphas_paginated(session, limit=250, status="ACTIVE", alpha_type_not="")
            selected = []
            for entry in active:
                aid = entry.get("id") or entry.get("alpha_id")
                if not aid:
                    continue
                if consultant_scope.is_non_book_container(entry):
                    continue
                if not include_non_cons and consultant_scope.is_non_consultant_alpha(entry, consultant_state=c_state):
                    continue
                if exclude_challenge and _is_challenge_alpha(entry):
                    continue
                selected.append(aid)
            all_ids = list(dict.fromkeys([*cands, *vs_ids, *selected]))
            local = pnl_store.read_parquet_series_map(pnl_dir, alpha_ids=all_ids)
            out = dict(local)
            missing_ids = [aid for aid in all_ids if not out.get(aid)]
            if missing_ids:
                pnl_errors = {}
                out.update(ml.fetch_daily_pnls(
                    session, missing_ids, cache_dir=pnl_dir, max_age_hours=max_age_hours,
                    errors=pnl_errors,
                ))
            return selected, out

        raw_book_ids, series = with_session(args, load_with_book)
        book_ids = [aid for aid in raw_book_ids if len(series.get(aid) or {}) >= min_book_days]

    if not book_ids:
        raise CliError(
            "NOT_FOUND",
            "no ACTIVE book alphas matched the filter",
            "lower --min-book-days, omit --exclude-challenge, or pass explicit --book-ids",
        )

    book_dates = sorted({d for aid in book_ids for d in (series.get(aid) or {})})
    if len(book_dates) < min_overlap:
        raise CliError("NOT_FOUND", "insufficient book PnL history",
                       "check cached PnL series or lower --min-overlap")

    date_idx = {d: i for i, d in enumerate(book_dates)}
    n_book = len(book_ids)
    base_s_vol, base_s_raw, rows, missing_cands, joint_report = _compute_book_impact_np(
        book_ids, book_dates, date_idx, cands, vs_ids, series, min_overlap, joint
    )

    # Enrich candidates with unified Delta V_book when ledger metadata is available locally
    try:
        rdir = pnl_dir.parent
        reg_path = rdir / "alpha-registry.jsonl"
        meta_by_id = {}
        if reg_path.is_file() and rows:
            import registry_index
            meta_by_id = registry_index.load_latest_entries(
                str(reg_path), alpha_ids=[r["alpha_id"] for r in rows], require_alpha_id=True
            )
        bm_ctx = book_marginal.load_book_context(rdir, include_pnl_panel=False)
        for r in rows:
            entry = meta_by_id.get(r["alpha_id"]) or {}
            m = entry.get("metrics") or {}
            s_cfg = entry.get("settings") or {}
            extra = entry.get("extra") if isinstance(entry.get("extra"), dict) else {}
            pyrs = extra.get("pyramids") if isinstance(extra.get("pyramids"), list) else []
            first_pyr = pyrs[0].get("name") if (pyrs and isinstance(pyrs[0], dict)) else None
            lc = local_corr.score_pnl_local_corr(
                r["alpha_id"], series.get(r["alpha_id"]),
                region=s_cfg.get("region"), research_dir=rdir, pnl_dir=pnl_dir,
            )
            lc_flat = local_corr.compact_summary(lc)
            bm = book_marginal.score_postsim_candidate(
                {
                    "region": s_cfg.get("region"),
                    "delay": s_cfg.get("delay", 1),
                    "pyramid": first_pyr,
                    "sharpe": m.get("sharpe") if m.get("sharpe") is not None else r["pnl_sharpe"],
                    "fitness": m.get("fitness") if m.get("fitness") is not None else max(1.0, r["pnl_sharpe"] * 0.75),
                    "turnover": m.get("turnover"),
                    "margin": m.get("margin"),
                    "ops": entry.get("operator_count"),
                    "nfail": len(entry.get("failing_checks") or ()),
                    "delta_s_vol": r["delta_s_vol"],
                    "rho_book_vol": r["rho_book_vol"],
                    "max_peer_r": r["max_peer_r"],
                    **lc_flat,
                },
                ctx=bm_ctx,
            )
            r["local_prod_est"] = lc_flat.get("local_prod_est")
            r["delta_v_book"] = bm["delta_v_book"]
            r["delta_v_tier"] = bm["tier"]
        rows.sort(key=lambda r: (r.get("delta_v_book", -999.0), r["delta_s_vol"]), reverse=True)
    except Exception:
        pass

    return {
        "book": {
            "count": n_book,
            "exclude_challenge": exclude_challenge,
            "min_book_days": min_book_days,
            "base_s_vol": round(base_s_vol, 4),
            "base_s_raw": round(base_s_raw, 4),
            "window": {"start": book_dates[0], "end": book_dates[-1], "days": len(book_dates)},
        },
        "candidates": rows,
        "missing": missing_cands,
        **({"joint": joint_report} if joint_report is not None else {}),
    }


_PREFLIGHT_INFO_BADGE_WARNINGS = frozenset({
    "POOL_ORTHOGONAL",
    "MATCHES_PYRAMID",
    "MATCHES_THEMES",
    "MATCHES_COMPETITION",
    "OSMOSIS_ALLOCATION",
})
_PREFLIGHT_CLUSTER_THEME_REGIONS = frozenset({"GLB"})


def _preflight_one_alpha(
    session,
    alpha_id: str,
    *,
    research_dir: Path,
    bm_ctx: dict,
    enforce_ht: bool = False,
    require_cluster: bool = False,
    require_1pyr: bool = False,
    require_description: bool = False,
    max_wait: float = 180.0,
) -> dict:
    """Run concurrent `alpha get` + `alpha check` + `alpha self-corr` + Book-Marginal preflight."""
    from . import description as desc_mod, pnl_snapshot

    nogo: list[dict] = []
    undecided: list[dict] = []
    passed: list[dict] = []
    info: list[dict] = []

    res_map = ml.run_concurrent_reads(
        session,
        {
            "get": lambda s: ml.fetch_alpha_metrics(s, alpha_id),
            "check": lambda s: ml.fetch_alpha_checks(s, alpha_id, max_wait_seconds=max_wait),
            "sc": lambda s: ml.fetch_self_correlation(s, alpha_id, max_wait_seconds=min(60.0, max_wait)),
        },
        max_workers=3,
        factory=ml.isolated_session,
    )
    current, get_exc = res_map["get"]
    if get_exc is not None:
        raise get_exc
    chk_res, chk_exc = res_map["check"]
    sc_res, sc_exc = res_map["sc"]
    status = current.get("status")
    settings = current.get("settings") or {}
    region = str(settings.get("region") or "").upper()
    delay = int(settings.get("delay") if settings.get("delay") is not None else 1)
    is_blk = current.get("is") or {}
    ic_blk = is_blk.get("investabilityConstrained") if isinstance(is_blk.get("investabilityConstrained"), dict) else {}
    code, live_desc, op_count = ml.regular_expression(current)
    atype = str(current.get("type") or "REGULAR").upper()

    if atype == "SUPER":
        sel_d = ((current.get("selection") or {}).get("description") or "").strip()
        cmb_d = ((current.get("combo") or {}).get("description") or "").strip()
        desc_problems = []
        if len(sel_d) < 100:
            desc_problems.append("selection.description < 100 chars")
        if len(cmb_d) < 100:
            desc_problems.append("combo.description < 100 chars")
    else:
        desc_problems = desc_mod.check(live_desc or "")["errors"]
    desc_ready = len(desc_problems) == 0
    if require_description and not desc_ready:
        nogo.append({
            "name": "DESCRIPTION_TEMPLATE",
            "source": "alpha_get",
            "detail": "; ".join(desc_problems),
        })

    get_checks = normalize_checks(ml._extract_checks(current))
    get_state: dict[str, str] = {}
    pyr_eff = None
    matched_pyramids: list[str] = []
    matched_theme_mult = 1.0

    for name, c in get_checks.items():
        exp, res = c.get("expected_result"), c.get("result")
        detail = f"result={res} expected={exp} value={c.get('value')} limit={c.get('limit')}"
        if name == "MATCHES_PYRAMID":
            pyr_eff = c.get("effective")
            for p_item in c.get("pyramids") or ():
                p_name = p_item.get("name") if isinstance(p_item, dict) else str(p_item)
                if p_name:
                    matched_pyramids.append(p_name)
        elif name == "MATCHES_THEMES":
            for t_item in c.get("themes") or ():
                if isinstance(t_item, dict) and isinstance(t_item.get("multiplier"), (int, float)):
                    matched_theme_mult = max(matched_theme_mult, float(t_item["multiplier"]))

        if (name.startswith("HT_") and not enforce_ht) or (name in _PREFLIGHT_INFO_BADGE_WARNINGS and res != "FAIL"):
            info.append({"name": name, "source": "alpha_get", "detail": detail})
            get_state[name] = "info"
        elif name == "CLUSTER_TEST" and res != "FAIL":
            if res == "PASS" and exp in (None, "PASS"):
                passed.append({"name": name, "source": "alpha_get", "detail": detail})
                get_state[name] = "pass"
            elif require_cluster:
                nogo.append({"name": name, "source": "alpha_get", "detail": f"{detail} (require_cluster=True)"})
                get_state[name] = "nogo"
            else:
                note_txt = (
                    "GLB PBVkxVD 主题需>=1.58，常规不阻断"
                    if region in _PREFLIGHT_CLUSTER_THEME_REGIONS
                    else f"{region or 'NON-GLB'} 非阻断 WARNING"
                )
                info.append({"name": name, "source": "alpha_get", "detail": f"{detail} ({note_txt})"})
                get_state[name] = "info"
        elif exp == "FAIL" or res == "FAIL":
            nogo.append({"name": name, "source": "alpha_get", "detail": detail})
            get_state[name] = "nogo"
        elif res == "PASS" and exp in (None, "PASS"):
            passed.append({"name": name, "source": "alpha_get", "detail": detail})
            get_state[name] = "pass"
        else:
            undecided.append({"name": name, "source": "alpha_get", "detail": f"result={res}"})
            get_state[name] = "pending"

    live_checks = {}
    live_err = str(chk_exc) if chk_exc is not None else None
    if chk_exc is None and isinstance(chk_res, dict):
        live_checks = normalize_checks(chk_res.get("checks"))
        # Extract live MATCHES_PYRAMID / MATCHES_THEMES if richer than static get
        mp_live = live_checks.get("MATCHES_PYRAMID")
        if isinstance(mp_live, dict):
            if mp_live.get("effective") is not None:
                pyr_eff = mp_live.get("effective")
            if not matched_pyramids:
                for p_item in mp_live.get("pyramids") or ():
                    p_name = p_item.get("name") if isinstance(p_item, dict) else str(p_item)
                    if p_name:
                        matched_pyramids.append(p_name)

    live_prod_val = None
    for name, c in live_checks.items():
        res = c.get("result")
        detail = f"result={res} value={c.get('value')} limit={c.get('limit')}"
        if name == "PROD_CORRELATION" and isinstance(c.get("value"), (int, float)):
            live_prod_val = float(c["value"])
        if (name.startswith("HT_") and not enforce_ht) or (name in _PREFLIGHT_INFO_BADGE_WARNINGS and res != "FAIL"):
            info.append({"name": name, "source": "alpha_check", "detail": detail})
            undecided[:] = [u for u in undecided if u["name"] != name]
            continue
        if name == "CLUSTER_TEST" and res != "FAIL" and not require_cluster:
            note_txt = (
                "GLB PBVkxVD 主题需>=1.58，常规不阻断"
                if region in _PREFLIGHT_CLUSTER_THEME_REGIONS
                else f"{region or 'NON-GLB'} 非阻断 WARNING"
            )
            info.append({"name": name, "source": "alpha_check", "detail": f"{detail} ({note_txt})"})
            undecided[:] = [u for u in undecided if u["name"] != name]
            continue
        if res == "FAIL":
            nogo.append({"name": name, "source": "alpha_check", "detail": detail})
            undecided[:] = [u for u in undecided if u["name"] != name]
        elif res == "PASS":
            if get_state.get(name) != "pass":
                passed.append({"name": name, "source": "alpha_check", "detail": detail})
            undecided[:] = [u for u in undecided if u["name"] != name]

    if (
        atype == "SUPER"
        and (live_checks.get("SUPER_SUBMISSION") or {}).get("result") == "PASS"
        and "NON_SELF_SUPER_ALPHA" not in live_checks
    ):
        undecided[:] = [u for u in undecided if u["name"] != "NON_SELF_SUPER_ALPHA"]
        info.append({
            "name": "NON_SELF_SUPER_ALPHA",
            "source": "alpha_check",
            "detail": "omitted by live /check (own-only component pool)",
        })

    if require_1pyr and atype != "SUPER" and pyr_eff is not None and int(pyr_eff) == 0:
        nogo.append({
            "name": "BROKEN_PYRAMID_1PYR",
            "source": "alpha_check",
            "detail": f"effective={pyr_eff} pyramids={matched_pyramids} (require_1pyr=True)",
        })

    sc_err = str(sc_exc) if sc_exc is not None else None
    sc_val = None
    if sc_exc is None and isinstance(sc_res, dict):
        sc_verdict = ml.self_correlation_verdict(sc_res, limit=0.70, sharpe_margin=1.10)
        raw_max = sc_res.get("max")
        if isinstance(raw_max, (int, float)) and not isinstance(raw_max, bool):
            sc_val = float(raw_max)
        elif sc_verdict.get("counterparts"):
            peer_corrs = [
                abs(float(c["correlation"]))
                for c in sc_verdict["counterparts"]
                if isinstance(c, dict) and isinstance(c.get("correlation"), (int, float))
            ]
            if peer_corrs:
                sc_val = max(peer_corrs)
        if not sc_verdict.get("known") and sc_val is None:
            if not any(u["name"] == "SELF_CORRELATION" for u in undecided) and not any(
                p["name"] == "SELF_CORRELATION" for p in passed
            ):
                undecided.append({
                    "name": "SELF_CORRELATION",
                    "source": "alpha_self_corr",
                    "detail": sc_verdict.get("reason") or "no correlation records: not scored yet",
                })
        else:
            limit = 0.70
            sharpe_v = is_blk.get("sharpe")
            needed = sc_verdict.get("sharpe_needed")
            qualifies = bool(
                sc_verdict.get("blocked")
                and needed is not None
                and isinstance(sharpe_v, (int, float))
                and sharpe_v >= needed
            )
            top_peer = (
                (sc_verdict.get("counterparts") or [{}])[0].get("alpha_id")
                if sc_verdict.get("counterparts")
                else None
            )
            detail = f"max_correlation={sc_val} limit={limit} with={top_peer} qualifies_via_sharpe={qualifies}"
            if sc_verdict.get("blocked") and not qualifies:
                nogo.append({"name": "SELF_CORRELATION", "source": "alpha_self_corr", "detail": detail})
            else:
                passed.append({"name": "SELF_CORRELATION", "source": "alpha_self_corr", "detail": detail})
            undecided[:] = [u for u in undecided if u["name"] != "SELF_CORRELATION"]
    elif sc_exc is not None and not any(
        item["name"] == "SELF_CORRELATION" for group in (nogo, passed, undecided) for item in group
    ):
        undecided.append({
            "name": "SELF_CORRELATION",
            "source": "alpha_self_corr",
            "detail": f"error: {sc_err[:120]}",
        })

    # Hydrate PnL (prefer local Parquet cache; fetch once if missing) for Book-Marginal & SphericalProdModel
    pnl_dir = research_dir / "pnl"
    smap = pnl_snapshot.load_series_map(pnl_dir, [alpha_id]) if pnl_dir.is_dir() else {}
    pnl_series = smap.get(alpha_id)
    if not pnl_series:
        try:
            pnl_series = ml.fetch_daily_pnl(session, alpha_id, cache_dir=pnl_dir, max_age_hours=720.0)
        except Exception:
            pnl_series = None

    sh = is_blk.get("sharpe")
    ic_sh = ic_blk.get("sharpe")
    ic_ret = (float(ic_sh) / float(sh)) if (isinstance(ic_sh, (int, float)) and isinstance(sh, (int, float)) and abs(sh) > 0.1) else None
    bm = book_marginal.score_postsim_candidate(
        {
            "alpha_id": alpha_id,
            "region": region,
            "delay": delay,
            "pyramid": matched_pyramids[0] if matched_pyramids else None,
            "pyr_eff": pyr_eff,
            "theme_mult": matched_theme_mult,
            "sharpe": sh,
            "fitness": is_blk.get("fitness"),
            "turnover": is_blk.get("turnover"),
            "margin": is_blk.get("margin"),
            "ops": op_count,
            "nfail": len(nogo),
            "prod_corr": live_prod_val,
            "self_corr": sc_val,
            "ic_retention": ic_ret,
        },
        pnl_series=pnl_series,
        ctx=bm_ctx,
    )

    if nogo:
        verdict, exit_code = "NO-GO", 1
    elif undecided:
        verdict, exit_code = "BLOCKED", 2
    else:
        verdict, exit_code = "GO", 0

    lines = [
        f"alpha {alpha_id}  status={status}  region={region}/D{delay}  "
        f"sharpe={sh}  fitness={is_blk.get('fitness')}  turnover={is_blk.get('turnover')}  "
        f"margin_be={bm['margin_be']}x  net10_S={bm['net_s_10bp']}",
        f"  来源: alpha_get={'ok' if get_checks else 'empty'} "
        f"alpha_check={'ok' if live_checks else ('error: ' + str(live_err)[:80] if live_err else 'empty')} "
        f"alpha_self_corr={'ok' if sc_err is None else 'error: ' + str(sc_err)[:80]}",
        f"  账本边际: dV_book={bm['delta_v_book']} ({bm['tier']}) | pyr={bm['pyramid']} [{bm['pyramid_status']}, eff={pyr_eff}] | "
        f"dS_vol={bm['delta_s_vol']} | max_peer_r={bm['max_peer_r']} | prod={bm['prod_est']} | "
        f"PP_desc={'ok' if desc_ready else 'MISSING(' + ', '.join(desc_problems) + ')'}",
    ]
    for item in nogo:
        lines.append(f"  NO-GO  {item['name']:32s} [{item['source']}] {item['detail']}")
    for item in undecided:
        lines.append(f"  未定   {item['name']:32s} [{item['source']}] {item['detail']}")
    for item in info:
        lines.append(f"  信息   {item['name']:32s} [{item['source']}] {item['detail']}")
    lines.append(f"判定: {verdict}   (GO=exit0 / NO-GO=exit1 / BLOCKED=exit2)")
    if exit_code == 2:
        lines.append("  BLOCKED 含义: 仍有未定项，且其中多为 POST 后才判的平台项；先补测/补描述，不许硬发。")

    return {
        "alpha_id": alpha_id,
        "status": status,
        "region": region,
        "delay": delay,
        "verdict": verdict,
        "exit_code": exit_code,
        "metrics": {
            "sharpe": sh,
            "fitness": is_blk.get("fitness"),
            "turnover": is_blk.get("turnover"),
            "margin": is_blk.get("margin"),
            "ic_sharpe": ic_sh,
            "ic_retention": round(ic_ret, 4) if ic_ret is not None else None,
            "operator_count": op_count,
        },
        "pyramid": {
            "effective": pyr_eff,
            "matched": matched_pyramids,
            "official_status": bm["pyramid_status"],
            "eff_mult": bm["eff_mult"],
        },
        "description_ready": desc_ready,
        "description_problems": desc_problems,
        "book_marginal": bm,
        "nogo": nogo,
        "undecided": undecided,
        "info": info,
        "passed_count": len(passed),
        "formatted_text": "\n".join(lines),
    }


def cmd_alpha_preflight(args, _sink):
    """Run concurrent pre-submit hard gate (`alpha get` + `check` + `self-corr` + `delta_v_book` + `1pyr`)."""
    raw_ids = parse_id_list(getattr(args, "alpha_id", None) or [])
    if not raw_ids:
        raise CliError("USAGE", "at least one alpha ID is required", "pass `alpha preflight <ALPHA_ID>`")
    rdir = Path(getattr(args, "research_dir", None) or research_paths.ensure_dir()).expanduser().resolve()
    bm_ctx = book_marginal.load_book_context(rdir)
    enforce_ht = bool(getattr(args, "high_turnover", False))
    req_clust = bool(getattr(args, "require_cluster", False))
    req_1pyr = bool(getattr(args, "require_1pyr", False))
    req_desc = bool(getattr(args, "require_description", False))
    max_wait = float(getattr(args, "max_wait", 180.0) or 180.0)

    def work(session):
        results = [
            _preflight_one_alpha(
                session,
                aid,
                research_dir=rdir,
                bm_ctx=bm_ctx,
                enforce_ht=enforce_ht,
                require_cluster=req_clust,
                require_1pyr=req_1pyr,
                require_description=req_desc,
                max_wait=max_wait,
            )
            for aid in raw_ids
        ]
        overall_code = 1 if any(r["exit_code"] == 1 for r in results) else (
            2 if any(r["exit_code"] == 2 for r in results) else 0
        )
        overall_verdict = {0: "GO", 1: "NO-GO", 2: "BLOCKED"}[overall_code]
        return {
            "verdict": overall_verdict,
            "exit_code": overall_code,
            "count": len(results),
            "results": results,
            "formatted_text": "\n\n".join(r["formatted_text"] for r in results),
        }

    return with_session(args, work)
