"""Alpha inspection, submission, explanations and portfolio correlation commands."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, UTC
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
import research_paths

from .runtime import CliError, METRIC_KEYS, parse_tags, protect_output, with_session
from . import consultant_scope, incentives, pnl_snapshot, stats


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
SUPER_SUBMISSION_CHECKS = ("SELF_CORRELATION", "PROD_CORRELATION", "SUPER_SUBMISSION")


def _submission_checks(checked):
    checks = normalize_checks(checked.get("checks"))
    is_super = (
        "SUPER_SUBMISSION" in checks
        or "SELF_SUPER_ALPHA" in checks
        or "NON_SELF_SUPER_ALPHA" in checks
    ) and "REGULAR_SUBMISSION" not in checks
    required = SUPER_SUBMISSION_CHECKS if is_super else SUBMISSION_CHECKS
    # Only an explicit FAIL, including one among multiple observations, makes
    # an advisory check a gate. Missing or pending metadata is still displayed.
    gate_checks = {name: record for name, record in checks.items()
                   if name not in ADVISORY_CHECK_NAMES
                   or str(record.get("result") or "").strip().upper() == "FAIL"}
    evidence = summarize_checks(gate_checks, required=required)
    complete = checked.get("complete") is True and not checked.get("error") and evidence["resolved"]
    blocking = sorted(set(evidence["failed"]) | set(evidence["pending"]))
    if not complete and not blocking:
        blocking.append("CHECKS_INCOMPLETE")
    return {"checks": checks, "checks_complete": complete, "blocking": blocking,
            "submission_checks": {name: checks.get(name, {"result": None}) for name in required},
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
    """Report the platform's self-correlation (or local PnL reproduction with ``--local``)."""
    if getattr(args, "local", False):
        if getattr(args, "threshold", None) is None:
            args.threshold = getattr(args, "limit", 0.7)
        return cmd_alpha_self_check(args, _sink)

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



from .alpha_book import (  # noqa: E402,F401
    _compute_book_impact_np,
    _independence_state,
    _is_challenge_alpha,
    _list_alphas_paginated,
    _pearson_np,
    _peer_correlations_np,
    _rank_peers,
    _series_stats_np,
    _verdict_with_gaps,
    cmd_alpha_book,
    cmd_alpha_book_impact,
    cmd_alpha_corr,
    cmd_alpha_self_check,
)
from .alpha_preflight import (  # noqa: E402,F401
    _audit_alpha_payload,
    _preflight_one_alpha,
    cmd_alpha_audit,
    cmd_alpha_preflight,
)
from .alpha_readiness import cmd_alpha_readiness  # noqa: E402,F401
