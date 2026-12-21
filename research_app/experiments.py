"""Simulation, resumption, labelled probes, ablation and comparison workflows."""

from __future__ import annotations

import datetime
import math
import threading
import time
import uuid
from pathlib import Path

import alpha_registry
import cache_store
import machine_lib as ml
import research_paths
import simulation_capabilities
import simulation_multi
import simulation_slots

from . import guarded_sim
from .exp_common import (
    _PROBE_CONTEXT_FIELDS,
    _checkpoint_lock_details,
    _finite_metric,
    _has_finished_result,
    _invocation_capabilities,
    _multi_options,
    _offline_simulation_lint,
    _probe_comparisons,
    _probe_routes,
    _probe_summary,
    _reject_saved_overrides,
    _request_fingerprint,
    _requested_concurrency,
    _selection_call,
    _settings_signature,
    _simulation_deadline,
    _train_metrics,
    _validate_saved_native_owner,
    finite_metric,
    summarize,
)
from .exp_compare import (
    _compare_document,
    _compare_row,
    cmd_ablate,
    cmd_compare,
    cmd_fmt,
    half_split_sharpes,
    train_half_sharpes,
)
from .exp_probe_recovery import (
    _cmd_probe_recover,
    _load_probe_batch,
    _native_probe_groups,
    _probe_document_update,
    _probe_halves,
    _probe_needs_recovery,
    _probe_reconcile,
    _probe_response,
    _save_probe_checkpoint,
    _save_probe_progress,
    _save_probe_records,
    _submission_state,
    _terminal_probe_without_alpha,
    load_probe_batch,
)
from .exp_probe_spec import (
    _normalize_probe_spec,
    _novelty_gate,
    _prepare_probe,
    _probe_checkpoint_refs,
    _probe_inputs,
    _turnover_band,
    validate_probe_design,
)
from .exp_sim import _simulation_checkpoint_callback
from .runtime import CliError, note, protect_output, with_session
from .validation import FieldEvidenceRefreshError, _preflight_lint, cached_field_scope


#: Operators per arm above which the report flags complexity. Not a platform ceiling
#: (the platform allows up to 64); a research discipline threshold to keep arms
#: interpretable and avoid overfitting multi-term composites.
SIMPLE_OPERATOR_LIMIT = 8


def _compact_preflight(report):
    if not isinstance(report, dict):
        return {"state": "unavailable"}
    result = {key: report[key] for key in ("ok", "preflight_complete", "operator_catalog_checked",
              "field_catalog_checked", "capability_id") if key in report}
    for key in ("errors", "warnings", "results", "checked_requests"):
        items = report.get(key)
        if isinstance(items, list):
            result[key + "_count"] = len(items)
            visible = items[:20] if key in ("errors", "warnings") else []
            result[key + "_omitted"] = len(items) - len(visible)
            if visible:
                result[key] = visible
    result["truncated"] = (any(result.get(key + "_omitted", 0)
                               for key in ("errors", "warnings", "results", "checked_requests"))
                           or bool(set(report) - set(result)
                                   - {"errors", "warnings", "results", "checked_requests"}))
    return result


def _summarize_probe_response(response):
    response["summary"] = _probe_summary(response)
    truncated = bool(response["summary"]["rows_omitted"] or response["summary"]["incentives_omitted"])
    deferred_preflights = response.get("preflight_deferred")
    if deferred_preflights:
        response["preflight_deferred_total"] = len(deferred_preflights)
        response["preflight_deferred_omitted"] = max(0, len(deferred_preflights) - 20)
        response["preflight_deferred_truncated"] = len(deferred_preflights) > 20
        visible_keys = ("code", "message", "hint", "scope", "retry_at")
        response["preflight_deferred"] = {
            label: {key: group[key] for key in visible_keys}
            for label, group in list(deferred_preflights.items())[:20]
        }
        truncated |= (response["preflight_deferred_truncated"]
                      or any(set(group) - set(visible_keys) for group in deferred_preflights.values()))
    quick_pnl = response.get("quick_pnl")
    if quick_pnl:
        labels = quick_pnl["pending_labels"]
        response["quick_pnl"] = {**quick_pnl, "pending_labels": labels[:20],
                                 "pending_labels_total": len(labels),
                                 "pending_labels_omitted": max(0, len(labels) - 20),
                                 "pending_labels_truncated": len(labels) > 20}
        truncated |= len(labels) > 20
    for key in ("rows", "results", "incomplete", "comparisons", "arm_order", "preflight", "multi_requests"):
        items = response.get(key)
        if isinstance(items, list):
            response[key + "_total"] = len(items)
            response[key + "_omitted"] = max(0, len(items) - 20)
            response[key + "_truncated"] = len(items) > 20
            response[key] = [_compact_preflight(item) for item in items[:20]] if key == "preflight" else items[:20]
            truncated |= len(items) > 20
            if key == "preflight":
                truncated |= any(item.get("truncated", False) for item in response[key])
    if isinstance(response.get("lint"), dict):
        lint = response["lint"]
        response["lint"] = _compact_preflight(lint)
        response["lint"]["groups_count"] = len(lint.get("groups") or [])
        truncated |= response["lint"]["truncated"]
    snapshot = response.get("capability_snapshot")
    if isinstance(snapshot, dict):
        response["capability_snapshot"] = {key: snapshot[key] for key in (
            "state", "account", "source", "as_of", "age_seconds", "capability_id", "concurrency") if key in snapshot}
        truncated |= bool(set(snapshot) - set(response["capability_snapshot"]))
    response["truncated"] = response["summary"]["truncated"] = bool(truncated)
    return response


def cmd_probe(args, sink):
    """Read existing tasks or run a spec through the saved-batch workflow."""
    reference = getattr(args, "from_simulation", None)
    if getattr(args, "native_poll_once", False) and (reference is not None
            or getattr(args, "dry_run", False) or getattr(args, "check", False)):
        raise CliError("USAGE", "--native-poll-once requires a live probe run, --resume or --recover",
                       "omit --native-poll-once during --dry-run, --check, or --from-simulation")
    if reference is not None:
        from .simulation_import import read_existing_simulation

        _reject_saved_overrides(args, mode="--from-simulation")
        incompatible = ("spec", "recover", "resume", "dry_run", "check", "show_test", "selection",
                        "name", "batch_path", "registry", "cost_bps", "concurrency", "force",
                        "allow_lint_errors", "strict_gate", "defer_quick_pnl", "pnl_alpha_id")
        if any(getattr(args, key, None) is not None and getattr(args, key) is not False
               for key in incompatible):
            raise CliError("USAGE", "--from-simulation is a read-only operation on existing simulations",
                           "pass only `probe --from-simulation ID [--max-wait-seconds N]`")
        return read_existing_simulation(args, reference)
    _requested_concurrency(args)
    result = _cmd_probe(args, sink)
    if getattr(args, "summary", False):
        _summarize_probe_response(result)
    return result


def _preview_probe_group(args, group, concurrency, multi):
    scheduling = {}
    arms = group["arms"]
    records = ml.simulate_alphas(None, group["pairs"], settings=group["settings"],
        labels=[arm["label"] for arm in arms], dry_run=True, concurrency=concurrency,
        capability_snapshot=getattr(args, "capability_snapshot", None), scheduling_report=scheduling,
        **multi)
    requests = []
    for request in scheduling.pop("multi_requests", []):
        included = [arms[index] for index in request["indices"]]
        requests.append({**request, "indices": [arm["arm_index"] for arm in included],
                         "labels": [arm["label"] for arm in included]})
    return records, scheduling, requests


def _cmd_probe(args, _sink):
    """Prepare exact requests before checking, executing or continuing a batch."""
    recover = getattr(args, "recover", None)
    resume = getattr(args, "resume", None)
    check = bool(getattr(args, "check", False))
    dry_run = bool(getattr(args, "dry_run", False))
    if sum(bool(value) for value in (recover, resume, check)) > 1 or check and dry_run:
        raise CliError("USAGE", "--check, --recover and --resume are exclusive; --check cannot use --dry-run",
                       "choose one mode: --dry-run (offline), --check (live preflight), --recover, or --resume")
    if getattr(args, "pnl_alpha_id", None) and (not recover or dry_run
            or getattr(args, "show_test", False) or getattr(args, "defer_quick_pnl", False)):
        raise CliError("USAGE", "--pnl-alpha-id requires --recover and cannot use "
                       "--dry-run, --show-test or --defer-quick-pnl",
                       "use `probe --recover BATCH.json --pnl-alpha-id ALPHA_ID`")
    if getattr(args, "show_test", False) and (not recover or not getattr(args, "selection", None)):
        raise CliError("USAGE", "--show-test requires --recover and --selection; it cannot start simulations",
                       "use `probe --recover BATCH.json --show-test --selection CHOICE.json`")
    if recover:
        _reject_saved_overrides(args)
        return _cmd_probe_recover(args, with_session=with_session)
    if resume:
        return _cmd_probe_resume(args)
    multi = _multi_options(args)
    spec, name, groups, arms, design, gate = _prepare_probe(args)
    target = Path(getattr(args, "batch_path", None) or research_paths.batch_path(name)).expanduser().resolve()
    source_paths = [Path(arm["source_file"]) for arm in arms if "source_file" in arm]
    if target in source_paths:
        raise CliError("INVALID_INPUT", "batch path would overwrite an input source_file",
                       "choose a --batch-path distinct from all Python source_file paths")
    protect_output(args, target, *source_paths)
    context = {key: spec[key] for key in _PROBE_CONTEXT_FIELDS if key in spec}
    base = {"name": name, **context, "path": str(target), "arms": len(arms),
            "track": spec["track"], "routes": _probe_routes(spec["track"], arms),
            "groups": len(groups), "design": design, "arm_order": [arm["label"] for arm in arms],
            "request_fingerprint": _request_fingerprint(arms),
            "concurrency": _requested_concurrency(args),
            "settings": [group["settings"] for group in groups.values()], **multi}
    gate_blocking = [{"code": "exact_repeat", "label": arm["label"],
                      "evidence_keys": verdict["exact_repeat_keys"],
                      "completed_refs": verdict.get("completed_refs", []),
                      "inspect_argv": ["python", "research_cli.py", "ledger", "list",
                                       "--expression", arm["expression"],
                                       "--registry", str(getattr(args, "registry", None)
                                                         or alpha_registry.default_registry_path())]}
                     for arm, verdict in zip(arms, gate)
                     if getattr(args, "strict_gate", False) and verdict.get("already_simulated")]
    if dry_run:
        recovery_actions = _probe_checkpoint_refs(target, arms, gate)
        results = [None] * len(arms)
        reports = []
        requests = []
        catalog = turnover_stats = None
        for group in groups.values():
            scoped = cached_field_scope(group["settings"])
            report = _offline_simulation_lint(group["pairs"], group["settings"], scoped)
            reports.append({**report, "scope": scoped.get("evidence")})
            preview, scheduling, group_requests = _preview_probe_group(
                args, group, base["concurrency"], multi)
            requests.extend(group_requests)
            reports[-1]["scheduling"] = scheduling
            python = ml.is_python_language(group["settings"].get("language"))
            if not python and catalog is None:
                from . import mine

                catalog = mine.load_catalog()
                datasets = {dataset for arm in arms
                            if not ml.is_python_language(arm["settings"].get("language"))
                            for dataset in mine.expression_datasets(arm["expression"], catalog)}
                turnover_stats = mine.dataset_turnover(
                    catalog=catalog, datasets=datasets, registry_path=getattr(args, "registry", None))
            for record, arm in zip(preview, group["arms"]):
                index = arm["arm_index"]
                results[index] = {**record, "label": arm["label"], "arm_index": index,
                    "role": arm.get("role"),
                    "design": arm.get("design"), "proxy_of": arm.get("proxy_of"),
                    "settings": arm["settings"], "gate": gate[index],
                    "turnover_band": None if python else _turnover_band(
                        arm["expression"], catalog=catalog, stats=turnover_stats)}
                if "source_file" in arm:
                    results[index]["source_file"] = arm["source_file"]
        blocking = [item for report in reports for item in report.get("errors", [])]
        return {**base, "dry_run": True, "results": results, "blocking": blocking,
                **({"multi_requests": requests} if multi else {}),
                "gate_blocking": gate_blocking, "would_block": bool(blocking or gate_blocking),
                "preflight_complete": False, "run_id": None, "started_at": None,
                "comparisons": _probe_comparisons(results, design),
                "lint": {"ok": not blocking, "errors": blocking,
                         "warnings": [item for report in reports for item in report.get("warnings", [])],
                         "operator_catalog_checked": False, "field_catalog_checked": False,
                         "hint": "Live catalogs were not checked; run probe --check for exact authenticated preflight.",
                         "groups": reports},
                "next_actions": recovery_actions or [{"action": "check", "spec": str(args.spec), **multi}]}
    if gate_blocking:
        raise CliError("INVALID_INPUT", "exact finished requests repeat under --strict-gate",
                       "inspect the recorded evidence; resume the original batch for unfinished work",
                       details={"reason": "exact_repeat", "next_action": "inspect_existing_evidence",
                                "gate_blocking": gate_blocking})
    if check:
        deadline = _simulation_deadline(args)
        proof_cache = {}

        def check_groups(session):
            base["capability_snapshot"] = _invocation_capabilities(session, args, deadline=deadline)
            reports = []
            for group in groups.values():
                if time.monotonic() >= deadline:
                    break
                reports.append(_preflight_lint(session, group["pairs"], group["settings"], args,
                                               deadline=deadline, proof_cache=proof_cache))
            return reports
        reports = with_session(args, check_groups, deadline=deadline)
        return {**base, "check": True, "preflight": reports,
                "preflight_complete": len(reports) == len(groups)
                and all(bool(report) and report.get("ok", False) for report in reports),
                "run_id": None, "started_at": None,
                "next_actions": [{"action": "run", "spec": str(args.spec), "batch_path": str(target), **multi}]}
    try:
        with cache_store.file_lock(str(target) + ".lock", timeout=0):
            if target.exists() and not getattr(args, "force", False):
                raise CliError("INVALID_INPUT", "%s already exists" % target.name,
                               "recover or resume the saved batch, or choose another --batch-path")
            return _run_probe(args, spec, name, groups, design, gate, target)
    except cache_store.LockTimeout as exc:
        raise CliError("SERVICE_ERROR", "this probe batch is already being updated",
                       "inspect the existing writer; keep this batch and its lock",
                       details=_checkpoint_lock_details(target)) from exc


def _matching_preflight_deferrals(document, account_fingerprint):
    """Reuse retry state only for the same account and exact saved requests."""
    entries, saved_arms = document.get("preflight_deferred"), document.get("arms")
    if not isinstance(entries, dict) or not isinstance(saved_arms, list):
        return {}
    arms = {arm["label"]: arm for arm in saved_arms
            if isinstance(arm, dict) and isinstance(arm.get("label"), str)}
    matched = {}
    for label, entry in entries.items():
        if not isinstance(entry, dict) or entry.get("account_fingerprint") != account_fingerprint:
            continue
        retry_at, labels = entry.get("retry_at"), entry.get("labels")
        if (type(retry_at) not in (int, float) or not math.isfinite(retry_at) or retry_at <= 0
                or not isinstance(labels, list) or not labels
                or any(not isinstance(name, str) or name not in arms for name in labels)):
            continue
        try:
            fingerprint = _request_fingerprint([arms[name] for name in labels])
        except (KeyError, TypeError, ValueError):
            continue
        if (entry.get("request_fingerprint") == fingerprint
                or (entry.get("request_fingerprint") is None and entry.get("code") == "RATE_LIMITED")):
            # Older checkpoints lack group digests, but an observed account
            # rate limit still applies to that endpoint's new requests.
            matched[label] = entry
    return matched


def matching_preflight_deferrals(document, account_fingerprint):
    """Return prior preflight deferrals in *document* matching *account_fingerprint*."""
    return _matching_preflight_deferrals(document, account_fingerprint)


def _execute_probe(args, document, target, groups):
    if (document.get("execution_stop") or {}).get("reason") == "stopped_by_design_change":
        raise CliError("INVALID_INPUT", "probe stopped because its design changed",
                       "use a new spec for the revised design")
    deadline = _simulation_deadline(args)
    proof_cache = {}
    deferred_preflights = document.get("preflight_deferred") or {}
    records = document["records"]
    state_lock = threading.Lock()
    if document.get("recording"):
        document["recording"]["appended"] = 0
    multi = _multi_options(args, document)
    if multi and getattr(args, "native_poll_once", False):
        multi["native_poll_once"] = True

    def save():
        _save_probe_checkpoint(document, target)

    def progress(indices, kind, payload):
        with state_lock:
            _save_probe_progress(document, target, indices, kind, payload)
        note("  %s" % kind)

    def run_group(session, group, *, launching=False, preflight=None, fetch_metrics=True):
        indices = [arm["arm_index"] for arm in group["arms"]]
        scheduling = {}
        document.setdefault("scheduling", []).append(scheduling)
        options = dict(labels=[arm["label"] for arm in group["arms"]],
            concurrency=document["concurrency"], capability_snapshot=document.get("capability_snapshot"),
            scheduling_report=scheduling, initial_records=[records[index] for index in indices],
            deadline=deadline, fetch_metrics=fetch_metrics,
            on_event=lambda kind, payload: progress(indices, kind, payload), **multi)
        if launching:
            produced = guarded_sim.simulate([expression for expression, _ in group["pairs"]],
                group["settings"], session=session, preflight=preflight,
                force=getattr(args, "allow_lint_errors", False), **options)
        else:
            options["recover_only"] = True
            produced = ml.simulate_alphas(session, group["pairs"], settings=group["settings"], **options)
        with state_lock:
            _save_probe_records(document, target, zip(indices, produced))
        return produced

    def recover_group(session, group):
        if time.monotonic() < deadline and any(
                _probe_needs_recovery(document["rows"][arm["arm_index"]]) for arm in group["arms"]):
            run_group(session, group)

    def work(session):
        _validate_saved_native_owner(session, document)
        account = simulation_capabilities.account_provenance(session)
        fingerprint = account.get("fingerprint")
        matched = _matching_preflight_deferrals(document, fingerprint)
        deferred_preflights.clear()
        deferred_preflights.update(matched)
        document.setdefault("preflight", [])
        save()

        def launches(group):
            return any(_submission_state(records[arm["arm_index"]]) == "not_submitted"
                       for arm in group["arms"])

        ordered = sorted(((launches(group), group) for group in groups.values()),
                         key=lambda item: (item[0], deferred_preflights.get(
                             item[1]["arms"][0]["label"], {}).get("observed_at", 0)))
        field_retry_at = max((item.get("retry_at", 0) for item in deferred_preflights.values()
                              if item.get("code") == "RATE_LIMITED"), default=0)

        def group_retry_at(group):
            prior = deferred_preflights.get(group["arms"][0]["label"], {})
            return max(field_retry_at, prior.get("retry_at", 0))

        last_launch = max((index for index, (launching, group) in enumerate(ordered)
                           if launching and group_retry_at(group) <= time.time()), default=-1)
        launch_limit = None
        capabilities_ready = False
        slots_reconciled = False
        deferred_metrics = []
        for position, (launching, group) in enumerate(ordered):
            if time.monotonic() >= deadline:
                break
            preflight = None
            if launching:
                if group_retry_at(group) > time.time():
                    recover_group(session, group)
                    continue
                retry_at = simulation_slots.submission_retry_at(account)
                deferred = None
                if retry_at is not None:
                    deferred = {
                        "state": "deferred", "reason": "submission_cooldown",
                        "submission_retry_at": retry_at,
                        "submission_retry_times": simulation_slots.time_zones(retry_at),
                    }
                else:
                    if not capabilities_ready:
                        # Recovery and cooled launches need no fresh OPTIONS or catalogs.
                        document["capability_snapshot"] = _invocation_capabilities(session, args, deadline=deadline)
                        plan = ml.concurrency_plan(session, document["concurrency"], document["capability_snapshot"])
                        launch_limit = plan["effective"]
                        if multi:
                            launch_limit = min(launch_limit, simulation_multi.CONSULTANT_PARENT_LIMIT)
                        capabilities_ready = True
                if deferred is None and launch_limit:
                    accepted = simulation_slots.confirmed_accepted_count(account)
                    if accepted is not None and accepted >= launch_limit and not slots_reconciled:
                        slots_reconciled = True
                        reconciliation = ml.recover_accepted_slots(session, account, deadline=deadline)
                        document.setdefault("scheduling", []).append({
                            "reason": "accepted_slot_reconciliation", **reconciliation})
                        accepted = simulation_slots.confirmed_accepted_count(account)
                    if accepted is not None and accepted >= launch_limit:
                        deferred = {
                            "state": "deferred", "reason": "shared_slots_occupied",
                            "confirmed_accepted_slots": accepted, "effective_limit": launch_limit,
                        }
                if deferred is not None:
                    document.setdefault("scheduling", []).append(deferred)
                    recover_group(session, group)
                    continue
                label = group["arms"][0]["label"]
                try:
                    preflight = _preflight_lint(session, group["pairs"], group["settings"], args,
                                                deadline=deadline, proof_cache=proof_cache)
                except FieldEvidenceRefreshError as exc:
                    evidence = exc.details["field_catalog"]
                    catalogs = evidence.get("catalogs") or []
                    observed_at = time.time()
                    attempts = deferred_preflights.get(label, {}).get("attempts", 0)
                    attempts = (attempts if type(attempts) is int and attempts >= 0 else 0) + 1
                    server_retry_at = max((row["retry_at"] for row in catalogs
                        if type(row.get("retry_at")) in (int, float) and math.isfinite(row["retry_at"])), default=0)
                    retry_at = max(server_retry_at, observed_at + min(300, 15 * 2 ** min(attempts - 1, 5)))
                    deferred_preflights[label] = {
                        "labels": [arm["label"] for arm in group["arms"]],
                        "code": exc.code, "message": exc.message, "hint": exc.hint,
                        "observed_at": observed_at, "retry_at": retry_at, "attempts": attempts,
                        "account_fingerprint": fingerprint,
                        "request_fingerprint": _request_fingerprint(group["arms"]),
                        "scope": evidence.get("scope"), "required_fields": evidence.get("required_fields"),
                        "catalogs": [row for row in catalogs if row.get("state") != "verified"],
                    }
                    document["preflight_deferred"] = deferred_preflights
                    save()
                    recover_group(session, group)
                    if exc.code == "RATE_LIMITED":
                        field_retry_at = retry_at
                        break
                    continue
                deferred_preflights.pop(label, None)
                document["preflight"].append(preflight)
                save()
            if time.monotonic() >= deadline:
                break
            fetch_metrics = position >= last_launch
            produced = run_group(session, group, launching=launching, preflight=preflight,
                                 fetch_metrics=fetch_metrics)
            if not fetch_metrics:
                waiting = [(arm, pair) for arm, pair, record in zip(group["arms"], group["pairs"], produced)
                           if record.get("alpha_id") and record.get("metrics_pending")
                           and not record.get("progress_url")]
                if waiting:
                    arms, pairs = zip(*waiting)
                    deferred_metrics.append(group if multi else
                        {"settings": group["settings"], "arms": arms, "pairs": pairs})
            if launching and any(
                (record.get("progress_url") and not record.get("platform_stall"))
                or record.get("status") in {"QUEUED", "UNKNOWN_SUBMISSION"}
                or (record.get("status") == "PENDING"
                    and not (record.get("alpha_id") and record.get("metrics_pending")))
                for record in produced
            ):
                break
        for group in deferred_metrics:
            if time.monotonic() >= deadline:
                break
            run_group(session, group)
        _probe_halves(session, records, deadline=deadline,
                      defer_quick_pnl=getattr(args, "defer_quick_pnl", False))

    document["concurrency"] = _requested_concurrency(args, document)
    save()
    if groups:
        with_session(args, work, deadline=deadline)
    _probe_reconcile(document)
    save()
    return _probe_response(document, target, summary=getattr(args, "summary", False))


def _run_probe(args, spec, name, groups, design, gate, target):
    arms = sorted([arm for group in groups.values() for arm in group["arms"]], key=lambda arm: arm["arm_index"])
    document = {"format": "probe-batch", "version": 2, "spec": str(args.spec), "name": name,
        "track": spec["track"], "routes": _probe_routes(spec["track"], arms),
        **{key: spec[key] for key in _PROBE_CONTEXT_FIELDS if key in spec},
        **_multi_options(args),
        "run_id": str(uuid.uuid4()), "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "request_fingerprint": _request_fingerprint(arms), "arm_order": [arm["label"] for arm in arms],
        "arms": arms, "design": design, "gate": gate, "cost_bps": getattr(args, "cost_bps", None),
        "recording_policy": {"enabled": not getattr(args, "no_record", False),
            "registry": str(Path(getattr(args, "registry", None) or alpha_registry.default_registry_path()).resolve())},
        "records": [{"expression": arm["expression"], "decay": arm["settings"]["decay"],
                     "settings": dict(arm["settings"]), "mechanism": arm["label"], "status": "QUEUED",
                     "role": arm.get("role"),
                     "alpha_id": None, "metrics": None, "submission_attempted": False} for arm in arms]}
    return _execute_probe(args, document, target, groups)


def _cmd_probe_resume(args):
    _reject_saved_overrides(args)
    changing = ("spec", "name", "batch_path", "registry", "cost_bps", "region", "universe",
                "instrument_type", "neutralization", "decay", "delay", "truncation",
                "pasteurization", "nan_handling", "test_period", "force", "no_record")
    if any(getattr(args, key, None) is not None and getattr(args, key) is not False for key in changing):
        raise CliError("USAGE", "--resume uses saved requests and recording policy; parameters cannot change",
                       "pass only `probe --resume BATCH.json` (plus optional --batch-size / --max-wait-seconds / --dry-run)")
    path, document = _load_probe_batch(args.resume)
    protect_output(args, path)

    def groups_for(saved):
        groups = {}
        native_members = {index for indices in _native_probe_groups(saved) for index in indices}
        for arm, record in zip(saved["arms"], saved["records"]):
            if record.get("multi_request_id"):
                if arm["arm_index"] not in native_members:
                    continue
                state = "native_parent"
            else:
                if _terminal_probe_without_alpha(record) or _has_finished_result(record) or record.get("platform_stall"):
                    continue
                _selection_call(simulation_slots.restore_record, record)
                state = _submission_state(record)
                if state == "unknown_submission":
                    continue
            if not arm.get("settings") or not arm.get("expression"):
                raise CliError("INVALID_INPUT", "legacy batch lacks exact requests; cannot resume",
                               "use `probe --recover` to read already-accepted jobs, or run a new spec")
            if state == "not_submitted" and ml.resolve_settings(arm["settings"]) != arm["settings"]:
                raise CliError("INVALID_INPUT", "legacy batch lacks complete resolved settings; cannot start a new POST",
                               "use `probe --recover` for existing tasks or draft a new spec")
            group = groups.setdefault((_settings_signature(arm["settings"]), state),
                                      {"settings": arm["settings"], "arms": [], "pairs": []})
            group["arms"].append(arm)
            group["pairs"].append((arm["expression"], arm["settings"].get("decay")))
        return groups

    if getattr(args, "dry_run", False):
        document["concurrency"] = _requested_concurrency(args, document)
        groups = groups_for(document)
        multi = _multi_options(args, document)
        requests = []
        if multi:
            for (_signature, state), group in groups.items():
                if state == "not_submitted":
                    _records, _scheduling, group_requests = _preview_probe_group(
                        args, group, document["concurrency"], multi)
                    requests.extend(group_requests)
        _probe_document_update(document, path)
        return {**_probe_response(document, path, summary=getattr(args, "summary", False)), "dry_run": True, "resume": True,
                **({"multi_requests": requests} if multi else {}),
                "continuing": [arm["label"] for group in groups.values() for arm in group["arms"]],
                "blocked_unknown": [arm["label"] for arm, record in zip(document["arms"], document["records"])
                                    if _submission_state(record) == "unknown_submission"]}
    try:
        with cache_store.file_lock(str(path) + ".lock", timeout=0):
            path, document = _load_probe_batch(path)
            return _execute_probe(args, document, path, groups_for(document))
    except cache_store.LockTimeout as exc:
        raise CliError("SERVICE_ERROR", "this probe batch is already being updated",
                       "inspect the existing writer; keep this batch and its lock",
                       details=_checkpoint_lock_details(path)) from exc
