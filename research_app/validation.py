"""Expression lint commands and simulation preflight checks."""

from __future__ import annotations

import ast
import copy
import hashlib
from pathlib import Path
import re
import threading

import cache_store
import expression_lint
import expression_units
import fastexpr_ast
import field_contract
import machine_lib as ml
import mechanism_identity
import physics_lint
import research_config as config_io
import research_paths
import simulation_capabilities
import workspace_db

from . import capabilities
from .capabilities import cached_field_scope
from .runtime import CliError, collect_alphas, merge_settings, with_session

_FIELD_DATASET_PREFIXES = {
    "fnd": "fundamental",
    "anl": "analyst",
    "snt": "sentiment",
    "mdl": "model",
    "pv": "pv",
    "opt": "option",
    "nws": "news",
    "ins": "insiders",
    "inst": "institutions",
    "mcro": "macro",
    "oth": "other",
    "rsk": "risk",
    "shrt": "shortinterest",
    "ern": "earnings",
    "soc": "socialmedia",
    "imb": "imbalance",
}
_FIELD_PREFIX_RE = re.compile(r"^([a-z]+)(\d+)_", re.IGNORECASE)


def infer_datasets_for_fields(fields, *, field_meta=None, explicit_dataset=None) -> set[str]:
    """Resolve lowercased dataset IDs for *fields* from catalog metadata, explicit spec dataset, or BRAIN field prefix."""
    out: set[str] = set()
    if explicit_dataset:
        if isinstance(explicit_dataset, (list, tuple, set, frozenset)):
            for item in explicit_dataset:
                if item and str(item).strip():
                    out.add(str(item).strip().lower())
        elif str(explicit_dataset).strip():
            out.add(str(explicit_dataset).strip().lower())
    fmeta = field_meta or {}
    for raw_fid in fields or ():
        fid = str(raw_fid or "").strip()
        if not fid or fid.lower() in physics_lint.GROUPING_FIELDS:
            continue
        meta = fmeta.get(fid)
        ds = getattr(meta, "dataset", "") if meta is not None else ""
        if ds:
            out.add(str(ds).strip().lower())
            continue
        m = _FIELD_PREFIX_RE.match(fid)
        if m:
            base = _FIELD_DATASET_PREFIXES.get(m.group(1).lower())
            if base:
                out.add(f"{base}{m.group(2)}")
    return out


_BEHAVIORAL_CACHE_LOCK = threading.Lock()
_BEHAVIORAL_HISTORY_CACHE: dict[str, dict] = {}
_BEHAVIORAL_HEAD_BYTES = 4096
_COOLING_MIN_TRIALS = 12
_COOLING_RECENT_WINDOW = 6
_COOLING_MIN_GAIN = 0.05


def _behavioral_scope_tags(datasets: set[str], data_fields: list[str]) -> list[str]:
    """Return specific dataset- and field-set scope keys without cross-dataset wildcard pooling."""
    tags: list[str] = []
    if datasets:
        tags.append(f"ds:{'+'.join(sorted(datasets))}")
    if data_fields:
        tags.append(f"fields:{','.join(sorted(set(data_fields)))}")
    return tags


def _load_behavioral_history(rdir: Path) -> dict:
    """Scan local ledger history incrementally for sunk-cost plateau cells and tested <=3-op baselines."""
    import json
    import math
    import os
    import pickle
    from . import pp_budget, stats

    reg_path = rdir / "alpha-registry.jsonl"
    try:
        st = reg_path.stat()
        cur_mtime = int(st.st_mtime_ns)
        cur_size = int(st.st_size)
    except OSError:
        return {"has_history": False, "completed_count": 0, "cooling_cells": {}, "simple_tested_fields": set(), "proven_scopes": set()}

    cache_key = str(reg_path)
    disk_cache_path = rdir / "cache" / "behavioral_history_v1.pkl"
    with _BEHAVIORAL_CACHE_LOCK:
        cached = _BEHAVIORAL_HISTORY_CACHE.get(cache_key)
        if (
            cached is not None
            and cached["mtime_ns"] == cur_mtime
            and cached["offset"] == cur_size
            and "proven_scopes" in (cached.get("result") or {})
        ):
            return cached["result"]

    if cached is None and cur_size > 1_000_000 and disk_cache_path.is_file():
        try:
            with disk_cache_path.open("rb") as dfh:
                disk_obj = pickle.load(dfh)
            if isinstance(disk_obj, dict) and isinstance(disk_obj.get("offset"), int) and isinstance(disk_obj.get("by_aid"), dict):
                with _BEHAVIORAL_CACHE_LOCK:
                    if cache_key not in _BEHAVIORAL_HISTORY_CACHE:
                        _BEHAVIORAL_HISTORY_CACHE[cache_key] = disk_obj
                    cached = _BEHAVIORAL_HISTORY_CACHE[cache_key]
                if (
                    cached["mtime_ns"] == cur_mtime
                    and cached["offset"] == cur_size
                    and isinstance(cached.get("result"), dict)
                    and "proven_scopes" in cached["result"]
                ):
                    return cached["result"]
        except Exception:
            cached = None

    try:
        with reg_path.open("rb") as fh:
            head_bytes = fh.read(_BEHAVIORAL_HEAD_BYTES)
    except OSError:
        return {"has_history": False, "cooling_cells": {}, "simple_tested_fields": set()}
    cur_head_hash = hashlib.sha256(head_bytes).hexdigest()

    with _BEHAVIORAL_CACHE_LOCK:
        cached = _BEHAVIORAL_HISTORY_CACHE.get(cache_key)
        can_append = False
        if cached is not None and cur_size >= cached["offset"]:
            old_off = cached["offset"]
            if old_off == 0:
                can_append = True
            elif old_off >= _BEHAVIORAL_HEAD_BYTES:
                can_append = cached["head_sha256"] == cur_head_hash
            else:
                can_append = hashlib.sha256(head_bytes[:old_off]).hexdigest() == cached["head_sha256"]

        if can_append and cached is not None:
            start_offset = int(cached["offset"])
            by_aid: dict[str, tuple[str, str, str, float, str]] = dict(cached["by_aid"])
            order: list[str] = list(cached["order"])
            parse_cache: dict[str, tuple[list[str], int, str]] = dict(cached["parse_cache"])
        else:
            start_offset = 0
            by_aid = {}
            order = []
            parse_cache = {}

    effective_offset = start_offset
    if cur_size > start_offset:
        try:
            with reg_path.open("rb") as fh:
                fh.seek(start_offset)
                remaining = cur_size - start_offset
                while remaining > 0:
                    raw_line = fh.readline(min(remaining, 16 * 1024 * 1024))
                    if not raw_line:
                        break
                    if not raw_line.endswith(b"\n"):
                        # Stop before an incomplete trailing line being written concurrently.
                        break
                    effective_offset += len(raw_line)
                    remaining -= len(raw_line)
                    if not raw_line.strip():
                        continue
                    try:
                        row = json.loads(raw_line)
                    except ValueError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    aid = str(row.get("alpha_id") or row.get("key") or "").strip()
                    if not aid or aid.startswith("failure:"):
                        continue
                    setg = row.get("settings") if isinstance(row.get("settings"), dict) else {}
                    lang = setg.get("language") or row.get("language")
                    if ml.is_python_language(lang):
                        continue
                    expr = str(row.get("expression") or row.get("expr") or "").strip()
                    if not expr:
                        continue
                    status_up = str(row.get("status") or "").upper()
                    if status_up in {"ERROR", "FAILED", "CANCELLED"}:
                        continue
                    met = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
                    oos = row.get("out_of_sample") if isinstance(row.get("out_of_sample"), dict) else {}
                    tr = oos.get("train") if isinstance(oos.get("train"), dict) else {}
                    sh_val = None
                    for cand in (tr.get("sharpe"), met.get("sharpe"), row.get("train_sharpe"), row.get("sharpe")):
                        if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(float(cand)):
                            sh_val = float(cand)
                            break
                    if sh_val is None:
                        continue
                    reg = str(setg.get("region") or row.get("region") or "USA").upper()
                    raw_ds = row.get("dataset")
                    ds_str = (
                        raw_ds.strip()
                        if isinstance(raw_ds, str)
                        else (str(raw_ds.get("id") or "").strip() if isinstance(raw_ds, dict) else "")
                    )
                    if aid not in by_aid:
                        order.append(aid)
                    by_aid[aid] = (expr, reg, status_up, sh_val, ds_str)
        except OSError:
            return {"has_history": False, "cooling_cells": {}, "simple_tested_fields": set()}

    cell_trials: dict[tuple[str, str, str], list[tuple[float, str]]] = {}
    simple_tested_fields: set[tuple[str, str]] = set()
    completed_count = len(by_aid)

    for aid in order:
        expr, reg, status_up, sh_val, ds_str = by_aid[aid]
        cached_expr = parse_cache.get(expr)
        if cached_expr is None:
            try:
                prog = fastexpr_ast.parse(expr)
                dfields = pp_budget.data_fields(prog)
                c_ops = int(pp_budget.operator_usage(prog)["charged"])
                skel = fastexpr_ast.skeleton(prog)
                skel_h = f"skel1:{hashlib.sha256(skel.encode('utf-8')).hexdigest()[:16]}" if skel else ""
            except (fastexpr_ast.ParseError, RecursionError):
                dfields = []
                c_ops = 99
                skel_h = ""
            cached_expr = (dfields, c_ops, skel_h)
            parse_cache[expr] = cached_expr
        dfields, c_ops, skel_h = cached_expr

        if c_ops <= 3:
            for fid in dfields:
                simple_tested_fields.add((reg, fid))

        if skel_h:
            ds_inferred = infer_datasets_for_fields(dfields, explicit_dataset=ds_str or None)
            for scope_tag in _behavioral_scope_tags(ds_inferred, dfields):
                cell_trials.setdefault((reg, scope_tag, skel_h), []).append((sh_val, status_up))

    cooling_cells: dict[tuple[str, str, str], dict] = {}
    proven_scopes: set[tuple[str, str]] = set()
    for (reg, scope_tag, skel_h), trials in cell_trials.items():
        if any(st_code in {"ACTIVE", "SUBMITTED"} or abs(s) >= 0.90 for s, st_code in trials):
            proven_scopes.add((reg, scope_tag))
        n_t = len(trials)
        if n_t < _COOLING_MIN_TRIALS:
            continue
        bar = stats.regular_sharpe_bar(reg)
        if any(st_code in {"ACTIVE", "SUBMITTED"} or s >= bar for s, st_code in trials):
            continue
        prior_max = max(s for s, _ in trials[:-_COOLING_RECENT_WINDOW])
        recent_max = max(s for s, _ in trials[-_COOLING_RECENT_WINDOW:])
        gain = recent_max - prior_max
        if gain < _COOLING_MIN_GAIN:
            cooling_cells[(reg, scope_tag, skel_h)] = {
                "n_trials": n_t,
                "max_sharpe": round(max(prior_max, recent_max), 3),
                "prior_max_sharpe": round(prior_max, 3),
                "recent_max_sharpe": round(recent_max, 3),
                "recent_gain": round(gain, 4),
            }

    result = {
        "has_history": completed_count > 0,
        "completed_count": completed_count,
        "cooling_cells": cooling_cells,
        "simple_tested_fields": simple_tested_fields,
        "proven_scopes": proven_scopes,
    }
    stored_head_hash = (
        cur_head_hash
        if effective_offset >= _BEHAVIORAL_HEAD_BYTES
        else hashlib.sha256(head_bytes[:effective_offset]).hexdigest()
    )
    cache_entry = {
        "mtime_ns": cur_mtime if effective_offset == cur_size else -1,
        "offset": effective_offset,
        "head_sha256": stored_head_hash,
        "by_aid": by_aid,
        "order": order,
        "parse_cache": parse_cache,
        "result": result,
    }
    with _BEHAVIORAL_CACHE_LOCK:
        if len(_BEHAVIORAL_HISTORY_CACHE) > 16:
            _BEHAVIORAL_HISTORY_CACHE.clear()
        _BEHAVIORAL_HISTORY_CACHE[cache_key] = cache_entry
    if cur_size > 1_000_000 and effective_offset > start_offset:
        try:
            disk_cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = disk_cache_path.with_suffix(f".pkl.{os.getpid()}.tmp")
            with tmp_path.open("wb") as dfh:
                pickle.dump(cache_entry, dfh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_path, disk_cache_path)
        except Exception:
            pass
    return result


def load_epistemic_context(research_dir=None, *, check_beliefs: bool = True) -> dict:
    """Load active SQLite `beliefs`, `scope_leases`, and behavioral cooling history once per pass (zero HTTP)."""
    rdir = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    active_beliefs: list[dict] = []
    active_leases_by_key: dict[tuple[str, str, int, str], dict] = {}
    if workspace_db.db_path(rdir).exists():
        if check_beliefs:
            active_beliefs = workspace_db.list_beliefs(
                status="ACTIVE", evaluate_reopen=True, limit=500, research_dir=rdir
            )
        for lease in workspace_db.list_scope_leases(active_only=True, limit=500, research_dir=rdir):
            lkey = (
                str(lease["region"]).upper(),
                str(lease["universe"]).upper(),
                int(lease["delay"]),
                str(lease["dataset_id"]).lower(),
            )
            active_leases_by_key[lkey] = lease
    behavioral = (
        _load_behavioral_history(rdir)
        if check_beliefs
        else {"has_history": False, "cooling_cells": {}, "simple_tested_fields": set()}
    )
    return {
        "research_dir": rdir,
        "active_beliefs": active_beliefs,
        "active_leases_by_key": active_leases_by_key,
        "behavioral": behavioral,
    }


def evaluate_epistemic_guard(
    expression: str,
    settings: dict | None,
    *,
    explicit_dataset=None,
    family: str = "",
    is_control: bool = False,
    field_meta=None,
    declared_fields=None,
    epistemic_ctx: dict | None = None,
    ignore_beliefs: bool = False,
    respect_leases: bool = False,
    lease_owner: str | None = None,
    has_simple_peer: bool = False,
    research_dir=None,
) -> dict:
    """Check one arm against active SQLite `beliefs`, peer `scope_leases`, and behavioral cooling/simplicity guards."""
    if is_control:
        return {"errors": [], "warnings": [], "datasets": set()}
    ctx = (
        epistemic_ctx
        if epistemic_ctx is not None
        else load_epistemic_context(research_dir, check_beliefs=not ignore_beliefs)
    )
    active_beliefs = ctx.get("active_beliefs") or []
    active_leases_by_key = ctx.get("active_leases_by_key") or {}
    behavioral = ctx.get("behavioral") or {}
    cooling_cells = behavioral.get("cooling_cells") or {}
    has_history = bool(behavioral.get("has_history"))
    simple_tested_fields = behavioral.get("simple_tested_fields") or set()

    if (ignore_beliefs or (not active_beliefs and not cooling_cells)) and not active_leases_by_key and not has_history:
        return {"errors": [], "warnings": [], "datasets": set()}

    setg = settings if isinstance(settings, dict) else {}
    reg = str(setg.get("region") or "USA").upper()
    univ = str(setg.get("universe") or "TOP3000").upper()
    try:
        delay = int(setg.get("delay") if setg.get("delay") is not None else 1)
    except (TypeError, ValueError):
        delay = 1
    lang = setg.get("language")

    parsed_prog = None
    if declared_fields is not None:
        fields = list(declared_fields)
    elif ml.is_python_language(lang):
        fields = list(_parse_python_source(expression, lookback=setg.get("lookback")).get("declared_fields") or [])
    else:
        try:
            parsed_prog = fastexpr_ast.parse(expression)
            fields = sorted(fastexpr_ast.field_names(parsed_prog))
        except (fastexpr_ast.ParseError, RecursionError):
            fields = []

    arm_datasets = infer_datasets_for_fields(fields, field_meta=field_meta, explicit_dataset=explicit_dataset)
    errors: list[dict] = []
    warnings: list[dict] = []
    skel_h = mechanism_identity.skeleton_hash(expression, lang) or ""

    if not ignore_beliefs and active_beliefs:
        bmatch = workspace_db.match_blocking_belief(
            region=reg,
            universe=univ,
            delay=delay,
            dataset_ids=arm_datasets,
            skeleton_hash=skel_h,
            family=str(family or "").strip(),
            active_beliefs=active_beliefs,
        )
        if bmatch is not None:
            bel = bmatch["belief"]
            if bmatch["blocked"]:
                errors.append({
                    "code": "epistemic_belief_closed",
                    "severity": "error",
                    "belief_id": bel["belief_id"],
                    "verdict": bel["verdict"],
                    "belief_reason": bel.get("reason"),
                    "evidence_run_ids": bel.get("evidence_run_ids"),
                    "reopen_when": bel.get("reopen_when"),
                    "message": (
                        f"blocked by active epistemic belief {bel['belief_id']} "
                        f"(verdict={bel['verdict']}: {bel.get('reason') or 'closed direction'})"
                    ),
                })
            elif bmatch.get("reopen_ready"):
                warnings.append({
                    "code": "belief_reopen_ready",
                    "severity": "warning",
                    "belief_id": bel["belief_id"],
                    "triggers": bmatch["triggers"],
                    "message": f"belief {bel['belief_id']} is eligible for reopening via {bmatch['triggers']}",
                })

    data_fields_clean = [f for f in fields if f.lower() not in physics_lint.GROUPING_FIELDS]
    if not ml.is_python_language(lang):
        from . import pp_budget

        if parsed_prog is None:
            try:
                parsed_prog = fastexpr_ast.parse(expression)
            except (fastexpr_ast.ParseError, RecursionError):
                parsed_prog = None
        if parsed_prog is not None:
            data_fields_clean = pp_budget.data_fields(parsed_prog)

    if not ignore_beliefs and cooling_cells and skel_h and not errors:
        cool_hit = None
        matched_scope = ""
        for scope_tag in _behavioral_scope_tags(arm_datasets, data_fields_clean):
            cand_hit = cooling_cells.get((reg, scope_tag, skel_h))
            if cand_hit is not None:
                cool_hit = cand_hit
                matched_scope = scope_tag[3:] if scope_tag.startswith("ds:") else scope_tag
                break
        if cool_hit is not None:
            errors.append({
                "code": "diminishing_returns_cooling",
                "severity": "error",
                "dataset": matched_scope,
                "skeleton_hash": skel_h,
                "n_trials": cool_hit["n_trials"],
                "max_sharpe": cool_hit["max_sharpe"],
                "recent_gain": cool_hit["recent_gain"],
                "message": (
                    f"sunk-cost circuit breaker: ({reg}, {matched_scope}, skeleton={skel_h[:10]}) has "
                    f"{cool_hit['n_trials']} trials with 0 passes (best S={cool_hit['max_sharpe']}, "
                    f"last {_COOLING_RECENT_WINDOW} gain={cool_hit['recent_gain']:+.3f} < {_COOLING_MIN_GAIN}); "
                    f"switch mechanism or open a `labs` diagnostic ticket (pass --ignore-beliefs to override)"
                ),
            })

    if has_history and not has_simple_peer and not ml.is_python_language(lang) and parsed_prog is not None:
        from . import pp_budget

        c_ops = int(pp_budget.operator_usage(parsed_prog)["charged"])
        untested = [f for f in data_fields_clean if (reg, f) not in simple_tested_fields]
        if c_ops >= 6 and untested:
            warnings.append({
                "code": "complexity_without_simple_baseline",
                "severity": "warning",
                "charged_operators": c_ops,
                "untested_fields": untested,
                "message": (
                    f"Occam baseline contrast: expression uses {c_ops} charged operators on field(s) {untested} "
                    f"with no <=3-op simple baseline in ledger; include a <=3-op control arm to verify marginal op value"
                ),
            })

    if active_leases_by_key and arm_datasets:
        peer_lease = None
        for ds_id in sorted(arm_datasets):
            hit_lease = active_leases_by_key.get((reg, univ, delay, ds_id))
            if hit_lease is not None and (not lease_owner or hit_lease["owner_id"] != lease_owner):
                peer_lease = hit_lease
                break
        if peer_lease is not None:
            msg = (
                f"dataset '{peer_lease['dataset_id']}' in {reg}/{univ}/D{delay} is currently leased "
                f"by '{peer_lease['owner_id']}' ({peer_lease['ttl_remaining_seconds']}s left)"
            )
            if respect_leases:
                errors.append({
                    "code": "scope_leased_by_peer",
                    "severity": "error",
                    "dataset": peer_lease["dataset_id"],
                    "holder": peer_lease["owner_id"],
                    "ttl_remaining_seconds": peer_lease["ttl_remaining_seconds"],
                    "message": msg,
                })
            else:
                warnings.append({
                    "code": "scope_leased_by_peer",
                    "severity": "warning",
                    "dataset": peer_lease["dataset_id"],
                    "holder": peer_lease["owner_id"],
                    "ttl_remaining_seconds": peer_lease["ttl_remaining_seconds"],
                    "message": msg,
                })

    return {"errors": errors, "warnings": warnings, "datasets": arm_datasets}


def _collect_matching_field_rows(
    payload: list,
    by_id: dict[str, dict],
    *,
    reg: str,
    univ: str,
    delay: int,
    wanted_fields: set[str] | None = None,
) -> None:
    """Merge matching field rows for `(reg, univ, delay)` into `by_id`."""
    for row in payload:
        if not isinstance(row, dict):
            continue
        fid = row.get("id")
        if not isinstance(fid, str) or not fid or fid in by_id:
            continue
        if wanted_fields is not None and fid not in wanted_fields:
            continue
        if reg and row.get("region") and str(row["region"]).upper() != reg:
            continue
        if univ and row.get("universe") and str(row["universe"]).upper() != univ:
            continue
        if row.get("delay") is not None and int(row["delay"]) != delay:
            continue
        by_id[fid] = dict(row)


def _targeted_datafield_cache_paths(
    df_dir: Path,
    *,
    reg: str,
    univ: str,
    delay: int,
    dataset_ids: set[str],
) -> list[Path]:
    """Locate exact cached datafield snapshot paths for `dataset_ids` in O(1) without scanning all files."""
    digests: set[str] = set()
    for ds_id in sorted(dataset_ids):
        for lim in (None, 20, 25, 30, 40, 50, 60, 80, 100, 120, 200, 500):
            params = {
                "instrumentType": "EQUITY",
                "region": reg,
                "delay": delay,
                "universe": univ,
                "dataset": ds_id,
                "search": "",
                "type": None,
                "limit": lim,
            }
            digests.add(ml.metadata_cache_path("datafields", params).stem)
    matched: list[Path] = []
    try:
        for entry in sorted(df_dir.iterdir()):
            name = entry.name
            if name.startswith(".") or name.endswith(".meta.json"):
                continue
            if entry.suffix not in {".parquet", ".json"}:
                continue
            stem = entry.stem
            tail = stem.rsplit("-", 1)[-1]
            if tail in digests:
                matched.append(entry)
    except OSError:
        return []
    return matched


def load_offline_physics_context(
    settings=None,
    *,
    records=None,
    dataset_ids=None,
    field_ids=None,
    research_dir=None,
) -> dict:
    """Hydrate offline field physics metadata and live pyramid multipliers with zero HTTP calls."""
    rdir = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    setg = settings if isinstance(settings, dict) else {}
    reg = str(setg.get("region") or "").strip().upper()
    univ = str(setg.get("universe") or "").strip().upper()
    try:
        delay = int(setg.get("delay") if setg.get("delay") is not None else 1)
    except (TypeError, ValueError):
        delay = 1

    pyr_mults: dict[str, float] = {}
    pyr_doc, pyr_err = cache_store.load_json(rdir / "pyramid-gaps-live.json")
    if not pyr_err and isinstance(pyr_doc, dict) and isinstance(pyr_doc.get("multipliers"), dict):
        for k, v in pyr_doc["multipliers"].items():
            if isinstance(v, (int, float)):
                pyr_mults[str(k).upper()] = float(v)

    ds_meta: dict[str, dict] = {}
    ds_dir = rdir / "cache" / "metadata" / "datasets"
    if ds_dir.is_dir():
        for ds_file in sorted(ds_dir.glob("*.json")):
            if ds_file.name.endswith(".meta.json"):
                continue
            raw_ds, err = cache_store.load_json(ds_file)
            if err or not isinstance(raw_ds, dict):
                continue
            payload = raw_ds.get("data") if "data" in raw_ds else raw_ds.get("payload")
            rows = payload if isinstance(payload, list) else (raw_ds.get("results") if isinstance(raw_ds.get("results"), list) else [])
            for item in rows:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                if reg and item.get("region") and str(item["region"]).upper() != reg:
                    continue
                if item.get("delay") is not None and int(item["delay"]) != delay:
                    continue
                ds_id = str(item["id"]).strip().lower()
                ds_meta[ds_id] = item

    wanted_fields = {str(f).strip() for f in (field_ids or ()) if str(f).strip()} or None
    wanted_datasets = {str(d).strip().lower() for d in (dataset_ids or ()) if str(d).strip()}

    by_id: dict[str, dict] = {}
    for row in records or ():
        if isinstance(row, dict) and row.get("id"):
            by_id[str(row["id"])] = dict(row)

    # Fast path 1: single scoped capability snapshot (1 file read)
    if reg and univ and (wanted_fields is None or not wanted_fields.issubset(by_id)):
        try:
            scoped = cached_field_scope(setg)
            scoped_rows = scoped.get("records") if isinstance(scoped, dict) else None
            if isinstance(scoped_rows, (list, tuple)) and scoped_rows:
                _collect_matching_field_rows(
                    list(scoped_rows),
                    by_id,
                    reg=reg,
                    univ=univ,
                    delay=delay,
                    wanted_fields=wanted_fields,
                )
        except Exception:  # noqa: BLE001
            pass

    df_dir = rdir / "cache" / "metadata" / "datafields"
    # Fast path 2: targeted per-dataset cache files (avoids reading thousands of unrelated snapshots)
    if df_dir.is_dir() and wanted_datasets and reg and univ and (wanted_fields is None or not wanted_fields.issubset(by_id)):
        for snap_path in _targeted_datafield_cache_paths(
            df_dir, reg=reg, univ=univ, delay=delay, dataset_ids=wanted_datasets
        ):
            try:
                payload, _ = ml.read_cached_field_snapshot(str(snap_path))
            except Exception:  # noqa: BLE001
                continue
            if isinstance(payload, list):
                _collect_matching_field_rows(
                    payload,
                    by_id,
                    reg=reg,
                    univ=univ,
                    delay=delay,
                    wanted_fields=wanted_fields,
                )
            if wanted_fields is not None and wanted_fields.issubset(by_id):
                break

    # Fallback: full directory scan only if required fields are still missing (skipping .meta.json)
    need_full_scan = df_dir.is_dir() and (
        (wanted_fields is None and not wanted_datasets and not by_id)
        or (wanted_fields is not None and not wanted_fields.issubset(by_id))
    )
    if need_full_scan:
        for snap_path in sorted(df_dir.iterdir()):
            if snap_path.name.startswith(".") or snap_path.name.endswith(".meta.json"):
                continue
            if snap_path.suffix not in {".parquet", ".json"}:
                continue
            try:
                payload, _ = ml.read_cached_field_snapshot(str(snap_path))
            except Exception:  # noqa: BLE001
                continue
            if not isinstance(payload, list):
                continue
            _collect_matching_field_rows(
                payload,
                by_id,
                reg=reg,
                univ=univ,
                delay=delay,
                wanted_fields=wanted_fields,
            )
            if wanted_fields is not None and wanted_fields.issubset(by_id):
                break

    enriched: list[dict] = []
    field_types: dict[str, str] = {}
    for fid, row in by_id.items():
        ds_val = row.get("dataset")
        ds_id = (
            str(ds_val.get("id") or "").strip().lower()
            if isinstance(ds_val, dict)
            else str(ds_val or "").strip().lower()
        )
        if ds_id and ds_id in ds_meta:
            drow = ds_meta[ds_id]
            if not row.get("category") and drow.get("category"):
                row["category"] = drow["category"]
            if row.get("pyramidMultiplier") is None and drow.get("pyramidMultiplier") is not None:
                row["pyramidMultiplier"] = drow["pyramidMultiplier"]
        if isinstance(row.get("type"), str) and row["type"]:
            field_types[fid] = row["type"].upper()
        enriched.append(row)

    field_meta = physics_lint.build_field_physics_map(
        enriched,
        region=reg,
        delay=delay,
        pyramid_multipliers=pyr_mults,
    )
    return {
        "field_meta": field_meta,
        "pyramid_multipliers": pyr_mults,
        "field_types": field_types,
    }


class FieldEvidenceRefreshError(CliError):
    """Temporary lack of required catalog evidence, before any simulation was posted."""


def _python_finding(code, message, severity="error", **location):
    return {"code": code, "message": message, "severity": severity, **location}


def _python_history_warnings(function, data_argument, fields, lookback):
    """Warn on direct access beyond the full window. Warm-up can provide fewer rows."""
    if type(lookback) is not int or lookback < 0:
        return []
    available = lookback + 1
    findings = []
    pending = list(reversed(function.body))
    while pending:
        node = pending.pop()
        # A nested scope can bind its own names. Check the decorated function's body only.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                             ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if getattr(node, "name", None) == data_argument:
                return []
            continue
        if (isinstance(node, ast.Name) and node.id == data_argument
                and isinstance(node.ctx, (ast.Store, ast.Del))):
            return []
        pending.extend(reversed(list(ast.iter_child_nodes(node))))
        if not isinstance(node, ast.Subscript) or not isinstance(node.ctx, ast.Load):
            continue
        field = node.value
        if not (isinstance(field, ast.Attribute) and field.attr in fields
                and isinstance(field.value, ast.Name) and field.value.id == data_argument):
            continue
        bound = node.slice
        slice_access = isinstance(bound, ast.Slice)
        if slice_access:
            if bound.upper is not None or bound.step is not None:
                continue
            bound = bound.lower
        if not (isinstance(bound, ast.UnaryOp) and isinstance(bound.op, ast.USub)
                and isinstance(bound.operand, ast.Constant) and type(bound.operand.value) is int):
            continue
        required = bound.operand.value
        if required <= available:
            continue
        if slice_access:
            code = "python_history_slice_truncated"
            message = f"{field.attr}[-{required}:] requests {required} rows but can return at most {available}"
        else:
            code = "python_history_index_out_of_range"
            message = f"{field.attr}[-{required}] needs {required} rows but can have at most {available}"
        findings.append(_python_finding(
            code, message, "warning", identifier=field.attr, line=node.lineno,
            column=node.col_offset + 1, lookback=lookback, required_rows=required, available_rows=available))
    return findings


def _parse_python_source(source, *, lookback=None):
    """Read the static BRAIN Alpha interface without importing analyst code.

    Literal data declarations allow the online preflight to verify the exact
    submitted field set. Return-array shape and dtype are runtime properties.
    """
    result = {"language": "PYTHON", "expression": source, "declared_fields": None,
              "operator_count": None, "operator_estimate": None, "operators": [],
              "calls": [], "denylist_unverified": [], "details": None,
              "errors": [], "warnings": []}
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        result["errors"].append(_python_finding(
            "python_syntax", getattr(exc, "msg", str(exc)),
            line=getattr(exc, "lineno", None), column=getattr(exc, "offset", None)))
        return result

    names = {"alpha"}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "brain.alphas" and not node.level:
            names.update(alias.asname or alias.name for alias in node.names if alias.name == "alpha")
    decorators = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if isinstance(target, ast.Name) and target.id in names:
                decorators.append((node, decorator))
    if len(decorators) != 1:
        result["errors"].append(_python_finding(
            "python_alpha_entrypoint", "one top-level function must use @alpha(data=[...])"))
        return result

    function, decorator = decorators[0]
    arguments = function.args
    positional = arguments.posonlyargs + arguments.args
    if (len(positional) != 2 or arguments.kwonlyargs
            or arguments.vararg or arguments.kwarg):
        result["errors"].append(_python_finding(
            "python_alpha_signature", "the @alpha function requires exactly two positional arguments",
            line=function.lineno))
    keywords = decorator.keywords if isinstance(decorator, ast.Call) else ()
    fields = [keyword.value for keyword in keywords if keyword.arg == "data"]
    literal = fields[0] if len(fields) == 1 else None
    if (not isinstance(literal, ast.List) or any(keyword.arg is None for keyword in keywords)
            or any(not isinstance(item, ast.Constant) or not isinstance(item.value, str)
                   or not item.value or item.value != item.value.strip() for item in literal.elts)):
        result["errors"].append(_python_finding(
            "python_data_declaration", "declare data in @alpha as a literal list of field names",
            line=decorator.lineno))
        return result

    declared = [item.value for item in literal.elts]
    if "universe" in declared:
        result["errors"].append(_python_finding(
            "python_implicit_field", "data.universe is supplied automatically; remove universe from the data list",
            line=literal.lineno, identifier="universe"))
    else:
        result["declared_fields"] = sorted(set(declared))
    if not result["errors"]:
        result["warnings"].extend(_python_history_warnings(
            function, positional[0].arg, set(declared), lookback))
    return result


def _attach_python_fields(result, known_fields):
    declared = result["declared_fields"]
    state = "unknown"
    if declared == []:
        state = "not_applicable"
    elif declared is not None:
        if known_fields is None:
            result["warnings"].append(_python_finding(
                "python_fields_unverified", "account access to the declared fields has not been verified", "warning"))
        else:
            missing = sorted(set(declared).difference(known_fields))
            state = "unsupported" if missing else "verified"
            result["errors"].extend(_python_finding(
                "unknown_identifier", "declared field is absent from the scoped field catalog",
                identifier=field) for field in missing)
    result["fields_state"] = state
    result["ok"] = not result["errors"]
    return result


def lint_python_source(source, known_fields=None, *, lookback=None):
    """Check the declared fields and literal history access without executing source."""
    return _attach_python_fields(_parse_python_source(source, lookback=lookback), known_fields)


def _python_batch(results, known_fields):
    errors, warnings = [], []
    for result in results:
        _attach_python_fields(result, known_fields)
        errors.extend(dict(item, expression=result["expression"]) for item in result["errors"])
        warnings.extend(dict(item, expression=result["expression"]) for item in result["warnings"])
    return {"ok": not errors, "expressions": len(results), "results": results,
            "errors": errors, "warnings": warnings, "field_contracts": []}


def _preflight_lint(session, pairs, settings, args, capability_snapshot=None, *,
                    deadline=None, proof_cache=None):
    """Require fresh field proofs and check supplied or cached settings evidence."""
    settings = ml.resolve_settings(settings)
    pairs = [[pair[0], pair[1]] if isinstance(pair, (tuple, list))
             else [pair, settings["decay"]] for pair in pairs]
    python = ml.is_python_language(settings.get("language"))
    budget = {} if deadline is None else {"deadline": deadline}
    field_options = dict(budget)
    if proof_cache is not None:
        field_options["proof_cache"] = proof_cache
    snapshot = capability_snapshot if capability_snapshot is not None else getattr(args, "capability_snapshot", None)
    if snapshot is None:
        snapshot = simulation_capabilities.fetch(session, **budget) if python else simulation_capabilities.cached()
    account = simulation_capabilities.account_provenance(session)
    if (not account.get("fingerprint") or not isinstance(snapshot.get("account"), dict)
            or snapshot["account"].get("fingerprint") != account.get("fingerprint")):
        snapshot = {**snapshot, "state": "unknown", "reasons": ["account_mismatch"]}
    requests = [ml.regular_settings_evidence({**settings, "decay": pair[1]}, snapshot) for pair in pairs]
    settings_report = ml.regular_settings_evidence(settings, snapshot) if not requests else {
        **requests[0],
        "state": "unsupported" if any(row["unsupported"] for row in requests) else
                 "unknown" if any(row["state"] == "unknown" for row in requests) else "verified",
        "checked": sorted({key for row in requests for key in row["checked"]}),
        "unsupported": [{**item, "pair_index": index} for index, row in enumerate(requests)
                        for item in row["unsupported"]],
        "unknown": [{**item, "pair_index": index} for index, row in enumerate(requests)
                    for item in row["unknown"]],
        "requests": requests}
    operator_index = None
    operator_evidence = {"state": "unknown", "complete": False}
    fields = capabilities.field_scope([], {
        "state": "unknown", "scope": capabilities.scope_settings(settings),
        "account": account,
        "coverage": {"complete": False}, "freshness": {"state": "unknown"}})
    if python:
        # Python declarations provide field names directly; operator metadata
        # and FASTEXPR type inference do not apply.
        operator_evidence.update(state="not_applicable")
        results = [_parse_python_source(expression, lookback=settings.get("lookback"))
                   for expression, _ in pairs]
        required = {field for result in results for field in (result["declared_fields"] or [])}
        if required:
            fields = _field_scope(session, settings, required_fields=required, **field_options)
        elif all(result["declared_fields"] == [] for result in results):
            fields["evidence"]["state"] = "not_applicable"
        report = _python_batch(results, fields["known_fields"])
        schema = snapshot.get("settings_schema")
        advertised = (simulation_capabilities.choice_values(schema.get("language"), settings)
                      if snapshot.get("state") == "verified" and isinstance(schema, dict) else None)
        language_state = ("unknown" if advertised is None else
                          "verified" if settings["language"] in advertised else "unsupported")
        if advertised is None:
            report["errors"].append(_python_finding(
                "python_language_unverified", "the account's simulation settings do not verify Python language availability"))
        report["language"] = "PYTHON"
        report["language_capability"] = {"state": language_state, "source": snapshot.get("source")}
    else:
        fingerprint = account.get("fingerprint")
        cache_key = ("operators", fingerprint) if fingerprint and proof_cache is not None else None
        cached = proof_cache.get(cache_key) if cache_key is not None else None
        if cached is not None:
            operator_index, evidence = cached
            operator_evidence = {**evidence, "reused_in_invocation": True}
        else:
            try:
                records = ml.fetch_operators(session, refresh=True, report=operator_evidence, **budget)
                if (records and operator_evidence.get("complete") is True
                        and not operator_evidence.get("stale") and not operator_evidence.get("error")
                        and not operator_evidence.get("degraded") and not operator_evidence.get("hit")):
                    operator_index = expression_lint.build_operator_index(records)
                operator_evidence["state"] = "verified" if operator_index else "unknown"
                operator_evidence["complete"] = bool(operator_index)
                if cache_key is not None and operator_index:
                    proof_cache[cache_key] = (operator_index, dict(operator_evidence))
            except Exception as exc:  # noqa: BLE001 - preserve failed metadata evidence
                operator_evidence.update(state="unknown", complete=False, error=str(exc))
        required = set()
        programs = []
        parse_errors = []
        for expression, _ in pairs:
            try:
                parsed = fastexpr_ast.parse(expression)
            except fastexpr_ast.ParseError as exc:
                # The linter reports syntax errors without a catalog lookup.
                programs.append(expression_lint.PARSE_FAILED)
                parse_errors.append(exc)
                continue
            programs.append(parsed)
            parse_errors.append(None)
            required.update(fastexpr_ast.field_names(parsed))
        if required:
            try:
                fields = _field_scope(session, settings, required_fields=required, **field_options)
            except ml.AuthError:
                raise
            except Exception as exc:  # noqa: BLE001 - retain failed capability evidence
                fields["evidence"]["error"] = str(exc)
        else:
            fields["evidence"]["state"] = "not_applicable"
        phys_ctx = load_offline_physics_context(
            settings,
            records=fields.get("records"),
            research_dir=getattr(args, "research_dir", None),
        )
        eff_track = physics_lint.normalize_track(getattr(args, "track", None))
        report = expression_lint.lint_all(
            pairs, operator_index=operator_index,
            denylist=expression_lint.load_denylist(),
            known_fields=fields["known_fields"], strict_fields=True,
            field_types=fields["field_types"], market_fields=fields["market_fields"],
            field_units=expression_units.load_field_units(),
            programs=programs,
            field_meta=phys_ctx["field_meta"] or None,
            pyramid_multipliers=phys_ctx["pyramid_multipliers"] or None,
            track=eff_track,
            region=str((settings or {}).get("region") or ""),
            delay=int((settings or {}).get("delay") if (settings or {}).get("delay") is not None else 1))
        attach_field_contracts(report, fields, programs=programs, parse_errors=parse_errors)

    rdir_preflight = getattr(args, "research_dir", None)
    ignore_beliefs = bool(getattr(args, "ignore_beliefs", False))
    respect_leases = bool(getattr(args, "respect_leases", False))
    lease_owner = getattr(args, "lease_owner", None)
    arms_meta = getattr(args, "arms_meta", None) or []
    ep_ctx = load_epistemic_context(rdir_preflight, check_beliefs=not ignore_beliefs)
    if ep_ctx["active_beliefs"] or ep_ctx["active_leases_by_key"]:
        fmeta_for_ep = (
            load_offline_physics_context(settings, records=fields.get("records"), research_dir=rdir_preflight)["field_meta"]
            if python
            else phys_ctx["field_meta"]
        )
        for idx, (expression, _) in enumerate(pairs):
            ameta = arms_meta[idx] if idx < len(arms_meta) and isinstance(arms_meta[idx], dict) else {}
            is_ctrl = str(ameta.get("design") or "").lower() == "control" or str(ameta.get("role") or "").lower() == "diagnostic"
            res_item = report["results"][idx] if idx < len(report.get("results") or []) else None
            decl = res_item.get("declared_fields") if (python and isinstance(res_item, dict)) else None
            guard = evaluate_epistemic_guard(
                expression,
                settings,
                explicit_dataset=ameta.get("dataset"),
                family=str(ameta.get("family") or ""),
                is_control=is_ctrl,
                field_meta=fmeta_for_ep,
                declared_fields=decl,
                epistemic_ctx=ep_ctx,
                ignore_beliefs=ignore_beliefs,
                respect_leases=respect_leases,
                lease_owner=lease_owner,
                research_dir=rdir_preflight,
            )
            if guard["errors"]:
                if isinstance(res_item, dict):
                    res_item.setdefault("errors", []).extend(guard["errors"])
                    res_item["ok"] = False
                report["errors"].extend({**err, "expression": expression} for err in guard["errors"])
            if guard["warnings"]:
                if isinstance(res_item, dict):
                    res_item.setdefault("warnings", []).extend(guard["warnings"])
                report["warnings"].extend({**w, "expression": expression} for w in guard["warnings"])

    report["operator_catalog_size"] = len(operator_index or {})
    report["operator_catalog"] = operator_evidence
    report["field_catalog"] = fields["evidence"]
    report["settings_capabilities"] = settings_report
    report["capability_snapshot"] = copy.deepcopy(snapshot)
    report["checked_requests"] = {"settings": copy.deepcopy(settings), "pairs": copy.deepcopy(pairs)}
    for unsupported in settings_report["unsupported"]:
        report["errors"].append({"code": "unsupported_setting", **unsupported})
    report["coverage"] = {"operators": operator_evidence["state"],
                          "fields": fields["evidence"]["state"]}
    for catalog, state in report["coverage"].items():
        if state not in {"verified", "not_applicable"}:
            report["errors"].append({"code": "catalog_unverified", "catalog": catalog,
                                     "message": f"required {catalog} catalog is unavailable, empty, stale or incomplete"})
    report["ok"] = not report["errors"]
    report["allow_lint_errors"] = bool(getattr(args, "allow_lint_errors", False))
    has_epistemic_block = any(
        finding.get("code") in {"epistemic_belief_closed", "scope_leased_by_peer"}
        for finding in report["errors"]
    )
    if report["ok"] or (
        not python
        and report["allow_lint_errors"]
        and not settings_report["unsupported"]
        and not has_epistemic_block
    ):
        return report
    if all(finding["code"] in {"catalog_unverified", "python_language_unverified"}
           for finding in report["errors"]):
        evidence = report["field_catalog"]
        catalog_errors = {row.get("error") for row in (evidence.get("catalogs") or [])
                          if isinstance(row, dict) and isinstance(row.get("error"), str)}
        for code in ("RATE_LIMITED", "SERVICE_ERROR"):
            if code in catalog_errors:
                raise FieldEvidenceRefreshError(
                    code, "nothing was submitted because required field evidence could not be refreshed",
                    "retry the existing checkpoint after the catalog recovers", details=report)
        if (evidence.get("required_fields") or {}).get("budget_deferred_ids"):
            raise FieldEvidenceRefreshError(
                "SERVICE_ERROR", "the field evidence wait budget expired before preflight completed",
                "increase --max-wait-seconds or reduce the unique fields in the affected settings group",
                details=report)
        if any(finding["code"] == "catalog_unverified" for finding in report["errors"]):
            raise FieldEvidenceRefreshError(
                "SERVICE_ERROR", "required catalog metadata is unavailable; nothing was submitted",
                "retry preflight after the required field or operator catalog recovers", details=report)
    hint = ("verify account language availability and declare data fields in a literal list" if python else
            "refresh required catalogs and fix expression or advertised setting errors; --allow-lint-errors overrides lint only")
    raise CliError("INVALID_INPUT", "simulation preflight failed; nothing was submitted",
                   hint, details=report)


def attach_field_contracts(report, fields, programs=None, parse_errors=None):
    """Attach economic evidence without confusing unknown semantics with type errors."""
    raw_records = fields.get("records") or []
    records_by_id = {row["id"]: row for row in raw_records if row.get("id")}
    contracts = []
    for index, result in enumerate(report.get("results", [])):
        program = programs[index] if programs is not None and index < len(programs) else None
        if program is expression_lint.PARSE_FAILED:
            program = None
        parse_error = (
            parse_errors[index]
            if parse_errors is not None and index < len(parse_errors)
            else None
        )
        evidence = field_contract.audit_expression(
            result["expression"],
            raw_records,
            program=program,
            records_by_id=records_by_id,
            parse_error=parse_error,
        )
        result["field_contract"] = evidence
        contracts.append({"expression": result["expression"], **evidence})
        if evidence["state"] != "reviewed":
            warning = {"code": "field_contract_unknown", "severity": "warning",
                       "message": "economic units, periods or nested operation semantics remain unverified"}
            result["warnings"].append(warning)
            report["warnings"].append({**warning, "expression": result["expression"]})
    report["field_contracts"] = contracts
    return report


def _collect_lint_pairs(args):
    """Return ``(settings, [(expression, decay), ...])`` for the lint target."""
    file_settings, alphas = collect_alphas(args)
    settings = merge_settings(file_settings, args)
    try:
        return config_io.build_config(settings, alphas)
    except config_io.ResearchError as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "check expression syntax, decay, and settings via `python research_cli.py schema lint`") from exc


def _operator_index_from_catalog(session):
    return expression_lint.build_operator_index(ml.fetch_operators(session))


def _field_scope(session, settings, required_fields=None, **proof_options):
    scope = capabilities.scope_settings(settings)
    evidence = {}
    try:
        if required_fields:
            return capabilities.required_field_scope(session, settings, required_fields, **proof_options)
        records = capabilities.fetch_fields(
            session, region=scope["region"], universe=scope["universe"],
            delay=scope["delay"], instrument_type=scope["instrumentType"],
            refresh=True, report=evidence)
    except ml.AuthError:
        raise
    except Exception as exc:
        evidence.update(state="unknown", error=str(exc))
        evidence.setdefault("scope", scope)
        evidence.setdefault("coverage", {"complete": False})
        evidence.setdefault("freshness", {"state": "unknown"})
        records = []
    return capabilities.field_scope(records, evidence)


def _cmd_lint_python(args, settings, pairs):
    offline = bool(getattr(args, "offline", False))
    if offline:
        fields = cached_field_scope(settings, getattr(args, "meta_max_age", None))
        reports = [_parse_python_source(expression, lookback=settings.get("lookback"))
                   for expression, _ in pairs]
        result = _python_batch(reports, fields["known_fields"])
        result["field_catalog"] = fields["evidence"]
        result["language_capability"] = {"state": "unknown", "source": None}
    else:
        def work(session):
            try:
                return _preflight_lint(session, pairs, settings, args)
            except CliError as exc:
                if exc.details is None:
                    raise
                return exc.details

        result = with_session(args, work)
    for report, (_, decay) in zip(result["results"], pairs):
        report["decay"] = decay
    result.update(language="PYTHON", settings=settings, operator_catalog_size=0, denylist_size=0,
                  known_field_count=result["field_catalog"].get("coverage", {}).get("field_count"),
                  catalog_checked=not offline and result["field_catalog"]["state"] in {"verified", "not_applicable"},
                  summary={"errors": len(result["errors"]), "warnings": len(result["warnings"])})
    if not result["ok"]:
        raise CliError("INVALID_INPUT", "Python Alpha lint failed",
                       "inspect the syntax, field declarations and language availability in details",
                       details=result)
    return result


def cmd_lint(args, sink):
    """Lint code with the checks and catalogs for its configured language."""
    settings, pairs = _collect_lint_pairs(args)
    if ml.is_python_language(settings.get("language")):
        return _cmd_lint_python(args, settings, pairs)
    raw_track = getattr(args, "track", None)
    try:
        eff_track = physics_lint.normalize_track(raw_track)
    except ValueError as exc:
        raise CliError("INVALID_INPUT", str(exc),
                       "use --track REGULAR, POWER_POOL (or PP), PYRAMID, OSMOSIS, or SUPER") from exc
    denylist = expression_lint.load_denylist(getattr(args, "denylist", None))
    operator_index = None
    catalog_checked = False
    if getattr(args, "offline", False):
        fields = cached_field_scope(settings, getattr(args, "meta_max_age", None))
    else:
        def work(session):
            return _operator_index_from_catalog(session), _field_scope(session, settings)

        operator_index, fields = with_session(args, work)
        catalog_checked = bool(operator_index) and fields["evidence"]["state"] == "verified"
    known_fields = fields["known_fields"]
    field_types = fields["field_types"]
    market_fields = fields["market_fields"]

    from . import crowded_fields as crowded_mod

    rdir = getattr(args, "research_dir", None)
    phys_ctx = load_offline_physics_context(settings, records=fields.get("records"), research_dir=rdir)
    if not field_types and phys_ctx["field_types"]:
        field_types = phys_ctx["field_types"]
    crowded_map = crowded_mod.load_crowded_fields(region=(settings or {}).get("region"), research_dir=rdir)
    field_units = expression_units.load_field_units()
    reg_str = str((settings or {}).get("region") or "")
    delay_int = int((settings or {}).get("delay") if (settings or {}).get("delay") is not None else 1)
    catalog = expression_lint.prepare_catalog(
        operator_index=operator_index,
        denylist=denylist,
        known_fields=known_fields,
        field_types=field_types,
        market_fields=market_fields,
        field_units=field_units,
        crowded_fields=crowded_map,
        field_meta=phys_ctx["field_meta"] or None,
        pyramid_multipliers=phys_ctx["pyramid_multipliers"] or None,
        track=eff_track,
        region=reg_str,
        delay=delay_int,
    )
    strict_fields = getattr(args, "strict_fields", False)
    results = []
    for expression, decay in pairs:
        eff_decay = decay if decay is not None else (settings or {}).get("decay")
        report = expression_lint.lint_expression(
            expression,
            strict_fields=strict_fields,
            catalog=catalog,
            decay=eff_decay,
        )
        report["expression"] = expression
        if decay is not None:
            report["decay"] = decay
        results.append(report)
    contract_report = attach_field_contracts({"results": results, "warnings": []}, fields)

    failed = [item for item in results if not item["ok"]]
    document = {
        "expressions": len(results),
        "ok": not failed,
        "track": eff_track,
        "catalog_checked": catalog_checked,
        "operator_catalog_size": len(operator_index or {}),
        "denylist_size": len(denylist),
        "known_field_count": None if known_fields is None else len(known_fields),
        "settings": settings or None,
        "field_catalog": fields["evidence"],
        "field_contracts": contract_report["field_contracts"],
        "summary": {
            "errors": sum(len(item["errors"]) for item in results),
            "warnings": sum(len(item["warnings"]) for item in results),
        },
        "results": results,
    }

    if failed:
        raise CliError(
            "INVALID_INPUT",
            f"{len(failed)} of {len(results)} expression(s) failed lint",
            "see data.results[].errors; `unknown_operator` means the operator is "
            "not in the BRAIN operator list even when a documentation page exists",
            details=document,
        )
    return document
