"""CLI handlers for SQLite WAL epistemic beliefs (`ledger beliefs`) and TTL scope leases (`ledger leases`)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import mechanism_identity
import research_paths
import workspace_db
from research_app.runtime import CliError


def _resolve_rdir(args) -> Path:
    raw = getattr(args, "research_dir", None)
    return Path(raw or research_paths.ensure_dir()).expanduser().resolve()


def cmd_ledger_beliefs(args, _sink) -> dict:
    """List, add/update, or reopen SQLite epistemic beliefs (`workspace.db` `beliefs` table)."""
    rdir = _resolve_rdir(args)
    action = str(getattr(args, "belief_action", None) or "list").strip().lower()

    if action == "list":
        rows = workspace_db.list_beliefs(
            status=getattr(args, "status", "ACTIVE") or "ACTIVE",
            region=getattr(args, "region", None),
            dataset_id=getattr(args, "dataset", None),
            family=getattr(args, "family", None),
            verdict=getattr(args, "verdict", None),
            evaluate_reopen=True,
            limit=int(getattr(args, "limit", 100) or 100),
            research_dir=rdir,
        )
        return {
            "count": len(rows),
            "reopen_eligible_count": sum(1 for r in rows if r.get("reopen_eligible")),
            "beliefs": rows,
        }

    if action == "add":
        expr = getattr(args, "expression", None)
        skel_hash = getattr(args, "skeleton_hash", None) or ""
        skel_sample = None
        if expr:
            skel_sample = mechanism_identity.skeleton_of(expr)
            computed = mechanism_identity.skeleton_hash(expr)
            if not skel_hash and computed:
                skel_hash = computed
        ds = str(getattr(args, "dataset", None) or "").strip().lower()
        fam = str(getattr(args, "family", None) or "").strip()
        if not (ds or skel_hash or fam):
            raise CliError(
                "INVALID_INPUT",
                "ledger beliefs add requires at least one of --dataset, --expression/--skeleton-hash, or --family",
                "pass --dataset DATASET_ID (and optionally --expression '...') to target a falsified direction",
            )
        reopen_when = {}
        raw_reopen = getattr(args, "reopen_when", None)
        if raw_reopen:
            try:
                parsed = json.loads(raw_reopen)
            except ValueError as exc:
                raise CliError(
                    "INVALID_INPUT",
                    f"--reopen-when must be valid JSON: {exc}",
                    'pass JSON such as \'{"any_labs_resolved_for_dataset": true, "rules_changed": "MATCHES_THEMES"}\'',
                ) from exc
            if not isinstance(parsed, dict):
                raise CliError("INVALID_INPUT", "--reopen-when JSON must be an object", 'pass a JSON dict like \'{"after_date": "2027-01-01"}\'')
            reopen_when = parsed
        saved = workspace_db.upsert_belief(
            scope=getattr(args, "scope", None),
            region=getattr(args, "region", "") or "",
            universe=getattr(args, "universe", "") or "",
            delay=int(getattr(args, "delay", -1) if getattr(args, "delay", None) is not None else -1),
            dataset_id=ds,
            skeleton_hash=skel_hash,
            skeleton_sample=skel_sample,
            family=fam or None,
            verdict=getattr(args, "verdict", "falsified") or "falsified",
            reason=getattr(args, "reason", None),
            evidence_run_ids=getattr(args, "run_ids", None) or (),
            evidence_alpha_ids=getattr(args, "alpha_ids", None) or (),
            reopen_when=reopen_when or None,
            research_dir=rdir,
        )
        return {"saved": True, "belief": saved}

    if action == "reopen":
        bid = str(getattr(args, "belief_id", "") or "").strip()
        if not bid:
            raise CliError("INVALID_INPUT", "belief_id is required", "pass the belief_id from `ledger beliefs list`")
        reopened = workspace_db.reopen_belief(bid, reason=getattr(args, "reason", None), research_dir=rdir)
        if reopened is None:
            raise CliError("NOT_FOUND", f"belief {bid!r} not found", "run `ledger beliefs list --status ALL` to check existing belief IDs")
        return {"reopened": True, "belief": reopened}

    raise CliError("INVALID_INPUT", f"unknown beliefs action {action!r}", "use list, add, or reopen")


def cmd_ledger_leases(args, _sink) -> dict:
    """List, acquire/renew, or release TTL multi-agent scope leases (`workspace.db` `scope_leases` table)."""
    rdir = _resolve_rdir(args)
    action = str(getattr(args, "lease_action", None) or "list").strip().lower()

    if action == "list":
        rows = workspace_db.list_scope_leases(
            region=getattr(args, "region", None),
            universe=getattr(args, "universe", None),
            delay=getattr(args, "delay", None),
            owner_id=getattr(args, "owner", None),
            active_only=not bool(getattr(args, "include_expired", False)),
            limit=int(getattr(args, "limit", 100) or 100),
            research_dir=rdir,
        )
        return {"count": len(rows), "leases": rows}

    if action == "acquire":
        owner = str(getattr(args, "owner", None) or f"cli:{os.getpid()}").strip()
        res = workspace_db.acquire_scope_lease(
            region=args.region,
            universe=args.universe,
            delay=int(args.delay),
            dataset_id=args.dataset,
            owner_id=owner,
            ttl_seconds=float(getattr(args, "ttl", 1800.0) or 1800.0),
            run_id=getattr(args, "run_id", None),
            note=getattr(args, "note", None),
            research_dir=rdir,
        )
        return res

    if action == "release":
        lkey = getattr(args, "lease_key", None)
        ds = getattr(args, "dataset", None)
        owner = getattr(args, "owner", None)
        if not (lkey or ds or owner):
            raise CliError(
                "INVALID_INPUT",
                "ledger leases release requires --lease-key, --dataset, or --owner",
                "pass --lease-key KEY or --owner OWNER_ID to release leases",
            )
        removed = workspace_db.release_scope_lease(
            lease_key=lkey,
            region=getattr(args, "region", None),
            universe=getattr(args, "universe", None),
            delay=getattr(args, "delay", None),
            dataset_id=ds,
            owner_id=owner,
            research_dir=rdir,
        )
        return {"released": removed}

    raise CliError("INVALID_INPUT", f"unknown leases action {action!r}", "use list, acquire, or release")
