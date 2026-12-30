"""Unified lineage recorder bridging ``wave run``, ``ra``, and ``super`` into ``workspace.db`` and ``alpha-registry.jsonl``.

Eliminates the dual-track execution split where high-throughput wave runners bypassed
``workspace.db`` (``runs`` / ``run_alphas``) and ``alpha-registry.jsonl``, forcing
offline rankers to scrape scattered ``*ledger*.jsonl`` files across disk.
"""

from __future__ import annotations

from datetime import datetime, UTC
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import alpha_registry
import machine_lib as ml
import research_paths
import workspace_db

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _clean_slug(raw: str, fallback: str = "batch") -> str:
    cleaned = _SLUG_RE.sub("-", str(raw or "").strip()).strip("-").lower()
    return (cleaned[:36] or fallback)


def has_holdout_test_period(settings: dict[str, Any] | None) -> bool:
    """Return True when BRAIN simulation settings reserve a non-zero holdout ``testPeriod``."""
    tp = str((settings or {}).get("testPeriod") or "").strip().upper()
    return tp not in {"", "P0Y", "P0Y0M", "NONE"}


def build_registry_item_from_alpha_payload(
    alpha: dict[str, Any],
    *,
    label: str = "",
    extra_meta: dict[str, Any] | None = None,
    redact_test: bool = False,
) -> dict[str, Any] | None:
    """Normalize a raw ``GET /alphas/{id}`` payload into a ``record_completed_run`` registry item."""
    if not isinstance(alpha, dict):
        return None
    aid = alpha.get("id") or alpha.get("alpha_id")
    if not isinstance(aid, str) or not aid:
        return None
    atype = str(alpha.get("type") or "REGULAR").upper()
    is_block = alpha.get("is") if isinstance(alpha.get("is"), dict) else {}
    settings = alpha.get("settings") if isinstance(alpha.get("settings"), dict) else {}
    if atype == "SUPER":
        sel = (alpha.get("selection") or {}).get("code") if isinstance(alpha.get("selection"), dict) else alpha.get("selection")
        cmb = (alpha.get("combo") or {}).get("code") if isinstance(alpha.get("combo"), dict) else alpha.get("combo")
        code = f"/* SELECTION */ {sel or ''} /* COMBO */ {cmb or ''}".strip()
        op_count = None
    else:
        code, _desc, op_count = ml.regular_expression(alpha)
    extra: dict[str, Any] = {
        "platform_type": atype,
        "platform_status": alpha.get("status") or "UNSUBMITTED",
    }
    if alpha.get("stage"):
        extra["platform_stage"] = alpha.get("stage")
    if alpha.get("dateCreated"):
        extra["dateCreated"] = alpha.get("dateCreated")
    if label:
        extra["arm_label"] = label
    ic = is_block.get("investabilityConstrained")
    if isinstance(ic, dict) and ic:
        extra["investabilityConstrained"] = {
            k: ic.get(k)
            for k in ("sharpe", "fitness", "turnover", "returns", "drawdown", "margin", "pnl")
            if k in ic
        }
    if alpha.get("pyramids") is not None:
        extra["pyramids"] = alpha.get("pyramids")
    if alpha.get("pyramidThemes") is not None:
        extra["pyramidThemes"] = alpha.get("pyramidThemes")
    if redact_test:
        extra["test_redacted"] = True
    if isinstance(extra_meta, dict):
        extra.update({k: v for k, v in extra_meta.items() if v is not None})

    split = dict(ml.extract_split(alpha) or {})
    if redact_test:
        raw_test = split.pop("test", None)
        test_start = raw_test.get("startDate") if isinstance(raw_test, dict) else None
        if not test_start:
            tr_blk = split.get("train") if isinstance(split.get("train"), dict) else {}
            test_start = tr_blk.get("endDate")
        if test_start:
            # Preserve only the calendar split boundary (never holdout performance metrics)
            # so offline shelf planning and book collision checks can slice pure training PnL.
            split["test"] = {"startDate": str(test_start)[:10]}

    return {
        "alpha_id": aid,
        "label": label,
        "expression": code or "",
        "settings": settings,
        "language": ml.alpha_language(alpha),
        "metrics": is_block,
        "operator_count": op_count,
        "checks": ml._extract_checks(alpha),
        "status": alpha.get("status") or "UNSUBMITTED",
        "out_of_sample": split,
        "extra": extra,
    }


def record_completed_run(
    *,
    track: str,
    name: str,
    arms: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    registry_items: list[dict[str, Any]],
    settings: dict[str, Any] | None = None,
    batch_label: str | None = None,
    source: str = "wave",
    selection_frozen: bool = True,
    research_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Persist a completed ``wave`` / ``ra`` / ``super`` batch into ``workspace.db`` and ``alpha-registry.jsonl``."""
    import cache_store

    rdir = Path(research_dir or research_paths.ensure_dir()).expanduser().resolve()
    now_dt = datetime.now(UTC)
    now_iso = now_dt.isoformat(timespec="seconds")
    ts_compact = now_dt.strftime("%Y%m%d%H%M%S")
    track_norm = str(track or "WAVE").upper()
    prefix = track_norm.lower()
    slug = _clean_slug(name, fallback=prefix)

    fp_basis = json.dumps(
        {
            "track": track_norm,
            "name": name,
            "alpha_ids": [r.get("alpha_id") for r in rows if isinstance(r, dict) and r.get("alpha_id")],
            "ts": now_iso,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    short_hash = hashlib.sha256(fp_basis.encode()).hexdigest()[:8]
    run_id = f"{prefix}-{slug}-{ts_compact}-{short_hash}"

    shared_settings = dict(settings or {})
    if not shared_settings and arms and isinstance(arms[0], dict) and isinstance(arms[0].get("settings"), dict):
        regs = {str((a.get("settings") or {}).get("region") or "").upper() for a in arms if isinstance(a, dict)}
        regs.discard("")
        if len(regs) == 1:
            shared_settings = {"region": next(iter(regs))}

    run_doc = {
        "run_id": run_id,
        "name": name,
        "state": "COMPLETED",
        "track": track_norm,
        "selection_frozen": bool(selection_frozen),
        "request_fingerprint": hashlib.sha256(fp_basis.encode()).hexdigest()[:24],
        "created_at": now_iso,
        "updated_at": now_iso,
        "settings": shared_settings,
        "arms": arms,
        "rows": rows,
        "records": rows,
        "execution": {
            "source": source,
            "scheduled_arms": len(arms),
            "completed_rows": len(rows),
        },
    }

    db_ok = False
    db_err: str | None = None
    try:
        daemon_dir = rdir / "daemon"
        daemon_dir.mkdir(parents=True, exist_ok=True)
        with cache_store.file_lock(daemon_dir / "state.lock"):
            workspace_db.upsert_run(
                run_doc,
                from_state=None,
                trigger=f"{source}_complete",
                detail={"completed_rows": len(rows)},
                research_dir=rdir,
            )
        db_ok = True
    except Exception as exc:
        db_err = str(exc)[:200]

    reg_written = 0
    reg_err: str | None = None
    reg_path = rdir / "alpha-registry.jsonl"
    if registry_items:
        try:
            batch_tag = batch_label or run_id
            with alpha_registry.append_batch(str(reg_path)) as (existing_map, append):
                for item in registry_items:
                    if not isinstance(item, dict) or not item.get("alpha_id"):
                        continue
                    aid = str(item["alpha_id"])
                    prev = existing_map.get(aid) or {}
                    verdict = prev.get("verdict") if prev.get("verdict_manual") else None
                    facts = {
                        "alpha_id": aid,
                        "expression": item.get("expression") or "",
                        "settings": item.get("settings") or {},
                        "language": item.get("language") or "FASTEXPR",
                        "metrics": item.get("metrics") or {},
                        "operator_count": item.get("operator_count"),
                        "checks": item.get("checks") or {},
                        "status": item.get("status") or prev.get("status") or "UNSUBMITTED",
                        "out_of_sample": item.get("out_of_sample") or {},
                    }
                    merged_extra = {**(prev.get("extra") or {}), **(item.get("extra") or {}), "run_id": run_id}
                    entry = alpha_registry.build_entry(
                        facts,
                        idea=prev.get("idea") or item.get("idea"),
                        mechanism=prev.get("mechanism") or item.get("mechanism"),
                        family=prev.get("family") or item.get("family"),
                        verdict=verdict or alpha_registry.auto_verdict(facts),
                        note=prev.get("note") or item.get("note") or item.get("label"),
                        source="simulate",
                        batch=batch_tag,
                        extra=merged_extra,
                    )
                    _stored, written = append(entry)
                    if written:
                        reg_written += 1
        except Exception as exc:
            reg_err = str(exc)[:200]

    out: dict[str, Any] = {
        "run_id": run_id,
        "workspace_db_recorded": db_ok,
        "registry_appended": reg_written,
    }
    if db_err:
        out["workspace_db_error"] = db_err
    if reg_err:
        out["registry_error"] = reg_err
    return out
