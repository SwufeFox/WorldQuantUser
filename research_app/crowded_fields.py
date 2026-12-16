"""Region-scoped registry of empirically crowded fields/backbones (`crowded-fields.json`).

Used by `expression_lint` and preflight validation to warn or block when a new
expression recycles a field already proven to carry high production correlation
(`PROD >= 0.68-0.80`) in the target region.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cache_store
import research_paths

CROWDED_FILENAME = "crowded-fields.json"


def crowded_path(research_dir=None) -> Path:
    """Return the workspace path to `crowded-fields.json`."""
    rdir = Path(research_dir) if research_dir is not None else Path(research_paths.ensure_dir())
    return rdir / CROWDED_FILENAME


def load_raw_crowded(research_dir=None) -> dict:
    """Load the full `{region: {field_id: meta}}` store from `crowded-fields.json`."""
    path = crowded_path(research_dir)
    data, err = cache_store.load_json(path)
    if err or not isinstance(data, dict):
        return {}
    return data


def load_crowded_fields(region: str | None = None, *, research_dir=None) -> dict[str, dict]:
    """Return merged `{field_id: meta}` applicable to ``region`` (merging ``ALL`` + ``region``)."""
    raw = load_raw_crowded(research_dir)
    if not raw:
        return {}
    merged: dict[str, dict] = {}
    all_bucket = raw.get("ALL")
    if isinstance(all_bucket, dict):
        for fid, meta in all_bucket.items():
            if isinstance(fid, str) and isinstance(meta, dict):
                merged[fid] = dict(meta)
    if region:
        reg_bucket = raw.get(str(region).upper())
        if isinstance(reg_bucket, dict):
            for fid, meta in reg_bucket.items():
                if isinstance(fid, str) and isinstance(meta, dict):
                    merged[fid] = dict(meta)
    return merged


def record_crowded_field(
    field_id: str,
    *,
    region: str = "ALL",
    prod: float | None = None,
    reason: str = "",
    severity: str = "warn",
    research_dir=None,
) -> dict:
    """Atomically record one crowded field entry into `crowded-fields.json`."""
    fid = str(field_id).strip()
    if not fid:
        raise ValueError("field_id must be non-empty")
    reg_key = str(region or "ALL").upper()
    sev = "block" if str(severity).lower() == "block" else "warn"
    path = crowded_path(research_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = load_raw_crowded(path.parent)
    bucket = raw.get(reg_key)
    if not isinstance(bucket, dict):
        bucket = {}
        raw[reg_key] = bucket
    entry = {
        "region": reg_key,
        "severity": sev,
        "reason": str(reason or "").strip(),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if prod is not None:
        entry["prod"] = round(float(prod), 4)
    bucket[fid] = entry
    cache_store.write_json_atomic(path, raw)
    return entry
