"""Region-scoped registry of empirically crowded fields/backbones (`crowded-fields.json`).

Used by `expression_lint` and preflight validation to warn or block when a new
expression recycles a field already proven to carry high production correlation
(`PROD >= 0.68-0.80`) in the target region.
"""

from __future__ import annotations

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
