"""Shared BRAIN simulation settings merging and normalization helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

SHARED_UPPER_SETTING_DEFAULTS: dict[str, str] = {
    "instrumentType": "EQUITY",
    "region": "USA",
    "universe": "TOP3000",
    "neutralization": "SUBINDUSTRY",
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "OFF",
    "language": "FASTEXPR",
    "maxTrade": "OFF",
}


def normalize_brain_sim_settings(
    defaults: Mapping[str, Any],
    settings: Mapping[str, Any] | None = None,
    *,
    extra_upper_keys: Iterable[str] = (),
) -> dict[str, Any]:
    """Merge non-None setting overrides onto defaults and normalize shared BRAIN fields."""
    merged: dict[str, Any] = dict(defaults)
    if settings:
        for key, value in settings.items():
            if value is not None:
                merged[key] = value

    for key, fallback in SHARED_UPPER_SETTING_DEFAULTS.items():
        merged[key] = str(merged.get(key, fallback)).upper()

    for key in extra_upper_keys:
        if key in merged and merged[key] is not None:
            merged[key] = str(merged[key]).upper()

    merged["delay"] = int(merged.get("delay", 1))
    merged["decay"] = int(merged.get("decay", 0))
    merged["truncation"] = float(merged.get("truncation", 0.08))
    merged["visualization"] = bool(merged.get("visualization", False))
    return merged
