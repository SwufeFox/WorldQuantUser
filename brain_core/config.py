"""Shared constants and configuration defaults for the BRAIN client."""

from __future__ import annotations

import re
from os import environ

SUBMIT_UNLOCK_ENV = "ALLOW_AGENT_SUBMIT"

#: Base payload for ``POST /simulations``. Callers override individual keys;
#: see ``resolve_settings`` for merge + validation rules.
DEFAULT_SETTINGS = {
    "instrumentType": "EQUITY",
    "region": "USA",
    "universe": "TOP3000",
    "delay": 1,
    "decay": 6,
    "neutralization": "SUBINDUSTRY",
    "truncation": 0.08,
    "pasteurization": "ON",
    "testPeriod": "P0Y",
    "unitHandling": "VERIFY",
    "nanHandling": "ON",
    "language": "FASTEXPR",
    "visualization": False,
}

#: Regions the API accepts. Which ones actually return data depends on the
#: account's permissions (a TUTORIAL account only sees USA).
REGIONS = [
    "USA", "GLB", "EUR", "ASI", "CHN", "HKG", "JPN", "KOR", "TWN", "IND",
    "AMR", "EMEA", "APAC",
]

#: Known neutralization values accepted by the API. **A hint list, not a local gate.**
#: The platform owns this enum; well-formed uppercase tokens outside this list are still
#: sent so new platform options work without client code changes, while malformed tokens
#: fail locally as input typos.
NEUTRALIZATIONS = [
    "NONE", "MARKET", "SECTOR", "INDUSTRY", "SUBINDUSTRY",
    "STATISTICAL", "FAST", "SLOW", "SLOW_AND_FAST",
    "REVERSION_AND_MOMENTUM",
]

#: Shape of a settings enum token: upper case, digits, underscores.
_SETTING_TOKEN = re.compile(r"^[A-Z][A-Z0-9_]*$")

#: Non-exhaustive list of common universes, used for input validation hints.
UNIVERSES = [
    "TOP3000", "TOP1000", "TOP600", "TOP500", "TOP200", "TOP100",
    "TOPSP500", "TOPSP1000", "MINVOL1M", "ILLIQUID_MINVOL1M",
]

DEFAULT_METADATA_TTL = float(environ.get("BRAIN_METADATA_TTL", str(24 * 3600)) or 0)

BRAIN_API_URL = "https://api.worldquantbrain.com"

QUICK_ORPHAN_SWEEP_SECONDS = 5

DEFAULT_LOCAL_CONCURRENCY = 3

SPLIT_METRIC_KEYS = (
    "sharpe", "fitness", "turnover", "returns", "drawdown", "margin",
    "longCount", "shortCount", "pnl",
)

#: Values the platform accepts for an alpha's category. Discovered by probing the
#: API: an invalid value returns 400 without listing the choices, so the set is
#: assembled from what is accepted.
ALPHA_CATEGORIES = ("ANALYST", "FUNDAMENTAL", "PRICE_VOLUME", "SENTIMENT", "VOLUME")

ALPHA_COLORS = ("RED", "YELLOW", "GREEN", "BLUE", "PURPLE")

_UNSET = object()
