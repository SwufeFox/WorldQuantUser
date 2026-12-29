"""Read the closed-direction list as data, so tools stop recommending dead ends.

Closed directions and their reasons belong in machine-readable research data.
A high historical fitness alone can rank a seed from a closed family first;
tools should surface the recorded reason alongside that recommendation.

The file lives in the research directory, not the repository: it is a judgement about
markets, revised when evidence changes, while the repository versions the tool. It is
loaded the same way as ``field-units.json`` and degrades to "nothing is closed" when
absent, because a missing research file must not break a tool.

Only entries carrying a ``match`` can be applied mechanically. Other entries may
describe a technique that cannot be detected from an expression; they remain
available so a reader gets the whole list from one place rather than a filtered one.
"""

from __future__ import annotations

import json
from pathlib import Path

import research_paths
import workspace_db

__all__ = ["load", "closed_families", "reason", "entries", "path"]

_NAME = "closed-families.json"


def path(explicit=None):
    """Where the file is: an explicit path, else the research directory."""
    return explicit or research_paths.resolve(_NAME)


def load(explicit=None):
    """The parsed file, or an empty shell when it is missing or damaged.

    Returning a shell rather than raising is deliberate: a tool that refuses to run
    because a research note is missing is worse than a tool that runs without the
    note, as long as the absence is visible. ``note`` carries an ``error`` key in
    that case.
    """
    try:
        with open(path(explicit)) as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as error:
        return {"version": 0, "closed": [], "error": str(error), "path": path(explicit)}
    if not isinstance(payload, dict) or not isinstance(payload.get("closed"), list):
        return {"version": 0, "closed": [], "error": "no 'closed' list", "path": path(explicit)}
    payload.setdefault("path", path(explicit))
    return payload


def _sqlite_family_entries(explicit=None):
    if explicit is not None:
        rdir = Path(explicit).expanduser().resolve().parent
    else:
        rdir = Path(research_paths.resolve(""))
    if not workspace_db.db_path(rdir).exists():
        return []
    out = []
    for bel in workspace_db.list_beliefs(status="ACTIVE", evaluate_reopen=True, limit=200, research_dir=rdir):
        if bel.get("reopen_eligible") or bel.get("verdict") not in workspace_db.BLOCKING_BELIEF_VERDICTS:
            continue
        fam = bel.get("family")
        if fam and not bel.get("dataset_id") and str(bel.get("skeleton_hash") or "") in {"", f"family:{fam}"}:
            out.append({
                "id": bel["belief_id"],
                "type": bel["verdict"],
                "match": {"family": fam},
                "reason": bel.get("reason") or f"epistemic belief ({bel['verdict']})",
                "source": "workspace_db.beliefs",
            })
    return out


def entries(explicit=None):
    """Every closed direction, combining ``closed-families.json`` and active SQLite family beliefs."""
    base = list(load(explicit).get("closed") or [])
    seen = {
        str((item.get("match") or {}).get("family") or "")
        for item in base
        if isinstance(item, dict) and (item.get("match") or {}).get("family")
    }
    for extra in _sqlite_family_entries(explicit):
        fam = (extra.get("match") or {}).get("family")
        if fam and fam not in seen:
            seen.add(fam)
            base.append(extra)
    return base


def closed_families(explicit=None):
    """Mechanism families that are closed, e.g. ``{"option"}``."""
    out = set()
    for entry in entries(explicit):
        match = entry.get("match") or {}
        if match.get("family"):
            out.add(match["family"])
    return out


def reason(family, explicit=None):
    """The reason a family is closed, or ``None`` when it is not."""
    for entry in entries(explicit):
        match = entry.get("match") or {}
        if match.get("family") == family:
            return entry.get("reason")
    return None