"""Shared interpretation of observed platform checks.

This module describes the records supplied by a caller. It does not establish
that an endpoint finished, that every applicable check was returned, or that a
numeric value overrides the platform's verdict.
"""

from __future__ import annotations

from copy import deepcopy


# This entry is a client diagnostic, never a platform check or a coverage rule.
CLIENT_PARSE_ERROR = "__CLIENT_CHECK_PARSE_ERROR__"
ADVISORY_CHECK_NAMES = frozenset({"MATCHES_PYRAMID", "MATCHES_THEMES", "MATCHES_COMPETITION", "OSMOSIS_ALLOCATION"})


def _parse_error(code, records):
    return {"result": None, "source": "client_parser", "client_parse_error": code,
            "raw_records": deepcopy(records)}


def check_observations(record):
    """Return each provider observation for one normalized check name."""
    if not isinstance(record, dict):
        return ()
    observations = record.get("observations")
    if isinstance(observations, list) and observations and all(isinstance(row, dict) for row in observations):
        return observations
    return (record,)


def _advisory_observations(records):
    observations = []
    for raw in records:
        record = deepcopy(raw) if isinstance(raw, dict) else {"result": raw}
        record.pop("name", None)
        observations.extend(check_observations(record))
    states = {str(record.get("result") or "").strip().upper() for record in observations}
    if "FAIL" in states:
        result = "FAIL"
    elif "ERROR" in states:
        result = "ERROR"
    elif states - {"PASS", "WARNING"}:
        result = "PENDING"
    else:
        result = "WARNING" if "WARNING" in states else "PASS"
    return {"result": result, "observations": observations}


def normalize_checks(checks):
    """Copy a platform list or name-to-record mapping without losing metadata.

    Advisory matches can report several observations under one name. Other
    duplicate names stay unresolved with their original occurrences attached.
    Unnamed or malformed rows go in an explicitly client-owned diagnostic entry.
    """
    if isinstance(checks, dict):
        records = checks.items()
        mapping = True
    elif isinstance(checks, list):
        records = ((record.get("name") if isinstance(record, dict) else None, record)
                   for record in checks)
        mapping = False
    else:
        return {} if checks is None else {
            CLIENT_PARSE_ERROR: _parse_error("invalid_checks_container", [checks])}

    normalized = {}
    occurrences = {}
    malformed = []
    for name, record in records:
        if name == CLIENT_PARSE_ERROR and mapping and isinstance(record, dict) and (
                record.get("source") == "client_parser" and record.get("client_parse_error")):
            # Preserve our own persisted diagnostic without nesting it again.
            normalized[name] = deepcopy(record)
            continue
        if not isinstance(name, str) or not name.strip() or name == CLIENT_PARSE_ERROR:
            malformed.append({"key": name, "record": record} if mapping else record)
            continue
        body = dict(record) if isinstance(record, dict) else {"result": record}
        body.pop("name", None)
        prior = occurrences.setdefault(name, [])
        if (name in ADVISORY_CHECK_NAMES and body.get("source") == "client_parser"
                and body.get("client_parse_error") == "duplicate_check_name"
                and isinstance(body.get("raw_records"), list) and body["raw_records"]):
            prior.extend(body["raw_records"])
            normalized[name] = _advisory_observations(prior)
            continue
        prior.append(record)
        if len(prior) == 1:
            normalized[name] = body
        elif name in ADVISORY_CHECK_NAMES:
            normalized[name] = _advisory_observations(prior)
        else:
            normalized[name] = _parse_error("duplicate_check_name", prior)
    if malformed:
        previous = normalized.get(CLIENT_PARSE_ERROR) or {}
        normalized[CLIENT_PARSE_ERROR] = _parse_error(
            "invalid_check_records", list(previous.get("raw_records") or []) + malformed)
    return normalized


def platform_check_names(checks):
    """Observed platform names, excluding the client's malformed-payload record."""
    return set(normalize_checks(checks)) - {CLIENT_PARSE_ERROR}


def summarize_checks(checks, required=()):
    """Report observed outcomes and explicitly required but absent checks.

    ``passed`` includes nonblocking warnings, matching the existing shelf
    summary; ``warned`` identifies that subset. ``failed`` includes FAIL and
    operational ERROR so neither can permit progression. ERROR is also exposed
    in ``errored`` and is not resolved scientific evidence. Every other unknown
    result and every absent required name remains ``pending``.

    ``resolved`` means a nonempty observed set with no pending/error outcomes.
    It is separate from any caller's endpoint-completion or coverage evidence.
    """
    normalized = normalize_checks(checks)
    buckets = {key: set() for key in ("passed", "failed", "pending", "warned", "errored")}
    for name, record in normalized.items():
        if record.get("source") == "client_parser" and record.get("client_parse_error"):
            buckets["pending"].add(name)
            continue
        value = record.get("result")
        result = value.strip().upper() if isinstance(value, str) else None
        if result in {"PASS", "WARNING"}:
            buckets["passed"].add(name)
            if result == "WARNING":
                buckets["warned"].add(name)
        elif result in {"FAIL", "ERROR"}:
            buckets["failed"].add(name)
            if result == "ERROR":
                buckets["errored"].add(name)
        else:
            buckets["pending"].add(name)
    buckets["pending"].update(name for name in required
                              if name != CLIENT_PARSE_ERROR and name not in normalized)
    return {
        **{key: sorted(names) for key, names in buckets.items()},
        "available": bool(platform_check_names(normalized)),
        "resolved": bool(normalized) and not buckets["pending"] and not buckets["errored"],
    }
