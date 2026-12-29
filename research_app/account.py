"""Account access and local session/catalog cache commands."""

from __future__ import annotations

import os
import time

import cache_store
import machine_lib as ml
import research_paths
import simulation_capabilities

DIAGNOSTIC_SECONDS = 25.0
PROBE_SECONDS = 5.0

def _equity_scope_samples(options):
    """Choose one native-advertised universe/delay per equity region."""
    fields = options
    for key in ("actions", "POST", "settings", "children"):
        fields = fields.get(key) if isinstance(fields, dict) else None
    evidence = {"state": "unknown", "source": "live OPTIONS /simulations",
                "instrument_type": "EQUITY", "advertised_regions": [], "issues": []}
    instruments = simulation_capabilities.choice_values(fields.get("instrumentType"), {}) if isinstance(fields, dict) else None
    if instruments is None:
        evidence["issues"].append("instrument_type_choices_unavailable")
        return [], evidence
    if "EQUITY" not in instruments:
        evidence.update(state="verified", equity_supported=False)
        return [], evidence
    regions = simulation_capabilities.choice_values(fields.get("region"), {"instrumentType": "EQUITY"})
    if regions == []:
        evidence.update(state="verified", equity_supported=True)
        return [], evidence
    regions = [value for value in (regions or []) if isinstance(value, str) and value]
    evidence["advertised_regions"] = regions
    if not regions:
        evidence["issues"].append("equity_region_choices_unavailable")
    scopes = []
    for region in regions:
        context = {"instrumentType": "EQUITY", "region": region}
        advertised_delays = simulation_capabilities.choice_values(fields.get("delay"), context)
        delays = [int(value) for value in (advertised_delays or [])
                  if (type(value) is int and value >= 0)
                  or (isinstance(value, str) and value.isdecimal())]
        if not delays:
            evidence["issues"].append({"region": region, "reason": "delay_choices_unavailable"})
            continue
        delay = ml.DEFAULT_SETTINGS["delay"]
        context["delay"] = delay if delay in delays else delays[0]
        universes = [value for value in (simulation_capabilities.choice_values(fields.get("universe"), context) or [])
                     if isinstance(value, str) and value]
        if not universes:
            evidence["issues"].append({"region": region, "reason": "universe_choices_unavailable"})
            continue
        universe = ml.DEFAULT_SETTINGS["universe"]
        scopes.append({**context, "universe": universe if universe in universes else universes[0]})
    evidence["state"] = "verified" if not evidence["issues"] else "unknown"
    return scopes, evidence


def _data_access(session, *, deadline=None):
    """Keep live sampled access, empty catalogs and unavailable evidence distinct."""
    result = {"state": "unknown", "regions": [], "probes": [],
              "coverage": "one advertised equity universe/delay per advertised region; not all combinations"}
    now = time.monotonic()
    if deadline is not None and now >= deadline:
        result["settings"] = {"state": "unknown", "reason": "diagnostic_budget_expired"}
        return result
    try:
        snapshot = simulation_capabilities.fetch(
            session, refresh=True, deadline=None if deadline is None else min(deadline, now + PROBE_SECONDS))
    except ml.AuthError:
        raise
    except ml.BrainError as exc:
        result["settings"] = {"state": "unknown", "error": {"code": exc.code, "message": str(exc)}}
        return result
    result["capabilities"] = snapshot
    if snapshot.get("error"):
        result["settings"] = {"state": "unknown", "error": snapshot["error"]}
        return result
    scopes, evidence = _equity_scope_samples(
        {"actions": {"POST": {"settings": {"children": snapshot["settings_schema"]}}}})
    result["settings"] = evidence
    for scope in scopes:
        cache = {}
        row = {"scope": scope, "state": "unknown", "metadata": cache}
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            row["reason"] = "diagnostic_budget_expired"
            result["probes"].append(row)
            continue
        try:
            records = ml.get_datasets(session, instrument_type=scope["instrumentType"],
                                      region=scope["region"], universe=scope["universe"],
                                      delay=scope["delay"], limit=1, refresh=True, report=cache,
                                      deadline=None if deadline is None else min(deadline, now + PROBE_SECONDS))
            fresh = cache.get("hit") is False and not any(
                cache.get(key) for key in ("stale", "degraded", "error"))
            valid = isinstance(records, list) and all(
                isinstance(record, dict) and isinstance(record.get("id"), str) and record["id"]
                for record in records)
            # One live dataset proves existence even if limit=1 stops paging.
            # An empty prefix only proves absence when enumeration completed.
            if fresh and valid and (records or cache.get("complete") is True):
                row["state"] = "available" if records else "empty"
                row["dataset_count_lower_bound"] = len(records or [])
                if records:
                    result["regions"].append(scope["region"])
        except ml.AuthError:
            raise
        except ml.BrainError as exc:
            row["error"] = {"code": exc.code, "message": str(exc)}
        result["probes"].append(row)
    if evidence["state"] == "verified" and all(row["state"] != "unknown" for row in result["probes"]):
        result["state"] = "verified"
    return result


def cmd_auth_check(args, _sink):
    """Verify BRAIN credentials, report permissions, session cache state and accessible data regions."""
    meta = {}
    deadline = time.monotonic() + DIAGNOSTIC_SECONDS
    session = ml.load_session(use_cache=not args.no_cache, refresh=args.relogin,
                              meta=meta, deadline=deadline)
    info = ml.session_status()
    access = _data_access(session, deadline=deadline)
    return {
        "authenticated": True,
        "user_id": info.get("user_id"),
        "permissions": info.get("permissions"),
        "token_lifetime_seconds": info.get("expires_in_seconds"),
        "data_regions": access["regions"],
        "data_scope_evidence": access,
        "session": {
            "cached": meta.get("cached"),
            "reason": meta.get("reason"),
            "cache_state": meta.get("cache_state"),
            "source": info.get("source"),
            "path": info.get("path"),
            "expires_at": info.get("expires_at"),
            "expires_in_seconds": info.get("expires_in_seconds"),
            "age_seconds": info.get("age_seconds"),
        },
        "metadata_cache": ml.metadata_cache_policy(),
        "note": "data_regions confirms only sampled live equity scopes; empty, unknown and unprobed scopes are distinct",
    }


def cmd_auth_logout(args, _sink):
    """Forget the cached session, and optionally revoke it on BRAIN."""
    if getattr(args, "remote", False):
        result = ml.logout_session(remote=True)
        result["note"] = (
            "Revoked the BRAIN session server-side and cleared the local cache."
            if result.get("remote_revoked")
            else "Cleared the local session cache; no active remote session was revoked."
        )
        return result
    removed = ml.invalidate_session()
    return {
        "logged_out": removed,
        "session_path": str(ml.session_cache_path()),
        "note": ("Removed only the local cookie cache; pass --remote to also "
                 "revoke the session server-side via DELETE /authentication."),
    }


def cmd_auth_profile(args, _sink):
    """Read the authenticated user's profile and optional consultant/pyramid surfaces."""
    from .runtime import with_session

    deadline = time.monotonic() + DIAGNOSTIC_SECONDS

    def work(session):
        profile = ml.fetch_user_profile(session, deadline=deadline)
        surfaces = (
            ml.fetch_consultant_summary(session, deadline=deadline)
            if getattr(args, "consultant", False)
            else None
        )
        return profile, surfaces

    profile, surfaces = with_session(args, work, deadline=deadline)
    result = {"profile": profile}
    if surfaces is not None:
        result["surfaces"] = surfaces
    return result


def _paginated(session, path, label, deadline):
    """Read one paginated BRAIN list and return its rows plus the reported count."""
    payload = ml.request_json(session, "GET", path, deadline=deadline)
    if not isinstance(payload, dict):
        raise ml.ServiceError(f"{label} returned a non-object payload")
    rows = payload.get("results") or []
    if not isinstance(rows, list):
        raise ml.ServiceError(f"{label} returned a non-list results field")
    return payload.get("count"), rows


def cmd_activities(args, _sink):
    """List the activity and payment categories recorded on the account."""
    from .runtime import with_session

    deadline = time.monotonic() + DIAGNOSTIC_SECONDS
    limit = int(getattr(args, "limit", 50) or 50)

    def work(session):
        count, rows = _paginated(session, "/users/self/activities", "platform activities", deadline)
        kept = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            entry = {"name": row.get("name"), "title": row.get("title")}
            if row.get("dateCreated"):
                entry["date"] = str(row["dateCreated"])[:10]
            kept.append(entry)
        kept = kept[:limit]
        return {"count": count, "activities": kept}

    return with_session(args, work, deadline=deadline)


def cmd_teams(args, _sink):
    """List the teams this account belongs to."""
    from .runtime import with_session

    deadline = time.monotonic() + DIAGNOSTIC_SECONDS
    limit = int(getattr(args, "limit", 50) or 50)

    def work(session):
        count, rows = _paginated(session, "/users/self/teams", "platform teams", deadline)
        kept = [{key: row.get(key) for key in ("id", "name", "status", "dateCreated") if key in row}
                for row in rows if isinstance(row, dict)][:limit]
        return {"count": count, "teams": kept}

    return with_session(args, work, deadline=deadline)


def cmd_leaderboard(args, _sink):
    """Read the consultant leaderboard block: correlations, counts, osmosis rank, factors."""
    from .runtime import with_session

    deadline = time.monotonic() + DIAGNOSTIC_SECONDS

    def work(session):
        payload = ml.request_json(session, "GET", "/users/self/consultant", deadline=deadline)
        if not isinstance(payload, dict):
            raise ml.ServiceError("consultant summary returned a non-object payload")
        board = payload.get("leaderboard")
        if not isinstance(board, dict):
            raise ml.ServiceError("consultant summary carried no leaderboard block")
        return {"date_started": payload.get("dateStarted"), "leaderboard": board}

    return with_session(args, work, deadline=deadline)


def cmd_messages(args, _sink):
    """List platform notices: theme launches, quota changes, eligibility and Osmosis reminders."""
    import html as _html
    import re as _re
    from .runtime import with_session

    deadline = time.monotonic() + DIAGNOSTIC_SECONDS
    since = (getattr(args, "since", None) or "").strip()
    unread_only = bool(getattr(args, "unread", False))
    full = bool(getattr(args, "full", False))
    limit = int(getattr(args, "limit", 50) or 50)

    def text_of(value):
        raw = str(value or "")
        plain = _re.sub(r"<[^>]+>", " ", raw)
        return _re.sub(r"\s+", " ", _html.unescape(plain)).strip()

    def project(payload):
        rows = []
        for row in payload.get("results") or []:
            if not isinstance(row, dict):
                continue
            created = str(row.get("dateCreated") or "")
            if since and created[:10] < since:
                continue
            if unread_only and row.get("read"):
                continue
            body = text_of(row.get("description"))
            entry = {"id": row.get("id"), "type": row.get("type"),
                     "title": row.get("title"), "date": created[:10], "read": row.get("read"),
                     "text": body if full else body[:240]}
            rows.append(entry)
        return {"count": payload.get("count"), "since": since or None,
                "unread_only": unread_only, "messages": rows}

    return with_session(args, lambda session: project(
        ml.fetch_messages(session, limit=limit, deadline=deadline)), deadline=deadline)


def cmd_auth_competitions(args, _sink):
    """List enrolled competitions, all platform challenges, or one competition's details."""
    from .runtime import with_session

    deadline = time.monotonic() + DIAGNOSTIC_SECONDS
    competition_id = getattr(args, "competition_id", None)
    mine = not getattr(args, "all", False)
    payload = with_session(
        args,
        lambda session: ml.fetch_competitions(
            session, mine=mine, competition_id=competition_id, deadline=deadline
        ),
        deadline=deadline,
    )
    if competition_id is not None:
        return {"competition_id": competition_id, "competition": payload}
    return {
        "scope": "enrolled" if mine else "all",
        "count": len(payload),
        "competitions": payload,
    }


#: Endpoints worth knowing the status of, and why. Probing them turns "the platform
#: probably does not expose X" into a measured fact - the difference between a
#: remembered constraint and an invented one.
PROBE_PATHS = (
    ("/users/self/alphas", "own alpha list"),
    ("/alphas/{alpha}", "one alpha record (metrics, checks, grade)"),
    ("/alphas", "global alpha enumeration (expected 405)"),
    ("/leaderboards", "leaderboard (expected 404)"),
    ("/users/self/competitions", "own competitions, where your rank lives"),
    ("/alphas/{alpha}/correlations/prod", "production correlation detail (level-gated)"),
    ("/alphas/{alpha}/correlations/power-pool", "Power Pool correlation detail"),
    ("/alphas/{alpha}/recordsets/daily-pnl", "daily PnL recordset"),
    ("/users/self/consultant", "consultant surface (level-gated)"),
    ("/users/self", "authenticated user profile"),
)


def cmd_api_probe(args, _sink):
    """Probe a fixed list of BRAIN endpoints and report their HTTP status.

    The point is not to discover features but to retire assumptions: a 403 and a 404
    mean different things (level-gated versus absent), and both get mistaken for
    "the platform cannot do this" in a write-up.
    """
    import requests

    alpha_id = getattr(args, "alpha", None)
    deadline = time.monotonic() + DIAGNOSTIC_SECONDS
    session = ml.load_session(use_cache=not getattr(args, "no_cache", False),
                              refresh=getattr(args, "relogin", False), deadline=deadline)
    rows = []
    for path, purpose in PROBE_PATHS:
        if "{alpha}" in path and not alpha_id:
            rows.append({"path": path, "purpose": purpose, "status": None, "note": "no --alpha given"})
            continue
        target = path.replace("{alpha}", alpha_id) if alpha_id else path
        row = {"path": target, "purpose": purpose, "status": None}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            rows.append({**row, "note": "diagnostic budget expired"})
            continue
        try:
            response = session.request("GET", ml.BRAIN_API_URL + target,
                                       timeout=min(PROBE_SECONDS, remaining), allow_redirects=False)
            status = response.status_code
        except requests.RequestException as exc:
            rows.append({**row, "note": type(exc).__name__})
            continue
        note = {
            200: "available",
            403: "level-gated (exists, your account may not read it)",
            404: "absent",
            405: "exists but rejects GET",
        }.get(status, "")
        rows.append({**row, "status": status, "note": note})
    return {"probed": len(rows), "alpha": alpha_id, "endpoints": rows,
            "note": ("403 and 404 are different findings: one is a level gate, the "
                     "other is an endpoint that does not exist.")}


def cmd_cache_info(args, _sink):
    """Describe what is cached, how fresh it is, and where it lives."""
    root = research_paths.cache_root()
    stats = cache_store.cache_stats(root)
    catalog = {}
    meta_root = research_paths.metadata_root()
    if os.path.isdir(meta_root):
        for kind in sorted(os.listdir(meta_root)):
            kind_dir = os.path.join(meta_root, kind)
            if not os.path.isdir(kind_dir):
                continue
            entries = []
            for name in sorted(os.listdir(kind_dir)):
                if not name.endswith(".json"):
                    continue
                entry = cache_store.read_entry(os.path.join(kind_dir, name))
                entries.append({
                    "file": name,
                    "fresh": entry["fresh"],
                    "age_seconds": None if entry.get("age_seconds") is None
                    else round(entry["age_seconds"], 1),
                    "expires_in_seconds": None if entry.get("expires_in") is None
                    else round(entry["expires_in"], 1),
                    "error": entry.get("error"),
                })
            catalog[kind] = {
                "entries": len(entries),
                "fresh": sum(1 for e in entries if e["fresh"]),
                "oldest_age_seconds": max(
                    [e["age_seconds"] for e in entries
                     if e["age_seconds"] is not None] or [None])
                if entries else None,
            }
    return {
        "cache_root": root,
        "policy": {
            "metadata": ml.metadata_cache_policy(),
            "session": {
                "single_flight": True,
                "file_mode": "0600",
                "lock_timeout_seconds": ml.login_lock_timeout(),
            },
        },
        "session": ml.session_status(),
        "metadata": catalog,
        "stats": stats,
    }


def cmd_cache_clear(args, _sink):
    """Drop cached data. Locks are kept so a running process is not disturbed."""
    root = research_paths.cache_root()
    scope = args.kind
    removed = {"session": 0, "metadata": 0}
    if scope in ("all", "session"):
        removed["session"] = 1 if ml.invalidate_session() else 0
    if scope in ("all", "metadata"):
        removed["metadata"] = cache_store.clear_dir(research_paths.metadata_root(),
                                                   keep_locks=True)
    return {
        "cleared": scope,
        "removed": removed,
        "cache_root": root,
        "kept_locks": True,
    }


def cmd_auth_sync(args, _sink):
    """Sync Consultant OS/IS scope, official pyramids, leaderboard, income readiness, and local themes."""
    from . import book_state, consultant_scope, themes
    from .runtime import with_session

    deadline = time.monotonic() + 90.0
    rdir = getattr(args, "research_dir", None)

    def work(session):
        pyramids = consultant_scope.sync_official_pyramids(
            session,
            research_dir=rdir,
            sync_consultant=not bool(getattr(args, "skip_consultant", False)),
            start_date=getattr(args, "start_date", None),
            end_date=getattr(args, "end_date", None),
            deadline=deadline,
        )
        leaderboard_block = None
        leaderboard_error = None
        try:
            consultant_payload = ml.request_json(session, "GET", "/users/self/consultant", deadline=deadline)
            if isinstance(consultant_payload, dict) and isinstance(consultant_payload.get("leaderboard"), dict):
                leaderboard_block = {
                    "date_started": consultant_payload.get("dateStarted"),
                    "leaderboard": consultant_payload["leaderboard"],
                }
        except Exception as exc:
            leaderboard_error = str(exc)

        income_block = None
        income_error = None
        try:
            income_block = book_state.income_readiness(session)
        except Exception as exc:
            income_error = str(exc)

        theme_data = themes.catalog(rdir)
        return {
            "pyramids": pyramids,
            "leaderboard": leaderboard_block,
            "leaderboard_error": leaderboard_error,
            "income": income_block,
            "income_error": income_error,
            "themes": {
                "path": theme_data["path"],
                "count": len(theme_data["themes"]),
                "scanned_records": theme_data["scanned_records"],
                "themes": theme_data["themes"][:20],
            },
        }

    return with_session(args, work, deadline=deadline)

