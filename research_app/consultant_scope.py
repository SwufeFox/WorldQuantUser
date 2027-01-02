"""Consultant-stage alpha filtering and official BRAIN Pyramid API synchronization.

When an account is an approved Consultant (``onboarding.status == 'CONSULTANT_APPROVED'``
or ``GET /users/self/consultant`` is active), pre-Consultant Challenge/IQC alphas
and parent ``REGION_AGNOSTIC`` wrappers (``type == 'REGION_AGNOSTIC'`` /
``settings.region == 'ALL'``) must be excluded from Consultant book analytics, local
correlation panels, SVD orthogonal projections, Osmosis/Value-Factor accounting, and
prior submission flags.

Pyramid counts and multipliers are synchronized directly from BRAIN's official endpoints:
  - ``GET /users/self/activities/pyramid-multipliers``
  - ``GET /users/self/activities/pyramid-alphas``
  - ``GET /users/self/activities/diversity?grouping=region,delay,dataCategory``
and persisted to ``<research_dir>/pyramid-gaps-live.json`` as the single source of truth.
"""

from __future__ import annotations

from datetime import datetime, timedelta, UTC
from pathlib import Path
import threading
import time
from typing import Any
from zoneinfo import ZoneInfo

import requests

import cache_store
import machine_lib as ml
import research_paths

from .runtime import CliError, with_session

CONSULTANT_STATE_FILENAME = "consultant-state.json"
PYRAMID_SNAPSHOT_FILENAME = "pyramid-gaps-live.json"
GM_PYRAMID_BUFFER_TARGET = 65

_STATE_CACHE_LOCK = threading.Lock()
_STATE_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def _mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def consultant_state_path(research_dir: str | Path | None = None) -> Path:
    """Return ``<research_dir>/consultant-state.json``."""
    rdir = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    return rdir / CONSULTANT_STATE_FILENAME


def pyramid_snapshot_path(research_dir: str | Path | None = None) -> Path:
    """Return ``<research_dir>/pyramid-gaps-live.json``."""
    rdir = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    return rdir / PYRAMID_SNAPSHOT_FILENAME


def clear_caches() -> None:
    """Clear in-memory cached consultant state snapshots."""
    with _STATE_CACHE_LOCK:
        _STATE_CACHE.clear()


def load_consultant_state(research_dir: str | Path | None = None) -> dict[str, Any]:
    """Load persisted consultant account scope state offline (mtime-cached)."""
    path = consultant_state_path(research_dir)
    mt = _mtime_ns(path)
    if mt == 0:
        return {"available": False, "is_consultant": False}
    key = (str(path), mt)
    with _STATE_CACHE_LOCK:
        hit = _STATE_CACHE.get(key)
        if hit is not None:
            return hit
    raw, err = cache_store.load_json(path)
    if err or not isinstance(raw, dict):
        return {"available": False, "is_consultant": False}
    state = dict(raw)
    state["available"] = True
    state["is_consultant"] = bool(state.get("is_consultant"))
    state["_consultant_set"] = frozenset(state.get("consultant_active_ids") or ())
    state["_non_consultant_set"] = frozenset(state.get("non_consultant_ids") or ())
    state["_ra_parent_set"] = frozenset(state.get("ra_parent_ids") or ())
    with _STATE_CACHE_LOCK:
        if len(_STATE_CACHE) > 16:
            _STATE_CACHE.clear()
        _STATE_CACHE[key] = state
    return state


def save_consultant_state(state: dict[str, Any], research_dir: str | Path | None = None) -> Path:
    """Atomically persist consultant account state to ``consultant-state.json``."""
    path = consultant_state_path(research_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in state.items() if not str(k).startswith("_")}
    with cache_store.file_lock(str(path) + ".lock"):
        cache_store.write_json_atomic(path, clean, indent=2)
    clear_caches()
    return path


def is_non_book_container(entry: dict[str, Any] | None) -> bool:
    """Return True for REGION_AGNOSTIC parent wrappers (region=ALL) that hold no standalone PnL."""
    if not isinstance(entry, dict):
        return False
    extra = entry.get("extra") if isinstance(entry.get("extra"), dict) else {}
    atype = str(entry.get("type") or extra.get("platform_type") or "").upper()
    if atype == "REGION_AGNOSTIC":
        return True
    settings = entry.get("settings") if isinstance(entry.get("settings"), dict) else {}
    reg = str(settings.get("region") or entry.get("region") or "").upper()
    return reg == "ALL"


def _is_non_consultant_metadata(entry: dict[str, Any], date_started: str | None) -> bool:
    """Classify pre-Consultant Challenge/IQC alpha records from metadata fields.

    Note: BRAIN mutates even pre-Consultant IQC alphas' ``stage`` field to ``'OS'`` once
    an account is promoted to Consultant, so ``stage == 'OS'`` alone is NOT sufficient
    proof of Consultant origin; ``startDate`` (5-year ``>= 2018-01-01`` Challenge window
    vs 10-year Consultant window), ``grade == 'CHALLENGE'``, and ``dateSubmitted < date_started``
    must all be checked.
    """
    extra = entry.get("extra") if isinstance(entry.get("extra"), dict) else {}
    stage = str(entry.get("stage") or extra.get("platform_stage") or "").upper()
    if stage == "IS":
        return True

    if str(entry.get("grade") or "").upper() == "CHALLENGE":
        return True
    tags = entry.get("tags") or []
    if any(str(t).lower() in {"challenge", "sa_challenge"} for t in tags):
        return True

    settings = entry.get("settings") if isinstance(entry.get("settings"), dict) else {}
    start_date = str(settings.get("startDate") or extra.get("startDate") or "")[:10]
    if start_date and start_date >= "2018-01-01":
        return True

    ds = str(date_started or "")[:10]
    if ds:
        sub_date = str(
            entry.get("dateSubmitted")
            or entry.get("date_submitted")
            or extra.get("dateSubmitted")
            or ""
        )[:10]
        if sub_date:
            if sub_date < ds:
                return True
        else:
            created_date = str(
                entry.get("dateCreated")
                or entry.get("date_created")
                or extra.get("dateCreated")
                or ""
            )[:10]
            if created_date and created_date < ds:
                return True
    return False


def paginate_active_alphas(
    session,
    *,
    strict: bool = False,
    deadline: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch all visible and hidden ACTIVE alphas across the account keyed by ``alpha_id``."""
    out: dict[str, dict[str, Any]] = {}
    for hidden in (False, True):
        seen_scope: set[str] = set()
        offset = 0
        while True:
            page = ml.list_alphas(
                session,
                status="ACTIVE",
                order="-dateSubmitted",
                hidden=hidden,
                alpha_type_not=None,
                offset=offset,
                limit=100,
                deadline=deadline,
            )
            for row in page:
                aid = row.get("id")
                if strict:
                    if not isinstance(aid, str) or not aid or row.get("status") != "ACTIVE":
                        raise ml.ServiceError("ACTIVE Alpha listing returned an invalid record")
                    if aid in seen_scope:
                        raise ml.ServiceError("ACTIVE Alpha listing repeated an ID within one visibility scope")
                    seen_scope.add(aid)
                    out.setdefault(aid, row)
                elif isinstance(aid, str) and aid:
                    out.setdefault(aid, row)
            if len(page) < 100:
                break
            offset += len(page)
    return out


def sync_consultant_state(
    session,
    *,
    research_dir: str | Path | None = None,
    include_alpha_lists: bool = True,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Synchronize Consultant status, leaderboard metrics, and Consultant vs pre-Consultant active alpha IDs."""
    rdir = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    prior = load_consultant_state(rdir)
    profile = ml.fetch_user_profile(session, deadline=deadline)
    consultant_surf = ml.fetch_user_surface(session, "/users/self/consultant", deadline=deadline)
    is_cons = ml.is_consultant_account(profile, consultant_surf)
    cons_data = consultant_surf.get("data") if isinstance(consultant_surf.get("data"), dict) else {}
    date_started = cons_data.get("dateStarted") or prior.get("date_started")
    leaderboard = cons_data.get("leaderboard") if isinstance(cons_data.get("leaderboard"), dict) else {}

    regular_ids: list[str] = list(prior.get("regular_ids") or [])
    super_ids: list[str] = list(prior.get("super_ids") or [])
    ra_parent_ids: list[str] = list(prior.get("ra_parent_ids") or [])
    consultant_active_ids: list[str] = list(prior.get("consultant_active_ids") or [])
    non_consultant_ids: list[str] = list(prior.get("non_consultant_ids") or [])
    complete_capture = bool(prior.get("complete_os_capture"))

    if is_cons and include_alpha_lists:
        all_active = list(paginate_active_alphas(session, deadline=deadline).values())
        regular_ids = []
        super_ids = []
        ra_parent_ids = []
        consultant_active_ids = []
        non_cons_set: set[str] = set()
        for a in all_active:
            aid = str(a.get("id") or "")
            if not aid:
                continue
            if is_non_book_container(a):
                ra_parent_ids.append(aid)
                continue
            if _is_non_consultant_metadata(a, date_started):
                non_cons_set.add(aid)
                continue
            consultant_active_ids.append(aid)
            atype = str(a.get("type") or "REGULAR").upper()
            if atype == "SUPER":
                super_ids.append(aid)
            else:
                regular_ids.append(aid)
        non_consultant_ids = sorted(non_cons_set)
        complete_capture = True

    now_iso = datetime.now(UTC).isoformat()
    payload = {
        "version": 2,
        "as_of": now_iso,
        "user_id": profile.get("id"),
        "genius_level": profile.get("geniusLevel") or profile.get("level"),
        "onboarding_status": (profile.get("onboarding") or {}).get("status"),
        "is_consultant": is_cons,
        "date_started": date_started,
        "leaderboard": leaderboard,
        "complete_os_capture": complete_capture,
        "counts": {
            "consultant_active_total": len(consultant_active_ids),
            "consultant_regular": len(regular_ids),
            "consultant_super": len(super_ids),
            "ra_parent_containers_ignored": len(ra_parent_ids),
            "non_consultant_is_ignored": len(non_consultant_ids),
        },
        "consultant_active_ids": sorted(set(consultant_active_ids)),
        "regular_ids": sorted(set(regular_ids)),
        "super_ids": sorted(set(super_ids)),
        "ra_parent_ids": sorted(set(ra_parent_ids)),
        "non_consultant_ids": sorted(set(non_consultant_ids)),
    }
    save_consultant_state(payload, research_dir=rdir)
    return load_consultant_state(research_dir=rdir)


def ensure_consultant_state(
    session,
    *,
    research_dir: str | Path | None = None,
    max_age_seconds: float = 86400.0,
    include_alpha_lists: bool = True,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Return cached consultant state if fresh; auto-probe BRAIN only on a real HTTP session."""
    rdir = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    path = consultant_state_path(rdir)
    if path.is_file() and max_age_seconds > 0:
        age = time.time() - path.stat().st_mtime
        cached = load_consultant_state(rdir)
        if cached.get("available") and age <= max_age_seconds:
            if not cached.get("is_consultant") or not include_alpha_lists or cached.get("complete_os_capture"):
                return cached
    if not isinstance(session, requests.Session):
        return load_consultant_state(rdir)
    try:
        return sync_consultant_state(
            session,
            research_dir=rdir,
            include_alpha_lists=include_alpha_lists,
            deadline=deadline,
        )
    except (ml.BrainError, Exception):
        return load_consultant_state(rdir)


def is_non_consultant_alpha(
    entry: dict[str, Any] | str,
    *,
    consultant_state: dict[str, Any] | None = None,
    research_dir: str | Path | None = None,
) -> bool:
    """Return True when an alpha should be ignored under Consultant-mode rules.

    Always ignores ``REGION_AGNOSTIC`` parent containers (``region=ALL``).
    When the workspace account is a Consultant:
      - ignores alphas in ``non_consultant_ids`` or ``ra_parent_ids``;
      - ignores alphas with explicit ``stage == 'IS'`` or ``grade == 'CHALLENGE'``;
      - ignores pre-Consultant 5-year Challenge simulations (``startDate >= '2018-01-01'``)
        or submissions strictly before ``consultant.date_started``.
    """
    state = consultant_state if consultant_state is not None else load_consultant_state(research_dir)
    if isinstance(entry, str):
        aid = entry
        if state.get("available"):
            if aid in (state.get("_ra_parent_set") or ()):
                return True
            if state.get("is_consultant") and aid in (state.get("_non_consultant_set") or ()):
                return True
        return False

    if not isinstance(entry, dict):
        return False
    if is_non_book_container(entry):
        return True

    aid = str(entry.get("alpha_id") or entry.get("id") or "")
    if not state.get("available") or not state.get("is_consultant"):
        return False

    if aid:
        if aid in (state.get("_ra_parent_set") or ()):
            return True
        if aid in (state.get("_non_consultant_set") or ()):
            return True
        if aid in (state.get("_consultant_set") or ()):
            return False

    return _is_non_consultant_metadata(entry, state.get("date_started"))


def _normalize_pyramid_key(region: Any, delay: Any, category: Any) -> str:
    reg = str(region or "").strip().upper()
    if isinstance(delay, str) and delay.upper().startswith("D"):
        d_tok = delay.upper()
    else:
        d_tok = f"D{int(delay)}" if delay is not None and str(delay).lstrip("-").isdigit() else "D1"
    if isinstance(category, dict):
        cat = str(category.get("id") or category.get("name") or "").strip().upper()
    else:
        cat = str(category or "").strip().upper()
    return f"{reg}/{d_tok}/{cat}"


def _parse_pyramid_multipliers(raw: dict[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(raw, dict):
        return out
    items = raw.get("pyramids")
    if not isinstance(items, list):
        items = raw.get("results") if isinstance(raw.get("results"), list) else []
    for item in items:
        if not isinstance(item, dict):
            continue
        mult = item.get("multiplier")
        if not isinstance(mult, (int, float)):
            continue
        if item.get("name"):
            key = str(item["name"]).strip().upper().replace("-", "/")
        elif item.get("region") and (item.get("category") or item.get("dataCategory")):
            key = _normalize_pyramid_key(
                item.get("region"),
                item.get("delay", 1),
                item.get("category") or item.get("dataCategory"),
            )
        else:
            continue
        out[key] = float(mult)
    return dict(sorted(out.items()))


def _parse_pyramid_counts(raw: dict[str, Any] | None) -> dict[str, int]:
    """Parse official ``/users/self/activities/pyramid-alphas`` or ``diversity`` payload into ``{REG/D1/CAT: count}``."""
    counts: dict[str, int] = {}
    if not isinstance(raw, dict):
        return counts
    payload = raw.get("data") if ("path" in raw and isinstance(raw.get("data"), dict)) else raw
    if not isinstance(payload, dict):
        return counts

    candidates = (
        payload.get("pyramids")
        or payload.get("records")
        or payload.get("results")
        or payload.get("items")
        or []
    )
    if isinstance(candidates, dict) and isinstance(candidates.get("records"), list):
        schema_props = ((candidates.get("schema") or {}).get("properties") or [])
        col_names = [p.get("name") for p in schema_props if isinstance(p, dict)]
        for row in candidates["records"]:
            if isinstance(row, dict):
                candidates_list = [row]
            elif isinstance(row, (list, tuple)) and col_names and len(row) == len(col_names):
                candidates_list = [dict(zip(col_names, row))]
            else:
                continue
            for item in candidates_list:
                cnt = item.get("alphaCount", item.get("count", item.get("alphas", 0)))
                if isinstance(cnt, (int, float)):
                    if item.get("name") or item.get("pyramid"):
                        key = str(item.get("name") or item.get("pyramid")).strip().upper().replace("-", "/")
                    else:
                        key = _normalize_pyramid_key(
                            item.get("region"),
                            item.get("delay", 1),
                            item.get("category") or item.get("dataCategory"),
                        )
                    if key and "//" not in key:
                        counts[key] = int(cnt)
        return counts

    if isinstance(candidates, list):
        for item in candidates:
            if not isinstance(item, dict):
                continue
            cnt = item.get("alphaCount", item.get("count", item.get("alphas")))
            if cnt is None and isinstance(item.get("alphaIds"), list):
                cnt = len(item["alphaIds"])
            if not isinstance(cnt, (int, float)):
                continue
            if item.get("name") or item.get("pyramid"):
                key = str(item.get("name") or item.get("pyramid")).strip().upper().replace("-", "/")
            elif item.get("region") and (item.get("category") or item.get("dataCategory")):
                key = _normalize_pyramid_key(
                    item.get("region"),
                    item.get("delay", 1),
                    item.get("category") or item.get("dataCategory"),
                )
            else:
                continue
            if key and "//" not in key:
                counts[key] = int(cnt)
    return counts


def sync_official_pyramids(
    session,
    *,
    research_dir: str | Path | None = None,
    sync_consultant: bool = True,
    start_date: str | None = None,
    end_date: str | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Synchronize Consultant state and official BRAIN pyramid counts + multipliers into ``pyramid-gaps-live.json``."""
    rdir = Path(research_dir or research_paths.ensure_dir()).expanduser().resolve()
    c_state = (
        sync_consultant_state(session, research_dir=rdir, include_alpha_lists=True, deadline=deadline)
        if sync_consultant
        else ensure_consultant_state(session, research_dir=rdir, include_alpha_lists=False, deadline=deadline)
    )

    eastern = ZoneInfo("America/New_York")
    today_est = datetime.now(eastern).date()
    # BRAIN's pyramid-alphas `endDate` query filter is an exclusive upper bound (< endDate),
    # so default to tomorrow in EST to include all submissions made today.
    tomorrow_est = (today_est + timedelta(days=1)).isoformat()
    quarter_start = today_est.replace(month=((today_est.month - 1) // 3) * 3 + 1, day=1).isoformat()
    cons_start = str(c_state.get("date_started") or "2020-01-01")[:10]

    explicit_window = bool(start_date or end_date)
    eff_start = start_date or (cons_start if c_state.get("is_consultant") else None)
    eff_end = end_date or tomorrow_est

    errors: dict[str, str] = {}
    mult_raw: dict[str, Any] | None = None
    pyr_window_raw: dict[str, Any] | None = None
    pyr_unbounded_raw: dict[str, Any] | None = None
    pyr_qtr_raw: dict[str, Any] | None = None
    div_raw: dict[str, Any] | None = None

    try:
        mult_raw = ml.fetch_pyramid_multipliers(session, deadline=deadline)
    except Exception as exc:
        errors["pyramid_multipliers"] = str(exc)

    try:
        pyr_unbounded_raw = ml.fetch_pyramid_alphas(session, deadline=deadline)
    except Exception as exc:
        errors["pyramid_alphas_unbounded"] = str(exc)

    if explicit_window and eff_start:
        try:
            pyr_window_raw = ml.fetch_pyramid_alphas(
                session, start_date=eff_start, end_date=eff_end, deadline=deadline
            )
        except Exception as exc:
            errors["pyramid_alphas_window"] = str(exc)

    try:
        pyr_qtr_raw = ml.fetch_pyramid_alphas(
            session, start_date=quarter_start, end_date=tomorrow_est, deadline=deadline
        )
    except Exception as exc:
        errors["pyramid_alphas_quarter"] = str(exc)

    try:
        div_raw = ml.fetch_activities_diversity(session, deadline=deadline)
    except Exception as exc:
        errors["activities_diversity"] = str(exc)

    multipliers = _parse_pyramid_multipliers(mult_raw)
    counts_unbounded = _parse_pyramid_counts(pyr_unbounded_raw)
    counts_window = _parse_pyramid_counts(pyr_window_raw) if pyr_window_raw is not None else {}
    counts_qtr = _parse_pyramid_counts(pyr_qtr_raw)
    counts_div = _parse_pyramid_counts(div_raw)

    # BRAIN's Genius `pyramidCount` resets every calendar quarter (e.g. 2027-Q1 starts 2027-01-01),
    # whereas unbounded `GET /users/self/activities/pyramid-alphas` returns cumulative Consultant
    # lifetime counts across all quarters (merging 2026-Q4 + 2027-Q1). Default strictly to the
    # active Genius quarter (`startDate=quarter_start&endDate=tomorrow_est`), while preserving
    # `lifetime_counts` separately for reference. Active book / SELF_CORRELATION / Osmosis still
    # use full Consultant OS scope in `consultant-state.json`.
    if explicit_window and pyr_window_raw is not None and counts_window:
        primary_counts = counts_window
        primary_source = f"{(pyr_window_raw or {}).get('path', '/users/self/activities/pyramid-alphas')}?startDate={eff_start}&endDate={eff_end}"
    elif pyr_qtr_raw is not None and counts_qtr:
        primary_counts = counts_qtr
        primary_source = f"{(pyr_qtr_raw or {}).get('path', '/users/self/activities/pyramid-alphas')}?startDate={quarter_start}&endDate={tomorrow_est}"
    elif counts_unbounded:
        primary_counts = counts_unbounded
        primary_source = str((pyr_unbounded_raw or {}).get("path", "/users/self/activities/pyramid-alphas"))
    elif counts_div:
        primary_counts = counts_div
        primary_source = "/users/self/activities/diversity?grouping=region,delay,dataCategory"
    else:
        primary_counts = {}
        primary_source = "unavailable"

    lit = {k: v for k, v in sorted(primary_counts.items(), key=lambda kv: (-kv[1], kv[0])) if v >= 3}
    two_of_three = {k: v for k, v in sorted(primary_counts.items()) if v == 2}
    one_of_three = {k: v for k, v in sorted(primary_counts.items()) if v == 1}
    all_universe_keys = set(multipliers) | set(primary_counts)
    blank = {
        k: multipliers.get(k)
        for k in sorted(all_universe_keys)
        if primary_counts.get(k, 0) == 0
    }

    snap = {
        "source": "official_brain_api",
        "primary_endpoint": primary_source,
        "as_of": datetime.now(UTC).isoformat(),
        "is_consultant": bool(c_state.get("is_consultant")),
        "consultant_date_started": c_state.get("date_started"),
        "consultant_counts": c_state.get("counts"),
        "window": {
            "explicit": explicit_window,
            "scope": "explicit" if explicit_window else "current_quarter",
            "start_date": eff_start if explicit_window else quarter_start,
            "end_date_exclusive": eff_end if explicit_window else tomorrow_est,
            "quarter_start": quarter_start,
        },
        "gm_target": GM_PYRAMID_BUFFER_TARGET,
        "lit_count": len(lit),
        "gap_to_gm_target": max(0, GM_PYRAMID_BUFFER_TARGET - len(lit)),
        "total_pyramid_alpha_slots": sum(primary_counts.values()),
        "lit": lit,
        "two_of_three": two_of_three,
        "one_of_three": one_of_three,
        "blank_count": len(blank),
        "blank": blank,
        "all": dict(sorted(primary_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "multipliers": multipliers,
        "quarterly_counts": counts_qtr,
        "lifetime_counts": counts_unbounded,
        "diversity_counts": counts_div,
        "errors": errors,
    }
    snap_path = pyramid_snapshot_path(rdir)
    with cache_store.file_lock(str(snap_path) + ".lock"):
        cache_store.write_json_atomic(snap_path, snap, indent=2)
    return {
        "snapshot_path": str(snap_path),
        "consultant_state_path": str(consultant_state_path(rdir)),
        "consultant_counts": c_state.get("counts"),
        "pyramid_summary": {
            "source": snap["source"],
            "primary_endpoint": snap["primary_endpoint"],
            "as_of": snap["as_of"],
            "lit_count": snap["lit_count"],
            "gm_target": snap["gm_target"],
            "gap_to_gm_target": snap["gap_to_gm_target"],
            "total_pyramid_alpha_slots": snap["total_pyramid_alpha_slots"],
            "two_of_three_count": len(two_of_three),
            "one_of_three_count": len(one_of_three),
            "blank_count": len(blank),
            "multipliers_count": len(multipliers),
            "lit": lit,
            "two_of_three": two_of_three,
            "one_of_three": one_of_three,
        },
        "errors": errors,
    }


def cmd_pyramids_sync(args, _sink):
    """Sync Consultant OS/IS alpha scope and official BRAIN pyramid counts + multipliers."""
    deadline = time.monotonic() + 90.0
    return with_session(
        args,
        lambda s: sync_official_pyramids(
            s,
            research_dir=getattr(args, "research_dir", None),
            sync_consultant=not bool(getattr(args, "skip_consultant", False)),
            start_date=getattr(args, "start_date", None),
            end_date=getattr(args, "end_date", None),
            deadline=deadline,
        ),
        deadline=deadline,
    )


def cmd_pyramids_status(args, _sink):
    """Read the synced official pyramid snapshot and consultant scope offline (or auto-sync with --refresh)."""
    rdir = Path(getattr(args, "research_dir", None) or research_paths.research_dir()).expanduser().resolve()
    if getattr(args, "refresh", False):
        return cmd_pyramids_sync(args, _sink)
    snap_path = pyramid_snapshot_path(rdir)
    raw, err = cache_store.load_json(snap_path)
    if err or not isinstance(raw, dict):
        raise CliError(
            "NOT_FOUND",
            f"pyramid snapshot not found or unreadable at {snap_path}",
            "run `python research_cli.py book pyramids sync` (or `auth sync`) to pull authoritative pyramid data from BRAIN",
        )
    c_state = load_consultant_state(rdir)
    reg_filter = str(getattr(args, "region", "") or "").strip().upper()

    def _flt(d: dict[str, Any]) -> dict[str, Any]:
        if not reg_filter:
            return d
        return {k: v for k, v in d.items() if k.startswith(f"{reg_filter}/")}

    lit = _flt(raw.get("lit") or {})
    two = _flt(raw.get("two_of_three") or {})
    one = _flt(raw.get("one_of_three") or {})
    mults = _flt(raw.get("multipliers") or {})
    blank = _flt(raw.get("blank") or {})
    return {
        "snapshot_path": str(snap_path),
        "source": raw.get("source", "legacy_local"),
        "primary_endpoint": raw.get("primary_endpoint"),
        "as_of": raw.get("as_of"),
        "is_consultant": c_state.get("is_consultant"),
        "consultant_date_started": c_state.get("date_started"),
        "consultant_counts": c_state.get("counts"),
        "region_filter": reg_filter or None,
        "lit_count": len(lit),
        "gm_target": GM_PYRAMID_BUFFER_TARGET,
        "gap_to_gm_target": max(0, GM_PYRAMID_BUFFER_TARGET - len(raw.get("lit") or {})),
        "two_of_three_count": len(two),
        "one_of_three_count": len(one),
        "blank_count": len(blank),
        "lit": lit,
        "two_of_three": two,
        "one_of_three": one,
        "two_of_three_multipliers": {k: mults.get(k, (raw.get("multipliers") or {}).get(k)) for k in two},
        "one_of_three_multipliers": {k: mults.get(k, (raw.get("multipliers") or {}).get(k)) for k in one},
        "top_multipliers": dict(sorted(mults.items(), key=lambda kv: (-float(kv[1] or 0), kv[0]))[:40]),
    }
