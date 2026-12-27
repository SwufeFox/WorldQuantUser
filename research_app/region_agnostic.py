"""Native Region Agnostic Alpha (type=REGION_AGNOSTIC, region=ALL) simulation, triage, and audit."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, UTC
from pathlib import Path

import requests

import machine_lib as ml
import research_paths

from . import wave_lineage
from .runtime import (
    CliError,
    TERMINAL_SIM_STATUSES,
    get_json_with_retry,
    parse_retry_after,
    poll_simulation_location,
    with_session,
)
from .sim_settings import normalize_brain_sim_settings

BRAIN_API_BASE = "https://api.worldquantbrain.com"
VALID_RA_UNIVERSES = ("SMALL", "MEDIUM", "LARGE")
VALID_RA_NEUTRALIZATIONS = (
    "NONE",
    "REVERSION_AND_MOMENTUM",
    "STATISTICAL",
    "CROWDING",
    "FAST",
    "SLOW",
    "MARKET",
    "SECTOR",
    "INDUSTRY",
    "SUBINDUSTRY",
    "SLOW_AND_FAST",
)
RA_UNIVERSE_MAPPING = {
    "LARGE": {"ASI": "MINVOL1M", "EUR": "TOP2500", "GLB": "MINVOL1M", "USA": "TOP3000"},
    "MEDIUM": {"ASI": "MINVOL10M", "EUR": "TOP1200", "GLB": "MINVOL10M", "USA": "TOP2000"},
    "SMALL": {"ASI": "TOP500", "EUR": "TOP800", "GLB": "TOPDIV3000", "USA": "TOP1000"},
}

DEFAULT_RA_SETTINGS = {
    "instrumentType": "EQUITY",
    "region": "ALL",
    "universe": "LARGE",
    "delay": 1,
    "decay": 6,
    "neutralization": "STATISTICAL",
    "truncation": 0.08,
    "pasteurization": "ON",
    "unitHandling": "VERIFY",
    "nanHandling": "OFF",
    "language": "FASTEXPR",
    "maxTrade": "OFF",
    "testPeriod": "P0Y0M",
    "visualization": False,
}

_LEDGER_LOCK = threading.Lock()


def build_ra_payload(expression: str, settings: dict | None = None) -> dict:
    """Validate and construct a canonical BRAIN POST /simulations payload for type=REGION_AGNOSTIC."""
    expr = str(expression or "").strip()
    if not expr:
        raise CliError(
            "INVALID_INPUT",
            "expression cannot be empty",
            "pass --expression or include 'expression' in each spec arm",
        )

    merged = normalize_brain_sim_settings(DEFAULT_RA_SETTINGS, settings)

    if merged["region"] != "ALL":
        raise CliError(
            "INVALID_INPUT",
            f"region={merged['region']!r} invalid for REGION_AGNOSTIC",
            "REGION_AGNOSTIC simulations require region='ALL'",
        )
    if merged["delay"] != 1:
        raise CliError(
            "INVALID_INPUT",
            f"delay={merged['delay']} invalid for REGION_AGNOSTIC",
            "REGION_AGNOSTIC simulations only support delay=1",
        )
    if merged["universe"] not in VALID_RA_UNIVERSES:
        raise CliError(
            "INVALID_INPUT",
            f"universe={merged['universe']!r} invalid for REGION_AGNOSTIC",
            f"choose one of {', '.join(VALID_RA_UNIVERSES)}",
        )
    if merged["neutralization"] not in VALID_RA_NEUTRALIZATIONS:
        raise CliError(
            "INVALID_INPUT",
            f"neutralization={merged['neutralization']!r} unsupported on region=ALL",
            f"choose one of {', '.join(VALID_RA_NEUTRALIZATIONS)}",
        )

    return {
        "type": "REGION_AGNOSTIC",
        "settings": merged,
        "regular": expr,
    }


def parse_ra_child(child_doc: dict) -> dict:
    """Normalize a BRAIN RA Child Alpha document into a compact summary dict."""
    ism = child_doc.get("is") or {}
    st = child_doc.get("settings") or {}
    checks = ism.get("checks") or []
    fails = [ch["name"] for ch in checks if ch.get("result") == "FAIL"]

    def _check_val(name: str):
        for ch in checks:
            if ch.get("name") == name:
                return ch.get("value")
        return None

    pyr = next((ch for ch in checks if ch.get("name") == "MATCHES_PYRAMID"), None)
    return {
        "id": child_doc.get("id"),
        "region": st.get("region"),
        "universe": st.get("universe"),
        "neutralization": st.get("neutralization"),
        "fitness": ism.get("fitness"),
        "sharpe": ism.get("sharpe"),
        "returns_pct": round((ism.get("returns") or 0.0) * 100.0, 2),
        "turnover_pct": round((ism.get("turnover") or 0.0) * 100.0, 2),
        "margin_bp": round((ism.get("margin") or 0.0) * 10000.0, 1),
        "drawdown_pct": round((ism.get("drawdown") or 0.0) * 100.0, 2),
        "cluster_test": _check_val("CLUSTER_TEST"),
        "subu": _check_val("LOW_SUB_UNIVERSE_SHARPE"),
        "s2y": _check_val("LOW_2Y_SHARPE") or _check_val("IS_LADDER_SHARPE"),
        "pyramid": (pyr or {}).get("result"),
        "n_fails": len(fails),
        "fails": fails,
    }


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_sim_url(loc: str) -> str:
    loc = str(loc or "").strip()
    if not loc:
        return ""
    if ml.valid_simulation_id(loc):
        return ml._validated_progress_url(f"/simulations/{loc}")
    return ml._validated_progress_url(loc)


def _sim_id_from_url(sim_url: str) -> str | None:
    cleaned = str(sim_url or "").strip().rstrip("/")
    if not cleaned:
        return None
    return cleaned.rsplit("/", 1)[-1] or None


def _append_ra_ledger(ledger_path: Path, rec: dict) -> None:
    with _LEDGER_LOCK:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()


def _clamp_ra_workers(raw, default: int = 4) -> int:
    """Clamp RA concurrency worker count to the supported 1..4 range."""
    value = default if raw is None else int(raw)
    return max(1, min(value, 4))


def _ra_worker_budget(total_workers: int, parent_count: int) -> tuple[int, int]:
    """Allocate a single bounded concurrency cap across outer parent and inner child workers."""
    cap = _clamp_ra_workers(total_workers, default=4)
    if cap <= 1 or parent_count <= 0:
        return 1, 1
    outer = min(cap, parent_count)
    inner = max(1, cap // outer)
    return outer, inner


class _RaSessionRefresher:
    """Single-flight locked 401 session refresher with clean owned-session teardown."""

    def __init__(self, root_session):
        self._root = root_session
        self._lock = threading.Lock()
        self._generation = 0
        self._session_gens: dict[int, int] = {id(root_session): 0}
        self._base = None
        self._owned: list[object] = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False

    def _close_quietly(self, sess) -> None:
        if sess is None or sess is self._root or sess is self._base:
            return
        close_fn = getattr(sess, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    def _clone_base(self, base):
        if ml.can_isolate_session(base):
            cloned = ml.isolated_session(base)
            self._owned.append(cloned)
            return cloned
        return base

    def refresh(self, old_sess):
        """Perform at most one ``ml.login()`` per auth generation and return a fresh worker session."""
        with self._lock:
            old_gen = self._session_gens.get(id(old_sess), 0)
            if self._base is not None and old_gen < self._generation:
                fresh = self._clone_base(self._base)
                self._session_gens[id(fresh)] = self._generation
                to_close = old_sess if old_sess is not fresh else None
                prev_base = None
            else:
                new_base = ml.login()
                prev_base = self._base
                self._base = new_base
                self._generation += 1
                self._owned.append(new_base)
                fresh = self._clone_base(new_base)
                self._session_gens[id(new_base)] = self._generation
                self._session_gens[id(fresh)] = self._generation
                to_close = old_sess if old_sess is not fresh else None
        if to_close is not None:
            self._close_quietly(to_close)
        if prev_base is not None and prev_base is not new_base and prev_base is not to_close:
            self._close_quietly(prev_base)
        return fresh

    def close(self) -> None:
        """Close every session created by this refresher (never closing the caller's root session)."""
        with self._lock:
            owned = list(self._owned)
            self._owned.clear()
            self._base = None
        seen_ids: set[int] = set()
        for sess in owned:
            sid = id(sess)
            if sess is self._root or sid in seen_ids:
                continue
            seen_ids.add(sid)
            close_fn = getattr(sess, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


def _default_on_401(on_401):
    return on_401 if on_401 is not None else (lambda _s: ml.login())


def _get_json_retry_sess(sess, url: str, retries: int = 8, *, on_401=None) -> tuple[object, dict]:
    sess, data = get_json_with_retry(
        sess, url, timeout=30, attempts=retries, on_401=_default_on_401(on_401), sleep_fn=time.sleep,
    )
    return sess, ({} if data is None else data)


def _get_json_retry(sess, url: str, retries: int = 8, *, on_401=None) -> dict:
    _, data = _get_json_retry_sess(sess, url, retries=retries, on_401=on_401)
    return data


def _fetch_json_batch(
    sess,
    urls: list[str],
    *,
    retries: int = 8,
    max_workers: int = 1,
    on_401=None,
) -> tuple[object, list[dict]]:
    """Fetch JSON documents in input order with session-isolated fail-fast concurrency."""
    if not urls:
        return sess, []
    if max_workers <= 1 or len(urls) == 1:
        out: list[dict] = []
        for url in urls:
            sess, doc = _get_json_retry_sess(sess, url, retries=retries, on_401=on_401)
            out.append(doc)
        return sess, out
    results_map, _, abort_err = ml.run_worker_fanout(
        sess,
        list(enumerate(urls)),
        lambda worker_sess, url: _get_json_retry(worker_sess, url, retries=retries, on_401=on_401),
        max_workers=min(max_workers, len(urls)),
        factory=ml.isolated_session,
        abort_on=Exception,
    )
    if abort_err is not None:
        raise abort_err
    return sess, [results_map[idx] for idx in range(len(urls))]


def _post_ra_simulation(
    sess,
    payload: dict,
    *,
    max_connect_retries: int = 2,
    max_auth_retries: int = 2,
    max_rate_limit_retries: int = 30,
    on_401=None,
) -> tuple[object, str | None, str | None, str | None]:
    """POST one REGION_AGNOSTIC simulation safely without duplicating ambiguous requests.

    Returns ``(sess, sim_url, fail_status, error_message)``.
    Only definitely-unsent failures (ConnectTimeout, HTTP 429, HTTP 401) are retried.
    ReadTimeout, post-connect transport errors, HTTP 5xx, and 2xx-without-Location never re-POST.
    """
    connect_attempts = 0
    auth_attempts = 0
    rate_limit_attempts = 0
    refresh_401 = _default_on_401(on_401)

    while True:
        try:
            resp = sess.post(f"{BRAIN_API_BASE}/simulations", json=payload, timeout=30)
        except requests.exceptions.ConnectTimeout as exc:
            connect_attempts += 1
            if connect_attempts <= max_connect_retries:
                time.sleep(2.0)
                continue
            return sess, None, "POST_FAILED", f"ConnectTimeout after {connect_attempts} attempt(s): {exc}"
        except Exception as exc:
            return (
                sess,
                None,
                "POST_AMBIGUOUS",
                f"Ambiguous POST transport failure ({type(exc).__name__}: {exc}); "
                "request may have been accepted by BRAIN — inspect platform simulations before retrying",
            )

        if resp.status_code in (200, 201, 202):
            loc = _normalize_sim_url(resp.headers.get("Location") or "")
            if loc:
                return sess, loc, None, None
            return (
                sess,
                None,
                "POST_AMBIGUOUS",
                f"HTTP {resp.status_code} accepted without Location header; "
                "inspect platform simulations before retrying",
            )

        if resp.status_code == 429:
            rate_limit_attempts += 1
            if rate_limit_attempts > max_rate_limit_retries:
                return sess, None, "POST_FAILED", f"HTTP 429 rate-limited after {max_rate_limit_retries} retries"
            time.sleep(parse_retry_after(resp.headers.get("Retry-After"), 8.0, (5.0, 20.0)))
            continue

        if resp.status_code == 401:
            auth_attempts += 1
            if auth_attempts > max_auth_retries:
                return sess, None, "POST_FAILED", "HTTP 401 unauthorized after auth refresh"
            sess = refresh_401(sess)
            continue

        if 500 <= resp.status_code < 600:
            return (
                sess,
                None,
                "POST_AMBIGUOUS",
                f"HTTP {resp.status_code} server error ({resp.text[:250]}); "
                "request may have been accepted by BRAIN — inspect platform simulations before retrying",
            )

        return sess, None, "POST_FAILED", f"HTTP {resp.status_code}: {resp.text[:250]}"


def _poll_and_harvest_ra(
    sess,
    *,
    label: str,
    simulation_url: str,
    settings: dict,
    expression: str,
    ledger_path: Path,
    max_wait_seconds: float = 900.0,
    child_workers: int = 1,
    on_401=None,
) -> dict:
    """Poll an already-submitted RA simulation URL to completion/timeout and append final ledger record."""
    simulation_url = ml._validated_progress_url(simulation_url)
    sim_id = _sim_id_from_url(simulation_url)
    refresh_401 = _default_on_401(on_401)
    sess, sim_j = poll_simulation_location(
        sess,
        simulation_url,
        timeout=30,
        max_wait_seconds=max_wait_seconds,
        on_401=refresh_401,
        max_auth_retries=2,
        retry_after_429_default=5.0,
        retry_after_429_bounds=(2.0, 15.0),
        retry_after_200_default=4.0,
        retry_after_200_bounds=(3.0, 8.0),
        error_sleep=5.0,
        min_attempts=1,
        sleep_fn=time.sleep,
    )

    sim_status = str(sim_j.get("status") or "TIMEOUT").upper()
    parent_id = sim_j.get("alpha")
    children_summary: list[dict] = []
    child_reg_items: list[dict] = []
    if parent_id:
        sess, p_alpha = _get_json_retry_sess(
            sess, f"{BRAIN_API_BASE}/alphas/{parent_id}", on_401=refresh_401
        )
        cids = list(p_alpha.get("children") or [])
        if not cids and sim_j.get("children"):
            c_sim_urls = [f"{BRAIN_API_BASE}/simulations/{c_sim_id}" for c_sim_id in sim_j["children"]]
            sess, c_sims = _fetch_json_batch(
                sess, c_sim_urls, retries=8, max_workers=child_workers, on_401=refresh_401
            )
            for cs in c_sims:
                if cs.get("alpha"):
                    cids.append(cs["alpha"])
        if cids:
            child_urls = [f"{BRAIN_API_BASE}/alphas/{cid}" for cid in cids]
            sess, child_docs = _fetch_json_batch(
                sess, child_urls, retries=8, max_workers=child_workers, on_401=refresh_401
            )
            for ca in child_docs:
                if ca:
                    csum = parse_ra_child(ca)
                    children_summary.append(csum)
                    reg_item = wave_lineage.build_registry_item_from_alpha_payload(
                        ca,
                        label=f"{label}_{csum.get('region') or ''}".rstrip("_"),
                        extra_meta={"ra_parent_id": parent_id},
                    )
                    if reg_item is not None:
                        child_reg_items.append(reg_item)

    rec = {
        "ts": _utc_now(),
        "label": label,
        "status": sim_status,
        "message": sim_j.get("message"),
        "simulation_id": sim_id,
        "simulation_url": simulation_url,
        "parent_id": parent_id,
        "settings": settings,
        "expression": expression,
        "children": children_summary,
    }
    _append_ra_ledger(ledger_path, rec)
    if child_reg_items:
        rec["_registry_items"] = child_reg_items
    return rec


def _simulate_one_ra(
    sess,
    label: str,
    payload: dict,
    ledger_path: Path,
    max_wait_seconds: float = 900.0,
    child_workers: int = 1,
    on_401=None,
) -> dict:
    """POST one REGION_AGNOSTIC simulation, immediately persist Location, poll, harvest, append ledger."""
    sess, sim_url, fail_status, post_err = _post_ra_simulation(sess, payload, on_401=on_401)

    if not sim_url:
        rec = {
            "ts": _utc_now(),
            "label": label,
            "status": fail_status or "POST_FAILED",
            "error": post_err,
            "simulation_id": None,
            "simulation_url": None,
            "parent_id": None,
            "settings": payload["settings"],
            "expression": payload["regular"],
            "children": [],
        }
        _append_ra_ledger(ledger_path, rec)
        return rec

    submitted_rec = {
        "ts": _utc_now(),
        "label": label,
        "status": "SUBMITTED",
        "simulation_id": _sim_id_from_url(sim_url),
        "simulation_url": sim_url,
        "parent_id": None,
        "settings": payload["settings"],
        "expression": payload["regular"],
        "children": [],
    }
    _append_ra_ledger(ledger_path, submitted_rec)

    return _poll_and_harvest_ra(
        sess,
        label=label,
        simulation_url=sim_url,
        settings=payload["settings"],
        expression=payload["regular"],
        ledger_path=ledger_path,
        max_wait_seconds=max_wait_seconds,
        child_workers=child_workers,
        on_401=on_401,
    )


def find_pending_ra_simulations(ledger_path: Path) -> list[dict]:
    """Return latest non-terminal SUBMITTED/TIMEOUT entries with a simulation_url from an RA ledger."""
    if not ledger_path.exists():
        return []
    latest_by_url: dict[str, dict] = {}
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        url = _normalize_sim_url(rec.get("simulation_url") or "")
        if not url:
            continue
        latest_by_url[url] = rec

    pending: list[dict] = []
    for url, rec in latest_by_url.items():
        status = str(rec.get("status") or "").upper()
        if status in TERMINAL_SIM_STATUSES:
            continue
        if status in ("SUBMITTED", "TIMEOUT"):
            pending.append({
                "label": rec.get("label") or _sim_id_from_url(url) or "ra_resume",
                "simulation_id": rec.get("simulation_id") or _sim_id_from_url(url),
                "simulation_url": url,
                "settings": rec.get("settings") or {},
                "expression": rec.get("expression") or "",
                "last_status": status,
            })
    return pending


def cmd_ra_resume(args, sink):
    """Resume polling previously submitted/timed-out RA simulations without re-POSTing."""
    ledger_path = (
        Path(args.ledger).expanduser().resolve()
        if getattr(args, "ledger", None)
        else _default_ra_ledger_path()
    )
    explicit = list(getattr(args, "simulation", None) or [])
    targets: list[dict] = []

    if explicit:
        for idx, raw in enumerate(explicit):
            url = _normalize_sim_url(raw)
            if not url:
                raise CliError(
                    "INVALID_INPUT",
                    "simulation ID or URL cannot be empty",
                    "pass a valid BRAIN simulation ID or https://api.worldquantbrain.com/simulations/<id> URL",
                )
            sid = _sim_id_from_url(url)
            targets.append({
                "label": sid or f"ra_resume_{idx}",
                "simulation_id": sid,
                "simulation_url": url,
                "settings": {},
                "expression": "",
            })
    else:
        if not ledger_path.exists():
            raise CliError(
                "INVALID_INPUT",
                f"RA ledger not found: {ledger_path}",
                "pass one or more simulation IDs/URLs or a valid --ledger",
            )
        targets = find_pending_ra_simulations(ledger_path)

    if getattr(args, "dry_run", False):
        return {
            "dry_run": True,
            "ledger_path": str(ledger_path),
            "count": len(targets),
            "pending": targets,
        }

    if not targets:
        return {
            "ledger_path": str(ledger_path),
            "count": 0,
            "results": [],
        }

    workers = _clamp_ra_workers(getattr(args, "workers", None), default=4)

    def _run(sess):
        outer_workers, inner_workers = _ra_worker_budget(workers, len(targets))
        with _RaSessionRefresher(sess) as refresher:
            def _resume_one(worker_sess, target):
                return _poll_and_harvest_ra(
                    worker_sess,
                    label=target["label"],
                    simulation_url=target["simulation_url"],
                    settings=target.get("settings") or {},
                    expression=target.get("expression") or "",
                    ledger_path=ledger_path,
                    max_wait_seconds=args.max_wait_seconds,
                    child_workers=inner_workers,
                    on_401=refresher.refresh,
                )

            results = _run_ordered_fanout(sess, targets, _resume_one, max_workers=outer_workers)
        lineage = _persist_ra_lineage(results, name="ra-resume")
        return {
            "ledger_path": str(ledger_path),
            "count": len(results),
            **({"lineage": lineage} if lineage is not None else {}),
            "results": results,
        }

    return with_session(args, _run)


def _run_ordered_fanout(sess, items: list, worker_fn, *, max_workers: int) -> list:
    """Execute ``worker_fn(worker_sess, item)`` with session isolation, fail-fast abort, and input order."""
    if not items:
        return []
    if max_workers <= 1 or len(items) == 1:
        return [worker_fn(sess, item) for item in items]
    results_map, _, abort_err = ml.run_worker_fanout(
        sess,
        list(enumerate(items)),
        worker_fn,
        max_workers=min(max_workers, len(items)),
        factory=ml.isolated_session,
        abort_on=Exception,
    )
    if abort_err is not None:
        raise abort_err
    return [results_map[idx] for idx in range(len(items))]


def _persist_ra_lineage(results: list[dict], *, name: str) -> dict | None:
    """Record completed RA regional child alphas into ``workspace.db`` and ``alpha-registry.jsonl``."""
    reg_items: list[dict] = []
    run_arms: list[dict] = []
    run_rows: list[dict] = []
    for rec in results:
        if not isinstance(rec, dict):
            continue
        items = rec.pop("_registry_items", None) or []
        reg_items.extend(items)
        for child in rec.get("children") or []:
            if not isinstance(child, dict) or not child.get("id"):
                continue
            clbl = f"{rec.get('label') or 'ra'}_{child.get('region') or ''}".rstrip("_")
            run_arms.append({
                "label": clbl,
                "expression": rec.get("expression") or "",
                "settings": {**(rec.get("settings") or {}), "region": child.get("region"), "universe": child.get("universe")},
            })
            run_rows.append({
                "label": clbl,
                "alpha_id": child["id"],
                "parent_id": rec.get("parent_id"),
                "region": child.get("region"),
                "status": rec.get("status"),
                "sharpe": child.get("sharpe"),
                "fitness": child.get("fitness"),
                "nfail": child.get("n_fails"),
            })
    if not run_rows and not reg_items:
        return None
    return wave_lineage.record_completed_run(
        track="RA",
        name=name,
        arms=run_arms,
        rows=run_rows,
        registry_items=reg_items,
        batch_label=name,
        source="ra",
    )


def _default_ra_ledger_path() -> Path:
    rdir = Path(research_paths.research_dir())
    preferred = rdir / "ra-ledger.jsonl"
    legacy = rdir / "ra_path2_ledger.jsonl"
    if preferred.exists() or not legacy.exists():
        return preferred
    return legacy


def cmd_ra_simulate(args, sink):
    """Simulate one inline or a batch spec of native REGION_AGNOSTIC alphas."""
    arms_spec: list[tuple[str, dict]] = []
    if getattr(args, "spec", None):
        spec_path = Path(args.spec).expanduser().resolve()
        if not spec_path.exists():
            raise CliError("INVALID_INPUT", f"spec file not found: {spec_path}", "pass a valid --spec JSON path")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        defaults = dict(spec.get("settings") or {})
        raw_arms = spec.get("arms") or []
        if not raw_arms:
            raise CliError("INVALID_INPUT", "spec contains no arms", "add at least one item under 'arms'")
        for idx, arm in enumerate(raw_arms):
            st = dict(defaults)
            st.update(arm.get("settings") or {})
            label = str(arm.get("label") or f"ra_{idx}")
            payload = build_ra_payload(arm.get("expression"), st)
            arms_spec.append((label, payload))
    else:
        st = {
            "universe": args.universe,
            "decay": args.decay,
            "neutralization": args.neutralization,
            "truncation": args.truncation,
            "maxTrade": args.max_trade,
            "testPeriod": args.test_period,
        }
        payload = build_ra_payload(args.expression, st)
        arms_spec.append((args.label, payload))

    if args.dry_run:
        return {
            "dry_run": True,
            "count": len(arms_spec),
            "universe_mapping": RA_UNIVERSE_MAPPING,
            "payloads": [{"label": lbl, "payload": pl} for lbl, pl in arms_spec],
        }

    ledger_path = Path(args.ledger).expanduser().resolve() if getattr(args, "ledger", None) else (Path(research_paths.research_dir()) / "ra-ledger.jsonl")
    workers = _clamp_ra_workers(getattr(args, "workers", None), default=2)

    def _run(sess):
        outer_workers, inner_workers = _ra_worker_budget(workers, len(arms_spec))
        with _RaSessionRefresher(sess) as refresher:
            def _sim_one(worker_sess, arm):
                lbl, pl = arm
                return _simulate_one_ra(
                    worker_sess,
                    lbl,
                    pl,
                    ledger_path,
                    max_wait_seconds=args.max_wait_seconds,
                    child_workers=inner_workers,
                    on_401=refresher.refresh,
                )

            results = _run_ordered_fanout(sess, arms_spec, _sim_one, max_workers=outer_workers)
        spec_name = Path(args.spec).stem if getattr(args, "spec", None) else (getattr(args, "label", None) or "ra")
        lineage = _persist_ra_lineage(results, name=spec_name)
        return {
            "count": len(results),
            "ledger_path": str(ledger_path),
            **({"lineage": lineage} if lineage is not None else {}),
            "results": results,
        }

    return with_session(args, _run)


def triage_ra_records(
    records: list[dict],
    *,
    target_region: str = "GLB",
    min_fitness: float = 1.0,
    min_cluster: float | None = None,
    min_pass_regions: int = 2,
    exclude_regions: list[str] | None = None,
    prod_cache: dict[str, dict] | None = None,
) -> list[dict]:
    """Filter and rank RA ledger records purely from provided arguments (no hardcoded defaults)."""
    target_reg = target_region.upper()
    excluded = {r.upper() for r in (exclude_regions or []) if r}
    prod_map = prod_cache or {}
    seen_parents: set[str] = set()
    out: list[dict] = []

    for rec in records:
        pid = rec.get("parent_id")
        if not pid or pid in seen_parents:
            continue
        raw_kids = rec.get("children") or []
        kmap = {c["region"]: c for c in raw_kids if isinstance(c, dict) and c.get("region")} if isinstance(raw_kids, list) else raw_kids
        target = kmap.get(target_reg)
        if not target:
            continue
        if len(target.get("fails") or []) > 0:
            continue
        fitness = float(target.get("fitness") or 0.0)
        cluster = target.get("cluster_test")
        if fitness < min_fitness:
            continue
        if min_cluster is not None and (cluster is None or float(cluster) < min_cluster):
            continue
        pass_regions = sorted(reg for reg, c in kmap.items() if len(c.get("fails") or []) == 0)
        if len(pass_regions) < min_pass_regions:
            continue
        if excluded and any(r in excluded for r in pass_regions):
            continue

        seen_parents.add(pid)
        gid = target.get("id")
        prod_entry = prod_map.get(gid) if gid else None
        out.append({
            "label": rec.get("label"),
            "parent_id": pid,
            "target_region": target_reg,
            "target_alpha_id": gid,
            "fitness": fitness,
            "sharpe": float(target.get("sharpe") or 0.0),
            "cluster_test": cluster,
            "margin_bp": target.get("margin_bp"),
            "pass_regions": pass_regions,
            "neutralization": (rec.get("settings") or {}).get("neutralization"),
            "prod": prod_entry,
        })

    out.sort(key=lambda x: (
        float((x.get("prod") or {}).get("max")) if (x.get("prod") and x["prod"].get("max") is not None) else 9.9,
        -x["fitness"],
    ))
    return out


def cmd_ra_triage(args, sink):
    """Filter and rank Region Agnostic parents from an RA JSONL ledger."""
    ledger_path = Path(args.ledger).expanduser().resolve() if getattr(args, "ledger", None) else _default_ra_ledger_path()
    if not ledger_path.exists():
        raise CliError("INVALID_INPUT", f"RA ledger not found: {ledger_path}", "run `ra simulate` first or pass --ledger")
    records = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prod_cache: dict[str, dict] = {}
    cache_path = Path(args.prod_cache).expanduser().resolve() if getattr(args, "prod_cache", None) else (ledger_path.parent / "ra_prod_corr_cache.json")
    if cache_path.exists():
        try:
            prod_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            prod_cache = {}

    ranked = triage_ra_records(
        records,
        target_region=args.target_region,
        min_fitness=args.min_fitness,
        min_cluster=args.min_cluster,
        min_pass_regions=args.min_pass_regions,
        exclude_regions=args.exclude_region or [],
        prod_cache=prod_cache,
    )
    limit = args.limit if args.limit is not None else len(ranked)
    return {
        "ledger_path": str(ledger_path),
        "total_records": len(records),
        "matched": len(ranked),
        "candidates": ranked[:limit],
    }


def _check_one_ra_parent(
    sess,
    pid: str,
    *,
    live_check: bool,
    max_wait_seconds: float,
    inner_workers: int = 1,
    on_401=None,
) -> dict:
    """Fetch one RA parent alpha, its child alphas, and optional live /check verdict."""
    refresh_401 = _default_on_401(on_401)
    sess, parent_doc = _get_json_retry_sess(
        sess, f"{BRAIN_API_BASE}/alphas/{pid}", retries=4, on_401=refresh_401
    )
    cids = list(parent_doc.get("children") or [])

    def _fetch_live_check(s):
        _, payload = get_json_with_retry(
            s,
            f"{BRAIN_API_BASE}/alphas/{pid}/check",
            timeout=30,
            deadline=time.time() + max(5.0, float(max_wait_seconds)),
            on_401=refresh_401,
            retry_after_bounds=(1.5, 5.0),
            catch_exceptions=(),
            sleep_fn=time.sleep,
        )
        return payload

    children: list[dict] = []
    pcheck = None
    total_tasks = len(cids) + (1 if live_check else 0)

    if inner_workers <= 1 or total_tasks <= 1:
        for cid in cids:
            sess, cdoc = _get_json_retry_sess(
                sess, f"{BRAIN_API_BASE}/alphas/{cid}", retries=4, on_401=refresh_401
            )
            if cdoc:
                children.append(parse_ra_child(cdoc))
        if live_check:
            pcheck = _fetch_live_check(sess)
    else:
        tasks: list[tuple[object, object]] = []
        # Submit live_check first so Retry-After polling overlaps maximally with child alpha reads.
        if live_check:
            tasks.append(("live_check", _fetch_live_check))
        for idx, cid in enumerate(cids):
            tasks.append((
                ("child", idx),
                lambda s, c=cid: _get_json_retry(
                    s, f"{BRAIN_API_BASE}/alphas/{c}", retries=4, on_401=refresh_401
                ),
            ))
        results_map, _, abort_err = ml.run_worker_fanout(
            sess,
            tasks,
            lambda worker_sess, fn: fn(worker_sess),
            max_workers=min(inner_workers, len(tasks)),
            factory=ml.isolated_session,
            abort_on=Exception,
        )
        if abort_err is not None:
            raise abort_err
        for idx in range(len(cids)):
            cdoc = results_map.get(("child", idx))
            if cdoc:
                children.append(parse_ra_child(cdoc))
        if live_check:
            pcheck = results_map.get("live_check")

    return {
        "parent_id": pid,
        "type": parent_doc.get("type"),
        "status": parent_doc.get("status"),
        "pass_regions": sorted(c["region"] for c in children if c.get("n_fails") == 0 and c.get("region")),
        "children": children,
        "parent_checks": ((pcheck or {}).get("is") or {}).get("checks") if pcheck else None,
    }


def cmd_ra_check(args, sink):
    """Audit one or more RA Parent Alphas (parent /check + all child alpha metrics/checks)."""
    parent_ids = list(args.parent_id or [])
    workers = _clamp_ra_workers(getattr(args, "workers", None), default=4)

    def _run(sess):
        outer_workers, inner_workers = _ra_worker_budget(workers, len(parent_ids))
        with _RaSessionRefresher(sess) as refresher:
            def _check_one(worker_sess, pid):
                return _check_one_ra_parent(
                    worker_sess,
                    pid,
                    live_check=bool(args.live_check),
                    max_wait_seconds=args.max_wait_seconds,
                    inner_workers=inner_workers,
                    on_401=refresher.refresh,
                )

            out = _run_ordered_fanout(sess, parent_ids, _check_one, max_workers=outer_workers)
        return {"count": len(out), "parents": out}

    return with_session(args, _run)
