"""SQLite WAL epistemic ledger (``beliefs``) and multi-agent ``scope_leases``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import time

import research_paths
from db.schema import _hook, _utc_now, connect, db_path, immediate_tx
from db.shelf import _jsonl_import_needed, _record_jsonl_import

BLOCKING_BELIEF_VERDICTS = frozenset({"falsified", "no_go", "saturated"})
VALID_BELIEF_VERDICTS = frozenset({"falsified", "no_go", "saturated", "promising", "reopened"})


def _conn_ctx(research_dir=None, *, create=True):
    return _hook("connect", connect)(research_dir, create=create)


def _tx_ctx(research_dir=None, *, durable=False):
    return _hook("immediate_tx", immediate_tx)(research_dir, durable=durable)


def format_belief_scope(region="", universe="", delay=-1) -> str:
    """Build canonical ``REGION/UNIVERSE/D{delay}`` scope string with ``*`` wildcards."""
    reg = str(region or "").strip().upper() or "*"
    univ = str(universe or "").strip().upper() or "*"
    try:
        d_int = int(delay) if delay is not None and str(delay).strip() != "" else -1
    except (TypeError, ValueError):
        d_int = -1
    d_tok = f"D{d_int}" if d_int >= 0 else "D*"
    return f"{reg}/{univ}/{d_tok}"


def _parse_belief_scope(scope: str) -> tuple[str, str, int]:
    parts = [p.strip() for p in str(scope or "").split("/")]
    reg = (parts[0].upper() if len(parts) >= 1 and parts[0] not in {"", "*"} else "")
    univ = (parts[1].upper() if len(parts) >= 2 and parts[1] not in {"", "*"} else "")
    delay = -1
    if len(parts) >= 3:
        d_raw = parts[2].upper().removeprefix("D")
        if d_raw not in {"", "*"}:
            try:
                delay = int(d_raw)
            except ValueError:
                delay = -1
    return reg, univ, delay


def _belief_id_for(scope: str, dataset_id: str, skeleton_hash: str) -> str:
    digest = hashlib.sha256(f"{scope}|{dataset_id}|{skeleton_hash}".encode("utf-8")).hexdigest()[:16]
    return f"bel-{digest}"


def _row_to_belief(row) -> dict:
    return {
        "belief_id": row["belief_id"],
        "scope": row["scope"],
        "region": row["region"],
        "universe": row["universe"],
        "delay": int(row["delay"]),
        "dataset_id": row["dataset_id"],
        "skeleton_hash": row["skeleton_hash"],
        "skeleton_sample": row["skeleton_sample"],
        "family": row["family"],
        "verdict": row["verdict"],
        "reason": row["reason"],
        "evidence_run_ids": json.loads(row["evidence_run_ids_json"] or "[]"),
        "evidence_alpha_ids": json.loads(row["evidence_alpha_ids_json"] or "[]"),
        "reopen_when": json.loads(row["reopen_when_json"] or "{}"),
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _maybe_import_closed_families_tx(conn, rdir: Path) -> bool:
    cf_path = rdir / "closed-families.json"
    st = _jsonl_import_needed(conn, "closed_families", "closed-families.json", cf_path)
    if st is None:
        return False
    try:
        payload = json.loads(cf_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    items = payload.get("closed") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        _record_jsonl_import(conn, "closed_families", "closed-families.json", cf_path, st)
        return False
    now = _utc_now()
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            continue
        match = entry.get("match") if isinstance(entry.get("match"), dict) else {}
        family = str(match.get("family") or entry.get("id") or f"legacy-{idx}").strip()
        dataset_id = str(match.get("dataset") or "").strip().lower()
        reg = str(match.get("region") or "").strip().upper()
        scope = format_belief_scope(reg, match.get("universe") or "", match.get("delay", -1))
        skel_hash = f"family:{family}" if not dataset_id else ""
        bid = _belief_id_for(scope, dataset_id, skel_hash)
        kind = str(entry.get("type") or "").strip().lower()
        verdict = "no_go" if "blocked" in kind or "impossible" in kind else "falsified"
        reason = str(entry.get("reason") or "").strip() or None
        ev_raw = entry.get("evidence")
        ev_runs = [str(x) for x in ev_raw if x] if isinstance(ev_raw, list) else ([str(ev_raw)] if ev_raw else [])
        conn.execute(
            """
            INSERT OR IGNORE INTO beliefs (
                belief_id, scope, region, universe, delay, dataset_id, skeleton_hash,
                skeleton_sample, family, verdict, reason, evidence_run_ids_json,
                evidence_alpha_ids_json, reopen_when_json, status, created_at, updated_at
            ) VALUES (?, ?, ?, '', -1, ?, ?, NULL, ?, ?, ?, ?, '[]', '{}', 'ACTIVE', ?, ?)
            """,
            (
                bid,
                scope,
                reg,
                dataset_id,
                skel_hash,
                family,
                verdict,
                reason,
                json.dumps(ev_runs, ensure_ascii=False),
                now,
                now,
            ),
        )
    _record_jsonl_import(conn, "closed_families", "closed-families.json", cf_path, st)
    return True


def _ensure_closed_families_imported(research_dir=None) -> None:
    rdir = Path(research_dir or research_paths.ensure_dir()).expanduser().resolve()
    cf_path = rdir / "closed-families.json"
    if not cf_path.exists():
        return
    if db_path(rdir).exists():
        try:
            with _conn_ctx(rdir, create=False) as conn:
                if conn is not None and _jsonl_import_needed(conn, "closed_families", "closed-families.json", cf_path) is None:
                    return
        except sqlite3.Error:
            pass
    try:
        with _tx_ctx(rdir) as conn:
            _maybe_import_closed_families_tx(conn, rdir)
    except (sqlite3.Error, OSError):
        pass


def evaluate_belief_reopen(conn, belief: dict, *, now_iso: str | None = None) -> tuple[bool, list[str]]:
    """Check whether machine-verifiable ``reopen_when`` triggers have fired for *belief*."""
    reopen_when = belief.get("reopen_when")
    if not isinstance(reopen_when, dict):
        reopen_when = {}
    since_iso = str(reopen_when.get("since") or belief.get("updated_at") or belief.get("created_at") or "")
    current_iso = now_iso or _utc_now()
    triggers: list[str] = []

    after_date = reopen_when.get("after_date")
    if isinstance(after_date, str) and after_date.strip():
        if current_iso[:10] >= after_date.strip()[:10]:
            triggers.append(f"after_date:{after_date.strip()[:10]}")

    ticket_id = reopen_when.get("labs_ticket_resolved")
    if isinstance(ticket_id, str) and ticket_id.strip():
        row = conn.execute(
            "SELECT resolved_at FROM labs_tickets WHERE ticket_id = ? AND status = 'RESOLVED'",
            (ticket_id.strip(),),
        ).fetchone()
        if row is not None:
            triggers.append(f"labs_ticket_resolved:{ticket_id.strip()}")

    ds = str(belief.get("dataset_id") or "").strip()
    check_ds_labs = bool(reopen_when.get("any_labs_resolved_for_dataset", bool(ds)))
    if check_ds_labs and ds and since_iso:
        reg = str(belief.get("region") or "").strip().upper()
        if reg:
            row = conn.execute(
                """
                SELECT ticket_id FROM labs_tickets
                WHERE status = 'RESOLVED' AND region = ? AND LOWER(COALESCE(dataset, '')) = LOWER(?)
                  AND COALESCE(resolved_at, updated_at) > ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (reg, ds, since_iso),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT ticket_id FROM labs_tickets
                WHERE status = 'RESOLVED' AND LOWER(COALESCE(dataset, '')) = LOWER(?)
                  AND COALESCE(resolved_at, updated_at) > ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (ds, since_iso),
            ).fetchone()
        if row is not None:
            tag = f"labs_ticket_resolved:{row['ticket_id']}"
            if tag not in triggers:
                triggers.append(tag)

    rules_cfg = reopen_when.get("rules_changed")
    if rules_cfg:
        rule_name = ""
        rule_since = since_iso
        if isinstance(rules_cfg, dict):
            rule_name = str(rules_cfg.get("name") or "").strip()
            rule_since = str(rules_cfg.get("since") or since_iso)
        elif isinstance(rules_cfg, str) and rules_cfg.strip() not in {"true", "1", "any", "*"}:
            rule_name = rules_cfg.strip()
        reg = str(belief.get("region") or "").strip().upper()
        if rule_name:
            rows = conn.execute(
                """
                SELECT name, scope_json, observed_at FROM rules_snapshots
                WHERE name = ? AND COALESCE(observed_at, '') > ?
                ORDER BY seq DESC LIMIT 20
                """,
                (rule_name, rule_since),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT name, scope_json, observed_at FROM rules_snapshots
                WHERE COALESCE(observed_at, '') > ?
                ORDER BY seq DESC LIMIT 20
                """,
                (rule_since,),
            ).fetchall()
        for r_row in rows:
            if reg:
                try:
                    sc = json.loads(r_row["scope_json"] or "{}")
                except ValueError:
                    sc = {}
                sc_reg = str(sc.get("region") or "").upper()
                if sc_reg and sc_reg != reg:
                    continue
            triggers.append(f"rules_changed:{r_row['name']}")
            break

    return bool(triggers), triggers


def upsert_belief(
    *,
    scope: str | None = None,
    region: str = "",
    universe: str = "",
    delay: int = -1,
    dataset_id: str = "",
    skeleton_hash: str = "",
    skeleton_sample: str | None = None,
    family: str | None = None,
    verdict: str = "falsified",
    reason: str | None = None,
    evidence_run_ids=(),
    evidence_alpha_ids=(),
    reopen_when: dict | None = None,
    status: str = "ACTIVE",
    research_dir=None,
) -> dict:
    """Insert or update an epistemic belief keyed by ``(scope, dataset_id, skeleton_hash)``."""
    v_norm = str(verdict or "").strip().lower()
    if v_norm not in VALID_BELIEF_VERDICTS:
        raise ValueError(f"unsupported belief verdict {verdict!r}; expected one of {sorted(VALID_BELIEF_VERDICTS)}")
    if scope:
        p_reg, p_univ, p_delay = _parse_belief_scope(scope)
        reg = str(region or p_reg).strip().upper()
        univ = str(universe or p_univ).strip().upper()
        d_val = int(delay) if int(delay) >= 0 else p_delay
        canon_scope = format_belief_scope(reg, univ, d_val)
    else:
        reg = str(region or "").strip().upper()
        univ = str(universe or "").strip().upper()
        d_val = int(delay) if delay is not None else -1
        canon_scope = format_belief_scope(reg, univ, d_val)
    ds_norm = str(dataset_id or "").strip().lower()
    skel_norm = str(skeleton_hash or "").strip()
    fam_norm = str(family or "").strip() or None
    if not ds_norm and not skel_norm and fam_norm:
        skel_norm = f"family:{fam_norm}"
    bid = _belief_id_for(canon_scope, ds_norm, skel_norm)
    now = _utc_now()
    new_runs = [str(x) for x in (evidence_run_ids or ()) if str(x).strip()]
    new_alphas = [str(x) for x in (evidence_alpha_ids or ()) if str(x).strip()]
    reopen_obj = dict(reopen_when) if isinstance(reopen_when, dict) else {}
    status_norm = str(status or "ACTIVE").strip().upper()

    with _tx_ctx(research_dir) as conn:
        existing = conn.execute(
            "SELECT * FROM beliefs WHERE scope = ? AND dataset_id = ? AND skeleton_hash = ?",
            (canon_scope, ds_norm, skel_norm),
        ).fetchone()
        if existing is not None:
            prev = _row_to_belief(existing)
            bid = prev["belief_id"]
            created = prev["created_at"]
            merged_runs = list(dict.fromkeys([*prev["evidence_run_ids"], *new_runs]))
            merged_alphas = list(dict.fromkeys([*prev["evidence_alpha_ids"], *new_alphas]))
            merged_reopen = reopen_obj if reopen_when is not None else prev["reopen_when"]
            skel_sample = skeleton_sample or prev.get("skeleton_sample")
            fam_final = fam_norm or prev.get("family")
            reason_final = reason if reason is not None else prev.get("reason")
        else:
            created = now
            merged_runs = list(dict.fromkeys(new_runs))
            merged_alphas = list(dict.fromkeys(new_alphas))
            merged_reopen = reopen_obj
            skel_sample = skeleton_sample
            fam_final = fam_norm
            reason_final = reason

        conn.execute(
            """
            INSERT INTO beliefs (
                belief_id, scope, region, universe, delay, dataset_id, skeleton_hash,
                skeleton_sample, family, verdict, reason, evidence_run_ids_json,
                evidence_alpha_ids_json, reopen_when_json, status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(scope, dataset_id, skeleton_hash) DO UPDATE SET
                region=excluded.region,
                universe=excluded.universe,
                delay=excluded.delay,
                skeleton_sample=COALESCE(excluded.skeleton_sample, beliefs.skeleton_sample),
                family=COALESCE(excluded.family, beliefs.family),
                verdict=excluded.verdict,
                reason=COALESCE(excluded.reason, beliefs.reason),
                evidence_run_ids_json=excluded.evidence_run_ids_json,
                evidence_alpha_ids_json=excluded.evidence_alpha_ids_json,
                reopen_when_json=excluded.reopen_when_json,
                status=excluded.status,
                updated_at=excluded.updated_at
            """,
            (
                bid,
                canon_scope,
                reg,
                univ,
                d_val,
                ds_norm,
                skel_norm,
                skel_sample[:200] if isinstance(skel_sample, str) else None,
                fam_final,
                v_norm,
                reason_final,
                json.dumps(merged_runs, ensure_ascii=False),
                json.dumps(merged_alphas, ensure_ascii=False),
                json.dumps(merged_reopen, ensure_ascii=False),
                status_norm,
                created,
                now,
            ),
        )
        saved = conn.execute("SELECT * FROM beliefs WHERE belief_id = ?", (bid,)).fetchone()
        return _row_to_belief(saved)


def reopen_belief(belief_id: str, *, reason: str | None = None, research_dir=None) -> dict | None:
    """Transition an epistemic belief to ``status='REOPENED'``."""
    if not belief_id:
        return None
    now = _utc_now()
    with _tx_ctx(research_dir) as conn:
        row = conn.execute("SELECT * FROM beliefs WHERE belief_id = ?", (belief_id,)).fetchone()
        if row is None:
            return None
        prev = _row_to_belief(row)
        merged_reason = f"{prev['reason']}; reopened: {reason}" if (prev.get("reason") and reason) else (reason or prev.get("reason"))
        conn.execute(
            "UPDATE beliefs SET status = 'REOPENED', verdict = 'reopened', reason = ?, updated_at = ? WHERE belief_id = ?",
            (merged_reason, now, belief_id),
        )
        updated = conn.execute("SELECT * FROM beliefs WHERE belief_id = ?", (belief_id,)).fetchone()
        return _row_to_belief(updated)


def list_beliefs(
    *,
    status: str | None = "ACTIVE",
    region: str | None = None,
    dataset_id: str | None = None,
    skeleton_hash: str | None = None,
    family: str | None = None,
    verdict: str | None = None,
    evaluate_reopen: bool = True,
    limit: int = 100,
    research_dir=None,
) -> list[dict]:
    """Query epistemic beliefs with optional scope/dataset/skeleton filters and ``reopen_when`` evaluation."""
    _ensure_closed_families_imported(research_dir)
    with _conn_ctx(research_dir, create=False) as conn:
        if conn is None:
            return []
        clauses = []
        params: list[object] = []
        if status and status.upper() != "ALL":
            clauses.append("status = ?")
            params.append(status.upper())
        if region:
            clauses.append("(region = '' OR region = ?)")
            params.append(region.strip().upper())
        if dataset_id is not None and dataset_id != "":
            clauses.append("(dataset_id = '' OR dataset_id = ?)")
            params.append(dataset_id.strip().lower())
        if skeleton_hash is not None and skeleton_hash != "":
            clauses.append("(skeleton_hash = '' OR skeleton_hash = ?)")
            params.append(skeleton_hash.strip())
        if family:
            clauses.append("LOWER(COALESCE(family, '')) = LOWER(?)")
            params.append(family.strip())
        if verdict:
            clauses.append("verdict = ?")
            params.append(verdict.strip().lower())
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM beliefs{where} ORDER BY updated_at DESC, belief_id ASC"
        if limit is not None and int(limit) > 0:
            sql += " LIMIT ?"
            params.append(int(limit))
        now_iso = _utc_now()
        out = []
        for row in conn.execute(sql, params).fetchall():
            item = _row_to_belief(row)
            if evaluate_reopen and item["status"] == "ACTIVE":
                eligible, triggers = evaluate_belief_reopen(conn, item, now_iso=now_iso)
                item["reopen_eligible"] = eligible
                item["reopen_triggers"] = triggers
            else:
                item["reopen_eligible"] = False
                item["reopen_triggers"] = []
            out.append(item)
        return out


def match_blocking_belief(
    *,
    region: str = "",
    universe: str = "",
    delay: int = -1,
    dataset_ids=(),
    skeleton_hash: str = "",
    family: str = "",
    active_beliefs: list[dict] | None = None,
    research_dir=None,
) -> dict | None:
    """Match a candidate arm against active blocking beliefs in ``(scope, dataset_id, skeleton_hash)``."""
    reg = str(region or "").strip().upper()
    univ = str(universe or "").strip().upper()
    try:
        d_val = int(delay) if delay is not None else -1
    except (TypeError, ValueError):
        d_val = -1
    ds_set = {str(d).strip().lower() for d in (dataset_ids or ()) if str(d).strip()}
    skel = str(skeleton_hash or "").strip()
    fam = str(family or "").strip().lower()

    candidates = (
        active_beliefs
        if active_beliefs is not None
        else list_beliefs(status="ACTIVE", region=reg or None, evaluate_reopen=True, limit=500, research_dir=research_dir)
    )
    for bel in candidates:
        if bel.get("status") != "ACTIVE" or bel.get("verdict") not in BLOCKING_BELIEF_VERDICTS:
            continue
        b_reg = str(bel.get("region") or "").upper()
        if b_reg and reg and b_reg != reg:
            continue
        b_univ = str(bel.get("universe") or "").upper()
        if b_univ and univ and b_univ != univ:
            continue
        b_delay = int(bel.get("delay", -1))
        if b_delay >= 0 and d_val >= 0 and b_delay != d_val:
            continue

        b_ds = str(bel.get("dataset_id") or "").lower()
        b_skel = str(bel.get("skeleton_hash") or "")
        b_fam = str(bel.get("family") or "").lower()

        if b_skel.startswith("family:"):
            if not fam or b_fam != fam:
                continue
        else:
            if b_ds and b_ds not in ds_set:
                continue
            if b_skel and b_skel != skel:
                continue
            if not b_ds and not b_skel and (not b_fam or b_fam != fam):
                continue

        if bel.get("reopen_eligible"):
            return {
                "blocked": False,
                "reopen_ready": True,
                "belief": bel,
                "triggers": list(bel.get("reopen_triggers") or ()),
            }
        return {
            "blocked": True,
            "reopen_ready": False,
            "belief": bel,
            "triggers": [],
        }
    return None


def _lease_key_for(region: str, universe: str, delay: int, dataset_id: str) -> str:
    return f"{str(region).strip().upper()}/{str(universe).strip().upper()}/D{int(delay)}/{str(dataset_id).strip().lower()}"


def _row_to_lease(row, *, now_ts: float | None = None) -> dict:
    cur = time.time() if now_ts is None else now_ts
    exp = float(row["expires_at"])
    return {
        "lease_key": row["lease_key"],
        "region": row["region"],
        "universe": row["universe"],
        "delay": int(row["delay"]),
        "dataset_id": row["dataset_id"],
        "owner_id": row["owner_id"],
        "run_id": row["run_id"],
        "acquired_at": float(row["acquired_at"]),
        "expires_at": exp,
        "ttl_remaining_seconds": round(max(0.0, exp - cur), 3),
        "expired": exp <= cur,
        "note": row["note"],
    }


def prune_expired_scope_leases(*, now_ts: float | None = None, research_dir=None) -> int:
    """Delete expired ``scope_leases`` rows and return the number removed."""
    if not db_path(research_dir).exists():
        return 0
    cur = time.time() if now_ts is None else float(now_ts)
    with _tx_ctx(research_dir) as conn:
        res = conn.execute("DELETE FROM scope_leases WHERE expires_at <= ?", (cur,))
        return int(res.rowcount or 0)


def acquire_scope_lease(
    *,
    region: str,
    universe: str,
    delay: int,
    dataset_id: str,
    owner_id: str,
    ttl_seconds: float = 1800.0,
    run_id: str | None = None,
    note: str | None = None,
    research_dir=None,
) -> dict:
    """Atomically acquire or renew a TTL lease on ``(region, universe, delay, dataset_id)``."""
    reg = str(region or "").strip().upper()
    univ = str(universe or "").strip().upper()
    d_val = int(delay)
    ds = str(dataset_id or "").strip().lower()
    owner = str(owner_id or "").strip()
    if not (reg and univ and ds and owner):
        raise ValueError("scope lease requires non-empty region, universe, dataset_id, and owner_id")
    ttl = max(1.0, float(ttl_seconds))
    lkey = _lease_key_for(reg, univ, d_val, ds)
    now = time.time()
    exp = now + ttl

    with _tx_ctx(research_dir) as conn:
        conn.execute("DELETE FROM scope_leases WHERE expires_at <= ?", (now,))
        existing = conn.execute(
            "SELECT * FROM scope_leases WHERE lease_key = ?",
            (lkey,),
        ).fetchone()
        if existing is not None and existing["owner_id"] != owner and float(existing["expires_at"]) > now:
            return {
                "acquired": False,
                "renewed": False,
                "lease_key": lkey,
                "holder": _row_to_lease(existing, now_ts=now),
            }
        renewed = existing is not None and existing["owner_id"] == owner
        conn.execute(
            """
            INSERT INTO scope_leases (
                lease_key, region, universe, delay, dataset_id,
                owner_id, run_id, acquired_at, expires_at, note
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lease_key) DO UPDATE SET
                owner_id=excluded.owner_id,
                run_id=COALESCE(excluded.run_id, scope_leases.run_id),
                acquired_at=excluded.acquired_at,
                expires_at=excluded.expires_at,
                note=COALESCE(excluded.note, scope_leases.note)
            """,
            (lkey, reg, univ, d_val, ds, owner, run_id, now, exp, note),
        )
        saved = conn.execute("SELECT * FROM scope_leases WHERE lease_key = ?", (lkey,)).fetchone()
        return {
            "acquired": True,
            "renewed": renewed,
            "lease_key": lkey,
            "lease": _row_to_lease(saved, now_ts=now),
        }


def release_scope_lease(
    *,
    lease_key: str | None = None,
    region: str | None = None,
    universe: str | None = None,
    delay: int | None = None,
    dataset_id: str | None = None,
    owner_id: str | None = None,
    research_dir=None,
) -> int:
    """Release matching ``scope_leases`` rows (optionally restricted to *owner_id*)."""
    if not db_path(research_dir).exists():
        return 0
    clauses = []
    params: list[object] = []
    if lease_key:
        clauses.append("lease_key = ?")
        params.append(str(lease_key).strip())
    if region:
        clauses.append("region = ?")
        params.append(str(region).strip().upper())
    if universe:
        clauses.append("universe = ?")
        params.append(str(universe).strip().upper())
    if delay is not None:
        clauses.append("delay = ?")
        params.append(int(delay))
    if dataset_id:
        clauses.append("dataset_id = ?")
        params.append(str(dataset_id).strip().lower())
    if owner_id:
        clauses.append("owner_id = ?")
        params.append(str(owner_id).strip())
    if not clauses:
        raise ValueError("release_scope_lease requires at least one filter (lease_key, dataset_id, or owner_id)")
    with _tx_ctx(research_dir) as conn:
        res = conn.execute(f"DELETE FROM scope_leases WHERE {' AND '.join(clauses)}", params)
        return int(res.rowcount or 0)


def list_scope_leases(
    *,
    region: str | None = None,
    universe: str | None = None,
    delay: int | None = None,
    owner_id: str | None = None,
    active_only: bool = True,
    limit: int = 100,
    research_dir=None,
) -> list[dict]:
    """List scope leases ordered by earliest expiration first."""
    with _conn_ctx(research_dir, create=False) as conn:
        if conn is None:
            return []
        now = time.time()
        clauses = []
        params: list[object] = []
        if active_only:
            clauses.append("expires_at > ?")
            params.append(now)
        if region:
            clauses.append("region = ?")
            params.append(str(region).strip().upper())
        if universe:
            clauses.append("universe = ?")
            params.append(str(universe).strip().upper())
        if delay is not None:
            clauses.append("delay = ?")
            params.append(int(delay))
        if owner_id:
            clauses.append("owner_id = ?")
            params.append(str(owner_id).strip())
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM scope_leases{where} ORDER BY expires_at ASC, lease_key ASC"
        if limit is not None and int(limit) > 0:
            sql += " LIMIT ?"
            params.append(int(limit))
        return [_row_to_lease(r, now_ts=now) for r in conn.execute(sql, params).fetchall()]


def summarize_beliefs_and_leases(*, limit: int = 8, research_dir=None) -> dict:
    """Return a compact snapshot of active epistemic beliefs, reopen-ready triggers, and active leases."""
    _ensure_closed_families_imported(research_dir)
    with _conn_ctx(research_dir, create=False) as conn:
        if conn is None:
            return {
                "active_beliefs": 0,
                "by_verdict": {},
                "reopen_eligible_count": 0,
                "reopen_eligible": [],
                "recent_blocking": [],
                "active_leases_count": 0,
                "active_leases": [],
            }
        now_ts = time.time()
        now_iso = _utc_now()
        conn.execute("BEGIN")
        try:
            by_verdict = {
                row[0]: int(row[1])
                for row in conn.execute(
                    "SELECT verdict, COUNT(*) FROM beliefs WHERE status = 'ACTIVE' GROUP BY verdict"
                ).fetchall()
            }
            active_rows = conn.execute(
                "SELECT * FROM beliefs WHERE status = 'ACTIVE' ORDER BY updated_at DESC, belief_id ASC LIMIT 100"
            ).fetchall()
            reopen_items = []
            blocking_items = []
            for row in active_rows:
                bel = _row_to_belief(row)
                eligible, triggers = evaluate_belief_reopen(conn, bel, now_iso=now_iso)
                compact = {
                    "belief_id": bel["belief_id"],
                    "scope": bel["scope"],
                    "dataset_id": bel["dataset_id"],
                    "skeleton_hash": bel["skeleton_hash"],
                    "family": bel["family"],
                    "verdict": bel["verdict"],
                    "reason": bel["reason"],
                }
                if eligible:
                    reopen_items.append({**compact, "reopen_triggers": triggers})
                elif bel["verdict"] in BLOCKING_BELIEF_VERDICTS and len(blocking_items) < limit:
                    blocking_items.append(compact)

            lease_count = conn.execute(
                "SELECT COUNT(*) FROM scope_leases WHERE expires_at > ?",
                (now_ts,),
            ).fetchone()[0]
            lease_rows = conn.execute(
                "SELECT * FROM scope_leases WHERE expires_at > ? ORDER BY expires_at ASC LIMIT ?",
                (now_ts, int(limit)),
            ).fetchall()
            leases = [_row_to_lease(r, now_ts=now_ts) for r in lease_rows]
            return {
                "active_beliefs": int(sum(by_verdict.values())),
                "by_verdict": by_verdict,
                "reopen_eligible_count": len(reopen_items),
                "reopen_eligible": reopen_items[:limit],
                "recent_blocking": blocking_items,
                "active_leases_count": int(lease_count),
                "active_leases": leases,
            }
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
