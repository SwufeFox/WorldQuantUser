"""High-throughput homogeneous multi-sim runner with forced local_corr & resume dedup.

Designed for fast virgin-dataset sweeps and breeding waves (`wave run SPEC.json`)
without the full multi-gate state-machine ceremony:
  - Runs offline lint + region-scoped `crowded-fields.json` preflight before simulating;
  - Deduplicates arms already recorded in the target JSONL ledger;
  - Packs arms into homogeneous `(region, universe)` 10-arm multi-sim batches,
    automatically capping heavy GLB multi-leg arms to 2-arm batches to prevent
    platform resource-limit errors;
  - Runs across 1..8 concurrent workers with 429 backoff;
  - Force-attaches offline `local_self` + `local_prod` (`VIRGIN_UNEXPLORED` aware)
    alongside PnL for every simulated arm, and optionally fetches
    `before-and-after-performance` on strong 0-FAIL candidates.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import expression_lint
import machine_lib as ml
import research_paths

from . import crowded_fields, local_corr
from .runtime import CliError, note, with_session

BRAIN_API_BASE = "https://api.worldquantbrain.com"
DEFAULT_CHUNK_SIZE = 10
DEFAULT_GLB_CHUNK_SIZE = 4
DEFAULT_GLB_RISK_CHUNK_SIZE = 3
DEFAULT_EUR_RISK_CHUNK_SIZE = 6
DEFAULT_GLB_HEAVY_CHUNK = 4
DEFAULT_GLB_HEAVY_OPS = 32
DEFAULT_POLL_MAX_WAIT = 600.0
RISK_MODEL_NEUTRALIZATIONS = frozenset({"STATISTICAL", "FAST", "CROWDING", "SLOW", "SLOW_AND_FAST"})


def resolve_batch_chunk_size(
    region: str,
    neutralization: str,
    tier: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    glb_heavy_chunk: int = DEFAULT_GLB_HEAVY_CHUNK,
) -> int:
    """Choose a timeout-safe multi-sim batch size by `(region, neutralization, tier)`."""
    reg = str(region or "").upper()
    neu = str(neutralization or "").upper()
    if tier == "heavy":
        csize = int(glb_heavy_chunk)
    elif reg == "GLB":
        cap = DEFAULT_GLB_RISK_CHUNK_SIZE if neu in RISK_MODEL_NEUTRALIZATIONS else DEFAULT_GLB_CHUNK_SIZE
        csize = min(int(chunk_size), cap)
    elif reg == "EUR" and neu in RISK_MODEL_NEUTRALIZATIONS:
        csize = min(int(chunk_size), DEFAULT_EUR_RISK_CHUNK_SIZE)
    else:
        csize = int(chunk_size)
    return max(1, min(int(csize), 10))


def _normalize_arm(raw: dict, idx: int) -> dict:
    if not isinstance(raw, dict):
        raise CliError("INVALID_INPUT", f"arm[{idx}] must be an object",
                       "each arm requires `expression` (or `regular`) and `settings`")
    expr = raw.get("expression") or raw.get("regular")
    if not isinstance(expr, str) or not expr.strip():
        raise CliError("INVALID_INPUT", f"arm[{idx}] is missing non-empty `expression`",
                       "provide a FASTEXPR string in `expression`")
    settings = dict(ml.DEFAULT_SETTINGS)
    raw_settings = raw.get("settings") or {}
    if not isinstance(raw_settings, dict):
        raise CliError("INVALID_INPUT", f"arm[{idx}].settings must be an object",
                       "pass BRAIN simulation settings dict")
    settings.update(raw_settings)
    settings["region"] = str(settings.get("region") or "USA").upper()
    settings["universe"] = str(settings.get("universe") or "TOP3000").upper()
    settings["neutralization"] = str(settings.get("neutralization") or "SUBINDUSTRY").upper()
    settings.setdefault("instrumentType", "EQUITY")
    settings.setdefault("delay", 1)
    settings.setdefault("decay", 8)
    settings.setdefault("truncation", 0.08)
    settings.setdefault("pasteurization", "ON")
    settings.setdefault("unitHandling", "VERIFY")
    settings.setdefault("nanHandling", "OFF")
    settings.setdefault("maxTrade", "OFF")
    settings.setdefault("language", "FASTEXPR")
    settings.setdefault("visualization", False)
    settings.setdefault("testPeriod", "P1Y")
    label = str(raw.get("label") or f"arm_{idx}")
    return {
        "label": label,
        "expression": expr.strip(),
        "settings": settings,
        "payload": {
            "type": "REGULAR",
            "settings": settings,
            "regular": expr.strip(),
        },
    }


def load_wave_spec(spec_path: str | Path) -> list[dict]:
    """Load and normalize arms from a JSON spec file (`{"arms": [...]}` or `[...]`)."""
    path = Path(spec_path).expanduser()
    if not path.exists():
        raise CliError("NOT_FOUND", f"wave spec not found: {path}",
                       "pass a valid JSON spec file containing an `arms` list")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError("INVALID_INPUT", f"failed to parse wave spec: {exc}",
                       "ensure the spec is valid UTF-8 JSON") from exc
    raw_arms = data.get("arms") if isinstance(data, dict) else data
    if not isinstance(raw_arms, list) or not raw_arms:
        raise CliError("INVALID_INPUT", "wave spec must contain a non-empty `arms` list",
                       'example: {"arms": [{"label": "a1", "expression": "...", "settings": {...}}]}')
    return [_normalize_arm(item, idx) for idx, item in enumerate(raw_arms)]


def arm_dedup_key(arm: dict) -> tuple:
    """Build a canonical `(region, universe, neutralization, decay, truncation, expr)` dedup key."""
    s = arm["settings"]
    return (
        str(s.get("region") or "").upper(),
        str(s.get("universe") or "").upper(),
        str(s.get("neutralization") or "").upper(),
        int(s.get("decay") or 0),
        round(float(s.get("truncation") or 0.08), 4),
        str(arm["expression"]).strip(),
    )


def load_ledger_keys(ledger_path: Path | None) -> set[tuple]:
    """Read already-simulated arm keys from a wave JSONL ledger for resumable runs."""
    keys: set[tuple] = set()
    if ledger_path is None or not ledger_path.exists():
        return keys
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        expr = row.get("expr") or row.get("expression")
        if not expr:
            continue
        keys.add((
            str(row.get("reg") or row.get("region") or "").upper(),
            str(row.get("univ") or row.get("universe") or "").upper(),
            str(row.get("neu") or row.get("neutralization") or "").upper(),
            int(row.get("dec") if row.get("dec") is not None else (row.get("decay") or 0)),
            round(float(row.get("trunc") if row.get("trunc") is not None else (row.get("truncation") or 0.08)), 4),
            str(expr).strip(),
        ))
    return keys


def preflight_and_pack(
    arms: list[dict],
    *,
    done_keys: set[tuple] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    glb_heavy_chunk: int = DEFAULT_GLB_HEAVY_CHUNK,
    glb_heavy_ops: int = DEFAULT_GLB_HEAVY_OPS,
    research_dir=None,
) -> dict:
    """Offline lint, crowded-backbone check, ledger dedup, and homogeneous batch packing."""
    done = done_keys or set()
    crowded_cache: dict[str, dict] = {}
    skipped_done = 0
    lint_rejected = []
    lint_warnings = []
    buckets: dict[tuple, list[dict]] = {}

    for arm in arms:
        if arm_dedup_key(arm) in done:
            skipped_done += 1
            continue
        reg = arm["settings"]["region"]
        if reg not in crowded_cache:
            crowded_cache[reg] = crowded_fields.load_crowded_fields(region=reg, research_dir=research_dir)
        rep = expression_lint.lint_expression(arm["expression"], crowded_fields=crowded_cache[reg])
        if not rep["ok"]:
            lint_rejected.append({
                "label": arm["label"],
                "region": reg,
                "errors": rep["errors"],
            })
            continue
        if rep["warnings"]:
            lint_warnings.append({
                "label": arm["label"],
                "region": reg,
                "warnings": rep["warnings"],
            })
        ops = int(rep.get("operator_count") or expression_lint.estimate_operator_count(arm["expression"]))
        arm = {**arm, "operator_count": ops}
        is_glb_heavy = reg == "GLB" and ops >= glb_heavy_ops
        neu = arm["settings"]["neutralization"]
        bkey = (reg, arm["settings"]["universe"], neu, "heavy" if is_glb_heavy else "std")
        buckets.setdefault(bkey, []).append(arm)

    per_reg: dict[str, list[dict]] = {}
    remainders: dict[tuple, list[dict]] = {}
    # Order fast `std` tiers before `heavy`, and lowest-op arms first within each tier.
    # Grouping by `(region, universe, neutralization)` lets BRAIN reuse one risk-model
    # factor load across the entire 10-arm multi-sim batch; tiny remainders (< csize)
    # are coalesced per `(region, universe, tier)` so NO slot is wasted on 2-4 arm tails!
    for (reg, univ, neu, tier), items in sorted(buckets.items(), key=lambda kv: (0 if kv[0][3] == "std" else 1, kv[0][0], kv[0][1], kv[0][2])):
        items = sorted(items, key=lambda a: int(a.get("operator_count") or 0))
        csize = resolve_batch_chunk_size(
            reg, neu, tier, chunk_size=chunk_size, glb_heavy_chunk=glb_heavy_chunk,
        )
        neu_tag = neu[:4].lower()
        neu_cls = "risk" if neu in RISK_MODEL_NEUTRALIZATIONS else "grp"
        full_end = (len(items) // csize) * csize
        for i in range(0, full_end, csize):
            sub = items[i : i + csize]
            per_reg.setdefault(reg, []).append({
                "batch_id": f"w_{reg}_{univ}_{neu_tag}_{tier}_{i // csize + 1}",
                "region": reg,
                "universe": univ,
                "neutralization": neu,
                "tier": tier,
                "arms": sub,
            })
        if full_end < len(items):
            remainders.setdefault((reg, univ, neu_cls, tier, csize), []).extend(items[full_end:])

    for (reg, univ, neu_cls, tier, csize), rem_items in sorted(remainders.items(), key=lambda kv: (0 if kv[0][3] == "std" else 1, kv[0][0], kv[0][1], kv[0][2])):
        for i in range(0, len(rem_items), csize):
            sub = rem_items[i : i + csize]
            per_reg.setdefault(reg, []).append({
                "batch_id": f"w_{reg}_{univ}_mix{neu_cls}_{tier}_{i // csize + 1}",
                "region": reg,
                "universe": univ,
                "neutralization": "MIXED",
                "tier": tier,
                "arms": sub,
            })

    # Interleave batches across regions evenly
    ordered_batches = []
    reg_order = sorted(per_reg.keys())
    max_len = max((len(v) for v in per_reg.values()), default=0)
    for idx in range(max_len):
        for reg in reg_order:
            lst = per_reg[reg]
            if idx < len(lst):
                ordered_batches.append(lst[idx])

    return {
        "batches": ordered_batches,
        "scheduled_arms": sum(len(b["arms"]) for b in ordered_batches),
        "skipped_done": skipped_done,
        "lint_rejected": lint_rejected,
        "lint_warnings": lint_warnings,
    }


def _fetch_ba(sess, alpha_id: str) -> dict | None:
    for _ in range(5):
        try:
            r = sess.get(f"{BRAIN_API_BASE}/users/self/alphas/{alpha_id}/before-and-after-performance", timeout=15)
            if r.status_code == 200 and r.text.strip():
                d = r.json()
                b = (d.get("stats") or {}).get("before") or {}
                af = (d.get("stats") or {}).get("after") or {}
                if b and af:
                    return {
                        "part": d.get("partitionName"),
                        "bF": round(b["fitness"], 3),
                        "aF": round(af["fitness"], 3),
                        "dF": round(af["fitness"] - b["fitness"], 3),
                        "bS": round(b["sharpe"], 3),
                        "aS": round(af["sharpe"], 3),
                        "dS": round(af["sharpe"] - b["sharpe"], 3),
                    }
            wait = float(r.headers.get("Retry-After", 1.5) or 1.5)
            time.sleep(min(max(wait, 1.0), 3.5))
        except Exception:
            time.sleep(1.5)
    return None


def _submit_batch(sess, batch_id: str, payloads: list[dict]):
    body = payloads if len(payloads) > 1 else payloads[0]
    other_errs = 0
    for _ in range(500):
        try:
            r = sess.post(f"{BRAIN_API_BASE}/simulations", json=body, timeout=30)
            if r.status_code in (200, 201):
                return sess, r.headers.get("Location")
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After", 5) or 5)
                time.sleep(min(max(wait, 2.0), 8.0))
            elif r.status_code == 401:
                sess = ml.login()
            else:
                other_errs += 1
                note(f"wave {batch_id} HTTP {r.status_code}: {r.text[:160]}")
                if r.status_code == 400 or other_errs >= 12:
                    return sess, None
                time.sleep(5.0)
        except Exception as exc:
            other_errs += 1
            note(f"wave {batch_id} submit err: {exc}")
            if other_errs >= 12:
                return sess, None
            time.sleep(5.0)
    return sess, None


def _poll_sim(sess, loc: str, max_wait: float = DEFAULT_POLL_MAX_WAIT):
    t0 = time.time()
    while time.time() - t0 < max_wait:
        try:
            r = sess.get(loc, timeout=20)
            if r.status_code == 401:
                sess = ml.login()
                continue
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After", 4) or 4)
                time.sleep(min(max(wait, 1.5), 8.0))
                continue
            if r.status_code == 200:
                ra = r.headers.get("Retry-After")
                if ra and float(ra) > 0:
                    time.sleep(min(max(float(ra), 1.0), 5.0))
                    continue
                d = r.json()
                st = str(d.get("status") or "").upper()
                if st in ("COMPLETE", "ERROR", "WARNING", "FAILED"):
                    return sess, d
            time.sleep(2.0)
        except Exception:
            time.sleep(3.0)
    return sess, {"status": "TIMEOUT"}


def _extract_children(sess, sim_data: dict):
    if sim_data.get("alpha"):
        return sess, [(sim_data["alpha"], None)]
    out = []
    for cid in sim_data.get("children") or []:
        got = False
        for _ in range(15):
            try:
                r = sess.get(f"{BRAIN_API_BASE}/simulations/{cid}", timeout=15)
                if r.status_code == 401:
                    sess = ml.login()
                    continue
                if r.status_code == 429:
                    wait = float(r.headers.get("Retry-After", 3) or 3)
                    time.sleep(min(max(wait, 1.5), 6.0))
                    continue
                if r.status_code == 200 and r.text.strip():
                    cd = r.json()
                    aid = cd.get("alpha")
                    out.append((aid, None if aid else cd.get("message")))
                    got = True
                    break
            except Exception:
                pass
            time.sleep(2.0)
        if not got:
            out.append((None, f"child_extract_failed:{cid}"))
    return sess, out


def _inspect_alpha(
    sess,
    aid: str,
    label: str,
    reg: str,
    *,
    rdir: Path,
    ba_min_f: float,
    ba_min_s: float,
    corr_min_abs_sharpe: float = 0.0,
):
    alpha = None
    for _ in range(15):
        try:
            r = sess.get(f"{BRAIN_API_BASE}/alphas/{aid}", timeout=20)
            if r.status_code == 401:
                sess = ml.login()
                continue
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After", 3) or 3)
                time.sleep(min(max(wait, 1.5), 6.0))
                continue
            if r.status_code == 200 and r.text.strip():
                alpha = r.json()
                break
        except Exception:
            pass
        time.sleep(2.0)
    if not alpha:
        return sess, None

    is_d = alpha.get("is") or {}
    checks = is_d.get("checks") or []
    fails = [c["name"] for c in checks if c.get("result") == "FAIL"]
    setg = alpha.get("settings") or {}
    expr = (alpha.get("regular") or {}).get("code", "")
    test_obj = alpha.get("test") or {}
    te_sh = test_obj.get("sharpe") if isinstance(test_obj, dict) else None

    sh = is_d.get("sharpe")
    fit = is_d.get("fitness")
    to = is_d.get("turnover")
    mg = is_d.get("margin")
    te_pct = round(100.0 * te_sh / sh, 1) if (te_sh is not None and sh and abs(sh) > 0.1) else None

    lc_sum = {}
    need_corr = corr_min_abs_sharpe <= 0.0 or (sh is not None and abs(sh) >= corr_min_abs_sharpe) or (te_sh is not None and abs(te_sh) >= corr_min_abs_sharpe)
    if need_corr:
        try:
            _, lc = local_corr.fetch_pnl_and_local_corr(
                sess,
                aid,
                region=setg.get("region") or reg,
                research_dir=rdir,
                pnl_dir=rdir / "pnl",
                max_wait_seconds=20.0,
            )
            lc_sum = local_corr.compact_summary(lc)
        except Exception as exc:
            lc_sum = {"local_corr_err": str(exc)[:120]}

    ba = None
    is_quick = str(setg.get("simulationMode") or "").upper() == "QUICK"
    if not is_quick and len(fails) == 0 and (fit or 0) >= ba_min_f and (sh or 0) >= ba_min_s:
        ba = _fetch_ba(sess, aid)

    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tag": label,
        "id": aid,
        "mode": setg.get("simulationMode") or "FULL",
        "reg": setg.get("region") or reg,
        "univ": setg.get("universe"),
        "neu": setg.get("neutralization"),
        "dec": setg.get("decay"),
        "trunc": setg.get("truncation"),
        "ops": expression_lint.estimate_operator_count(expr),
        "F": round(fit, 2) if fit is not None else None,
        "S": round(sh, 2) if sh is not None else None,
        "TO": round(to * 100.0, 2) if to is not None else None,
        "M": round(mg * 10000.0, 1) if mg is not None else None,
        "TE": round(te_sh, 2) if te_sh is not None else None,
        "TE_pct": te_pct,
        "nfail": len(fails),
        "fails": fails,
        **lc_sum,
        "ba": ba,
        "expr": expr,
    }
    return sess, rec


def cmd_wave_run(args, _sink):
    """Run a high-throughput homogeneous multi-sim wave with forced local_corr callback."""
    rdir = Path(research_paths.ensure_dir())
    arms = load_wave_spec(args.spec)
    quick_mode = bool(getattr(args, "quick", False))
    if quick_mode:
        for a in arms:
            a["settings"]["simulationMode"] = "QUICK"
            a["payload"]["settings"]["simulationMode"] = "QUICK"
    ledger_path = Path(args.ledger).expanduser() if getattr(args, "ledger", None) else None
    done_keys = load_ledger_keys(ledger_path) if not getattr(args, "no_dedup", False) else set()

    plan = preflight_and_pack(
        arms,
        done_keys=done_keys,
        chunk_size=int(getattr(args, "chunk_size", DEFAULT_CHUNK_SIZE) or DEFAULT_CHUNK_SIZE),
        glb_heavy_chunk=int(getattr(args, "glb_heavy_chunk", DEFAULT_GLB_HEAVY_CHUNK) or DEFAULT_GLB_HEAVY_CHUNK),
        glb_heavy_ops=int(getattr(args, "glb_heavy_ops", DEFAULT_GLB_HEAVY_OPS) or DEFAULT_GLB_HEAVY_OPS),
        research_dir=rdir,
    )

    if getattr(args, "dry_run", False):
        return {
            "dry_run": True,
            "total_input_arms": len(arms),
            "scheduled_arms": plan["scheduled_arms"],
            "skipped_done": plan["skipped_done"],
            "batch_count": len(plan["batches"]),
            "batches": [
                {
                    "batch_id": b["batch_id"],
                    "region": b["region"],
                    "universe": b["universe"],
                    "tier": b["tier"],
                    "arm_count": len(b["arms"]),
                    "labels": [a["label"] for a in b["arms"]],
                }
                for b in plan["batches"]
            ],
            "lint_rejected": plan["lint_rejected"],
            "lint_warnings": plan["lint_warnings"],
        }

    batches = plan["batches"]
    if not batches:
        return {
            "count": 0,
            "scheduled_arms": 0,
            "skipped_done": plan["skipped_done"],
            "lint_rejected": plan["lint_rejected"],
            "results": [],
            "errors": [],
        }

    workers = max(1, min(int(getattr(args, "workers", 8) or 8), 16))
    inspect_workers = 16
    ba_min_f = float(getattr(args, "ba_min_fitness", 1.85) or 1.85)
    ba_min_s = float(getattr(args, "ba_min_sharpe", 2.0) or 2.0)
    raw_corr_min = getattr(args, "corr_min_sharpe", None)
    corr_min_abs_sharpe = float(raw_corr_min) if raw_corr_min is not None else (0.75 if quick_mode else 0.0)

    # Warm offline local_corr bundles asynchronously in the background so
    # simulation workers submit their first batches with ZERO startup delay!
    target_regs = sorted({b["region"] for b in batches})

    def _warm_caches_async():
        try:
            local_corr.load_book_bundle(research_dir=rdir, pnl_dir=rdir / "pnl")
            for reg in target_regs:
                local_corr.load_anchor_bundle_cached(region=reg, research_dir=rdir, pnl_dir=rdir / "pnl")
        except Exception:
            pass

    warm_thread = threading.Thread(target=_warm_caches_async, daemon=True)
    warm_thread.start()

    if ledger_path is not None:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)

    sim_q: queue.Queue = queue.Queue()
    extract_q: queue.Queue = queue.Queue()
    child_q: queue.Queue = queue.Queue()
    for b in batches:
        sim_q.put(b)

    results: list[dict] = []
    errors: list[dict] = []
    lock = threading.Lock()
    t_wave_start = time.time()

    def _run_all(base_sess):
        def sim_worker(wid: int):
            with ml.isolated_session(base_sess) as sess:
                while True:
                    try:
                        b = sim_q.get(timeout=0.5)
                    except queue.Empty:
                        if sim_q.unfinished_tasks == 0:
                            break
                        continue
                    bid = b["batch_id"]
                    b_arms = b["arms"]
                    t0 = time.time()
                    sess, loc = _submit_batch(sess, bid, [a["payload"] for a in b_arms])
                    q_wait = time.time() - t0
                    if not loc:
                        note(f"W{wid} SUBMIT_FAILED {bid} ({len(b_arms)} arms after {q_wait:.0f}s)")
                        with lock:
                            errors.append({"batch_id": bid, "error": "submit_failed"})
                        sim_q.task_done()
                        continue
                    note(f"W{wid} ACCEPTED {bid} ({len(b_arms)} arms, wait={q_wait:.0f}s)")
                    t_run = time.time()
                    sess, sdata = _poll_sim(sess, loc)
                    st = str(sdata.get("status") or "").upper()
                    dt = time.time() - t_run
                    if st == "TIMEOUT":
                        try:
                            sess.delete(loc, timeout=10)
                        except Exception:
                            pass
                    if st not in ("COMPLETE", "WARNING"):
                        if len(b_arms) > 1:
                            mid = len(b_arms) // 2
                            left = {**b, "batch_id": f"{bid}a", "arms": b_arms[:mid]}
                            right = {**b, "batch_id": f"{bid}b", "arms": b_arms[mid:]}
                            note(f"W{wid} BISECT {bid} ({st} in {dt:.0f}s) -> {len(left['arms'])}+{len(right['arms'])}")
                            sim_q.put(left)
                            sim_q.put(right)
                        else:
                            with lock:
                                errors.append({"batch_id": bid, "label": b_arms[0]["label"], "status": st, "message": str(sdata.get("message", ""))[:180]})
                            note(f"W{wid} ERR {bid} ({b_arms[0]['label']}): {st}")
                        sim_q.task_done()
                        continue
                    note(f"W{wid} SIM_DONE {bid} ({len(b_arms)} arms in {dt:.0f}s)")
                    extract_q.put((b, sdata))
                    sim_q.task_done()

        def extract_worker():
            with ml.isolated_session(base_sess) as sess:
                while True:
                    item = extract_q.get()
                    if item is None:
                        extract_q.task_done()
                        break
                    try:
                        b, sdata = item
                        bid = b["batch_id"]
                        reg = b["region"]
                        b_arms = b["arms"]
                        sess, kids = _extract_children(sess, sdata)
                        for idx, (aid, err) in enumerate(kids):
                            lbl = b_arms[idx]["label"] if idx < len(b_arms) else f"{bid}[{idx}]"
                            if not aid:
                                msg = str(err or "unknown_child_error")[:180]
                                with lock:
                                    errors.append({"batch_id": bid, "label": lbl, "error": msg})
                                note(f"CHILD_ERR {bid} ({lbl}): {msg[:120]}")
                                continue
                            child_q.put((bid, reg, lbl, aid))
                    except Exception as exc:
                        note(f"extract_worker err: {exc}")
                    finally:
                        extract_q.task_done()

        def inspect_worker():
            with ml.isolated_session(base_sess) as sess:
                while True:
                    item = child_q.get()
                    if item is None:
                        child_q.task_done()
                        break
                    try:
                        bid, reg, lbl, aid = item
                        sess, rec = _inspect_alpha(
                            sess, aid, lbl, reg, rdir=rdir, ba_min_f=ba_min_f, ba_min_s=ba_min_s,
                            corr_min_abs_sharpe=corr_min_abs_sharpe,
                        )
                        if rec:
                            with lock:
                                if ledger_path is not None:
                                    with ledger_path.open("a", encoding="utf-8") as fh:
                                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                results.append(rec)
                                n_done = len(results)
                            elapsed_m = max((time.time() - t_wave_start) / 60.0, 0.01)
                            lsc = rec.get("local_self_max")
                            lpc = rec.get("local_prod_est")
                            prj = rec.get("local_prod_proj")
                            note(
                                f"[{n_done}/{plan['scheduled_arms']} {n_done/elapsed_m:.1f}/m] "
                                f"{rec['reg']} {rec['id']} ({lbl}) F={rec['F']} S={rec['S']} TO={rec['TO']}% "
                                f"M={rec['M']}bp TE={rec['TE']} {rec['nfail']}F | "
                                f"lSC={lsc} lPC={lpc}(p={prj})"
                            )
                    except Exception as exc:
                        note(f"inspect_worker err: {exc}")
                    finally:
                        child_q.task_done()

        ext_threads = [threading.Thread(target=extract_worker, daemon=True) for _ in range(4)]
        insp_threads = [threading.Thread(target=inspect_worker, daemon=True) for _ in range(inspect_workers)]
        for t in ext_threads + insp_threads:
            t.start()
        sim_threads = [threading.Thread(target=sim_worker, args=(i + 1,), daemon=True) for i in range(min(workers, len(batches)))]
        for t in sim_threads:
            t.start()
        sim_q.join()
        for t in sim_threads:
            t.join()
        for _ in ext_threads:
            extract_q.put(None)
        extract_q.join()
        for t in ext_threads:
            t.join()
        for _ in insp_threads:
            child_q.put(None)
        child_q.join()
        for t in insp_threads:
            t.join()

    with_session(args, _run_all)

    zero_fail = [r for r in results if r.get("nfail") == 0]
    err_counts: dict[str, int] = {}
    for err in errors:
        key = str(err.get("error") or err.get("status") or err.get("message") or "unknown")[:80]
        err_counts[key] = err_counts.get(key, 0) + 1
    return {
        "count": len(results),
        "zero_fail_count": len(zero_fail),
        "scheduled_arms": plan["scheduled_arms"],
        "skipped_done": plan["skipped_done"],
        "lint_rejected": plan["lint_rejected"],
        "lint_warnings": plan["lint_warnings"],
        "error_count": len(errors),
        "error_summary": err_counts,
        "errors": errors,
        "ledger_path": str(ledger_path) if ledger_path else None,
        "results": results,
    }
