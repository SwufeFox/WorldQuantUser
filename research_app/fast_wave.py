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

from collections import deque
import json
import queue
import re
import threading
import time
from datetime import datetime, UTC
from pathlib import Path

import expression_lint
import machine_lib as ml
import research_paths

from . import crowded_fields, local_corr, validation
from .runtime import CliError, get_json_with_retry, note, parse_retry_after, with_session

BRAIN_API_BASE = "https://api.worldquantbrain.com"
DEFAULT_CHUNK_SIZE = 10
DEFAULT_GLB_CHUNK_SIZE = 10
DEFAULT_GLB_RISK_CHUNK_SIZE = 2
DEFAULT_GLB_GROUP_CHUNK_SIZE = 2
DEFAULT_EUR_RISK_CHUNK_SIZE = 6
DEFAULT_GLB_HEAVY_CHUNK = 2
DEFAULT_GLB_HEAVY_OPS = 24
DEFAULT_MAX_GLB_CONCURRENT = 4
BRAIN_TOTAL_SLOTS = 8
GLB_SLOT_COST = 2
FAST_SLOT_COST = 1
DEFAULT_POLL_MAX_WAIT = 600.0
DEFAULT_GLB_POLL_MAX_WAIT = 900.0
DEFAULT_POLL_GRACE_WAIT = 180.0
RISK_MODEL_NEUTRALIZATIONS = frozenset({"STATISTICAL", "FAST", "CROWDING", "SLOW", "SLOW_AND_FAST"})
_GLB_EXPENSIVE_OP_RE = re.compile(
    r"\b(?:group_[a-z0-9_]+|ts_regression|ts_corr|ts_covariance|vec_[a-z0-9_]+)\s*\(",
    re.IGNORECASE,
)


def is_glb_expensive_expr(expr: str) -> bool:
    """Detect operators (`group_*`, `vec_*`, `ts_corr`/`ts_regression`) that run slowly on GLB MINVOL1M."""
    return bool(_GLB_EXPENSIVE_OP_RE.search(str(expr or "")))


def resolve_batch_chunk_size(
    region: str,
    neutralization: str,
    tier: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    glb_chunk_size: int = DEFAULT_GLB_CHUNK_SIZE,
    glb_risk_chunk: int = DEFAULT_GLB_RISK_CHUNK_SIZE,
    glb_heavy_chunk: int = DEFAULT_GLB_HEAVY_CHUNK,
) -> int:
    """Choose a timeout-safe multi-sim batch size by `(region, neutralization, tier)`."""
    reg = str(region or "").upper()
    neu = str(neutralization or "").upper()
    if tier == "heavy":
        csize = min(int(chunk_size), int(glb_heavy_chunk))
    elif reg == "GLB":
        if neu in RISK_MODEL_NEUTRALIZATIONS:
            cap = int(glb_risk_chunk)
        elif tier == "grp":
            cap = DEFAULT_GLB_GROUP_CHUNK_SIZE
        else:
            cap = int(glb_chunk_size)
        csize = min(int(chunk_size), cap)
    elif neu in RISK_MODEL_NEUTRALIZATIONS:
        csize = min(int(chunk_size), DEFAULT_EUR_RISK_CHUNK_SIZE)
    else:
        csize = int(chunk_size)
    return max(1, min(int(csize), 10))


class _BatchScheduler:
    """Slot-aware dual-queue batch scheduler matching BRAIN's 8-slot account budget.

    On BRAIN, each concurrent `GLB` simulation consumes 2 account slots (official cap: 4 GLB)
    while each `CHN`/`EUR`/`USA` simulation consumes 1 slot (cap: 8). Enforcing the exact
    `slots_in_use + cost <= max_slots` budget prevents HTTP 429 storms, and capping GLB to
    `hybrid_glb_cap` (default `max_slots // 4 = 2`, i.e. 2 GLB + 4 FAST = 8/8 slots) while
    fast batches are queued eliminates 200-350s starvation of 10-arm fast batches; once the
    fast queue empties, GLB automatically scales up to full `max_glb_concurrent` (4 GLB = 8/8).
    """

    def __init__(
        self,
        batches: list[dict],
        *,
        max_glb_concurrent: int = DEFAULT_MAX_GLB_CONCURRENT,
        max_slots: int = BRAIN_TOTAL_SLOTS,
    ):
        self._cond = threading.Condition()
        self._glb_q: deque[dict] = deque()
        self._fast_q: deque[dict] = deque()
        self._enqueue_locked(batches)
        self._max_glb = max(0, int(max_glb_concurrent or 0))
        self._max_slots = max(GLB_SLOT_COST, int(max_slots or BRAIN_TOTAL_SLOTS))
        self._in_flight = 0
        self._glb_in_flight = 0
        self._slots_in_use = 0

    @staticmethod
    def _slot_cost(batch: dict) -> int:
        return GLB_SLOT_COST if str(batch.get("region") or "").upper() == "GLB" else FAST_SLOT_COST

    def _can_take_glb(self) -> bool:
        if not self._glb_q:
            return False
        if self._slots_in_use + GLB_SLOT_COST > self._max_slots:
            return False
        glb_cap = self._max_glb if self._max_glb > 0 else (self._max_slots // GLB_SLOT_COST)
        if self._fast_q:
            # Hybrid wave: reserve half the slot budget for 10-arm fast batches (2 GLB + 4 FAST = 8/8).
            glb_cap = min(glb_cap, max(1, self._max_slots // (2 * GLB_SLOT_COST)))
        return self._glb_in_flight < glb_cap

    def _can_take_fast(self) -> bool:
        return bool(self._fast_q) and (self._slots_in_use + FAST_SLOT_COST <= self._max_slots)

    def _enqueue_locked(self, items: list[dict]) -> None:
        for b in items:
            (self._glb_q if str(b.get("region") or "").upper() == "GLB" else self._fast_q).append(b)

    def _try_pop_locked(self) -> dict | None:
        if self._can_take_glb():
            b = self._glb_q.popleft()
            self._in_flight += 1
            self._glb_in_flight += 1
            self._slots_in_use += GLB_SLOT_COST
            return b
        if self._can_take_fast():
            b = self._fast_q.popleft()
            self._in_flight += 1
            self._slots_in_use += FAST_SLOT_COST
            return b
        return None

    def acquire(self, timeout: float = 0.5) -> dict | None:
        deadline = time.monotonic() + max(0.01, float(timeout))
        with self._cond:
            while True:
                if (b := self._try_pop_locked()) is not None:
                    return b
                if not self._glb_q and not self._fast_q and self._in_flight == 0:
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0:
                    # Wait loop only returns None when all work is truly finished; reset deadline.
                    deadline = time.monotonic() + max(0.01, float(timeout))
                    rem = max(0.01, float(timeout))
                self._cond.wait(timeout=rem)

    def try_acquire_nowait(self) -> dict | None:
        with self._cond:
            return self._try_pop_locked()

    def requeue(self, items: list[dict]) -> None:
        with self._cond:
            self._enqueue_locked(items)
            self._cond.notify_all()

    def done(self, batch: dict) -> None:
        with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            cost = self._slot_cost(batch)
            self._slots_in_use = max(0, self._slots_in_use - cost)
            if cost == GLB_SLOT_COST:
                self._glb_in_flight = max(0, self._glb_in_flight - 1)
            self._cond.notify_all()


def _normalize_arm(
    raw: dict,
    idx: int,
    *,
    spec_dir: Path | None = None,
    shared_settings: dict | None = None,
) -> dict:
    if not isinstance(raw, dict):
        raise CliError("INVALID_INPUT", f"arm[{idx}] must be an object",
                       "each arm requires `expression` (or `regular`) and `settings`")
    expr = raw.get("expression") or raw.get("regular")
    source_file = raw.get("source_file")
    if not expr and source_file:
        raw_sf = Path(str(source_file)).expanduser()
        if raw_sf.is_absolute():
            candidate = raw_sf
        elif spec_dir is not None and (spec_dir / raw_sf).exists():
            candidate = (spec_dir / raw_sf).resolve()
        else:
            candidate = research_paths.resolve_request_path(raw_sf)
        try:
            expr = candidate.read_text(encoding="utf-8")
        except OSError as exc:
            raise CliError(
                "NOT_FOUND",
                f"arm[{idx}] source_file not readable: {source_file}",
                "provide a readable path relative to the spec directory or an absolute path",
            ) from exc
    if not isinstance(expr, str) or not expr.strip():
        raise CliError("INVALID_INPUT", f"arm[{idx}] is missing non-empty `expression`",
                       "provide a FASTEXPR/PYTHON string in `expression` or `source_file`")
    settings = dict(ml.DEFAULT_SETTINGS)
    if isinstance(shared_settings, dict):
        settings.update(shared_settings)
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
    if ml.is_python_language(settings.get("language")):
        settings["language"] = "PYTHON"
    settings.setdefault("visualization", False)
    settings.setdefault("testPeriod", "P1Y")
    wire_settings = ml.regular_wire_settings(settings)
    label = str(raw.get("label") or f"arm_{idx}")
    code = ml.normalize_python_source(expr) if ml.is_python_language(settings.get("language")) else expr.strip()
    return {
        "label": label,
        "expression": code,
        "settings": wire_settings,
        "payload": {
            "type": "REGULAR",
            "settings": wire_settings,
            "regular": code,
        },
    }


def load_wave_spec(spec_path: str | Path) -> list[dict]:
    """Load and normalize arms from a JSON spec file (`{"arms": [...]}` or `[...]`)."""
    path = research_paths.resolve_request_path(spec_path)
    if not path.exists():
        raise CliError("NOT_FOUND", f"wave spec not found: {path}",
                       "pass a valid JSON spec file containing an `arms` list")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError("INVALID_INPUT", f"failed to parse wave spec: {exc}",
                       "ensure the spec is valid UTF-8 JSON") from exc
    if isinstance(data, dict):
        raw_arms = data.get("arms")
        shared_settings = data.get("settings")
        if shared_settings is not None and not isinstance(shared_settings, dict):
            raise CliError("INVALID_INPUT", "wave spec `settings` must be an object",
                           "pass a BRAIN simulation settings dict at top-level `settings`")
    else:
        raw_arms = data
        shared_settings = None
    if not isinstance(raw_arms, list) or not raw_arms:
        raise CliError("INVALID_INPUT", "wave spec must contain a non-empty `arms` list",
                       'example: {"arms": [{"label": "a1", "expression": "...", "settings": {...}}]}')
    return [
        _normalize_arm(item, idx, spec_dir=path.parent, shared_settings=shared_settings)
        for idx, item in enumerate(raw_arms)
    ]


_DEFAULT_NAN_HANDLING = str(ml.DEFAULT_SETTINGS.get("nanHandling") or "ON").upper()


def arm_dedup_key(arm: dict) -> tuple:
    """Build a canonical simulation dedup key distinguishing language, lookback, delay, NaN handling, and mode."""
    s = arm["settings"]
    lang = "PYTHON" if ml.is_python_language(s.get("language")) else str(s.get("language") or "FASTEXPR").upper()
    raw_lookback = s.get("lookback")
    lookback = int(raw_lookback) if raw_lookback is not None else None
    raw_delay = s.get("delay")
    delay = int(raw_delay) if raw_delay is not None else 1
    nan_h = None if lang == "PYTHON" else str(s.get("nanHandling") or _DEFAULT_NAN_HANDLING).upper()
    return (
        str(s.get("region") or "").upper(),
        str(s.get("universe") or "").upper(),
        str(s.get("neutralization") or "").upper(),
        int(s.get("decay") if s.get("decay") is not None else 0),
        round(float(s.get("truncation") if s.get("truncation") is not None else 0.08), 4),
        lang,
        lookback,
        delay,
        nan_h,
        str(s.get("simulationMode") or "FULL").upper(),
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
        raw_lang = row.get("lang") or row.get("language") or "FASTEXPR"
        lang = "PYTHON" if ml.is_python_language(raw_lang) else str(raw_lang).upper()
        raw_lookback = row.get("lookback")
        lookback = int(raw_lookback) if raw_lookback is not None else None
        raw_delay = row.get("delay")
        delay = int(raw_delay) if raw_delay is not None else 1
        nan_h = None if lang == "PYTHON" else str(row.get("nan") or row.get("nanHandling") or _DEFAULT_NAN_HANDLING).upper()
        keys.add((
            str(row.get("reg") or row.get("region") or "").upper(),
            str(row.get("univ") or row.get("universe") or "").upper(),
            str(row.get("neu") or row.get("neutralization") or "").upper(),
            int(row.get("dec") if row.get("dec") is not None else (row.get("decay") or 0)),
            round(float(row.get("trunc") if row.get("trunc") is not None else (row.get("truncation") or 0.08)), 4),
            lang,
            lookback,
            delay,
            nan_h,
            str(row.get("mode") or row.get("simulationMode") or "FULL").upper(),
            str(expr).strip(),
        ))
    return keys


def preflight_and_pack(
    arms: list[dict],
    *,
    done_keys: set[tuple] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    glb_chunk_size: int = DEFAULT_GLB_CHUNK_SIZE,
    glb_risk_chunk: int = DEFAULT_GLB_RISK_CHUNK_SIZE,
    glb_heavy_chunk: int = DEFAULT_GLB_HEAVY_CHUNK,
    glb_heavy_ops: int = DEFAULT_GLB_HEAVY_OPS,
    research_dir=None,
) -> dict:
    """Offline lint, crowded-backbone check, ledger dedup, and homogeneous batch packing."""
    done = done_keys or set()
    catalog_cache: dict[str, expression_lint.LintCatalog] = {}
    skipped_done = 0
    lint_rejected = []
    lint_warnings = []
    buckets: dict[tuple, list[dict]] = {}

    for arm in arms:
        if arm_dedup_key(arm) in done:
            skipped_done += 1
            continue
        reg = arm["settings"]["region"]
        is_py = ml.is_python_language(arm["settings"].get("language"))
        if is_py:
            rep = validation.lint_python_source(
                arm["expression"],
                lookback=arm["settings"].get("lookback"),
            )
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
            arm = {**arm, "operator_count": 0}
            tier = "py"
        else:
            if reg not in catalog_cache:
                crowded_map = crowded_fields.load_crowded_fields(region=reg, research_dir=research_dir)
                catalog_cache[reg] = expression_lint.prepare_catalog(crowded_fields=crowded_map)
            rep = expression_lint.lint_expression(arm["expression"], catalog=catalog_cache[reg])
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
            if reg == "GLB" and ops >= glb_heavy_ops:
                tier = "heavy"
            elif reg == "GLB" and is_glb_expensive_expr(arm["expression"]):
                tier = "grp"
            else:
                tier = "std"
        neu = arm["settings"]["neutralization"]
        bkey = (reg, arm["settings"]["universe"], neu, tier)
        buckets.setdefault(bkey, []).append(arm)

    per_reg: dict[str, list[dict]] = {}
    remainders: dict[tuple, list[dict]] = {}
    # LPT (Longest Processing Time First): schedule heavy/risk/highest-op batches FIRST
    # and fastest lean batches LAST so all parallel workers finish together without a 15-25m tail!
    _tier_rank = {"heavy": 0, "grp": 1, "std": 2}
    for (reg, univ, neu, tier), items in sorted(
        buckets.items(),
        key=lambda kv: (
            _tier_rank.get(kv[0][3], 9),
            0 if kv[0][2] in RISK_MODEL_NEUTRALIZATIONS else 1,
            kv[0][0],
            kv[0][1],
            kv[0][2],
        ),
    ):
        items = sorted(items, key=lambda a: -int(a.get("operator_count") or 0))
        csize = 1 if tier == "py" else resolve_batch_chunk_size(
            reg,
            neu,
            tier,
            chunk_size=chunk_size,
            glb_chunk_size=glb_chunk_size,
            glb_risk_chunk=glb_risk_chunk,
            glb_heavy_chunk=glb_heavy_chunk,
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

    for (reg, univ, neu_cls, tier, csize), rem_items in sorted(
        remainders.items(),
        key=lambda kv: (_tier_rank.get(kv[0][3], 9), kv[0][0], kv[0][1], kv[0][2]),
    ):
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


_RELOGIN_LOCK = threading.Lock()
_RELOGIN_COND = threading.Condition(_RELOGIN_LOCK)
_RELOGIN_LAST_TS = 0.0
_RELOGIN_COOLDOWN_UNTIL = 0.0
_RELOGIN_SESSION = None
_RELOGIN_IN_FLIGHT = False
_RELOGIN_FRESH_TTL = 20.0
_RELOGIN_BACKOFF_DEFAULT = 20.0
_RELOGIN_BACKOFF_MIN = 10.0
_RELOGIN_BACKOFF_MAX = 60.0


def _relogin_single_flight(old_sess):
    """Refresh BRAIN session at most once across all worker threads on HTTP 401."""
    global _RELOGIN_LAST_TS, _RELOGIN_COOLDOWN_UNTIL, _RELOGIN_SESSION, _RELOGIN_IN_FLIGHT

    with _RELOGIN_COND:
        while _RELOGIN_IN_FLIGHT:
            _RELOGIN_COND.wait()

        now = time.monotonic()
        if _RELOGIN_SESSION is not None and (now - _RELOGIN_LAST_TS) < _RELOGIN_FRESH_TTL:
            cached = _RELOGIN_SESSION
            sleep_for = 0.0
            is_leader = False
        elif now < _RELOGIN_COOLDOWN_UNTIL:
            cached = None
            sleep_for = _RELOGIN_COOLDOWN_UNTIL - now
            is_leader = False
        else:
            cached = None
            sleep_for = 0.0
            _RELOGIN_IN_FLIGHT = True
            is_leader = True

    if not is_leader:
        if cached is not None:
            return ml.isolated_session(cached)
        if sleep_for > 0.0:
            time.sleep(sleep_for)
        return old_sess

    fresh = None
    succeeded = False
    exc_caught = None
    wait = 0.0
    try:
        fresh = ml.load_session(refresh=True)
        succeeded = True
    except Exception as exc:
        exc_caught = exc
        try:
            raw_wait = float(getattr(exc, "retry_after", None) or _RELOGIN_BACKOFF_DEFAULT)
        except (TypeError, ValueError):
            raw_wait = _RELOGIN_BACKOFF_DEFAULT
        wait = min(max(raw_wait, _RELOGIN_BACKOFF_MIN), _RELOGIN_BACKOFF_MAX)
    finally:
        with _RELOGIN_COND:
            if succeeded:
                _RELOGIN_SESSION = fresh
                _RELOGIN_LAST_TS = time.monotonic()
                _RELOGIN_COOLDOWN_UNTIL = 0.0
            elif exc_caught is not None:
                _RELOGIN_COOLDOWN_UNTIL = time.monotonic() + wait
            _RELOGIN_IN_FLIGHT = False
            _RELOGIN_COND.notify_all()

    if exc_caught is not None:
        note(f"wave relogin deferred ({exc_caught}); sleeping {wait:.0f}s")
        time.sleep(wait)
        return old_sess
    return ml.isolated_session(fresh)


def _close_session_quietly(sess) -> None:
    if sess is None or sess is _RELOGIN_SESSION:
        return
    close_fn = getattr(sess, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def _refresh_worker_session(old_sess):
    new_sess = _relogin_single_flight(old_sess)
    if new_sess is not old_sess:
        _close_session_quietly(old_sess)
    return new_sess


def _submit_batch(sess, batch_id: str, payloads: list[dict]):
    body = payloads if len(payloads) > 1 else payloads[0]
    other_errs = 0
    for _ in range(500):
        try:
            r = sess.post(f"{BRAIN_API_BASE}/simulations", json=body, timeout=30)
            if r.status_code in (200, 201):
                loc = r.headers.get("Location")
                return sess, ml._validated_progress_url(loc) if loc else None
            if r.status_code == 429:
                time.sleep(parse_retry_after(r.headers.get("Retry-After"), 5.0, (2.0, 8.0)))
            elif r.status_code == 401:
                sess = _refresh_worker_session(sess)
            else:
                other_errs += 1
                note(f"wave {batch_id} HTTP {r.status_code}: {r.text[:160]}")
                if r.status_code == 400 or other_errs >= 12:
                    return sess, None
                time.sleep(5.0)
        except ml.SimulationError:
            raise
        except Exception as exc:
            other_errs += 1
            note(f"wave {batch_id} submit err: {exc}")
            if other_errs >= 12:
                return sess, None
            time.sleep(5.0)
    return sess, None


def _poll_sim(
    sess,
    loc: str,
    max_wait: float = DEFAULT_POLL_MAX_WAIT,
    grace_wait: float = DEFAULT_POLL_GRACE_WAIT,
):
    loc = ml._validated_progress_url(loc)
    t0 = time.time()
    last_progress = 0.0
    while True:
        elapsed = time.time() - t0
        if elapsed >= max_wait:
            # Avoid aborting & discarding a simulation that is already >=75% complete.
            if last_progress < 0.75 or elapsed >= max_wait + grace_wait:
                break
        try:
            r = sess.get(loc, timeout=20)
            if r.status_code == 401:
                sess = _refresh_worker_session(sess)
                continue
            if r.status_code == 429:
                time.sleep(parse_retry_after(r.headers.get("Retry-After"), 5.0, (2.0, 12.0)))
                continue
            if r.status_code == 200:
                d = None
                if r.text.strip():
                    try:
                        d = r.json()
                    except ValueError:
                        d = None
                if isinstance(d, dict):
                    prog = d.get("progress")
                    if isinstance(prog, (int, float)):
                        last_progress = max(last_progress, float(prog))
                    st = str(d.get("status") or "").upper()
                    if st in ("COMPLETE", "ERROR", "WARNING", "FAILED"):
                        return sess, d
                ra_hdr = r.headers.get("Retry-After")
                if ra_hdr:
                    ra = parse_retry_after(ra_hdr, 0.0)
                    if ra > 0:
                        time.sleep(min(max(ra, 1.0), 10.0))
                        continue
            time.sleep(1.5)
        except Exception:
            time.sleep(3.0)
    return sess, {"status": "TIMEOUT", "progress": round(last_progress, 3)}


def _get_json_retry(sess, url: str, *, timeout: float, retry_after_bounds=(1.5, 6.0), status_sink=None):
    return get_json_with_retry(
        sess, url, timeout=timeout, attempts=15, on_401=_refresh_worker_session,
        retry_after_statuses=(429,), retry_after_default=3.0, retry_after_bounds=retry_after_bounds,
        fallback_sleep=2.0, catch_exceptions=(Exception,), catch_response_errors=True,
        expect_dict=True, sleep_fn=time.sleep, status_sink=status_sink,
    )


def _extract_children(sess, sim_data: dict):
    if sim_data.get("alpha"):
        return sess, [(sim_data["alpha"], None)]
    out = []
    for cid in sim_data.get("children") or []:
        sess, cd = _get_json_retry(sess, f"{BRAIN_API_BASE}/simulations/{cid}", timeout=15)
        aid = cd.get("alpha") if cd is not None else None
        out.append((aid, None if aid else (cd.get("message") if cd is not None else f"child_extract_failed:{cid}")))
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
    last_status = [None]
    sess, alpha = _get_json_retry(
        sess, f"{BRAIN_API_BASE}/alphas/{aid}", timeout=20, retry_after_bounds=(1.5, 10.0), status_sink=last_status,
    )
    if not alpha:
        note(f"INSPECT_ERR {aid} ({label}): last_status={last_status[0]}")
        return sess, None

    is_d = alpha.get("is") or {}
    checks = is_d.get("checks") or []
    fails = [c["name"] for c in checks if c.get("result") == "FAIL"]
    setg = alpha.get("settings") or {}
    parsed_expr, _desc, _ops = ml.regular_expression(alpha)
    expr = parsed_expr or ""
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

    lang_norm = "PYTHON" if ml.is_python_language(setg.get("language")) else str(setg.get("language") or "FASTEXPR").upper()
    rec = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "tag": label,
        "id": aid,
        "mode": setg.get("simulationMode") or "FULL",
        "lang": lang_norm,
        "lookback": setg.get("lookback"),
        "delay": setg.get("delay") if setg.get("delay") is not None else 1,
        "nan": None if lang_norm == "PYTHON" else (setg.get("nanHandling") or _DEFAULT_NAN_HANDLING),
        "reg": setg.get("region") or reg,
        "univ": setg.get("universe"),
        "neu": setg.get("neutralization"),
        "dec": setg.get("decay"),
        "trunc": setg.get("truncation"),
        "ops": None if ml.is_python_language(setg.get("language")) else expression_lint.estimate_operator_count(expr),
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
        glb_chunk_size=int(getattr(args, "glb_chunk_size", DEFAULT_GLB_CHUNK_SIZE) or DEFAULT_GLB_CHUNK_SIZE),
        glb_risk_chunk=int(getattr(args, "glb_risk_chunk", DEFAULT_GLB_RISK_CHUNK_SIZE) or DEFAULT_GLB_RISK_CHUNK_SIZE),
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
    raw_max_glb = getattr(args, "max_glb_concurrent", DEFAULT_MAX_GLB_CONCURRENT)
    max_glb_concurrent = DEFAULT_MAX_GLB_CONCURRENT if raw_max_glb is None else max(0, int(raw_max_glb))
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

    scheduler = _BatchScheduler(
        batches,
        max_glb_concurrent=max_glb_concurrent,
        max_slots=min(BRAIN_TOTAL_SLOTS, max(GLB_SLOT_COST, int(workers or BRAIN_TOTAL_SLOTS))),
    )
    extract_q: queue.Queue = queue.Queue()
    child_q: queue.Queue = queue.Queue()

    results: list[dict] = []
    errors: list[dict] = []
    lock = threading.Lock()
    t_wave_start = time.time()

    def _run_all(base_sess):
        def sim_worker(wid: int):
            sess = ml.isolated_session(base_sess)
            try:
                while True:
                    b = scheduler.acquire(timeout=0.5)
                    if b is None:
                        break
                    bid = b["batch_id"]
                    b_arms = b["arms"]
                    poll_wait = DEFAULT_GLB_POLL_MAX_WAIT if b["region"] == "GLB" else DEFAULT_POLL_MAX_WAIT
                    try:
                        t0 = time.time()
                        sess, loc = _submit_batch(sess, bid, [a["payload"] for a in b_arms])
                        q_wait = time.time() - t0
                        if not loc:
                            note(f"W{wid} SUBMIT_FAILED {bid} ({len(b_arms)} arms after {q_wait:.0f}s)")
                            with lock:
                                errors.append({"batch_id": bid, "error": "submit_failed"})
                            continue
                        note(f"W{wid} ACCEPTED {bid} ({len(b_arms)} arms, wait={q_wait:.0f}s)")
                        t_run = time.time()
                        sess, sdata = _poll_sim(sess, loc, max_wait=poll_wait)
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
                                msg = str(sdata.get("message") or "")[:120]
                                prog = sdata.get("progress")
                                extra = f": {msg}" if msg else (f" prog={prog}" if prog is not None else "")
                                note(f"W{wid} BISECT {bid} ({st} in {dt:.0f}s{extra}) -> {len(left['arms'])}+{len(right['arms'])}")
                                scheduler.requeue([left, right])
                            else:
                                with lock:
                                    errors.append({"batch_id": bid, "label": b_arms[0]["label"], "status": st, "message": str(sdata.get("message", ""))[:180]})
                                note(f"W{wid} ERR {bid} ({b_arms[0]['label']}): {st}")
                            continue
                        note(f"W{wid} SIM_DONE {bid} ({len(b_arms)} arms in {dt:.0f}s)")
                        extract_q.put((b, sdata))
                    except Exception as exc:
                        with lock:
                            errors.append({
                                "batch_id": bid,
                                "labels": [a["label"] for a in b_arms],
                                "error": str(exc)[:180],
                            })
                        note(f"W{wid} WORKER_ERR {bid}: {exc}")
                    finally:
                        scheduler.done(b)
            finally:
                if sess is not base_sess:
                    _close_session_quietly(sess)

        def extract_worker():
            sess = ml.isolated_session(base_sess)
            try:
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
            finally:
                if sess is not base_sess:
                    _close_session_quietly(sess)

        def inspect_worker():
            sess = ml.isolated_session(base_sess)
            try:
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
            finally:
                if sess is not base_sess:
                    _close_session_quietly(sess)

        ext_threads = [threading.Thread(target=extract_worker, daemon=True) for _ in range(4)]
        insp_threads = [threading.Thread(target=inspect_worker, daemon=True) for _ in range(inspect_workers)]
        for t in ext_threads + insp_threads:
            t.start()
        sim_threads = [threading.Thread(target=sim_worker, args=(i + 1,), daemon=True) for i in range(min(workers, len(batches)))]
        for t in sim_threads:
            t.start()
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
