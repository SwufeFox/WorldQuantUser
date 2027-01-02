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
import os
import queue
import re
import threading
import time
from datetime import datetime, UTC
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "2")


def _is_low_memory_host(threshold_gib: float = 12.0) -> bool:
    """Return True when physical host RAM is below *threshold_gib* (e.g. 8 GiB VM with 0 Swap)."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_sz, int) and pages > 0 and page_sz > 0:
            return (pages * page_sz) < (threshold_gib * (1024 ** 3))
    except (AttributeError, OSError, ValueError):
        pass
    return False

from check_evidence import ADVISORY_CHECK_NAMES
import expression_lint
import fastexpr_ast
import machine_lib as ml
import research_paths
import simulation_capabilities
import simulation_slots
import workspace_db

from . import book_marginal, crowded_fields, daemon, harvest, local_corr, pp_budget, stats, validation, wave_lineage
from .runtime import (
    CliError, get_json_with_retry, note, parse_retry_after, poll_simulation_location, with_session,
)

BRAIN_API_BASE = "https://api.worldquantbrain.com"
DEFAULT_CHUNK_SIZE = 10
DEFAULT_GLB_CHUNK_SIZE = 10
DEFAULT_GLB_RISK_CHUNK_SIZE = 2
DEFAULT_GLB_GROUP_CHUNK_SIZE = 2
DEFAULT_EUR_RISK_CHUNK_SIZE = 6
DEFAULT_CHN_SLOW_CHUNK_SIZE = 2
DEFAULT_ASI_CHUNK_SIZE = 4
DEFAULT_ASI_HEAVY_CHUNK_SIZE = 2
DEFAULT_IND_JPN_RISK_CHUNK_SIZE = 4
DEFAULT_JPN_SUBINDUSTRY_CHUNK_SIZE = 5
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
_ASI_HEAVY_NEUTRALIZATIONS = frozenset({
    "STATISTICAL", "CROWDING", "SLOW", "SLOW_AND_FAST", "REVERSION_AND_MOMENTUM",
})
_IND_JPN_RISK_NEUTRALIZATIONS = RISK_MODEL_NEUTRALIZATIONS | frozenset({"REVERSION_AND_MOMENTUM"})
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
    elif reg == "ASI":
        cap = (
            DEFAULT_ASI_HEAVY_CHUNK_SIZE
            if neu in _ASI_HEAVY_NEUTRALIZATIONS
            else min(DEFAULT_ASI_CHUNK_SIZE, DEFAULT_EUR_RISK_CHUNK_SIZE)
        )
        csize = min(int(chunk_size), cap)
    elif reg == "CHN" and neu in {"SLOW", "SLOW_AND_FAST"}:
        csize = min(int(chunk_size), DEFAULT_CHN_SLOW_CHUNK_SIZE)
    elif reg in {"IND", "JPN"} and neu in _IND_JPN_RISK_NEUTRALIZATIONS:
        csize = min(int(chunk_size), DEFAULT_IND_JPN_RISK_CHUNK_SIZE)
    elif reg == "JPN" and neu == "SUBINDUSTRY":
        csize = min(int(chunk_size), DEFAULT_JPN_SUBINDUSTRY_CHUNK_SIZE)
    elif neu in _IND_JPN_RISK_NEUTRALIZATIONS:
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
    shared_idea: str | None = None,
    shared_mechanism: str | None = None,
    shared_family: str | None = None,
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
    out = {
        "label": label,
        "expression": code,
        "settings": wire_settings,
        "payload": {
            "type": "REGULAR",
            "settings": wire_settings,
            "regular": code,
        },
    }
    idea = raw.get("idea") if isinstance(raw.get("idea"), str) and raw.get("idea").strip() else shared_idea
    mechanism = (
        raw.get("mechanism") if isinstance(raw.get("mechanism"), str) and raw.get("mechanism").strip() else shared_mechanism
    )
    if idea:
        out["idea"] = idea.strip()
    if mechanism:
        out["mechanism"] = mechanism.strip()
    if isinstance(raw.get("role"), str) and raw.get("role").strip():
        out["role"] = raw["role"].strip()
    if isinstance(raw.get("design"), str) and raw.get("design").strip():
        out["design"] = raw["design"].strip()
    ds_val = raw.get("dataset")
    if isinstance(ds_val, str) and ds_val.strip():
        out["dataset"] = ds_val.strip().lower()
    fam_val = raw.get("family") or shared_family
    if isinstance(fam_val, str) and fam_val.strip():
        out["family"] = fam_val.strip()
    return out


def load_wave_spec(
    spec_path: str | Path,
    *,
    document: dict | list | None = None,
) -> list[dict]:
    """Load and normalize arms from a JSON spec file (`{"arms": [...]}` or `[...]`)."""
    path = research_paths.resolve_request_path(spec_path)
    if document is None:
        if not path.exists():
            raise CliError("NOT_FOUND", f"wave spec not found: {path}",
                           "pass a valid JSON spec file containing an `arms` list")
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise CliError("INVALID_INPUT", f"failed to parse wave spec: {exc}",
                           "ensure the spec is valid UTF-8 JSON") from exc
    else:
        data = document
    shared_idea = None
    shared_mechanism = None
    shared_family = None
    if isinstance(data, dict):
        raw_arms = data.get("arms")
        shared_settings = data.get("settings")
        if shared_settings is not None and not isinstance(shared_settings, dict):
            raise CliError("INVALID_INPUT", "wave spec `settings` must be an object",
                           "pass a BRAIN simulation settings dict at top-level `settings`")
        if isinstance(data.get("idea"), str) and data["idea"].strip():
            shared_idea = data["idea"].strip()
        if isinstance(data.get("mechanism"), str) and data["mechanism"].strip():
            shared_mechanism = data["mechanism"].strip()
        if isinstance(data.get("family"), str) and data["family"].strip():
            shared_family = data["family"].strip()
    else:
        raw_arms = data
        shared_settings = None
    if not isinstance(raw_arms, list) or not raw_arms:
        raise CliError("INVALID_INPUT", "wave spec must contain a non-empty `arms` list",
                       'example: {"arms": [{"label": "a1", "expression": "...", "settings": {...}}]}')
    spec_dir = path.parent if path.exists() else Path.cwd()
    return [
        _normalize_arm(
            item,
            idx,
            spec_dir=spec_dir,
            shared_settings=shared_settings,
            shared_idea=shared_idea,
            shared_mechanism=shared_mechanism,
            shared_family=shared_family,
        )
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
    track: str | None = None,
    ignore_beliefs: bool = False,
    respect_leases: bool = False,
    lease_owner: str | None = None,
    research_dir=None,
) -> dict:
    """Offline lint, epistemic belief & lease guard, crowded-backbone check, ledger dedup, and homogeneous batch packing."""
    done = done_keys or set()
    catalog_cache: dict[tuple[str, str, int], tuple[expression_lint.LintCatalog, dict]] = {}
    ep_ctx = validation.load_epistemic_context(research_dir, check_beliefs=not ignore_beliefs)
    skipped_done = 0
    lint_rejected = []
    lint_warnings = []
    buckets: dict[tuple, list[dict]] = {}
    scope_datasets: dict[tuple[str, str, int], set[str]] = {}
    scope_fields: dict[tuple[str, str, int], set[str]] = {}
    for arm in arms:
        if arm_dedup_key(arm) in done:
            continue
        reg_i = arm["settings"]["region"]
        univ_i = str(arm["settings"].get("universe") or "TOP3000").upper()
        delay_i = int(arm["settings"].get("delay", 1))
        skey_i = (reg_i, univ_i, delay_i)
        if arm.get("dataset"):
            scope_datasets.setdefault(skey_i, set()).add(str(arm["dataset"]).strip().lower())
        if not ml.is_python_language(arm["settings"].get("language")):
            expr_i = str(arm.get("expression") or "").strip()
            if expr_i:
                try:
                    parsed_i = fastexpr_ast.parse(expr_i)
                    for fname in pp_budget.data_fields(parsed_i):
                        if fname.lower() not in pp_budget.GROUPING_FIELDS:
                            scope_fields.setdefault(skey_i, set()).add(fname)
                except (fastexpr_ast.ParseError, RecursionError):
                    pass

    py_fmeta_cache: dict[tuple[str, str, int], dict] = {}
    for arm in arms:
        if arm_dedup_key(arm) in done:
            skipped_done += 1
            continue
        reg = arm["settings"]["region"]
        univ = str(arm["settings"].get("universe") or "TOP3000").upper()
        delay_val = int(arm["settings"].get("delay", 1))
        skey = (reg, univ, delay_val)
        is_py = ml.is_python_language(arm["settings"].get("language"))
        is_ctrl = str(arm.get("design") or "").lower() == "control" or str(arm.get("role") or "").lower() == "diagnostic"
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
            fmeta_for_ep = None
            beh_ctx = ep_ctx.get("behavioral") or {}
            if (
                ep_ctx["active_beliefs"]
                or ep_ctx["active_leases_by_key"]
                or beh_ctx.get("cooling_cells")
                or beh_ctx.get("has_history")
            ):
                if skey not in py_fmeta_cache:
                    py_fmeta_cache[skey] = validation.load_offline_physics_context(
                        arm["settings"],
                        dataset_ids=scope_datasets.get(skey),
                        field_ids=set(rep.get("declared_fields") or ()) or None,
                        research_dir=research_dir,
                    )["field_meta"]
                fmeta_for_ep = py_fmeta_cache[skey]
            ep_guard = validation.evaluate_epistemic_guard(
                arm["expression"],
                arm["settings"],
                explicit_dataset=arm.get("dataset"),
                family=str(arm.get("family") or ""),
                is_control=is_ctrl,
                field_meta=fmeta_for_ep,
                declared_fields=rep.get("declared_fields"),
                epistemic_ctx=ep_ctx,
                ignore_beliefs=ignore_beliefs,
                respect_leases=respect_leases,
                lease_owner=lease_owner,
                research_dir=research_dir,
            )
            if ep_guard["errors"]:
                lint_rejected.append({
                    "label": arm["label"],
                    "region": reg,
                    "reason": ep_guard["errors"][0]["code"],
                    "errors": ep_guard["errors"],
                })
                continue
            combined_warns = list(rep.get("warnings") or []) + ep_guard["warnings"]
            if combined_warns:
                lint_warnings.append({
                    "label": arm["label"],
                    "region": reg,
                    "warnings": combined_warns,
                })
            arm = {**arm, "operator_count": 0}
            tier = "py"
        else:
            if skey not in catalog_cache:
                crowded_map = crowded_fields.load_crowded_fields(region=reg, research_dir=research_dir)
                phys_ctx = validation.load_offline_physics_context(
                    arm["settings"],
                    dataset_ids=scope_datasets.get(skey),
                    field_ids=scope_fields.get(skey),
                    research_dir=research_dir,
                )
                catalog_cache[skey] = (
                    expression_lint.prepare_catalog(
                        field_types=phys_ctx["field_types"] or None,
                        crowded_fields=crowded_map,
                        field_meta=phys_ctx["field_meta"] or None,
                        pyramid_multipliers=phys_ctx["pyramid_multipliers"] or None,
                        track=track,
                        region=reg,
                        delay=delay_val,
                    ),
                    phys_ctx["field_meta"],
                )
            cat_obj, fmeta_map = catalog_cache[skey]
            rep = expression_lint.lint_expression(
                arm["expression"],
                catalog=cat_obj,
                decay=arm["settings"].get("decay"),
            )
            if not rep["ok"]:
                lint_rejected.append({
                    "label": arm["label"],
                    "region": reg,
                    "errors": rep["errors"],
                })
                continue
            ep_guard = validation.evaluate_epistemic_guard(
                arm["expression"],
                arm["settings"],
                explicit_dataset=arm.get("dataset"),
                family=str(arm.get("family") or ""),
                is_control=is_ctrl,
                field_meta=fmeta_map,
                epistemic_ctx=ep_ctx,
                ignore_beliefs=ignore_beliefs,
                respect_leases=respect_leases,
                lease_owner=lease_owner,
                research_dir=research_dir,
            )
            if ep_guard["errors"]:
                lint_rejected.append({
                    "label": arm["label"],
                    "region": reg,
                    "reason": ep_guard["errors"][0]["code"],
                    "errors": ep_guard["errors"],
                })
                continue
            combined_warns = list(rep.get("warnings") or []) + ep_guard["warnings"]
            if combined_warns:
                lint_warnings.append({
                    "label": arm["label"],
                    "region": reg,
                    "warnings": combined_warns,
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
        delay = int(arm["settings"].get("delay", 1))
        bkey = (reg, arm["settings"]["universe"], delay, neu, tier)
        buckets.setdefault(bkey, []).append(arm)

    per_reg: dict[str, list[dict]] = {}
    remainders: dict[tuple, list[dict]] = {}
    # LPT (Longest Processing Time First): schedule heavy/risk/highest-op batches FIRST
    # and fastest lean batches LAST so all parallel workers finish together without a 15-25m tail!
    _tier_rank = {"heavy": 0, "grp": 1, "std": 2}
    for (reg, univ, delay, neu, tier), items in sorted(
        buckets.items(),
        key=lambda kv: (
            _tier_rank.get(kv[0][4], 9),
            0 if kv[0][3] in RISK_MODEL_NEUTRALIZATIONS else 1,
            kv[0][0],
            kv[0][1],
            kv[0][2],
            kv[0][3],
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
        delay_tag = "" if delay == 1 else f"_d{delay}"
        full_end = (len(items) // csize) * csize
        for i in range(0, full_end, csize):
            sub = items[i : i + csize]
            per_reg.setdefault(reg, []).append({
                "batch_id": f"w_{reg}_{univ}{delay_tag}_{neu_tag}_{tier}_{i // csize + 1}",
                "region": reg,
                "universe": univ,
                "delay": delay,
                "neutralization": neu,
                "tier": tier,
                "arms": sub,
            })
        if full_end < len(items):
            remainders.setdefault((reg, univ, delay, neu_cls, tier, csize), []).extend(items[full_end:])

    for (reg, univ, delay, neu_cls, tier, csize), rem_items in sorted(
        remainders.items(),
        key=lambda kv: (_tier_rank.get(kv[0][4], 9), kv[0][0], kv[0][1], kv[0][2], kv[0][3]),
    ):
        delay_tag = "" if delay == 1 else f"_d{delay}"
        for i in range(0, len(rem_items), csize):
            sub = rem_items[i : i + csize]
            per_reg.setdefault(reg, []).append({
                "batch_id": f"w_{reg}_{univ}{delay_tag}_mix{neu_cls}_{tier}_{i // csize + 1}",
                "region": reg,
                "universe": univ,
                "delay": delay,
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


def _has_before_after_stats(payload: dict) -> bool:
    stats = payload.get("stats")
    if not isinstance(stats, dict):
        return False
    before = stats.get("before")
    after = stats.get("after")
    if not (isinstance(before, dict) and isinstance(after, dict) and before and after):
        return False
    for side in (before, after):
        for key in ("fitness", "sharpe"):
            val = side.get(key)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
    return True


def _fetch_ba(sess, alpha_id: str) -> dict | None:
    _, d = get_json_with_retry(
        sess,
        f"{BRAIN_API_BASE}/users/self/alphas/{alpha_id}/before-and-after-performance",
        timeout=15, attempts=5, retry_after_default=1.5, retry_after_bounds=(1.0, 3.5),
        fallback_sleep=1.5, catch_exceptions=(Exception,), catch_response_errors=True,
        expect_dict=True, accept=_has_before_after_stats, sleep_fn=time.sleep,
    )
    if not isinstance(d, dict):
        return None
    b = (d.get("stats") or {}).get("before") or {}
    af = (d.get("stats") or {}).get("after") or {}
    if not (b and af):
        return None
    try:
        return {
            "part": d.get("partitionName"),
            "bF": round(b["fitness"], 3), "aF": round(af["fitness"], 3), "dF": round(af["fitness"] - b["fitness"], 3),
            "bS": round(b["sharpe"], 3), "aS": round(af["sharpe"], 3), "dS": round(af["sharpe"] - b["sharpe"], 3),
        }
    except (KeyError, TypeError, ValueError):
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


def _effective_wave_slot_limit(max_slots: int, cost: int, rdir: Path | None) -> int:
    """Yield 2 slots when high-priority daemon validation/cancellation runs are active."""
    if rdir is not None and max_slots > cost:
        try:
            if workspace_db.has_gate_run(("AUTO_FULL_VALIDATE", "AUTO_CANCELLING"), research_dir=rdir):
                return max(cost, max_slots - 2)
        except Exception:  # noqa: BLE001
            pass
    return max(cost, max_slots)


def _submit_batch(
    sess,
    batch_id: str,
    payloads: list[dict],
    *,
    account: dict | None = None,
    max_slots: int = BRAIN_TOTAL_SLOTS,
    cost: int = 1,
    region: str = "",
    rdir: Path | None = None,
    return_slot_record: bool = False,
):
    def _ret(s, loc_val, rec_val):
        return (s, loc_val, rec_val) if return_slot_record else (s, loc_val)

    body = payloads if len(payloads) > 1 else payloads[0]
    has_fp = isinstance(account, dict) and bool(account.get("fingerprint"))

    if has_fp:
        quota = simulation_slots.quota_snapshot(account)
        if quota.get("blocked"):
            note(f"wave {batch_id} skipped: daily simulation quota exhausted until ET midnight")
            return _ret(sess, None, None)

    slot_rec: dict | None = None
    if has_fp:
        for _ in range(600):
            retry_at = simulation_slots.submission_retry_at(account)
            if retry_at is not None:
                delay_s = max(0.0, retry_at - time.time())
                if delay_s > 0:
                    time.sleep(min(delay_s, 5.0))
                    continue
            eff_limit = _effective_wave_slot_limit(max_slots, cost, rdir)
            holder: dict = {"submission_attempted": True}

            def _ckpt(reservation, _h=holder):
                _h["slot_reservation"] = reservation

            identity, _ = simulation_slots.prepare_submission(
                account,
                eff_limit,
                _ckpt,
                probe_unknown=True,
                cost=cost,
                region=region or None,
                owner_kind="wave",
            )
            if identity is not None:
                slot_rec = holder
                break
            time.sleep(1.0)
        if slot_rec is None:
            note(f"wave {batch_id} timed out waiting for shared simulation slot (cost={cost})")
            return _ret(sess, None, None)

    other_errs = 0
    for _ in range(500):
        if has_fp:
            retry_at = simulation_slots.submission_retry_at(account)
            if retry_at is not None:
                delay_s = max(0.0, retry_at - time.time())
                if delay_s > 0:
                    time.sleep(min(delay_s, 8.0))
        try:
            r = sess.post(f"{BRAIN_API_BASE}/simulations", json=body, timeout=30)
            if has_fp:
                try:
                    simulation_slots.observe_quota(account, r.headers)
                except Exception:  # noqa: BLE001
                    pass
            if r.status_code in (200, 201):
                loc = r.headers.get("Location")
                valid_loc = ml._validated_progress_url(loc) if loc else None
                if slot_rec is not None and valid_loc:
                    simulation_slots.reconcile_record(slot_rec, account, outcome="accepted", progress_url=valid_loc)
                elif slot_rec is not None:
                    simulation_slots.reconcile_record(slot_rec, account, outcome="refused")
                    slot_rec = None
                return _ret(sess, valid_loc, slot_rec)
            if r.status_code == 429:
                wait_s = parse_retry_after(r.headers.get("Retry-After"), 5.0, (2.0, 8.0))
                if has_fp:
                    simulation_slots.defer_submission(account, wait_s)
                time.sleep(wait_s)
            elif r.status_code == 401:
                sess = _refresh_worker_session(sess)
            else:
                other_errs += 1
                note(f"wave {batch_id} HTTP {r.status_code}: {r.text[:160]}")
                if r.status_code in (400, 403, 422) or other_errs >= 12:
                    if slot_rec is not None:
                        simulation_slots.reconcile_record(slot_rec, account, outcome="refused")
                    return _ret(sess, None, None)
                time.sleep(5.0)
        except ml.SimulationError:
            if slot_rec is not None:
                simulation_slots.reconcile_record(slot_rec, account, outcome="refused")
            raise
        except Exception as exc:
            other_errs += 1
            note(f"wave {batch_id} submit err: {exc}")
            if other_errs >= 12:
                if slot_rec is not None:
                    simulation_slots.reconcile_record(slot_rec, account)
                return _ret(sess, None, None)
            time.sleep(5.0)
    if slot_rec is not None:
        simulation_slots.reconcile_record(slot_rec, account, outcome="refused")
    return _ret(sess, None, None)


def _poll_sim(
    sess,
    loc: str,
    max_wait: float = DEFAULT_POLL_MAX_WAIT,
    grace_wait: float = DEFAULT_POLL_GRACE_WAIT,
):
    return poll_simulation_location(
        sess, loc, timeout=20, max_wait_seconds=max_wait, grace_wait_seconds=grace_wait,
        on_401=_refresh_worker_session, retry_after_429_default=5.0, retry_after_429_bounds=(2.0, 12.0),
        retry_after_200_bounds=(1.0, 10.0), fallback_sleep=1.5, error_sleep=3.0, sleep_fn=time.sleep,
    )


def _get_json_retry(sess, url: str, *, timeout: float, retry_after_bounds=(2.0, 12.0), status_sink=None):
    return get_json_with_retry(
        sess, url, timeout=timeout, attempts=30, on_401=_refresh_worker_session,
        retry_after_statuses=(429,), retry_after_default=4.0, retry_after_bounds=retry_after_bounds,
        fallback_sleep=2.5, catch_exceptions=(Exception,), catch_response_errors=True,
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
    show_test: bool = False,
    return_registry_item: bool = False,
):
    last_status = [None]
    sess, alpha = _get_json_retry(
        sess, f"{BRAIN_API_BASE}/alphas/{aid}", timeout=20, retry_after_bounds=(1.5, 10.0), status_sink=last_status,
    )
    if not alpha:
        note(f"INSPECT_ERR {aid} ({label}): last_status={last_status[0]}")
        return (sess, None, None) if return_registry_item else (sess, None)

    is_d = alpha.get("is") or {}
    checks = is_d.get("checks") or []
    reconciled_checks = ml._extract_checks(alpha) or {}
    sub_fails, info_fails = stats.partition_check_fails(
        reconciled_checks, ignore_names=ADVISORY_CHECK_NAMES
    )
    fails = sub_fails
    setg = alpha.get("settings") or {}
    parsed_expr, _desc, _ops = ml.regular_expression(alpha)
    expr = parsed_expr or ""
    has_holdout = wave_lineage.has_holdout_test_period(setg)
    redact_test = bool(has_holdout and not show_test)
    split_d = ml.extract_split(alpha)
    split_map = split_d if isinstance(split_d, dict) else {}
    train_obj = (
        split_map.get("train")
        if isinstance(split_map.get("train"), dict)
        else (alpha.get("train") if isinstance(alpha.get("train"), dict) else {})
    )
    test_obj = (
        split_map.get("test")
        if isinstance(split_map.get("test"), dict)
        else (alpha.get("test") if isinstance(alpha.get("test"), dict) else {})
    )
    raw_te_sh = test_obj.get("sharpe")
    te_sh = None if redact_test else raw_te_sh
    test_start_iso = str(test_obj.get("startDate") or "")
    train_start_iso = str(train_obj.get("startDate") or is_d.get("startDate") or "")
    train_cutoff = test_start_iso[:10] or None if redact_test else None

    # Strict L1 Train/Test firewall: when holdout test is redacted, read train-split metrics
    # rather than combined `is` metrics whenever train split metrics are present.
    metrics_src = train_obj if (redact_test and isinstance(train_obj.get("sharpe"), (int, float))) else is_d
    sh = metrics_src.get("sharpe")
    fit = metrics_src.get("fitness")
    to = metrics_src.get("turnover") if metrics_src.get("turnover") is not None else is_d.get("turnover")
    mg = metrics_src.get("margin") if metrics_src.get("margin") is not None else is_d.get("margin")
    te_pct = round(100.0 * te_sh / sh, 1) if (te_sh is not None and sh and abs(sh) > 0.1) else None

    ic_d = metrics_src.get("investabilityConstrained")
    if not isinstance(ic_d, dict) and not redact_test:
        ic_d = is_d.get("investabilityConstrained")
    ic_d = ic_d if isinstance(ic_d, dict) else {}
    ic_sh = ic_d.get("sharpe")
    ic_fit = ic_d.get("fitness")
    ic_ret = (
        round(float(ic_sh) / float(sh), 3)
        if (isinstance(ic_sh, (int, float)) and isinstance(sh, (int, float)) and abs(sh) > 0.1)
        else None
    )

    chk_map = {c.get("name"): c for c in checks if isinstance(c, dict) and c.get("name")}
    pyr_chk = chk_map.get("MATCHES_PYRAMID") or {}
    th_mult, _th_names = harvest._extract_theme_pass(chk_map.get("MATCHES_THEMES"))
    s2y = None if redact_test else (chk_map.get("LOW_2Y_SHARPE") or {}).get("value")
    clust_val = (chk_map.get("CLUSTER_TEST") or {}).get("value")
    raw_pyrs = alpha.get("pyramids") if isinstance(alpha.get("pyramids"), list) else []
    first_pyr = raw_pyrs[0].get("name") if (raw_pyrs and isinstance(raw_pyrs[0], dict)) else None

    pnl_series = None
    lc_raw = None
    lc_sum = {}
    need_corr = (
        corr_min_abs_sharpe <= 0.0
        or (sh is not None and abs(sh) >= corr_min_abs_sharpe)
        or (not redact_test and te_sh is not None and abs(te_sh) >= corr_min_abs_sharpe)
    )
    if need_corr:
        try:
            pnl_series, lc_raw = local_corr.fetch_pnl_and_local_corr(
                sess,
                aid,
                region=setg.get("region") or reg,
                research_dir=rdir,
                pnl_dir=rdir / "pnl",
                end_day=train_cutoff,
                max_wait_seconds=20.0,
            )
            lc_sum = local_corr.compact_summary(lc_raw)
        except Exception as exc:
            lc_sum = {"local_corr_err": str(exc)[:120]}

    ba = None
    is_quick = str(setg.get("simulationMode") or "").upper() == "QUICK"
    if not is_quick and not redact_test and len(fails) == 0 and (fit or 0) >= ba_min_f and (sh or 0) >= ba_min_s:
        ba = _fetch_ba(sess, aid)

    lang_norm = "PYTHON" if ml.is_python_language(setg.get("language")) else str(setg.get("language") or "FASTEXPR").upper()
    ops_est = None if ml.is_python_language(setg.get("language")) else expression_lint.estimate_operator_count(expr)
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
        "ops": ops_est,
        "F": round(fit, 2) if fit is not None else None,
        "S": round(sh, 2) if sh is not None else None,
        "TO": round(to * 100.0, 2) if to is not None else None,
        "M": round(mg * 10000.0, 1) if mg is not None else None,
        "ic_S": round(ic_sh, 2) if isinstance(ic_sh, (int, float)) else None,
        "ic_F": round(ic_fit, 2) if isinstance(ic_fit, (int, float)) else None,
        "ic_ret": ic_ret,
        "s2y": round(float(s2y), 2) if isinstance(s2y, (int, float)) else None,
        "clust": round(float(clust_val), 2) if isinstance(clust_val, (int, float)) else None,
        "pyr_mult": pyr_chk.get("multiplier"),
        "pyr_eff": pyr_chk.get("effective"),
        "theme_mult": th_mult,
        "TE": round(te_sh, 2) if te_sh is not None else None,
        "TE_pct": te_pct,
        **({"test_redacted": True} if redact_test else {}),
        "nfail": len(fails),
        "fails": fails,
        **({"info_fails": info_fails} if info_fails else {}),
        **lc_sum,
        "ba": ba,
        "expr": expr,
    }
    try:
        bm = book_marginal.score_postsim_candidate(
            {**rec, "pyramid": first_pyr, "category": alpha.get("category")},
            pnl_series=pnl_series,
            research_dir=rdir,
            end_day=train_cutoff,
        )
        rec["dV_book"] = bm["delta_v_book"]
        rec["dV_tier"] = bm["tier"]
        if bm.get("delta_s_vol") is not None:
            rec["dS_vol"] = bm["delta_s_vol"]
        if bm.get("pyramid_status") and bm["pyramid_status"] != "UNKNOWN":
            rec["pyr_status"] = bm["pyramid_status"]
    except Exception:
        pass
    reg_item = wave_lineage.build_registry_item_from_alpha_payload(
        alpha, label=label, redact_test=redact_test
    )
    if reg_item is not None:
        if has_holdout:
            reg_item["_has_holdout_test"] = True
        dead_feed = False
        if pnl_series:
            train_slice = (
                {d: v for d, v in pnl_series.items() if d < train_cutoff}
                if train_cutoff
                else pnl_series
            )
            rigor = stats.series_rigor_stats(train_slice)
            dead_feed = bool(rigor.get("dead_recent_feed"))
        reg_item["_l2_meta"] = {
            "label": label,
            "alpha_id": aid,
            "expression": expr,
            "settings": dict(setg),
            "ops": ops_est,
            "train_sharpe": sh,
            "train_fitness": fit,
            "train_turnover": to,
            "train_margin": mg,
            "train_start": train_start_iso or None,
            "test_start": test_start_iso or None,
            "local_corr": lc_raw,
            "local_self_max": rec.get("local_self_max"),
            "delta_v_book": rec.get("dV_book"),
            "dead_recent_feed": dead_feed,
        }
    return (sess, rec, reg_item) if return_registry_item else (sess, rec)


def cmd_wave_run(args, _sink):
    """Run a high-throughput homogeneous multi-sim wave with optional one-step offline gate & prior ranking."""
    rdir = Path(research_paths.ensure_dir())
    ignore_beliefs = bool(getattr(args, "ignore_beliefs", False))
    respect_leases = bool(getattr(args, "respect_leases", False))
    lease_owner = getattr(args, "lease_owner", None)
    use_gate = bool(getattr(args, "gate", False) or getattr(args, "top", None) is not None)
    gate_summary = None
    if use_gate:
        from . import presim_gate

        spec_path = research_paths.resolve_request_path(args.spec)
        if not spec_path.exists():
            raise CliError("NOT_FOUND", f"wave spec not found: {spec_path}",
                           "pass a valid JSON spec file containing an `arms` list")
        try:
            raw_doc = json.loads(spec_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise CliError("INVALID_INPUT", f"failed to parse wave spec: {exc}",
                           "ensure the spec is valid UTF-8 JSON") from exc
        max_clones_raw = getattr(args, "max_clones", 3)
        max_clones = 3 if max_clones_raw is None else max(0, int(max_clones_raw))
        max_cold_raw = getattr(args, "max_cold_arms", 4)
        max_cold = 4 if max_cold_raw is None else max(0, int(max_cold_raw))
        gate_rep = presim_gate.gate_and_rank_document(
            raw_doc,
            spec_dir=spec_path.parent,
            research_dir=rdir,
            track=getattr(args, "track", None),
            max_ops=int(getattr(args, "max_ops", 8) if getattr(args, "max_ops", None) is not None else 8),
            require_economic_relation=bool(getattr(args, "require_econ", False)),
            block_lit_pyramids=bool(getattr(args, "block_lit", False)),
            check_beliefs=not ignore_beliefs,
            respect_leases=respect_leases,
            lease_owner=lease_owner,
            top=getattr(args, "top", None),
            max_clones_per_mechanism=max_clones,
            max_cold_dataset_arms=max_cold,
        )
        gate_summary = gate_rep["summary"]
        if not gate_rep["allowed_arms"]:
            return {
                "count": 0,
                "scheduled_arms": 0,
                "skipped_done": 0,
                "gate": gate_summary,
                "gate_rejected": gate_rep["rejected"],
                "lint_rejected": [],
                "results": [],
                "errors": [],
            }
        arms = load_wave_spec(spec_path, document=gate_rep["gated_document"])
    else:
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
        track=getattr(args, "track", None),
        ignore_beliefs=ignore_beliefs,
        respect_leases=respect_leases,
        lease_owner=lease_owner,
        research_dir=rdir,
    )

    if getattr(args, "dry_run", False):
        return {
            "dry_run": True,
            "total_input_arms": gate_summary["input_arms"] if gate_summary else len(arms),
            "scheduled_arms": plan["scheduled_arms"],
            "skipped_done": plan["skipped_done"],
            **({"gate": gate_summary} if gate_summary is not None else {}),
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
            **({"gate": gate_summary} if gate_summary is not None else {}),
            "lint_rejected": plan["lint_rejected"],
            "results": [],
            "errors": [],
        }

    workers = max(1, min(int(getattr(args, "workers", 8) or 8), 16))
    raw_max_glb = getattr(args, "max_glb_concurrent", DEFAULT_MAX_GLB_CONCURRENT)
    max_glb_concurrent = DEFAULT_MAX_GLB_CONCURRENT if raw_max_glb is None else max(0, int(raw_max_glb))
    inspect_workers = 6
    ba_min_f = float(getattr(args, "ba_min_fitness", 1.85) or 1.85)
    ba_min_s = float(getattr(args, "ba_min_sharpe", 2.0) or 2.0)
    raw_corr_min = getattr(args, "corr_min_sharpe", None)
    if raw_corr_min is not None:
        corr_min_abs_sharpe = float(raw_corr_min)
    elif quick_mode:
        corr_min_abs_sharpe = 0.75
    elif plan["scheduled_arms"] > 16 and _is_low_memory_host():
        corr_min_abs_sharpe = 1.0
    else:
        corr_min_abs_sharpe = 0.0
    show_test = bool(getattr(args, "show_test", False))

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

    max_slots = min(BRAIN_TOTAL_SLOTS, max(GLB_SLOT_COST, int(workers or BRAIN_TOTAL_SLOTS)))
    scheduler = _BatchScheduler(
        batches,
        max_glb_concurrent=max_glb_concurrent,
        max_slots=max_slots,
    )
    extract_q: queue.Queue = queue.Queue()
    child_q: queue.Queue = queue.Queue()

    results: list[dict] = []
    registry_items: list[dict] = []
    errors: list[dict] = []
    lock = threading.Lock()
    t_wave_start = time.time()

    def _run_all(base_sess):
        try:
            wave_account = simulation_capabilities.account_provenance(base_sess)
        except Exception:  # noqa: BLE001
            wave_account = {}
        has_wave_fp = isinstance(wave_account, dict) and bool(wave_account.get("fingerprint"))

        def sim_worker(wid: int):
            sess = ml.isolated_session(base_sess)
            try:
                while True:
                    b = scheduler.acquire(timeout=0.5)
                    if b is None:
                        break
                    bid = b["batch_id"]
                    b_arms = b["arms"]
                    b_reg = str(b.get("region") or "")
                    b_cost = simulation_slots.slot_cost(b_reg)
                    poll_wait = DEFAULT_GLB_POLL_MAX_WAIT if b_reg == "GLB" else DEFAULT_POLL_MAX_WAIT
                    slot_rec = None
                    try:
                        t0 = time.time()
                        sess, loc, slot_rec = _submit_batch(
                            sess,
                            bid,
                            [a["payload"] for a in b_arms],
                            account=wave_account,
                            max_slots=max_slots,
                            cost=b_cost,
                            region=b_reg,
                            rdir=rdir,
                            return_slot_record=True,
                        )
                        q_wait = time.time() - t0
                        if not loc:
                            note(f"W{wid} SUBMIT_FAILED {bid} ({len(b_arms)} arms after {q_wait:.0f}s)")
                            with lock:
                                errors.append({"batch_id": bid, "error": "submit_failed"})
                            continue
                        note(f"W{wid} ACCEPTED {bid} ({len(b_arms)} arms, wait={q_wait:.0f}s)")
                        t_run = time.time()
                        try:
                            sess, sdata = _poll_sim(sess, loc, max_wait=poll_wait)
                            st = str(sdata.get("status") or "").upper()
                            dt = time.time() - t_run
                            if st == "TIMEOUT":
                                try:
                                    sess.delete(loc, timeout=10)
                                except Exception:
                                    pass
                                if has_wave_fp:
                                    try:
                                        simulation_slots.cancel_reservation_by_url(wave_account, loc)
                                    except Exception:  # noqa: BLE001
                                        pass
                                slot_rec = None
                        finally:
                            if slot_rec is not None and has_wave_fp:
                                try:
                                    simulation_slots.reconcile_record(slot_rec, wave_account, outcome="terminal")
                                except Exception:  # noqa: BLE001
                                    pass
                                slot_rec = None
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
                        if slot_rec is not None and has_wave_fp:
                            try:
                                simulation_slots.reconcile_record(slot_rec, wave_account, outcome="terminal")
                            except Exception:  # noqa: BLE001
                                pass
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
                        sess, rec, reg_item = _inspect_alpha(
                            sess, aid, lbl, reg, rdir=rdir, ba_min_f=ba_min_f, ba_min_s=ba_min_s,
                            corr_min_abs_sharpe=corr_min_abs_sharpe, show_test=show_test,
                            return_registry_item=True,
                        )
                        if rec:
                            with lock:
                                if ledger_path is not None:
                                    with ledger_path.open("a", encoding="utf-8") as fh:
                                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                results.append(rec)
                                if reg_item is not None:
                                    registry_items.append(reg_item)
                                n_done = len(results)
                            elapsed_m = max((time.time() - t_wave_start) / 60.0, 0.01)
                            lsc = rec.get("local_self_max")
                            lpc = rec.get("local_prod_est")
                            prj = rec.get("local_prod_proj")
                            te_disp = "REDACTED" if rec.get("test_redacted") else rec.get("TE")
                            note(
                                f"[{n_done}/{plan['scheduled_arms']} {n_done/elapsed_m:.1f}/m] "
                                f"{rec['reg']} {rec['id']} ({lbl}) F={rec['F']} S={rec['S']} TO={rec['TO']}% "
                                f"M={rec['M']}bp TE={te_disp} {rec['nfail']}F | "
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

    spec_stem = Path(str(args.spec)).stem if getattr(args, "spec", None) else "wave"
    any_redacted = any(bool(r.get("test_redacted")) for r in results if isinstance(r, dict))
    if show_test:
        viewed_ids = [
            it["alpha_id"] for it in registry_items
            if isinstance(it, dict) and it.get("alpha_id") and it.get("_has_holdout_test")
        ]
        if viewed_ids:
            try:
                research_paths.log_view("wave run --show-test", "validation", viewed_ids, note=spec_stem, research_dir=rdir)
            except Exception:
                pass

    l2_meta_by_label: dict[str, dict] = {}
    for it in registry_items:
        if isinstance(it, dict):
            meta = it.pop("_l2_meta", None)
            if isinstance(meta, dict) and meta.get("label"):
                l2_meta_by_label[str(meta["label"])] = meta

    scheduled_flat = [a for b in batches for a in b.get("arms") or []]
    arm_by_label = {a["label"]: a for a in scheduled_flat if a.get("label")}
    row_by_label = {r.get("tag"): r for r in results if r.get("tag")}
    run_arms = [{"label": a["label"], "expression": a["expression"], "settings": a["settings"]} for a in scheduled_flat]
    run_rows = []
    for a in scheduled_flat:
        r = row_by_label.get(a["label"])
        if r and r.get("id"):
            redacted_row = bool(r.get("test_redacted"))
            row_entry = {
                "label": a["label"],
                "alpha_id": r["id"],
                "status": "COMPLETE",
                "region": r.get("reg"),
                "turnover_pct": r.get("TO"),
                "margin_bps": r.get("M"),
                "nfail": r.get("nfail"),
            }
            if redacted_row:
                row_entry["train_sharpe"] = r.get("S")
                row_entry["train_fitness"] = r.get("F")
            else:
                row_entry["sharpe"] = r.get("S")
                row_entry["fitness"] = r.get("F")
            run_rows.append(row_entry)
    lineage = (
        wave_lineage.record_completed_run(
            track="WAVE",
            name=spec_stem,
            arms=run_arms,
            rows=run_rows,
            registry_items=registry_items,
            batch_label=spec_stem,
            source="wave",
            selection_frozen=bool(show_test or not any_redacted),
            research_dir=rdir,
        )
        if results
        else None
    )

    promote_top = int(getattr(args, "promote_top", 0) or 0)
    l2_promotion = None
    if promote_top > 0 and l2_meta_by_label:
        import fastexpr_ast
        from . import pp_budget

        def _promo_cluster_key(cand_item: dict) -> tuple:
            st = cand_item.get("settings") or {}
            reg_k = str(st.get("region") or "").upper()
            expr_k = str(cand_item.get("expression") or "").strip()
            if not expr_k or ml.is_python_language(st.get("language")):
                return (reg_k, expr_k)
            try:
                prog = fastexpr_ast.parse(expr_k)
                flds = tuple(sorted(
                    f.lower() for f in pp_budget.data_fields(prog)
                    if f.lower() not in pp_budget.GROUPING_FIELDS
                ))
                return (reg_k, flds, fastexpr_ast.skeleton(prog))
            except (fastexpr_ast.ParseError, RecursionError):
                return (reg_k, expr_k)

        min_sh = float(
            getattr(args, "promote_min_sharpe", 1.0)
            if getattr(args, "promote_min_sharpe", None) is not None
            else 1.0
        )
        eligible: list[dict] = []
        for lbl, meta in l2_meta_by_label.items():
            arm_info = arm_by_label.get(lbl) or {}
            if arm_info.get("role") == "diagnostic" or arm_info.get("design") == "control":
                continue
            if meta.get("dead_recent_feed"):
                continue
            tr_sh = meta.get("train_sharpe")
            tr_fit = meta.get("train_fitness")
            lsc = meta.get("local_self_max")
            if not isinstance(tr_sh, (int, float)) or tr_sh < min_sh:
                continue
            if not isinstance(tr_fit, (int, float)) or tr_fit <= 0.0:
                continue
            if isinstance(lsc, (int, float)) and lsc >= 0.70:
                continue
            cand = dict(meta)
            if arm_info.get("idea"):
                cand["idea"] = arm_info["idea"]
            if arm_info.get("mechanism"):
                cand["mechanism"] = arm_info["mechanism"]
            eligible.append(cand)
        eligible.sort(
            key=lambda c: (
                -float(c["delta_v_book"] if isinstance(c.get("delta_v_book"), (int, float)) else c["train_sharpe"]),
                -float(c["train_sharpe"]),
            )
        )
        chosen: list[dict] = []
        seen_promo_clusters: set[tuple] = set()
        for cand in eligible:
            ckey = _promo_cluster_key(cand)
            if ckey in seen_promo_clusters:
                continue
            seen_promo_clusters.add(ckey)
            chosen.append(cand)
            if len(chosen) >= promote_top:
                break
        l2_promotion = daemon.promote_wave_via_daemon(
            rdir,
            {
                "name": spec_stem,
                "track": getattr(args, "track", None) or "REGULAR",
                "wave_run_id": (lineage or {}).get("run_id"),
                "source_spec": str(args.spec) if getattr(args, "spec", None) else None,
                "auto_approve_full": bool(getattr(args, "auto_approve_full", False)),
                "candidates": chosen,
            },
        )

    zero_fail = [r for r in results if r.get("nfail") == 0]
    top_dv = sorted(
        results,
        key=lambda r: (float(r["dV_book"]) if isinstance(r.get("dV_book"), (int, float)) else -999.0),
        reverse=True,
    )[:15]
    err_counts: dict[str, int] = {}
    for err in errors:
        key = str(err.get("error") or err.get("status") or err.get("message") or "unknown")[:80]
        err_counts[key] = err_counts.get(key, 0) + 1
    return {
        "count": len(results),
        "zero_fail_count": len(zero_fail),
        "scheduled_arms": plan["scheduled_arms"],
        "skipped_done": plan["skipped_done"],
        "test_firewall": "open (--show-test logged)" if show_test else "enforced (holdout TE redacted)",
        **({"gate": gate_summary} if gate_summary is not None else {}),
        **({"lineage": lineage} if lineage is not None else {}),
        **({"l2_promotion": l2_promotion} if l2_promotion is not None else {}),
        "top_by_delta_v_book": [
            {
                "id": r.get("id"),
                "tag": r.get("tag"),
                "reg": r.get("reg"),
                "dV_book": r.get("dV_book"),
                "dV_tier": r.get("dV_tier"),
                "dS_vol": r.get("dS_vol"),
                "pyr_status": r.get("pyr_status"),
                "F": r.get("F"),
                "S": r.get("S"),
                "M": r.get("M"),
                "nfail": r.get("nfail"),
            }
            for r in top_dv
        ],
        "lint_rejected": plan["lint_rejected"],
        "lint_warnings": plan["lint_warnings"],
        "error_count": len(errors),
        "error_summary": err_counts,
        "errors": errors,
        "ledger_path": str(ledger_path) if ledger_path else None,
        "results": results,
    }
