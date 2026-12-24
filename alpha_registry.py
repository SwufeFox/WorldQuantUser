"""A durable ledger of alphas worth remembering.

Research findings kept only in a chat window are lost the moment the context is
compacted: the alpha id, the expression that produced it, the settings it was
measured under, and *why it mattered*. This module keeps that in an append-only
JSONL ledger so a later session can reload the state of the research instead of
re-deriving it.

The ledger is deliberately stored **outside the git working tree** (see
``research_paths``): the repository versions the tool, not the research output.
It is still a plain file that can be backed up, moved or diffed on its own.

Design notes:

* **Append-only.** Every write appends one line; :func:`load_entries` collapses
  by key so the newest record wins. History is never rewritten, and a bad write
  cannot destroy earlier work.
* **Keyed by alpha id** when BRAIN assigned one, otherwise by a hash of the
  expression (so rejected-but-informative expressions are also rememberable).
* **Self-describing.** Each entry carries the expression, the full settings, the
  in-sample metrics, the platform checks, the idea it belongs to and the verdict
  plus a short note. That is everything needed to judge it again later without
  re-running anything.
* **JSONL**: one alpha per line, so the file stays greppable and append-only
  edits never rewrite earlier records.
"""

from __future__ import annotations

import datetime
import errno
import hashlib
import json
import math
import re
import os
import sqlite3
from contextlib import ExitStack, contextmanager
from functools import partial

import research_paths
import cache_store
import machine_lib as ml
import simulation_slots
from check_evidence import normalize_checks, platform_check_names, summarize_checks

__all__ = [
    "VERDICTS",
    "QUERY_FIELDS",
    "default_registry_path",
    "expression_hash",
    "same_expression",
    "load_entries",
    "indexed_registry",
    "append_batch",
    "latest_by_alpha_ids",
    "resolve_entry",
    "record_entry",
    "render_markdown",
    "summarize",
]

# ``rejected``  - the alpha underperformed; the expression is dead, the
#                 hypothesis was never properly on trial.
# ``falsified`` - a pre-registered hypothesis was put on trial with controls
#                 and the controls won. This is a *result*, not a failure: it
#                 tells a later round not to re-open the mechanism, and it is
#                 the reason `ledger list` exists. Keep the note specific about
#                 which control killed it.
# ``no_go``     - abandoned before a fair test (data blocked, unusable fields).
VERDICTS = ("candidate", "watch", "rejected", "falsified", "no_go")

# Ledger columns available for filtering and grouping.
QUERY_FIELDS = ("status", "verdict", "family", "region", "universe", "neutralization",
                "delay", "decay", "month")

#: Statuses that mean the platform finished the run and every number is final.
#: ``WARNING`` belongs here: BRAIN uses it when a check warns without failing
#: (``UNITS`` is the usual one), and the metrics are as final as ``COMPLETE``.
#: Treating it as unfinished would misclassify a completed simulation in summaries
#: and in the ledger.
FINISHED_STATUSES = frozenset({"COMPLETE", "WARNING"})

def evidence_role(*evidence):
    """Merge explicit intent conservatively; absent legacy intent stays unspecified."""
    roles = [item.get("role") for item in evidence if isinstance(item, dict)]
    if any(role is not None and role not in ("candidate", "diagnostic") for role in roles):
        raise ValueError("role must be candidate or diagnostic")
    return "diagnostic" if "diagnostic" in roles else "candidate" if "candidate" in roles else None


def require_candidate_eligible(rows, entries=None, registry_path=None):
    """Reject diagnostic evidence, including a stale selection of a known alpha."""
    if entries is None:
        row_ids = [row.get("alpha_id") for row in rows
                   if isinstance(row, dict) and row.get("alpha_id")]
        diagnostic_ids = None
        if not row_ids:
            diagnostic_ids = set()
        else:
            try:
                with indexed_registry(registry_path) as index:
                    if index is not None:
                        diagnostic_ids = index.diagnostic_alpha_ids(row_ids)
            except (sqlite3.Error, OSError):
                diagnostic_ids = None
        if diagnostic_ids is None:
            entries = load_entries(registry_path)
            diagnostic_ids = {entry.get("alpha_id") for entry in entries
                              if evidence_role(entry) == "diagnostic" and entry.get("alpha_id")}
    else:
        diagnostic_ids = {entry.get("alpha_id") for entry in entries
                          if evidence_role(entry) == "diagnostic" and entry.get("alpha_id")}
    for row in rows:
        if evidence_role(row) == "diagnostic" or row.get("alpha_id") in diagnostic_ids:
            raise ValueError("diagnostic evidence cannot be selected, promoted, shelved or submitted: %s"
                             % (row.get("alpha_id") or row.get("label") or "unspecified"))
    return rows

# Second-level grouping: which return source an alpha draws on. ``mechanism``
# is deliberately specific (one label per construction), so counting labels
# overstates diversity when several constructions draw on the same return source.
# ``family`` is the number to quote when the question is "how many independent
# bets do I have".
#
# This is a *declared* field, never inferred. Keyword inference looked
# tempting and is wrong in practice: an alpha built on analyst forward-EPS
# fields is a value bet, not an analyst-revision bet, so guessing from the
# field prefix silently mislabels it.
FAMILIES = (
    "oi",         # overnight vs intraday price formation
    "quality",    # value / profitability / valuation fundamentals
    "leverage",   # balance-sheet leverage, fixed vs operating cost structure
    "risk",       # distress, volatility shape, risk-premium cross-sections
    "option",     # implied volatility level, spread, skew
    "analyst",    # estimate revisions, coverage, dispersion
    "event",      # news, earnings and other dated events
    "reversal",   # short-horizon price reversal
    "momentum",   # price trend continuation
    "attention",  # social volume, short interest, liquidity
    "other",
)

# Metric keys kept from the in-sample block, in reporting order.
_METRIC_KEYS = (
    "sharpe", "fitness", "turnover", "returns", "drawdown", "margin",
    "longCount", "shortCount", "pnl",
)


def default_registry_path():
    """Registry location: ``<research_dir>/alpha-registry.jsonl``."""
    return research_paths.resolve("alpha-registry.jsonl")


def expression_hash(expression, language=None):
    """Stable short hash of Alpha source, used in placeholder keys and lookups.

    Python hashes the source under ``py:`` after normalizing line endings.
    Indentation and whitespace inside strings can change the program, so all
    other text is retained.

    FASTEXPR uses ``expr2:`` for canonical trees and ``text:`` for anything
    that is not FASTEXPR (Python source, diagnostic notes). This collapses extra
    parentheses and comments. Unparseable source hashes as ``text:`` so no entry can
    reintroduce the retired ``expr:`` prefix.
    """
    if ml.is_python_language(language):
        source = ml.normalize_python_source(expression or "")
        return "py:" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    try:
        import fastexpr_ast

        text, prefix = fastexpr_ast.canonical(expression, strict=True), "expr2:"
    except Exception:  # noqa: BLE001 - unparseable input keeps the old rule
        text, prefix = " ".join((expression or "").split()), "text:"
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return prefix + digest[:16]


def entry_language(entry):
    """Language of normalized ledger evidence, including older top-level markers."""
    return ml.alpha_language(entry)


def entry_expression_hash(entry):
    """Get an identity for matching without rewriting historical ledger keys."""
    language = entry_language(entry)
    if ml.is_python_language(language):
        return expression_hash(entry.get("expression"), language)
    return entry.get("expression_hash")


def same_expression(left, right, language=None):
    """Compare FastExpr trees or exact Python source under one known language."""
    if ml.is_python_language(language):
        return ml.normalize_python_source(left or "") == ml.normalize_python_source(right or "")
    import fastexpr_ast

    return fastexpr_ast.canonical(left) == fastexpr_ast.canonical(right)


#: Settings that change what an expression measures. A record without an alpha id
#: used to key on the expression alone, so the same formula run on TOP3000 and
#: TOP500 collapsed into one entry and the second silently overwrote the first.
_FINGERPRINT_KEYS = ("universe", "region", "delay", "decay", "neutralization",
                     "truncation", "testPeriod", "instrumentType")


def settings_fingerprint(settings):
    """Short settings hash for records without a platform Alpha ID.

    Python includes the REGULAR wire settings, including lookback. FASTEXPR
    keeps the historical subset so legacy placeholder keys continue to match.
    """
    if not settings:
        return "nosettings"
    if ml.is_python_language(settings.get("language")):
        wire = ml.regular_wire_settings(settings)
        text = json.dumps(wire, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    parts = []
    for key in _FINGERPRINT_KEYS:
        if key in settings and settings[key] is not None:
            value = settings[key]
            if isinstance(value, float):
                value = round(value, 6)
            parts.append(f"{key}={value}")
    if not parts:
        return "nosettings"
    digest = hashlib.sha256(";".join(parts).encode("utf-8")).hexdigest()
    return digest[:8]


def placeholder_key(expression, settings):
    """Key for a record that has no alpha id yet.

    Combines the expression with the settings fingerprint so two runs of one
    formula under different universes or decays stay distinct.
    """
    return (f"{expression_hash(expression, (settings or {}).get('language'))}"
            f"@{settings_fingerprint(settings)}")


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _pick_metrics(metrics):
    """Keep the numeric metrics we report on, dropping the rest."""
    if not isinstance(metrics, dict):
        return {}
    picked = {}
    for key in _METRIC_KEYS:
        if key in metrics:
            picked[key] = metrics[key]
    return picked


def _normalize_checks(checks):
    """Accept either the platform list or the lib's name->record mapping."""
    return normalize_checks(checks)


def _failing_checks(checks):
    return summarize_checks(checks)["failed"]


# These times describe when this ledger observed evidence, never the original
# simulation date. First observations do not date the current target value: a
# FAIL may precede a later PASS. Use checks_observed_at for the current payload.
EVIDENCE_FIELDS = (
    "first_recorded_at", "first_measurement_observed_at", "measurement_observed_at",
    "first_checks_observed_at", "checks_observed_at", "checks_source", "checks_state",
    "last_check_snapshot",
)


def _evidence_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _evidence_identities(entry):
    request = _evidence_digest({"expression": entry.get("expression"),
                                "settings": entry.get("settings") or {}})
    split = entry.get("out_of_sample")
    metrics = {"metrics": _pick_metrics(entry.get("metrics")),
               "out_of_sample": split if isinstance(split, dict) else {}}
    return request, _evidence_digest(metrics), _evidence_digest(_normalize_checks(entry.get("checks")))


def _observation_time(value):
    """Retain valid event times, including legacy naive times, without inventing one."""
    if not isinstance(value, str):
        return None
    try:
        datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return value


def evidence_state(entry):
    """Compact replay state; the index need not reread previous ledger payloads."""
    request, measurement, checks = _evidence_identities(entry)
    state = {key: entry.get(key) for key in EVIDENCE_FIELDS if key != "last_check_snapshot"}
    state.update(request_identity=request, measurement_identity=measurement, check_identity=checks)
    current = _normalize_checks(entry.get("checks"))
    snapshot = entry.get("last_check_snapshot")
    if current and entry.get("checks_state") != "partial":
        snapshot = {"checks": current, "observed_at": entry.get("checks_observed_at"),
                    "source": entry.get("checks_source"), "request_identity": request,
                    "simulation_mode": (entry.get("settings") or {}).get("simulationMode")}
    state["snapshot"] = snapshot
    return state


def folded_evidence_metadata(entry):
    """Build ``evidence_state`` plus compact post-fold fields for fast indexed reads."""
    state = evidence_state(entry)
    checks = entry.get("checks")
    checks_state = entry.get("checks_state")
    snapshot = entry.get("last_check_snapshot")
    folded = {
        "failing_checks": entry.get("failing_checks", []),
    }
    snap = state.get("snapshot")
    if checks_state == "observed" and isinstance(snap, dict) and snap.get("checks") == checks:
        folded["checks_from_snapshot"] = True
    else:
        folded["checks"] = checks if isinstance(checks, dict) else {}
    if snapshot:
        if snapshot == snap:
            folded["snapshot_as_last"] = True
        else:
            folded["last_check_snapshot"] = snapshot
    if "verdict" in entry:
        folded["verdict"] = entry["verdict"]
    if "verdict_manual" in entry:
        folded["verdict_manual"] = entry["verdict_manual"]
    state["_folded"] = folded
    return state


def apply_folded_evidence(entry, provenance):
    """Overlay precomputed folded evidence onto a raw ledger line without re-hashing."""
    if not isinstance(provenance, dict) or "_folded" not in provenance:
        return fold_evidence(entry, provenance)
    folded = provenance["_folded"]
    out = dict(entry)
    out["evidence_version"] = 1
    for field in (
        "first_recorded_at",
        "first_measurement_observed_at",
        "measurement_observed_at",
        "first_checks_observed_at",
        "checks_observed_at",
        "checks_source",
        "checks_state",
    ):
        out[field] = provenance.get(field)
    if folded.get("checks_from_snapshot"):
        snap = provenance.get("snapshot")
        out["checks"] = snap["checks"] if isinstance(snap, dict) and isinstance(snap.get("checks"), dict) else {}
    else:
        out["checks"] = folded.get("checks", {})
    out["failing_checks"] = folded.get("failing_checks", [])
    if folded.get("snapshot_as_last"):
        out["last_check_snapshot"] = provenance.get("snapshot")
    elif "last_check_snapshot" in folded:
        out["last_check_snapshot"] = folded["last_check_snapshot"]
    else:
        out.pop("last_check_snapshot", None)
    if "verdict_manual" in folded:
        out["verdict_manual"] = folded["verdict_manual"]
    if "verdict" in folded:
        out["verdict"] = folded["verdict"]
    return out


def fold_evidence(entry, previous=None):
    """Fold one event at append and replay boundaries, without rewriting history.

    ``previous`` is evidence_state(), not the previous full payload. Metadata
    events cannot establish a measurement time, even if their copied row has
    metrics. One prior check snapshot survives a missing/partial refresh but is
    never inserted into the current ``checks`` or treated as a current pass.
    """
    entry = dict(entry)
    previous = previous or {}
    # A first event without a saved snapshot has no prior identity to compare.
    same_request = False
    if previous or entry.get("last_check_snapshot") is not None:
        request, measurement, check_identity = _evidence_identities(entry)
        same_request = previous.get("request_identity") == request
    source = entry.get("source")
    metadata_only = str(source or "").startswith(("relabel", "dedupe"))
    stamp = _observation_time(entry.get("recorded_at"))
    # Explicit provenance survives exporting the newest row into a fresh ledger.
    saved = entry if entry.get("evidence_version") == 1 else {}
    entry["evidence_version"] = 1
    entry["first_recorded_at"] = (previous.get("first_recorded_at")
                                  or _observation_time(saved.get("first_recorded_at")) or stamp)
    for field in ("first_measurement_observed_at", "first_checks_observed_at"):
        entry[field] = previous.get(field) or _observation_time(saved.get(field))

    split = entry.get("out_of_sample") or {}
    measured = _pick_metrics(entry.get("metrics"))
    if isinstance(split, dict):
        for period in ("train", "test"):
            measured.update({period + ":" + key: value
                             for key, value in _pick_metrics(split.get(period)).items()})
    has_measurement = any(isinstance(value, (int, float)) and not isinstance(value, bool)
                          and math.isfinite(value) for value in measured.values())
    if has_measurement:
        if (same_request and previous.get("measurement_identity") == measurement
                and (previous.get("measurement_observed_at") is not None or metadata_only)):
            observed = previous.get("measurement_observed_at")
        elif not previous and saved:
            observed = _observation_time(saved.get("measurement_observed_at"))
        else:
            observed = None if metadata_only else stamp
    else:
        observed = None
    entry["measurement_observed_at"] = observed
    entry["first_measurement_observed_at"] = entry["first_measurement_observed_at"] or observed

    snapshot = previous.get("snapshot") if same_request else None
    if not previous and saved:
        snapshot = saved.get("last_check_snapshot")
    if not isinstance(snapshot, dict) or snapshot.get("request_identity") != request:
        snapshot = None
    checks = _normalize_checks(entry.get("checks"))
    entry["checks"] = checks
    if checks:
        entry["failing_checks"] = _failing_checks(checks)
        if (same_request and previous.get("check_identity") == check_identity
                and (previous.get("checks_observed_at") is not None or metadata_only)):
            observed, origin = previous.get("checks_observed_at"), previous.get("checks_source")
        elif not previous and saved:
            observed, origin = _observation_time(saved.get("checks_observed_at")), saved.get("checks_source")
        else:
            observed, origin = (None, None) if metadata_only else (stamp, source)
        partial = bool(snapshot and platform_check_names(snapshot.get("checks"))
                       - platform_check_names(checks))
        entry.update(checks_state="partial" if partial else "observed",
                     checks_observed_at=observed, checks_source=origin)
        entry["first_checks_observed_at"] = entry["first_checks_observed_at"] or observed
        if not partial:
            snapshot = None
    else:
        entry.setdefault("failing_checks", [])
        entry.update(checks_state="stale" if snapshot else "missing",
                     checks_observed_at=None, checks_source=None)
    if snapshot:
        entry["last_check_snapshot"] = snapshot
    else:
        entry.pop("last_check_snapshot", None)
    # ``ledger record`` has always defaulted to watch, so a legacy nondefault
    # verdict on that path was an explicit CLI judgement even before the flag.
    if source == "record" and entry.get("verdict") not in (None, "watch"):
        entry["verdict_manual"] = True
    # Repair only recognizable automatic defaults in legacy views. A manual
    # provisional candidate label is separate from resolved platform evidence.
    if (entry.get("verdict") == "candidate" and not entry.get("verdict_manual")
            and source in {"simulate", "quick-batch", "sync", "submit"}
            and (entry["checks_state"] != "observed" or not summarize_checks(checks)["resolved"])):
        entry["verdict"] = "watch"
    return entry


def build_entry(alpha, idea=None, mechanism=None, verdict="watch", note=None,
                source="manual", extra=None, family=None, batch=None):
    """Build one ledger entry from a normalized alpha fact.

    ``alpha`` is expected to carry ``alpha_id``, ``expression``, ``decay``,
    ``settings``, ``metrics`` and ``checks``. Missing pieces are tolerated, so a
    rejected expression with no alpha id can still be recorded.

    ``family`` groups entries by return source; see ``FAMILIES``. It is
    declared by the caller and never guessed from the expression.
    """
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}, got {verdict!r}")
    if family is not None and family not in FAMILIES:
        raise ValueError(f"family must be one of {', '.join(FAMILIES)}, got {family!r}")
    expression = alpha.get("expression") or ""
    alpha_id = alpha.get("alpha_id")
    metrics = _pick_metrics(alpha.get("metrics"))
    checks = _normalize_checks(alpha.get("checks"))
    settings = alpha.get("settings") or {}
    language = entry_language(alpha)
    if language and not settings.get("language"):
        settings = {**settings, "language": language}
    if alpha.get("decay") is not None and "decay" not in settings:
        settings = dict(settings)
        settings["decay"] = alpha["decay"]

    entry = {
        # A record without an id used to key on the expression alone, so the same
        # formula at a different universe or decay overwrote the earlier one.
        "key": alpha_id or placeholder_key(expression, settings),
        "alpha_id": alpha_id,
        "role": evidence_role(alpha),
        "idea": idea,
        "mechanism": mechanism,
        "family": family,
        "verdict": verdict,
        "note": note,
        "expression": expression,
        "expression_hash": expression_hash(expression, language),
        "settings": settings,
        "settings_fingerprint": settings_fingerprint(settings),
        "metrics": metrics,
        "failing_checks": _failing_checks(checks),
        "checks": checks,
        "status": alpha.get("status"),
        "error": alpha.get("error"),
        "source": source,
        # Which batch produced this row. Without it "where did this number come from"
        # is answered from memory, and memory is exactly what a ledger exists to replace.
        "batch": batch,
        "recorded_at": _now(),
    }
    # Operator count has two incompatible meanings: the platform's operatorCount
    # counts call sites (duplicates included), while a deduplicated set count
    # makes PP eligibility look far better than it is. Record the basis so a
    # filter can tell them apart.
    operator_count = alpha.get("operator_count")
    if isinstance(operator_count, int) and not isinstance(operator_count, bool) and operator_count >= 0:
        entry["operator_count"] = operator_count
        entry["operator_count_basis"] = "platform"
    elif expression:
        # Imported lazily: the help/schema path must not pull the parser in.
        from expression_lint import estimate_operator_count
        estimate = estimate_operator_count(expression)
        if isinstance(estimate, int) and estimate >= 0:
            entry["operator_count"] = estimate
            entry["operator_count_basis"] = "estimate_total"
    if extra:
        entry["extra"] = extra
    # Lineage is recorded, never inferred: an ablation variant knows which
    # composite it came from and by which operation, and a research file knows
    # nothing, so the field stays absent rather than guessed.
    parent = alpha.get("parent")
    if parent:
        entry["parent"] = parent
    operation = alpha.get("op")
    if operation:
        entry["op"] = operation
    legs = alpha.get("legs")
    if legs:
        entry["legs"] = list(legs)
    split = alpha.get("out_of_sample")
    if isinstance(split, dict):
        # BRAIN's own train/test split is the only out-of-sample evidence the
        # API exposes, so keep it next to the full-window metrics.
        entry["out_of_sample"] = split
    return entry


def load_entries(path=None):
    """Load the ledger, newest record per key winning.

    Tolerates a missing file (returns ``[]``) and skips malformed lines,
    including a write interrupted in the middle of a UTF-8 character.
    """
    path = path or default_registry_path()
    by_key = {}
    try:
        with open(path, "rb") as handle:
            for line in handle:
                key, entry = _parse_line(line)
                if entry is None:
                    continue
                previous = by_key.get(key)
                entry = fold_evidence(entry, evidence_state(previous) if previous else None)
                entry["role"] = evidence_role(by_key.get(key), entry)
                by_key[key] = entry
    except FileNotFoundError:
        return []
    return list(by_key.values())


def _parse_line(line):
    try:
        entry = json.loads(line.decode("utf-8").strip())
    except ValueError:
        return None, None
    if not isinstance(entry, dict):
        return None, None
    key = entry.get("key") or entry.get("alpha_id")
    if not key:
        expression = entry.get("expression") or ""
        language = entry_language(entry)
        if ml.is_python_language(language):
            settings = {**(entry.get("settings") or {}), "language": language}
            key = placeholder_key(expression, settings)
        else:
            key = expression_hash(expression, language)
    entry.setdefault("key", key)
    return key, entry


@contextmanager
def indexed_registry(path=None, *, prepare=None):
    """Open an indexed snapshot, yielding None when the local cache is unavailable."""
    from registry_index import index_path, open_index, sqlite3

    path = os.fspath(path or default_registry_path())
    if prepare is None and not os.path.exists(path) and not os.path.exists(index_path(path)):
        yield None
        return
    with ExitStack() as stack, ExitStack() as locked:
        try:
            locked.enter_context(cache_store.file_lock(path + ".lock", timeout=30))
            index = stack.enter_context(open_index(path))
            if index is not None:
                if prepare is not None:
                    prepare(index)
                index.begin_snapshot()
        except (cache_store.CacheError, sqlite3.Error, OSError):
            index = None
        locked.close()
        yield index


#: Fields that change on every append and therefore cannot signal "content changed".
_VOLATILE = frozenset({"recorded_at", "source"})


def _comparable(entry):
    """Everything in an entry except the volatile bookkeeping fields.

    This used to be a hand-maintained whitelist, which failed the same way three
    times: a new field was added, the whitelist was not, and a write whose only
    change was that field got skipped as "unchanged". ``family`` lost nine of
    thirteen classifications that way, and ``duplicate_of`` made every dedupe mark
    a no-op that still reported success.

    Deriving the comparison from the record's own keys removes the class of bug:
    anything stored is compared, so nothing can be silently dropped again.
    """
    comparable = {key: value for key, value in entry.items()
                  if key not in _VOLATILE}
    if "expression" in comparable:
        expression = comparable.get("expression") or ""
        comparable["expression"] = (ml.normalize_python_source(expression)
                                    if ml.is_python_language(entry_language(entry))
                                    else " ".join(expression.split()))
    return comparable


def record_entry(entry, path=None, skip_unchanged=True, allow_metrics_loss=False):
    """Append one entry to the ledger.

    With ``skip_unchanged`` (the default) an entry identical to the newest
    stored record for the same key is not rewritten, which keeps bulk account
    syncs from growing the file on every run. Returns ``(entry, written)``.

    ``allow_metrics_loss`` guards the one mistake this module cannot recover from:
    appending a row for a key whose stored row carried metrics while the new one
    carries none. Because the newest row wins, that silently deletes the metrics from
    every view -- it happened on 2026-11-01 with a misread platform payload, and the
    record looked fine afterwards. Refusing is cheap; the caller who genuinely means
    it can say so.
    """
    with append_batch(path) as (_, append):
        return append(entry, skip_unchanged=skip_unchanged, allow_metrics_loss=allow_metrics_loss)


@contextmanager
def append_batch(path=None):
    """Load the latest rows under the append lock for a batch of local writes.

    Use the yielded index for any merge, and the bound append function for
    writes. Successful rows are individually durable and update the index.
    Collect platform data before entering the batch.
    """
    from registry_index import LedgerRows, open_index

    path = os.fspath(path or default_registry_path())
    with cache_store.file_lock(path + ".lock", timeout=30), ExitStack() as stack:
        index = stack.enter_context(open_index(path))
        existing = LedgerRows(index) if index is not None else {
            item["key"]: item for item in load_entries(path)
        }
        handle = None
        check_tail = True

        def write_line(entry):
            nonlocal handle, check_tail
            data = (json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            if handle is None:
                handle = stack.enter_context(open(path, "a+b", buffering=0))
            if check_tail and handle.seek(0, os.SEEK_END):
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    # Preserve a legacy final record or isolate a torn write.
                    data = b"\n" + data
            check_tail = True
            if handle.write(data) != len(data):
                raise OSError(errno.EIO, "short write to the alpha registry", path)
            os.fsync(handle.fileno())
            check_tail = False

        try:
            yield existing, partial(_append_locked, existing, write_line)
        finally:
            if index is not None and handle is not None:
                index.refresh_after_append()


def _append_locked(existing, write_line, entry, *, skip_unchanged=True, allow_metrics_loss=False):
    entry = dict(entry)
    entry.setdefault("recorded_at", _now())
    key = entry.get("key")
    current = existing.get(key)
    entry = fold_evidence(entry, evidence_state(current) if current else None)
    # Attach the rejection cause while the observed check and metrics are present.
    if entry.get("verdict") == "rejected" and not entry.get("reason_code"):
        try:
            import rejection_reasons

            code, detail = rejection_reasons.classify(entry)
            entry["reason_code"] = code
            entry["reason_detail"] = detail
        except Exception:  # noqa: BLE001 - recording must never fail on this
            pass

    entry["role"] = evidence_role(current, entry)
    if current is not None and not allow_metrics_loss and current.get("metrics") and not entry.get("metrics"):
        raise ValueError(
            f"refusing to record {key!r}: the stored row has metrics and this one "
            "does not, and the newest row wins -- the metrics would disappear "
            "from every view. Fix the payload (BRAIN puts them under 'is'), or "
            "pass allow_metrics_loss=True if the loss is intended.")
    if skip_unchanged and current is not None and _comparable(current) == _comparable(entry):
        return current, False
    write_line(entry)
    existing[key] = entry
    return entry, True


def auto_verdict(record):
    """Classify a simulation record without pretending to be a researcher.

    Only a default, for the two paths that persist results before anyone has written
    a judgement: ``simulate --record`` and the research template. Anything that
    cleared the usual bar is a ``candidate``; anything that failed a platform check
    is ``rejected``; the rest stays ``watch`` until someone decides.

    It lives here rather than in the CLI because the ledger is what it classifies,
    and because the same mapping had been written twice - once for the CLI and once
    by hand in each research script that recorded its own results.
    """
    # WARNING is a finished run: the platform marks a simulation WARNING when a check
    # warns without failing (UNITS is the common one), and every metric is final. It
    # must not fall into the "not finished" branch and be filed as `rejected` merely
    # because a non-failing check emitted a warning.
    if (record.get("status") or "").upper() not in FINISHED_STATUSES | {"UNSUBMITTED", "ACTIVE", "SUBMITTED"}:
        return "watch"
    summary = summarize_checks(record.get("checks"))
    if summary["failed"]:
        return "rejected"
    if not summary["resolved"] or record.get("checks_state") in {"missing", "stale", "partial"}:
        return "watch"
    metrics = record.get("metrics") or {}
    sharpe = metrics.get("sharpe")
    fitness = metrics.get("fitness")
    if isinstance(sharpe, (int, float)) and isinstance(fitness, (int, float)):
        if sharpe >= 1.25 and fitness >= 1.0:
            return "candidate"
    return "watch"


def _inherit_judgement(entry, previous, pinned_verdict=False):
    """Keep human labels when a simulation is re-recorded without them.

    Metrics and checks are measurements and are always replaced. Family,
    mechanism, idea, note and lineage are judgement - ``ledger label`` exists
    precisely so a person can set them - and a re-run that carries no opinion must
    not erase them. Before this, re-simulating an id blanked ``family`` and
    ``mechanism`` and dropped ``parent``/``op``, so the ledger's lineage view lost
    the record while the newest-row-wins rule kept the blank one.
    """
    # `batch` belongs here too: a re-record without a batch name is a refresh of an
    # existing row, not evidence that the row came from nowhere.
    manual_fields = set(previous.get("manual_fields") or [])
    entry["role"] = evidence_role(previous, entry)
    if previous.get("source") == "relabel":
        manual_fields.update(("family", "mechanism", "idea", "note"))
    for field in ("family", "mechanism", "idea", "note", "parent", "op", "legs", "batch", "provenance"):
        if (not entry.get(field) or field in manual_fields) and previous.get(field) is not None:
            entry[field] = previous[field]
    if manual_fields:
        entry["manual_fields"] = sorted(manual_fields)
    # An automatic verdict may not overwrite a verdict a human set; ``relabel``
    # marks those with ``verdict_manual``.
    if (previous.get("verdict_manual") and not pinned_verdict
            and previous.get("verdict")):
        entry["verdict"] = previous["verdict"]
        entry["verdict_manual"] = True
    elif previous.get("verdict_manual"):
        entry["verdict_manual"] = True
    return entry


def terminal_execution_failure(record):
    """Recognize a failed attempt, without mistaking a failed read for its outcome."""
    if record.get("multi_parent_url") and not record.get("multi_parent_terminal"):
        return False
    status = str(record.get("status") or "").upper()
    if status in simulation_slots.TERMINAL_FAILURE_STATUSES:
        return True
    return (status == "FAILED" and not record.get("progress_url")
            and not record.get("metrics_pending"))


def _failure_key(record, settings, batch):
    provenance = record.get("provenance") or {}
    identity = {"request": placeholder_key(record.get("expression") or "", settings),
                "settings": settings,
                "batch": batch, "related_alpha_id": record.get("alpha_id"),
                "candidate_id": record.get("candidate_id"),
                "arm_label": provenance.get("arm_label") or record.get("mechanism"),
                **{key: provenance.get(key) for key in
                   ("run_id", "request_fingerprint")}}
    return "failure:" + hashlib.sha256(json.dumps(identity, sort_keys=True,
        separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()[:24]


def record_simulation(records, settings, idea=None, mechanism=None, family=None,
                       note=None, verdict=None, registry_path=None, source="simulate",
                       batch=None):
    """Record finished evidence and terminal failed attempts; return a summary.

    ``record["mechanism"]`` and ``record["family"]`` win over the run-wide default,
    so a batch spanning several mechanisms still lands labelled per entry. ``verdict``
    pins the verdict for every entry; without it each record is classified by
    :func:`auto_verdict`, which is a default and not a judgement.

    The research template calls this too. Before it existed the template recorded
    nothing, so an experiment copied from it left no trace in the ledger - the file
    every experiment is copied from was the one path that could silently skip the
    durable record.
    """
    summary, _ = _record_simulation(records, settings, idea=idea, mechanism=mechanism, family=family,
        note=note, verdict=verdict, registry_path=registry_path, source=source, batch=batch)
    return summary


def _record_simulation(records, settings, *, idea, mechanism, family, note, verdict,
                       registry_path, source, batch):
    """Shared write path, also returning the stored entries for single-arm callers."""
    path = registry_path or default_registry_path()
    entries = []
    written = 0
    skipped = []
    deferred = []
    with ExitStack() as stack:
        stored = append = None
        for record in records:
            key = record.get("alpha_id")
            status = record.get("status")
            evidence_status = (status or "").upper()
            if record.get("metrics_pending") or record.get("submission_state") == "unknown_submission":
                deferred.append({"alpha_id": key, "label": record.get("mechanism"),
                                 "status": status, "reason": "execution_not_finished"})
                continue
            stalled = evidence_status == "PLATFORM_STALLED" and bool(record.get("platform_stall"))
            failed = stalled or terminal_execution_failure(record)
            record_settings = record.get("settings") or settings
            record_batch = batch or record.get("batch")
            if failed:
                if record.get("decay") is not None:
                    record_settings = {**record_settings, "decay": record["decay"]}
                # A failed attempt has its own identity. Never erase a live alpha's
                # metrics, or create a zero-fitness example from an execution error.
                key = _failure_key(record, record_settings, record_batch)
            elif evidence_status not in FINISHED_STATUSES | {"UNSUBMITTED", "ACTIVE", "SUBMITTED"}:
                deferred.append({"alpha_id": key, "label": record.get("mechanism"),
                                 "status": status, "reason": "execution_not_finished"})
                continue
            has_metrics = any(isinstance(value, (int, float)) and not isinstance(value, bool)
                              and math.isfinite(value) for value in _pick_metrics(record.get("metrics")).values())
            if not failed and (not key or not has_metrics):
                deferred.append({"alpha_id": key, "label": record.get("mechanism"),
                                 "status": status, "reason": "completed_evidence_missing"})
                continue
            if append is None:
                stored, append = stack.enter_context(append_batch(path))
            previous = stored.get(key)
            chosen_verdict = verdict or auto_verdict(record)
            if previous and (previous.get("status") or "").upper() in {"ACTIVE", "SUBMITTED"}:
                # A simulation cannot un-submit a book alpha. BRAIN hands back the
                # existing id when an identical expression is re-run, so a re-run of a
                # book member arrives here looking like an ordinary new record. Preserve
                # its ACTIVE status and existing verdict rather than demoting it.
                if (status or "").upper() != "ACTIVE":
                    status = previous.get("status")
                if not verdict:
                    chosen_verdict = previous.get("verdict") or chosen_verdict
            record_idea = record.get("idea") or idea
            if isinstance(record_idea, str):
                record_idea = record_idea.strip() or None
            entry = build_entry(
                {
                    "alpha_id": None if failed else key,
                    "role": record.get("role"),
                    "expression": record.get("expression"),
                    "decay": record.get("decay"),
                    "settings": record_settings,
                    "language": entry_language(record),
                    "metrics": None if failed else record.get("metrics"),
                    "checks": None if failed else record.get("checks"),
                    "out_of_sample": None if failed else record.get("out_of_sample"),
                    "status": status,
                    "error": record.get("error"),
                },
                idea=record_idea,
                mechanism=record.get("mechanism") or mechanism,
                family=record.get("family") or family,
                verdict=chosen_verdict,
                note=record.get("note") or note,
                source=source,
                batch=record_batch,
            )
            if failed:
                entry.update({"key": key, "execution_outcome": "platform_stalled" if stalled else "failed",
                              "related_alpha_id": record.get("alpha_id")})
                if stalled:
                    entry["platform_stall"] = record["platform_stall"]
                    entry["progress_url"] = record.get("progress_url")
                if record.get("evaluation_status"):
                    entry["evaluation_status"] = record["evaluation_status"]
                if record.get("multi_failure_evidence"):
                    entry["multi_failure_evidence"] = record["multi_failure_evidence"]
            if isinstance(record.get("provenance"), dict):
                entry["provenance"] = dict(record["provenance"])
            if previous:
                entry = _inherit_judgement(entry, previous, pinned_verdict=verdict is not None)
                entry["metrics"] = {**(previous.get("metrics") or {}), **entry["metrics"]}
                old_split = previous.get("out_of_sample") or {}
                new_split = entry.get("out_of_sample") or {}
                if old_split:
                    entry["out_of_sample"] = {**old_split, **new_split}
                    for period in ("train", "test"):
                        if old_split.get(period):
                            entry["out_of_sample"][period] = {**old_split[period],
                                **{key: value for key, value in (new_split.get(period) or {}).items()
                                   if value is not None}}
            if verdict is not None:
                entry["verdict_manual"] = True
            try:
                entry, did_write = append(entry)
            except ValueError as exc:
                # `record_entry` refuses to let a metrics-less row erase a metrics-bearing
                # one, which is right. Abandoning the rest of the batch is not: on
                # 2026-11-13 a grid died after its third arm because that arm (a known
                # expression under a new setting) came back without metrics. Keep the
                # stored row, say which arm was skipped, and finish the run.
                skipped.append({"alpha_id": key, "reason": str(exc)})
                continue
            written += 1 if did_write else 0
            entries.append(entry)
    return {
        "registry": path,
        "recorded": len(entries),
        "recorded_failures": sum(entry.get("execution_outcome") == "failed" for entry in entries),
        "missing_idea_count": sum(not entry.get("idea") for entry in entries),
        "missing_idea_labels": [entry.get("mechanism") or entry["key"]
                                for entry in entries if not entry.get("idea")][:20],
        "appended": written,
        "skipped": skipped,
        "deferred": deferred,
        "deferred_count": len(deferred),
        "skipped_count": len(skipped),
        "unchanged": len(entries) - written,
        "by_verdict": {
            name: sum(1 for entry in entries if entry["verdict"] == name)
            for name in VERDICTS
        },
    }, entries


def normalize_query_filters(*, field=None, mechanism=None, idea=None,
                            expression=None, verdicts=None, min_fitness=None,
                            family=None, min_sharpe=None, regex=False,
                            all_fields=None):
    """Normalize ledger query filters and compile an optional ``--regex`` expression."""
    wanted_fields = [part.strip().lower() for part in (all_fields or "").split(",")
                     if part.strip()]
    pattern = None
    if regex and expression:
        try:
            pattern = re.compile(expression, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"bad --regex: {exc}") from exc
    return {
        "wanted_fields": wanted_fields,
        "pattern": pattern,
        "needle_field": (field or "").lower(),
        "needle_mechanism": (mechanism or "").lower(),
        "needle_idea": (idea or "").lower(),
        "needle_expression": (expression or "").lower(),
        "wanted_verdicts": {str(v).lower() for v in (verdicts or [])},
        "wanted_family": (family or "").lower(),
        "min_fitness": min_fitness,
        "min_sharpe": min_sharpe,
    }


def _metric_number(entry, key):
    value = (entry.get("metrics") or {}).get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


def _fitness_rank_key(entry):
    fitness = _metric_number(entry, "fitness")
    return (fitness is not None, fitness if fitness is not None else float("-inf"))


def _summary_rank_key(entry):
    sharpe = _metric_number(entry, "sharpe")
    fitness = _metric_number(entry, "fitness")
    return (
        sharpe is not None,
        sharpe if sharpe is not None else float("-inf"),
        fitness is not None,
        fitness if fitness is not None else float("-inf"),
    )


def count_list_facets(records):
    """Count verdict, mechanism, and family facets from ``(verdict, mechanism, family)`` tuples."""
    verdict_counts, mechanism_counts, family_counts = {}, {}, {}
    for verdict, mechanism, family in records:
        verdict_key = verdict or "unknown"
        verdict_counts[verdict_key] = verdict_counts.get(verdict_key, 0) + 1
        mechanism_key = mechanism or "unlabelled"
        mechanism_counts[mechanism_key] = mechanism_counts.get(mechanism_key, 0) + 1
        family_key = family or "unclassified"
        family_counts[family_key] = family_counts.get(family_key, 0) + 1
    return verdict_counts, mechanism_counts, family_counts


def build_summary_payload(records, best_rows):
    """Build the canonical summary payload from ``(verdict, idea, family)`` and ``best`` rows."""
    by_verdict = {verdict: 0 for verdict in VERDICTS}
    by_idea = {}
    by_family = {}
    unclassified = 0
    total = 0
    for verdict, idea, family in records:
        total += 1
        verdict_key = verdict or "watch"
        by_verdict[verdict_key] = by_verdict.get(verdict_key, 0) + 1
        idea_key = idea or "unassigned"
        by_idea[idea_key] = by_idea.get(idea_key, 0) + 1
        if family:
            by_family[family] = by_family.get(family, 0) + 1
        else:
            unclassified += 1
    return {
        "total": total,
        "by_verdict": by_verdict,
        "by_idea": dict(sorted(by_idea.items())),
        "by_family": dict(sorted(by_family.items())),
        "family_count": len(by_family),
        "unclassified_family": unclassified,
        "best": [
            {
                "alpha_id": alpha_id,
                "sharpe": sharpe,
                "fitness": fitness,
                "idea": row_idea,
                "verdict": verdict,
            }
            for alpha_id, sharpe, fitness, row_idea, verdict in best_rows
        ],
    }


def build_list_result(matched, *, registry_total, limit=0):
    """Rank matched entries by fitness, slice by ``limit``, and assemble the list result payload."""
    items = list(matched)
    ranked = sorted(items, key=_fitness_rank_key, reverse=True)
    shown = ranked[:limit] if limit else ranked
    verdict_counts, mechanism_counts, family_counts = count_list_facets(
        (entry.get("verdict"), entry.get("mechanism"), entry.get("family"))
        for entry in ranked
    )
    return {
        "registry_entries": registry_total,
        "matched": len(items),
        "shown": len(shown),
        "verdict_counts": verdict_counts,
        "mechanism_counts": mechanism_counts,
        "family_counts": family_counts,
        "summary": summarize(items),
        "already_tested": bool(items),
        "entries": shown,
    }


def find_entries(entries, field=None, mechanism=None, idea=None,
                 expression=None, verdicts=None, min_fitness=None,
                 family=None, min_sharpe=None, regex=False, all_fields=None,
                 *, _filters=None):
    """Filter ledger entries by field usage, mechanism, idea or expression.

    ``field`` is matched as a substring of the recorded expression, which is
    the practical way to answer "has this datafield already been tested?"
    without spending a simulation to find out. Matching is case-insensitive
    and every supplied filter must agree (AND).
    """
    # `all_fields` answers a different question than `field`: not "does this id appear"
    # but "does this expression use both A and B", which is how a leg combination is
    # recognised. `regex` exists because substring matching cannot say "any ts_corr of an
    # absolute series".
    filters = _filters if _filters is not None else normalize_query_filters(
        field=field,
        mechanism=mechanism,
        idea=idea,
        expression=expression,
        verdicts=verdicts,
        min_fitness=min_fitness,
        family=family,
        min_sharpe=min_sharpe,
        regex=regex,
        all_fields=all_fields,
    )
    wanted_fields = filters["wanted_fields"]
    pattern = filters["pattern"]
    needle_field = filters["needle_field"]
    needle_mechanism = filters["needle_mechanism"]
    needle_idea = filters["needle_idea"]
    needle_expression = filters["needle_expression"]
    wanted_verdicts = filters["wanted_verdicts"]
    wanted_family = filters["wanted_family"]
    min_fitness = filters["min_fitness"]
    min_sharpe = filters["min_sharpe"]

    matched = []
    for entry in entries:
        code = (entry.get("expression") or "").lower()
        if needle_field and needle_field not in code:
            continue
        if pattern is not None:
            if not pattern.search(entry.get("expression") or ""):
                continue
        elif needle_expression and needle_expression not in code:
            continue
        if wanted_fields and not all(needle in code for needle in wanted_fields):
            continue
        if needle_mechanism and needle_mechanism not in (
                entry.get("mechanism") or "").lower():
            continue
        if needle_idea and needle_idea not in (entry.get("idea") or "").lower():
            continue
        if wanted_family and (entry.get("family") or "").lower() != wanted_family:
            continue
        if wanted_verdicts and (entry.get("verdict") or "").lower() not in wanted_verdicts:
            continue
        if min_fitness is not None:
            fitness = (entry.get("metrics") or {}).get("fitness")
            if not isinstance(fitness, (int, float)) or fitness < min_fitness:
                continue
        if min_sharpe is not None:
            sharpe = (entry.get("metrics") or {}).get("sharpe")
            if not isinstance(sharpe, (int, float)) or sharpe < min_sharpe:
                continue
        matched.append(entry)
    return matched


def summarize(entries):
    """Aggregate counts and the headline list, for a quick orientation read."""
    items = list(entries)
    ranked = sorted(items, key=_summary_rank_key, reverse=True)
    return build_summary_payload(
        (
            (entry.get("verdict"), entry.get("idea"), entry.get("family"))
            for entry in items
        ),
        (
            (
                entry.get("alpha_id"),
                (entry.get("metrics") or {}).get("sharpe"),
                (entry.get("metrics") or {}).get("fitness"),
                entry.get("idea"),
                entry.get("verdict"),
            )
            for entry in ranked[:10]
        ),
    )


def render_markdown(entries, title="Alpha registry"):
    """Render the ledger as a compact Markdown table for human review."""
    def fmt(value, digits=2):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return f"{value:.{digits}f}"
        return "—" if value is None else str(value)

    lines = ["# " + title, ""]
    if not entries:
        lines.append("_Empty._")
        return "\n".join(lines) + "\n"
    summary = summarize(entries)
    counts = ", ".join(f"{name} {count}"
                       for name, count in summary["by_verdict"].items() if count)
    lines.append(f"{summary['total']} alphas recorded ({counts or 'none'}).")
    lines.append("")
    lines.append("| alpha | role | sharpe | fitness | turnover | idea | verdict | note |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in sorted(
        entries,
        key=lambda item: (item.get("metrics") or {}).get("sharpe") or float("-inf"),
        reverse=True,
    ):
        metrics = entry.get("metrics") or {}
        note = (entry.get("note") or "").replace("|", "/").replace("\n", " ")
        if len(note) > 80:
            note = note[:77] + "..."
        lines.append(
            f"| {entry.get('alpha_id') or '—'} | {entry.get('role') or 'unspecified'} "
            f"| {fmt(metrics.get('sharpe'))} | {fmt(metrics.get('fitness'))} "
            f"| {fmt(metrics.get('turnover'), 3)} | {entry.get('idea') or '—'} "
            f"| {entry.get('verdict') or '—'} | {note or '—'} |"
        )
    return "\n".join(lines) + "\n"


def relabel(entry, family=None, verdict=None, mechanism=None, idea=None,
            note=None):
    """Return a copy of ``entry`` with labels replaced.

    Labels are the part of a record that is judgement rather than measurement.
    Missing family labels make independent mechanisms hard to count. Changing a
    label appends a new record under the same key, so history is preserved and the
    newest record wins.
    """
    updated = dict(entry)
    if family is not None:
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {', '.join(FAMILIES)}, got {family!r}")
        updated["family"] = family
    if verdict is not None:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}, got {verdict!r}")
        updated["verdict"] = verdict
        # A human decision, so a later automatic record must not overwrite it.
        updated["verdict_manual"] = True
    if mechanism is not None:
        updated["mechanism"] = mechanism
    if idea is not None:
        updated["idea"] = idea
    if note is not None:
        updated["note"] = note
    manual_fields = set(updated.get("manual_fields") or [])
    manual_fields.update(key for key, value in {"family": family, "mechanism": mechanism,
                                               "idea": idea, "note": note}.items() if value is not None)
    if manual_fields:
        updated["manual_fields"] = sorted(manual_fields)
    updated["recorded_at"] = _now()
    updated["source"] = "relabel"
    return updated


def derive_legs(expression, language=None):
    """Leg names parsed from an expression, or an empty list.

    Derived on demand rather than migrated into every record: the ledger predates
    the legs column, and a backfill would have to be re-run whenever the parser
    improves. Parsing is cheap and the grammar is the same one the ablation uses.
    """
    if ml.is_python_language(language):
        return []
    try:
        import ablation
        return list(ablation.parse(expression)["used"])
    except Exception:  # noqa: BLE001 - an unparseable expression simply has no legs
        return []


def legs_of(entry):
    """Declared legs, falling back to parsing the recorded expression."""
    legs = entry.get("legs")
    if legs:
        return list(legs)
    return derive_legs(entry.get("expression"), entry_language(entry))


def leg_bodies(entry):
    """``{leg_name: normalized_body}`` for an expression.

    Leg names are positional — ``a`` means whatever the author put there — so a
    name is not an identity. Comparing bodies is what makes "the same leg" mean
    the same sub-expression.
    """
    if ml.is_python_language(entry_language(entry)):
        return {}
    try:
        import ablation
        parsed = ablation.parse(entry.get("expression"))
    except Exception:  # noqa: BLE001 - no legs means no leg-level exposure
        return {}
    return {name: " ".join(body.split())
            for name, body in parsed["legs"].items()}


def match_shared_legs(entries, target_bodies, *, min_shared=1, exclude_key=None):
    """Match entries sharing normalized leg bodies with ``target_bodies`` sorted descending."""
    target_set = set(target_bodies)
    rows = []
    for entry in entries:
        if exclude_key is not None and entry.get("key") == exclude_key:
            continue
        matched = [body for body in leg_bodies(entry).values()
                   if body in target_set]
        if len(matched) >= min_shared:
            rows.append({
                "key": entry.get("key"),
                "alpha_id": entry.get("alpha_id"),
                "verdict": entry.get("verdict"),
                "shared_legs": len(matched),
                "bodies": matched,
            })
    rows.sort(key=lambda row: row["shared_legs"], reverse=True)
    return rows


def shared_legs(entries, reference, min_shared=1):
    """Other entries that stand on the same leg bodies as ``reference``.

    This is the exposure view correlation cannot give: two alphas can have
    uncorrelated PnL and still both stand on the deferred-revenue ratio, in which
    case a judgement about that leg applies to both.
    """
    target = resolve(entries, reference)
    if target is None:
        return []
    return match_shared_legs(
        entries,
        leg_bodies(target).values(),
        min_shared=min_shared,
        exclude_key=target.get("key"),
    )


def leg_index(entries):
    """Map each normalized leg body to the keys that use it."""
    index = {}
    for entry in entries:
        for body in leg_bodies(entry).values():
            index.setdefault(body, []).append(entry.get("key"))
    return {body: sorted(set(keys)) for body, keys in index.items()}


_EXPRESSION_HASH_PREFIXES = ("expr2:", "expr:", "text:", "py:")


def latest_by_alpha_ids(mapping, alpha_ids):
    """Return the latest entry per requested alpha_id using indexed lookup when available."""
    lookup = getattr(mapping, "latest_by_alpha_ids", None)
    if callable(lookup):
        return lookup(alpha_ids)
    wanted = {aid for aid in alpha_ids if isinstance(aid, str) and aid}
    if not wanted:
        return {}
    return {
        row["alpha_id"]: row
        for row in mapping.values()
        if row.get("alpha_id") in wanted
    }


def resolve_entry(mapping, reference):
    """Find one entry by alpha id, ledger key or expression hash using indexed lookup when available."""
    if not reference:
        return None
    lookup = getattr(mapping, "resolve_key_or_alpha_id", None)
    if callable(lookup):
        found = lookup(reference)
        if found is not None:
            return found
        if isinstance(reference, str) and reference.startswith(_EXPRESSION_HASH_PREFIXES):
            return resolve(mapping.values(), reference)
        return None
    return resolve(mapping.values(), reference)


def resolve(entries, reference):
    """Find one entry by alpha id, ledger key or expression hash."""
    if not reference:
        return None
    for entry in entries:
        if reference in (entry.get("alpha_id"), entry.get("key"),
                         entry.get("expression_hash")):
            return entry
        if isinstance(reference, str) and reference.startswith("py:") and reference == entry_expression_hash(entry):
            return entry
    return None


def lineage(entries, reference, max_depth=32):
    """Walk parent edges from ``reference`` upward.

    Returns the chain from the entry itself to the oldest ancestor. A broken or
    missing parent ends the walk instead of looping: the ledger is append-only and
    a record may predate lineage being recorded at all.
    """
    chain = []
    seen = set()
    current = resolve(entries, reference)
    while current is not None and len(chain) < max_depth:
        key = current.get("key") or current.get("alpha_id")
        if key in seen:
            break
        seen.add(key)
        chain.append(current)
        parent = current.get("parent")
        current = resolve(entries, parent) if parent else None
    return chain


def descendants(entries, reference):
    """Every entry that reaches ``reference`` through parent edges."""
    target = resolve(entries, reference)
    if target is None:
        return []
    target_key = target.get("key")
    target_hash = entry_expression_hash(target)
    out = []
    for entry in entries:
        parent = entry.get("parent")
        if parent and parent in (target_key, target_hash, target.get("expression_hash"), target.get("alpha_id")):
            out.append(entry)
    return out


def unlabeled_summary(entries):
    """How much of the ledger still lacks the columns independence is counted on."""
    total = len(entries)
    missing_family = sum(1 for e in entries if not e.get("family"))
    missing_mechanism = sum(1 for e in entries if not e.get("mechanism"))
    return {
        "total": total,
        "missing_family": missing_family,
        "missing_mechanism": missing_mechanism,
        "family_coverage": round(1 - missing_family / total, 3) if total else None,
    }


def mark_duplicate(entry, canonical):
    """Record that this alpha's returns are indistinguishable from another's.

    Two ids can carry the same PnL: submitting the same expression twice yields a
    new id, and an algebraically zero term added to force a fresh simulation does
    the same. Those are not two findings, and leaving them uncounted inflates totals.
    The mark is a field rather than a verdict: being a duplicate says nothing about
    whether the alpha is any good.
    """
    updated = dict(entry)
    updated["duplicate_of"] = canonical
    updated["recorded_at"] = _now()
    updated["source"] = "dedupe"
    return updated
