#!/usr/bin/env python3
"""Offline field-family × skeleton prior and cached-PnL batch screening."""

from collections import defaultdict
from contextlib import closing, contextmanager
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3

import alpha_registry
import cache_store
from cli_contract import EXIT_CODES, OfflineArgumentParser, run_offline
import correlation
import machine_lib
from mechanism_identity import prior_shape
import pnl_store
import research_paths


MIN_ARMS = 10
MIN_SHARPE = 1.58
MIN_COVERAGE = 0.90
CORRELATION_LIMIT = 0.70
PNL_START, PNL_END = "2014-01-01", "2024-01-01"  # exclusive end, prototype window

_SCHEMA_VERSION = 1
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS snapshot (id INTEGER PRIMARY KEY CHECK (id = 1), cursor TEXT)",
    """CREATE TABLE arms (
    alpha_id TEXT PRIMARY KEY, recorded_at TEXT NOT NULL, batch TEXT NOT NULL,
    skeleton TEXT NOT NULL, families TEXT NOT NULL, field_count INTEGER NOT NULL,
    request_key TEXT, has_checks INTEGER NOT NULL,
    no_fail INTEGER NOT NULL, promising INTEGER NOT NULL, ladder TEXT, low_2y TEXT, self_corr TEXT
    )""",
    "CREATE INDEX prior_request ON arms(request_key, recorded_at, alpha_id)",
    "CREATE TABLE IF NOT EXISTS ladder_passes (alpha_id TEXT PRIMARY KEY, recorded_at TEXT NOT NULL)",
)



def _prior_keys(skeleton, families):
    return [f"{family}|{skeleton}" for family in families]


@lru_cache(maxsize=8192)
def _expression_id(expression, language):
    return alpha_registry.expression_hash(expression, language)


def _request_key(expression, settings):
    # A missing scope is insufficient evidence to attach historical returns.
    normalized = machine_lib.normalize_setting_keys(settings)
    if not all(normalized.get(k) is not None for k in ("region", "universe", "delay")):
        return None
    supplied = {k: v for k, v in normalized.items() if k not in {"startDate", "endDate"}}
    resolved = machine_lib.resolve_settings(supplied)
    wire = machine_lib.regular_wire_settings(resolved)
    return json.dumps([_expression_id(expression, resolved["language"]), wire], sort_keys=True)


def _checkpoint_digest(handle, offset):
    start = max(0, offset - 4096)
    handle.seek(start)
    return hashlib.sha256(handle.read(offset - start)).hexdigest()


def _index_ledger(db, path, rebuild):
    with path.open("rb") as ledger, db:
        db.execute("BEGIN")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            # Existing unversioned summaries only retained one family per arm.
            db.execute("DROP TABLE IF EXISTS arms")
            for statement in _SCHEMA:
                db.execute(statement)
            db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            rebuild = True
        elif version != _SCHEMA_VERSION:
            raise ValueError(f"unsupported prior state schema {version}")
        saved = db.execute("SELECT cursor FROM snapshot WHERE id = 1").fetchone()
        stat = os.fstat(ledger.fileno())
        source = [str(path), stat.st_dev, stat.st_ino]
        cursor = {} if rebuild or not saved else json.loads(saved[0])
        offset = cursor.get("offset", 0)
        if cursor and (cursor["source"] != source or offset > stat.st_size
                       or cursor["boundary"] != _checkpoint_digest(ledger, offset)):
            raise ValueError("ledger was replaced or truncated; rerun migrate --rebuild")
        if not cursor:
            db.execute("DELETE FROM arms")
            db.execute("DELETE FROM ladder_passes")
            cursor = {"source": source, "rows": 0, "invalid_rows": 0, "rows_without_alpha": 0,
                      "last_recorded_at": ""}
        previous_rows = cursor["rows"]
        ledger.seek(offset)
        while offset < stat.st_size:
            line = ledger.readline(stat.st_size - offset)
            if not line.endswith(b"\n"):
                break  # An append in progress is picked up by the next migrate.
            offset += len(line)
            cursor["rows"] += 1
            try:
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    raise ValueError("expected a ledger object")
            except (ValueError, UnicodeError):
                cursor["invalid_rows"] += 1
                continue

            stamp = str(entry.get("recorded_at") or "")
            cursor["last_recorded_at"] = max(cursor["last_recorded_at"], stamp)
            alpha_id = entry.get("alpha_id")
            if not isinstance(alpha_id, str) or not alpha_id:
                cursor["rows_without_alpha"] += 1
                continue
            checks = entry.get("checks") or {}
            checks = checks if isinstance(checks, dict) else {}
            states = {k: v["result"] for k, v in checks.items()
                      if isinstance(v, dict) and isinstance(v.get("result"), str)}
            if states.get("IS_LADDER_SHARPE") == "PASS":
                db.execute("""INSERT INTO ladder_passes VALUES (?, ?) ON CONFLICT(alpha_id)
                    DO UPDATE SET recorded_at = max(ladder_passes.recorded_at, excluded.recorded_at)""",
                           (alpha_id, stamp))
            prev = db.execute("SELECT recorded_at FROM arms WHERE alpha_id = ?", (alpha_id,)).fetchone()
            if prev and prev[0] >= stamp:
                continue
            no_fail = bool(checks) and "FAIL" not in states.values()
            metrics = entry.get("metrics")
            sharpe = metrics.get("sharpe") if isinstance(metrics, dict) else None
            promising = no_fail and type(sharpe) in (int, float) and math.isfinite(sharpe) and sharpe >= MIN_SHARPE
            expression = entry["expression"] if isinstance(entry.get("expression"), str) else ""
            batch = entry.get("batch")
            batch = batch if isinstance(batch, str) and batch else "?"
            try:
                request = _request_key(expression, entry.get("settings") or {}) if expression else None
            except (TypeError, ValueError):
                request = None
            skeleton, families, field_count = prior_shape(expression[:4000])
            db.execute("INSERT OR REPLACE INTO arms VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (alpha_id, stamp, batch, skeleton, json.dumps(families), field_count,
                        request, bool(checks), no_fail, promising, states.get("IS_LADDER_SHARPE"),
                        states.get("LOW_2Y_SHARPE"), states.get("SELF_CORRELATION")))
        cursor.update(offset=offset, boundary=_checkpoint_digest(ledger, offset))
        db.execute("INSERT OR REPLACE INTO snapshot VALUES (1, ?)", (json.dumps(cursor),))
    return cursor, cursor["rows"] - previous_rows


def _prior_blocks(row):
    return bool(row and row["arms"] >= MIN_ARMS and row["promising"] == 0)


def _history(db):
    priors = {}
    single_family = defaultdict(lambda: {"arms": 0, "promising": 0})
    before = dict.fromkeys(("would_skip", "promising_skipped", "family_memberships", "fully_covered_arms"), 0)
    after = dict.fromkeys(("family_memberships", "fully_covered_arms"), 0)
    batches = defaultdict(lambda: {"arms": 0, "would_skip": 0, "promising_skipped": 0})
    months = defaultdict(lambda: {"arms": 0, "would_skip": 0, "promising": 0, "promising_skipped": 0})
    funnel = dict.fromkeys(("unique_arms", "with_checks", "no_fail", "promising", "ladder_recorded",
                            "ladder_pass", "low_2y_recorded", "self_corr_recorded", "multi_field_arms"), 0)
    query = "SELECT * FROM arms ORDER BY recorded_at, alpha_id"
    for arm in db.execute(query):
        stamp, promising = arm["recorded_at"], arm["promising"]
        keys = _prior_keys(arm["skeleton"], json.loads(arm["families"]))
        skip = any(_prior_blocks(priors.get(key)) for key in keys)
        baseline = single_family[keys[0]]
        baseline_skip = _prior_blocks(baseline)
        before["would_skip"] += baseline_skip
        before["promising_skipped"] += baseline_skip and promising
        baseline["arms"] += 1
        baseline["promising"] += promising
        if arm["field_count"] > 1:
            funnel["multi_field_arms"] += 1
            before["family_memberships"] += 1
            before["fully_covered_arms"] += len(keys) == 1
            after["family_memberships"] += len(keys)
            after["fully_covered_arms"] += 1
        batch, month = batches[arm["batch"]], months[stamp[:7]]
        for counts in (batch, month):
            counts["arms"] += 1
            counts["would_skip"] += skip
            counts["promising_skipped"] += skip and promising
        month["promising"] += promising
        ladder_pass = arm["ladder"] == "PASS"
        for key in keys:
            prior = priors.setdefault(key, {"arms": 0, "promising": 0, "ladder_pass": 0,
                                            "first_seen": stamp, "last_seen": stamp, "sample_alpha": arm["alpha_id"]})
            prior["arms"] += 1
            prior["promising"] += promising
            prior["ladder_pass"] += ladder_pass
            prior["last_seen"] = stamp
        for column, value in (("unique_arms", 1), ("with_checks", arm["has_checks"]),
                              ("no_fail", arm["no_fail"]), ("promising", promising),
                              ("ladder_recorded", bool(arm["ladder"])), ("ladder_pass", ladder_pass),
                              ("low_2y_recorded", bool(arm["low_2y"])),
                              ("self_corr_recorded", bool(arm["self_corr"]))):
            funnel[column] += value
    ordered = sorted(batches.items(), key=lambda pair: (-pair[1]["would_skip"], pair[0]))
    before["groups"] = len(single_family)
    # Track the family that exposed the undercount in the original migration.
    for counts, rows in ((before, single_family), (after, priors)):
        counts["fnd72_arms"] = sum(row["arms"] for key, row in rows.items() if key.startswith("fnd72|"))
    return dict(sorted(priors.items())), dict(ordered), dict(sorted(months.items())), funnel, before, after


_UNSET = object()


def _import_numpy():
    try:
        import numpy as np
        return np
    except ImportError:
        return None


class _UnitPanel:
    """Dynamic unit-row reference panel with NumPy BLAS and stdlib sumprod backends."""

    __slots__ = ("_width", "_np", "_initial_capacity", "_names", "_masks", "_index", "_matrix", "_count", "_vectors")

    def __init__(self, width, *, np=_UNSET, initial_capacity=16):
        self._width = width
        self._np = _import_numpy() if np is _UNSET else np
        self._initial_capacity = max(16, initial_capacity)
        self._names = []
        self._masks = []
        self._index = {}
        self._matrix = None
        self._count = 0
        self._vectors = []

    def __len__(self):
        return self._count

    def add(self, name, vector, mask):
        idx = self._count
        self._names.append(name)
        self._masks.append(mask)
        self._index.setdefault(name, idx)
        if self._np is not None:
            if self._matrix is None:
                self._matrix = self._np.empty((self._initial_capacity, self._width), dtype=self._np.float64)
            elif idx >= self._matrix.shape[0]:
                grown = self._np.empty((self._matrix.shape[0] * 2, self._width), dtype=self._np.float64)
                grown[:idx] = self._matrix[:idx]
                self._matrix = grown
            self._matrix[idx] = vector
        else:
            self._vectors.append(vector)
        self._count = idx + 1

    def closest(self, vector, present, *, exclude=None):
        count = self._count
        if count == 0:
            return None
        skip_idx = self._index.get(exclude) if exclude is not None else None
        if count == 1 and skip_idx == 0:
            return None
        if self._np is not None:
            scores = self._matrix[:count] @ vector
            abs_scores = self._np.abs(scores)
            abs_scores[abs_scores >= 1.0 - 1e-15] = 1.0
            if skip_idx is not None:
                abs_scores[skip_idx] = -1.0
            best_idx = int(self._np.argmax(abs_scores))
            r = min(1.0, max(-1.0, correlation._bounded(float(scores[best_idx]))))
            return self._names[best_idx], r, (present & self._masks[best_idx]).bit_count()
        sumprod = math.sumprod
        best_idx = -1
        best_raw = 0.0
        best_abs = -1.0
        bound = 1.0 - 1e-15
        for idx, candidate in enumerate(self._vectors):
            if idx == skip_idx:
                continue
            raw = sumprod(vector, candidate)
            ar = abs(raw)
            if ar >= bound:
                ar = 1.0
            if ar > best_abs:
                best_idx = idx
                best_raw = raw
                best_abs = ar
        if best_idx < 0:
            return None
        r = min(1.0, max(-1.0, correlation._bounded(best_raw)))
        return self._names[best_idx], r, (present & self._masks[best_idx]).bit_count()


def _vectors(series, days, *, np=_UNSET):
    """Replicate the prototype's centred, zero-filled dot product with real coverage counts."""
    np_mod = _import_numpy() if np is _UNSET else np
    width = len(days)
    indices = {day: i for i, day in enumerate(days)}
    minimum = max(2, math.ceil(width * MIN_COVERAGE))
    full_mask = (1 << width) - 1
    for alpha_id, values in series.items():
        selected = sorted((indices[d], v) for d, v in values.items() if d in indices)
        if len(selected) < minimum:
            yield alpha_id, (None, None, len(selected))
            continue
        positions, vals = zip(*selected)
        centered = correlation.center_for_pearson(vals, min_points=2) if min(vals) != max(vals) else None
        if centered is None or not math.isfinite(centered[1]) or centered[1] <= 0.0:
            yield alpha_id, (None, None, len(selected))
            continue
        centered_vals, norm = centered
        if len(positions) == width:
            mask = full_mask
            if np_mod is not None:
                vector = np_mod.asarray(centered_vals, dtype=np_mod.float64)
                vector /= norm
            else:
                vector = [value / norm for value in centered_vals]
        else:
            mask = 0
            if np_mod is not None:
                vector = np_mod.zeros(width, dtype=np_mod.float64)
                unit = np_mod.asarray(centered_vals, dtype=np_mod.float64)
                unit /= norm
                vector[list(positions)] = unit
                for pos in positions:
                    mask |= 1 << pos
            else:
                vector = [0.0] * width
                for pos, value in zip(positions, centered_vals):
                    vector[pos] = value / norm
                    mask |= 1 << pos
        yield alpha_id, (vector, mask, len(selected))


def _dedup(root, ids):
    series = pnl_store.read_parquet_series_map(root / "pnl", ids, start_day=PNL_START, end_day=PNL_END)
    days = sorted({day for pnl in series.values() for day in pnl})
    np_mod = _import_numpy()
    vectors = dict(_vectors(series, days, np=np_mod))
    heads = _UnitPanel(len(days), np=np_mod)
    rows = []
    for alpha_id in ids:
        vector, present, points = vectors.get(alpha_id, (None, None, 0))
        if vector is None:
            rows.append({"alpha_id": alpha_id, "cluster_head": None, "r": None,
                         "n_days": points, "reason": "pnl_missing"})
            continue
        hit = heads.closest(vector, present)
        if hit is None or abs(hit[1]) < CORRELATION_LIMIT:
            heads.add(alpha_id, vector, present)
            hit = (alpha_id, 1.0, points)
        head, r, overlap = hit
        rows.append({"alpha_id": alpha_id, "cluster_head": head, "r": r, "n_days": overlap})
    return rows, days


def _percent(numerator, denominator):
    return 100 * numerator / denominator if denominator else 0.0


def _markdown(summary):
    f, p, d = (summary[k] for k in ("funnel", "prior", "dedup"))
    before, after = (summary["prior_comparison"][k] for k in ("first_family", "all_families"))
    family_total, multi_arms = after["family_memberships"], f["multi_field_arms"]
    coverage_gain = _percent(family_total - before["family_memberships"], family_total)
    dec = summary["monthly"].get("2026-12", {})
    rows_delta = summary["ledger"]["rows"] - 80_831
    arms_delta = f["unique_arms"] - 52_114
    lines = ["# 先验闸与 PnL 去重迁移", "",
             f"台账快照 {summary['ledger']['rows']:,} 行，水位 `{summary['ledger']['last_recorded_at']}`。"
             f"无 alpha ID {summary['ledger']['rows_without_alpha']:,} 行，无效 JSON {summary['ledger']['invalid_rows']:,} 行。", "",
             "| 指标 | 原型 | 本次 |", "|---|---:|---:|",
             f"| 去重臂总数 | 52,114 | {f['unique_arms']:,} |",
             f"| Promising | 5,322（10.21%） | {f['promising']:,}（{_percent(f['promising'], f['unique_arms']):.2f}%） |",
             f"| IS 阶梯 PASS | 4,731（9.07%） | {d['ladder_pass']:,}（{_percent(d['ladder_pass'], f['unique_arms']):.2f}%） |",
             f"| 族 × 骨架跳过率 | 25.8% | {p['skip_pct']:.3f}% |",
             f"| Promising 误杀率 | 0.13% | {p['loss_pct']:.3f}%（{p['promising_skipped']:,} 条） |",
             f"| 12 月 Promising 误杀 | 3 / 37 | {dec.get('promising_skipped', 0)} / {dec.get('promising', 0)} |",
             f"| 可测阶梯通过臂 | 289 | {d['usable']:,} |",
             f"| 时间序新赌注 | 36 | {d['clusters']:,} |",
             f"| 重复臂 | 253（87.5%） | {d['duplicates']:,}（{d['duplicate_pct']:.2f}%） |", "",
             f"按批聚合后，{p['affected_batches']:,} / {p['batches']:,} 个已知批次命中，"
             f"其中 {p['fully_skipped_batches']:,} 个整批命中。详见 `would-skip-batches.json`。"
             f"无批名归入 `?`，未计入批次数。", "",
             "## 同一快照前后对照", "",
             "| 指标 | 首个字段的族 | 全部字段族 |", "|---|---:|---:|",
             f"| 族 × 骨架组数 | {before['groups']:,} | {after['groups']:,} |",
             f"| 跳过率 | {before['skip_pct']:.3f}%（{before['would_skip']:,} 臂） | "
             f"{after['skip_pct']:.3f}%（{after['would_skip']:,} 臂） |",
             f"| Promising 误杀 | {before['promising_skipped']:,} | {after['promising_skipped']:,} |",
             f"| 多字段臂的族归属覆盖 | {before['family_memberships']:,} / {family_total:,} | "
             f"{after['family_memberships']:,} / {family_total:,} |",
             f"| 所有族都登记的多字段臂 | {before['fully_covered_arms']:,} / {multi_arms:,} | "
             f"{after['fully_covered_arms']:,} / {multi_arms:,} |",
             f"| `fnd72` 归属臂数 | {before['fnd72_arms']:,} | {after['fnd72_arms']:,} |", "",
             f"覆盖率以每条多字段臂应登记的不同族数为分母，提升 {coverage_gain:.2f} 个百分点。", "",
             "## 口径与差异", "",
             f"- 相对原型快照，台账行数变化 {rows_delta:+,}，去重臂变化 {arms_delta:+,}。"
             f"12 月的去重臂为 {dec.get('arms', 0):,}，原型为 7,605。实际跳过率保留三位小数，原型仅显示一位。",
             f"- 先验取每个 alpha ID 的最新记录（同时间戳保留首行），按 `(recorded_at, alpha_id)` 顺序先裁决再更新。"
             f"Promising 用台账 `metrics.sharpe` ≥ {MIN_SHARPE}、有 checks 且零 `FAIL`。"
             "历史结果在裁决后仍进入重放状态。批次清单聚合逐臂重放，同批记录可能先后完成，台账没有真实批前快照。",
             "- 字段族仍用原型词法识别后的下划线前缀。每条臂给涉及的每个族登记一次。"
             "任一历史族 × 骨架有至少 10 条且零 promising 就拦，重放每臂只计一次跳过或误杀。"
             "骨架保留分组轴并替换字段和数字，跨 scope 共用先验。局部变量和原型词表未覆盖的算子可能影响归类。",
             f"- 先验漏斗仅按最新记录数出 {f['ladder_pass']:,} 条 IS 阶梯 PASS。"
             f"去重沿用原型 `followups.py`，每个 ID 取最后一个 PASS 快照，得到 {d['ladder_pass']:,} 条。"
             "两处均独立读取 `IS_LADDER_SHARPE`。",
             f"- PnL 使用本地已提交 Parquet 代次，日期为 {PNL_START} 至 2023-12-31。"
             f"覆盖率按可用序列的 {d['reference_days']:,} 个真实日期算，阈值 {MIN_COVERAGE:.0%}。"
             f"{d['pnl_missing']:,} 条缺失、覆盖不足或方差为零的序列标为 `pnl_missing`。"
             f"相关沿用原型的各自中心化、空日填零后点积，按 |r| ≥ {CORRELATION_LIMIT} 指向最相关的先前簇头。"
             "`n_days` 记录实际共同观测数。",
             "- 增量只读水位后的已追加完整行。同行时间戳或迟到记录按原时间入序，重放派生统计以保持全量和增量一致。"]
    return "\n".join(lines) + "\n"


def _migrate(root, derived, db, rebuild):
    cursor, processed = _index_ledger(db, root / "alpha-registry.jsonl", rebuild)
    priors, batches, months, funnel, before, after = _history(db)
    alpha_ids = [row[0] for row in db.execute("SELECT alpha_id FROM ladder_passes ORDER BY recorded_at, alpha_id")]
    dedup, days = _dedup(root, alpha_ids)
    clusters = sum(row["cluster_head"] == row["alpha_id"] for row in dedup)
    missing = sum(row["cluster_head"] is None for row in dedup)
    measured = len(dedup) - missing
    skipped = sum(row["would_skip"] for row in batches.values())
    lost = sum(row["promising_skipped"] for row in batches.values())
    before["skip_pct"] = _percent(before["would_skip"], funnel["unique_arms"])
    after.update(groups=len(priors), would_skip=skipped, promising_skipped=lost,
                 skip_pct=_percent(skipped, funnel["unique_arms"]))
    named_batches = [row for batch, row in batches.items() if batch != "?"]
    summary = {
        "ledger": {k: cursor[k] for k in ("rows", "last_recorded_at", "invalid_rows", "rows_without_alpha")},
        "funnel": funnel,
        "prior": {"groups": len(priors), "would_skip": skipped, "promising_skipped": lost,
                  "skip_pct": _percent(skipped, funnel["unique_arms"]), "loss_pct": _percent(lost, funnel["promising"]),
                  "batches": len(named_batches), "affected_batches": sum(r["would_skip"] > 0 for r in named_batches),
                  "fully_skipped_batches": sum(r["arms"] == r["would_skip"] for r in named_batches)},
        "prior_comparison": {"first_family": before, "all_families": after},
        "dedup": {"ladder_pass": len(dedup), "usable": measured, "clusters": clusters,
                  "duplicates": measured - clusters, "duplicate_pct": _percent(measured - clusters, measured),
                  "pnl_missing": missing, "reference_days": len(days)},
        "monthly": months,
    }
    cache_store.write_json_atomic(derived / "prior_table.json", priors)
    cache_store.write_text_atomic(derived / "dedup_index.jsonl", "".join(json.dumps(r) + "\n" for r in dedup))
    cache_store.write_json_atomic(derived / "would-skip-batches.json", batches, indent=2)
    cache_store.write_json_atomic(derived / "prior-report.json", summary, indent=2)
    cache_store.write_text_atomic(derived / "migration-report.md", _markdown(summary))
    cache_store.write_json_atomic(derived / "pnl-calendar.json", days)
    return {**summary, "ledger_rows_read": processed}


def _load(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _check(root, derived, db, batch):
    if not isinstance(batch, list):
        raise ValueError("batch must be an array of {label, expr, settings} objects")
    priors = _load(derived / "prior_table.json")
    days = _load(derived / "pnl-calendar.json")
    with (derived / "dedup_index.jsonl").open(encoding="utf-8") as handle:
        heads = [r["alpha_id"] for line in handle if (r := json.loads(line))["cluster_head"] == r["alpha_id"]]
    pending = []
    for arm in batch:
        if (not isinstance(arm, dict) or not isinstance(arm.get("label"), str) or not arm["label"].strip()
                or not isinstance(arm.get("expr"), str) or not arm["expr"].strip()
                or not isinstance(arm.get("settings"), dict)):
            raise ValueError("each arm needs a nonempty label and expr, and a settings object")
        skeleton, families, _ = prior_shape(arm["expr"][:4000])
        keys = _prior_keys(skeleton, families)
        hits = {key: priors[key] for key in keys if _prior_blocks(priors.get(key))}
        row = {"label": arm["label"], "prior": {"hit": bool(hits), "keys": keys}}
        if hits:
            row["prior"]["matches"] = hits
            row.update(decision="skip", reason="prior_zero_promising", dedup={"state": "not_evaluated"})
            pending.append((row, []))
            continue
        request = _request_key(arm["expr"], arm["settings"])
        matches = [r[0] for r in db.execute("""SELECT alpha_id FROM arms WHERE request_key = ?
            ORDER BY recorded_at DESC, alpha_id""", (request,))]
        row.update(decision="allow", reason="no_prior_hit", dedup={"state": "pnl_missing"})
        pending.append((row, matches))
    candidates = [alpha for _, matches in pending for alpha in matches]
    if not candidates:
        return {"arms": [row for row, _ in pending]}
    ids = list(dict.fromkeys(heads + candidates))
    series = pnl_store.read_parquet_series_map(root / "pnl", ids, start_day=PNL_START, end_day=PNL_END)
    np_mod = _import_numpy()
    vectors = dict(_vectors(series, days, np=np_mod))
    ref_panel = _UnitPanel(len(days), np=np_mod, initial_capacity=len(heads))
    seen_refs = set()
    for alpha in heads:
        if alpha in seen_refs:
            continue
        entry = vectors.get(alpha)
        if entry is not None and entry[0] is not None:
            seen_refs.add(alpha)
            ref_panel.add(alpha, entry[0], entry[1])
    earlier_panel = _UnitPanel(len(days), np=np_mod)
    for row, matches in pending:
        if row["decision"] == "skip":
            continue
        eligible = [a for a in matches if a in vectors and vectors[a][0] is not None]
        if not eligible:
            continue
        alpha = eligible[0]
        vector, present, points = vectors[alpha]
        hit = ref_panel.closest(vector, present, exclude=alpha)
        earlier_hit = earlier_panel.closest(vector, present)
        from_earlier = False
        if earlier_hit is not None and (hit is None or abs(earlier_hit[1]) > abs(hit[1])):
            hit = earlier_hit
            from_earlier = True
        dedup = row["dedup"]
        dedup.update(state="no_correlated_peer", pnl_alpha_id=alpha, pnl_days=points)
        if hit:
            counterpart, r, n_days = hit
            nearest = dedup["nearest"] = {"r": r, "n_days": n_days}
            if from_earlier:
                nearest["label"] = counterpart
            else:
                nearest["alpha_id"] = counterpart
            if abs(r) >= CORRELATION_LIMIT:
                row.update(decision="skip", reason="pnl_duplicate")
                dedup["state"] = "duplicate"
        if row["decision"] == "allow":
            earlier_panel.add(row["label"], vector, present)
    return {"arms": [row for row, _ in pending]}


@contextmanager
def _read_derived(root, command):
    derived = root / "derived"
    state = derived / "prior-state.sqlite3"
    required = {"check": (state.name, "prior_table.json", "pnl-calendar.json", "dedup_index.jsonl"),
                "report": (state.name, "prior_table.json", "prior-report.json", "would-skip-batches.json")}
    if not derived.is_dir():
        raise FileNotFoundError(f"no derived state under {derived}; run prior_gate.py migrate")
    with cache_store.file_lock(derived / "prior-gate.lock", timeout=120):
        if (derived / ".prior-migration-pending").exists():
            raise ValueError(f"derived publish under {derived} was interrupted; rerun migrate")
        missing = [name for name in required[command] if not (derived / name).is_file()]
        if missing:
            raise FileNotFoundError(f"no derived state under {derived} (missing {', '.join(missing)}); run migrate")
        with closing(sqlite3.connect(state.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            if db.execute("PRAGMA user_version").fetchone()[0] != _SCHEMA_VERSION:
                raise ValueError(f"outdated derived state under {derived}; rerun migrate")
            yield derived, db


def check_batch(batch, research_dir=None):
    """Return the offline prior and cached-PnL decision for each arm in input order."""
    root = Path(research_dir or research_paths.research_dir()).expanduser().resolve()
    with _read_derived(root, "check") as (derived, db):
        return _check(root, derived, db, batch)


def main(argv=None):
    """Run a local migration, a batch check, or the full historical report."""
    parser = OfflineArgumentParser(description=__doc__)
    parser.add_argument("--research-dir", type=Path, help="Override the shared research directory")
    commands = parser.add_subparsers(dest="command", required=True)
    migrate = commands.add_parser("migrate", help="Index appended ledger rows and refresh derived files")
    migrate.add_argument("--rebuild", action="store_true", help="Read the ledger from the beginning")
    commands.add_parser("check", help="Return a verdict for each arm").add_argument("batch", type=Path)
    commands.add_parser("report", help="Print the funnel, prior table and affected batches")
    def operation():
        args = parser.parse_args(argv)
        root = (args.research_dir or Path(research_paths.research_dir())).expanduser().resolve()
        derived = root / "derived"
        if args.command == "check":
            result = check_batch(_load(args.batch), root)
        elif args.command == "report":
            with _read_derived(root, "report"):
                result = _load(derived / "prior-report.json")
                result["prior_table"] = _load(derived / "prior_table.json")
                result["would_skip_batches"] = {name: row for name, row in
                                                _load(derived / "would-skip-batches.json").items() if row["would_skip"]}
        else:
            with cache_store.file_lock(derived / "prior-gate.lock", timeout=120):
                incomplete = derived / ".prior-migration-pending"
                with closing(sqlite3.connect(derived / "prior-state.sqlite3")) as db:
                    db.row_factory = sqlite3.Row
                    incomplete.touch()
                    result = _migrate(root, derived, db, args.rebuild)
                    incomplete.unlink()
        return result, EXIT_CODES["OK"]

    return run_offline("prior_gate", operation)


if __name__ == "__main__":
    raise SystemExit(main())
