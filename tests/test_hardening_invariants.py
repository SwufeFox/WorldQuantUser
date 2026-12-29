"""Permanent hardening invariant tests: fuzz parity, concurrency chaos, corruption recovery, and firewall."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, timedelta
import json
import math
from pathlib import Path
import random
import sqlite3
import threading
import time
from unittest.mock import patch
import warnings

import pytest
import requests

import alpha_registry
import correlation
import ledger_analytics
import machine_lib as ml
import pnl_store
import registry_index
import workspace_db
from research_app import alphas, buffer_cmd, parser as app_parser, pnl_snapshot, state_machine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _trading_dates(count: int) -> list[str]:
    start = date(2019, 1, 2)
    out: list[str] = []
    cur = start
    while len(out) < count:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _assert_close_recursive(left, right, *, tol=1e-9, path="root"):
    if isinstance(left, float) or isinstance(right, float):
        assert isinstance(left, (int, float)) and isinstance(right, (int, float)), (path, left, right)
        if math.isnan(left) and math.isnan(right):
            return
        assert abs(float(left) - float(right)) <= tol, f"{path}: {left!r} != {right!r}"
        return
    assert type(left) is type(right), f"{path}: {type(left)} != {type(right)} ({left!r} vs {right!r})"
    if isinstance(left, dict):
        assert set(left) == set(right), f"{path}: keys {set(left) ^ set(right)}"
        for key in left:
            _assert_close_recursive(left[key], right[key], tol=tol, path=f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), f"{path}: len {len(left)} != {len(right)}"
        for idx, (a, b) in enumerate(zip(left, right)):
            _assert_close_recursive(a, b, tol=tol, path=f"{path}[{idx}]")
    else:
        assert left == right, f"{path}: {left!r} != {right!r}"


def _build_chaotic_ledger(path: Path, *, seed: int = 2026) -> list[str]:
    """Generate a 200-line messy multi-event JSONL ledger exercising all evidence/SQL edge cases."""
    rng = random.Random(seed)
    dates = _trading_dates(240)
    templates = [
        "rank(ts_mean(close / open, {w}))",
        "a = close / open; b = ts_mean(a, {w}); rank(b)",
        "leg1 = ts_zscore(fnd17_ebitda / assets, {w}); leg2 = rank(ts_delta(volume, {w2})); leg1 - leg2",
        "group_neutralize(rank(ts_decay_linear(anl4_eps / close, {w})), subindustry)",
        "rank(-ts_sum(returns, {w})) * rank(ts_mean(adv20, {w2}))",
    ]
    families = ["quality", "momentum", "reversion", "analyst", "volume"]
    regions = ["USA", "EUR", "ASI", "GLB"]
    statuses = ["UNSUBMITTED", "ACTIVE", "COMPLETE", "IS_FAIL", "active", "unsubmitted"]
    verdicts = ["candidate", "watch", "falsified", "rejected", "submitted"]
    sources = ["simulate", "quick-batch", "sync", "record", "manual", "relabel"]

    rows: list[dict] = []
    alpha_ids: list[str] = []
    for idx in range(140):
        aid = f"H{idx:04d}"
        alpha_ids.append(aid)
        reg = regions[idx % len(regions)]
        fam = families[idx % len(families)]
        w = 5 + (idx % 5) * 5
        w2 = 10 + (idx % 3) * 10
        is_py = (idx % 13 == 0)
        expr = f"def alpha(close):\n    return close.pct_change({w})" if is_py else templates[idx % len(templates)].format(w=w, w2=w2)
        lang = "PYTHON" if is_py else "FASTEXPR"
        train_sh = 0.0 if idx in (11, 22, 33) else round(rng.uniform(-0.3, 2.5), 4)
        test_sh = round(train_sh * rng.uniform(0.3, 1.2) + rng.uniform(-0.15, 0.15), 4)
        full_sh = round(train_sh * 0.7 + test_sh * 0.3, 4)
        turn = round(rng.uniform(0.05, 0.45), 4)
        ret = round(rng.uniform(-0.02, 0.12), 4)
        fit = round(full_sh * 0.85, 4) if idx % 19 != 0 else None
        checks = [
            {"name": "LOW_SHARPE", "result": "PASS" if full_sh >= 1.25 else "FAIL", "value": full_sh},
            {"name": "LOW_TURNOVER", "result": "PASS", "value": turn},
            {"name": "SELF_CORRELATION", "result": "PENDING" if idx % 9 == 0 else "PASS", "value": None if idx % 9 == 0 else 0.42},
        ]
        if idx % 11 == 0:
            checks = []
        row = {
            "key": aid,
            "alpha_id": aid,
            "expression": expr,
            "language": lang,
            "role": "diagnostic" if idx % 6 == 0 else "candidate",
            "family": fam,
            "idea": f"idea_{fam}_{idx % 8}",
            "batch": f"b{idx // 20:02d}",
            "verdict": verdicts[idx % len(verdicts)],
            "status": statuses[idx % len(statuses)],
            "source": sources[idx % len(sources)],
            "recorded_at": f"{dates[idx]}T12:00:00Z",
            "settings": {
                **ml.DEFAULT_SETTINGS,
                "region": reg,
                "universe": "TOP3000" if reg != "ASI" else "MINVOL1M",
                "delay": 0 if idx % 5 == 0 else 1,
                "language": lang,
                "simulationMode": "FULL",
            },
            "metrics": {"sharpe": full_sh, "fitness": fit, "turnover": turn, "returns": ret},
            "out_of_sample": {
                "train": {"sharpe": train_sh, "fitness": fit, "turnover": turn, "startDate": "2014-01-01"},
                "test": {"sharpe": test_sh, "fitness": fit, "turnover": turn, "startDate": "2020-01-01"},
            },
            "checks": checks,
            "parent_id": f"H{idx - 1:04d}" if idx > 0 and idx % 4 == 0 else None,
        }
        if idx % 8 == 0:
            row["expression_hash"] = f"expr:legacy_{idx:04d}"
        if idx % 11 == 0:
            row["failing_checks"] = ["LEGACY_CHECK"]
        rows.append(row)

    # Append 60 multi-event follow-ups exercising fold_evidence state transitions:
    # partial checks, stale checks (missing checks after observed), metadata relabel,
    # sticky diagnostic role, and record-source manual verdict promotion.
    for step in range(60):
        base = dict(rows[step * 2])
        aid = base["key"]
        base["recorded_at"] = f"{dates[140 + step]}T15:00:00Z"
        mode = step % 5
        if mode == 0:
            # Partial check refresh (drops SELF_CORRELATION)
            base["checks"] = [{"name": "LOW_SHARPE", "result": "PASS", "value": 1.75}]
            base["source"] = "sync"
        elif mode == 1:
            # Stale checks (empty checks after observed -> retains last_check_snapshot)
            base["checks"] = []
            base["source"] = "sync"
        elif mode == 2:
            # Metadata-only relabel (must not invent observation times)
            base["source"] = "relabel"
            base["verdict"] = "promising"
        elif mode == 3:
            # Sticky diagnostic role survives candidate overwrite
            base["role"] = "candidate"
            base["source"] = "record"
            base["verdict"] = "promising"
        else:
            # Complete observed checks clearing any prior snapshot
            base["checks"] = [
                {"name": "LOW_SHARPE", "result": "PASS", "value": 2.1},
                {"name": "LOW_TURNOVER", "result": "PASS", "value": 0.15},
                {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.31},
            ]
            base["status"] = "ACTIVE"
            base["source"] = "submit"
        rows.append(base)

    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return alpha_ids


# ---------------------------------------------------------------------------
# Invariant 1: SQLite v6 (including pre-folded reads) == JSONL Fallback Fuzz
# ---------------------------------------------------------------------------
def test_sqlite_v6_prefolded_and_cli_exact_parity_with_jsonl_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    reg = tmp_path / "alpha-registry.jsonl"
    _build_chaotic_ledger(reg)

    # 1a. Exact entry-for-entry parity between pre-folded indexed reads and raw JSONL load_entries.
    raw_entries = alpha_registry.load_entries(reg)
    with alpha_registry.indexed_registry(reg) as idx:
        assert idx is not None
        indexed_entries = idx.select_where()
        assert indexed_entries == raw_entries

        # 1b. Exact expression_hash lookup parity (both earliest=False and earliest=True).
        all_hashes = list({
            alpha_registry.entry_expression_hash(e)
            or alpha_registry.expression_hash(e.get("expression") or "", alpha_registry.entry_language(e))
            for e in raw_entries
        })
        for earliest in (False, True):
            got = idx.latest_by_expression_hashes(all_hashes, earliest=earliest)
            expected = {}
            for e in raw_entries:
                h = (alpha_registry.entry_expression_hash(e)
                     or alpha_registry.expression_hash(e.get("expression") or "", alpha_registry.entry_language(e)))
                if earliest:
                    expected.setdefault(h, e)
                else:
                    expected[h] = e
            assert got == expected

    # 1c. Exact end-to-end CLI parity across all ledger/ask commands.
    cli_p = app_parser.application_parser()
    rdir = str(tmp_path)
    commands = [
        ["ledger", "list", "--research-dir", rdir, "--limit", "40"],
        ["ledger", "list", "--research-dir", rdir, "--family", "quality", "--min-sharpe", "0.8"],
        ["ledger", "list", "--research-dir", rdir, "--field", "fnd17_ebitda"],
        ["ledger", "impact", "H0001", "--research-dir", rdir],  # helper-var composite!
        ["ledger", "impact", "H0002", "--research-dir", rdir],  # 2-leg helper-var composite!
        ["ledger", "decay", "--research-dir", rdir],
        ["ledger", "form", "--research-dir", rdir],
        ["ledger", "mechanisms", "--research-dir", rdir],
        ["ledger", "coverage", "--research-dir", rdir],
        ["ledger", "lineage", "H0012", "--research-dir", rdir],
        ["ledger", "styles", "--research-dir", rdir],
        ["ledger", "ask", "--research-dir", rdir, "--where", "region=USA", "--by", "family"],
        ["ledger", "ask", "--research-dir", rdir, "--where", "status=ACTIVE", "--list", "--limit", "20"],
    ]

    @contextmanager
    def _no_index(*_args, **_kwargs):
        yield None

    for argv in commands:
        ns_sql = cli_p.parse_args(argv)
        res_sql = ns_sql.func(ns_sql, None)
        with patch.object(alpha_registry, "indexed_registry", _no_index):
            ns_fb = cli_p.parse_args(argv)
            res_fb = ns_fb.func(ns_fb, None)
        _assert_close_recursive(res_sql, res_fb, tol=1e-9, path=" ".join(argv[:3]))


# ---------------------------------------------------------------------------
# Invariant 2: Numerical Edge-Case Fuzz (zero warnings, exact NumPy == stdlib)
# ---------------------------------------------------------------------------
def test_numerical_fuzz_book_impact_correlation_and_decay_zero_warnings():
    rng = random.Random(777)
    dates = _trading_dates(260)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        for trial in range(25):
            n_book = rng.randint(2, 12)
            n_cands = rng.randint(1, 6)
            series: dict[str, dict[str, float]] = {}
            book_ids = [f"B{i}" for i in range(n_book)]
            cand_ids = [f"C{i}" for i in range(n_cands)]
            vs_ids = [cand_ids[0]] if trial % 2 == 0 else []

            for aid in book_ids + cand_ids:
                mode = rng.choice(["normal", "normal", "normal", "const_pos", "const_neg", "zero", "tiny", "huge", "partial"])
                sub_dates = dates[rng.randint(0, 30):] if mode == "partial" else dates
                if mode == "const_pos":
                    series[aid] = {d: 0.1 for d in sub_dates}
                elif mode == "const_neg":
                    series[aid] = {d: -1e6 for d in sub_dates}
                elif mode == "zero":
                    series[aid] = {d: 0.0 for d in sub_dates}
                elif mode == "tiny":
                    acc = 0.0
                    s = {}
                    for d in sub_dates:
                        acc += rng.gauss(0.0, 1e-11)
                        s[d] = acc
                    series[aid] = s
                elif mode == "huge":
                    acc = 0.0
                    s = {}
                    for d in sub_dates:
                        acc += rng.gauss(1e5, 1e7)
                        s[d] = acc
                    series[aid] = s
                else:
                    acc = 0.0
                    s = {}
                    for d in sub_dates:
                        acc += rng.gauss(0.0005, 0.01)
                        s[d] = acc
                    series[aid] = s

            # Daily diffs for _compute_book_impact_np / _stdlib
            daily_series = {}
            for aid, cum in series.items():
                ordered = sorted(cum.items())
                daily_series[aid] = {
                    ordered[i][0]: ordered[i][1] - ordered[i - 1][1]
                    for i in range(1, len(ordered))
                }

            book_dates = sorted({d for bid in book_ids for d in daily_series[bid]})
            date_idx = {d: i for i, d in enumerate(book_dates)}
            base_sv, base_sr, rows, missing, joint_rep = alphas._compute_book_impact_np(
                book_ids, book_dates, date_idx, cand_ids, vs_ids, daily_series,
                20, (trial % 3 == 0),
            )
            assert math.isfinite(base_sv) and math.isfinite(base_sr)
            assert set(r["alpha_id"] for r in rows) | set(missing) == set(cand_ids)
            for row in rows:
                assert -1.0 <= row["rho_book_vol"] <= 1.0
                for peer in row["top3_peers"]:
                    assert -1.0 <= peer["r"] <= 1.0
                    c_vals = [daily_series[row["alpha_id"]][d] for d in book_dates if d in daily_series[row["alpha_id"]]]
                    b_vals = [daily_series[peer["alpha_id"]].get(d, 0.0) for d in book_dates if d in daily_series[row["alpha_id"]]]
                    ref_r = correlation.pearson(c_vals, b_vals, min_points=2) or 0.0
                    assert abs(peer["r"] - round(ref_r, 4)) <= 1e-4
            if joint_rep is not None:
                assert math.isfinite(joint_rep["joint_s_vol"]) and math.isfinite(joint_rep["joint_s_raw"])

            # ReferencePanel vs pairwise correlation.pearson parity
            panel = correlation.ReferencePanel({k: series[k] for k in book_ids})
            for cid in cand_ids[:2]:
                out = panel.max_against(series[cid], min_overlap=20)
                for row in out["all"]:
                    a, b, common_dates = correlation.align(series[cid], series[row["with"]], 20)
                    expected_r = correlation.pearson(a, b)
                    assert row["n"] == len(common_dates)
                    assert expected_r is not None
                    assert abs(row["r"] - expected_r) < 1e-9

        # aggregate_decay zero-train edge cases (never StatisticsError or misaligned zip)
        zero_only = ledger_analytics.aggregate_decay(
            {"blk_zero": [(0.0, 1.2, "ACTIVE"), (0.0, 0.8, "COMPLETE")]},
            min_arms=2,
        )
        assert zero_only == []
        mixed = {row["block"]: row for row in ledger_analytics.aggregate_decay(
            {"blk_mix": [(0.0, 1.5, "ACTIVE"), (2.0, 1.0, "ACTIVE"), (2.0, 0.4, "COMPLETE")]},
            min_arms=2,
        )}
        assert mixed["blk_mix"]["median_ratio"] == 0.35
        assert mixed["blk_mix"]["book_ratio"] == 0.5

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == [], [str(w.message) for w in runtime_warnings]


# ---------------------------------------------------------------------------
# Invariant 3: SQLite WAL Shelf Concurrency Chaos & Rollback Atomicity
# ---------------------------------------------------------------------------
def test_sqlite_shelf_concurrency_chaos_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    shelf = tmp_path / "submit-buffer.jsonl"

    # Seed a legacy JSONL file on disk to test concurrent first-time auto-import race.
    with shelf.open("w", encoding="utf-8") as fh:
        for i in range(12):
            fh.write(json.dumps({
                "event": "shelved",
                "alpha_id": f"CH{i:02d}",
                "status": "UNSUBMITTED",
                "eligible": True,
                "at": "2026-11-01T00:00:00Z",
            }) + "\n")

    # 12 concurrent threads hammering auto-import, sync, consume, append, list_shelf_events, open_shelf.
    errors: list[BaseException] = []
    barrier = threading.Barrier(12)

    def fake_fetch(_session, alpha_id):
        idx = int(alpha_id[2:])
        time.sleep(0.002 * (idx % 4))
        return {"id": alpha_id, "status": "ACTIVE" if idx % 3 == 0 else "UNSUBMITTED"}

    def worker(tid: int):
        try:
            barrier.wait(timeout=5.0)
            for step in range(8):
                action = (tid + step) % 5
                if action == 0:
                    # Simulate alpha submit consuming CH01, CH04, CH07 (even while sync sees UNSUBMITTED!)
                    aid = f"CH{1 + (step % 3) * 3:02d}"
                    buffer_cmd.consume_submission(
                        argparse.Namespace(alpha_id=aid, buffer=str(shelf)),
                        selection_id=f"sel-{tid}-{step}",
                    )
                elif action == 1:
                    buffer_cmd.cmd_shelf_sync(
                        argparse.Namespace(buffer=str(shelf), all=(step % 2 == 0), workers=2),
                        None,
                    )
                elif action == 2:
                    buffer_cmd._append(shelf, {
                        "event": "shelved",
                        "alpha_id": f"NEW{tid:02d}_{step}",
                        "status": "UNSUBMITTED",
                        "eligible": True,
                        "at": f"2026-11-02T00:00:{step:02d}Z",
                    })
                elif action == 3:
                    _ = buffer_cmd.open_shelf(shelf)
                else:
                    _ = workspace_db.list_shelf_events(shelf)
        except BaseException as exc:
            errors.append(exc)

    with patch.object(buffer_cmd, "with_session", lambda _a, work: work(object())), \
            patch.object(ml, "fetch_alpha_metrics", side_effect=fake_fetch):
        threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)
            assert not t.is_alive(), "shelf chaos worker deadlocked"

    assert errors == [], errors

    # Verify strict consistency: materialized shelf_entries == replayed shelf_events!
    events = workspace_db.list_shelf_events(shelf)
    replayed = {}
    for ev in events:
        workspace_db.apply_shelf_event(replayed, ev)
    replayed_open = [entry for _, entry in sorted(replayed.items())
                     if entry.get("state") not in {"consumed", "dropped"}]
    assert buffer_cmd.open_shelf(shelf) == replayed_open

    # Consumed alphas MUST stay consumed — never rolled back to UNSUBMITTED by racing sync!
    for consumed_id in ("CH00", "CH01", "CH03", "CH04", "CH06", "CH07", "CH09"):
        assert replayed[consumed_id].get("state") == "consumed", (consumed_id, replayed[consumed_id])

    # Verify mid-transaction SQLite failure rolls back BOTH shelf_events and shelf_entries atomically.
    events_before = workspace_db.list_shelf_events(shelf)
    open_before = buffer_cmd.open_shelf(shelf)
    with workspace_db.connect(tmp_path, create=False) as conn:
        conn.execute(
            "CREATE TEMP TRIGGER IF NOT EXISTS abort_entries "
            "BEFORE INSERT ON shelf_entries BEGIN SELECT RAISE(ABORT, 'injected rollback'); END"
        )
        # Verify trigger rollback on an isolated DB where trigger lives on main schema.
    rb_dir = tmp_path / "rollback_check"
    rb_shelf = rb_dir / "submit-buffer.jsonl"
    buffer_cmd._append(rb_shelf, {
        "event": "shelved", "alpha_id": "RB1", "status": "UNSUBMITTED",
        "eligible": True, "at": "2026-11-01T00:00:00Z",
    })
    with workspace_db.immediate_tx(rb_dir) as conn:
        conn.execute(
            "CREATE TRIGGER abort_shelf_entry_write BEFORE INSERT ON shelf_entries "
            "BEGIN SELECT RAISE(ABORT, 'injected failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="injected failure"):
        buffer_cmd._append(rb_shelf, {
            "event": "consumed", "alpha_id": "RB1", "at": "2026-11-02T00:00:00Z",
        })
    # Because append_shelf_events ran inside one immediate_tx, shelf_events ALSO rolled back!
    assert len(workspace_db.list_shelf_events(rb_shelf)) == 1
    assert [row["alpha_id"] for row in buffer_cmd.open_shelf(rb_shelf)] == ["RB1"]
    assert workspace_db.list_shelf_events(shelf) == events_before
    assert buffer_cmd.open_shelf(shelf) == open_before


# ---------------------------------------------------------------------------
# Invariant 4: Session Isolation, Leak Freedom, Error Priority & No CancelledError
# ---------------------------------------------------------------------------
def test_concurrent_catalog_session_isolation_server_cap_and_error_priority():
    active_by_session: dict[int, int] = {}
    concurrent_violations: list[int] = []
    created_sessions: list[requests.Session] = []
    closed_sessions: set[int] = set()
    guard = threading.Lock()

    class _TrackedSession(requests.Session):
        def close(self):
            with guard:
                closed_sessions.add(id(self))
            super().close()

    def make_isolated(source):
        s = _TrackedSession()
        s.headers.update(source.headers)
        with guard:
            created_sessions.append(s)
        return s

    source = requests.Session()
    total_items = 100
    server_cap = 20

    def fake_get(session, method, url, params=None, **_kwargs):
        sid = id(session)
        with guard:
            cur = active_by_session.get(sid, 0) + 1
            active_by_session[sid] = cur
            if cur > 1:
                concurrent_violations.append(sid)
        try:
            time.sleep(0.005)
            offset = int((params or {}).get("offset", 0))
            end = min(total_items, offset + server_cap)
            results = [{"id": f"F{i:03d}"} for i in range(offset, end)]
            return {"count": total_items, "results": results}
        finally:
            with guard:
                active_by_session[sid] -= 1

    with patch.object(ml, "isolated_session", side_effect=make_isolated), \
            patch("brain_core.auth.isolated_session", side_effect=make_isolated), \
            patch("brain_core.transport.request_json", side_effect=fake_get):
        # 4a. Server-capped pagination (requested limit=50, server returns 20) + exact max_items stop.
        pages = list(ml._catalog_pages(source, "https://example.test/data-fields", {"limit": 50}, max_workers=4, max_items=65))
        flat = [item["id"] for page in pages for item in page]
        assert flat[:65] == [f"F{i:03d}" for i in range(65)]
        assert len(flat) <= 80  # Never prefetches beyond ceiling of max_items!
        assert concurrent_violations == []
        assert created_sessions and all(id(s) in closed_sessions for s in created_sessions)

        # 4b. Early generator close must not leak worker sessions.
        created_sessions.clear()
        closed_sessions.clear()
        gen = ml._catalog_pages(source, "https://example.test/data-fields", {"limit": 50}, max_workers=4)
        first_page = next(gen)
        assert len(first_page) == server_cap
        gen.close()
        assert all(id(s) in closed_sessions for s in created_sessions)

    # 4c. Priority error ordering: CaptchaRequired beats AuthError beats BrainError under race.
    def racy_worker(item):
        _ = ml.resolve_thread_session(source)
        if item == "service":
            raise ml.BrainError("transient")
        if item == "auth":
            time.sleep(0.005)
            raise ml.AuthError("expired")
        if item == "captcha":
            time.sleep(0.01)
            raise ml.CaptchaRequired("https://example.test/captcha")
        time.sleep(0.02)
        return item

    created_sessions.clear()
    closed_sessions.clear()
    with patch("brain_core.auth.isolated_session", side_effect=make_isolated):
        with pytest.raises(ml.CaptchaRequired):
            ml.fetch_catalog_concurrent(["service", "auth", "captcha", "ok1", "ok2"], racy_worker, max_workers=4)
    assert all(id(s) in closed_sessions for s in created_sessions)

    # 4d. fetch_daily_pnls and fetch_alpha_recordsets abort cleanly on AuthError without CancelledError.
    def racy_pnl(_session, alpha_id, *_args, **_kwargs):
        if alpha_id == "P0":
            raise ml.AuthError("expired")
        time.sleep(0.03)
        return {"2025-01-02": 1.0}

    with patch("brain_core.alphas._fetch_daily_pnl_remote", side_effect=racy_pnl), \
            patch("brain_core.auth.isolated_session", side_effect=make_isolated):
        with pytest.raises(ml.AuthError):
            ml.fetch_daily_pnls(source, [f"P{i}" for i in range(10)], max_workers=2)


# ---------------------------------------------------------------------------
# Invariant 5: Corruption Self-Healing & Protocol Train/Test Firewall
# ---------------------------------------------------------------------------
def test_corruption_self_healing_registry_index_jsonl_and_pnl_parquet(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))

    # 5a. Corrupt SQLite registry index degrades safely to JSONL fallback + truncated trailing JSONL line tolerated.
    reg = tmp_path / "alpha-registry.jsonl"
    _build_chaotic_ledger(reg, seed=99)
    with reg.open("ab") as fh:
        fh.write(b'{"key": "TRUNCATED_HALF_LINE", "expression": "rank(cl')

    idx_path = Path(registry_index.index_path(reg))
    cli_p = app_parser.application_parser()
    with alpha_registry.indexed_registry(reg) as idx:
        assert idx is not None
        before = idx.select_where()
    assert before == alpha_registry.load_entries(reg)
    ns_ok = cli_p.parse_args(["ledger", "list", "--research-dir", str(tmp_path), "--limit", "25"])
    list_before = ns_ok.func(ns_ok, None)

    # Overwrite .index.sqlite3 with random garbage bytes: CLI must degrade cleanly without crashing.
    idx_path.write_bytes(b"NOT A VALID SQLITE DATABASE!!!" * 128)
    with alpha_registry.indexed_registry(reg) as idx:
        assert idx is None
    ns_fb = cli_p.parse_args(["ledger", "list", "--research-dir", str(tmp_path), "--limit", "25"])
    list_corrupt = ns_fb.func(ns_fb, None)
    assert list_corrupt == list_before

    # Once corrupt cache is cleared, SQLite index rebuilds cleanly to exact parity.
    idx_path.unlink()
    with alpha_registry.indexed_registry(reg) as idx:
        assert idx is not None
        assert idx.select_where() == before

    # 5b. Corrupt pnl_snapshot unified Parquet self-heals via full rebuild!
    pnl_dir = tmp_path / "pnl"
    dates = _trading_dates(60)
    expected_series = {
        "P1": {d: float(i) * 0.5 for i, d in enumerate(dates)},
        "P2": {d: float(i) * -0.25 for i, d in enumerate(dates)},
    }
    pnl_store.write_pnl_many(
        pnl_dir,
        [(aid, ser, {"complete": True, "as_of": dates[-1], "pages": 1}) for aid, ser in expected_series.items()],
    )
    sync_res = pnl_snapshot.sync_pnl_parquet(pnl_dir)
    pq_path = Path(sync_res["parquet_path"])
    assert pq_path.exists()

    # Corrupt unified parquet AND add a new delta so incremental rebuild path is triggered.
    pq_path.write_bytes(b"CORRUPT_PARQUET_PAYLOAD_XYZ" * 64)
    expected_series["P3"] = {d: float(i) * 0.1 for i, d in enumerate(dates)}
    pnl_store.write_pnl(pnl_dir, "P3", expected_series["P3"], {"complete": True, "as_of": dates[-1], "pages": 1})

    healed_res = pnl_snapshot.sync_pnl_parquet(pnl_dir)
    assert Path(healed_res["parquet_path"]) == pq_path
    loaded = pnl_snapshot.load_series_map(pnl_dir, ["P1", "P2", "P3"])
    _assert_close_recursive(loaded, expected_series, tol=1e-9, path="healed_pnl")


def test_train_test_firewall_holds_across_workspace_db_roundtrip(tmp_path):
    """Protocol invariant: pre-freeze inspect never leaks test/full metrics even after SQLite roundtrip."""
    run_doc = {
        "run_id": "fw-run-20261223000000-001",
        "name": "Firewall Check",
        "state": "GATE_TRIAGE",
        "track": "fast",
        "design": "explore",
        "created_at": "2026-12-23T00:00:00Z",
        "updated_at": "2026-12-23T00:00:01Z",
        "selection_frozen": False,
        "settings": {**ml.DEFAULT_SETTINGS, "region": "USA"},
        "arms": [{"label": "arm_a", "expression": "rank(close)"}],
        "rows": [{
            "label": "arm_a",
            "alpha_id": "A_FW_1",
            "train": {"sharpe": 1.85, "fitness": 1.35, "turnover": 0.14},
            "test": {"sharpe": 2.99, "fitness": 2.40, "turnover": 0.12},
            "full": {"sharpe": 2.10, "fitness": 1.60, "turnover": 0.13},
            "metrics": {"sharpe": 2.10, "fitness": 1.60},
            "checks": {"LOW_SHARPE": {"result": "PASS", "value": 2.10}},
        }],
        "full_checks": {"checks": {"PROD_CORRELATION": {"result": "PASS", "value": 0.35}}},
        "cost_audit": {"bps_10": {"sharpe": 1.7}},
    }

    for pre_state in ("GATE_TRIAGE", "GATE_APPROVE_FULL"):
        doc = {**run_doc, "state": pre_state, "selection_frozen": False}
        workspace_db.upsert_run(doc, research_dir=tmp_path)
        reloaded = workspace_db.get_run(doc["run_id"], research_dir=tmp_path)
        view = state_machine.public_run_view(reloaded)
        serialized = json.dumps(view)
        assert "2.99" not in serialized, f"test sharpe leaked in {pre_state}"
        assert "test" not in view["rows"][0]
        assert "full" not in view["rows"][0]
        assert "cost_audit" not in view
        assert view["rows"][0]["train"]["sharpe"] == 1.85

    # Once frozen and in post-freeze validation state, test/full metrics become visible.
    post_doc = {**run_doc, "state": "GATE_DESCRIBE", "selection_frozen": True}
    workspace_db.upsert_run(post_doc, research_dir=tmp_path)
    reloaded_post = workspace_db.get_run(post_doc["run_id"], research_dir=tmp_path)
    post_view = state_machine.public_run_view(reloaded_post)
    assert post_view["rows"][0]["test"]["sharpe"] == 2.99
