"""Regression tests for concurrency, persistence, numerics, CLI schema, and tool fixes."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock
import warnings

import numpy as np
import pytest
import requests

import alpha_registry
import cache_store
import ledger_analytics
import machine_lib as ml
import workspace_db
from brain_core import auth as core_auth
from brain_core import catalog as core_catalog
from brain_core import transport as core_transport
from research_app import alphas as cli_alphas
from research_app import buffer_cmd, harvest, ledger, parser, pnl_snapshot, runtime, sm_workers, superalpha

ROOT = Path(__file__).resolve().parent.parent


def _make_response(status: int, payload=None, headers: dict | None = None) -> requests.Response:
    resp = requests.Response()
    resp.status_code = status
    if payload is not None:
        resp._content = json.dumps(payload).encode("utf-8")
    else:
        resp._content = b""
    if headers:
        resp.headers.update(headers)
    return resp


def test_isolated_session_preserves_brain_metadata_and_worker_sessions_guards_close():
    source = requests.Session()
    source._brain_account_id = "acct-42"
    source._brain_username = "alice@example.com"
    source._brain_permissions = ["MULTI_SIMULATION"]
    try:
        clone = core_auth.isolated_session(source)
        try:
            assert clone._brain_account_id == "acct-42"
            assert clone._brain_username == "alice@example.com"
            assert clone._brain_permissions == ["MULTI_SIMULATION"]
            assert clone._brain_permissions is not source._brain_permissions
        finally:
            clone.close()

        # Patched transport attributes on a real Session must skip isolation.
        patched = requests.Session()
        patched.get = lambda *a, **k: None
        try:
            assert not core_auth.can_isolate_session(patched)
            with core_auth.worker_sessions(patched, 4) as get_s:
                assert get_s() is patched
        finally:
            patched.close()

        # One failing close() must not skip closing remaining sessions.
        closed = []

        def _make_clone(_src):
            sess = mock.MagicMock(spec=requests.Session)
            idx = len(closed)
            if idx == 0:
                sess.close.side_effect = RuntimeError("close failure")
            else:
                sess.close.side_effect = lambda: closed.append(idx)
            closed.append(f"created-{idx}")
            return sess

        barrier = threading.Barrier(2)
        with core_auth.worker_sessions(source, 2, factory=_make_clone) as get_s:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda _: (get_s(), barrier.wait(timeout=5.0)), range(2)))
        assert 1 in closed
    finally:
        source.close()


def test_shelf_sync_toctou_lock_timeout_isolation_and_session_isolation(tmp_path, monkeypatch):
    shelf = tmp_path / "submit-buffer.jsonl"
    buffer_cmd._append_batch(shelf, [
        {"event": "shelved", "alpha_id": "ALPHA1", "at": "2026-01-01T00:00:00Z", "eligible": True},
        {"event": "shelved", "alpha_id": "ALPHA2", "at": "2026-01-01T00:00:00Z", "eligible": True},
        {"event": "shelved", "alpha_id": "ALPHA3", "at": "2026-01-01T00:00:00Z", "eligible": True},
    ])

    # 1. TOCTOU: concurrent submission marks ALPHA1 ACTIVE/consumed before stale UNSUBMITTED writes.
    buffer_cmd._append(shelf, {
        "event": "status_synced", "alpha_id": "ALPHA1",
        "platform_status": "ACTIVE", "status": "SUBMITTED",
        "at": "2026-01-01T00:01:00Z",
    })
    written = buffer_cmd._append(shelf, {
        "event": "status_synced", "alpha_id": "ALPHA1",
        "platform_status": "UNSUBMITTED", "status": "UNSUBMITTED",
        "at": "2026-01-01T00:02:00Z",
    })
    assert written is False
    state = {}
    for ev in workspace_db.list_shelf_events(shelf):
        workspace_db.apply_shelf_event(state, ev)
    assert state["ALPHA1"]["state"] == "consumed"
    assert state["ALPHA1"]["platform_status"] == "ACTIVE"
    assert state["ALPHA1"]["status"] == "SUBMITTED"

    # 2. Session isolation + single-alpha LockTimeout isolation + bounded lock chunks.
    source_session = requests.Session()
    seen_sessions = set()
    lock_guard = threading.Lock()
    real_lock = cache_store.file_lock
    max_concurrent_sub_locks = 0
    active_sub_locks = 0

    from contextlib import contextmanager

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    alpha2_lock = str(cli_alphas._submission_path("ALPHA2")) + ".lock"

    @contextmanager
    def _mock_lock(lock_path, *args, **kwargs):
        nonlocal max_concurrent_sub_locks, active_sub_locks
        if str(lock_path) == alpha2_lock:
            raise cache_store.LockTimeout("ALPHA2 is submitting")
        with real_lock(lock_path, *args, **kwargs):
            is_sub = str(lock_path).endswith(".json.lock")
            if is_sub:
                active_sub_locks += 1
                max_concurrent_sub_locks = max(max_concurrent_sub_locks, active_sub_locks)
            try:
                yield
            finally:
                if is_sub:
                    active_sub_locks -= 1

    def _fake_fetch(sess, alpha_id):
        with lock_guard:
            seen_sessions.add(id(sess))
        return {"id": alpha_id, "status": "ACTIVE"}

    monkeypatch.setattr(buffer_cmd, "_SHELF_SYNC_LOCK_BATCH", 1)
    monkeypatch.setattr(buffer_cmd, "with_session", lambda _args, work: work(source_session))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", _fake_fetch)
    monkeypatch.setattr(cache_store, "file_lock", _mock_lock)

    try:
        res = buffer_cmd.cmd_shelf_sync(argparse.Namespace(all=False, workers=2, research_dir=str(tmp_path)), None)
    finally:
        source_session.close()

    by_id = {row["alpha_id"]: row for row in res["rows"]}
    assert id(source_session) not in seen_sessions
    assert max_concurrent_sub_locks == 1
    assert "error" in by_id["ALPHA2"]
    assert by_id["ALPHA3"]["updated"] is True
    assert "error" not in by_id["ALPHA3"]


def test_catalog_pages_handles_capped_page_size_auth_priority_and_max_items():
    # 1. Server caps requested page_size=50 down to 30 rows with total=100.
    total = 100
    cap = 30
    all_rows = [{"id": f"f_{i}"} for i in range(total)]

    def capped_request(_sess, _method, _path, params=None, **_kw):
        off = (params or {}).get("offset", 0)
        return {"count": total, "results": all_rows[off:off + cap]}

    with mock.patch.object(core_transport, "request_json", side_effect=capped_request):
        got = [row for batch in core_catalog._catalog_pages(object(), "/data-fields", page_size=50) for row in batch]
    assert [r["id"] for r in got] == [r["id"] for r in all_rows]

    # 2. max_items bounds pages fetched so limit=60 only fetches offsets 0 and 50.
    seen_offsets = []

    def bounded_request(_sess, _method, _path, params=None, **_kw):
        off = (params or {}).get("offset", 0)
        seen_offsets.append(off)
        return {"count": 500, "results": [{"id": f"r_{off + i}", "type": "MATRIX"} for i in range(50)]}

    with mock.patch.object(core_transport, "request_json", side_effect=bounded_request):
        rows = core_catalog._get_datafields(object(), dataset_id="ds1", limit=60)
    assert len(rows) == 60
    assert sorted(seen_offsets) == [0, 50]

    # 3. AuthError wins over earlier ServiceError among concurrent in-flight pages.
    auth_ready = threading.Event()

    def priority_request(_sess, _method, _path, params=None, **_kw):
        off = (params or {}).get("offset", 0)
        if off == 0:
            return {"count": 300, "results": [{"id": f"r_{i}"} for i in range(50)]}
        if off == 50:
            auth_ready.wait(timeout=2.0)
            raise ml.ServiceError("transient")
        if off == 100:
            auth_ready.set()
            time.sleep(0.03)
            raise ml.AuthError("expired")
        return {"count": 300, "results": [{"id": f"r_{off + i}"} for i in range(50)]}

    with mock.patch.object(core_transport, "request_json", side_effect=priority_request):
        with pytest.raises(ml.AuthError, match="expired"):
            list(core_catalog._catalog_pages(object(), "/data-fields", page_size=50))


def test_fetch_daily_pnls_surfaces_auth_error_instead_of_cancelled_error(tmp_path):
    """Cancelling queued futures in fetch_daily_pnls must raise AuthError, never CancelledError."""
    aids = [f"A{i}" for i in range(12)]
    first_done = threading.Event()

    class _FakeSession:
        def get(self, url, params=None, timeout=None):
            aid = url.split("/alphas/")[1].split("/")[0]
            if aid == "A0":
                first_done.set()
                return _make_response(200, {"records": [["2020-01-01", 1.0]], "count": 1})
            if aid == "A1":
                first_done.wait(timeout=2.0)
                return _make_response(401, {"detail": "expired"})
            time.sleep(0.05)
            return _make_response(200, {"records": [["2020-01-01", 2.0]], "count": 1})

    with pytest.raises(ml.AuthError):
        ml.fetch_daily_pnls(_FakeSession(), aids, cache_dir=tmp_path, max_workers=2)


def test_fetch_alpha_metrics_401_and_recordsets_cooperative_abort():
    class _Session401:
        def get(self, url, timeout=None, allow_redirects=False):
            return _make_response(401, {"detail": "unauthorized"})

    with pytest.raises(ml.AuthError):
        ml.fetch_alpha_metrics(_Session401(), "A1")

    # Slow Retry-After sibling wakes immediately when another recordset raises AuthError.
    class _AbortSession:
        def get(self, url, timeout=None, allow_redirects=False):
            if url.endswith("/daily-pnl"):
                return _make_response(401, {"detail": "expired"})
            return _make_response(200, {}, headers={"Retry-After": "10"})

    t0 = time.monotonic()
    with pytest.raises(ml.AuthError):
        ml.fetch_alpha_recordsets(_AbortSession(), "A1", ("daily-pnl", "turnover"), max_wait_seconds=30.0)
    assert time.monotonic() - t0 < 2.0


def test_cmd_alpha_get_prioritizes_auth_error_over_other_task_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    monkeypatch.setattr(cli_alphas, "with_session", lambda _a, fn: fn(object()))
    monkeypatch.setattr(cli_alphas.ml, "fetch_alpha_metrics", mock.Mock(side_effect=ml.ServiceError("boom")))
    monkeypatch.setattr(cli_alphas.ml, "fetch_self_correlation", mock.Mock(side_effect=ml.AuthError("expired")))

    args = argparse.Namespace(
        alpha_id="A1", performance=None,
        recordsets=None, correlations=["self"], max_wait=5.0,
    )
    with pytest.raises(ml.AuthError, match="expired"):
        cli_alphas.cmd_alpha_get(args, None)


def test_registry_index_expression_hash_helper_leg_impact_and_best_tiebreak(tmp_path):
    path = tmp_path / "alpha-registry.jsonl"
    rows = [
        # Incomplete settings / legacy expr: hash row that request_hash would skip.
        {
            "key": "k_legacy",
            "alpha_id": "A_LEGACY",
            "status": "FAILED",
            "expression": "rank(close)",
            "expression_hash": "expr:legacy1234567890",
            "settings": {"region": "USA"},
        },
        # Helper-variable composite sharing leg `a = ts_delta(sy, 5)` with different base fields.
        {
            "key": "k_target",
            "alpha_id": "A_TARGET",
            "status": "COMPLETE",
            "expression": "sy = rank(close); a = ts_delta(sy, 5); b = rank(volume); a + b",
            "metrics": {"sharpe": 1.5, "fitness": 1.0},
            "settings": {"region": "USA", "delay": 1},
        },
        {
            "key": "k_peer",
            "alpha_id": "A_PEER",
            "status": "COMPLETE",
            "expression": "sy = rank(open); a = ts_delta(sy, 5); b = rank(vwap); a + b",
            "metrics": {"sharpe": 1.5, "fitness": 2.2},
            "settings": {"region": "USA", "delay": 1},
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    with alpha_registry.indexed_registry(path) as index:
        assert index is not None
        # 1. latest_by_expression_hashes hits expression_hash index even on FAILED/legacy rows.
        found = index.latest_by_expression_hashes(["expr:legacy1234567890"])
        assert "expr:legacy1234567890" in found
        assert found["expr:legacy1234567890"]["alpha_id"] == "A_LEGACY"

        plan = [
            detail for *_prefix, detail in index.connection.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT row.expression_hash FROM registry_entries AS row "
                "WHERE row.expression_hash IN (SELECT value FROM json_each(?))",
                ('["expr:legacy1234567890"]',),
            )
        ]
        assert any("registry_expression_hash" in step for step in plan), plan

        # 2. impact_summary finds helper-variable shared-leg peer (matches JSONL fallback).
        impact = index.impact_summary("A_TARGET", min_shared=1)
        assert [r["alpha_id"] for r in impact["rows"]] == ["A_PEER"]

        # 3. list_entries summary["best"] breaks Sharpe ties by full_fitness DESC.
        listed = index.list_entries()
        best_ids = [r["alpha_id"] for r in listed["summary"]["best"] if r["sharpe"] == 1.5]
        assert best_ids == ["A_PEER", "A_TARGET"]


def test_ledger_translate_where_parity_and_sync_status_normalization():
    assert ledger._translate_where("region=") is None
    assert ledger._translate_where("delay=4.0") is None
    assert ledger._translate_where("delay=1") == (["CAST(delay AS TEXT) IS NOT NULL AND CAST(delay AS TEXT) = ?"], ["1"])


def test_book_impact_numpy_handles_constant_nonzero_series_without_warnings():
    dates = [f"2020-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(1000)]
    date_idx = {d: i for i, d in enumerate(dates)}
    series = {
        "B1": {d: 0.1 for d in dates},
        "B2": {d: float((i % 7) - 3) * 0.01 for i, d in enumerate(dates)},
        "C1": {d: float((i % 5) - 2) * 0.02 for i, d in enumerate(dates)},
        "C_CONST": {d: 0.1 for d in dates},
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        np_vol, np_raw, np_rows, np_missing, np_joint = cli_alphas._compute_book_impact_np(
            ["B1", "B2"], dates, date_idx, ["C1", "C_CONST"], ["B1", "B2"], series, 30, False
        )
        assert cli_alphas._pearson_np(np.array([1.0, np.inf, 2.0]), np.array([1.0, 2.0, 3.0])) == 0.0
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert np_missing == [] and np_joint is None
    assert math.isfinite(np_vol) and math.isfinite(np_raw)
    by_id = {row["alpha_id"]: row for row in np_rows}
    assert by_id["C_CONST"]["pnl_sharpe"] == 0.0
    assert by_id["C_CONST"]["rho_book_vol"] == 0.0
    assert all(p["r"] == 0.0 for p in by_id["C_CONST"]["top3_peers"])
    assert by_id["C_CONST"]["vs_corrs"] == {"B1": 0.0, "B2": 0.0}
    assert by_id["C1"]["vs_corrs"]["B1"] == 0.0


def test_aggregate_decay_handles_zero_train_without_misalignment_or_crash():
    rows_by_block = {
        "mixed": [
            (0.0, 1.0, "UNSUBMITTED"),
            (2.0, 1.0, "UNSUBMITTED"),
            (2.0, 2.0, "ACTIVE"),
        ],
        "all_zero": [
            (0.0, 1.0, "UNSUBMITTED"),
            (0.0, 2.0, "ACTIVE"),
        ],
    }
    result = ledger_analytics.aggregate_decay(rows_by_block, min_arms=2)
    assert len(result) == 1
    assert result[0]["block"] == "mixed"
    assert result[0]["book_ratio"] == 1.0


def test_harvest_default_research_dir_uses_research_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    with pytest.raises(runtime.CliError) as exc_info:
        harvest.cmd_harvest(argparse.Namespace(research_dir=None, prefix="", region=""), None)
    assert exc_info.value.code == "NOT_FOUND"
    assert str(tmp_path / "workspace.db") in str(exc_info.value)


def test_gm_tools_package_import_and_gm_suite_no_import_time_sys_path_mutation():
    code = (
        "import sys\n"
        "before = list(sys.path)\n"
        "import research_app.gm_suite\n"
        "assert list(sys.path) == before, 'gm_suite mutated sys.path at import time'\n"
        "import tools.prior_ranker\n"
        "import tools.rsm_optimizer\n"
        "import tools.svd_orth_audit\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_derive_family_handles_none_entry_id(tmp_path, capsys, monkeypatch):
    import tools.derive_family as derive_family

    reg = tmp_path / "alpha-registry.jsonl"
    reg.write_text("", encoding="utf-8")
    monkeypatch.setattr(alpha_registry, "load_entries", lambda _p: [{"expression": "rank(close)"}])
    rc = derive_family.main(["--registry", str(reg)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "None" in out


def test_parser_schema_numeric_types_and_ledger_sync_workers_validation():
    cli_parser = parser.application_parser()
    shelf_schema = parser.describe_parser(parser._find_command_parser(cli_parser, ["shelf", "sync"]))
    ledger_schema = parser.describe_parser(parser._find_command_parser(cli_parser, ["ledger", "sync"]))
    shelf_workers = next(opt for opt in shelf_schema["options"] if "--workers" in opt["flags"])
    ledger_workers = next(opt for opt in ledger_schema["options"] if "--workers" in opt["flags"])
    assert shelf_workers["type"] == "integer"
    assert ledger_workers["type"] == "integer"

    with pytest.raises(runtime.CliError) as exc_info:
        cli_parser.parse_args(["ledger", "sync", "--workers", "0"])
    assert exc_info.value.code == "USAGE"


def test_pnl_snapshot_self_heals_corrupt_parquet(tmp_path):
    pnl_dir = tmp_path / "pnl"
    pnl_dir.mkdir()
    (pnl_dir / "A1.json").write_text(json.dumps({"2020-01-01": 1.0, "2020-01-02": 2.0}), encoding="utf-8")
    snap = tmp_path / "snap.parquet"
    cutoffs = {"A1": "2021-01-01"}
    vals1, state1 = pnl_snapshot.training_half_sharpes(pnl_dir, snap, cutoffs, ["A1"])
    assert state1 == "rebuilt"
    assert "A1" in vals1

    # Corrupt existing parquet while adding a second alpha so incremental rebuild triggers.
    snap.write_bytes(b"corrupt-parquet-bytes")
    (pnl_dir / "A2.json").write_text(json.dumps({"2020-01-01": 1.0, "2020-01-02": 3.0}), encoding="utf-8")
    cutoffs["A2"] = "2021-01-01"
    vals2, state2 = pnl_snapshot.training_half_sharpes(pnl_dir, snap, cutoffs, ["A1", "A2"])
    assert state2 == "rebuilt"
    assert set(vals2) == {"A1", "A2"}


def test_superalpha_append_uses_lock_sidecar(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    path = superalpha.append_super_ledger({"alpha_id": "SA1", "status": "COMPLETE"})
    assert path.exists()
    assert Path(str(path) + ".lock").exists()


def test_sm_workers_concurrent_reads_uses_worker_sessions_and_prioritizes_auth(monkeypatch):
    source = requests.Session()
    seen = set()
    lock = threading.Lock()
    try:
        def _probe(s):
            with lock:
                seen.add(id(s))
            return "ok"

        out = sm_workers._run_concurrent_reads(source, {"a": _probe, "b": _probe}, max_workers=2)
        assert out == {"a": ("ok", None), "b": ("ok", None)}
        assert id(source) not in seen
    finally:
        source.close()

    # Phase 1 deferred metrics must not drop AuthError raised by checks.
    assert isinstance(
        ml.pick_priority_error(ml.ServiceError("slow"), ml.AuthError("expired")),
        ml.AuthError,
    )
    assert isinstance(
        ml.pick_priority_error(ml.AuthError("expired"), ml.CaptchaRequired("captcha")),
        ml.CaptchaRequired,
    )


def test_summary_sharpe_tie_breaking_parity_between_indexed_and_fallback(tmp_path, monkeypatch):
    """Fallback summarize and cmd_ledger_list match SQLite list_entries on Sharpe ties and missing metrics."""
    path = tmp_path / "alpha-registry.jsonl"
    rows = [
        {
            "key": "T_LOW_FIT",
            "alpha_id": "T_LOW_FIT",
            "status": "COMPLETE",
            "expression": "rank(close)",
            "verdict": "watch",
            "idea": "tie-check",
            "family": "price",
            "metrics": {"sharpe": 1.5, "fitness": 1.1},
        },
        {
            "key": "T_NO_FIT",
            "alpha_id": "T_NO_FIT",
            "status": "COMPLETE",
            "expression": "rank(open)",
            "verdict": "watch",
            "idea": "tie-check",
            "family": "price",
            "metrics": {"sharpe": 1.5},
        },
        {
            "key": "T_HIGH_FIT_1",
            "alpha_id": "T_HIGH_FIT_1",
            "status": "COMPLETE",
            "expression": "rank(high)",
            "verdict": "candidate",
            "idea": "tie-check",
            "family": "price",
            "metrics": {"sharpe": 1.5, "fitness": 2.4},
        },
        {
            "key": "T_HIGH_FIT_2",
            "alpha_id": "T_HIGH_FIT_2",
            "status": "COMPLETE",
            "expression": "rank(low)",
            "verdict": "candidate",
            "idea": "tie-check",
            "family": "price",
            "metrics": {"sharpe": 1.5, "fitness": 2.4},
        },
        {
            "key": "T_MISSING_SHARPE_WITH_FIT",
            "alpha_id": "T_MISSING_SHARPE_WITH_FIT",
            "status": "COMPLETE",
            "expression": "rank(volume)",
            "verdict": "watch",
            "idea": "tie-check",
            "metrics": {"fitness": 0.9},
        },
        {
            "key": "T_MISSING_BOTH_1",
            "alpha_id": "T_MISSING_BOTH_1",
            "status": "COMPLETE",
            "expression": "rank(vwap)",
            "verdict": "watch",
            "idea": "tie-check",
            "metrics": {},
        },
        {
            "key": "T_MISSING_BOTH_2",
            "alpha_id": "T_MISSING_BOTH_2",
            "status": "COMPLETE",
            "expression": "rank(returns)",
            "verdict": "watch",
            "idea": "tie-check",
            "metrics": {},
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    expected_order = [
        "T_HIGH_FIT_1",
        "T_HIGH_FIT_2",
        "T_LOW_FIT",
        "T_NO_FIT",
        "T_MISSING_SHARPE_WITH_FIT",
        "T_MISSING_BOTH_1",
        "T_MISSING_BOTH_2",
    ]

    direct_summary = alpha_registry.summarize(rows)
    assert [item["alpha_id"] for item in direct_summary["best"]] == expected_order

    args = argparse.Namespace(
        registry=str(path), field=None, mechanism=None, idea=None, expression=None,
        regex=False, all_fields=None, verdict=None, min_fitness=None,
        family=None, min_sharpe=None, limit=0, format="json",
    )
    indexed_doc = ledger.cmd_ledger_list(args, None)

    from contextlib import nullcontext
    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "indexed_registry", lambda *_a, **_kw: nullcontext(None))
        fallback_doc = ledger.cmd_ledger_list(args, None)

    assert [item["alpha_id"] for item in indexed_doc["summary"]["best"]] == expected_order
    assert indexed_doc == fallback_doc

    # Also verify Python-filtered list_entries delegates without re-parsing filters.
    calls = 0
    real_normalize = alpha_registry.normalize_query_filters

    def _counting_normalize(**kwargs):
        nonlocal calls
        calls += 1
        return real_normalize(**kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(alpha_registry, "normalize_query_filters", _counting_normalize)
        with alpha_registry.indexed_registry(path) as index:
            assert index is not None
            filtered = index.list_entries(expression="rank(", regex=False)
    assert calls == 1
    assert [item["alpha_id"] for item in filtered["summary"]["best"]] == expected_order


def test_alpha_registry_nonfinite_overflow_shared_legs_and_iterator_verdicts(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from research_app import ledger

    path = tmp_path / "alpha-registry.jsonl"
    raw_rows = [
        {"key": "VALID", "alpha_id": "VALID", "expression": "rank(close)", "verdict": "candidate",
         "metrics": {"sharpe": 1.8, "fitness": 1.1}},
        {"key": "BOOL", "alpha_id": "BOOL", "expression": "rank(open)", "verdict": "candidate",
         "metrics": {"sharpe": True, "fitness": True}},
        {"key": "HUGE", "alpha_id": "HUGE", "expression": "rank(high)", "verdict": "candidate",
         "metrics": {"sharpe": 10**400, "fitness": 10**20}},
        {"key": "STR", "alpha_id": "STR", "expression": "rank(low)", "verdict": "watch",
         "metrics": {"sharpe": "bad", "fitness": "1.5"}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in raw_rows) + "\n", encoding="utf-8")

    # Pure-SQL vs fallback parity on bool, huge int / overflow, and string metrics.
    for extra in ({"min_fitness": 0.5}, {"min_sharpe": 0.5}, {"min_fitness": None, "min_sharpe": None}):
        args = argparse.Namespace(
            registry=str(path), field=None, mechanism=None, idea=None, expression=None,
            regex=False, all_fields=None, verdict=iter(["candidate"]), family=None,
            limit=0, format="json", min_fitness=extra.get("min_fitness"), min_sharpe=extra.get("min_sharpe"),
        )
        indexed_doc = ledger.cmd_ledger_list(args, None)
        args_fb = argparse.Namespace(**{**vars(args), "verdict": iter(["candidate"])})
        with monkeypatch.context() as mp:
            mp.setattr(alpha_registry, "indexed_registry", lambda *_a, **_kw: nullcontext(None))
            fallback_doc = ledger.cmd_ledger_list(args_fb, None)
        assert indexed_doc == fallback_doc
        if extra.get("min_fitness") is not None or extra.get("min_sharpe") is not None:
            assert [e["alpha_id"] for e in indexed_doc["entries"]] == ["VALID"]

    # find_entries rejects NaN/inf metrics and NaN thresholds cleanly.
    mem_entries = [
        {"key": "OK", "alpha_id": "OK", "expression": "rank(close)", "metrics": {"fitness": 1.0, "sharpe": 1.5}},
        {"key": "NAN", "alpha_id": "NAN", "expression": "rank(open)",
         "metrics": {"fitness": float("nan"), "sharpe": float("inf")}},
    ]
    assert [e["alpha_id"] for e in alpha_registry.find_entries(mem_entries, min_fitness=0.5)] == ["OK"]
    assert [e["alpha_id"] for e in alpha_registry.find_entries(mem_entries, min_sharpe=0.5)] == ["OK"]
    assert alpha_registry.find_entries(mem_entries, min_fitness=float("nan")) == []

    # shared_legs excludes target even when programmatic dicts omit "key".
    unkeyed = [
        {"alpha_id": "A1", "expression": "a = rank(close); b = rank(open); a + b"},
        {"alpha_id": "A2", "expression": "x = rank(close); y = rank(volume); x + y"},
    ]
    matches = alpha_registry.shared_legs(unkeyed, "A1")
    assert [row["alpha_id"] for row in matches] == ["A2"]


