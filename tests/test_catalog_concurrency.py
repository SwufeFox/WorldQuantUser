#!/usr/bin/env python3
"""Unit tests for bounded concurrent catalog fetching and fast Parquet cache I/O."""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cache_store
import field_index
import machine_lib as ml
import research_paths
from brain_core import catalog as core_catalog
from brain_core import transport as core_transport
from research_app import catalog as cli_catalog
from research_app import docs_reader
from research_app import runtime


def _make_dataset(index):
    ds_id = f"ds_{index:02d}"
    return {
        "id": ds_id,
        "name": f"Dataset {index:02d}",
        "category": {"id": "fundamental", "name": "Fundamental"},
        "coverage": 0.9,
        "alphaCount": 5,
        "fieldCount": 10,
        "valueScore": 5.0,
    }


def _make_field(ds_id, index, *, coverage=0.85):
    return {
        "id": f"{ds_id}_f_{index:02d}",
        "description": f"Synthetic signal {index} in {ds_id}",
        "type": "MATRIX",
        "coverage": coverage,
        "dateCoverage": 0.9,
        "alphaCount": 1,
        "userCount": 1,
        "pyramidMultiplier": 1.2,
    }


class _ConcurrencyTracker:
    """Track in-flight worker concurrency with a deterministic overlap window."""

    def __init__(self, sleep_seconds=0.03):
        self.sleep_seconds = sleep_seconds
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.calls = []

    def enter(self, key):
        with self._lock:
            self.in_flight += 1
            if self.in_flight > self.max_in_flight:
                self.max_in_flight = self.in_flight
            self.calls.append(key)

    def leave(self):
        with self._lock:
            self.in_flight -= 1

    @contextmanager
    def track(self, key, *, delay=None):
        self.enter(key)
        try:
            time.sleep(self.sleep_seconds if delay is None else delay)
            yield
        finally:
            self.leave()


class ConcurrentCatalogFetchTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        env = mock.patch.dict(
            os.environ,
            {research_paths.ENV_VAR: workspace.name, "BRAIN_USERNAME": "concurrent-user"},
        )
        env.start()
        self.addCleanup(env.stop)
        self.session = SimpleNamespace(auth=("concurrent-user", "placeholder"))

    def test_fetch_catalog_concurrent_bounds_workers_and_preserves_order(self):
        tracker = _ConcurrencyTracker(sleep_seconds=0.025)
        items = list(range(14))

        def worker(item):
            # Reverse sleep so later items finish earlier, exercising ordering.
            delay = 0.04 - (item % 6) * 0.004
            with tracker.track(item, delay=delay):
                return f"res-{item}"

        results = ml.fetch_catalog_concurrent(items, worker, max_workers=4)
        self.assertEqual(results, [f"res-{item}" for item in items])
        self.assertGreater(tracker.max_in_flight, 1, "expected concurrent execution, not serial")
        self.assertLessEqual(tracker.max_in_flight, 4)

    def test_cmd_catalog_find_runs_concurrently_and_preserves_deterministic_order(self):
        datasets = [_make_dataset(i) for i in range(12)]
        tracker = _ConcurrencyTracker(sleep_seconds=0.03)

        def get_datafields(_access, **kwargs):
            ds_id = kwargs["dataset_id"]
            idx = int(ds_id.split("_")[1])
            # Later datasets finish faster to verify deterministic output order.
            delay = 0.05 - (idx % 6) * 0.005
            with tracker.track(ds_id, delay=delay):
                kwargs["report"].update(complete=True, hit=False)
                return [_make_field(ds_id, 0, coverage=0.80 + idx * 0.01)]

        args = argparse.Namespace(
            query="signal", dataset=None, min_coverage=None, fuzzy=False,
            any_term=False, region="USA", universe="TOP3000", delay=1,
            instrument_type="EQUITY", limit=20, max_alpha_count=None,
            field_type=None, sort="relevance",
        )
        stderr = io.StringIO()
        sink = runtime.make_event_sink(stream=True, verbose=False)
        with mock.patch.object(sys, "stderr", stderr), \
                mock.patch.object(ml, "get_datasets", return_value=datasets), \
                mock.patch.object(ml, "get_datafields", side_effect=get_datafields):
            data = cli_catalog.cmd_catalog_find(args, sink)

        # Regression guard: fails if dataset fetches revert to serial execution.
        self.assertGreater(tracker.max_in_flight, 1)
        self.assertLessEqual(tracker.max_in_flight, core_catalog.DEFAULT_CATALOG_WORKERS)
        self.assertEqual(
            [row["dataset"] for row in data["discovery"]["catalogs"]],
            [ds["id"] for ds in datasets],
        )
        # Verify stderr JSON Lines events are well-formed and non-interleaved.
        lines = [line for line in stderr.getvalue().splitlines() if line.strip()]
        events = [json.loads(line) for line in lines]
        started = {ev["dataset"] for ev in events if ev.get("event") == "catalog_scan_started"}
        finished = {ev["dataset"] for ev in events if ev.get("event") == "catalog_scan_finished"}
        self.assertEqual(started, {ds["id"] for ds in datasets})
        self.assertEqual(finished, {ds["id"] for ds in datasets})

    def test_cmd_catalog_find_rate_limited_short_circuits_queued_datasets(self):
        datasets = [_make_dataset(i) for i in range(18)]
        started = []
        lock = threading.Lock()
        triggered = threading.Event()

        def get_datafields(_access, **kwargs):
            ds_id = kwargs["dataset_id"]
            with lock:
                started.append(ds_id)
            if ds_id == "ds_00":
                triggered.set()
                raise ml.RateLimited("throttled")
            triggered.wait(timeout=2.0)
            time.sleep(0.04)
            kwargs["report"].update(complete=True, hit=False)
            return [_make_field(ds_id, 0)]

        args = argparse.Namespace(
            query="signal", dataset=None, min_coverage=None, fuzzy=False,
            any_term=False, region="USA", universe="TOP3000", delay=1,
            instrument_type="EQUITY", limit=20, max_alpha_count=None,
            field_type=None, sort="relevance",
        )
        with mock.patch.object(ml, "get_datasets", return_value=datasets), \
                mock.patch.object(ml, "get_datafields", side_effect=get_datafields):
            data = cli_catalog.cmd_catalog_find(args, None)

        # Queued datasets beyond the initial active window must never start.
        self.assertLess(len(started), len(datasets))
        catalogs = data["discovery"]["catalogs"]
        self.assertEqual([c["dataset"] for c in catalogs], [ds["id"] for ds in datasets])
        self.assertEqual(catalogs[0]["error_code"], "RATE_LIMITED")
        not_scanned = [c for c in catalogs if c["state"] == "not_scanned"]
        self.assertTrue(not_scanned, "expected queued datasets to be marked not_scanned")
        self.assertTrue(all(c["error_code"] == "RATE_LIMITED" for c in not_scanned))
        self.assertFalse(data["discovery"]["complete"])

    def test_cmd_catalog_find_auth_error_aborts_immediately(self):
        datasets = [_make_dataset(i) for i in range(18)]
        started = []
        lock = threading.Lock()
        triggered = threading.Event()

        def get_datafields(_access, **kwargs):
            ds_id = kwargs["dataset_id"]
            with lock:
                started.append(ds_id)
            if ds_id == "ds_00":
                triggered.set()
                raise ml.AuthError("expired")
            triggered.wait(timeout=2.0)
            time.sleep(0.04)
            return [_make_field(ds_id, 0)]

        args = argparse.Namespace(
            query="signal", dataset=None, min_coverage=None, fuzzy=False,
            any_term=False, region="USA", universe="TOP3000", delay=1,
            instrument_type="EQUITY", limit=20, max_alpha_count=None,
            field_type=None, sort="relevance",
        )
        with mock.patch.object(ml, "get_datasets", return_value=datasets), \
                mock.patch.object(ml, "get_datafields", side_effect=get_datafields):
            with self.assertRaises(ml.AuthError):
                cli_catalog.cmd_catalog_find(args, None)
        self.assertLess(len(started), len(datasets))

    def test_fetch_all_fields_runs_concurrently_and_preserves_order(self):
        datasets = [_make_dataset(i) for i in range(12)]
        tracker = _ConcurrencyTracker(sleep_seconds=0.03)

        def get_datafields(_session, **kwargs):
            ds_id = kwargs["dataset_id"]
            idx = int(ds_id.split("_")[1])
            delay = 0.05 - (idx % 6) * 0.005
            with tracker.track(ds_id, delay=delay):
                kwargs["report"].update(complete=True, hit=False)
                return [_make_field(ds_id, 0), _make_field(ds_id, 1)]

        report = {}
        with mock.patch.object(ml, "get_datasets", side_effect=lambda _s, **kw: (kw["report"].update(complete=True, hit=False) or datasets)), \
                mock.patch.object(ml, "get_datafields", side_effect=get_datafields):
            fields = field_index.fetch_all_fields(self.session, report=report)

        self.assertGreater(tracker.max_in_flight, 1)
        self.assertLessEqual(tracker.max_in_flight, core_catalog.DEFAULT_CATALOG_WORKERS)
        expected_ds = [ds["id"] for ds in datasets]
        self.assertEqual(
            [row["dataset"] for row in report["catalogs"] if row["kind"] == "datafields"],
            expected_ds,
        )
        self.assertEqual(
            [f["id"] for f in fields],
            [f"{ds_id}_f_{j:02d}" for ds_id in expected_ds for j in (0, 1)],
        )
        self.assertEqual(report["state"], "verified")

    def test_cmd_catalog_virgin_and_scout_run_concurrently(self):
        datasets = [_make_dataset(i) for i in range(12)]

        for cmd_name, fn, extra in [
            (
                "virgin",
                cli_catalog.cmd_catalog_virgin,
                dict(max_ac=100, min_cov=0.65, limit_datasets=12, fields_per_dataset=4,
                     no_fields=False, include_meta=False, include_crowded=True,
                     exclude_datasets=None, categories=None),
            ),
            (
                "scout",
                cli_catalog.cmd_catalog_scout,
                dict(min_ac=0, max_ac=500, min_cov=0.60, limit_datasets=12, fields_per_dataset=4,
                     type_filter="ALL", include_crowded=True, include_meta=False,
                     categories=None, exclude_categories=None, include_all_categories=False,
                     exclude_datasets=None, include_known_bad=False, emit_spec=None,
                     neutralization="SUBINDUSTRY", decay=10, truncation=0.08,
                     backfill_window=63, label_prefix="scout"),
            ),
        ]:
            with self.subTest(cmd=cmd_name):
                tracker = _ConcurrencyTracker(sleep_seconds=0.03)

                def get_datafields(_access, _tracker=tracker, **kwargs):
                    ds_id = kwargs["dataset_id"]
                    with _tracker.track(ds_id):
                        return [_make_field(ds_id, 0)]

                args = argparse.Namespace(
                    region="USA", universe="TOP3000", delay=1, instrument_type="EQUITY", **extra
                )
                with mock.patch.object(ml, "get_datasets", return_value=datasets), \
                        mock.patch.object(ml, "get_datafields", side_effect=get_datafields):
                    result = fn(args, None)
                self.assertGreater(tracker.max_in_flight, 1)
                self.assertLessEqual(tracker.max_in_flight, core_catalog.DEFAULT_CATALOG_WORKERS)
                self.assertEqual(len(result["datasets"]), 12)
                self.assertTrue(all(ds.get("fields") for ds in result["datasets"]))

    def test_cmd_catalog_virgin_and_scout_parameter_parity_and_no_fields(self):
        datasets = [_make_dataset(0)]

        # 1. virgin --no-fields skips ml.get_datafields and ml.fetch_catalog_concurrent.
        virgin_no_fields_args = argparse.Namespace(
            region="USA", universe="TOP3000", delay=1, instrument_type="EQUITY",
            max_ac=100, min_cov=0.65, limit_datasets=15, fields_per_dataset=8,
            no_fields=True, include_meta=False, include_crowded=True,
            exclude_datasets=None, categories=None,
        )
        with mock.patch.object(ml, "get_datasets", return_value=datasets), \
                mock.patch.object(ml, "get_datafields") as mock_get_fields, \
                mock.patch.object(ml, "fetch_catalog_concurrent") as mock_concurrent:
            res = cli_catalog.cmd_catalog_virgin(virgin_no_fields_args, None)
        self.assertEqual(len(res["datasets"]), 1)
        self.assertNotIn("fields", res["datasets"][0])
        mock_get_fields.assert_not_called()
        mock_concurrent.assert_not_called()

        # 2. virgin uses limit=50 and min_cov - 0.15; scout uses limit=100 and min_cov - 0.10.
        boundary_fields = [
            {"id": "f_high", "type": "MATRIX", "coverage": 0.61, "alphaCount": 1, "pyramidMultiplier": 1.0},
            {"id": "f_mid", "type": "MATRIX", "coverage": 0.56, "alphaCount": 1, "pyramidMultiplier": 1.0},
            {"id": "f_low", "type": "MATRIX", "coverage": 0.54, "alphaCount": 1, "pyramidMultiplier": 1.0},
        ]
        virgin_limits = []

        def capture_virgin_fields(_access, **kwargs):
            virgin_limits.append(kwargs["limit"])
            return boundary_fields

        virgin_args = argparse.Namespace(
            region="USA", universe="TOP3000", delay=1, instrument_type="EQUITY",
            max_ac=100, min_cov=0.70, limit_datasets=15, fields_per_dataset=8,
            no_fields=False, include_meta=False, include_crowded=True,
            exclude_datasets=None, categories=None,
        )
        with mock.patch.object(ml, "get_datasets", return_value=datasets), \
                mock.patch.object(ml, "get_datafields", side_effect=capture_virgin_fields):
            virgin_res = cli_catalog.cmd_catalog_virgin(virgin_args, None)
        self.assertEqual(virgin_limits, [50])
        self.assertEqual([f["id"] for f in virgin_res["datasets"][0]["fields"]], ["f_high", "f_mid"])

        scout_limits = []

        def capture_scout_fields(_access, **kwargs):
            scout_limits.append(kwargs["limit"])
            return boundary_fields

        scout_args = argparse.Namespace(
            region="USA", universe="TOP3000", delay=1, instrument_type="EQUITY",
            min_ac=0, max_ac=500, min_cov=0.70, limit_datasets=12, fields_per_dataset=10,
            type_filter="ALL", include_crowded=True, include_meta=False,
            categories=None, exclude_categories=None, include_all_categories=False,
            exclude_datasets=None, include_known_bad=False, emit_spec=None,
            neutralization="SUBINDUSTRY", decay=10, truncation=0.08,
            backfill_window=63, label_prefix="scout",
        )
        with mock.patch.object(ml, "get_datasets", return_value=datasets), \
                mock.patch.object(ml, "get_datafields", side_effect=capture_scout_fields):
            scout_res = cli_catalog.cmd_catalog_scout(scout_args, None)
        self.assertEqual(scout_limits, [100])
        self.assertEqual([f["id"] for f in scout_res["datasets"][0]["fields"]], ["f_high"])

        # 3. Empty selected datasets skip ml.get_datafields for both commands.
        for fn, args in [(cli_catalog.cmd_catalog_virgin, virgin_args), (cli_catalog.cmd_catalog_scout, scout_args)]:
            with mock.patch.object(ml, "get_datasets", return_value=[]), \
                    mock.patch.object(ml, "get_datafields") as mock_empty_fields:
                empty_res = fn(args, None)
            self.assertEqual(empty_res["datasets"], [])
            mock_empty_fields.assert_not_called()

    def test_resolve_fields_by_id_point_lookups_and_fallback_run_concurrently(self):
        # Phase 1: point lookups run concurrently and preserve order.
        field_ids = [f"f_{i:02d}" for i in range(10)]
        tracker = _ConcurrencyTracker(sleep_seconds=0.03)

        def get_datafield(_session, field_id):
            idx = int(field_id.split("_")[1])
            with tracker.track(field_id, delay=0.04 - (idx % 5) * 0.005):
                return {"id": field_id, "type": "MATRIX"}

        args = argparse.Namespace(dataset=None, region="USA", universe="TOP3000", delay=1,
                                  instrument_type="EQUITY", limit=None)
        with mock.patch.object(ml, "get_datafield", side_effect=get_datafield):
            found, missing = cli_catalog._resolve_fields_by_id(self.session, args, field_ids)

        self.assertGreater(tracker.max_in_flight, 1)
        self.assertLessEqual(tracker.max_in_flight, core_catalog.DEFAULT_CATALOG_WORKERS)
        self.assertEqual([r["id"] for r in found], field_ids)
        self.assertEqual(missing, [])

        # Phase 2: fallback dataset scan runs concurrently and reports missing ids.
        datasets = [_make_dataset(i) for i in range(10)]
        fb_tracker = _ConcurrencyTracker(sleep_seconds=0.03)

        def get_datafields(_session, **kwargs):
            ds_id = kwargs["dataset_id"]
            with fb_tracker.track(ds_id):
                return [_make_field(ds_id, 0)]

        wanted = ["ds_02_f_00", "ds_07_f_00", "nonexistent_field"]
        with mock.patch.object(ml, "get_datafield", side_effect=ml.NotFound("missing")), \
                mock.patch.object(ml, "get_datasets", return_value=datasets), \
                mock.patch.object(ml, "get_datafields", side_effect=get_datafields):
            found2, missing2 = cli_catalog._resolve_fields_by_id(self.session, args, wanted)

        self.assertGreater(fb_tracker.max_in_flight, 1)
        self.assertLessEqual(fb_tracker.max_in_flight, core_catalog.DEFAULT_CATALOG_WORKERS)
        self.assertEqual([r["id"] for r in found2], ["ds_02_f_00", "ds_07_f_00"])
        self.assertEqual(missing2, ["nonexistent_field"])


class ThreadSafeSessionReaderTests(unittest.TestCase):
    def test_concurrent_lazy_login_and_single_relogin(self):
        first_session = SimpleNamespace(name="v1")
        second_session = SimpleNamespace(name="v2")
        login_calls = []
        login_lock = threading.Lock()

        def fake_load_session(**kwargs):
            with login_lock:
                login_calls.append(kwargs)
                call_num = len(login_calls)
            time.sleep(0.03)
            return first_session if call_num == 1 else second_session

        args = argparse.Namespace(no_cache=False, relogin=False)
        run = runtime.session_reader(args)

        barrier = threading.Barrier(6)
        with mock.patch.object(ml, "load_session", side_effect=fake_load_session):
            def initial_work(idx):
                barrier.wait()
                return run(lambda s: (idx, s.name))

            results = ml.fetch_catalog_concurrent(range(6), initial_work, max_workers=6)
            self.assertEqual(len(login_calls), 1)
            self.assertEqual(results, [(i, "v1") for i in range(6)])

            # Now all 6 workers hit AUTH_FAILED simultaneously on v1;
            # only ONE re-login should occur and all 6 should succeed on v2.
            relogin_barrier = threading.Barrier(6)

            def relogin_work(idx):
                def op(session):
                    if session is first_session:
                        relogin_barrier.wait()
                        raise ml.AuthError("expired cookie")
                    return (idx, session.name)

                return run(op)

            results2 = ml.fetch_catalog_concurrent(range(6), relogin_work, max_workers=6)
            self.assertEqual(len(login_calls), 2)
            self.assertEqual(login_calls[1], {"use_cache": False, "refresh": True})
            self.assertEqual(results2, [(i, "v2") for i in range(6)])


class FastParquetCacheTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        env = mock.patch.dict(
            os.environ,
            {research_paths.ENV_VAR: workspace.name, "BRAIN_USERNAME": "cache-user"},
        )
        env.start()
        self.addCleanup(env.stop)
        self.root = Path(workspace.name)

    def test_field_snapshot_skips_legacy_json_when_parquet_is_current(self):
        base = self.root / "sample.json"
        parquet = base.with_suffix(".parquet")
        rows = [_make_field("ds_00", i) for i in range(5)]
        entry = cache_store.build_entry("datafields", rows, ttl=3600, source="brain-api")
        core_catalog._write_datafield_parquet(parquet, entry)

        # Case 1: no legacy JSON file exists -> zero load_json calls.
        with mock.patch.object(cache_store, "load_json", side_effect=AssertionError("should not read legacy JSON")):
            info, doc = core_catalog._field_snapshot(base)
        self.assertTrue(info["present"])
        self.assertEqual(doc["payload"], rows)

        # Case 2: older legacy JSON file exists -> still zero load_json calls.
        cache_store.write_json_atomic(base, entry)
        older_ns = parquet.stat().st_mtime_ns - 5_000_000_000
        os.utime(base, ns=(older_ns, older_ns))
        with mock.patch.object(cache_store, "load_json", side_effect=AssertionError("should not read older legacy JSON")):
            info2, doc2 = core_catalog._field_snapshot(base)
        self.assertTrue(info2["present"])
        self.assertEqual(doc2["payload"], rows)

    def test_field_snapshot_falls_back_to_legacy_json_when_json_is_newer(self):
        base = self.root / "newer.json"
        parquet = base.with_suffix(".parquet")
        now = cache_store.utc_now()
        old_rows = [_make_field("ds_00", 0)]
        new_rows = [_make_field("ds_00", 1)]
        old_entry = cache_store.build_entry("datafields", old_rows, ttl=3600, source="brain-api",
                                            now=now - timedelta(minutes=5))
        new_entry = cache_store.build_entry("datafields", new_rows, ttl=3600, source="brain-api",
                                            now=now)
        core_catalog._write_datafield_parquet(parquet, old_entry)
        cache_store.write_json_atomic(base, new_entry)
        newer_ns = parquet.stat().st_mtime_ns + 5_000_000_000
        os.utime(base, ns=(newer_ns, newer_ns))

        info, doc = core_catalog._field_snapshot(base)
        self.assertEqual(info["path"], str(base))
        self.assertEqual(doc["payload"], new_rows)

    def test_cached_metadata_prepares_parquet_before_acquiring_file_lock(self):
        events = []
        orig_prepare = core_catalog._prepare_datafield_parquet
        orig_lock = cache_store.file_lock

        def traced_prepare(path, document):
            events.append("prepare")
            return orig_prepare(path, document)

        @contextmanager
        def traced_lock(path, *args, **kwargs):
            events.append("lock_enter")
            with orig_lock(path, *args, **kwargs):
                yield
            events.append("lock_exit")

        session = SimpleNamespace(auth=("cache-user", "placeholder"))
        rows = [_make_field("ds_00", 0)]
        with mock.patch.object(core_catalog, "_prepare_datafield_parquet", side_effect=traced_prepare), \
                mock.patch.object(cache_store, "file_lock", side_effect=traced_lock), \
                mock.patch.object(core_catalog, "_get_datafields", return_value=rows):
            out = ml.get_datafields(session, dataset_id="ds_00")

        self.assertEqual(out, rows)
        self.assertEqual(events, ["prepare", "lock_enter", "lock_exit"])


class CatalogPagesParallelTests(unittest.TestCase):
    def setUp(self):
        self.session = SimpleNamespace(auth=("parallel-user", "placeholder"))

    def test_catalog_pages_4367_fields_speedup_and_bounded_workers(self):
        total_rows = 4367
        page_size = 50
        all_rows = [{"id": f"f_{i:04d}", "type": "MATRIX"} for i in range(total_rows)]
        rtt = 0.025

        def seq_request(_session, _method, _path, params=None, **_kwargs):
            offset = (params or {}).get("offset", 0)
            limit = (params or {}).get("limit", page_size)
            time.sleep(rtt)
            return {"count": total_rows, "results": all_rows[offset:offset + limit]}

        with mock.patch.object(core_transport, "request_json", side_effect=seq_request):
            t0 = time.perf_counter()
            seq_rows = [
                row
                for batch in core_catalog._catalog_pages(
                    self.session, "/data-fields", keys=("datafields",),
                    page_size=page_size, max_workers=1,
                )
                for row in batch
            ]
            seq_elapsed = time.perf_counter() - t0

        tracker = _ConcurrencyTracker(sleep_seconds=rtt)

        def par_request(_session, _method, _path, params=None, **_kwargs):
            offset = (params or {}).get("offset", 0)
            limit = (params or {}).get("limit", page_size)
            with tracker.track(offset, delay=rtt):
                return {"count": total_rows, "results": all_rows[offset:offset + limit]}

        with mock.patch.object(core_transport, "request_json", side_effect=par_request):
            t0 = time.perf_counter()
            par_rows = [
                row
                for batch in core_catalog._catalog_pages(
                    self.session, "/data-fields", keys=("datafields",),
                    page_size=page_size,
                )
                for row in batch
            ]
            par_elapsed = time.perf_counter() - t0

        self.assertEqual(par_rows, seq_rows)
        self.assertEqual(len(par_rows), total_rows)
        self.assertGreaterEqual(tracker.max_in_flight, 2, "expected parallel execution, not sequential")
        self.assertLessEqual(tracker.max_in_flight, core_catalog.DEFAULT_CATALOG_WORKERS)
        self.assertLess(par_elapsed, seq_elapsed, f"expected parallel ({par_elapsed:.3f}s) < sequential ({seq_elapsed:.3f}s)")
        self.assertGreaterEqual(
            seq_elapsed / par_elapsed, 2.0,
            f"expected >=2.0x speedup, got {seq_elapsed / par_elapsed:.2f}x "
            f"(seq={seq_elapsed:.3f}s, par={par_elapsed:.3f}s)",
        )

    def test_catalog_pages_preserves_exact_order_across_all_endpoints(self):
        endpoints = [
            (
                "/data-fields",
                "results",
                [{"id": f"fld_{i:03d}", "description": f"d {i}", "type": "MATRIX"} for i in range(260)],
                50,
                lambda: core_catalog._get_datafields(self.session, dataset_id="ds_00"),
            ),
            (
                "/data-sets",
                "data-sets",
                [{"id": f"ds_{i:03d}", "name": f"Dataset {i}"} for i in range(230)],
                50,
                lambda: core_catalog._get_datasets(self.session),
            ),
            (
                "/operators",
                "operators",
                [{"name": f"op_{i:03d}", "category": "Time Series", "description": f"op {i}"} for i in range(215)],
                50,
                lambda: core_catalog._fetch_operators(self.session),
            ),
            (
                "/tutorials",
                "results",
                [
                    {
                        "id": f"sec-{i:03d}",
                        "title": f"Section {i}",
                        "pages": [{"id": f"page-{i:03d}", "title": f"Page {i}"}],
                    }
                    for i in range(210)
                ],
                50,
                lambda: docs_reader._fetch_catalog(self.session)["categories"],
            ),
        ]

        for path, key, rows, page_size, invoke in endpoints:
            with self.subTest(endpoint=path):
                tracker = _ConcurrencyTracker(sleep_seconds=0.02)

                def fake_request(
                    _session, _method, req_path, params=None,
                    _path=path, _page_size=page_size, _tracker=tracker, _rows=rows, _key=key,
                    **_kwargs,
                ):
                    self.assertEqual(req_path, _path)
                    offset = (params or {}).get("offset", 0)
                    limit = (params or {}).get("limit", _page_size)
                    page_idx = offset // limit
                    # Reverse delay so later pages finish earlier, verifying strict offset order.
                    delay = 0.04 - (page_idx % 6) * 0.005 if offset > 0 else 0.005
                    with _tracker.track(offset, delay=delay):
                        return {"count": len(_rows), _key: _rows[offset:offset + limit]}

                with mock.patch.object(core_transport, "request_json", side_effect=fake_request):
                    parallel_result = invoke()

                orig_pages = core_catalog._catalog_pages
                with mock.patch.object(core_transport, "request_json", side_effect=fake_request), \
                        mock.patch.object(
                            core_catalog,
                            "_catalog_pages",
                            side_effect=lambda *a, _orig=orig_pages, **kw: _orig(*a, **{**kw, "max_workers": 1}),
                        ), \
                        mock.patch.object(
                            ml,
                            "_catalog_pages",
                            side_effect=lambda *a, _orig=orig_pages, **kw: _orig(*a, **{**kw, "max_workers": 1}),
                        ):
                    sequential_result = invoke()

                self.assertEqual(parallel_result, sequential_result)
                self.assertGreater(tracker.max_in_flight, 1)
                self.assertLessEqual(tracker.max_in_flight, core_catalog.DEFAULT_CATALOG_WORKERS)

    def test_catalog_pages_integrity_checks_raise_service_error(self):
        page_size = 2
        base_rows = [{"id": f"r_{i}"} for i in range(8)]

        cases = [
            (
                "changed_count",
                lambda off: {"count": 9 if off == 4 else 8, "results": base_rows[off:off + page_size]},
            ),
            (
                "invalid_count_bool",
                lambda off: {"count": True, "results": base_rows[off:off + page_size]},
            ),
            (
                "duplicate_page",
                lambda off: {
                    "count": 8,
                    "results": base_rows[0:page_size] if off == 4 else base_rows[off:off + page_size],
                },
            ),
            (
                "truncated_middle_page",
                lambda off: {
                    "count": 8,
                    "results": base_rows[off:off + 1] if off == 2 else base_rows[off:off + page_size],
                },
            ),
            (
                "truncated_last_page",
                lambda off: {
                    "count": 8,
                    "results": base_rows[off:off + 1] if off == 6 else base_rows[off:off + page_size],
                },
            ),
            (
                "premature_empty_page",
                lambda off: {"count": 8, "results": [] if off == 4 else base_rows[off:off + page_size]},
            ),
            (
                "too_many_rows",
                lambda off: {
                    "count": 8,
                    "results": (
                        base_rows[off:off + page_size] + [{"id": "r_extra"}]
                        if off == 6
                        else base_rows[off:off + page_size]
                    ),
                },
            ),
            (
                "missing_collection",
                lambda off: {"count": 8} if off == 4 else {"count": 8, "results": base_rows[off:off + page_size]},
            ),
            (
                "non_dict_row",
                lambda off: {
                    "count": 8,
                    "results": ["bad-row"] if off == 4 else base_rows[off:off + page_size],
                },
            ),
        ]

        for name, responder in cases:
            with self.subTest(case=name):
                def fake_request(_session, _method, _path, params=None, _responder=responder, **_kwargs):
                    return _responder((params or {}).get("offset", 0))

                with mock.patch.object(core_transport, "request_json", side_effect=fake_request):
                    with self.assertRaises(ml.ServiceError):
                        list(core_catalog._catalog_pages(self.session, "/data-fields", page_size=page_size))

    def test_catalog_pages_propagates_exact_error_types_and_cancels_remaining(self):
        error_cases = [
            ml.RateLimited("throttled", retry_after=1.0),
            ml.AuthError("expired"),
            ml.PermissionDenied("denied"),
            ml.NotFound("missing"),
            ml.ServiceError("boom"),
        ]
        total_pages = 20
        page_size = 10
        total_rows = total_pages * page_size

        for exc in error_cases:
            with self.subTest(error=type(exc).__name__):
                started = []
                in_flight = [0]
                lock = threading.Lock()

                def fake_request(
                    _session, _method, _path, params=None,
                    _lock=lock, _started=started, _in_flight=in_flight, _exc=exc,
                    **_kwargs,
                ):
                    offset = (params or {}).get("offset", 0)
                    with _lock:
                        _started.append(offset)
                        _in_flight[0] += 1
                    try:
                        if offset == 0:
                            return {"count": total_rows, "results": [{"id": f"r_{i}"} for i in range(page_size)]}
                        if offset == page_size * 2:
                            raise _exc
                        time.sleep(0.03)
                        return {
                            "count": total_rows,
                            "results": [{"id": f"r_{offset + i}"} for i in range(page_size)],
                        }
                    finally:
                        with _lock:
                            _in_flight[0] -= 1

                with mock.patch.object(core_transport, "request_json", side_effect=fake_request):
                    with self.assertRaises(type(exc)) as ctx:
                        list(core_catalog._catalog_pages(self.session, "/data-fields", page_size=page_size))

                self.assertIs(ctx.exception, exc)
                self.assertLess(len(started), total_pages, "queued pages should be cancelled after error")
                self.assertEqual(in_flight[0], 0, "in-flight requests must finish before re-raising")

    def test_catalog_pages_propagates_deadline_and_max_retries(self):
        deadline = time.monotonic() + 30.0
        seen_kwargs = []
        lock = threading.Lock()

        def fake_request(_session, _method, _path, params=None, **kwargs):
            offset = (params or {}).get("offset", 0)
            with lock:
                seen_kwargs.append((offset, dict(kwargs)))
            return {
                "count": 250,
                "results": [{"id": f"r_{offset + i}"} for i in range(50)],
            }

        with mock.patch.object(core_transport, "request_json", side_effect=fake_request):
            pages = list(core_catalog._catalog_pages(
                self.session, "/data-fields", page_size=50, deadline=deadline,
            ))

        self.assertEqual(len(pages), 5)
        self.assertEqual(len(seen_kwargs), 5)
        for _offset, kw in seen_kwargs:
            self.assertEqual(kw, {"deadline": deadline, "max_retries": 1})

    def test_catalog_pages_early_exit_cancels_pending_and_leaks_no_threads(self):
        total_pages = 24
        page_size = 50
        total_rows = total_pages * page_size
        started = []
        in_flight = 0
        lock = threading.Lock()

        def fake_request(_session, _method, _path, params=None, **_kwargs):
            nonlocal in_flight
            offset = (params or {}).get("offset", 0)
            with lock:
                started.append(offset)
                in_flight += 1
            try:
                if offset > 0:
                    time.sleep(0.025)
                return {
                    "count": total_rows,
                    "results": [{"id": f"r_{offset + i}", "type": "MATRIX"} for i in range(page_size)],
                }
            finally:
                with lock:
                    in_flight -= 1

        # 1. Explicit generator close after 2 pages cancels remaining pages and leaves no threads.
        threads_before = threading.active_count()
        with mock.patch.object(core_transport, "request_json", side_effect=fake_request):
            gen = core_catalog._catalog_pages(self.session, "/data-fields", page_size=page_size)
            p0 = next(gen)
            p1 = next(gen)
            gen.close()

        self.assertEqual(len(p0), page_size)
        self.assertEqual(len(p1), page_size)
        self.assertLess(len(started), total_pages)
        self.assertEqual(in_flight, 0)
        self.assertLessEqual(threading.active_count(), threads_before)

        # 2. _get_datasets and _get_datafields with limit=60 stop early cleanly.
        for fn in (
            lambda: core_catalog._get_datasets(self.session, limit=60),
            lambda: core_catalog._get_datafields(self.session, dataset_id="ds_00", limit=60),
        ):
            started.clear()
            with mock.patch.object(core_transport, "request_json", side_effect=fake_request):
                rows = fn()
            self.assertEqual(len(rows), 60)
            self.assertLess(len(started), total_pages)
            self.assertEqual(in_flight, 0)

        # 3. Stopping on page 0 never spawns ThreadPoolExecutor.
        with mock.patch.object(core_transport, "request_json", side_effect=fake_request), \
                mock.patch.object(core_catalog, "ThreadPoolExecutor", side_effect=AssertionError("unexpected pool")):
            rows = core_catalog._get_datafields(self.session, dataset_id="ds_00", limit=10)
        self.assertEqual(len(rows), 10)

    def test_catalog_pages_sequential_fallback_without_thread_pool(self):
        # 1. Page 0 omits `count` -> sequential pagination using `next`.
        no_count_pages = [
            {"next": "page2", "results": [{"id": "a"}, {"id": "b"}]},
            {"next": "page3", "results": [{"id": "c"}, {"id": "d"}]},
            {"next": None, "results": [{"id": "e"}]},
        ]

        def no_count_request(_session, _method, _path, params=None, **_kwargs):
            offset = (params or {}).get("offset", 0)
            return no_count_pages[offset // 2]

        with mock.patch.object(core_transport, "request_json", side_effect=no_count_request), \
                mock.patch.object(core_catalog, "ThreadPoolExecutor", side_effect=AssertionError("unexpected pool")):
            rows = [r for b in core_catalog._catalog_pages(self.session, "/data-sets") for r in b]
        self.assertEqual([r["id"] for r in rows], ["a", "b", "c", "d", "e"])

        # 2. Only one remaining page -> no thread pool.
        two_page_rows = [{"id": f"r_{i}"} for i in range(80)]

        def two_page_request(_session, _method, _path, params=None, **_kwargs):
            offset = (params or {}).get("offset", 0)
            return {"count": 80, "results": two_page_rows[offset:offset + 50]}

        with mock.patch.object(core_transport, "request_json", side_effect=two_page_request), \
                mock.patch.object(core_catalog, "ThreadPoolExecutor", side_effect=AssertionError("unexpected pool")):
            rows2 = [r for b in core_catalog._catalog_pages(self.session, "/data-fields", page_size=50) for r in b]
        self.assertEqual(rows2, two_page_rows)

        # 3. max_workers=1 -> no thread pool even with many pages.
        many_rows = [{"id": f"m_{i}"} for i in range(200)]

        def many_request(_session, _method, _path, params=None, **_kwargs):
            offset = (params or {}).get("offset", 0)
            return {"count": 200, "results": many_rows[offset:offset + 50]}

        with mock.patch.object(core_transport, "request_json", side_effect=many_request), \
                mock.patch.object(core_catalog, "ThreadPoolExecutor", side_effect=AssertionError("unexpected pool")):
            rows3 = [
                r
                for b in core_catalog._catalog_pages(
                    self.session, "/data-fields", page_size=50, max_workers=1,
                )
                for r in b
            ]
        self.assertEqual(rows3, many_rows)


if __name__ == "__main__":
    unittest.main()
