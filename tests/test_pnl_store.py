"""Regression coverage for committed daily PnL and its analysis readers."""

from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import pytest

import cache_store
import machine_lib as ml
import pnl_store
from research_app import pnl_snapshot
from tools import cluster_ledger


def test_compaction_uses_manifest_and_never_resurrects_replaced_dates(tmp_path):
    root = tmp_path / "pnl"
    pnl_store.write_pnl(root, "A", {"2020-01-01": 1}, {"complete": True})
    pnl_store.maybe_compact(root, force=True)
    pnl_store.write_pnl(root, "A", {"2021-01-01": 2}, {"complete": True})
    pnl_store.write_pnl(root, "B", {}, {"complete": True})
    cache_store.write_json_atomic(root / "A.json", {"2020-01-01": 5})
    cache_store.write_json_atomic(root / "B.json", {"2020-01-01": 5})
    orphan = pnl_store._publish_recordset_frame(root, {"A": {"2020-01-01": 99.0}})

    assert pnl_snapshot.load_series_map(root, end_day="2021-01-01") == {}
    assert pnl_snapshot.load_series_map(root) == {"A": {"2021-01-01": 2}}
    with mock.patch.object(pnl_store, "_publish_frame", side_effect=OSError("write interrupted")):
        with pytest.raises(OSError, match="write interrupted"):
            pnl_store.maybe_compact(root, force=True)
    assert pnl_snapshot.load_series_map(root) == {"A": {"2021-01-01": 2}}

    assert pnl_store.maybe_compact(root, force=True)["deltas_merged"] == 2
    assert orphan.exists()
    with pnl_store.backup_members(root) as members:
        assert len(members) == 1
        assert (root / members[0]).is_file()
        assert orphan.relative_to(root) not in members
    assert pnl_store.read_pnl(root, "B") == {}
    assert ml.pnl_cache_status(root, "B")["complete"] is True
    assert pnl_snapshot.load_series_map(root) == {"A": {"2021-01-01": 2}}


def test_compaction_sorts_output_and_verifies_in_single_streaming_pass(tmp_path, monkeypatch):
    import polars as pl

    root = tmp_path / "pnl"
    # Write out of alpha_id and day order across separate deltas so compaction must merge and sort.
    series = {
        "alpha-3": {"2020-01-03": 3.0, "2020-01-01": 1.0, "2020-01-02": 2.0},
        "alpha-1": {"2020-01-02": 12.0, "2020-01-01": 11.0, "2020-01-03": 13.0},
        "alpha-2": {"2020-01-01": 21.0, "2020-01-02": 22.0},
        "alpha-0": {},
    }
    for alpha_id in ("alpha-3", "alpha-1", "alpha-2", "alpha-0"):
        pnl_store.write_pnl(root, alpha_id, series[alpha_id], {"complete": True})

    # Force small streaming chunks so individual alpha series span batch boundaries.
    monkeypatch.setattr(pnl_store, "_COMPACTION_VERIFY_CHUNK_ROWS", 2)
    with mock.patch.object(pnl_store, "_read_records", wraps=pnl_store._read_records) as read_spy, \
            mock.patch.object(pl, "scan_parquet", wraps=pl.scan_parquet) as scan_spy, \
            mock.patch.object(pnl_store, "_digest", wraps=pnl_store._digest) as digest_spy:
        report = pnl_store.maybe_compact(root, force=True)

    assert report["compacted"] is True
    base_path = Path(report["base_path"])
    # Compaction verification must not fall back to multi-pass _read_records / is_in scanning.
    read_spy.assert_not_called()
    target_scans = [call for call in scan_spy.call_args_list if Path(call.args[0]) == base_path]
    assert len(target_scans) == 1
    assert digest_spy.call_count == len(series)

    # Compacted base file must be sorted by (alpha_id, day).
    frame = pl.read_parquet(base_path)
    actual_order = list(zip(frame["alpha_id"].to_list(), frame["day"].to_list()))
    assert actual_order == sorted(actual_order)
    assert pnl_snapshot.load_series_map(root) == {k: v for k, v in series.items() if v}
    assert pnl_store.read_pnl(root, "alpha-0") == {}


def test_compaction_rejects_corrupted_zero_point_alpha_and_cleans_up(tmp_path):
    import sqlite3

    root = tmp_path / "pnl"
    pnl_store.write_pnl(root, "A", {"2020-01-01": 1.0}, {"complete": True})
    pnl_store.write_pnl(root, "EMPTY", {}, {"complete": True})

    db_path = root / "meta.sqlite"
    with sqlite3.connect(db_path) as conn:
        before_files = dict(conn.execute("SELECT alpha_id, delta_file FROM pnl_evidence").fetchall())
        conn.execute("UPDATE pnl_evidence SET data_sha256 = ? WHERE alpha_id = ?", ("bad-digest", "EMPTY"))

    with pytest.raises(cache_store.CacheError):
        pnl_store.maybe_compact(root, force=True)

    assert list(root.glob("base-*.parquet")) == []
    with sqlite3.connect(db_path) as conn:
        after_files = dict(conn.execute("SELECT alpha_id, delta_file FROM pnl_evidence").fetchall())
    assert after_files == before_files

    # Restore digest but corrupt format.
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE pnl_evidence SET data_sha256 = ?, format = ? WHERE alpha_id = ?",
            (pnl_store._digest({}), "wrong.format", "EMPTY"),
        )
    with pytest.raises(cache_store.CacheError):
        pnl_store.maybe_compact(root, force=True)
    assert list(root.glob("base-*.parquet")) == []


@pytest.mark.parametrize("mode", ["drop_row", "corrupt_value", "duplicate_row", "unsorted_split"])
def test_compaction_verification_failure_leaves_manifest_unchanged_and_unlinks_target(tmp_path, mode):
    import sqlite3
    import polars as pl

    root = tmp_path / "pnl"
    pnl_store.write_pnl(root, "A", {"2020-01-01": 1.0, "2020-01-02": 2.0}, {"complete": True})
    pnl_store.write_pnl(root, "B", {"2020-01-01": 3.0}, {"complete": True})

    db_path = root / "meta.sqlite"
    with sqlite3.connect(db_path) as conn:
        before_files = dict(conn.execute("SELECT alpha_id, delta_file FROM pnl_evidence").fetchall())

    original_publish = pnl_store._publish_frame

    def tampered_publish(frame, target):
        df = frame.collect() if isinstance(frame, pl.LazyFrame) else frame
        if mode == "drop_row":
            df = df.slice(0, df.height - 1)
        elif mode == "corrupt_value":
            df = df.with_columns(
                pl.when(pl.col("alpha_id") == "A").then(pl.col("pnl") + 1.0).otherwise(pl.col("pnl")).alias("pnl")
            )
        elif mode == "duplicate_row":
            df = pl.concat([df, df.slice(0, 1)])
        elif mode == "unsorted_split":
            # Interleave A, B, A so alpha A is split across non-contiguous runs.
            df = pl.DataFrame(
                {"alpha_id": ["A", "B", "A"], "day": ["2020-01-01", "2020-01-01", "2020-01-02"], "pnl": [1.0, 3.0, 2.0]},
                schema={"alpha_id": pl.String, "day": pl.String, "pnl": pl.Float64},
            )
        return original_publish(df, target)

    with mock.patch.object(pnl_store, "_publish_frame", side_effect=tampered_publish):
        with pytest.raises(cache_store.CacheError):
            pnl_store.maybe_compact(root, force=True)

    assert list(root.glob("base-*.parquet")) == []
    with sqlite3.connect(db_path) as conn:
        after_files = dict(conn.execute("SELECT alpha_id, delta_file FROM pnl_evidence").fetchall())
    assert after_files == before_files
    assert pnl_snapshot.load_series_map(root) == {
        "A": {"2020-01-01": 1.0, "2020-01-02": 2.0},
        "B": {"2020-01-01": 3.0},
    }


def test_migration_preserves_current_and_previous_digest_bound_evidence(tmp_path):
    root = tmp_path / "pnl"
    archive = tmp_path / "archive"
    for alpha_id in ("A", "B", "C"):
        data = {"2020-01-01": 1}
        cache_store.write_json_atomic(root / f"{alpha_id}.json", data)
        proof = {"format": ml._PNL_EVIDENCE_FORMAT, "alpha_id": alpha_id,
                 "complete": True, "data_sha256": ml._pnl_digest(data), "as_of": "2025-01-01"}
        cache_store.write_json_atomic(root / ".meta" / f"{alpha_id}.json",
                                      {**proof, "data_sha256": "unrelated", "previous": proof if alpha_id == "A" else None})
    assert pnl_store.migrate_legacy_pnl_dir(root, archive_dir=archive, dry_run=True)["migrated"] == 3
    assert not (root / "meta.sqlite").exists()
    pnl_store.write_pnl(root, "C", {"2020-01-01": 3}, {"complete": True})

    cache_store.write_json_atomic(archive / "B.json", {"keep": 7})
    migrated = pnl_store.migrate_legacy_pnl_dir(root, archive_dir=archive)
    assert migrated["migrated"] == 2
    assert migrated["archive_conflicts"] == 1
    assert cache_store.load_json(archive / "B.json")[0] == {"keep": 7}
    assert (root / "B.json").exists()
    assert ml.pnl_cache_status(root, "A")["complete"] is True
    assert ml.pnl_cache_status(root, "B")["complete"] is None
    assert pnl_store.read_pnl(root, "C") == {"2020-01-01": 3}
    assert (root / "C.json").exists()
    assert (archive / ".meta" / "A.json").is_file()
    assert (archive / "A.json").is_file()
    assert pnl_store.migrate_legacy_pnl_dir(root, archive_dir=archive)["migrated"] == 0


def test_yearly_stability_and_clustering_read_committed_pnl(tmp_path):
    root = tmp_path / "pnl"
    cutoff = "2022-01-01"
    start = date(2019, 1, 1)
    days = [(start + timedelta(days=offset)).isoformat() for offset in range(3 * 366)]
    series = {day: (-1) ** index + (0.25 if day < cutoff else -1000)
              for index, day in enumerate(days)}
    pnl_store.write_pnl(root, "A", series, {"complete": True, "as_of": "2025-01-01"})
    rows = [{"alpha_id": "A", "train_start": start.isoformat(), "test_start": cutoff}]
    [yearly] = pnl_snapshot.yearly_train_batch(rows, root)
    assert yearly["state"] == "pass"
    assert [entry["year"] for entry in yearly["years"]] == [2019, 2020, 2021]
    assert min(entry["sharpe"] for entry in yearly["years"]) > 0

    cutoffs = {"A": cutoff}
    path = tmp_path / "train.parquet"
    training, state = pnl_snapshot.training_half_sharpes(root, path, cutoffs, cutoffs)
    assert state == "rebuilt"
    assert min(training["A"]) > 0
    pnl_store.maybe_compact(root, force=True)
    warm, state = pnl_snapshot.training_half_sharpes(root, path, cutoffs, cutoffs)
    assert state == "hit"
    assert tuple(warm["A"]) == training["A"]
    with mock.patch.object(ml, "fetch_daily_pnl", side_effect=AssertionError("unexpected fetch")):
        assert cluster_ledger.load_pnls(None, ["A"], root) == ({"A": series}, [])


def test_reports_use_committed_returns_over_stale_json_and_keep_legacy_peers(tmp_path, monkeypatch):
    from research_app import alphas, book_state, ledger

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    root = tmp_path / "pnl"
    days = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(240)]
    first = {day: (-1.0) ** i for i, day in enumerate(days)}
    second = {day: (-1.0) ** (i // 2) for i, day in enumerate(days)}
    mirror = {day: -value for day, value in first.items()}
    pnl_store.write_pnl_many(root, [("A", first, {"complete": True}), ("C", mirror, {"complete": True})])
    cache_store.write_json_atomic(root / "A.json", second)
    cache_store.write_json_atomic(root / "B.json", second)
    entries = [{"alpha_id": aid, "status": "ACTIVE" if aid != "C" else "COMPLETE"} for aid in "ABC"]
    evidence = book_state.describe_book(entries)["pnl"]
    assert evidence["complete_ids"] == ["A"]
    assert evidence["unknown_ids"] == ["B"]
    assert ledger._ask_select(entries, "has=pnl,status=COMPLETE") == [entries[2]]
    assert ledger._ask_matrix(entries, "none", 200)["largest"]["r"] == -1.0
    assert ledger._ask_factor(entries, ["A"], 200)["at_or_above_threshold"] == ["C"]
    assert ledger._book_marginals(entries) == {"A": 0.0, "B": 0.0, "C": 0.0}
    gate = alphas._local_book_gate("C", entries)
    assert (gate["peer"], gate["max"], gate["peers"]) == ("A", -1.0, 2)
    incomplete = alphas._local_book_gate("C", [entries[1], {"alpha_id": "D", "status": "ACTIVE"}])
    assert incomplete["verdict"] == "unknown" and incomplete["unmeasured"] == 1

    # An unreadable committed generation must never resurrect the older JSON.
    with pnl_store.backup_members(root) as members:
        committed = root / members[0]
    committed.unlink()
    unavailable = book_state.describe_book(entries)["pnl"]
    assert unavailable["missing_ids"] == ["A"]
    assert ledger._ask_matrix(entries, "none", 200)["missing_pnl"] == ["A", "C"]
    assert ledger._ask_select(entries, "has!=pnl") == [entries[0], entries[2]]


def test_batch_status_rechecks_values_and_manifest_after_replacement(tmp_path):
    root = tmp_path / "pnl"
    first = {"2020-01-01": 1.0}
    changed = {"2020-01-01": 2.0}
    pnl_store.write_pnl_many(root, [("A", first, {"complete": True}), ("B", first, {"complete": False})])
    cache_store.write_json_atomic(root / "LEGACY.json", first)
    values = {"A": first, "B": first, "LEGACY": first}
    before = ml.pnl_cache_statuses(root, values)
    assert before == {aid: ml.pnl_cache_status(root, aid, series) for aid, series in values.items()}
    assert [before[key]["complete"] for key in values] == [True, False, None]
    pnl_store.write_pnl(root, "A", changed, {"complete": True}, max_deltas=1)
    after = ml.pnl_cache_statuses(root, values)
    assert after["A"]["error"] == "pnl_metadata_mismatch"
    assert ml.pnl_cache_statuses(root, {"A": changed})["A"]["complete"] is True
    assert pnl_snapshot.load_series_map(root, [*(f"absent{i}" for i in range(150)), *values]) == {
        "A": changed, "B": first, "LEGACY": first,
    }


def test_delta_file_index_used_by_retire_on_new_and_upgraded_manifest(tmp_path):
    import sqlite3

    root = tmp_path / "pnl"
    pnl_store.write_pnl(root, "A", {"2020-01-01": 1.0}, {"complete": True})
    db_path = root / "meta.sqlite"

    def query_plan():
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "EXPLAIN QUERY PLAN SELECT 1 FROM pnl_evidence WHERE delta_file = ? LIMIT 1",
                ("delta.parquet",),
            ).fetchall()
        return " ".join(str(row[-1]) for row in rows)

    fresh_plan = query_plan()
    assert "idx_pnl_evidence_delta_file" in fresh_plan
    assert "SEARCH pnl_evidence USING" in fresh_plan
    assert "SCAN pnl_evidence" not in fresh_plan

    # Simulate an existing pre-index manifest and verify write open upgrades it idempotently.
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP INDEX idx_pnl_evidence_delta_file")
    assert "SCAN pnl_evidence" in query_plan()

    pnl_store.write_pnl(root, "B", {"2020-01-01": 2.0}, {"complete": True})
    upgraded_plan = query_plan()
    assert "idx_pnl_evidence_delta_file" in upgraded_plan
    assert "SEARCH pnl_evidence USING" in upgraded_plan
    assert "SCAN pnl_evidence" not in upgraded_plan


def test_warm_batch_cache_hit_acquires_lock_sqlite_scan_and_digest_once(tmp_path):
    import sqlite3
    import polars as pl

    root = tmp_path / "pnl"
    alpha_ids = [f"A{i:03d}" for i in range(50)]
    expected = {aid: {"2020-01-01": float(i), "2020-01-02": float(i + 1)} for i, aid in enumerate(alpha_ids)}
    pnl_store.write_pnl_many(root, [(aid, expected[aid], {"complete": True, "as_of": "2025-01-01"}) for aid in alpha_ids])
    pnl_store.maybe_compact(root, force=True)

    offline = mock.Mock()
    reports = {}
    with mock.patch.object(cache_store, "file_lock", wraps=cache_store.file_lock) as lock_spy, \
            mock.patch.object(sqlite3, "connect", wraps=sqlite3.connect) as sqlite_spy, \
            mock.patch.object(pl, "scan_parquet", wraps=pl.scan_parquet) as scan_spy, \
            mock.patch.object(pnl_store, "_digest", wraps=pnl_store._digest) as digest_spy:
        loaded = ml.fetch_daily_pnls(offline, alpha_ids, cache_dir=root, reports=reports)

    offline.get.assert_not_called()
    assert loaded == expected
    assert all(reports[aid]["complete"] is True for aid in alpha_ids)
    assert lock_spy.call_count == 1
    assert sqlite_spy.call_count == 1
    assert scan_spy.call_count == 1
    assert digest_spy.call_count == 50


def test_single_fetch_daily_pnl_cache_hit_avoids_double_lock_sqlite_and_hash(tmp_path):
    import sqlite3
    import polars as pl

    root = tmp_path / "pnl"
    series = {"2020-01-01": 1.5, "2020-01-02": 2.5}
    pnl_store.write_pnl(root, "SINGLE1", series, {"complete": True, "as_of": "2025-01-01"})

    offline = mock.Mock()
    report = {}
    with mock.patch.object(cache_store, "file_lock", wraps=cache_store.file_lock) as lock_spy, \
            mock.patch.object(sqlite3, "connect", wraps=sqlite3.connect) as sqlite_spy, \
            mock.patch.object(pl, "scan_parquet", wraps=pl.scan_parquet) as scan_spy, \
            mock.patch.object(pnl_store, "_digest", wraps=pnl_store._digest) as digest_spy:
        loaded = ml.fetch_daily_pnl(offline, "SINGLE1", cache_dir=root, report=report)

    offline.get.assert_not_called()
    assert loaded == series
    assert report["complete"] is True
    assert lock_spy.call_count == 1
    assert sqlite_spy.call_count == 1
    assert scan_spy.call_count == 1
    assert digest_spy.call_count == 1


def test_batch_loader_preserves_legacy_json_fallback_for_unregistered_alphas(tmp_path):
    root = tmp_path / "pnl"
    parquet_series = {"2020-01-01": 10.0}
    legacy_series = {"2020-01-01": 20.0}
    pnl_store.write_pnl(root, "P1", parquet_series, {"complete": True, "as_of": "2025-01-01"})
    cache_store.write_json_atomic(root / "L1.json", legacy_series)
    proof = {"format": ml._PNL_EVIDENCE_FORMAT, "alpha_id": "L1", "complete": True,
             "data_sha256": ml._pnl_digest(legacy_series), "as_of": "2025-01-01"}
    cache_store.write_json_atomic(root / ".meta" / "L1.json", proof)

    offline = mock.Mock()
    reports = {}
    loaded = ml.fetch_daily_pnls(offline, ["P1", "L1"], cache_dir=root, reports=reports)
    offline.get.assert_not_called()
    assert loaded == {"P1": parquet_series, "L1": legacy_series}
    assert reports["P1"]["complete"] is True
    assert reports["L1"]["complete"] is True


def test_fast_read_skips_digest_uses_lock_and_filters_nonfinite_and_bad_days(tmp_path):
    import sqlite3
    import polars as pl

    root = tmp_path / "pnl"
    s1 = {"2020-01-01": 1.0, "2020-01-02": 2.0, "2020-01-03": 3.0}
    s2 = {"2020-01-01": -1.5, "2020-01-02": 2.5}
    pnl_store.write_pnl(root, "A1", s1, {"complete": True})
    pnl_store.maybe_compact(root, force=True)
    pnl_store.write_pnl_many(root, [("A2", s2, {"complete": True}), ("EMPTY", {}, {"complete": True})])

    # Empty alpha_ids short-circuits without acquiring compact.lock.
    with mock.patch.object(cache_store, "file_lock", wraps=cache_store.file_lock) as lock_spy:
        assert pnl_store.read_committed(root, [], verify_digest=False) == ({}, set())
        assert pnl_store.read_parquet_series_map(root, [], verify_digest=False) == {}
    lock_spy.assert_not_called()

    verified = pnl_store.read_parquet_series_map(root, ["A1", "A2", "EMPTY"])
    assert verified == {"A1": s1, "A2": s2}

    with mock.patch.object(cache_store, "file_lock", wraps=cache_store.file_lock) as lock_spy, \
            mock.patch.object(pl, "scan_parquet", wraps=pl.scan_parquet) as scan_spy, \
            mock.patch.object(pnl_store, "_digest", wraps=pnl_store._digest) as digest_spy, \
            mock.patch.object(pnl_store, "_evidence_for_series", wraps=pnl_store._evidence_for_series) as ev_spy:
        fast = pnl_store.read_parquet_series_map(root, ["A1", "A2", "EMPTY"], verify_digest=False)

    assert fast == verified
    digest_spy.assert_not_called()
    ev_spy.assert_not_called()
    assert lock_spy.call_count == 1
    assert scan_spy.call_count == 2

    # Date slicing and cutoffs still apply on the fast read path.
    sliced = pnl_store.read_parquet_series_map(
        root, ["A1", "A2"], start_day="2020-01-02", cutoffs={"A1": "2020-01-03"}, verify_digest=False,
    )
    assert sliced == {"A1": {"2020-01-02": 2.0}, "A2": {"2020-01-02": 2.5}}

    # read_committed(verify_digest=False) matches verify_digest=True on committed empty series without hashing.
    with mock.patch.object(pnl_store, "_digest", wraps=pnl_store._digest) as digest_spy:
        committed, declared = pnl_store.read_committed(root, ["A1", "EMPTY"], verify_digest=False)
    assert committed == {"A1": s1, "EMPTY": {}}
    assert declared == {"A1", "EMPTY"}
    digest_spy.assert_not_called()

    # Default verify_digest=True still invokes _digest and returns the same committed map.
    with mock.patch.object(pnl_store, "_digest", wraps=pnl_store._digest) as digest_spy:
        verified_committed, verified_declared = pnl_store.read_committed(root, ["A1", "EMPTY"])
    assert verified_committed == committed
    assert verified_declared == declared
    assert digest_spy.call_count == 2

    # Non-finite pnl and null/empty day rows are filtered out cleanly without crashing start_day slicing.
    pnl_store.write_pnl_many(
        root,
        [("MIXED", {"2020-01-01": 1.0}, {"complete": True}), ("ONLY_NAN", {"2020-01-01": 1.0}, {"complete": True})],
    )
    with sqlite3.connect(root / "meta.sqlite") as conn:
        delta_ref = conn.execute(
            "SELECT delta_file FROM pnl_evidence WHERE alpha_id = ?", ("MIXED",)
        ).fetchone()[0]
    dirty_frame = pl.DataFrame(
        {
            "alpha_id": ["MIXED", "MIXED", "MIXED", "MIXED", "MIXED", "MIXED", "ONLY_NAN"],
            "day": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", None, "", "2020-01-01"],
            "pnl": [1.0, float("nan"), float("inf"), float("-inf"), 5.0, 6.0, float("nan")],
        },
        schema={"alpha_id": pl.String, "day": pl.String, "pnl": pl.Float64},
    )
    dirty_frame.write_parquet(root / "deltas" / delta_ref)

    with mock.patch.object(pnl_store, "_digest", wraps=pnl_store._digest) as digest_spy:
        filtered = pnl_store.read_parquet_series_map(
            root, ["MIXED", "ONLY_NAN"], start_day="2020-01-01", verify_digest=False
        )
    assert filtered == {"MIXED": {"2020-01-01": 1.0}}
    digest_spy.assert_not_called()


@pytest.mark.parametrize("bad_ref", ["../escape.parquet", "subdir/shard.parquet", "not_parquet.txt"])
def test_fast_read_enforces_record_path_validation(tmp_path, bad_ref):
    import sqlite3

    root = tmp_path / "pnl"
    pnl_store.write_pnl(root, "A", {"2020-01-01": 1.0}, {"complete": True})
    with sqlite3.connect(root / "meta.sqlite") as conn:
        conn.execute("UPDATE pnl_evidence SET delta_file = ? WHERE alpha_id = ?", (bad_ref, "A"))

    with pytest.raises(cache_store.CacheError, match="invalid Parquet reference"):
        pnl_store.read_committed(root, ["A"], verify_digest=False)
    with pytest.raises(cache_store.CacheError, match="invalid Parquet reference"):
        pnl_store.read_parquet_series_map(root, ["A"], verify_digest=False)


def test_list_complete_alpha_ids_filters_by_complete_min_points_and_locks(tmp_path):
    root = tmp_path / "pnl"
    assert pnl_store.list_complete_alpha_ids(root) == set()
    assert pnl_store.list_complete_alpha_ids("") == set()
    assert not (root / "meta.sqlite").exists()
    assert not (root / "compact.lock").exists()

    pnl_store.write_pnl_many(
        root,
        [
            ("COMPLETE_3", {"2020-01-01": 1.0, "2020-01-02": 2.0, "2020-01-03": 3.0}, {"complete": True}),
            ("COMPLETE_1", {"2020-01-01": 1.0}, {"complete": True}),
            ("COMPLETE_0", {}, {"complete": True}),
            ("INCOMPLETE_5", {f"2020-01-0{i}": float(i) for i in range(1, 6)}, {"complete": False}),
            ("UNKNOWN_5", {f"2020-01-0{i}": float(i) for i in range(1, 6)}, {}),
        ],
    )

    with mock.patch.object(cache_store, "file_lock", wraps=cache_store.file_lock) as lock_spy:
        all_complete = pnl_store.list_complete_alpha_ids(root)
    assert all_complete == {"COMPLETE_3", "COMPLETE_1", "COMPLETE_0"}
    assert lock_spy.call_count == 1

    assert pnl_store.list_complete_alpha_ids(root, min_points=1) == {"COMPLETE_3", "COMPLETE_1"}
    assert pnl_store.list_complete_alpha_ids(root, min_points=3) == {"COMPLETE_3"}
    assert pnl_store.list_complete_alpha_ids(root, min_points=4) == set()


def test_pnl_store_readers_run_concurrently_while_writers_and_compaction_stay_exclusive(tmp_path):
    """Multiple PnL readers share LOCK_SH concurrently; write_pnl_many and maybe_compact stay exclusive."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    root = tmp_path / "pnl_rwlock"
    # maybe_compact on an absent store must not create meta.sqlite or compact.lock.
    assert pnl_store.maybe_compact(root, force=True) == {"compacted": False, "deltas_merged": 0}
    assert not (root / "meta.sqlite").exists()

    pnl_store.write_pnl_many(
        root,
        [
            ("R1", {"2020-01-01": 1.0, "2020-01-02": 2.0}, {"complete": True}),
            ("R2", {"2020-01-01": 3.0, "2020-01-02": 4.0}, {"complete": True}),
        ],
    )
    lock_file = root / "compact.lock"
    owner_before = lock_file.read_text(encoding="utf-8")
    assert owner_before.strip()

    # Two concurrent readers must overlap inside _read_records under shared=True.
    barrier = threading.Barrier(2, timeout=5.0)
    real_read_records = pnl_store._read_records

    def synced_read_records(cache_path, rows, *, verify_digest=True):
        barrier.wait()
        return real_read_records(cache_path, rows, verify_digest=verify_digest)

    with mock.patch.object(pnl_store, "_read_records", side_effect=synced_read_records):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(pnl_store.read_committed, root, ["R1"], verify_digest=False)
            f2 = pool.submit(pnl_store.read_committed, root, ["R2"], verify_digest=False)
            s1, d1 = f1.result(timeout=5.0)
            s2, d2 = f2.result(timeout=5.0)
    assert s1["R1"]["2020-01-02"] == 2.0 and d1 == {"R1"}
    assert s2["R2"]["2020-01-02"] == 4.0 and d2 == {"R2"}
    # Shared readers must never truncate or overwrite the exclusive owner metadata line.
    assert lock_file.read_text(encoding="utf-8") == owner_before

    # Verify maybe_compact explicitly takes an exclusive lock (shared=False).
    seen_shared = []
    real_file_lock = cache_store.file_lock

    def spy_lock(*args, **kwargs):
        seen_shared.append(kwargs.get("shared", False))
        return real_file_lock(*args, **kwargs)

    with mock.patch.object(cache_store, "file_lock", side_effect=spy_lock):
        pnl_store.maybe_compact(root, force=True)
        pnl_store.list_complete_alpha_ids(root)
    assert seen_shared == [False, True]


def test_file_lock_writer_preference_prevents_writer_starvation(tmp_path):
    """A queued exclusive writer runs before subsequently arriving shared readers."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    lock_path = tmp_path / "rw.lock"
    reader1_entered = threading.Event()
    release_reader1 = threading.Event()
    writer_queued = threading.Event()
    order = []

    def reader1():
        with cache_store.file_lock(lock_path, timeout=5.0, shared=True):
            order.append("r1_in")
            reader1_entered.set()
            assert release_reader1.wait(timeout=5.0)
            order.append("r1_out")

    def writer():
        assert reader1_entered.wait(timeout=5.0)
        # Signal right before blocking on acquire_exclusive, then poll until waiting_writers > 0.
        with cache_store.file_lock(lock_path, timeout=5.0, shared=False):
            order.append("w_in")
            order.append("w_out")

    def reader2():
        assert writer_queued.wait(timeout=5.0)
        with cache_store.file_lock(lock_path, timeout=5.0, shared=True):
            order.append("r2_in")

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_r1 = pool.submit(reader1)
        assert reader1_entered.wait(timeout=5.0)
        f_w = pool.submit(writer)
        # Deterministically wait until writer has registered in _waiting_writers.
        import os
        import time

        key = os.path.normcase(os.path.abspath(lock_path))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with cache_store._THREAD_LOCKS_GUARD:
                entry = cache_store._THREAD_LOCKS.get(key)
                rw = entry[0] if entry else None
            if rw is not None and rw._waiting_writers > 0:
                break
            time.sleep(0.005)
        assert rw is not None and rw._waiting_writers > 0
        writer_queued.set()
        f_r2 = pool.submit(reader2)
        time.sleep(0.03)
        release_reader1.set()
        f_r1.result(timeout=5.0)
        f_w.result(timeout=5.0)
        f_r2.result(timeout=5.0)

    assert order == ["r1_in", "r1_out", "w_in", "w_out", "r2_in"]
