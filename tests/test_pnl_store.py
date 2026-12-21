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
    orphan = pnl_store._publish_delta_file(root, "A", {"2020-01-01": 99.0})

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


def test_compaction_verifies_the_published_generation_in_bounded_batches(tmp_path, monkeypatch):
    root = tmp_path / "pnl"
    series = {f"alpha-{n}": {"2020-01-01": n} for n in range(5)}
    pnl_store.write_pnl_many(root, [(key, pnl, {"complete": True}) for key, pnl in series.items()])
    monkeypatch.setattr(pnl_store, "_COMPACTION_VERIFY_BATCH", 2)
    original = pnl_store._read_records
    with mock.patch.object(pnl_store, "_read_records", wraps=original) as read:
        report = pnl_store.maybe_compact(root, force=True)
    assert [len(call.args[1]) for call in read.call_args_list] == [2, 2, 1]
    assert all(row["delta_file"] == Path(report["base_path"]).name
               for call in read.call_args_list for row in call.args[1])
    assert pnl_snapshot.load_series_map(root) == series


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

