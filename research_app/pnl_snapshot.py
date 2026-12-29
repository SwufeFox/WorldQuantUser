"""Rebuildable training PnL snapshot for bulk local analysis."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import cache_store
import pnl_store

from .runtime import CliError


_VERSION = 4


def read_series(path, *, raise_io_errors=False):
    """Match the ledger's float conversion and distinguish absent from empty."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            values = {day: float(value) for day, value in payload.items()}
            if all(math.isfinite(value) for value in values.values()):
                return values
    except OSError:
        if raise_io_errors:
            raise
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _stamp(path):
    try:
        metadata = path.stat()
    except OSError:
        return None
    return [metadata.st_dev, metadata.st_ino, metadata.st_size,
            metadata.st_mtime_ns, metadata.st_ctime_ns]


def _sources(pnl_dir, cutoffs):
    rows = {}
    committed = pnl_store.committed_stamps(pnl_dir, cutoffs)
    for alpha_id, cutoff in sorted(cutoffs.items()):
        stamp = committed.get(alpha_id) or _stamp(pnl_dir / f"{alpha_id}.json")
        if stamp is not None:
            rows[alpha_id] = [cutoff, stamp]
    return rows, _source_signature(pnl_dir, rows)


def _source_signature(pnl_dir, rows):
    encoded = json.dumps([_VERSION, str(pnl_dir), rows], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _cached_snapshot(manifest, path, pnl_dir):
    saved, _ = cache_store.load_json(manifest)
    if not isinstance(saved, dict):
        return None
    sources = saved.get("source_files")
    stamp = _stamp(path)
    sharpes = saved.get("half_sharpes")
    present = saved.get("present")
    if (stamp is None or saved.get("parquet") != stamp or not isinstance(sources, dict)
            or saved.get("sources") != _source_signature(pnl_dir, sources)
            or not isinstance(sharpes, dict) or not sharpes.keys() <= sources.keys()
            or not isinstance(present, list) or any(not isinstance(alpha_id, str) for alpha_id in present)
            or set(present) != sharpes.keys()):
        return None
    if any(pair is not None and (not isinstance(pair, list) or len(pair) != 2
           or any(value is not None and (type(value) is not float or not math.isfinite(value))
                  for value in pair))
           for pair in sharpes.values()):
        return None
    return saved


def _rebuild(pl, path, manifest, pnl_dir, cutoffs, sources, signature, previous):
    from .exp_compare import train_half_sharpes

    old_sources = previous["source_files"] if previous is not None else {}
    changed = {alpha_id for alpha_id in sources.keys() | old_sources.keys()
               if sources.get(alpha_id) != old_sources.get(alpha_id)}
    sharpes = {} if previous is None else {
        alpha_id: pair for alpha_id, pair in previous["half_sharpes"].items() if alpha_id not in changed
    }
    alpha_ids, dates, pnls = [], [], []
    primary_ids = [alpha_id for alpha_id in changed & sources.keys()
                   if sources[alpha_id][1][0] == "parquet"]
    primary, _ = pnl_store.read_committed(pnl_dir, primary_ids) if primary_ids else ({}, set())
    if len(primary) != len(primary_ids):
        return None, "source_unavailable"
    for alpha_id, (cutoff, _) in sources.items():
        if alpha_id not in changed:
            continue
        try:
            series = primary[alpha_id] if alpha_id in primary else read_series(
                pnl_dir / f"{alpha_id}.json", raise_io_errors=True,
            )
        except OSError:
            # A failed read has not established that this source is missing or malformed.
            return None, "source_unavailable"
        if series is None:
            continue
        training_days = sorted(day for day in series if day < cutoff) if cutoff else []
        training_values = [series[day] for day in training_days]
        alpha_ids.extend([alpha_id] * len(training_days))
        dates.extend(training_days)
        pnls.extend(training_values)
        try:
            pair = train_half_sharpes(training_values)
        except ArithmeticError:
            pair = None
        # Defer extreme values to the legacy reader if this row is selected.
        # A rebuild must not fail on a row that the current report excludes.
        sharpes[alpha_id] = (pair if pair is not None and
                             all(value is None or math.isfinite(value) for value in pair) else None)
    delta = pl.DataFrame({"alpha_id": alpha_ids, "day": dates, "pnl": pnls},
                         schema={"alpha_id": pl.String, "day": pl.String, "pnl": pl.Float64}).lazy()
    if old_sources.keys() - changed:
        retained = pl.scan_parquet(path).filter(~pl.col("alpha_id").is_in(list(changed)))
        # Both inputs are sorted and contain disjoint Alpha IDs.
        delta = retained.merge_sorted(delta, key=["alpha_id", "day"])
    fd, temporary = tempfile.mkstemp(prefix=".pnl-train-", suffix=".parquet", dir=path.parent)
    os.close(fd)
    try:
        delta.sink_parquet(temporary, engine="streaming", maintain_order=True, sync_on_close="all")
        if _sources(pnl_dir, cutoffs)[1] != signature:
            return None, "source_changed"
        os.replace(temporary, path)
        cache_store.fsync_directory(path.parent)
        cache_store.write_json_atomic(manifest, {
            "sources": signature,
            "source_files": sources,
            "parquet": _stamp(path),
            "present": list(sharpes),
            "half_sharpes": sharpes,
        })
        return sharpes, "rebuilt"
    finally:
        Path(temporary).unlink(missing_ok=True)


def training_half_sharpes(pnl_dir, path, cutoffs, selected):
    """Return exact train-half values for the selected alphas and cache hit evidence."""
    pnl_dir = pnl_dir.resolve()
    manifest = path.with_suffix(".json")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with cache_store.file_lock(path.with_suffix(".lock"), timeout=30):
            sources, signature = _sources(pnl_dir, cutoffs)
            previous = _cached_snapshot(manifest, path, pnl_dir)
            sharpes = previous["half_sharpes"] if previous is not None else None
            state = "hit"
            if previous is None or previous["sources"] != signature:
                import polars as pl
                try:
                    sharpes, state = _rebuild(pl, path, manifest, pnl_dir, cutoffs, sources, signature, previous)
                except pl.exceptions.PolarsError as exc:
                    if previous is None:
                        raise cache_store.CacheError(str(exc)) from exc
                    # Corrupt cached Parquet: self-heal once via full rebuild.
                    try:
                        sharpes, state = _rebuild(pl, path, manifest, pnl_dir, cutoffs, sources, signature, None)
                    except pl.exceptions.PolarsError as retry_exc:
                        raise cache_store.CacheError(str(retry_exc)) from retry_exc
            if sharpes is None:
                return None, state
            return {alpha_id: sharpes[alpha_id] for alpha_id in selected if alpha_id in sharpes}, state
    except (OSError, cache_store.CacheError) as exc:
        raise CliError("SERVICE_ERROR", "could not access the training PnL snapshot", str(exc)) from exc


_UNIFIED_CACHE_VERSION = 1
_UNIFIED_SUBDIR = ".parquet_cache"
_UNIFIED_PARQUET_NAME = "pnl.parquet"
_UNIFIED_MANIFEST_NAME = "pnl.json"
_UNIFIED_LOCK_NAME = "pnl.lock"
_MIN_COMPLETE_YEAR_POINTS = 145


def _scan_pnl_stamps(pnl_dir, alpha_ids=None):
    stamps = {}
    if alpha_ids is None:
        if not pnl_dir.is_dir():
            return stamps
        for path in sorted(pnl_dir.glob("*.json")):
            if path.name.startswith(".") or not path.is_file():
                continue
            stamp = _stamp(path)
            if stamp is not None:
                stamps[path.stem] = stamp
        return stamps
    for alpha_id in sorted({aid for aid in alpha_ids if isinstance(aid, str) and aid}):
        stamp = _stamp(pnl_dir / f"{alpha_id}.json")
        if stamp is not None:
            stamps[alpha_id] = stamp
    return stamps


def _load_unified_manifest(manifest_path, parquet_path):
    saved, err = cache_store.load_json(manifest_path)
    if err or not isinstance(saved, dict):
        return None
    if saved.get("version") != _UNIFIED_CACHE_VERSION:
        return None
    files = saved.get("files")
    pq_stamp = _stamp(parquet_path)
    if pq_stamp is None or saved.get("parquet") != pq_stamp or not isinstance(files, dict):
        return None
    return saved


def sync_pnl_parquet(pnl_dir, alpha_ids=None):
    """Synchronize ``<pnl_dir>/.parquet_cache/pnl.parquet`` incrementally with ``*.json`` PnL files."""
    pnl_dir = Path(pnl_dir)
    if not pnl_dir.is_dir():
        return {"state": "empty", "parquet_path": None, "files": 0, "reloaded": 0, "removed": 0}
    import polars as pl

    resolved_dir = pnl_dir.resolve()
    cache_dir = resolved_dir / _UNIFIED_SUBDIR
    parquet_path = cache_dir / _UNIFIED_PARQUET_NAME
    manifest_path = cache_dir / _UNIFIED_MANIFEST_NAME
    lock_path = cache_dir / _UNIFIED_LOCK_NAME

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with cache_store.file_lock(lock_path, timeout=30):
            target_set = None if alpha_ids is None else sorted(
                {aid for aid in alpha_ids if isinstance(aid, str) and aid}
            )
            current_stamps = _scan_pnl_stamps(resolved_dir, target_set)
            manifest = _load_unified_manifest(manifest_path, parquet_path)
            old_files = manifest["files"] if manifest is not None else {}

            if target_set is None:
                changed_ids = sorted(aid for aid, st in current_stamps.items() if old_files.get(aid) != st)
                removed_ids = sorted(aid for aid in old_files if aid not in current_stamps)
                merged_files = current_stamps
            else:
                changed_ids = sorted(aid for aid, st in current_stamps.items() if old_files.get(aid) != st)
                removed_ids = sorted(aid for aid in target_set if aid in old_files and aid not in current_stamps)
                removed = set(removed_ids)
                merged_files = {k: v for k, v in old_files.items() if k not in removed}
                merged_files.update(current_stamps)

            if manifest is not None and not changed_ids and not removed_ids:
                return {
                    "state": "hit",
                    "parquet_path": parquet_path,
                    "files": len(old_files),
                    "reloaded": 0,
                    "removed": 0,
                }

            # When prior manifest is missing/stale on a full sync, rebuild from all disk files.
            can_increment = manifest is not None
            if not can_increment and target_set is None:
                changed_ids = sorted(current_stamps)
                removed_ids = []
            elif not can_increment and target_set is not None:
                # Cold build on subset: start fresh with target_set only.
                changed_ids = sorted(current_stamps)
                removed_ids = []
                merged_files = dict(current_stamps)

            row_aids, row_days, row_pnls = [], [], []
            for aid in changed_ids:
                try:
                    series = read_series(resolved_dir / f"{aid}.json", raise_io_errors=True)
                except OSError:
                    return {
                        "state": "source_unavailable",
                        "parquet_path": None,
                        "files": len(merged_files),
                        "reloaded": 0,
                        "removed": 0,
                    }
                if not series:
                    continue
                for day, value in sorted(series.items()):
                    if isinstance(day, str) and len(day) >= 4:
                        row_aids.append(aid)
                        row_days.append(day)
                        row_pnls.append(float(value))

            delta_df = pl.DataFrame(
                {"alpha_id": row_aids, "day": row_days, "pnl": row_pnls},
                schema={"alpha_id": pl.String, "day": pl.String, "pnl": pl.Float64},
            )
            delta_lf = delta_df.lazy()

            drop_ids = sorted(set(changed_ids) | set(removed_ids))
            if can_increment and parquet_path.exists():
                kept_lf = pl.scan_parquet(parquet_path)
                if drop_ids:
                    kept_lf = kept_lf.filter(~pl.col("alpha_id").is_in(drop_ids))
                combined_lf = pl.concat([kept_lf, delta_lf]).sort(["alpha_id", "day"])
            else:
                combined_lf = delta_lf

            fd, temporary = tempfile.mkstemp(prefix=".pnl-", suffix=".parquet", dir=cache_dir)
            os.close(fd)
            try:
                combined_lf.sink_parquet(temporary, engine="streaming", maintain_order=True, sync_on_close="all")
                # Re-verify source stamps did not race mid-write.
                if _scan_pnl_stamps(resolved_dir, target_set) != current_stamps:
                    return {
                        "state": "source_changed",
                        "parquet_path": None,
                        "files": len(merged_files),
                        "reloaded": 0,
                        "removed": 0,
                    }
                os.replace(temporary, parquet_path)
                cache_store.write_json_atomic(manifest_path, {
                    "version": _UNIFIED_CACHE_VERSION,
                    "parquet": _stamp(parquet_path),
                    "files": merged_files,
                })
                return {
                    "state": "rebuilt" if not can_increment else "updated",
                    "parquet_path": parquet_path,
                    "files": len(merged_files),
                    "reloaded": len(changed_ids),
                    "removed": len(removed_ids),
                }
            finally:
                Path(temporary).unlink(missing_ok=True)
    except (OSError, cache_store.CacheError, pl.exceptions.PolarsError) as exc:
        return {
            "state": "source_unavailable",
            "parquet_path": None,
            "error": str(exc),
            "files": 0,
            "reloaded": 0,
            "removed": 0,
        }


def _filter_series(series, start_day=None, end_day=None, cutoff=None):
    upper = end_day
    if cutoff and (upper is None or cutoff < upper):
        upper = cutoff
    if not start_day and not upper:
        return series
    return {
        day: value for day, value in series.items()
        if (not start_day or day >= start_day) and (not upper or day < upper)
    }


def load_series_map(pnl_dir, alpha_ids=None, *, start_day=None, end_day=None, cutoffs=None):
    """Load ``{alpha_id: {day: float}}`` from the committed store and legacy JSON cache."""

    pnl_path = Path(pnl_dir)
    if alpha_ids is not None:
        target_ids = list(dict.fromkeys(aid for aid in alpha_ids if isinstance(aid, str) and aid))
        if not target_ids:
            return {}
    else:
        target_ids = None

    if not pnl_path.is_dir():
        return {}

    cutoff_map = {str(k): str(v) for k, v in (cutoffs or {}).items() if isinstance(k, str) and v}
    primary_series, primary_ids = pnl_store.read_committed(pnl_path, target_ids)
    primary_map = {}
    for aid, series in primary_series.items():
        filtered = _filter_series(series, start_day=start_day, end_day=end_day, cutoff=cutoff_map.get(aid))
        if filtered:
            primary_map[aid] = filtered

    # Identify which IDs still exist only as legacy top-level *.json files.
    if target_ids is not None:
        legacy_ids = [aid for aid in target_ids if aid not in primary_ids]
        if len(legacy_ids) >= 128:
            # Listing once avoids a filesystem lookup for every uncached ledger row.
            with os.scandir(pnl_path) as files:
                names = {os.path.normcase(f.name) for f in files
                         if os.path.normcase(f.name).endswith(".json") and f.is_file()}
            legacy_ids = [aid for aid in legacy_ids if os.path.normcase(f"{aid}.json") in names]
        else:
            legacy_ids = [aid for aid in legacy_ids if (pnl_path / f"{aid}.json").is_file()]
        if not legacy_ids:
            return {aid: primary_map[aid] for aid in target_ids if aid in primary_map}
    else:
        json_stems = sorted(
            p.stem for p in pnl_path.glob("*.json") if not p.name.startswith(".") and p.is_file()
        )
        legacy_ids = [aid for aid in json_stems if aid not in primary_ids]
        if not legacy_ids:
            return primary_map

    import polars as pl

    sync = sync_pnl_parquet(pnl_path, alpha_ids=legacy_ids)
    parquet_path = sync.get("parquet_path")
    legacy_out = {}

    if parquet_path is not None and Path(parquet_path).exists():
        try:
            lf = pl.scan_parquet(parquet_path).filter(pl.col("alpha_id").is_in(legacy_ids))
            if start_day:
                lf = lf.filter(pl.col("day") >= str(start_day))
            if end_day:
                lf = lf.filter(pl.col("day") < str(end_day))
            if cutoff_map:
                cut_df = pl.DataFrame(
                    {"alpha_id": list(cutoff_map.keys()), "_cutoff": list(cutoff_map.values())},
                    schema={"alpha_id": pl.String, "_cutoff": pl.String},
                ).lazy()
                lf = (
                    lf.join(cut_df, on="alpha_id", how="left")
                    .filter(pl.col("_cutoff").is_null() | (pl.col("day") < pl.col("_cutoff")))
                    .drop("_cutoff")
                )
            df = lf.collect()
            if not df.is_empty():
                partitions = df.partition_by("alpha_id", as_dict=True, maintain_order=True)
                for key, sub in partitions.items():
                    aid = key[0] if isinstance(key, tuple) else key
                    days = sub.get_column("day").to_list()
                    pnls = sub.get_column("pnl").to_list()
                    if days:
                        legacy_out[aid] = dict(zip(days, pnls))
        except Exception:  # noqa: BLE001 - fall back to direct JSON reads on transient Parquet error
            legacy_out = {}
            for aid in legacy_ids:
                series = read_series(pnl_path / f"{aid}.json")
                if not series:
                    continue
                filtered = _filter_series(series, start_day=start_day, end_day=end_day, cutoff=cutoff_map.get(aid))
                if filtered:
                    legacy_out[aid] = filtered
    else:
        for aid in legacy_ids:
            series = read_series(pnl_path / f"{aid}.json")
            if not series:
                continue
            filtered = _filter_series(series, start_day=start_day, end_day=end_day, cutoff=cutoff_map.get(aid))
            if filtered:
                legacy_out[aid] = filtered

    combined = {**legacy_out, **primary_map}
    if target_ids is not None:
        return {aid: combined[aid] for aid in target_ids if aid in combined}
    return combined


def load_book_panel_fast(
    pnl_dir,
    alpha_ids,
    *,
    start_day=None,
    end_day=None,
    min_days: int = 1,
    std_eps: float = 0.0,
    compute_common: bool = False,
    compute_standardized: bool = False,
):
    """Build a ``BookPanel`` directly from Parquet Arrow buffers without Python ``dict`` loops.

    Automatically falls back to ``load_series_map`` when any requested alpha exists only
    as an uncommitted legacy ``<alpha_id>.json`` file on disk. Returns ``None`` when no
    requested alpha has at least ``min_days`` observations in ``[start_day, end_day)``.
    """
    import pnl_panel

    pnl_path = Path(pnl_dir)
    target_ids = list(dict.fromkeys(aid for aid in (alpha_ids or ()) if isinstance(aid, str) and aid))
    if not target_ids or not pnl_path.is_dir():
        return None

    min_pts = max(1, int(min_days))
    valid_ids, all_dates, raw, mask, declared = pnl_store.read_committed_panel_matrix(
        pnl_path,
        target_ids,
        start_day=start_day,
        end_day=end_day,
        min_days=min_pts,
    )

    missing_from_store = [aid for aid in target_ids if aid not in declared]
    has_legacy_json = False
    if missing_from_store:
        if len(missing_from_store) >= 128:
            with os.scandir(pnl_path) as files:
                names = {
                    os.path.normcase(f.name)
                    for f in files
                    if os.path.normcase(f.name).endswith(".json") and f.is_file()
                }
            has_legacy_json = any(os.path.normcase(f"{aid}.json") in names for aid in missing_from_store)
        else:
            has_legacy_json = any((pnl_path / f"{aid}.json").is_file() for aid in missing_from_store)

    if not has_legacy_json:
        if not valid_ids:
            return None
        return pnl_panel.build_book_panel_from_matrix(
            valid_ids,
            all_dates,
            raw,
            mask=mask,
            std_eps=std_eps,
            compute_common=compute_common,
            compute_standardized=compute_standardized,
        )

    raw_series = load_series_map(pnl_path, target_ids, start_day=start_day, end_day=end_day)
    series_map = {aid: s for aid, s in raw_series.items() if len(s) >= min_pts}
    kept_ids = [aid for aid in target_ids if aid in series_map]
    if not kept_ids:
        return None
    return pnl_panel.build_book_panel(
        kept_ids,
        series_map,
        std_eps=std_eps,
        compute_common=compute_common,
        compute_standardized=compute_standardized,
    )


def yearly_train_batch(rows, pnl_dir):
    """Evaluate yearly train Sharpe from the same series used to verify completeness."""
    import machine_lib as ml
    from datetime import date as _date
    from .stats import sharpe as _sharpe

    row_list = list(rows)
    pnl_path = Path(pnl_dir)
    results = [None] * len(row_list)
    valid_indices = []
    candidate_ids = {row["alpha_id"] for row in row_list
                     if ml.valid_simulation_id(row.get("alpha_id"))
                     and row.get("train_start") and row.get("test_start")}
    series_map = load_series_map(pnl_path, candidate_ids) if candidate_ids else {}
    proofs = ml.pnl_cache_statuses(pnl_path, series_map)

    for idx, row in enumerate(row_list):
        alpha_id = row.get("alpha_id")
        if not ml.valid_simulation_id(alpha_id):
            results[idx] = {"state": "unavailable", "reason": "invalid_alpha_id"}
            continue
        try:
            start = _date.fromisoformat(str(row.get("train_start"))[:10])
            cutoff = _date.fromisoformat(str(row.get("test_start"))[:10])
            if start >= cutoff:
                raise ValueError("empty train window")
        except ValueError:
            results[idx] = {"state": "unavailable", "reason": "train_window_not_verified"}
            continue
        if alpha_id not in proofs:
            series = series_map.get(alpha_id)
            if series is None:
                series = pnl_store.read_pnl(pnl_path, alpha_id)
            proof = ml.pnl_cache_status(pnl_path, alpha_id, series)
            if series is not None:
                series_map[alpha_id] = series
            proofs[alpha_id] = proof
        else:
            proof = proofs[alpha_id]
        if alpha_id not in series_map:
            reason = "cache_missing" if proof["error"] == "missing" else "cache_unreadable"
            results[idx] = {"state": "unavailable", "reason": reason}
            continue
        if proof["complete"] is not True:
            results[idx] = {"state": "unavailable", "reason": "cache_completeness_unverified"}
            continue
        valid_indices.append(idx)

    for idx in valid_indices:
        row = row_list[idx]
        alpha_id = row["alpha_id"]
        series = series_map[alpha_id]
        start, cutoff = str(row["train_start"])[:10], str(row["test_start"])[:10]
        by_year = {}
        for day, value in sorted(series.items()):
            if day < start or day >= cutoff:
                continue
            try:
                as_date = _date.fromisoformat(day)
            except ValueError:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                by_year.setdefault(as_date.year, []).append((as_date, value))
        first, last = _date.fromisoformat(start), _date.fromisoformat(cutoff)
        years = []
        for year in range(first.year + (first.month != 1 or first.day != 1), last.year):
            points = by_year.get(year, [])
            score = None
            if len(points) >= _MIN_COMPLETE_YEAR_POINTS and points[0][0].month == 1 and points[-1][0].month == 12:
                score = _sharpe([value for _, value in points], min_points=_MIN_COMPLETE_YEAR_POINTS)
            years.append({"year": year, "points": len(points), "sharpe": score})
        output = {"years": years, "as_of": proofs[alpha_id]["as_of"], "state": "insufficient_full_train_years"}
        if len(years) >= 3 and all(item["sharpe"] is not None for item in years):
            scores = [item["sharpe"] for item in years]
            worst = min(scores)
            recent = sum(scores[-3:]) / 3
            weak_run = any(max(scores[i:i + 3]) < 0.3 for i in range(len(scores) - 2))
            output.update(
                state="pass" if worst > 0 and recent >= 1.0 and not weak_run else "fail",
                worst_sharpe=worst,
                recent_three_mean=recent,
                three_weak_years=weak_run,
            )
        train_dated = {
            as_d.isoformat(): val
            for pts in by_year.values()
            for as_d, val in pts
        }
        if train_dated:
            from .stats import series_rigor_stats as _series_rigor_stats

            output["rigor"] = _series_rigor_stats(
                train_dated,
                n_eff=float(row.get("n_eff") or 1.0),
            )
        results[idx] = output
    return results
