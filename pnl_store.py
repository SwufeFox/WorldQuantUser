"""Store daily PnL in immutable Parquet files indexed by a SQLite WAL manifest."""

from __future__ import annotations

from contextlib import closing, contextmanager, suppress
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time
from uuid import uuid4

import polars as pl

import cache_store

_EVIDENCE_FORMAT = "worldquantuser.pnl-evidence"
_META_DB = "meta.sqlite"
_DEFAULT_MAX_DELTAS = 128
_COMPACTION_VERIFY_CHUNK_ROWS = 65_536

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pnl_evidence (
    alpha_id TEXT PRIMARY KEY,
    format TEXT NOT NULL,
    complete INTEGER,
    as_of TEXT,
    data_sha256 TEXT NOT NULL,
    pages INTEGER,
    start_day TEXT,
    end_day TEXT,
    missing_values INTEGER,
    points INTEGER NOT NULL,
    delta_file TEXT NOT NULL DEFAULT '',
    previous_json TEXT,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pnl_evidence_delta_file
    ON pnl_evidence(delta_file);
"""

_UPSERT = """
INSERT INTO pnl_evidence (
    alpha_id, format, complete, as_of, data_sha256, pages, start_day,
    end_day, missing_values, points, delta_file, updated_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(alpha_id) DO UPDATE SET
    format=excluded.format, complete=excluded.complete, as_of=excluded.as_of,
    data_sha256=excluded.data_sha256, pages=excluded.pages, start_day=excluded.start_day,
    end_day=excluded.end_day, missing_values=excluded.missing_values, points=excluded.points,
    delta_file=excluded.delta_file, updated_at=excluded.updated_at
"""


def _digest(series):
    blob = json.dumps(series, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def canonical_digest(series):
    """Compute the PnL digest after normalizing values to finite floats."""
    return _digest(_normalize_series(series))


def matching_legacy_evidence(metadata, alpha_id, series):
    """Return the current or previous legacy proof bound to this exact JSON payload."""
    if not isinstance(metadata, dict) or metadata.get("format") != _EVIDENCE_FORMAT:
        return None
    _normalize_series(series)
    digest = _digest(series)
    for candidate in (metadata, metadata.get("previous")):
        if (isinstance(candidate, dict) and candidate.get("format") == _EVIDENCE_FORMAT
                and candidate.get("alpha_id") == alpha_id and candidate.get("data_sha256") == digest):
            return candidate
    return None


def _normalize_series(series):
    if not isinstance(series, dict):
        raise ValueError("series must be a dict mapping dates to numbers")
    result = {}
    for day, value in series.items():
        if not isinstance(day, str) or not day:
            raise ValueError("PnL dates must be nonempty strings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"PnL value for {day!r} must be numeric")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"PnL value for {day!r} must be finite")
        result[day] = number
    return result


@contextmanager
def _manifest(cache_path, *, write=False, exclusive=None, lock_missing=False, timeout=30):
    use_exclusive = write if exclusive is None else bool(exclusive)
    db_path = cache_path / _META_DB
    if not write and not db_path.is_file() and not (lock_missing and cache_path.is_dir()):
        yield None
        return
    # Readers share LOCK_SH concurrently; writers and compaction take LOCK_EX so
    # retired Parquet deltas are never unlinked underneath active readers.
    with cache_store.file_lock(cache_path / "compact.lock", timeout=timeout, shared=not use_exclusive):
        if not write and not db_path.is_file():
            yield None
            return
        try:
            with closing(sqlite3.connect(db_path, timeout=timeout)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA synchronous=FULL")
                if write:
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.executescript(_SCHEMA)
                yield conn
        except sqlite3.Error as exc:
            raise cache_store.CacheError(f"could not access PnL manifest: {exc}") from exc


def _records(conn, alpha_ids=None):
    if conn is None:
        return []
    if alpha_ids is None:
        return conn.execute("SELECT * FROM pnl_evidence ORDER BY alpha_id").fetchall()
    ids = list(dict.fromkeys(alpha_ids))
    rows = []
    for offset in range(0, len(ids), 500):
        batch = ids[offset:offset + 500]
        params = ",".join("?" for _ in batch)
        rows.extend(conn.execute(f"SELECT * FROM pnl_evidence WHERE alpha_id IN ({params})", batch))
    return rows


def _record_path(cache_path, reference):
    if not reference:
        # Rows compacted by earlier drafts pointed to the fixed base filename.
        return cache_path / "base.parquet"
    if Path(reference).name != reference or not reference.endswith(".parquet"):
        raise cache_store.CacheError("invalid Parquet reference in PnL manifest")
    if reference.startswith("base-"):
        return cache_path / reference
    return cache_path / "deltas" / reference


def _delta_reference(reference):
    return reference and not reference.startswith("base-")


def _frame(pl, series_by_alpha):
    ids, days, values = [], [], []
    for alpha_id, series in sorted(series_by_alpha.items()):
        for day, value in sorted(series.items()):
            ids.append(alpha_id)
            days.append(day)
            values.append(value)
    return pl.DataFrame({"alpha_id": ids, "day": days, "pnl": values},
                        schema={"alpha_id": pl.String, "day": pl.String, "pnl": pl.Float64})


def _publish_frame(frame, target):

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.stem}-", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        try:
            if isinstance(frame, pl.LazyFrame):
                frame.sink_parquet(temporary)
            else:
                frame.write_parquet(temporary)
        except pl.exceptions.PolarsError as exc:
            raise cache_store.CacheError(f"could not write PnL Parquet: {exc}") from exc
        with open(temporary, "r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        cache_store.fsync_directory(target.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return target


def _publish_recordset_frame(cache_dir, series_by_alpha):
    """Write one immutable delta file holding every supplied recordset."""

    path = Path(cache_dir) / "deltas" / f"{uuid4().hex}.parquet"
    return _publish_frame(_frame(pl, series_by_alpha), path)


def _values(alpha_id, series, metadata, reference, updated_at, digest=None):
    complete = metadata.get("complete")
    return (alpha_id, _EVIDENCE_FORMAT, int(complete) if type(complete) is bool else None,
            metadata.get("as_of"), digest or canonical_digest(series), metadata.get("pages"),
            metadata.get("start"), metadata.get("end"), metadata.get("missing_values"),
            len(series), reference, updated_at)


def _retire(cache_path, conn, references):
    for reference in set(references):
        active = conn.execute("SELECT 1 FROM pnl_evidence WHERE delta_file = ? LIMIT 1", (reference,))
        if active.fetchone() is None:
            with suppress(OSError):
                _record_path(cache_path, reference).unlink(missing_ok=True)


def _prepare_write(alpha_id, series, metadata):
    normalized = _normalize_series(series)
    digest = _digest(normalized)
    payload = {**(metadata or {}), "format": _EVIDENCE_FORMAT, "alpha_id": alpha_id,
               "data_sha256": digest, "points": len(normalized)}
    return alpha_id, normalized, payload, digest


def write_pnl_many(cache_dir, records, *, max_deltas=_DEFAULT_MAX_DELTAS, timeout=30):
    """Publish several recordsets in one manifest transaction and one compaction pass."""
    cache_path = Path(cache_dir)
    prepared = [_prepare_write(*record) for record in records]
    receipts = {}
    with _manifest(cache_path, write=True, timeout=timeout) as conn:
        ids = [record[0] for record in prepared]
        priors = {row["delta_file"] for row in _records(conn, ids)}
        rows = []
        stamp = time.time()
        shared = _publish_recordset_frame(cache_path,
                                          {alpha_id: normalized for alpha_id, normalized, _, _ in prepared})
        for alpha_id, normalized, payload, digest in prepared:
            rows.append(_values(alpha_id, normalized, payload, shared.name, stamp, digest))
        with conn:
            conn.executemany(_UPSERT, rows)
        _retire(cache_path, conn, priors)
        # A maintenance failure does not invalidate the already committed writes.
        with suppress(OSError, cache_store.CacheError, sqlite3.Error):
            _compact(cache_path, conn, max_deltas=max_deltas)
        references = {row["alpha_id"]: row["delta_file"] for row in _records(conn, ids)}
        for alpha_id, normalized, _, digest in prepared:
            reference = references[alpha_id]
            receipt = {"storage": "parquet", "path": str(_record_path(cache_path, reference)),
                       "metadata_path": str(cache_path / _META_DB),
                       "data_sha256": digest, "points": len(normalized)}
            if _delta_reference(reference):
                receipt["delta_file"] = reference
            receipts[alpha_id] = receipt
    return receipts


def write_pnl(cache_dir, alpha_id, series, metadata, *, max_deltas=_DEFAULT_MAX_DELTAS, timeout=30):
    """Publish one whole recordset, then commit its file reference and evidence together."""
    return write_pnl_many(cache_dir, [(alpha_id, series, metadata)],
                          max_deltas=max_deltas, timeout=timeout)[alpha_id]


def _read_records_with_evidence(cache_path, rows):
    """Scan each referenced Parquet file once and verify digests once per alpha."""
    if not rows:
        return {}, {}

    by_reference = {}
    for row in rows:
        by_reference.setdefault(row["delta_file"], {})[row["alpha_id"]] = row
    series_out = {}
    evidence_out = {}
    meta_path = str(cache_path / _META_DB)
    for reference, records in by_reference.items():
        ref_path = str(_record_path(cache_path, reference))
        try:
            frame = (pl.scan_parquet(ref_path)
                     .filter(pl.col("alpha_id").is_in(list(records))).collect())
            frame = frame.select("alpha_id", "day", "pnl")
        except (OSError, pl.exceptions.PolarsError):
            for alpha_id in records:
                evidence_out[alpha_id] = {
                    "source": "cache", "path": ref_path, "metadata_path": meta_path,
                    "complete": None, "as_of": None, "error": "missing", "points": 0,
                }
            continue
        columns = frame.to_dict(as_series=False)
        values = {alpha_id: {} for alpha_id in records}
        for alpha_id, day, pnl in zip(columns["alpha_id"], columns["day"], columns["pnl"]):
            values[alpha_id][day] = pnl
        for alpha_id, series in values.items():
            evidence = _evidence_for_series(cache_path, records[alpha_id], series, already_normalized=True)
            evidence_out[alpha_id] = evidence
            if evidence["error"] is None:
                series_out[alpha_id] = series
    return series_out, evidence_out


def _read_records_fast(cache_path, rows):
    """Scan each referenced Parquet shard once without SHA-256 digest verification."""
    if not rows:
        return {}

    by_reference = {}
    empty_by_reference = {}
    for row in rows:
        ref = row["delta_file"]
        aid = row["alpha_id"]
        by_reference.setdefault(ref, []).append(aid)
        if row["points"] == 0:
            empty_by_reference.setdefault(ref, []).append(aid)
    series_out = {}
    for reference, alpha_ids in by_reference.items():
        ref_path = str(_record_path(cache_path, reference))
        try:
            frame = (
                pl.scan_parquet(ref_path)
                .filter(
                    pl.col("alpha_id").is_in(alpha_ids)
                    & pl.col("day").is_not_null()
                    & (pl.col("day") != "")
                    & pl.col("pnl").is_finite()
                )
                .select("alpha_id", "day", "pnl")
                .collect()
            )
        except (OSError, pl.exceptions.PolarsError):
            continue
        for aid in empty_by_reference.get(reference, ()):
            series_out.setdefault(aid, {})
        if frame.is_empty():
            continue
        columns = frame.to_dict(as_series=False)
        for alpha_id, day, pnl in zip(columns["alpha_id"], columns["day"], columns["pnl"]):
            series_out.setdefault(alpha_id, {})[day] = pnl
    return series_out


def _read_records(cache_path, rows, *, verify_digest=True):
    if not verify_digest:
        return _read_records_fast(cache_path, rows)
    series_out, _ = _read_records_with_evidence(cache_path, rows)
    return series_out


def _verify_compacted_series(row, series):
    if row["format"] != _EVIDENCE_FORMAT or len(series) != row["points"]:
        raise cache_store.CacheError("compaction could not verify every committed PnL recordset")
    try:
        digest = _digest(series)
    except (TypeError, ValueError, OverflowError) as exc:
        raise cache_store.CacheError("compaction could not verify every committed PnL recordset") from exc
    if digest != row["data_sha256"]:
        raise cache_store.CacheError("compaction could not verify every committed PnL recordset")


def _verify_compacted_file(pl, target, rows):
    expected_by_id = {row["alpha_id"]: row for row in rows}
    expected_points = sum(row["points"] for row in rows)
    verified_ids = set()
    total_points = 0
    current_id = None
    current_series = {}
    try:
        scan = pl.scan_parquet(target).select("alpha_id", "day", "pnl")
        batches = (
            scan.collect_batches(chunk_size=_COMPACTION_VERIFY_CHUNK_ROWS, maintain_order=True)
            if hasattr(scan, "collect_batches")
            else (scan.collect(),)
        )
        for batch in batches:
            alpha_ids = batch.get_column("alpha_id").to_list()
            days = batch.get_column("day").to_list()
            pnls = batch.get_column("pnl").to_list()
            total_points += len(alpha_ids)
            for alpha_id, day, pnl in zip(alpha_ids, days, pnls):
                if alpha_id != current_id:
                    if current_id is not None:
                        _verify_compacted_series(expected_by_id[current_id], current_series)
                        verified_ids.add(current_id)
                    if alpha_id not in expected_by_id or alpha_id in verified_ids:
                        raise cache_store.CacheError("compaction could not verify every committed PnL recordset")
                    current_id = alpha_id
                    current_series = {}
                current_series[day] = pnl
    except (OSError, pl.exceptions.PolarsError) as exc:
        raise cache_store.CacheError(f"compaction could not read compacted PnL Parquet: {exc}") from exc
    if current_id is not None:
        _verify_compacted_series(expected_by_id[current_id], current_series)
        verified_ids.add(current_id)
    if total_points != expected_points:
        raise cache_store.CacheError("compaction wrote a different number of committed PnL points")
    for alpha_id, row in expected_by_id.items():
        if alpha_id not in verified_ids:
            _verify_compacted_series(row, {})
            verified_ids.add(alpha_id)


def _compact(cache_path, conn, *, max_deltas, force=False):
    references = {row[0] for row in conn.execute("SELECT DISTINCT delta_file FROM pnl_evidence")}
    delta_count = sum(bool(_delta_reference(reference)) for reference in references)
    if not delta_count or (not force and delta_count < max(1, int(max_deltas))):
        return {"compacted": False, "deltas_merged": 0}
    rows = _records(conn)
    ids_by_file = {}
    for row in rows:
        ids_by_file.setdefault(row["delta_file"], []).append(row["alpha_id"])
    scans = [
        pl.scan_parquet(_record_path(cache_path, reference), low_memory=True)
        .filter(pl.col("alpha_id").is_in(ids))
        .select("alpha_id", "day", "pnl")
        for reference, ids in ids_by_file.items()
    ]
    target = cache_path / f"base-{uuid4().hex}.parquet"
    try:
        _publish_frame(pl.concat(scans, parallel=False).sort("alpha_id", "day"), target)
        _verify_compacted_file(pl, target, rows)
    except BaseException:
        with suppress(OSError):
            target.unlink(missing_ok=True)
        raise
    with conn:
        conn.execute("UPDATE pnl_evidence SET delta_file = ?", (target.name,))
    _retire(cache_path, conn, references)
    return {"compacted": True, "deltas_merged": delta_count, "base_path": str(target)}


def maybe_compact(cache_dir, *, max_deltas=_DEFAULT_MAX_DELTAS, force=False):
    """Merge committed data into a new base generation and retire its predecessors."""
    cache_path = Path(cache_dir)
    with _manifest(cache_path, exclusive=True) as conn:
        if conn is None:
            return {"compacted": False, "deltas_merged": 0}
        return _compact(cache_path, conn, max_deltas=max_deltas, force=force)


@contextmanager
def backup_members(cache_dir):
    """Pin the manifest while yielding committed Parquet paths relative to the cache."""
    cache_path = Path(cache_dir)
    with _manifest(cache_path, lock_missing=True) as conn:
        if conn is None:
            yield ()
        else:
            references = conn.execute("SELECT DISTINCT delta_file FROM pnl_evidence ORDER BY delta_file")
            yield tuple(_record_path(cache_path, row[0]).relative_to(cache_path) for row in references)


def committed_stamps(cache_dir, alpha_ids=None):
    """Return the manifest stamps of active recordsets for incremental consumers."""
    cache_path = Path(cache_dir)
    with _manifest(cache_path) as conn:
        return {row["alpha_id"]: ["parquet", row["data_sha256"], row["updated_at"]]
                for row in _records(conn, alpha_ids)}


def read_committed_with_evidence(cache_dir, alpha_ids=None, *, max_age_hours=None):
    """Read verified committed series, evidence dicts, and declared IDs in one snapshot."""
    if not cache_dir or (max_age_hours is not None and max_age_hours <= 0):
        return {}, {}, set()
    cache_path = Path(cache_dir)
    oldest = None if max_age_hours is None else time.time() - max_age_hours * 3600
    with _manifest(cache_path) as conn:
        rows = _records(conn, alpha_ids)
        declared = {row["alpha_id"] for row in rows}
        if oldest is not None:
            fresh_rows = [row for row in rows if row["updated_at"] > oldest]
        else:
            fresh_rows = rows
        series_by_id, evidence_by_id = _read_records_with_evidence(cache_path, fresh_rows)
    return series_by_id, evidence_by_id, declared


def read_pnl_with_evidence(cache_dir, alpha_id, *, max_age_hours=None):
    """Load one verified series and its manifest evidence in a single snapshot.

    Falls back to legacy JSON for an unregistered alpha, returning ``(series, None)``
    so callers can inspect legacy sidecar evidence without double-locking Parquet.
    """
    if not cache_dir or not alpha_id or (max_age_hours is not None and max_age_hours <= 0):
        return None, None
    cache_path = Path(cache_dir)
    oldest = None if max_age_hours is None else time.time() - max_age_hours * 3600
    with _manifest(cache_path) as conn:
        rows = _records(conn, [alpha_id])
        if rows:
            if oldest is not None and rows[0]["updated_at"] <= oldest:
                return None, None
            series_out, evidence_out = _read_records_with_evidence(cache_path, rows)
            return series_out.get(alpha_id), evidence_out.get(alpha_id)
    path = cache_path / f"{alpha_id}.json"
    try:
        if oldest is not None and path.stat().st_mtime <= oldest:
            return None, None
        payload, error = cache_store.load_json(path)
        if error is None:
            return _normalize_series(payload), None
    except (OSError, TypeError, ValueError, OverflowError):
        pass
    return None, None


def list_complete_alpha_ids(cache_dir, *, min_points=0):
    """Return committed alpha IDs marked complete with at least ``min_points`` rows."""
    if not cache_dir:
        return set()
    cache_path = Path(cache_dir)
    with _manifest(cache_path) as conn:
        if conn is None:
            return set()
        rows = conn.execute(
            "SELECT alpha_id FROM pnl_evidence WHERE complete = 1 AND COALESCE(points, 0) >= ?",
            (int(min_points),),
        ).fetchall()
    return {str(row["alpha_id"]) for row in rows if row and row["alpha_id"]}


def read_committed(cache_dir, alpha_ids=None, *, verify_digest=True):
    """Read committed series and their declared IDs in one snapshot."""
    if not cache_dir:
        return {}, set()
    ids = None
    if alpha_ids is not None:
        ids = list(dict.fromkeys(alpha_ids))
        if not ids:
            return {}, set()
    cache_path = Path(cache_dir)
    with _manifest(cache_path) as conn:
        rows = _records(conn, ids)
        return _read_records(cache_path, rows, verify_digest=verify_digest), {row["alpha_id"] for row in rows}


def read_committed_panel_matrix(
    cache_dir,
    alpha_ids=None,
    *,
    start_day: str | None = None,
    end_day: str | None = None,
    min_days: int = 1,
):
    """Load an aligned Fortran-contiguous ``(n_days, n_valid)`` float64 PnL matrix directly from Parquet.

    Pushes ``alpha_id`` and date-window predicates into Polars Parquet scans and scatters
    Arrow contiguous buffers directly into NumPy arrays without materializing per-alpha
    Python ``dict[day, float]`` objects.

    Returns ``(valid_ids, sorted_dates, raw_f64, mask_bool, declared_ids)``.
    """
    import numpy as np

    empty_raw = np.zeros((0, 0), dtype=np.float64, order="F")
    empty_mask = np.zeros((0, 0), dtype=bool, order="F")
    if not cache_dir:
        return [], [], empty_raw, empty_mask, set()

    ids = None
    if alpha_ids is not None:
        ids = list(dict.fromkeys(aid for aid in alpha_ids if isinstance(aid, str) and aid))
        if not ids:
            return [], [], empty_raw, empty_mask, set()

    cache_path = Path(cache_dir)
    min_pts = max(1, int(min_days))
    with _manifest(cache_path) as conn:
        rows = _records(conn, ids)
        declared = {row["alpha_id"] for row in rows}
        if not rows:
            return [], [], empty_raw, empty_mask, declared

        by_reference: dict[str, list[str]] = {}
        for row in rows:
            if (row["points"] or 0) >= min_pts:
                by_reference.setdefault(row["delta_file"], []).append(row["alpha_id"])
        if not by_reference:
            return [], [], empty_raw, empty_mask, declared

        scans = []
        for reference, ref_ids in by_reference.items():
            ref_path = _record_path(cache_path, reference)
            if not ref_path.is_file():
                continue
            lf = pl.scan_parquet(str(ref_path)).filter(
                pl.col("alpha_id").is_in(ref_ids)
                & pl.col("day").is_not_null()
                & (pl.col("day") != "")
                & pl.col("pnl").is_finite()
            )
            if start_day:
                lf = lf.filter(pl.col("day") >= str(start_day))
            if end_day:
                lf = lf.filter(pl.col("day") < str(end_day))
            scans.append(lf.select("alpha_id", "day", "pnl"))

        if not scans:
            return [], [], empty_raw, empty_mask, declared
        try:
            collected = pl.collect_all(scans)
        except (OSError, pl.exceptions.PolarsError):
            collected = []
            for lf in scans:
                try:
                    collected.append(lf.collect())
                except (OSError, pl.exceptions.PolarsError):
                    continue

    non_empty = [f for f in collected if not f.is_empty()]
    if not non_empty:
        return [], [], empty_raw, empty_mask, declared

    df = non_empty[0] if len(non_empty) == 1 else pl.concat(non_empty, how="vertical")
    if min_pts > 1 or start_day or end_day:
        obs = df.group_by("alpha_id").len()
        eligible_set = {
            aid
            for aid, cnt in zip(obs.get_column("alpha_id").to_list(), obs.get_column("len").to_list())
            if cnt >= min_pts
        }
        if not eligible_set:
            return [], [], empty_raw, empty_mask, declared
        if len(eligible_set) < obs.height:
            df = df.filter(pl.col("alpha_id").is_in(list(eligible_set)))
    else:
        eligible_set = set(df.get_column("alpha_id").unique().to_list())

    ordered_ids = [aid for aid in ids if aid in eligible_set] if ids is not None else sorted(eligible_set)
    if not ordered_ids:
        return [], [], empty_raw, empty_mask, declared

    all_dates = df.get_column("day").unique().sort().to_list()
    n_days = len(all_dates)
    n_cols = len(ordered_ids)
    date_df = pl.DataFrame(
        {"day": all_dates, "_r": np.arange(n_days, dtype=np.int32)},
        schema={"day": pl.String, "_r": pl.Int32},
    )
    col_df = pl.DataFrame(
        {"alpha_id": ordered_ids, "_c": np.arange(n_cols, dtype=np.int32)},
        schema={"alpha_id": pl.String, "_c": pl.Int32},
    )
    indexed = (
        df.join(date_df, on="day", how="inner")
        .join(col_df, on="alpha_id", how="inner")
        .select("_r", "_c", "pnl")
    )
    r_idx = indexed.get_column("_r").to_numpy()
    c_idx = indexed.get_column("_c").to_numpy()
    vals = indexed.get_column("pnl").to_numpy()

    raw = np.zeros((n_days, n_cols), dtype=np.float64, order="F")
    mask = np.zeros((n_days, n_cols), dtype=bool, order="F")
    raw[r_idx, c_idx] = vals
    mask[r_idx, c_idx] = True
    return ordered_ids, all_dates, raw, mask, declared


def read_pnl(cache_dir, alpha_id, *, max_age_hours=None):
    """Load one verified series, falling back to JSON for an unregistered alpha."""
    series, _ = read_pnl_with_evidence(cache_dir, alpha_id, max_age_hours=max_age_hours)
    return series


def pnl_evidence_status(cache_dir, alpha_id, series=None):
    """Return completeness only for values bound to the committed PnL evidence."""
    if not cache_dir or not alpha_id:
        return None
    cache_path = Path(cache_dir)
    with _manifest(cache_path) as conn:
        rows = _records(conn, [alpha_id])
        if not rows:
            return None
        row = rows[0]
        loaded_series = series if series is not None else _read_records(cache_path, rows).get(alpha_id)
    return _evidence_for_series(cache_path, row, loaded_series)


def pnl_evidence_statuses(cache_dir, series_by_id):
    """Bind supplied series to one manifest snapshot without per-alpha connections."""
    if not series_by_id or not cache_dir:
        return {}
    cache_path = Path(cache_dir)
    with _manifest(cache_path) as conn:
        rows = _records(conn, series_by_id)
    return {row["alpha_id"]: _evidence_for_series(cache_path, row, series_by_id[row["alpha_id"]])
            for row in rows}


def _evidence_for_series(cache_path, row, loaded_series, *, already_normalized=False):
    evidence = {"source": "cache", "path": str(_record_path(cache_path, row["delta_file"])),
                "metadata_path": str(cache_path / _META_DB), "complete": None, "as_of": None,
                "error": "missing", "points": 0}
    if loaded_series is None:
        return evidence
    try:
        digest = _digest(loaded_series) if already_normalized else canonical_digest(loaded_series)
    except (TypeError, ValueError, OverflowError):
        return dict(evidence, complete=False, error="invalid_pnl_values")
    evidence["points"] = len(loaded_series)
    if (digest != row["data_sha256"] or len(loaded_series) != row["points"]
            or row["format"] != _EVIDENCE_FORMAT):
        return dict(evidence, complete=False, error="pnl_metadata_mismatch")
    return dict(evidence, complete=None if row["complete"] is None else bool(row["complete"]),
                as_of=row["as_of"], pages=row["pages"], start=row["start_day"], end=row["end_day"],
                missing_values=row["missing_values"], error=None)


def read_parquet_series_map(
    cache_dir, alpha_ids=None, *, start_day=None, end_day=None, cutoffs=None, verify_digest=True,
):
    """Return nonempty committed series sliced to the requested date bounds."""
    series, _ = read_committed(cache_dir, alpha_ids, verify_digest=verify_digest)
    output = {}
    for alpha_id, values in series.items():
        bounds = [bound for bound in (end_day, (cutoffs or {}).get(alpha_id)) if bound]
        end = min(bounds) if bounds else None
        sliced = {day: pnl for day, pnl in values.items()
                  if (not start_day or day >= start_day) and (not end or day < end)}
        if sliced:
            output[alpha_id] = sliced
    return output


def _archive_files(archive, paths):
    # Publish both archive copies before retiring either source. Exclusive links
    # also protect an archive shared with another migration from overwrite.
    copies = [(source, archive / relative, source.read_bytes())
              for source, relative in paths if source.is_file()]
    if any(target.exists() and target.read_bytes() != payload for _, target, payload in copies):
        return False
    for _, target, payload in copies:
        try:
            cache_store.link_bytes_exclusive(target.parent, target, payload)
        except FileExistsError:
            if target.read_bytes() != payload:
                return False
    for source, _, _ in copies:
        source.unlink()
    return True


def migrate_legacy_pnl_dir(pnl_dir, *, archive_dir=None, dry_run=False):
    """Import legacy JSON without replacing a newer recordset or inventing completeness."""
    cache_path = Path(pnl_dir).resolve()
    files = sorted(path for path in cache_path.glob("*.json") if not path.name.startswith(".") and path.is_file())
    result = {"migrated": 0, "skipped": 0, "archived_to": None}
    if dry_run:
        result["dry_run"] = True
    if not files:
        return result
    archive = Path(archive_dir).resolve() if archive_dir is not None and not dry_run else None
    with _manifest(cache_path, write=not dry_run) as conn:
        existing = {row["alpha_id"]: row for row in _records(conn, [path.stem for path in files])}
        to_import, to_archive = {}, []
        for path in files:
            alpha_id = path.stem
            metadata_path = cache_path / ".meta" / path.name
            try:
                raw, error = cache_store.load_json(path)
                if error:
                    result["skipped"] += 1
                    continue
                series = _normalize_series(raw)
                metadata, _ = cache_store.load_json(metadata_path)
                proof = matching_legacy_evidence(metadata, alpha_id, raw) or {}
                modified = path.stat().st_mtime
            except (OSError, TypeError, ValueError, OverflowError):
                result["skipped"] += 1
                continue
            if alpha_id in existing:
                result["skipped"] += 1
                if existing[alpha_id]["data_sha256"] != canonical_digest(series):
                    continue
                if _read_records(cache_path, [existing[alpha_id]]).get(alpha_id) is None:
                    continue
            else:
                to_import[alpha_id] = (series, proof, modified)
            to_archive.append((path, metadata_path))
        if to_import and not dry_run:
            target = cache_path / f"base-{uuid4().hex}.parquet"
            _publish_frame(_frame(pl, {aid: record[0] for aid, record in to_import.items()}), target)
            with conn:
                conn.executemany(_UPSERT, (_values(aid, series, proof, target.name, modified)
                                           for aid, (series, proof, modified) in to_import.items()))
        result["migrated"] = len(to_import)
        if archive is not None and archive != cache_path:
            for path, metadata_path in to_archive:
                if _archive_files(archive, [(metadata_path, Path(".meta") / path.name), (path, Path(path.name))]):
                    result["archived_to"] = str(archive)
                else:
                    result["archive_conflicts"] = result.get("archive_conflicts", 0) + 1
    return result
