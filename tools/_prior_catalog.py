"""Offline catalog metadata index and multi-source simulation history ingestion for prior_ranker."""

from __future__ import annotations

from collections import Counter, OrderedDict
from datetime import UTC, datetime
import math
import os as _os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from typing import Any

import numpy as np
import polars as pl

try:
    from ._gm_common import fast_loads as _fast_loads, safe_float as _safe_float
    from ._prior_common import (
        PV_DATASETS,
        _CATALOG_CACHE_FORMAT_VERSION,
        _FLOAT_SENTINEL_BYTES,
        _FLOAT_SENTINEL_KEY,
        _NAN_SENTINEL,
        _NEG_INF_SENTINEL,
        _POS_INF_SENTINEL,
        _SENTINEL_TO_FLOAT,
        _restore_record_floats_inplace,
        _sanitize_record_floats,
        _write_json_atomic,
        load_known_operators,
        parse_fastexpr,
    )
except ImportError:
    from _gm_common import fast_loads as _fast_loads, safe_float as _safe_float
    from _prior_common import (
        PV_DATASETS,
        _CATALOG_CACHE_FORMAT_VERSION,
        _FLOAT_SENTINEL_BYTES,
        _FLOAT_SENTINEL_KEY,
        _NAN_SENTINEL,
        _NEG_INF_SENTINEL,
        _POS_INF_SENTINEL,
        _SENTINEL_TO_FLOAT,
        _restore_record_floats_inplace,
        _sanitize_record_floats,
        _write_json_atomic,
        load_known_operators,
        parse_fastexpr,
    )

_MAX_FIELD_LRU = 8192


class CatalogIndex:
    """Fast in-memory index of BRAIN datasets and datafields from local cache."""

    def __init__(self) -> None:
        self.ds_by_scope: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        self.ds_by_reg: dict[tuple[str, str], dict[str, Any]] = {}
        self.ds_global: dict[str, dict[str, Any]] = {}
        self.ds_field_stats: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        self.field_by_scope: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        self.field_by_reg: dict[tuple[str, str], dict[str, Any]] = {}
        self.field_global: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()
        self._sqlite_conn: sqlite3.Connection | None = None
        self._field_lru: OrderedDict[tuple[str, str, int, str], dict[str, Any] | None] = OrderedDict()
        self._fast_caches_sig: tuple[int, int] | None = None

    def close(self) -> None:
        """Close the underlying read-only SQLite field index connection if open."""
        with self._lock:
            conn = self._sqlite_conn
            self._sqlite_conn = None
            self._field_lru.clear()
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    @staticmethod
    def _rebuild_ds_views(
        ds_by_scope: dict[tuple[str, str, int, str], dict[str, Any]],
    ) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
        """Rebuild ds_by_reg and ds_global views from canonical ds_by_scope entries."""
        ds_by_reg: dict[tuple[str, str], dict[str, Any]] = {}
        ds_global: dict[str, dict[str, Any]] = {}
        for (reg, _univ, delay, did), rec in ds_by_scope.items():
            if (reg, did) not in ds_by_reg or delay == 1:
                ds_by_reg[(reg, did)] = rec
            if did not in ds_global or reg == "GLB":
                ds_global[did] = rec
        return ds_by_reg, ds_global

    @staticmethod
    def _encode_scoped_records(
        mapping: dict[tuple[str, str, int, str], dict[str, Any]],
    ) -> list[list[Any]]:
        """Encode a scoped record dict as [[reg, univ, delay, id], sanitized_rec] entries."""
        return [
            [[reg, univ, int(delay), item_id], _sanitize_record_floats(rec)]
            for (reg, univ, delay, item_id), rec in mapping.items()
        ]

    @staticmethod
    def _decode_scoped_records(
        entries: Any,
        *,
        restore_floats: bool = True,
    ) -> dict[tuple[str, str, int, str], dict[str, Any]]:
        """Decode [[reg, univ, delay, id], rec] entries into a scoped record dict."""
        if not isinstance(entries, list):
            raise ValueError("Expected list for encoded scoped records")
        out: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        for item in entries:
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError("Invalid entry in encoded scoped records")
            raw_key, rec = item
            if not isinstance(raw_key, list) or len(raw_key) != 4 or not isinstance(rec, dict):
                raise ValueError("Invalid key or record in encoded scoped records")
            key = (str(raw_key[0]), str(raw_key[1]), int(raw_key[2]), str(raw_key[3]))
            out[key] = _restore_record_floats_inplace(rec) if restore_floats else rec
        return out

    @staticmethod
    def _encode_field_rows(
        field_by_scope: dict[tuple[str, str, int, str], dict[str, Any]],
    ) -> list[list[Any]]:
        """Encode field_by_scope as compact positional rows with sanitized non-finite floats."""
        isfinite = math.isfinite
        isnan = math.isnan
        nan_s = _NAN_SENTINEL
        pinf_s = _POS_INF_SENTINEL
        ninf_s = _NEG_INF_SENTINEL
        rows: list[list[Any]] = []
        append = rows.append
        for (reg, univ, delay, fid), rec in field_by_scope.items():
            cov = rec["coverage"]
            if not isfinite(cov):
                cov = nan_s if isnan(cov) else (pinf_s if cov > 0 else ninf_s)
            dcov = rec["dateCoverage"]
            if not isfinite(dcov):
                dcov = nan_s if isnan(dcov) else (pinf_s if dcov > 0 else ninf_s)
            ac = rec["alphaCount"]
            if not isfinite(ac):
                ac = nan_s if isnan(ac) else (pinf_s if ac > 0 else ninf_s)
            uc = rec["userCount"]
            if not isfinite(uc):
                uc = nan_s if isnan(uc) else (pinf_s if uc > 0 else ninf_s)
            append([
                reg, univ, delay, fid,
                rec["dataset"], rec["category"], rec["type"],
                cov, dcov, ac, uc, rec["pbvkxvd"],
            ])
        return rows

    @staticmethod
    def _decode_field_rows_into(
        rows: Any,
        idx: CatalogIndex,
        *,
        has_sentinels: bool = True,
    ) -> None:
        """Unpack compact field rows directly into field_by_scope, field_by_reg, and field_global."""
        if not isinstance(rows, list):
            raise ValueError("Expected list for encoded field rows")
        by_scope = idx.field_by_scope
        by_reg = idx.field_by_reg
        by_global = idx.field_global
        s2f = _SENTINEL_TO_FLOAT
        skey = _FLOAT_SENTINEL_KEY
        for row in rows:
            reg, univ, delay, fid, did, cat, ftype, cov, dcov, ac, uc, pbv = row
            if has_sentinels:
                if type(cov) is dict:
                    cov = s2f[cov[skey]]
                if type(dcov) is dict:
                    dcov = s2f[dcov[skey]]
                if type(ac) is dict:
                    ac = s2f[ac[skey]]
                if type(uc) is dict:
                    uc = s2f[uc[skey]]
            rec = {
                "id": fid,
                "dataset": did,
                "category": cat,
                "type": ftype,
                "coverage": cov,
                "dateCoverage": dcov,
                "alphaCount": ac,
                "userCount": uc,
                "pbvkxvd": pbv,
            }
            by_scope[(reg, univ, delay, fid)] = rec
            if (reg, fid) not in by_reg or delay == 1:
                by_reg[(reg, fid)] = rec
            if fid not in by_global or reg == "GLB":
                by_global[fid] = rec

    @staticmethod
    def _build_ds_field_stats(field_by_scope: dict[tuple[str, str, int, str], dict[str, Any]]) -> dict[tuple[str, str, int, str], dict[str, Any]]:
        stats: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        for (reg, univ, delay, _fid), fm in field_by_scope.items():
            did = fm.get("dataset") or ""
            if not did:
                continue
            key = (reg, univ, delay, did)
            st = stats.get(key)
            if st is None:
                st = {"n_matrix": 0, "n_vector": 0, "max_cov": 0.0, "min_ac": 1e9}
                stats[key] = st
            ftype = fm.get("type")
            if ftype == "MATRIX":
                st["n_matrix"] += 1
            elif ftype == "VECTOR":
                st["n_vector"] += 1
            c = fm.get("coverage")
            if c is not None and math.isfinite(c) and c > st["max_cov"]:
                st["max_cov"] = c
            ac = fm.get("alphaCount")
            if ac is not None and math.isfinite(ac) and ac < st["min_ac"]:
                st["min_ac"] = ac
        return stats

    def get_ds_field_stats(
        self,
        region: str,
        universe: str,
        delay: int = 1,
    ) -> dict[str, dict[str, Any]]:
        """Return per-dataset field stats for a (region, universe, delay) scope without mutating cached state."""
        all_stats = self.ds_field_stats or (
            self._build_ds_field_stats(self.field_by_scope) if self.field_by_scope else {}
        )
        return {
            did: st
            for (reg, univ, dly, did), st in all_stats.items()
            if reg == region and univ == universe and dly == delay
        }

    @staticmethod
    def _write_fast_caches(research_dir: Path, sig: tuple[int, int], idx: CatalogIndex) -> None:
        """Persist dataset summary JSON + indexed SQLite field lookup table."""
        ds_summary_json = research_dir / "cache" / "catalog_ds_summary.json"
        fields_db = research_dir / "cache" / "catalog_fields.sqlite"
        if not idx.ds_field_stats and idx.field_by_scope:
            idx.ds_field_stats = CatalogIndex._build_ds_field_stats(idx.field_by_scope)
        scoped_dids = {did for (_reg, _univ, _delay, did) in idx.ds_by_scope}
        extra_ds_global = {
            str(did): _sanitize_record_floats(rec)
            for did, rec in idx.ds_global.items()
            if did not in scoped_dids and isinstance(rec, dict)
        }
        summary_payload: dict[str, Any] = {
            "format_version": _CATALOG_CACHE_FORMAT_VERSION,
            "sig": [int(sig[0]), int(sig[1])],
            "ds_by_scope": CatalogIndex._encode_scoped_records(idx.ds_by_scope),
            "ds_field_stats": CatalogIndex._encode_scoped_records(idx.ds_field_stats),
        }
        if extra_ds_global:
            summary_payload["ds_global_extra"] = extra_ds_global
        try:
            _write_json_atomic(ds_summary_json, summary_payload, pre_sanitized=True)
        except OSError:
            pass

        if idx.field_by_scope:
            tmp_db: Path | None = None
            con: sqlite3.Connection | None = None
            try:
                fields_db.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp_name = tempfile.mkstemp(
                    prefix=f".{fields_db.name}.",
                    suffix=".tmp",
                    dir=str(fields_db.parent),
                )
                _os.close(fd)
                tmp_db = Path(tmp_name)
                con = sqlite3.connect(str(tmp_db))
                con.execute("PRAGMA synchronous=OFF")
                con.execute("PRAGMA journal_mode=OFF")
                con.execute(
                    "CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)"
                )
                con.execute(
                    "CREATE TABLE fields ("
                    "field_id TEXT NOT NULL, region TEXT NOT NULL, universe TEXT NOT NULL, delay INTEGER NOT NULL,"
                    "dataset TEXT, category TEXT, type TEXT, coverage REAL, date_coverage REAL,"
                    "alpha_count REAL, user_count REAL, pbvkxvd INTEGER)"
                )
                con.execute("INSERT INTO meta VALUES ('sig', ?)", (f"{sig[0]}:{sig[1]}",))
                rows = [
                    (
                        fid, reg, univ, int(delay),
                        fm.get("dataset") or "", fm.get("category") or "", fm.get("type") or "",
                        None if not math.isfinite(fm.get("coverage", math.nan)) else float(fm["coverage"]),
                        None if not math.isfinite(fm.get("dateCoverage", math.nan)) else float(fm["dateCoverage"]),
                        float(fm.get("alphaCount") or 0.0),
                        float(fm.get("userCount") or 0.0),
                        1 if fm.get("pbvkxvd") else 0,
                    )
                    for (reg, univ, delay, fid), fm in idx.field_by_scope.items()
                ]
                con.executemany("INSERT INTO fields VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
                con.execute("CREATE INDEX idx_fields_fid ON fields(field_id)")
                con.commit()
                con.close()
                con = None
                tmp_db.replace(fields_db)
            except Exception:
                if con is not None:
                    try:
                        con.close()
                    except sqlite3.Error:
                        pass
                if tmp_db is not None:
                    tmp_db.unlink(missing_ok=True)
        idx._fast_caches_sig = sig

    @classmethod
    def load_fast(cls, research_dir: Path) -> CatalogIndex:
        """Ultra-fast (<0.01s) catalog loader for score-spec / recommend using summary JSON + SQLite."""
        meta_root = research_dir / "cache" / "metadata"
        ds_dir = meta_root / "datasets"
        df_dir = meta_root / "datafields"
        sig = (
            ds_dir.stat().st_mtime_ns if ds_dir.is_dir() else 0,
            df_dir.stat().st_mtime_ns if df_dir.is_dir() else 0,
        )
        ds_summary_json = research_dir / "cache" / "catalog_ds_summary.json"
        fields_db = research_dir / "cache" / "catalog_fields.sqlite"
        if ds_summary_json.is_file() and fields_db.is_file():
            try:
                raw = ds_summary_json.read_bytes()
                has_sentinels = _FLOAT_SENTINEL_BYTES in raw
                obj = _fast_loads(raw)
                if (
                    isinstance(obj, dict)
                    and obj.get("format_version") == _CATALOG_CACHE_FORMAT_VERSION
                    and isinstance(obj.get("sig"), list)
                    and tuple(obj["sig"]) == sig
                ):
                    idx = cls()
                    idx.ds_by_scope = cls._decode_scoped_records(
                        obj["ds_by_scope"], restore_floats=has_sentinels
                    )
                    idx.ds_by_reg, idx.ds_global = cls._rebuild_ds_views(idx.ds_by_scope)
                    extra_global = obj.get("ds_global_extra")
                    if isinstance(extra_global, dict):
                        for did, rec in extra_global.items():
                            if isinstance(rec, dict):
                                idx.ds_global[str(did)] = (
                                    _restore_record_floats_inplace(rec) if has_sentinels else rec
                                )
                    idx.ds_field_stats = cls._decode_scoped_records(
                        obj.get("ds_field_stats") or [], restore_floats=has_sentinels
                    )
                    idx._fast_caches_sig = sig
                    idx._sqlite_conn = sqlite3.connect(
                        f"file:{fields_db}?mode=ro",
                        uri=True,
                        timeout=10,
                        check_same_thread=False,
                    )
                    return idx
            except Exception:
                pass
        # One-time build of fast caches from full index
        full_idx = cls.load(research_dir)
        if full_idx._fast_caches_sig != sig:
            cls._write_fast_caches(research_dir, sig, full_idx)
        if fields_db.is_file():
            full_idx._sqlite_conn = sqlite3.connect(
                f"file:{fields_db}?mode=ro",
                uri=True,
                timeout=10,
                check_same_thread=False,
            )
        return full_idx

    @staticmethod
    def _parse_dataset_record(it: Any) -> tuple[tuple[str, str, int, str], dict[str, Any]] | None:
        """Normalize a raw dataset JSON item into ``((reg, univ, delay, did), rec)``."""
        if not isinstance(it, dict) or not it.get("id"):
            return None
        did = str(it["id"])
        reg = str(it.get("region") or "").upper()
        univ = str(it.get("universe") or "").upper()
        delay = int(it.get("delay") if it.get("delay") is not None else 1)
        cat_raw = it.get("category")
        cat = str(cat_raw.get("id") if isinstance(cat_raw, dict) else (cat_raw or "unknown")).lower()
        themes = [
            str(t.get("id") if isinstance(t, dict) else t)
            for t in (it.get("themes") or [])
        ]
        rec = {
            "id": did,
            "name": str(it.get("name") or did),
            "region": reg,
            "universe": univ,
            "delay": delay,
            "category": cat,
            "underutilized": bool(it.get("underutilized")),
            "pbvkxvd": "PBVkxVD" in themes,
            "themes": themes,
            "alphaCount": float(it.get("alphaCount") or 0),
            "userCount": float(it.get("userCount") or 0),
            "fieldCount": int(it.get("fieldCount") or 0),
            "coverage": float(it.get("coverage")) if it.get("coverage") is not None else math.nan,
            "dateCoverage": float(it.get("dateCoverage")) if it.get("dateCoverage") is not None else math.nan,
            "pyramidMultiplier": float(it.get("pyramidMultiplier") or 1.0),
            "valueScore": float(it.get("valueScore") or 0.0),
        }
        return (reg, univ, delay, did), rec

    @classmethod
    def load(cls, research_dir: Path, force: bool = False) -> CatalogIndex:
        """Load full catalog index from safe JSON cache or rebuild from `cache/metadata/`."""
        meta_root = research_dir / "cache" / "metadata"
        cache_json = research_dir / "cache" / "catalog_index_cache.json"
        ds_dir = meta_root / "datasets"
        df_dir = meta_root / "datafields"
        sig = (
            ds_dir.stat().st_mtime_ns if ds_dir.is_dir() else 0,
            df_dir.stat().st_mtime_ns if df_dir.is_dir() else 0,
        )
        if not force and cache_json.is_file():
            try:
                raw = cache_json.read_bytes()
                has_sentinels = _FLOAT_SENTINEL_BYTES in raw
                cached = _fast_loads(raw)
                del raw
                if (
                    isinstance(cached, dict)
                    and cached.get("format_version") == _CATALOG_CACHE_FORMAT_VERSION
                    and isinstance(cached.get("sig"), list)
                    and tuple(cached["sig"]) == sig
                ):
                    idx = cls()
                    idx.ds_by_scope = cls._decode_scoped_records(
                        cached["ds_by_scope"], restore_floats=has_sentinels
                    )
                    idx.ds_by_reg, idx.ds_global = cls._rebuild_ds_views(idx.ds_by_scope)
                    idx.ds_field_stats = cls._decode_scoped_records(
                        cached.get("ds_field_stats") or [], restore_floats=has_sentinels
                    )
                    field_rows = cached.pop("field_by_scope")
                    del cached
                    cls._decode_field_rows_into(field_rows, idx, has_sentinels=has_sentinels)
                    del field_rows
                    return idx
            except Exception:
                pass

        idx = cls()

        # 1. Datasets JSONs
        if ds_dir.is_dir():
            for f in sorted(ds_dir.glob("*.json")):
                try:
                    obj = _fast_loads(f.read_bytes())
                except Exception:
                    continue
                pay = obj.get("payload")
                items = pay.get("results", []) if isinstance(pay, dict) else (pay if isinstance(pay, list) else [])
                for it in items:
                    parsed = cls._parse_dataset_record(it)
                    if parsed is None:
                        continue
                    scope_key, rec = parsed
                    reg, _univ, delay, did = scope_key
                    idx.ds_by_scope[scope_key] = rec
                    if (reg, did) not in idx.ds_by_reg or delay == 1:
                        idx.ds_by_reg[(reg, did)] = rec
                    if did not in idx.ds_global or reg == "GLB":
                        idx.ds_global[did] = rec

        # Also check singular dataset/ files
        ds_sing = meta_root / "dataset"
        if ds_sing.is_dir():
            for f in sorted(ds_sing.glob("*.json")):
                try:
                    obj = _fast_loads(f.read_bytes())
                    it = obj.get("payload", obj)
                    parsed = cls._parse_dataset_record(it)
                    if parsed is None:
                        continue
                    scope_key, rec = parsed
                    if scope_key in idx.ds_by_scope:
                        continue
                    reg, _univ, _delay, did = scope_key
                    idx.ds_by_scope[scope_key] = rec
                    idx.ds_by_reg.setdefault((reg, did), rec)
                    idx.ds_global.setdefault(did, rec)
                except Exception:
                    continue

        # 2. Datafields Parquets
        df_dir = meta_root / "datafields"
        if df_dir.is_dir():
            for p in sorted(df_dir.glob("*.parquet")):
                try:
                    schema = pl.read_parquet_schema(p)
                    if "id" not in schema:
                        continue
                    want = [c for c in ("id", "dataset", "category", "region", "delay", "universe",
                                        "type", "dateCoverage", "coverage", "userCount", "alphaCount", "themes")
                            if c in schema]
                    frame = pl.read_parquet(p, columns=want)
                    if frame.is_empty():
                        continue
                    cols = frame.to_dict(as_series=False)
                    n = len(cols["id"])
                    ids = cols["id"]
                    dss = cols.get("dataset") or [None] * n
                    cats = cols.get("category") or [None] * n
                    regs = cols.get("region") or [""] * n
                    univs = cols.get("universe") or [""] * n
                    delays = cols.get("delay") or [1] * n
                    types = cols.get("type") or [""] * n
                    dcovs = cols.get("dateCoverage") or [None] * n
                    covs = cols.get("coverage") or [None] * n
                    acnts = cols.get("alphaCount") or [0] * n
                    ucnts = cols.get("userCount") or [0] * n
                    thms = cols.get("themes") or [None] * n

                    for i in range(n):
                        fid = ids[i]
                        if not fid:
                            continue
                        ds_v = dss[i]
                        did = ds_v.get("id") if isinstance(ds_v, dict) else (str(ds_v) if ds_v else "")
                        cat_v = cats[i]
                        cat = str(cat_v.get("id") if isinstance(cat_v, dict) else (cat_v or "")).lower()
                        reg = str(regs[i] or "").upper()
                        univ = str(univs[i] or "").upper()
                        delay = int(delays[i]) if delays[i] is not None else 1
                        ftype = str(types[i] or "").upper()
                        tlist = thms[i] or []
                        has_pbv = any((t.get("id") if isinstance(t, dict) else t) == "PBVkxVD" for t in tlist) if isinstance(tlist, list) else False
                        rec = {
                            "id": fid,
                            "dataset": did,
                            "category": cat,
                            "type": ftype,
                            "coverage": float(covs[i]) if covs[i] is not None else math.nan,
                            "dateCoverage": float(dcovs[i]) if dcovs[i] is not None else math.nan,
                            "alphaCount": float(acnts[i]) if acnts[i] is not None else 0.0,
                            "userCount": float(ucnts[i]) if ucnts[i] is not None else 0.0,
                            "pbvkxvd": has_pbv,
                        }
                        idx.field_by_scope[(reg, univ, delay, fid)] = rec
                        if (reg, fid) not in idx.field_by_reg or delay == 1:
                            idx.field_by_reg[(reg, fid)] = rec
                        if fid not in idx.field_global or reg == "GLB":
                            idx.field_global[fid] = rec
                except Exception:
                    continue

        try:
            idx.ds_field_stats = cls._build_ds_field_stats(idx.field_by_scope)
            _write_json_atomic(
                cache_json,
                {
                    "format_version": _CATALOG_CACHE_FORMAT_VERSION,
                    "sig": [int(sig[0]), int(sig[1])],
                    "ds_by_scope": cls._encode_scoped_records(idx.ds_by_scope),
                    "ds_field_stats": cls._encode_scoped_records(idx.ds_field_stats),
                    "field_by_scope": cls._encode_field_rows(idx.field_by_scope),
                },
                pre_sanitized=True,
            )
            cls._write_fast_caches(research_dir, sig, idx)
            idx._fast_caches_sig = sig
        except OSError:
            pass
        return idx

    def lookup_field(self, field_id: str, region: str = "", universe: str = "", delay: int = 1) -> dict[str, Any] | None:
        """Look up field metadata by scope, region, or global fallback (thread-safe)."""
        r = (region or "").upper()
        u = (universe or "").upper()
        if self.field_by_scope:
            return (
                self.field_by_scope.get((r, u, delay, field_id))
                or self.field_by_reg.get((r, field_id))
                or self.field_global.get(field_id)
            )
        ckey = (r, u, int(delay), field_id)
        with self._lock:
            conn = self._sqlite_conn
            if conn is None:
                return None
            if ckey in self._field_lru:
                self._field_lru.move_to_end(ckey)
                return self._field_lru[ckey]
            rows = conn.execute(
                "SELECT region, universe, delay, dataset, category, type, coverage, date_coverage, alpha_count, user_count, pbvkxvd "
                "FROM fields WHERE field_id = ?",
                (field_id,),
            ).fetchall()
            best = None
            best_prio = -1
            for row in rows:
                rr, ru, rd = row[0], row[1], int(row[2])
                if rr == r and ru == u and rd == int(delay):
                    prio = 5
                elif rr == r and rd == 1:
                    prio = 4
                elif rr == r:
                    prio = 3
                elif rr == "GLB":
                    prio = 2
                else:
                    prio = 1
                if prio > best_prio:
                    best_prio = prio
                    best = {
                        "id": field_id,
                        "dataset": row[3] or "",
                        "category": row[4] or "",
                        "type": row[5] or "",
                        "coverage": float(row[6]) if row[6] is not None else math.nan,
                        "dateCoverage": float(row[7]) if row[7] is not None else math.nan,
                        "alphaCount": float(row[8]) if row[8] is not None else 0.0,
                        "userCount": float(row[9]) if row[9] is not None else 0.0,
                        "pbvkxvd": bool(row[10]),
                    }
            self._field_lru[ckey] = best
            self._field_lru.move_to_end(ckey)
            while len(self._field_lru) > _MAX_FIELD_LRU:
                self._field_lru.popitem(last=False)
            return best

    def lookup_dataset(self, ds_id: str, region: str = "", universe: str = "", delay: int = 1) -> dict[str, Any] | None:
        if not ds_id:
            return None
        r = (region or "").upper()
        u = (universe or "").upper()
        return (
            self.ds_by_scope.get((r, u, delay, ds_id))
            or self.ds_by_reg.get((r, ds_id))
            or self.ds_global.get(ds_id)
        )

    def resolve_expression_meta(
        self, fields: list[str], region: str, universe: str, delay: int = 1
    ) -> dict[str, Any]:
        datasets: list[str] = []
        seen_ds: set[str] = set()
        f_ac: list[float] = []
        f_uc: list[float] = []
        f_ypu: list[float] = []
        f_cov: list[float] = []
        f_dcov: list[float] = []
        has_vec = 0
        f_pbv = False

        for fid in fields:
            meta = self.lookup_field(fid, region, universe, delay)
            if meta:
                did = meta.get("dataset") or ""
                if did and did not in seen_ds:
                    seen_ds.add(did)
                    datasets.append(did)
                ac_v = float(meta["alphaCount"]) if meta.get("alphaCount") is not None else math.nan
                uc_v = float(meta["userCount"]) if meta.get("userCount") is not None else math.nan
                if math.isfinite(ac_v):
                    f_ac.append(ac_v)
                if math.isfinite(uc_v):
                    f_uc.append(uc_v)
                if math.isfinite(ac_v) and math.isfinite(uc_v):
                    f_ypu.append(ac_v / max(1.0, uc_v))
                if meta.get("coverage") is not None and math.isfinite(meta["coverage"]):
                    f_cov.append(float(meta["coverage"]))
                if meta.get("dateCoverage") is not None and math.isfinite(meta["dateCoverage"]):
                    f_dcov.append(float(meta["dateCoverage"]))
                if meta.get("type") == "VECTOR":
                    has_vec = 1
                if meta.get("pbvkxvd"):
                    f_pbv = True
            else:
                # Fallback heuristic prefix mapping for common families when uncached
                did = _infer_dataset_from_field(fid)
                if did and did not in seen_ds:
                    seen_ds.add(did)
                    datasets.append(did)

        non_pv_ds = [d for d in datasets if d not in PV_DATASETS]
        primary_ds = non_pv_ds[0] if non_pv_ds else (datasets[0] if datasets else "unknown")
        n_datasets = len(datasets)
        is_single_dataset = int(n_datasets == 1 and primary_ds != "unknown")

        ds_meta = self.lookup_dataset(primary_ds, region, universe, delay)
        if ds_meta:
            ds_cat = ds_meta["category"]
            ds_ac = ds_meta["alphaCount"]
            ds_uc = ds_meta["userCount"]
            ds_cov = ds_meta["coverage"]
            ds_dcov = ds_meta["dateCoverage"]
            ds_uu = int(ds_meta["underutilized"])
            ds_pbv = int(ds_meta["pbvkxvd"] or f_pbv)
            ds_pmult = ds_meta["pyramidMultiplier"]
            ds_vscore = ds_meta["valueScore"]
        else:
            ds_cat = "unknown"
            ds_ac = math.nan
            ds_uc = math.nan
            ds_cov = math.nan
            ds_dcov = math.nan
            ds_uu = 0
            ds_pbv = int(f_pbv)
            ds_pmult = 1.0
            ds_vscore = 0.0

        ds_ypu = (ds_ac / max(1.0, ds_uc)) if (math.isfinite(ds_ac) and math.isfinite(ds_uc)) else math.nan
        return {
            "primary_dataset": primary_ds,
            "datasets_str": ",".join(datasets),
            "n_datasets": n_datasets,
            "is_single_dataset": is_single_dataset,
            "ds_category": ds_cat,
            "ds_alpha_count": ds_ac,
            "ds_user_count": ds_uc,
            "ds_yield_per_user": ds_ypu,
            "ds_coverage": ds_cov,
            "ds_date_coverage": ds_dcov,
            "ds_underutilized": ds_uu,
            "ds_pbvkxvd": ds_pbv,
            "ds_pyramid_mult": ds_pmult,
            "ds_value_score": ds_vscore,
            "field_alpha_count_max": max(f_ac) if f_ac else math.nan,
            "field_alpha_count_mean": float(np.mean(f_ac)) if f_ac else math.nan,
            "field_user_count_max": max(f_uc) if f_uc else math.nan,
            "field_user_count_mean": float(np.mean(f_uc)) if f_uc else math.nan,
            "field_yield_per_user_max": max(f_ypu) if f_ypu else math.nan,
            "field_coverage_min": min(f_cov) if f_cov else math.nan,
            "field_date_coverage_min": min(f_dcov) if f_dcov else math.nan,
            "field_has_vector": has_vec,
        }


_PREFIX_DS_MAP = [
    ("tm_", "techindi_model"),
    ("anl10_", "analyst10"), ("anl11_", "analyst11"), ("anl14_", "analyst14"),
    ("anl4_", "analyst4"), ("anl45_", "analyst45"), ("anl47_", "analyst47"),
    ("anl69_", "analyst69"), ("anl93_", "analyst93"),
    ("fnd2_", "fundamental2"), ("fnd6_", "fundamental6"), ("fnd17_", "fundamental17"),
    ("fnd21_", "fundamental21"), ("fnd23_", "fundamental23"), ("fnd27_", "fundamental27"),
    ("fnd28_", "fundamental28"), ("fnd72_", "fundamental72"), ("fnd90_", "fundamental90"),
    ("fnd94_", "fundamental94"),
    ("mdl26_", "model26"), ("mdl28_", "model28"), ("mdl29_", "model29"),
    ("mdl30_", "model30"), ("mdl31_", "model31"), ("mdl36_", "model36"),
    ("mdl50_", "model50"), ("mdl77_", "model77"), ("mdl109_", "model109"),
    ("mdl110_", "model110"), ("mdl175_", "model175"), ("mdl264_", "model264"),
    ("nws7_", "news7"), ("nws29_", "news29"), ("nws31_", "news31"),
    ("nws46_", "news46"), ("nws48_", "news48"), ("nws50_", "news50"),
    ("nws79_", "news79"), ("nws84_", "news84"), ("nws85_", "news85"),
    ("snt21_", "sentiment21"), ("snt22_", "sentiment22"), ("snt23_", "sentiment23"),
    ("snt27_", "sentiment27"),
    ("rsk60_", "risk60"), ("rsk62_", "risk62"), ("rsk68_", "risk68"),
    ("rsk70_", "risk70"), ("rsk72_", "risk72"),
    ("oth419_", "other419"), ("oth432_", "other432"), ("oth455_", "other455"),
    ("oth460_", "other460"), ("oth466_", "other466"), ("oth496_", "other496"),
    ("oth551_", "other551"), ("oth561_", "other561"),
    ("ins", "institutions6"),
]
_PV_FIELDS = frozenset({
    "close", "open", "high", "low", "volume", "vwap", "returns", "adv20", "adv60",
    "cap", "sharesout", "dividend", "historical_volatility_10", "historical_volatility_20",
    "historical_volatility_60", "historical_volatility_120", "historical_volatility_180",
})


def _infer_dataset_from_field(fid: str) -> str:
    fl = fid.lower()
    if fl in _PV_FIELDS:
        return "pv1"
    for pfx, ds in _PREFIX_DS_MAP:
        if fl.startswith(pfx):
            return ds
    return ""


# ---------------------------------------------------------------------------
# Data Normalization & Multi-Source Unified Ingestion
# ---------------------------------------------------------------------------

def _norm_turnover_pct(v: Any) -> float:
    x = _safe_float(v)
    if not math.isfinite(x):
        return math.nan
    # alpha-registry stores fraction (0.15 = 15%), ledgers store percent (15.0)
    return x * 100.0 if abs(x) <= 1.5 else x


def _norm_margin_bps(v: Any) -> float:
    x = _safe_float(v)
    if not math.isfinite(x):
        return math.nan
    # alpha-registry stores fraction (0.0012 = 12 bps), ledgers store bps (12.0)
    if x == 0.0:
        return 0.0
    return x * 10000.0 if abs(x) < 0.25 else x


def _extract_checks_dict(checks: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(checks, list):
        tmp = {}
        for item in checks:
            if isinstance(item, dict) and item.get("name"):
                tmp[item["name"]] = item
        checks = tmp
    if not isinstance(checks, dict):
        return out

    def _val(name: str) -> float:
        c = checks.get(name)
        if isinstance(c, dict):
            return _safe_float(c.get("value"))
        return math.nan

    def _res(name: str) -> str:
        c = checks.get(name)
        if isinstance(c, dict):
            return str(c.get("expected_result") or c.get("result") or "").upper()
        return ""

    out["prod_corr"] = _val("PROD_CORRELATION")
    out["self_corr"] = _val("SELF_CORRELATION")
    out["cluster_test"] = _val("CLUSTER_TEST")
    out["pool_orth"] = _val("POOL_ORTHOGONAL")
    out["sharpe_2y"] = _val("LOW_2Y_SHARPE")
    out["sub_univ_sharpe"] = _val("LOW_SUB_UNIVERSE_SHARPE")
    out["glb_amer_sharpe"] = _val("LOW_GLB_AMER_SHARPE")
    out["glb_emea_sharpe"] = _val("LOW_GLB_EMEA_SHARPE")
    out["glb_apac_sharpe"] = _val("LOW_GLB_APAC_SHARPE")
    out["prod_res"] = _res("PROD_CORRELATION")
    out["clust_res"] = _res("CLUSTER_TEST")

    mt = checks.get("MATCHES_THEMES")
    if isinstance(mt, dict):
        tids = []
        max_mult = 1.0
        for th in mt.get("themes") or []:
            if isinstance(th, dict) and th.get("id"):
                tids.append(str(th["id"]))
                m = _safe_float(th.get("multiplier"))
                if math.isfinite(m) and m > max_mult:
                    max_mult = m
        out["matched_themes"] = ",".join(sorted(set(tids)))
        out["matched_theme_mult"] = max_mult
    return out


def _merge_record(dst: dict[str, Any], src: dict[str, Any]) -> None:
    """Merge src into dst, preserving richest/non-null metrics, checks, and submitted status."""
    # Status priority: ACTIVE > SUBMITTED > UNSUBMITTED
    st_prio = {"ACTIVE": 3, "SUBMITTED": 2, "UNSUBMITTED": 1, "": 0}
    s_old = str(dst.get("status") or "").upper()
    s_new = str(src.get("status") or "").upper()
    if st_prio.get(s_new, 0) > st_prio.get(s_old, 0):
        dst["status"] = s_new
    if src.get("is_submitted"):
        dst["is_submitted"] = True

    old_mode = str(dst.get("mode") or "").upper()
    new_mode = str(src.get("mode") or "").upper()
    upgrading_to_full = new_mode == "FULL" and old_mode not in ("FULL", "")

    # Prefer non-empty expression & settings (allowing concrete values to replace normalized sentinels)
    for k in ("region", "neutralization"):
        sv_s = src.get(k)
        dv_s = dst.get(k)
        if sv_s and (not dv_s or (dv_s == "OTHER" and sv_s != "OTHER")):
            dst[k] = sv_s
    if src.get("nan_handling") and (
        not dst.get("nan_handling")
        or (dst.get("nan_handling") == "OFF" and src.get("nan_handling") != "OFF")
    ):
        dst["nan_handling"] = src["nan_handling"]
    for k in ("expression", "universe", "tag", "mode", "ts"):
        if src.get(k) and not dst.get(k):
            dst[k] = src[k]
    if new_mode == "FULL" and old_mode != "FULL":
        dst["mode"] = "FULL"
    if src.get("expression") and len(str(src["expression"])) > len(str(dst.get("expression") or "")):
        dst["expression"] = src["expression"]

    # Simulation parameters: fill when missing/NaN
    for k in ("delay", "decay", "truncation"):
        sv = src.get(k)
        if sv is not None and not (isinstance(sv, float) and not math.isfinite(sv)):
            dv = dst.get(k)
            if dv is None or (isinstance(dv, float) and not math.isfinite(dv)):
                dst[k] = sv

    # Performance metrics: fill if dst is NaN, or overwrite when FULL simulation replaces QUICK
    for k in (
        "sharpe", "fitness", "turnover_pct", "margin_bps",
        "te_sharpe", "te_pct", "ic_sharpe", "ic_retention",
        "local_prod_est", "local_prod_proj", "local_self_max",
        "local_self_same_region",
    ):
        sv = src.get(k)
        if sv is not None and not (isinstance(sv, float) and not math.isfinite(sv)):
            dv = dst.get(k)
            if dv is None or (isinstance(dv, float) and not math.isfinite(dv)) or upgrading_to_full:
                dst[k] = sv

    sv_nf = src.get("nfail")
    if isinstance(sv_nf, int) and not isinstance(sv_nf, bool) and sv_nf >= 0:
        dv_nf = dst.get("nfail", -1)
        if dv_nf is None or (isinstance(dv_nf, (int, float)) and dv_nf < 0) or upgrading_to_full or src.get("_is_live_check"):
            dst["nfail"] = sv_nf

    # Live checks: always fill if missing, or overwrite with newer live check
    for k in ("prod_corr", "self_corr", "cluster_test", "pool_orth", "sharpe_2y",
              "sub_univ_sharpe", "glb_amer_sharpe", "glb_emea_sharpe", "glb_apac_sharpe",
              "matched_theme_mult"):
        sv = src.get(k)
        if sv is not None and isinstance(sv, (int, float)) and math.isfinite(float(sv)):
            if dst.get(k) is None or not math.isfinite(float(dst.get(k, math.nan))) or src.get("_is_live_check"):
                dst[k] = float(sv)

    for k in ("matched_themes", "prod_res", "clust_res", "fails_str"):
        if src.get(k):
            if not dst.get(k) or src.get("_is_live_check") or (k == "fails_str" and upgrading_to_full):
                dst[k] = src[k]
    if src.get("has_metadata_desc"):
        dst["has_metadata_desc"] = True
    if src.get("source"):
        dst["sources"].add(src["source"])


def _parse_iso_utc(raw: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp or YYYY-MM-DD date string into an aware UTC datetime."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def ingest_all_history(
    research_dir: Path,
    verbose: bool = True,
    *,
    registry_path: Path | None = None,
    asof_cutoff: datetime | None = None,
    exclude_alpha_ids: set[str] | frozenset[str] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Scan all historical sources, deduplicate by alpha_id, parse FASTEXPR, join catalog."""
    t0 = time.time()
    excl = frozenset(str(x) for x in (exclude_alpha_ids or ()) if x)
    known_ops = load_known_operators(research_dir)
    if verbose:
        print(f"[build] Loading catalog metadata ({research_dir / 'cache' / 'metadata'})...")
    catalog = CatalogIndex.load(research_dir)
    if verbose:
        print(f"[build] Catalog loaded in {time.time()-t0:.1f}s: "
              f"{len(catalog.ds_by_scope)} scoped datasets, {len(catalog.field_by_scope)} scoped datafields")

    records: dict[str, dict[str, Any]] = {}
    stats = Counter()
    from research_app import consultant_scope
    c_state = consultant_scope.load_consultant_state(research_dir)

    def _get_or_init(aid: str) -> dict[str, Any]:
        rec = records.get(aid)
        if rec is None:
            rec = {
                "alpha_id": aid, "status": "UNSUBMITTED", "is_submitted": False,
                "expression": "", "region": "", "universe": "", "delay": 1,
                "neutralization": "", "decay": math.nan, "truncation": math.nan,
                "nan_handling": "", "mode": "", "tag": "", "ts": "",
                "sharpe": math.nan, "fitness": math.nan, "turnover_pct": math.nan,
                "margin_bps": math.nan, "te_sharpe": math.nan, "te_pct": math.nan,
                "ic_sharpe": math.nan, "ic_retention": math.nan,
                "nfail": -1, "fails_str": "",
                "local_prod_est": math.nan, "local_prod_proj": math.nan,
                "local_self_max": math.nan, "local_self_same_region": math.nan,
                "prod_corr": math.nan, "self_corr": math.nan, "cluster_test": math.nan,
                "pool_orth": math.nan, "sharpe_2y": math.nan, "sub_univ_sharpe": math.nan,
                "glb_amer_sharpe": math.nan, "glb_emea_sharpe": math.nan, "glb_apac_sharpe": math.nan,
                "prod_res": "", "clust_res": "", "matched_themes": "", "matched_theme_mult": 1.0,
                "has_metadata_desc": False, "sources": set(),
            }
            records[aid] = rec
        return rec

    # 1. alpha-registry.jsonl (streamed)
    reg_path = Path(registry_path) if registry_path is not None else (research_dir / "alpha-registry.jsonl")
    if reg_path.is_file():
        with open(reg_path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                stats["raw_registry_lines"] += 1
                try:
                    obj = _fast_loads(line)
                except Exception:
                    continue
                aid = obj.get("alpha_id") or obj.get("id")
                if not aid or not isinstance(aid, str) or aid in excl or aid.startswith("failure:"):
                    continue
                ts_raw = str(obj.get("recorded_at") or obj.get("ts") or "")
                if asof_cutoff is not None:
                    row_dt = _parse_iso_utc(ts_raw)
                    if row_dt is None or row_dt >= asof_cutoff:
                        continue
                st = str(obj.get("status") or "UNSUBMITTED").upper()
                sett = obj.get("settings") or {}
                met = (
                    obj.get("metrics")
                    or obj.get("train")
                    or obj.get("is")
                    or obj
                )
                if not isinstance(met, dict):
                    met = {}
                extra = obj.get("extra") if isinstance(obj.get("extra"), dict) else {}
                ic_blk = extra.get("investabilityConstrained") if isinstance(extra.get("investabilityConstrained"), dict) else {}
                ic_sh = _safe_float(ic_blk.get("sharpe"))
                raw_sh = _safe_float(met.get("sharpe"))
                ic_ret = (ic_sh / raw_sh) if (math.isfinite(ic_sh) and math.isfinite(raw_sh) and abs(raw_sh) > 0.1) else math.nan
                oos_test = ((obj.get("out_of_sample") or {}).get("test") or {}) if isinstance(obj.get("out_of_sample"), dict) else {}
                te_sh_reg = _safe_float(oos_test.get("sharpe"))
                chk = _extract_checks_dict(obj.get("checks"))
                raw_fails = obj.get("failing_checks")
                fails = raw_fails if isinstance(raw_fails, list) else None
                tp = str(sett.get("testPeriod") or "")
                mode = "QUICK" if tp and tp.upper() not in ("P0Y0M", "P0Y", "NONE") else "FULL"
                is_non_cons = consultant_scope.is_non_consultant_alpha(obj, consultant_state=c_state)
                if is_non_cons and st in ("ACTIVE", "SUBMITTED"):
                    stats["non_consultant_active_ignored"] += 1
                src = {
                    "status": "NON_CONSULTANT_IGNORED" if (is_non_cons and st in ("ACTIVE", "SUBMITTED")) else st,
                    "is_submitted": (st in ("ACTIVE", "SUBMITTED")) and not is_non_cons,
                    "expression": obj.get("expression") or obj.get("expr") or "",
                    "region": str(sett.get("region") or obj.get("region") or "").upper(),
                    "universe": str(sett.get("universe") or "").upper(),
                    "delay": int(sett.get("delay")) if sett.get("delay") is not None else 1,
                    "neutralization": str(sett.get("neutralization") or "").upper(),
                    "decay": _safe_float(sett.get("decay")),
                    "truncation": _safe_float(sett.get("truncation")),
                    "nan_handling": str(sett.get("nanHandling") or "").upper(),
                    "mode": mode,
                    "ts": ts_raw,
                    "sharpe": raw_sh,
                    "fitness": _safe_float(met.get("fitness")),
                    "turnover_pct": _norm_turnover_pct(met.get("turnover")),
                    "margin_bps": _norm_margin_bps(met.get("margin")),
                    "te_sharpe": te_sh_reg,
                    "ic_sharpe": ic_sh,
                    "ic_retention": ic_ret,
                    "nfail": len(fails) if fails is not None else -1,
                    "fails_str": ",".join(str(x) for x in fails) if fails is not None else "",
                    "source": "registry",
                    **chk,
                }
                _merge_record(_get_or_init(aid), src)

    # 2. Platform snapshot sidecar (confirmed ACTIVE IDs; omitted under point-in-time `asof_cutoff`)
    snap_path = research_dir / "alpha-registry.jsonl.platform.json"
    if asof_cutoff is None and snap_path.is_file():
        try:
            snap = _fast_loads(snap_path.read_bytes())
            for key in ("member_ids", "confirmed_alpha_ids", "active_ids"):
                for item in snap.get(key) or []:
                    aid = item.get("id") if isinstance(item, dict) else item
                    if isinstance(aid, str) and aid and aid not in excl:
                        if consultant_scope.is_non_consultant_alpha(aid, consultant_state=c_state):
                            stats["non_consultant_snapshot_ignored"] += 1
                            continue
                        rec = _get_or_init(aid)
                        if rec["status"] == "NON_CONSULTANT_IGNORED":
                            continue
                        rec["status"] = "ACTIVE"
                        rec["is_submitted"] = True
                        stats["platform_active_marks"] += 1
        except Exception:
            pass

    # 3. All wave ledgers (`specs/**/*ledger*.jsonl` + top-level `*ledger*.jsonl`, excluding `reg_path`)
    ledger_files = _discover_history_sources(research_dir, registry_path=reg_path)["ledger_files"]
    stats["ledger_files"] = len(ledger_files)
    for lp in ledger_files:
        try:
            with open(lp, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    stats["raw_ledger_lines"] += 1
                    try:
                        r = _fast_loads(line)
                    except Exception:
                        continue
                    aid = r.get("id") or r.get("alpha_id")
                    if not aid or not isinstance(aid, str) or aid in excl:
                        continue
                    ts_led = str(r.get("ts") or r.get("recorded_at") or "")
                    if asof_cutoff is not None:
                        led_dt = _parse_iso_utc(ts_led)
                        if led_dt is None or led_dt >= asof_cutoff:
                            continue
                    fails = r.get("fails") or []
                    src = {
                        "expression": r.get("expr") or r.get("expression") or "",
                        "region": str(r.get("reg") or r.get("region") or "").upper(),
                        "universe": str(r.get("univ") or r.get("universe") or "").upper(),
                        "delay": int(r.get("delay")) if r.get("delay") is not None else 1,
                        "neutralization": str(r.get("neu") or r.get("neutralization") or "").upper(),
                        "decay": _safe_float(r.get("dec") if "dec" in r else r.get("decay")),
                        "truncation": _safe_float(r.get("trunc") if "trunc" in r else r.get("truncation")),
                        "nan_handling": str(r.get("nanHandling") or "").upper(),
                        "mode": str(r.get("mode") or "").upper(),
                        "tag": str(r.get("tag") or r.get("label") or ""),
                        "ts": ts_led,
                        "sharpe": _safe_float(r.get("S") if "S" in r else r.get("sharpe")),
                        "fitness": _safe_float(r.get("F") if "F" in r else r.get("fitness")),
                        "turnover_pct": _norm_turnover_pct(r.get("TO") if "TO" in r else r.get("turnover")),
                        "margin_bps": _norm_margin_bps(r.get("M") if "M" in r else r.get("margin")),
                        "te_sharpe": _safe_float(r.get("TE")),
                        "te_pct": _safe_float(r.get("TE_pct")),
                        "ic_sharpe": _safe_float(r.get("ic_S")),
                        "ic_retention": _safe_float(r.get("ic_ret")),
                        "nfail": int(r["nfail"]) if isinstance(r.get("nfail"), int) else -1,
                        "fails_str": ",".join(str(x) for x in fails) if isinstance(fails, list) else "",
                        "local_prod_est": _safe_float(r.get("local_prod_est")),
                        "local_prod_proj": _safe_float(r.get("local_prod_proj")),
                        "local_self_max": _safe_float(r.get("local_self_max")),
                        "local_self_same_region": _safe_float(r.get("local_self_same_region")),
                        "source": "ledger",
                    }
                    _merge_record(_get_or_init(aid), src)
        except Exception:
            continue

    # 4. Live check JSONs (`specs/**/*check*.json` + `night-*/*check*.json` + top-level `*check*.json`)
    check_files: list[Path] = []
    if (research_dir / "specs").is_dir():
        check_files.extend((research_dir / "specs").rglob("*check*.json"))
    check_files.extend(research_dir.glob("*check*.json"))
    for nd in research_dir.glob("night-*"):
        if nd.is_dir():
            check_files.extend(nd.glob("*check*.json"))
    check_files = sorted(set(check_files))
    stats["check_files"] = len(check_files)
    for cp in check_files:
        try:
            obj = _fast_loads(cp.read_bytes())
        except Exception:
            continue
        items_to_process: list[tuple[str, dict[str, Any]]] = []
        if isinstance(obj, dict) and isinstance(obj.get("data"), dict) and isinstance(obj["data"].get("results"), list):
            for res in obj["data"]["results"]:
                if isinstance(res, dict) and res.get("alpha_id"):
                    items_to_process.append((str(res["alpha_id"]), res))
        elif isinstance(obj, dict) and obj.get("alpha_id") and isinstance(obj.get("checks"), (dict, list)):
            items_to_process.append((str(obj["alpha_id"]), obj))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, dict) and isinstance(k, str) and len(k) in (7, 8, 9):
                    if "checks" in v or "PROD_CORRELATION" in v or "prod" in v:
                        items_to_process.append((k, v))
        elif isinstance(obj, list):
            for res in obj:
                if isinstance(res, dict) and (res.get("alpha_id") or res.get("id")):
                    items_to_process.append((str(res.get("alpha_id") or res.get("id")), res))

        for aid, res in items_to_process:
            if aid in excl:
                continue
            if asof_cutoff is not None:
                if aid not in records:
                    continue
                chk_dt = _parse_iso_utc(res.get("checked_at") or res.get("recorded_at") or res.get("ts"))
                if chk_dt is None or chk_dt >= asof_cutoff:
                    continue
            stats["raw_check_entries"] += 1
            chk = _extract_checks_dict(res.get("checks") if "checks" in res else res)
            if not any(math.isfinite(chk.get(k, math.nan)) for k in ("prod_corr", "self_corr", "cluster_test", "pool_orth")):
                # Also check shorthand keys
                for sk, dk in (("prod", "prod_corr"), ("self", "self_corr"), ("clust", "cluster_test"),
                               ("cluster", "cluster_test"), ("max_prod", "prod_corr")):
                    v = _safe_float(res.get(sk))
                    if math.isfinite(v):
                        chk[dk] = v
            chk["_is_live_check"] = True
            chk["source"] = "live_check"
            if res.get("region"):
                chk["region"] = str(res["region"]).upper()
            _merge_record(_get_or_init(aid), chk)

    # 5. prod-anchors.json
    pa_path = research_dir / "prod-anchors.json"
    if pa_path.is_file():
        try:
            pa = _fast_loads(pa_path.read_bytes())
            anchors = pa.get("anchors") if isinstance(pa, dict) else {}
            if isinstance(anchors, dict):
                for aid, info in anchors.items():
                    if not isinstance(info, dict) or aid in excl:
                        continue
                    if asof_cutoff is not None:
                        anc_dt = _parse_iso_utc(info.get("updated_at") or info.get("recorded_at"))
                        if anc_dt is None or anc_dt >= asof_cutoff or aid not in records:
                            continue
                    mp = _safe_float(info.get("max_prod"))
                    if math.isfinite(mp):
                        stats["prod_anchors_merged"] += 1
                        _merge_record(_get_or_init(aid), {"prod_corr": mp, "source": "prod_anchors"})
        except Exception:
            pass

    # 6. metadata-log (workspace.db SQLite WAL with automatic legacy metadata-log.jsonl import)
    ml_path = research_dir / "metadata-log.jsonl"
    try:
        import workspace_db

        for o in workspace_db.list_metadata_logs(ml_path):
            aid = o.get("alpha_id")
            if not aid or aid in excl:
                continue
            if asof_cutoff is not None:
                m_dt = _parse_iso_utc(o.get("at") or o.get("ts"))
                if m_dt is None or m_dt >= asof_cutoff or aid not in records:
                    continue
            stats["metadata_log_lines"] += 1
            _merge_record(_get_or_init(aid), {"has_metadata_desc": True, "source": "metadata_log"})
    except Exception:
        if ml_path.is_file():
            try:
                with open(ml_path, encoding="utf-8", errors="ignore") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        o = _fast_loads(line)
                        aid = o.get("alpha_id")
                        if not aid or aid in excl:
                            continue
                        if asof_cutoff is not None:
                            m_dt = _parse_iso_utc(o.get("at") or o.get("ts"))
                            if m_dt is None or m_dt >= asof_cutoff or aid not in records:
                                continue
                        stats["metadata_log_lines"] += 1
                        _merge_record(_get_or_init(aid), {"has_metadata_desc": True, "source": "metadata_log"})
            except Exception:
                pass

    # 6b. Submission journals (`submissions/*.json`) for full platform read-back + investabilityConstrained
    sub_dir = research_dir / "submissions"
    if sub_dir.is_dir():
        for sp in sorted(sub_dir.glob("*.json")):
            try:
                sobj = _fast_loads(sp.read_bytes())
            except Exception:
                continue
            if not isinstance(sobj, dict):
                continue
            plat = sobj.get("platform")
            if not isinstance(plat, dict):
                continue
            aid = plat.get("id") or sobj.get("alpha_id")
            if not isinstance(aid, str) or not aid or aid in excl:
                continue
            if asof_cutoff is not None:
                s_dt = _parse_iso_utc(sobj.get("recorded_at") or sobj.get("submitted_at") or sobj.get("ts"))
                if s_dt is None or s_dt >= asof_cutoff or aid not in records:
                    continue
            is_b = plat.get("is") if isinstance(plat.get("is"), dict) else {}
            ic_b = is_b.get("investabilityConstrained") if isinstance(is_b.get("investabilityConstrained"), dict) else {}
            sh_v = _safe_float(is_b.get("sharpe"))
            ic_s = _safe_float(ic_b.get("sharpe"))
            ic_r = (ic_s / sh_v) if (math.isfinite(ic_s) and math.isfinite(sh_v) and abs(sh_v) > 0.1) else math.nan
            chk_s = _extract_checks_dict(((sobj.get("precheck") or {}).get("checks")) or is_b.get("checks"))
            if math.isfinite(ic_s) or chk_s:
                stats["submission_journals_merged"] += 1
                _merge_record(_get_or_init(aid), {
                    "ic_sharpe": ic_s,
                    "ic_retention": ic_r,
                    "source": "submission_journal",
                    **chk_s,
                })

    if verbose:
        print(f"[build] Merged {stats['raw_registry_lines']} registry + {stats['raw_ledger_lines']} ledger + "
              f"{stats['raw_check_entries']} check + {stats['prod_anchors_merged']} prod-anchor entries "
              f"-> {len(records)} unique alpha_ids in {time.time()-t0:.1f}s")

    # 7. Parse FASTEXPR & join catalog metadata (cache parse per unique expression string!)
    rows, unique_expr_count = _finalize_alpha_rows(records, known_ops=known_ops, catalog=catalog)
    df = pl.DataFrame(rows, schema=UNIFIED_HISTORY_SCHEMA)
    stats["unique_alpha_ids"] = len(df)
    stats["unique_expressions"] = unique_expr_count
    stats["build_seconds"] = round(time.time() - t0, 2)
    return df, dict(stats)


UNIFIED_HISTORY_SCHEMA: dict[str, Any] = {
    "alpha_id": pl.String, "status": pl.String, "is_submitted": pl.Boolean,
    "region": pl.String, "universe": pl.String, "delay": pl.Int32,
    "neutralization": pl.String, "decay": pl.Float64, "truncation": pl.Float64,
    "nan_handling": pl.String, "mode": pl.String, "tag": pl.String, "ts": pl.String,
    "expression": pl.String,
    "sharpe": pl.Float64, "fitness": pl.Float64, "turnover_pct": pl.Float64,
    "margin_bps": pl.Float64, "te_sharpe": pl.Float64, "te_pct": pl.Float64,
    "ic_sharpe": pl.Float64, "ic_retention": pl.Float64, "os_retention": pl.Float64,
    "margin_be_ratio": pl.Float64, "has_low_duration": pl.Int8,
    "nfail": pl.Int32, "fails_str": pl.String,
    "local_prod_est": pl.Float64, "local_prod_proj": pl.Float64,
    "local_self_max": pl.Float64, "local_self_same_region": pl.Float64,
    "prod_corr": pl.Float64, "self_corr": pl.Float64, "cluster_test": pl.Float64,
    "pool_orth": pl.Float64, "sharpe_2y": pl.Float64, "sub_univ_sharpe": pl.Float64,
    "glb_amer_sharpe": pl.Float64, "glb_emea_sharpe": pl.Float64, "glb_apac_sharpe": pl.Float64,
    "matched_themes": pl.String, "matched_theme_mult": pl.Float64,
    "has_metadata_desc": pl.Boolean, "sources": pl.String,
    "n_ops": pl.Int32, "n_charged_ops": pl.Int32, "n_unique_ops": pl.Int32,
    "n_fields": pl.Int32, "n_total_fields_genius": pl.Int32,
    "fields_str": pl.String, "skeleton_family": pl.String,
    "has_group_rank": pl.Int8, "has_group_zscore": pl.Int8, "has_zscore": pl.Int8, "has_rank": pl.Int8,
    "has_signed_power": pl.Int8, "has_surp": pl.Int8, "has_ts_decay": pl.Int8, "has_if_else": pl.Int8,
    "has_vec_avg": pl.Int8, "has_ts_backfill": pl.Int8, "has_group_backfill": pl.Int8,
    "has_group_mean": pl.Int8, "has_winsorize": pl.Int8, "has_ts_rank": pl.Int8,
    "has_ts_zscore": pl.Int8, "has_ts_delta": pl.Int8, "is_pp_eligible_struct": pl.Int8,
    "primary_dataset": pl.String, "datasets_str": pl.String, "n_datasets": pl.Int32,
    "is_single_dataset": pl.Int8, "ds_category": pl.String,
    "ds_alpha_count": pl.Float64, "ds_user_count": pl.Float64, "ds_yield_per_user": pl.Float64,
    "ds_coverage": pl.Float64, "ds_date_coverage": pl.Float64,
    "ds_underutilized": pl.Int8, "ds_pbvkxvd": pl.Int8,
    "ds_pyramid_mult": pl.Float64, "ds_value_score": pl.Float64,
    "field_alpha_count_max": pl.Float64, "field_alpha_count_mean": pl.Float64,
    "field_user_count_max": pl.Float64, "field_yield_per_user_max": pl.Float64,
    "field_coverage_min": pl.Float64, "field_date_coverage_min": pl.Float64,
    "field_has_vector": pl.Int8,
}


def _finalize_alpha_rows(
    records: dict[str, dict[str, Any]],
    *,
    known_ops: frozenset[str],
    catalog: CatalogIndex,
) -> tuple[list[dict[str, Any]], int]:
    """Convert merged raw alpha records into unified Polars row dicts with FASTEXPR + catalog joins."""
    from research_app import stats as app_stats

    expr_cache: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for aid, r in records.items():
        expr = r["expression"]
        parsed = expr_cache.get(expr)
        if parsed is None:
            parsed = parse_fastexpr(expr, known_ops)
            expr_cache[expr] = parsed

        meta = catalog.resolve_expression_meta(
            parsed["fields"], r["region"], r["universe"], int(r["delay"] or 1)
        )
        is_pp_struct = int(
            parsed["n_charged_ops"] <= 8
            and 1 <= parsed["n_fields"] <= 3
            and int(r["delay"] or 1) == 1
        )
        reg_norm = r["region"] or "OTHER"
        be_bp = app_stats.breakeven_bp(reg_norm)
        m_be = (float(r["margin_bps"]) / be_bp) if math.isfinite(r["margin_bps"]) else None
        sh_fin = float(r["sharpe"]) if math.isfinite(r["sharpe"]) else None
        os_ret = None
        if sh_fin is not None and abs(sh_fin) > 0.25:
            if math.isfinite(r["te_sharpe"]):
                os_ret = max(-1.0, min(2.0, float(r["te_sharpe"]) / sh_fin))
            elif math.isfinite(r["sharpe_2y"]):
                os_ret = max(-1.0, min(2.0, float(r["sharpe_2y"]) / sh_fin))
        ic_ret_val = (
            max(-1.0, min(2.0, float(r["ic_retention"])))
            if math.isfinite(r["ic_retention"])
            else None
        )
        has_low_dur = int("LOW_DURATION" in str(r["fails_str"] or "").upper())
        rows.append({
            "alpha_id": aid,
            "status": r["status"],
            "is_submitted": bool(r["is_submitted"]),
            "region": reg_norm,
            "universe": r["universe"] or "",
            "delay": int(r["delay"] or 1),
            "neutralization": r["neutralization"] or "OTHER",
            "decay": float(r["decay"]) if math.isfinite(r["decay"]) else None,
            "truncation": float(r["truncation"]) if math.isfinite(r["truncation"]) else None,
            "nan_handling": r["nan_handling"] or "OFF",
            "mode": r["mode"] or "FULL",
            "tag": r["tag"],
            "ts": r["ts"],
            "expression": expr,
            "sharpe": float(r["sharpe"]) if math.isfinite(r["sharpe"]) else None,
            "fitness": float(r["fitness"]) if math.isfinite(r["fitness"]) else None,
            "turnover_pct": float(r["turnover_pct"]) if math.isfinite(r["turnover_pct"]) else None,
            "margin_bps": float(r["margin_bps"]) if math.isfinite(r["margin_bps"]) else None,
            "te_sharpe": float(r["te_sharpe"]) if math.isfinite(r["te_sharpe"]) else None,
            "te_pct": float(r["te_pct"]) if math.isfinite(r["te_pct"]) else None,
            "ic_sharpe": float(r["ic_sharpe"]) if math.isfinite(r["ic_sharpe"]) else None,
            "ic_retention": ic_ret_val,
            "os_retention": os_ret,
            "margin_be_ratio": m_be,
            "has_low_duration": has_low_dur,
            "nfail": int(r["nfail"]),
            "fails_str": r["fails_str"],
            "local_prod_est": float(r["local_prod_est"]) if math.isfinite(r["local_prod_est"]) else None,
            "local_prod_proj": float(r["local_prod_proj"]) if math.isfinite(r["local_prod_proj"]) else None,
            "local_self_max": float(r["local_self_max"]) if math.isfinite(r["local_self_max"]) else None,
            "local_self_same_region": float(r["local_self_same_region"]) if math.isfinite(r["local_self_same_region"]) else None,
            "prod_corr": float(r["prod_corr"]) if math.isfinite(r["prod_corr"]) else None,
            "self_corr": float(r["self_corr"]) if math.isfinite(r["self_corr"]) else None,
            "cluster_test": float(r["cluster_test"]) if math.isfinite(r["cluster_test"]) else None,
            "pool_orth": float(r["pool_orth"]) if math.isfinite(r["pool_orth"]) else None,
            "sharpe_2y": float(r["sharpe_2y"]) if math.isfinite(r["sharpe_2y"]) else None,
            "sub_univ_sharpe": float(r["sub_univ_sharpe"]) if math.isfinite(r["sub_univ_sharpe"]) else None,
            "glb_amer_sharpe": float(r["glb_amer_sharpe"]) if math.isfinite(r["glb_amer_sharpe"]) else None,
            "glb_emea_sharpe": float(r["glb_emea_sharpe"]) if math.isfinite(r["glb_emea_sharpe"]) else None,
            "glb_apac_sharpe": float(r["glb_apac_sharpe"]) if math.isfinite(r["glb_apac_sharpe"]) else None,
            "matched_themes": r["matched_themes"],
            "matched_theme_mult": float(r["matched_theme_mult"]),
            "has_metadata_desc": bool(r["has_metadata_desc"]),
            "sources": ",".join(sorted(r["sources"])),
            "n_ops": parsed["n_ops"],
            "n_charged_ops": parsed["n_charged_ops"],
            "n_unique_ops": parsed["n_unique_ops"],
            "n_fields": parsed["n_fields"],
            "n_total_fields_genius": parsed["n_total_fields_genius"],
            "fields_str": ",".join(parsed["fields"][:10]),
            "skeleton_family": parsed["skeleton_family"],
            "has_group_rank": parsed["has_group_rank"],
            "has_group_zscore": parsed["has_group_zscore"],
            "has_zscore": parsed["has_zscore"],
            "has_rank": parsed["has_rank"],
            "has_signed_power": parsed["has_signed_power"],
            "has_surp": parsed["has_surp"],
            "has_ts_decay": parsed["has_ts_decay"],
            "has_if_else": parsed["has_if_else"],
            "has_vec_avg": parsed["has_vec_avg"],
            "has_ts_backfill": parsed["has_ts_backfill"],
            "has_group_backfill": parsed["has_group_backfill"],
            "has_group_mean": parsed["has_group_mean"],
            "has_winsorize": parsed["has_winsorize"],
            "has_ts_rank": parsed["has_ts_rank"],
            "has_ts_zscore": parsed["has_ts_zscore"],
            "has_ts_delta": parsed["has_ts_delta"],
            "is_pp_eligible_struct": is_pp_struct,
            "primary_dataset": meta["primary_dataset"],
            "datasets_str": meta["datasets_str"],
            "n_datasets": meta["n_datasets"],
            "is_single_dataset": meta["is_single_dataset"],
            "ds_category": meta["ds_category"],
            "ds_alpha_count": float(meta["ds_alpha_count"]) if math.isfinite(meta["ds_alpha_count"]) else None,
            "ds_user_count": float(meta["ds_user_count"]) if math.isfinite(meta["ds_user_count"]) else None,
            "ds_yield_per_user": float(meta["ds_yield_per_user"]) if math.isfinite(meta["ds_yield_per_user"]) else None,
            "ds_coverage": float(meta["ds_coverage"]) if math.isfinite(meta["ds_coverage"]) else None,
            "ds_date_coverage": float(meta["ds_date_coverage"]) if math.isfinite(meta["ds_date_coverage"]) else None,
            "ds_underutilized": meta["ds_underutilized"],
            "ds_pbvkxvd": meta["ds_pbvkxvd"],
            "ds_pyramid_mult": float(meta["ds_pyramid_mult"]),
            "ds_value_score": float(meta["ds_value_score"]),
            "field_alpha_count_max": float(meta["field_alpha_count_max"]) if math.isfinite(meta["field_alpha_count_max"]) else None,
            "field_alpha_count_mean": float(meta["field_alpha_count_mean"]) if math.isfinite(meta["field_alpha_count_mean"]) else None,
            "field_user_count_max": float(meta["field_user_count_max"]) if math.isfinite(meta["field_user_count_max"]) else None,
            "field_yield_per_user_max": float(meta["field_yield_per_user_max"]) if math.isfinite(meta["field_yield_per_user_max"]) else None,
            "field_coverage_min": float(meta["field_coverage_min"]) if math.isfinite(meta["field_coverage_min"]) else None,
            "field_date_coverage_min": float(meta["field_date_coverage_min"]) if math.isfinite(meta["field_date_coverage_min"]) else None,
            "field_has_vector": meta["field_has_vector"],
        })
    return rows, len(expr_cache)


_WATERMARK_VERSION = 1
_HEAD_ANCHOR_BYTES = 4096


def _stat_pair(path: Path) -> list[int]:
    try:
        st = path.stat()
        return [int(st.st_mtime_ns), int(st.st_size)]
    except OSError:
        return [0, 0]


def _jsonl_anchor(path: Path) -> dict[str, Any] | None:
    import hashlib

    try:
        st = path.stat()
        with open(path, "rb") as fh:
            head = fh.read(_HEAD_ANCHOR_BYTES)
    except OSError:
        return None
    return {
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "head_sha256": hashlib.sha256(head).hexdigest(),
    }


def _discover_history_sources(research_dir: Path, *, registry_path: Path | None = None) -> dict[str, Any]:
    reg_path = Path(registry_path) if registry_path is not None else (research_dir / "alpha-registry.jsonl")
    ledger_set: set[Path] = set()
    if (research_dir / "specs").is_dir():
        ledger_set.update((research_dir / "specs").rglob("*ledger*.jsonl"))
    ledger_set.update(research_dir.glob("*ledger*.jsonl"))
    if (research_dir / "breadth-20261123").is_dir():
        ledger_set.update((research_dir / "breadth-20261123").rglob("*ledger*.jsonl"))
    ledger_files = sorted(p for p in ledger_set if p.name != "superalpha-ledger.jsonl" and p.resolve() != reg_path.resolve())

    check_files: list[Path] = []
    if (research_dir / "specs").is_dir():
        check_files.extend((research_dir / "specs").rglob("*check*.json"))
    check_files.extend(research_dir.glob("*check*.json"))
    for nd in research_dir.glob("night-*"):
        if nd.is_dir():
            check_files.extend(nd.glob("*check*.json"))
    check_files = sorted(set(check_files))

    sub_dir = research_dir / "submissions"
    sub_files = sorted(sub_dir.glob("*.json")) if sub_dir.is_dir() else []
    return {
        "reg_path": reg_path,
        "ledger_files": ledger_files,
        "check_files": check_files,
        "sub_files": sub_files,
    }


def _rel_key(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def build_history_watermark(research_dir: Path, *, registry_path: Path | None = None) -> dict[str, Any]:
    """Snapshot byte-offset and prefix-hash watermarks for incremental history ingestion."""
    from research_app import consultant_scope

    srcs = _discover_history_sources(research_dir, registry_path=registry_path)
    meta_root = research_dir / "cache" / "metadata"
    ml_path = research_dir / "metadata-log.jsonl"
    ml_count = 0
    try:
        import workspace_db

        ml_count = len(workspace_db.list_metadata_logs(ml_path))
    except Exception:
        if ml_path.is_file():
            try:
                with open(ml_path, "rb") as fh:
                    ml_count = sum(1 for line in fh if line.strip())
            except OSError:
                ml_count = 0

    return {
        "version": _WATERMARK_VERSION,
        "registry": _jsonl_anchor(srcs["reg_path"]) if srcs["reg_path"].is_file() else None,
        "ledgers": {
            _rel_key(lp, research_dir): anc
            for lp in srcs["ledger_files"]
            if (anc := _jsonl_anchor(lp)) is not None
        },
        "catalog_sig": [
            _stat_pair(meta_root / "datasets"),
            _stat_pair(meta_root / "datafields"),
            _stat_pair(meta_root / "operators"),
        ],
        "consultant_sig": _stat_pair(consultant_scope.consultant_state_path(research_dir)),
        "platform_snap_sig": _stat_pair(research_dir / "alpha-registry.jsonl.platform.json"),
        "prod_anchors_sig": _stat_pair(research_dir / "prod-anchors.json"),
        "check_files": {_rel_key(cp, research_dir): _stat_pair(cp) for cp in srcs["check_files"]},
        "submission_files": {_rel_key(sp, research_dir): _stat_pair(sp) for sp in srcs["sub_files"]},
        "metadata_log_count": int(ml_count),
    }


def _seed_record_from_df_row(row: dict[str, Any]) -> dict[str, Any]:
    """Rehydrate a mutable raw ingestion record from an existing unified Polars DataFrame row."""
    def _f_or_nan(key: str) -> float:
        val = row.get(key)
        return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) else math.nan

    raw_sources = str(row.get("sources") or "")
    return {
        "alpha_id": str(row["alpha_id"]),
        "status": str(row.get("status") or "UNSUBMITTED"),
        "is_submitted": bool(row.get("is_submitted")),
        "expression": str(row.get("expression") or ""),
        "region": str(row.get("region") or ""),
        "universe": str(row.get("universe") or ""),
        "delay": int(row.get("delay") if row.get("delay") is not None else 1),
        "neutralization": str(row.get("neutralization") or ""),
        "decay": _f_or_nan("decay"),
        "truncation": _f_or_nan("truncation"),
        "nan_handling": str(row.get("nan_handling") or ""),
        "mode": str(row.get("mode") or ""),
        "tag": str(row.get("tag") or ""),
        "ts": str(row.get("ts") or ""),
        "sharpe": _f_or_nan("sharpe"),
        "fitness": _f_or_nan("fitness"),
        "turnover_pct": _f_or_nan("turnover_pct"),
        "margin_bps": _f_or_nan("margin_bps"),
        "te_sharpe": _f_or_nan("te_sharpe"),
        "te_pct": _f_or_nan("te_pct"),
        "ic_sharpe": _f_or_nan("ic_sharpe"),
        "ic_retention": _f_or_nan("ic_retention"),
        "nfail": int(row.get("nfail") if row.get("nfail") is not None else -1),
        "fails_str": str(row.get("fails_str") or ""),
        "local_prod_est": _f_or_nan("local_prod_est"),
        "local_prod_proj": _f_or_nan("local_prod_proj"),
        "local_self_max": _f_or_nan("local_self_max"),
        "local_self_same_region": _f_or_nan("local_self_same_region"),
        "prod_corr": _f_or_nan("prod_corr"),
        "self_corr": _f_or_nan("self_corr"),
        "cluster_test": _f_or_nan("cluster_test"),
        "pool_orth": _f_or_nan("pool_orth"),
        "sharpe_2y": _f_or_nan("sharpe_2y"),
        "sub_univ_sharpe": _f_or_nan("sub_univ_sharpe"),
        "glb_amer_sharpe": _f_or_nan("glb_amer_sharpe"),
        "glb_emea_sharpe": _f_or_nan("glb_emea_sharpe"),
        "glb_apac_sharpe": _f_or_nan("glb_apac_sharpe"),
        "prod_res": "",
        "clust_res": "",
        "matched_themes": str(row.get("matched_themes") or ""),
        "matched_theme_mult": float(row.get("matched_theme_mult") if row.get("matched_theme_mult") is not None else 1.0),
        "has_metadata_desc": bool(row.get("has_metadata_desc")),
        "sources": {s for s in raw_sources.split(",") if s},
    }


def _parse_registry_line_to_src(obj: dict[str, Any], *, c_state: dict[str, Any], consultant_scope_mod: Any) -> tuple[str, dict[str, Any]] | None:
    aid = obj.get("alpha_id") or obj.get("id")
    if not aid or not isinstance(aid, str) or aid.startswith("failure:"):
        return None
    ts_raw = str(obj.get("recorded_at") or obj.get("ts") or "")
    st = str(obj.get("status") or "UNSUBMITTED").upper()
    sett = obj.get("settings") or {}
    met = obj.get("metrics") or obj.get("train") or obj.get("is") or obj
    if not isinstance(met, dict):
        met = {}
    extra = obj.get("extra") if isinstance(obj.get("extra"), dict) else {}
    ic_blk = extra.get("investabilityConstrained") if isinstance(extra.get("investabilityConstrained"), dict) else {}
    ic_sh = _safe_float(ic_blk.get("sharpe"))
    raw_sh = _safe_float(met.get("sharpe"))
    ic_ret = (ic_sh / raw_sh) if (math.isfinite(ic_sh) and math.isfinite(raw_sh) and abs(raw_sh) > 0.1) else math.nan
    oos_test = ((obj.get("out_of_sample") or {}).get("test") or {}) if isinstance(obj.get("out_of_sample"), dict) else {}
    te_sh_reg = _safe_float(oos_test.get("sharpe"))
    chk = _extract_checks_dict(obj.get("checks"))
    raw_fails = obj.get("failing_checks")
    fails = raw_fails if isinstance(raw_fails, list) else None
    tp = str(sett.get("testPeriod") or "")
    mode = "QUICK" if tp and tp.upper() not in ("P0Y0M", "P0Y", "NONE") else "FULL"
    is_non_cons = consultant_scope_mod.is_non_consultant_alpha(obj, consultant_state=c_state)
    return aid, {
        "status": "NON_CONSULTANT_IGNORED" if (is_non_cons and st in ("ACTIVE", "SUBMITTED")) else st,
        "is_submitted": (st in ("ACTIVE", "SUBMITTED")) and not is_non_cons,
        "expression": obj.get("expression") or obj.get("expr") or "",
        "region": str(sett.get("region") or obj.get("region") or "").upper(),
        "universe": str(sett.get("universe") or "").upper(),
        "delay": int(sett.get("delay")) if sett.get("delay") is not None else 1,
        "neutralization": str(sett.get("neutralization") or "").upper(),
        "decay": _safe_float(sett.get("decay")),
        "truncation": _safe_float(sett.get("truncation")),
        "nan_handling": str(sett.get("nanHandling") or "").upper(),
        "mode": mode,
        "ts": ts_raw,
        "sharpe": raw_sh,
        "fitness": _safe_float(met.get("fitness")),
        "turnover_pct": _norm_turnover_pct(met.get("turnover")),
        "margin_bps": _norm_margin_bps(met.get("margin")),
        "te_sharpe": te_sh_reg,
        "ic_sharpe": ic_sh,
        "ic_retention": ic_ret,
        "nfail": len(fails) if fails is not None else -1,
        "fails_str": ",".join(str(x) for x in fails) if fails is not None else "",
        "source": "registry",
        **chk,
    }


def _parse_ledger_line_to_src(r: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    aid = r.get("id") or r.get("alpha_id")
    if not aid or not isinstance(aid, str):
        return None
    fails = r.get("fails") or []
    return aid, {
        "expression": r.get("expr") or r.get("expression") or "",
        "region": str(r.get("reg") or r.get("region") or "").upper(),
        "universe": str(r.get("univ") or r.get("universe") or "").upper(),
        "delay": int(r.get("delay")) if r.get("delay") is not None else 1,
        "neutralization": str(r.get("neu") or r.get("neutralization") or "").upper(),
        "decay": _safe_float(r.get("dec") if "dec" in r else r.get("decay")),
        "truncation": _safe_float(r.get("trunc") if "trunc" in r else r.get("truncation")),
        "nan_handling": str(r.get("nanHandling") or "").upper(),
        "mode": str(r.get("mode") or "").upper(),
        "tag": str(r.get("tag") or r.get("label") or ""),
        "ts": str(r.get("ts") or r.get("recorded_at") or ""),
        "sharpe": _safe_float(r.get("S") if "S" in r else r.get("sharpe")),
        "fitness": _safe_float(r.get("F") if "F" in r else r.get("fitness")),
        "turnover_pct": _norm_turnover_pct(r.get("TO") if "TO" in r else r.get("turnover")),
        "margin_bps": _norm_margin_bps(r.get("M") if "M" in r else r.get("margin")),
        "te_sharpe": _safe_float(r.get("TE")),
        "te_pct": _safe_float(r.get("TE_pct")),
        "ic_sharpe": _safe_float(r.get("ic_S")),
        "ic_retention": _safe_float(r.get("ic_ret")),
        "nfail": int(r["nfail"]) if isinstance(r.get("nfail"), int) else -1,
        "fails_str": ",".join(str(x) for x in fails) if isinstance(fails, list) else "",
        "local_prod_est": _safe_float(r.get("local_prod_est")),
        "local_prod_proj": _safe_float(r.get("local_prod_proj")),
        "local_self_max": _safe_float(r.get("local_self_max")),
        "local_self_same_region": _safe_float(r.get("local_self_same_region")),
        "source": "ledger",
    }


def _jsonl_is_monotonic_append(old_anc: dict[str, Any] | None, cur_anc: dict[str, Any] | None) -> bool:
    if old_anc is None:
        return True
    if cur_anc is None:
        return False
    old_sz = int(old_anc.get("size", 0))
    cur_sz = int(cur_anc.get("size", 0))
    if cur_sz < old_sz:
        return False
    if old_sz >= _HEAD_ANCHOR_BYTES and old_anc.get("head_sha256") != cur_anc.get("head_sha256"):
        return False
    if 0 < old_sz == cur_sz and old_anc.get("head_sha256") != cur_anc.get("head_sha256"):
        return False
    return True


def _read_complete_jsonl_tail(
    path: Path,
    old_sz: int,
    cur_sz: int,
    cur_anchor: dict[str, Any] | None,
) -> str:
    """Read bounded ``[old_sz, cur_sz)`` bytes up to the last ``\\n`` and clamp ``cur_anchor`` if mid-line."""
    import hashlib

    with open(path, "rb") as fh:
        fh.seek(old_sz)
        chunk = fh.read(max(0, cur_sz - old_sz))
    if chunk and not chunk.endswith(b"\n"):
        last_nl = chunk.rfind(b"\n")
        chunk = b"" if last_nl < 0 else chunk[: last_nl + 1]
    eff_sz = old_sz + len(chunk)
    if isinstance(cur_anchor, dict) and eff_sz != cur_sz:
        cur_anchor["size"] = eff_sz
        cur_anchor["mtime_ns"] = -1
        if eff_sz < _HEAD_ANCHOR_BYTES:
            try:
                with open(path, "rb") as fh:
                    cur_anchor["head_sha256"] = hashlib.sha256(fh.read(eff_sz)).hexdigest()
            except OSError:
                pass
    return chunk.decode("utf-8", errors="ignore")


def ingest_incremental_history(
    research_dir: Path,
    *,
    existing_df: pl.DataFrame | None = None,
    watermark: dict[str, Any] | None = None,
    verbose: bool = True,
    registry_path: Path | None = None,
) -> tuple[pl.DataFrame, dict[str, Any], dict[str, Any]]:
    """Incrementally update ``sim_history_unified`` by seeking to saved JSONL byte offsets.

    Falls back to full ``ingest_all_history`` whenever catalog/consultant signatures change
    or any JSONL source file was truncated or rewritten in place.
    """
    t0 = time.time()
    current_wm = build_history_watermark(research_dir, registry_path=registry_path)

    def _full_fallback(reason: str) -> tuple[pl.DataFrame, dict[str, Any], dict[str, Any]]:
        if verbose:
            print(f"[build] Incremental watermark fallback ({reason}); running full history scan...")
        df, st = ingest_all_history(research_dir, verbose=verbose, registry_path=registry_path)
        refreshed_wm = build_history_watermark(research_dir, registry_path=registry_path)
        return df, {**st, "incremental": False, "fallback_reason": reason}, refreshed_wm

    if (
        existing_df is None
        or not isinstance(watermark, dict)
        or watermark.get("version") != _WATERMARK_VERSION
        or list(existing_df.columns) != list(UNIFIED_HISTORY_SCHEMA.keys())
    ):
        return _full_fallback("cold_or_schema_mismatch")

    if watermark.get("catalog_sig") != current_wm["catalog_sig"] or watermark.get("consultant_sig") != current_wm["consultant_sig"]:
        return _full_fallback("catalog_or_consultant_changed")

    old_reg = watermark.get("registry")
    cur_reg = current_wm["registry"]
    if not _jsonl_is_monotonic_append(old_reg, cur_reg):
        return _full_fallback("registry_rewritten_or_truncated")
    if isinstance(old_reg, dict) and 0 < int(old_reg.get("size", 0)) < _HEAD_ANCHOR_BYTES and isinstance(cur_reg, dict):
        # Verify prefix hash at exact old_size when file started smaller than 4KB and grew
        import hashlib

        srcs_tmp = _discover_history_sources(research_dir, registry_path=registry_path)
        try:
            with open(srcs_tmp["reg_path"], "rb") as fh:
                prefix = fh.read(int(old_reg["size"]))
            if hashlib.sha256(prefix).hexdigest() != old_reg.get("head_sha256"):
                return _full_fallback("registry_prefix_modified")
        except OSError:
            return _full_fallback("registry_read_error")

    old_ledgers = watermark.get("ledgers") or {}
    cur_ledgers = current_wm["ledgers"]
    for rel, old_l in old_ledgers.items():
        cur_l = cur_ledgers.get(rel)
        if not _jsonl_is_monotonic_append(old_l, cur_l):
            return _full_fallback(f"ledger_rewritten_or_truncated:{rel}")
        if isinstance(old_l, dict) and 0 < int(old_l.get("size", 0)) < _HEAD_ANCHOR_BYTES and isinstance(cur_l, dict):
            import hashlib

            lp = research_dir / rel
            try:
                with open(lp, "rb") as fh:
                    prefix = fh.read(int(old_l["size"]))
                if hashlib.sha256(prefix).hexdigest() != old_l.get("head_sha256"):
                    return _full_fallback(f"ledger_prefix_modified:{rel}")
            except OSError:
                return _full_fallback(f"ledger_read_error:{rel}")

    old_checks = watermark.get("check_files") or {}
    old_subs = watermark.get("submission_files") or {}
    if any(rel not in current_wm["check_files"] for rel in old_checks) or any(
        rel not in current_wm["submission_files"] for rel in old_subs
    ):
        return _full_fallback("sidecar_deleted")
    if current_wm["metadata_log_count"] < int(watermark.get("metadata_log_count", 0)):
        return _full_fallback("metadata_log_truncated")

    from research_app import consultant_scope

    c_state = consultant_scope.load_consultant_state(research_dir)
    srcs = _discover_history_sources(research_dir, registry_path=registry_path)
    delta_events: dict[str, list[dict[str, Any]]] = {}
    appended_reg_lines = 0
    appended_led_lines = 0

    # 1. Seek & parse appended registry tail bytes (bounded to [old_reg_sz, cur_reg_sz) up to last newline)
    old_reg_sz = int((old_reg or {}).get("size", 0)) if isinstance(old_reg, dict) else 0
    cur_reg_sz = int((cur_reg or {}).get("size", 0)) if isinstance(cur_reg, dict) else 0
    if cur_reg_sz > old_reg_sz and srcs["reg_path"].is_file():
        tail_text = _read_complete_jsonl_tail(srcs["reg_path"], old_reg_sz, cur_reg_sz, cur_reg)
        for line in tail_text.splitlines():
            if not line.strip():
                continue
            appended_reg_lines += 1
            try:
                obj = _fast_loads(line)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            parsed_pair = _parse_registry_line_to_src(obj, c_state=c_state, consultant_scope_mod=consultant_scope)
            if parsed_pair is not None:
                delta_events.setdefault(parsed_pair[0], []).append(parsed_pair[1])

    # 2. Seek & parse appended wave-ledger tail bytes (bounded to [old_l_sz, cur_l_sz) up to last newline)
    for lp in srcs["ledger_files"]:
        rel = _rel_key(lp, research_dir)
        old_l_sz = int(((old_ledgers.get(rel)) or {}).get("size", 0))
        cur_l_anc = cur_ledgers.get(rel)
        cur_l_sz = int((cur_l_anc or {}).get("size", 0))
        if cur_l_sz <= old_l_sz:
            continue
        try:
            tail_text = _read_complete_jsonl_tail(lp, old_l_sz, cur_l_sz, cur_l_anc)
        except OSError:
            continue
        for line in tail_text.splitlines():
            if not line.strip():
                continue
            appended_led_lines += 1
            try:
                r = _fast_loads(line)
            except Exception:
                continue
            if not isinstance(r, dict):
                continue
            parsed_pair = _parse_ledger_line_to_src(r)
            if parsed_pair is not None:
                delta_events.setdefault(parsed_pair[0], []).append(parsed_pair[1])

    # 3. Check changed check_files, platform.json, prod-anchors.json, metadata-log, submissions
    for cp in srcs["check_files"]:
        rel = _rel_key(cp, research_dir)
        if old_checks.get(rel) == current_wm["check_files"].get(rel):
            continue
        try:
            obj = _fast_loads(cp.read_bytes())
        except Exception:
            continue
        items: list[tuple[str, dict[str, Any]]] = []
        if isinstance(obj, dict) and isinstance(obj.get("data"), dict) and isinstance(obj["data"].get("results"), list):
            for res in obj["data"]["results"]:
                if isinstance(res, dict) and res.get("alpha_id"):
                    items.append((str(res["alpha_id"]), res))
        elif isinstance(obj, dict) and obj.get("alpha_id") and isinstance(obj.get("checks"), (dict, list)):
            items.append((str(obj["alpha_id"]), obj))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, dict) and isinstance(k, str) and len(k) in (7, 8, 9):
                    if "checks" in v or "PROD_CORRELATION" in v or "prod" in v:
                        items.append((k, v))
        elif isinstance(obj, list):
            for res in obj:
                if isinstance(res, dict) and (res.get("alpha_id") or res.get("id")):
                    items.append((str(res.get("alpha_id") or res.get("id")), res))
        for aid, res in items:
            chk = _extract_checks_dict(res.get("checks") if "checks" in res else res)
            if not any(math.isfinite(chk.get(k, math.nan)) for k in ("prod_corr", "self_corr", "cluster_test", "pool_orth")):
                for sk, dk in (("prod", "prod_corr"), ("self", "self_corr"), ("clust", "cluster_test"),
                               ("cluster", "cluster_test"), ("max_prod", "prod_corr")):
                    v = _safe_float(res.get(sk))
                    if math.isfinite(v):
                        chk[dk] = v
            chk["_is_live_check"] = True
            chk["source"] = "live_check"
            if res.get("region"):
                chk["region"] = str(res["region"]).upper()
            delta_events.setdefault(aid, []).append(chk)

    snap_active_ids: set[str] = set()
    snap_path = research_dir / "alpha-registry.jsonl.platform.json"
    snap_changed = watermark.get("platform_snap_sig") != current_wm["platform_snap_sig"]
    if snap_path.is_file() and (snap_changed or delta_events):
        try:
            snap = _fast_loads(snap_path.read_bytes())
            for key in ("member_ids", "confirmed_alpha_ids", "active_ids"):
                for item in snap.get(key) or []:
                    aid = item.get("id") if isinstance(item, dict) else item
                    if isinstance(aid, str) and aid and not consultant_scope.is_non_consultant_alpha(aid, consultant_state=c_state):
                        snap_active_ids.add(aid)
        except Exception:
            pass

    newly_active_ids: set[str] = set()
    if snap_changed and snap_active_ids:
        already_active = set(
            existing_df.filter((pl.col("status") == "ACTIVE") & pl.col("is_submitted"))
            .get_column("alpha_id")
            .to_list()
        )
        newly_active_ids = snap_active_ids - already_active

    pa_map: dict[str, float] = {}
    pa_path = research_dir / "prod-anchors.json"
    pa_changed = watermark.get("prod_anchors_sig") != current_wm["prod_anchors_sig"]
    if pa_path.is_file() and (pa_changed or delta_events):
        try:
            pa = _fast_loads(pa_path.read_bytes())
            anchors = pa.get("anchors") if isinstance(pa, dict) else {}
            if isinstance(anchors, dict):
                for aid, info in anchors.items():
                    if isinstance(info, dict):
                        mp = _safe_float(info.get("max_prod"))
                        if math.isfinite(mp):
                            pa_map[str(aid)] = mp
        except Exception:
            pass
    if pa_changed and pa_map:
        existing_prod = dict(
            zip(existing_df.get_column("alpha_id").to_list(), existing_df.get_column("prod_corr").to_list())
        )
        for aid, mp in pa_map.items():
            cur_p = existing_prod.get(aid)
            if cur_p is None or not (isinstance(cur_p, float) and math.isfinite(cur_p)):
                delta_events.setdefault(aid, []).append({"prod_corr": mp, "source": "prod_anchors"})

    old_ml_cnt = int(watermark.get("metadata_log_count", 0))
    if current_wm["metadata_log_count"] > old_ml_cnt:
        ml_path = research_dir / "metadata-log.jsonl"
        try:
            import workspace_db

            for o in workspace_db.list_metadata_logs(ml_path)[old_ml_cnt:]:
                aid = o.get("alpha_id")
                if isinstance(aid, str) and aid:
                    delta_events.setdefault(aid, []).append({"has_metadata_desc": True, "source": "metadata_log"})
        except Exception:
            pass

    for sp in srcs["sub_files"]:
        rel = _rel_key(sp, research_dir)
        if old_subs.get(rel) == current_wm["submission_files"].get(rel):
            continue
        try:
            sobj = _fast_loads(sp.read_bytes())
        except Exception:
            continue
        if not isinstance(sobj, dict) or not isinstance(sobj.get("platform"), dict):
            continue
        plat = sobj["platform"]
        aid = plat.get("id") or sobj.get("alpha_id")
        if not isinstance(aid, str) or not aid:
            continue
        is_b = plat.get("is") if isinstance(plat.get("is"), dict) else {}
        ic_b = is_b.get("investabilityConstrained") if isinstance(is_b.get("investabilityConstrained"), dict) else {}
        sh_v = _safe_float(is_b.get("sharpe"))
        ic_s = _safe_float(ic_b.get("sharpe"))
        ic_r = (ic_s / sh_v) if (math.isfinite(ic_s) and math.isfinite(sh_v) and abs(sh_v) > 0.1) else math.nan
        chk_s = _extract_checks_dict(((sobj.get("precheck") or {}).get("checks")) or is_b.get("checks"))
        if math.isfinite(ic_s) or chk_s:
            delta_events.setdefault(aid, []).append({
                "ic_sharpe": ic_s,
                "ic_retention": ic_r,
                "source": "submission_journal",
                **chk_s,
            })

    dirty_ids = set(delta_events.keys()) | newly_active_ids
    if not dirty_ids:
        return (
            existing_df,
            {
                "unique_alpha_ids": len(existing_df),
                "incremental": True,
                "dirty_alpha_ids": 0,
                "appended_registry_lines": 0,
                "appended_ledger_lines": 0,
                "build_seconds": round(time.time() - t0, 4),
            },
            current_wm,
        )

    dirty_list = sorted(dirty_ids)
    records: dict[str, dict[str, Any]] = {}
    for row in existing_df.filter(pl.col("alpha_id").is_in(dirty_list)).to_dicts():
        records[str(row["alpha_id"])] = _seed_record_from_df_row(row)

    def _get_or_init_delta(aid: str) -> dict[str, Any]:
        rec = records.get(aid)
        if rec is None:
            rec = {
                "alpha_id": aid, "status": "UNSUBMITTED", "is_submitted": False,
                "expression": "", "region": "", "universe": "", "delay": 1,
                "neutralization": "", "decay": math.nan, "truncation": math.nan,
                "nan_handling": "", "mode": "", "tag": "", "ts": "",
                "sharpe": math.nan, "fitness": math.nan, "turnover_pct": math.nan,
                "margin_bps": math.nan, "te_sharpe": math.nan, "te_pct": math.nan,
                "ic_sharpe": math.nan, "ic_retention": math.nan,
                "nfail": -1, "fails_str": "",
                "local_prod_est": math.nan, "local_prod_proj": math.nan,
                "local_self_max": math.nan, "local_self_same_region": math.nan,
                "prod_corr": math.nan, "self_corr": math.nan, "cluster_test": math.nan,
                "pool_orth": math.nan, "sharpe_2y": math.nan, "sub_univ_sharpe": math.nan,
                "glb_amer_sharpe": math.nan, "glb_emea_sharpe": math.nan, "glb_apac_sharpe": math.nan,
                "prod_res": "", "clust_res": "", "matched_themes": "", "matched_theme_mult": 1.0,
                "has_metadata_desc": False, "sources": set(),
            }
            records[aid] = rec
        return rec

    for aid in dirty_list:
        rec = _get_or_init_delta(aid)
        for ev in delta_events.get(aid, ()):
            _merge_record(rec, ev)
        if aid in snap_active_ids and rec["status"] != "NON_CONSULTANT_IGNORED":
            rec["status"] = "ACTIVE"
            rec["is_submitted"] = True
        if aid in pa_map and not math.isfinite(rec["prod_corr"]):
            _merge_record(rec, {"prod_corr": pa_map[aid], "source": "prod_anchors"})

    known_ops = load_known_operators(research_dir)
    catalog = CatalogIndex.load_fast(research_dir)
    try:
        delta_rows, unique_expr_cnt = _finalize_alpha_rows(records, known_ops=known_ops, catalog=catalog)
    finally:
        catalog.close()

    kept_df = existing_df.filter(~pl.col("alpha_id").is_in(list(records.keys())))
    delta_df = pl.DataFrame(delta_rows, schema=UNIFIED_HISTORY_SCHEMA)
    merged_df = pl.concat([kept_df, delta_df], how="vertical")
    if verbose:
        print(
            f"[build] Incremental byte-offset update: +{appended_reg_lines} registry / "
            f"+{appended_led_lines} ledger lines -> {len(records)} dirty alpha_ids upserted "
            f"(total {len(merged_df):,}) in {time.time() - t0:.2f}s"
        )
    return (
        merged_df,
        {
            "unique_alpha_ids": len(merged_df),
            "incremental": True,
            "dirty_alpha_ids": len(records),
            "unique_expressions": unique_expr_cnt,
            "appended_registry_lines": appended_reg_lines,
            "appended_ledger_lines": appended_led_lines,
            "build_seconds": round(time.time() - t0, 4),
        },
        current_wm,
    )

