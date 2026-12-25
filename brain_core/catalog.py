"""BRAIN catalog discovery, field metadata caching and operator/category lookups."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import hashlib
import json
import os
import re
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
import threading
from urllib.parse import quote

import tempfile

import cache_store
import research_paths

from . import auth, transport
from .config import DEFAULT_METADATA_TTL
from .errors import BrainError, ServiceError, note, pick_priority_error

_metadata_policy = {"enabled": True, "max_age": DEFAULT_METADATA_TTL, "refresh": False}
_METADATA_POLICY_VAR: ContextVar[dict[str, object] | None] = ContextVar("wqu_metadata_policy", default=None)
_CATALOG_CONCURRENT_LOCAL = threading.local()


def _apply_metadata_policy(base, max_age=None, refresh=None, enabled=None):
    policy = dict(base)
    if max_age is not None:
        policy["max_age"] = float(max_age)
    if refresh is not None:
        policy["refresh"] = bool(refresh)
    if enabled is not None:
        policy["enabled"] = bool(enabled)
    return policy


@contextlib.contextmanager
def scoped_metadata_cache(max_age=None, refresh=None, enabled=None):
    """Temporarily bind a request-scoped catalog cache policy without mutating module globals."""
    policy = _apply_metadata_policy(metadata_cache_policy(), max_age=max_age, refresh=refresh, enabled=enabled)
    token = _METADATA_POLICY_VAR.set(policy)
    try:
        yield dict(policy)
    finally:
        _METADATA_POLICY_VAR.reset(token)


def configure_metadata_cache(max_age=None, refresh=None, enabled=None):
    """Set the catalog cache policy (request-scoped when inside ``scoped_metadata_cache``)."""
    scoped = _METADATA_POLICY_VAR.get()
    if scoped is not None:
        updated = _apply_metadata_policy(scoped, max_age=max_age, refresh=refresh, enabled=enabled)
        _METADATA_POLICY_VAR.set(updated)
        return dict(updated)
    if max_age is not None:
        _metadata_policy["max_age"] = float(max_age)
    if refresh is not None:
        _metadata_policy["refresh"] = bool(refresh)
    if enabled is not None:
        _metadata_policy["enabled"] = bool(enabled)
    return dict(_metadata_policy)


def metadata_cache_policy():
    """Current catalog cache policy, for `cache info` and `schema`."""
    scoped = _METADATA_POLICY_VAR.get()
    return dict(scoped if scoped is not None else _metadata_policy)


def metadata_cache_path(kind, params):
    """Deterministic path for one cached catalog response.

    The key is a hash of the query parameters, so different regions/universes/
    datasets never collide, while a repeat of the same query lands on the same
    file and hits.
    """
    blob = json.dumps({"kind": kind, "params": params}, sort_keys=True, default=str)
    digest = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", kind)[:40] or "meta"
    return Path(research_paths.metadata_root()) / label / (digest + ".json")


_FIELD_CACHE_HEADER = "__catalog_cache"
_FIELD_CACHE_JSON = "__catalog_row_json"

DEFAULT_CATALOG_WORKERS = 6


def fetch_catalog_concurrent(items, worker, *, max_workers=DEFAULT_CATALOG_WORKERS,
                             cancel_event=None, on_cancelled=None, stagger=0.0):
    """Run ``worker(item)`` across ``items`` with bounded concurrency in deterministic order.

    At most ``max_workers`` tasks are in flight at once. When ``cancel_event`` is set,
    queued items are not dispatched and receive ``on_cancelled(item)`` (or ``None`` if
    ``on_cancelled`` is omitted). Any unhandled exception cancels remaining work and
    re-raises once in-flight workers finish.
    """
    entries = list(items)
    total = len(entries)
    if total == 0:
        return []
    limit = DEFAULT_CATALOG_WORKERS if max_workers is None else int(max_workers)
    worker_count = max(1, min(limit, total))
    stop = cancel_event if cancel_event is not None else threading.Event()
    results = [None] * total

    if worker_count == 1:
        for index, item in enumerate(entries):
            if stop.is_set():
                results[index] = on_cancelled(item) if on_cancelled is not None else None
                continue
            try:
                results[index] = worker(item)
            except BaseException:
                stop.set()
                raise
        return results

    cancelled_marker = object()
    first_error = None
    in_flight = {}
    next_index = 0
    delay = max(0.0, float(stagger or 0.0))

    def _harvest(done_futures):
        nonlocal first_error
        for fut in done_futures:
            idx = in_flight.pop(fut)
            try:
                value = fut.result()
            except BaseException as exc:
                stop.set()
                first_error = pick_priority_error(first_error, exc)
                continue
            if value is cancelled_marker:
                results[idx] = on_cancelled(entries[idx]) if on_cancelled is not None else None
            else:
                results[idx] = value

    with auth.scoped_worker_sessions() as session_pool:
        def _run_one(item):
            if stop.is_set():
                return cancelled_marker
            prev_depth = getattr(_CATALOG_CONCURRENT_LOCAL, "depth", 0)
            _CATALOG_CONCURRENT_LOCAL.depth = prev_depth + 1
            try:
                with auth.use_worker_session_pool(session_pool):
                    return worker(item)
            finally:
                _CATALOG_CONCURRENT_LOCAL.depth = prev_depth

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            while next_index < total or in_flight:
                while next_index < total and len(in_flight) < worker_count and not stop.is_set():
                    fut = executor.submit(_run_one, entries[next_index])
                    in_flight[fut] = next_index
                    next_index += 1
                    if delay > 0 and next_index < total and next_index <= worker_count:
                        done, _ = wait((fut,), timeout=delay)
                        if done:
                            _harvest(done)
                if not in_flight:
                    break
                done, _ = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
                _harvest(done)
                if stop.is_set():
                    for pending in list(in_flight):
                        if pending.cancel():
                            idx = in_flight.pop(pending)
                            results[idx] = on_cancelled(entries[idx]) if on_cancelled is not None else None

    if first_error is not None:
        raise first_error

    if next_index < total:
        for idx in range(next_index, total):
            results[idx] = on_cancelled(entries[idx]) if on_cancelled is not None else None

    return results


def _read_datafield_parquet(path):
    try:
        if not path.is_file():
            return None
        import polars as pl

        frame = pl.read_parquet(path)
        header = json.loads(frame.get_column(_FIELD_CACHE_HEADER)[0])
        count = header["row_count"]
        if type(count) is not int or count < 0 or frame.height != max(count, 1):
            return None
        if _FIELD_CACHE_JSON in frame.columns:
            rows = [json.loads(row) for row in frame.get_column(_FIELD_CACHE_JSON).head(count)]
        else:
            rows = frame.drop(_FIELD_CACHE_HEADER).head(count).to_dicts()
        if len(rows) != count or any(not isinstance(row, dict) for row in rows):
            return None
        return {"_cache": header["_cache"], "payload": rows}
    except Exception:  # A broken optional cache entry must not prevent JSON or API fallback.
        return None


def _prepare_datafield_parquet(path, document):
    """Build and fsync a temporary Parquet snapshot in a single pass before locking."""
    import polars as pl

    path = Path(path)
    rows = document["payload"]
    header = json.dumps(
        {"_cache": document.get("_cache", {}), "row_count": len(rows)},
        ensure_ascii=False, separators=(",", ":"),
    )
    columns = {_FIELD_CACHE_HEADER: [header] + [None] * (max(len(rows), 1) - 1)}
    if rows:
        columns[_FIELD_CACHE_JSON] = [
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows
        ]
    frame = pl.DataFrame(columns)

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp)
    try:
        os.close(fd)
        frame.write_parquet(tmp, compression="lz4")
        with open(tmp, "rb+") as handle:
            os.fsync(handle.fileno())
        return tmp_path
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_datafield_parquet(path, document):
    path = Path(path)
    tmp_path = _prepare_datafield_parquet(path, document)
    try:
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _field_snapshot(path):
    parquet = path.with_suffix(".parquet")
    legacy = path.with_suffix(".json")
    parquet_document = _read_datafield_parquet(parquet)
    now = cache_store.utc_now()
    current = None
    if parquet_document is not None:
        current = cache_store.describe_entry(parquet, parquet_document, now=now)
        if current["present"] and current["kind"] == "datafields":
            try:
                legacy_stat = legacy.stat()
            except OSError:
                legacy_stat = None
            if legacy_stat is None:
                return current, parquet_document
            try:
                parquet_stat = parquet.stat()
                legacy_newer = legacy_stat.st_mtime_ns > parquet_stat.st_mtime_ns
            except OSError:
                legacy_newer = True
            if not legacy_newer:
                return current, parquet_document
    legacy_document, error = cache_store.load_json(legacy)
    existing = cache_store.describe_entry(legacy, legacy_document, error=error, now=now)
    if current is not None:
        if current["present"] and current["kind"] == "datafields" and (
            not existing["present"] or existing["kind"] != "datafields"
            or current["age_seconds"] <= existing["age_seconds"]
        ):
            return current, parquet_document
        if not isinstance(legacy_document, dict):
            return current, parquet_document
    return existing, legacy_document


def read_cached_field_snapshot(path, *, report=None):
    """Return the field payload and envelope, optionally reporting the chosen storage path."""
    entry, document = _field_snapshot(Path(path))
    if report is not None:
        report["path"] = entry["path"]
    if not isinstance(document, dict):
        return None, {}
    envelope = document.get("_cache")
    return document.get("payload"), envelope if isinstance(envelope, dict) else {}


def migrate_legacy_datafield_cache(metadata_root, *, archive_dir=None, dry_run=False):
    """Convert legacy field snapshots, archiving JSON only after a usable Parquet copy exists."""
    directory = Path(metadata_root) / "datafields"
    result = {"migrated": 0, "skipped": 0}
    for legacy in sorted(directory.glob("*.json")):
        if legacy.name.startswith(".") or legacy.name.endswith(".meta.json"):
            continue
        try:
            if dry_run:
                migrated = _migrate_field_snapshot(legacy, archive_dir, dry_run=True)
            else:
                with cache_store.file_lock(legacy.with_suffix(".lock")):
                    migrated = _migrate_field_snapshot(legacy, archive_dir, dry_run=False)
        except (OSError, cache_store.CacheError):
            migrated = False
        result["migrated" if migrated else "skipped"] += 1
    return result


def _migrate_field_snapshot(legacy, archive_dir, *, dry_run):
    document, error = cache_store.load_json(legacy)
    now = cache_store.utc_now()
    entry = cache_store.describe_entry(legacy, document, error=error, now=now)
    rows = entry["payload"]
    if not entry["present"] or entry["kind"] != "datafields" or not isinstance(rows, list):
        return False
    if any(not isinstance(row, dict) for row in rows):
        return False
    archive = Path(archive_dir) / legacy.name if archive_dir is not None else None
    if archive is not None and archive.exists():
        return False
    parquet = legacy.with_suffix(".parquet")
    current = cache_store.describe_entry(parquet, _read_datafield_parquet(parquet), now=now)
    replace = (not current["present"] or current["kind"] != "datafields"
               or entry["age_seconds"] < current["age_seconds"])
    if dry_run:
        return replace or archive is not None
    if replace:
        try:
            _write_datafield_parquet(parquet, document)
        except Exception:
            return False
    if archive is not None:
        archive.parent.mkdir(parents=True, exist_ok=True)
        os.replace(legacy, archive)
    return replace or archive is not None


def cached_metadata(kind, params, fetch, max_age=None, refresh=None, report=None, *,
                    use_cache=True, account=None, derive_from=None):
    """Read catalog data and return it with cache evidence.

    A hit must satisfy both the stored expiry and the requested maximum age.
    Read the source on a miss, a forced refresh, or when caching is disabled.
    On BrainError, reuse an available snapshot from the same cache key and mark
    it stale and degraded. A derived query may use a separate, fresh full
    snapshot before attempting the network. Pass a report dict for cache evidence.
    """
    policy = metadata_cache_policy()
    ttl = policy["max_age"] if max_age is None else float(max_age)
    do_refresh = policy["refresh"] if refresh is None else bool(refresh)

    def cache_path(query):
        path = metadata_cache_path(kind, query)
        return path.with_name(f"{account}-{path.name}") if account is not None else path

    def read_snapshot(target_path):
        if kind == "datafields":
            return _field_snapshot(target_path)[0]
        return cache_store.read_entry(target_path)

    path = cache_path(params) if use_cache else None
    status = {
        "kind": kind,
        "path": None if path is None else str(path),
        "hit": False,
        "stale": False,
        "degraded": False,
        "disabled": False,
        "age_seconds": None,
        "expires_in_seconds": None,
        "refreshed_at": None,
        "error": None,
        "complete": not bool(params.get("limit")),
        "account_bound": account is not None,
    }

    def done(data):
        if isinstance(report, dict):
            report.clear()
            report.update(status)
        return {"data": data, "cache": status}

    if path is None or not policy["enabled"] or ttl <= 0:
        status["disabled"] = True
        data = fetch()
        status["refreshed_at"] = datetime.now(timezone.utc).isoformat()
        return done(data)

    entry = read_snapshot(path)
    usable = entry["present"] and entry["kind"] == kind

    def cached_result(source, data, error=None):
        remaining = source["expires_in"]
        status.update(path=source["path"], hit=True, stale=error is not None, degraded=error is not None,
                      age_seconds=round(source["age_seconds"], 1), refreshed_at=source["created_at"],
                      expires_in_seconds=None if remaining is None else round(remaining, 1),
                      error=error)
        return done(data)

    if usable and not do_refresh and entry["fresh"] and entry["age_seconds"] <= ttl:
        return cached_result(entry, entry["payload"])
    if not do_refresh and derive_from is not None:
        source_params, derive = derive_from
        source_path = cache_path(source_params)
        source = read_snapshot(source_path)
        if (source["present"] and source["kind"] == kind and source["fresh"]
                and source["age_seconds"] <= ttl):
            derived = derive(source["payload"])
            if derived is not None:
                status["derived_from_complete"] = True
                return cached_result(source, derived)
    if entry.get("error") not in (None, "missing"):
        cache_store.quarantine(path)

    try:
        data = fetch()
    except BrainError as exc:
        if usable:
            note(f"metadata cache: serving stale {kind} snapshot ({exc.code})")
            return cached_result(entry, entry["payload"], exc.code)
        raise
    entry = cache_store.build_entry(kind, data, ttl=ttl, source="brain-api")
    try:
        if kind == "datafields" and isinstance(data, list) and all(isinstance(row, dict) for row in data):
            parquet = path.with_suffix(".parquet")
            tmp_parquet = None
            try:
                tmp_parquet = _prepare_datafield_parquet(parquet, entry)
            except Exception:  # The response remains usable when columnar storage fails.
                with cache_store.file_lock(path.with_suffix(".lock")):
                    cache_store.write_json_atomic(path, entry)
            else:
                try:
                    with cache_store.file_lock(path.with_suffix(".lock")):
                        os.replace(tmp_parquet, parquet)
                        tmp_parquet = None
                finally:
                    if tmp_parquet is not None:
                        tmp_parquet.unlink(missing_ok=True)
                status["path"] = str(parquet)
        else:
            cache_store.write_json_atomic(path, entry)
    except (OSError, cache_store.CacheError) as exc:
        note(f"metadata cache: could not write {path} ({exc})")
    status.update(refreshed_at=entry["_cache"]["created_at"], age_seconds=0.0,
                  expires_in_seconds=ttl)
    return done(data)


class CatalogAccess:
    """Pair the catalog account identity with a runner that opens the session on demand."""

    def __init__(self, username, run):
        self.username = username
        self.run = run


def _catalog_account(username):
    name = username.strip().casefold() if isinstance(username, str) else ""
    return hashlib.sha256(name.encode()).hexdigest() if name else None


def catalog_field_cache_paths(directory=None):
    """Yield one path per cached field query for the current account and legacy snapshots."""
    account = _catalog_account(auth.configured_username())
    root = Path(directory) if directory is not None else Path(research_paths.metadata_root()) / "datafields"
    paths = {path.stem: path for path in root.glob("*.json") if not path.name.endswith(".meta.json")}
    paths.update((path.stem, path) for path in root.glob("*.parquet"))
    for stem, path in sorted(paths.items()):
        namespace, separator, _ = stem.partition("-")
        if not stem.startswith(".") and (not separator or namespace == account):
            yield path, bool(separator)


def _cached_account_catalog(session, kind, params, fetch, refresh, report, *, derive_from=None):
    if isinstance(session, CatalogAccess):
        username, run = session.username, session.run
    else:
        username = getattr(session, "_brain_username", None)
        if not isinstance(username, str) or not username.strip():
            auth = getattr(session, "auth", None)
            username = auth[0] if isinstance(auth, (tuple, list)) and auth else None

        def run(work):
            return work(session)

    account = _catalog_account(username)
    return cached_metadata(kind, params, lambda: run(fetch), refresh=refresh, report=report,
                           use_cache=account is not None, account=account,
                           derive_from=derive_from)["data"]


def get_datasets(s, instrument_type="EQUITY", region="USA", delay=1,
                 universe="TOP3000", limit=None, refresh=None, report=None, theme=None, *, deadline=None):
    """List datasets available for a region/universe/delay as ``list[dict]``.

    Quota-free and cached (see :func:`cached_metadata`). An empty result concerns
    this exact combination; it does not establish access for other universes or
    delays, or distinguish an unsupported combination from an empty catalog.
    """
    if theme is not None and not isinstance(theme, bool):
        raise ValueError("theme must be true, false or unspecified")
    params = {"instrumentType": instrument_type, "region": region,
              "delay": delay, "universe": universe, "limit": limit}
    if theme is not None:
        params["theme"] = theme
    request_limits = {} if deadline is None else {"deadline": deadline}
    return _cached_account_catalog(
        s, "datasets", params,
        lambda session: _get_datasets(session, instrument_type, region, delay, universe, limit, theme,
                                      **request_limits),
        refresh, report,
    )


def _get_datasets(s, instrument_type="EQUITY", region="USA", delay=1,
                  universe="TOP3000", limit=None, theme=None, *, deadline=None):
    """List datasets available for a region/universe/delay as ``list[dict]``.

    Quota-free. An empty result concerns only this exact combination.
    """
    results = []
    params = {"instrumentType": instrument_type, "region": region,
              "delay": delay, "universe": universe}
    if theme is not None:
        params["theme"] = "true" if theme else "false"
    request_limits = {} if deadline is None else {"deadline": deadline}
    if limit and limit > 0:
        request_limits["max_items"] = limit
    for batch in _catalog_pages(s, "/data-sets", params, keys=("data-sets",), **request_limits):
        if any(not isinstance(row.get("id"), str) or not row["id"] for row in batch):
            raise ServiceError("catalog returned an invalid dataset ID")
        results.extend(batch)
        if limit and len(results) >= limit:
            return results[:limit]
    return results


def _parse_catalog_page(path, payload, keys):
    collections = (*keys, "results", "operators", "categories", "data-sets", "datafields")
    if not isinstance(payload, list) and not (
        isinstance(payload, dict) and any(isinstance(payload.get(key), list) for key in collections)
    ):
        raise ServiceError(f"catalog {path} returned no collection")
    batch = transport._as_results(payload, *keys)
    if any(not isinstance(row, dict) for row in batch):
        raise ServiceError(f"catalog {path} returned an invalid row")
    reported = payload.get("count") if isinstance(payload, dict) else None
    if reported is not None:
        if isinstance(reported, bool) or not isinstance(reported, int) or reported < 0:
            raise ServiceError(f"catalog {path} returned an invalid count")
    more = bool(payload.get("next")) if isinstance(payload, dict) else False
    return batch, reported, more


def _catalog_pages(session, path, params=None, keys=(), page_size=None, *,
                   deadline=None, max_workers=None, max_items=None):
    """Yield complete collection pages; incomplete or repeated pages are errors."""
    offset = 0
    seen = set()
    total = None
    request_limits = {} if deadline is None else {"deadline": deadline, "max_retries": 1}

    def _fetch_page(sess, req_offset, req_page_size):
        query = dict(params or {})
        if req_page_size is not None or req_offset:
            query.update(limit=req_page_size or 50, offset=req_offset)
        return transport.request_json(sess, "GET", path, params=query or None, **request_limits)

    def _validate_page(payload, *, expected_len=None):
        nonlocal offset, total
        batch, reported, more = _parse_catalog_page(path, payload, keys)
        if reported is not None:
            if total is not None and total != reported:
                raise ServiceError(f"catalog {path} changed during pagination")
            total = reported
        if not batch:
            if more or (total is not None and offset < total):
                raise ServiceError(f"catalog {path} ended before all rows were received")
            return None, more
        signature = tuple(json.dumps(row, sort_keys=True, separators=(",", ":")) for row in batch)
        if signature in seen:
            raise ServiceError(f"catalog {path} repeated a page")
        seen.add(signature)
        offset += len(batch)
        if total is not None and offset > total:
            raise ServiceError(f"catalog {path} returned more rows than its count")
        if expected_len is not None and len(batch) < expected_len:
            raise ServiceError(f"catalog {path} ended before all rows were received")
        return batch, more

    payload = _fetch_page(session, 0, page_size)
    batch, more = _validate_page(payload)
    if batch is None:
        return
    yield batch
    if total is not None and offset == total:
        return
    if max_items is not None and max_items > 0 and offset >= max_items:
        return
    if total is None and not more and (page_size is None or len(batch) < page_size):
        return
    # When the server reports total > len(batch), page 0's length is the actual page stride
    # even if the server capped a larger requested page_size.
    effective_page_size = len(batch) if (total is not None and offset < total) else (page_size or len(batch))

    if max_workers is None:
        worker_limit = 1 if getattr(_CATALOG_CONCURRENT_LOCAL, "depth", 0) > 0 else DEFAULT_CATALOG_WORKERS
    else:
        worker_limit = int(max_workers)
    target_total = total
    if target_total is not None and max_items is not None and max_items > 0:
        target_total = min(target_total, max_items)
    remaining_offsets = (
        list(range(offset, target_total, effective_page_size))
        if target_total is not None and offset < target_total
        else []
    )
    if worker_limit <= 1 or len(remaining_offsets) <= 1:
        while True:
            payload = _fetch_page(session, offset, effective_page_size)
            batch, more = _validate_page(payload)
            if batch is None:
                return
            yield batch
            if target_total is not None and offset >= target_total:
                return
            if max_items is not None and max_items > 0 and offset >= max_items:
                return
            if total is None and not more and len(batch) < effective_page_size:
                return

    worker_count = min(worker_limit, len(remaining_offsets))
    stop = threading.Event()
    cancelled_marker = object()

    in_flight = {}
    completed = {}
    next_submit = 0
    next_yield = 0
    first_error = None
    with auth.worker_sessions(session, worker_count) as get_worker_session:
        def _run_page(req_offset):
            if stop.is_set():
                return cancelled_marker
            try:
                return _fetch_page(get_worker_session(), req_offset, effective_page_size)
            except BaseException:
                stop.set()
                raise

        executor = ThreadPoolExecutor(max_workers=worker_count)
        try:
            while next_yield < len(remaining_offsets):
                if first_error is not None:
                    break
                while next_yield in completed:
                    req_offset = remaining_offsets[next_yield]
                    page_payload = completed.pop(next_yield)
                    next_yield += 1
                    expected = min(effective_page_size, total - req_offset)
                    batch, _ = _validate_page(page_payload, expected_len=expected)
                    if batch is None:
                        return
                    yield batch
                    if target_total is not None and offset >= target_total:
                        return
                if next_yield >= len(remaining_offsets):
                    break
                while (next_submit < len(remaining_offsets)
                       and len(in_flight) < worker_count
                       and not stop.is_set()):
                    fut = executor.submit(_run_page, remaining_offsets[next_submit])
                    in_flight[fut] = next_submit
                    next_submit += 1
                if not in_flight:
                    break
                done, _ = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
                for fut in done:
                    idx = in_flight.pop(fut)
                    try:
                        value = fut.result()
                    except BaseException as exc:
                        stop.set()
                        first_error = pick_priority_error(first_error, exc)
                        for pending in list(in_flight):
                            if pending.cancel():
                                in_flight.pop(pending, None)
                        continue
                    if value is not cancelled_marker:
                        completed[idx] = value
        finally:
            stop.set()
            for pending in list(in_flight):
                if pending.cancel():
                    in_flight.pop(pending, None)
            executor.shutdown(wait=True, cancel_futures=True)
            for fut in list(in_flight):
                if not fut.cancelled() and fut.done():
                    try:
                        fut.result()
                    except BaseException as exc:
                        first_error = pick_priority_error(first_error, exc)

    if first_error is not None:
        raise first_error
    if target_total is not None and offset < target_total:
        raise ServiceError(f"catalog {path} ended before all rows were received")


def _filter_operators(operators, group="", search=""):
    if group:
        operators = [o for o in operators if (o.get("category") or "") == group]
    if search:
        needle = search.lower()
        operators = [
            o for o in operators
            if needle in ((o.get("name") or "") + " " + (o.get("description") or "")).lower()
        ]
    return operators


def fetch_operators(s, search="", group="", refresh=None, report=None, *, deadline=None):
    """List FASTEXPR operators as ``list[dict]`` (``name``, ``category``, ...).

    Quota-free and cached. ``search`` matches name or description, ``group``
    selects an exact category such as ``Time Series``.
    """
    operators = cached_metadata(
        "operators", {}, lambda: _fetch_operators(s, deadline=deadline), refresh=refresh, report=report)["data"]
    return _filter_operators(operators, group=group, search=search)


def _fetch_operators(s, search="", group="", *, deadline=None):
    """List FASTEXPR operators as ``list[dict]`` (``name``, ``category``, ...).

    Quota-free. ``search`` matches the name or description, ``group`` an exact
    category such as ``Time Series``.
    """
    operators = [row for batch in _catalog_pages(s, "/operators", deadline=deadline) for row in batch]
    return _filter_operators(operators, group=group, search=search)


def fetch_operator_doc(s, name, refresh=None, report=None):
    """Return one operator's documentation page (markdown body + metadata).

    Cached: the wording changes rarely and this is the most repeated lookup in
    expression work.
    """
    return cached_metadata(
        "operator-doc", {"name": name},
        lambda: _fetch_operator_doc(s, name), refresh=refresh, report=report)["data"]


def _fetch_operator_doc(s, name):
    """Return one operator's documentation page (markdown body + metadata)."""
    return transport.request_json(s, "GET", "/operators/" + name)


def fetch_data_categories(s, region="USA", universe="TOP3000", delay=1,
                          refresh=None, report=None):
    """Return data categories with their field/alpha counts and value score.

    ``alphaCount`` is a rough crowding signal: a high count means many people
    have already mined that category. Cached.
    """
    params = {"region": region, "universe": universe, "delay": delay}
    return _cached_account_catalog(
        s, "data-categories", params,
        lambda session: _fetch_data_categories(session, region, universe, delay),
        refresh, report,
    )


def _fetch_data_categories(s, region="USA", universe="TOP3000", delay=1):
    """Return the data categories with their field/alpha counts and value score.

    ``alphaCount`` is a rough crowding signal: high counts mean "many people
    already mined this".
    """
    payload = transport.request_json(
        s, "GET", "/data-categories",
        params={"region": region, "universe": universe, "delay": delay},
    )
    return transport._as_results(payload, "categories")


def get_datafields(s, instrument_type="EQUITY", region="USA", delay=1,
                   universe="TOP3000", dataset_id="", search="", field_type=None,
                   limit=None, refresh=None, report=None):
    """List datafields as ``list[dict]`` (``id``, ``description``, ``type``, ...).

    Paginates over ``GET /data-fields`` and stops once ``limit`` rows are
    collected. ``field_type`` filters on the BRAIN type (MATRIX, VECTOR, GROUP).
    Quota-free and cached per query, so re-auditing 4367 fields costs nothing.
    """
    params = {"instrumentType": instrument_type, "region": region, "delay": delay,
              "universe": universe, "dataset": dataset_id, "search": search,
              "type": field_type, "limit": limit}
    derive_from = None
    if search or field_type or limit:
        def filter_complete(rows):
            if isinstance(rows, list) and all(isinstance(row, dict) for row in rows):
                try:
                    return _filter_datafields(rows, field_type, search, limit)
                except ServiceError:
                    return None

        derive_from = ({**params, "search": "", "type": None, "limit": None}, filter_complete)
    return _cached_account_catalog(
        s, "datafields", params,
        lambda session: _get_datafields(session, instrument_type, region, delay, universe,
                                        dataset_id, search, field_type, limit),
        refresh, report, derive_from=derive_from,
    )


def _get_datafields(s, instrument_type="EQUITY", region="USA", delay=1,
                   universe="TOP3000", dataset_id="", search="", field_type=None,
                   limit=None):
    """List datafields as ``list[dict]`` (``id``, ``description``, ``type``, ...).

    Paginates over ``GET /datafields`` and stops early once ``limit`` rows are
    collected. ``field_type`` filters on the BRAIN type (MATRIX, VECTOR, GROUP).
    Quota-free.
    """
    params = {"instrumentType": instrument_type, "region": region, "delay": delay,
              "universe": universe, "dataset.id": dataset_id}
    # BRAIN's MATRIX filter has been verified against complete scoped catalogs.
    if field_type == "MATRIX":
        params["type"] = field_type
    page_kwargs = {"page_size": 50}
    if limit and limit > 0 and not search and (not field_type or field_type == "MATRIX"):
        page_kwargs["max_items"] = limit
    pages = _catalog_pages(s, "/data-fields", params, keys=("datafields",), **page_kwargs)
    return _filter_datafields((item for page in pages for item in page), field_type, search, limit)


def _filter_datafields(rows, field_type, search, limit):
    fields = []
    search = search.lower() if search else ""
    for item in rows:
        field_id = item.get("id")
        if not isinstance(field_id, str) or not field_id:
            raise ServiceError("catalog returned an invalid field ID")
        if field_type and item.get("type") != field_type:
            continue
        if search and search not in (
            field_id + " " + (item.get("description") or "")
        ).lower():
            continue
        fields.append(item)
        if limit and len(fields) >= limit:
            break
    return fields


def search_datafield(s, field, scope, *, deadline):
    """Read one scoped catalog search page for an exact field ID, without caching."""
    params = {key: scope[key] for key in ("instrumentType", "region", "delay", "universe")}
    params.update(search=field, limit=50, offset=0)
    payload = transport.request_json(s, "GET", "/data-fields", params=params, max_retries=1, deadline=deadline)
    rows = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ServiceError("field search returned no valid results page")
    count = payload.get("count")
    if type(count) is not int or count < len(rows):
        count = None
    return {"matches": [row for row in rows if row.get("id") == field],
            "returned_count": len(rows), "reported_count": count,
            "complete": count == len(rows) and not bool(payload.get("next"))}


def _get_cached_catalog_item(
    s, cache_kind, param_name, endpoint_prefix, item_id, *, refresh=None, report=None, deadline=None
):
    if not isinstance(item_id, str) or not item_id.strip():
        raise ValueError(f"{param_name} must be a nonempty string")
    clean_id = item_id.strip()
    limits = {} if deadline is None else {"deadline": deadline}
    return _cached_account_catalog(
        s, cache_kind, {"id": clean_id},
        lambda session: transport.request_json(
            session, "GET", endpoint_prefix + quote(clean_id, safe=""), **limits
        ),
        refresh, report,
    )


def get_dataset(s, dataset_id, *, refresh=None, report=None, deadline=None):
    """Fetch one dataset's metadata directly via ``GET /data-sets/{id}`` (cached per account)."""
    return _get_cached_catalog_item(
        s, "dataset", "dataset_id", "/data-sets/", dataset_id,
        refresh=refresh, report=report, deadline=deadline,
    )


def get_datafield(s, field_id, *, refresh=None, report=None, deadline=None):
    """Fetch one datafield's metadata directly via ``GET /data-fields/{id}`` (cached per account)."""
    return _get_cached_catalog_item(
        s, "datafield", "field_id", "/data-fields/", field_id,
        refresh=refresh, report=report, deadline=deadline,
    )


def field_ids(fields, field_type=None, search=""):
    """Return the ``id`` of each field, optionally filtered by type/substring."""
    return [
        f["id"]
        for f in fields
        if f.get("id")
        and (not field_type or f.get("type") == field_type)
        and (
            not search
            or search.lower() in ((f.get("id") or "") + " " + (f.get("description") or "")).lower()
        )
    ]


def fields_to_df(fields):
    """Convert a list of field metadata dicts into a Polars DataFrame."""
    import polars as pl

    rows = list(fields or [])
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows, infer_schema_length=None, strict=False)


def process_datafields(fields):
    """Turn field metadata into directly usable FASTEXPR snippets.

    Accepts the ``list[dict]`` from :func:`get_datafields` (or a Polars/pandas
    DataFrame). MATRIX fields are winsorized + backfilled, VECTOR fields are
    converted to a scalar via ``vec_avg``.
    """
    if hasattr(fields, "to_dicts"):
        fields = fields.to_dicts()
    elif hasattr(fields, "to_dict"):
        fields = fields.to_dict("records")
    matrix = [
        f"winsorize(ts_backfill({f['id']}, 120), std=4)"
        for f in fields if f.get("type") == "MATRIX" and f.get("id")
    ]
    vector = [
        f"vec_avg({f['id']})"
        for f in fields if f.get("type") == "VECTOR" and f.get("id")
    ]
    return matrix + vector
