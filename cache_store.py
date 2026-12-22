#!/usr/bin/env python3
"""Shared on-disk cache plumbing: atomic writes, TTL envelopes, file locks.

Standard library only, so the CLI, the research scripts and the offline tests
can all import it without pulling in ``requests``.

Three properties matter here, each one learned from a real failure:

* **Atomic replacement.** Research runs do get killed mid-write (deadlines,
  killed background tasks, a dropped executor). ``Path.write_text`` can leave a
  truncated JSON document on disk; writing a temporary file in the same
  directory and calling ``os.replace`` cannot -- a reader sees either the old
  file or the new one, never half of each.
* **An honest staleness signal.** Every entry records when it was created and
  when it expires, so a caller can tell *fresh*, *stale but usable* and *absent*
  apart instead of inferring meaning from a bare mtime.
* **Single-flight writes.** Concurrent CLI invocations used to race each other:
  both missed the session cache, both logged in, and BRAIN answered the second
  login with a captcha challenge. :func:`file_lock` makes the loser wait for the
  winner and then reuse its result.

Nothing here decides *what* to cache or for how long; callers pass a TTL.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:  # POSIX advisory locks; absent on Windows.
    import fcntl
except ImportError:  # pragma: no cover - exercised only off Linux/macOS
    fcntl = None

try:  # Windows byte-range locks; absent on POSIX.
    import msvcrt
except ImportError:  # pragma: no cover - exercised only off Windows
    msvcrt = None

__all__ = [
    "CACHE_VERSION",
    "LockTimeout",
    "CacheError",
    "build_entry",
    "cache_stats",
    "clear_dir",
    "confirm_top_level_entry",
    "describe_entry",
    "file_lock",
    "fsync_directory",
    "link_bytes_exclusive",
    "load_json",
    "prune_corrupt",
    "quarantine",
    "read_entry",
    "remove",
    "utc_now",
    "write_json_atomic",
    "write_text_atomic",
]

#: Bumped when the on-disk envelope changes shape. A mismatched version is
#: treated as a cache miss (and rewritten), never as an error.
CACHE_VERSION = 1


class CacheError(Exception):
    """A cache file exists but cannot be used."""


class LockTimeout(CacheError):
    """Another process held the lock for longer than the caller allowed."""


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------
def utc_now():
    """Timezone-aware ``datetime`` for cache timestamps."""
    return datetime.now(timezone.utc)


def _to_iso(moment):
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _from_iso(text):
    if not isinstance(text, str) or not text:
        return None
    cleaned = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        moment = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment


# ---------------------------------------------------------------------------
# Atomic JSON I/O
# ---------------------------------------------------------------------------
def _ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    return parent


def write_json_atomic(path, payload, mode=0o600, indent=None):
    """Serialise ``payload`` to ``path`` atomically."""
    data = json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=False)
    return write_text_atomic(path, data + "\n", mode=mode)


def write_text_atomic(path, data, mode=0o600):
    """Write UTF-8 text to ``path`` atomically.

    The temporary file is created in the *same directory* so ``os.replace``
    stays a rename on one filesystem. ``mode`` defaults to ``0o600`` because
    cache files can carry session cookies; widening it is an explicit choice.

    Returns the path written.
    """
    path = os.path.abspath(path)
    parent = _ensure_parent(path)
    fd, tmp_path = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".",
                                    suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(tmp_path, mode)
        except OSError:  # pragma: no cover - exotic filesystems
            pass
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                break
            except PermissionError as exc:
                # On Windows a short-lived reader can prevent replacement.
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise
    return path


def load_json(path, default=None):
    """Read JSON, returning ``(data, error)`` instead of raising.

    A caller that only cares about the happy path can use
    ``data = load_json(path)[0] or default``. ``error`` is a short string when
    the file is missing, unreadable or malformed; the file itself is left alone
    (see :func:`quarantine` for the explicit "move it aside" step).
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle), None
    except FileNotFoundError:
        return default, "missing"
    except PermissionError as exc:
        return default, "permission denied: %s" % exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return default, "malformed json: %s" % exc
    except OSError as exc:
        return default, "unreadable: %s" % exc


def remove(path):
    """Delete ``path`` if present. Returns True when something was removed."""
    try:
        os.unlink(path)
        return True
    except FileNotFoundError:
        return False


def fsync_directory(path):
    """Best-effort fsync of directory metadata on POSIX; clean no-op on Windows."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(fd)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.EBADF, errno.EACCES, errno.EPERM):
                raise
    finally:
        os.close(fd)


def link_bytes_exclusive(directory, target, payload):
    """Write ``payload`` to a staging file, fsync, link exclusively to ``target``, and clean up.

    Closes the temporary file handle prior to linking/unlinking so exclusive
    publication works across both POSIX and Windows.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=directory, prefix=".publish-", suffix=".tmp", delete=False)
    tmp_name = handle.name
    try:
        try:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            handle.close()
        os.link(tmp_name, target)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)
    fsync_directory(directory)


def confirm_top_level_entry(target):
    """Verify top-level visibility of ``target``; falls back cleanly when ``ls`` is absent."""
    target_path = Path(target)
    try:
        listing = subprocess.run(["ls", "-d", "--", str(target_path)],
                                 capture_output=True, text=True, check=False)
        return listing.returncode == 0, listing.stdout.strip(), listing.stderr.strip()
    except FileNotFoundError:
        visible = target_path.is_file()
        return visible, str(target_path) if visible else "", "" if visible else "target not visible after link"


# ---------------------------------------------------------------------------
# TTL envelope
# ---------------------------------------------------------------------------
def build_entry(kind, payload, ttl=None, source=None, now=None):
    """Wrap ``payload`` in the cache envelope.

    ``ttl`` is seconds from now, or ``None`` for an entry that never expires on
    its own (session validity still comes from BRAIN, not from us).
    """
    created = now or utc_now()
    expires = None if ttl is None else created + timedelta(seconds=float(ttl))
    return {
        "_cache": {
            "version": CACHE_VERSION,
            "kind": kind,
            "created_at": _to_iso(created),
            "expires_at": None if expires is None else _to_iso(expires),
            "source": source,
        },
        "payload": payload,
    }


def read_entry(path, now=None):
    """Read a cache entry and describe it.

    Returns a dict with:

    ``payload``       the stored payload, or ``None``
    ``present``       a valid envelope with the current version was found
    ``fresh``         present, right version, and not past ``expires_at``
    ``age_seconds``   how long ago the entry was created
    ``expires_at``    ISO timestamp or ``None``
    ``expires_in``    seconds until expiry (negative when already stale)
    ``kind``/``version``/``source``  envelope metadata
    ``error``         why the entry is unusable, when it is

    A wrong envelope version is reported as ``error="version mismatch"`` rather
    than raising, so an upgrade degrades into a cache miss.
    """
    data, error = load_json(path)
    return describe_entry(path, data, error=error, now=now)


def describe_entry(path, data, *, error=None, now=None):
    """Apply the cache envelope and TTL rules to an already-decoded entry."""
    result = {
        "path": os.path.abspath(path),
        "payload": None,
        "present": False,
        "fresh": False,
        "age_seconds": None,
        "created_at": None,
        "expires_at": None,
        "expires_in": None,
        "kind": None,
        "version": None,
        "source": None,
        "error": error,
    }
    if error is not None:
        return result

    if (not isinstance(data, dict) or not isinstance(data.get("_cache"), dict)
            or "payload" not in data):
        result["error"] = "not a cache envelope"
        return result

    meta = data["_cache"]
    version = meta.get("version")
    result.update({
        "payload": data.get("payload"),
        "version": version,
        "kind": meta.get("kind"),
        "source": meta.get("source"),
        "created_at": meta.get("created_at"),
        "expires_at": meta.get("expires_at"),
    })
    if version != CACHE_VERSION:
        result["error"] = "version mismatch: found %r, want %r" % (
            version, CACHE_VERSION)
        return result

    created = _from_iso(result["created_at"])
    expires = _from_iso(result["expires_at"])
    if created is None or (result["expires_at"] is not None and expires is None):
        result["error"] = "invalid cache timestamps"
        return result

    result["present"] = True
    moment = now or utc_now()
    result["age_seconds"] = max(0.0, (moment - created).total_seconds())
    if expires is None:
        result["fresh"] = True
    else:
        remaining = (expires - moment).total_seconds()
        result["expires_in"] = remaining
        result["fresh"] = remaining > 0
    return result


# ---------------------------------------------------------------------------
# Corrupt-file handling
# ---------------------------------------------------------------------------
def quarantine(path, keep=3):
    """Move a corrupt file aside instead of silently deleting it.

    Silent deletion hides a bug that will simply happen again; keeping one or
    two samples around is what made the earlier truncated-session bug
    diagnosable. Old samples beyond ``keep`` are pruned.
    """
    if not os.path.exists(path):
        return None
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    target = "%s.corrupt-%s" % (path, stamp)
    try:
        os.replace(path, target)
    except OSError:
        return None
    prune_corrupt(path, keep=keep)
    return target


def prune_corrupt(path, keep=3):
    """Keep only the newest ``keep`` corrupt samples for ``path``."""
    parent = os.path.dirname(os.path.abspath(path)) or "."
    prefix = os.path.basename(path) + ".corrupt-"
    try:
        names = [name for name in os.listdir(parent) if name.startswith(prefix)]
    except OSError:
        return []
    names.sort(reverse=True)
    removed = []
    for name in names[keep:]:
        if remove(os.path.join(parent, name)):
            removed.append(name)
    return removed


# ---------------------------------------------------------------------------
# Locking
# ---------------------------------------------------------------------------
# Offset locked by msvcrt.locking on Windows so bytes 0..255 (holding the
# diagnostic "<pid> <iso>" owner line) remain readable by contenders.
_WIN_LOCK_OFFSET = 0x10000

# Adaptive backoff bounds for cross-process lock contention (seconds).
_INITIAL_ADAPTIVE_POLL = 0.001
_MAX_ADAPTIVE_POLL = 0.025

# Per-path in-process lock registry: normalized path -> [threading.Lock, refcount].
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, list] = {}


def _acquire_thread_lock_entry(key: str) -> threading.Lock:
    """Return the per-path threading.Lock and increment its waiter refcount."""
    with _THREAD_LOCKS_GUARD:
        entry = _THREAD_LOCKS.get(key)
        if entry is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = [lock, 1]
            return lock
        entry[1] += 1
        return entry[0]


def _release_thread_lock_entry(key: str) -> None:
    """Decrement a path's waiter refcount and evict the entry when idle."""
    with _THREAD_LOCKS_GUARD:
        entry = _THREAD_LOCKS.get(key)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            _THREAD_LOCKS.pop(key, None)


@contextlib.contextmanager
def file_lock(path, timeout=60.0, poll=0.1):
    """Hold an exclusive lock on ``path`` for the duration of the block.

    Used to make login single-flight: the first process authenticates and writes
    the session cache, everyone else blocks and then finds a valid cache instead
    of logging in again (repeat logins are what trigger BRAIN's captcha).

    Same-process threads coordinate first through a reference-counted,
    non-reentrant per-path :class:`threading.Lock` so contended threads wake
    immediately without polling the OS lock. Across processes, POSIX uses
    ``flock`` and Windows locks a high byte offset with ``msvcrt.locking`` so
    contenders can still read the owner PID/timestamp written at offset 0, with
    exponential adaptive backoff bounded by ``poll`` and the remaining deadline.
    Both OS locks are released by the OS when the owning process dies. The lock
    file stays in place so every contender locks the same file. Legacy ``.pid``
    sentinels are ignored and left untouched. Raises :class:`LockTimeout` when
    the deadline passes, or :class:`CacheError` without a supported lock backend.
    """
    if fcntl is None and (os.name != "nt" or msvcrt is None):
        raise CacheError("file locking is unsupported on platform %s" % os.name)
    path = os.path.abspath(path)
    lock_key = os.path.normcase(path)
    timeout_val = float(timeout)
    poll_val = max(0.0, float(poll))
    deadline = time.monotonic() + timeout_val

    thread_lock = _acquire_thread_lock_entry(lock_key)
    thread_acquired = False
    try:
        if timeout_val <= 0:
            thread_acquired = thread_lock.acquire(blocking=False)
        else:
            thread_acquired = thread_lock.acquire(timeout=timeout_val)
        if not thread_acquired:
            raise LockTimeout(
                "timed out after %.1fs waiting for %s" % (timeout, path))

        _ensure_parent(path)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os_acquired = False
        max_backoff = min(poll_val, _MAX_ADAPTIVE_POLL)
        backoff = min(_INITIAL_ADAPTIVE_POLL, max_backoff)
        try:
            while True:
                try:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    else:
                        # Windows permits locking beyond EOF, so an empty file
                        # needs no unprotected initialization write, and offset 0
                        # stays unlocked for diagnostic owner reads.
                        os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    os_acquired = True
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise LockTimeout(
                            "timed out after %.1fs waiting for %s" % (timeout, path))
                    time.sleep(min(backoff, remaining))
                    if max_backoff > 0:
                        backoff = min(backoff * 2.0, max_backoff)
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                os.write(fd, ("%d %s\n" % (os.getpid(), _to_iso(utc_now()))).encode())
            except OSError:
                pass
            yield
        finally:
            if os_acquired:
                with contextlib.suppress(OSError):
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    else:
                        os.lseek(fd, _WIN_LOCK_OFFSET, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            with contextlib.suppress(OSError):
                os.close(fd)
    finally:
        if thread_acquired:
            thread_lock.release()
        _release_thread_lock_entry(lock_key)


# ---------------------------------------------------------------------------
# Introspection / maintenance
# ---------------------------------------------------------------------------
def walk_files(root):
    """Every regular file under ``root``, recursively and deterministically."""
    for current, _dirs, names in os.walk(root):
        for name in sorted(names):
            yield os.path.join(current, name)


def cache_stats(root):
    """Summarise a cache tree: file count, bytes, corrupt samples, oldest/newest."""
    root = os.path.abspath(root)
    stats = {
        "root": root,
        "exists": os.path.isdir(root),
        "files": 0,
        "bytes": 0,
        "corrupt_files": 0,
        "newest_mtime": None,
        "oldest_mtime": None,
        "by_kind": {},
    }
    if not stats["exists"]:
        return stats
    for path in walk_files(root):
        try:
            info = os.stat(path)
        except OSError:
            continue
        stats["files"] += 1
        stats["bytes"] += info.st_size
        name = os.path.basename(path)
        if ".corrupt-" in name:
            stats["corrupt_files"] += 1
        rel = os.path.relpath(os.path.dirname(path), root)
        bucket = "." if rel == "." else rel.split(os.sep)[0]
        entry = stats["by_kind"].setdefault(bucket, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += info.st_size
        mtime = info.st_mtime
        if stats["newest_mtime"] is None or mtime > stats["newest_mtime"]:
            stats["newest_mtime"] = mtime
        if stats["oldest_mtime"] is None or mtime < stats["oldest_mtime"]:
            stats["oldest_mtime"] = mtime
    for key in ("newest_mtime", "oldest_mtime"):
        if stats[key] is not None:
            stats[key] = _to_iso(datetime.fromtimestamp(stats[key], timezone.utc))
    return stats


def clear_dir(root, keep_locks=False):
    """Remove every file under ``root``. Returns the number of files removed.

    Lock files are kept unless ``keep_locks`` is false, because deleting a lock
    another process is holding would let two writers in at once.
    """
    removed = 0
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        return 0
    for path in list(walk_files(root)):
        if keep_locks and os.path.basename(path).endswith(".lock"):
            continue
        if remove(path):
            removed += 1
    for current, dirs, _names in os.walk(root, topdown=False):
        for name in dirs:
            with contextlib.suppress(OSError):
                os.rmdir(os.path.join(current, name))
    return removed
