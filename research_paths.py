#!/usr/bin/env python3
"""Where research *results* live, as opposed to the *tool*.

The repository holds code only. Everything a run produces -- simulation result
files, field-catalog snapshots, the alpha registry, the learned operator
denylist -- belongs outside the working tree, so that `git status` stays about
"did the tool change", not "did I run something today".

Persistence matters as much as location. In a container, ``$HOME`` frequently
sits on an ephemeral layer that is thrown away when the container is rebuilt,
while the mounted workspace survives. A registry that evaporates is no better
than one that was never written, so the persistent workspace wins when it is
available.

Resolution order:

1. ``BRAIN_RESEARCH_DIR`` environment variable (always wins).
2. An existing ``worldquant-research`` under ``/data`` or ``/srv/work/data``.
   Otherwise, use ``/data/worldquant-research`` if ``/data`` is writable.
3. ``$XDG_DATA_HOME/worldquant-research`` when ``XDG_DATA_HOME`` is set.
4. ``~/.local/share/worldquant-research``.

:func:`research_dir` only resolves the path; :func:`ensure_dir` creates it.

Derived locations share that resolution:

* :func:`cache_root` -- ``<research_dir>/cache``
* :func:`session_path` -- ``<cache_root>/session.json`` (cookies, mode 0600)
* :func:`metadata_root` -- ``<cache_root>/metadata`` (catalog snapshots)

Keeping caches next to the results rather than in the working tree means the
repository stays diff-clean and `cache clear` has exactly one directory to own.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import os
from pathlib import Path

__all__ = [
    "research_dir",
    "ensure_dir",
    "resolve",
    "describe",
    "source",
    "cache_root",
    "session_path",
    "metadata_root",
    "lock_path",
    "scoped_research_dir",
    "scoped_cwd",
    "request_cwd",
    "resolve_request_path",
]

APP_DIR_NAME = "worldquant-research"
ENV_VAR = "BRAIN_RESEARCH_DIR"

_RESEARCH_DIR_VAR: ContextVar[str | None] = ContextVar("wqu_research_dir", default=None)
_REQUEST_CWD_VAR: ContextVar[str | None] = ContextVar("wqu_request_cwd", default=None)

# Mounted volumes that survive a container rebuild, in preference order.
PERSISTENT_ROOTS = ("/data",)
DEPLOYED_WORKSPACE_ROOTS = ("/srv/work/data",)


def _persistent_root():
    for root in (*PERSISTENT_ROOTS, *DEPLOYED_WORKSPACE_ROOTS):
        workspace = os.path.join(root, APP_DIR_NAME)
        if os.path.isdir(workspace) and os.access(workspace, os.W_OK):
            return root
    for root in PERSISTENT_ROOTS:
        if os.path.isdir(root) and os.access(root, os.W_OK):
            return root
    return None


def request_cwd() -> str:
    """Return the active request-scoped working directory, or ``os.getcwd()`` when unset."""
    override = _REQUEST_CWD_VAR.get()
    return override if override else os.getcwd()


def resolve_request_path(path: str | os.PathLike[str]) -> Path:
    """Resolve *path* against the request-scoped base directory without calling ``os.chdir``."""
    raw = Path(path).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    return (Path(request_cwd()) / raw).resolve()


@contextlib.contextmanager
def scoped_cwd(cwd: str | os.PathLike[str] | None):
    """Temporarily bind the request-scoped base directory in a ``ContextVar``."""
    if cwd is None or not str(cwd):
        yield request_cwd()
        return
    resolved = str(Path(cwd).expanduser().resolve())
    token = _REQUEST_CWD_VAR.set(resolved)
    try:
        yield resolved
    finally:
        _REQUEST_CWD_VAR.reset(token)


@contextlib.contextmanager
def scoped_research_dir(path: str | os.PathLike[str] | None):
    """Temporarily override :func:`research_dir` for the current execution context."""
    if path is None:
        yield research_dir()
        return
    resolved = str(resolve_request_path(path))
    token = _RESEARCH_DIR_VAR.set(resolved)
    try:
        yield resolved
    finally:
        _RESEARCH_DIR_VAR.reset(token)


def research_dir():
    """Absolute path of the research results directory."""
    scoped = _RESEARCH_DIR_VAR.get()
    if scoped:
        return scoped
    explicit = os.environ.get(ENV_VAR)
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    root = _persistent_root()
    if root:
        return os.path.join(root, APP_DIR_NAME)
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        base = os.path.abspath(os.path.expanduser(xdg))
    else:
        base = os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, APP_DIR_NAME)


def source():
    """Why :func:`research_dir` returned what it did -- for diagnostics."""
    if _RESEARCH_DIR_VAR.get():
        return "override:research_dir"
    if os.environ.get(ENV_VAR):
        return "env:" + ENV_VAR
    if _persistent_root():
        return "persistent-workspace"
    return "xdg-or-home"


def ensure_dir():
    """Create the research directory if needed and return its path."""
    path = research_dir()
    os.makedirs(path, exist_ok=True)
    return path


def resolve(*parts):
    """Absolute path of ``parts`` joined under the research directory."""
    return os.path.join(research_dir(), *parts)


def describe():
    """Small dict for `schema`, so callers can discover the location."""
    return {
        "research_dir": research_dir(),
        "resolved_from": source(),
        "created_on_demand": True,
        "env_var": ENV_VAR,
        "note": (
            "Results live outside the git working tree and on the persistent "
            "volume; the repository holds code only."
        ),
    }


def cache_root():
    """Directory holding every cache file (session, catalog snapshots, locks)."""
    return os.path.join(research_dir(), "cache")


def session_path():
    """Where the cached BRAIN session cookie lives. Contains credentials."""
    return os.path.join(cache_root(), "session.json")


def metadata_root():
    """Directory holding cached catalog responses."""
    return os.path.join(cache_root(), "metadata")


def lock_path(name):
    """Path of a named lock file under the cache directory."""
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)
    return os.path.join(cache_root(), "locks", safe + ".lock")


def batch_path(name, directory=None, day=None):
    """Where one experiment batch writes its JSON: ``<dir>/<name>-<YYYY-MM-DD>.json``.

    The name is derived here rather than in each caller because two of them had
    already drifted: `probe` refused to overwrite but only after spending the run,
    and the research template opened the path with mode ``w`` and overwrote the
    previous batch of the same name without a word. One function means a batch file
    has one name and one collision rule.
    """
    import datetime

    directory = directory or ensure_dir()
    day = day or datetime.date.today().isoformat()
    return os.path.join(directory, f"{name}-{day}.json")

def views_log_path(research_dir=None):
    """Append-only log of every time out-of-sample numbers were looked at.

    Hiding a column is not the same as not looking: a researcher who sees the test
    period in round three and adjusts in round four has contaminated it just the
    same. The only defence that survives across sessions is a record of *when* the
    test period was read, by which tool, for which alphas - so a later reader can
    tell a frozen validation from an iterative peek.
    """
    return os.path.join(research_dir or ensure_dir(), "views.jsonl")


def log_view(tool, view, alpha_ids=(), note=None, *, research_dir=None):
    """Record one validation/test-view audit entry in ``workspace.db``. Never raises."""
    import datetime
    import sqlite3
    import workspace_db

    entry = {"ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             "tool": tool, "view": view,
             "alpha_ids": [value for value in alpha_ids if value],
             "note": note}
    try:
        path = views_log_path() if research_dir is None else views_log_path(research_dir)
        workspace_db.append_view_log(path, entry)
    except (OSError, sqlite3.Error):
        return None
    return entry


def read_views(path=None, *, alpha=None, limit=None, research_dir=None):
    """Return recorded validation/test-view audit entries in chronological order."""
    import workspace_db

    target = path if path is not None else (views_log_path() if research_dir is None else views_log_path(research_dir))
    return workspace_db.list_view_logs(target, alpha=alpha, limit=limit)
