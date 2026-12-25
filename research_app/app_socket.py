"""Stdlib-only Unix-socket client and framing helpers for the resident research_app daemon.

This module intentionally imports only Python standard library modules so CLI entry
points can dispatch warm requests before loading heavy third-party packages such as
``numpy``, ``polars``, or ``research_app.app``.
"""

from __future__ import annotations

import json
import os
import socket
import stat
import struct
import sys

SOCKET_ENV_VAR = "WQ_RESEARCH_APP_SOCK"
RESEARCH_DIR_ENV_VAR = "BRAIN_RESEARCH_DIR"
APP_DIR_NAME = "worldquant-research"
RUNTIME_SUBDIR = "wq_research_app"
RUNTIME_SOCKET_NAME = "app.sock"
DAEMON_SUBDIR = "daemon"
DAEMON_SOCKET_NAME = "wq_research_app.sock"
PERSISTENT_ROOTS = ("/data",)
DEPLOYED_WORKSPACE_ROOTS = ("/srv/work/data",)
MAX_UNIX_SOCKET_PATH = 107
HEADER_FORMAT = "<iII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
UCRED_FORMAT = "iII"
UCRED_SIZE = struct.calcsize(UCRED_FORMAT)
CHUNK_SIZE = 65536
FAST_CLI_COMMANDS = frozenset({
    "prior", "svd", "rsm", "themes", "brief", "help", "schema", "app",
    "ask", "views", "ablate", "compare", "format", "health",
    "pairs", "marginal", "independence", "legs", "mine", "prune", "benchmark",
    "breed", "cache", "labs", "runs", "inspect", "inbox", "shelf", "ledger",
})


def extract_cmd_pair(argv: list[str]) -> tuple[str, str]:
    """Return ``(command, subcommand)`` skipping leading global CLI flags."""
    found: list[str] = []
    i = 0
    n = len(argv)
    while i < n and len(found) < 2:
        tok = argv[i]
        if tok in {"--research-dir", "--save"}:
            i += 2
            continue
        if tok.startswith("--"):
            i += 1
            continue
        found.append(tok)
        i += 1
    cmd = found[0] if found else ""
    sub = found[1] if len(found) > 1 else ""
    return cmd, sub


def is_fast_cli_argv(argv: list[str]) -> bool:
    """Return True when ``argv`` is an offline/fast command eligible for the warm socket."""
    if "--no-daemon" in argv:
        return False
    cmd, sub = extract_cmd_pair(argv)
    if cmd == "lint":
        return "--offline" in argv
    if cmd not in FAST_CLI_COMMANDS:
        return False
    if cmd == "app" and sub == "serve":
        return False
    if cmd == "prior" and sub == "build":
        return False
    if cmd == "shelf" and sub == "sync":
        return False
    if cmd == "ledger" and sub in {"sync", "record"}:
        return False
    if cmd == "brief" and "--drift" in argv:
        return False
    return True


def _strip_trailing_slashes(path: str) -> str:
    """Strip trailing path separators without collapsing root '/'."""
    stripped = path.rstrip("/")
    return stripped or "/"


def _path_fits_sun_path(path: str) -> bool:
    """Return True when ``path`` fits within Linux's 108-byte ``sun_path`` buffer."""
    return len(path.encode("utf-8")) <= MAX_UNIX_SOCKET_PATH


def _is_private_xdg_runtime_dir(path: str) -> bool:
    """Return True if ``path`` is a real 0o700 directory owned by the current UID."""
    try:
        st = os.lstat(_strip_trailing_slashes(path))
    except OSError:
        return False
    return (
        stat.S_ISDIR(st.st_mode)
        and st.st_uid == os.getuid()
        and stat.S_IMODE(st.st_mode) == 0o700
    )


def _resolve_research_dir() -> str:
    """Lightweight stdlib-only mirror of ``research_paths.research_dir()``."""
    explicit = os.environ.get(RESEARCH_DIR_ENV_VAR)
    if explicit:
        return os.path.abspath(os.path.expanduser(explicit))
    for root in (*PERSISTENT_ROOTS, *DEPLOYED_WORKSPACE_ROOTS):
        workspace = os.path.join(root, APP_DIR_NAME)
        if os.path.isdir(workspace) and os.access(workspace, os.W_OK):
            return workspace
    for root in PERSISTENT_ROOTS:
        if os.path.isdir(root) and os.access(root, os.W_OK):
            return os.path.join(root, APP_DIR_NAME)
    xdg_data = os.environ.get("XDG_DATA_HOME")
    if xdg_data:
        base = os.path.abspath(os.path.expanduser(xdg_data))
    else:
        base = os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, APP_DIR_NAME)


def validate_socket_path(path: str) -> None:
    """Validate that ``path`` has a filename and fits within ``sun_path`` limits."""
    if not path or not os.path.basename(path):
        raise ValueError(f"invalid Unix socket path: {path!r}")
    if not _path_fits_sun_path(path):
        raise ValueError(
            f"Unix socket path exceeds {MAX_UNIX_SOCKET_PATH} bytes ({len(path.encode('utf-8'))}): {path}"
        )


def validate_socket_parent_dir(sock_path: str) -> None:
    """Verify with ``lstat`` that the socket parent directory is private and user-owned."""
    parent = os.path.dirname(sock_path) or "."
    parent_clean = _strip_trailing_slashes(parent)
    try:
        st = os.lstat(parent_clean)
    except OSError as exc:
        raise PermissionError(f"cannot lstat socket parent directory {parent_clean}: {exc}") from exc
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"socket parent directory is not a real directory: {parent_clean}")
    uid = os.getuid()
    if st.st_uid != uid:
        raise PermissionError(
            f"socket parent directory {parent_clean} is owned by uid {st.st_uid}, expected {uid}"
        )
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077 != 0:
        raise PermissionError(
            f"socket parent directory {parent_clean} has unsafe mode {oct(mode)} (expected 0o700)"
        )


def ensure_socket_parent_dir(sock_path: str) -> None:
    """Create the socket parent directory with mode 0o700 if missing, then validate it."""
    validate_socket_path(sock_path)
    parent = os.path.dirname(sock_path) or "."
    parent_clean = _strip_trailing_slashes(parent)
    if not os.path.lexists(parent_clean):
        old_umask = os.umask(0o077)
        try:
            os.makedirs(parent_clean, mode=0o700, exist_ok=True)
        finally:
            os.umask(old_umask)
    validate_socket_parent_dir(sock_path)


def verify_peer_uid(sock: socket.socket, expected_uid: int | None = None) -> None:
    """Verify on Linux that the connected AF_UNIX peer UID matches ``expected_uid``."""
    if not sys.platform.startswith("linux"):
        return
    so_peercred = getattr(socket, "SO_PEERCRED", None)
    if so_peercred is None:
        raise PermissionError("SO_PEERCRED is unavailable on this platform")
    raw = sock.getsockopt(socket.SOL_SOCKET, so_peercred, UCRED_SIZE)
    if len(raw) < UCRED_SIZE:
        raise PermissionError("incomplete SO_PEERCRED credentials from peer")
    _pid, peer_uid, _gid = struct.unpack(UCRED_FORMAT, raw[:UCRED_SIZE])
    uid = os.getuid() if expected_uid is None else expected_uid
    if peer_uid != uid:
        raise PermissionError(f"peer UID mismatch: expected {uid}, got {peer_uid}")


def _validate_client_socket_target(path: str) -> None:
    """Validate path length, parent directory safety, and socket file ownership before connect."""
    validate_socket_path(path)
    validate_socket_parent_dir(path)
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise PermissionError(f"cannot lstat socket {path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"refusing to connect to symlink socket: {path}")
    uid = os.getuid()
    if st.st_uid != uid:
        raise PermissionError(f"socket {path} is owned by uid {st.st_uid}, expected {uid}")


def socket_path() -> str:
    """Return the configured or default private Unix-socket path for the resident daemon."""
    explicit = os.environ.get(SOCKET_ENV_VAR)
    if explicit:
        return explicit

    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime and _is_private_xdg_runtime_dir(xdg_runtime):
        candidate = os.path.join(_strip_trailing_slashes(xdg_runtime), RUNTIME_SUBDIR, RUNTIME_SOCKET_NAME)
        if _path_fits_sun_path(candidate):
            return candidate

    fallback = os.path.join(_resolve_research_dir(), DAEMON_SUBDIR, DAEMON_SOCKET_NAME)
    if _path_fits_sun_path(fallback):
        return fallback

    cache_fallback = os.path.join(os.path.expanduser("~"), ".cache", RUNTIME_SUBDIR, RUNTIME_SOCKET_NAME)
    if _path_fits_sun_path(cache_fallback):
        return cache_fallback

    raise ValueError(
        f"default Unix socket path exceeds {MAX_UNIX_SOCKET_PATH} bytes: {fallback}"
    )


def _recv_exact(sock: socket.socket, size: int) -> bytes:
    """Read exactly ``size`` bytes from ``sock`` or raise ``EOFError``."""
    data = b""
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise EOFError
        data += chunk
    return data


def try_dispatch(
    payload: dict[str, object],
    timeout: float,
    sock_path: str | None = None,
    stdout_buffer: object | None = None,
    stderr_buffer: object | None = None,
) -> None:
    """Dispatch a request to the resident daemon and exit with its return code.

    Returns silently on missing socket or any non-``SystemExit`` error so the
    caller can fall back to local execution.
    """
    try:
        path = sock_path or socket_path()
        validate_socket_path(path)
        if not os.path.lexists(path):
            return
        _validate_client_socket_target(path)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(path)
            verify_peer_uid(sock)
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            hdr = _recv_exact(sock, HEADER_SIZE)
            rc, out_len, err_len = struct.unpack(HEADER_FORMAT, hdr)
            out_stream = sys.stdout.buffer if stdout_buffer is None else stdout_buffer
            err_stream = sys.stderr.buffer if stderr_buffer is None else stderr_buffer
            for stream, length in ((out_stream, out_len), (err_stream, err_len)):
                rem = length
                while rem > 0:
                    chunk = sock.recv(min(CHUNK_SIZE, rem))
                    if not chunk:
                        break
                    stream.write(chunk)
                    rem -= len(chunk)
                stream.flush()
        finally:
            sock.close()
        raise SystemExit(rc)
    except SystemExit:
        raise
    except Exception:
        return


def send_control(
    ctrl: str,
    timeout: float = 15.0,
    sock_path: str | None = None,
) -> dict[str, object]:
    """Send a control command to the resident daemon and decode its JSON response."""
    try:
        path = sock_path or socket_path()
    except Exception as exc:
        return {"running": False, "socket": sock_path or "", "error": str(exc)}
    try:
        validate_socket_path(path)
    except Exception as exc:
        return {"running": False, "socket": path, "error": str(exc)}
    if not os.path.lexists(path):
        return {"running": False, "socket": path}
    try:
        _validate_client_socket_target(path)
    except Exception as exc:
        return {"running": False, "socket": path, "error": str(exc)}
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(path)
        verify_peer_uid(sock)
        sock.sendall((json.dumps({"mode": "control", "tool": ctrl}) + "\n").encode("utf-8"))
        hdr = _recv_exact(sock, HEADER_SIZE)
        _rc, out_len, _err_len = struct.unpack(HEADER_FORMAT, hdr)
        chunks = []
        rem = out_len
        while rem > 0:
            chunk = sock.recv(min(CHUNK_SIZE, rem))
            if not chunk:
                break
            chunks.append(chunk)
            rem -= len(chunk)
        obj = json.loads(b"".join(chunks).decode("utf-8"))
        return obj.get("data", obj) if isinstance(obj, dict) else obj
    except Exception as exc:
        return {"running": False, "socket": path, "error": str(exc)}
    finally:
        sock.close()
