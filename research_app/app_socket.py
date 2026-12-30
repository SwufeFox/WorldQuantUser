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
RUNTIME_SUBDIR = "wq_research_app"
RUNTIME_SOCKET_NAME = "app.sock"
DAEMON_SUBDIR = "daemon"
DAEMON_SOCKET_NAME = "wq_research_app.sock"
MAX_UNIX_SOCKET_PATH = 107
HEADER_FORMAT = "<iII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
UCRED_FORMAT = "iII"
UCRED_SIZE = struct.calcsize(UCRED_FORMAT)
CHUNK_SIZE = 65536
MAX_REQUEST_BYTES = 1024 * 1024

FAST_CLI_COMMANDS = frozenset({
    "gm", "brief", "help", "schema", "labs", "runs", "inspect", "inbox",
    "shelf", "ledger", "daemon", "auth", "catalog", "wave", "book", "alpha",
})

_GLOBAL_VALUE_FLAGS = frozenset({"--research-dir", "--save"})
_GLOBAL_BOOL_FLAGS = frozenset({
    "--compact", "--quiet", "--verbose", "--stream", "--no-daemon",
    "--offline", "--text", "--json", "--drift", "--sync",
})
_SLOW_SUBCOMMANDS = {
    "shelf": frozenset({"sync", "add", "import-vault"}),
    "ledger": frozenset({"sync", "record"}),
}
_ALLOW_SUBCOMMANDS = {
    "daemon": frozenset({"ping", "reload"}),
    "auth": frozenset({"themes", "cache"}),
    "catalog": frozenset({"mine"}),
    "wave": frozenset({"gate", "pack"}),
}


def extract_cmd_pair(argv: list[str]) -> tuple[str, str]:
    """Return ``(command, subcommand)`` skipping known leading global CLI flags."""
    found: list[str] = []
    i = 0
    n = len(argv)
    while i < n and len(found) < 2:
        tok = argv[i]
        if tok == "--":
            i += 1
            while i < n and len(found) < 2:
                found.append(argv[i])
                i += 1
            break
        if tok in _GLOBAL_VALUE_FLAGS:
            i += 2
            continue
        if tok.startswith("--"):
            if "=" in tok or tok in _GLOBAL_BOOL_FLAGS:
                i += 1
                continue
            # Unknown flag without '=' may take a value; stop scanning positional subcommand
            # rather than misclassifying its value as a subcommand.
            if found:
                break
            i += 1
            continue
        found.append(tok)
        i += 1
    cmd = found[0] if found else ""
    sub = found[1] if len(found) > 1 else ""
    return cmd, sub


def extract_research_dir_arg(argv: list[str] | None) -> str | None:
    """Return the last ``--research-dir`` value appearing before ``--``, or ``None``."""
    if not argv:
        return None
    found: str | None = None
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            break
        if tok == "--research-dir":
            if i + 1 < n and argv[i + 1]:
                found = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--research-dir="):
            val = tok.split("=", 1)[1]
            if val:
                found = val
            i += 1
            continue
        if tok == "--save":
            i += 2
            continue
        i += 1
    return found


def strip_no_daemon(argv: list[str]) -> list[str]:
    """Remove ``--no-daemon`` flags appearing before ``--`` without altering later args."""
    out: list[str] = []
    seen_dd = False
    for tok in argv:
        if seen_dd:
            out.append(tok)
            continue
        if tok == "--":
            seen_dd = True
            out.append(tok)
            continue
        if tok == "--no-daemon":
            continue
        out.append(tok)
    return out


def _has_flag_before_dd(argv: list[str], flag: str) -> bool:
    """Return True if *flag* appears in *argv* before POSIX ``--``."""
    for tok in argv:
        if tok == "--":
            return False
        if tok == flag:
            return True
    return False


def _uses_stdin_arg(argv: list[str]) -> bool:
    """Return True when *argv* passes ``-`` as an input stream argument (excluding ``--save -``)."""
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--save":
            i += 2
            continue
        if tok == "-":
            return True
        i += 1
    return False


def is_fast_cli_argv(argv: list[str]) -> bool:
    """Return True when ``argv`` is eligible for warm Unix-socket dispatch."""
    if not argv or _has_flag_before_dd(argv, "--no-daemon") or _uses_stdin_arg(argv):
        return False
    cmd, sub = extract_cmd_pair(argv)
    if not cmd:
        return False
    if cmd == "lint":
        return _has_flag_before_dd(argv, "--offline")
    if cmd not in FAST_CLI_COMMANDS:
        return False
    if _has_flag_before_dd(argv, "--refresh"):
        return False
    allowed = _ALLOW_SUBCOMMANDS.get(cmd)
    if allowed is not None:
        return sub in allowed
    if cmd == "book":
        if sub in {"health", "independence", "marginal"}:
            return True
        if sub == "pyramids":
            return "sync" not in argv
        return False
    if cmd == "alpha":
        if sub in {"near", "resurrect"}:
            return True
        if sub == "preflight":
            return _has_flag_before_dd(argv, "--offline")
        if sub == "crowd-proxy":
            return not _has_flag_before_dd(argv, "--fetch-missing")
        return False
    if cmd == "gm":
        if sub == "prior" and "build" in argv:
            return False
        return not (not sub and "prior" in argv and "build" in argv)
    blocked = _SLOW_SUBCOMMANDS.get(cmd)
    if blocked is not None:
        if sub in blocked:
            return False
        if not sub and any(tok in blocked for tok in argv):
            return False
    if cmd == "brief" and (_has_flag_before_dd(argv, "--drift") or _has_flag_before_dd(argv, "--sync")):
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
    """Lazily delegate workspace directory resolution to ``research_paths.research_dir()``."""
    from research_paths import research_dir

    return research_dir()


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


def socket_path(argv: list[str] | None = None) -> str:
    """Return the configured or default private Unix-socket path for the resident daemon."""
    explicit = os.environ.get(SOCKET_ENV_VAR)
    if explicit:
        return explicit

    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime and _is_private_xdg_runtime_dir(xdg_runtime):
        candidate = os.path.join(_strip_trailing_slashes(xdg_runtime), RUNTIME_SUBDIR, RUNTIME_SOCKET_NAME)
        if _path_fits_sun_path(candidate):
            return candidate

    cli_rdir = extract_research_dir_arg(argv)
    if cli_rdir:
        resolved_rdir = _strip_trailing_slashes(os.path.abspath(os.path.expanduser(cli_rdir)))
        cli_candidate = os.path.join(resolved_rdir, DAEMON_SUBDIR, DAEMON_SOCKET_NAME)
        if _path_fits_sun_path(cli_candidate):
            return cli_candidate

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


def _connect_and_send(
    path: str,
    payload: dict[str, object],
    timeout: float,
) -> tuple[socket.socket, int, int, int]:
    """Validate ``path``, send a JSON payload, and return ``(sock, rc, out_len, err_len)``."""
    _validate_client_socket_target(path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect(path)
        verify_peer_uid(sock)
        send_err: OSError | None = None
        try:
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError) as exc:
            # A saturated WarmAppSocketServer may reject the connection with an
            # immediate busy frame and close before sendall completes; try reading
            # any queued response header before propagating the send error.
            send_err = exc
        try:
            hdr = _recv_exact(sock, HEADER_SIZE)
        except EOFError:
            if send_err is not None:
                raise send_err from None
            raise
        rc, out_len, err_len = struct.unpack(HEADER_FORMAT, hdr)
    except BaseException:
        sock.close()
        raise
    return sock, rc, out_len, err_len


def _read_payload_chunks(sock: socket.socket, length: int, write_chunk) -> None:
    """Read up to ``length`` bytes from ``sock`` in chunks, passing each to ``write_chunk``."""
    rem = length
    while rem > 0:
        chunk = sock.recv(min(CHUNK_SIZE, rem))
        if not chunk:
            break
        write_chunk(chunk)
        rem -= len(chunk)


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
        raw_argv = payload.get("argv")
        argv_hint = [str(x) for x in raw_argv] if isinstance(raw_argv, list) else None
        path = sock_path or socket_path(argv=argv_hint)
        validate_socket_path(path)
        if not os.path.lexists(path):
            return
        sock, rc, out_len, err_len = _connect_and_send(path, payload, timeout)
        try:
            out_stream = sys.stdout.buffer if stdout_buffer is None else stdout_buffer
            err_stream = sys.stderr.buffer if stderr_buffer is None else stderr_buffer
            for stream, length in ((out_stream, out_len), (err_stream, err_len)):
                _read_payload_chunks(sock, length, stream.write)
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
        sock, _rc, out_len, _err_len = _connect_and_send(
            path, {"mode": "control", "tool": ctrl}, timeout
        )
        try:
            chunks: list[bytes] = []
            _read_payload_chunks(sock, out_len, chunks.append)
            obj = json.loads(b"".join(chunks).decode("utf-8"))
            return obj.get("data", obj) if isinstance(obj, dict) else obj
        finally:
            sock.close()
    except Exception as exc:
        return {"running": False, "socket": path, "error": str(exc)}
