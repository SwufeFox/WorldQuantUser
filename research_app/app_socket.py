"""Stdlib-only Unix-socket client and framing helpers for the resident research_app daemon.

This module intentionally imports only Python standard library modules so CLI entry
points can dispatch warm requests before loading heavy third-party packages such as
``numpy``, ``polars``, or ``research_app.app``.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import sys

SOCKET_ENV_VAR = "WQ_RESEARCH_APP_SOCK"
DEFAULT_SOCKET_TEMPLATE = "/tmp/wq_research_app_{uid}.sock"
HEADER_FORMAT = "<iII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
CHUNK_SIZE = 65536


def socket_path() -> str:
    """Return the configured or default Unix-socket path for the resident daemon."""
    return os.environ.get(SOCKET_ENV_VAR) or DEFAULT_SOCKET_TEMPLATE.format(uid=os.getuid())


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
    path = sock_path or socket_path()
    if not os.path.exists(path):
        return
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(path)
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
    path = sock_path or socket_path()
    if not os.path.exists(path):
        return {"running": False, "socket": path}
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(path)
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
