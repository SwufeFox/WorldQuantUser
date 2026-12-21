"""Unit and integration tests for research_app.app_socket and CLI daemon dispatch."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import pytest

from research_app import app_socket, gm_suite

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FlushTrackingBuffer(io.BytesIO):
    """BytesIO that records whether flush() was called."""

    def __init__(self) -> None:
        super().__init__()
        self.flush_count = 0

    def flush(self) -> None:
        self.flush_count += 1
        super().flush()


class _UnixMockServer:
    """Minimal AF_UNIX framing server for testing client dispatch and control calls."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self._tmpdir = tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp")
        self.sock_path = os.path.join(self._tmpdir.name, "app.sock")
        self.received: list[dict[str, object]] = []
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(self.sock_path)
        self._srv.listen(16)
        self._srv.settimeout(0.1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _UnixMockServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self._srv.close()
        except OSError:
            pass
        self._tmpdir.cleanup()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.settimeout(5.0)
                chunks = []
                while True:
                    b = conn.recv(app_socket.CHUNK_SIZE)
                    if not b:
                        break
                    chunks.append(b)
                    if b"\n" in b:
                        break
                raw = b"".join(chunks).split(b"\n", 1)[0]
                if not raw:
                    continue
                req = json.loads(raw.decode("utf-8"))
                self.received.append(req)
                resp = self._handler(req, conn)
                if resp is not None:
                    rc, out_b, err_b = resp
                    try:
                        conn.sendall(struct.pack(app_socket.HEADER_FORMAT, rc, len(out_b), len(err_b)))
                        if out_b:
                            conn.sendall(out_b)
                        if err_b:
                            conn.sendall(err_b)
                    except OSError:
                        pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass


def test_socket_path_env_and_default_fallback(monkeypatch):
    monkeypatch.delenv(app_socket.SOCKET_ENV_VAR, raising=False)
    expected = f"/tmp/wq_research_app_{os.getuid()}.sock"
    assert app_socket.socket_path() == expected
    assert gm_suite.default_socket_path() == Path(expected)
    assert isinstance(gm_suite.default_socket_path(), Path)

    monkeypatch.setenv(app_socket.SOCKET_ENV_VAR, "/tmp/custom_wq.sock")
    assert app_socket.socket_path() == "/tmp/custom_wq.sock"
    assert gm_suite.default_socket_path() == Path("/tmp/custom_wq.sock")


def test_try_dispatch_streams_large_stdout_stderr_and_exits():
    big_out = b"O" * (app_socket.CHUNK_SIZE * 2 + 123)
    big_err = b"E" * (app_socket.CHUNK_SIZE + 45)

    def handler(_req, _conn):
        return 7, big_out, big_err

    out_buf = _FlushTrackingBuffer()
    err_buf = _FlushTrackingBuffer()

    with _UnixMockServer(handler) as srv:
        with pytest.raises(SystemExit) as exc_info:
            app_socket.try_dispatch(
                {"mode": "cli", "argv": ["brief"], "cwd": "/tmp"},
                timeout=12.5,
                sock_path=srv.sock_path,
                stdout_buffer=out_buf,
                stderr_buffer=err_buf,
            )

    assert exc_info.value.code == 7
    assert out_buf.getvalue() == big_out
    assert err_buf.getvalue() == big_err
    assert out_buf.flush_count == 1
    assert err_buf.flush_count == 1
    assert srv.received == [{"mode": "cli", "argv": ["brief"], "cwd": "/tmp"}]


def test_try_dispatch_silent_fallback_on_missing_or_broken_socket():
    # Missing socket returns silently
    assert app_socket.try_dispatch({"mode": "cli"}, timeout=5.0, sock_path="/tmp/nonexistent_wq_test.sock") is None

    # Stale regular file (connect fails with ECONNREFUSED/ENOTSOCK) returns silently
    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        fake_sock = os.path.join(tmpdir, "stale.sock")
        Path(fake_sock).write_text("", encoding="utf-8")
        assert app_socket.try_dispatch({"mode": "cli"}, timeout=5.0, sock_path=fake_sock) is None

    # Truncated header (EOFError) returns silently
    def truncated_handler(_req, conn):
        conn.sendall(b"\x00\x01\x02")
        return None

    with _UnixMockServer(truncated_handler) as srv:
        assert app_socket.try_dispatch({"mode": "cli"}, timeout=5.0, sock_path=srv.sock_path) is None

    # Socket timeout returns silently
    def slow_handler(_req, _conn):
        time.sleep(0.3)
        return 0, b"late", b""

    with _UnixMockServer(slow_handler) as srv:
        assert app_socket.try_dispatch({"mode": "cli"}, timeout=0.05, sock_path=srv.sock_path) is None


def test_try_dispatch_passes_exact_timeout_and_closes_socket():
    captured: dict[str, object] = {}

    class FakeSocket:
        def __init__(self, family, kind):
            captured["family"] = family
            captured["kind"] = kind
            self.closed = False
            self._buf = struct.pack(app_socket.HEADER_FORMAT, 0, 2, 0) + b"ok"

        def settimeout(self, timeout):
            captured["timeout"] = timeout

        def connect(self, path):
            captured["path"] = path

        def sendall(self, data):
            captured["sent"] = data

        def recv(self, n):
            chunk, self._buf = self._buf[:n], self._buf[n:]
            return chunk

        def close(self):
            self.closed = True
            captured["closed"] = True

    out_buf = _FlushTrackingBuffer()
    err_buf = _FlushTrackingBuffer()
    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        fake_sock = os.path.join(tmpdir, "app.sock")
        Path(fake_sock).write_text("", encoding="utf-8")
        with patch.object(app_socket.socket, "socket", side_effect=FakeSocket):
            with pytest.raises(SystemExit) as exc_info:
                app_socket.try_dispatch(
                    {"mode": "cli", "argv": ["schema"]},
                    timeout=120.0,
                    sock_path=fake_sock,
                    stdout_buffer=out_buf,
                    stderr_buffer=err_buf,
                )

    assert exc_info.value.code == 0
    assert captured["timeout"] == 120.0
    assert captured["closed"] is True
    assert out_buf.getvalue() == b"ok"


def test_send_control_and_gm_suite_wrapper(monkeypatch):
    # Missing socket
    missing = "/tmp/nonexistent_wq_ctrl_test.sock"
    monkeypatch.setenv(app_socket.SOCKET_ENV_VAR, missing)
    assert gm_suite._send_control("ping") == {"running": False, "socket": missing}

    # Valid wrapped JSON response
    def ok_handler(req, _conn):
        payload = {"ok": True, "command": "app", "data": {"pong": True, "tool": req["tool"]}}
        return 0, (json.dumps(payload) + "\n").encode("utf-8"), b""

    with _UnixMockServer(ok_handler) as srv:
        monkeypatch.setenv(app_socket.SOCKET_ENV_VAR, srv.sock_path)
        assert gm_suite._send_control("ping") == {"pong": True, "tool": "ping"}

    # Socket error returns error dict
    def bad_handler(_req, _conn):
        return 0, b"not-json", b""

    with _UnixMockServer(bad_handler) as srv:
        monkeypatch.setenv(app_socket.SOCKET_ENV_VAR, srv.sock_path)
        res = gm_suite._send_control("status")
        assert res["running"] is False
        assert res["socket"] == srv.sock_path
        assert "error" in res

    # Verify gm_suite._send_control enforces 15.0s timeout
    with patch.object(gm_suite, "send_control", return_value={"running": True}) as mock_ctrl:
        gm_suite._send_control("reload")
    mock_ctrl.assert_called_once_with("reload", timeout=15.0, sock_path=str(gm_suite.default_socket_path()))


def test_cli_scripts_dispatch_skip_lists_and_no_daemon():
    def echo_handler(req, _conn):
        return 0, (json.dumps({"dispatched": True, "req": req}) + "\n").encode("utf-8"), b""

    with _UnixMockServer(echo_handler) as srv:
        env = os.environ.copy()
        env[app_socket.SOCKET_ENV_VAR] = srv.sock_path

        # 1. research_cli.py normal CLI dispatch
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "research_cli.py"), "brief"],
            cwd="/tmp",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        body = json.loads(proc.stdout)
        assert body["dispatched"] is True
        assert body["req"]["mode"] == "cli"
        assert body["req"]["argv"] == ["brief"]

        # 2. research_cli.py control dispatch (app ping)
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "research_cli.py"), "app", "ping"],
            cwd="/tmp",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        body = json.loads(proc.stdout)
        assert body["req"] == {"mode": "control", "tool": "ping"}

        # 3. research_cli.py --no-daemon bypasses socket
        count_before = len(srv.received)
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "research_cli.py"), "--no-daemon", "--version"],
            cwd="/tmp",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert len(srv.received) == count_before

        # 4. research_cli.py skip list (app serve, wave run, daemon, prior build)
        for skipped_argv in (
            ["app", "serve", "--help"],
            ["wave", "run", "--help"],
            ["daemon", "--help"],
            ["prior", "build", "--help"],
        ):
            count_before = len(srv.received)
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "research_cli.py"), *skipped_argv],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert len(srv.received) == count_before, f"expected {skipped_argv} to skip daemon"

        # 5. tools/*.py direct invocation from /tmp dispatches with tool mode
        for script_name, tool_name in (
            ("prior_ranker.py", "prior_ranker"),
            ("rsm_optimizer.py", "rsm_optimizer"),
            ("svd_orth_audit.py", "svd_orth_audit"),
        ):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / script_name), "--help"],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0
            body = json.loads(proc.stdout)
            assert body["dispatched"] is True
            assert body["req"]["mode"] == "tool"
            assert body["req"]["tool"] == tool_name
            assert body["req"]["argv"] == ["--help"]

        # 6. tools/prior_ranker.py skips `build` and `--no-daemon`
        for extra_argv in (["build", "--help"], ["--no-daemon", "--help"]):
            count_before = len(srv.received)
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / "prior_ranker.py"), *extra_argv],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert len(srv.received) == count_before, f"expected prior_ranker {extra_argv} to skip daemon"

        # 7. tools/rsm_optimizer.py and tools/svd_orth_audit.py honor --no-daemon
        for script_name in ("rsm_optimizer.py", "svd_orth_audit.py"):
            count_before = len(srv.received)
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools" / script_name), "--no-daemon", "--help"],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert len(srv.received) == count_before


def test_cli_scripts_have_no_inline_socket_framing_and_keep_exact_timeouts():
    expected_timeouts = {
        REPO_ROOT / "research_cli.py": 120.0,
        REPO_ROOT / "tools" / "prior_ranker.py": 30.0,
        REPO_ROOT / "tools" / "rsm_optimizer.py": 30.0,
        REPO_ROOT / "tools" / "svd_orth_audit.py": 30.0,
    }
    for path, expected_timeout in expected_timeouts.items():
        text = path.read_text(encoding="utf-8")
        assert "AF_UNIX" not in text
        assert "struct.unpack" not in text
        assert "_st.unpack" not in text
        assert "65536" not in text
        assert f"timeout={expected_timeout}" in text

    # Verify app_socket.py only imports stdlib modules from the allowed set
    tree = ast.parse((REPO_ROOT / "research_app" / "app_socket.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "json", "os", "socket", "struct", "sys"}


def test_importing_app_socket_loads_zero_heavy_modules():
    code = (
        "import sys; "
        "import research_app.app_socket; "
        "heavy = [m for m in ('numpy', 'polars', 'research_app.app') if m in sys.modules]; "
        "assert heavy == [], f'unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
