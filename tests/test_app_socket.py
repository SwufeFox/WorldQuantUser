"""Unit and integration tests for research_app.app_socket and CLI daemon dispatch."""

from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import shutil
import socket
import stat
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
            except TimeoutError:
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
    # Keep test dir short so <rdir>/daemon/wq_research_app.sock stays within Linux's 107-byte sun_path limit
    # even under pytest-xdist worker tmpdir prefixes.
    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as raw_dir:
        base = Path(raw_dir)
        rdir = base / "r"
        rdir.mkdir(mode=0o700)
        monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(rdir))

        # 1. Valid 0o700 user-owned XDG_RUNTIME_DIR is preferred
        xdg = base / "xdg"
        xdg.mkdir(mode=0o700)
        os.chmod(xdg, 0o700)
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg))
        expected_xdg = str(xdg / "wq_research_app" / "app.sock")
        assert app_socket.socket_path() == expected_xdg
        assert gm_suite.default_socket_path() == Path(expected_xdg)
        assert isinstance(gm_suite.default_socket_path(), Path)

        # 2. Unsafe XDG_RUNTIME_DIR mode (0o755) falls back to <research_dir>/daemon/wq_research_app.sock
        os.chmod(xdg, 0o755)
        expected_fallback = str(rdir / "daemon" / "wq_research_app.sock")
        assert app_socket.socket_path() == expected_fallback
        assert gm_suite.default_socket_path() == Path(expected_fallback)

        # 3. Symlink XDG_RUNTIME_DIR falls back to <research_dir>/daemon/wq_research_app.sock
        os.chmod(xdg, 0o700)
        xdg_link = base / "xdg_link"
        xdg_link.symlink_to(xdg)
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(xdg_link))
        assert app_socket.socket_path() == expected_fallback

        # 4. Unset XDG_RUNTIME_DIR falls back to <research_dir>/daemon/wq_research_app.sock
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        assert app_socket.socket_path() == expected_fallback
        assert not app_socket.socket_path().startswith("/tmp/wq_research_app_")

        # 5. Explicit WQ_RESEARCH_APP_SOCK override is returned
        custom = str(base / "custom_wq.sock")
        monkeypatch.setenv(app_socket.SOCKET_ENV_VAR, custom)
        assert app_socket.socket_path() == custom
        assert gm_suite.default_socket_path() == Path(custom)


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

        def getsockopt(self, level, optname, buflen=0):
            captured["getsockopt"] = (level, optname, buflen)
            return struct.pack(app_socket.UCRED_FORMAT, os.getpid(), os.getuid(), os.getgid())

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

        # 2. research_cli.py control dispatch (daemon ping)
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "research_cli.py"), "daemon", "ping"],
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

        # 4. research_cli.py skip list (daemon _serve/status, wave run, gm prior build, ledger sync, shelf sync)
        for skipped_argv in (
            ["daemon", "_serve", "--help"],
            ["wave", "run", "--help"],
            ["daemon", "status", "--help"],
            ["gm", "prior", "build", "--help"],
            ["ledger", "sync", "--help"],
            ["shelf", "sync", "--help"],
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

        # 4b. Leading global flags and expanded offline commands route through warm daemon
        for fast_argv in (
            ["--research-dir", "/tmp/wq_flag_test", "--compact", "brief"],
            ["ledger", "list", "--limit", "5"],
            ["shelf", "list"],
            ["lint", "rank(close)", "--offline"],
        ):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "research_cli.py"), *fast_argv],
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
            assert body["req"]["argv"] == fast_argv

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

    # Verify app_socket.py top-level imports stay within the allowed stdlib set
    # and only _resolve_research_dir lazily imports research_paths.
    allowed_top_level = {"__future__", "json", "os", "socket", "stat", "struct", "sys"}
    tree = ast.parse((REPO_ROOT / "research_app" / "app_socket.py").read_text(encoding="utf-8"))
    top_level_imported: set[str] = set()
    lazy_imports_by_func: dict[str, set[str]] = {}

    def _collect_imports(node: ast.AST, target: set[str]) -> None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                for alias in sub.names:
                    target.add(alias.name.split(".")[0])
            elif isinstance(sub, ast.ImportFrom) and sub.module:
                target.add(sub.module.split(".")[0])

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_imports: set[str] = set()
            _collect_imports(node, fn_imports)
            if fn_imports:
                lazy_imports_by_func[node.name] = fn_imports
        else:
            _collect_imports(node, top_level_imported)

    assert top_level_imported <= allowed_top_level
    assert lazy_imports_by_func == {"_resolve_research_dir": {"research_paths"}}


def test_importing_app_socket_loads_zero_heavy_modules():
    code = (
        "import sys; "
        "import research_app.app_socket; "
        "heavy = [m for m in ('numpy', 'polars', 'research_paths', 'research_app.app') if m in sys.modules]; "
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


def test_research_paths_top_level_imports_are_stdlib_only():
    tree = ast.parse((REPO_ROOT / "research_paths.py").read_text(encoding="utf-8"))
    top_level_imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                for alias in sub.names:
                    top_level_imported.add(alias.name.split(".")[0])
            elif isinstance(sub, ast.ImportFrom) and sub.module:
                top_level_imported.add(sub.module.split(".")[0])
    assert top_level_imported <= (sys.stdlib_module_names | {"__future__"})


def test_partial_eof_flushes_streams_and_closes_socket():
    closed = {"dispatch": False, "connect_err": False}

    class PartialEofSocket:
        def __init__(self, _family, _kind):
            # Header claims 10 stdout bytes and 5 stderr bytes, but peer only sends 4 bytes before EOF.
            self._buf = struct.pack(app_socket.HEADER_FORMAT, 3, 10, 5) + b"part"

        def settimeout(self, _timeout):
            pass

        def connect(self, _path):
            pass

        def getsockopt(self, _level, _optname, _buflen=0):
            return struct.pack(app_socket.UCRED_FORMAT, os.getpid(), os.getuid(), os.getgid())

        def sendall(self, _data):
            pass

        def recv(self, n):
            chunk, self._buf = self._buf[:n], self._buf[n:]
            return chunk

        def close(self):
            closed["dispatch"] = True

    class FailingSendSocket(PartialEofSocket):
        def __init__(self, _family, _kind):
            super().__init__(_family, _kind)
            # Peer disconnected without queuing any response frame.
            self._buf = b""

        def sendall(self, _data):
            raise BrokenPipeError("peer disconnected")

        def close(self):
            closed["connect_err"] = True

    busy_msg = b"app server busy: max pending requests reached\n"

    class BusyBeforeSendSocket(PartialEofSocket):
        def __init__(self, _family, _kind):
            super().__init__(_family, _kind)
            self._buf = struct.pack(app_socket.HEADER_FORMAT, 1, 0, len(busy_msg)) + busy_msg

        def sendall(self, _data):
            raise BrokenPipeError("server already replied busy and closed")

        def close(self):
            closed["busy_close"] = True

    out_buf = _FlushTrackingBuffer()
    err_buf = _FlushTrackingBuffer()
    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        fake_sock = os.path.join(tmpdir, "app.sock")
        Path(fake_sock).write_text("", encoding="utf-8")

        with patch.object(app_socket.socket, "socket", side_effect=PartialEofSocket):
            with pytest.raises(SystemExit) as exc_info:
                app_socket.try_dispatch(
                    {"mode": "cli"},
                    timeout=5.0,
                    sock_path=fake_sock,
                    stdout_buffer=out_buf,
                    stderr_buffer=err_buf,
                )

        assert exc_info.value.code == 3
        assert out_buf.getvalue() == b"part"
        assert err_buf.getvalue() == b""
        assert out_buf.flush_count == 1
        assert err_buf.flush_count == 1
        assert closed["dispatch"] is True

        with patch.object(app_socket.socket, "socket", side_effect=FailingSendSocket):
            with pytest.raises(BrokenPipeError, match="peer disconnected"):
                app_socket._connect_and_send(fake_sock, {"mode": "cli"}, timeout=5.0)
        assert closed["connect_err"] is True

        # When the peer wrote a busy response frame before closing, EPIPE must still read that frame.
        busy_out = _FlushTrackingBuffer()
        busy_err = _FlushTrackingBuffer()
        with patch.object(app_socket.socket, "socket", side_effect=BusyBeforeSendSocket):
            with pytest.raises(SystemExit) as busy_exc:
                app_socket.try_dispatch(
                    {"mode": "cli"},
                    timeout=5.0,
                    sock_path=fake_sock,
                    stdout_buffer=busy_out,
                    stderr_buffer=busy_err,
                )
        assert busy_exc.value.code == 1
        assert busy_out.getvalue() == b""
        assert busy_err.getvalue() == busy_msg
        assert closed.get("busy_close") is True


def test_parent_dir_validation_rejects_tmp_unsafe_mode_symlink_and_wrong_uid():
    # World-writable /tmp is always rejected
    with pytest.raises(PermissionError):
        app_socket.validate_socket_parent_dir("/tmp/wq_research_app_test.sock")

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        # Mode 0o700 owned by current user succeeds
        os.chmod(tmpdir, 0o700)
        app_socket.validate_socket_parent_dir(os.path.join(tmpdir, "app.sock"))

        # Group-readable (0o750) or world-writable (0o777) fails closed
        os.chmod(tmpdir, 0o750)
        with pytest.raises(PermissionError, match="unsafe mode"):
            app_socket.validate_socket_parent_dir(os.path.join(tmpdir, "app.sock"))

        # Symlink parent fails closed
        os.chmod(tmpdir, 0o700)
        link_parent = tmpdir + "_link"
        os.symlink(tmpdir, link_parent)
        try:
            with pytest.raises(PermissionError, match="not a real directory"):
                app_socket.validate_socket_parent_dir(os.path.join(link_parent, "app.sock"))
        finally:
            os.unlink(link_parent)

        # Wrong UID fails closed
        fake_st = os.stat_result((stat.S_IFDIR | 0o700, 0, 0, 1, os.getuid() + 1, os.getgid(), 0, 0, 0, 0))
        with patch.object(app_socket.os, "lstat", return_value=fake_st):
            with pytest.raises(PermissionError, match="owned by uid"):
                app_socket.validate_socket_parent_dir(os.path.join(tmpdir, "app.sock"))

    # Overlong sun_path (> 107 bytes) fails validation
    with pytest.raises(ValueError, match="exceeds 107 bytes"):
        app_socket.validate_socket_path("/" + "a" * 107)


def test_try_dispatch_and_send_control_reject_unsafe_dir_and_peer_uid_mismatch(monkeypatch):
    def marker_handler(_req, _conn):
        return 0, b'{"ok":true,"data":{"marker":"should-not-connect"}}\n', b""

    with _UnixMockServer(marker_handler) as srv:
        # 1. Unsafe parent directory (0o755) blocks both try_dispatch and send_control
        os.chmod(srv._tmpdir.name, 0o755)
        try:
            assert app_socket.try_dispatch({"mode": "cli"}, timeout=5.0, sock_path=srv.sock_path) is None
            res = app_socket.send_control("ping", timeout=5.0, sock_path=srv.sock_path)
            assert res["running"] is False
            assert "unsafe mode" in str(res.get("error", ""))
            assert srv.received == []
        finally:
            os.chmod(srv._tmpdir.name, 0o700)

        # 2. SO_PEERCRED UID mismatch closes connection before sending payload
        wrong_ucred = struct.pack(app_socket.UCRED_FORMAT, os.getpid(), os.getuid() + 1, os.getgid())
        orig_socket = socket.socket

        class _WrongPeerSocket:
            def __init__(self, *args, **kwargs):
                self._sock = orig_socket(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._sock, name)

            def getsockopt(self, level, optname, buflen=0):
                if level == socket.SOL_SOCKET and optname == getattr(socket, "SO_PEERCRED", -1):
                    return wrong_ucred
                return self._sock.getsockopt(level, optname, buflen)

        def _make_socket(*args, **kwargs):
            if "fileno" in kwargs:
                return orig_socket(*args, **kwargs)
            return _WrongPeerSocket(*args, **kwargs)

        with patch.object(app_socket.socket, "socket", side_effect=_make_socket):
            assert app_socket.try_dispatch({"mode": "cli"}, timeout=5.0, sock_path=srv.sock_path) is None
            res = app_socket.send_control("ping", timeout=5.0, sock_path=srv.sock_path)
            assert res["running"] is False
            assert "peer UID mismatch" in str(res.get("error", ""))
            assert srv.received == []


def test_cmd_app_serve_umask_unlink_failure_and_peercred(monkeypatch):
    from research_app.runtime import CliError

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        # 1. Refuses unsafe WQ_RESEARCH_APP_SOCK in /tmp
        monkeypatch.setenv(app_socket.SOCKET_ENV_VAR, f"/tmp/wq_bad_{os.getpid()}.sock")
        with pytest.raises(CliError, match="unsafe or invalid Unix socket path"):
            gm_suite.cmd_app_serve(None)

        # 2. Fails cleanly when unlink raises OSError (instead of swallowing it)
        sock_file = Path(tmpdir) / "app.sock"
        sock_file.write_text("stale", encoding="utf-8")
        monkeypatch.setenv(app_socket.SOCKET_ENV_VAR, str(sock_file))
        with patch.object(Path, "unlink", side_effect=PermissionError("cannot unlink")):
            with pytest.raises(CliError, match="failed to remove existing socket"):
                gm_suite.cmd_app_serve(None)

        # 3. Sets umask(0o077) around bind(), restores umask, sets 0o600, and rejects mismatched SO_PEERCRED
        sock_file.unlink()
        served_sock = Path(tmpdir) / "sub" / "app.sock"
        monkeypatch.setenv(app_socket.SOCKET_ENV_VAR, str(served_sock))
        initial_umask = os.umask(0o022)
        os.umask(initial_umask)

        observed_umasks: list[int] = []
        orig_umask = os.umask

        def _spy_umask(mask: int) -> int:
            observed_umasks.append(mask)
            return orig_umask(mask)

        captured_stop: dict[str, object] = {}

        def _capture_signal(sig, handler):
            if sig == gm_suite.signal.SIGTERM:
                captured_stop["handler"] = handler

        real_verify = gm_suite.verify_peer_uid
        reject_first = {"rejected": False}

        def _verify_once_fail(conn):
            if not reject_first["rejected"]:
                reject_first["rejected"] = True
                raise PermissionError("simulated foreign peer UID")
            return real_verify(conn)

        def _run_server():
            with (
                patch.object(gm_suite, "_warm_all", return_value={"warm_ms": 0.1}),
                patch.object(gm_suite.signal, "signal", side_effect=_capture_signal),
                patch.object(gm_suite.os, "umask", side_effect=_spy_umask),
                patch.object(gm_suite, "verify_peer_uid", side_effect=_verify_once_fail),
            ):
                gm_suite.cmd_app_serve(None)

        t = threading.Thread(target=_run_server, daemon=True)
        t.start()
        try:
            deadline = time.time() + 5.0
            while not served_sock.exists() and time.time() < deadline:
                time.sleep(0.02)
            assert served_sock.exists(), "server did not create private socket"
            assert stat.S_IMODE(os.lstat(served_sock.parent).st_mode) == 0o700
            assert stat.S_IMODE(os.lstat(served_sock).st_mode) == 0o600
            assert 0o077 in observed_umasks

            # First connection is rejected by SO_PEERCRED -> server closes without replying
            res_rejected = app_socket.send_control("ping", timeout=3.0, sock_path=str(served_sock))
            assert res_rejected["running"] is False

            # Second connection passes SO_PEERCRED -> ping succeeds
            res_ok = app_socket.send_control("ping", timeout=3.0, sock_path=str(served_sock))
            assert res_ok == {"pong": True}
        finally:
            stop_fn = captured_stop.get("handler")
            if callable(stop_fn):
                stop_fn(gm_suite.signal.SIGTERM, None)
            t.join(timeout=3.0)
            cur_umask = orig_umask(0o022)
            orig_umask(cur_umask)
            assert cur_umask == initial_umask


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not available")
def test_c_client_private_socket_and_rejects_unsafe_paths():
    with tempfile.TemporaryDirectory(prefix="wqc_", dir="/tmp") as tmpdir:
        bin_path = os.path.join(tmpdir, "wq")
        compile_proc = subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-o", bin_path, str(REPO_ROOT / "research_app" / "wq_client.c")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_proc.returncode == 0, compile_proc.stderr

        def ping_handler(_req, _conn):
            return 0, b'{"ok":true,"data":{"pong":true}}\n', b""

        with _UnixMockServer(ping_handler) as srv:
            # 1. Valid private 0o700 socket succeeds
            env = os.environ.copy()
            env[app_socket.SOCKET_ENV_VAR] = srv.sock_path
            proc = subprocess.run([bin_path, "daemon", "ping"], env=env, capture_output=True, text=True, check=False)
            assert proc.returncode == 0, proc.stderr
            assert json.loads(proc.stdout)["data"]["pong"] is True

            # 2. Unsafe parent directory (0o755) is refused
            os.chmod(srv._tmpdir.name, 0o755)
            try:
                proc = subprocess.run([bin_path, "daemon", "ping"], env=env, capture_output=True, text=True, check=False)
                assert proc.returncode != 0
                assert "unsafe socket parent directory" in proc.stderr
            finally:
                os.chmod(srv._tmpdir.name, 0o700)

            # 3. Overlong WQ_RESEARCH_APP_SOCK (> 107 bytes) is refused cleanly
            env[app_socket.SOCKET_ENV_VAR] = "/" + "a" * 108
            proc = subprocess.run([bin_path, "daemon", "ping"], env=env, capture_output=True, text=True, check=False)
            assert proc.returncode != 0
            assert "exceeds 107 bytes" in proc.stderr

            # 4. Ignores /tmp/wq_research_app_<uid>.sock decoy when WQ_RESEARCH_APP_SOCK is unset
            decoy_path = f"/tmp/wq_research_app_{os.getuid()}.sock"
            if not os.path.exists(decoy_path):
                decoy_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    decoy_srv.bind(decoy_path)
                    os.chmod(decoy_path, 0o666)
                    decoy_srv.listen(4)
                    env_clean = os.environ.copy()
                    env_clean.pop(app_socket.SOCKET_ENV_VAR, None)
                    env_clean.pop("XDG_RUNTIME_DIR", None)
                    env_clean["BRAIN_RESEARCH_DIR"] = os.path.join(tmpdir, "research")
                    proc = subprocess.run([bin_path, "daemon", "ping"], env=env_clean, capture_output=True, text=True, check=False)
                    assert proc.returncode != 0
                    assert decoy_path not in proc.stderr
                finally:
                    decoy_srv.close()
                    try:
                        os.unlink(decoy_path)
                    except OSError:
                        pass


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not available")
def test_c_client_direct_cli_rejects_cwd_fallback_and_untrusted_paths():
    with tempfile.TemporaryDirectory(prefix="wqc_cli_", dir="/tmp") as tmpdir:
        bin_dir = os.path.join(tmpdir, "isolated_bin")
        untrusted_cwd = os.path.join(tmpdir, "untrusted_cwd")
        trusted_dir = os.path.join(tmpdir, "trusted_repo")
        os.makedirs(bin_dir)
        os.makedirs(untrusted_cwd)
        os.makedirs(trusted_dir)

        bin_path = os.path.join(bin_dir, "wq")
        compile_proc = subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-o", bin_path, str(REPO_ROOT / "research_app" / "wq_client.c")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_proc.returncode == 0, compile_proc.stderr

        marker_cli = os.path.join(untrusted_cwd, "research_cli.py")
        with open(marker_cli, "w", encoding="utf-8") as fh:
            fh.write('print("CWD_HIJACK_MARKER")\n')

        trusted_cli = os.path.join(trusted_dir, "research_cli.py")
        with open(trusted_cli, "w", encoding="utf-8") as fh:
            fh.write('import sys; print("TRUSTED_CLI_OK:" + ",".join(sys.argv[1:]))\n')

        env_clean = os.environ.copy()
        env_clean.pop("WQ_RESEARCH_CLI", None)

        # 1. With WQ_RESEARCH_CLI unset and binary outside repo, CWD research_cli.py must NOT execute
        proc = subprocess.run(
            [bin_path, "--no-daemon", "help"],
            cwd=untrusted_cwd,
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2
        assert "CWD_HIJACK_MARKER" not in proc.stdout
        assert "CWD_HIJACK_MARKER" not in proc.stderr
        assert "bypasses warm socket" in proc.stderr
        assert "WQ_RESEARCH_CLI" in proc.stderr

        # 2. Relative WQ_RESEARCH_CLI is rejected
        env_rel = env_clean.copy()
        env_rel["WQ_RESEARCH_CLI"] = "research_cli.py"
        proc_rel = subprocess.run(
            [bin_path, "--no-daemon", "help"],
            cwd=untrusted_cwd,
            env=env_rel,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_rel.returncode == 2
        assert "CWD_HIJACK_MARKER" not in proc_rel.stdout
        assert "WQ_RESEARCH_CLI" in proc_rel.stderr

        # 3. Non-regular file (directory) in WQ_RESEARCH_CLI is rejected
        env_dir = env_clean.copy()
        env_dir["WQ_RESEARCH_CLI"] = trusted_dir
        proc_dir = subprocess.run(
            [bin_path, "--no-daemon", "help"],
            cwd=untrusted_cwd,
            env=env_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_dir.returncode == 2
        assert "WQ_RESEARCH_CLI" in proc_dir.stderr

        # 4. Absolute regular file in WQ_RESEARCH_CLI executes cleanly
        env_abs = env_clean.copy()
        env_abs["WQ_RESEARCH_CLI"] = trusted_cli
        proc_abs = subprocess.run(
            [bin_path, "--no-daemon", "help"],
            cwd=untrusted_cwd,
            env=env_abs,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_abs.returncode == 0, proc_abs.stderr
        assert proc_abs.stdout.strip() == "TRUSTED_CLI_OK:help"

        # 5. In-repo layout (<repo>/bin/wq -> <repo>/research_cli.py) resolves without WQ_RESEARCH_CLI
        repo_bin_dir = os.path.join(trusted_dir, "bin")
        os.makedirs(repo_bin_dir)
        repo_bin_path = os.path.join(repo_bin_dir, "wq")
        shutil.copy2(bin_path, repo_bin_path)
        proc_repo = subprocess.run(
            [repo_bin_path, "--no-daemon", "help"],
            cwd=untrusted_cwd,
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_repo.returncode == 0, proc_repo.stderr
        assert proc_repo.stdout.strip() == "TRUSTED_CLI_OK:help"

        # 6. Optional compile-time default (-DWQ_DEFAULT_RESEARCH_CLI) works for external installs
        default_bin_path = os.path.join(bin_dir, "wq_default")
        compile_default = subprocess.run(
            [
                "gcc",
                "-O2",
                "-Wall",
                "-Wextra",
                f'-DWQ_DEFAULT_RESEARCH_CLI="{trusted_cli}"',
                "-o",
                default_bin_path,
                str(REPO_ROOT / "research_app" / "wq_client.c"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_default.returncode == 0, compile_default.stderr
        proc_default = subprocess.run(
            [default_bin_path, "--no-daemon", "help"],
            cwd=untrusted_cwd,
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_default.returncode == 0, proc_default.stderr
        assert proc_default.stdout.strip() == "TRUSTED_CLI_OK:help"


def test_warm_all_preloads_compute_and_cli_modules(monkeypatch, tmp_path):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    info = gm_suite._warm_all()
    assert info["modules_warmed"] >= len(gm_suite._WARM_CORE_MODULES) + len(gm_suite._WARM_APP_MODULES)
    for mod in ("numpy", "polars", "pnl_panel", "research_app.ledger", "research_app.alphas"):
        assert mod in sys.modules


def _send_raw_socket_request(sock_path: str, payload: dict[str, object], timeout: float = 10.0) -> tuple[int, bytes, bytes]:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(sock_path)
        send_err: OSError | None = None
        try:
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError) as exc:
            send_err = exc
        try:
            hdr = app_socket._recv_exact(sock, app_socket.HEADER_SIZE)
        except EOFError:
            if send_err is not None:
                raise send_err from None
            raise
        rc, out_len, err_len = struct.unpack(app_socket.HEADER_FORMAT, hdr)
        out_chunks: list[bytes] = []
        err_chunks: list[bytes] = []
        app_socket._read_payload_chunks(sock, out_len, out_chunks.append)
        app_socket._read_payload_chunks(sock, err_len, err_chunks.append)
        return rc, b"".join(out_chunks), b"".join(err_chunks)
    finally:
        sock.close()


def _start_test_warm_server(
    sock_path: str,
    *,
    max_workers: int = 4,
    max_pending: int | None = None,
) -> tuple[gm_suite.WarmAppSocketServer, threading.Thread]:
    srv = gm_suite.WarmAppSocketServer(
        sock_path=sock_path,
        max_workers=max_workers,
        max_pending=max_pending,
        read_timeout=5.0,
    )
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        snap = srv.status_snapshot()
        if snap.get("running"):
            return srv, thread
        assert snap.get("state") != "error", f"warm server failed to start: {snap}"
        time.sleep(0.01)
    srv.stop()
    thread.join(timeout=5.0)
    raise AssertionError("warm server did not become ready in time")


def test_fast_cli_allowlist_and_extract_cmd_pair_prevent_slow_bypass():
    assert app_socket.extract_cmd_pair(["--research-dir", "/tmp/w", "brief"]) == ("brief", "")
    assert app_socket.extract_cmd_pair(["--compact", "daemon", "reload"]) == ("daemon", "reload")
    assert app_socket.is_fast_cli_argv(["brief"]) is True
    assert app_socket.is_fast_cli_argv(["ledger", "fmt", "spec.json"]) is True
    assert app_socket.is_fast_cli_argv(["--compact", "daemon", "reload"]) is True
    assert app_socket.is_fast_cli_argv(["lint", "--offline", "rank(close)"]) is True
    assert app_socket.is_fast_cli_argv(["lint", "rank(close)"]) is False
    assert app_socket.is_fast_cli_argv(["brief", "--drift"]) is False
    assert app_socket.is_fast_cli_argv(["brief", "--sync"]) is False
    assert app_socket.is_fast_cli_argv(["--no-daemon", "brief"]) is False
    # Slow subcommands must never slip onto the warm socket even behind arbitrary flags.
    assert app_socket.is_fast_cli_argv(["ledger", "--registry", "foo.jsonl", "sync"]) is False
    assert app_socket.is_fast_cli_argv(["ledger", "--registry", "foo.jsonl", "record"]) is False
    assert app_socket.is_fast_cli_argv(["shelf", "--buffer", "b.jsonl", "sync"]) is False
    assert app_socket.is_fast_cli_argv(["daemon", "--compact", "_serve"]) is False
    assert app_socket.is_fast_cli_argv(["gm", "prior", "--research-dir", "ws", "build"]) is False
    assert app_socket.is_fast_cli_argv(["book", "pyramids", "status"]) is True
    assert app_socket.is_fast_cli_argv(["book", "pyramids", "sync"]) is False
    assert app_socket.is_fast_cli_argv(["book", "pyramids", "status", "--refresh"]) is False
    assert app_socket.is_fast_cli_argv(["book", "osmosis", "status"]) is False
    assert app_socket.is_fast_cli_argv(["alpha", "preflight", "A1", "--offline"]) is True
    assert app_socket.is_fast_cli_argv(["alpha", "preflight", "A1"]) is False
    assert app_socket.is_fast_cli_argv(["wave", "gate", "spec.json"]) is True
    assert app_socket.is_fast_cli_argv(["wave", "run", "spec.json"]) is False
    assert app_socket.is_fast_cli_argv(["auth", "themes"]) is True
    assert app_socket.is_fast_cli_argv(["auth", "sync"]) is False


def test_warm_socket_parallel_execution_and_lock_free_ping_deterministic(monkeypatch):
    """Two slow requests genuinely overlap in cli_pool while ping/status stay unblocked on io_pool."""
    from concurrent.futures import ThreadPoolExecutor

    both_running = threading.Barrier(2, timeout=5.0)
    release_slow = threading.Event()
    active_count = 0
    max_active = 0
    count_lock = threading.Lock()

    def _fake_slow_tool(argv):
        nonlocal active_count, max_active
        with count_lock:
            active_count += 1
            max_active = max(max_active, active_count)
        try:
            both_running.wait()
            assert release_slow.wait(timeout=5.0)
            print(json.dumps({"tag": argv[0]}))
            return 0
        finally:
            with count_lock:
                active_count -= 1

    monkeypatch.setattr(gm_suite, "_warm_all", lambda **_kw: {"modules_warmed": 1, "warm_ms": 0.1})
    monkeypatch.setattr(
        gm_suite,
        "_tool_dispatch_map",
        lambda: {"prior_ranker": _fake_slow_tool, "prior": _fake_slow_tool},
    )

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        os.chmod(tmpdir, 0o700)
        sock_path = os.path.join(tmpdir, "app.sock")
        srv, thread = _start_test_warm_server(sock_path, max_workers=2)
        try:
            with ThreadPoolExecutor(max_workers=4) as client_pool:
                f1 = client_pool.submit(
                    _send_raw_socket_request,
                    sock_path,
                    {"mode": "tool", "tool": "prior_ranker", "argv": ["w1"]},
                )
                f2 = client_pool.submit(
                    _send_raw_socket_request,
                    sock_path,
                    {"mode": "tool", "tool": "prior_ranker", "argv": ["w2"]},
                )
                # Wait until both workers are definitely inside _fake_slow_tool simultaneously.
                deadline = time.monotonic() + 5.0
                while max_active < 2 and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert max_active == 2

                # While cli_pool (max_workers=2) is 100% saturated, ping & status must succeed immediately.
                ping = app_socket.send_control("ping", timeout=2.0, sock_path=sock_path)
                status = app_socket.send_control("status", timeout=2.0, sock_path=sock_path)
                assert ping == {"pong": True}
                assert status.get("running") is True

                release_slow.set()
                rc1, out1, err1 = f1.result(timeout=5.0)
                rc2, out2, err2 = f2.result(timeout=5.0)
                assert rc1 == 0 and err1 == b"" and json.loads(out1) == {"tag": "w1"}
                assert rc2 == 0 and err2 == b"" and json.loads(out2) == {"tag": "w2"}
        finally:
            srv.stop()
            thread.join(timeout=5.0)


def test_warm_socket_cli_app_reload_does_not_deadlock_and_preserves_compact_flag(monkeypatch):
    """CLI-mode `daemon reload` / `daemon ping` must execute in-process without RWLock self-deadlock."""
    warm_calls = 0

    def _fake_warm(**_kw):
        nonlocal warm_calls
        warm_calls += 1
        return {"modules_warmed": 2, "warm_ms": 0.2, "call": warm_calls}

    class _DummyTool:
        @staticmethod
        def clear_memory_caches():
            pass

        @staticmethod
        def main(_argv):
            return 0

    monkeypatch.setattr(gm_suite, "_warm_all", _fake_warm)
    monkeypatch.setattr(gm_suite, "_import_tools", lambda: (_DummyTool, _DummyTool, _DummyTool))

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        os.chmod(tmpdir, 0o700)
        sock_path = os.path.join(tmpdir, "app.sock")
        srv, thread = _start_test_warm_server(sock_path, max_workers=2)
        try:
            rc, out_b, err_b = _send_raw_socket_request(
                sock_path,
                {"mode": "cli", "argv": ["--compact", "daemon", "reload"], "cwd": tmpdir},
                timeout=3.0,
            )
            assert rc == 0, err_b.decode("utf-8", errors="replace")
            assert err_b == b""
            out_text = out_b.decode("utf-8").strip()
            assert "\n" not in out_text  # --compact honoured
            doc = json.loads(out_text)
            assert doc["ok"] is True
            assert doc["command"] == "daemon"
            assert doc["data"]["reloaded"] is True
            assert warm_calls == 2

            rc_st, out_st, err_st = _send_raw_socket_request(
                sock_path,
                {"mode": "cli", "argv": ["--compact", "daemon", "ping"], "cwd": tmpdir},
                timeout=3.0,
            )
            assert rc_st == 0 and err_st == b""
            st_doc = json.loads(out_st.decode("utf-8"))
            assert st_doc["ok"] is True and st_doc["data"]["pong"] is True
        finally:
            srv.stop()
            thread.join(timeout=5.0)


def test_warm_socket_concurrent_real_cli_relative_paths_and_research_dirs(monkeypatch, tmp_path):
    """Real concurrent CLI handlers resolve relative paths & --research-dir per request without mutating globals."""
    from concurrent.futures import ThreadPoolExecutor
    from research_app import runtime as cli_runtime

    monkeypatch.setattr(gm_suite, "_warm_all", lambda **_kw: {"modules_warmed": 1, "warm_ms": 0.1})

    cwd_a = tmp_path / "client_a"
    cwd_b = tmp_path / "client_b"
    (cwd_a / "rel_ws").mkdir(parents=True)
    (cwd_b / "rel_ws").mkdir(parents=True)

    # Distinct batch JSONs with identical relative filename `batch.json` in each client CWD.
    for client_dir, alpha_id, sharpe in ((cwd_a, "ALPHA_A", 2.1), (cwd_b, "ALPHA_B", 1.7)):
        (client_dir / "batch.json").write_text(
            json.dumps({
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
                "rows": [{
                    "label": alpha_id,
                    "alpha_id": alpha_id,
                    "status": "COMPLETE",
                    "train_sharpe": sharpe,
                    "train_fitness": 1.2,
                    "train_turnover": 0.12,
                }],
            }),
            encoding="utf-8",
        )
        (client_dir / "draft.json").write_text(
            json.dumps({
                "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
                "arms": [{"label": alpha_id, "expression": "rank(close)"}],
            }),
            encoding="utf-8",
        )

    orig_cwd = os.getcwd()
    orig_env = os.environ.get("BRAIN_RESEARCH_DIR")
    orig_quiet = cli_runtime._QUIET

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        os.chmod(tmpdir, 0o700)
        sock_path = os.path.join(tmpdir, "app.sock")
        srv, thread = _start_test_warm_server(sock_path, max_workers=4)
        try:
            requests_spec = [
                ("cmp_a", cwd_a, ["--research-dir", "rel_ws", "--save", "out_cmp.json", "ledger", "compare", "batch.json"]),
                ("cmp_b", cwd_b, ["--research-dir", "rel_ws", "--save", "out_cmp.json", "ledger", "compare", "batch.json"]),
                ("fmt_a", cwd_a, ["--research-dir", "rel_ws", "ledger", "fmt", "draft.json"]),
                ("fmt_b", cwd_b, ["--research-dir", "rel_ws", "ledger", "fmt", "draft.json"]),
                ("inbox_a", cwd_a, ["--research-dir", "rel_ws", "--quiet", "inbox"]),
                ("inbox_b", cwd_b, ["--research-dir", "rel_ws", "inbox"]),
            ]
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [
                    (
                        tag,
                        pool.submit(
                            _send_raw_socket_request,
                            sock_path,
                            {"mode": "cli", "argv": argv, "cwd": str(cdir)},
                        ),
                    )
                    for tag, cdir, argv in requests_spec
                ]
                results = {tag: fut.result(timeout=10.0) for tag, fut in futs}

            for tag, (rc, out_b, err_b) in results.items():
                assert rc == 0, f"{tag} failed: {err_b.decode('utf-8', errors='replace')}"
                doc = json.loads(out_b.decode("utf-8"))
                assert doc["ok"] is True, (tag, doc)

            cmp_a = json.loads(results["cmp_a"][1].decode("utf-8"))["data"]
            cmp_b = json.loads(results["cmp_b"][1].decode("utf-8"))["data"]
            assert [r["alpha_id"] for r in cmp_a["rows"]] == ["ALPHA_A"]
            assert [r["alpha_id"] for r in cmp_b["rows"]] == ["ALPHA_B"]
            assert (cwd_a / "out_cmp.json").is_file()
            assert (cwd_b / "out_cmp.json").is_file()
            assert json.loads((cwd_a / "out_cmp.json").read_text())["data"]["rows"][0]["alpha_id"] == "ALPHA_A"
            assert json.loads((cwd_b / "out_cmp.json").read_text())["data"]["rows"][0]["alpha_id"] == "ALPHA_B"

            fmt_a = json.loads(results["fmt_a"][1].decode("utf-8"))["data"]
            fmt_b = json.loads(results["fmt_b"][1].decode("utf-8"))["data"]
            assert fmt_a["path"] == str(cwd_a / "draft.json")
            assert fmt_b["path"] == str(cwd_b / "draft.json")
            assert fmt_a["formatted"]["arms"][0]["label"] == "ALPHA_A"
            assert fmt_b["formatted"]["arms"][0]["label"] == "ALPHA_B"

            # Verify zero global process mutations occurred.
            assert os.getcwd() == orig_cwd
            assert os.environ.get("BRAIN_RESEARCH_DIR") == orig_env
            assert cli_runtime._QUIET == orig_quiet
        finally:
            srv.stop()
            thread.join(timeout=5.0)


def test_warm_socket_backpressure_and_shutdown_closes_queued_sockets(monkeypatch):
    """When max_pending is saturated, new callers get a fast busy frame; shutdown closes queued FDs."""
    from concurrent.futures import ThreadPoolExecutor

    started = threading.Event()
    release = threading.Event()

    def _blocking_tool(_argv):
        started.set()
        release.wait(timeout=5.0)
        print('{"done":true}')
        return 0

    monkeypatch.setattr(gm_suite, "_warm_all", lambda **_kw: {"modules_warmed": 1, "warm_ms": 0.1})
    monkeypatch.setattr(
        gm_suite,
        "_tool_dispatch_map",
        lambda: {"prior_ranker": _blocking_tool, "prior": _blocking_tool},
    )

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        os.chmod(tmpdir, 0o700)
        sock_path = os.path.join(tmpdir, "app.sock")
        srv, thread = _start_test_warm_server(sock_path, max_workers=1, max_pending=2)
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                # Slot 1: occupies the single cli_pool worker.
                f1 = pool.submit(
                    _send_raw_socket_request,
                    sock_path,
                    {"mode": "tool", "tool": "prior_ranker", "argv": ["1"]},
                )
                assert started.wait(timeout=5.0)

                # Slot 2: fills the remaining pending semaphore slot (queued in cli_pool).
                f2 = pool.submit(
                    _send_raw_socket_request,
                    sock_path,
                    {"mode": "tool", "tool": "prior_ranker", "argv": ["2"]},
                )
                # Wait briefly for slot 2 to be accepted and queued.
                time.sleep(0.05)

                # Slot 3: must be immediately rejected with busy backpressure frame!
                rc3, _out3, err3 = _send_raw_socket_request(
                    sock_path,
                    {"mode": "tool", "tool": "prior_ranker", "argv": ["3"]},
                    timeout=3.0,
                )
                assert rc3 == 1
                assert b"busy" in err3

                # Stop server while f2 is queued; release f1 so shutdown completes and closes f2 cleanly.
                srv.stop()
                release.set()
                thread.join(timeout=5.0)
                assert not thread.is_alive()

                rc1, out1, _ = f1.result(timeout=5.0)
                assert rc1 == 0 and json.loads(out1) == {"done": True}
                # f2 either completed cleanly or saw closed socket (EOFError) — must NOT hang!
                try:
                    f2.result(timeout=3.0)
                except (EOFError, OSError):
                    pass
        finally:
            release.set()
            srv.stop()
            thread.join(timeout=5.0)


def test_prior_ranker_and_svd_caches_isolate_distinct_workspaces(tmp_path):
    """In-memory tool caches must be keyed by resolved workspace path so concurrent workspaces never collide."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import prior_ranker

    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ops_a = ws_a / "cache" / "metadata" / "operators"
    ops_b = ws_b / "cache" / "metadata" / "operators"
    ops_a.mkdir(parents=True)
    ops_b.mkdir(parents=True)
    (ops_a / "ops.json").write_text(json.dumps({"payload": [{"name": "op_only_in_a"}]}), encoding="utf-8")
    (ops_b / "ops.json").write_text(json.dumps({"payload": [{"name": "op_only_in_b"}]}), encoding="utf-8")

    prior_ranker.clear_memory_caches()
    loaded_a = prior_ranker._load_known_ops_cached(ws_a)
    loaded_b = prior_ranker._load_known_ops_cached(ws_b)
    assert "op_only_in_a" in loaded_a and "op_only_in_b" not in loaded_a
    assert "op_only_in_b" in loaded_b and "op_only_in_a" not in loaded_b


def test_posix_double_dash_stdin_and_precise_slow_subcommand_routing(monkeypatch):
    """Verify POSIX -- handling, stdin `-` bypass, precise slow-subcommand checks, and --research-dir socket lookup."""
    assert app_socket.extract_cmd_pair(["daemon", "--", "reload"]) == ("daemon", "reload")
    assert app_socket.extract_cmd_pair(["--research-dir", "/tmp/r", "daemon", "--", "_serve"]) == ("daemon", "_serve")
    assert app_socket.is_fast_cli_argv(["daemon", "--", "_serve"]) is False
    assert app_socket.is_fast_cli_argv(["ledger", "compare", "-"]) is False
    assert app_socket.is_fast_cli_argv(["ledger", "ablate", "-"]) is False
    assert app_socket.is_fast_cli_argv(["lint", "--offline", "--file", "-"]) is False
    assert app_socket.is_fast_cli_argv(["brief", "--save", "-"]) is True
    assert app_socket.is_fast_cli_argv(["ledger", "list", "--idea", "sync"]) is True
    assert app_socket.is_fast_cli_argv(["ledger", "sync"]) is False
    assert app_socket.strip_no_daemon(["--no-daemon", "ledger", "--", "--no-daemon"]) == [
        "ledger", "--", "--no-daemon"
    ]

    monkeypatch.delenv(app_socket.SOCKET_ENV_VAR, raising=False)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as raw_dir:
        rdir = Path(raw_dir) / "ws"
        rdir.mkdir(mode=0o700)
        resolved = app_socket.socket_path(["--research-dir", str(rdir), "brief"])
        assert resolved == str(rdir / "daemon" / "wq_research_app.sock")


def test_no_daemon_flag_accepted_by_app_main(capsys):
    """Passing --no-daemon directly to research_app.app.main must succeed instead of failing USAGE."""
    from research_app import app as cli_app

    rc = cli_app.main(["--no-daemon", "help", "--compact"])
    captured = capsys.readouterr()
    assert rc == 0
    doc = json.loads(captured.out)
    assert doc["ok"] is True


def test_warm_socket_double_dash_reload_and_text_fastpath_with_research_dir(monkeypatch):
    """`daemon -- reload` must not self-deadlock and `gm --text prior --research-dir` must scope the workspace."""
    import research_paths

    seen: list[tuple[str, list[str]]] = []

    def _fake_prior(sub_argv: list[str]) -> int:
        seen.append((research_paths.research_dir(), list(sub_argv)))
        print(f"rdir={research_paths.research_dir()} argv={' '.join(sub_argv)}")
        return 0

    monkeypatch.setattr(gm_suite, "_warm_all", lambda **_kw: {"modules_warmed": 1, "warm_ms": 0.1})
    monkeypatch.setattr(
        gm_suite,
        "_tool_dispatch_map",
        lambda: {"prior_ranker": _fake_prior, "prior": _fake_prior},
    )

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        os.chmod(tmpdir, 0o700)
        ws = Path(tmpdir) / "custom_ws"
        ws.mkdir(mode=0o700)
        sock_path = os.path.join(tmpdir, "app.sock")
        srv, thread = _start_test_warm_server(sock_path, max_workers=2)
        try:
            rc, out_b, err_b = _send_raw_socket_request(
                sock_path,
                {"mode": "cli", "argv": ["daemon", "--", "reload"], "cwd": tmpdir},
                timeout=5.0,
            )
            assert rc == 0, err_b.decode("utf-8", errors="replace")
            assert json.loads(out_b)["data"]["reloaded"] is True

            rc2, out2, err2 = _send_raw_socket_request(
                sock_path,
                {
                    "mode": "cli",
                    "argv": ["--research-dir", str(ws), "gm", "--text", "prior", "gems", "--quiet", "--compact"],
                    "cwd": tmpdir,
                },
                timeout=5.0,
            )
            assert rc2 == 0, err2.decode("utf-8", errors="replace")
            assert seen == [(str(ws.resolve()), ["gems"])]
            assert out2.decode("utf-8").strip() == f"rdir={ws.resolve()} argv=gems"
        finally:
            srv.stop()
            thread.join(timeout=5.0)


def test_warm_socket_slowloris_peer_does_not_block_shutdown(monkeypatch):
    """An open client socket that never sends a newline must not stall WarmAppSocketServer shutdown."""
    monkeypatch.setattr(gm_suite, "_warm_all", lambda **_kw: {"modules_warmed": 1, "warm_ms": 0.1})

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        os.chmod(tmpdir, 0o700)
        sock_path = os.path.join(tmpdir, "app.sock")
        srv = gm_suite.WarmAppSocketServer(
            sock_path=sock_path,
            check_existing_live=False,
            log_to_stderr=False,
            interruptible_warm=True,
            max_workers=2,
            read_timeout=10.0,
        )
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        deadline = time.monotonic() + 5.0
        while not srv.status_snapshot().get("running"):
            assert time.monotonic() < deadline
            time.sleep(0.01)

        slow_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            slow_sock.connect(sock_path)
            slow_sock.sendall(b'{"mode":"cli"')  # intentionally incomplete, no newline
            time.sleep(0.05)

            t0 = time.monotonic()
            srv.stop()
            thread.join(timeout=2.0)
            elapsed = time.monotonic() - t0
            assert not thread.is_alive()
            assert elapsed < 1.5
        finally:
            slow_sock.close()
            srv.stop()
            thread.join(timeout=2.0)


def test_normalize_request_paths_handles_mine_emit_and_preserves_super_selection(tmp_path):
    """_normalize_request_paths resolves mine --emit against request cwd but keeps super --selection expressions intact."""
    import argparse
    import research_paths
    from research_app import app as cli_app

    work = tmp_path / "req_cwd"
    work.mkdir()
    with research_paths.scoped_cwd(work):
        mine_opts = argparse.Namespace(command="mine", research_dir=None, emit="specs/draft.json")
        cli_app._normalize_request_paths(mine_opts)
        assert mine_opts.emit == str((work / "specs" / "draft.json").resolve())

        super_opts = argparse.Namespace(command="super", research_dir=None, selection="rank(volume) > 0.5")
        cli_app._normalize_request_paths(super_opts)
        assert super_opts.selection == "rank(volume) > 0.5"


