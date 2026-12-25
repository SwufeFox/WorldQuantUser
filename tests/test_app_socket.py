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

        # 4. research_cli.py skip list (app serve, wave run, daemon, prior build, ledger sync, shelf sync, brief --drift)
        for skipped_argv in (
            ["app", "serve", "--help"],
            ["wave", "run", "--help"],
            ["daemon", "--help"],
            ["prior", "build", "--help"],
            ["ledger", "sync", "--help"],
            ["shelf", "sync", "--help"],
            ["brief", "--drift", "--help"],
            ["--compact", "brief", "--drift", "--help"],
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

    # Verify app_socket.py only imports stdlib modules from the allowed set
    tree = ast.parse((REPO_ROOT / "research_app" / "app_socket.py").read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"__future__", "json", "os", "socket", "stat", "struct", "sys"}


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
            proc = subprocess.run([bin_path, "app", "ping"], env=env, capture_output=True, text=True, check=False)
            assert proc.returncode == 0, proc.stderr
            assert json.loads(proc.stdout)["data"]["pong"] is True

            # 2. Unsafe parent directory (0o755) is refused
            os.chmod(srv._tmpdir.name, 0o755)
            try:
                proc = subprocess.run([bin_path, "app", "ping"], env=env, capture_output=True, text=True, check=False)
                assert proc.returncode != 0
                assert "unsafe socket parent directory" in proc.stderr
            finally:
                os.chmod(srv._tmpdir.name, 0o700)

            # 3. Overlong WQ_RESEARCH_APP_SOCK (> 107 bytes) is refused cleanly
            env[app_socket.SOCKET_ENV_VAR] = "/" + "a" * 108
            proc = subprocess.run([bin_path, "app", "ping"], env=env, capture_output=True, text=True, check=False)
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
                    proc = subprocess.run([bin_path, "app", "ping"], env=env_clean, capture_output=True, text=True, check=False)
                    assert proc.returncode != 0
                    assert decoy_path not in proc.stderr
                finally:
                    decoy_srv.close()
                    try:
                        os.unlink(decoy_path)
                    except OSError:
                        pass


def test_warm_all_preloads_compute_and_cli_modules(monkeypatch, tmp_path):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    info = gm_suite._warm_all()
    assert info["modules_warmed"] >= len(gm_suite._WARM_CORE_MODULES) + len(gm_suite._WARM_APP_MODULES)
    for mod in ("numpy", "polars", "pnl_panel", "research_app.ledger", "research_app.alphas"):
        assert mod in sys.modules


def _raw_socket_call(sock_path: str, payload: dict[str, object], timeout: float = 15.0) -> tuple[int, bytes, bytes]:
    """Send one framed request to WarmAppSocketServer and return ``(rc, stdout, stderr)``."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(sock_path)
        app_socket.verify_peer_uid(sock)
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        hdr = app_socket._recv_exact(sock, app_socket.HEADER_SIZE)
        rc, out_len, err_len = struct.unpack(app_socket.HEADER_FORMAT, hdr)
        out_b = app_socket._recv_exact(sock, out_len) if out_len else b""
        err_b = app_socket._recv_exact(sock, err_len) if err_len else b""
        return rc, out_b, err_b
    finally:
        sock.close()


def _wait_server_ready(server: gm_suite.WarmAppSocketServer, sock_path: Path, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = server.status_snapshot()
        if snap.get("running") and sock_path.exists():
            return
        time.sleep(0.01)
    raise AssertionError(f"WarmAppSocketServer did not become ready: {server.status_snapshot()}")


def test_warm_socket_ping_not_blocked_by_slow_commands_and_parallel_overlap():
    """Verify control ping stays fast during 500 ms work and two 250 ms commands overlap."""
    from concurrent.futures import ThreadPoolExecutor

    started_evt = threading.Event()
    spans: list[tuple[float, float]] = []
    spans_lock = threading.Lock()

    def _fake_tool(argv: list[str]) -> int:
        delay = float(argv[0]) if argv else 0.1
        t0 = time.monotonic()
        if delay >= 0.4:
            started_evt.set()
        time.sleep(delay)
        t1 = time.monotonic()
        with spans_lock:
            spans.append((t0, t1))
        print(json.dumps({"slept": delay}))
        return 0

    fake_tools = (
        type("T", (), {"main": staticmethod(_fake_tool)})(),
        type("T", (), {"main": staticmethod(_fake_tool)})(),
        type("T", (), {"main": staticmethod(_fake_tool)})(),
    )

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as tmpdir:
        os.chmod(tmpdir, 0o700)
        sock_path = Path(tmpdir) / "app.sock"
        server = gm_suite.WarmAppSocketServer(sock_path=sock_path, max_workers=4)

        with (
            patch.object(gm_suite, "_warm_all", return_value={"warm_ms": 0.1}),
            patch.object(gm_suite, "_import_tools", return_value=fake_tools),
        ):
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                _wait_server_ready(server, sock_path)

                # 1. Saturate a CLI worker with a 500 ms command while 5 concurrent pings run
                with ThreadPoolExecutor(max_workers=6) as pool:
                    slow_fut = pool.submit(
                        _raw_socket_call,
                        str(sock_path),
                        {"mode": "tool", "tool": "prior_ranker", "argv": ["0.5"]},
                    )
                    assert started_evt.wait(timeout=3.0), "slow command did not start"

                    def _ping_ms() -> float:
                        p0 = time.perf_counter()
                        res = app_socket.send_control("ping", timeout=3.0, sock_path=str(sock_path))
                        dt_ms = (time.perf_counter() - p0) * 1000.0
                        assert res == {"pong": True}
                        return dt_ms

                    ping_futs = [pool.submit(_ping_ms) for _ in range(5)]
                    ping_latencies = sorted(f.result(timeout=3.0) for f in ping_futs)
                    rc, out_b, err_b = slow_fut.result(timeout=5.0)
                    assert rc == 0 and err_b == b""
                    assert json.loads(out_b.decode("utf-8")) == {"slept": 0.5}

                # All 5 pings must finish far faster than the 500 ms slow command
                assert max(ping_latencies) < 50.0, f"ping stalled behind slow command: {ping_latencies}"

                # 2. Two simultaneous 250 ms commands must overlap and finish well below 500 ms
                spans.clear()
                wall_t0 = time.monotonic()
                with ThreadPoolExecutor(max_workers=2) as pool:
                    f1 = pool.submit(
                        _raw_socket_call,
                        str(sock_path),
                        {"mode": "tool", "tool": "prior_ranker", "argv": ["0.25"]},
                    )
                    f2 = pool.submit(
                        _raw_socket_call,
                        str(sock_path),
                        {"mode": "tool", "tool": "svd_orth_audit", "argv": ["0.25"]},
                    )
                    r1 = f1.result(timeout=5.0)
                    r2 = f2.result(timeout=5.0)
                wall_ms = (time.monotonic() - wall_t0) * 1000.0
                assert r1[0] == 0 and r2[0] == 0
                assert len(spans) == 2
                overlap_ms = (min(spans[0][1], spans[1][1]) - max(spans[0][0], spans[1][0])) * 1000.0
                assert overlap_ms > 100.0, f"expected concurrent overlap > 100 ms, got {overlap_ms:.1f} ms"
                assert wall_ms < 450.0, f"expected total wall time < 450 ms, got {wall_ms:.1f} ms"
            finally:
                server.stop()
                t.join(timeout=3.0)


def test_warm_socket_zero_global_mutations_and_request_isolation(tmp_path):
    """Sibling threads must observe zero global mutations while concurrent requests stay isolated."""
    from concurrent.futures import ThreadPoolExecutor

    import brain_core.catalog as bc_catalog
    import brain_core.errors as bc_errors
    import research_paths
    from research_app import runtime

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as sock_dir:
        os.chmod(sock_dir, 0o700)
        sock_path = Path(sock_dir) / "app.sock"
        server = gm_suite.WarmAppSocketServer(sock_path=sock_path, max_workers=4)

        cwd_a = tmp_path / "cwd_a"
        cwd_b = tmp_path / "cwd_b"
        rdir_a = tmp_path / "rdir_a"
        rdir_b = tmp_path / "rdir_b"
        for d in (cwd_a, cwd_b, rdir_a, rdir_b):
            d.mkdir()

        def _fake_help_dispatch(args, _sink=None):
            # Emit a non-forced note (suppressed when --quiet), sleep to force overlap,
            # and return request-scoped state observed inside this worker thread.
            runtime.note(f"progress-from-{research_paths.research_dir()}")
            time.sleep(0.12)
            return {
                "observed_rdir": research_paths.research_dir(),
                "observed_cwd": research_paths.request_cwd(),
                "observed_quiet": runtime.is_quiet(),
                "observed_max_age": bc_catalog.metadata_cache_policy()["max_age"],
            }

        with (
            patch.object(gm_suite, "_warm_all", return_value={"warm_ms": 0.1}),
            patch("research_app.app._dispatch", side_effect=_fake_help_dispatch),
        ):
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                _wait_server_ready(server, sock_path)

                # Snapshot process-global state AFTER server startup (router installed once)
                base_cwd = os.getcwd()
                base_stdout = sys.stdout
                base_stderr = sys.stderr
                base_env_rdir = os.environ.get(research_paths.ENV_VAR)
                base_quiet = runtime._QUIET
                base_policy = dict(bc_catalog._metadata_policy)
                base_handler = bc_errors._diagnostic_handler

                mutations: list[str] = []
                stop_watch = threading.Event()

                def _sibling_watcher() -> None:
                    while not stop_watch.is_set():
                        if os.getcwd() != base_cwd:
                            mutations.append("os.getcwd")
                        if sys.stdout is not base_stdout:
                            mutations.append("sys.stdout")
                        if sys.stderr is not base_stderr:
                            mutations.append("sys.stderr")
                        if os.environ.get(research_paths.ENV_VAR) != base_env_rdir:
                            mutations.append("os.environ[BRAIN_RESEARCH_DIR]")
                        if runtime._QUIET != base_quiet:
                            mutations.append("runtime._QUIET")
                        if bc_catalog._metadata_policy != base_policy:
                            mutations.append("brain_core.catalog._metadata_policy")
                        if bc_errors._diagnostic_handler is not base_handler:
                            mutations.append("brain_core.errors._diagnostic_handler")
                        time.sleep(0.002)

                watcher = threading.Thread(target=_sibling_watcher, daemon=True)
                watcher.start()
                try:
                    req_a = {
                        "mode": "cli",
                        "cwd": str(cwd_a),
                        "argv": [
                            "--research-dir", str(rdir_a),
                            "--quiet",
                            "--save", "out_a.json",
                            "help",
                        ],
                    }
                    req_b = {
                        "mode": "cli",
                        "cwd": str(cwd_b),
                        "argv": [
                            "--research-dir", str(rdir_b),
                            "--save", "out_b.json",
                            "help",
                        ],
                    }
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        fa = pool.submit(_raw_socket_call, str(sock_path), req_a)
                        fb = pool.submit(_raw_socket_call, str(sock_path), req_b)
                        rc_a, out_a, err_a = fa.result(timeout=5.0)
                        rc_b, out_b, err_b = fb.result(timeout=5.0)
                finally:
                    stop_watch.set()
                    watcher.join(timeout=2.0)

                assert mutations == [], f"sibling thread observed global mutations: {sorted(set(mutations))}"
                assert rc_a == 0 and rc_b == 0

                doc_a = json.loads(out_a.decode("utf-8"))
                doc_b = json.loads(out_b.decode("utf-8"))
                assert doc_a["ok"] is True and doc_b["ok"] is True
                assert doc_a["data"]["observed_rdir"] == str(rdir_a.resolve())
                assert doc_b["data"]["observed_rdir"] == str(rdir_b.resolve())
                assert doc_a["data"]["observed_cwd"] == str(cwd_a.resolve())
                assert doc_b["data"]["observed_cwd"] == str(cwd_b.resolve())
                assert doc_a["data"]["observed_quiet"] is True
                assert doc_b["data"]["observed_quiet"] is False

                # Quiet request suppressed progress; non-quiet request emitted only its own stderr
                assert err_a == b""
                assert f"progress-from-{rdir_b.resolve()}" in err_b.decode("utf-8")
                assert str(rdir_a.resolve()) not in err_b.decode("utf-8")

                # Relative --save paths resolved against each request's own cwd without os.chdir
                assert (cwd_a / "out_a.json").is_file()
                assert (cwd_b / "out_b.json").is_file()
                assert not (cwd_a / "out_b.json").exists()
                assert not (cwd_b / "out_a.json").exists()
            finally:
                server.stop()
                t.join(timeout=3.0)


def test_warm_socket_reload_synchronizes_with_active_tool_requests():
    """`app reload` must not clear caches while prior_ranker/svd_orth_audit requests are active."""
    from concurrent.futures import ThreadPoolExecutor

    active_readers = 0
    reader_lock = threading.Lock()
    race_detected: list[str] = []
    reader_entered = threading.Event()
    cache_state = {"warm": True}

    def _fake_prior_main(_argv: list[str]) -> int:
        nonlocal active_readers
        with reader_lock:
            active_readers += 1
        reader_entered.set()
        try:
            if not cache_state["warm"]:
                race_detected.append("reader-saw-cleared-cache-start")
            time.sleep(0.15)
            if not cache_state["warm"]:
                race_detected.append("reader-saw-cleared-cache-end")
            print('{"ok":true}')
            return 0
        finally:
            with reader_lock:
                active_readers -= 1

    def _clear_caches() -> None:
        with reader_lock:
            if active_readers > 0:
                race_detected.append(f"clear-while-{active_readers}-active")
        cache_state["warm"] = False
        time.sleep(0.05)

    def _fake_warm_all(*_args, **_kwargs):
        with reader_lock:
            if active_readers > 0:
                race_detected.append(f"warm-while-{active_readers}-active")
        cache_state["warm"] = True
        return {"warm_ms": 1.0}

    fake_mod = type("M", (), {
        "main": staticmethod(_fake_prior_main),
        "clear_memory_caches": staticmethod(_clear_caches),
    })()

    with tempfile.TemporaryDirectory(prefix="wqs_", dir="/tmp") as sock_dir:
        os.chmod(sock_dir, 0o700)
        sock_path = Path(sock_dir) / "app.sock"
        server = gm_suite.WarmAppSocketServer(sock_path=sock_path, max_workers=4)

        with (
            patch.object(gm_suite, "_warm_all", side_effect=_fake_warm_all),
            patch.object(gm_suite, "_import_tools", return_value=(fake_mod, fake_mod, fake_mod)),
        ):
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                _wait_server_ready(server, sock_path)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    f_read1 = pool.submit(
                        _raw_socket_call, str(sock_path),
                        {"mode": "tool", "tool": "prior_ranker", "argv": []},
                    )
                    assert reader_entered.wait(timeout=3.0)
                    f_reload = pool.submit(
                        app_socket.send_control, "reload", 5.0, str(sock_path),
                    )
                    time.sleep(0.02)
                    f_read2 = pool.submit(
                        _raw_socket_call, str(sock_path),
                        {"mode": "tool", "tool": "svd_orth_audit", "argv": []},
                    )
                    assert f_read1.result(timeout=5.0)[0] == 0
                    reload_res = f_reload.result(timeout=5.0)
                    assert reload_res.get("reloaded") is True
                    assert f_read2.result(timeout=5.0)[0] == 0
                assert race_detected == [], f"reload raced with active requests: {race_detected}"
            finally:
                server.stop()
                t.join(timeout=3.0)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not available")
def test_c_client_fast_command_allowlist_bypasses_slow_commands():
    """Non-allowlisted commands in `wq` must bypass the warm socket and fall back cleanly."""
    with tempfile.TemporaryDirectory(prefix="wqc_", dir="/tmp") as tmpdir:
        bin_path = os.path.join(tmpdir, "wq")
        compile_proc = subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-o", bin_path, str(REPO_ROOT / "research_app" / "wq_client.c")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert compile_proc.returncode == 0, compile_proc.stderr

        def echo_handler(req, _conn):
            return 0, (json.dumps({"dispatched": True, "req": req}) + "\n").encode("utf-8"), b""

        with _UnixMockServer(echo_handler) as srv:
            env = os.environ.copy()
            env[app_socket.SOCKET_ENV_VAR] = srv.sock_path
            env["WQ_RESEARCH_CLI"] = str(REPO_ROOT / "research_cli.py")

            # Fast commands & shorthands route over the warm socket
            for fast_args in (["brief"], ["score-spec", "spec.json"], ["lint", "rank(close)", "--offline"]):
                proc = subprocess.run([bin_path, *fast_args], env=env, capture_output=True, text=True, check=False)
                assert proc.returncode == 0, proc.stderr
                assert json.loads(proc.stdout)["dispatched"] is True

            # Slow/online/non-allowlisted commands bypass the warm socket completely
            for slow_args in (
                ["brief", "--drift", "--help"],
                ["alpha", "list", "--help"],
                ["prior", "build", "--help"],
                ["ledger", "sync", "--help"],
                ["shelf", "sync", "--help"],
                ["--no-daemon", "--version"],
            ):
                count_before = len(srv.received)
                proc = subprocess.run([bin_path, *slow_args], env=env, capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"{slow_args} failed: {proc.stderr}"
                assert len(srv.received) == count_before, f"expected {slow_args} to bypass warm socket"

