"""Unified CLI integration for `prior`, `svd`, `rsm`, and resident `app` server.

Consolidates the GrandMaster offline analytics suite (`prior_ranker`, `svd_orth_audit`,
`rsm_optimizer`) directly into the main `research_cli.py` application process AND
provides `research_cli.py app serve` — a single persistent warm-memory Unix-socket
server that executes both standard `research_cli.py` commands and analytics subcommands
in ~5-35 ms with zero cold-start penalty.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from typing import Any

import research_paths

from .app_socket import (
    CHUNK_SIZE,
    HEADER_FORMAT,
    ensure_socket_parent_dir,
    send_control,
    socket_path,
    validate_socket_parent_dir,
    verify_peer_uid,
)
from .runtime import CliError

REPO_DIR = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_DIR / "tools"


def default_socket_path() -> Path:
    """Return the default Unix-socket path for the resident research_app server."""
    return Path(socket_path())


_TOOL_NAMES = frozenset({"prior_ranker", "svd_orth_audit", "rsm_optimizer"})
_CLI_ALIASES = frozenset({"prior", "svd", "rsm"})


def _import_tools():
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import prior_ranker
    import rsm_optimizer
    import svd_orth_audit
    return prior_ranker, svd_orth_audit, rsm_optimizer


def _tool_dispatch_map() -> dict[str, Any]:
    prior_ranker, svd_orth_audit, rsm_optimizer = _import_tools()
    return {
        "prior_ranker": prior_ranker.main, "prior": prior_ranker.main,
        "svd_orth_audit": svd_orth_audit.main, "svd": svd_orth_audit.main,
        "rsm_optimizer": rsm_optimizer.main, "rsm": rsm_optimizer.main,
    }


def _run_tool_capture(fn, argv: list[str], expect_json: bool = True) -> Any:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    try:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            rc = int(fn(argv))
    except SystemExit as se:
        rc = int(se.code) if isinstance(se.code, int) else (0 if se.code is None else 1)
    stdout_text = out_buf.getvalue()
    stderr_text = err_buf.getvalue()
    if rc != 0:
        raise CliError(
            "INVALID_INPUT" if rc == 2 else "SERVICE_ERROR",
            (stderr_text.strip() or stdout_text.strip() or f"subcommand failed (exit {rc})")[:400],
            "check subcommand flags or run with --text",
        )
    if expect_json and stdout_text.strip():
        try:
            return json.loads(stdout_text)
        except Exception:
            pass
    return {"text": stdout_text, "stderr": stderr_text}


def _strip_cli_common_flags(argv: list[str]) -> list[str]:
    """Remove research_cli.py common envelope flags swallowed by argparse.REMAINDER."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in {"--compact", "--quiet", "--verbose", "--stream", "--no-daemon"}:
            i += 1
            continue
        if a in {"--save", "--research-dir"}:
            i += 2
            continue
        if a.startswith("--save=") or a.startswith("--research-dir="):
            i += 1
            continue
        out.append(a)
        i += 1
    return out


# ---------------------------------------------------------------------------
# Subcommands: research_cli.py prior | svd | rsm
# ---------------------------------------------------------------------------

def _run_gm_cmd(
    args, tool_key: str, args_attr: str, *, require_sub: bool = False,
    json_subs: frozenset[str] | None = None, skip_expect_json: frozenset[str] = frozenset(),
) -> Any:
    raw = _strip_cli_common_flags(list(getattr(args, args_attr, []) or []))
    if raw and raw[0] == "--":
        raw = raw[1:]
    if require_sub and not raw:
        raise CliError("INVALID_INPUT", "missing prior subcommand", "use: prior build|score-spec|recommend|gems ...")
    want_text = bool(getattr(args, "text", False))
    sub = raw[0] if raw else ""
    argv = list(raw)
    if not want_text and (json_subs is None or sub in json_subs) and "--json" not in argv:
        argv.append("--json")
    return _run_tool_capture(
        _tool_dispatch_map()[tool_key], argv, expect_json=(not want_text and sub not in skip_expect_json)
    )


def cmd_prior(args, _sink=None):
    """Run unified 129k history prior ranker (`build|score-spec|recommend|gems`)."""
    return _run_gm_cmd(
        args, "prior", "prior_args",
        require_sub=True,
        json_subs=frozenset({"score-spec", "recommend", "gems"}),
        skip_expect_json=frozenset({"build"}),
    )


def cmd_svd(args, _sink=None):
    """Run unified Active Book SVD & Ridge orthogonal residual auditor."""
    return _run_gm_cmd(args, "svd", "svd_args")


def cmd_rsm(args, _sink=None):
    """Run unified Ridge Quadratic RSM + Constrained Pareto optimizer."""
    return _run_gm_cmd(args, "rsm", "rsm_args")


# ---------------------------------------------------------------------------
# Unified Main CLI App Resident Server: research_cli.py app {serve,status,ping,reload}
# ---------------------------------------------------------------------------

_WARM_CORE_MODULES = (
    "numpy",
    "polars",
    "pnl_panel",
    "pnl_store",
    "correlation",
    "registry_index",
    "workspace_db",
    "expression_lint",
    "alpha_unit",
)
_WARM_APP_MODULES = (
    "app",
    "account",
    "alphas",
    "benchmark",
    "breeding",
    "brief",
    "buffer_cmd",
    "catalog",
    "crowd_proxy",
    "daemon",
    "description",
    "docs_reader",
    "exp_compare",
    "fast_wave",
    "harvest",
    "independence",
    "labs",
    "ledger",
    "ledger_analysis",
    "ledger_probe",
    "legs",
    "local_corr",
    "mechanisms",
    "mine",
    "pairs",
    "pp_budget",
    "prune",
    "reference",
    "region_agnostic",
    "rules_snapshot",
    "selection",
    "sm_workers",
    "state_machine",
    "styles",
    "submission_planner",
    "superalpha",
    "themes",
    "validation",
)


def _warm_all(stop_event: threading.Event | None = None) -> dict[str, Any]:
    from importlib import import_module

    t0 = time.perf_counter()
    rdir = Path(research_paths.ensure_dir())
    warmed_modules = 0
    for mod_name in _WARM_CORE_MODULES:
        if stop_event is not None and stop_event.is_set():
            return {"rdir": str(rdir), "modules_warmed": warmed_modules, "aborted": True}
        import_module(mod_name)
        warmed_modules += 1
    for sub_name in _WARM_APP_MODULES:
        if stop_event is not None and stop_event.is_set():
            return {"rdir": str(rdir), "modules_warmed": warmed_modules, "aborted": True}
        import_module(f".{sub_name}", __package__)
        warmed_modules += 1
    if stop_event is not None and stop_event.is_set():
        return {"rdir": str(rdir), "modules_warmed": warmed_modules, "aborted": True}
    prior_ranker, svd_orth_audit, _ = _import_tools()
    warmed_modules += 3
    from .parser import application_parser
    application_parser()
    info: dict[str, Any] = {"rdir": str(rdir), "modules_warmed": warmed_modules}
    if stop_event is not None and stop_event.is_set():
        info["aborted"] = True
        return info
    try:
        prior_ranker.warm_memory_caches(rdir)
        info["prior_ranker"] = "warm"
    except Exception as exc:
        info["prior_ranker"] = f"err:{exc}"
    if stop_event is not None and stop_event.is_set():
        info["aborted"] = True
        return info
    try:
        svd_orth_audit.warm_memory_caches(rdir)
        info["svd_orth_audit"] = "warm"
    except Exception as exc:
        info["svd_orth_audit"] = f"err:{exc}"
    info["warm_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return info


def _dispatch_socket_req(
    req: dict[str, Any],
    started_at: float,
    req_count: int,
    *,
    sock_path: Path | None = None,
) -> tuple[int, bytes, bytes]:
    mode = str(req.get("mode") or "cli")
    tool = str(req.get("tool") or "")
    argv = [str(x) for x in (req.get("argv") or [])]
    cwd = str(req.get("cwd") or "")

    if mode == "control" or tool in {"ping", "status", "reload"}:
        ctrl = tool or (argv[0] if argv else "status")
        if ctrl == "ping":
            return 0, b'{"ok":true,"command":"app","data":{"pong":true}}\n', b""
        if ctrl == "status":
            out = {
                "ok": True,
                "command": "app",
                "data": {
                    "running": True,
                    "pid": os.getpid(),
                    "uptime_sec": round(time.time() - started_at, 1),
                    "requests_served": req_count,
                    "socket": str(sock_path if sock_path is not None else default_socket_path()),
                },
            }
            return 0, (json.dumps(out, separators=(",", ":")) + "\n").encode("utf-8"), b""
        if ctrl == "reload":
            prior_ranker, svd_orth_audit, _ = _import_tools()
            prior_ranker.clear_memory_caches()
            svd_orth_audit.clear_memory_caches()
            info = _warm_all()
            out = {"ok": True, "command": "app", "data": {"reloaded": True, **info}}
            return 0, (json.dumps(out, separators=(",", ":")) + "\n").encode("utf-8"), b""

    old_cwd = os.getcwd()
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    try:
        if cwd and os.path.isdir(cwd):
            os.chdir(cwd)
        tool_map = _tool_dispatch_map()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            if mode == "tool":
                fn = tool_map.get(tool) if tool in _TOOL_NAMES else None
                if fn is not None:
                    rc = int(fn(argv))
                else:
                    err_buf.write(f"Unknown tool: {tool}\n")
                    rc = 2
            else:
                from . import app as cli_app
                # Fast-path: if caller invoked `prior|svd|rsm` with `--text`, emit clean table directly
                if argv and argv[0] in _CLI_ALIASES and "--text" in argv:
                    sub_argv = [a for a in argv[1:] if a != "--text"]
                    rc = int(tool_map[argv[0]](sub_argv))
                else:
                    rc = int(cli_app.main(argv))
    except SystemExit as se:
        rc = int(se.code) if isinstance(se.code, int) else (0 if se.code is None else 1)
    except Exception:
        err_buf.write(traceback.format_exc())
        rc = 1
    finally:
        try:
            os.chdir(old_cwd)
        except OSError:
            pass
    return rc, out_buf.getvalue().encode("utf-8"), err_buf.getvalue().encode("utf-8")


def _send_control(ctrl: str) -> dict[str, Any]:
    return send_control(ctrl, timeout=15.0, sock_path=str(default_socket_path()))


def cmd_app_status(_args, _sink=None):
    """Query the resident research_app server status over its Unix socket."""
    return _send_control("status")


def cmd_app_ping(_args, _sink=None):
    """Ping the resident research_app server over its Unix socket."""
    return _send_control("ping")


def cmd_app_reload(_args, _sink=None):
    """Reload in-memory caches in the resident research_app server."""
    return _send_control("reload")


class WarmAppSocketServer:
    """Warm-memory AF_UNIX server shared by standalone `app serve` and unified `daemon start`."""

    def __init__(
        self,
        *,
        sock_path: str | Path | None = None,
        stop_event: threading.Event | None = None,
        check_existing_live: bool = False,
        log_to_stderr: bool = False,
        interruptible_warm: bool = False,
    ) -> None:
        """Configure a private Unix-socket server bound to *sock_path* (or default)."""
        self._sock_path_arg = Path(sock_path) if sock_path is not None else None
        self._resolved_sock_path: Path | None = None
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._check_existing_live = check_existing_live
        self._log_to_stderr = log_to_stderr
        self._interruptible_warm = interruptible_warm
        self._lock = threading.Lock()
        self._srv: socket.socket | None = None
        self._owned_socket = False
        self._state = "starting"
        self._reason: str | None = None
        self._error: str | None = None
        self._started_at: float | None = None
        self._req_count = 0
        self._warm_info: dict[str, Any] = {}

    def status_snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of warm Unix-socket server health."""
        running = self._state == "ready" and not self._stop_event.is_set()
        snap: dict[str, Any] = {
            "enabled": True,
            "running": running,
            "state": self._state,
            "socket": str(self._resolved_sock_path) if self._resolved_sock_path is not None else None,
            "requests_served": self._req_count,
        }
        if self._warm_info:
            if "warm_ms" in self._warm_info:
                snap["warm_ms"] = self._warm_info["warm_ms"]
            if "modules_warmed" in self._warm_info:
                snap["modules_warmed"] = self._warm_info["modules_warmed"]
        if self._reason:
            snap["reason"] = self._reason
        if self._error:
            snap["error"] = self._error
        return snap

    def record_error(self, message: str) -> None:
        """Record a startup or runtime error when running inside a background daemon thread."""
        self._state = "error"
        self._error = message

    def stop(self) -> None:
        """Signal the accept loop to terminate and close the listening socket immediately."""
        self._stop_event.set()
        with self._lock:
            srv = self._srv
            self._srv = None
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass

    def cleanup(self) -> None:
        """Close any remaining socket handle and unlink the Unix socket file if owned."""
        with self._lock:
            srv = self._srv
            self._srv = None
            unlink_path = self._resolved_sock_path if self._owned_socket else None
            self._owned_socket = False
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        if unlink_path is not None:
            try:
                unlink_path.unlink(missing_ok=True)
            except OSError:
                pass

    def serve_forever(self) -> dict[str, Any]:
        """Warm caches, bind the private 0o600 Unix socket, and serve until stopped."""
        try:
            sock_path = self._sock_path_arg if self._sock_path_arg is not None else default_socket_path()
            self._resolved_sock_path = sock_path
            ensure_socket_parent_dir(str(sock_path))
        except (ValueError, PermissionError, OSError) as exc:
            self.record_error(str(exc))
            raise CliError(
                "INVALID_INPUT",
                f"unsafe or invalid Unix socket path: {exc}",
                "use a private 0o700 user-owned directory within 107 bytes for WQ_RESEARCH_APP_SOCK",
            ) from exc

        if self._check_existing_live and sock_path.exists():
            probe = send_control("ping", timeout=0.5, sock_path=str(sock_path))
            if isinstance(probe, dict) and probe.get("pong") is True:
                self._state = "skipped"
                self._reason = "socket_in_use"
                return {"stopped": True, "skipped": True, "reason": "socket_in_use", "requests_served": 0}

        try:
            sock_path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            self.record_error(str(exc))
            raise CliError(
                "SERVICE_ERROR",
                f"failed to remove existing socket {sock_path}: {exc}",
                "remove the stale socket file or check permissions on its parent directory",
            ) from exc

        self._state = "warming"
        warm_info = _warm_all(stop_event=self._stop_event) if self._interruptible_warm else _warm_all()
        self._warm_info = dict(warm_info) if isinstance(warm_info, dict) else {}
        if self._stop_event.is_set():
            self._state = "stopped"
            return {"stopped": True, "requests_served": 0}
        if self._log_to_stderr:
            print(f"[wq_research_app] warmed in {self._warm_info.get('warm_ms')} ms: {self._warm_info}",
                  file=sys.stderr, flush=True)

        try:
            validate_socket_parent_dir(str(sock_path))
        except (PermissionError, OSError) as exc:
            self.record_error(str(exc))
            raise CliError(
                "INVALID_INPUT",
                f"unsafe socket parent directory before bind: {exc}",
                "ensure the socket parent directory is a real 0o700 directory owned by the current user",
            ) from exc

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o077)
        try:
            srv.bind(str(sock_path))
            os.chmod(sock_path, 0o600)
        except Exception:
            srv.close()
            raise
        finally:
            os.umask(old_umask)
        srv.listen(32)
        srv.settimeout(0.5)

        with self._lock:
            if self._stop_event.is_set():
                srv.close()
                try:
                    sock_path.unlink(missing_ok=True)
                except OSError:
                    pass
                self._state = "stopped"
                return {"stopped": True, "requests_served": 0}
            self._srv = srv
            self._owned_socket = True
            self._started_at = time.time()
            self._state = "ready"

        started_at = self._started_at
        if self._log_to_stderr:
            print(f"[wq_research_app] listening on {sock_path} (pid={os.getpid()})", file=sys.stderr, flush=True)

        try:
            while not self._stop_event.is_set():
                try:
                    conn, _ = srv.accept()
                except TimeoutError:
                    continue
                except OSError:
                    break
                try:
                    try:
                        verify_peer_uid(conn)
                    except PermissionError:
                        continue
                    conn.settimeout(120.0)
                    chunks = []
                    while True:
                        b = conn.recv(CHUNK_SIZE)
                        if not b:
                            break
                        chunks.append(b)
                        if b"\n" in b:
                            break
                    raw = b"".join(chunks).split(b"\n", 1)[0]
                    if not raw:
                        continue
                    req = json.loads(raw.decode("utf-8"))
                    self._req_count += 1
                    rc, out_b, err_b = _dispatch_socket_req(req, started_at, self._req_count, sock_path=sock_path)
                    conn.sendall(struct.pack(HEADER_FORMAT, rc, len(out_b), len(err_b)))
                    if out_b:
                        conn.sendall(out_b)
                    if err_b:
                        conn.sendall(err_b)
                except Exception as exc:
                    err_b = f"app server error: {exc}\n".encode()
                    try:
                        conn.sendall(struct.pack(HEADER_FORMAT, 1, 0, len(err_b)) + err_b)
                    except OSError:
                        pass
                finally:
                    try:
                        conn.close()
                    except OSError:
                        pass
        finally:
            self.cleanup()
            if self._state not in {"skipped", "error"}:
                self._state = "stopped"
        return {"stopped": True, "requests_served": self._req_count}


def cmd_app_serve(_args, _sink=None):
    """Run the unified resident main CLI app Unix-socket server (blocking)."""
    stop_event = threading.Event()
    server = WarmAppSocketServer(
        stop_event=stop_event,
        check_existing_live=False,
        log_to_stderr=True,
        interruptible_warm=False,
    )

    def _stop(_sig: int, _frame: Any) -> None:
        server.stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    return server.serve_forever()
