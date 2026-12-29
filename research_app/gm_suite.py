"""Unified CLI integration for `prior`, `svd`, `rsm`, and resident `app` server.

Consolidates the GrandMaster offline analytics suite (`prior_ranker`, `svd_orth_audit`,
`rsm_optimizer`) directly into the main `research_cli.py` application process AND
provides `research_cli.py app serve` — a single persistent warm-memory Unix-socket
server that executes both standard `research_cli.py` commands and analytics subcommands
in ~5-35 ms with zero cold-start penalty.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import contextlib
from contextvars import ContextVar
import io
import json
import os
from pathlib import Path
import select
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from typing import Any

import cache_store
import research_paths

from .app_socket import (
    CHUNK_SIZE,
    HEADER_FORMAT,
    MAX_REQUEST_BYTES,
    ensure_socket_parent_dir,
    extract_cmd_pair,
    extract_research_dir_arg,
    send_control,
    socket_path,
    validate_socket_parent_dir,
    verify_peer_uid,
)
from .runtime import CliError

REPO_DIR = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_DIR / "tools"
DEFAULT_MAX_WORKERS = 4
DEFAULT_READ_TIMEOUT = 15.0

_STDOUT_VAR: ContextVar[io.StringIO | None] = ContextVar("wqu_stdout_buf", default=None)
_STDERR_VAR: ContextVar[io.StringIO | None] = ContextVar("wqu_stderr_buf", default=None)
_IN_SERVER_CONTROL_VAR: ContextVar[Callable[[str], dict[str, Any]] | None] = ContextVar(
    "wqu_in_server_control", default=None
)


class _ContextBufferProxy:
    """UTF-8 byte-write proxy routing ``stream.buffer.write(...)`` into the active ``StringIO``."""

    def __init__(self, var: ContextVar[io.StringIO | None], encoding: str) -> None:
        self._var = var
        self._encoding = encoding

    def write(self, data: bytes | bytearray | memoryview) -> int:
        buf = self._var.get()
        if buf is None:
            return 0
        raw = bytes(data)
        buf.write(raw.decode(self._encoding, errors="replace"))
        return len(raw)

    def flush(self) -> None:
        buf = self._var.get()
        if buf is not None:
            buf.flush()


class _ContextStreamRouter:
    """Thread/context-scoped proxy for ``sys.stdout`` / ``sys.stderr`` during warm serving."""

    def __init__(self, base: Any, var: ContextVar[io.StringIO | None]) -> None:
        self._base = base
        self._var = var

    def _target(self) -> Any:
        buf = self._var.get()
        return buf if buf is not None else self._base

    def write(self, data: str) -> int:
        return self._target().write(data)

    def writelines(self, lines: Any) -> None:
        self._target().writelines(lines)

    def flush(self) -> None:
        self._target().flush()

    def isatty(self) -> bool:
        buf = self._var.get()
        if buf is not None:
            return False
        return bool(getattr(self._base, "isatty", lambda: False)())

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        buf = self._var.get()
        if buf is not None:
            raise io.UnsupportedOperation("fileno")
        return self._base.fileno()

    @property
    def buffer(self) -> Any:
        buf = self._var.get()
        if buf is not None:
            return _ContextBufferProxy(self._var, self.encoding)
        return getattr(self._base, "buffer")

    @property
    def encoding(self) -> str:
        return getattr(self._base, "encoding", "utf-8") or "utf-8"

    @property
    def errors(self) -> str:
        return getattr(self._base, "errors", "strict") or "strict"

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target(), name)


_STDIO_INSTALL_LOCK = threading.Lock()
_STDIO_INSTALL_COUNT = 0
_ORIG_STDOUT: Any = None
_ORIG_STDERR: Any = None


@contextlib.contextmanager
def _installed_stdio_router():
    """Ref-counted installation of request-scoped stdout/stderr routers for warm serving."""
    global _STDIO_INSTALL_COUNT, _ORIG_STDOUT, _ORIG_STDERR
    with _STDIO_INSTALL_LOCK:
        if _STDIO_INSTALL_COUNT == 0:
            _ORIG_STDOUT = sys.stdout
            _ORIG_STDERR = sys.stderr
            sys.stdout = _ContextStreamRouter(_ORIG_STDOUT, _STDOUT_VAR)  # type: ignore[assignment]
            sys.stderr = _ContextStreamRouter(_ORIG_STDERR, _STDERR_VAR)  # type: ignore[assignment]
        _STDIO_INSTALL_COUNT += 1
    try:
        yield
    finally:
        with _STDIO_INSTALL_LOCK:
            _STDIO_INSTALL_COUNT -= 1
            if _STDIO_INSTALL_COUNT == 0:
                if _ORIG_STDOUT is not None:
                    sys.stdout = _ORIG_STDOUT
                if _ORIG_STDERR is not None:
                    sys.stderr = _ORIG_STDERR
                _ORIG_STDOUT = None
                _ORIG_STDERR = None


@contextlib.contextmanager
def _capture_stdio(out_buf: io.StringIO, err_buf: io.StringIO):
    """Capture stdout/stderr into *out_buf*/*err_buf* without mutating globals when routed."""
    if isinstance(sys.stdout, _ContextStreamRouter) and isinstance(sys.stderr, _ContextStreamRouter):
        tok_out = _STDOUT_VAR.set(out_buf)
        tok_err = _STDERR_VAR.set(err_buf)
        try:
            yield
        finally:
            _STDERR_VAR.reset(tok_err)
            _STDOUT_VAR.reset(tok_out)
    else:
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            yield


def default_socket_path() -> Path:
    """Return the default Unix-socket path for the resident research_app server."""
    return Path(socket_path())


_TOOL_NAMES = frozenset({"prior_ranker", "svd_orth_audit", "rsm_optimizer", "gm_audit"})
_CLI_ALIASES = frozenset({"prior", "svd", "rsm", "gm"})


def _import_tools():
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import prior_ranker
    import rsm_optimizer
    import svd_orth_audit
    return prior_ranker, svd_orth_audit, rsm_optimizer


def _import_gm_audit():
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import gm_audit
    return gm_audit


def _tool_dispatch_map() -> dict[str, Any]:
    prior_ranker, svd_orth_audit, rsm_optimizer = _import_tools()
    gm_audit = _import_gm_audit()
    return {
        "prior_ranker": prior_ranker.main, "prior": prior_ranker.main,
        "svd_orth_audit": svd_orth_audit.main, "svd": svd_orth_audit.main,
        "rsm_optimizer": rsm_optimizer.main, "rsm": rsm_optimizer.main,
        "gm_audit": gm_audit.main, "gm": gm_audit.main,
    }


def _run_tool_capture(fn, argv: list[str], expect_json: bool = True) -> Any:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    try:
        with _capture_stdio(out_buf, err_buf):
            rc = int(fn(argv))
    except SystemExit as se:
        rc = int(se.code) if isinstance(se.code, int) else (0 if se.code is None else 1)
    stdout_text = out_buf.getvalue()
    stderr_text = err_buf.getvalue()
    if rc != 0:
        if expect_json and stdout_text.strip():
            try:
                parsed_err = json.loads(stdout_text)
            except Exception:
                parsed_err = None
            if isinstance(parsed_err, dict) and parsed_err.get("verdict") == "FAIL":
                reasons = parsed_err.get("blocked_reasons") or ["audit failed"]
                err = CliError(
                    "INVALID_INPUT",
                    "; ".join(str(r) for r in reasons)[:400],
                    "fix blocking findings or re-run with explicit override flags",
                )
                err.data = parsed_err
                raise err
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
        hint = (
            "use: gm spec|ledger|pyramids ..."
            if tool_key == "gm"
            else "use: prior build|score-spec|recommend|gems ..."
        )
        raise CliError("INVALID_INPUT", f"missing {tool_key} subcommand", hint)
    want_text = bool(getattr(args, "text", False))
    sub = raw[0] if raw else ""
    argv = list(raw)
    if not want_text and (json_subs is None or sub in json_subs) and "--json" not in argv:
        argv.append("--json")
    return _run_tool_capture(
        _tool_dispatch_map()[tool_key], argv, expect_json=(not want_text and sub not in skip_expect_json)
    )


def cmd_prior(args, _sink=None):
    """Run unified 129k history prior ranker (`build|score-spec|recommend|gems|datasets`)."""
    return _run_gm_cmd(
        args, "prior", "prior_args",
        require_sub=True,
        json_subs=frozenset({"score-spec", "recommend", "gems", "datasets"}),
        skip_expect_json=frozenset({"build"}),
    )


def cmd_svd(args, _sink=None):
    """Run unified Active Book SVD & Ridge orthogonal residual auditor."""
    return _run_gm_cmd(args, "svd", "svd_args")


def cmd_rsm(args, _sink=None):
    """Run unified Ridge Quadratic RSM + Constrained Pareto optimizer."""
    return _run_gm_cmd(args, "rsm", "rsm_args")


def cmd_gm(args, _sink=None):
    """Run unified GrandMaster offline suite (`spec|ledger|pyramids|prior|svd|rsm`)."""
    raw = _strip_cli_common_flags(list(getattr(args, "gm_args", []) or []))
    if raw and raw[0] == "--":
        raw = raw[1:]
    if not raw:
        raise CliError(
            "INVALID_INPUT",
            "missing gm subcommand",
            "use: gm spec|ledger|pyramids|prior|svd|rsm ...",
        )
    head = raw[0]
    tail = raw[1:]
    if head == "prior":
        sub_ns = type("Args", (), {"prior_args": tail, "text": getattr(args, "text", False)})()
        return cmd_prior(sub_ns, _sink)
    if head == "svd":
        sub_ns = type("Args", (), {"svd_args": tail, "text": getattr(args, "text", False)})()
        return cmd_svd(sub_ns, _sink)
    if head == "rsm":
        sub_ns = type("Args", (), {"rsm_args": tail, "text": getattr(args, "text", False)})()
        return cmd_rsm(sub_ns, _sink)
    return _run_gm_cmd(
        args, "gm", "gm_args",
        require_sub=True,
        json_subs=frozenset({"spec", "ledger", "pyramids"}),
    )


def load_cached_operator_index(research_dir: str | Path | None = None) -> dict[str, dict[str, Any]] | None:
    """Return the workspace's cached operator index via ``gm_audit`` without launching a subprocess."""
    try:
        gm_audit = _import_gm_audit()
        return gm_audit.load_cached_operator_index(research_dir)
    except Exception:
        return None


def score_arms_prior(
    arms: list[dict[str, Any]],
    *,
    shared: dict[str, Any] | None = None,
    research_dir: str | Path | None = None,
    asof: str | None = None,
    exclude_alpha_ids: set[str] | frozenset[str] | None = None,
    registry_path: str | Path | None = None,
) -> list[dict[str, Any]] | None:
    """Score spec arms in memory using ``prior_ranker.score_arms`` when a trained (or point-in-time `< asof`) bundle exists."""
    try:
        prior_ranker, _, _ = _import_tools()
        return prior_ranker.score_arms(
            arms,
            shared=shared,
            research_dir=research_dir,
            asof=asof,
            exclude_alpha_ids=exclude_alpha_ids,
            registry_path=registry_path,
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Unified Main CLI App Resident Server: research_cli.py daemon {start,status,ping,reload}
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
    "alpha_book",
    "alpha_preflight",
    "alpha_readiness",
    "alphas",
    "benchmark",
    "book_marginal",
    "book_state",
    "breeding",
    "brief",
    "brief_ledger",
    "brief_memory",
    "buffer_cmd",
    "catalog",
    "consultant_scope",
    "crowd_proxy",
    "daemon",
    "description",
    "docs_reader",
    "epistemic",
    "exp_compare",
    "fast_wave",
    "harvest",
    "independence",
    "labs",
    "ledger",
    "ledger_analysis",
    "ledger_ask",
    "ledger_probe",
    "ledger_reports",
    "legs",
    "local_corr",
    "mechanisms",
    "mine",
    "osmosis",
    "pairs",
    "parser",
    "parser_groups",
    "parser_schema",
    "pnl_snapshot",
    "pp_budget",
    "presim_gate",
    "prune",
    "reference",
    "region_agnostic",
    "rules_snapshot",
    "selection",
    "sm_workers",
    "state_machine",
    "stats",
    "styles",
    "submission_planner",
    "superalpha",
    "themes",
    "validation",
    "wave_lineage",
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
    gm_audit = _import_gm_audit()
    warmed_modules += 4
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
    if stop_event is not None and stop_event.is_set():
        info["aborted"] = True
        return info
    try:
        gm_audit.warm_memory_caches(rdir)
        info["gm_audit"] = "warm"
    except Exception as exc:
        info["gm_audit"] = f"err:{exc}"
    info["warm_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return info


def _is_fast_control_req(req: dict[str, Any]) -> bool:
    """Return True for lock-free control probes that should bypass the CLI worker queue."""
    mode = str(req.get("mode") or "cli")
    tool = str(req.get("tool") or "")
    argv = [str(x) for x in (req.get("argv") or [])]
    if mode == "control" or tool in {"ping", "status"}:
        ctrl = tool or (argv[0] if argv else "status")
        return ctrl in {"ping", "status"}
    if mode == "cli" and not any(tok in {"-h", "--help"} for tok in argv):
        cmd_name, sub_name = extract_cmd_pair(argv)
        if cmd_name == "daemon" and sub_name == "ping":
            return True
    return False


def _control_data(
    ctrl: str,
    started_at: float,
    req_count: int,
    *,
    sock_path: Path | None = None,
    on_warm_info: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if ctrl == "ping":
        return {"pong": True}
    if ctrl == "status":
        return {
            "running": True,
            "pid": os.getpid(),
            "uptime_sec": round(time.time() - started_at, 1),
            "requests_served": req_count,
            "socket": str(sock_path if sock_path is not None else default_socket_path()),
        }
    if ctrl == "reload":
        from . import book_marginal, consultant_scope, local_corr
        prior_ranker, svd_orth_audit, _ = _import_tools()
        gm_audit = _import_gm_audit()
        prior_ranker.clear_memory_caches()
        svd_orth_audit.clear_memory_caches()
        gm_audit.clear_memory_caches()
        consultant_scope.clear_caches()
        book_marginal.clear_caches()
        local_corr.clear_caches()
        info = _warm_all()
        if on_warm_info is not None:
            on_warm_info(info)
        return {"reloaded": True, **info}
    raise CliError("INVALID_INPUT", f"unknown daemon socket control command: {ctrl!r}", "use ping, status, or reload")


def _parse_gm_text_fastpath(argv: list[str], cmd_name: str) -> tuple[str, str | None, list[str]] | None:
    """Return ``(tool_key, research_dir, sub_argv)`` for ``gm ... --text`` fast-path, or ``None``."""
    if cmd_name not in _CLI_ALIASES:
        return None
    has_text = False
    has_save = False
    for tok in argv:
        if tok == "--":
            break
        if tok == "--text":
            has_text = True
        elif tok == "--save" or tok.startswith("--save="):
            has_save = True
    if not has_text or has_save:
        return None

    rdir_arg = extract_research_dir_arg(argv)
    # Strip global envelope flags before `--`, drop the alias command token and `--text`.
    pre_dd: list[str] = []
    post_dd: list[str] = []
    seen_dd = False
    for tok in argv:
        if seen_dd:
            post_dd.append(tok)
        elif tok == "--":
            seen_dd = True
        else:
            pre_dd.append(tok)

    cleaned = _strip_cli_common_flags(pre_dd)
    sub_argv: list[str] = []
    dropped_cmd = False
    for tok in cleaned:
        if tok == "--text":
            continue
        if not dropped_cmd and tok == cmd_name:
            dropped_cmd = True
            continue
        sub_argv.append(tok)
    if post_dd:
        if not sub_argv:
            sub_argv = list(post_dd)
        else:
            sub_argv.append("--")
            sub_argv.extend(post_dd)
    tool_key = cmd_name
    if cmd_name == "gm" and sub_argv and sub_argv[0] in {"prior", "svd", "rsm"}:
        tool_key = sub_argv[0]
        sub_argv = sub_argv[1:]
    return tool_key, rdir_arg, sub_argv


def _dispatch_socket_req(
    req: dict[str, Any],
    started_at: float,
    req_count: int,
    *,
    sock_path: Path | None = None,
    rw_lock: cache_store.RWLock | None = None,
    on_warm_info: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[int, bytes, bytes]:
    mode = str(req.get("mode") or "cli")
    tool = str(req.get("tool") or "")
    argv = [str(x) for x in (req.get("argv") or [])]
    cwd = str(req.get("cwd") or "")

    if mode == "control" or tool in {"ping", "status", "reload"}:
        ctrl = tool or (argv[0] if argv else "status")
        if ctrl == "ping":
            return 0, b'{"ok":true,"command":"daemon","data":{"pong":true}}\n', b""
        if ctrl == "status":
            data = _control_data("status", started_at, req_count, sock_path=sock_path)
            out = {"ok": True, "command": "daemon", "data": data}
            return 0, (json.dumps(out, separators=(",", ":")) + "\n").encode("utf-8"), b""
        if ctrl == "reload":
            lock_cm = rw_lock.write_locked() if rw_lock is not None else contextlib.nullcontext()
            with lock_cm:
                data = _control_data(
                    "reload", started_at, req_count, sock_path=sock_path, on_warm_info=on_warm_info
                )
            out = {"ok": True, "command": "daemon", "data": data}
            return 0, (json.dumps(out, separators=(",", ":")) + "\n").encode("utf-8"), b""

    # Detect CLI-mode `daemon {ping,reload}` BEFORE taking any read lock so it never
    # self-connects or deadlocks on `_RWLock`.
    cmd_name = ""
    sub_name = ""
    cli_ctrl: str | None = None
    if mode != "tool":
        cmd_name, sub_name = extract_cmd_pair(argv)
        if (
            (cmd_name == "daemon" and sub_name in {"ping", "reload"})
            or (cmd_name == "app" and sub_name in {"ping", "status", "reload"})
        ):
            cli_ctrl = sub_name

    out_buf = io.StringIO()
    err_buf = io.StringIO()
    rc = 0
    is_help_flag = any(tok in {"-h", "--help"} for tok in argv)
    if cli_ctrl == "reload" and not is_help_flag:
        lock_cm = rw_lock.write_locked() if rw_lock is not None else contextlib.nullcontext()
    elif cli_ctrl in {"ping", "status"} or (cli_ctrl == "reload" and is_help_flag):
        lock_cm = contextlib.nullcontext()
    else:
        lock_cm = rw_lock.read_locked() if rw_lock is not None else contextlib.nullcontext()

    def _in_process_control(ctrl_name: str) -> dict[str, Any]:
        return _control_data(
            ctrl_name, started_at, req_count, sock_path=sock_path, on_warm_info=on_warm_info
        )

    cwd_cm = research_paths.scoped_cwd(cwd) if (cwd and os.path.isdir(cwd)) else contextlib.nullcontext()
    try:
        with lock_cm, cwd_cm, _capture_stdio(out_buf, err_buf):
            ctrl_tok = _IN_SERVER_CONTROL_VAR.set(_in_process_control) if mode != "tool" else None
            try:
                tool_map = _tool_dispatch_map()
                if mode == "tool":
                    fn = tool_map.get(tool) if tool in _TOOL_NAMES else None
                    if fn is not None:
                        rc = int(fn(argv))
                    else:
                        err_buf.write(f"Unknown tool: {tool}\n")
                        rc = 2
                else:
                    text_fast = _parse_gm_text_fastpath(argv, cmd_name)
                    if text_fast is not None:
                        tool_key, rdir_arg, sub_argv = text_fast
                        rdir_cm = (
                            research_paths.scoped_research_dir(rdir_arg)
                            if rdir_arg is not None
                            else contextlib.nullcontext()
                        )
                        with rdir_cm:
                            rc = int(tool_map[tool_key](sub_argv))
                    else:
                        from . import app as cli_app
                        rc = int(cli_app.main(argv))
            finally:
                if ctrl_tok is not None:
                    _IN_SERVER_CONTROL_VAR.reset(ctrl_tok)
    except SystemExit as se:
        rc = int(se.code) if isinstance(se.code, int) else (0 if se.code is None else 1)
    except Exception:
        err_buf.write(traceback.format_exc())
        rc = 1
    return rc, out_buf.getvalue().encode("utf-8"), err_buf.getvalue().encode("utf-8")


def _send_control(ctrl: str) -> dict[str, Any]:
    in_proc = _IN_SERVER_CONTROL_VAR.get()
    if in_proc is not None:
        return in_proc(ctrl)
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
        max_workers: int = DEFAULT_MAX_WORKERS,
        read_timeout: float = DEFAULT_READ_TIMEOUT,
        max_pending: int | None = None,
    ) -> None:
        """Configure a private Unix-socket server bound to *sock_path* (or default)."""
        self._sock_path_arg = Path(sock_path) if sock_path is not None else None
        self._resolved_sock_path: Path | None = None
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._check_existing_live = check_existing_live
        self._log_to_stderr = log_to_stderr
        self._interruptible_warm = interruptible_warm
        self._max_workers = max(1, int(max_workers))
        self._read_timeout = max(0.5, float(read_timeout))
        self._max_pending = max(self._max_workers, int(max_pending)) if max_pending is not None else max(8, self._max_workers * 4)
        self._lock = threading.RLock()
        self._rw_lock = cache_store.RWLock()
        self._srv: socket.socket | None = None
        self._owned_socket = False
        self._state = "starting"
        self._reason: str | None = None
        self._error: str | None = None
        self._started_at: float | None = None
        self._req_count = 0
        self._warm_info: dict[str, Any] = {}

    def _update_warm_info(self, info: dict[str, Any]) -> None:
        with self._lock:
            self._warm_info = dict(info)

    def _next_req_count(self) -> int:
        with self._lock:
            self._req_count += 1
            return self._req_count

    def status_snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of warm Unix-socket server health."""
        with self._lock:
            state = self._state
            resolved_path = self._resolved_sock_path
            req_count = self._req_count
            warm_info = dict(self._warm_info)
            reason = self._reason
            error = self._error
            max_workers = self._max_workers
        running = state == "ready" and not self._stop_event.is_set()
        snap: dict[str, Any] = {
            "enabled": True,
            "running": running,
            "state": state,
            "socket": str(resolved_path) if resolved_path is not None else None,
            "requests_served": req_count,
            "max_workers": max_workers,
        }
        if warm_info:
            if "warm_ms" in warm_info:
                snap["warm_ms"] = warm_info["warm_ms"]
            if "modules_warmed" in warm_info:
                snap["modules_warmed"] = warm_info["modules_warmed"]
        if reason:
            snap["reason"] = reason
        if error:
            snap["error"] = error
        return snap

    def record_error(self, message: str) -> None:
        """Record a startup or runtime error when running inside a background daemon thread."""
        with self._lock:
            self._state = "error"
            self._error = message

    def request_stop(self) -> None:
        """Lock-free stop trigger safe to invoke from POSIX signal handlers."""
        self._stop_event.set()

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
            with self._lock:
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
                with self._lock:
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

        with self._lock:
            self._state = "warming"
        warm_info = _warm_all(stop_event=self._stop_event) if self._interruptible_warm else _warm_all()
        with self._lock:
            self._warm_info = dict(warm_info) if isinstance(warm_info, dict) else {}
        if self._stop_event.is_set():
            with self._lock:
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
        srv.listen(min(64, max(16, self._max_pending)))
        srv.settimeout(0.5)

        conn_lock = threading.Lock()
        open_conns: set[socket.socket] = set()
        reading_conns: set[socket.socket] = set()
        pending_sem = threading.BoundedSemaphore(self._max_pending)

        def _close_quietly(conn: socket.socket) -> None:
            try:
                conn.close()
            except OSError:
                pass

        def _release_conn(conn: socket.socket) -> None:
            removed = False
            with conn_lock:
                reading_conns.discard(conn)
                if conn in open_conns:
                    open_conns.remove(conn)
                    removed = True
            _close_quietly(conn)
            if removed:
                pending_sem.release()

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

        started_at = self._started_at
        io_pool: ThreadPoolExecutor | None = None
        cli_pool: ThreadPoolExecutor | None = None

        with _installed_stdio_router():
            try:
                io_workers = max(4, self._max_workers)
                io_pool = ThreadPoolExecutor(
                    max_workers=io_workers,
                    thread_name_prefix="wqu-appsock-io",
                )
                cli_pool = ThreadPoolExecutor(
                    max_workers=self._max_workers,
                    thread_name_prefix="wqu-appsock-cli",
                )

                with self._lock:
                    if self._stop_event.is_set():
                        return {"stopped": True, "requests_served": self._req_count}
                    self._state = "ready"

                if self._log_to_stderr:
                    print(f"[wq_research_app] listening on {sock_path} (pid={os.getpid()})",
                          file=sys.stderr, flush=True)

                def _execute_and_reply(conn: socket.socket, req: dict[str, Any]) -> None:
                    header_sent = False
                    try:
                        req_num = self._next_req_count()
                        rc, out_b, err_b = _dispatch_socket_req(
                            req,
                            started_at,
                            req_num,
                            sock_path=sock_path,
                            rw_lock=self._rw_lock,
                            on_warm_info=self._update_warm_info,
                        )
                        header_sent = True
                        conn.sendall(struct.pack(HEADER_FORMAT, rc, len(out_b), len(err_b)))
                        if out_b:
                            conn.sendall(out_b)
                        if err_b:
                            conn.sendall(err_b)
                    except Exception as exc:
                        if not header_sent:
                            err_b = f"app server error: {exc}\n".encode()
                            try:
                                conn.sendall(struct.pack(HEADER_FORMAT, 1, 0, len(err_b)) + err_b)
                            except OSError:
                                pass
                    finally:
                        _release_conn(conn)

                def _handle_accepted(conn: socket.socket) -> None:
                    transferred = False
                    try:
                        try:
                            verify_peer_uid(conn)
                        except PermissionError:
                            return
                        deadline = time.monotonic() + self._read_timeout
                        conn.setblocking(False)
                        chunks: list[bytes] = []
                        total = 0
                        while True:
                            if self._stop_event.is_set():
                                return
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise TimeoutError("timed out waiting for request")
                            ready, _, _ = select.select([conn], [], [], min(0.25, remaining))
                            if not ready:
                                continue
                            try:
                                b = conn.recv(CHUNK_SIZE)
                            except BlockingIOError:
                                continue
                            if not b:
                                break
                            total += len(b)
                            if total > MAX_REQUEST_BYTES:
                                raise ValueError("request exceeds maximum size")
                            chunks.append(b)
                            if b"\n" in b:
                                break
                        conn.setblocking(True)
                        conn.settimeout(self._read_timeout)
                        raw = b"".join(chunks).split(b"\n", 1)[0]
                        if not raw or self._stop_event.is_set():
                            return
                        req = json.loads(raw.decode("utf-8"))
                        if not isinstance(req, dict):
                            raise ValueError("request payload must be a JSON object")
                        with conn_lock:
                            reading_conns.discard(conn)
                        if _is_fast_control_req(req):
                            transferred = True
                            _execute_and_reply(conn, req)
                        else:
                            assert cli_pool is not None
                            cli_pool.submit(_execute_and_reply, conn, req)
                            transferred = True
                    except Exception as exc:
                        if not self._stop_event.is_set():
                            err_b = f"app server error: {exc}\n".encode()
                            try:
                                conn.setblocking(True)
                                conn.settimeout(min(1.0, self._read_timeout))
                                conn.sendall(struct.pack(HEADER_FORMAT, 1, 0, len(err_b)) + err_b)
                            except OSError:
                                pass
                    finally:
                        if not transferred:
                            _release_conn(conn)

                while not self._stop_event.is_set():
                    try:
                        conn, _ = srv.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    if not pending_sem.acquire(blocking=False):
                        err_b = b"app server busy: max pending requests reached\n"
                        try:
                            conn.sendall(struct.pack(HEADER_FORMAT, 1, 0, len(err_b)) + err_b)
                        except OSError:
                            pass
                        _close_quietly(conn)
                        continue
                    with conn_lock:
                        open_conns.add(conn)
                        reading_conns.add(conn)
                    try:
                        io_pool.submit(_handle_accepted, conn)
                    except RuntimeError:
                        _release_conn(conn)
                        break
            finally:
                self.cleanup()
                # Interrupt only peers still waiting in request-read I/O so slowloris
                # connections wake immediately without severing active cli_pool replies.
                with conn_lock:
                    stalled_readers = list(reading_conns)
                for conn in stalled_readers:
                    try:
                        conn.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                if io_pool is not None:
                    io_pool.shutdown(wait=True, cancel_futures=True)
                if cli_pool is not None:
                    cli_pool.shutdown(wait=True, cancel_futures=True)
                # Explicitly close any sockets whose queued futures were cancelled on shutdown.
                with conn_lock:
                    leftover = list(open_conns)
                for conn in leftover:
                    _release_conn(conn)
                with self._lock:
                    if self._state not in {"skipped", "error"}:
                        self._state = "stopped"
                    served = self._req_count
        return {"stopped": True, "requests_served": served}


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
        server.request_stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    return server.serve_forever()
