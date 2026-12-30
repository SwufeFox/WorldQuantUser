"""Resident single-writer daemon, HTTP loopback IPC, and non-blocking CLI handlers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import cache
import hmac
import ipaddress
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse

import cache_store
import machine_lib as ml
import simulation_slots
import workspace_db

from . import state_machine
from .runtime import CliError

_PRIORITY_MAP = {
    "AUTO_CANCELLING": 0,
    "AUTO_SUBMITTING": 1,
    "AUTO_BUFFER": 2,
    "AUTO_HYDRATE_PNL": 6,
    "AUTO_PREFLIGHT": 8,
}
_WORKER_STALL_SECONDS = 120.0
_MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024
_WORK_LANES = ("quick_dispatch", "quick_recovery", "preflight", "pnl_hydration",
               "full_validation", "maintenance")


class _PayloadTooLargeError(CliError):
    """Raised when an HTTP request body exceeds ``_MAX_REQUEST_BODY_BYTES``."""


def _full_waiting_for_correlation(doc):
    sched = doc.get("sched")
    if isinstance(sched, dict) and "full_waiting_for_correlation" in sched:
        return bool(sched["full_waiting_for_correlation"])
    from . import sm_workers

    error = doc.get("last_error") or {}
    code = error.get("code")
    return (sm_workers._full_production_correlation_unresolved(doc)
            or code == "CORRELATION_PENDING"
            or (code == "SERVICE_ERROR"
                and str(error.get("message") or "").startswith("self-correlation stayed empty")))


def _run_priority(doc):
    st = doc.get("state")
    if st == "AUTO_PREFLIGHT" and _is_full_simulation(doc):
        return 7
    if st in _PRIORITY_MAP:
        return _PRIORITY_MAP[st]
    sched = doc.get("sched") if isinstance(doc.get("sched"), dict) else None
    if st == "AUTO_FULL_VALIDATE":
        if _full_waiting_for_correlation(doc):
            return 6
        has_full = bool(sched["has_full_records"]) if sched and "has_full_records" in sched else bool(doc.get("full_records"))
        return 3 if has_full else 5
    if st == "AUTO_QUICK_SIM":
        if sched and "quick_recovering" in sched:
            recovering = bool(sched["quick_recovering"])
        else:
            from . import sm_workers

            accepted = ((doc.get("execution") or {}).get("accepted") or 0)
            recovering = accepted > 0 or any(sm_workers._has_acceptance_receipt(record) for record in doc.get("records") or ())
        if recovering:
            return 4
        return 6 if _is_full_simulation(doc) else 7
    return 99


def _is_full_simulation(doc):
    sched = doc.get("sched")
    if isinstance(sched, dict) and "is_full_simulation" in sched:
        return bool(sched["is_full_simulation"])
    arms = doc.get("arms") or []
    return bool(arms and (arms[0].get("settings") or {}).get("simulationMode") == "FULL")


def _work_lane(doc):
    state = doc.get("state")
    if state == "AUTO_PREFLIGHT":
        return "preflight"
    if state == "AUTO_HYDRATE_PNL":
        return "pnl_hydration"
    if state == "AUTO_FULL_VALIDATE" and not _full_waiting_for_correlation(doc):
        return "full_validation"
    if state == "AUTO_QUICK_SIM":
        sched = doc.get("sched") if isinstance(doc.get("sched"), dict) else None
        if not _is_full_simulation(doc):
            if sched and "quick_has_recovery_work" in sched:
                return "quick_recovery" if sched["quick_has_recovery_work"] else "quick_dispatch"
            from . import sm_workers

            records = doc.get("records") or []
            return "quick_recovery" if sm_workers._quick_has_recovery_work(records) else "quick_dispatch"
        if sched and "all_records_accepted" in sched:
            return "maintenance" if sched["all_records_accepted"] else "quick_dispatch"
        from . import sm_workers

        records = doc.get("records") or []
        if records and all(sm_workers._has_acceptance_receipt(record) for record in records):
            return "maintenance"
        return "quick_dispatch"
    return "maintenance"


def _run_order(doc):
    created = doc.get("created_at") or ""
    last_turn = doc.get("updated_at") if _work_lane(doc) in {
        "quick_recovery", "maintenance", "full_validation",
    } else None
    return _run_priority(doc), last_turn or created, created, doc["run_id"]


def _preflight_buffer_full(active, limit):
    def _not_submitted(doc):
        sched = doc.get("sched")
        if isinstance(sched, dict) and "not_submitted" in sched:
            return int(sched["not_submitted"] or 0)
        return int((doc.get("execution") or {}).get("not_submitted") or 0)

    return limit > 0 and sum(
        _not_submitted(doc)
        for doc in active if doc["state"] == "AUTO_QUICK_SIM" and not _is_full_simulation(doc)
    ) >= limit


def _queue_counts(engine):
    counts = workspace_db.run_counts(research_dir=engine.root)
    return {"counts_by_state": counts,
            "actionable_total": sum(counts.get(state, 0) for state in state_machine.GATE_STATES),
            "active_auto_total": sum(counts.get(state, 0) for state in state_machine.AUTO_STATES)}


def _request_integer(value, name, *, minimum=0, maximum=sys.maxsize):
    if isinstance(value, bool):
        raise CliError("INVALID_INPUT", f"{name} must be an integer", f"send an integer for {name}")
    try:
        integer = int(value)
    except (TypeError, ValueError) as exc:
        raise CliError("INVALID_INPUT", f"{name} must be an integer", f"send an integer for {name}") from exc
    if not minimum <= integer <= maximum:
        raise CliError("INVALID_INPUT", f"{name} must be between {minimum} and {maximum}",
                       f"send an integer in the supported range for {name}")
    return integer


def _wait_seconds(value):
    try:
        seconds = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        seconds = math.nan
    if not math.isfinite(seconds) or seconds < 0:
        raise CliError("INVALID_INPUT", "max_wait_seconds must be a finite non-negative number",
                       "send a numeric wait duration in seconds")
    return min(seconds, 60.0)


def _gate_ready(engine, *, run_id=None, gate=None):
    if run_id is not None:
        st = workspace_db.get_run_state(run_id, research_dir=engine.root)
        if st is None:
            return {"ready": True, "reason": "not_found", "run": None}
        if st in (state_machine.GATE_STATES | state_machine.TERMINAL_STATES) and (gate is None or st == gate):
            try:
                doc = engine.load_run_raw(run_id)
            except CliError as exc:
                if exc.code != "NOT_FOUND":
                    raise
                return {"ready": True, "reason": "not_found", "run": None}
            return {"ready": True, "reason": "target_reached", "run": engine.read_run_view(doc, tool="wait")}
        return None
    gates = state_machine.GATE_STATES if gate is None else (state_machine.GATE_STATES & {gate})
    if not workspace_db.has_gate_run(gates, research_dir=engine.root):
        return None
    inbox = engine.inbox(gate=gate)
    if inbox["actionable"]:
        return {"ready": True, "reason": "gate_ready", "inbox": inbox}
    return None


class DaemonServer:
    """Single-writer resident daemon driving the persistent state machine over loopback HTTP."""

    def __init__(self, engine, *, host="127.0.0.1", port=0, session_factory=None,
                 enable_app_socket=False, app_socket_path=None):
        """Bind *engine* to a daemon instance ready to serve on *host*:*port*."""
        self.engine = engine
        self.host = host
        self.port = port
        self.session_factory = session_factory or ml.load_session
        self.enable_app_socket = bool(enable_app_socket)
        self.app_socket_path = Path(app_socket_path) if app_socket_path else None
        self.token = secrets.token_hex(32)
        self.lock_path = engine.daemon_dir / "daemon.lock"
        self.endpoint_path = engine.daemon_dir / "endpoint.json"
        self._stop_event = threading.Event()
        self._wake_cond = threading.Condition()
        self._gate_cond = threading.Condition()
        self._gate_seq = 0
        self._lock_ctx = None
        self._store_ctx = None
        self._httpd = None
        self._http_thread = None
        self._worker_thread = None
        self._app_socket = None
        self._app_socket_thread = None
        self._last_reconcile = 0.0
        self._last_error = None
        self._started_at = None
        self._worker_activities = {}
        self._worker_halt_reason = None
        self._last_step_finished_at = None
        self._last_run_error = None

    def start(self):
        """Acquire daemon lock, start HTTP + scheduler threads, and publish endpoint.json."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        if self._httpd is not None:
            return self.endpoint_info()
        self._lock_ctx = cache_store.file_lock(self.lock_path, timeout=0)
        try:
            self._lock_ctx.__enter__()
        except cache_store.LockTimeout as exc:
            self._lock_ctx = None
            raise CliError("SESSION_BUSY", "another daemon already owns this research directory",
                           "run `research_cli.py daemon status` or `daemon stop` before starting another") from exc

        server_ref = self

        class _DaemonHTTPServer(ThreadingHTTPServer):
            request_queue_size = 64
            daemon_threads = True

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 10.0

            def log_message(self, format, *args):  # noqa: A002 - silence stderr HTTP access logs
                return

            def _send(self, status, payload):
                raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                if self.close_connection:
                    self.send_header("Connection", "close")
                try:
                    self.end_headers()
                    self.wfile.write(raw)
                except ConnectionError:
                    self.close_connection = True

            def _authorized(self):
                header = self.headers.get("Authorization") or ""
                expected = f"Bearer {server_ref.token}"
                return hmac.compare_digest(header.encode("utf-8"), expected.encode("utf-8"))

            def _read_json(self):
                raw_length = self.headers.get("Content-Length", "0")
                try:
                    length = _request_integer(raw_length, "Content-Length", maximum=_MAX_REQUEST_BODY_BYTES)
                except CliError as exc:
                    self.close_connection = True
                    try:
                        parsed_length = int(raw_length) if not isinstance(raw_length, bool) else None
                    except (TypeError, ValueError):
                        parsed_length = None
                    if parsed_length is not None and parsed_length > _MAX_REQUEST_BODY_BYTES:
                        raise _PayloadTooLargeError(exc.code, exc.message, exc.hint, details=exc.details) from exc
                    raise
                if length == 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except ValueError as exc:
                    raise CliError("INVALID_INPUT", f"invalid request JSON: {exc}",
                                   "send a valid JSON object body") from exc
                if not isinstance(data, dict):
                    raise CliError("INVALID_INPUT", "request body must be a JSON object",
                                   "send a JSON object body")
                return data

            _UNKNOWN_ROUTE = object()

            def _dispatch_request(self, route_handler):
                if not self._authorized():
                    self._send(403, {"ok": False, "error": {
                        "code": "ACCESS_DENIED", "message": "invalid or missing bearer token",
                        "hint": "use endpoint credentials from daemon/endpoint.json"}})
                    return
                parsed = urllib.parse.urlsplit(self.path)
                try:
                    data = route_handler(parsed)
                    if data is self._UNKNOWN_ROUTE:
                        self._send(404, {"ok": False, "error": {
                            "code": "NOT_FOUND", "message": f"unknown route {parsed.path}",
                            "hint": "inspect daemon API routes in research_cli.py help"}})
                    else:
                        self._send(200, {"ok": True, "data": data})
                except _PayloadTooLargeError as exc:
                    self._send(413, {"ok": False, "error": {
                        "code": exc.code, "message": exc.message, "hint": exc.hint, "details": exc.details}})
                except CliError as exc:
                    status = 404 if exc.code == "NOT_FOUND" else 400
                    self._send(status, {"ok": False, "error": {
                        "code": exc.code, "message": exc.message, "hint": exc.hint, "details": exc.details}})
                except Exception as exc:  # noqa: BLE001
                    self._send(500, {"ok": False, "error": {
                        "code": "SERVICE_ERROR", "message": f"{type(exc).__name__}: {exc}",
                        "hint": "inspect daemon status or restart the daemon"}})

            def do_GET(self):  # noqa: N802
                def _route(parsed):
                    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                    if parsed.path == "/v1/health":
                        running = not server_ref._stop_event.is_set()
                        return {"running": running, "server_running": running, "pid": os.getpid()}
                    if parsed.path == "/v1/status":
                        return server_ref.status_snapshot()
                    if parsed.path == "/v1/inbox":
                        gate = qs.get("gate", [None])[0] or None
                        limit = _request_integer(qs.get("limit", ["20"])[0], "limit", minimum=1)
                        return server_ref.engine.inbox(gate=gate, limit=limit)
                    if parsed.path == "/v1/runs":
                        st = qs.get("state", [None])[0] or None
                        limit = _request_integer(qs.get("limit", ["50"])[0], "limit", minimum=1)
                        prefix = qs.get("prefix", [None])[0] or None
                        flat = str(qs.get("flat", ["0"])[0]).lower() in {"1", "true", "yes"}
                        return server_ref.engine.list_runs(state=st, limit=limit, prefix=prefix, flat=flat)
                    if parsed.path == "/v1/inspect":
                        run_id = qs.get("run_id", [None])[0]
                        arm = qs.get("arm", [None])[0] or None
                        return server_ref.engine.inspect_run(run_id, arm_label=arm)
                    return self._UNKNOWN_ROUTE

                self._dispatch_request(_route)

            def do_POST(self):  # noqa: N802
                def _route(parsed):
                    body = self._read_json()
                    if parsed.path == "/v1/propose":
                        view = server_ref.engine.propose(body.get("spec"), source_path=body.get("source_path"))
                        server_ref.notify_work()
                        return view
                    if parsed.path == "/v1/promote":
                        view = server_ref.engine.promote_wave_candidates(body)
                        server_ref.notify_work()
                        server_ref.notify_gate()
                        return view
                    if parsed.path == "/v1/act":
                        view = server_ref.engine.act(body.get("run_id"), body.get("action"), body.get("params"))
                        server_ref.notify_work()
                        if view.get("state") in (state_machine.GATE_STATES | state_machine.TERMINAL_STATES):
                            server_ref.notify_gate()
                        return view
                    if parsed.path == "/v1/cancel":
                        view = server_ref.engine.cancel(body.get("run_id"), reason=body.get("reason"))
                        server_ref.notify_work()
                        server_ref.notify_gate()
                        return view
                    if parsed.path == "/v1/config":
                        cfg = server_ref.engine.update_config(body)
                        server_ref.notify_work()
                        return cfg
                    if parsed.path == "/v1/wait":
                        return server_ref.wait_for_gate(
                            run_id=body.get("run_id"),
                            gate=body.get("gate"),
                            max_wait_seconds=body.get("max_wait_seconds", 30.0),
                        )
                    if parsed.path == "/v1/stop":
                        server_ref._stop_event.set()
                        server_ref.notify_work()
                        server_ref.notify_gate()
                        return {"stopping": True, "pid": os.getpid()}
                    return self._UNKNOWN_ROUTE

                self._dispatch_request(_route)

        try:
            store = workspace_db.keepalive(self.engine.root)
            store.__enter__()
            self._store_ctx = store
            self.engine.backfill_sched_metadata(states=state_machine.AUTO_STATES)
            self._httpd = _DaemonHTTPServer((self.host, self.port), _Handler)
            self.port = self._httpd.server_address[1]
            self._started_at = time.time()
            cache_store.write_json_atomic(self.endpoint_path, self.endpoint_info(), mode=0o600)
            self._http_thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="wqu-daemon-http")
            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True, name="wqu-daemon-worker")
            self._http_thread.start()
            self._worker_thread.start()
            if self.enable_app_socket:
                self._start_app_socket()
            return self.endpoint_info()
        except Exception:
            self.stop()
            raise

    def _start_app_socket(self):
        from . import gm_suite

        app_srv = gm_suite.WarmAppSocketServer(
            sock_path=self.app_socket_path,
            stop_event=self._stop_event,
            check_existing_live=True,
            log_to_stderr=False,
            interruptible_warm=True,
        )
        self._app_socket = app_srv

        def _serve_warm():
            try:
                app_srv.serve_forever()
            except Exception as exc:  # noqa: BLE001
                app_srv.record_error(f"{type(exc).__name__}: {exc}")

        self._app_socket_thread = threading.Thread(target=_serve_warm, daemon=True, name="wqu-daemon-appsock")
        self._app_socket_thread.start()

    def endpoint_info(self):
        """Return endpoint descriptor dictionary written to ``endpoint.json``."""
        return {
            "pid": os.getpid(),
            "host": self.host,
            "port": self.port,
            "token": self.token,
            "research_dir": str(self.engine.root),
            "started_at": self._started_at,
        }

    def status_snapshot(self):
        """Report the HTTP listener, scheduler health and lightweight queue counts."""
        server_running = not self._stop_event.is_set()
        worker_alive = self._worker_thread is not None and self._worker_thread.is_alive()
        now = time.monotonic()
        activities = self._worker_activities
        lanes = {}
        for lane in _WORK_LANES:
            activity = dict(activities.get(lane) or {})
            age = now - activity.pop("monotonic_started_at") if activity else None
            lanes[lane] = {
                **activity, "state": ("idle" if age is None else
                                     "stalled" if age >= _WORKER_STALL_SECONDS else "working"),
                "step_elapsed_seconds": round(age, 2) if age is not None else None,
                "started_times": simulation_slots.time_zones(activity.get("started_at")),
            }
        representative = next((item for state in ("working", "stalled") for item in lanes.values()
                               if item["state"] == state), {})
        last_step_finished_at = self._last_step_finished_at
        worker_state = "idle"
        if self._worker_halt_reason:
            worker_state = "blocked"
        elif not worker_alive:
            worker_state = "stopped"
        elif representative:
            worker_state = representative["state"]
        app_socket_info = (
            self._app_socket.status_snapshot()
            if self._app_socket is not None
            else {"enabled": False, "running": False, "state": "disabled"}
        )
        return {
            "running": server_running and worker_alive and worker_state not in {"blocked", "stalled"},
            "server_running": server_running,
            "pid": os.getpid(),
            "host": self.host,
            "port": self.port,
            "research_dir": str(self.engine.root),
            "uptime_seconds": round(time.time() - self._started_at, 2) if self._started_at else 0.0,
            "config": self.engine.load_config(),
            "quota": state_machine._read_latest_quota_snapshot(self.engine.root),
            **_queue_counts(self.engine),
            "last_error": self._last_error,
            "app_socket": app_socket_info,
            "worker": {**representative, "alive": worker_alive, "state": worker_state, "lanes": lanes,
                       "step_elapsed_seconds": representative.get("step_elapsed_seconds"),
                       "started_times": representative.get("started_times"),
                       "last_step_finished_at": last_step_finished_at,
                       "last_step_finished_times": simulation_slots.time_zones(last_step_finished_at),
                       "last_run_error": self._last_run_error, "halt_reason": self._worker_halt_reason},
        }

    def notify_work(self):
        """Wake the background scheduler immediately."""
        with self._wake_cond:
            self._wake_cond.notify_all()

    def notify_gate(self):
        """Wake any caller blocked in ``/v1/wait``."""
        with self._gate_cond:
            self._gate_seq += 1
            self._gate_cond.notify_all()

    def wait_for_gate(self, *, run_id=None, gate=None, max_wait_seconds=30.0):
        """Block up to *max_wait_seconds* (capped at 60s) until a matching gate/terminal event arrives."""
        deadline = time.monotonic() + _wait_seconds(max_wait_seconds)
        while True:
            with self._gate_cond:
                seen_seq = self._gate_seq
            hit = _gate_ready(self.engine, run_id=run_id, gate=gate)
            if hit is not None:
                return {"woken": True, **hit}
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self._stop_event.is_set():
                break
            with self._gate_cond:
                if self._stop_event.is_set():
                    break
                if self._gate_seq != seen_seq:
                    continue
                self._gate_cond.wait(timeout=min(remaining, 1.0))
        return {
            "woken": False,
            "reason": "timeout",
            "inbox": self.engine.inbox(gate=gate),
        }

    def _worker_loop(self):
        from . import sm_workers

        pending = {}

        def start(lane, phase, action, run_id=None):
            activity = {"phase": phase, "started_at": time.time(),
                        "monotonic_started_at": time.monotonic()}
            if run_id is not None:
                activity["run_id"] = run_id
            self._worker_activities = {**self._worker_activities, lane: activity}
            args = (self.engine, self.session_factory) if run_id is None else (self.engine, run_id, self.session_factory)
            future = pool.submit(action, *args)
            pending[lane] = future, phase, run_id
            future.add_done_callback(lambda _future: self.notify_work())

        try:
            with ThreadPoolExecutor(max_workers=len(_WORK_LANES), thread_name_prefix="wqu-step") as pool:
                while not self._stop_event.is_set():
                    sleep_sec = 1.0
                    try:
                        for lane, (future, phase, run_id) in tuple(pending.items()):
                            if not future.done():
                                continue
                            pending.pop(lane)
                            self._worker_activities = {k: v for k, v in self._worker_activities.items() if k != lane}
                            self._last_step_finished_at = time.time()
                            self._handle_step_result(future, phase, run_id)
                        if self._worker_halt_reason:
                            return

                        now = time.time()
                        config = self.engine.load_config()
                        interval = int(config.get("reconcile_interval_seconds", 300))
                        if ("maintenance" not in pending and interval > 0
                                and now - self._last_reconcile >= interval):
                            self._last_reconcile = now
                            start("maintenance", "reconcile_slots", sm_workers.reconcile_orphan_slots)

                        if len(pending) < len(_WORK_LANES):
                            claimed = {run_id for _, _, run_id in pending.values()}
                            active = self.engine.iter_schedulable_runs(states=state_machine.AUTO_STATES)
                            buffer_full = _preflight_buffer_full(active, config.get("preflight_ready_arms", 0))
                            active.sort(key=_run_order)
                            for doc in active:
                                lane, run_id = _work_lane(doc), doc["run_id"]
                                if lane in pending or run_id in claimed or self._stop_event.is_set():
                                    continue
                                if buffer_full and lane == "preflight" and not _is_full_simulation(doc):
                                    continue
                                wake_at = doc.get("next_wake_at")
                                if wake_at is None or wake_at <= now:
                                    start(lane, doc["state"], sm_workers.advance_run_once, run_id)
                                else:
                                    sleep_sec = min(sleep_sec, max(0.05, wake_at - now))
                    except Exception as exc:  # noqa: BLE001
                        self._last_error = f"worker: {type(exc).__name__}: {exc}"

                    with self._wake_cond:
                        if not self._stop_event.is_set() and not any(future.done() for future, _, _ in pending.values()):
                            self._wake_cond.wait(timeout=sleep_sec)
        finally:
            self._worker_activities = {}

    def _handle_step_result(self, future, phase, run_id):
        try:
            after = future.result()
        except ml.CaptchaRequired as exc:
            self._worker_halt_reason = exc.code
            self._last_error = f"{exc.code}: {exc}"
            return
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{phase}: {type(exc).__name__}: {exc}"
            return
        if run_id is None:
            return
        error = after.get("last_error") or {}
        if error:
            self._last_run_error = {"run_id": run_id, **error}
        if error.get("code") == "AUTH_CAPTCHA":
            self._worker_halt_reason = error["code"]
            self._last_error = f"AUTH_CAPTCHA: {error['message']}"
        if after.get("state") != phase:
            self.notify_gate()

    def stop(self):
        """Stop HTTP, warm app socket, and worker, then unpublish endpoint and release ownership."""
        if self._lock_ctx is None:
            return
        self._stop_event.set()
        if self._app_socket is not None:
            self._app_socket.stop()
        self.notify_work()
        self.notify_gate()
        if self._httpd is not None:
            if self._http_thread is not None and self._http_thread.is_alive():
                self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._worker_thread is not None and self._worker_thread.ident is not None \
                and self._worker_thread is not threading.current_thread():
            # Retain ownership until the current step has saved its final transition.
            self._worker_thread.join()
        if self._app_socket_thread is not None and self._app_socket_thread.ident is not None \
                and self._app_socket_thread is not threading.current_thread():
            self._app_socket_thread.join(timeout=2.0)
        if self._app_socket is not None:
            self._app_socket.cleanup()
        try:
            try:
                if self._store_ctx is not None:
                    self._store_ctx.__exit__(None, None, None)
                    self._store_ctx = None
            finally:
                cache_store.remove(self.endpoint_path)
        finally:
            if self._lock_ctx is not None:
                try:
                    self._lock_ctx.__exit__(None, None, None)
                finally:
                    self._lock_ctx = None


@cache
def _loopback_opener():
    from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

    class _NoRedirectHandler(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            raise urllib.error.HTTPError(
                req.full_url, code, f"HTTP redirects are disabled ({msg})", headers, fp,
            )

    return build_opener(ProxyHandler({}), _NoRedirectHandler())


def _validate_endpoint(endpoint):
    if not isinstance(endpoint, dict):
        raise CliError("INVALID_INPUT", "daemon endpoint must be a JSON object",
                       "restart the daemon to regenerate daemon/endpoint.json")
    host = endpoint.get("host")
    if not isinstance(host, str):
        raise CliError("INVALID_INPUT", "daemon endpoint host must be a loopback IP address",
                       "restart the daemon to regenerate daemon/endpoint.json")
    try:
        addr = ipaddress.ip_address(host)
    except ValueError as exc:
        raise CliError("INVALID_INPUT", f"daemon endpoint host {host!r} is not a valid IP address",
                       "use a loopback IP address such as 127.0.0.1 or ::1") from exc
    if not addr.is_loopback:
        raise CliError("INVALID_INPUT", f"daemon endpoint host {host!r} is not a loopback address",
                       "restrict daemon IPC to loopback addresses such as 127.0.0.1 or ::1")
    port = endpoint.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise CliError("INVALID_INPUT", f"daemon endpoint port {port!r} must be an integer between 1 and 65535",
                       "restart the daemon to regenerate daemon/endpoint.json")
    token = endpoint.get("token")
    if not isinstance(token, str) or not token or "\r" in token or "\n" in token:
        raise CliError("INVALID_INPUT", "daemon endpoint token must be a non-empty single-line string",
                       "restart the daemon to regenerate daemon/endpoint.json")
    formatted_host = f"[{addr.compressed}]" if addr.version == 6 else addr.compressed
    return formatted_host, port, token


def _read_endpoint(engine):
    path = engine.daemon_dir / "endpoint.json"
    info, err = cache_store.load_json(path)
    if err or not isinstance(info, dict):
        return None
    try:
        _validate_endpoint(info)
    except CliError:
        return None
    return info


def _raise_daemon_error(payload, *, default_message, default_hint, cause=None):
    err = (payload.get("error") or {}) if isinstance(payload, dict) else {}
    if not isinstance(err, dict):
        err = {}
    cli_exc = CliError(
        err.get("code") or "SERVICE_ERROR",
        err.get("message") or default_message,
        err.get("hint") or default_hint,
        details=err.get("details"),
    )
    if cause is not None:
        raise cli_exc from cause
    raise cli_exc


def _http_call(endpoint, method, path, body=None, timeout=10.0):
    from urllib.request import Request

    host, port, token = _validate_endpoint(endpoint)
    url = f"http://{host}:{port}{path}"
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", "application/json; charset=utf-8")
    try:
        with _loopback_opener().open(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except ValueError as jexc:
            raise CliError("SERVICE_ERROR", f"daemon returned HTTP {exc.code}: {raw[:120]}",
                           "run `research_cli.py daemon status` to inspect daemon health") from jexc
        _raise_daemon_error(
            payload,
            default_message=f"daemon HTTP {exc.code}",
            default_hint="inspect daemon error details or run `research_cli.py daemon status`",
            cause=exc,
        )
    if not isinstance(payload, dict) or not payload.get("ok"):
        _raise_daemon_error(
            payload,
            default_message="daemon rejected request",
            default_hint="inspect daemon logs and `research_cli.py daemon status`",
        )
    return payload["data"]


def _spawn_detached_daemon(engine):
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(repo_root / "research_cli.py"), "--research-dir", str(engine.root), "daemon", "_serve"]
    env = {**os.environ, "BRAIN_RESEARCH_DIR": str(engine.root)}
    kwargs = {
        "cwd": str(repo_root),
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def _resolve_daemon_app_socket(engine):
    from . import app_socket

    if str(os.environ.get("WQU_DISABLE_WARM_SOCKET", "")).strip().lower() in {"1", "true", "yes"}:
        return False, None
    explicit = os.environ.get(app_socket.SOCKET_ENV_VAR)
    if explicit:
        return True, Path(explicit)
    if os.environ.get("WQU_OFFLINE_TEST_WORKSPACE"):
        candidate = engine.daemon_dir / app_socket.DAEMON_SOCKET_NAME
        if app_socket._path_fits_sun_path(str(candidate)):
            return True, candidate
        return False, None
    return True, None


def _probe_endpoint(engine):
    endpoint = _read_endpoint(engine)
    if endpoint is not None:
        try:
            status = _http_call(endpoint, "GET", "/v1/health", timeout=1.0)
        except CliError as exc:
            if exc.code != "NOT_FOUND":
                return None
            try:
                status = _http_call(endpoint, "GET", "/v1/status", timeout=1.0)
            except (OSError, CliError):
                return None
        except OSError:
            return None
        if status.get("server_running", status.get("running")):
            return endpoint
    return None


def _spawn_and_wait(engine, timeout=15.0):
    deadline = time.monotonic() + timeout
    try:
        with cache_store.file_lock(engine.daemon_dir / "startup.lock", timeout=timeout):
            endpoint = _probe_endpoint(engine)
            if endpoint is not None:
                return endpoint
            proc = _spawn_detached_daemon(engine)
            while time.monotonic() < deadline:
                endpoint = _probe_endpoint(engine)
                if endpoint is not None:
                    return endpoint
                if proc.poll() is not None:
                    # A daemon launched elsewhere may own the lock and still be starting.
                    try:
                        with cache_store.file_lock(engine.daemon_dir / "daemon.lock", timeout=0):
                            return _probe_endpoint(engine)
                    except cache_store.LockTimeout:
                        pass
                time.sleep(0.05)
    except cache_store.LockTimeout:
        return _probe_endpoint(engine)
    return None


def _live_endpoint_or_none(engine, *, autostart=True):
    endpoint = _probe_endpoint(engine)
    if endpoint is not None or not autostart or os.environ.get("WQU_OFFLINE_TEST_WORKSPACE"):
        return endpoint
    return _spawn_and_wait(engine)


def _engine_for_args(args):
    return state_machine.StateMachineEngine(getattr(args, "research_dir", None))


def cmd_daemon_start(args, _sink):
    """Ensure the resident single-writer daemon is running for this research directory."""
    engine = _engine_for_args(args)
    ep = _live_endpoint_or_none(engine, autostart=False)
    if ep is None:
        # Force explicit single spawn even inside test workspaces when `daemon start` is invoked directly.
        ep = _spawn_and_wait(engine, timeout=15.0)
    if ep is None:
        raise CliError("SERVICE_ERROR", "daemon failed to become ready within 15 seconds",
                       f"check permissions on {engine.daemon_dir} and retry `daemon start`")
    return _http_call(ep, "GET", "/v1/status", timeout=2.0)


def cmd_daemon_stop(args, _sink):
    """Stop the resident daemon for this research directory cleanly."""
    engine = _engine_for_args(args)
    ep = _read_endpoint(engine)
    if ep is None:
        return {"running": False, "stopped": False, "reason": "not_running"}
    try:
        res = _http_call(ep, "POST", "/v1/stop", body={}, timeout=2.0)
        deadline = time.monotonic() + 3.0
        while _read_endpoint(engine) == ep:
            if time.monotonic() >= deadline:
                return {"running": True, "stopped": False, **res}
            time.sleep(0.05)
        return {"running": False, "stopped": True, **res}
    except OSError:
        try:
            with cache_store.file_lock(engine.daemon_dir / "daemon.lock", timeout=0):
                if _read_endpoint(engine) == ep:
                    cache_store.remove(engine.daemon_dir / "endpoint.json")
        except cache_store.LockTimeout as exc:
            raise CliError("SESSION_BUSY", "daemon is starting, stopping, or temporarily unreachable",
                           "retry `research_cli.py daemon stop` once the daemon responds") from exc
        return {"running": False, "stopped": False, "reason": "stale_endpoint_cleared"}


def cmd_daemon_status(args, _sink):
    """Return live daemon status when running, or offline state summary when stopped."""
    engine = _engine_for_args(args)
    ep = _read_endpoint(engine)
    timed_out = False
    if ep is not None:
        try:
            return _http_call(ep, "GET", "/v1/status", timeout=args.timeout)
        except (OSError, CliError) as exc:
            cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            timed_out = isinstance(cause, TimeoutError)
    worker_state = "unreachable" if ep is not None else "stopped"
    if timed_out:
        worker_state = "status_read_timeout"
    return {
        "running": None if timed_out else False,
        "server_running": None if ep is not None else False,
        "research_dir": str(engine.root),
        "config": engine.load_config(),
        "quota": state_machine._read_latest_quota_snapshot(engine.root),
        **_queue_counts(engine),
        "worker": {"state": worker_state},
        **({"status_read_timeout": True, "status_timeout_seconds": args.timeout} if timed_out else {}),
    }


def cmd_daemon_config(args, _sink):
    """Inspect or update daemon scheduling parameters (quota floor, concurrency, backoff)."""
    engine = _engine_for_args(args)
    updates = {}
    for key in ("quota_floor", "concurrency", "multi_size", "max_unchanged_defers", "self_corr_wait_seconds",
                "reconcile_interval_seconds", "preflight_ready_arms", "max_pending_gates"):
        val = getattr(args, key, None)
        if val is not None:
            updates[key] = val
    ep = _live_endpoint_or_none(engine, autostart=False)
    if updates:
        if ep is not None:
            return _http_call(ep, "POST", "/v1/config", body=updates, timeout=2.0)
        return engine.update_config(updates)
    if ep is not None:
        return _http_call(ep, "GET", "/v1/status", timeout=2.0)["config"]
    return engine.load_config()


def cmd_daemon_serve(args, _sink):
    """Foreground daemon server entry point invoked by ``daemon start``."""
    import signal

    engine = _engine_for_args(args)
    enable_app_socket, app_socket_path = _resolve_daemon_app_socket(engine)
    server = DaemonServer(engine, enable_app_socket=enable_app_socket, app_socket_path=app_socket_path)

    def _handle_stop(_sig, _frame):
        server._stop_event.set()
        server.notify_work()
        server.notify_gate()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handle_stop)
        except (OSError, ValueError):
            pass

    info = server.start()
    try:
        while not server._stop_event.is_set():
            server._stop_event.wait(timeout=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return {"stopped": True, "pid": info["pid"], "research_dir": info["research_dir"]}


def cmd_daemon_ping(args, _sink):
    """Ping the resident daemon's warm Unix-socket app pool (and HTTP state-machine endpoint)."""
    from . import gm_suite

    return gm_suite.cmd_app_ping(args, _sink)


def cmd_daemon_reload(args, _sink):
    """Reload in-memory models, operator indices, consultant state, and SVD caches in the daemon."""
    from . import gm_suite

    return gm_suite.cmd_app_reload(args, _sink)


def cmd_propose(args, _sink):
    """Submit a validated spec non-blockingly into AUTO_PREFLIGHT (with optional one-step --gate / --top)."""
    engine = _engine_for_args(args)
    spec_ref = getattr(args, "spec", None)
    spec_dir = None
    if getattr(args, "stdin", False) or spec_ref == "-":
        raw = sys.stdin.read()
        source_path = None
        try:
            payload = json.loads(raw)
        except ValueError as exc:
            raise CliError("INVALID_INPUT", f"stdin is not valid JSON: {exc}",
                           "pass valid spec JSON on stdin or pass a SPEC.json file path") from exc
    else:
        if not spec_ref:
            raise CliError("USAGE", "provide a spec file path or --stdin",
                           "run `research_cli.py propose SPEC.json`")
        src = Path(spec_ref).expanduser().resolve()
        if not src.is_file():
            raise CliError("NOT_FOUND", f"spec file not found: {src}",
                           "check the path to SPEC.json before running `propose`")
        source_path = str(src)
        spec_dir = src.parent
        try:
            payload = json.loads(src.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            raise CliError("INVALID_INPUT", f"cannot read spec {src.name}: {exc}",
                           "ensure the spec file is readable UTF-8 JSON") from exc

    if getattr(args, "name", None) and isinstance(payload, dict):
        payload = {**payload, "name": args.name}
    cli_track = getattr(args, "track", None)
    if cli_track and isinstance(payload, dict):
        import physics_lint

        try:
            norm_cli_track = physics_lint.normalize_track(cli_track)
        except ValueError as exc:
            raise CliError("INVALID_INPUT", str(exc),
                           "use --track REGULAR, POWER_POOL (or PP), PYRAMID, or OSMOSIS") from exc
        if norm_cli_track == "SUPER":
            raise CliError("INVALID_INPUT", "`propose` runs Regular/Pyramid/PP/Osmosis/SPC specs; SuperAlpha uses `super simulate`",
                           "run `research_cli.py super simulate ...` for type=SUPER combos")
        payload = {**payload, "track": norm_cli_track}

    ignore_beliefs = bool(getattr(args, "ignore_beliefs", False))
    respect_leases = bool(getattr(args, "respect_leases", False))
    lease_owner = getattr(args, "lease_owner", None)
    if isinstance(payload, dict):
        if ignore_beliefs:
            payload = {**payload, "ignore_beliefs": True}
        if respect_leases:
            payload = {**payload, "respect_leases": True}
        if lease_owner:
            payload = {**payload, "lease_owner": str(lease_owner)}

    gate_summary = None
    if getattr(args, "gate", False) or getattr(args, "top", None) is not None:
        from . import presim_gate

        gate_rep = presim_gate.gate_and_rank_document(
            payload,
            spec_dir=spec_dir,
            research_dir=engine.root,
            track=cli_track,
            max_ops=int(getattr(args, "max_ops", 8) if getattr(args, "max_ops", None) is not None else 8),
            require_economic_relation=bool(getattr(args, "require_econ", False)),
            block_lit_pyramids=bool(getattr(args, "block_lit", False)),
            check_beliefs=not ignore_beliefs,
            respect_leases=respect_leases,
            lease_owner=lease_owner,
            top=getattr(args, "top", None),
            preserve_controls=True,
        )
        if not gate_rep["allowed_arms"]:
            raise CliError(
                "INVALID_INPUT",
                "all spec arms were filtered out by offline --gate",
                "inspect `research_cli.py wave gate SPEC.json` for skip reasons or adjust --max-ops",
                details={"gate": gate_rep["summary"], "rejected": gate_rep["rejected"][:20]},
            )
        payload = gate_rep["gated_document"]
        gate_summary = gate_rep["summary"]

    ep = _live_endpoint_or_none(engine, autostart=True)
    if ep is not None:
        res = _http_call(ep, "POST", "/v1/propose", body={"spec": payload, "source_path": source_path}, timeout=5.0)
    else:
        res = engine.propose(payload, source_path=source_path)
    if gate_summary is not None and isinstance(res, dict):
        res = {**res, "gate": gate_summary}
    return res


def promote_wave_via_daemon(research_dir, payload: dict) -> dict:
    """Promote L1 wave candidates into L2 state-machine runs via live daemon loopback or local engine."""
    engine = state_machine.StateMachineEngine(research_dir)
    ep = _live_endpoint_or_none(engine, autostart=False)
    if ep is not None:
        return _http_call(ep, "POST", "/v1/promote", body=payload, timeout=15.0)
    return engine.promote_wave_candidates(payload)


def cmd_inbox(args, _sink):
    """List runs currently paused at GATE_* interaction points and active AUTO counts."""
    engine = _engine_for_args(args)
    gate = getattr(args, "gate", None)
    limit = getattr(args, "limit", 20)
    ep = _live_endpoint_or_none(engine, autostart=False)
    if ep is not None:
        query = urllib.parse.urlencode({k: v for k, v in (("gate", gate), ("limit", limit)) if v is not None})
        return _http_call(ep, "GET", f"/v1/inbox?{query}", timeout=3.0)
    return engine.inbox(gate=gate, limit=limit)


def cmd_runs(args, _sink):
    """List state-machine runs under this workspace, or archive stale untouched pre-describe gates."""
    engine = _engine_for_args(args)
    stale_days = getattr(args, "archive_stale_days", None)
    if stale_days is not None:
        st = getattr(args, "state", None)
        states = [s.strip().upper() for s in st.split(",") if s.strip()] if st else None
        return engine.archive_stale_gates(
            older_than_days=stale_days,
            states=states,
            dry_run=bool(getattr(args, "dry_run", False)),
        )
    st = getattr(args, "state", None)
    limit = getattr(args, "limit", 50)
    prefix = getattr(args, "prefix", None)
    flat = bool(getattr(args, "flat", False))
    ep = _live_endpoint_or_none(engine, autostart=False)
    if ep is not None and not prefix and not flat:
        query = urllib.parse.urlencode({k: v for k, v in (("state", st), ("limit", limit)) if v is not None})
        return _http_call(ep, "GET", f"/v1/runs?{query}", timeout=3.0)
    return engine.list_runs(state=st, limit=limit, prefix=prefix, flat=flat)


def cmd_inspect(args, _sink):
    """Inspect one run obeying the protocol-level Train/Test firewall."""
    engine = _engine_for_args(args)
    arm = getattr(args, "arm", None)
    ep = _live_endpoint_or_none(engine, autostart=False)
    if ep is not None:
        query = urllib.parse.urlencode({k: v for k, v in (("run_id", args.run_id), ("arm", arm)) if v is not None})
        return _http_call(ep, "GET", f"/v1/inspect?{query}", timeout=3.0)
    return engine.inspect_run(args.run_id, arm_label=arm)


def cmd_act(args, _sink):
    """Apply a gate transition decision to a run paused at a GATE_* state."""
    engine = _engine_for_args(args)
    params = {}
    for field in (
        "arms", "top", "verdict", "reason", "name", "category", "tags", "description",
        "trigger", "fields", "question", "expect", "branch", "dataset",
    ):
        val = getattr(args, field, None)
        if val is not None:
            params[field] = val
    if getattr(args, "yes", False):
        params["yes"] = True
    ep = _live_endpoint_or_none(engine, autostart=False)
    if ep is not None:
        return _http_call(ep, "POST", "/v1/act",
                          body={"run_id": args.run_id, "action": args.action, "params": params}, timeout=5.0)
    return engine.act(args.run_id, args.action, params)


def cmd_cancel(args, _sink):
    """Cancel an active run and revoke any live platform simulations."""
    engine = _engine_for_args(args)
    reason = getattr(args, "reason", None)
    ep = _live_endpoint_or_none(engine, autostart=False)
    if ep is not None:
        return _http_call(ep, "POST", "/v1/cancel", body={"run_id": args.run_id, "reason": reason}, timeout=5.0)
    return engine.cancel(args.run_id, reason=reason)


def cmd_wait(args, _sink):
    """Block efficiently until any run reaches an interaction gate or terminal state."""
    engine = _engine_for_args(args)
    run_id = getattr(args, "run_id", None)
    gate = getattr(args, "gate", None)
    max_wait = _wait_seconds(getattr(args, "max_wait", 30.0))
    ep = _live_endpoint_or_none(engine, autostart=False)
    if ep is not None:
        return _http_call(ep, "POST", "/v1/wait",
                          body={"run_id": run_id, "gate": gate, "max_wait_seconds": max_wait},
                          timeout=max_wait + 5.0)
    hit = _gate_ready(engine, run_id=run_id, gate=gate)
    if hit is not None:
        return {"woken": True, **hit}
    return {"woken": False, "reason": "daemon_not_running", "inbox": engine.inbox(gate=gate)}


def cmd_migrate_workspace(args, _sink):
    """Import legacy v3 backlog/ and backlog-results/ files into v4 runs/."""
    engine = _engine_for_args(args)
    return engine.migrate_workspace(dry_run=bool(getattr(args, "dry_run", False)))


_PROTECTED_WORKSPACE_DIRS = frozenset({
    "archive",
    "backups",
    "cache",
    "cards",
    "checks",
    "daemon",
    "derived",
    "intel",
    "memory",
    "pnl",
    "runs",
    "selection",
    "spc",
    "specs",
    "submissions",
    ".parquet_cache",
})

_PROTECTED_WORKSPACE_FILES = frozenset({
    "workspace.db",
    "workspace.db-wal",
    "workspace.db-shm",
    "alpha-registry.jsonl",
    "alpha-registry.jsonl.lock",
    "alpha-registry.jsonl.index.sqlite3",
    "alpha-registry.jsonl.index.sqlite3-wal",
    "alpha-registry.jsonl.index.sqlite3-shm",
    "alpha-registry.jsonl.platform.json",
    "alpha-registry.jsonl.platform.json.lock",
    "consultant-state.json",
    "consultant-state.json.lock",
    "pyramid-gaps-live.json",
    "pyramid-gaps-live.json.lock",
    "prod-anchors.json",
    "prod-anchors.json.lock",
    "crowded-fields.json",
    "crowded-fields.json.lock",
    "osmosis-plan-latest.json",
    "claims.jsonl",
    "claims.jsonl.lock",
    "mechanism-cards.jsonl",
    "mechanism-cards.jsonl.lock",
    "metadata-log.jsonl",
    "metadata-log.jsonl.lock",
    "rules-snapshot.jsonl",
    "rules-snapshot.jsonl.lock",
    "views.jsonl",
    "views.jsonl.lock",
    "ra-ledger.jsonl",
    "ra-ledger.jsonl.lock",
    "superalpha-ledger.jsonl",
    "superalpha-ledger.jsonl.lock",
    ".superalpha-sim.lock",
    "open-threads.md",
    "prune-criteria.json",
    "denylist.json",
})

_SUPERSEDED_VAULT_FILES = frozenset({
    "prize-pool-vault.json",
    "submit-buffer.jsonl",
    "submit-buffer.jsonl.lock",
    "seeds.jsonl",
    "seeds-legacy.jsonl",
})


def cmd_daemon_gc(args, _sink):
    """Purge stale worker locks & temp files, prune expired leases, and optionally archive legacy root clutter."""
    from datetime import datetime, UTC
    import shutil
    from . import buffer_cmd

    engine = _engine_for_args(args)
    rdir = engine.root
    apply_changes = bool(getattr(args, "apply", False))
    archive_legacy = bool(getattr(args, "archive_legacy", False))
    older_days = float(getattr(args, "older_than_days", 14.0) if getattr(args, "older_than_days", None) is not None else 14.0)
    if not math.isfinite(older_days) or older_days < 0:
        raise CliError("USAGE", "--older-than-days must be finite and non-negative", "pass days >= 0")

    now_ts = time.time()
    age_cutoff = now_ts - older_days * 86400.0
    tmp_cutoff = now_ts - 3600.0

    # 1. Stale daemon/worker-<run_id>.lock files for runs no longer in AUTO_* states
    active_auto_rows = workspace_db.list_run_scheduling_rows(states=state_machine.AUTO_STATES, research_dir=rdir)
    active_auto_ids = {row["run_id"] for row in active_auto_rows if isinstance(row, dict) and row.get("run_id")}
    stale_locks: list[Path] = []
    if engine.daemon_dir.is_dir():
        for lk in sorted(engine.daemon_dir.glob("worker-*.lock")):
            rid = lk.name[len("worker-") : -len(".lock")]
            if rid in active_auto_ids:
                continue
            try:
                with cache_store.file_lock(lk, timeout=0):
                    stale_locks.append(lk)
            except cache_store.LockTimeout:
                continue
            except OSError:
                continue

    removed_locks = 0
    if apply_changes:
        for lk in stale_locks:
            try:
                lk.unlink(missing_ok=True)
                removed_locks += 1
            except OSError:
                pass

    # 2. Stale *.tmp files under pnl/ and cache/ (>1h old)
    stale_tmps: list[Path] = []
    for sub_name in ("pnl", "cache"):
        sub_dir = rdir / sub_name
        if not sub_dir.is_dir():
            continue
        for tp in sub_dir.rglob("*.tmp"):
            try:
                if tp.is_file() and tp.stat().st_mtime <= tmp_cutoff:
                    stale_tmps.append(tp)
            except OSError:
                continue

    removed_tmps = 0
    if apply_changes:
        for tp in stale_tmps:
            try:
                tp.unlink(missing_ok=True)
                removed_tmps += 1
            except OSError:
                pass

    # 3. Prune expired SQLite scope_leases
    pruned_leases = workspace_db.prune_expired_scope_leases(research_dir=rdir) if apply_changes else 0

    # 4. Optional archiving of legacy root-level scratch files/dirs & superseded JSON/JSONL shelf files
    legacy_candidates: list[Path] = []
    archived_count = 0
    archive_target_dir: Path | None = None
    if archive_legacy and rdir.is_dir():
        shelf_migrated = len(buffer_cmd.open_shelf(rdir / buffer_cmd.BUFFER_FILENAME)) > 0
        stamp = datetime.now(UTC).strftime("%Y%m%d")
        archive_target_dir = rdir / "archive" / f"legacy_{stamp}"
        for entry in sorted(rdir.iterdir(), key=lambda p: p.name):
            ename = entry.name
            if ename in _PROTECTED_WORKSPACE_DIRS or ename in _PROTECTED_WORKSPACE_FILES:
                continue
            if ename.startswith(("workspace.db", "alpha-registry.jsonl")):
                continue
            if ename in _SUPERSEDED_VAULT_FILES:
                if shelf_migrated:
                    legacy_candidates.append(entry)
                continue
            try:
                st = entry.lstat()
            except OSError:
                continue
            if st.st_mtime <= age_cutoff:
                legacy_candidates.append(entry)

        if apply_changes and legacy_candidates and archive_target_dir is not None:
            archive_target_dir.mkdir(parents=True, exist_ok=True)
            # Ensure legacy shelf/seeds JSONL are imported into SQLite before moving
            if (rdir / buffer_cmd.BUFFER_FILENAME) in legacy_candidates:
                _ = buffer_cmd.open_shelf(rdir / buffer_cmd.BUFFER_FILENAME)
            if (rdir / buffer_cmd.SEEDS_FILENAME) in legacy_candidates:
                _ = buffer_cmd.read_seeds(rdir / buffer_cmd.SEEDS_FILENAME)
            for item in legacy_candidates:
                dest = archive_target_dir / item.name
                if dest.exists():
                    dest = archive_target_dir / f"{item.name}.{int(now_ts)}"
                try:
                    shutil.move(str(item), str(dest))
                    archived_count += 1
                except OSError:
                    pass

    return {
        "research_dir": str(rdir),
        "applied": apply_changes,
        "stale_worker_locks_found": len(stale_locks),
        "stale_worker_locks_removed": removed_locks,
        "stale_tmp_files_found": len(stale_tmps),
        "stale_tmp_files_removed": removed_tmps,
        "expired_leases_pruned": pruned_leases,
        "archive_legacy_enabled": archive_legacy,
        "legacy_root_items_found": len(legacy_candidates),
        "legacy_root_items_archived": archived_count,
        "archive_dir": str(archive_target_dir) if (archive_legacy and archive_target_dir) else None,
        "sample_legacy_items": [p.name for p in legacy_candidates[:25]],
    }
