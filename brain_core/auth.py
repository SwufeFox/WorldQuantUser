"""BRAIN authentication, .env loading, session cache and account profile helpers."""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from os import environ
from pathlib import Path
from urllib.parse import quote

import cache_store
import research_paths

from . import transport
from .config import BRAIN_API_URL, SUBMIT_UNLOCK_ENV
from .errors import (
    AuthError,
    AuthenticationDeadline,
    AuthenticationUnavailable,
    CaptchaRequired,
    MissingCredentials,
    NotFound,
    PermissionDenied,
    RateLimited,
    ServiceError,
    SessionBusy,
    note,
    pick_priority_error,
)

_DOTENV_LOADED = False
_DOTENV_LOCK = threading.Lock()


def _load_dotenv():
    """Load KEY=VALUE pairs from a .env file into os.environ.

    Runs once per process. Concurrent callers wait for the complete file to
    load. Real environment variables always win over .env, so CI/shell
    configuration is never silently overridden.
    """
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    with _DOTENV_LOCK:
        if _DOTENV_LOADED:
            return
        env_path = Path(__file__).resolve().parents[1] / ".env"
        if env_path.is_file():
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].lstrip()
                if "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                    value = value[1:-1]
                if key and key not in environ:
                    environ[key] = value
        _DOTENV_LOADED = True


def agent_submit_allowed():
    """Whether an agent may take the irreversible step of submitting an alpha.

    Only an explicit ``ALLOW_AGENT_SUBMIT=true`` opens the lock. Surrounding whitespace is
    forgiven - a stray space from a copy-paste says nothing about intent - but every other
    spelling (``1``, ``yes``, ``TRUE``, ``on``) leaves it closed: there the intent is
    ambiguous, and ambiguity resolves to "no".
    """
    _load_dotenv()
    return (environ.get(SUBMIT_UNLOCK_ENV, "") or "").strip() == "true"


def configured_username():
    """Return the configured login name without requiring a password or session."""
    _load_dotenv()
    return environ.get("BRAIN_USERNAME", "").strip()


def get_credentials():
    """Return (username, password) for the WorldQuant BRAIN API.

    Reads BRAIN_USERNAME / BRAIN_PASSWORD from the environment, after
    loading a .env file next to this module when present. Never hardcode
    credentials in the source tree.
    """
    username = configured_username()
    password = environ.get("BRAIN_PASSWORD", "").strip()
    if not username or not password:
        raise MissingCredentials(
            "Missing credentials: set BRAIN_USERNAME and BRAIN_PASSWORD in the "
            "environment, or copy .env.example to .env next to machine_lib.py "
            "and fill it in."
        )
    return username, password


def login():
    """Authenticate and return a ``requests.Session`` for the BRAIN API.

    Raises ``MissingCredentials`` when no username/password is configured and
    ``AuthError`` when BRAIN rejects them. Prints nothing: use
    ``authenticate()`` if you want to know which account you are using.
    """
    session, _ = authenticate()
    return session


def authenticate(*, deadline=None):
    """Return ``(session, info)`` for the configured BRAIN credentials.

    ``info`` is ``{"user_id", "permissions", "token_expiry"}`` -- deliberately
    not the ``/users/self`` payload, which carries account PII (email, phone).
    """
    username, password = get_credentials()
    from requests import Session
    from requests.exceptions import RequestException

    if deadline is not None and time.monotonic() >= deadline:
        raise AuthenticationDeadline("authentication wait budget expired before login")
    session = Session()
    try:
        response = session.post(
            BRAIN_API_URL + "/authentication",
            auth=(username, password),
            timeout=transport._request_timeout(deadline),
        )
    except RequestException as exc:
        message = f"authentication request failed ({type(exc).__name__})"
        if transport._transient_read_error(exc):
            if deadline is not None and time.monotonic() >= deadline:
                raise AuthenticationDeadline("authentication wait budget expired during login") from exc
            raise AuthenticationUnavailable(message) from exc
        raise ServiceError(message) from exc
    if response.status_code != 201:
        status = response.status_code
        if "captcha" in response.text[:300].lower():
            raise CaptchaRequired(
                f"BRAIN is asking for a captcha before issuing a session (HTTP {status})."
            )
        if status in (400, 401):
            raise AuthError(f"authentication failed (HTTP {status})")
        if status == 403:
            raise PermissionDenied("BRAIN denied access to authentication (HTTP 403)")
        if status == 429:
            delay = transport._retry_after_seconds(response)
            raise RateLimited("BRAIN authentication is rate limited", retry_after=delay or None)
        if status == 408 or status >= 500:
            error = AuthenticationUnavailable(f"authentication request failed (HTTP {status})")
            error.retry_after = transport._retry_after_seconds(response) or None
            raise error
        raise ServiceError(f"authentication request failed (HTTP {status})")
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    token = payload.get("token")
    info = {
        "user_id": (payload.get("user") or {}).get("id"),
        "permissions": payload.get("permissions") or [],
        "token_expiry": (token or {}).get("expiry") if isinstance(token, dict)
        else payload.get("tokenExpiry"),
    }
    session._brain_account_id = info["user_id"]
    session._brain_permissions = info["permissions"]
    session._brain_username = username.strip().casefold()
    return session, info


def is_python_language(language):
    """Recognize the Python variant in platform settings."""
    return isinstance(language, str) and language.upper() == "PYTHON"


def normalize_python_source(source):
    """Normalize line endings while preserving Python indentation and whitespace."""
    return source.replace("\r\n", "\n").replace("\r", "\n")


def alpha_language(alpha):
    """Read the language marker from a platform alpha or ledger record."""
    for source in (alpha.get("settings"), alpha.get("regular"), alpha):
        language = source.get("language") if isinstance(source, dict) else None
        if isinstance(language, str) and language:
            return language.upper()
    return None


def regular_expression(alpha):
    """Return ``(code, description, operator_count)`` from an alpha payload.

    BRAIN returns ``regular`` as a plain string for some alphas and as
    ``{"code", "description", "operatorCount"}`` for others; callers should not
    have to branch on that.
    """
    regular = alpha.get("regular")
    if isinstance(regular, dict):
        code, description, count = (regular.get("code"), regular.get("description"),
                                    regular.get("operatorCount"))
    else:
        code, description, count = regular, None, None
    if isinstance(code, str):
        code = normalize_python_source(code) if is_python_language(alpha_language(alpha)) else code.strip()
    return code, description, count


def session_cache_path():
    """Where a reused BRAIN session cookie is kept.

    Lives under the cache root (outside the git working tree, on the persistent
    volume) rather than next to this module, and is written mode ``0600``: the
    file holds live session cookies, which are credentials.
    """
    return Path(research_paths.session_path())


def _session_payload(session, info):
    from requests.utils import dict_from_cookiejar

    username = getattr(session, "_brain_username", None)
    if not isinstance(username, str) or not username.strip():
        auth = getattr(session, "auth", None)
        username = auth[0] if isinstance(auth, (tuple, list)) and auth else None
    return {
        "cookies": dict_from_cookiejar(session.cookies),
        "user_id": (info or {}).get("user_id"),
        "username": username.strip().casefold() if isinstance(username, str) and username.strip() else None,
        "permissions": (info or {}).get("permissions"),
        "token_expiry": (info or {}).get("token_expiry"),
    }


def save_session(session, info=None, path=None, *, meta=None):
    """Atomically store the authenticated user's cookies in a private envelope."""
    target = Path(path or session_cache_path())
    ttl = None
    expiry = (info or {}).get("token_expiry")
    if isinstance(expiry, (int, float)) and expiry > 0:
        ttl = float(expiry)
    entry = cache_store.build_entry(
        "brain-session", _session_payload(session, info), ttl=ttl, source="login")
    cache_store.write_json_atomic(target, entry, mode=0o600)
    if meta is not None:
        meta["generation"] = entry["_cache"]["created_at"]
    return target


def _session_from_entry(payload, credentials=None):
    from requests import Session

    session = Session()
    for name, value in (payload.get("cookies") or {}).items():
        session.cookies.set(name, value, domain="api.worldquantbrain.com", secure=True)
    session._brain_account_id = payload.get("user_id")
    session._brain_permissions = payload.get("permissions")
    username = payload.get("username")
    if not isinstance(username, str) or not username.strip():
        username = credentials[0] if isinstance(credentials, (tuple, list)) and credentials else None
    session._brain_username = username.strip().casefold() if isinstance(username, str) and username.strip() else None
    return session


def session_status(cache_path=None):
    """Report cached session metadata and local expiry for auth and cache diagnostics."""
    path = Path(cache_path or session_cache_path())
    entry = cache_store.read_entry(path)
    payload = entry["payload"]
    if entry["kind"] != "brain-session" or not isinstance(payload, dict):
        payload = {}
    expires_in = entry.get("expires_in")
    status = {
        "path": str(path),
        "present": entry["present"],
        "fresh": entry["fresh"],
        "created_at": entry.get("created_at"),
        "expires_at": entry.get("expires_at"),
        "age_seconds": None if entry.get("age_seconds") is None
        else round(entry["age_seconds"], 1),
        "expires_in_seconds": None if expires_in is None else round(expires_in, 1),
        "user_id": payload.get("user_id"),
        "permissions": payload.get("permissions"),
        "has_cookies": bool(payload.get("cookies")),
        "source": entry.get("source"),
        "error": entry.get("error"),
    }
    return status


def invalidate_session(cache_path=None):
    """Drop the cached session (e.g. after BRAIN rejected it). Returns True if removed."""
    return cache_store.remove(Path(cache_path or session_cache_path()))


def logout_session(s=None, *, cache_path=None, remote=False):
    """Forget the local session cache and optionally revoke it via ``DELETE /authentication``."""
    from requests.exceptions import RequestException

    target = Path(cache_path or session_cache_path())
    remote_session = s
    if remote and remote_session is None:
        entry = cache_store.read_entry(target)
        payload = entry.get("payload")
        if (entry.get("present") and entry.get("kind") == "brain-session"
                and isinstance(payload, dict) and isinstance(payload.get("cookies"), dict)
                and payload["cookies"]):
            remote_session = _session_from_entry(payload, None)
    remote_attempted = False
    remote_revoked = False
    status_code = None
    remote_error = None
    if remote and remote_session is not None:
        remote_attempted = True
        try:
            response = remote_session.delete(BRAIN_API_URL + "/authentication", timeout=10.0)
            status_code = response.status_code
            remote_revoked = status_code in (200, 202, 204, 401)
        except RequestException as exc:
            remote_error = type(exc).__name__
    removed = invalidate_session(target)
    result = {
        "logged_out": removed,
        "remote_attempted": remote_attempted,
        "remote_revoked": remote_revoked,
        "http_status": status_code,
        "session_path": str(target),
    }
    if remote_error:
        result["remote_error"] = remote_error
    return result


def fetch_user_profile(s, *, deadline=None):
    """Fetch the authenticated user's BRAIN profile (``GET /users/self``)."""
    limits = {} if deadline is None else {"deadline": deadline}
    payload = transport.request_json(s, "GET", "/users/self", **limits)
    if not isinstance(payload, dict):
        raise ServiceError("user profile returned a non-object payload")
    return payload


def fetch_messages(s, *, limit=50, deadline=None):
    """Fetch platform notices (``GET /users/self/messages``), newest first."""
    limits = {} if deadline is None else {"deadline": deadline}
    bounded = max(1, min(int(limit), 100))
    payload = transport.request_json(s, "GET", "/users/self/messages",
                               params={"limit": bounded}, **limits)
    if not isinstance(payload, dict):
        raise ServiceError("platform messages returned a non-object payload")
    rows = payload.get("results")
    if rows is None:
        rows = []
    if not isinstance(rows, list):
        raise ServiceError("platform messages returned a non-list results field")
    return {"count": payload.get("count"), "results": rows}


def fetch_competitions(s, *, mine=True, competition_id=None, deadline=None):
    """Fetch enrolled competitions, all platform challenges, or one competition's details."""
    limits = {} if deadline is None else {"deadline": deadline}
    if competition_id is not None:
        if not isinstance(competition_id, str) or not competition_id.strip():
            raise ValueError("competition_id must be a nonempty string")
        payload = transport.request_json(
            s, "GET", "/competitions/" + quote(competition_id.strip(), safe=""), **limits
        )
        if not isinstance(payload, dict):
            raise ServiceError("competition detail returned a non-object payload")
        return payload
    path = "/users/self/competitions" if mine else "/competitions"
    payload = transport.request_json(s, "GET", path, **limits)
    return transport._as_results(payload, "competitions")


def fetch_user_surface(s, path, *, deadline=None):
    """Read an account surface while distinguishing ``available``, ``level_gated`` and ``absent``."""
    if not isinstance(path, str) or not path.startswith("/"):
        raise ValueError("path must start with '/'")
    limits = {} if deadline is None else {"deadline": deadline}
    try:
        payload = transport.request_json(s, "GET", path, **limits)
    except PermissionDenied:
        return {"path": path, "state": "level_gated", "http_status": 403, "data": None}
    except NotFound:
        return {"path": path, "state": "absent", "http_status": 404, "data": None}
    return {"path": path, "state": "available", "http_status": 200, "data": payload}


def is_consultant_account(profile=None, consultant_payload=None):
    """Return True when platform profile or consultant surface confirms Consultant status."""
    if isinstance(profile, dict):
        onboarding = profile.get("onboarding")
        if isinstance(onboarding, dict) and str(onboarding.get("status") or "").upper() == "CONSULTANT_APPROVED":
            return True
    if isinstance(consultant_payload, dict):
        data = consultant_payload.get("data") if "state" in consultant_payload else consultant_payload
        if isinstance(data, dict) and (data.get("dateStarted") or isinstance(data.get("leaderboard"), dict)):
            return True
    return False


def fetch_pyramid_multipliers(s, *, deadline=None):
    """Fetch official dynamic pyramid multipliers (``GET /users/self/activities/pyramid-multipliers``)."""
    limits = {} if deadline is None else {"deadline": deadline}
    payload = transport.request_json(s, "GET", "/users/self/activities/pyramid-multipliers", **limits)
    if not isinstance(payload, dict):
        raise ServiceError("pyramid multipliers returned a non-object payload")
    return payload


def fetch_pyramid_alphas(s, *, start_date=None, end_date=None, deadline=None):
    """Fetch official user pyramid alpha counts (``GET /users/self/activities/pyramid-alphas``)."""
    limits = {} if deadline is None else {"deadline": deadline}
    params = {}
    if start_date:
        params["startDate"] = str(start_date)
    if end_date:
        params["endDate"] = str(end_date)
    for path in (
        "/users/self/activities/pyramid-alphas",
        "/users/self/pyramid/alphas",
        "/activities/pyramid-alphas",
    ):
        try:
            payload = transport.request_json(s, "GET", path, params=params or None, **limits)
        except NotFound:
            continue
        if not isinstance(payload, dict):
            raise ServiceError(f"{path} returned a non-object payload")
        return {"path": path, "params": params, "data": payload}
    raise NotFound("official pyramid-alphas endpoint returned HTTP 404 on all known paths")


def fetch_activities_diversity(s, *, grouping="region,delay,dataCategory", deadline=None):
    """Fetch official user activity diversity breakdown (``GET /users/self/activities/diversity``)."""
    limits = {} if deadline is None else {"deadline": deadline}
    params = {"grouping": str(grouping)} if grouping else None
    payload = transport.request_json(s, "GET", "/users/self/activities/diversity", params=params, **limits)
    if not isinstance(payload, dict):
        raise ServiceError("activities diversity returned a non-object payload")
    return payload


def fetch_consultant_summary(s, *, deadline=None):
    """Inspect level-gated consultant, pyramid and activity surfaces without failing on HTTP 403/404."""
    return {
        "consultant": fetch_user_surface(s, "/users/self/consultant", deadline=deadline),
        "pyramids": fetch_user_surface(s, "/users/self/pyramids", deadline=deadline),
        "activities": fetch_user_surface(s, "/users/self/activities", deadline=deadline),
    }


def login_lock_timeout():
    """Seconds a caller waits for another process to finish authentication."""
    try:
        timeout = float(environ.get("BRAIN_LOGIN_LOCK_TIMEOUT", "5") or 5)
    except ValueError as exc:
        raise ServiceError("BRAIN_LOGIN_LOCK_TIMEOUT must be finite and non-negative") from exc
    if not math.isfinite(timeout) or timeout < 0:
        raise ServiceError("BRAIN_LOGIN_LOCK_TIMEOUT must be finite and non-negative")
    return timeout


_SESSION_TRANSPORT_ATTRS = ("get", "post", "put", "patch", "delete", "head", "options", "request", "send")
_BRAIN_SESSION_ATTRS = ("_brain_account_id", "_brain_username", "_brain_permissions")
_ACTIVE_SESSION_POOL = threading.local()


def can_isolate_session(source):
    """Return True when *source* is an unpatched requests.Session safe to clone per worker thread."""
    import requests
    return isinstance(source, requests.Session) and not any(
        attr in vars(source) for attr in _SESSION_TRANSPORT_ATTRS
    )


def isolated_session(source):
    """Copy authenticated state and BRAIN metadata into a session with independent cookies and adapters."""
    from copy import deepcopy
    import requests

    session = requests.Session()
    for name in ("auth", "headers", "cookies", "params", "proxies", "hooks", "verify", "cert",
                 "trust_env", "max_redirects", "stream"):
        setattr(session, name, deepcopy(getattr(source, name)))
    for name in _BRAIN_SESSION_ATTRS:
        if hasattr(source, name):
            setattr(session, name, deepcopy(getattr(source, name)))
    return session


def _close_sessions(sessions):
    for sess in sessions:
        close_fn = getattr(sess, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


@contextmanager
def worker_sessions(source, worker_count, *, factory=None):
    """Yield a per-thread session accessor and close any cloned worker sessions on exit."""
    use_isolated = worker_count > 1 and can_isolate_session(source)

    if not use_isolated:
        yield lambda: source
        return

    clone_session = factory or isolated_session
    thread_local = threading.local()
    created_sessions = []
    sessions_lock = threading.Lock()

    def get_worker_session():
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = clone_session(source)
            thread_local.session = sess
            with sessions_lock:
                created_sessions.append(sess)
        return sess

    try:
        yield get_worker_session
    finally:
        _close_sessions(created_sessions)


_FANOUT_STOPPED = object()


def run_concurrent_reads(session, callables, *, max_workers=4, factory=None):
    """Run keyed read callables concurrently with per-thread isolated sessions, returning ``{key: (value, exc)}``."""
    items = list(callables.items())
    if not items:
        return {}
    if len(items) == 1:
        key, fn = items[0]
        try:
            return {key: (fn(session), None)}
        except Exception as exc:
            return {key: (None, exc)}

    worker_count = min(max(1, int(max_workers)), len(items))
    with worker_sessions(session, worker_count, factory=factory) as get_worker_session:
        def run_one(fn):
            try:
                return fn(get_worker_session()), None
            except Exception as exc:
                return None, exc

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {key: executor.submit(run_one, fn) for key, fn in items}
            return {key: future.result() for key, future in futures.items()}


def run_worker_fanout(
    session, items, worker_fn, *, max_workers=4, factory=None,
    abort_on=Exception, capture_on=(), pass_stop_event=False,
):
    """Run ``(key, payload)`` work concurrently with fail-fast cancellation and session isolation.

    Returns ``(results, captured_errors, abort_error)`` while prioritizing *abort_on* via
    ``pick_priority_error`` and cleaning up pending futures on any unexpected ``BaseException``.
    """
    item_list = list(items)
    if not item_list:
        return {}, {}, None

    worker_count = min(max(1, int(max_workers)), len(item_list))
    stop_event = threading.Event()
    results, captured_errors, abort_error = {}, {}, None

    if worker_count <= 1:
        for key, payload in item_list:
            if stop_event.is_set():
                break
            try:
                value = worker_fn(session, payload, stop_event) if pass_stop_event else worker_fn(session, payload)
            except abort_on as exc:
                stop_event.set()
                abort_error = pick_priority_error(abort_error, exc)
                break
            except capture_on as exc:
                captured_errors[key] = exc
            else:
                results[key] = value
        return results, captured_errors, abort_error

    with worker_sessions(session, worker_count, factory=factory) as get_worker_session:
        def run_one(payload):
            if stop_event.is_set():
                return _FANOUT_STOPPED
            try:
                sess = get_worker_session()
                return worker_fn(sess, payload, stop_event) if pass_stop_event else worker_fn(sess, payload)
            except abort_on:
                stop_event.set()
                raise

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            future_to_key = {executor.submit(run_one, payload): key for key, payload in item_list}
            try:
                for future in as_completed(future_to_key):
                    if future.cancelled():
                        continue
                    key = future_to_key[future]
                    try:
                        value = future.result()
                    except abort_on as exc:
                        stop_event.set()
                        abort_error = pick_priority_error(abort_error, exc)
                        for pending in future_to_key:
                            pending.cancel()
                    except capture_on as exc:
                        captured_errors[key] = exc
                    else:
                        if value is not _FANOUT_STOPPED:
                            results[key] = value
            except BaseException:
                stop_event.set()
                for pending in future_to_key:
                    pending.cancel()
                raise

    return results, captured_errors, abort_error


class _ScopedSessionPool:
    """Thread-local keep-alive session pool bound to a concurrent worker block."""

    def __init__(self, *, factory=None):
        self._factory = factory
        self._lock = threading.Lock()
        self._created = []
        self._local = threading.local()

    def resolve(self, source):
        if not can_isolate_session(source):
            return source
        cache = getattr(self._local, "cache", None)
        if cache is None:
            cache = {}
            self._local.cache = cache
        key = id(source)
        cached = cache.get(key)
        if cached is not None and cached[0] is source:
            return cached[1]
        clone_session = self._factory or isolated_session
        clone = clone_session(source)
        cache[key] = (source, clone)
        with self._lock:
            self._created.append(clone)
        return clone

    def close(self):
        with self._lock:
            sessions = list(self._created)
            self._created.clear()
        _close_sessions(sessions)


@contextmanager
def scoped_worker_sessions(*, factory=None):
    """Manage a pool of per-thread isolated sessions across a concurrent fan-out."""
    pool = _ScopedSessionPool(factory=factory)
    try:
        yield pool
    finally:
        pool.close()


@contextmanager
def use_worker_session_pool(pool):
    """Bind *pool* to the current worker thread for transparent session resolution."""
    previous = getattr(_ACTIVE_SESSION_POOL, "pool", None)
    _ACTIVE_SESSION_POOL.pool = pool
    try:
        yield
    finally:
        _ACTIVE_SESSION_POOL.pool = previous


def resolve_thread_session(source):
    """Return a thread-isolated clone of *source* when running inside an active worker pool."""
    pool = getattr(_ACTIVE_SESSION_POOL, "pool", None)
    if pool is None:
        return source
    return pool.resolve(source)


def load_session(cache_path=None, use_cache=True, refresh=False, meta=None, *,
                 deadline=None, rejected_generation=None):
    """Return an authenticated session, reusing a cached cookie when still valid.

    BRAIN issues sessions that last hours but challenges repeated logins with a
    captcha, so re-authenticating on every CLI call is both slow and fragile.
    A saved cookie is reusable only for the configured account, until it
    expires. ``refresh`` forces a fresh login.

    The login itself is single-flight: concurrent callers take a file lock, and
    the ones that lose the race re-check the cache and reuse the winner's
    session instead of adding a second login. A forced refresh may share a
    session written by another caller after the refresh started. If the caller
    knows its rejected cookie's generation, a refresh may reuse a session
    published since that cookie was read. A lock timeout with no reusable
    session raises ``SessionBusy``. Pass ``meta`` (a dict) to receive ``cached``,
    ``reason`` and the session's ``generation`` when cache-backed.
    """
    meta = meta if meta is not None else {}
    meta.pop("generation", None)
    if deadline is not None and time.monotonic() >= deadline:
        raise AuthenticationDeadline("authentication wait budget expired before login")
    path = Path(cache_path or session_cache_path())
    reuse_cache = use_cache and not refresh
    credentials = get_credentials() if reuse_cache else None
    previous_creation = rejected_generation
    if not reuse_cache and previous_creation is None:
        previous_creation = cache_store.read_entry(path).get("created_at")

    def _reuse(*, locked=False):
        entry = cache_store.read_entry(path)
        if not reuse_cache and entry.get("created_at") == previous_creation:
            return None
        if entry["present"] and entry["fresh"]:
            payload = entry["payload"]
            if (entry["kind"] != "brain-session" or not isinstance(payload, dict)
                    or not isinstance(payload.get("cookies"), dict) or not payload["cookies"]):
                meta["cache_state"] = "invalid"
                return None
            account_credentials = credentials if credentials is not None else get_credentials()
            if payload.get("username") != account_credentials[0].casefold():
                meta["cache_state"] = "account-mismatch"
                return None
            meta.update({"cached": True, "reason": "reused-cache",
                         "cache_state": "fresh",
                         "generation": entry["created_at"],
                         "expires_in": entry.get("expires_in")})
            return _session_from_entry(payload, account_credentials)
        if entry["present"]:
            meta.setdefault("cache_state", "expired")
        elif entry.get("error") not in (None, "missing"):
            # Keep corrupt samples under the login lock for later diagnosis.
            meta["cache_state"] = "corrupt"
            if locked and reuse_cache:
                quarantined = cache_store.quarantine(path)
                if quarantined:
                    meta["quarantined_to"] = quarantined
                    note(f"session cache was unusable ({entry['error']}); moved to {quarantined}")
        else:
            meta.setdefault("cache_state", "empty")
        return None

    def _login_and_save(reason):
        if deadline is None:
            session, info = authenticate()
        else:
            session, info = authenticate(deadline=deadline)
        try:
            save_session(session, info, path, meta=meta)
        except OSError:
            pass  # a read-only volume must not break a working session
        meta.update({"cached": False, "reason": reason, "user_id": (info or {}).get("user_id")})
        return session

    if reuse_cache or rejected_generation is not None:
        reused = _reuse()
        if reused is not None:
            return reused

    timeout = login_lock_timeout()
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AuthenticationDeadline("authentication wait budget expired before login")
        timeout = min(timeout, remaining)
    try:
        with cache_store.file_lock(research_paths.lock_path("brain-session"),
                                   timeout=timeout):
            reused = _reuse(locked=True)  # another caller may have refreshed the cache
            if reused is not None:
                meta["reason"] = "waited-for-other-login"
                return reused
            return _login_and_save("logged-in")
    except cache_store.LockTimeout as exc:
        # The holder may have published a reusable cookie just before timeout.
        reused = _reuse()
        if reused is not None:
            meta["reason"] = "cache-after-lock-timeout"
            return reused
        if deadline is not None and time.monotonic() >= deadline:
            raise AuthenticationDeadline("authentication wait budget expired waiting for login") from exc
        meta.update(cached=False, reason="session-busy")
        raise SessionBusy("another process is signing in to BRAIN") from exc
