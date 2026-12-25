"""BRAIN client exceptions and diagnostic output handlers."""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
import sys

_UNSET_HANDLER = object()
_diagnostic_handler = None
_DIAGNOSTIC_HANDLER_VAR: ContextVar[object] = ContextVar("wqu_diagnostic_handler", default=_UNSET_HANDLER)


@contextlib.contextmanager
def scoped_diagnostic_handler(handler):
    """Temporarily bind a request-scoped diagnostic handler without mutating module globals."""
    token = _DIAGNOSTIC_HANDLER_VAR.set(handler)
    try:
        yield handler
    finally:
        _DIAGNOSTIC_HANDLER_VAR.reset(token)


def set_diagnostic_handler(handler):
    """Install a diagnostic handler and return the previous one for restoration."""
    global _diagnostic_handler
    previous = _diagnostic_handler
    _diagnostic_handler = handler
    return previous


def note(message):
    """Emit one diagnostic line. Never writes to stdout."""
    handler = _DIAGNOSTIC_HANDLER_VAR.get()
    if handler is _UNSET_HANDLER:
        handler = _diagnostic_handler
    if handler is not None:
        handler(message)
    else:
        print(message, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Errors
#
# Everything this module raises on purpose derives from BrainError and carries
# a stable ``code``. Callers map ``code`` -> process exit code, so failures stay
# machine-readable instead of leaking a traceback shape.
# ---------------------------------------------------------------------------
class BrainError(RuntimeError):
    """Base exception raised by ``machine_lib`` with a stable CLI error code."""

    code = "BRAIN_ERROR"
    #: Optional actionable next step, surfaced verbatim by the CLI.
    hint = None


class MissingCredentials(BrainError):
    """Raised when ``BRAIN_USERNAME`` or ``BRAIN_PASSWORD`` is missing."""

    code = "AUTH_MISSING"
    hint = "set BRAIN_USERNAME and BRAIN_PASSWORD in the environment, or copy .env.example to .env next to machine_lib.py"


class AuthError(BrainError):
    """Raised when BRAIN rejects the configured credentials or session."""

    code = "AUTH_FAILED"
    hint = "check BRAIN_USERNAME/BRAIN_PASSWORD and retry with --relogin (or `auth check`)"


class CaptchaRequired(AuthError):
    """BRAIN wants a human captcha before it will hand out a session."""

    code = "AUTH_CAPTCHA"
    hint = ("too many logins in a short window; wait a few minutes, then retry. "
            "Reusing the cached session avoids this.")


class NotFound(BrainError):
    """Raised when a BRAIN endpoint or alpha/simulation ID is not found (HTTP 404)."""

    code = "NOT_FOUND"


class RateLimited(BrainError):
    """Raised when BRAIN returns HTTP 429 or an async read exceeds its wait budget."""

    code = "RATE_LIMITED"
    hint = "respect Retry-After / retry_at before resuming or polling the existing task"

    def __init__(self, *args, retry_after=None):
        super().__init__(*args)
        self.retry_after = retry_after


class SimulationError(BrainError):
    """Raised when a BRAIN simulation fails or rejects its payload."""

    code = "SIMULATION_FAILED"
    hint = "inspect the reported error/checks and run `lint` or `propose` validation before retrying"


class SubmissionDisabled(BrainError):
    """Raised when a real submission is attempted while the lock is closed."""

    code = "SUBMIT_DISABLED"
    hint = ("this is a policy lock, not a failure: set ALLOW_AGENT_SUBMIT=true in the "
            "environment or .env to allow real submissions on this account")


class ServiceError(BrainError):
    """A transport or unexpected HTTP failure while talking to BRAIN."""

    code = "SERVICE_ERROR"


class ReadInterrupted(ServiceError):
    """A read could not finish after transient transport or gateway errors."""

    hint = "retry or recover the existing checkpoint/alpha ID; do not resubmit accepted tasks"


class CorrelationPending(ServiceError):
    """The platform has yet to return a usable self or production correlation."""

    code = "CORRELATION_PENDING"
    hint = "wait for the reported delay before checking this alpha again"


class CorrelationComputationError(ServiceError):
    """The platform reported an error instead of computing correlation."""

    code = "CORRELATION_ERROR"
    hint = "inspect the platform check for this alpha and retry when the service recovers"


class QuickNotCheckable(BrainError):
    """A screening Alpha cannot run live platform checks."""

    code = "quick_not_checkable"
    hint = "rerun with simulationMode=FULL, then use alpha check on the resulting FULL Alpha ID"


class AuthenticationUnavailable(ServiceError):
    """A transient transport or server failure interrupted authentication."""

    hint = "BRAIN authentication was temporarily unavailable; wait briefly and retry"


class AuthenticationDeadline(ServiceError):
    """The caller's budget for starting or waiting for authentication expired."""

    hint = "increase --max-wait-seconds or retry once authentication completes"


class SessionBusy(ServiceError):
    """Another process is acquiring the shared account session."""

    code = "SESSION_BUSY"
    hint = "retry shortly to reuse the session created by the active login"


class PermissionDenied(ServiceError):
    """BRAIN denied access to an endpoint with HTTP 403."""

    code = "ACCESS_DENIED"
    hint = "this account tier lacks access to the endpoint; verify permissions with `auth check` or `api probe`"


def error_priority(exc):
    """Return concurrency-surfacing priority (CaptchaRequired > AuthError > other)."""
    if isinstance(exc, CaptchaRequired):
        return 2
    if isinstance(exc, AuthError):
        return 1
    return 0


def pick_priority_error(current, candidate):
    """Choose the higher-priority exception while preserving the first error on ties."""
    if candidate is None:
        return current
    if current is None or error_priority(candidate) > error_priority(current):
        return candidate
    return current
