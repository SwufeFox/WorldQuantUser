"""JSON and exit-code primitives shared by the research CLI and offline tools."""

import argparse
import json
import sys


EXIT_CODES = {
    "OK": 0,
    "USAGE": 2,
    "INVALID_INPUT": 2,
    "CONFIRM_REQUIRED": 2,
    "AUTH_MISSING": 3,
    "AUTH_FAILED": 3,
    "AUTH_CAPTCHA": 3,
    "ACCESS_DENIED": 3,
    "RATE_LIMITED": 4,
    "SESSION_BUSY": 4,
    "SERVICE_ERROR": 4,
    "NOT_FOUND": 5,
    "SIMULATION_FAILED": 6,
    "SUBMIT_DISABLED": 7,
    "GATE_SKIPPED": 8,
    "INTERRUPTED": 130,
}


class CliError(Exception):
    """A machine-readable failure with a stable code and an actionable hint."""

    def __init__(self, code, message, hint=None, details=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.details = details

    @property
    def exit_code(self):
        """Return the runtime exit status for this error."""
        return EXIT_CODES.get(self.code, EXIT_CODES["INVALID_INPUT"])


class OfflineArgumentParser(argparse.ArgumentParser):
    """Keep usage failures in the shared JSON envelope."""

    def error(self, message):
        """Raise the usage error for the caller to serialize."""
        raise CliError("USAGE", message, "Run with --help for usage.")


def error_body(exc):
    """Build the common error object."""
    body = {"code": exc.code, "message": exc.message, "hint": exc.hint}
    details = getattr(exc, "details", None)
    if details is not None:
        body["details"] = details
    return body


def json_document(payload, compact=False):
    """Encode one JSON document followed by a newline."""
    return json.dumps(payload, ensure_ascii=False, indent=None if compact else 2,
                      separators=(",", ":") if compact else None, default=str) + "\n"


def run_offline(command, operation):
    """Emit one result or error document from an offline operation."""
    try:
        data, status = operation()
    except Exception as failure:
        if isinstance(failure, CliError):
            error = failure
        elif isinstance(failure, FileNotFoundError):
            error = CliError("NOT_FOUND", str(failure), "Check the input and resolved research directory.")
        elif isinstance(failure, (TypeError, ValueError)):
            error = CliError("INVALID_INPUT", str(failure), "Check input values and run with --help.")
        else:
            error = CliError("SERVICE_ERROR", str(failure), "Check the local store and file permissions.")
    except KeyboardInterrupt:
        error = CliError("INTERRUPTED", "cancelled")
    else:
        sys.stdout.write(json_document(data, compact=True))
        return status
    sys.stdout.write(json_document({"ok": False, "command": command, "error": error_body(error)}, compact=True))
    print(f"{error.code}: {error.message}", file=sys.stderr)
    if error.hint:
        print(error.hint, file=sys.stderr)
    return error.exit_code
