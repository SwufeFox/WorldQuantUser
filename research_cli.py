#!/usr/bin/env python3
"""WorldQuant research CLI entry point; implementation lives in research_app."""

import os as _os
import sys as _sys

# Bound Polars thread-pool RSS on 2-vCPU / 8-GiB hosts before Polars initializes.
_os.environ.setdefault("POLARS_MAX_THREADS", "2")


# Transparent Unix-socket shortcut to the unified warm-memory `research_cli.py app serve`
# daemon BEFORE importing heavy modules in this thin client process.
# Routes all fast offline/local commands so the daemon warms NumPy/Polars/handlers once
# and serves subsequent calls in milliseconds, while keeping slow HTTP/blocking commands
# off the warm socket so they never stall fast queries.
def main(argv=None) -> int:
    """Run the WorldQuant research CLI, routing fast commands via warm Unix socket first."""
    if argv is None:
        from research_app.app_socket import (
            extract_cmd_pair as _extract_cmd_pair,
            is_fast_cli_argv as _is_fast_cli_argv,
            try_dispatch as _try_dispatch,
        )

        _argv = _sys.argv[1:]
        if _is_fast_cli_argv(_argv):
            _cmd, _sub = _extract_cmd_pair(_argv)
            if _cmd == "daemon" and _sub in {"ping", "reload"} and len(_argv) == 2:
                _payload = {"mode": "control", "tool": _sub}
            else:
                _payload = {"mode": "cli", "argv": _argv, "cwd": _os.getcwd()}
            _try_dispatch(_payload, timeout=120.0)

    from research_app.app import main as _app_main

    return _app_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
