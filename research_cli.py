#!/usr/bin/env python3
"""WorldQuant research CLI entry point; implementation lives in research_app."""

import os as _os
import sys as _sys


def _extract_cmd_pair(argv: list[str]) -> tuple[str, str]:
    """Return ``(command, subcommand)`` skipping leading global CLI flags."""
    found: list[str] = []
    i = 0
    n = len(argv)
    while i < n and len(found) < 2:
        tok = argv[i]
        if tok in {"--research-dir", "--save"}:
            i += 2
            continue
        if tok.startswith("--"):
            i += 1
            continue
        found.append(tok)
        i += 1
    cmd = found[0] if found else ""
    sub = found[1] if len(found) > 1 else ""
    return cmd, sub


# Transparent Unix-socket shortcut to the unified warm-memory `research_cli.py app serve`
# daemon BEFORE importing heavy modules in this thin client process.
# Routes all fast offline/local commands so the daemon warms NumPy/Polars/handlers once
# and serves subsequent calls in milliseconds, while keeping slow HTTP/blocking commands
# off the single-threaded socket so they never head-of-line block fast queries.
if __name__ == "__main__" and "--no-daemon" not in _sys.argv:
    _argv = _sys.argv[1:]
    _cmd, _sub = _extract_cmd_pair(_argv)
    _fast_cmds = {
        "prior", "svd", "rsm", "themes", "brief", "help", "schema", "app",
        "ask", "views", "ablate", "compare", "format", "health",
        "pairs", "marginal", "independence", "legs", "mine", "prune", "benchmark",
        "breed", "cache", "labs", "runs", "inspect", "inbox", "shelf", "ledger",
    }
    _use_daemon = (
        (
            _cmd in _fast_cmds
            and not (_cmd == "app" and _sub == "serve")
            and not (_cmd == "prior" and _sub == "build")
            and not (_cmd == "shelf" and _sub == "sync")
            and not (_cmd == "ledger" and _sub in {"sync", "record"})
        )
        or (_cmd == "lint" and "--offline" in _argv)
    )
    if _use_daemon:
        from research_app.app_socket import try_dispatch as _try_dispatch
        if _cmd == "app" and _sub in {"status", "ping", "reload"}:
            _payload = {"mode": "control", "tool": _sub}
        else:
            _payload = {"mode": "cli", "argv": _argv, "cwd": _os.getcwd()}
        _try_dispatch(_payload, timeout=120.0)

from research_app.app import main


if __name__ == "__main__":
    raise SystemExit(main())
