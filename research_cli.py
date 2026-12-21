#!/usr/bin/env python3
"""WorldQuant research CLI entry point; implementation lives in research_app."""

import os as _os
import sys as _sys

# Transparent Unix-socket shortcut to the unified resident `research_cli.py app serve`
# process BEFORE importing heavy modules (machine_lib/numpy/polars).
# Whitelist ONLY fast offline commands so slow HTTP commands (alpha check/describe,
# wave run, catalog, forum) never head-of-line block millisecond `wq` queries.
if __name__ == "__main__" and "--no-daemon" not in _sys.argv:
    _argv = _sys.argv[1:]
    _cmd = _argv[0] if _argv else ""
    _sub = _argv[1] if len(_argv) > 1 else ""
    _fast_cmds = {"prior", "svd", "rsm", "themes", "brief", "help", "schema", "app"}
    _use_daemon = (
        _cmd in _fast_cmds
        and not (_cmd == "app" and _sub == "serve")
        and not (_cmd == "prior" and _sub == "build")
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
