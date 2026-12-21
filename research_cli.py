#!/usr/bin/env python3
"""WorldQuant research CLI entry point; implementation lives in research_app."""

import os as _os
import sys as _sys

# Transparent Unix-socket shortcut to the unified resident `research_cli.py app serve`
# process BEFORE importing heavy modules (machine_lib/numpy/polars).
# Only skips long-running/server commands (`app serve`, `wave run`, `daemon`, `prior build`).
if __name__ == "__main__" and "--no-daemon" not in _sys.argv:
    _argv = _sys.argv[1:]
    _cmd = _argv[0] if _argv else ""
    _sub = _argv[1] if len(_argv) > 1 else ""
    _skip = (
        (_cmd == "app" and _sub == "serve")
        or (_cmd == "wave" and _sub == "run")
        or (_cmd == "daemon")
        or (_cmd == "prior" and _sub == "build")
    )
    if not _skip:
        _sock_p = _os.environ.get("WQ_RESEARCH_APP_SOCK") or f"/tmp/wq_research_app_{_os.getuid()}.sock"
        if _os.path.exists(_sock_p):
            try:
                import json as _j, socket as _s, struct as _st
                _c = _s.socket(_s.AF_UNIX, _s.SOCK_STREAM)
                _c.settimeout(120.0)
                _c.connect(_sock_p)
                if _cmd == "app" and _sub in {"status", "ping", "reload"}:
                    _payload = {"mode": "control", "tool": _sub}
                else:
                    _payload = {"mode": "cli", "argv": _argv, "cwd": _os.getcwd()}
                _c.sendall((_j.dumps(_payload) + "\n").encode("utf-8"))
                _hdr = b""
                while len(_hdr) < 12:
                    _b = _c.recv(12 - len(_hdr))
                    if not _b:
                        raise EOFError
                    _hdr += _b
                _rc, _ol, _el = _st.unpack("<iII", _hdr)
                for _fd, _n in ((_sys.stdout.buffer, _ol), (_sys.stderr.buffer, _el)):
                    _rem = _n
                    while _rem > 0:
                        _b = _c.recv(min(65536, _rem))
                        if not _b:
                            break
                        _fd.write(_b)
                        _rem -= len(_b)
                    _fd.flush()
                _c.close()
                raise SystemExit(_rc)
            except SystemExit:
                raise
            except Exception:
                pass

from research_app.app import main


if __name__ == "__main__":
    raise SystemExit(main())
