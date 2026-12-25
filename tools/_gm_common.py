"""Shared lightweight helpers for GrandMaster offline analytics tools.

Provides pre-NumPy/Polars Unix-socket daemon dispatch, optional ``orjson`` JSON
loading, and finite-float coercion without importing heavy third-party packages.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

__all__ = ["fast_loads", "safe_float", "try_dispatch_tool"]

try:
    import orjson as _orjson
    fast_loads = _orjson.loads
except Exception:
    _orjson = None
    fast_loads = json.loads


def try_dispatch_tool(
    tool_name: str, script_file: str, *, timeout: float = 30.0, skip_first_args: tuple[str, ...] = ()
) -> None:
    """Dispatch a standalone tool call to the resident daemon before heavy imports."""
    if "--no-daemon" in sys.argv:
        sys.argv = [sys.argv[0], *(a for a in sys.argv[1:] if a != "--no-daemon")]
        return
    if skip_first_args and len(sys.argv) >= 2 and sys.argv[1] in skip_first_args:
        return
    repo_root = os.path.dirname(os.path.dirname(os.path.realpath(script_file)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from research_app.app_socket import try_dispatch

    try_dispatch({"mode": "tool", "tool": tool_name, "argv": sys.argv[1:], "cwd": os.getcwd()}, timeout=timeout)


def safe_float(v: Any) -> float:
    """Coerce ``v`` to a finite float, returning ``math.nan`` otherwise."""
    if v is None or isinstance(v, bool):
        return math.nan
    try:
        x = float(v)
        return x if math.isfinite(x) else math.nan
    except (TypeError, ValueError):
        return math.nan
