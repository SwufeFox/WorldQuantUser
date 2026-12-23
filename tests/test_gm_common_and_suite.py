#!/usr/bin/env python3
"""Unit tests for tools/_gm_common.py and research_app/gm_suite.py dispatch/wrappers."""

from __future__ import annotations

import argparse
import builtins
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import _gm_common
from research_app import gm_suite
from research_app.runtime import CliError


# ---------------------------------------------------------------------------
# tools/_gm_common.py tests
# ---------------------------------------------------------------------------

def test_safe_float_handles_valid_invalid_and_non_finite_values():
    assert _gm_common.safe_float(0) == 0.0
    assert _gm_common.safe_float(42) == 42.0
    assert _gm_common.safe_float(-3.25) == -3.25
    assert _gm_common.safe_float("1.5e2") == 150.0

    for bad in (None, True, False, "", "abc", object(), float("nan"), float("inf"), float("-inf"), "inf", "-inf", "nan"):
        assert math.isnan(_gm_common.safe_float(bad)), f"expected nan for {bad!r}"


def test_fast_loads_parses_str_and_bytes_and_falls_back_to_json(monkeypatch):
    assert _gm_common.fast_loads('{"a": 1, "b": [true, null]}') == {"a": 1, "b": [True, None]}
    assert _gm_common.fast_loads(b'{"k": "v"}') == {"k": "v"}

    real_import = builtins.__import__

    def _block_orjson(name, *args, **kwargs):
        if name == "orjson":
            raise ImportError("orjson unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_orjson)
    spec = importlib.util.spec_from_file_location("_gm_common_no_orjson", TOOLS_DIR / "_gm_common.py")
    assert spec is not None and spec.loader is not None
    isolated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isolated)
    assert isolated.fast_loads is json.loads
    assert isolated.fast_loads(b'{"fallback": 2}') == {"fallback": 2}


def test_try_dispatch_tool_dispatches_payload_and_respects_skips(monkeypatch, tmp_path):
    script_file = str(REPO_ROOT / "tools" / "prior_ranker.py")
    dispatched: list[tuple[dict, float]] = []

    def _fake_try_dispatch(payload, timeout=30.0):
        dispatched.append((payload, timeout))

    monkeypatch.chdir(tmp_path)

    with patch("research_app.app_socket.try_dispatch", side_effect=_fake_try_dispatch):
        # Normal invocation dispatches with repo root on sys.path and exact payload
        monkeypatch.setattr(sys, "argv", [script_file, "gems", "--top", "5"])
        _gm_common.try_dispatch_tool("prior_ranker", script_file, timeout=30.0, skip_first_args=("build",))
        assert len(dispatched) == 1
        payload, timeout = dispatched[0]
        assert payload == {
            "mode": "tool",
            "tool": "prior_ranker",
            "argv": ["gems", "--top", "5"],
            "cwd": str(tmp_path),
        }
        assert timeout == 30.0
        assert str(REPO_ROOT) in sys.path

        # Empty argv (no subcommand) still dispatches even when skip_first_args is set
        monkeypatch.setattr(sys, "argv", [script_file])
        _gm_common.try_dispatch_tool("prior_ranker", script_file, timeout=30.0, skip_first_args=("build",))
        assert len(dispatched) == 2
        assert dispatched[1][0]["argv"] == []

        # --no-daemon skips dispatch
        monkeypatch.setattr(sys, "argv", [script_file, "--no-daemon", "gems"])
        _gm_common.try_dispatch_tool("prior_ranker", script_file, timeout=30.0, skip_first_args=("build",))
        assert len(dispatched) == 2

        # skip_first_args skips matching first arg
        monkeypatch.setattr(sys, "argv", [script_file, "build", "--help"])
        _gm_common.try_dispatch_tool("prior_ranker", script_file, timeout=30.0, skip_first_args=("build",))
        assert len(dispatched) == 2


def test_importing_gm_common_loads_zero_heavy_modules():
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(TOOLS_DIR)!r}); "
        "import _gm_common; "
        "heavy = [m for m in ('numpy', 'polars', 'research_paths', 'research_app.app') if m in sys.modules]; "
        "assert heavy == [], f'unexpected heavy imports: {heavy}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_tool_modules_expose_shared_fast_loads_and_safe_float():
    import prior_ranker
    import rsm_optimizer
    import svd_orth_audit

    assert prior_ranker._fast_loads is _gm_common.fast_loads
    assert svd_orth_audit._fast_loads is _gm_common.fast_loads
    assert rsm_optimizer._fast_loads is _gm_common.fast_loads
    assert prior_ranker._safe_float is _gm_common.safe_float
    assert rsm_optimizer._safe_float is _gm_common.safe_float


# ---------------------------------------------------------------------------
# research_app/gm_suite.py CLI wrapper tests
# ---------------------------------------------------------------------------

def _make_fake_tools():
    calls: dict[str, list[list[str]]] = {"prior": [], "svd": [], "rsm": []}

    def _make_main(name: str):
        def _main(argv: list[str]) -> int:
            calls[name].append(list(argv))
            if "--fail-usage" in argv:
                print(f"{name} bad flag", file=sys.stderr)
                return 2
            if "--fail-boom" in argv:
                print(f"{name} internal error", file=sys.stderr)
                return 1
            if "--json" in argv:
                print(json.dumps({"tool": name, "argv": argv}))
            else:
                print(f"{name} text: {' '.join(argv)}")
            return 0
        return _main

    prior = SimpleNamespace(main=_make_main("prior"))
    svd = SimpleNamespace(main=_make_main("svd"))
    rsm = SimpleNamespace(main=_make_main("rsm"))
    return (prior, svd, rsm), calls


def test_cmd_prior_validates_subcommand_strips_flags_and_injects_json():
    fake_tools, calls = _make_fake_tools()
    with patch.object(gm_suite, "_import_tools", return_value=fake_tools):
        # Missing subcommand raises CliError INVALID_INPUT
        with pytest.raises(CliError) as exc_info:
            gm_suite.cmd_prior(argparse.Namespace(prior_args=[], text=False))
        assert exc_info.value.code == "INVALID_INPUT"
        assert "missing prior subcommand" in exc_info.value.message

        # Only common flags + separator also counts as missing subcommand
        with pytest.raises(CliError) as exc_info:
            gm_suite.cmd_prior(argparse.Namespace(prior_args=["--compact", "--save", "/tmp/out.json", "--"], text=False))
        assert exc_info.value.code == "INVALID_INPUT"

        # score-spec injects --json and strips common CLI flags + leading --
        res = gm_suite.cmd_prior(
            argparse.Namespace(
                prior_args=["--compact", "--research-dir=/tmp/r", "--", "score-spec", "spec.json"],
                text=False,
            )
        )
        assert res == {"tool": "prior", "argv": ["score-spec", "spec.json", "--json"]}
        assert calls["prior"][-1] == ["score-spec", "spec.json", "--json"]

        # build does not inject --json and returns text/stderr dict
        res_build = gm_suite.cmd_prior(argparse.Namespace(prior_args=["build", "--force"], text=False))
        assert res_build == {"text": "prior text: build --force\n", "stderr": ""}
        assert calls["prior"][-1] == ["build", "--force"]

        # --text suppresses --json for recommend/gems
        res_text = gm_suite.cmd_prior(argparse.Namespace(prior_args=["gems", "--top", "3"], text=True))
        assert res_text == {"text": "prior text: gems --top 3\n", "stderr": ""}
        assert calls["prior"][-1] == ["gems", "--top", "3"]


def test_cmd_svd_and_cmd_rsm_strip_flags_inject_json_and_handle_errors():
    fake_tools, calls = _make_fake_tools()
    with patch.object(gm_suite, "_import_tools", return_value=fake_tools):
        # cmd_svd default JSON mode
        res_svd = gm_suite.cmd_svd(
            argparse.Namespace(svd_args=["--quiet", "--", "--book-svd"], text=False)
        )
        assert res_svd == {"tool": "svd", "argv": ["--book-svd", "--json"]}

        # cmd_svd text mode omits --json
        res_svd_text = gm_suite.cmd_svd(argparse.Namespace(svd_args=["--book-svd"], text=True))
        assert res_svd_text == {"text": "svd text: --book-svd\n", "stderr": ""}

        # cmd_rsm does not duplicate --json if already present
        res_rsm = gm_suite.cmd_rsm(
            argparse.Namespace(rsm_args=["--no-daemon", "--save=/tmp/x", "--json", "--ledgers", "a.jsonl"], text=False)
        )
        assert res_rsm == {"tool": "rsm", "argv": ["--json", "--ledgers", "a.jsonl"]}

        # cmd_rsm text mode
        res_rsm_text = gm_suite.cmd_rsm(argparse.Namespace(rsm_args=["--ledgers", "a.jsonl"], text=True))
        assert res_rsm_text == {"text": "rsm text: --ledgers a.jsonl\n", "stderr": ""}

        # Exit code 2 -> INVALID_INPUT; exit code 1 -> SERVICE_ERROR
        with pytest.raises(CliError) as err_usage:
            gm_suite.cmd_svd(argparse.Namespace(svd_args=["--fail-usage"], text=False))
        assert err_usage.value.code == "INVALID_INPUT"
        assert "svd bad flag" in err_usage.value.message

        with pytest.raises(CliError) as err_srv:
            gm_suite.cmd_rsm(argparse.Namespace(rsm_args=["--fail-boom"], text=False))
        assert err_srv.value.code == "SERVICE_ERROR"
        assert "rsm internal error" in err_srv.value.message

        assert len(calls["svd"]) == 3
        assert len(calls["rsm"]) == 3


# ---------------------------------------------------------------------------
# research_app/gm_suite.py _dispatch_socket_req tests
# ---------------------------------------------------------------------------

def test_dispatch_socket_req_tool_mode_and_unknown_tool(tmp_path):
    fake_tools, calls = _make_fake_tools()
    orig_cwd = os.getcwd()
    with patch.object(gm_suite, "_import_tools", return_value=fake_tools):
        for tool_name, expected_key in (
            ("prior_ranker", "prior"),
            ("svd_orth_audit", "svd"),
            ("rsm_optimizer", "rsm"),
        ):
            rc, out_b, err_b = gm_suite._dispatch_socket_req(
                {"mode": "tool", "tool": tool_name, "argv": ["--flag"], "cwd": str(tmp_path)},
                started_at=0.0,
                req_count=1,
            )
            assert rc == 0
            assert out_b.decode("utf-8") == f"{expected_key} text: --flag\n"
            assert err_b == b""
            assert calls[expected_key][-1] == ["--flag"]

        # Unknown tool (and CLI alias in tool mode) must return exit code 2 with exact message
        for bad_tool in ("nonexistent_tool", "prior"):
            rc, out_b, err_b = gm_suite._dispatch_socket_req(
                {"mode": "tool", "tool": bad_tool, "argv": []},
                started_at=0.0,
                req_count=1,
            )
            assert rc == 2
            assert out_b == b""
            assert err_b.decode("utf-8") == f"Unknown tool: {bad_tool}\n"

    assert os.getcwd() == orig_cwd


def test_dispatch_socket_req_text_fast_path_and_cli_fallback():
    fake_tools, calls = _make_fake_tools()
    with patch.object(gm_suite, "_import_tools", return_value=fake_tools):
        for alias in ("prior", "svd", "rsm"):
            rc, out_b, err_b = gm_suite._dispatch_socket_req(
                {"mode": "cli", "argv": [alias, "--text", "--top", "5"]},
                started_at=0.0,
                req_count=1,
            )
            assert rc == 0
            assert out_b.decode("utf-8") == f"{alias} text: --top 5\n"
            assert err_b == b""
            assert calls[alias][-1] == ["--top", "5"]

        # Without --text, delegates to research_app.app.main
        with patch("research_app.app.main", return_value=0) as mock_cli_main:
            rc, out_b, err_b = gm_suite._dispatch_socket_req(
                {"mode": "cli", "argv": ["prior", "gems"]},
                started_at=0.0,
                req_count=1,
            )
            assert rc == 0
            assert out_b == b""
            assert err_b == b""
            mock_cli_main.assert_called_once_with(["prior", "gems"])
