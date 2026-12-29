"""Automated code hygiene guardrails: Ruff dead-code lint, import boundaries, and lazy CLI startup."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _prod_py_files() -> list[Path]:
    return [
        p for p in sorted(ROOT.rglob("*.py"))
        if not any(part.startswith(".") for part in p.relative_to(ROOT).parts)
        and "__pycache__" not in p.parts
        and p.parts[len(ROOT.parts)] != "tests"
    ]


def test_ruff_unused_and_syntax_clean() -> None:
    """Enforce the Ruff hygiene ruleset configured in pyproject.toml."""
    ruff = shutil.which("ruff")
    if ruff is None:
        pytest.skip("ruff executable is not installed in this environment")
    proc = subprocess.run(
        [ruff, "check", "--config", str(ROOT / "pyproject.toml"), str(ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ruff hygiene check failed:\n{proc.stdout}{proc.stderr}"


def test_core_and_research_app_import_boundaries() -> None:
    """Enforce AGENTS.md import boundaries for core libraries and research_app modules."""
    core_files = (
        [p for p in sorted(ROOT.glob("*.py")) if p.name != "research_cli.py"]
        + sorted((ROOT / "brain_core").rglob("*.py"))
        + sorted((ROOT / "db").rglob("*.py"))
    )

    core_violations: list[str] = []
    for path in core_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in ("research_app", "tools"):
                        core_violations.append(f"{path.relative_to(ROOT)}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in ("research_app", "tools"):
                    core_violations.append(f"{path.relative_to(ROOT)}:{node.lineno} from {node.module}")
    assert not core_violations, "Core library import boundary violated:\n" + "\n".join(core_violations)

    app_violations: list[str] = []
    for path in sorted((ROOT / "research_app").glob("*.py")):
        if path.name == "gm_suite.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "tools":
                        app_violations.append(f"{path.relative_to(ROOT)}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] == "tools":
                    app_violations.append(f"{path.relative_to(ROOT)}:{node.lineno} from {node.module}")
    assert not app_violations, "research_app must not import tools:\n" + "\n".join(app_violations)


def test_no_unreachable_private_top_level_helpers() -> None:
    """Every private top-level helper (_*) in production code must be reachable from live callers."""
    parsed: dict[Path, tuple[ast.Module, dict[str, int]]] = {}
    for path in _prod_py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        refs: dict[str, int] = defaultdict(int)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                refs[node.id] += 1
            elif isinstance(node, ast.Attribute):
                refs[node.attr] += 1
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    refs[alias.name] += 1
        parsed[path] = (tree, refs)

    dead: list[str] = []
    for path, (tree, _) in parsed.items():
        fn_nodes = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        ext_refs: dict[str, int] = defaultdict(int)
        for other, (_, other_refs) in parsed.items():
            if other == path:
                continue
            for name, count in other_refs.items():
                ext_refs[name] += count

        mod_refs: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    mod_refs.add(sub.id)
                elif isinstance(sub, ast.Attribute):
                    mod_refs.add(sub.attr)

        callees: dict[str, set[str]] = {}
        for name, fn in fn_nodes.items():
            targets: set[str] = set()
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Name) and sub.id in fn_nodes and sub.id != name:
                    targets.add(sub.id)
                elif isinstance(sub, ast.Attribute) and sub.attr in fn_nodes and sub.attr != name:
                    targets.add(sub.attr)
            callees[name] = targets

        roots = {
            name for name in fn_nodes
            if not name.startswith("_") or ext_refs[name] > 0 or name in mod_refs
        }
        reachable = set(roots)
        stack = list(roots)
        while stack:
            cur = stack.pop()
            for nxt in callees.get(cur, ()):
                if nxt not in reachable:
                    reachable.add(nxt)
                    stack.append(nxt)

        for name in fn_nodes:
            if name not in reachable:
                dead.append(f"{path.relative_to(ROOT)}:{fn_nodes[name].lineno} {name}")

    assert not dead, "Unreachable private top-level helpers found:\n" + "\n".join(dead)


def test_daemon_client_socket_avoids_heavy_imports() -> None:
    """Thin Unix-socket dispatch clients must stay stdlib-only so warm daemon calls pay zero cold-start."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "import research_app.app_socket, tools._gm_common; "
            "loaded = [m for m in ('numpy', 'polars', 'requests', 'research_app.app') if m in sys.modules]; "
            "assert not loaded, f'eager heavy imports in thin daemon client: {loaded}'",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Daemon client thin-import check failed:\n{proc.stdout}{proc.stderr}"
