"""Regression tests for acyclic brain_core submodule imports and static machine_lib facade."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
BRAIN_CORE = ROOT / "brain_core"

SUBMODULES = (
    "brain_core.config",
    "brain_core.errors",
    "brain_core.transport",
    "brain_core.auth",
    "brain_core.catalog",
    "brain_core.alphas",
    "brain_core.simulations",
    "brain_core.client",
    "machine_lib",
)

ALLOWED_TOP_LEVEL_CORE_DEPS = {
    "config": set(),
    "errors": set(),
    "transport": {"config", "errors"},
    "auth": {"config", "errors", "transport"},
    "catalog": {"config", "errors", "transport", "auth"},
    "alphas": {"config", "errors", "transport", "auth"},
    "simulations": {"config", "errors", "transport", "auth", "alphas"},
    "client": {"errors", "auth", "catalog", "alphas", "simulations"},
}


@pytest.mark.parametrize("module_name", SUBMODULES)
def test_direct_module_import_succeeds_in_fresh_interpreter(module_name: str):
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Importing {module_name} failed:\n{proc.stderr}"


def test_brain_core_has_no_machine_lib_imports_or_ml_alias():
    for path in sorted(BRAIN_CORE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id != "_ml", f"Found _ml reference in {path.name}:{node.lineno}"
            elif isinstance(node, ast.alias):
                assert node.asname != "_ml", f"Found _ml alias in {path.name}"
                assert node.name != "machine_lib", f"Found machine_lib import in {path.name}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "machine_lib", (
                    f"Found from machine_lib import in {path.name}:{node.lineno}"
                )


def test_machine_lib_is_static_facade_without_getattr():
    tree = ast.parse((ROOT / "machine_lib.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.name != "__getattr__", "machine_lib.py must not define __getattr__"
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assert target.id != "_CORE_MODULES", (
                        "machine_lib.py must not define _CORE_MODULES"
                    )


def test_brain_core_modules_enforce_one_way_top_level_dag():
    core_modules = set(ALLOWED_TOP_LEVEL_CORE_DEPS)
    discovered = {p.stem for p in BRAIN_CORE.glob("*.py") if p.stem != "__init__"}
    assert discovered == core_modules, (
        f"brain_core modules changed ({discovered ^ core_modules}); update ALLOWED_TOP_LEVEL_CORE_DEPS"
    )

    for mod_name, allowed in ALLOWED_TOP_LEVEL_CORE_DEPS.items():
        path = BRAIN_CORE / f"{mod_name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                if node.level == 1:
                    if node.module in core_modules:
                        found.add(node.module)
                    elif node.module is None:
                        for alias in node.names:
                            if alias.name in core_modules:
                                found.add(alias.name)
                elif node.level == 0 and node.module and node.module.startswith("brain_core"):
                    parts = node.module.split(".")
                    if len(parts) >= 2 and parts[1] in core_modules:
                        found.add(parts[1])
                    elif len(parts) == 1:
                        for alias in node.names:
                            if alias.name in core_modules:
                                found.add(alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    if len(parts) >= 2 and parts[0] == "brain_core" and parts[1] in core_modules:
                        found.add(parts[1])
        unexpected = found - allowed
        assert not unexpected, (
            f"brain_core/{mod_name}.py has disallowed top-level brain_core imports: {unexpected}"
        )


def test_importing_machine_lib_keeps_optional_dependencies_lazy():
    code = (
        "import sys, machine_lib; "
        "loaded = [m for m in ('polars', 'requests') if m in sys.modules]; "
        "assert not loaded, f'Eagerly imported optional deps: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stderr}"
