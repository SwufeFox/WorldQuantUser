"""Regression tests for acyclic brain_core submodule imports and static machine_lib facade."""

from __future__ import annotations

import ast
import shutil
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


def _is_ml_expr(expr: ast.AST, ml_aliases: set[str]) -> bool:
    if isinstance(expr, ast.Name) and expr.id in ml_aliases:
        return True
    return isinstance(expr, ast.Attribute) and expr.attr in {"ml", "machine_lib"}


def _collect_machine_lib_references(*, include_tests: bool = True) -> set[str]:
    refs: set[str] = set()
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        if not include_tests and rel.parts[0] == "tests":
            continue
        if rel == Path("machine_lib.py") or rel.parts[0] == "brain_core":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        ml_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "machine_lib":
                        ml_aliases.add(alias.asname or alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module == "machine_lib":
                for alias in node.names:
                    refs.add(alias.name)

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and _is_ml_expr(node.value, ml_aliases):
                refs.add(node.attr)
            elif isinstance(node, ast.Call):
                if (
                    len(node.args) >= 2
                    and _is_ml_expr(node.args[0], ml_aliases)
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    refs.add(node.args[1].value)
                if (
                    len(node.args) >= 1
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and node.args[0].value.startswith("machine_lib.")
                ):
                    refs.add(node.args[0].value.split(".", 1)[1].split(".", 1)[0])
    return refs


def test_machine_lib_explicit_all_no_unreferenced_private_reexports_and_zero_f401():
    ml_path = ROOT / "machine_lib.py"
    tree = ast.parse(ml_path.read_text(encoding="utf-8"))

    all_names: list[str] | None = None
    imported: dict[str, tuple[str | None, bool]] = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name
                imported[bound] = (None, alias.asname == alias.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name
                imported[bound] = (node.module, alias.asname == alias.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    assert isinstance(node.value, (ast.List, ast.Tuple)), (
                        "machine_lib.__all__ must be a literal list or tuple of strings"
                    )
                    all_names = []
                    for elt in node.value.elts:
                        assert isinstance(elt, ast.Constant) and isinstance(elt.value, str), (
                            "machine_lib.__all__ must only contain string literals"
                        )
                        all_names.append(elt.value)

    assert all_names is not None and all_names, "machine_lib.py must define a non-empty __all__"
    assert len(all_names) == len(set(all_names)), "machine_lib.__all__ contains duplicate entries"
    all_set = set(all_names)
    assert "get_credentials" in all_set, "machine_lib.__all__ must include get_credentials"
    private_in_all = sorted(name for name in all_set if name.startswith("_"))
    assert not private_in_all, f"machine_lib.__all__ must not expose private names: {private_in_all}"
    unbound_in_all = sorted(all_set - set(imported))
    assert not unbound_in_all, f"machine_lib.__all__ lists unbound names: {unbound_in_all}"

    undeclared = sorted(
        name for name, (_mod, is_explicit_alias) in imported.items()
        if name not in all_set and not is_explicit_alias
    )
    assert not undeclared, (
        f"machine_lib.py has imports neither in __all__ nor explicitly re-exported: {undeclared}"
    )

    referenced = _collect_machine_lib_references()
    unreferenced_private = {
        name: mod
        for name, (mod, _is_explicit_alias) in imported.items()
        if name.startswith("_") and name not in referenced
    }
    assert not unreferenced_private, (
        f"machine_lib.py has unreferenced private re-exports: {unreferenced_private}"
    )

    # Also ensure production modules never reference missing attributes on machine_lib.
    prod_referenced = _collect_machine_lib_references(include_tests=False)
    unresolved = sorted(prod_referenced - set(imported) - {"__all__", "__file__", "__name__"})
    assert not unresolved, (
        f"Production code references missing machine_lib attributes: {unresolved}"
    )

    ruff_bin = shutil.which("ruff")
    if ruff_bin is not None:
        proc = subprocess.run(
            [ruff_bin, "check", "--select", "F401", str(ml_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"ruff F401 failed on machine_lib.py:\n{proc.stdout}\n{proc.stderr}"

