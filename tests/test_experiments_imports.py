"""Regression tests for acyclic experiment submodule imports and narrowed facade."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
RESEARCH_APP = ROOT / "research_app"

SUBMODULES = (
    "research_app.exp_common",
    "research_app.exp_probe_recovery",
    "research_app.exp_probe_spec",
    "research_app.exp_sim",
    "research_app.exp_compare",
    "research_app.experiments",
)

ALLOWED_TOP_LEVEL_EXP_DEPS = {
    "exp_common": set(),
    "exp_probe_recovery": {"exp_common"},
    "exp_probe_spec": {"exp_common", "exp_probe_recovery"},
    "exp_sim": {"exp_common"},
    "exp_compare": {"exp_common", "exp_probe_spec", "exp_probe_recovery"},
    "experiments": {"exp_common", "exp_sim", "exp_probe_spec", "exp_probe_recovery"},
}


@pytest.mark.parametrize("module_name", SUBMODULES)
def test_direct_submodule_import_succeeds_in_fresh_interpreter(module_name: str):
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Importing {module_name} failed:\n{proc.stderr}"


def test_experiments_has_no_noqa_e402_and_submodules_have_no_exp_alias():
    experiments_src = (RESEARCH_APP / "experiments.py").read_text(encoding="utf-8")
    assert "noqa: E402" not in experiments_src

    for name in ("exp_common", "exp_compare", "exp_sim", "exp_probe_spec", "exp_probe_recovery"):
        path = RESEARCH_APP / f"{name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id != "_exp", f"Found _exp reference in {path.name}:{node.lineno}"
            elif isinstance(node, ast.alias):
                assert node.asname != "_exp", f"Found _exp alias in {path.name}"


def test_experiment_modules_enforce_one_way_top_level_dag():
    exp_modules = set(ALLOWED_TOP_LEVEL_EXP_DEPS)
    for mod_name, allowed in ALLOWED_TOP_LEVEL_EXP_DEPS.items():
        path = RESEARCH_APP / f"{mod_name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = set()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                if node.module in exp_modules:
                    found.add(node.module)
                elif node.module is None:
                    for alias in node.names:
                        if alias.name in exp_modules:
                            found.add(alias.name)
        unexpected = found - allowed
        assert not unexpected, f"{mod_name}.py has disallowed top-level exp imports: {unexpected}"


def test_experiments_has_no_unused_exp_submodule_reexports():
    path = RESEARCH_APP / "experiments.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module and node.module.startswith("exp_"):
            for alias in node.names:
                bound = alias.asname or alias.name
                if bound == "_simulation_checkpoint_callback":
                    continue
                imported[bound] = node.module
    used_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    unused = {name: mod for name, mod in imported.items() if name not in used_names}
    assert not unused, f"experiments.py has unused exp_* re-exports: {unused}"

