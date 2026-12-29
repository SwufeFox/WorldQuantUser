"""Bundled JSON rule and schema resources for offline AST, unit, and annotation checks."""

from __future__ import annotations

from importlib import resources
import json


def resource_path(filename: str) -> str:
    """Return the filesystem path string to a bundled JSON resource in `brain_core.data`."""
    return str(resources.files(__name__).joinpath(filename))


def load_json_resource(filename: str) -> dict:
    """Load and parse a bundled UTF-8 JSON resource from `brain_core.data` via `importlib.resources`."""
    text = resources.files(__name__).joinpath(filename).read_text(encoding="utf-8")
    return json.loads(text)
