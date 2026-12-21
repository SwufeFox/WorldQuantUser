"""Regression tests for AQP strategy map HTML templates and rendering."""

from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
CORRELATION_TEMPLATE = TOOLS_DIR / "aqp_correlation_map.html"

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import aqp_strategy_maps  # noqa: E402


class _StyleAndDomParser(HTMLParser):
    """Collect inline <style> CSS blocks and element traversal order."""

    def __init__(self) -> None:
        super().__init__()
        self.styles: list[str] = []
        self._in_style = False
        self._style_chunks: list[str] = []
        self.elements: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        self.elements.append((tag.lower(), attr_map))
        if tag.lower() == "style":
            self._in_style = True
            self._style_chunks = []

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "style" and self._in_style:
            self.styles.append("".join(self._style_chunks))
            self._in_style = False
            self._style_chunks = []

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._style_chunks.append(data)


def _strip_css_comments(css: str) -> str:
    return re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)


def _extract_media_blocks(css: str) -> list[tuple[str, str]]:
    """Extract (media_query, body) tuples from a CSS stylesheet."""
    cleaned = _strip_css_comments(css)
    blocks: list[tuple[str, str]] = []
    for match in re.finditer(r"@media\b([^{]*)\{", cleaned, flags=re.IGNORECASE):
        query = " ".join(match.group(1).split())
        start = match.end()
        depth = 1
        index = start
        while index < len(cleaned) and depth > 0:
            char = cleaned[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            index += 1
        blocks.append((query, cleaned[start : index - 1]))
    return blocks


def _parse_rules(css_block: str) -> list[tuple[list[str], dict[str, str]]]:
    """Parse selector-list and declaration mappings from a flat CSS block."""
    rules: list[tuple[list[str], dict[str, str]]] = []
    for match in re.finditer(r"([^{}]+)\{([^{}]*)\}", css_block):
        selectors = [" ".join(sel.strip().split()) for sel in match.group(1).split(",") if sel.strip()]
        declarations: dict[str, str] = {}
        for item in match.group(2).split(";"):
            if ":" not in item:
                continue
            prop, value = item.split(":", 1)
            declarations[prop.strip().lower()] = " ".join(value.strip().split()).lower()
        rules.append((selectors, declarations))
    return rules


def test_correlation_map_media_queries_do_not_reorder_aside() -> None:
    """No @media rule in aqp_correlation_map.html may set CSS `order` on aside."""
    parser = _StyleAndDomParser()
    parser.feed(CORRELATION_TEMPLATE.read_text(encoding="utf-8"))
    css = "\n".join(parser.styles)
    media_blocks = _extract_media_blocks(css)
    assert media_blocks, "expected at least one @media block in aqp_correlation_map.html"

    found_mobile_aside_static = False
    for query, body in media_blocks:
        for selectors, declarations in _parse_rules(body):
            targets_aside = any(re.search(r"\baside\b", sel) for sel in selectors)
            if targets_aside:
                assert "order" not in declarations, (
                    f"@media ({query}) must not set CSS order on aside: {selectors} -> {declarations}"
                )
                if "max-width: 860px" in query and declarations.get("position") == "static":
                    found_mobile_aside_static = True

    assert found_mobile_aside_static, "expected @media (max-width: 860px) to keep aside { position: static }"


def test_correlation_map_dom_order_and_jump_link() -> None:
    """Matrix section, canvas, and jump link must precede aside#pair-details in DOM order."""
    parser = _StyleAndDomParser()
    parser.feed(CORRELATION_TEMPLATE.read_text(encoding="utf-8"))

    def find_index(predicate) -> int:
        for idx, (tag, attrs) in enumerate(parser.elements):
            if predicate(tag, attrs):
                return idx
        raise AssertionError("expected element not found in template")

    threshold_idx = find_index(lambda tag, attrs: tag == "input" and attrs.get("id") == "threshold")
    matrix_idx = find_index(lambda tag, attrs: tag == "section" and "matrix" in (attrs.get("class") or "").split())
    canvas_idx = find_index(lambda tag, attrs: tag == "canvas" and attrs.get("id") == "heatmap")
    jump_idx = find_index(lambda tag, attrs: tag == "a" and attrs.get("href") == "#pair-details")
    aside_idx = find_index(lambda tag, attrs: tag == "aside" and attrs.get("id") == "pair-details")

    assert threshold_idx < matrix_idx < canvas_idx < jump_idx < aside_idx
    aside_attrs = parser.elements[aside_idx][1]
    assert aside_attrs.get("aria-live") == "polite"


def test_render_map_embeds_data_without_css_order_override(tmp_path: Path) -> None:
    """Rendered correlation map embeds JSON data while preserving DOM/CSS order invariants."""
    payload = {
        "generated_at": "2026-12-21T00:00:00Z",
        "cohort": {"count": 2, "source": "test", "cycle": "202612"},
        "links": {"theme": "aqp-theme-map.html", "correlation": "aqp-correlation-map.html"},
        "alphas": [
            {
                "id": "ALPHA1",
                "family": "quality",
                "block": "value_quality",
                "universe": "TOP3000",
                "mechanism": "earnings quality",
                "train_sharpe": 1.8,
                "train_fitness": 1.2,
                "train_start": "2018-01-01",
                "train_end": "2023-01-01",
            },
            {
                "id": "ALPHA2",
                "family": "analyst",
                "block": "analyst_dispersion",
                "universe": "TOP3000",
                "mechanism": "revision dispersion",
                "train_sharpe": 1.6,
                "train_fitness": 1.1,
                "train_start": "2018-01-01",
                "train_end": "2023-01-01",
            },
        ],
        "pairwise": {
            "min_overlap": 200,
            "default_threshold": 0.70,
            "measured": 1,
            "unknown": 0,
            "pairs": [{"a": "ALPHA1", "b": "ALPHA2", "n": 500, "r": 0.78}],
            "forest": [{"strength": 0.78, "children": [{"id": "ALPHA1"}, {"id": "ALPHA2"}]}],
        },
    }
    destination = tmp_path / "aqp-correlation-map.html"
    aqp_strategy_maps.render_map(CORRELATION_TEMPLATE, destination, payload)
    html = destination.read_text(encoding="utf-8")

    assert 'id="map-data"' in html
    assert 'id="pair-details"' in html
    assert 'href="#pair-details"' in html
    assert "order: -1" not in html
    match = re.search(r'<script type="application/json" id="map-data">(.*?)</script>', html)
    assert match is not None
    assert json.loads(match.group(1))["cohort"]["count"] == 2
