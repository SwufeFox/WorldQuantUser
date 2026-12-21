#!/usr/bin/env python3
"""HTML structure and accessibility tests for tools/aqp_strategy_maps.py."""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS_DIR))

import aqp_strategy_maps  # noqa: E402


VOID_ELEMENTS = {
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
}
TOP_LANDMARKS = {"header", "main", "aside", "nav"}


@dataclass
class Node:
    """Minimal HTML element node for structural landmark assertions."""

    tag: str
    attrs: dict[str, str]
    parent: Node | None = None
    children: list[Node] = field(default_factory=list)
    text_parts: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(self.text_parts).strip()

    def ancestors(self) -> list[Node]:
        result = []
        current = self.parent
        while current is not None:
            result.append(current)
            current = current.parent
        return result

    def iter_descendants(self):
        for child in self.children:
            yield child
            yield from child.iter_descendants()


class TreeBuilder(HTMLParser):
    """Build a lightweight DOM tree using Python's standard library HTMLParser."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("document", {})
        self._stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {key: ("" if value is None else value) for key, value in attrs}
        node = Node(tag, attr_map, parent=self._stack[-1])
        self._stack[-1].children.append(node)
        if tag not in VOID_ELEMENTS:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {key: ("" if value is None else value) for key, value in attrs}
        node = Node(tag, attr_map, parent=self._stack[-1])
        self._stack[-1].children.append(node)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self._stack) - 1, 0, -1):
            if self._stack[index].tag == tag:
                del self._stack[index:]
                break

    def handle_data(self, data: str) -> None:
        self._stack[-1].text_parts.append(data)


def parse_html(markup: str) -> Node:
    """Parse an HTML string into a Node tree."""
    parser = TreeBuilder()
    parser.feed(markup)
    parser.close()
    return parser.root


def find_all(root: Node, tag: str) -> list[Node]:
    """Return all descendant nodes matching a tag name."""
    return [node for node in root.iter_descendants() if node.tag == tag]


def find_by_id(root: Node, element_id: str) -> Node | None:
    """Return the first descendant node with the given id attribute."""
    for node in root.iter_descendants():
        if node.attrs.get("id") == element_id:
            return node
    return None


def sample_payload(view: str) -> dict:
    """Build minimal valid JSON payloads for rendering both AQP strategy maps."""
    alphas = [
        {
            "id": "AlphaA1",
            "family": "quality",
            "mechanism": "Profitability spread",
            "block": "value_quality",
            "structure_id": "abc123def456",
            "datasets": ["fundamental6"],
            "dataset_coverage": "verified",
            "universe": "TOP3000",
            "delay": 1,
            "train_start": "2016-01-01",
            "train_end": "2022-01-01",
            "train_sharpe": 1.85,
            "train_fitness": 1.42,
            "pnl_state": "available",
            "pnl_points": 1200,
            "theme": {"state": "matched", "names": ["Quality"], "check_results": ["PASS"]},
            "aqp_tags": ["AQP202611"],
            "tags_known": True,
        },
        {
            "id": "AlphaB2",
            "family": "analyst",
            "mechanism": "Estimate revision dispersion",
            "block": "analyst_dispersion",
            "structure_id": "def456abc789",
            "datasets": ["analyst4"],
            "dataset_coverage": "verified",
            "universe": "TOP3000",
            "delay": 1,
            "train_start": "2016-01-01",
            "train_end": "2022-01-01",
            "train_sharpe": 1.62,
            "train_fitness": 1.18,
            "pnl_state": "available",
            "pnl_points": 1200,
            "theme": {"state": "not_matched", "names": [], "check_results": ["FAIL"]},
            "aqp_tags": [],
            "tags_known": True,
        },
    ]
    common = {
        "generated_at": "2026-11-01T00:00:00Z",
        "cohort": {
            "count": len(alphas),
            "source": aqp_strategy_maps.ROSTER_SOURCE,
            "cycle": "202611",
            "captured_at": "2026-11-01T00:00:00Z",
        },
        "alphas": alphas,
        "links": {key: value[1] for key, value in aqp_strategy_maps.TEMPLATES.items()},
    }
    if view == "correlation":
        return {
            **common,
            "pairwise": {
                "min_overlap": 200,
                "default_threshold": 0.70,
                "measured": 1,
                "unknown": 0,
                "pairs": [{"a": "AlphaA1", "b": "AlphaB2", "n": 1200, "r": 0.74}],
                "forest": [
                    {
                        "strength": 0.74,
                        "children": [{"id": "AlphaA1"}, {"id": "AlphaB2"}],
                    }
                ],
            },
        }
    return common


class AqStrategyMapsAccessibilityTests(unittest.TestCase):
    """Verify landmark hierarchy, labels, live regions, swatches, and shared CSS."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="aqp-maps-test-")
        self.addCleanup(self._tmpdir.cleanup)
        self.output_dir = Path(self._tmpdir.name)
        self.rendered: dict[str, str] = {}
        self.trees: dict[str, Node] = {}
        for view, (template_name, output_name) in aqp_strategy_maps.TEMPLATES.items():
            destination = self.output_dir / output_name
            aqp_strategy_maps.render_map(
                TOOLS_DIR / template_name,
                destination,
                sample_payload(view),
            )
            markup = destination.read_text(encoding="utf-8")
            self.rendered[view] = markup
            self.trees[view] = parse_html(markup)

    def test_top_level_landmark_hierarchy(self) -> None:
        for view, tree in self.trees.items():
            with self.subTest(view=view):
                headers = find_all(tree, "header")
                mains = find_all(tree, "main")
                asides = find_all(tree, "aside")
                self.assertEqual(len(headers), 1)
                self.assertEqual(len(mains), 1)
                self.assertEqual(len(asides), 1)

                for landmark in (headers[0], mains[0], asides[0]):
                    ancestor_tags = {node.tag for node in landmark.ancestors()}
                    self.assertTrue(
                        ancestor_tags.isdisjoint(TOP_LANDMARKS),
                        f"<{landmark.tag}> must not be nested inside another landmark: {ancestor_tags}",
                    )

    def test_header_heading_and_cross_map_nav_landmark(self) -> None:
        expected_links = {"correlation": "theme-page", "theme": "switch-map"}
        for view, tree in self.trees.items():
            with self.subTest(view=view):
                header = find_all(tree, "header")[0]
                headings = find_all(tree, "h1")
                self.assertEqual(len(headings), 1)
                self.assertIs(headings[0].parent, header)

                navs = find_all(tree, "nav")
                self.assertEqual(len(navs), 1)
                nav = navs[0]
                self.assertIs(nav.parent, header)
                self.assertTrue(nav.attrs.get("aria-label", "").strip())
                self.assertEqual(len(nav.children), 1)
                link = nav.children[0]
                self.assertEqual(link.tag, "a")
                self.assertEqual(link.attrs.get("id"), expected_links[view])
                self.assertNotIn("nav", {node.tag for node in headings[0].ancestors()})

    def test_aside_accessible_name_and_scoped_status_live_region(self) -> None:
        expected_status_ids = {"correlation": "pair-status", "theme": "detail-status"}
        for view, tree in self.trees.items():
            with self.subTest(view=view):
                aside = find_all(tree, "aside")[0]
                self.assertNotIn("aria-live", aside.attrs)

                aria_label = aside.attrs.get("aria-label", "").strip()
                labelled_by = aside.attrs.get("aria-labelledby", "").strip()
                if aria_label:
                    has_name = True
                elif labelled_by:
                    target = find_by_id(tree, labelled_by)
                    has_name = target is not None and bool(target.text)
                else:
                    has_name = False
                self.assertTrue(has_name, "<aside> must have a non-empty aria-label or valid aria-labelledby")

                status_node = find_by_id(tree, expected_status_ids[view])
                self.assertIsNotNone(status_node)
                self.assertEqual(status_node.attrs.get("role"), "status")
                self.assertNotIn(aside, status_node.ancestors())

    def test_correlation_decorative_swatches_are_aria_hidden(self) -> None:
        tree = self.trees["correlation"]
        dots = [
            node for node in find_all(tree, "i")
            if "dot" in node.attrs.get("class", "").split()
        ]
        self.assertEqual(len(dots), 5)
        for dot in dots:
            self.assertEqual(dot.attrs.get("aria-hidden"), "true")

    def test_shared_focus_and_forced_colors_css_injected_standalone(self) -> None:
        for view, markup in self.rendered.items():
            tree = self.trees[view]
            with self.subTest(view=view):
                self.assertNotIn(aqp_strategy_maps.SHARED_CSS_MARKER, markup)
                self.assertNotIn("<!--MAP_DATA-->", markup)

                shared_style = find_by_id(tree, "shared-shell-css")
                self.assertIsNotNone(shared_style)
                css = shared_style.text
                for selector in (
                    "a:focus-visible",
                    "button:focus-visible",
                    "input:focus-visible",
                    "summary:focus-visible",
                    "canvas:focus-visible",
                ):
                    self.assertIn(selector, css)

                self.assertIn("@media (forced-colors: active)", css)
                self.assertRegex(
                    css,
                    re.compile(r'\.choices\s+button\[aria-pressed="true"\][\s\S]*?border\s*:', re.MULTILINE),
                )

                # Standalone single-file HTML: no external stylesheets or scripts.
                external_links = [
                    node for node in find_all(tree, "link")
                    if node.attrs.get("rel") == "stylesheet"
                ]
                external_scripts = [
                    node for node in find_all(tree, "script")
                    if "src" in node.attrs
                ]
                self.assertEqual(external_links, [])
                self.assertEqual(external_scripts, [])

    def test_render_map_requires_both_markers(self) -> None:
        missing_css = self.output_dir / "missing_css.html"
        missing_css.write_text("<html><body><!--MAP_DATA--></body></html>", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "shared shell CSS marker"):
            aqp_strategy_maps.render_map(missing_css, self.output_dir / "out1.html", {})

        missing_data = self.output_dir / "missing_data.html"
        missing_data.write_text(
            f"<html><head>{aqp_strategy_maps.SHARED_CSS_MARKER}</head><body></body></html>",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "map data marker"):
            aqp_strategy_maps.render_map(missing_data, self.output_dir / "out2.html", {})


if __name__ == "__main__":
    unittest.main()
