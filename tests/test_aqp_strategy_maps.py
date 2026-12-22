#!/usr/bin/env python3
"""HTML structure and accessibility tests for tools/aqp_strategy_maps.py."""

from __future__ import annotations

from dataclasses import dataclass, field
from html.parser import HTMLParser
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
CORRELATION_TEMPLATE = TOOLS_DIR / "aqp_correlation_map.html"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS_DIR) not in sys.path:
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
    """Verify landmark hierarchy, labels, live regions, swatches, CSS order, and shared CSS."""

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

    def test_correlation_map_media_queries_do_not_reorder_aside(self) -> None:
        """No @media rule in aqp_correlation_map.html may set CSS `order` on aside."""
        tree = self.trees["correlation"]
        css = "\n".join(node.text for node in find_all(tree, "style"))
        media_blocks = _extract_media_blocks(css)
        self.assertTrue(media_blocks, "expected at least one @media block in aqp_correlation_map.html")

        found_mobile_aside_static = False
        for query, body in media_blocks:
            for selectors, declarations in _parse_rules(body):
                targets_aside = any(re.search(r"\baside\b", sel) for sel in selectors)
                if targets_aside:
                    self.assertNotIn(
                        "order",
                        declarations,
                        f"@media ({query}) must not set CSS order on aside: {selectors} -> {declarations}",
                    )
                    if "max-width: 860px" in query and declarations.get("position") == "static":
                        found_mobile_aside_static = True

        self.assertTrue(
            found_mobile_aside_static,
            "expected @media (max-width: 860px) to keep aside { position: static }",
        )

    def test_correlation_map_dom_order_and_jump_link(self) -> None:
        """Matrix section, canvas, and jump link must precede aside#pair-details in DOM order."""
        nodes = list(self.trees["correlation"].iter_descendants())

        def find_index(predicate) -> int:
            for idx, node in enumerate(nodes):
                if predicate(node):
                    return idx
            self.fail("expected element not found in correlation map")

        threshold_idx = find_index(lambda n: n.tag == "input" and n.attrs.get("id") == "threshold")
        matrix_idx = find_index(lambda n: n.tag == "section" and "matrix" in n.attrs.get("class", "").split())
        canvas_idx = find_index(lambda n: n.tag == "canvas" and n.attrs.get("id") == "heatmap")
        jump_idx = find_index(lambda n: n.tag == "a" and n.attrs.get("href") == "#pair-details")
        aside_idx = find_index(lambda n: n.tag == "aside" and n.attrs.get("id") == "pair-details")

        self.assertTrue(threshold_idx < matrix_idx < canvas_idx < jump_idx < aside_idx)
        self.assertEqual(nodes[aside_idx].attrs.get("aria-labelledby"), "pair-detail-heading")

    def test_render_map_embeds_data_without_css_order_override(self) -> None:
        """Rendered correlation map embeds JSON data while preserving DOM/CSS order invariants."""
        html = self.rendered["correlation"]
        self.assertIn('id="map-data"', html)
        self.assertIn('id="pair-details"', html)
        self.assertIn('href="#pair-details"', html)
        self.assertNotIn("order: -1", html)
        match = re.search(r'<script type="application/json" id="map-data">(.*?)</script>', html)
        self.assertIsNotNone(match)
        self.assertEqual(json.loads(match.group(1))["cohort"]["count"], 2)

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


def _naive_complete_link_forest(ids: list[str], pairs: list[dict]) -> list[dict]:
    """Reference O(N^3) complete-linkage clustering implementation for parity checks."""
    indices = {identifier: index for index, identifier in enumerate(ids)}
    clusters = {index: {"id": identifier} for identifier, index in indices.items()}
    strengths = {}
    for pair in pairs:
        if pair["r"] is not None:
            a, b = sorted((indices[pair["a"]], indices[pair["b"]]))
            strengths[a, b] = min(1.0, abs(pair["r"]))
    next_index = len(ids)
    while strengths:
        a, b = min(strengths, key=lambda pair: (-strengths[pair], pair))
        node = {"strength": strengths[a, b], "children": [clusters[a], clusters[b]]}
        for other in clusters:
            if other in (a, b):
                continue
            left = strengths.get(tuple(sorted((a, other))))
            right = strengths.get(tuple(sorted((b, other))))
            if left is not None and right is not None:
                strengths[other, next_index] = min(left, right)
        strengths = {key: value for key, value in strengths.items() if a not in key and b not in key}
        del clusters[a]
        del clusters[b]
        clusters[next_index] = node
        next_index += 1
    return list(clusters.values())


class CompleteLinkForestTests(unittest.TestCase):
    """Verify complete_link_forest exact parity, edge cases, and sub-cubic scaling."""

    def test_dense_parity_with_reference(self) -> None:
        rng = random.Random(2026)
        ids = [f"Alpha{i:02d}" for i in range(25)]
        pairs = [
            {"a": ids[i], "b": ids[j], "r": rng.uniform(-1.15, 1.15)}
            for i in range(len(ids))
            for j in range(i + 1, len(ids))
        ]
        self.assertEqual(
            aqp_strategy_maps.complete_link_forest(ids, pairs),
            _naive_complete_link_forest(ids, pairs),
        )

    def test_sparse_parity_and_missing_cross_edges(self) -> None:
        rng = random.Random(99)
        ids = [f"S{i:02d}" for i in range(30)]
        pairs = []
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                r = rng.uniform(-1.0, 1.0) if rng.random() < 0.4 else None
                pairs.append({"a": ids[i], "b": ids[j], "r": r})
        self.assertEqual(
            aqp_strategy_maps.complete_link_forest(ids, pairs),
            _naive_complete_link_forest(ids, pairs),
        )

    def test_tied_strengths_preserve_deterministic_tie_break(self) -> None:
        ids = ["Z1", "A2", "M3", "B4", "C5", "D6"]
        pairs = [
            {"a": ids[i], "b": ids[j], "r": -0.75 if (i + j) % 2 else 0.75}
            for i in range(len(ids))
            for j in range(i + 1, len(ids))
        ]
        expected = _naive_complete_link_forest(ids, pairs)
        actual = aqp_strategy_maps.complete_link_forest(ids, pairs)
        self.assertEqual(actual, expected)

        # Also test ties involving newly created cluster indices and zero correlation.
        ids_zero = ["X0", "X1", "X2", "X3"]
        pairs_zero = [
            {"a": "X0", "b": "X1", "r": 0.0},
            {"a": "X2", "b": "X3", "r": -0.0},
            {"a": "X0", "b": "X2", "r": 0.0},
            {"a": "X0", "b": "X3", "r": 0.0},
            {"a": "X1", "b": "X2", "r": 0.0},
            {"a": "X1", "b": "X3", "r": 0.0},
        ]
        self.assertEqual(
            aqp_strategy_maps.complete_link_forest(ids_zero, pairs_zero),
            _naive_complete_link_forest(ids_zero, pairs_zero),
        )

    def test_all_unmeasured_and_empty_preserve_singleton_order(self) -> None:
        self.assertEqual(aqp_strategy_maps.complete_link_forest([], []), [])

        ids = ["Third", "First", "Second", "Fourth"]
        pairs = [
            {"a": ids[i], "b": ids[j], "r": None}
            for i in range(len(ids))
            for j in range(i + 1, len(ids))
        ]
        expected = [{"id": identifier} for identifier in ids]
        self.assertEqual(aqp_strategy_maps.complete_link_forest(ids, pairs), expected)
        self.assertEqual(
            aqp_strategy_maps.complete_link_forest(ids, pairs),
            _naive_complete_link_forest(ids, pairs),
        )

    def test_duplicate_pairs_overwrite_earlier_scores(self) -> None:
        ids = ["A", "B", "C", "D"]
        pairs = [
            {"a": "A", "b": "B", "r": 0.95},
            {"a": "B", "b": "A", "r": 0.20},  # reversed duplicate lowers (A, B)
            {"a": "C", "b": "D", "r": 0.50},
            {"a": "C", "b": "D", "r": 0.85},  # later duplicate raises (C, D)
            {"a": "A", "b": "C", "r": 0.60},
            {"a": "A", "b": "D", "r": 0.60},
            {"a": "B", "b": "C", "r": 0.40},
            {"a": "B", "b": "D", "r": 0.40},
        ]
        self.assertEqual(
            aqp_strategy_maps.complete_link_forest(ids, pairs),
            _naive_complete_link_forest(ids, pairs),
        )

    def test_scaling_sub_cubic_and_fast_at_n300(self) -> None:
        def benchmark(n: int, repeats: int = 3) -> float:
            rng = random.Random(100 + n)
            ids = [f"A{i:04d}" for i in range(n)]
            pairs = [
                {"a": ids[i], "b": ids[j], "r": rng.uniform(-1.0, 1.0)}
                for i in range(n)
                for j in range(i + 1, n)
            ]
            samples = []
            for _ in range(repeats):
                start = time.perf_counter()
                forest = aqp_strategy_maps.complete_link_forest(ids, pairs)
                samples.append(time.perf_counter() - start)
                self.assertEqual(len(forest), 1)
            return min(samples)

        t100 = benchmark(100)
        t200 = benchmark(200)
        t300 = benchmark(300)
        ratio = t200 / max(t100, 1e-6)
        self.assertLess(
            ratio,
            6.8,
            f"Expected sub-cubic scaling from N=100 ({t100:.4f}s) to N=200 ({t200:.4f}s), got {ratio:.2f}x",
        )
        self.assertLess(
            t300,
            1.5,
            f"Expected N=300 clustering well below 2.9004s cubic baseline, got {t300:.4f}s",
        )


if __name__ == "__main__":
    unittest.main()
