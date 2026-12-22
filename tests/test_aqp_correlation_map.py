"""Regression tests for WCAG 1.4.1 pattern overlays and forced-colors support
in the AQP correlation heatmap template."""

from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import aqp_strategy_maps


TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "tools" / "aqp_correlation_map.html"


class AqpCorrelationMapAccessibilityTests(unittest.TestCase):
    """Verify non-color pattern overlays and forced-colors rules in the heatmap template."""

    @classmethod
    def setUpClass(cls):
        cls.html = TEMPLATE_PATH.read_text(encoding="utf-8")

    def test_template_preserves_single_map_data_marker(self):
        self.assertEqual(self.html.count("<!--MAP_DATA-->"), 1)

    def test_legend_swatches_define_non_color_patterns(self):
        neg_rule = re.search(r"\.neg\s*\{[^}]*\}", self.html, re.DOTALL)
        self.assertIsNotNone(neg_rule, "expected .neg legend swatch CSS rule")
        self.assertIn("repeating-linear-gradient", neg_rule.group(0))

        unknown_rule = re.search(r"\.unknown\s*\{[^}]*\}", self.html, re.DOTALL)
        self.assertIsNotNone(unknown_rule, "expected .unknown legend swatch CSS rule")
        self.assertIn("radial-gradient", unknown_rule.group(0))

    def test_forced_colors_media_query_uses_system_colors(self):
        match = re.search(
            r"@media\s*\(\s*forced-colors\s*:\s*active\s*\)\s*\{(?P<body>.*)\}\s*</style>",
            self.html,
            re.DOTALL,
        )
        self.assertIsNotNone(match, "expected @media (forced-colors: active) CSS block")
        block = match.group("body")
        for selector in (".legend", ".dot", "canvas:focus-visible"):
            self.assertIn(selector, block)
        for keyword in ("Canvas", "CanvasText", "Highlight"):
            self.assertIn(keyword, block)
        self.assertIn("forced-color-adjust: none", block)

    def test_canvas_script_draws_patterns_and_handles_forced_colors_changes(self):
        self.assertIn('matchMedia("(forced-colors: active)")', self.html)
        self.assertIn('"change"', self.html)
        self.assertIn("relativeLuminance", self.html)
        self.assertIn("drawCellPattern", self.html)
        self.assertIn("NEAR_ZERO_LIMIT = 0.05", self.html)

    def test_caption_describes_both_color_and_pattern_cues(self):
        caption = re.search(r'<div class="pairs note">(.*?)</div>', self.html, re.DOTALL)
        self.assertIsNotNone(caption, "expected .pairs.note caption element")
        text = caption.group(1)
        for cue in ("图案", "斜线", "圆点", "边框"):
            self.assertIn(cue, text)

    def test_canvas_script_uses_indexed_typed_arrays_instead_of_pairkey_stringify(self):
        self.assertNotIn("pairKey", self.html)
        self.assertNotIn("JSON.stringify([", self.html)
        self.assertIn("Float64Array", self.html)
        self.assertIn("orderIndexById", self.html)

    def test_render_map_embeds_payload_into_updated_template(self):
        sample_data = {
            "generated_at": "2026-12-21T00:00:00Z",
            "cohort": {"count": 2, "source": "test", "cycle": "202612", "captured_at": "2026-12-21T00:00:00Z"},
            "alphas": [
                {"id": "A1", "family": "Momentum", "block": "ts", "universe": "TOP3000"},
                {"id": "A2", "family": "Value", "block": "cs", "universe": "TOP3000"},
            ],
            "links": {"theme": "aqp-theme-map.html", "correlation": "aqp-correlation-map.html"},
            "pairwise": {
                "min_overlap": 200,
                "default_threshold": 0.70,
                "measured": 1,
                "unknown": 0,
                "pairs": [{"a": "A1", "b": "A2", "r": -0.78, "n": 250}],
                "forest": [{"strength": 0.78, "children": [{"id": "A1"}, {"id": "A2"}]}],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "aqp-correlation-map.html"
            aqp_strategy_maps.render_map(TEMPLATE_PATH, out, sample_data)
            rendered = out.read_text(encoding="utf-8")
            self.assertIn('<script type="application/json" id="map-data">', rendered)
            self.assertNotIn("<!--MAP_DATA-->", rendered)
            self.assertIn("@media (forced-colors: active)", rendered)


if __name__ == "__main__":
    unittest.main()
