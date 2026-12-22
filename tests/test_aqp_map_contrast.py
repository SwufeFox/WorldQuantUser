"""WCAG 2.2 Level AA contrast tests for AQP strategy map tokens and rendered HTML."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from tools import aqp_strategy_maps


TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
CORRELATION_TEMPLATE = TOOLS_DIR / "aqp_correlation_map.html"
THEME_TEMPLATE = TOOLS_DIR / "aqp_theme_map.html"

TEXT_AA_MIN = 4.5
NON_TEXT_AA_MIN = 3.0

ROOT_BLOCK_RE = re.compile(r":root\s*\{([^}]*)\}", re.DOTALL)
CUSTOM_PROP_RE = re.compile(r"(--[a-z0-9-]+)\s*:\s*([^;]+);")
HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def normalize_hex(color: str) -> str:
    """Normalize a 3- or 6-digit hex color string to lowercase #rrggbb."""
    value = color.strip()
    if not HEX_COLOR_RE.fullmatch(value):
        raise ValueError(f"unsupported hex color: {color!r}")
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    return f"#{digits.lower()}"


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.2 relative luminance for an sRGB hex color."""
    normalized = normalize_hex(hex_color)
    channels = []
    for offset in (1, 3, 5):
        srgb = int(normalized[offset : offset + 2], 16) / 255.0
        linear = srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055) ** 2.4
        channels.append(linear)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast_ratio(foreground: str, background: str) -> float:
    """Compute WCAG 2.2 contrast ratio between two hex colors."""
    lum_fg = relative_luminance(foreground)
    lum_bg = relative_luminance(background)
    lighter = max(lum_fg, lum_bg)
    darker = min(lum_fg, lum_bg)
    return (lighter + 0.05) / (darker + 0.05)


def extract_root_tokens(html: str) -> dict[str, str]:
    """Parse all :root CSS custom properties in cascade order from an HTML document."""
    tokens: dict[str, str] = {}
    for block in ROOT_BLOCK_RE.findall(html):
        for name, value in CUSTOM_PROP_RE.findall(block):
            tokens[name.strip()] = value.strip()
    return tokens


def validate_token_contrast(tokens: dict[str, str]) -> list[tuple[str, float, float]]:
    """Validate all required shared WCAG 2.2 contrast pairs and return measured ratios."""
    requirements = [
        ("--muted on #ffffff (unmeasured canvas labels / card muted text)", tokens["--muted"], "#ffffff", TEXT_AA_MIN),
        ("--muted on #f4f7fb (correlation wash muted text)", tokens["--muted"], "#f4f7fb", TEXT_AA_MIN),
        ("--muted on #f7f7f4 (theme paper muted text)", tokens["--muted"], "#f7f7f4", TEXT_AA_MIN),
        ("--rule on #ffffff (interactive control borders on panel)", tokens["--rule"], "#ffffff", NON_TEXT_AA_MIN),
        ("--rule on #f7f7f4 (interactive control borders on paper)", tokens["--rule"], "#f7f7f4", NON_TEXT_AA_MIN),
        ("--graphic-border on #ffffff (legend .dot borders / cluster dividers)", tokens["--graphic-border"], "#ffffff", NON_TEXT_AA_MIN),
        ("--graphic-border on #fafaf8 (cluster dividers on neutral cell)", tokens["--graphic-border"], "#fafaf8", NON_TEXT_AA_MIN),
        ("--unknown-fill on #ffffff (unknown swatch / canvas cell on white)", tokens["--unknown-fill"], "#ffffff", NON_TEXT_AA_MIN),
        ("--unknown-fill on #fafaf8 (unknown cell adjacent to neutral cell)", tokens["--unknown-fill"], "#fafaf8", NON_TEXT_AA_MIN),
    ]
    results = []
    for label, fg, bg, minimum in requirements:
        ratio = contrast_ratio(fg, bg)
        assert ratio >= minimum, (
            f"{label}: {fg} vs {bg} measured {ratio:.2f}:1, below WCAG 2.2 AA threshold {minimum:.1f}:1"
        )
        results.append((label, ratio, minimum))
    return results


def sample_map_data() -> dict:
    """Return minimal valid map data for rendering tests."""
    return {
        "generated_at": "2026-12-21T00:00:00Z",
        "cohort": {"count": 2, "source": "test", "cycle": "202612", "captured_at": "2026-12-21T00:00:00Z"},
        "alphas": [
            {"id": "A1", "family": "quality", "mechanism": "m1", "theme": {"state": "unknown", "names": []}},
            {"id": "A2", "family": "analyst", "mechanism": "m2", "theme": {"state": "unknown", "names": []}},
        ],
        "links": {"theme": "aqp-theme-map.html", "correlation": "aqp-correlation-map.html"},
        "pairwise": {
            "min_overlap": 200,
            "default_threshold": 0.70,
            "measured": 0,
            "unknown": 1,
            "pairs": [{"a": "A1", "b": "A2", "n": 0, "r": None, "reason": "missing_train_pnl"}],
            "forest": [{"id": "A1"}, {"id": "A2"}],
        },
    }


def test_shared_wcag_tokens_meet_wcag_aa_thresholds():
    """Shared token dictionary in aqp_strategy_maps.py passes all WCAG 2.2 AA ratios."""
    tokens = aqp_strategy_maps.SHARED_WCAG_TOKENS
    assert tokens == {
        "--muted": "#53647a",
        "--rule": "#72817e",
        "--graphic-border": "#6c7f96",
        "--unknown-fill": "#7d8c9e",
    }
    validate_token_contrast(tokens)
    assert round(contrast_ratio(tokens["--muted"], "#ffffff"), 2) == 6.05
    assert round(contrast_ratio(tokens["--muted"], "#f4f7fb"), 2) == 5.63
    assert round(contrast_ratio(tokens["--muted"], "#f7f7f4"), 2) == 5.64
    assert round(contrast_ratio(tokens["--rule"], "#ffffff"), 2) == 4.07
    assert round(contrast_ratio(tokens["--rule"], "#f7f7f4"), 2) == 3.79
    assert round(contrast_ratio(tokens["--graphic-border"], "#ffffff"), 2) == 4.11
    assert round(contrast_ratio(tokens["--graphic-border"], "#fafaf8"), 2) == 3.93
    assert round(contrast_ratio(tokens["--unknown-fill"], "#ffffff"), 2) == 3.43
    assert round(contrast_ratio(tokens["--unknown-fill"], "#fafaf8"), 2) == 3.29


def test_rendered_maps_inject_shared_tokens_and_pass_all_18_pairs(tmp_path):
    """Rendering both templates injects the shared :root block and passes all 18 audited pairs."""
    data = sample_map_data()
    corr_out = tmp_path / "aqp-correlation-map.html"
    theme_out = tmp_path / "aqp-theme-map.html"

    aqp_strategy_maps.render_map(CORRELATION_TEMPLATE, corr_out, data)
    aqp_strategy_maps.render_map(THEME_TEMPLATE, theme_out, data)

    corr_html = corr_out.read_text(encoding="utf-8")
    theme_html = theme_out.read_text(encoding="utf-8")

    for rendered in (corr_html, theme_html):
        assert aqp_strategy_maps.TOKENS_MARKER not in rendered
        assert "<!--MAP_DATA-->" not in rendered
        assert '<script type="application/json" id="map-data">' in rendered
        assert aqp_strategy_maps.shared_tokens_css() in rendered

    corr_tokens = extract_root_tokens(corr_html)
    theme_tokens = extract_root_tokens(theme_html)

    for token_name, expected_hex in aqp_strategy_maps.SHARED_WCAG_TOKENS.items():
        assert corr_tokens[token_name] == expected_hex
        assert theme_tokens[token_name] == expected_hex

    audited_pairs = [
        # Correlation map text pairs (SC 1.4.3 >= 4.5:1)
        ("corr --ink on --wash", corr_tokens["--ink"], corr_tokens["--wash"], TEXT_AA_MIN),
        ("corr --ink on --paper", corr_tokens["--ink"], corr_tokens["--paper"], TEXT_AA_MIN),
        ("corr --muted on --wash", corr_tokens["--muted"], corr_tokens["--wash"], TEXT_AA_MIN),
        ("corr --muted on --paper", corr_tokens["--muted"], corr_tokens["--paper"], TEXT_AA_MIN),
        ("corr --blue on --wash", corr_tokens["--blue"], corr_tokens["--wash"], TEXT_AA_MIN),
        ("corr --blue on --paper", corr_tokens["--blue"], corr_tokens["--paper"], TEXT_AA_MIN),
        ("corr measured canvas label on #fff", "#233852", corr_tokens["--paper"], TEXT_AA_MIN),
        ("corr unmeasured canvas label (--muted) on #fff", corr_tokens["--muted"], corr_tokens["--paper"], TEXT_AA_MIN),
        # Correlation map non-text pairs (SC 1.4.11 >= 3.0:1)
        ("corr legend .dot border (--graphic-border) on #fff", corr_tokens["--graphic-border"], corr_tokens["--paper"], NON_TEXT_AA_MIN),
        ("corr cluster divider (--graphic-border) on #fafaf8", corr_tokens["--graphic-border"], "#fafaf8", NON_TEXT_AA_MIN),
        ("corr unknown swatch/cell (--unknown-fill) on #fff", corr_tokens["--unknown-fill"], corr_tokens["--paper"], NON_TEXT_AA_MIN),
        ("corr unknown cell (--unknown-fill) on #fafaf8", corr_tokens["--unknown-fill"], "#fafaf8", NON_TEXT_AA_MIN),
        ("corr canvas focus outline #386ec0 on #fff", "#386ec0", corr_tokens["--paper"], NON_TEXT_AA_MIN),
        # Theme map text & focus pairs (SC 1.4.3 >= 4.5:1)
        ("theme --ink on --paper", theme_tokens["--ink"], theme_tokens["--paper"], TEXT_AA_MIN),
        ("theme --secondary on --paper", theme_tokens["--secondary"], theme_tokens["--paper"], TEXT_AA_MIN),
        ("theme --accent on --accent-light", theme_tokens["--accent"], theme_tokens["--accent-light"], TEXT_AA_MIN),
        # Theme map non-text border pairs (SC 1.4.11 >= 3.0:1)
        ("theme --rule borders on --paper", theme_tokens["--rule"], theme_tokens["--paper"], NON_TEXT_AA_MIN),
        ("theme --rule borders on --panel", theme_tokens["--rule"], theme_tokens["--panel"], NON_TEXT_AA_MIN),
    ]
    assert len(audited_pairs) == 18
    for label, fg, bg, minimum in audited_pairs:
        ratio = contrast_ratio(fg, bg)
        assert ratio >= minimum, f"{label}: {fg} vs {bg} = {ratio:.2f}:1 (< {minimum:.1f}:1)"


def test_raw_templates_have_accessible_fallbacks_and_no_legacy_failing_hexes():
    """Opening raw HTML templates directly still yields accessible WCAG 2.2 colors."""
    corr_raw = CORRELATION_TEMPLATE.read_text(encoding="utf-8")
    theme_raw = THEME_TEMPLATE.read_text(encoding="utf-8")

    for raw in (corr_raw, theme_raw):
        assert raw.count(aqp_strategy_maps.TOKENS_MARKER) == 1
        assert raw.count("<!--MAP_DATA-->") == 1
        tokens = extract_root_tokens(raw)
        validate_token_contrast(tokens)

    for legacy_hex in ("#9baaba", "#bcc6d2", "#697c90", "#9fb0c5"):
        assert legacy_hex not in corr_raw.lower()
    assert "#d7dfda" not in theme_raw.lower()

    assert "getComputedStyle(document.documentElement)" in corr_raw
    assert 'cssToken("--muted", "#53647a")' in corr_raw
    assert 'cssToken("--graphic-border", "#6c7f96")' in corr_raw
    assert 'cssToken("--unknown-fill", "#7d8c9e")' in corr_raw


def test_render_map_validates_token_and_data_markers(tmp_path):
    """render_map raises ValueError when token or data markers are missing or duplicated."""
    data = sample_map_data()
    dest = tmp_path / "out.html"

    missing_tokens = tmp_path / "missing_tokens.html"
    missing_tokens.write_text(
        f"<style>:root{{}}</style>{aqp_strategy_maps.SHARED_CSS_MARKER}<!--MAP_DATA-->",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tokens marker"):
        aqp_strategy_maps.render_map(missing_tokens, dest, data)

    duplicate_tokens = tmp_path / "dup_tokens.html"
    duplicate_tokens.write_text(
        f"<style>{aqp_strategy_maps.TOKENS_MARKER}{aqp_strategy_maps.TOKENS_MARKER}</style>"
        f"{aqp_strategy_maps.SHARED_CSS_MARKER}<!--MAP_DATA-->",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tokens marker"):
        aqp_strategy_maps.render_map(duplicate_tokens, dest, data)

    missing_data = tmp_path / "missing_data.html"
    missing_data.write_text(
        f"<style>{aqp_strategy_maps.TOKENS_MARKER}</style>{aqp_strategy_maps.SHARED_CSS_MARKER}",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="data marker"):
        aqp_strategy_maps.render_map(missing_data, dest, data)


def test_render_map_does_not_corrupt_token_marker_in_data_payload(tmp_path):
    """JSON data containing the token marker string is preserved without substitution."""
    data = sample_map_data()
    data["cohort"]["source"] = f"literal {aqp_strategy_maps.TOKENS_MARKER} <script>"
    out = tmp_path / "aqp-theme-map.html"
    aqp_strategy_maps.render_map(THEME_TEMPLATE, out, data)
    rendered = out.read_text(encoding="utf-8")
    match = re.search(r'<script type="application/json" id="map-data">(.*?)</script>', rendered, re.DOTALL)
    assert match is not None
    parsed = json.loads(match.group(1))
    assert parsed["cohort"]["source"] == data["cohort"]["source"]


@pytest.mark.parametrize(
    ("token_name", "bad_value"),
    [
        ("--muted", "#697c90"),
        ("--rule", "#d7dfda"),
        ("--graphic-border", "#9fb0c5"),
        ("--unknown-fill", "#bcc6d2"),
    ],
)
def test_contrast_validator_catches_regressions(token_name, bad_value):
    """Lowering any shared token below its WCAG 2.2 threshold fails cleanly."""
    regressed = dict(aqp_strategy_maps.SHARED_WCAG_TOKENS)
    regressed[token_name] = bad_value
    with pytest.raises(AssertionError, match="below WCAG 2.2 AA threshold"):
        validate_token_contrast(regressed)
