"""Accessibility tests for tools/aqp_correlation_map.html rendered via aqp_strategy_maps."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import aqp_strategy_maps as strategy_maps  # noqa: E402


def _make_daily_series(values: list[float], start: date = date(2024, 1, 2)) -> dict[str, float]:
    """Build an ISO-date keyed daily PnL series."""
    series: dict[str, float] = {}
    day = start
    for value in values:
        series[day.isoformat()] = value
        day += timedelta(days=1)
    return series


def _alpha_row(alpha_id: str, family: str, mechanism: str, sharpe: float) -> dict:
    """Create a minimal alpha metadata entry matching aqp_strategy_maps output."""
    return {
        "id": alpha_id,
        "family": family,
        "mechanism": mechanism,
        "block": "cross_section",
        "structure_id": f"struct_{alpha_id}",
        "datasets": ["fundamental6"],
        "dataset_coverage": "verified",
        "universe": "TOP3000",
        "delay": 1,
        "train_start": "2024-01-02",
        "train_end": "2024-03-01",
        "train_sharpe": sharpe,
        "train_fitness": sharpe * 0.8,
        "pnl_state": "available",
        "pnl_points": 20,
        "theme": {"state": "matched", "names": ["Quality"], "check_results": ["PASS"]},
        "aqp_tags": ["AQP202611"],
        "tags_known": True,
    }


def _render_sample_map(output_path: Path, *, empty: bool = False) -> Path:
    """Render a correlation map HTML file via tools/aqp_strategy_maps.py."""
    template = TOOLS_DIR / strategy_maps.TEMPLATES["correlation"][0]
    if empty:
        alphas = []
        pairwise = strategy_maps.pairwise_map({}, min_overlap=5)
    else:
        base = [float((i % 7) - 3) + (0.25 if i % 2 == 0 else -0.15) for i in range(20)]
        # A1, A2, A3 form a strong positive cluster (r ~ 0.85-0.92);
        # A4 is strongly negatively correlated (r ~ -0.85);
        # A5 is a singleton with low correlation; A6 has missing train PnL; A7 has short overlap.
        series = {
            "ALPHA01": _make_daily_series(base),
            "ALPHA02": _make_daily_series([v + (1.2 if idx % 3 == 0 else -0.6) for idx, v in enumerate(base)]),
            "ALPHA03": _make_daily_series([v + (1.4 if idx % 4 == 0 else -0.5) for idx, v in enumerate(base)]),
            "ALPHA04": _make_daily_series([-v + (1.3 if idx % 5 == 0 else -0.4) for idx, v in enumerate(base)]),
            "ALPHA05": _make_daily_series([float(((idx * 5) % 11) - 5) for idx in range(20)]),
            "ALPHA06": {},
            "ALPHA07": _make_daily_series(base[:3]),
        }
        alphas = [
            _alpha_row("ALPHA01", "quality", "ROA level vs size", 2.1),
            _alpha_row("ALPHA02", "quality", "ROE level vs size", 1.95),
            _alpha_row("ALPHA03", "quality", "Gross margin stability", 1.85),
            _alpha_row("ALPHA04", "reversal", "Short-term return reversal", 1.6),
            _alpha_row("ALPHA05", "analyst", "EPS revision dispersion", 1.75),
            _alpha_row("ALPHA06", "other", "Missing PnL sample", 1.2),
            _alpha_row("ALPHA07", "other", "Short overlap sample", 1.1),
        ]
        pairwise = strategy_maps.pairwise_map(series, min_overlap=5)
    payload = {
        "generated_at": "2026-12-21T00:00:00+00:00",
        "cohort": {
            "count": len(alphas),
            "source": "offline-test-cohort",
            "cycle": "202611",
            "captured_at": "2026-12-21T00:00:00+00:00",
        },
        "alphas": alphas,
        "links": {key: value[1] for key, value in strategy_maps.TEMPLATES.items()},
        "pairwise": pairwise,
    }
    strategy_maps.render_map(template, output_path, payload)
    return output_path


@pytest.fixture(scope="module")
def browser():
    """Launch a local headless Chromium instance via Playwright."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            instance = p.chromium.launch(headless=True)
        except Exception:
            instance = p.chromium.launch(
                headless=True,
                executable_path="/usr/bin/google-chrome",
            )
        try:
            yield instance
        finally:
            instance.close()


def test_aria_grid_live_announcements_and_keyboard_navigation(browser, tmp_path: Path):
    """Verify ARIA grid semantics, fallback proxy, live announcements, and keyboard nav."""
    html_path = _render_sample_map(tmp_path / "aqp-correlation-map.html")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")

        canvas = page.locator("#heatmap")
        assert canvas.get_attribute("role") == "grid"
        assert canvas.get_attribute("aria-readonly") == "true"
        assert canvas.get_attribute("aria-rowcount") == "7"
        assert canvas.get_attribute("aria-colcount") == "7"
        assert canvas.get_attribute("aria-activedescendant") == "active-cell-proxy"
        described_by = (canvas.get_attribute("aria-describedby") or "").split()
        assert "matrix-summary" in described_by
        assert "matrix-hint" in described_by

        summary_text = page.locator("#matrix-summary").inner_text()
        assert "多成员聚类分组" in summary_text
        assert "高相关配对" in summary_text

        proxy = page.locator("#active-cell-proxy")
        assert proxy.get_attribute("role") == "gridcell"
        assert page.locator("#active-row-proxy").get_attribute("role") == "row"
        initial_proxy_text = proxy.text_content() or ""
        assert "r =" in initial_proxy_text
        assert "分组" in initial_proxy_text

        # Move with keyboard on canvas and verify live announcer + proxy + pair panel stay in sync.
        canvas.focus()
        page.keyboard.press("Home")
        announcer = page.locator("#cell-announcer")
        after_home = announcer.text_content() or ""
        assert "第" in after_home
        assert "列" in after_home
        assert after_home == (proxy.text_content() or "")

        # Navigate to top-left diagonal cell (0, 0) using Ctrl+Home.
        page.keyboard.press("Control+Home")
        diag_text = announcer.text_content() or ""
        assert "对角线" in diag_text
        assert "对角线对应同一条 Alpha" in page.locator("#pair-panel").inner_text()

        # Move right across the row until we hit an unknown correlation cell (ALPHA06/ALPHA07).
        seen_unknown = False
        for _ in range(6):
            page.keyboard.press("ArrowRight")
            current = announcer.text_content() or ""
            if "相关未知" in current:
                seen_unknown = True
                break
        assert seen_unknown, "Expected arrow navigation to announce an unknown correlation cell"
        assert "相关未知" in page.locator("#pair-panel").inner_text()
        assert not errors
    finally:
        page.close()


def test_companion_table_lazy_render_navigation_and_threshold_sync(browser, tmp_path: Path):
    """Verify lazy semantic table rendering, cell selection, keyboard Enter, and threshold updates."""
    html_path = _render_sample_map(tmp_path / "aqp-correlation-map.html")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")

        # Companion table should be lazily rendered (not built before user toggles view).
        assert page.locator("#table-view table").count() == 0
        toggle = page.locator("#view-toggle")
        assert toggle.get_attribute("aria-pressed") == "false"

        toggle.click()
        assert toggle.get_attribute("aria-pressed") == "true"
        assert page.locator("#table-view").is_visible()
        assert page.locator("#plot").is_hidden()

        table = page.locator("#corr-table")
        assert table.locator("caption").count() == 1
        assert table.locator("thead th[scope='col']").count() == 8  # corner + 7 alphas
        assert table.locator("tbody th[scope='row']").count() == 7
        row_headers_text = " ".join(table.locator("tbody th[scope='row']").all_inner_texts())
        assert "分组 1" in row_headers_text
        assert "独立分组" in row_headers_text

        # Verify WCAG 2.2 SC 2.5.3 Label in Name for every table cell button.
        cell_buttons = table.locator("button.cell-btn")
        assert cell_buttons.count() == 49
        measured_count = 0
        unknown_count = 0
        diagonal_count = 0
        for idx in range(cell_buttons.count()):
            btn = cell_buttons.nth(idx)
            row_idx = btn.get_attribute("data-row")
            col_idx = btn.get_attribute("data-col")
            visible_text = (btn.text_content() or "").strip()
            aria_label = btn.get_attribute("aria-label") or ""
            assert aria_label, f"Missing aria-label on cell ({row_idx}, {col_idx})"
            if row_idx == col_idx:
                diagonal_count += 1
                assert visible_text == "—"
                assert "对角线" in aria_label
                assert not aria_label.startswith("—")
            else:
                assert visible_text, f"Missing visible text on cell ({row_idx}, {col_idx})"
                assert visible_text in aria_label
                assert aria_label.startswith(f"{visible_text}，"), (
                    f"Expected aria-label to start with visible text {visible_text!r}, got {aria_label!r}"
                )
                if visible_text == "未知":
                    unknown_count += 1
                else:
                    measured_count += 1
                    assert visible_text != "-0.00"
        assert diagonal_count == 7
        assert measured_count > 0
        assert unknown_count > 0

        # Click a non-diagonal cell button and confirm #pair-panel synchronizes.
        target_btn = table.locator("button.cell-btn[data-row='0'][data-col='1']")
        target_btn.click()
        assert target_btn.get_attribute("aria-pressed") == "true"
        panel_text = page.locator("#pair-panel").inner_text()
        assert "×" in panel_text

        # Focus another cell and press Enter to synchronize #pair-panel.
        diag_btn = table.locator("button.cell-btn[data-row='2'][data-col='2']")
        diag_btn.focus()
        page.keyboard.press("Enter")
        assert diag_btn.get_attribute("aria-pressed") == "true"
        assert "对角线对应同一条 Alpha" in page.locator("#pair-panel").inner_text()

        # Change threshold slider to 0.99 -> multi-member clusters disappear in summary and table.
        page.locator("#threshold").evaluate(
            "(el) => { el.value = '0.99'; el.dispatchEvent(new Event('input', { bubbles: true })); }"
        )
        assert "0.99" in (table.locator("caption").text_content() or "")
        assert "无多成员聚类分组" in page.locator("#matrix-summary").inner_text()

        # Switch back to canvas view cleanly.
        toggle.click()
        assert toggle.get_attribute("aria-pressed") == "false"
        assert page.locator("#plot").is_visible()
        assert page.locator("#table-view").is_hidden()
        assert not errors
    finally:
        page.close()


def test_text_zoom_200_percent_scales_canvas_axis_and_cells(browser, tmp_path: Path):
    """Verify 200% text zoom scales axis font, gutter width, and cell size cleanly."""
    html_path = _render_sample_map(tmp_path / "aqp-correlation-map.html")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")

        canvas = page.locator("#heatmap")
        base_font = float(canvas.get_attribute("data-axis-font-px") or "0")
        base_cell = int(canvas.get_attribute("data-cell-size") or "0")
        base_axis = int(canvas.get_attribute("data-axis-size") or "0")
        base_width = canvas.evaluate("(el) => parseFloat(el.style.width)")

        assert base_font == pytest.approx(12.0, abs=0.2)
        assert base_cell == 24
        assert base_axis == 89

        # Apply 200% root text zoom without changing viewport size.
        page.evaluate("() => { document.documentElement.style.fontSize = '200%'; }")
        page.wait_for_function(
            "() => parseFloat(document.getElementById('heatmap').dataset.axisFontPx) >= 19"
        )

        zoomed_font = float(canvas.get_attribute("data-axis-font-px") or "0")
        zoomed_cell = int(canvas.get_attribute("data-cell-size") or "0")
        zoomed_axis = int(canvas.get_attribute("data-axis-size") or "0")
        zoomed_width = canvas.evaluate("(el) => parseFloat(el.style.width)")

        assert zoomed_font == pytest.approx(base_font * 2, abs=0.5)
        assert zoomed_cell >= base_cell * 2 - 1
        assert zoomed_axis >= base_axis * 2 - 2
        assert zoomed_width > base_width * 1.8

        # Confirm #plot retains overflow: auto for scrolling enlarged matrices.
        plot_overflow = page.locator("#plot").evaluate("(el) => getComputedStyle(el).overflow")
        assert "auto" in plot_overflow
        assert not errors
    finally:
        page.close()


def test_empty_cohort_handles_aria_and_table_gracefully(browser, tmp_path: Path):
    """Verify empty cohort edge case has valid ARIA state and empty companion table."""
    html_path = _render_sample_map(tmp_path / "aqp-correlation-map-empty.html", empty=True)
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")

        canvas = page.locator("#heatmap")
        assert canvas.get_attribute("aria-rowcount") == "0"
        assert canvas.get_attribute("aria-colcount") == "0"
        assert canvas.get_attribute("aria-activedescendant") is None
        assert "队列为空" in page.locator("#matrix-summary").inner_text()
        assert "当前没有可展示的 Alpha" in page.locator("#pair-panel").inner_text()

        # Arrow keys on empty canvas should not throw.
        canvas.focus()
        page.keyboard.press("ArrowRight")

        # Toggling to table view renders a clean empty table.
        page.locator("#view-toggle").click()
        assert "当前没有可展示的 Alpha" in page.locator("#corr-table").inner_text()
        assert page.locator("#table-view").evaluate(
            "(el) => [el.style.getPropertyValue('--sticky-col-w'), el.style.getPropertyValue('--sticky-head-h')]"
        ) == ["", ""]
        assert not errors
    finally:
        page.close()


def _render_synthetic_large_map(output_path: Path, count: int) -> Path:
    """Render a synthetic N-alpha correlation map payload for performance regression checks."""
    template = TOOLS_DIR / strategy_maps.TEMPLATES["correlation"][0]
    alphas = [
        _alpha_row(f"A{i:04d}", "quality" if i % 2 == 0 else "momentum", f"Synthetic mechanism {i}", 1.5 + (i % 5) * 0.1)
        for i in range(count)
    ]
    pairs = []
    measured = 0
    unknown = 0
    for i in range(count):
        for j in range(i + 1, count):
            if (i + j) % 19 == 0:
                pairs.append({"a": alphas[i]["id"], "b": alphas[j]["id"], "r": None, "n": 10, "reason": "short_overlap"})
                unknown += 1
            else:
                val = round(((i * 31 + j * 17) % 200) / 100.0 - 1.0, 4)
                pairs.append({"a": alphas[i]["id"], "b": alphas[j]["id"], "r": val, "n": 250})
                measured += 1
    forest = [{"id": a["id"]} for a in alphas]
    payload = {
        "generated_at": "2026-12-22T00:00:00+00:00",
        "cohort": {
            "count": count,
            "source": "synthetic-perf-cohort",
            "cycle": "202612",
            "captured_at": "2026-12-22T00:00:00+00:00",
        },
        "alphas": alphas,
        "links": {key: value[1] for key, value in strategy_maps.TEMPLATES.items()},
        "pairwise": {
            "min_overlap": 200,
            "default_threshold": 0.70,
            "measured": measured,
            "unknown": unknown,
            "pairs": pairs,
            "forest": forest,
        },
    }
    strategy_maps.render_map(template, output_path, payload)
    return output_path


_CANVAS_SPY_INIT_SCRIPT = """
(() => {
  window.__canvasSpy = { fillRect: 0, fillText: 0, strokeRect: 0, drawImage: 0 };
  const proto = CanvasRenderingContext2D.prototype;
  for (const name of Object.keys(window.__canvasSpy)) {
    const orig = proto[name];
    proto[name] = function (...args) {
      window.__canvasSpy[name] += 1;
      return orig.apply(this, args);
    };
  }
})();
"""


def test_selection_uses_cached_canvas_and_skips_draws_in_table_mode(browser, tmp_path: Path):
    """Verify select() composites cached base canvas in O(1) and runs zero canvas ops in table mode."""
    html_path = _render_sample_map(tmp_path / "aqp-correlation-map-cache.html")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.add_init_script(_CANVAS_SPY_INIT_SCRIPT)
    try:
        page.goto(html_path.as_uri(), wait_until="load")
        initial = page.evaluate("() => ({ ...window.__canvasSpy })")
        assert initial["fillRect"] >= 49  # 7x7 cells rendered once onto base cache
        assert initial["fillText"] == 14  # 2x7 axis labels rendered once onto base cache
        assert initial["drawImage"] >= 1  # base cache composited without rebuilding

        # Reset counters and move selection via keyboard & dropdowns in canvas mode.
        page.evaluate("() => { for (const k in window.__canvasSpy) window.__canvasSpy[k] = 0; }")
        canvas = page.locator("#heatmap")
        canvas.focus()
        page.keyboard.press("ArrowRight")
        page.keyboard.press("ArrowDown")
        page.locator("#row-alpha").select_option(index=3)

        after_select = page.evaluate("() => ({ ...window.__canvasSpy })")
        assert after_select["fillRect"] == 0, "select() must not rebuild base heatmap cells"
        assert after_select["fillText"] == 0, "select() must not redraw axis labels"
        assert after_select["drawImage"] == 3, "each select() composites the cached base canvas once"
        assert after_select["strokeRect"] == 6, "each select() strokes only the 2-pass selection outline"

        # Switch to table mode and verify zero canvas draws during table selection, density, and threshold changes.
        page.locator("#view-toggle").click()
        page.evaluate("() => { for (const k in window.__canvasSpy) window.__canvasSpy[k] = 0; }")

        page.locator("#corr-table button.cell-btn[data-row='1'][data-col='2']").click()
        page.keyboard.press("ArrowRight")
        page.locator("#density").select_option("14")
        page.locator("#threshold").evaluate(
            "(el) => { el.value = '0.85'; el.dispatchEvent(new Event('input', { bubbles: true })); }"
        )

        in_table = page.evaluate("() => ({ ...window.__canvasSpy })")
        assert in_table == {"fillRect": 0, "fillText": 0, "strokeRect": 0, "drawImage": 0}

        # Switching back to canvas mode preserves selection and updates canvas cleanly.
        selected_before = page.locator("#pair-panel .metric").inner_text()
        page.locator("#view-toggle").click()
        assert page.locator("#pair-panel .metric").inner_text() == selected_before
        after_return = page.evaluate("() => ({ ...window.__canvasSpy })")
        assert after_return["drawImage"] >= 1
        assert not errors
    finally:
        page.close()


def test_threshold_input_coalesces_within_frame_and_change_flushes_synchronously(browser, tmp_path: Path):
    """Verify rapid #threshold input events coalesce per animation frame and change flushes synchronously."""
    html_path = _render_sample_map(tmp_path / "aqp-correlation-map-raf.html")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.add_init_script(_CANVAS_SPY_INIT_SCRIPT)
    try:
        page.goto(html_path.as_uri(), wait_until="load")
        page.evaluate("() => { for (const k in window.__canvasSpy) window.__canvasSpy[k] = 0; }")

        # Dispatch 5 rapid input events synchronously within the same frame.
        sync_state = page.evaluate(
            """() => {
              const slider = document.getElementById('threshold');
              for (const val of ['0.40', '0.45', '0.50', '0.55', '0.60']) {
                slider.value = val;
                slider.dispatchEvent(new Event('input', { bubbles: true }));
              }
              return {
                cut: document.getElementById('cut').textContent,
                rebuilds: window.__canvasSpy.fillText / 14,
                drawImages: window.__canvasSpy.drawImage,
              };
            }"""
        )
        # Leading edge runs once synchronously; subsequent events in the same frame are coalesced.
        assert sync_state["rebuilds"] == 1
        assert sync_state["drawImages"] == 1
        assert sync_state["cut"] == "0.60"

        # Wait two animation frames for the trailing flush to apply the final value (0.60).
        after_raf = page.evaluate(
            """() => new Promise((resolve) => {
              requestAnimationFrame(() => requestAnimationFrame(() => {
                resolve({
                  cut: document.getElementById('cut').textContent,
                  rebuilds: window.__canvasSpy.fillText / 14,
                  drawImages: window.__canvasSpy.drawImage,
                });
              }));
            })"""
        )
        assert after_raf["cut"] == "0.60"
        assert after_raf["rebuilds"] == 2, "5 rapid inputs should coalesce to leading edge + 1 trailing flush"
        assert after_raf["drawImages"] == 2

        # Verify synchronous flush on 'change' cancels pending rAF and applies final value immediately.
        page.evaluate("() => { for (const k in window.__canvasSpy) window.__canvasSpy[k] = 0; }")
        after_change = page.evaluate(
            """() => {
              const slider = document.getElementById('threshold');
              for (const val of ['0.50', '0.55', '0.95']) {
                slider.value = val;
                slider.dispatchEvent(new Event('input', { bubbles: true }));
              }
              slider.dispatchEvent(new Event('change', { bubbles: true }));
              return {
                cut: document.getElementById('cut').textContent,
                summary: document.getElementById('matrix-summary').textContent,
                rebuilds: window.__canvasSpy.fillText / 14,
              };
            }"""
        )
        assert after_change["cut"] == "0.95"
        assert "0.95" in after_change["summary"]
        assert after_change["rebuilds"] == 2

        # No extra rebuild should fire on the next animation frame after 'change' flushed.
        post_change_rebuilds = page.evaluate(
            """() => new Promise((resolve) => {
              requestAnimationFrame(() => resolve(window.__canvasSpy.fillText / 14));
            })"""
        )
        assert post_change_rebuilds == 2
        assert not errors
    finally:
        page.close()


def test_large_roster_300_keyboard_navigation_stays_under_frame_budget(browser, tmp_path: Path):
    """Verify N=300 keyboard arrow navigation stays under 16.67ms/keypress and preserves ARIA state."""
    html_path = _render_synthetic_large_map(tmp_path / "aqp-correlation-map-300.html", count=300)
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")
        canvas = page.locator("#heatmap")
        assert canvas.get_attribute("aria-rowcount") == "300"
        assert canvas.get_attribute("aria-colcount") == "300"

        canvas.focus()
        # Measure in-page synchronous JS time across 20 arrow key dispatches on #heatmap.
        timing = page.evaluate(
            """() => {
              const el = document.getElementById('heatmap');
              const keys = ['ArrowRight', 'ArrowDown', 'ArrowRight', 'ArrowDown', 'ArrowLeft'];
              const samples = [];
              for (let i = 0; i < 20; i += 1) {
                const key = keys[i % keys.length];
                const t0 = performance.now();
                el.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
                samples.push(performance.now() - t0);
              }
              const avg = samples.reduce((a, b) => a + b, 0) / samples.length;
              const sorted = [...samples].sort((a, b) => a - b);
              const p90 = sorted[Math.floor(sorted.length * 0.9)];
              return {
                avg,
                p90,
                announcer: document.getElementById('cell-announcer').textContent,
                proxy: document.getElementById('active-cell-proxy').textContent,
              };
            }"""
        )
        assert timing["avg"] < 16.67, f"Expected avg keypress JS time < 16.67ms, got {timing['avg']:.2f}ms"
        assert timing["p90"] < 16.67, f"Expected p90 keypress JS time < 16.67ms, got {timing['p90']:.2f}ms"
        assert timing["announcer"] == timing["proxy"]
        assert "第" in timing["announcer"]
        assert not errors
    finally:
        page.close()


def test_companion_table_normalizes_negative_zero_label_in_name(browser, tmp_path: Path):
    """Verify near-zero negative correlations display 0.00 and match aria-label while preserving 4-decimal detail."""
    template = TOOLS_DIR / strategy_maps.TEMPLATES["correlation"][0]
    alphas = [
        _alpha_row("ALPHA_A", "quality", "Near-zero pair A", 2.0),
        _alpha_row("ALPHA_B", "reversal", "Near-zero pair B", 1.8),
        _alpha_row("ALPHA_C", "analyst", "Strong positive peer", 1.9),
    ]
    pairwise = {
        "min_overlap": 5,
        "default_threshold": 0.7,
        "measured": 2,
        "unknown": 1,
        "pairs": [
            {"a": "ALPHA_A", "b": "ALPHA_B", "r": -0.0030, "n": 20},
            {"a": "ALPHA_A", "b": "ALPHA_C", "r": 0.8542, "n": 20},
            {"a": "ALPHA_B", "b": "ALPHA_C", "r": None, "n": 2, "reason": "insufficient_overlap"},
        ],
        "forest": [
            {"strength": 0.8542, "children": [{"id": "ALPHA_A"}, {"id": "ALPHA_C"}]},
            {"id": "ALPHA_B"},
        ],
    }
    payload = {
        "generated_at": "2026-12-21T00:00:00+00:00",
        "cohort": {
            "count": len(alphas),
            "source": "offline-near-zero-test",
            "cycle": "202611",
            "captured_at": "2026-12-21T00:00:00+00:00",
        },
        "alphas": alphas,
        "links": {key: value[1] for key, value in strategy_maps.TEMPLATES.items()},
        "pairwise": pairwise,
    }
    html_path = tmp_path / "aqp-correlation-map-neg-zero.html"
    strategy_maps.render_map(template, html_path, payload)

    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")
        page.locator("#view-toggle").click()

        # Find the cells for ALPHA_A x ALPHA_B (r = -0.0030) in both symmetric positions.
        neg_zero_buttons = page.locator("#corr-table button.cell-btn").evaluate_all(
            """(buttons) => buttons
                .map((btn) => ({
                    text: (btn.textContent || "").trim(),
                    label: btn.getAttribute("aria-label") || "",
                }))
                .filter((item) => item.label.includes("r = -0.0030"))"""
        )
        assert len(neg_zero_buttons) == 2
        for item in neg_zero_buttons:
            assert item["text"] == "0.00"
            assert item["label"].startswith("0.00，")
            assert "r = -0.0030" in item["label"]

        # Select ALPHA_A x ALPHA_B and confirm canvas proxy keeps describeCell() without the 2-decimal prefix.
        page.locator("#corr-table button.cell-btn", has_text="0.00").first.click()
        proxy_text = page.locator("#active-cell-proxy").text_content() or ""
        assert "r = -0.0030" in proxy_text
        assert not proxy_text.startswith("0.00，")
        assert not errors
    finally:
        page.close()


def test_companion_table_axe_no_label_content_name_mismatch(browser, tmp_path: Path):
    """Verify toggled companion table has zero axe-core label-content-name-mismatch violations."""
    axe_sync = pytest.importorskip("axe_playwright_python.sync_playwright")
    html_path = _render_sample_map(tmp_path / "aqp-correlation-map-axe.html")
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")
        page.locator("#view-toggle").click()
        assert page.locator("#table-view").is_visible()

        results = axe_sync.Axe().run(page, context="#table-view")
        violations = results.response.get("violations", [])
        mismatch = [v for v in violations if v.get("id") == "label-content-name-mismatch"]
        assert not mismatch, f"Unexpected label-content-name-mismatch violations: {mismatch}"
        assert not errors
    finally:
        page.close()


def _render_scrollable_table_map(output_path: Path, count: int = 12) -> Path:
    """Render a correlation map with enough alphas to overflow both axes at 320x568."""
    template = TOOLS_DIR / strategy_maps.TEMPLATES["correlation"][0]
    base = [float((i % 7) - 3) + (0.25 if i % 2 == 0 else -0.15) for i in range(20)]
    series: dict[str, dict[str, float]] = {}
    alphas: list[dict] = []
    for idx in range(count):
        alpha_id = f"ALPHA{idx + 1:02d}"
        if idx < 3:
            vals = [v + (0.4 * idx if i % 3 == 0 else -0.2 * idx) for i, v in enumerate(base)]
        else:
            vals = [float(((i * (idx + 2)) % 11) - 5) for i in range(20)]
        series[alpha_id] = _make_daily_series(vals)
        alphas.append(_alpha_row(alpha_id, "quality", f"Sample factor {alpha_id}", 2.0 - idx * 0.05))
    pairwise = strategy_maps.pairwise_map(series, min_overlap=5)
    payload = {
        "generated_at": "2026-12-21T00:00:00+00:00",
        "cohort": {
            "count": len(alphas),
            "source": "offline-test-cohort",
            "cycle": "202611",
            "captured_at": "2026-12-21T00:00:00+00:00",
        },
        "alphas": alphas,
        "links": {key: value[1] for key, value in strategy_maps.TEMPLATES.items()},
        "pairwise": pairwise,
    }
    strategy_maps.render_map(template, output_path, payload)
    return output_path


def test_narrow_viewport_table_focus_not_obscured_by_sticky_headers(browser, tmp_path: Path):
    """Verify focused .cell-btn stays clear of sticky row/column headers at 320x568."""
    html_path = _render_scrollable_table_map(tmp_path / "aqp-correlation-map-narrow.html", count=12)
    page = browser.new_page(viewport={"width": 320, "height": 568})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))

    def assert_focused_cell_visible(step_label: str) -> None:
        metrics = page.evaluate(
            """() => {
              const active = document.activeElement;
              const wrap = document.getElementById('table-view');
              const table = document.getElementById('corr-table');
              if (!active || !active.classList.contains('cell-btn') || !wrap || !table) {
                return { ok: false, reason: 'active element is not .cell-btn', tag: active?.tagName };
              }
              const wrapRect = wrap.getBoundingClientRect();
              const portLeft = wrapRect.left + wrap.clientLeft;
              const portRight = portLeft + wrap.clientWidth;
              const portTop = wrapRect.top + wrap.clientTop;
              const portBottom = portTop + wrap.clientHeight;
              const cellRect = active.getBoundingClientRect();
              const rowHead = active.closest('tr')?.querySelector('th');
              const rowHeadRect = rowHead.getBoundingClientRect();
              const theadRect = table.querySelector('thead th').getBoundingClientRect();
              return {
                ok: true,
                row: active.dataset.row,
                col: active.dataset.col,
                cellLeft: cellRect.left,
                cellRight: cellRect.right,
                cellTop: cellRect.top,
                cellBottom: cellRect.bottom,
                cellWidth: cellRect.width,
                cellHeight: cellRect.height,
                rowHeadRight: rowHeadRect.right,
                rowHeadWidth: rowHeadRect.width,
                theadBottom: theadRect.bottom,
                portLeft,
                portRight,
                portTop,
                portBottom,
                scrollLeft: wrap.scrollLeft,
                scrollTop: wrap.scrollTop,
              };
            }"""
        )
        assert metrics["ok"], f"{step_label}: {metrics}"
        assert metrics["cellLeft"] >= metrics["rowHeadRight"] - 0.5, (
            f"{step_label} ({metrics['row']},{metrics['col']}): "
            f"cellLeft {metrics['cellLeft']:.1f} obscured by rowHeadRight {metrics['rowHeadRight']:.1f}"
        )
        assert metrics["cellRight"] <= metrics["portRight"] + 0.5, (
            f"{step_label} ({metrics['row']},{metrics['col']}): "
            f"cellRight {metrics['cellRight']:.1f} outside portRight {metrics['portRight']:.1f}"
        )
        assert metrics["cellTop"] >= metrics["theadBottom"] - 0.5, (
            f"{step_label} ({metrics['row']},{metrics['col']}): "
            f"cellTop {metrics['cellTop']:.1f} obscured by theadBottom {metrics['theadBottom']:.1f}"
        )
        assert metrics["cellBottom"] <= metrics["portBottom"] + 0.5, (
            f"{step_label} ({metrics['row']},{metrics['col']}): "
            f"cellBottom {metrics['cellBottom']:.1f} outside portBottom {metrics['portBottom']:.1f}"
        )

    try:
        page.goto(html_path.as_uri(), wait_until="load")
        page.locator("#view-toggle").click()
        assert page.locator("#table-view").is_visible()

        # Verify scroll-padding, no smooth scrolling, sticky header width cap, and both-axis overflow.
        wrap_info = page.evaluate(
            """() => {
              const wrap = document.getElementById('table-view');
              const style = getComputedStyle(wrap);
              const rowHead = document.querySelector('#corr-table tbody th');
              return {
                scrollBehavior: style.scrollBehavior,
                scrollPaddingLeft: parseFloat(style.scrollPaddingLeft),
                scrollPaddingTop: parseFloat(style.scrollPaddingTop),
                stickyColVar: wrap.style.getPropertyValue('--sticky-col-w'),
                stickyHeadVar: wrap.style.getPropertyValue('--sticky-head-h'),
                rowHeadWidth: rowHead.getBoundingClientRect().width,
                canScrollX: wrap.scrollWidth > wrap.clientWidth,
                canScrollY: wrap.scrollHeight > wrap.clientHeight,
              };
            }"""
        )
        assert wrap_info["scrollBehavior"] != "smooth"
        assert wrap_info["stickyColVar"].endswith("px")
        assert wrap_info["stickyHeadVar"].endswith("px")
        assert wrap_info["scrollPaddingLeft"] >= wrap_info["rowHeadWidth"]
        assert wrap_info["scrollPaddingTop"] > 0
        assert wrap_info["rowHeadWidth"] <= 145
        assert wrap_info["canScrollX"]
        assert wrap_info["canScrollY"]

        # Focus cell (0, 0) and navigate right across all columns, then back left to column 0.
        first_cell = page.locator("#corr-table button.cell-btn[data-row='0'][data-col='0']")
        first_cell.focus()
        assert_focused_cell_visible("initial (0,0)")

        for step in range(11):
            page.keyboard.press("ArrowRight")
            assert_focused_cell_visible(f"ArrowRight #{step + 1}")
        for step in range(11):
            page.keyboard.press("ArrowLeft")
            assert_focused_cell_visible(f"ArrowLeft #{step + 1}")

        # Navigate down across all rows, then back up to row 0.
        for step in range(11):
            page.keyboard.press("ArrowDown")
            assert_focused_cell_visible(f"ArrowDown #{step + 1}")
        for step in range(11):
            page.keyboard.press("ArrowUp")
            assert_focused_cell_visible(f"ArrowUp #{step + 1}")

        # Navigate with Tab across row wrap (from end of row 0 into row 1) and Shift+Tab back.
        row0_col10 = page.locator("#corr-table button.cell-btn[data-row='0'][data-col='10']")
        row0_col10.focus()
        assert_focused_cell_visible("focus (0,10)")
        for step in range(4):
            page.keyboard.press("Tab")
            assert_focused_cell_visible(f"Tab #{step + 1}")
        for step in range(4):
            page.keyboard.press("Shift+Tab")
            assert_focused_cell_visible(f"Shift+Tab #{step + 1}")

        assert not errors
    finally:
        page.close()
