"""Regression tests for DOM reuse, precomputed search, and delegation in tools/aqp_theme_map.html."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import aqp_strategy_maps as strategy_maps  # noqa: E402


def _make_theme_payload() -> dict:
    """Build a multi-family, multi-theme sample payload for theme map behavioral tests."""
    alphas = [
        {
            "id": "AlphaQ1",
            "family": "quality",
            "mechanism": "Profitability spread",
            "block": "value_quality",
            "structure_id": "s_q1",
            "datasets": ["fundamental6"],
            "dataset_coverage": "verified",
            "universe": "TOP3000",
            "delay": 1,
            "train_sharpe": 1.90,
            "train_fitness": 1.45,
            "theme": {"state": "matched", "names": ["Quality", "Momentum"], "check_results": ["PASS"]},
            "aqp_tags": ["AQP202611"],
            "tags_known": True,
            "note": "shared-tag alpha one",
        },
        {
            "id": "AlphaQ2",
            "family": "quality",
            "mechanism": "Profitability spread",
            "block": "value_quality",
            "structure_id": "s_q2",
            "datasets": ["fundamental6"],
            "dataset_coverage": "verified",
            "universe": "TOP3000",
            "delay": 1,
            "train_sharpe": 1.75,
            "train_fitness": 1.30,
            "theme": {"state": "matched", "names": ["Quality"], "check_results": ["PASS"]},
            "aqp_tags": ["AQP202611"],
            "tags_known": True,
            "note": "quality only",
        },
        {
            "id": "AlphaQ3",
            "family": "quality",
            "mechanism": "Margin stability",
            "block": "value_quality",
            "structure_id": "s_q3",
            "datasets": ["fundamental6"],
            "dataset_coverage": "verified",
            "universe": "TOP3000",
            "delay": 1,
            "train_sharpe": 1.60,
            "train_fitness": 1.20,
            "theme": {"state": "matched", "names": ["Quality"], "check_results": ["PASS"]},
            "aqp_tags": ["AQP202611"],
            "tags_known": True,
            "note": "reorder-me margin alpha",
        },
        {
            "id": "AlphaA1",
            "family": "analyst",
            "mechanism": "Revision dispersion",
            "block": "analyst_dispersion",
            "structure_id": "s_a1",
            "datasets": ["analyst4"],
            "dataset_coverage": "verified",
            "universe": "TOP3000",
            "delay": 1,
            "train_sharpe": 1.82,
            "train_fitness": 1.35,
            "theme": {"state": "matched", "names": ["Analyst"], "check_results": ["PASS"]},
            "aqp_tags": ["AQP202612"],
            "tags_known": True,
            "note": "reorder-me analyst one",
        },
        {
            "id": "AlphaA2",
            "family": "analyst",
            "mechanism": "Revision dispersion",
            "block": "analyst_dispersion",
            "structure_id": "s_a2",
            "datasets": ["analyst4"],
            "dataset_coverage": "verified",
            "universe": "TOP3000",
            "delay": 1,
            "train_sharpe": 1.71,
            "train_fitness": 1.25,
            "theme": {"state": "matched", "names": ["Analyst", "Momentum"], "check_results": ["PASS"]},
            "aqp_tags": ["AQP202612"],
            "tags_known": True,
            "note": "reorder-me analyst two",
        },
        {
            "id": "AlphaU1",
            "family": None,
            "mechanism": "",
            "block": None,
            "structure_id": None,
            "datasets": [],
            "dataset_coverage": "unknown",
            "universe": "TOP3000",
            "delay": 1,
            "train_sharpe": 1.15,
            "train_fitness": 0.90,
            "theme": {"state": "not_matched", "names": [], "check_results": ["FAIL"]},
            "aqp_tags": [],
            "tags_known": False,
            "note": "unclassified sample",
        },
    ]
    return {
        "generated_at": "2026-12-23T00:00:00Z",
        "cohort": {
            "count": len(alphas),
            "source": strategy_maps.ROSTER_SOURCE,
            "cycle": "202612",
            "captured_at": "2026-12-23T00:00:00Z",
        },
        "alphas": alphas,
        "links": {key: value[1] for key, value in strategy_maps.TEMPLATES.items()},
    }


def _render_theme_map(output_path: Path, payload: dict | None = None) -> Path:
    """Render tools/aqp_theme_map.html with the given payload."""
    template = TOOLS_DIR / strategy_maps.TEMPLATES["theme"][0]
    strategy_maps.render_map(template, output_path, payload or _make_theme_payload())
    return output_path


@pytest.fixture(scope="module")
def browser():
    """Launch a local headless Chromium instance via Playwright."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        try:
            instance = playwright.chromium.launch(headless=True)
        except Exception:
            instance = playwright.chromium.launch(
                headless=True,
                executable_path="/usr/bin/google-chrome",
            )
        try:
            yield instance
        finally:
            instance.close()


def test_search_keystrokes_reuse_dom_nodes_and_preserve_ordering_counts_and_empty_state(
    browser, tmp_path: Path
):
    """Typing multiple search characters creates zero new DOM nodes or listeners while keeping output exact."""
    html_path = _render_theme_map(tmp_path / "aqp-theme-map.html")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")

        # Install counters after initial render to verify zero DOM/listener churn during search.
        page.evaluate(
            """() => {
              const groupsEl = document.getElementById("groups");
              const initialSet = new Set([groupsEl, ...groupsEl.querySelectorAll("*")]);
              window.__metrics = {created: 0, groupListeners: 0, newlyAddedNodes: 0};
              const origCreate = document.createElement.bind(document);
              document.createElement = (...args) => {
                window.__metrics.created += 1;
                return origCreate(...args);
              };
              const origAdd = EventTarget.prototype.addEventListener;
              EventTarget.prototype.addEventListener = function(...args) {
                if (this === groupsEl || (this instanceof Node && groupsEl.contains(this))) {
                  window.__metrics.groupListeners += 1;
                }
                return origAdd.apply(this, args);
              };
              const observer = new MutationObserver((records) => {
                for (const rec of records) {
                  for (const node of rec.addedNodes) {
                    if (node.nodeType === Node.ELEMENT_NODE && !initialSet.has(node)) {
                      window.__metrics.newlyAddedNodes += 1;
                    }
                  }
                }
              });
              observer.observe(groupsEl, {childList: true, subtree: true});
              window.__initialPanels = [...document.querySelectorAll("#groups details.group")];
              window.__initialButtons = [...document.querySelectorAll("#groups button.member")];
            }"""
        )

        # Verify initial order: quality (3), analyst (2), unknown (1).
        initial_groups = page.evaluate(
            """() => [...document.querySelectorAll("#groups details.group")]
              .filter((el) => !el.hidden)
              .map((el) => ({
                name: el.querySelector(".group-name").textContent,
                count: el.querySelector(".count").textContent,
                width: el.querySelector(".track span").style.width,
              }))"""
        )
        assert [g["name"] for g in initial_groups] == ["基本面质量", "分析师预期", "未标注经济族群"]
        assert [g["count"] for g in initial_groups] == ["3 条", "2 条", "1 条"]
        assert initial_groups[0]["width"] == "50%"

        # Type a query character-by-character that flips group order (analyst: 2 > quality: 1).
        search_input = page.locator("#search")
        search_input.click()
        search_input.type("reorder-me", delay=20)
        page.wait_for_function(
            """() => document.getElementById("result-count").textContent === "3 / 6 条 Alpha" """
        )

        filtered_groups = page.evaluate(
            """() => [...document.querySelectorAll("#groups details.group")]
              .filter((el) => !el.hidden)
              .map((el) => ({
                name: el.querySelector(".group-name").textContent,
                count: el.querySelector(".count").textContent,
                width: el.querySelector(".track span").style.width,
                open: el.open,
                mechanisms: [...el.querySelectorAll(".mechanism")]
                  .filter((m) => !m.hidden)
                  .map((m) => m.querySelector(".mechanism-title").textContent),
              }))"""
        )
        assert [g["name"] for g in filtered_groups] == ["分析师预期", "基本面质量"]
        assert [g["count"] for g in filtered_groups] == ["2 条", "1 条"]
        assert all(g["open"] for g in filtered_groups)
        assert filtered_groups[1]["mechanisms"] == ["Margin stability"]

        # Verify first visible mechanism in 基本面质量 has margin-top 0 (not affected by hidden sibling).
        first_visible_margin_top = page.evaluate(
            """() => {
              const quality = [...document.querySelectorAll("#groups details.group")]
                .find((el) => el.querySelector(".group-name").textContent === "基本面质量");
              const firstVisible = [...quality.querySelectorAll(".mechanism")].find((m) => !m.hidden);
              return getComputedStyle(firstVisible).marginTop;
            }"""
        )
        assert first_visible_margin_top == "0px"

        # Narrow further to empty state.
        search_input.type("-no-such-alpha", delay=15)
        page.wait_for_function(
            """() => document.getElementById("result-count").textContent === "0 / 6 条 Alpha" """
        )
        empty_visible = page.evaluate(
            """() => {
              const p = document.querySelector("#groups p.empty");
              return Boolean(p && !p.hidden && p.textContent === "没有符合搜索条件的 Alpha。");
            }"""
        )
        assert empty_visible

        # Clear search and verify order restores cleanly.
        search_input.fill("")
        page.wait_for_function(
            """() => document.getElementById("result-count").textContent === "6 / 6 条 Alpha" """
        )
        restored_names = page.evaluate(
            """() => [...document.querySelectorAll("#groups details.group")]
              .filter((el) => !el.hidden)
              .map((el) => el.querySelector(".group-name").textContent)"""
        )
        assert restored_names == ["基本面质量", "分析师预期", "未标注经济族群"]

        # Confirm zero DOM node creation, zero new listeners, and exact node identity preserved.
        metrics = page.evaluate(
            """() => ({
              ...window.__metrics,
              samePanels: window.__initialPanels.every((el) => document.getElementById("groups").contains(el)),
              sameButtons: window.__initialButtons.every((el) => document.getElementById("groups").contains(el)),
            })"""
        )
        assert metrics["created"] == 0, f"Expected 0 created DOM nodes during search, got {metrics}"
        assert metrics["groupListeners"] == 0, f"Expected 0 new listeners during search, got {metrics}"
        assert metrics["newlyAddedNodes"] == 0, f"Expected 0 newly added DOM nodes during search, got {metrics}"
        assert metrics["samePanels"] is True
        assert metrics["sameButtons"] is True
        assert errors == []
    finally:
        page.close()


def test_expanded_state_guarded_across_search_and_multitheme_aria_pressed(
    browser, tmp_path: Path
):
    """Programmatic panel.open writes during search do not corrupt expanded, and multi-theme aria-pressed syncs."""
    html_path = _render_theme_map(tmp_path / "aqp-theme-map.html")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")

        # Initially only the first group (基本面质量) is expanded.
        open_before = page.evaluate(
            """() => [...document.querySelectorAll("#groups details.group")]
              .map((el) => [el.querySelector(".group-name").textContent, el.open])"""
        )
        assert open_before == [["基本面质量", True], ["分析师预期", False], ["未标注经济族群", False]]

        # Search opens all matching groups programmatically.
        page.locator("#search").fill("AlphaA1")
        page.wait_for_function(
            """() => document.getElementById("result-count").textContent === "1 / 6 条 Alpha" """
        )
        # Allow async browser toggle events from programmatic panel.open writes to flush.
        page.wait_for_timeout(50)

        # Clear search: 分析师预期 must return to closed (programmatic open must not pollute expanded).
        page.locator("#search").fill("")
        page.wait_for_function(
            """() => document.getElementById("result-count").textContent === "6 / 6 条 Alpha" """
        )
        page.wait_for_timeout(50)
        open_after = page.evaluate(
            """() => [...document.querySelectorAll("#groups details.group")]
              .map((el) => [el.querySelector(".group-name").textContent, el.open])"""
        )
        assert open_after == [["基本面质量", True], ["分析师预期", False], ["未标注经济族群", False]]

        # User manually opens 分析师预期; verify it stays open after a search round-trip.
        page.locator("#groups details.group", has_text="分析师预期").locator("summary").click()
        page.wait_for_timeout(50)
        page.locator("#search").fill("AlphaQ1")
        page.wait_for_function(
            """() => document.getElementById("result-count").textContent === "1 / 6 条 Alpha" """
        )
        page.locator("#search").fill("")
        page.wait_for_function(
            """() => document.getElementById("result-count").textContent === "6 / 6 条 Alpha" """
        )
        page.wait_for_timeout(50)
        open_after_manual = page.evaluate(
            """() => [...document.querySelectorAll("#groups details.group")]
              .map((el) => [el.querySelector(".group-name").textContent, el.open])"""
        )
        assert open_after_manual == [["基本面质量", True], ["分析师预期", True], ["未标注经济族群", False]]

        # Switch to native mode and click multi-theme AlphaQ1 (in Quality and Momentum).
        page.locator('button[data-mode="native"]').click()
        page.locator('#groups button.member[data-alpha="AlphaQ1"]').first.click()

        pressed_states = page.evaluate(
            """() => [...document.querySelectorAll('#groups button.member[data-alpha="AlphaQ1"]')]
              .map((btn) => btn.getAttribute("aria-pressed"))"""
        )
        assert pressed_states == ["true", "true"]
        assert page.locator("#detail h2").text_content() == "AlphaQ1"

        # Hashchange to AlphaA2 updates aria-pressed on both old and new multi-theme buttons.
        page.evaluate("""() => { location.hash = "#AlphaA2"; }""")
        page.wait_for_function("""() => document.querySelector("#detail h2")?.textContent === "AlphaA2" """)
        pressed_q1 = page.evaluate(
            """() => [...document.querySelectorAll('#groups button.member[data-alpha="AlphaQ1"]')]
              .map((btn) => btn.getAttribute("aria-pressed"))"""
        )
        pressed_a2 = page.evaluate(
            """() => [...document.querySelectorAll('#groups button.member[data-alpha="AlphaA2"]')]
              .map((btn) => btn.getAttribute("aria-pressed"))"""
        )
        assert pressed_q1 == ["false", "false"]
        assert pressed_a2 == ["true", "true"]
        assert errors == []
    finally:
        page.close()


def test_pending_search_raf_cancelled_on_mode_switch_and_hashchange(browser, tmp_path: Path):
    """Pending throttled search callbacks are cancelled when switching modes or handling hashchange."""
    html_path = _render_theme_map(tmp_path / "aqp-theme-map.html")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors: list[str] = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    try:
        page.goto(html_path.as_uri(), wait_until="load")

        cancelled_count = page.evaluate(
            """() => {
              let cancelled = 0;
              const origCancel = window.cancelAnimationFrame.bind(window);
              window.cancelAnimationFrame = (id) => {
                cancelled += 1;
                return origCancel(id);
              };
              const search = document.getElementById("search");
              search.value = "AlphaA";
              search.dispatchEvent(new Event("input"));
              document.querySelector('button[data-mode="native"]').click();
              return cancelled;
            }"""
        )
        assert cancelled_count >= 1
        assert page.locator('button[data-mode="native"]').get_attribute("aria-pressed") == "true"
        assert page.locator("#result-count").text_content() == "2 / 6 条 Alpha"
        assert errors == []
    finally:
        page.close()
