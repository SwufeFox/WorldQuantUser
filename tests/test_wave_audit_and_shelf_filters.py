"""Unit & CLI integration tests for:
1) `fast_wave` expected_result fail counting (GBR/DEU WARNING-expected-FAIL) & IND/JPN/ASI chunk caps;
2) `wave audit` one-shot post-wave triage (online zero-/check & offline modes, unanchored canary flag, clones);
3) `shelf plan` & `shelf list` Q1 GM filters (`--exclude-banned`, `--exclude-datasets`, `--only-open-pyramids`,
   `--max-ops`, `--no-groups`) and `live_book_clear` / `recompute_needed_only` separation.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from datetime import date, timedelta
import io
import json
from pathlib import Path

import numpy as np
import pytest

import machine_lib as ml
import pnl_store
from research_app import app, fast_wave


def _invoke(*argv: str) -> tuple[int, dict]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = app.main(list(argv))
    return code, json.loads(buf.getvalue())


def _trading_days(start_year: int = 2020, years: int = 4) -> list[str]:
    cur = date(start_year, 1, 2)
    end = date(start_year + years, 1, 1)
    out: list[str] = []
    while cur < end:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# 1. fast_wave chunk sizing & expected_result fail counting
# ---------------------------------------------------------------------------


def test_fast_wave_heavy_neutralization_chunk_caps() -> None:
    # Existing ASI non-heavy caps preserved
    assert fast_wave.resolve_batch_chunk_size("ASI", "SUBINDUSTRY", "std", chunk_size=10) == 4
    assert fast_wave.resolve_batch_chunk_size("ASI", "FAST", "std", chunk_size=10) == 4
    assert fast_wave.resolve_batch_chunk_size("ASI", "COUNTRY", "std", chunk_size=10) == 4
    # New ASI heavy risk-model cap prevents 598s timeout bisects
    assert fast_wave.resolve_batch_chunk_size("ASI", "STATISTICAL", "std", chunk_size=10) == 2
    assert fast_wave.resolve_batch_chunk_size("ASI", "CROWDING", "std", chunk_size=10) == 2
    assert fast_wave.resolve_batch_chunk_size("ASI", "REVERSION_AND_MOMENTUM", "std", chunk_size=10) == 2
    # New IND & JPN heavy-neut caps prevent 599s timeout bisects while preserving fast10
    assert fast_wave.resolve_batch_chunk_size("IND", "CROWDING", "std", chunk_size=10) == 4
    assert fast_wave.resolve_batch_chunk_size("IND", "STATISTICAL", "std", chunk_size=10) == 4
    assert fast_wave.resolve_batch_chunk_size("IND", "REVERSION_AND_MOMENTUM", "std", chunk_size=10) == 4
    assert fast_wave.resolve_batch_chunk_size("IND", "MARKET", "std", chunk_size=10) == 10
    assert fast_wave.resolve_batch_chunk_size("JPN", "CROWDING", "std", chunk_size=10) == 4
    assert fast_wave.resolve_batch_chunk_size("JPN", "STATISTICAL", "std", chunk_size=10) == 4
    assert fast_wave.resolve_batch_chunk_size("JPN", "SUBINDUSTRY", "std", chunk_size=10) == 5
    # EUR/USA/CHN/GBR/DEU risk-model + REVERSION_AND_MOMENTUM caps
    assert fast_wave.resolve_batch_chunk_size("EUR", "CROWDING", "std", chunk_size=10) == 6
    assert fast_wave.resolve_batch_chunk_size("CHN", "CROWDING", "std", chunk_size=10) == 6
    assert fast_wave.resolve_batch_chunk_size("GBR", "REVERSION_AND_MOMENTUM", "std", chunk_size=10) == 6
    assert fast_wave.resolve_batch_chunk_size("DEU", "REVERSION_AND_MOMENTUM", "std", chunk_size=10) == 6
    # Dataset prefix inference covers shortinterest / earnings / socialmedia / imbalance
    from research_app import validation
    assert "shortinterest29" in validation.infer_datasets_for_fields(["shrt29_short_volume"])
    assert "earnings4" in validation.infer_datasets_for_fields(["ern4_surprise"])


def test_fast_wave_inspect_alpha_catches_warning_expected_fail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GBR/DEU `LOW_2Y_SHARPE` WARNING with value < limit must count as a real fail, not 0F."""
    gbr_warn_payload = {
        "id": "GBR_WARN1",
        "type": "REGULAR",
        "settings": {
            "region": "GBR",
            "universe": "TOP700",
            "delay": 1,
            "neutralization": "REVERSION_AND_MOMENTUM",
            "decay": 12,
            "truncation": 0.04,
            "simulationMode": "FULL",
        },
        "regular": {"code": "rank(x)", "operatorCount": 1},
        "is": {
            "sharpe": 1.90,
            "fitness": 1.47,
            "turnover": 0.1038,
            "margin": 0.00145,
            "checks": [
                {"name": "LOW_SHARPE", "result": "PASS", "value": 1.90, "limit": 1.58},
                {"name": "LOW_FITNESS", "result": "PASS", "value": 1.47, "limit": 1.0},
                {"name": "LOW_2Y_SHARPE", "result": "WARNING", "value": 1.30, "limit": 1.58},
                {"name": "CLUSTER_TEST", "result": "WARNING", "value": 1.28, "limit": 1.58},
                {"name": "POOL_ORTHOGONAL", "result": "WARNING", "value": 0.75, "limit": 1.58},
                {"name": "MATCHES_COMPETITION", "result": "WARNING"},
                {"name": "CONCENTRATED_WEIGHT", "result": "WARNING"},
            ],
        },
    }
    monkeypatch.setattr(fast_wave, "_get_json_retry", lambda sess, _url, **_kw: (sess, gbr_warn_payload))
    _, rec = fast_wave._inspect_alpha(
        object(),
        "GBR_WARN1",
        "b1_gbr",
        "GBR",
        rdir=tmp_path,
        ba_min_f=99.0,
        ba_min_s=99.0,
        corr_min_abs_sharpe=99.0,
    )
    assert rec is not None
    assert rec["nfail"] == 1
    assert rec["fails"] == ["LOW_2Y_SHARPE(1.3)"]
    assert "POOL_ORTHOGONAL(0.75)" in (rec.get("info_fails") or [])
    assert "CLUSTER_TEST(1.28)" in (rec.get("info_fails") or [])

    # Passing 2Y Sharpe yields true 0F
    gbr_pass_payload = json.loads(json.dumps(gbr_warn_payload))
    gbr_pass_payload["id"] = "GBR_PASS1"
    gbr_pass_payload["is"]["checks"][2]["value"] = 1.89
    gbr_pass_payload["is"]["checks"][2]["result"] = "PASS"
    monkeypatch.setattr(fast_wave, "_get_json_retry", lambda sess, _url, **_kw: (sess, gbr_pass_payload))
    _, rec_pass = fast_wave._inspect_alpha(
        object(),
        "GBR_PASS1",
        "b1_gbr_ok",
        "GBR",
        rdir=tmp_path,
        ba_min_f=99.0,
        ba_min_s=99.0,
        corr_min_abs_sharpe=99.0,
    )
    assert rec_pass is not None
    assert rec_pass["nfail"] == 0
    assert rec_pass["fails"] == []


# ---------------------------------------------------------------------------
# 2. `wave audit` one-shot post-wave triage
# ---------------------------------------------------------------------------


def test_wave_audit_online_and_offline_verdicts_and_clones(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    days = _trading_days(2020, 4)
    rng = np.random.default_rng(20270102)
    base_sig = 0.002 + 0.008 * rng.standard_normal(len(days))
    orth_sig = 0.002 + 0.008 * rng.standard_normal(len(days))
    decay_sig = np.where(np.array([d < "2023-01-01" for d in days]), 0.0025 + 0.006 * rng.standard_normal(len(days)), -0.001 + 0.007 * rng.standard_normal(len(days)))
    clone_sig = base_sig + 0.0008 * rng.standard_normal(len(days))

    pnl_store.write_pnl_many(
        tmp_path / "pnl",
        [
            ("A_CANARY", dict(zip(days, base_sig.tolist())), {"complete": True}),
            ("A_CLONE", dict(zip(days, clone_sig.tolist())), {"complete": True}),
            ("A_DECAY", dict(zip(days, decay_sig.tolist())), {"complete": True}),
            ("A_WARN2Y", dict(zip(days, orth_sig.tolist())), {"complete": True}),
        ],
    )

    ledger_path = tmp_path / "w999_ledger.jsonl"
    ledger_rows = [
        {"id": "A_CANARY", "tag": "t1", "reg": "GBR", "F": 1.60, "S": 1.85, "TO": 10.0, "M": 18.0, "nfail": 0, "fails": []},
        {"id": "A_CLONE", "tag": "t2", "reg": "GBR", "F": 1.55, "S": 1.82, "TO": 10.2, "M": 17.5, "nfail": 0, "fails": []},
        {"id": "A_DECAY", "tag": "t3", "reg": "GBR", "F": 1.50, "S": 1.75, "TO": 11.0, "M": 16.0, "nfail": 0, "fails": []},
        {"id": "A_WARN2Y", "tag": "t4", "reg": "GBR", "F": 1.47, "S": 1.90, "TO": 10.4, "M": 14.5, "nfail": 0, "fails": []},
        {"id": "A_SKIP3F", "tag": "t5", "reg": "GBR", "F": 0.40, "S": 0.70, "TO": 20.0, "M": 4.0, "nfail": 3, "fails": ["LOW_SHARPE"]},
    ]
    ledger_path.write_text("\n".join(json.dumps(r) for r in ledger_rows) + "\n", encoding="utf-8")

    def fake_metrics(_session, aid: str):
        s2y_val = 1.30 if aid == "A_WARN2Y" else 1.95
        s2y_res = "WARNING" if aid == "A_WARN2Y" else "PASS"
        return {
            "id": aid,
            "type": "REGULAR",
            "status": "UNSUBMITTED",
            "settings": {"region": "GBR", "universe": "TOP700", "delay": 1, "neutralization": "CROWDING", "decay": 14},
            "regular": {"code": "signed_power(rank(x), 1.8)", "operatorCount": 2},
            "is": {
                "sharpe": 1.85,
                "fitness": 1.60,
                "turnover": 0.10,
                "margin": 0.0018,
                "checks": [
                    {"name": "LOW_SHARPE", "result": "PASS", "value": 1.85, "limit": 1.58},
                    {"name": "LOW_FITNESS", "result": "PASS", "value": 1.60, "limit": 1.0},
                    {"name": "LOW_2Y_SHARPE", "result": s2y_res, "value": s2y_val, "limit": 1.58},
                    {"name": "MATCHES_PYRAMID", "result": "PASS", "effective": 1, "pyramids": [{"name": "GBR/D1/MODEL"}]},
                ],
            },
        }

    from research_app import alphas as _alphas
    monkeypatch.setattr(_alphas, "with_session", lambda _a, fn: fn(object()))
    monkeypatch.setattr(ml, "fetch_alpha_metrics", fake_metrics)

    code, out = _invoke(
        "--research-dir", str(tmp_path),
        "wave", "audit", str(ledger_path),
        "--min-retention", "0.60", "--unanchored-r", "0.40",
    )
    assert code == 0 and out["ok"] is True
    data = out["data"]
    assert data["ledger_total"] == 5
    assert data["audited_count"] == 4  # A_SKIP3F excluded by default max_fails=1
    by_id = {r["alpha_id"]: r for r in data["results"]}

    # Unanchored (no GBR anchors in tmp_path) -> READY_LIVE_CANARY
    assert by_id["A_CANARY"]["verdict"] == "READY_LIVE_CANARY"
    assert by_id["A_CANARY"]["unanchored_canary_needed"] is True
    # Cloned pair detected
    assert any({p["a"], p["b"]} == {"A_CANARY", "A_CLONE"} and p["r"] >= 0.70 for p in data["pairwise_flags"])
    assert by_id["A_CANARY"]["closest_wave_peer"] == "A_CLONE"
    # Decayed 2023 -> LOW_RETENTION
    assert by_id["A_DECAY"]["verdict"] == "LOW_RETENTION"
    # GBR WARNING 2Y=1.30 < 1.58 -> caught as FAIL_FULL(1)
    assert by_id["A_WARN2Y"]["verdict"] == "FAIL_FULL(1)"
    assert by_id["A_WARN2Y"]["full_fails"] == ["LOW_2Y_SHARPE(1.3)"]
    assert "UNANCHORED:1-canary-first" in data["formatted_text"]


# ---------------------------------------------------------------------------
# 3. `shelf plan` & `shelf list` Q1 GM filters + live_book_clear
# ---------------------------------------------------------------------------


def test_shelf_plan_filters_banned_lit_maxops_nogroups_and_book_clear(tmp_path: Path) -> None:
    days = _trading_days(2020, 3)
    rng = np.random.default_rng(999)
    pnl_store.write_pnl_many(
        tmp_path / "pnl",
        [
            ("BOOK_NEW", dict(zip(days, (0.001 + 0.01 * rng.standard_normal(len(days))).tolist())), {"complete": True}),
            ("KEEP_LEAN", dict(zip(days, (0.002 + 0.008 * rng.standard_normal(len(days))).tolist())), {"complete": True}),
            ("BAN_CSS", dict(zip(days, (0.004 + 0.007 * rng.standard_normal(len(days))).tolist())), {"complete": True}),
            ("LIT_PYR", dict(zip(days, (0.003 + 0.008 * rng.standard_normal(len(days))).tolist())), {"complete": True}),
            ("TOO_MANY_OPS", dict(zip(days, (0.003 + 0.008 * rng.standard_normal(len(days))).tolist())), {"complete": True}),
            ("HAS_GROUP", dict(zip(days, (0.003 + 0.008 * rng.standard_normal(len(days))).tolist())), {"complete": True}),
            ("NO_PYR", dict(zip(days, (0.003 + 0.008 * rng.standard_normal(len(days))).tolist())), {"complete": True}),
        ],
    )
    # Write pyramid snapshot marking USA/D1/OPTION as LIT (3/3) and GBR/D1/MODEL as BLANK (0/3)
    (tmp_path / "pyramid-gaps-live.json").write_text(
        json.dumps({
            "source": "official_brain_api",
            "lit": {"USA/D1/OPTION": 3},
            "two_of_three": {},
            "one_of_three": {},
            "blank": {"GBR/D1/MODEL": 0, "IND/D1/ANALYST": 0},
            "multipliers": {"USA/D1/OPTION": 1.3, "GBR/D1/MODEL": 1.5, "IND/D1/ANALYST": 1.4},
        }),
        encoding="utf-8",
    )
    # Active book registry with 1 new alpha so shelf entries are `stale=True` yet non-colliding
    reg_path = tmp_path / "alpha-registry.jsonl"
    reg_rows = [
        {"alpha_id": "BOOK_NEW", "status": "ACTIVE", "settings": {"region": "USA", "delay": 1}, "out_of_sample": {"test": {"startDate": "2023-01-01"}}},
        {"alpha_id": "KEEP_LEAN", "status": "UNSUBMITTED", "settings": {"region": "GBR", "delay": 1}, "out_of_sample": {"test": {"startDate": "2023-01-01"}}},
        {"alpha_id": "BAN_CSS", "status": "UNSUBMITTED", "settings": {"region": "CHN", "delay": 1}, "out_of_sample": {"test": {"startDate": "2023-01-01"}}},
        {"alpha_id": "LIT_PYR", "status": "UNSUBMITTED", "settings": {"region": "USA", "delay": 1}, "out_of_sample": {"test": {"startDate": "2023-01-01"}}},
        {"alpha_id": "TOO_MANY_OPS", "status": "UNSUBMITTED", "settings": {"region": "IND", "delay": 1}, "out_of_sample": {"test": {"startDate": "2023-01-01"}}},
        {"alpha_id": "HAS_GROUP", "status": "UNSUBMITTED", "settings": {"region": "IND", "delay": 1}, "out_of_sample": {"test": {"startDate": "2023-01-01"}}},
        {"alpha_id": "NO_PYR", "status": "UNSUBMITTED", "settings": {"region": "USA", "delay": 1}, "out_of_sample": {"test": {"startDate": "2023-01-01"}}},
    ]
    reg_path.write_text("\n".join(json.dumps(r) for r in reg_rows) + "\n", encoding="utf-8")

    shelf_path = tmp_path / "submit-buffer.jsonl"
    shelf_events = [
        {
            "event": "shelved", "alpha_id": "KEEP_LEAN", "pyramid": "GBR/D1/MODEL",
            "expression": "signed_power(add(ts_zscore(ts_backfill(arm_country_rank_score_3, 10), 42), ts_zscore(ts_backfill(rel_val_industry_rank_score_31, 10), 84), filter=true), 1.9)",
            "train": {"sharpe": 1.7, "fitness": 1.3, "turnover": 0.12, "margin": 0.0018},
            "book_size": 0, "eligible": True, "at": "2027-01-01T00:00:00Z",
        },
        {
            "event": "shelved", "alpha_id": "BAN_CSS", "pyramid": "CHN/D1/OTHER",
            "expression": "ts_rank(ts_backfill(vec_min(total_emoji_count), 14), 126)",
            "train": {"sharpe": 4.1, "fitness": 5.5, "turnover": 0.08, "margin": 0.0042},
            "book_size": 0, "eligible": True, "at": "2026-12-30T00:00:00Z",
        },
        {
            "event": "shelved", "alpha_id": "LIT_PYR", "pyramid": "USA/D1/OPTION [GAP_2/3 1.3x]",
            "expression": "signed_power(zscore(opt23_iv_skew), 1.8)",
            "train": {"sharpe": 2.1, "fitness": 2.4, "turnover": 0.06, "margin": 0.0070},
            "book_size": 0, "eligible": True, "at": "2026-12-30T00:00:00Z",
        },
        {
            "event": "shelved", "alpha_id": "TOO_MANY_OPS", "pyramid": "IND/D1/ANALYST",
            "expression": "signed_power(quantile(rank(zscore(ts_mean(ts_rank(ts_backfill(anl4_ebit, 10), 63), 10)))), 1.5)",
            "train": {"sharpe": 2.2, "fitness": 2.1, "turnover": 0.10, "margin": 0.0020},
            "book_size": 0, "eligible": True, "at": "2027-01-01T00:00:00Z",
        },
        {
            "event": "shelved", "alpha_id": "HAS_GROUP", "pyramid": "IND/D1/ANALYST",
            "expression": "group_rank(anl4_ebit, industry) - 0.5",
            "train": {"sharpe": 2.3, "fitness": 2.2, "turnover": 0.10, "margin": 0.0022},
            "book_size": 0, "eligible": True, "at": "2027-01-01T00:00:00Z",
        },
        {
            "event": "shelved", "alpha_id": "NO_PYR", "pyramid": None,
            "expression": "ts_rank(x, 63)",
            "train": {"sharpe": 2.4, "fitness": 2.3, "turnover": 0.10, "margin": 0.0025},
            "book_size": 0, "eligible": True, "at": "2027-01-01T00:00:00Z",
        },
    ]
    shelf_path.write_text("\n".join(json.dumps(e) for e in shelf_events) + "\n", encoding="utf-8")

    code, out = _invoke(
        "--research-dir", str(tmp_path),
        "shelf", "plan",
        "--buffer", str(shelf_path),
        "--registry", str(reg_path),
        "--exclude-banned",
        "--only-open-pyramids",
        "--max-ops", "6",
        "--no-groups",
    )
    assert code == 0 and out["ok"] is True
    plan = out["data"]["submission_plan"]
    assert plan["selected"] == ["KEEP_LEAN"]
    assert plan["excluded_by_filter_count"] == 5
    reasons_by_id = {e["id"]: e["reasons"] for e in plan["excluded_by_filter"]}
    assert any("excluded_dataset:cn_stock_sentiment" in r for r in reasons_by_id["BAN_CSS"])
    assert any("pyramid_lit:USA/D1/OPTION" in r for r in reasons_by_id["LIT_PYR"])
    assert any("ops:" in r for r in reasons_by_id["TOO_MANY_OPS"])
    assert "has_group_op_or_field" in reasons_by_id["HAS_GROUP"]
    assert "pyramid_unknown" in reasons_by_id["NO_PYR"]

    # Verify `shelf list` exposes live_book_clear & recompute_needed_only on stale-but-orthogonal entries
    l_code, l_out = _invoke(
        "--research-dir", str(tmp_path),
        "shelf", "list",
        "--buffer", str(shelf_path),
        "--registry", str(reg_path),
        "--exclude-banned",
        "--only-open-pyramids",
        "--max-ops", "6",
        "--no-groups",
    )
    assert l_code == 0 and l_out["ok"] is True
    rows = l_out["data"]["rows"]
    assert [r["alpha_id"] for r in rows] == ["KEEP_LEAN"]
    assert rows[0]["stale"] is True
    assert rows[0]["stale_collision"] is False
    assert rows[0]["live_book_clear"] is True
    assert rows[0]["recompute_needed_only"] is True


def test_sync_official_pyramids_uses_current_quarter_not_lifetime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Genius pyramids reset quarterly: 2026-Q4 lifetime counts must NOT merge into 2027-Q1 primary counts."""
    from research_app import consultant_scope

    monkeypatch.setattr(
        consultant_scope,
        "ensure_consultant_state",
        lambda session, **kw: {"is_consultant": True, "date_started": "2026-11-17", "counts": {"consultant_active_total": 115}},
    )
    monkeypatch.setattr(
        ml,
        "fetch_pyramid_multipliers",
        lambda session, **kw: {"pyramids": [{"name": "USA/D1/ANALYST", "multiplier": 1.2}, {"name": "USA/D0/OTHER", "multiplier": 1.7}]},
    )

    def _fake_pyr(session, start_date=None, end_date=None, **kw):
        if start_date:
            # Current quarter (2027-Q1): only USA/D0/OTHER lit (3), USA/D1/ANALYST reset to 0!
            return {
                "path": "/users/self/activities/pyramid-alphas",
                "pyramids": [
                    {"region": "USA", "delay": 1, "category": {"id": "analyst"}, "alphaCount": 0},
                    {"region": "USA", "delay": 0, "category": {"id": "other"}, "alphaCount": 3},
                ],
            }
        # Unbounded lifetime includes 2026-Q4 (USA/D1/ANALYST=3, USA/D0/OTHER=3)
        return {
            "path": "/users/self/activities/pyramid-alphas",
            "pyramids": [
                {"region": "USA", "delay": 1, "category": {"id": "analyst"}, "alphaCount": 3},
                {"region": "USA", "delay": 0, "category": {"id": "other"}, "alphaCount": 3},
            ],
        }

    monkeypatch.setattr(ml, "fetch_pyramid_alphas", _fake_pyr)
    monkeypatch.setattr(ml, "fetch_activities_diversity", lambda session, **kw: {"alphas": []})

    out = consultant_scope.sync_official_pyramids(object(), research_dir=tmp_path, sync_consultant=False)
    summary = out["pyramid_summary"]
    assert summary["lit"] == {"USA/D0/OTHER": 3}
    assert summary["lit_count"] == 1
    assert "USA/D1/ANALYST" not in summary["lit"]
    snap = json.loads(Path(out["snapshot_path"]).read_text(encoding="utf-8"))
    assert snap["window"]["scope"] == "current_quarter"
    assert snap["lifetime_counts"]["USA/D1/ANALYST"] == 3
    assert snap["all"]["USA/D1/ANALYST"] == 0

