"""Unit tests for GrandMaster offline spec guard, ledger triage, pyramid X-ray, and ASI wave cap."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from research_app import app_socket, fast_wave
from tools import gm_audit


def _write_operator_cache(rdir: Path, names: list[str]) -> None:
    op_dir = rdir / "cache" / "metadata" / "operators"
    op_dir.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "name": name,
            "category": "Cross Sectional",
            "definition": f"{name}(x, y)",
            "description": "",
        }
        for name in names
    ]
    (op_dir / "ops.json").write_text(
        json.dumps({"payload": records}),
        encoding="utf-8",
    )


def _write_pyramid_snapshot(rdir: Path) -> None:
    (rdir / "pyramid-gaps-live.json").write_text(
        json.dumps({
            "lit": {"USA/D1/PV": 15, "GLB/D1/MODEL": 14},
            "two_of_three": {"EUR/D1/OTHER": 2, "USA/D1/OPTION": 2},
            "one_of_three": {"USA/D1/SHORTINTEREST": 1},
        }),
        encoding="utf-8",
    )


def test_gm_spec_pass_and_pyramid_buckets(tmp_path: Path) -> None:
    gm_audit.clear_memory_caches()
    _write_pyramid_snapshot(tmp_path)
    _write_operator_cache(
        tmp_path,
        ["group_rank", "ts_mean", "ts_backfill", "vector_neut", "vec_avg"],
    )
    spec = {
        "settings": {"region": "USA", "universe": "TOP3000", "nanHandling": "ON"},
        "arms": [
            {
                "label": "a1",
                "pyramid": "USA/D1/SHORTINTEREST",
                "expression": "group_rank(ts_mean(max_loan_rate, 63), industry) - 0.5",
            },
            {
                "label": "a2",
                "pyramid": "EUR/D1/OTHER",
                "economic_relation": "loan rate orthogonalized against utilization ratio",
                "expression": "group_rank(vector_neut(max_loan_rate, loan_utilization_ratio), sector) - 0.5",
            },
        ],
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    rep = gm_audit.audit_spec(spec_path, research_dir=tmp_path)
    assert rep["verdict"] == "PASS"
    assert rep["arm_count"] == 2
    assert rep["cached_operators"] == 5
    assert rep["le6_count"] == 2
    assert rep["pyramid_targets"]["GAP_1/3(2_away)"] == 1
    assert rep["pyramid_targets"]["GAP_2/3(1_away)"] == 1
    assert rep["lint_errors"] == []
    assert rep["missing_economic_relation"] == []


def test_gm_spec_blocks_invalid_op_missing_econ_and_over_8(tmp_path: Path) -> None:
    gm_audit.clear_memory_caches()
    _write_pyramid_snapshot(tmp_path)
    _write_operator_cache(
        tmp_path,
        ["group_rank", "ts_mean", "ts_backfill", "ts_zscore", "ts_std_dev", "vec_avg", "rank"],
    )
    spec = {
        "settings": {"region": "USA", "nanHandling": "OFF"},
        "arms": [
            {
                "label": "bad_op",
                "pyramid": "USA/D1/PV",
                "economic_relation": "test invalid operator",
                "expression": "group_rank(regression_neut(f_a, f_b), industry) - 0.5",
            },
            {
                "label": "no_econ",
                "pyramid": "USA/D1/OPTION",
                "expression": "group_rank(vec_avg(f_a) - vec_avg(f_b), industry)",
            },
            {
                "label": "too_many_ops",
                "pyramid": "USA/D1/SHORTINTEREST",
                "expression": (
                    "group_rank(ts_zscore(ts_mean(ts_backfill(f_a, 21), 63), 126) "
                    "- 0.5 * ts_mean(ts_backfill(f_a, 21), 252) + rank(f_a), industry) - 0.5"
                ),
            },
        ],
    }
    spec_path = tmp_path / "bad_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")

    rep = gm_audit.audit_spec(spec_path, research_dir=tmp_path)
    assert rep["verdict"] == "FAIL"
    assert any(item["label"] == "bad_op" for item in rep["lint_errors"])
    assert any(item["label"] == "no_econ" for item in rep["missing_economic_relation"])
    assert any(item["label"] == "no_econ" for item in rep["vec_nan_warnings"])
    assert any(item["label"] == "too_many_ops" for item in rep["over_8"])
    assert any(item["label"] == "bad_op" for item in rep["lit_pyramid_hits"])


def test_gm_ledger_triage_tiers_and_net_sharpe(tmp_path: Path) -> None:
    rows = [
        {
            "id": "GOLD_CHN", "reg": "CHN", "tag": "chn_gold", "ops": 6,
            "F": 4.30, "S": 4.78, "TO": 3.92, "M": 51.6, "nfail": 0,
            "local_self_same_region": 0.37, "local_prod_est": 0.45,
        },
        {
            "id": "PP_ONLY_USA", "reg": "USA", "tag": "usa_pp", "ops": 5,
            "F": 1.40, "S": 1.35, "TO": 12.0, "M": 25.0, "nfail": 0,
        },
        {
            "id": "THIN_EUR", "reg": "EUR", "tag": "eur_block", "ops": 4,
            "F": 2.10, "S": 2.00, "TO": 45.0, "M": 6.0, "nfail": 0,
        },
        {
            "id": "MOTHER_CHN", "reg": "CHN", "tag": "chn_mother", "ops": 5,
            "F": 1.90, "S": 3.20, "TO": 8.0, "M": 30.0, "nfail": 1,
            "fails": ["LOW_ROBUST_UNIVERSE_SHARPE"],
        },
    ]
    led = tmp_path / "wave_ledger.jsonl"
    led.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep = gm_audit.audit_ledger([led], top=10)
    assert rep["done"] == 4
    assert rep["zero_fail_count"] == 3
    assert rep["regular_bar_count"] == 2
    assert rep["top_zero_fail"][0]["id"] == "GOLD_CHN"
    assert rep["top_zero_fail"][0]["tier"] == "GM_GOLD(>=2xBE)"
    assert rep["top_zero_fail"][0]["net_S_10bp"] == pytest.approx(round(4.78 * (1 - 10.0 / 51.6), 2))
    assert rep["top_zero_fail"][-1]["id"] == "PP_ONLY_USA"
    assert rep["top_zero_fail"][-1]["tier"] == "PP_ONLY/GM_GOLD(>=2xBE)"
    assert rep["top_stage1_mothers"][0]["id"] == "MOTHER_CHN"


def test_gm_pyramids_and_xray(tmp_path: Path) -> None:
    _write_pyramid_snapshot(tmp_path)
    reg_rows = [
        {
            "alpha_id": "A1", "status": "ACTIVE",
            "settings": {"region": "USA", "language": "FASTEXPR"},
            "metrics": {"margin": 0.0025},
            "expression": "group_rank(ts_mean(f_a, 63), industry) - 0.5",
        },
        {
            "alpha_id": "A2", "status": "ACTIVE",
            "settings": {"region": "CHN", "language": "FASTEXPR"},
            "metrics": {"margin": 0.0008},
            "expression": "group_rank(ts_zscore(ts_mean(f_b, 21), 63) - ts_mean(f_b, 252), sector) - 0.5",
        },
        {
            "alpha_id": "A2", "status": "UNSUBMITTED",
            "settings": {"region": "CHN", "language": "FASTEXPR"},
            "metrics": {"margin": 0.0008},
            "expression": "group_rank(f_b, sector)",
        },
    ]
    (tmp_path / "alpha-registry.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reg_rows) + "\n",
        encoding="utf-8",
    )

    rep = gm_audit.audit_pyramids(xray=True, research_dir=tmp_path)
    assert rep["lit_count"] == 2
    assert rep["gap_to_gm_target"] == 63
    assert rep["two_of_three_count"] == 2
    assert rep["one_of_three_count"] == 1
    assert rep["xray"]["available"] is True
    assert rep["xray"]["active_count"] == 1  # A2's latest status is UNSUBMITTED
    assert rep["xray"]["pct_le6_ops"] == 100.0
    assert rep["xray"]["pct_ge2x_be"] == 100.0


def test_asi_chunk_size_capped_at_four() -> None:
    assert fast_wave.resolve_batch_chunk_size("ASI", "SUBINDUSTRY", "std", chunk_size=10) == 4
    assert fast_wave.resolve_batch_chunk_size("ASI", "FAST", "std", chunk_size=10) == 4
    assert fast_wave.resolve_batch_chunk_size("ASI", "SUBINDUSTRY", "std", chunk_size=2) == 2
    assert fast_wave.resolve_batch_chunk_size("CHN", "SLOW", "std", chunk_size=10) == 2
    assert fast_wave.resolve_batch_chunk_size("CHN", "SLOW_AND_FAST", "std", chunk_size=10) == 2
    assert fast_wave.resolve_batch_chunk_size("CHN", "CROWDING", "std", chunk_size=10) == 6


def test_gm_cli_dispatch_and_fast_route(tmp_path: Path) -> None:
    assert app_socket.is_fast_cli_argv(["gm", "pyramids"]) is True
    assert app_socket.is_fast_cli_argv(["gm", "spec", "foo.json"]) is True
    _write_pyramid_snapshot(tmp_path)

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "research_cli.py"),
            "--no-daemon",
            "--research-dir",
            str(tmp_path),
            "gm",
            "pyramids",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["command"] == "gm"
    assert payload["data"]["lit_count"] == 2
    assert payload["data"]["two_of_three_count"] == 2
