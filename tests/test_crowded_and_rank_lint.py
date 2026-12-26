"""Unit tests for UNCENTERED_NEG_RANK lint and region-scoped crowded-fields guard."""

from __future__ import annotations

import json

import expression_lint
from research_app import crowded_fields


def test_uncentered_neg_rank_detected_and_centered_passes():
    bad = expression_lint.lint_expression("-group_rank(ts_mean(x, 21), subindustry)")
    codes = [w["code"] for w in bad["warnings"]]
    assert "uncentered_neg_rank" in codes

    bad2 = expression_lint.lint_expression("a = -rank(x); a + 1")
    assert "uncentered_neg_rank" in [w["code"] for w in bad2["warnings"]]

    good1 = expression_lint.lint_expression("0.5 - group_rank(ts_mean(x, 21), subindustry)")
    assert "uncentered_neg_rank" not in [w["code"] for w in good1["warnings"]]

    good2 = expression_lint.lint_expression("1 - rank(x)")
    assert "uncentered_neg_rank" not in [w["code"] for w in good2["warnings"]]

    good3 = expression_lint.lint_expression("-group_rank(x, industry) + 0.5")
    assert "uncentered_neg_rank" not in [w["code"] for w in good3["warnings"]]

    good4 = expression_lint.lint_expression("zscore(a) - group_rank(b, industry)")
    assert "uncentered_neg_rank" not in [w["code"] for w in good4["warnings"]]


def test_crowded_fields_warn_and_block_by_region(tmp_path):
    (tmp_path / crowded_fields.CROWDED_FILENAME).write_text(
        json.dumps({
            "EUR": {
                "imb5_score": {
                    "region": "EUR",
                    "severity": "warn",
                    "reason": "crowded EUR orderbook",
                    "prod": 0.8003,
                },
            },
            "CHN": {
                "systemic_risk_measure_2": {
                    "region": "CHN",
                    "severity": "block",
                    "reason": "crowded CHN risk",
                    "prod": 0.711,
                },
            },
            "ALL": {
                "fnd23_roe": {
                    "region": "ALL",
                    "severity": "warn",
                    "reason": "global crowded ROE",
                    "prod": 0.74,
                },
            },
        }),
        encoding="utf-8",
    )

    eur_map = crowded_fields.load_crowded_fields(region="EUR", research_dir=tmp_path)
    assert "imb5_score" in eur_map and "fnd23_roe" in eur_map
    assert "systemic_risk_measure_2" not in eur_map

    rep_eur = expression_lint.lint_expression("rank(imb5_score) + rank(fnd23_roe)", crowded_fields=eur_map)
    assert rep_eur["ok"] is True
    warn_fields = {w["field"] for w in rep_eur["warnings"] if w["code"] == "crowded_backbone"}
    assert warn_fields == {"imb5_score", "fnd23_roe"}

    chn_map = crowded_fields.load_crowded_fields(region="CHN", research_dir=tmp_path)
    rep_chn = expression_lint.lint_expression("rank(systemic_risk_measure_2)", crowded_fields=chn_map)
    assert rep_chn["ok"] is False
    assert any(e["code"] == "crowded_backbone" and e["field"] == "systemic_risk_measure_2" for e in rep_chn["errors"])
