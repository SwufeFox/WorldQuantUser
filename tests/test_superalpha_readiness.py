"""Offline unit tests for `super readiness` and SuperAlpha local_corr / lock helpers."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout

import numpy as np

import pnl_store
from research_app import app, crowd_proxy, superalpha


def _invoke(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = app.main(list(argv))
    return code, json.loads(buf.getvalue())


def test_super_readiness_detects_min_components_and_crowded_pool(tmp_path):
    rng = np.random.default_rng(123)
    n_days = 260
    days = [f"2021-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_days)]
    pnl_dir = tmp_path / "pnl"
    reg_rows = []

    # Shared crowded factor for GLB (10 active regulars all riding crowded factor)
    f_crowd = rng.normal(0.001, 0.005, n_days)
    for aid, prod_val in (("GLB_ANCH_1", 0.84), ("GLB_ANCH_2", 0.86)):
        arr = f_crowd + rng.normal(0.0, 0.0004, n_days)
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})
        crowd_proxy.record_prod_anchor(aid, prod_val, region="GLB", research_dir=tmp_path)

    for i in range(10):
        aid = f"GLB_ACT_{i}"
        arr = f_crowd + rng.normal(0.0, 0.0006, n_days)
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})
        reg_rows.append({"alpha_id": aid, "status": "ACTIVE", "type": "REGULAR", "settings": {"region": "GLB"}})

    # EUR has only 8 active regulars (< 10 floor)
    for i in range(8):
        aid = f"EUR_ACT_{i}"
        arr = rng.normal(0.001, 0.005, n_days)
        pnl_store.write_pnl(pnl_dir, aid, {d: float(v) for d, v in zip(days, arr)}, {"alpha_id": aid, "complete": True})
        reg_rows.append({"alpha_id": aid, "status": "ACTIVE", "type": "REGULAR", "settings": {"region": "EUR"}})

    (tmp_path / "alpha-registry.jsonl").write_text(
        "\n".join(json.dumps(r) for r in reg_rows) + "\n", encoding="utf-8"
    )

    code, out = _invoke("--research-dir", str(tmp_path), "super", "readiness", "EUR", "GLB")
    assert code == 0 and out["ok"] is True
    by_reg = {row["region"]: row for row in out["data"]["regions"]}

    eur = by_reg["EUR"]
    assert eur["verdict"] == "BLOCKED_MIN_COMPONENTS"
    assert eur["active_regular_count"] == 8
    assert eur["regulars_needed"] == 2

    glb = by_reg["GLB"]
    assert glb["verdict"] == "POOL_TOO_CROWDED"
    assert glb["active_regular_count"] == 10
    assert glb["regulars_needed"] == 0
    assert glb["equal_weight_forecast"]["local_prod_est"] >= 0.70
    assert glb["mean_component_pairwise_abs_r"] > 0.90


def test_super_sim_lock_context_manager(tmp_path):
    with superalpha._super_sim_lock(tmp_path):
        assert (tmp_path / ".superalpha-sim.lock").exists()
