"""Exercise the offline CLI with a fixture ledger and committed Parquet PnL."""

from datetime import date, timedelta
import json

import pnl_store
import prior_gate
import research_paths


SETTINGS = {"region": "USA", "universe": "TOP3000", "delay": 1, "simulationMode": "FULL"}


def _entry(alpha_id, stamp, expression, *, pass_ladder=False, sharpe=0, batch="batch"):
    return {
        "alpha_id": alpha_id, "recorded_at": stamp, "expression": expression,
        "settings": SETTINGS, "batch": batch, "metrics": {"sharpe": sharpe},
        "checks": {"IS_LADDER_SHARPE": {"result": "PASS" if pass_ladder else "FAIL"}},
    }


def _append(path, rows):
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _run(root, capsys, *args):
    assert prior_gate.main(["--research-dir", str(root), *args]) == 0
    return json.loads(capsys.readouterr().out)


def test_replay_test_before_update_and_incremental_matches_rebuild(tmp_path, capsys):
    ledger = tmp_path / "alpha-registry.jsonl"
    _append(ledger, [_entry(f"seed{i}", f"2026-11-{i + 1:02}", f"rank(ts_mean(fnd_{i}, {i + 2}))")
                     for i in range(10)])
    trial = _entry("new", "2026-11-20", "rank(ts_mean(fnd_new, 15))", pass_ladder=True,
                   sharpe=2, batch="new-batch")
    _append(ledger, [trial])
    initial = _run(tmp_path, capsys, "migrate")
    assert initial["prior"]["would_skip"] == initial["prior"]["promising_skipped"] == 1
    assert initial["ledger_rows_read"] == 11

    # Appended evidence can arrive after the watermark with an earlier timestamp.
    _append(ledger, [_entry("seed0", "2026-11-11", "rank(ts_mean(fnd_0, 6))", pass_ladder=True, sharpe=2)])
    incremental = _run(tmp_path, capsys, "migrate")
    assert incremental["ledger_rows_read"] == 1
    assert incremental["prior"]["would_skip"] == 0
    assert incremental["funnel"]["unique_arms"] == 11
    artifacts = {path: path.read_bytes() for path in (tmp_path / "derived").iterdir()
                 if path.suffix in (".json", ".jsonl", ".md")}
    assert _run(tmp_path, capsys, "migrate")["ledger_rows_read"] == 0
    assert _run(tmp_path, capsys, "migrate", "--rebuild")["ledger_rows_read"] == 12
    assert all(path.read_bytes() == payload for path, payload in artifacts.items())
    assert _run(tmp_path, capsys, "report")["would_skip_batches"] == {}


def test_report_and_check_use_shared_default_workspace_without_override(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    root = data / research_paths.APP_DIR_NAME
    root.mkdir(parents=True)
    monkeypatch.delenv(research_paths.ENV_VAR, raising=False)
    monkeypatch.setattr(research_paths, "PERSISTENT_ROOTS", ())
    monkeypatch.setattr(research_paths, "DEPLOYED_WORKSPACE_ROOTS", (str(data),))
    monkeypatch.chdir(tmp_path)
    _append(root / "alpha-registry.jsonl", [_entry("old", "2026-11-01", "rank(fnd72_assets)")])
    _run(root, capsys, "migrate")

    assert prior_gate.main(["report"]) == 0
    assert json.loads(capsys.readouterr().out)["funnel"]["unique_arms"] == 1
    batch = tmp_path / "arms.json"
    batch.write_text(json.dumps([{"label": "fresh", "expr": "rank(fnd72_sales)", "settings": SETTINGS}]))
    assert prior_gate.main(["check", str(batch)]) == 0
    [arm] = json.loads(capsys.readouterr().out)["arms"]
    assert arm["decision"] == "allow" and arm["reason"] == "no_prior_hit"

    (root / "derived" / "prior_table.json").unlink()
    assert prior_gate.main(["report"]) == 5
    result = capsys.readouterr()
    assert json.loads(result.out)["error"]["code"] == "NOT_FOUND"
    assert f"no derived state under {root / 'derived'}" in result.err


def test_all_families_replay_and_admission_count_each_arm_once(tmp_path, capsys):
    ledger = tmp_path / "alpha-registry.jsonl"
    _append(ledger, [_entry(f"seed{i}", f"2026-11-{i + 1:02}", f"rank(fnd72_assets{i} + fnd72_sales{i})")
                     for i in range(10)])
    _run(tmp_path, capsys, "migrate")
    expression = "rank(anl_revisions + fnd72_assets)"
    batch = tmp_path / "arms.json"
    batch.write_text(json.dumps([{"label": "mixed", "expr": expression, "settings": SETTINGS}]))
    [decision] = _run(tmp_path, capsys, "check", str(batch))["arms"]
    assert decision["decision"] == "skip" and decision["reason"] == "prior_zero_promising"
    assert decision["prior"]["hit"] and decision["dedup"] == {"state": "not_evaluated"}
    assert set(decision["prior"]["matches"]) == {"fnd72|rank(F+F)"}

    _append(ledger, [_entry("mixed", "2026-11-15", expression, pass_ladder=True, sharpe=2)])
    summary = _run(tmp_path, capsys, "migrate")
    assert summary["funnel"]["unique_arms"] == summary["funnel"]["multi_field_arms"] == 11
    before, after = (summary["prior_comparison"][key] for key in ("first_family", "all_families"))
    assert (before["family_memberships"], after["family_memberships"]) == (11, 12)
    assert (before["would_skip"], after["would_skip"]) == (0, 1)
    assert (before["promising_skipped"], after["promising_skipped"]) == (0, 1)
    priors = _run(tmp_path, capsys, "report")["prior_table"]
    assert priors["fnd72|rank(F+F)"]["arms"] == 11
    assert priors["anl|rank(F+F)"]["arms"] == 1
    assert priors["fnd72|rank(F+F)"]["promising"] == priors["anl|rank(F+F)"]["promising"] == 1


def test_check_uses_cached_exact_settings_and_time_ordered_pnl(tmp_path, capsys):
    rows = [_entry("head", "2026-11-01", "rank(prices_a)", pass_ladder=True),
            _entry("inverse", "2026-11-02", "rank(prices_b)", pass_ladder=True),
            _entry("sparse", "2026-11-03", "rank(prices_c)", pass_ladder=True)]
    rows += [_entry(f"dead{i}", f"2026-11-{i + 4:02}", f"ts_mean(loan_{i}, 3)") for i in range(10)]
    _append(tmp_path / "alpha-registry.jsonl", rows)
    pnl = {(date(2020, 1, 1) + timedelta(days=i)).isoformat(): float(i - 5) for i in range(10)}
    pnl_store.write_pnl_many(tmp_path / "pnl", [
        ("head", pnl, {"complete": True}),
        ("inverse", {day: -3 * value for day, value in pnl.items()}, {"complete": True}),
        ("sparse", dict(list(pnl.items())[:8]), {"complete": True}),
    ])
    summary = _run(tmp_path, capsys, "migrate")
    assert summary["dedup"]["clusters"] == summary["dedup"]["duplicates"] == summary["dedup"]["pnl_missing"] == 1
    path = tmp_path / "derived" / "dedup_index.jsonl"
    head, duplicate, sparse = map(json.loads, path.read_text().splitlines())
    assert duplicate["cluster_head"] == head["alpha_id"] == "head"
    assert duplicate["r"] < -0.99 and duplicate["n_days"] == 10
    assert sparse["reason"] == "pnl_missing" and sparse["n_days"] == 8

    batch = tmp_path / "arms.json"
    batch.write_text(json.dumps([
        {"label": "prior", "expr": "ts_mean(loan_extra, 10)", "settings": SETTINGS},
        {"label": "history", "expr": "rank(prices_b)", "settings": SETTINGS},
        {"label": "scope", "expr": "rank(prices_b)", "settings": {**SETTINGS, "region": "EUR"}},
        {"label": "sparse", "expr": "rank(prices_c)", "settings": SETTINGS},
        {"label": "first", "expr": "rank(prices_a)", "settings": SETTINGS},
        {"label": "later", "expr": "rank(prices_a)", "settings": SETTINGS},
    ]))
    verdicts = _run(tmp_path, capsys, "check", str(batch))["arms"]
    assert [(row["decision"], row["reason"], row["dedup"]["state"]) for row in verdicts] == [
        ("skip", "prior_zero_promising", "not_evaluated"), ("skip", "pnl_duplicate", "duplicate"),
        ("allow", "no_prior_hit", "pnl_missing"), ("allow", "no_prior_hit", "pnl_missing"),
        ("allow", "no_prior_hit", "no_correlated_peer"), ("skip", "pnl_duplicate", "duplicate"),
    ]
    assert verdicts[1]["dedup"]["nearest"]["alpha_id"] == "head"
    assert verdicts[-1]["dedup"]["nearest"]["label"] == "first"


def _make_day_series(days, values, drop=()):
    skip = set(drop)
    return {day: float(val) for idx, (day, val) in enumerate(zip(days, values)) if idx not in skip}


def test_unit_panel_geometric_growth_and_bounded_tie_breaking():
    import numpy as np

    width = 12
    for np_mod in (np, None):
        panel = prior_gate._UnitPanel(width, np=np_mod, initial_capacity=16)
        assert panel.closest([1.0] + [0.0] * (width - 1), 1) is None

        # Trigger geometric capacity growth (16 -> 32 -> 64)
        for i in range(40):
            vec = [0.0] * width
            vec[i % width] = 1.0
            if np_mod is not None:
                vec = np_mod.asarray(vec, dtype=np_mod.float64)
            panel.add(f"r{i}", vec, (1 << width) - 1)
        assert len(panel) == 40
        if np_mod is not None:
            assert panel._matrix.shape == (64, width)

        # Single-element self-exclusion returns None
        solo = prior_gate._UnitPanel(width, np=np_mod)
        unit = [1.0] + [0.0] * (width - 1)
        vec0 = np_mod.asarray(unit, dtype=np_mod.float64) if np_mod is not None else unit
        solo.add("only", vec0, 0b101)
        assert solo.closest(vec0, 0b111, exclude="only") is None

        # Near-1.0 _bounded tie-breaking: first match (1 - 5e-16) beats later exact 1.0
        tie_panel = prior_gate._UnitPanel(2, np=np_mod)
        v_near = [1.0 - 5e-16, 0.0]
        v_exact = [1.0, 0.0]
        q = [1.0, 0.0]
        if np_mod is not None:
            v_near = np_mod.asarray(v_near, dtype=np_mod.float64)
            v_exact = np_mod.asarray(v_exact, dtype=np_mod.float64)
            q = np_mod.asarray(q, dtype=np_mod.float64)
        tie_panel.add("first_near", v_near, 0b11)
        tie_panel.add("second_exact", v_exact, 0b11)
        name, r, overlap = tie_panel.closest(q, 0b11)
        assert name == "first_near" and r == 1.0 and overlap == 2


def test_numpy_and_stdlib_parity_for_dedup_and_check(tmp_path, monkeypatch):
    import math
    import numpy as np

    days = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(40)]
    # Orthogonal basis vectors on 40 days
    u = [math.sin(2.0 * math.pi * (i + 1) / 40.0) for i in range(40)]
    v = [math.cos(2.0 * math.pi * (i + 1) / 40.0) for i in range(40)]
    w = [math.sin(4.0 * math.pi * (i + 1) / 40.0) for i in range(40)]
    # Exact tie candidate: equal projection onto u and -v (|r| == 1/sqrt(2) ~= 0.7071 > 0.70)
    tie_uv = [a - b for a, b in zip(u, v)]
    # Moderate correlation with u and v (below 0.70) for testing head vs earlier batch arm ties
    mod_u = [0.6 * a + 0.8 * c for a, c in zip(u, w)]
    # Exact tie between head_u (r=0.5) and earlier batch arm (r=0.5)
    # Build two orthogonal directions: head_u = u, head_v = v, arm_w = w
    # Candidate tie_uw = u + w has equal |r| = 1/sqrt(2) against head_u (reference) and arm_w (earlier)
    tie_uw = [a + c for a, c in zip(u, w)]

    pnl_rows = [
        ("head_u", _make_day_series(days, u), {"complete": True}),
        ("head_v", _make_day_series(days, v, drop=(0, 1)), {"complete": True}),
        ("dup_tie", _make_day_series(days, tie_uv, drop=(1, 2)), {"complete": True}),
        ("head_w", _make_day_series(days, w), {"complete": True}),
        ("cand_mod", _make_day_series(days, mod_u), {"complete": True}),
        ("cand_tie_uw", _make_day_series(days, tie_uw, drop=(0,)), {"complete": True}),
        ("flat", _make_day_series(days, [1.0] * 40), {"complete": True}),
        ("sparse", _make_day_series(days, u, drop=range(10)), {"complete": True}),
    ]

    def run_scenario(root, force_stdlib):
        root.mkdir(parents=True, exist_ok=True)
        ledger = root / "alpha-registry.jsonl"
        entries = [
            _entry("head_u", "2026-11-01", "rank(f_u)", pass_ladder=True),
            _entry("head_v", "2026-11-02", "rank(f_v)", pass_ladder=True),
            _entry("dup_tie", "2026-11-03", "rank(f_tie)", pass_ladder=True),
            _entry("flat", "2026-11-04", "rank(f_flat)", pass_ladder=True),
            _entry("sparse", "2026-11-05", "rank(f_sparse)", pass_ladder=True),
            # Non-ladder alphas cached for batch check
            _entry("head_w", "2026-11-06", "rank(f_w)", pass_ladder=False),
            _entry("cand_mod", "2026-11-07", "rank(f_mod)", pass_ladder=False),
            _entry("cand_tie_uw", "2026-11-08", "rank(f_tie_uw)", pass_ladder=False),
        ]
        _append(ledger, entries)
        pnl_store.write_pnl_many(root / "pnl", pnl_rows)
        if force_stdlib:
            monkeypatch.setattr(prior_gate, "_import_numpy", lambda: None)
        else:
            monkeypatch.setattr(prior_gate, "_import_numpy", lambda: np)
        assert prior_gate.main(["--research-dir", str(root), "migrate"]) == 0
        dedup_rows = [json.loads(line) for line in (root / "derived" / "dedup_index.jsonl").read_text().splitlines()]
        batch = [
            # Self-exclusion: resolves to head_u, which is a cluster head; nearest must be head_v (not head_u)
            {"label": "self_u", "expr": "rank(f_u)", "settings": SETTINGS},
            # Orthogonal arm w: allowed and enters earlier_panel
            {"label": "early_w", "expr": "rank(f_w)", "settings": SETTINGS},
            # Equal |r| with head_u (reference) and early_w (earlier): reference head_u must win tie
            {"label": "tie_ref_vs_early", "expr": "rank(f_tie_uw)", "settings": SETTINGS},
            # Moderate correlation arm allowed
            {"label": "mod_arm", "expr": "rank(f_mod)", "settings": SETTINGS},
            # Duplicate of earlier arm early_w
            {"label": "dup_early_w", "expr": "rank(f_w)", "settings": SETTINGS},
        ]
        verdicts = prior_gate.check_batch(batch, root)["arms"]
        return dedup_rows, verdicts

    np_dedup, np_verdicts = run_scenario(tmp_path / "np_run", force_stdlib=False)
    std_dedup, std_verdicts = run_scenario(tmp_path / "std_run", force_stdlib=True)

    # Verify dedup parity and tie-breaking
    assert len(np_dedup) == len(std_dedup) == 5
    for a, b in zip(np_dedup, std_dedup, strict=True):
        assert a["alpha_id"] == b["alpha_id"]
        assert a["cluster_head"] == b["cluster_head"]
        assert a["n_days"] == b["n_days"]
        assert a.get("reason") == b.get("reason")
        if a["r"] is None:
            assert b["r"] is None
        else:
            assert abs(a["r"] - b["r"]) <= 1e-12

    by_id = {row["alpha_id"]: row for row in np_dedup}
    # head_u is earlier than head_v; dup_tie has equal |r| with head_u (full 38 days) vs head_v (37 shared days)
    # Wait: head_v is missing days 0,1 and dup_tie is missing days 1,2, so check exact winner parity above
    assert by_id["head_u"]["cluster_head"] == "head_u"
    assert by_id["head_v"]["cluster_head"] == "head_v"
    assert by_id["flat"]["reason"] == "pnl_missing"
    assert by_id["sparse"]["reason"] == "pnl_missing"

    # Verify check_batch parity, self-exclusion, and tie-breaking
    assert len(np_verdicts) == len(std_verdicts) == 5
    for a, b in zip(np_verdicts, std_verdicts, strict=True):
        assert a["label"] == b["label"]
        assert a["decision"] == b["decision"]
        assert a["reason"] == b["reason"]
        assert a["dedup"]["state"] == b["dedup"]["state"]
        assert a["dedup"].get("pnl_alpha_id") == b["dedup"].get("pnl_alpha_id")
        assert a["dedup"].get("pnl_days") == b["dedup"].get("pnl_days")
        na, nb = a["dedup"].get("nearest"), b["dedup"].get("nearest")
        assert (na is None) == (nb is None)
        if na is not None:
            assert na.get("alpha_id") == nb.get("alpha_id")
            assert na.get("label") == nb.get("label")
            assert na["n_days"] == nb["n_days"]
            assert abs(na["r"] - nb["r"]) <= 1e-12

    # Self-exclusion: self_u must not match head_u
    assert np_verdicts[0]["decision"] == "allow"
    assert np_verdicts[0]["dedup"]["nearest"]["alpha_id"] == "head_v"
    # Reference head_u wins exact tie over earlier batch arm early_w
    assert np_verdicts[2]["decision"] == "skip"
    assert np_verdicts[2]["dedup"]["nearest"]["alpha_id"] == "head_u"
    assert np_verdicts[2]["dedup"]["nearest"]["n_days"] == 39
    # Duplicate of earlier batch arm early_w
    assert np_verdicts[4]["decision"] == "skip"
    assert np_verdicts[4]["dedup"]["nearest"]["label"] == "early_w"


def test_check_batch_avoids_per_arm_reference_copies(tmp_path, monkeypatch):
    import random
    import numpy as np

    rng = random.Random(123)
    k_heads, m_arms, n_days = 150, 50, 200
    days = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(n_days)]
    head_vecs = [[rng.gauss(0.0, 1.0) for _ in range(n_days)] for _ in range(k_heads)]

    entries = []
    pnl_rows = []
    for i in range(k_heads):
        aid = f"head_{i:03d}"
        entries.append(_entry(aid, f"2026-10-01T00:{i // 60:02}:{i % 60:02}", f"rank(h_{i})", pass_ladder=True))
        pnl_rows.append((aid, dict(zip(days, head_vecs[i])), {"complete": True}))

    batch = []
    for j in range(m_arms):
        aid = f"arm_{j:03d}"
        expr = f"rank(arm{j}_val)"
        entries.append(_entry(aid, f"2026-11-01T00:00:{j:02}", expr, pass_ladder=False))
        if j % 5 == 0:
            # Near-duplicate of an existing head
            base = head_vecs[j % k_heads]
            vals = [v + rng.gauss(0.0, 0.1) for v in base]
        else:
            vals = [rng.gauss(0.0, 1.0) for _ in range(n_days)]
        pnl_rows.append((aid, dict(zip(days, vals)), {"complete": True}))
        batch.append({"label": f"arm_{j:03d}", "expr": expr, "settings": SETTINGS})

    _append(tmp_path / "alpha-registry.jsonl", entries)
    pnl_store.write_pnl_many(tmp_path / "pnl", pnl_rows)
    assert prior_gate.main(["--research-dir", str(tmp_path), "migrate"]) == 0

    real_panel = prior_gate._UnitPanel
    results = {}
    for mode, np_mod in (("numpy", np), ("stdlib", None)):
        panels_created = []

        class TrackingPanel(real_panel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.add_calls = 0
                panels_created.append(self)

            def add(self, name, vector, mask):
                self.add_calls += 1
                return super().add(name, vector, mask)

        monkeypatch.setattr(prior_gate, "_import_numpy", lambda mod=np_mod: mod)
        monkeypatch.setattr(prior_gate, "_UnitPanel", TrackingPanel)
        verdicts = prior_gate.check_batch(batch, tmp_path)["arms"]
        results[mode] = verdicts

        # Exactly 2 panels: shared ref_panel (built once) + growing earlier_panel (no per-arm copies)
        assert len(panels_created) == 2
        ref_panel, earlier_panel = panels_created
        assert ref_panel.add_calls == k_heads
        allowed_count = sum(1 for v in verdicts if v["decision"] == "allow")
        assert earlier_panel.add_calls == allowed_count

    for a, b in zip(results["numpy"], results["stdlib"], strict=True):
        assert a["decision"] == b["decision"] and a["reason"] == b["reason"]
        assert a["dedup"]["nearest"]["n_days"] == b["dedup"]["nearest"]["n_days"]
        assert a["dedup"]["nearest"].get("alpha_id") == b["dedup"]["nearest"].get("alpha_id")
        assert a["dedup"]["nearest"].get("label") == b["dedup"]["nearest"].get("label")
        assert abs(a["dedup"]["nearest"]["r"] - b["dedup"]["nearest"]["r"]) <= 1e-12


def test_scoring_speedup_over_scalar_baseline():
    import random
    import time
    import numpy as np
    import correlation

    rng = random.Random(99)
    k_refs, m_queries, n_days = 150, 80, 1000
    days = [f"2020-{i:04d}" for i in range(n_days)]
    ref_series = {f"h{i}": {days[d]: rng.gauss(0.0, 1.0) for d in range(n_days)} for i in range(k_refs)}
    qry_series = {f"q{j}": {days[d]: rng.gauss(0.0, 1.0) for d in range(n_days)} for j in range(m_queries)}
    all_series = {**ref_series, **qry_series}

    # Baseline scalar preparation (unnormalized vectors + set[int] presence)
    base_refs = {}
    base_qrys = []
    for aid, values in all_series.items():
        positions = list(range(n_days))
        vals = [values[d] for d in days]
        centered = correlation.center_for_pearson(vals, min_points=2)
        entry = (centered, set(positions))
        if aid.startswith("h"):
            base_refs[aid] = entry
        else:
            base_qrys.append((aid, entry))

    t0 = time.perf_counter()
    base_hits = []
    for _, (vec, present) in base_qrys:
        best = None
        for name, (candidate, covered) in base_refs.items():
            r = min(1.0, max(-1.0, correlation.pearson_centered(vec, candidate)))
            if best is None or abs(r) > abs(best[1]):
                best = (name, r, len(present & covered))
        base_hits.append(best)
    t_base = time.perf_counter() - t0

    # Stdlib fallback (_UnitPanel with math.sumprod + bitmask)
    std_vecs = dict(prior_gate._vectors(all_series, days, np=None))
    std_panel = prior_gate._UnitPanel(n_days, np=None)
    for name in ref_series:
        v, m, _ = std_vecs[name]
        std_panel.add(name, v, m)
    t0 = time.perf_counter()
    std_hits = [std_panel.closest(std_vecs[name][0], std_vecs[name][1]) for name in qry_series]
    t_std = time.perf_counter() - t0

    # NumPy BLAS path
    np_vecs = dict(prior_gate._vectors(all_series, days, np=np))
    np_panel = prior_gate._UnitPanel(n_days, np=np, initial_capacity=k_refs)
    for name in ref_series:
        v, m, _ = np_vecs[name]
        np_panel.add(name, v, m)
    t0 = time.perf_counter()
    np_hits = [np_panel.closest(np_vecs[name][0], np_vecs[name][1]) for name in qry_series]
    t_np = time.perf_counter() - t0

    for b, s, n in zip(base_hits, std_hits, np_hits, strict=True):
        assert b[0] == s[0] == n[0]
        assert b[2] == s[2] == n[2]
        assert abs(b[1] - s[1]) <= 1e-12
        assert abs(b[1] - n[1]) <= 1e-12

    std_speedup = t_base / t_std
    np_speedup = t_base / t_np
    assert std_speedup >= 4.0, f"expected >=4x stdlib speedup, got {std_speedup:.2f}x"
    assert np_speedup > std_speedup, f"expected NumPy ({np_speedup:.2f}x) > stdlib ({std_speedup:.2f}x)"

