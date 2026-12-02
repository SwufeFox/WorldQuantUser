"""Exercise the offline CLI with a fixture ledger and committed Parquet PnL."""

from datetime import date, timedelta
import json

import pytest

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
    with pytest.raises(SystemExit) as caught:
        prior_gate.main(["report"])
    assert caught.value.code == 1
    assert f"no derived state under {root / 'derived'}" in capsys.readouterr().err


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
