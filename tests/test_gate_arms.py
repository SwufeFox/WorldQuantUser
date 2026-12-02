"""Check the offline batch split, audit trail and command exit contract."""

import json

import pytest

import prior_gate
import research_paths
from tools import gate_arms


def _arm(label, expression):
    return {"label": label, "expr": expression, "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
            "idea": "Preserve input metadata for the simulation runner."}


@pytest.fixture
def workspace(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(research_paths.ENV_VAR, str(tmp_path))
    rows = [{"alpha_id": f"dead{i}", "recorded_at": f"2026-11-{i + 1:02}",
             "expression": f"rank(loan_seed{i})", "metrics": {"sharpe": 0.5},
             "checks": {"LOW_SHARPE": {"result": "FAIL"}}} for i in range(10)]
    (tmp_path / "alpha-registry.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert prior_gate.main(["migrate"]) == 0
    capsys.readouterr()
    return tmp_path


def _run(root, capsys, arms, *options):
    batch = root / "arms.json"
    batch.write_text(json.dumps(arms))
    code = gate_arms.main([str(batch), *options])
    output = capsys.readouterr().out.splitlines()
    assert len(output) == 1
    return code, json.loads(output[0])


def _load(path):
    return json.loads(path.read_text())


def _events(root):
    return [json.loads(line) for line in (root / "derived" / "gate-log.jsonl").read_text().splitlines()]


def test_empty_batch_succeeds_and_logs_without_a_prior_index(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(research_paths.ENV_VAR, str(tmp_path))
    code, summary = _run(tmp_path, capsys, [], "--fail-on-skip")
    assert code == 0
    assert summary == {"batch": tmp_path.name, "arms": 0, "allowed": 0, "skipped": 0,
                       "prior_only": 0, "dedup_only": 0, "override": None}
    assert _load(tmp_path / "gate" / "arms.allowed.json") == []
    assert _load(tmp_path / "gate" / "arms.skipped.json") == []
    [event] = _events(tmp_path)
    assert event["arms_file"] == str(tmp_path / "arms.json")
    assert event["recorded_at"].endswith("+00:00")


def test_all_allow_preserves_arms_and_accepts_out_dir(workspace, capsys):
    arms = [_arm("one", "rank(revision_unused)"), _arm("two", "rank(value_unused)")]
    output = workspace / "audit" / "gate"
    code, summary = _run(workspace, capsys, arms, "--out-dir", str(output), "--fail-on-skip")
    assert code == 0 and summary["allowed"] == 2 and summary["skipped"] == 0
    assert _load(output / "arms.allowed.json") == arms
    assert _load(output / "arms.skipped.json") == []
    assert "pnl_missing" in (output / "gate-report.md").read_text()


def test_all_skip_writes_empty_allowed_without_failing_by_default(workspace, capsys):
    arms = [_arm("blocked", "rank(loan_fresh)")]
    code, summary = _run(workspace, capsys, arms)
    assert code == 0
    assert (summary["allowed"], summary["skipped"], summary["prior_only"], summary["dedup_only"]) == (0, 1, 1, 0)
    assert _load(workspace / "gate" / "arms.allowed.json") == []
    assert _load(workspace / "gate" / "arms.skipped.json") == arms
    assert _events(workspace)[0]["hits"] == [{"label": "blocked", "reason": "prior_zero_promising"}]


def test_override_restores_arms_in_order_and_remains_auditable(workspace, capsys):
    arms = [_arm("first", "rank(loan_fresh)"), _arm("second", "rank(value_unused)")]
    assert _run(workspace, capsys, arms)[0] == 0
    why = "New coverage | rerun the paired control"
    code, summary = _run(workspace, capsys, arms, "--override", why, "--fail-on-skip")
    assert code == 0
    assert (summary["allowed"], summary["skipped"], summary["prior_only"], summary["override"]) == (2, 0, 1, why)
    assert _load(workspace / "gate" / "arms.allowed.json") == arms
    assert _load(workspace / "gate" / "arms.skipped.json") == []
    first, override = _events(workspace)
    assert first["override"] is None and override["override"] == why
    assert first["hits"] == override["hits"] and override["would_skip"] == 1
    report = (workspace / "gate" / "gate-report.md").read_text()
    assert "New coverage &#124; rerun the paired control" in report and "allow (override)" in report


def test_fail_on_skip_returns_two_after_publishing_and_logging(workspace, capsys):
    arms = [_arm("blocked", "rank(loan_fresh)")]
    code, summary = _run(workspace, capsys, arms, "--fail-on-skip")
    assert code == 2 and summary["skipped"] == 1
    assert _load(workspace / "gate" / "arms.skipped.json") == arms
    assert _events(workspace)[0]["skipped"] == 1


def test_blank_override_is_rejected_before_gating(workspace, capsys):
    with pytest.raises(SystemExit) as error:
        gate_arms.main([str(workspace / "arms.json"), "--override", " \t "])
    assert error.value.code == 2
    assert "override requires a nonempty reason" in capsys.readouterr().err
    assert not (workspace / "derived" / "gate-log.jsonl").exists()


def test_override_cannot_publish_allowed_arms_without_audit_log(workspace, capsys):
    (workspace / "derived" / "gate-log.jsonl").mkdir()
    batch = workspace / "arms.json"
    batch.write_text(json.dumps([_arm("blocked", "rank(loan_fresh)")]))
    with pytest.raises(SystemExit) as error:
        gate_arms.main([str(batch), "--override", "Fresh evidence"])
    assert error.value.code == 1
    assert "gate-log.jsonl" in capsys.readouterr().err
    assert not (workspace / "gate" / "arms.allowed.json").exists()
