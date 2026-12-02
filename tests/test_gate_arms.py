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
    log = workspace / "derived" / "gate-log.jsonl"
    previous, inode = log.read_bytes(), log.stat().st_ino
    why = "New coverage | rerun the paired control"
    code, summary = _run(workspace, capsys, arms, "--override", why, "--fail-on-skip")
    assert code == 0
    assert (summary["allowed"], summary["skipped"], summary["prior_only"], summary["override"]) == (2, 0, 1, why)
    assert _load(workspace / "gate" / "arms.allowed.json") == arms
    assert _load(workspace / "gate" / "arms.skipped.json") == []
    first, override = _events(workspace)
    assert log.read_bytes().startswith(previous) and log.stat().st_ino != inode
    assert first["override"] is None and override["override"] == why
    assert first["hits"] == override["hits"] and override["would_skip"] == 1
    report = (workspace / "gate" / "gate-report.md").read_text()
    assert "New coverage &#124; rerun the paired control" in report and "allow (override)" in report


def test_fail_on_skip_returns_two_after_publishing_and_logging(workspace, capsys):
    arms = [_arm("blocked", "rank(loan_fresh)")]
    code, summary = _run(workspace, capsys, arms, "--fail-on-skip")
    assert code == 8 and summary["skipped"] == 1
    assert _load(workspace / "gate" / "arms.skipped.json") == arms
    assert _events(workspace)[0]["skipped"] == 1


def test_blank_override_is_rejected_before_gating(workspace, capsys):
    assert gate_arms.main([str(workspace / "arms.json"), "--override", " \t "]) == 2
    stream = capsys.readouterr()
    assert json.loads(stream.out)["error"]["code"] == "USAGE"
    assert "override requires a nonempty reason" in stream.err
    assert not (workspace / "derived" / "gate-log.jsonl").exists()


def test_override_cannot_publish_allowed_arms_without_audit_log(workspace, capsys):
    (workspace / "derived" / "gate-log.jsonl").mkdir()
    batch = workspace / "arms.json"
    batch.write_text(json.dumps([_arm("blocked", "rank(loan_fresh)")]))
    assert gate_arms.main([str(batch), "--override", "Fresh evidence"]) == 4
    stream = capsys.readouterr()
    assert json.loads(stream.out)["error"]["code"] == "SERVICE_ERROR"
    assert "gate-log.jsonl" in stream.err
    assert not (workspace / "gate" / "arms.allowed.json").exists()


def test_probe_batch_filters_arm_order_and_keeps_other_members_byte_exact(workspace, capsys):
    batch = workspace / "archive.json"
    before = '{\r\n  "format" : "probe-batch", "version":2, "spec": "old/raw.json", "arms" : '
    between = ',\r\n "routes" : [{"lane" : "RAW"}],  "recording_policy": {"enabled" : false}, "arm_order" : '
    after = ',\r\n "idea": "\\u4fdd\\u7559", "design": {"mode" : "explore"},"cost_bps" : 1.500}\r\n'
    arms = [_arm("keep1", "rank(fresh_one)"), _arm("blocked", "rank(loan_fresh)"),
            _arm("keep2", "rank(fresh_two)")]
    arms[0]["expression"] = arms[0].pop("expr")
    arms[0].update(ops=1, arm_index=0, role=None)
    order = ["keep2", "blocked", "keep1"]
    batch.write_bytes((before + json.dumps(arms) + between + json.dumps(order) + after).encode())
    dispatch = workspace / "dispatch.json"
    assert gate_arms.main([str(batch), "--fail-on-skip", "--dispatch-spec", str(dispatch)]) == 8
    result = json.loads(capsys.readouterr().out)
    assert (result["arms"], result["skipped"]) == (3, 1)
    for name, want, expected_order in (("allowed", [arms[0], arms[2]], ["keep2", "keep1"]),
                                       ("skipped", [arms[1]], ["blocked"])):
        output = (workspace / "gate" / f"arms.{name}.json").read_bytes().decode()
        assert output.startswith(before) and between in output and output.endswith(after)
        loaded = json.loads(output)
        assert loaded["arms"] == want and loaded["arm_order"] == expected_order
    proposal = _load(dispatch)
    assert proposal["design"] == "explore" and proposal["idea"] == "保留"
    assert proposal["arms"][0] == {key: val for key, val in arms[0].items() if key not in {"arm_index", "ops", "role"}}
    assert [arm["label"] for arm in proposal["arms"]] == ["keep1", "keep2"]


def test_array_accepts_both_expression_keys_without_rewriting_arms(workspace, capsys):
    arms = [_arm("first", "rank(loan_fresh)"), _arm("second", "rank(loan_another)")]
    arms[1]["expression"] = arms[1].pop("expr")
    code, summary = _run(workspace, capsys, arms)
    assert code == 0 and summary["prior_only"] == 2
    assert _load(workspace / "gate" / "arms.skipped.json") == arms


def test_spec_uses_inherited_settings_but_keeps_original_input_shape(workspace, capsys, monkeypatch):
    def check(arms, _root):
        assert arms == [{"label": "fresh", "expr": "rank(value_unused)",
                         "settings": {"region": "USA", "delay": 1, "testPeriod": "P1Y"}}]
        return {"arms": [{"label": "fresh", "decision": "allow", "reason": "no_prior_hit",
                          "prior": {"hit": False}, "dedup": {"state": "pnl_missing"}}]}

    monkeypatch.setattr(prior_gate, "check_batch", check)
    spec = {"name": "original-name", "design": "explore", "settings": {"region": "USA", "delay": 1,
                                                                          "test_period": "P0Y"},
            "arms": [{"label": "fresh", "expression": "rank(value_unused)", "settings": {"testPeriod": "P1Y"}}]}
    code, summary = _run(workspace, capsys, spec)
    assert code == 0 and summary["batch"] == "original-name"
    assert (workspace / "gate" / "arms.allowed.json").read_bytes() == (workspace / "arms.json").read_bytes()
    assert _load(workspace / "gate" / "arms.skipped.json") == {**spec, "arms": []}


def test_external_input_outputs_default_to_workspace_and_escape_is_rejected(workspace, tmp_path_factory, capsys):
    outside = tmp_path_factory.mktemp("outside")
    batch = outside / "batch.json"
    batch.write_text("[]")
    assert gate_arms.main([str(batch), "--out-dir", str(outside)]) == 2
    stream = capsys.readouterr()
    assert json.loads(stream.out)["error"]["code"] == "INVALID_INPUT"
    assert "output path must be under" in stream.err
    assert gate_arms.main([str(batch)]) == 0
    assert json.loads(capsys.readouterr().out)["allowed"] == 0
    assert (workspace / "derived" / "gate" / "batch" / "arms.allowed.json").is_file()
    assert not (outside / "gate").exists()
