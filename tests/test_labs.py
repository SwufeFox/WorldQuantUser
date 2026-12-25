"""Offline tests for Labs ticket validation, scoped warnings, and evidence summaries."""

import json
from argparse import Namespace

import pytest

import workspace_db
from research_app import labs, state_machine
from research_app.runtime import CliError


def _ticket(**changes):
    return {
        "trigger_rule": "distribution", "region": "usa", "universe": "top3000", "delay": 1,
        "fields": ["close"], "questions": ["What fraction of values change daily?"],
        "expected_metrics": ["median daily update rate"], "branches": ["rate < 0.1 -> use update indicators"],
        **changes,
    }


def _spec(expr="rank(close)", **changes):
    return {"name": "labs-test", "idea": "Test field behavior", "design": "explore",
            "arms": [{"label": "lead", "expression": expr}], **changes}


@pytest.mark.parametrize("payload", [[], _ticket(questions="not a list"), _ticket(fields=["close", 4]),
                                     _ticket(branches=[{"action": "missing condition"}]), _ticket(delay=True),
                                     _ticket(region="USA\nOTHER"), _ticket(dataset={})])
def test_invalid_inputs_are_structured_and_have_no_side_effect(tmp_path, payload):
    with pytest.raises(CliError) as exc:
        labs.open_ticket(payload, research_dir=tmp_path)
    assert exc.value.code == "INVALID_INPUT"
    assert not workspace_db.db_path(tmp_path).exists()


def test_proposals_warn_on_open_tickets_in_the_same_scope(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    ticket = labs.open_ticket(_ticket(), research_dir=tmp_path)
    assert engine.propose(_spec("rank(volume)"))["warnings"] == []
    assert engine.propose(_spec(settings={"region": "EUR", "universe": "TOP1200"}))["warnings"] == []
    proposed = engine.propose(_spec())
    assert proposed["state"] == "AUTO_PREFLIGHT"
    assert proposed["warnings"] == [{
        "code": "LABS_TICKET_OPEN", "ticket_id": ticket["ticket_id"], "scope": "USA/TOP3000/D1",
        "overlapping_fields": ["close"],
    }]
    assert engine.load_run_raw(proposed["run_id"])["warnings"] == proposed["warnings"]
    assert engine.inspect_run(proposed["run_id"])["warnings"] == proposed["warnings"]
    assert engine.inbox(limit=1)["open_labs_total"] == 1
    with pytest.raises(CliError):
        labs.resolve_ticket(ticket["ticket_id"], summary="Invalid numeric summary", metrics='{"rate": NaN}',
                            research_dir=tmp_path)
    assert labs.open_ticket_summary(tmp_path)["count"] == 1
    labs.resolve_ticket(ticket["ticket_id"], summary="Median rate was 0.03.", metrics={"median_rate": 0.03},
                        research_dir=tmp_path)
    assert engine.propose(_spec("ts_rank(close, 5)"))["warnings"] == []


def test_multiple_arms_and_repeated_proposals_warn_once_per_ticket_and_scope(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    ticket = labs.open_ticket(_ticket(fields=["close", "volume"]), research_dir=tmp_path)
    expected = [{"code": "LABS_TICKET_OPEN", "ticket_id": ticket["ticket_id"],
                 "scope": "USA/TOP3000/D1", "overlapping_fields": ["close", "volume"]}]

    for day_count in (5, 10):
        arms = [{"label": field, "expression": f"ts_rank({field}, {day_count})"}
                for field in ("close", "volume", "close + volume")]
        proposed = engine.propose(_spec(arms=arms))
        assert proposed["state"] == "AUTO_PREFLIGHT"
        assert proposed["warnings"] == expected


def test_python_fields_and_effective_delay_are_reported(tmp_path):
    ticket = labs.open_ticket(_ticket(), research_dir=tmp_path)
    source = 'from brain.alphas import alpha as declare\n@declare(data=["close"])\ndef factor(data, settings):\n    return data.close[-1]\n'
    arms = [{"expression": source, "lookback": 2, "settings": {"language": "python", "delay": None}}]
    warnings = labs.open_ticket_warnings_for_arms(arms, research_dir=tmp_path)
    assert warnings == [{"code": "LABS_TICKET_OPEN", "ticket_id": ticket["ticket_id"],
                         "scope": "USA/TOP3000/D1", "overlapping_fields": ["close"]}]


def test_linked_ticket_restores_exact_gate_and_other_references_cannot_resume_it(tmp_path):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "GATE_APPROVE_FULL"
    engine.save_run(doc)
    params = {"trigger": "distribution", "question": ["How often does close update?"],
              "expect": ["median update fraction"], "branch": ["low -> run an event study"]}
    paused = engine.act(run_id, "request-labs", params)
    assert paused["state"] == "GATE_LABS"
    assert paused["test_view_open"] is False
    assert paused["pre_labs_state"] == "GATE_APPROVE_FULL"
    unrelated = labs.open_ticket(_ticket(source_run_id=run_id, fields=["volume"]), research_dir=tmp_path)
    unrelated_result = labs.resolve_ticket(unrelated["ticket_id"], summary="Volume updates daily.", research_dir=tmp_path)
    assert "run_transition" not in unrelated_result
    with pytest.raises(CliError):
        engine.act(run_id, "resume-from-labs")
    result = labs.resolve_ticket(paused["labs_ticket_id"], summary="Update fraction 0.94.", research_dir=tmp_path)
    assert result["run_transition"] == {"run_id": run_id, "state": "GATE_APPROVE_FULL"}
    assert engine.inspect_run(run_id)["test_view_open"] is False
    with pytest.raises(CliError):
        labs.resolve_ticket(paused["labs_ticket_id"], summary="Attempt to overwrite.", research_dir=tmp_path)
    assert engine.load_run_raw(run_id)["labs_resolution"]["resolution"]["summary"] == "Update fraction 0.94."


def test_ticket_insert_rolls_back_when_gate_write_fails(tmp_path, monkeypatch):
    engine = state_machine.StateMachineEngine(tmp_path)
    run_id = engine.propose(_spec())["run_id"]
    doc = engine.load_run_raw(run_id)
    doc["state"] = "GATE_TRIAGE"
    engine.save_run(doc)

    def fail(*args, **kwargs):
        raise RuntimeError("gate write failed")

    monkeypatch.setattr(workspace_db, "_write_run", fail)
    with pytest.raises(RuntimeError, match="gate write failed"):
        engine.act(run_id, "request-labs", {"question": ["What is the cadence?"], "expect": ["update rate"],
                                          "branch": ["slow -> inspect events"]})
    assert engine.load_run_raw(run_id)["state"] == "GATE_TRIAGE"
    assert labs.open_ticket_summary(tmp_path)["count"] == 0


def test_suggestions_require_recurring_train_or_check_evidence(tmp_path):
    entries = []
    for idx in range(4):
        for field in ("close", "volume", "open", "low"):
            entry = {
                "status": "COMPLETE", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1},
                "expression": f"ts_rank({field}, {idx + 2})", "fields": [field],
                "metrics": {"turnover": 0.91},
                "out_of_sample": {"train": {"turnover": 0.9 if field == "close" and idx < 2 else 0.4},
                                  "test": {"turnover": 0.94}},
            }
            if field == "open" and idx < 2:
                entry["checks"] = [{"name": "LOW_SUB_UNIVERSE_SHARPE", "result": "FAIL"}]
            if field == "low":
                entry.update(execution_outcome="failed", checks={"CONCENTRATED_WEIGHT": "FAIL"})
            entries.append(entry)
    entries += [dict(entries[0], alpha_id="replay")]
    suggestions = labs.suggest_delegations(tmp_path, entries=entries)
    assert [(item["field"], item["attempts"], item["anomalies"]) for item in suggestions] == [
        ("close", 4, ["high_turnover(2)"]), ("open", 4, ["low_sub_universe(2)"]),
    ]


def test_labs_suggest_reports_skipped_fields_and_reasons(tmp_path, monkeypatch):
    fields = ["close", "returns", "industry", "subindustry", "custom_group", "anl4_revision", "mdl_returns"]
    entries = [dict(status="COMPLETE", fields=fields,
                    settings={"region": "USA", "universe": "TOP3000", "delay": 1, "decay": i},
                    expression="group_rank(group_rank(close + returns + anl4_revision + mdl_returns, industry), custom_group)",
                    out_of_sample={"train": {"turnover": 0.9}}) for i in range(3)]
    monkeypatch.setattr(labs.alpha_registry, "load_entries", lambda path: entries)
    args = Namespace(research_dir=tmp_path, region="USA", field=None, min_attempts=3, limit=10)
    data = labs.cmd_labs_suggest(args, None)
    assert {item["field"] for item in data["suggestions"]} == {"anl4_revision", "mdl_returns"}
    reasons = {item["field"]: item["reasons"] for item in data["skipped"]}
    assert "基础价量字段" in reasons["close"] == reasons["returns"]
    assert "分组或中性化字段" in reasons["subindustry"] == reasons["industry"] == reasons["custom_group"]
    assert "默认跳过 5 个" in data["notice"]["message"]
    assert "research_cli.py labs suggest --field close" in data["notice"]["hint"]
    args.field = "close"
    assert labs.cmd_labs_suggest(args, None)["suggestions"][0]["field"] == "close"


def test_snippet_emits_json_aggregates_for_sparse_matrices(tmp_path, capsys):
    pd = pytest.importorskip("pandas")
    ticket = labs.open_ticket(_ticket(fields=["close", "volume"]), research_dir=tmp_path)
    matrices = {"close": pd.DataFrame([[1, 2], [1, 3]], index=[1, 2]),
                "volume": pd.DataFrame([[float("inf"), 2], [None, 3]], index=[2, 3])}
    exec(ticket["notebook_snippet"], {"load_is_matrix": matrices.__getitem__})
    summary = json.loads(capsys.readouterr().out)
    assert summary["fields"]["close"]["daily_update_rate"] == 0.5
    assert summary["fields"]["volume"]["mean_coverage"] == 0.5
    assert summary["pairwise_rank_corr"] == {}


def test_suggest_delegations_reads_the_workspace_registry(tmp_path):
    """`labs suggest` used to crash on a missing alpha_registry constant."""
    from research_app import labs

    (tmp_path / "alpha-registry.jsonl").write_text("", encoding="utf-8")
    assert labs.suggest_delegations(str(tmp_path)) == []


def test_suggest_delegations_skips_entries_with_conflicting_settings():
    """One legacy entry with both spellings must not abort the whole report."""
    from research_app import labs

    conflicting = {"expression": "rank(close)", "status": "COMPLETE",
                   "settings": {"nanHandling": "ON", "nan_handling": "OFF",
                                "region": "HKG", "universe": "TOP500", "delay": 1}}
    assert labs.suggest_delegations("/nonexistent", entries=[conflicting]) == []


def test_find_open_blocking_tickets_batch_case_insensitive_and_tie_breaking(tmp_path):
    """Batched lookup matches case-insensitively and breaks ties by created_at ASC, ticket_id ASC."""
    def insert(ticket_id, *, created_at, region="USA", universe="TOP3000", delay=1, fields=("Close",), status="OPEN"):
        workspace_db.insert_labs_ticket(
            {
                "ticket_id": ticket_id,
                "status": status,
                "trigger_rule": "distribution",
                "region": region,
                "universe": universe,
                "delay": delay,
                "fields": list(fields),
                "questions": ["q"],
                "expected_metrics": ["m"],
                "branches": ["b"],
                "notebook_snippet": "",
                "created_at": created_at,
                "updated_at": created_at,
            },
            research_dir=tmp_path,
        )

    # Later timestamp should lose to earlier timestamp, and tied timestamps break on ticket_id ASC.
    insert("labs-200", created_at="2026-01-02T00:00:00Z", fields=["CLOSE"])
    insert("labs-102", created_at="2026-01-01T00:00:00Z", fields=["Close"])
    insert("labs-101", created_at="2026-01-01T00:00:00Z", fields=["close"])
    # Resolved ticket with an even earlier timestamp must be ignored.
    insert("labs-000", created_at="2025-12-31T00:00:00Z", fields=["close"], status="RESOLVED")
    # Different scope should remain isolated.
    insert("labs-eur", created_at="2026-01-01T00:00:00Z", region="EUR", universe="TOP1200", delay=1, fields=["Volume"])

    targets = [
        ("usa", "top3000", 1, "cLoSe"),
        ("EUR", "top1200", 1, "volume"),
        ("USA", "TOP3000", 1, "volume"),
        ("USA", "TOP3000", 0, "close"),
    ]
    batch = workspace_db.find_open_blocking_tickets_batch(targets, research_dir=tmp_path)
    assert batch == {
        ("USA", "TOP3000", 1, "close"): "labs-101",
        ("EUR", "TOP1200", 1, "volume"): "labs-eur",
    }

    # Verify exact parity with single-target find_open_blocking_tickets(..., limit=1).
    for region, universe, delay, field in targets:
        single = workspace_db.find_open_blocking_tickets(region, universe, delay, [field], limit=1, research_dir=tmp_path)
        expected_id = single[0]["ticket_id"] if single else None
        key = (region.upper(), universe.upper(), int(delay), field.casefold())
        assert batch.get(key) == expected_id


def test_find_open_blocking_tickets_batch_empty_targets_and_missing_db(tmp_path, monkeypatch):
    """Empty targets skip SQLite entirely, and missing/empty databases return an empty mapping."""
    connect_calls = 0
    real_connect = workspace_db.connect

    def tracked_connect(*args, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(workspace_db, "connect", tracked_connect)

    # Empty targets and empty complete_delegations should not even touch connect().
    assert workspace_db.find_open_blocking_tickets_batch([], research_dir=tmp_path) == {}
    assert labs.complete_delegations(tmp_path, [], limit=10) == []
    assert connect_calls == 0
    assert not workspace_db.db_path(tmp_path).exists()

    # Non-empty targets against a missing workspace.db return empty without creating the DB.
    result = labs.complete_delegations(
        tmp_path,
        [(("USA", "TOP3000", 1), "close", 4, ["high_turnover(2)"])],
        limit=10,
    )
    assert connect_calls == 1
    assert not workspace_db.db_path(tmp_path).exists()
    assert result == [{
        "field": "close",
        "scope": "USA/TOP3000/D1",
        "attempts": 4,
        "anomalies": ["high_turnover(2)"],
        "recommended_trigger": "anomaly",
        "has_open_ticket": False,
        "open_ticket_id": None,
    }]

    # Empty labs_tickets table in an initialized DB also returns empty mapping.
    with real_connect(tmp_path, create=True):
        pass
    assert workspace_db.find_open_blocking_tickets_batch([("USA", "TOP3000", 1, "close")], research_dir=tmp_path) == {}


def test_complete_delegations_batches_open_ticket_lookup_into_one_connection_and_query(tmp_path, monkeypatch):
    """complete_delegations must open SQLite once and execute one query across all bounded suggestions."""
    t_close = labs.open_ticket(_ticket(fields=["Close"]), research_dir=tmp_path)
    t_volume = labs.open_ticket(_ticket(region="EUR", universe="TOP1200", fields=["volume"]), research_dir=tmp_path)

    facts = [
        (("USA", "TOP3000", 1), "close", 5, ["high_turnover(3)", "low_sub_universe(2)"]),
        (("EUR", "TOP1200", 1), "VOLUME", 4, ["high_turnover(2)"]),
        (("USA", "TOP3000", 1), "open", 6, ["high_turnover(2)"]),
        (("USA", "TOP3000", 1), "high", 3, ["high_turnover(2)"]),
    ]

    connect_calls = 0
    query_count = 0
    real_connect = workspace_db.connect

    class _CountingConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, *args, **kwargs):
            nonlocal query_count
            query_count += 1
            return self._inner.execute(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    from contextlib import contextmanager

    @contextmanager
    def tracked_connect(*args, **kwargs):
        nonlocal connect_calls
        connect_calls += 1
        with real_connect(*args, **kwargs) as conn:
            yield None if conn is None else _CountingConn(conn)

    monkeypatch.setattr(workspace_db, "connect", tracked_connect)

    completed = labs.complete_delegations(tmp_path, facts, limit=10)
    assert connect_calls == 1
    assert query_count == 1
    assert all("_scope" not in item for item in completed)
    assert [(item["field"], item["scope"], item["has_open_ticket"], item["open_ticket_id"]) for item in completed] == [
        ("close", "USA/TOP3000/D1", True, t_close["ticket_id"]),
        ("open", "USA/TOP3000/D1", False, None),
        ("VOLUME", "EUR/TOP1200/D1", True, t_volume["ticket_id"]),
        ("high", "USA/TOP3000/D1", False, None),
    ]


def test_cmd_labs_suggest_uses_indexed_sqlite_without_fallback_or_ast_reparse(tmp_path, monkeypatch):
    """Warm indexed `cmd_labs_suggest` must serve both default and --field queries from SQLite."""
    from collections import defaultdict
    import alpha_registry

    reg_path = tmp_path / "alpha-registry.jsonl"
    # 3 entries with standard groups, base price/volume, custom group-only, and active field.
    for idx in range(3):
        alpha_registry.record_entry({
            "key": f"G{idx}",
            "alpha_id": f"G{idx}",
            "status": "COMPLETE",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": idx},
            "expression": (
                "group_rank(group_rank(close + returns + anl4_revision, industry), custom_group)"
            ),
            "out_of_sample": {"train": {"turnover": 0.9}},
        }, str(reg_path))
    # Mixed custom field: group-only in 2 entries, non-group in 3 entries (only non-group should count).
    for idx in range(2):
        alpha_registry.record_entry({
            "key": f"MG{idx}",
            "alpha_id": f"MG{idx}",
            "status": "COMPLETE",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": idx},
            "expression": f"group_rank(ts_rank(anl4_revision, {idx + 3}), mixed_group)",
            "out_of_sample": {"train": {"turnover": 0.9}},
        }, str(reg_path))
    for idx in range(3):
        alpha_registry.record_entry({
            "key": f"MN{idx}",
            "alpha_id": f"MN{idx}",
            "status": "COMPLETE",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": idx},
            "expression": f"ts_rank(mixed_group, {idx + 5})",
            "out_of_sample": {"train": {"turnover": 0.9}},
            "checks": {"CONCENTRATED_WEIGHT": {"result": "FAIL"}},
        }, str(reg_path))

    # Build the warm SQLite index once.
    raw_entries = alpha_registry.load_entries(reg_path)
    expected_skipped = defaultdict(set)
    expected_default = labs.suggest_delegations(tmp_path, region="USA", entries=raw_entries, skipped=expected_skipped)
    expected_close = labs.suggest_delegations(tmp_path, region="USA", field="close", entries=raw_entries)
    expected_custom = labs.suggest_delegations(tmp_path, region="USA", field="CUSTOM_GROUP", entries=raw_entries)
    labs.suggest_delegations(tmp_path, region="USA")

    def fail_fallback(*args, **kwargs):
        raise AssertionError("warm indexed labs suggest must not fall back to _load_delegation_entries")

    def fail_ast(*args, **kwargs):
        raise AssertionError("warm indexed labs suggest must not re-parse FASTEXPR AST")

    monkeypatch.setattr(labs, "_load_delegation_entries", fail_fallback)
    monkeypatch.setattr(labs.fastexpr_ast, "parse_program", fail_ast)

    default_args = Namespace(research_dir=tmp_path, region="USA", field=None, min_attempts=3, limit=20)
    default_data = labs.cmd_labs_suggest(default_args, None)
    assert default_data["suggestions"] == expected_default
    assert default_data["skipped"] == [
        {"field": f, "reasons": sorted(r)} for f, r in sorted(expected_skipped.items())
    ]
    assert default_data["notice"]["code"] == "LABS_FIELDS_SKIPPED"
    # mixed_group is both reported in skipped and counted using only its 3 non-group observations.
    mixed_item = next(item for item in default_data["suggestions"] if item["field"] == "mixed_group")
    assert mixed_item["attempts"] == 3
    assert {"field": "mixed_group", "reasons": ["分组或中性化字段"]} in default_data["skipped"]

    # --field override passes skipped=None and returns empty skipped list without notice.
    seen_skipped_args = []
    real_suggest = labs.suggest_delegations

    def spy_suggest(*args, **kwargs):
        seen_skipped_args.append(kwargs.get("skipped"))
        return real_suggest(*args, **kwargs)

    monkeypatch.setattr(labs, "suggest_delegations", spy_suggest)
    close_args = Namespace(research_dir=tmp_path, region="USA", field="close", min_attempts=3, limit=20)
    close_data = labs.cmd_labs_suggest(close_args, None)
    assert seen_skipped_args == [None]
    assert close_data["suggestions"] == expected_close
    assert close_data["skipped"] == []
    assert "notice" not in close_data

    custom_args = Namespace(research_dir=tmp_path, region="USA", field="CUSTOM_GROUP", min_attempts=3, limit=20)
    custom_data = labs.cmd_labs_suggest(custom_args, None)
    assert custom_data["suggestions"] == expected_custom
    assert custom_data["skipped"] == []
    assert "notice" not in custom_data


def test_suggest_delegations_sqlite_error_falls_back_cleanly(tmp_path, monkeypatch):
    """If SQLite fails mid-query, suggest_delegations falls back without mutating skipped twice."""
    from collections import defaultdict
    import sqlite3
    import alpha_registry

    reg_path = tmp_path / "alpha-registry.jsonl"
    for idx in range(3):
        alpha_registry.record_entry({
            "key": f"F{idx}",
            "alpha_id": f"F{idx}",
            "status": "COMPLETE",
            "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": idx},
            "expression": "group_rank(close + anl4_x, custom_grp)",
            "out_of_sample": {"train": {"turnover": 0.9}},
        }, str(reg_path))

    raw_entries = alpha_registry.load_entries(reg_path)
    expected_skipped = defaultdict(set)
    expected = labs.suggest_delegations(tmp_path, region="USA", entries=raw_entries, skipped=expected_skipped)

    def broken_indexed_registry(*args, **kwargs):
        raise sqlite3.OperationalError("simulated db error")

    monkeypatch.setattr(labs.alpha_registry, "indexed_registry", broken_indexed_registry)
    actual_skipped = defaultdict(set)
    actual = labs.suggest_delegations(tmp_path, region="USA", skipped=actual_skipped)
    assert actual == expected
    assert dict(actual_skipped) == dict(expected_skipped)

