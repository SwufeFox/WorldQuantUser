import multiprocessing
from pathlib import Path

import pytest

import simulation_slots as slots


ACCOUNT = {"fingerprint": "quick-test"}
URL = "https://api.worldquantbrain.com/simulations/first"
# Allow Windows spawn and SQLite initialization before the child signals readiness.
CHILD_READY_SECONDS = 30


def _seed_quick_slot(slot_id, job_key, *, state="accepted", progress_url=None,
                     quick_owner=None, quick_limit=1, created_at=None, account=ACCOUNT):
    fingerprint = account["fingerprint"]
    path, lock = slots._paths(fingerprint)
    with slots.cache_store.file_lock(lock):
        journal = slots._load(path, fingerprint)
        entry = {
            "state": state,
            "created_at": slots.time.time() if created_at is None else created_at,
            "quick_job_key": job_key,
            "quick_limit": quick_limit,
            "quick_owner": quick_owner,
        }
        if progress_url is not None:
            entry["progress_url"] = progress_url
        journal["reservations"][slot_id] = entry
        slots._save(journal)
        return {"id": slot_id, **entry}


def _load_journal(account=ACCOUNT):
    fingerprint = account["fingerprint"]
    path, _ = slots._paths(fingerprint)
    return slots._load(path, fingerprint)


def _hold_slot(ready, release, location, prepare=False):
    state = "quick_preparing" if prepare else ("accepted" if location else "submitting")
    _seed_quick_slot(
        "first-slot",
        "first",
        state=state,
        progress_url=location,
        quick_owner=slots._quick_owner(),
        quick_limit=1,
    )
    ready.set()
    release.wait(2 * CHILD_READY_SECONDS)


@pytest.mark.parametrize("location", [URL, None])
def test_cross_process_capacity_and_recovery_after_holder_exits(tmp_path, monkeypatch, location):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    process = context.Process(target=_hold_slot, args=(ready, release, location))
    process.start()
    try:
        assert ready.wait(CHILD_READY_SECONDS)
        assert slots.quick_orphans(ACCOUNT) == []
        assert slots.prepare_submission(ACCOUNT, 2, lambda _identity: None)[0] is None
        assert slots.snapshot(ACCOUNT, 2)["available"] == 0
    finally:
        release.set()
        process.join(5)
        if process.is_alive():
            process.terminate()
            process.join(5)
    assert process.exitcode == 0
    assert slots.prepare_submission(ACCOUNT, 1, lambda _identity: None)[0] is None
    if not location:
        assert slots.quick_orphans(ACCOUNT) == []
        assert slots.snapshot(ACCOUNT, 1)["active"] == 1
        return
    orphan, = slots.quick_orphans(ACCOUNT)
    assert orphan["job_key"] == "first"
    assert orphan["progress_url"] == URL
    assert slots.quick_update(ACCOUNT, orphan["id"], "terminal", retain=True,
                              terminal_result={"status": "COMPLETE", "alpha_id": "SomeAlpha",
                                               "ignored_metadata": 0})
    replacement, _ = slots.prepare_submission(ACCOUNT, 1, lambda _identity: None)
    assert replacement is not None
    receipt = _load_journal()["quick_resolved"][orphan["id"]]
    assert receipt["progress_url"] == URL
    assert receipt["terminal_result"] == {"status": "COMPLETE", "alpha_id": "SomeAlpha"}
    assert slots.quick_update(ACCOUNT, orphan["id"], "terminal")
    assert orphan["id"] not in _load_journal().get("quick_resolved", {})
    assert slots.snapshot(ACCOUNT, 1)["active"] == 1


def test_parking_preserves_shared_occupancy_and_location(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    job = _seed_quick_slot("park-slot", "first", state="accepted", progress_url=URL,
                           quick_owner=slots._quick_owner(), quick_limit=1)
    assert slots.quick_orphans(ACCOUNT) == []
    assert slots.quick_update(ACCOUNT, job["id"], "parked")
    assert slots.prepare_submission(ACCOUNT, 1, lambda _identity: None)[0] is None
    orphan, = slots.quick_orphans(ACCOUNT)
    assert orphan["progress_url"] == URL
    assert slots.quick_orphans(ACCOUNT, exclude_job="first") == []


def test_killed_preparation_frees_slot_before_any_post(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    process = context.Process(target=_hold_slot, args=(ready, release, None, True))
    process.start()
    try:
        assert ready.wait(CHILD_READY_SECONDS)
        assert slots.prepare_submission(ACCOUNT, 1, lambda _identity: None)[0] is None
    finally:
        process.kill()
        process.join(5)
    replacement, state = slots.prepare_submission(ACCOUNT, 1, lambda _identity: None)
    assert replacement is not None
    assert state["active"] == 1
    assert "first-slot" not in _load_journal()["reservations"]

    prep = _seed_quick_slot("prep-slot", "another", state="quick_preparing",
                            quick_owner=slots._quick_owner(), quick_limit=2)
    assert slots.quick_update(ACCOUNT, prep["id"], "submitting")
    assert not slots.quick_update(ACCOUNT, prep["id"], "submitting")


def test_submission_backoff_keeps_the_latest_retry_time_in_the_same_scope(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(workspace))
    monkeypatch.setattr(slots.time, "time", lambda: 100)
    assert slots.defer_submission(ACCOUNT, 30) == 130
    assert slots.defer_submission(ACCOUNT, 5) == 130
    assert slots.submission_retry_at(ACCOUNT) == 130
    assert slots.submission_retry_at({"fingerprint": "another"}) is None

    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path / "another-workspace"))
    assert slots.submission_retry_at(ACCOUNT) is None
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(workspace))
    monkeypatch.setattr(slots.time, "time", lambda: 130)
    assert slots.submission_retry_at(ACCOUNT) is None


def test_admission_evidence_counts_only_distinct_durable_ordinary_acceptances(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    path = Path(slots._paths(ACCOUNT["fingerprint"])[0])
    accepted = {"state": "accepted", "progress_url": URL}
    slots.cache_store.write_json_atomic(path, {
        "version": 1, "account_fingerprint": ACCOUNT["fingerprint"],
        "reservations": {
            "ordinary": accepted,
            "alias": {**accepted, "progress_url": URL.replace(".com/", ".com:443/")},
            "legacy_quick": {**accepted, "quick_job_key": "legacy"},
            "preparing": {**accepted, "state": "preparing"},
            "unknown": {**accepted, "state": "unknown"},
            "invalid": {**accepted, "progress_url": "https://example.invalid/simulations/first"},
            "without_location": {"state": "accepted"},
        },
    })
    before = path.read_bytes()
    assert slots.confirmed_accepted_count(ACCOUNT) == 1
    assert slots.confirmed_accepted_count({"fingerprint": "another"}) == 0
    assert slots.confirmed_accepted_count({}) is None
    assert path.read_bytes() == before
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path / "another-workspace"))
    assert slots.confirmed_accepted_count(ACCOUNT) == 0
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    path.write_text("unreadable", encoding="utf-8")
    assert slots.confirmed_accepted_count(ACCOUNT) is None


@pytest.mark.parametrize("owner", [{"pid": 999999, "start": "0"}, None], ids=["exited", "parked"])
def test_inactive_quick_owner_does_not_cap_the_workspace(tmp_path, monkeypatch, owner):
    import json
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    account = {"fingerprint": "dead-owner-test"}
    path, _lock = slots._paths(slots._fingerprint(account))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    journal = {
        "version": 1,
        "account_fingerprint": slots._fingerprint(account),
        "reservations": {
            "stale": {"state": "accepted", "quick_limit": 1, "quick_owner": owner},
        },
    }
    Path(path).write_text(json.dumps(journal))
    identity, state = slots.prepare_submission(account, 4, lambda _identity: None)
    assert identity is not None
    assert state["active"] == 2


def test_reconcile_releases_only_observed_terminal_orphans(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    first = _seed_quick_slot("done-slot", "done", progress_url="https://api.worldquantbrain.com/simulations/done", quick_limit=4)
    second = _seed_quick_slot("gone-slot", "gone", progress_url="https://api.worldquantbrain.com/simulations/gone", quick_limit=4)
    third = _seed_quick_slot("healthy-slot", "healthy", progress_url="https://api.worldquantbrain.com/simulations/live", quick_limit=4)

    statuses = {"https://api.worldquantbrain.com/simulations/done":
                    {"status": "COMPLETE", "alpha": "ALPHA1"},
                "https://api.worldquantbrain.com/simulations/gone": "NOT_FOUND",
                "https://api.worldquantbrain.com/simulations/live": "RUNNING"}
    result = slots.reconcile_orphans(ACCOUNT, statuses.get)
    released = {item["id"] for item in result["released"]}
    assert {item["alpha"] for item in result["released"] if item["alpha"]} == {"ALPHA1"}
    assert released == {first["id"]}
    assert {item["id"] for item in result["kept"]} == {second["id"], third["id"]}
    assert slots.snapshot(ACCOUNT, 10)["active"] == 2
    restored = _load_journal()["quick_resolved"][first["id"]]
    assert restored["terminal_result"] == {"status": "COMPLETE", "alpha_id": "ALPHA1"}


def test_reconcile_keeps_unreadable_even_past_max_age(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    _seed_quick_slot("old-slot", "old", progress_url="https://api.worldquantbrain.com/simulations/old", quick_limit=1)
    young = slots.reconcile_orphans(ACCOUNT, lambda url: None, max_age_min=45)
    assert young["released"] == []
    aged = slots.reconcile_orphans(ACCOUNT, lambda url: None, max_age_min=0, now=10**12)
    assert aged["released"] == []
    assert aged["kept"][0]["overdue"] is True
    assert slots.snapshot(ACCOUNT, 1)["active"] == 1


def test_reconcile_keeps_ancient_reservation_when_platform_is_running(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_RESEARCH_DIR", str(tmp_path))
    _seed_quick_slot("ancient-slot", "ancient", progress_url="https://api.worldquantbrain.com/simulations/ancient", quick_limit=1)
    result = slots.reconcile_orphans(ACCOUNT, lambda url: "RUNNING",
                                     hard_max_age_min=360, now=10**12)
    assert result["released"] == []
    assert result["kept"][0]["status"] == "RUNNING"
    assert slots.snapshot(ACCOUNT, 1)["active"] == 1


def _sleep_briefly(ready, release):
    ready.set()
    release.wait(10)


def test_quick_owner_liveness_checks_start_token_and_invalid_pids():
    owner = slots._quick_owner()
    assert isinstance(owner["pid"], int) and owner["pid"] > 0
    assert slots._quick_owner_is_live(owner) is True
    if owner["start"] is not None:
        assert slots._quick_owner_is_live({"pid": owner["pid"], "start": "mismatched-start"}) is False
    for bad_owner in (
        None,
        {},
        {"pid": 0},
        {"pid": -5},
        {"pid": True},
        {"pid": 99_999_999, "start": None},
        {"pid": 1 << 40, "start": None},
    ):
        assert slots._quick_owner_is_live(bad_owner) is False

    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    child = context.Process(target=_sleep_briefly, args=(ready, release))
    child.start()
    try:
        assert ready.wait(CHILD_READY_SECONDS)
        state, child_start = slots._process_stat(child.pid)
        child_owner = {"pid": child.pid, "start": child_start}
        assert slots._quick_owner_is_live(child_owner) is True
    finally:
        child.kill()
        child.join(5)
    # Even while `child` still holds its OS process handle in this scope, a
    # terminated worker must immediately report as not live.
    assert slots._quick_owner_is_live(child_owner) is False
