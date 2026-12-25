"""Unit tests for native language=PYTHON support in research_app.fast_wave."""

import json

from research_app import fast_wave


PY_ALPHA = """from brain.alphas import alpha
import numpy as np

@alpha(data=["close"], store=[])
def simple_py(data, store):
    return np.zeros(data.close.shape[1], dtype=np.float32)
"""


def test_python_wave_arm_strips_fastexpr_settings_and_packs_single_sim(tmp_path):
    py_path = tmp_path / "demo.py"
    py_path.write_text(PY_ALPHA, encoding="utf-8")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "arms": [
            {
                "label": "py_arm_1",
                "source_file": str(py_path),
                "settings": {
                    "language": "python",
                    "lookback": 63,
                    "region": "EUR",
                    "universe": "TOP2500",
                    "neutralization": "CROWDING",
                    "decay": 6,
                },
            },
            {
                "label": "py_arm_2",
                "expression": PY_ALPHA,
                "settings": {
                    "language": "PYTHON",
                    "lookback": 21,
                    "region": "EUR",
                    "universe": "TOP2500",
                    "neutralization": "CROWDING",
                    "decay": 4,
                },
            },
        ]
    }), encoding="utf-8")

    arms = fast_wave.load_wave_spec(spec_path)
    assert len(arms) == 2
    for arm in arms:
        st = arm["payload"]["settings"]
        assert st["language"] == "PYTHON"
        assert "unitHandling" not in st
        assert "nanHandling" not in st
        assert "lookback" in st

    plan = fast_wave.preflight_and_pack(arms, chunk_size=10, research_dir=tmp_path)
    assert plan["lint_rejected"] == []
    assert plan["scheduled_arms"] == 2
    assert len(plan["batches"]) == 2
    assert all(b["tier"] == "py" and len(b["arms"]) == 1 for b in plan["batches"])


def test_wave_spec_relative_source_file_shared_settings_and_lookback_dedup(tmp_path):
    """Relative source_file resolves against spec_dir, top-level settings merge, and lookback is in dedup key."""
    import pytest
    from research_app.runtime import CliError

    spec_dir = tmp_path / "specs"
    spec_dir.mkdir()
    (spec_dir / "alpha.py").write_text(PY_ALPHA, encoding="utf-8")
    spec_path = spec_dir / "wave.json"
    spec_path.write_text(json.dumps({
        "settings": {
            "language": "PYTHON",
            "region": "EUR",
            "universe": "TOP2500",
            "neutralization": "CROWDING",
            "decay": 6,
        },
        "arms": [
            {"label": "lb_63", "source_file": "alpha.py", "settings": {"lookback": 63}},
            {"label": "lb_126", "source_file": "alpha.py", "settings": {"lookback": 126}},
        ],
    }), encoding="utf-8")

    arms = fast_wave.load_wave_spec(spec_path)
    assert len(arms) == 2
    assert fast_wave.arm_dedup_key(arms[0]) != fast_wave.arm_dedup_key(arms[1])

    # Pre-seed ledger with lookback=63 only: lb_63 is skipped, lb_126 stays scheduled.
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({
        "reg": "EUR", "univ": "TOP2500", "neu": "CROWDING", "dec": 6, "trunc": 0.08,
        "lang": "PYTHON", "lookback": 63, "delay": 1, "mode": "FULL",
        "expr": arms[0]["expression"],
    }) + "\n", encoding="utf-8")
    done_keys = fast_wave.load_ledger_keys(ledger)
    plan = fast_wave.preflight_and_pack(arms, done_keys=done_keys, research_dir=tmp_path)
    assert plan["skipped_done"] == 1
    assert plan["scheduled_arms"] == 1
    assert plan["batches"][0]["arms"][0]["label"] == "lb_126"

    # Missing source_file raises structured CliError("NOT_FOUND").
    bad_spec = spec_dir / "missing.json"
    bad_spec.write_text(json.dumps({"arms": [{"label": "bad", "source_file": "nope.py"}]}), encoding="utf-8")
    with pytest.raises(CliError) as exc_info:
        fast_wave.load_wave_spec(bad_spec)
    assert exc_info.value.code == "NOT_FOUND"


def test_fast_wave_inspect_python_and_worker_exception_and_session_close(tmp_path, monkeypatch):
    """_inspect_alpha extracts Python code via regular_expression; worker errors and 401 session close are safe."""
    from types import SimpleNamespace

    alpha_payload = {
        "id": "PY123",
        "regular": PY_ALPHA,
        "settings": {
            "language": "PYTHON",
            "lookback": 63,
            "delay": 1,
            "region": "EUR",
            "universe": "TOP2500",
            "neutralization": "CROWDING",
            "decay": 6,
            "truncation": 0.08,
            "simulationMode": "FULL",
        },
        "is": {"sharpe": 1.8, "fitness": 1.2, "turnover": 0.15, "margin": 0.001, "checks": []},
        "test": {"sharpe": 1.4},
    }

    class _FakeSess:
        def __init__(self, tag: str, fail_first_401: bool = False):
            self.tag = tag
            self.fail_first_401 = fail_first_401
            self.closed = False

        def get(self, _url, timeout=20):
            if self.fail_first_401:
                self.fail_first_401 = False
                return SimpleNamespace(status_code=401, text="", headers={}, json=lambda: {})
            return SimpleNamespace(status_code=200, text="{}", headers={}, json=lambda: alpha_payload)

        def close(self):
            self.closed = True

    old_sess = _FakeSess("old", fail_first_401=True)
    new_sess = _FakeSess("fresh", fail_first_401=False)
    monkeypatch.setattr(fast_wave, "_relogin_single_flight", lambda _s: new_sess)
    monkeypatch.setattr(fast_wave.local_corr, "fetch_pnl_and_local_corr", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(fast_wave.local_corr, "compact_summary", lambda _lc: {})

    returned_sess, rec = fast_wave._inspect_alpha(
        old_sess, "PY123", "py_lbl", "EUR", rdir=tmp_path, ba_min_f=2.0, ba_min_s=2.0,
    )
    assert returned_sess is new_sess
    assert old_sess.closed is True
    assert rec is not None
    assert rec["lang"] == "PYTHON"
    assert rec["lookback"] == 63
    assert rec["nan"] is None
    assert "def simple_py" in rec["expr"]

