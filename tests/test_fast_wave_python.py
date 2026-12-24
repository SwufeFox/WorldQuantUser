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
