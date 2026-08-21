from __future__ import annotations

import importlib.util
import json
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "scripts"
    / "summarize_public_benchmarks.py"
)
SPEC = importlib.util.spec_from_file_location("summarize_public_benchmarks", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_load_result_supports_results_and_groups(tmp_path):
    payload = {
        "results": {
            "longbench_lcc": {
                "score,none": 0.2,
                "score_stderr,none": 0.01,
                "code_sim_score,none": 0.3,
                "code_sim_score_stderr,none": 0.02,
            },
            "longbench_repobench-p": {
                "score,none": 0.4,
                "score_stderr,none": 0.03,
                "code_sim_score,none": 0.5,
                "code_sim_score_stderr,none": 0.04,
            },
        },
        "groups": {"mmlu": {"acc,none": 0.6, "acc_stderr,none": 0.05}},
    }
    (tmp_path / "results_test.json").write_text(json.dumps(payload))

    rows = MODULE.load_result("model", tmp_path)

    assert len(rows) == 5
    assert {(row["task"], row["metric"]) for row in rows} == {
        ("mmlu", "acc"),
        ("longbench_lcc", "score"),
        ("longbench_lcc", "code_sim_score"),
        ("longbench_repobench-p", "score"),
        ("longbench_repobench-p", "code_sim_score"),
    }
    assert next(row for row in rows if row["task"] == "mmlu")["value"] == 0.6
