from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).parents[1]
    / "evaluation"
    / "scripts"
    / "summarize_stage_c_external_code_benchmarks.py"
)
SPEC = importlib.util.spec_from_file_location("summarize_external", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_paired_cluster_bootstrap_uses_paired_differences() -> None:
    candidate = {"a1": 3.0, "a2": 5.0, "b1": 9.0}
    reference = {"a1": 1.0, "a2": 3.0, "b1": 7.0}
    clusters = {"a1": "a", "a2": "a", "b1": "b"}
    result = MODULE.paired_cluster_bootstrap(
        candidate,
        reference,
        clusters,
        samples=100,
        seed=42,
    )
    assert result["estimate"] == 2.0
    assert result["ci_low"] == 2.0
    assert result["ci_high"] == 2.0
    assert result["ci_above_zero"] is True
    assert result["n"] == 3
    assert result["clusters"] == 2


def test_paired_cluster_bootstrap_rejects_unaligned_tasks() -> None:
    with pytest.raises(ValueError, match="not aligned"):
        MODULE.paired_cluster_bootstrap(
            {"a": 1.0},
            {"b": 1.0},
            {"a": "cluster"},
            samples=10,
            seed=42,
        )


def test_seed_summary_requires_all_three_seeds() -> None:
    row = {
        "benchmark": "repoqa",
        "condition": "8k",
        "scope": "all",
        "metric": "pass@1_0.8",
        "seed": 42,
        "method": "semantic",
        "value": 10.0,
    }
    with pytest.raises(ValueError, match="expected 3 seeds"):
        MODULE.seed_summary_rows([row])
