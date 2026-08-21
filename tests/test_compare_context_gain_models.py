from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "scripts"
    / "compare_context_gain_models.py"
)
SPEC = importlib.util.spec_from_file_location("compare_context_gain_models", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _rows(gains):
    return {
        sample_id: {
            "sample_id": sample_id,
            "context_gain": gain,
            "repo": repo,
        }
        for sample_id, gain, repo in gains
    }


def test_compare_reports_positive_cluster_paired_delta():
    candidate = _rows(
        [("a", 0.5, "r1"), ("b", 0.7, "r1"), ("c", 0.9, "r2")]
    )
    reference = _rows(
        [("a", 0.1, "r1"), ("b", 0.2, "r1"), ("c", 0.3, "r2")]
    )

    result = MODULE.compare(
        "candidate",
        candidate,
        "reference",
        reference,
        cluster_field="repo",
        bootstrap_samples=200,
        seed=42,
    )

    assert result["record_count"] == 3
    assert result["cluster_count"] == 2
    assert result["mean_paired_context_gain_delta"] == 0.5
    assert result["cluster_ci95_low"] > 0
    assert result["candidate_better_with_cluster_ci95"] is True


def test_compare_requires_identical_sample_ids():
    candidate = _rows([("a", 0.5, "r1")])
    reference = _rows([("b", 0.2, "r1")])

    try:
        MODULE.compare(
            "candidate",
            candidate,
            "reference",
            reference,
            cluster_field="repo",
            bootstrap_samples=20,
            seed=42,
        )
    except ValueError as exc:
        assert "sample_id sets differ" in str(exc)
    else:
        raise AssertionError("expected sample-id mismatch to fail")
