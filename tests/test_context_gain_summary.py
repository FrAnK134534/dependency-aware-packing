import pytest

from dapacking.metrics.context_gain import (
    macro_relation_metrics,
    summarize_context_gain_records,
)


def _record(
    relation: str,
    gain: float,
    tokens: int = 10,
    repo: str | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "primary_relation": relation,
        "context_gain": gain,
        "loss_without_dependency": 1.0,
        "loss_with_dependency": 1.0 - gain,
        "target_tokens_without_dependency": tokens,
        "target_tokens_with_dependency": tokens,
    }
    if repo is not None:
        record["repo"] = repo
    return record


def test_context_gain_summary_separates_dependency_and_controls() -> None:
    records = [
        _record("import_relation", 0.2, 10),
        _record("import_relation", -0.1, 20),
        _record("test_source_relation", 0.3, 10),
        _record("same_group_non_edge", 0.02, 10),
        _record("random_cross_group", -0.01, 10),
    ]

    summaries = summarize_context_gain_records(
        records,
        run="toy",
        source_files=["toy.jsonl"],
        bootstrap_samples=0,
    )
    overall = next(summary for summary in summaries if summary.scope == "overall_dependency")
    controls = {summary.relation for summary in summaries if summary.scope == "control"}

    assert overall.records == 3
    assert overall.mean_context_gain == pytest.approx(0.4 / 3)
    assert overall.positive_context_gain_rate == pytest.approx(2 / 3)
    assert overall.token_weighted_context_gain == pytest.approx(0.075)
    assert controls == {"same_group_non_edge", "random_cross_group"}


def test_context_gain_summary_reports_macro_relation_metrics() -> None:
    summaries = summarize_context_gain_records(
        [
            _record("import_relation", 0.2),
            _record("import_relation", 0.0),
            _record("test_source_relation", 0.4),
        ],
        run="toy",
        source_files=["toy.jsonl"],
        bootstrap_samples=0,
    )

    macro_gain, macro_positive = macro_relation_metrics(summaries)

    assert macro_gain == pytest.approx(0.25)
    assert macro_positive == pytest.approx(0.75)


def test_context_gain_summary_reports_repository_cluster_uncertainty() -> None:
    records = [
        _record("import_relation", 1.0, repo="large"),
        _record("import_relation", 1.0, repo="large"),
        _record("import_relation", 1.0, repo="large"),
        _record("import_relation", -1.0, repo="small"),
    ]

    first = summarize_context_gain_records(
        records,
        run="toy",
        source_files=["toy.jsonl"],
        bootstrap_samples=200,
        seed=42,
        cluster_field="repo",
    )
    second = summarize_context_gain_records(
        records,
        run="toy",
        source_files=["toy.jsonl"],
        bootstrap_samples=200,
        seed=42,
        cluster_field="repo",
    )
    overall = next(summary for summary in first if summary.scope == "overall_dependency")
    repeated = next(summary for summary in second if summary.scope == "overall_dependency")

    assert overall.mean_context_gain == pytest.approx(0.5)
    assert overall.cluster_count == 2
    assert overall.cluster_mean_context_gain == pytest.approx(0.0)
    assert overall.cluster_ci95_low == repeated.cluster_ci95_low
    assert overall.cluster_ci95_high == repeated.cluster_ci95_high
