#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.metrics.context_gain import (
    ContextGainSummary,
    macro_relation_metrics,
    read_context_gain_records,
    summarize_context_gain_records,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize and compare context-gain JSONL outputs."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help=(
            "Context-gain JSONL. Repeat for multiple runs. Use NAME=PATH to set a run "
            "label; repeated inputs with the same NAME are combined."
        ),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=ROOT / "evaluation" / "outputs" / "context_gain_summary.csv",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=ROOT / "evaluation" / "outputs" / "context_gain_summary.md",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trim-fraction", type=float, default=0.05)
    parser.add_argument("--cluster-field")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    inputs_by_run: dict[str, list[Path]] = defaultdict(list)
    for raw_input in args.input:
        run, path = _parse_input(raw_input)
        if not path.is_file():
            raise FileNotFoundError(f"context-gain input does not exist: {path}")
        inputs_by_run[run].append(path)

    summaries_by_run: dict[str, list[ContextGainSummary]] = {}
    for run, paths in inputs_by_run.items():
        records = [record for path in paths for record in read_context_gain_records(path)]
        summaries_by_run[run] = summarize_context_gain_records(
            records,
            run=run,
            source_files=paths,
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed,
            trim_fraction=args.trim_fraction,
            cluster_field=args.cluster_field,
        )

    all_summaries = [
        summary
        for run in inputs_by_run
        for summary in summaries_by_run[run]
    ]
    _write_csv(args.output_csv, all_summaries)
    _write_markdown(
        args.output_md,
        summaries_by_run,
        args.bootstrap_samples,
        args.cluster_field,
    )

    for run, summaries in summaries_by_run.items():
        overall = next(
            (summary for summary in summaries if summary.scope == "overall_dependency"),
            None,
        )
        if overall is not None:
            print(
                f"run={run} records={overall.records} "
                f"mean_gain={overall.mean_context_gain:.6f} "
                f"median_gain={overall.median_context_gain:.6f} "
                f"positive_rate={overall.positive_context_gain_rate:.6f} "
                f"ci95=[{overall.ci95_low:.6f}, {overall.ci95_high:.6f}]"
            )
    print(f"csv={args.output_csv}")
    print(f"markdown={args.output_md}")


def _parse_input(value: str) -> tuple[str, Path]:
    if "=" in value:
        label, raw_path = value.split("=", 1)
        if label.strip() and raw_path.strip():
            return label.strip(), Path(raw_path.strip())
    path = Path(value)
    return _infer_run_name(path), path


def _infer_run_name(path: Path) -> str:
    name = path.stem
    for suffix in ("_context_gain", "_dependency_gain", "_control_gain"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _write_csv(path: Path, summaries: list[ContextGainSummary]) -> None:
    if not summaries:
        raise ValueError("no context-gain summaries were generated")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [summary.to_row() for summary in summaries]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(
    path: Path,
    summaries_by_run: dict[str, list[ContextGainSummary]],
    bootstrap_samples: int,
    cluster_field: str | None,
) -> None:
    lines = [
        "# Context-Gain Summary",
        "",
        f"Mean confidence intervals use {bootstrap_samples} bootstrap resamples.",
        (
            f"Cluster confidence intervals resample equal-weight {cluster_field} means."
            if cluster_field
            else "Repository-cluster intervals were not requested."
        ),
        "",
        "## Overall Dependency Comparison",
        "",
        "| Run | N | Mean | 95% CI | Median | Trimmed mean | Token-weighted | Positive rate | Clusters | Cluster mean | Cluster 95% CI | Specific margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run, summaries in summaries_by_run.items():
        overall = next(
            (summary for summary in summaries if summary.scope == "overall_dependency"),
            None,
        )
        if overall is None:
            continue
        same_group = next(
            (summary for summary in summaries if summary.relation == "same_group_non_edge"),
            None,
        )
        margin = (
            overall.mean_context_gain - same_group.mean_context_gain
            if same_group is not None
            else None
        )
        lines.append(
            f"| {run} | {overall.records} | {overall.mean_context_gain:.6f} | "
            f"[{overall.ci95_low:.6f}, {overall.ci95_high:.6f}] | "
            f"{overall.median_context_gain:.6f} | "
            f"{overall.trimmed_mean_context_gain:.6f} | "
            f"{overall.token_weighted_context_gain:.6f} | "
            f"{overall.positive_context_gain_rate:.3f} | "
            f"{overall.cluster_count} | "
            f"{_format_optional(overall.cluster_mean_context_gain)} | "
            f"{_format_interval(overall.cluster_ci95_low, overall.cluster_ci95_high)} | "
            f"{_format_optional(margin)} |"
        )

    lines.extend(["", "## Relation Breakdown", ""])
    for run, summaries in summaries_by_run.items():
        macro_gain, macro_positive = macro_relation_metrics(summaries)
        lines.extend(
            [
                f"### {run}",
                "",
                f"Macro relation mean: {_format_optional(macro_gain)}; "
                f"macro positive rate: {_format_optional(macro_positive, 3)}.",
                "",
                "| Scope | Relation | N | Mean | 95% CI | Median | Trimmed mean | Token-weighted | Positive rate |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for summary in summaries:
            if summary.scope == "overall_dependency":
                continue
            lines.append(
                f"| {summary.scope} | {summary.relation} | {summary.records} | "
                f"{summary.mean_context_gain:.6f} | "
                f"[{summary.ci95_low:.6f}, {summary.ci95_high:.6f}] | "
                f"{summary.median_context_gain:.6f} | "
                f"{summary.trimmed_mean_context_gain:.6f} | "
                f"{summary.token_weighted_context_gain:.6f} | "
                f"{summary.positive_context_gain_rate:.3f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Interpretation Notes",
            "",
            "- Positive context gain means the source context lowered target-token loss.",
            "- Compare runs only when they use identical sample IDs and training budgets.",
            "- A mean much larger than the median or trimmed mean indicates outlier sensitivity.",
            "- Specific margin requires a same-group non-edge control file for the same run.",
            "- One run alone does not establish improvement over another baseline.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _format_optional(value: float | None, digits: int = 6) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _format_interval(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "N/A"
    return f"[{low:.6f}, {high:.6f}]"


if __name__ == "__main__":
    main()
