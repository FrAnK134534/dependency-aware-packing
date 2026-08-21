#!/usr/bin/env python
"""Summarize Stage-C CrossCodeEval and RepoQA with paired cluster bootstrap CIs."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


SEEDS = (42, 43, 44)
METHODS = (
    "semantic",
    "bm25",
    "target_motif_correct",
    "target_motif_random",
    "target_motif_reverse",
)
REFERENCES = (
    "base",
    "semantic",
    "bm25",
    "target_motif_random",
    "target_motif_reverse",
)
CROSS_CONDITIONS = ("baseline", "retrieval_with_reference")
CROSS_METRICS = ("em", "es", "id_f1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output-long-csv", required=True, type=Path)
    parser.add_argument("--output-seed-summary-csv", required=True, type=Path)
    parser.add_argument("--output-paired-csv", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def label_for(method: str, seed: int | None) -> str:
    return "base" if method == "base" else f"seed{seed}_{method}"


def percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("cannot take percentile of an empty list")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def paired_cluster_bootstrap(
    candidate: dict[str, float],
    reference: dict[str, float],
    clusters: dict[str, str],
    *,
    samples: int,
    seed: int,
) -> dict[str, float | int | bool]:
    if set(candidate) != set(reference) or set(candidate) != set(clusters):
        raise ValueError("paired bootstrap inputs are not aligned")
    if samples <= 0:
        raise ValueError("bootstrap sample count must be positive")
    grouped: dict[str, list[str]] = defaultdict(list)
    for task_id, cluster in clusters.items():
        grouped[cluster].append(task_id)
    cluster_ids = sorted(grouped)
    if not cluster_ids:
        raise ValueError("paired bootstrap received no clusters")

    differences = {
        task_id: candidate[task_id] - reference[task_id] for task_id in candidate
    }
    estimate = statistics.fmean(differences.values())
    rng = random.Random(seed)
    bootstrap_means = []
    for _ in range(samples):
        selected = [rng.choice(cluster_ids) for _ in cluster_ids]
        values = [differences[task] for cluster in selected for task in grouped[cluster]]
        bootstrap_means.append(statistics.fmean(values))
    low = percentile(bootstrap_means, 0.025)
    high = percentile(bootstrap_means, 0.975)
    return {
        "n": len(candidate),
        "clusters": len(cluster_ids),
        "estimate": estimate,
        "ci_low": low,
        "ci_high": high,
        "ci_above_zero": low > 0.0,
    }


def cross_detail(root: Path, label: str, condition: str) -> dict[str, dict[str, float]]:
    rows = load_jsonl(root / "crosscodeeval" / label / condition / "detailed_results.json")
    result: dict[str, dict[str, float]] = {}
    for row in rows:
        task_id = str(row["task_id"])
        result[task_id] = {
            "em": 100.0 * float(row["em"]),
            "es": float(row["es"]),
            "id_f1": 100.0 * float(row["id_f1"]),
        }
    return result


def repoqa_detail(root: Path, label: str) -> dict[str, dict[str, Any]]:
    payload = load_json(root / "repoqa" / label / "scores.json")
    if len(payload) != 1:
        raise ValueError(f"expected one RepoQA run in {label}, found {len(payload)}")
    model_payload = next(iter(payload.values()))
    result = {}
    for language, rows in model_payload["results"].items():
        for row in rows:
            task_id = f"{language}::{row['repo']}::{row['name']}"
            result[task_id] = {
                "language": language,
                "repo": str(row["repo"]),
                "pass@1_0.8": 100.0
                * float(bool(row["is_best_similar"]) and float(row["best_similar_score"]) >= 0.8),
            }
    return result


def aggregate_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    labels = [("base", None)] + [
        (method, seed) for seed in SEEDS for method in METHODS
    ]
    base_values: dict[tuple[str, str, str, str], float] = {}
    for method, seed in labels:
        label = label_for(method, seed)
        for condition in CROSS_CONDITIONS:
            result = load_json(
                root / "crosscodeeval" / label / condition / "results.json"
            )
            for metric in CROSS_METRICS:
                value = float(result[metric])
                key = ("crosscodeeval", condition, "all", metric)
                if method == "base":
                    base_values[key] = value
                rows.append(
                    {
                        "benchmark": "crosscodeeval",
                        "condition": condition,
                        "scope": "all",
                        "metric": metric,
                        "seed": "" if seed is None else seed,
                        "method": method,
                        "value": value,
                    }
                )
        baseline = load_json(root / "crosscodeeval" / label / "baseline" / "results.json")
        oracle = load_json(
            root
            / "crosscodeeval"
            / label
            / "retrieval_with_reference"
            / "results.json"
        )
        for metric in CROSS_METRICS:
            value = float(oracle[metric]) - float(baseline[metric])
            key = ("crosscodeeval", "retrieval_gain", "all", metric)
            if method == "base":
                base_values[key] = value
            rows.append(
                {
                    "benchmark": "crosscodeeval",
                    "condition": "retrieval_gain",
                    "scope": "all",
                    "metric": metric,
                    "seed": "" if seed is None else seed,
                    "method": method,
                    "value": value,
                }
            )

        repoqa = load_json(root / "repoqa" / label / "scores.json")
        model_payload = next(iter(repoqa.values()))
        for scope, scope_scores in model_payload["scores"].items():
            value = 100.0 * float(scope_scores["0.8"]["pass@1"])
            key = ("repoqa", "8k", scope, "pass@1_0.8")
            if method == "base":
                base_values[key] = value
            rows.append(
                {
                    "benchmark": "repoqa",
                    "condition": "8k",
                    "scope": scope,
                    "metric": "pass@1_0.8",
                    "seed": "" if seed is None else seed,
                    "method": method,
                    "value": value,
                }
            )

    for row in rows:
        key = (row["benchmark"], row["condition"], row["scope"], row["metric"])
        row["delta_vs_base"] = row["value"] - base_values[key]
    return rows


def seed_summary_rows(long_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(list)
    for row in long_rows:
        if row["method"] == "base":
            continue
        key = (
            row["benchmark"],
            row["condition"],
            row["scope"],
            row["metric"],
            row["method"],
        )
        grouped[key].append(float(row["value"]))
    result = []
    for key, values in sorted(grouped.items()):
        if len(values) != len(SEEDS):
            raise ValueError(f"expected {len(SEEDS)} seeds for {key}, found {len(values)}")
        result.append(
            {
                "benchmark": key[0],
                "condition": key[1],
                "scope": key[2],
                "metric": key[3],
                "method": key[4],
                "seed_count": len(values),
                "mean": statistics.fmean(values),
                "sample_std": statistics.stdev(values),
            }
        )
    return result


def paired_rows(root: Path, samples: int, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base_cross = {
        condition: cross_detail(root, "base", condition)
        for condition in CROSS_CONDITIONS
    }
    base_repo = repoqa_detail(root, "base")
    for train_seed in SEEDS:
        correct_label = label_for("target_motif_correct", train_seed)
        correct_cross = {
            condition: cross_detail(root, correct_label, condition)
            for condition in CROSS_CONDITIONS
        }
        correct_repo = repoqa_detail(root, correct_label)
        for reference in REFERENCES:
            reference_label = label_for(reference, None if reference == "base" else train_seed)
            reference_cross = (
                base_cross
                if reference == "base"
                else {
                    condition: cross_detail(root, reference_label, condition)
                    for condition in CROSS_CONDITIONS
                }
            )
            reference_repo = base_repo if reference == "base" else repoqa_detail(root, reference_label)

            for condition in CROSS_CONDITIONS:
                task_ids = set(correct_cross[condition])
                clusters = {task_id: task_id.rsplit("/", 1)[0] for task_id in task_ids}
                for metric in CROSS_METRICS:
                    candidate = {
                        task_id: correct_cross[condition][task_id][metric]
                        for task_id in task_ids
                    }
                    comparator = {
                        task_id: reference_cross[condition][task_id][metric]
                        for task_id in task_ids
                    }
                    stats = paired_cluster_bootstrap(
                        candidate,
                        comparator,
                        clusters,
                        samples=samples,
                        seed=seed,
                    )
                    rows.append(
                        {
                            "benchmark": "crosscodeeval",
                            "condition": condition,
                            "scope": "all",
                            "metric": metric,
                            "seed": train_seed,
                            "candidate": "target_motif_correct",
                            "reference": reference,
                            **stats,
                        }
                    )

            task_ids = set(correct_cross["baseline"])
            clusters = {task_id: task_id.rsplit("/", 1)[0] for task_id in task_ids}
            for metric in CROSS_METRICS:
                candidate = {
                    task_id: correct_cross["retrieval_with_reference"][task_id][metric]
                    - correct_cross["baseline"][task_id][metric]
                    for task_id in task_ids
                }
                comparator = {
                    task_id: reference_cross["retrieval_with_reference"][task_id][metric]
                    - reference_cross["baseline"][task_id][metric]
                    for task_id in task_ids
                }
                stats = paired_cluster_bootstrap(
                    candidate,
                    comparator,
                    clusters,
                    samples=samples,
                    seed=seed,
                )
                rows.append(
                    {
                        "benchmark": "crosscodeeval",
                        "condition": "retrieval_gain",
                        "scope": "all",
                        "metric": metric,
                        "seed": train_seed,
                        "candidate": "target_motif_correct",
                        "reference": reference,
                        **stats,
                    }
                )

            languages = sorted({row["language"] for row in correct_repo.values()})
            for scope in ["all", *languages]:
                task_ids = {
                    task_id
                    for task_id, item in correct_repo.items()
                    if scope == "all" or item["language"] == scope
                }
                clusters = {
                    task_id: f"{correct_repo[task_id]['language']}::{correct_repo[task_id]['repo']}"
                    for task_id in task_ids
                }
                candidate = {
                    task_id: float(correct_repo[task_id]["pass@1_0.8"])
                    for task_id in task_ids
                }
                comparator = {
                    task_id: float(reference_repo[task_id]["pass@1_0.8"])
                    for task_id in task_ids
                }
                stats = paired_cluster_bootstrap(
                    candidate,
                    comparator,
                    clusters,
                    samples=samples,
                    seed=seed,
                )
                rows.append(
                    {
                        "benchmark": "repoqa",
                        "condition": "8k",
                        "scope": scope,
                        "metric": "pass@1_0.8",
                        "seed": train_seed,
                        "candidate": "target_motif_correct",
                        "reference": reference,
                        **stats,
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(
    path: Path,
    long_rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    paired: list[dict[str, Any]],
) -> None:
    base_lookup = {
        (row["benchmark"], row["condition"], row["scope"], row["metric"]): row["value"]
        for row in long_rows
        if row["method"] == "base"
    }
    primary = [
        row
        for row in summaries
        if (
            row["benchmark"] == "crosscodeeval"
            and row["scope"] == "all"
            and row["condition"] in {"retrieval_with_reference", "retrieval_gain"}
        )
        or (
            row["benchmark"] == "repoqa"
            and row["scope"] == "all"
            and row["condition"] == "8k"
        )
    ]
    lines = [
        "# Stage-C external code benchmark summary",
        "",
        "All scores are percentages. CrossCodeEval `retrieval_gain` is the paired",
        "retrieval-with-reference score minus the no-cross-file baseline score.",
        "RepoQA uses the official default similarity threshold 0.8.",
        "",
        "## Three-seed descriptive results",
        "",
        "| Benchmark | Condition | Metric | Method | Mean | SD | Delta vs base |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in primary:
        base = base_lookup[(row["benchmark"], row["condition"], row["scope"], row["metric"])]
        lines.append(
            f"| {row['benchmark']} | {row['condition']} | {row['metric']} | "
            f"{row['method']} | {row['mean']:.3f} | {row['sample_std']:.3f} | "
            f"{row['mean'] - base:+.3f} |"
        )

    key_paired = [
        row
        for row in paired
        if row["scope"] == "all"
        and row["reference"] in {"semantic", "bm25", "target_motif_random", "target_motif_reverse"}
        and (
            (row["benchmark"] == "crosscodeeval" and row["condition"] == "retrieval_gain")
            or (row["benchmark"] == "repoqa" and row["condition"] == "8k")
        )
    ]
    lines.extend(
        [
            "",
            "## Paired cluster-bootstrap comparisons",
            "",
            "| Benchmark | Condition | Metric | Seed | Reference | Difference | 95% CI | CI > 0 |",
            "|---|---|---|---:|---|---:|---:|---|",
        ]
    )
    for row in key_paired:
        lines.append(
            f"| {row['benchmark']} | {row['condition']} | {row['metric']} | "
            f"{row['seed']} | {row['reference']} | {row['estimate']:+.3f} | "
            f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}] | "
            f"{'yes' if row['ci_above_zero'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "This report is only the CrossCodeEval/RepoQA portion of the Stage-D gate.",
            "The final 300M decision must also include RepoBench-P, LCC, MMLU, and",
            "dependency-specific context-gain evidence; metrics are not averaged across tasks.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("bootstrap-samples must be positive")
    long_rows = aggregate_rows(args.root)
    summaries = seed_summary_rows(long_rows)
    paired = paired_rows(args.root, args.bootstrap_samples, args.seed)
    write_csv(args.output_long_csv, long_rows)
    write_csv(args.output_seed_summary_csv, summaries)
    write_csv(args.output_paired_csv, paired)
    write_markdown(args.output_md, long_rows, summaries, paired)


if __name__ == "__main__":
    main()
