#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import random
import statistics
from collections import defaultdict
from pathlib import Path

import json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired comparison of context-gain outputs by sample_id."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="NAME=PATH; repeat for every model output.",
    )
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reference", action="append", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cluster-field", default="repo")
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    return parser.parse_args()


def _read_named(spec: str) -> tuple[str, dict[str, dict]]:
    if "=" not in spec:
        raise ValueError(f"expected NAME=PATH, got {spec!r}")
    name, raw_path = spec.split("=", 1)
    path = Path(raw_path)
    rows: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = str(row["sample_id"])
            if sample_id in rows:
                raise ValueError(f"duplicate sample_id {sample_id!r} in {path}")
            rows[sample_id] = row
    if not rows:
        raise ValueError(f"no records in {path}")
    return name, rows


def _percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _bootstrap_mean_ci(
    values: list[float], samples: int, rng: random.Random
) -> tuple[float, float]:
    if samples <= 0:
        raise ValueError("bootstrap samples must be positive")
    draws = []
    n = len(values)
    for _ in range(samples):
        draws.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    return _percentile(draws, 0.025), _percentile(draws, 0.975)


def compare(
    candidate_name: str,
    candidate: dict[str, dict],
    reference_name: str,
    reference: dict[str, dict],
    *,
    cluster_field: str,
    bootstrap_samples: int,
    seed: int,
) -> dict:
    if candidate.keys() != reference.keys():
        missing_candidate = sorted(reference.keys() - candidate.keys())[:5]
        missing_reference = sorted(candidate.keys() - reference.keys())[:5]
        raise ValueError(
            "sample_id sets differ: "
            f"missing_candidate={missing_candidate}, "
            f"missing_reference={missing_reference}"
        )

    deltas = []
    cluster_values: dict[str, list[float]] = defaultdict(list)
    for sample_id in sorted(candidate):
        candidate_row = candidate[sample_id]
        reference_row = reference[sample_id]
        delta = float(candidate_row["context_gain"]) - float(
            reference_row["context_gain"]
        )
        deltas.append(delta)
        cluster = candidate_row.get(cluster_field) or reference_row.get(cluster_field)
        if cluster is None:
            raise ValueError(
                f"sample {sample_id!r} has no cluster field {cluster_field!r}"
            )
        cluster_values[str(cluster)].append(delta)

    rng = random.Random(seed)
    iid_low, iid_high = _bootstrap_mean_ci(deltas, bootstrap_samples, rng)
    cluster_means = [
        sum(values) / len(values) for _, values in sorted(cluster_values.items())
    ]
    cluster_low, cluster_high = _bootstrap_mean_ci(
        cluster_means, bootstrap_samples, rng
    )
    mean_delta = sum(deltas) / len(deltas)
    cluster_mean_delta = sum(cluster_means) / len(cluster_means)
    return {
        "candidate": candidate_name,
        "reference": reference_name,
        "record_count": len(deltas),
        "mean_paired_context_gain_delta": mean_delta,
        "median_paired_context_gain_delta": statistics.median(deltas),
        "positive_delta_rate": sum(value > 0 for value in deltas) / len(deltas),
        "iid_ci95_low": iid_low,
        "iid_ci95_high": iid_high,
        "cluster_field": cluster_field,
        "cluster_count": len(cluster_means),
        "cluster_equal_mean_delta": cluster_mean_delta,
        "cluster_ci95_low": cluster_low,
        "cluster_ci95_high": cluster_high,
        "cluster_ci_excludes_zero": cluster_low > 0 or cluster_high < 0,
        "candidate_better_with_cluster_ci95": cluster_low > 0,
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Paired context-gain comparisons",
        "",
        "Higher deltas favor the candidate. The primary decision column uses a ",
        "repository-cluster bootstrap rather than treating files as independent.",
        "",
        "| candidate | reference | records | repos | mean delta | repo-equal delta | repo CI95 | candidate better |",
        "|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            "| {candidate} | {reference} | {record_count} | {cluster_count} | "
            "{mean_paired_context_gain_delta:.6f} | {cluster_equal_mean_delta:.6f} | "
            "[{cluster_ci95_low:.6f}, {cluster_ci95_high:.6f}] | {decision} |".format(
                decision="yes"
                if row["candidate_better_with_cluster_ci95"]
                else "no",
                **row,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    named = dict(_read_named(spec) for spec in args.input)
    if args.candidate not in named:
        raise KeyError(f"candidate {args.candidate!r} not found")
    rows = []
    for index, reference_name in enumerate(args.reference):
        if reference_name not in named:
            raise KeyError(f"reference {reference_name!r} not found")
        rows.append(
            compare(
                args.candidate,
                named[args.candidate],
                reference_name,
                named[reference_name],
                cluster_field=args.cluster_field,
                bootstrap_samples=args.bootstrap_samples,
                seed=args.seed + index,
            )
        )
    _write_csv(args.output_csv, rows)
    _write_markdown(args.output_md, rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
