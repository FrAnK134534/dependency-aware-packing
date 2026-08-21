#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


TASK_METRICS = {
    "mmlu": ("acc",),
    "longbench_lcc": ("score", "code_sim_score"),
    "longbench_repobench-p": ("score", "code_sim_score"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize pinned lm-evaluation-harness result directories."
    )
    parser.add_argument("--result", action="append", required=True, help="NAME=DIR")
    parser.add_argument("--candidate", default="dependency_aware_hard_gate_soft_fill")
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    return parser.parse_args()


def _find_result(path: Path) -> Path:
    matches = sorted(path.rglob("results_*.json"))
    if len(matches) != 1:
        raise ValueError(f"expected exactly one results_*.json under {path}, got {matches}")
    return matches[0]


def _metric_value(metrics: dict, metric: str) -> tuple[float, float | None]:
    keys = [key for key in metrics if key == metric or key.startswith(metric + ",")]
    keys = [key for key in keys if "stderr" not in key]
    if len(keys) != 1:
        raise KeyError(f"expected one value for metric {metric!r}, got {keys}")
    key = keys[0]
    suffix = key[len(metric) :]
    stderr_key = f"{metric}_stderr{suffix}"
    stderr = metrics.get(stderr_key)
    return float(metrics[key]), None if stderr in (None, "N/A") else float(stderr)


def load_result(name: str, directory: Path) -> list[dict]:
    result_path = _find_result(directory)
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    result_sections = [payload.get("results", {}), payload.get("groups", {})]
    rows = []
    for task, metric_names in TASK_METRICS.items():
        sections = [section for section in result_sections if task in section]
        if not sections:
            raise KeyError(f"task/group {task!r} not found in {result_path}")
        metrics = sections[0][task]
        for metric in metric_names:
            value, stderr = _metric_value(metrics, metric)
            rows.append(
                {
                    "method": name,
                    "task": task,
                    "metric": metric,
                    "value": value,
                    "stderr": stderr,
                    "result_file": str(result_path),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict], candidate: str) -> None:
    values = {
        (row["method"], row["task"], row["metric"]): row["value"] for row in rows
    }
    methods = list(dict.fromkeys(row["method"] for row in rows))
    if candidate not in methods:
        raise KeyError(f"candidate {candidate!r} is not present")
    columns = [
        ("mmlu", "acc", "MMLU acc"),
        ("longbench_lcc", "score", "LCC score"),
        ("longbench_lcc", "code_sim_score", "LCC code sim"),
        ("longbench_repobench-p", "score", "RepoBench-P score"),
        ("longbench_repobench-p", "code_sim_score", "RepoBench-P code sim"),
    ]
    lines = [
        "# Public benchmark summary",
        "",
        "All methods use the same pinned harness commit, zero-shot protocol, ",
        "seed, context limit, batch size, and benchmark examples.",
        "",
        "| method | " + " | ".join(label for _, _, label in columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for method in methods:
        cells = [f"{values[(method, task, metric)]:.6f}" for task, metric, _ in columns]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            f"## {candidate} deltas",
            "",
            "| reference | " + " | ".join(label for _, _, label in columns) + " |",
            "|---|" + "---:|" * len(columns),
        ]
    )
    for method in methods:
        if method == candidate:
            continue
        cells = [
            f"{values[(candidate, task, metric)] - values[(method, task, metric)]:+.6f}"
            for task, metric, _ in columns
        ]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    rows = []
    for spec in args.result:
        if "=" not in spec:
            raise ValueError(f"expected NAME=DIR, got {spec!r}")
        name, raw_path = spec.split("=", 1)
        rows.extend(load_result(name, Path(raw_path)))
    _write_csv(args.output_csv, rows)
    _write_markdown(args.output_md, rows, args.candidate)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
