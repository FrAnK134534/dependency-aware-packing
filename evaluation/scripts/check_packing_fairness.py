#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check whether dependency-aware gains are not just utilization artifacts."
    )
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument(
        "--baseline-summary",
        action="append",
        default=[],
        type=Path,
        help="Optional baseline summary CSV. Repeat for multiple baseline output directories.",
    )
    parser.add_argument("--method", default="dependency_aware_hard_then_weak_then_token_fit")
    parser.add_argument(
        "--baselines",
        default="random,length_aware,same_repo,bm25,semantic,datasculpt_original",
    )
    parser.add_argument("--utilization-tolerance", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    print(
        f"[START] stage=check_packing_fairness method={args.method} "
        f"summary={args.summary}",
        flush=True,
    )
    rows = _read_rows(args.summary)
    for path in args.baseline_summary:
        print(f"[STAGE] load baseline summary={path}", flush=True)
        rows.update(_read_rows(path))
    method_row = rows.get(args.method)
    if method_row is None:
        raise SystemExit(f"Method not found in summary: {args.method}")

    report_rows = []
    for baseline in [item.strip() for item in args.baselines.split(",") if item.strip()]:
        baseline_row = rows.get(baseline)
        if baseline_row is None:
            print(f"[WARN] baseline not found in summaries: {baseline}", flush=True)
            continue
        report_rows.append(_compare(method_row, baseline_row, args.utilization_tolerance))

    if not report_rows:
        raise ValueError("no requested baseline rows were found")
    _print_markdown(report_rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report_rows[0]))
            writer.writeheader()
            writer.writerows(report_rows)
        print(f"[DONE] output={args.output}", flush=True)
    print(f"[DONE] comparisons={len(report_rows)}", flush=True)
    print(f"[DONE] elapsed_seconds={time.monotonic() - started:.1f}", flush=True)


def _read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {str(row["method"]): row for row in rows}


def _compare(
    method_row: dict[str, str],
    baseline_row: dict[str, str],
    utilization_tolerance: float,
) -> dict[str, object]:
    method_util = _float(method_row, "avg_token_utilization")
    baseline_util = _float(baseline_row, "avg_token_utilization")
    method_redundancy = _float(method_row, "avg_redundant_pair_rate")
    baseline_redundancy = _float(baseline_row, "avg_redundant_pair_rate")
    return {
        "method": method_row["method"],
        "baseline": baseline_row["method"],
        "utilization_delta": round(method_util - baseline_util, 4),
        "redundancy_delta": round(method_redundancy - baseline_redundancy, 4),
        "matched_utilization": method_util + utilization_tolerance >= baseline_util,
    }


def _float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, 0.0))
    except ValueError:
        return 0.0


def _print_markdown(rows: list[dict[str, object]]) -> None:
    print(
        "| method | baseline | utilization_delta | redundancy_delta | matched_utilization |"
    )
    print("| --- | --- | ---: | ---: | --- |")
    for row in rows:
        print(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    str(row["baseline"]),
                    f"{float(row['utilization_delta']):.4f}",
                    f"{float(row['redundancy_delta']):.4f}",
                    str(row["matched_utilization"]),
                ]
            )
            + " |"
        )


def _entrypoint() -> None:
    try:
        main()
    except Exception as exc:
        print(
            f"[ERROR] stage=check_packing_fairness "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise


if __name__ == "__main__":
    _entrypoint()
