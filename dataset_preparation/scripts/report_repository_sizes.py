#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.data.repository_documents import (  # noqa: E402
    DocumentBuildConfig,
    build_documents_from_repositories,
)


SOURCE_TYPES = ("source", "test", "docs", "config", "readme", "example", "script")


@dataclass(frozen=True)
class RepositoryRow:
    name: str
    url: str
    ref: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Report Git-tracked files and files eligible for Document JSONL "
            "for every repository in a source list."
        )
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--repo-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-file-bytes", type=int, default=1_000_000)
    parser.add_argument(
        "--target-cap",
        type=int,
        default=1000,
        help="Document cap used to report per-repository cap fill ratio.",
    )
    parser.add_argument(
        "--sort-by-size",
        action="store_true",
        help="Sort available repositories by eligible document count descending.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent repository scans. Use 4-8 on the server.",
    )
    args = parser.parse_args()
    if args.target_cap <= 0:
        parser.error("--target-cap must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    return args


def main() -> None:
    args = parse_args()
    source_rows = _read_source_rows(args.input)
    report_rows: list[dict[str, str | int]] = []
    with ThreadPoolExecutor(max_workers=min(args.workers, max(len(source_rows), 1))) as executor:
        results = executor.map(
            lambda row: _inspect_repository(row, args.repo_dir, args.max_file_bytes),
            source_rows,
        )
        for completed, result in enumerate(results, start=1):
            report_rows.append(result)
            if completed == 1 or completed % 25 == 0 or completed == len(source_rows):
                print(f"progress={completed}/{len(source_rows)}", flush=True)
    for row in report_rows:
        eligible = int(row["eligible_documents"])
        row["documents_at_cap"] = min(eligible, args.target_cap)
        row["cap_fill_ratio"] = f"{min(eligible / args.target_cap, 1.0):.4f}"
    if args.sort_by_size:
        report_rows.sort(
            key=lambda row: (
                row["status"] != "available",
                -int(row["eligible_documents"]),
                row["name"],
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "name",
        "url",
        "ref",
        "status",
        "commit",
        "tracked_files",
        "eligible_documents",
        "documents_at_cap",
        "cap_fill_ratio",
        *SOURCE_TYPES,
    ]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(report_rows)

    available = [row for row in report_rows if row["status"] == "available"]
    eligible_counts = [int(row["eligible_documents"]) for row in available]
    print(f"listed_repositories={len(report_rows)}")
    print(f"available_repositories={len(available)}")
    print(f"missing_repositories={len(report_rows) - len(available)}")
    print(f"eligible_documents={sum(eligible_counts)}")
    print(f"repositories_at_least_500={sum(value >= 500 for value in eligible_counts)}")
    print(f"repositories_at_least_1000={sum(value >= 1000 for value in eligible_counts)}")
    print(
        "repositories_at_least_80_percent_cap="
        f"{sum(value >= args.target_cap * 0.8 for value in eligible_counts)}"
    )
    print(f"output={args.output}")


def _read_source_rows(path: Path) -> list[RepositoryRow]:
    rows: list[RepositoryRow] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) not in {2, 3}:
                raise ValueError(
                    f"Invalid repository source on line {line_number}: {raw_line.rstrip()}"
                )
            rows.append(
                RepositoryRow(
                    name=fields[0],
                    url=fields[1],
                    ref=fields[2] if len(fields) == 3 else "",
                )
            )
    return rows


def _inspect_repository(
    row: RepositoryRow,
    repo_dir: Path,
    max_file_bytes: int,
) -> dict[str, str | int]:
    repository = repo_dir / row.name
    result: dict[str, str | int] = {
        "name": row.name,
        "url": row.url,
        "ref": row.ref,
        "status": "missing",
        "commit": "",
        "tracked_files": 0,
        "eligible_documents": 0,
        **{source_type: 0 for source_type in SOURCE_TYPES},
    }
    if not repository.is_dir():
        return result

    result["status"] = "available"
    result["commit"] = _git_output(repository, "rev-parse", "HEAD")
    tracked = _git_output(repository, "ls-files", "-z", binary=True)
    result["tracked_files"] = len([path for path in tracked.split(b"\0") if path])

    documents = build_documents_from_repositories(
        [repository],
        DocumentBuildConfig(
            max_file_bytes=max_file_bytes,
            include_unknown=False,
            max_docs_per_repo=None,
        ),
    )
    type_counts = Counter(document.source_type for document in documents)
    result["eligible_documents"] = len(documents)
    for source_type in SOURCE_TYPES:
        result[source_type] = type_counts[source_type]
    return result


def _git_output(
    repository: Path,
    *args: str,
    binary: bool = False,
) -> str | bytes:
    completed = subprocess.run(
        ["git", "-C", str(repository), *args],
        check=True,
        capture_output=True,
        text=not binary,
    )
    if binary:
        return completed.stdout
    return completed.stdout.strip()


if __name__ == "__main__":
    main()
