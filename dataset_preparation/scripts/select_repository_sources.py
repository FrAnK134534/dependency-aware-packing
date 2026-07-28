#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RepositorySource:
    name: str
    url: str
    ref: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Promote audited large-repository candidates until the projected "
            "Document corpus reaches a target token scale."
        )
    )
    parser.add_argument("--base-source", required=True, type=Path)
    parser.add_argument("--base-report", required=True, type=Path)
    parser.add_argument("--candidate-source", required=True, type=Path)
    parser.add_argument("--candidate-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--selection-report", required=True, type=Path)
    parser.add_argument("--target-tokens", type=int, default=1_000_000_000)
    parser.add_argument("--estimated-tokens-per-document", type=float, default=3343.0)
    parser.add_argument("--cap", type=int, default=1000)
    parser.add_argument("--min-eligible-documents", type=int, default=800)
    parser.add_argument("--min-code-documents", type=int, default=400)
    parser.add_argument("--min-test-documents", type=int, default=20)
    parser.add_argument("--min-support-documents", type=int, default=20)
    parser.add_argument(
        "--allow-insufficient",
        action="store_true",
        help="Write the best available list instead of failing below the target.",
    )
    args = parser.parse_args()
    if args.target_tokens <= 0:
        parser.error("--target-tokens must be positive")
    if args.estimated_tokens_per_document <= 0:
        parser.error("--estimated-tokens-per-document must be positive")
    if args.cap <= 0:
        parser.error("--cap must be positive")
    return args


def main() -> None:
    args = parse_args()
    base_sources = read_sources(args.base_source)
    candidate_sources = read_sources(args.candidate_source)
    base_report = read_report(args.base_report)
    candidate_report = read_report(args.candidate_report)

    target_documents = math.ceil(
        args.target_tokens / args.estimated_tokens_per_document
    )
    base_documents = sum(
        retained_documents(base_report.get(source.name), args.cap)
        for source in base_sources
    )

    eligible_candidates: list[tuple[RepositorySource, dict[str, str]]] = []
    audit_rows: list[dict[str, str | int | bool]] = []
    for source in candidate_sources:
        report = candidate_report.get(source.name)
        accepted, reason = candidate_is_eligible(
            report,
            min_eligible_documents=args.min_eligible_documents,
            min_code_documents=args.min_code_documents,
            min_test_documents=args.min_test_documents,
            min_support_documents=args.min_support_documents,
        )
        if accepted and report is not None:
            eligible_candidates.append((source, report))
        audit_rows.append(
            selection_audit_row(
                source,
                report,
                accepted=accepted,
                reason=reason,
                cap=args.cap,
            )
        )

    eligible_candidates.sort(
        key=lambda item: candidate_priority(item[0], item[1], args.cap),
    )

    selected: list[RepositorySource] = []
    retained_total = base_documents
    selected_names: set[str] = set()
    for source, report in eligible_candidates:
        if retained_total >= target_documents:
            break
        selected.append(source)
        selected_names.add(source.name)
        retained_total += retained_documents(report, args.cap)

    selected_ranks = {
        source.name: rank for rank, source in enumerate(selected, start=1)
    }
    for row in audit_rows:
        row["selected"] = str(row["name"]) in selected_names
        row["selected_rank"] = selected_ranks.get(str(row["name"]), "")

    write_combined_sources(
        args.output,
        base_sources,
        selected,
        target_tokens=args.target_tokens,
        target_documents=target_documents,
    )
    write_selection_report(args.selection_report, audit_rows)

    projected_tokens = int(retained_total * args.estimated_tokens_per_document)
    target_reached = retained_total >= target_documents
    print(f"base_repositories={len(base_sources)}")
    print(f"eligible_candidates={len(eligible_candidates)}")
    print(f"selected_candidates={len(selected)}")
    print(f"base_documents_at_cap={base_documents}")
    print(f"projected_documents_at_cap={retained_total}")
    print(f"projected_tokens={projected_tokens}")
    print(f"target_tokens={args.target_tokens}")
    print(f"target_reached={str(target_reached).lower()}")
    print(f"output={args.output}")

    if not target_reached and not args.allow_insufficient:
        raise SystemExit(
            "Insufficient audited candidates for the requested target. "
            "Download more candidates or relax the documented thresholds."
        )


def read_sources(path: Path) -> list[RepositorySource]:
    sources: list[RepositorySource] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) not in {2, 3}:
                raise ValueError(f"Invalid source on line {line_number}: {raw_line.rstrip()}")
            sources.append(
                RepositorySource(
                    name=fields[0],
                    url=fields[1],
                    ref=fields[2] if len(fields) == 3 else "",
                )
            )
    return sources


def read_report(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            row["name"]: row
            for row in csv.DictReader(handle, delimiter="\t")
        }


def retained_documents(report: dict[str, str] | None, cap: int) -> int:
    if not report or report.get("status") != "available":
        return 0
    value = report.get("documents_at_cap")
    if value not in {None, ""}:
        return min(int(value), cap)
    return min(int(report.get("eligible_documents", 0)), cap)


def distance_to_cap(report: dict[str, str] | None, cap: int) -> int:
    if not report or report.get("status") != "available":
        return cap
    return abs(int(report.get("eligible_documents", 0)) - cap)


def candidate_priority(
    source: RepositorySource,
    report: dict[str, str],
    cap: int,
) -> tuple[int, int, int, int, str]:
    return (
        -retained_documents(report, cap),
        distance_to_cap(report, cap),
        -int(report.get("test", 0)),
        -int(report.get("docs", 0)),
        source.name,
    )


def candidate_is_eligible(
    report: dict[str, str] | None,
    *,
    min_eligible_documents: int,
    min_code_documents: int,
    min_test_documents: int,
    min_support_documents: int,
) -> tuple[bool, str]:
    if report is None:
        return False, "missing_report"
    if report.get("status") != "available":
        return False, "repository_unavailable"
    eligible = int(report.get("eligible_documents", 0))
    code = int(report.get("source", 0)) + int(report.get("test", 0))
    tests = int(report.get("test", 0))
    support = sum(
        int(report.get(field, 0))
        for field in ("docs", "config", "readme", "example", "script")
    )
    if eligible < min_eligible_documents:
        return False, "too_few_eligible_documents"
    if code < min_code_documents:
        return False, "too_few_code_documents"
    if tests < min_test_documents:
        return False, "too_few_test_documents"
    if support < min_support_documents:
        return False, "too_few_support_documents"
    return True, "accepted"


def selection_audit_row(
    source: RepositorySource,
    report: dict[str, str] | None,
    *,
    accepted: bool,
    reason: str,
    cap: int,
) -> dict[str, str | int | bool]:
    report = report or {}
    return {
        "name": source.name,
        "url": source.url,
        "status": report.get("status", "missing"),
        "eligible_documents": report.get("eligible_documents", "0"),
        "documents_at_cap": report.get("documents_at_cap", "0"),
        "distance_to_cap": (
            abs(int(report.get("eligible_documents", 0)) - cap)
            if report.get("status") == "available"
            else ""
        ),
        "source": report.get("source", "0"),
        "test": report.get("test", "0"),
        "docs": report.get("docs", "0"),
        "config": report.get("config", "0"),
        "readme": report.get("readme", "0"),
        "example": report.get("example", "0"),
        "script": report.get("script", "0"),
        "accepted": accepted,
        "selected": False,
        "selected_rank": "",
        "reason": reason,
    }


def write_combined_sources(
    path: Path,
    base_sources: list[RepositorySource],
    selected: list[RepositorySource],
    *,
    target_tokens: int,
    target_documents: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen_names: set[str] = set()
    seen_urls: set[str] = set()
    with path.open("w", encoding="utf-8") as handle:
        handle.write(
            f"# Frozen candidate selection for target_tokens={target_tokens} "
            f"target_documents={target_documents}\n"
        )
        for section, sources in (("base", base_sources), ("promoted_large", selected)):
            handle.write(f"# {section}\n")
            for source in sources:
                if source.name in seen_names or source.url in seen_urls:
                    raise ValueError(f"Duplicate selected repository: {source.name} {source.url}")
                seen_names.add(source.name)
                seen_urls.add(source.url)
                suffix = f"\t{source.ref}" if source.ref else ""
                handle.write(f"{source.name}\t{source.url}{suffix}\n")


def write_selection_report(
    path: Path,
    rows: list[dict[str, str | int | bool]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
