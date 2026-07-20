#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class RepoRow:
    line_no: int
    name: str
    url: str
    ref: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check a repository source list TSV.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--check-remote",
        action="store_true",
        help="Run git ls-remote for each repository. This is optional and may be slow.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input)
    errors = validate_rows(rows)
    if args.check_remote:
        errors.extend(check_remotes(rows))

    print(f"repos={len(rows)}")
    print(f"unique_names={len({row.name for row in rows})}")
    print(f"unique_urls={len({row.url for row in rows})}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    print("repository_list_valid=true")


def read_rows(path: Path) -> list[RepoRow]:
    rows: list[RepoRow] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) not in {2, 3}:
                rows.append(RepoRow(line_no, "", "", ""))
                continue
            name, url = fields[:2]
            ref = fields[2] if len(fields) == 3 else ""
            rows.append(RepoRow(line_no, name, url, ref))
    return rows


def validate_rows(rows: list[RepoRow]) -> list[str]:
    errors: list[str] = []
    seen_names: dict[str, int] = {}
    seen_urls: dict[str, int] = {}
    for row in rows:
        if not row.name or not row.url:
            errors.append(f"line {row.line_no}: expected fields: name url [ref]")
            continue
        if not NAME_RE.match(row.name):
            errors.append(f"line {row.line_no}: invalid repo name: {row.name}")
        if not row.url.startswith("https://github.com/"):
            errors.append(f"line {row.line_no}: url must be a GitHub HTTPS URL: {row.url}")
        if not (row.url.endswith(".git") or row.url.count("/") >= 4):
            errors.append(f"line {row.line_no}: suspicious GitHub URL: {row.url}")
        if row.name in seen_names:
            errors.append(
                f"line {row.line_no}: duplicate repo name {row.name} "
                f"(first seen line {seen_names[row.name]})"
            )
        if row.url in seen_urls:
            errors.append(
                f"line {row.line_no}: duplicate repo url {row.url} "
                f"(first seen line {seen_urls[row.url]})"
            )
        seen_names.setdefault(row.name, row.line_no)
        seen_urls.setdefault(row.url, row.line_no)
    return errors


def check_remotes(rows: list[RepoRow]) -> list[str]:
    errors: list[str] = []
    for row in rows:
        if not row.url:
            continue
        result = subprocess.run(
            ["git", "ls-remote", "--heads", row.url],
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode != 0:
            errors.append(f"line {row.line_no}: git ls-remote failed for {row.url}")
    return errors


if __name__ == "__main__":
    main()
