#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RepositorySource:
    name: str
    url: str
    ref: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download repositories from a TSV source list."
    )
    parser.add_argument("--input", required=True, type=Path, help="TSV file: name, url, optional ref.")
    parser.add_argument(
        "--repo-dir",
        default=Path("dataset_preparation/downloaded_repositories"),
        type=Path,
    )
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Optional first-N repo limit for smoke tests.")
    parser.add_argument("--force-fetch", action="store_true", help="Fetch existing repositories.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = read_repo_specs(args.input)
    if args.limit:
        specs = specs[: args.limit]

    args.repo_dir.mkdir(parents=True, exist_ok=True)
    available_repos = 0
    failures: list[tuple[RepositorySource, str]] = []

    for spec in specs:
        target = args.repo_dir / spec.name
        try:
            ensure_repo(spec, target, args.depth, args.force_fetch)
            available_repos += 1
        except subprocess.CalledProcessError as exc:
            failures.append((spec, str(exc)))

    print(f"requested_repos={len(specs)}")
    print(f"available_repos={available_repos}")
    print(f"repository_dir={args.repo_dir}")

    if failures:
        print("clone_failures:", file=sys.stderr)
        for spec, message in failures:
            print(f"- {spec.name}: {message}", file=sys.stderr)
        raise SystemExit(1)


def read_repo_specs(path: Path) -> list[RepositorySource]:
    specs: list[RepositorySource] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) not in {2, 3}:
                raise ValueError(f"Invalid repo spec on line {line_no}: {line}")
            name, url = fields[:2]
            ref = fields[2] if len(fields) == 3 else None
            specs.append(RepositorySource(name=name, url=url, ref=ref))
    return specs


def ensure_repo(spec: RepositorySource, target: Path, depth: int, force_fetch: bool) -> None:
    if target.exists():
        if force_fetch:
            run(["git", "-C", str(target), "fetch", "--depth", str(depth), "origin"])
            if spec.ref:
                run(["git", "-C", str(target), "checkout", spec.ref])
        print(f"exists {target}")
        return

    command = ["git", "clone", "--depth", str(depth), spec.url, str(target)]
    if spec.ref:
        command[2:2] = ["--branch", spec.ref]
    run(command)


def run(command: list[str]) -> None:
    print("+ " + " ".join(command))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
