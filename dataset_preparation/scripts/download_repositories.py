#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from tqdm.auto import tqdm


@dataclass(frozen=True)
class RepositorySource:
    name: str
    url: str
    ref: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download repositories from a TSV source list."
    )
    parser.add_argument(
        "--input",
        required=True,
        action="append",
        type=Path,
        help="TSV file: name, url, optional ref. Repeat to download multiple lists.",
    )
    parser.add_argument(
        "--repo-dir",
        default=Path("dataset_preparation/downloaded_repositories"),
        type=Path,
    )
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Optional first-N repo limit for smoke tests.")
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent repository downloads. Use 4-8 on the server.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=3,
        help="Maximum clone/fetch attempts per repository.",
    )
    parser.add_argument(
        "--retry-backoff-seconds",
        type=float,
        default=5.0,
        help="Initial retry delay. Later retries use exponential backoff.",
    )
    parser.add_argument(
        "--failure-report",
        type=Path,
        help="TSV failure report. Defaults to <repo-dir>/download_failures.tsv.",
    )
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--force-fetch", action="store_true", help="Fetch existing repositories.")
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.max_attempts <= 0:
        parser.error("--max-attempts must be positive")
    if args.retry_backoff_seconds < 0:
        parser.error("--retry-backoff-seconds must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    specs = read_repo_specs(args.input)
    if args.limit:
        specs = specs[: args.limit]

    args.repo_dir.mkdir(parents=True, exist_ok=True)
    failure_report = args.failure_report or args.repo_dir / "download_failures.tsv"
    statuses = {"cloned": 0, "existing": 0, "fetched": 0}
    failures: list[tuple[RepositorySource, int, str]] = []
    started = time.monotonic()

    print(
        f"[START] stage=download_repositories sources={len(args.input)} "
        f"repositories={len(specs)} workers={args.workers} "
        f"max_attempts={args.max_attempts}",
        flush=True,
    )

    with ThreadPoolExecutor(max_workers=min(args.workers, max(len(specs), 1))) as executor:
        futures = {
            executor.submit(
                ensure_repo_with_retry,
                spec,
                args.repo_dir / spec.name,
                args.depth,
                args.force_fetch,
                args.max_attempts,
                args.retry_backoff_seconds,
            ): spec
            for spec in specs
        }
        with tqdm(
            total=len(futures),
            desc="download repositories",
            unit="repo",
            disable=args.no_progress,
            dynamic_ncols=True,
            mininterval=1.0,
        ) as progress:
            for future in as_completed(futures):
                spec = futures[future]
                try:
                    status, _attempts = future.result()
                    statuses[status] += 1
                except RepositoryDownloadError as exc:
                    failures.append((spec, exc.attempts, str(exc)))
                    tqdm.write(
                        f"[ERROR] repo={spec.name} attempts={exc.attempts} "
                        f"error={exc}",
                        file=sys.stderr,
                    )
                progress.update()
                progress.set_postfix(
                    available=sum(statuses.values()),
                    failed=len(failures),
                    refresh=False,
                )

    elapsed = time.monotonic() - started
    print(f"[DONE] requested_repositories={len(specs)}")
    print(f"[DONE] available_repositories={sum(statuses.values())}")
    print(
        f"[DONE] cloned={statuses['cloned']} existing={statuses['existing']} "
        f"fetched={statuses['fetched']} failures={len(failures)}"
    )
    print(f"[DONE] elapsed_seconds={elapsed:.1f}")
    print(f"[DONE] repository_dir={args.repo_dir}")

    if failures:
        write_failure_report(failure_report, failures)
        print(
            f"[ERROR] {len(failures)} repositories still failed after retries. "
            f"See {failure_report} and rerun the same command.",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(1)
    if failure_report.exists():
        failure_report.unlink()
    print("[DONE] all repositories are available", flush=True)


def read_repo_specs(paths: Path | list[Path]) -> list[RepositorySource]:
    source_paths = [paths] if isinstance(paths, Path) else paths
    specs: list[RepositorySource] = []
    by_name: dict[str, RepositorySource] = {}
    by_url: dict[str, RepositorySource] = {}
    for path in source_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split()
                if len(fields) not in {2, 3}:
                    raise ValueError(f"Invalid repo spec in {path}:{line_no}: {line}")
                name, url = fields[:2]
                ref = fields[2] if len(fields) == 3 else None
                spec = RepositorySource(name=name, url=url, ref=ref)
                if name in by_name:
                    if by_name[name] != spec:
                        raise ValueError(f"Conflicting repository name across inputs: {name}")
                    continue
                if url in by_url:
                    if by_url[url] != spec:
                        raise ValueError(f"Conflicting repository URL across inputs: {url}")
                    continue
                by_name[name] = spec
                by_url[url] = spec
                specs.append(spec)
    return specs


class RepositoryDownloadError(RuntimeError):
    def __init__(self, spec: RepositorySource, attempts: int, cause: Exception):
        super().__init__(_format_download_error(cause))
        self.spec = spec
        self.attempts = attempts


def ensure_repo_with_retry(
    spec: RepositorySource,
    target: Path,
    depth: int,
    force_fetch: bool,
    max_attempts: int,
    retry_backoff_seconds: float,
) -> tuple[str, int]:
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return ensure_repo(spec, target, depth, force_fetch), attempt
        except (OSError, subprocess.CalledProcessError) as exc:
            last_error = exc
            _remove_incomplete_repository(target)
            if attempt >= max_attempts:
                break
            delay = retry_backoff_seconds * (2 ** (attempt - 1))
            tqdm.write(
                f"[RETRY] repo={spec.name} attempt={attempt}/{max_attempts} "
                f"next_attempt={attempt + 1} delay_seconds={delay:.1f} "
                f"error={type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            time.sleep(delay)
    assert last_error is not None
    raise RepositoryDownloadError(spec, max_attempts, last_error)


def ensure_repo(
    spec: RepositorySource,
    target: Path,
    depth: int,
    force_fetch: bool,
) -> str:
    if target.exists():
        if not _is_valid_repository(target):
            raise OSError(f"existing path is not a valid Git repository: {target}")
        if force_fetch:
            run(["git", "-C", str(target), "fetch", "--depth", str(depth), "origin"])
            if spec.ref:
                run(["git", "-C", str(target), "checkout", spec.ref])
            return "fetched"
        return "existing"

    command = ["git", "clone", "--depth", str(depth), spec.url, str(target)]
    if spec.ref:
        command[2:2] = ["--branch", spec.ref]
    run(command)
    if not _is_valid_repository(target):
        raise OSError(f"clone completed without a valid Git repository: {target}")
    return "cloned"


def run(command: list[str]) -> None:
    subprocess.run(command, check=True, capture_output=True, text=True)


def _is_valid_repository(target: Path) -> bool:
    if not target.is_dir():
        return False
    worktree = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
    )
    if worktree.returncode != 0 or worktree.stdout.strip() != "true":
        return False
    head = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "--verify", "HEAD"],
        capture_output=True,
        text=True,
    )
    return head.returncode == 0


def _remove_incomplete_repository(target: Path) -> None:
    if target.exists() and not _is_valid_repository(target):
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()


def _format_download_error(error: Exception) -> str:
    if isinstance(error, subprocess.CalledProcessError):
        detail = (error.stderr or error.stdout or "").strip()
        if detail:
            return f"command exited {error.returncode}: {detail}"
    return f"{type(error).__name__}: {error}"


def write_failure_report(
    path: Path,
    failures: list[tuple[RepositorySource, int, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["name", "url", "ref", "attempts", "error"])
        for spec, attempts, message in failures:
            writer.writerow([spec.name, spec.url, spec.ref or "", attempts, message])


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(
            f"[ERROR] stage=download_repositories "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
