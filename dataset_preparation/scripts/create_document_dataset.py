#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.data.repository_documents import (
    DocumentBuildConfig,
    build_documents_from_repositories,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create documents.jsonl from local repositories.")
    parser.add_argument(
        "--repositories-dir",
        required=True,
        type=Path,
        help="Directory containing downloaded repositories.",
    )
    parser.add_argument(
        "--repository-source",
        required=True,
        action="append",
        type=Path,
        help="TSV source list selecting repositories. Repeat to combine multiple lists.",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output documents JSONL path.")
    parser.add_argument("--max-file-bytes", type=int, default=1_000_000)
    parser.add_argument(
        "--max-docs-per-repo",
        type=int,
        help="Optional cap to keep large repositories from dominating pilot experiments.",
    )
    parser.add_argument("--include-unknown", action="store_true")
    parser.add_argument(
        "--failure-report",
        type=Path,
        help="TSV failure report. Defaults to <output>.failures.tsv.",
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_roots = resolve_repository_roots(args.repositories_dir, args.repository_source)
    config = DocumentBuildConfig(
        max_file_bytes=args.max_file_bytes,
        include_unknown=args.include_unknown,
        max_docs_per_repo=args.max_docs_per_repo,
    )
    failure_report = args.failure_report or args.output.with_suffix(
        args.output.suffix + ".failures.tsv"
    )
    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
    failures: list[tuple[str, str]] = []
    document_count = 0
    started = time.monotonic()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output.unlink(missing_ok=True)
    print(
        f"[START] stage=create_document_dataset repositories={len(repo_roots)} "
        f"cap={args.max_docs_per_repo or 'none'} output={args.output}",
        flush=True,
    )
    try:
        with temporary_output.open("w", encoding="utf-8") as handle:
            with tqdm(
                repo_roots,
                desc="build repository documents",
                unit="repo",
                disable=args.no_progress,
                dynamic_ncols=True,
                mininterval=1.0,
            ) as progress:
                for repository in progress:
                    try:
                        documents = build_documents_from_repositories([repository], config)
                        for document in documents:
                            handle.write(
                                json.dumps(document.to_json(), ensure_ascii=False) + "\n"
                            )
                        document_count += len(documents)
                    except Exception as exc:
                        failures.append(
                            (repository.name, f"{type(exc).__name__}: {exc}")
                        )
                        tqdm.write(
                            f"[ERROR] repo={repository.name} "
                            f"error={type(exc).__name__}: {exc}",
                            file=sys.stderr,
                        )
                    progress.set_postfix(
                        documents=document_count,
                        failures=len(failures),
                        refresh=False,
                    )
    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise

    if failures:
        write_failure_report(failure_report, failures)
        temporary_output.unlink(missing_ok=True)
        print(
            f"[ERROR] stage=create_document_dataset failed_repositories={len(failures)} "
            f"failure_report={failure_report}; final output was not replaced",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(1)
    if document_count == 0:
        temporary_output.unlink(missing_ok=True)
        raise SystemExit("[ERROR] no documents were generated")

    temporary_output.replace(args.output)
    failure_report.unlink(missing_ok=True)
    elapsed = time.monotonic() - started
    print(f"[DONE] repositories={len(repo_roots)}")
    print(f"[DONE] documents={document_count}")
    print(f"[DONE] elapsed_seconds={elapsed:.1f}")
    print(f"[DONE] output={args.output}")


def resolve_repository_roots(
    repositories_dir: Path,
    source_paths: Path | list[Path],
) -> list[Path]:
    paths = [source_paths] if isinstance(source_paths, Path) else source_paths
    roots: list[Path] = []
    missing: list[Path] = []
    seen_sources: dict[str, str] = {}
    seen_urls: dict[str, str] = {}

    for source_path in paths:
        with source_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split()
                if len(fields) not in {2, 3}:
                    raise ValueError(
                        f"Invalid repository source in {source_path}:{line_no}: {line}"
                    )
                name, url = fields[:2]
                if name in seen_sources:
                    if seen_sources[name] != url:
                        raise ValueError(
                            f"Conflicting repository name across source lists: {name}"
                        )
                    continue
                if url in seen_urls:
                    continue
                seen_sources[name] = url
                seen_urls[url] = name

                root = repositories_dir / name
                if root.is_dir():
                    roots.append(root)
                else:
                    missing.append(root)

    if missing:
        preview = "\n".join(f"- {path}" for path in missing[:10])
        remainder = len(missing) - 10
        suffix = f"\n- ... and {remainder} more" if remainder > 0 else ""
        raise FileNotFoundError(
            f"Missing {len(missing)} repositories from the requested source lists:\n"
            f"{preview}{suffix}\nRerun download_repositories.py before building documents."
        )
    if not roots:
        raise ValueError("No repositories found in the requested source lists")
    return roots


def write_failure_report(path: Path, failures: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["repository", "error"])
        writer.writerows(failures)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(
            f"[ERROR] stage=create_document_dataset "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
