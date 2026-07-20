#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.data.repository_documents import (
    DocumentBuildConfig,
    build_documents_from_repositories,
)
from dapacking.utils.io import write_documents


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
        type=Path,
        help="TSV source list whose repository names select directories to process.",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output documents JSONL path.")
    parser.add_argument("--max-file-bytes", type=int, default=1_000_000)
    parser.add_argument(
        "--max-docs-per-repo",
        type=int,
        help="Optional cap to keep large repositories from dominating pilot experiments.",
    )
    parser.add_argument("--include-unknown", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_roots = resolve_repository_roots(args.repositories_dir, args.repository_source)

    documents = build_documents_from_repositories(
        repo_roots,
        DocumentBuildConfig(
            max_file_bytes=args.max_file_bytes,
            include_unknown=args.include_unknown,
            max_docs_per_repo=args.max_docs_per_repo,
        ),
    )
    write_documents(args.output, documents)
    print(f"repos={len(repo_roots)}")
    print(f"documents={len(documents)}")
    print(f"output={args.output}")


def resolve_repository_roots(repositories_dir: Path, source_path: Path) -> list[Path]:
    roots: list[Path] = []
    missing: list[Path] = []
    seen_names: set[str] = set()

    with source_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) not in {2, 3}:
                raise ValueError(f"Invalid repository source on line {line_no}: {line}")
            name = fields[0]
            if name in seen_names:
                raise ValueError(f"Duplicate repository name on line {line_no}: {name}")
            seen_names.add(name)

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
            f"Missing {len(missing)} repositories listed in {source_path}:\n{preview}{suffix}"
        )
    if not roots:
        raise ValueError(f"No repositories found in source list: {source_path}")
    return roots


if __name__ == "__main__":
    main()
