#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.graph.edges import build_dependency_edges, write_dependency_edges
from dapacking.utils.io import read_documents


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build dependency_edges.jsonl from documents.jsonl.")
    parser.add_argument("--input", required=True, type=Path, help="Input documents JSONL.")
    parser.add_argument("--output", required=True, type=Path, help="Output dependency edges JSONL.")
    parser.add_argument("--min-score", type=float, default=0.11)
    parser.add_argument("--include-same-repo-only", action="store_true")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker processes by group.")
    parser.add_argument("--no-progress", action="store_true", help="Disable the group progress bar.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    try:
        if not args.input.is_file():
            raise FileNotFoundError(f"input documents file does not exist: {args.input}")
        print(
            f"[START] stage=hard_dependency input={args.input} "
            f"workers={args.workers}",
            flush=True,
        )
        print("[STAGE] load Document JSONL", flush=True)
        documents = read_documents(
            args.input,
            show_progress=not args.no_progress,
            progress_desc="hard dependency: read documents",
        )
        print(f"[STAGE] build hard edges documents={len(documents)}", flush=True)
        edges = build_dependency_edges(
            documents,
            min_score=args.min_score,
            include_same_repo_only=args.include_same_repo_only,
            workers=args.workers,
            show_progress=not args.no_progress,
        )
        print(f"[STAGE] write hard edges count={len(edges)}", flush=True)
        write_dependency_edges(
            args.output,
            edges,
            show_progress=not args.no_progress,
            progress_desc="write hard dependency edges",
        )
    except Exception as exc:
        print(
            f"[ERROR] stage=hard_dependency input={args.input} output={args.output} "
            f"workers={args.workers} error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise

    print(f"[DONE] documents={len(documents)}")
    print(f"[DONE] edges={len(edges)}")
    print(f"[DONE] workers={args.workers}")
    print(f"[DONE] elapsed_seconds={time.monotonic() - started:.1f}")
    print(f"[DONE] output={args.output}")


if __name__ == "__main__":
    main()
