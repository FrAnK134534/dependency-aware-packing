#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.graph.edges import write_dependency_edges
from dapacking.utils.io import read_documents
from dapacking.graph.soft_dependency import SoftDependencyConfig, build_soft_dependency_edges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build rule-based soft dependency edges from documents.jsonl."
    )
    parser.add_argument("--documents", "--input", required=True, type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "dependency_graph" / "configs" / "relations" / "soft_rule_default.yaml",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker processes by group.")
    parser.add_argument("--no-progress", action="store_true", help="Disable the group progress bar.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    try:
        if not args.documents.is_file():
            raise FileNotFoundError(f"input documents file does not exist: {args.documents}")
        if not args.config.is_file():
            raise FileNotFoundError(f"soft dependency config does not exist: {args.config}")
        print(
            f"[START] stage=soft_dependency input={args.documents} "
            f"workers={args.workers} config={args.config}",
            flush=True,
        )
        print("[STAGE] load Document JSONL and soft-rule config", flush=True)
        documents = read_documents(
            args.documents,
            show_progress=not args.no_progress,
            progress_desc="soft dependency: read documents",
        )
        config = SoftDependencyConfig.from_mapping(_read_yaml(args.config))
        print(f"[STAGE] build soft edges documents={len(documents)}", flush=True)
        edges = build_soft_dependency_edges(
            documents,
            config,
            workers=args.workers,
            show_progress=not args.no_progress,
        )
        print(f"[STAGE] write soft edges count={len(edges)}", flush=True)
        write_dependency_edges(
            args.output,
            edges,
            show_progress=not args.no_progress,
            progress_desc="write soft dependency edges",
        )
    except Exception as exc:
        print(
            f"[ERROR] stage=soft_dependency input={args.documents} output={args.output} "
            f"workers={args.workers} config={args.config} "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise

    print(f"[DONE] documents={len(documents)}")
    print(f"[DONE] soft_edges={len(edges)}")
    print(f"[DONE] workers={args.workers}")
    print(f"[DONE] elapsed_seconds={time.monotonic() - started:.1f}")
    print(f"[DONE] output={args.output}")


def _read_yaml(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


if __name__ == "__main__":
    main()
