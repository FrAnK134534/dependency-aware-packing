#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    documents = read_documents(args.documents)
    config = SoftDependencyConfig.from_mapping(_read_yaml(args.config))
    edges = build_soft_dependency_edges(documents, config, workers=args.workers)
    write_dependency_edges(args.output, edges)
    print(f"documents={len(documents)}")
    print(f"soft_edges={len(edges)}")
    print(f"workers={args.workers}")
    print(f"output={args.output}")


def _read_yaml(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


if __name__ == "__main__":
    main()
