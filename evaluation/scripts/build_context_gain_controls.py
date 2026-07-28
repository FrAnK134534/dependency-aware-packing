#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.graph.edges import read_dependency_edges
from dapacking.utils.io import read_documents, write_jsonl
from dapacking.utils.tokenization import configure_tokenizer
from dapacking.metrics.validation import ControlValidationConfig, build_control_validation_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build same-group non-edge and random cross-group context-gain controls."
    )
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--edges", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-examples-per-control", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-source-tokens", type=int, default=2048)
    parser.add_argument("--max-target-tokens", type=int, default=2048)
    parser.add_argument("--tokenizer", default="simple")
    parser.add_argument("--tokenizer-local-files-only", action="store_true")
    parser.add_argument("--tokenizer-trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.documents.is_file():
        raise FileNotFoundError(f"documents file does not exist: {args.documents}")
    if not args.edges.is_file():
        raise FileNotFoundError(f"edge file does not exist: {args.edges}")
    print(
        f"[START] stage=build_context_gain_controls documents={args.documents} "
        f"edges={args.edges}",
        flush=True,
    )
    print(f"[STAGE] configure tokenizer={args.tokenizer}", flush=True)
    configure_tokenizer(
        args.tokenizer,
        local_files_only=args.tokenizer_local_files_only,
        trust_remote_code=args.tokenizer_trust_remote_code,
    )
    print("[STAGE] load documents and edges", flush=True)
    documents = read_documents(
        args.documents,
        show_progress=True,
        progress_desc="context-gain controls: read documents",
    )
    edges = read_dependency_edges(
        args.edges,
        show_progress=True,
        progress_desc="context-gain controls: read edges",
    )
    print(
        f"[STAGE] build controls documents={len(documents)} edges={len(edges)}",
        flush=True,
    )
    records = build_control_validation_records(
        documents,
        edges,
        ControlValidationConfig(
            max_examples_per_control=args.max_examples_per_control,
            seed=args.seed,
            max_source_tokens=args.max_source_tokens,
            max_target_tokens=args.max_target_tokens,
        ),
        show_progress=True,
    )
    print(f"[STAGE] write controls={len(records)} output={args.output}", flush=True)
    write_jsonl(args.output, records)
    relation_counts = Counter(str(record["primary_relation"]) for record in records)
    print(f"[DONE] documents={len(documents)}")
    print(f"[DONE] edges={len(edges)}")
    print(f"[DONE] control_records={len(records)}")
    for relation, count in sorted(relation_counts.items()):
        print(f"[DONE] control.{relation}={count}")
    print(f"[DONE] output={args.output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(
            f"[ERROR] stage=build_context_gain_controls "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
