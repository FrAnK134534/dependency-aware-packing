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
from dapacking.metrics.code_tasks import CodeTaskBuildConfig, build_code_tasks
from dapacking.utils.io import read_documents, write_jsonl
from dapacking.utils.tokenization import configure_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build fixed code-domain completion, dependency-retrieval, and "
            "synthetic code-needle tasks from held-out repositories."
        )
    )
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--edges", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--task-types",
        default="cross_file_completion,dependency_retrieval,code_needle",
    )
    parser.add_argument("--max-seq-length", type=int, choices=(8192, 16384), required=True)
    parser.add_argument("--max-examples-per-relation", type=int, default=50)
    parser.add_argument("--completion-lines", type=int, default=8)
    parser.add_argument("--completion-max-new-tokens", type=int, default=256)
    parser.add_argument("--retrieval-distractors", type=int, default=3)
    parser.add_argument("--needle-examples-per-depth", type=int, default=20)
    parser.add_argument("--needle-depths", default="0.1,0.5,0.9")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", default="simple")
    parser.add_argument("--tokenizer-local-files-only", action="store_true")
    parser.add_argument("--tokenizer-trust-remote-code", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.documents.is_file():
        raise FileNotFoundError(f"documents file does not exist: {args.documents}")
    if not args.edges.is_file():
        raise FileNotFoundError(f"edges file does not exist: {args.edges}")
    task_types = tuple(value.strip() for value in args.task_types.split(",") if value.strip())
    depths = tuple(float(value) for value in args.needle_depths.split(",") if value.strip())
    configure_tokenizer(
        args.tokenizer,
        local_files_only=args.tokenizer_local_files_only,
        trust_remote_code=args.tokenizer_trust_remote_code,
    )
    documents = read_documents(args.documents)
    edges = read_dependency_edges(args.edges)
    tasks = build_code_tasks(
        documents,
        edges,
        task_types=task_types,
        config=CodeTaskBuildConfig(
            max_seq_length=args.max_seq_length,
            max_examples_per_relation=args.max_examples_per_relation,
            completion_lines=args.completion_lines,
            completion_max_new_tokens=args.completion_max_new_tokens,
            retrieval_distractors=args.retrieval_distractors,
            needle_examples_per_depth=args.needle_examples_per_depth,
            needle_depths=depths,
            seed=args.seed,
        ),
    )
    if not tasks:
        raise ValueError("No code tasks could be built from the supplied held-out data.")
    counts = Counter(task.task_type for task in tasks)
    missing = [task_type for task_type in task_types if counts[task_type] == 0]
    if missing:
        raise ValueError(
            "Requested task types produced no records; inspect held-out documents and edges: "
            + ", ".join(missing)
        )
    write_jsonl(args.output, (task.to_json() for task in tasks))
    print(f"documents={len(documents)}")
    print(f"edges={len(edges)}")
    print(f"tasks={len(tasks)}")
    for task_type, count in sorted(counts.items()):
        print(f"task.{task_type}={count}")
    for task_type in sorted(counts):
        prompt_lengths = [
            int(task.metadata.get("actual_prompt_tokens", 0))
            for task in tasks
            if task.task_type == task_type
            and int(task.metadata.get("actual_prompt_tokens", 0)) > 0
        ]
        if prompt_lengths:
            print(f"task.{task_type}.prompt_tokens.min={min(prompt_lengths)}")
            print(f"task.{task_type}.prompt_tokens.max={max(prompt_lengths)}")
            print(
                f"task.{task_type}.prompt_tokens.mean="
                f"{sum(prompt_lengths) / len(prompt_lengths):.1f}"
            )
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
