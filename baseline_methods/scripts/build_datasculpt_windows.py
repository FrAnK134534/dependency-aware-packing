#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.metrics.stats import summarize_packed_file
from dapacking.packing.datasculpt import DataSculptConfig, build_datasculpt_samples
from dapacking.utils.io import read_documents, write_samples
from dapacking.utils.tokenization import configure_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build training-ready windows with the single-node DataSculpt port."
    )
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--edges", type=Path, help="Optional; used only for post-hoc metrics.")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", default="Qwen/Qwen2.5-Coder-7B")
    parser.add_argument("--tokenizer-local-files-only", action="store_true")
    parser.add_argument("--tokenizer-trust-remote-code", action="store_true")
    parser.add_argument(
        "--embedding-backend",
        choices=("bge_m3", "test_hashing"),
        default="bge_m3",
        help="Use bge_m3 for every formal experiment; test_hashing is only for unit tests.",
    )
    parser.add_argument("--allow-test-embedding-backend", action="store_true")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--embedding-batch-size", type=int, default=4)
    parser.add_argument("--embedding-max-length", type=int, default=8192)
    parser.add_argument(
        "--devices",
        default="auto",
        help="Comma-separated devices such as cuda:0,cuda:1, or auto.",
    )
    parser.add_argument("--cluster-target-documents", type=int, default=256)
    parser.add_argument("--cluster-iterations", type=int, default=5)
    parser.add_argument("--cluster-epsilon", type=float, default=0.01)
    parser.add_argument("--no-reuse-embeddings", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.embedding_backend == "test_hashing" and not args.allow_test_embedding_backend:
        raise SystemExit(
            "test_hashing is only for local tests. Formal DataSculpt runs must use bge_m3. "
            "Pass --allow-test-embedding-backend only in a controlled smoke test."
        )

    configure_tokenizer(
        args.tokenizer,
        local_files_only=args.tokenizer_local_files_only,
        trust_remote_code=args.tokenizer_trust_remote_code,
    )
    documents = read_documents(args.documents)
    samples, report = build_datasculpt_samples(
        documents,
        DataSculptConfig(
            max_tokens=args.max_tokens,
            seed=args.seed,
            embedding_backend=args.embedding_backend,
            embedding_model=args.embedding_model,
            embedding_batch_size=args.embedding_batch_size,
            embedding_max_length=args.embedding_max_length,
            devices=args.devices,
            cluster_target_documents=args.cluster_target_documents,
            cluster_iterations=args.cluster_iterations,
            cluster_epsilon=args.cluster_epsilon,
            work_dir=args.work_dir,
            reuse_embeddings=not args.no_reuse_embeddings,
        ),
    )
    write_samples(args.output, samples)

    print(f"documents={report['documents']}")
    print(f"clusters={report['clusters']}")
    print(f"windows={report['windows']}")
    print(f"average_utilization={report['average_utilization']}")
    print(f"output={args.output}")

    if args.summary:
        summary = summarize_packed_file(args.output, args.edges)
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        row = summary.to_row()
        with args.summary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        print(f"summary={args.summary}")


if __name__ == "__main__":
    main()
