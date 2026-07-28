#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from tqdm.auto import tqdm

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
        description=(
            "Build controlled training windows with paper-faithful DataSculpt "
            "Algorithms 1 and 2."
        )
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
    parser.add_argument("--density-shard-size", type=int, default=5000)
    parser.add_argument("--cluster-delta", type=float, default=0.5)
    parser.add_argument("--cluster-iterations", type=int, default=5)
    parser.add_argument("--cluster-epsilon", type=float, default=0.5)
    parser.add_argument(
        "--search-backend",
        choices=("faiss_hnsw", "numpy_exact"),
        default="faiss_hnsw",
        help="Formal runs use faiss_hnsw; numpy_exact is for small parity tests.",
    )
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--hnsw-ef-construction", type=int, default=40)
    parser.add_argument("--hnsw-ef-search", type=int, default=16)
    parser.add_argument("--hnsw-threads", type=int, default=1)
    parser.add_argument(
        "--allocation-objective",
        choices=("paper_additive", "released_product"),
        default="paper_additive",
        help=(
            "paper_additive implements Algorithm 2. released_product is only "
            "for compatibility with the public artifact."
        ),
    )
    parser.add_argument("--allocation-alpha", type=float, default=1.0)
    parser.add_argument("--allocation-beta", type=float, default=1.0)
    parser.add_argument("--allocation-lambda", type=float, default=1.0)
    parser.add_argument("--no-reuse-embeddings", action="store_true")
    parser.add_argument(
        "--require-controlled-training-eligible",
        action="store_true",
        help="Fail instead of writing windows when the run is not eligible for comparison.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable DataSculpt progress bars.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    if not args.documents.is_file():
        raise FileNotFoundError(f"Document JSONL does not exist: {args.documents}")
    if args.embedding_backend == "test_hashing" and not args.allow_test_embedding_backend:
        raise ValueError(
            "test_hashing is only for local tests. Formal DataSculpt runs must use bge_m3. "
            "Pass --allow-test-embedding-backend only in a controlled smoke test."
        )

    print(
        f"[START] stage=datasculpt_original documents={args.documents} "
        f"output={args.output} work_dir={args.work_dir}",
        flush=True,
    )
    print(
        f"[STAGE] configure tokenizer={args.tokenizer} "
        f"embedding_model={args.embedding_model} devices={args.devices}",
        flush=True,
    )
    configure_tokenizer(
        args.tokenizer,
        local_files_only=args.tokenizer_local_files_only,
        trust_remote_code=args.tokenizer_trust_remote_code,
    )
    print("[STAGE] load Document JSONL", flush=True)
    documents = read_documents(
        args.documents,
        show_progress=not args.no_progress,
        progress_desc="datasculpt_original: read documents",
    )
    if not documents:
        raise ValueError(f"Document JSONL is empty: {args.documents}")
    print(
        f"[STAGE] build DataSculpt windows documents={len(documents)} "
        f"embedding_backend={args.embedding_backend} search_backend={args.search_backend}",
        flush=True,
    )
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
            density_shard_size=args.density_shard_size,
            cluster_delta=args.cluster_delta,
            cluster_iterations=args.cluster_iterations,
            cluster_epsilon=args.cluster_epsilon,
            search_backend=args.search_backend,
            hnsw_m=args.hnsw_m,
            hnsw_ef_construction=args.hnsw_ef_construction,
            hnsw_ef_search=args.hnsw_ef_search,
            hnsw_threads=args.hnsw_threads,
            allocation_objective=args.allocation_objective,
            allocation_alpha=args.allocation_alpha,
            allocation_beta=args.allocation_beta,
            allocation_lambda=args.allocation_lambda,
            work_dir=args.work_dir,
            reuse_embeddings=not args.no_reuse_embeddings,
            show_progress=not args.no_progress,
        ),
    )
    if not samples:
        raise RuntimeError(
            "DataSculpt produced zero windows. Check segmentation, context length, "
            "embedding output, and clustering settings."
        )
    if (
        args.require_controlled_training_eligible
        and not report["controlled_training_eligible"]
    ):
        issues = "; ".join(report["controlled_training_eligibility_issues"])
        raise RuntimeError(
            "DataSculpt output is not eligible for the controlled training comparison: "
            f"{issues}"
        )
    print(f"[STAGE] write DataSculpt windows count={len(samples)}", flush=True)
    write_samples(
        args.output,
        tqdm(
            samples,
            desc="datasculpt_original: write windows",
            unit="window",
            disable=args.no_progress,
            dynamic_ncols=True,
            mininterval=1.0,
        ),
    )

    print(f"[DONE] documents={report['documents']}")
    print(f"[DONE] clusters={report['clusters']}")
    print(f"[DONE] windows={report['windows']}")
    print(f"[DONE] average_utilization={report['average_utilization']}")
    print(f"[DONE] paper_baseline_eligible={report['paper_baseline_eligible']}")
    if report["paper_baseline_eligibility_issues"]:
        print(
            "[WARN] paper_baseline_eligibility_issues="
            + "; ".join(report["paper_baseline_eligibility_issues"])
        )
    print(f"[DONE] controlled_training_eligible={report['controlled_training_eligible']}")
    if report["controlled_training_eligibility_issues"]:
        print(
            "[WARN] controlled_training_eligibility_issues="
            + "; ".join(report["controlled_training_eligibility_issues"])
        )
    print(f"[DONE] output={args.output}")

    if args.summary:
        print(f"[STAGE] summarize DataSculpt windows output={args.summary}", flush=True)
        summary = summarize_packed_file(
            args.output,
            args.edges,
            show_progress=not args.no_progress,
            progress_desc="datasculpt_original: summarize",
        )
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        row = summary.to_row()
        with args.summary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        print(f"[DONE] summary={args.summary}")
    print(f"[DONE] elapsed_seconds={time.monotonic() - started:.1f}", flush=True)


def _entrypoint() -> None:
    try:
        main()
    except Exception as exc:
        print(
            f"[ERROR] stage=datasculpt_original "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise


if __name__ == "__main__":
    _entrypoint()
