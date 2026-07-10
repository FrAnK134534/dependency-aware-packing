#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.utils.io import read_documents, write_samples
from dapacking.packing.packers import PackingConfig, build_packer
from dapacking.graph.relation_config import load_relation_config
from dapacking.metrics.stats import summarize_packed_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate multiple packing baselines from one document file.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--methods",
        default=(
            "random,length_aware,same_repo,bm25,semantic,datasculpt_lite,"
            "dependency_aware_full_graph,dependency_aware_hard_then_token_fit,"
            "dependency_aware_hard_then_weak_then_token_fit,"
            "dependency_aware_hard_only,"
            "dependency_aware_high_precision_hard_only,"
            "dependency_aware_high_precision_same_docs_random_order,"
            "dependency_aware_high_precision_same_docs_reverse_order,"
            "dependency_aware_soft_rule_only,"
            "dependency_aware_soft_structure_only,"
            "dependency_aware_hard_plus_soft_rule,"
            "dependency_aware_hard_gate_semantic_fill,"
            "dependency_aware_hard_gate_soft_fill,"
            "dependency_aware_hard_gate_soft_fill_no_redundancy,"
            "dependency_aware_selective_hard_gate_soft_fill,"
            "dependency_aware_selective_hard_gate_soft_fill_no_redundancy,"
            "dependency_aware_hard_plus_soft_same_docs_random_order,"
            "dependency_aware_hard_plus_soft_same_docs_reverse_order"
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-dependency-score", type=float, default=0.11)
    parser.add_argument("--min-similarity-score", type=float, default=0.01)
    parser.add_argument("--candidate-pool-size", type=int, default=80)
    parser.add_argument("--redundancy-threshold", type=float, default=0.72)
    parser.add_argument(
        "--tokenizer",
        default="simple",
        help="Tokenizer name/path for training-grade counting. Use 'simple' for the built-in tokenizer.",
    )
    parser.add_argument(
        "--tokenizer-local-files-only",
        action="store_true",
        help="Load the HuggingFace tokenizer from local cache/files only.",
    )
    parser.add_argument(
        "--tokenizer-trust-remote-code",
        action="store_true",
        help="Allow custom tokenizer code when loading from HuggingFace.",
    )
    parser.add_argument("--edges", type=Path, help="Optional edge file for summary coverage metrics.")
    parser.add_argument(
        "--relation-config",
        type=Path,
        help="Optional relation YAML used for allowed dependency labels.",
    )
    parser.add_argument("--summary", type=Path, help="Optional summary CSV path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    documents = read_documents(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    relation_config = load_relation_config(args.relation_config) if args.relation_config else None

    summaries = []
    for method in methods:
        output_path = args.output_dir / f"{method}_{args.max_tokens}.jsonl"
        if method == "datasculpt_original":
            _run_datasculpt_original(args, output_path)
            summary = summarize_packed_file(output_path, args.edges)
            summaries.append(summary)
            print(
                f"method={method} samples={summary.samples} tokens={summary.total_tokens} "
                f"avg_dep={summary.avg_dependency_score:.4f} output={output_path}",
                flush=True,
            )
            continue

        packer = build_packer(
            PackingConfig(
                method=method,
                max_tokens=args.max_tokens,
                seed=args.seed,
                min_dependency_score=args.min_dependency_score,
                min_similarity_score=args.min_similarity_score,
                candidate_pool_size=args.candidate_pool_size,
                redundancy_threshold=args.redundancy_threshold,
                tokenizer_name=args.tokenizer,
                tokenizer_local_files_only=args.tokenizer_local_files_only,
                tokenizer_trust_remote_code=args.tokenizer_trust_remote_code,
                dependency_edges_path=str(args.edges) if args.edges else None,
                allowed_dependency_labels=relation_config.allowed_relations if relation_config else None,
            )
        )
        samples = packer.pack(documents)
        write_samples(output_path, samples)
        summary = summarize_packed_file(output_path, args.edges)
        summaries.append(summary)
        print(
            f"method={method} samples={summary.samples} tokens={summary.total_tokens} "
            f"avg_dep={summary.avg_dependency_score:.4f} output={output_path}",
            flush=True,
        )

    if args.summary:
        import csv

        args.summary.parent.mkdir(parents=True, exist_ok=True)
        rows = [summary.to_row() for summary in summaries]
        with args.summary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"summary={args.summary}", flush=True)


def _run_datasculpt_original(args: argparse.Namespace, output_path: Path) -> None:
    if args.edges is None:
        empty_edges = args.output_dir / "_datasculpt_original_empty_edges.jsonl"
        empty_edges.write_text("", encoding="utf-8")
        edges_path = empty_edges
    else:
        edges_path = args.edges

    env = os.environ.copy()
    env.setdefault("TOKENIZER", args.tokenizer)
    if args.tokenizer_local_files_only:
        env["TOKENIZER_LOCAL_FILES_ONLY"] = "1"
    env.setdefault("DATASCULPT_BACKEND", "local")

    subprocess.run(
        [
            "bash",
            "baseline_methods/scripts/run_datasculpt_original.sh",
            str(args.input),
            str(edges_path),
            str(args.output_dir),
            "baseline_methods/DataSculpt",
            str(args.max_tokens),
        ],
        check=True,
        env=env,
    )

    if not output_path.exists():
        raise SystemExit(f"DataSculpt output was not produced: {output_path}")


if __name__ == "__main__":
    main()
