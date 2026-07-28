#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.utils.io import read_documents, write_samples
from dapacking.packing.packers import PackingConfig, available_packing_methods, build_packer
from dapacking.graph.relation_config import load_relation_config
from dapacking.metrics.stats import summarize_packed_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate multiple packing baselines from one document file.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--methods",
        default=(
            "random,length_aware,same_repo,bm25,semantic,datasculpt_original,"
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
    parser.add_argument(
        "--method-workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help=(
            "Packing methods to run concurrently. Defaults to at most 4 CPU processes; "
            "concurrent ordinary methods keep separate progress-bar rows."
        ),
    )
    parser.add_argument(
        "--intra-method-workers",
        type=int,
        default=1,
        help=(
            "Workers inside each ordinary packing method (1-16). Document preparation "
            "uses ordered threads; BM25 and semantic additionally pack repositories in "
            "separate processes before deterministic global merging."
        ),
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable packing progress bars.")
    parser.add_argument(
        "--progress-heartbeat-seconds",
        type=float,
        default=60.0,
        help=(
            "When methods run in parallel, print the active methods and elapsed time "
            "at this interval so a long method does not look stalled."
        ),
    )
    return parser.parse_args()


@dataclass(frozen=True)
class PackingJob:
    method: str
    input_path: Path
    output_dir: Path
    max_tokens: int
    seed: int
    min_dependency_score: float
    min_similarity_score: float
    candidate_pool_size: int
    redundancy_threshold: float
    tokenizer: str
    tokenizer_local_files_only: bool
    tokenizer_trust_remote_code: bool
    intra_method_workers: int
    edges_path: Path | None
    allowed_dependency_labels: tuple[str, ...] | None
    show_progress: bool
    progress_position: int

    @property
    def output_path(self) -> Path:
        return self.output_dir / f"{self.method}_{self.max_tokens}.jsonl"


@dataclass(frozen=True)
class PackingJobResult:
    method: str
    output_path: Path
    elapsed_seconds: float
    summary_row: dict[str, Any]


def main() -> None:
    args = parse_args()
    methods = _validate_inputs(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    relation_config = load_relation_config(args.relation_config) if args.relation_config else None
    effective_workers = min(args.method_workers, len(methods))
    inner_progress = not args.no_progress
    jobs = [
        PackingJob(
            method=method,
            input_path=args.input,
            output_dir=args.output_dir,
            max_tokens=args.max_tokens,
            seed=args.seed,
            min_dependency_score=args.min_dependency_score,
            min_similarity_score=args.min_similarity_score,
            candidate_pool_size=args.candidate_pool_size,
            redundancy_threshold=args.redundancy_threshold,
            tokenizer=args.tokenizer,
            tokenizer_local_files_only=args.tokenizer_local_files_only,
            tokenizer_trust_remote_code=args.tokenizer_trust_remote_code,
            intra_method_workers=args.intra_method_workers,
            edges_path=args.edges,
            allowed_dependency_labels=(
                relation_config.allowed_relations if relation_config else None
            ),
            show_progress=inner_progress,
            progress_position=index if effective_workers > 1 else 1,
        )
        for index, method in enumerate(methods)
    ]

    _print_progress_message(
        f"[START] stage=packing_matrix methods={len(methods)} "
        f"method_workers={effective_workers} "
        f"intra_method_workers={args.intra_method_workers} "
        f"input={args.input} output_dir={args.output_dir}",
        show_progress=not args.no_progress,
    )
    results, failures = _run_packing_jobs(
        jobs,
        workers=effective_workers,
        show_progress=not args.no_progress,
        heartbeat_seconds=args.progress_heartbeat_seconds,
    )

    ordered_results = [results[method] for method in methods if method in results]
    if failures:
        partial_summary = None
        if args.summary and ordered_results:
            partial_summary = args.summary.with_name(
                f"{args.summary.stem}.partial{args.summary.suffix or '.csv'}"
            )
            _write_summary(partial_summary, [result.summary_row for result in ordered_results])
            print(f"[WARN] partial_summary={partial_summary}", file=sys.stderr, flush=True)
        failure_text = "; ".join(
            f"{method}: {type(error).__name__}: {error}"
            for method, error in failures.items()
        )
        raise RuntimeError(
            "packing matrix failed; successful method outputs were kept. "
            f"Failures: {failure_text}"
        )

    if args.summary:
        _write_summary(args.summary, [result.summary_row for result in ordered_results])
        print(f"[DONE] summary={args.summary}", flush=True)


def _validate_inputs(args: argparse.Namespace) -> list[str]:
    if not args.input.is_file():
        raise FileNotFoundError(f"input documents file does not exist: {args.input}")
    if args.edges is not None and not args.edges.is_file():
        raise FileNotFoundError(f"dependency edge file does not exist: {args.edges}")
    if args.relation_config is not None and not args.relation_config.is_file():
        raise FileNotFoundError(f"relation config does not exist: {args.relation_config}")
    if args.method_workers < 1:
        raise ValueError(f"method_workers must be at least 1, got {args.method_workers}")
    if not 1 <= args.intra_method_workers <= 16:
        raise ValueError(
            "intra_method_workers must be between 1 and 16, got "
            f"{args.intra_method_workers}"
        )
    if args.progress_heartbeat_seconds <= 0:
        raise ValueError(
            "progress heartbeat must be greater than zero, got "
            f"{args.progress_heartbeat_seconds}"
        )

    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    if not methods:
        raise ValueError("at least one packing method is required")
    duplicates = sorted({method for method in methods if methods.count(method) > 1})
    if duplicates:
        raise ValueError(f"duplicate packing methods would overwrite outputs: {duplicates}")
    available = set(available_packing_methods()) | {"datasculpt_original"}
    unknown = sorted(set(methods) - available)
    if unknown:
        raise ValueError(
            f"unknown packing methods: {unknown}. Available: {', '.join(sorted(available))}"
        )
    return methods


def _run_packing_jobs(
    jobs: list[PackingJob],
    *,
    workers: int,
    show_progress: bool,
    heartbeat_seconds: float,
) -> tuple[dict[str, PackingJobResult], dict[str, Exception]]:
    results: dict[str, PackingJobResult] = {}
    failures: dict[str, Exception] = {}
    with tqdm(
        total=len(jobs),
        desc="packing methods",
        unit="method",
        disable=not show_progress or workers > 1,
        dynamic_ncols=True,
        position=0,
        mininterval=1.0,
    ) as progress:
        if workers == 1:
            for job in jobs:
                progress.set_postfix_str(job.method, refresh=True)
                _print_progress_message(
                    f"[START] method={job.method} output={job.output_path}",
                    show_progress=show_progress,
                )
                try:
                    result = _run_packing_job(job)
                except Exception as exc:
                    failures[job.method] = exc
                    _report_method_error(job, exc, show_progress)
                else:
                    results[job.method] = result
                    _report_method_success(result, show_progress)
                progress.update()
            return results, failures

        executor_kwargs: dict[str, Any] = {}
        if show_progress:
            progress_lock = multiprocessing.RLock()
            tqdm.set_lock(progress_lock)
            executor_kwargs = {
                "initializer": _initialize_progress_worker,
                "initargs": (progress_lock,),
            }
        with ProcessPoolExecutor(max_workers=workers, **executor_kwargs) as executor:
            futures = {}
            for job in jobs:
                futures[executor.submit(_run_packing_job, job)] = job

            pending = set(futures)
            parallel_started = time.perf_counter()
            while pending:
                done, pending = wait(
                    pending,
                    timeout=heartbeat_seconds if show_progress else None,
                    return_when=FIRST_COMPLETED,
                )
                if not done:
                    active_methods = ",".join(sorted(futures[future].method for future in pending))
                    _print_progress_message(
                        f"[PROGRESS] stage=packing_matrix active_methods={active_methods} "
                        f"completed={len(results) + len(failures)}/{len(jobs)} "
                        f"elapsed={time.perf_counter() - parallel_started:.1f}s",
                        show_progress=show_progress,
                    )
                    continue
                for future in done:
                    job = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        failures[job.method] = exc
                        _report_method_error(job, exc, show_progress)
                    else:
                        results[job.method] = result
                        _report_method_success(result, show_progress)
                    progress.update()
    return results, failures


def _run_packing_job(job: PackingJob) -> PackingJobResult:
    started_at = time.perf_counter()
    try:
        if job.method == "datasculpt_original":
            _run_datasculpt_original(job)
        else:
            documents = read_documents(
                job.input_path,
                show_progress=job.show_progress,
                progress_desc=f"{job.method}: read documents",
                progress_position=job.progress_position,
                progress_leave=False,
            )
            packer = build_packer(
                PackingConfig(
                    method=job.method,
                    max_tokens=job.max_tokens,
                    seed=job.seed,
                    min_dependency_score=job.min_dependency_score,
                    min_similarity_score=job.min_similarity_score,
                    candidate_pool_size=job.candidate_pool_size,
                    redundancy_threshold=job.redundancy_threshold,
                    tokenizer_name=job.tokenizer,
                    tokenizer_local_files_only=job.tokenizer_local_files_only,
                    tokenizer_trust_remote_code=job.tokenizer_trust_remote_code,
                    intra_method_workers=job.intra_method_workers,
                    dependency_edges_path=str(job.edges_path) if job.edges_path else None,
                    allowed_dependency_labels=job.allowed_dependency_labels,
                    show_progress=job.show_progress,
                    progress_position=job.progress_position,
                )
            )
            samples = packer.pack(documents)
            write_samples(
                job.output_path,
                tqdm(
                    samples,
                    desc=f"{job.method}: write windows",
                    unit="window",
                    disable=not job.show_progress,
                    dynamic_ncols=True,
                    leave=False,
                    position=job.progress_position,
                    mininterval=1.0,
                ),
            )
        summary = summarize_packed_file(
            job.output_path,
            job.edges_path,
            show_progress=job.show_progress,
            progress_desc=f"{job.method}: summarize",
            progress_position=job.progress_position,
            progress_leave=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"method={job.method} input={job.input_path} output={job.output_path} failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    return PackingJobResult(
        method=job.method,
        output_path=job.output_path,
        elapsed_seconds=time.perf_counter() - started_at,
        summary_row=summary.to_row(),
    )


def _run_datasculpt_original(job: PackingJob) -> None:
    env = os.environ.copy()
    env.setdefault("PYTHON_BIN", sys.executable)
    env["TOKENIZER"] = job.tokenizer
    if job.tokenizer_local_files_only:
        env["TOKENIZER_LOCAL_FILES_ONLY"] = "1"
    env["SHOW_PROGRESS"] = "1" if job.show_progress else "0"
    command = [
        "bash",
        str(ROOT / "baseline_methods" / "scripts" / "run_datasculpt_original.sh"),
        str(job.input_path),
        str(job.output_dir),
        str(job.max_tokens),
    ]
    if job.edges_path is not None:
        command.append(str(job.edges_path))
    subprocess.run(command, check=True, env=env, cwd=ROOT)

    if not job.output_path.exists():
        raise FileNotFoundError(f"DataSculpt output was not produced: {job.output_path}")


def _initialize_progress_worker(progress_lock: Any) -> None:
    tqdm.set_lock(progress_lock)


def _report_method_success(result: PackingJobResult, show_progress: bool) -> None:
    row = result.summary_row
    _print_progress_message(
        f"[DONE] method={result.method} samples={row['samples']} tokens={row['total_tokens']} "
        f"avg_dep={float(row['avg_dependency_score']):.4f} "
        f"elapsed={result.elapsed_seconds:.1f}s output={result.output_path}",
        show_progress=show_progress,
    )


def _report_method_error(job: PackingJob, error: Exception, show_progress: bool) -> None:
    _print_progress_message(
        f"[ERROR] method={job.method} input={job.input_path} output={job.output_path} "
        f"error={type(error).__name__}: {error}",
        show_progress=show_progress,
        error=True,
    )


def _write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty packing summary")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _print_progress_message(message: str, show_progress: bool, error: bool = False) -> None:
    if show_progress:
        tqdm.write(message, file=sys.stderr if error else None)
    else:
        print(message, file=sys.stderr if error else None, flush=True)


def _entrypoint() -> None:
    try:
        main()
    except Exception as exc:
        print(
            f"[ERROR] stage=packing_matrix "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise


if __name__ == "__main__":
    _entrypoint()
