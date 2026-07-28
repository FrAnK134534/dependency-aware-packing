#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.metrics.code_tasks import (
    CodeTask,
    read_code_tasks,
    score_code_prediction,
    summarize_code_task_records,
)
from dapacking.utils.io import write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate predictions for fixed code-domain tasks with a base causal LM "
            "and optional PEFT adapters, then report task-specific metrics."
        )
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", help="Defaults to --model.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--adapter",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="PEFT adapter to evaluate. Repeat for multiple packing methods.",
    )
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--output-summary-csv", required=True, type=Path)
    parser.add_argument("--output-manifest", type=Path)
    parser.add_argument("--max-seq-length", type=int, choices=(8192, 16384), required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _validate_args(args)
    adapters = _parse_adapters(args.adapter)
    tasks = read_code_tasks(args.input, limit=args.max_samples)
    tokenizer_name = args.tokenizer or args.model

    from transformers import AutoTokenizer

    print(f"[STAGE] loading tokenizer={tokenizer_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError("Tokenizer has neither pad_token nor eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.truncation_side = "left"

    candidates: list[tuple[str, str | None]] = [("base", None), *adapters]
    records: list[dict[str, Any]] = []
    candidate_times: dict[str, float] = {}
    for candidate, adapter in candidates:
        candidate_records, elapsed = _score_candidate(
            candidate=candidate,
            adapter=adapter,
            tasks=tasks,
            tokenizer=tokenizer,
            args=args,
        )
        records.extend(candidate_records)
        candidate_times[candidate] = elapsed

    write_jsonl(args.output_jsonl, records)
    summaries = summarize_code_task_records(records)
    _write_csv(args.output_summary_csv, summaries)
    manifest_path = args.output_manifest or args.output_summary_csv.with_suffix(".manifest.json")
    _write_json(
        manifest_path,
        {
            "schema_version": 1,
            "base_model": args.model,
            "tokenizer": tokenizer_name,
            "input": str(args.input),
            "input_sha256": _sha256_file(args.input),
            "max_seq_length": args.max_seq_length,
            "greedy_decoding": True,
            "max_new_tokens_cap": args.max_new_tokens,
            "candidates": [
                {
                    "candidate": candidate,
                    "adapter": adapter,
                    "generation_seconds": candidate_times[candidate],
                }
                for candidate, adapter in candidates
            ],
        },
    )
    _print_summaries(summaries)
    print(f"predictions={args.output_jsonl}")
    print(f"summary={args.output_summary_csv}")
    print(f"manifest={manifest_path}")


def _score_candidate(
    *,
    candidate: str,
    adapter: str | None,
    tasks: list[CodeTask],
    tokenizer,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float]:
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    print(f"[MODEL] candidate={candidate} adapter={adapter or 'none'}", flush=True)
    quantization_config = None
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.bfloat16 if args.bf16 else None,
        quantization_config=quantization_config,
        device_map="auto",
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    input_device = model.get_input_embeddings().weight.device

    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for task in tqdm(tasks, desc=f"score code tasks: {candidate}", unit="task"):
            task_max_new_tokens = min(task.max_new_tokens, args.max_new_tokens)
            maximum_prompt_tokens = args.max_seq_length - task_max_new_tokens
            encoded = tokenizer(
                task.prompt,
                return_tensors="pt",
                add_special_tokens=True,
                truncation=True,
                max_length=maximum_prompt_tokens,
            )
            encoded = {key: value.to(input_device) for key, value in encoded.items()}
            input_length = int(encoded["input_ids"].shape[1])
            generated = model.generate(
                **encoded,
                max_new_tokens=task_max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prediction = tokenizer.decode(
                generated[0, input_length:],
                skip_special_tokens=True,
            )
            metrics = score_code_prediction(task, prediction)
            rows.append(
                {
                    "candidate": candidate,
                    "adapter": adapter,
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "prediction": prediction,
                    "reference": task.reference,
                    "answers": list(task.answers),
                    "prompt_tokens": input_length,
                    "generated_tokens": int(generated.shape[1]) - input_length,
                    **metrics,
                    "metadata": task.metadata,
                }
            )
    elapsed = time.perf_counter() - started

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows, elapsed


def _validate_args(args: argparse.Namespace) -> None:
    if not args.input.is_file():
        raise FileNotFoundError(f"code task file does not exist: {args.input}")
    if args.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if args.max_new_tokens >= args.max_seq_length:
        raise ValueError("max_new_tokens must be smaller than max_seq_length")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("max_samples must be positive")


def _parse_adapters(values: list[str]) -> list[tuple[str, str]]:
    adapters: list[tuple[str, str]] = []
    names = {"base"}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Adapter must use NAME=PATH syntax: {value}")
        name, path = (part.strip() for part in value.split("=", 1))
        if not name or not path:
            raise ValueError(f"Adapter must use non-empty NAME=PATH syntax: {value}")
        if name in names:
            raise ValueError(f"Duplicate candidate name: {name}")
        names.add(name)
        adapters.append((name, path))
    return adapters


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("No code-task summaries were generated.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _print_summaries(rows: list[dict[str, Any]]) -> None:
    print(
        "candidate\ttask_type\tcontext_length\tinsertion_depth\trecords\t"
        "exact_match\tedit_similarity\tidentifier_f1\tsubstring_match\ttoken_f1",
        flush=True,
    )
    for row in rows:
        print(
            "\t".join(
                str(row.get(key, ""))
                for key in (
                    "candidate",
                    "task_type",
                    "context_length",
                    "insertion_depth",
                    "records",
                    "exact_match",
                    "edit_similarity",
                    "identifier_f1",
                    "substring_match",
                    "token_f1",
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
