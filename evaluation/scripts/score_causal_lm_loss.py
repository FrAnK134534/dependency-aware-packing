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

from dapacking.metrics.model_loss import (
    ModelLossResult,
    TokenLossAccumulator,
    read_evaluation_texts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a base causal LM and optional PEFT adapters on one fixed "
            "Document or packed-window JSONL test set."
        )
    )
    parser.add_argument("--model", required=True, help="Base model path or model ID.")
    parser.add_argument("--tokenizer", help="Defaults to --model.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--adapter",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="PEFT adapter to evaluate. Repeat to compare multiple adapters.",
    )
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--tokenization-batch-size", type=int, default=64)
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
    output_csv = args.output_csv or args.output_json.with_suffix(".csv")

    print(f"[START] input={args.input} model={args.model}", flush=True)
    records = read_evaluation_texts(args.input, limit=args.max_samples)

    from transformers import AutoTokenizer

    tokenizer_name = args.tokenizer or args.model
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

    print(f"[STAGE] tokenizing records={len(records)}", flush=True)
    tokenized, skipped_short = _tokenize_records(
        tokenizer,
        [record.content for record in records],
        max_seq_length=args.max_seq_length,
        batch_size=args.tokenization_batch_size,
    )
    if not tokenized:
        raise ValueError("No evaluation records contain at least two tokens.")
    predicted_tokens = sum(len(input_ids) - 1 for input_ids in tokenized)
    print(
        f"[DONE] tokenized_samples={len(tokenized)} skipped_short={skipped_short} "
        f"predicted_tokens={predicted_tokens}",
        flush=True,
    )

    candidates: list[tuple[str, str | None]] = [("base", None), *adapters]
    results: list[ModelLossResult] = []
    for candidate, adapter in candidates:
        results.append(
            _evaluate_candidate(
                candidate=candidate,
                adapter=adapter,
                args=args,
                tokenizer=tokenizer,
                tokenized=tokenized,
                skipped_short=skipped_short,
            )
        )

    result_rows = _result_rows(results)
    payload = {
        "schema_version": 1,
        "base_model": args.model,
        "tokenizer": tokenizer_name,
        "input": str(args.input),
        "input_sha256": _sha256_file(args.input),
        "max_seq_length": args.max_seq_length,
        "batch_size": args.batch_size,
        "bf16": args.bf16,
        "load_in_4bit": args.load_in_4bit,
        "results": result_rows,
    }
    _write_json(args.output_json, payload)
    _write_csv(output_csv, result_rows)
    _print_results(results)
    print(f"json={args.output_json}", flush=True)
    print(f"csv={output_csv}", flush=True)


def _validate_args(args: argparse.Namespace) -> None:
    if not args.input.is_file():
        raise FileNotFoundError(f"evaluation input does not exist: {args.input}")
    if args.max_seq_length < 2:
        raise ValueError("max_seq_length must be at least 2")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if args.tokenization_batch_size <= 0:
        raise ValueError("tokenization_batch_size must be positive")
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


def _tokenize_records(
    tokenizer,
    texts: list[str],
    *,
    max_seq_length: int,
    batch_size: int,
) -> tuple[list[list[int]], int]:
    tokenized: list[list[int]] = []
    skipped_short = 0
    for start in tqdm(
        range(0, len(texts), batch_size),
        desc="tokenize common test",
        unit="batch",
        dynamic_ncols=True,
    ):
        encoded = tokenizer(
            texts[start : start + batch_size],
            truncation=True,
            max_length=max_seq_length,
            add_special_tokens=True,
            padding=False,
        )
        for input_ids in encoded["input_ids"]:
            ids = list(input_ids)
            if len(ids) < 2:
                skipped_short += 1
                continue
            tokenized.append(ids)
    return tokenized, skipped_short


def _evaluate_candidate(
    *,
    candidate: str,
    adapter: str | None,
    args: argparse.Namespace,
    tokenizer,
    tokenized: list[list[int]],
    skipped_short: int,
) -> ModelLossResult:
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    print(f"[MODEL] candidate={candidate} adapter={adapter or 'none'}", flush=True)
    load_started = time.perf_counter()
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
    model.config.use_cache = False
    model.eval()
    load_seconds = time.perf_counter() - load_started

    input_device = model.get_input_embeddings().weight.device
    accumulator = TokenLossAccumulator()
    evaluation_started = time.perf_counter()
    with torch.inference_mode():
        for start in tqdm(
            range(0, len(tokenized), args.batch_size),
            desc=f"score {candidate}",
            unit="batch",
            dynamic_ncols=True,
        ):
            batch_ids = tokenized[start : start + args.batch_size]
            input_ids, attention_mask = _collate_batch(
                batch_ids,
                pad_token_id=int(tokenizer.pad_token_id),
                device=input_device,
            )
            labels = input_ids.clone()
            labels.masked_fill_(attention_mask == 0, -100)
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_cache=False,
            )
            batch_tokens = int(attention_mask[:, 1:].sum().item())
            accumulator.add_batch(
                mean_loss=float(outputs.loss.detach().float().cpu()),
                predicted_tokens=batch_tokens,
                samples=len(batch_ids),
            )

    evaluation_seconds = time.perf_counter() - evaluation_started
    result = ModelLossResult(
        candidate=candidate,
        adapter=adapter,
        evaluated_samples=accumulator.evaluated_samples,
        skipped_short_samples=skipped_short,
        evaluated_batches=accumulator.evaluated_batches,
        predicted_tokens=accumulator.predicted_tokens,
        total_negative_log_likelihood=accumulator.total_negative_log_likelihood,
        token_weighted_loss=accumulator.token_weighted_loss,
        perplexity=accumulator.perplexity,
        model_load_seconds=load_seconds,
        evaluation_seconds=evaluation_seconds,
        predicted_tokens_per_second=(
            accumulator.predicted_tokens / max(evaluation_seconds, 1e-9)
        ),
    )
    print(
        f"[RESULT] candidate={candidate} loss={result.token_weighted_loss:.6f} "
        f"perplexity={result.perplexity:.6f} tokens={result.predicted_tokens}",
        flush=True,
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _collate_batch(
    batch_ids: list[list[int]],
    *,
    pad_token_id: int,
    device,
):
    import torch

    max_length = max(len(ids) for ids in batch_ids)
    input_ids = torch.full(
        (len(batch_ids), max_length),
        fill_value=pad_token_id,
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros_like(input_ids)
    for row, ids in enumerate(batch_ids):
        length = len(ids)
        input_ids[row, :length] = torch.tensor(ids, dtype=torch.long, device=device)
        attention_mask[row, :length] = 1
    return input_ids, attention_mask


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _result_rows(results: list[ModelLossResult]) -> list[dict[str, Any]]:
    base_loss = results[0].token_weighted_loss
    rows: list[dict[str, Any]] = []
    for result in results:
        row = result.to_dict()
        row["loss_reduction_vs_base"] = base_loss - result.token_weighted_loss
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _print_results(results: list[ModelLossResult]) -> None:
    base_loss = results[0].token_weighted_loss
    print("candidate\tloss\tperplexity\tloss_reduction_vs_base", flush=True)
    for result in results:
        reduction = base_loss - result.token_weighted_loss
        print(
            f"{result.candidate}\t{result.token_weighted_loss:.6f}\t"
            f"{result.perplexity:.6f}\t{reduction:.6f}",
            flush=True,
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
