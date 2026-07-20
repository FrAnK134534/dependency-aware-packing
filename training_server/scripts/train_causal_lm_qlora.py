#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
from typing import Any

from dapacking.training.budget import resolve_training_budget


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal LoRA/QLoRA causal-LM training entrypoint for packed JSONL data."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--train-file", required=True, type=Path)
    parser.add_argument("--validation-file", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--run-name", default="dapacking_qlora_formal")
    parser.add_argument("--max-seq-length", type=int, default=8192)
    budget_group = parser.add_mutually_exclusive_group()
    budget_group.add_argument("--target-active-tokens", type=int)
    budget_group.add_argument("--max-steps", type=int)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--tokenization-batch-size", type=int, default=64)
    parser.add_argument("--active-token-tolerance", type=float, default=0.005)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lr-scheduler-type", default="linear")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--report-to", default="none")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    if args.active_token_tolerance < 0:
        raise ValueError("active_token_tolerance must be non-negative")
    target_active_tokens = args.target_active_tokens
    if target_active_tokens is None and args.max_steps is None:
        target_active_tokens = 100_000_000

    tokenizer_name = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = PackedJsonlDataset(
        args.train_file,
        tokenizer,
        args.max_seq_length,
        limit=args.max_train_samples,
        tokenization_batch_size=args.tokenization_batch_size,
    )
    eval_dataset = (
        PackedJsonlDataset(
            args.validation_file,
            tokenizer,
            args.max_seq_length,
            limit=args.max_validation_samples,
            tokenization_batch_size=args.tokenization_batch_size,
        )
        if args.validation_file
        else None
    )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    budget = resolve_training_budget(
        train_dataset.active_token_lengths,
        world_size=world_size,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        target_active_tokens=target_active_tokens,
        max_steps=args.max_steps,
    )
    if _is_main_process():
        print(json.dumps({"training_budget": budget.to_dict()}, ensure_ascii=False, indent=2))

    is_main_process = _is_main_process()
    run_manifest = {
        "status": "planned",
        "model": args.model,
        "tokenizer": tokenizer_name,
        "train_file": str(args.train_file),
        "train_file_sha256": _sha256_file(args.train_file) if is_main_process else None,
        "validation_file": str(args.validation_file) if args.validation_file else None,
        "validation_file_sha256": (
            _sha256_file(args.validation_file)
            if is_main_process and args.validation_file
            else None
        ),
        "validation_samples": len(eval_dataset) if eval_dataset is not None else 0,
        "world_size": world_size,
        "max_seq_length": args.max_seq_length,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": args.lr_scheduler_type,
        "seed": args.seed,
        "active_token_tolerance": args.active_token_tolerance,
        "budget": budget.to_dict(),
    }
    budget_report_path = args.output_dir / "training_budget.json"
    if is_main_process:
        _write_json(budget_report_path, run_manifest)

    quantization_config = None
    device_map = None
    if args.load_in_4bit:
        compute_dtype = torch.bfloat16 if args.bf16 else torch.float16
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        local_rank = os.environ.get("LOCAL_RANK")
        device_map = {"": int(local_rank)} if local_rank is not None else "auto"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.bfloat16 if args.bf16 else None,
        quantization_config=quantization_config,
        device_map=device_map,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[module.strip() for module in args.target_modules.split(",") if module.strip()],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    class ActiveTokenCounter:
        def __init__(self) -> None:
            self.pending_local_tokens = None
            self.total_global_tokens = 0

        def add(self, token_count) -> None:
            count = token_count.detach().to(dtype=torch.long)
            if self.pending_local_tokens is None:
                self.pending_local_tokens = count
            else:
                self.pending_local_tokens = self.pending_local_tokens + count

        def commit_step(self) -> None:
            if self.pending_local_tokens is None:
                return
            global_tokens = self.pending_local_tokens
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(global_tokens, op=torch.distributed.ReduceOp.SUM)
            self.total_global_tokens += int(global_tokens.item())
            self.pending_local_tokens = None

    token_counter = ActiveTokenCounter()

    class ActiveTokenTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            if model.training and "attention_mask" in inputs:
                token_counter.add(inputs["attention_mask"].sum())
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                **kwargs,
            )

    class ActiveTokenCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            token_counter.commit_step()
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None:
                logs["active_tokens"] = token_counter.total_global_tokens
            return control

    training_argument_values = dict(
        output_dir=str(args.output_dir),
        run_name=args.run_name,
        max_steps=budget.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler_type,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps if eval_dataset is not None else None,
        save_steps=args.save_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=args.bf16,
        optim="paged_adamw_8bit" if args.load_in_4bit else "adamw_torch",
        save_strategy="steps",
        save_total_limit=3,
        report_to=[] if args.report_to == "none" else [args.report_to],
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed,
    )
    evaluation_strategy_name = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters
        else "evaluation_strategy"
    )
    training_argument_values[evaluation_strategy_name] = (
        "steps" if eval_dataset is not None else "no"
    )
    training_args = TrainingArguments(**training_argument_values)

    trainer = ActiveTokenTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=[ActiveTokenCallback()],
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "final_adapter"))
    if is_main_process:
        tokenizer.save_pretrained(str(args.output_dir / "final_adapter"))

    run_manifest["status"] = "completed"
    run_manifest["completed_optimizer_steps"] = trainer.state.global_step
    run_manifest["actual_active_tokens"] = token_counter.total_global_tokens
    if budget.target_active_tokens is not None:
        actual_delta = token_counter.total_global_tokens - budget.target_active_tokens
        run_manifest["actual_budget_delta"] = actual_delta
        run_manifest["actual_budget_delta_ratio"] = (
            actual_delta / budget.target_active_tokens
        )
        run_manifest["budget_match"] = (
            abs(run_manifest["actual_budget_delta_ratio"]) <= args.active_token_tolerance
        )
    if is_main_process:
        _write_json(budget_report_path, run_manifest)


class PackedJsonlDataset:
    def __init__(
        self,
        path: Path,
        tokenizer: Any,
        max_seq_length: int,
        *,
        limit: int | None = None,
        tokenization_batch_size: int = 64,
    ) -> None:
        texts = _read_packed_texts(path, limit)
        self.records = _tokenize_packed_texts(
            texts,
            tokenizer,
            max_seq_length,
            tokenization_batch_size,
        )
        self.active_token_lengths = [len(record["input_ids"]) for record in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.records[index]


def _tokenize_packed_texts(
    texts: list[str],
    tokenizer: Any,
    max_seq_length: int,
    batch_size: int,
) -> list[dict[str, list[int]]]:
    if batch_size <= 0:
        raise ValueError("tokenization_batch_size must be positive")

    records: list[dict[str, list[int]]] = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start : start + batch_size],
            truncation=True,
            max_length=max_seq_length,
            add_special_tokens=True,
            padding=False,
        )
        records.extend(
            {
                "input_ids": list(input_ids),
                "attention_mask": list(attention_mask),
            }
            for input_ids, attention_mask in zip(
                encoded["input_ids"],
                encoded["attention_mask"],
                strict=True,
            )
        )
    return records


def _read_packed_texts(path: Path, limit: int | None = None) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and len(texts) >= limit:
                break
            record = json.loads(line)
            content = record.get("content")
            if content is None:
                content = record.get("text")
            if content is None:
                raise ValueError(f"Packed record in {path} has no 'content' or 'text' field.")
            texts.append(str(content))
    if not texts:
        raise ValueError(f"No training records found in {path}.")
    return texts


def _is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
