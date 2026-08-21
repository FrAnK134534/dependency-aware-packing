#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

from dapacking.training.budget import resolve_training_budget
from dapacking.training.resume import (
    load_resume_training_state,
    read_json_object,
    resolve_resume_checkpoint,
    validate_resume_configuration,
)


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
    parser.add_argument(
        "--budget-max-steps-override",
        type=int,
        help=(
            "Use an explicit optimizer-step count while retaining "
            "--target-active-tokens for strict actual-token validation."
        ),
    )
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--tokenization-batch-size", type=int, default=64)
    parser.add_argument("--active-token-tolerance", type=float, default=0.005)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lr-scheduler-type", default="linear")
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--target-global-sequences-per-step", type=int, default=48)
    parser.add_argument("--optim", default="adamw_torch")
    parser.add_argument("--save-total-limit", type=int)
    parser.add_argument("--topology-label", default="unlabeled")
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
    parser.add_argument(
        "--resume-from-checkpoint",
        help=(
            "Resume a previous run from a checkpoint directory, or use 'auto' "
            "to select the highest valid checkpoint under --output-dir."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_started_at = time.perf_counter()

    if not args.train_file.is_file():
        raise FileNotFoundError(f"training packed JSONL does not exist: {args.train_file}")
    if args.validation_file is not None and not args.validation_file.is_file():
        raise FileNotFoundError(
            f"validation packed JSONL does not exist: {args.validation_file}"
        )
    resume_checkpoint = resolve_resume_checkpoint(
        args.resume_from_checkpoint,
        args.output_dir,
    )

    _log_main(
        f"[START] run={args.run_name} rank={os.environ.get('RANK', '0')} "
        f"world_size={os.environ.get('WORLD_SIZE', '1')} output={args.output_dir} "
        f"resume={resume_checkpoint or 'none'}"
    )
    _log_main("[STAGE] importing PyTorch, Transformers, PEFT, and bitsandbytes support")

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

    _log_main(
        f"[ENV] torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"cuda_devices={torch.cuda.device_count()}"
    )

    set_seed(args.seed)
    if args.active_token_tolerance < 0:
        raise ValueError("active_token_tolerance must be non-negative")
    if args.save_total_limit is not None and args.save_total_limit <= 0:
        raise ValueError("save_total_limit must be positive when provided")
    target_active_tokens = args.target_active_tokens
    if target_active_tokens is None and args.max_steps is None:
        target_active_tokens = 100_000_000

    tokenizer_name = args.tokenizer or args.model
    stage_started_at = time.perf_counter()
    _log_main(f"[STAGE] loading tokenizer={tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    _log_main(f"[DONE] tokenizer loaded elapsed={time.perf_counter() - stage_started_at:.1f}s")

    stage_started_at = time.perf_counter()
    _log_main(f"[STAGE] reading and tokenizing train data file={args.train_file}")
    train_dataset = PackedJsonlDataset(
        args.train_file,
        tokenizer,
        args.max_seq_length,
        limit=args.max_train_samples,
        tokenization_batch_size=args.tokenization_batch_size,
        split_name="train",
    )
    _log_main(
        f"[DONE] train data samples={len(train_dataset)} "
        f"active_tokens={sum(train_dataset.active_token_lengths)} "
        f"elapsed={time.perf_counter() - stage_started_at:.1f}s"
    )
    if args.validation_file:
        stage_started_at = time.perf_counter()
        _log_main(f"[STAGE] reading and tokenizing validation data file={args.validation_file}")
    eval_dataset = (
        PackedJsonlDataset(
            args.validation_file,
            tokenizer,
            args.max_seq_length,
            limit=args.max_validation_samples,
            tokenization_batch_size=args.tokenization_batch_size,
            split_name="validation",
        )
        if args.validation_file
        else None
    )
    if eval_dataset is not None:
        _log_main(
            f"[DONE] validation data samples={len(eval_dataset)} "
            f"active_tokens={sum(eval_dataset.active_token_lengths)} "
            f"elapsed={time.perf_counter() - stage_started_at:.1f}s"
        )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    budget = resolve_training_budget(
        train_dataset.active_token_lengths,
        world_size=world_size,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        target_active_tokens=target_active_tokens,
        max_steps=args.max_steps,
        max_steps_override=args.budget_max_steps_override,
    )
    if budget.global_sequences_per_step != args.target_global_sequences_per_step:
        raise ValueError(
            "resolved global_sequences_per_step="
            f"{budget.global_sequences_per_step}, expected "
            f"{args.target_global_sequences_per_step}"
        )
    if _is_main_process():
        _log_main("[BUDGET] resolved active-token training budget")
        print(json.dumps({"training_budget": budget.to_dict()}, ensure_ascii=False, indent=2), flush=True)

    is_main_process = _is_main_process()
    resume_state = load_resume_training_state(
        resume_checkpoint,
        args.output_dir,
        expected_active_tokens_per_step=budget.expected_active_tokens_per_step,
    )
    if resume_state is not None:
        checkpoint_max_steps = resume_state.get("checkpoint_max_steps")
        if (
            checkpoint_max_steps is not None
            and int(checkpoint_max_steps) != budget.max_steps
        ):
            raise ValueError(
                "The checkpoint was created with max_steps="
                f"{checkpoint_max_steps}, but the current configuration resolves "
                f"max_steps={budget.max_steps}. Keep TARGET_ACTIVE_TOKENS, world "
                "size, batch size, and gradient accumulation unchanged when resuming."
            )
        if int(resume_state["global_step"]) > budget.max_steps:
            raise ValueError(
                f"Checkpoint step {resume_state['global_step']} exceeds the current "
                f"max_steps={budget.max_steps}."
            )
        _log_main(
            f"[RESUME] checkpoint={resume_checkpoint} "
            f"step={resume_state['global_step']}/{budget.max_steps} "
            f"active_tokens={resume_state['active_tokens']} "
            f"token_state_source={resume_state['active_tokens_source']}"
        )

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
        "target_global_sequences_per_step": args.target_global_sequences_per_step,
        "topology_label": args.topology_label,
        "optim": args.optim,
        "save_total_limit": args.save_total_limit,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": args.lr_scheduler_type,
        "seed": args.seed,
        "bf16": args.bf16,
        "load_in_4bit": args.load_in_4bit,
        "gradient_checkpointing": args.gradient_checkpointing,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_modules": args.target_modules,
        "active_token_tolerance": args.active_token_tolerance,
        "budget": budget.to_dict(),
        "resume_from_checkpoint": (
            str(resume_checkpoint) if resume_checkpoint is not None else None
        ),
        "resumed_from_step": (
            int(resume_state["global_step"]) if resume_state is not None else 0
        ),
        "resumed_active_tokens": (
            int(resume_state["active_tokens"]) if resume_state is not None else 0
        ),
        "resume_active_tokens_source": (
            str(resume_state["active_tokens_source"])
            if resume_state is not None
            else None
        ),
    }
    budget_report_path = args.output_dir / "training_budget.json"
    previous_manifest_path = (
        resume_checkpoint.parent / "training_budget.json"
        if resume_checkpoint is not None
        else None
    )
    if (
        is_main_process
        and previous_manifest_path is not None
        and previous_manifest_path.is_file()
    ):
        previous_manifest = read_json_object(previous_manifest_path)
        validate_resume_configuration(previous_manifest, run_manifest)
        run_manifest["resume_configuration_validated"] = True
        run_manifest["previous_run_status"] = previous_manifest.get("status")
        _log_main(
            f"[RESUME] configuration validated against {previous_manifest_path}"
        )
    else:
        run_manifest["resume_configuration_validated"] = False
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

    stage_started_at = time.perf_counter()
    _log_main(
        f"[STAGE] loading model={args.model} load_in_4bit={args.load_in_4bit} "
        f"bf16={args.bf16}"
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch.bfloat16 if args.bf16 else None,
        quantization_config=quantization_config,
        device_map=device_map,
    )
    _log_main(f"[DONE] model loaded elapsed={time.perf_counter() - stage_started_at:.1f}s")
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
    _log_main(
        f"[DONE] LoRA attached r={args.lora_r} alpha={args.lora_alpha} "
        f"targets={args.target_modules}"
    )

    class ActiveTokenCounter:
        def __init__(self, initial_total_global_tokens: int = 0) -> None:
            self.pending_local_tokens = None
            self.total_global_tokens = initial_total_global_tokens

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

    initial_active_tokens = (
        int(resume_state["active_tokens"]) if resume_state is not None else 0
    )
    initial_global_step = (
        int(resume_state["global_step"]) if resume_state is not None else 0
    )
    token_counter = ActiveTokenCounter(initial_active_tokens)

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

    progress_log_path = args.output_dir / "training_progress.jsonl"

    class TrainingProgressCallback(TrainerCallback):
        def __init__(self) -> None:
            self.started_at = time.perf_counter()
            self.initial_global_step = initial_global_step
            self.initial_active_tokens = initial_active_tokens

        def on_train_begin(self, training_args, state, control, **kwargs):
            if state.is_world_process_zero:
                self.started_at = time.perf_counter()
                payload = {
                    "event": "train_begin",
                    "timestamp": _timestamp(),
                    "step": state.global_step,
                    "max_steps": state.max_steps,
                    "target_active_tokens": budget.target_active_tokens,
                    "resume_from_checkpoint": (
                        str(resume_checkpoint)
                        if resume_checkpoint is not None
                        else None
                    ),
                    "initial_active_tokens": self.initial_active_tokens,
                }
                _append_jsonl(progress_log_path, payload)
                _log_main(
                    f"[TRAIN] begin step={state.global_step}/{state.max_steps} "
                    f"target_active_tokens={budget.target_active_tokens} "
                    f"initial_active_tokens={self.initial_active_tokens}"
                )
            return control

        def on_log(self, training_args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or logs is None:
                return control
            elapsed = max(time.perf_counter() - self.started_at, 1e-9)
            step = int(state.global_step)
            max_steps = max(int(state.max_steps), 1)
            session_steps = max(step - self.initial_global_step, 0)
            step_rate = session_steps / elapsed
            eta_seconds = (max_steps - step) / step_rate if step_rate > 0 else None
            active_tokens = token_counter.total_global_tokens
            session_active_tokens = max(
                active_tokens - self.initial_active_tokens,
                0,
            )
            payload = {
                "event": "training_log",
                "timestamp": _timestamp(),
                "step": step,
                "max_steps": max_steps,
                "progress_percent": 100.0 * step / max_steps,
                "epoch": state.epoch,
                "elapsed_seconds": elapsed,
                "eta_seconds": eta_seconds,
                "active_tokens": active_tokens,
                "session_active_tokens": session_active_tokens,
                "active_tokens_per_second": session_active_tokens / elapsed,
                "gpu_peak_allocated_gib": _gpu_peak_allocated_gib(torch),
                "metrics": _json_safe_mapping(logs),
            }
            _append_jsonl(progress_log_path, payload)
            metric_parts = []
            for key in ("loss", "eval_loss", "learning_rate", "grad_norm"):
                if key in logs:
                    metric_parts.append(f"{key}={_format_metric(logs[key])}")
            _log_main(
                f"[TRAIN] step={step}/{max_steps} ({payload['progress_percent']:.1f}%) "
                f"active_tokens={active_tokens} active_tok/s={payload['active_tokens_per_second']:.1f} "
                f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta_seconds)} "
                + " ".join(metric_parts)
            )
            return control

        def on_evaluate(self, training_args, state, control, metrics=None, **kwargs):
            if state.is_world_process_zero:
                payload = {
                    "event": "evaluation",
                    "timestamp": _timestamp(),
                    "step": state.global_step,
                    "metrics": _json_safe_mapping(metrics or {}),
                }
                _append_jsonl(progress_log_path, payload)
                _log_main(
                    f"[EVAL] step={state.global_step} metrics={json.dumps(payload['metrics'], ensure_ascii=False)}"
                )
            return control

        def on_save(self, training_args, state, control, **kwargs):
            if state.is_world_process_zero:
                checkpoint = Path(training_args.output_dir) / f"checkpoint-{state.global_step}"
                active_token_state = {
                    "version": 1,
                    "timestamp": _timestamp(),
                    "global_step": int(state.global_step),
                    "max_steps": int(state.max_steps),
                    "total_global_active_tokens": token_counter.total_global_tokens,
                    "target_active_tokens": budget.target_active_tokens,
                    "expected_active_tokens_per_step": (
                        budget.expected_active_tokens_per_step
                    ),
                }
                _write_json(
                    checkpoint / "active_token_state.json",
                    active_token_state,
                )
                _append_jsonl(
                    progress_log_path,
                    {
                        "event": "checkpoint",
                        "timestamp": _timestamp(),
                        "step": state.global_step,
                        "path": str(checkpoint),
                        "active_tokens": token_counter.total_global_tokens,
                    },
                )
                _log_main(
                    f"[CHECKPOINT] step={state.global_step} "
                    f"active_tokens={token_counter.total_global_tokens} "
                    f"path={checkpoint}"
                )
            return control

        def on_train_end(self, training_args, state, control, **kwargs):
            if state.is_world_process_zero:
                elapsed = time.perf_counter() - self.started_at
                _append_jsonl(
                    progress_log_path,
                    {
                        "event": "train_end",
                        "timestamp": _timestamp(),
                        "step": state.global_step,
                        "active_tokens": token_counter.total_global_tokens,
                        "session_active_tokens": max(
                            token_counter.total_global_tokens
                            - self.initial_active_tokens,
                            0,
                        ),
                        "elapsed_seconds": elapsed,
                    },
                )
                _log_main(
                    f"[TRAIN] end step={state.global_step} "
                    f"active_tokens={token_counter.total_global_tokens} "
                    f"elapsed={_format_duration(elapsed)}"
                )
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
        optim=args.optim,
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        report_to=[] if args.report_to == "none" else [args.report_to],
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed,
        logging_first_step=True,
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
        callbacks=[ActiveTokenCallback(), TrainingProgressCallback()],
    )
    _log_main(
        "[STAGE] starting Trainer.train() "
        f"resume_from_checkpoint={resume_checkpoint or 'none'}"
    )
    trainer.train(
        resume_from_checkpoint=(
            str(resume_checkpoint) if resume_checkpoint is not None else None
        )
    )
    _log_main("[STAGE] saving final LoRA adapter and tokenizer")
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
        _log_main(
            f"[DONE] run={args.run_name} optimizer_steps={trainer.state.global_step} "
            f"actual_active_tokens={token_counter.total_global_tokens} "
            f"elapsed={_format_duration(time.perf_counter() - run_started_at)} "
            f"output={args.output_dir}"
        )


class PackedJsonlDataset:
    def __init__(
        self,
        path: Path,
        tokenizer: Any,
        max_seq_length: int,
        *,
        limit: int | None = None,
        tokenization_batch_size: int = 64,
        split_name: str = "dataset",
    ) -> None:
        texts = _read_packed_texts(path, limit, progress_desc=f"read {split_name} JSONL")
        self.records = _tokenize_packed_texts(
            texts,
            tokenizer,
            max_seq_length,
            tokenization_batch_size,
            progress_desc=f"tokenize {split_name}",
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
    progress_desc: str = "tokenize packed data",
) -> list[dict[str, list[int]]]:
    if batch_size <= 0:
        raise ValueError("tokenization_batch_size must be positive")

    records: list[dict[str, list[int]]] = []
    for start in tqdm(
        range(0, len(texts), batch_size),
        desc=progress_desc,
        unit="batch",
        disable=not _is_main_process(),
        dynamic_ncols=True,
        mininterval=1.0,
    ):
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


def _read_packed_texts(
    path: Path,
    limit: int | None = None,
    progress_desc: str = "read packed JSONL",
) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        lines = tqdm(
            handle,
            desc=progress_desc,
            unit="record",
            disable=not _is_main_process(),
            dynamic_ncols=True,
            mininterval=1.0,
        )
        for line_number, line in enumerate(lines, start=1):
            if limit is not None and len(texts) >= limit:
                break
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}: {exc}") from exc
            content = record.get("content")
            if content is None:
                content = record.get("text")
            if content is None:
                raise ValueError(
                    f"Packed record in {path} at line {line_number} has no "
                    "'content' or 'text' field."
                )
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
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary_path.replace(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False))
        handle.write("\n")


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _log_main(message: str) -> None:
    if _is_main_process():
        print(f"[{_timestamp()}] {message}", flush=True)


def _format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _format_metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _json_safe_mapping(values: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            output[str(key)] = value
        elif hasattr(value, "item"):
            output[str(key)] = value.item()
        else:
            output[str(key)] = str(value)
    return output


def _gpu_peak_allocated_gib(torch_module: Any) -> float:
    if not torch_module.cuda.is_available():
        return 0.0
    return torch_module.cuda.max_memory_allocated() / (1024**3)


def _entrypoint() -> None:
    try:
        main()
    except Exception as exc:
        print(
            f"[{_timestamp()}] [FATAL] rank={os.environ.get('RANK', '0')} "
            f"error={type(exc).__name__}: {exc}",
            file=os.sys.stderr,
            flush=True,
        )
        raise


if __name__ == "__main__":
    _entrypoint()
