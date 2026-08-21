#!/usr/bin/env python
"""Run the pinned CrossCodeEval prompts with a base model or PEFT adapter.

Prompt composition follows amazon-science/cceval ``scripts/eval.py``.  The
official metric implementation is imported from the pinned checkout after
generation, so EM, EditSim, and identifier F1 are not reimplemented here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable


COMMENT_SYMBOL = {
    "python": "#",
    "java": "//",
    "csharp": "//",
    "typescript": "//",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate and officially score CrossCodeEval with an optional PEFT adapter."
    )
    parser.add_argument("--tool-root", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--prompt-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--language",
        required=True,
        choices=sorted(COMMENT_SYMBOL),
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=("baseline", "retrieval", "retrieval_with_reference"),
    )
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--crossfile-seq-length", type=int, default=4096)
    parser.add_argument("--generation-length", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--metric-workers", type=int, default=16)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-metrics", action="store_true")
    parser.add_argument("--tree-sitter-library", required=True, type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def _token_length(tokenizer: Any, text: str) -> int:
    return len(tokenizer.tokenize(text))


def compose_crossfile_text(
    example: dict[str, Any],
    tokenizer: Any,
    language: str,
    token_budget: int,
    minimum_score: float = float("-inf"),
) -> str:
    """Mirror the official codelm_cfc fragment formatting and fit rule."""

    chunks = example.get("crossfile_context", {}).get("list", [])
    if not chunks or token_budget <= 0:
        return ""

    symbol = COMMENT_SYMBOL[language]
    header = f"{symbol} Here are some relevant code fragments from other files of the repo:\n\n"
    used = _token_length(tokenizer, header)
    selected: list[str] = []
    for chunk in chunks:
        if float(chunk.get("score", float("-inf"))) <= minimum_score:
            continue
        fragment = (
            f"{symbol} the below code fragment is found in {chunk['filename']}\n"
            + "\n".join(
                f"{symbol} {line}"
                for line in str(chunk["retrieved_chunk"]).split("\n")
                if line
            )
            + "\n\n"
        )
        fragment_tokens = _token_length(tokenizer, fragment)
        if used + fragment_tokens > token_budget:
            break
        selected.append(fragment)
        used += fragment_tokens
    return header + "".join(selected) if selected else ""


def _tokenize(
    tokenizer: Any,
    text: str,
    *,
    max_length: int,
    truncation_side: str,
) -> dict[str, list[int]]:
    tokenizer.truncation_side = truncation_side
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    return {
        "input_ids": list(encoded["input_ids"]),
        "attention_mask": list(encoded.get("attention_mask", [1] * len(encoded["input_ids"]))),
    }


def build_features(
    example: dict[str, Any],
    tokenizer: Any,
    *,
    language: str,
    mode: str,
    max_seq_length: int,
    generation_length: int,
    crossfile_seq_length: int,
) -> dict[str, list[int]]:
    """Build token IDs with the same left/right truncation policy as cceval."""

    prompt_budget = max_seq_length - generation_length
    if prompt_budget <= 0:
        raise ValueError("generation length must be smaller than max sequence length")

    if mode == "baseline":
        return _tokenize(
            tokenizer,
            str(example["prompt"]),
            max_length=prompt_budget,
            truncation_side="left",
        )

    crossfile_text = compose_crossfile_text(
        example,
        tokenizer,
        language,
        crossfile_seq_length,
    )
    crossfile = _tokenize(
        tokenizer,
        crossfile_text,
        max_length=crossfile_seq_length,
        truncation_side="right",
    )
    allowed_prompt_length = prompt_budget - len(crossfile["input_ids"])
    if allowed_prompt_length <= 0:
        raise ValueError(
            "cross-file context leaves no room for the target-file prompt: "
            f"crossfile={len(crossfile['input_ids'])} prompt_budget={prompt_budget}"
        )
    prompt = _tokenize(
        tokenizer,
        str(example["prompt"]),
        max_length=allowed_prompt_length,
        truncation_side="left",
    )
    return {
        "input_ids": crossfile["input_ids"] + prompt["input_ids"],
        "attention_mask": crossfile["attention_mask"] + prompt["attention_mask"],
    }


def batches(rows: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def _manifest_payload(args: argparse.Namespace) -> dict[str, Any]:
    tool_commit = subprocess.check_output(
        ["git", "-C", str(args.tool_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    payload: dict[str, Any] = {
        "status": "running",
        "tool_root": str(args.tool_root),
        "tool_commit": tool_commit,
        "wrapper_sha256": sha256(Path(__file__)),
        "model": args.model,
        "adapter": None if args.adapter is None else str(args.adapter),
        "prompt_file": str(args.prompt_file),
        "prompt_file_sha256": sha256(args.prompt_file),
        "language": args.language,
        "mode": args.mode,
        "max_seq_length": args.max_seq_length,
        "crossfile_seq_length": args.crossfile_seq_length,
        "generation_length": args.generation_length,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "limit": args.limit,
        "load_in_4bit": args.load_in_4bit,
        "tree_sitter_library": str(args.tree_sitter_library),
        "tree_sitter_library_sha256": sha256(args.tree_sitter_library),
    }
    if args.adapter is not None:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            path = args.adapter / name
            if not path.is_file():
                raise FileNotFoundError(path)
            payload[f"{name}_sha256"] = sha256(path)
    return payload


def _validate_args(args: argparse.Namespace) -> None:
    if not args.tool_root.is_dir():
        raise FileNotFoundError(args.tool_root)
    if not args.prompt_file.is_file():
        raise FileNotFoundError(args.prompt_file)
    if not args.tree_sitter_library.is_file():
        raise FileNotFoundError(args.tree_sitter_library)
    if args.adapter is not None and not args.adapter.is_dir():
        raise FileNotFoundError(args.adapter)
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    if args.batch_size <= 0 or args.metric_workers <= 0:
        raise ValueError("batch-size and metric-workers must be positive")
    _validate_prompt_mode(args.mode, args.prompt_file)


def _validate_prompt_mode(mode: str, prompt_file: Path) -> None:
    """Prevent reporting one official CrossCodeEval condition as another."""

    name = prompt_file.name
    if mode == "baseline":
        valid = name == "line_completion.jsonl"
        expected = "line_completion.jsonl"
    elif mode == "retrieval":
        valid = name.startswith("line_completion_rg1_") and name.endswith(".jsonl")
        expected = "line_completion_rg1_*.jsonl"
    elif mode == "retrieval_with_reference":
        valid = name.startswith("line_completion_oracle_") and name.endswith(".jsonl")
        expected = "line_completion_oracle_*.jsonl"
    else:
        raise ValueError(f"unsupported CrossCodeEval mode: {mode}")

    if not valid:
        raise ValueError(f"{mode} mode must use the official {expected} input")


def _load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.bos_token

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": False,
        "local_files_only": args.local_files_only,
        "device_map": {"": 0},
        "torch_dtype": torch.bfloat16,
    }
    if args.load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs.pop("torch_dtype")
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    model.eval()
    return model, tokenizer


def _pad_batch(features: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, Any]:
    import torch

    width = max(len(item["input_ids"]) for item in features)
    input_ids = []
    attention_mask = []
    for item in features:
        padding = width - len(item["input_ids"])
        input_ids.append([pad_token_id] * padding + item["input_ids"])
        attention_mask.append([0] * padding + item["attention_mask"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device="cuda:0"),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device="cuda:0"),
    }


def _run_official_metrics(args: argparse.Namespace, metric_prompt_file: Path) -> None:
    scripts_dir = args.tool_root / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import eval_metric  # type: ignore[import-not-found]

    # The official implementation chooses cpu_count()-1 workers.  Capping only
    # parallelism avoids spawning hundreds of processes and does not alter scores.
    eval_metric.mp.cpu_count = lambda: args.metric_workers + 1
    eval_metric.compute_metric_stmt(
        SimpleNamespace(
            output_dir=str(args.output_dir),
            prompt_file=str(metric_prompt_file),
            language=args.language,
            ts_lib=str(args.tree_sitter_library),
        )
    )


def main() -> None:
    args = parse_args()
    _validate_args(args)
    prediction_path = args.output_dir / "prediction.jsonl"
    manifest_path = args.output_dir / "manifest.json"

    if args.output_dir.exists() and not args.resume:
        raise FileExistsError(f"refusing existing output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    expected_manifest = _manifest_payload(args)
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Compare only the immutable requested-run fields.  Completed manifests
        # also contain record counts and output hashes that are expected to differ.
        normalized_expected = {
            key: value for key, value in expected_manifest.items() if key != "status"
        }
        normalized_existing = {
            key: existing.get(key) for key in normalized_expected
        }
        if normalized_existing != normalized_expected:
            raise ValueError("existing manifest does not match requested run")
    manifest_path.write_text(json.dumps(expected_manifest, indent=2) + "\n", encoding="utf-8")

    rows = load_jsonl(args.prompt_file, args.limit)
    if not rows:
        raise ValueError("prompt file produced zero rows")
    task_ids = [str(row["metadata"]["task_id"]) for row in rows]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("duplicate task_id values in prompt input")

    completed: set[str] = set()
    if prediction_path.exists():
        for row in load_jsonl(prediction_path):
            completed.add(str(row["task_id"]))
    remaining = [row for row in rows if str(row["metadata"]["task_id"]) not in completed]

    if remaining:
        import torch
        from transformers import set_seed

        random.seed(args.seed)
        set_seed(args.seed)
        model, tokenizer = _load_model_and_tokenizer(args)
        with prediction_path.open("a", encoding="utf-8") as output:
            for batch_rows in batches(remaining, args.batch_size):
                features = [
                    build_features(
                        row,
                        tokenizer,
                        language=args.language,
                        mode=args.mode,
                        max_seq_length=args.max_seq_length,
                        generation_length=args.generation_length,
                        crossfile_seq_length=args.crossfile_seq_length,
                    )
                    for row in batch_rows
                ]
                batch = _pad_batch(features, int(tokenizer.pad_token_id))
                input_width = int(batch["input_ids"].shape[1])
                with torch.inference_mode():
                    generated = model.generate(
                        **batch,
                        do_sample=False,
                        num_beams=1,
                        max_new_tokens=args.generation_length,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )
                texts = tokenizer.batch_decode(
                    generated[:, input_width:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                for row, text in zip(batch_rows, texts, strict=True):
                    output.write(
                        json.dumps(
                            {
                                "task_id": row["metadata"]["task_id"],
                                "pred": text,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    output.flush()

    predictions = load_jsonl(prediction_path)
    predicted_ids = [str(row["task_id"]) for row in predictions]
    if len(predicted_ids) != len(rows) or set(predicted_ids) != set(task_ids):
        raise RuntimeError(
            f"prediction coverage mismatch: predictions={len(predicted_ids)} expected={len(rows)}"
        )

    metric_prompt_file = args.prompt_file
    if args.limit is not None:
        metric_prompt_file = args.output_dir / "metric_input.jsonl"
        with metric_prompt_file.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not args.skip_metrics:
        _run_official_metrics(args, metric_prompt_file)

    completed_manifest = dict(expected_manifest)
    completed_manifest.update(
        {
            "status": "completed",
            "records": len(rows),
            "prediction_sha256": sha256(prediction_path),
            "metric_input": str(metric_prompt_file),
            "metric_input_sha256": sha256(metric_prompt_file),
            "official_metrics_computed": not args.skip_metrics,
        }
    )
    manifest_path.write_text(
        json.dumps(completed_manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(completed_manifest, indent=2))


if __name__ == "__main__":
    main()
