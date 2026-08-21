#!/usr/bin/env python
"""Generate and officially score frozen RepoQA tasks with an optional PEFT adapter."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any


OFFICIAL_LANGUAGES = ("python", "cpp", "java", "typescript", "rust")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen RepoQA tasks with a base model or PEFT adapter."
    )
    parser.add_argument("--tool-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--tasks-file", required=True, type=Path)
    parser.add_argument("--tasks-manifest", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--languages",
        nargs="+",
        choices=OFFICIAL_LANGUAGES,
        default=list(OFFICIAL_LANGUAGES),
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--ignore-comments", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tree-sitter-library", required=True, type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def task_key(task: dict[str, Any]) -> str:
    return f"{task['language']}::{task['repo']}::{task['name']}"


def compose_prompt(task: dict[str, Any]) -> str:
    return "".join(str(task[key]) for key in str(task["template"]).split("\n"))


def select_tasks(
    tasks: list[dict[str, Any]], languages: list[str], limit: int | None
) -> list[dict[str, Any]]:
    selected = [task for task in tasks if task["language"] in languages]
    return selected if limit is None else selected[:limit]


def render_chat_input_ids(tokenizer: Any, messages: list[dict[str, str]]) -> Any:
    """Normalize old tensor and new BatchEncoding chat-template return types."""

    encoded = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True,
    )
    input_ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    return input_ids


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _import_official(tool_root: Path) -> tuple[Any, Any, Any]:
    sys.path.insert(0, str(tool_root.resolve()))
    from repoqa.compute_score import compute_score
    from repoqa.provider.request import construct_message_list, hacky_assistant_stop_seq

    module_path = Path(sys.modules[compute_score.__module__].__file__).resolve()
    if tool_root.resolve() not in module_path.parents:
        raise RuntimeError(f"RepoQA imported from unexpected path: {module_path}")
    return compute_score, construct_message_list, hacky_assistant_stop_seq


def stop_token_ids(tokenizer: Any, stop_text: str) -> list[int]:
    token_ids = list(tokenizer.encode(stop_text, add_special_tokens=False))
    if not token_ids:
        raise RuntimeError("official RepoQA assistant stop text tokenized to zero tokens")
    return token_ids


def build_stopping_criteria(token_ids: list[int]) -> Any:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopOnTokenSequence(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            del scores, kwargs
            if input_ids.shape[1] < len(token_ids):
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            suffix = torch.tensor(token_ids, dtype=input_ids.dtype, device=input_ids.device)
            return torch.all(input_ids[:, -len(token_ids) :] == suffix, dim=1)

    return StoppingCriteriaList([StopOnTokenSequence()])


def _manifest_payload(args: argparse.Namespace, tool_commit: str) -> dict[str, Any]:
    task_manifest = json.loads(args.tasks_manifest.read_text(encoding="utf-8"))
    if task_manifest.get("status") != "completed":
        raise RuntimeError("RepoQA task manifest is not completed")
    if task_manifest.get("tasks_sha256") != sha256(args.tasks_file):
        raise RuntimeError("RepoQA task file does not match its manifest")
    payload: dict[str, Any] = {
        "status": "running",
        "tool_root": str(args.tool_root),
        "tool_commit": tool_commit,
        "official_scorer_sha256": sha256(args.tool_root / "repoqa" / "compute_score.py"),
        "wrapper_sha256": sha256(Path(__file__)),
        "dataset": str(args.dataset),
        "dataset_sha256": sha256(args.dataset),
        "tasks_file": str(args.tasks_file),
        "tasks_sha256": sha256(args.tasks_file),
        "tasks_manifest_sha256": sha256(args.tasks_manifest),
        "model": args.model,
        "adapter": None if args.adapter is None else str(args.adapter),
        "run_label": args.run_label,
        "languages": args.languages,
        "max_new_tokens": args.max_new_tokens,
        "limit": args.limit,
        "seed": args.seed,
        "load_in_4bit": args.load_in_4bit,
        "ignore_comments": args.ignore_comments,
        "stop_policy": "official_chat_template_assistant_suffix",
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


def _verify_resume_manifest(existing: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in expected.items():
        if key == "status":
            continue
        if existing.get(key) != value:
            raise RuntimeError(
                f"resume manifest mismatch for {key}: {existing.get(key)!r} != {value!r}"
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
    )
    if not tokenizer.chat_template:
        raise RuntimeError("RepoQA requires a tokenizer chat template for the official HF prompt")
    model_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "local_files_only": args.local_files_only,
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


def main() -> None:
    args = parse_args()
    if "/" in args.run_label:
        raise ValueError("run-label must not contain '/' (the official scorer treats it as a model ID)")
    if args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    for path in (args.tool_root,):
        if not path.is_dir():
            raise FileNotFoundError(path)
    for path in (
        args.dataset,
        args.tasks_file,
        args.tasks_manifest,
        args.tree_sitter_library,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.adapter is not None and not args.adapter.is_dir():
        raise FileNotFoundError(args.adapter)

    tool_commit = subprocess.check_output(
        ["git", "-C", str(args.tool_root), "rev-parse", "HEAD"], text=True
    ).strip()
    expected_manifest = _manifest_payload(args, tool_commit)
    manifest_path = args.output_dir / "manifest.json"
    predictions_path = args.output_dir / "predictions.jsonl"
    scores_path = args.output_dir / "scores.json"

    completed: dict[str, dict[str, Any]] = {}
    if args.output_dir.exists():
        if not args.resume or not manifest_path.is_file() or not predictions_path.is_file():
            raise FileExistsError(
                f"refusing existing output without a complete --resume pair: {args.output_dir}"
            )
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _verify_resume_manifest(existing_manifest, expected_manifest)
        for row in _load_jsonl(predictions_path):
            key = task_key(row)
            if key in completed:
                raise RuntimeError(f"duplicate prediction in existing output: {key}")
            completed[key] = row
    else:
        args.output_dir.mkdir(parents=True)
        _write_json(manifest_path, expected_manifest)
        predictions_path.touch()

    all_tasks = _load_jsonl(args.tasks_file)
    tasks = select_tasks(all_tasks, args.languages, args.limit)
    if not tasks:
        raise RuntimeError("no RepoQA tasks selected")
    expected_keys = [task_key(task) for task in tasks]
    if len(expected_keys) != len(set(expected_keys)):
        raise RuntimeError("duplicate keys in selected RepoQA tasks")
    unexpected = set(completed) - set(expected_keys)
    if unexpected:
        raise RuntimeError(f"resume output contains tasks outside current selection: {sorted(unexpected)[:3]}")

    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    compute_score, construct_message_list, hacky_assistant_stop_seq = _import_official(
        args.tool_root
    )
    import tree_sitter_languages

    loaded_library = Path(tree_sitter_languages.__file__).resolve().parent / "languages.so"
    if loaded_library != args.tree_sitter_library.resolve():
        raise RuntimeError(
            f"tree-sitter package/library mismatch: loaded={loaded_library} expected={args.tree_sitter_library}"
        )

    pending = [task for task in tasks if task_key(task) not in completed]
    assistant_stop_text = None
    assistant_stop_token_ids = None
    if pending:
        model, tokenizer = _load_model_and_tokenizer(args)
        assistant_stop_text = hacky_assistant_stop_seq(tokenizer)
        assistant_stop_token_ids = stop_token_ids(tokenizer, assistant_stop_text)
        stopping_criteria = build_stopping_criteria(assistant_stop_token_ids)
        running_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        running_manifest["assistant_stop_text"] = assistant_stop_text
        running_manifest["assistant_stop_token_ids"] = assistant_stop_token_ids
        _write_json(manifest_path, running_manifest)
        model_limit = int(getattr(model.config, "max_position_embeddings", 0) or 0)
        with predictions_path.open("a", encoding="utf-8") as handle:
            for task in pending:
                prompt = compose_prompt(task)
                messages = construct_message_list(prompt, None)
                input_ids = render_chat_input_ids(tokenizer, messages).to(model.device)
                input_length = int(input_ids.size(-1))
                attention_mask = torch.ones_like(input_ids)
                if model_limit and input_length + args.max_new_tokens > model_limit:
                    raise RuntimeError(
                        "RepoQA prompt plus generation exceeds model context: "
                        f"task={task_key(task)} input={input_length} new={args.max_new_tokens} "
                        f"model_limit={model_limit}"
                    )
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        stopping_criteria=stopping_criteria,
                        max_new_tokens=args.max_new_tokens,
                        num_return_sequences=1,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                    )
                reply = tokenizer.decode(
                    generated[0, input_length:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                result = {**task, "output": [reply], "model_input_tokens": input_length}
                handle.write(json.dumps(result) + "\n")
                handle.flush()
                completed[task_key(task)] = result

    if assistant_stop_text is None:
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assistant_stop_text = existing_manifest.get("assistant_stop_text")
        assistant_stop_token_ids = existing_manifest.get("assistant_stop_token_ids")
    if not assistant_stop_text or not assistant_stop_token_ids:
        raise RuntimeError("RepoQA assistant stop sequence provenance is missing")

    ordered_outputs = [completed[key] for key in expected_keys]
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    scores = compute_score(args.run_label, dataset, ordered_outputs, args.ignore_comments)
    _write_json(scores_path, scores)
    input_lengths = [int(row["model_input_tokens"]) for row in ordered_outputs]
    completed_manifest = {
        **expected_manifest,
        "status": "completed",
        "records": len(ordered_outputs),
        "predictions_sha256": sha256(predictions_path),
        "scores_sha256": sha256(scores_path),
        "model_input_tokens_min": min(input_lengths),
        "model_input_tokens_max": max(input_lengths),
        "model_input_tokens_mean": sum(input_lengths) / len(input_lengths),
        "assistant_stop_text": assistant_stop_text,
        "assistant_stop_token_ids": assistant_stop_token_ids,
    }
    _write_json(manifest_path, completed_manifest)
    print(json.dumps(completed_manifest, indent=2))


if __name__ == "__main__":
    main()
