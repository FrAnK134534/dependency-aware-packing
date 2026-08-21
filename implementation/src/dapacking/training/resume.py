from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def resolve_resume_checkpoint(
    value: str | None,
    output_dir: Path,
) -> Path | None:
    if value is None or not value.strip():
        return None

    requested = value.strip()
    if requested.lower() == "auto":
        candidates: list[tuple[int, Path]] = []
        if output_dir.is_dir():
            for child in output_dir.iterdir():
                match = re.fullmatch(r"checkpoint-(\d+)", child.name)
                if (
                    match is not None
                    and child.is_dir()
                    and (child / "trainer_state.json").is_file()
                ):
                    candidates.append((int(match.group(1)), child))
        if not candidates:
            raise FileNotFoundError(
                "RESUME_FROM_CHECKPOINT=auto found no valid checkpoint-* "
                f"directory containing trainer_state.json under {output_dir}."
            )
        return max(candidates, key=lambda item: item[0])[1].resolve()

    checkpoint = Path(requested).expanduser()
    if not checkpoint.is_absolute() and not checkpoint.is_dir():
        output_relative = output_dir / checkpoint
        if output_relative.is_dir():
            checkpoint = output_relative
    if not checkpoint.is_dir():
        raise FileNotFoundError(
            f"Resume checkpoint directory does not exist: {checkpoint}"
        )
    if not (checkpoint / "trainer_state.json").is_file():
        raise FileNotFoundError(
            f"Resume checkpoint is incomplete: {checkpoint}/trainer_state.json "
            "is missing."
        )
    return checkpoint.resolve()


def load_resume_training_state(
    checkpoint: Path | None,
    output_dir: Path,
    *,
    expected_active_tokens_per_step: float,
) -> dict[str, int | str | None] | None:
    if checkpoint is None:
        return None

    trainer_state = read_json_object(checkpoint / "trainer_state.json")
    global_step = int(trainer_state.get("global_step", 0))
    if global_step <= 0:
        raise ValueError(
            f"Resume checkpoint has invalid global_step={global_step}: {checkpoint}"
        )
    checkpoint_max_steps = trainer_state.get("max_steps")

    active_state_path = checkpoint / "active_token_state.json"
    if active_state_path.is_file():
        active_state = read_json_object(active_state_path)
        state_step = int(active_state.get("global_step", -1))
        if state_step != global_step:
            raise ValueError(
                "Checkpoint active-token state does not match trainer state: "
                f"active_token_step={state_step}, trainer_step={global_step}."
            )
        active_tokens = int(active_state.get("total_global_active_tokens", -1))
        if active_tokens < 0:
            raise ValueError(
                f"Checkpoint has invalid total_global_active_tokens={active_tokens}: "
                f"{active_state_path}"
            )
        return {
            "global_step": global_step,
            "checkpoint_max_steps": (
                int(checkpoint_max_steps)
                if checkpoint_max_steps is not None
                else None
            ),
            "active_tokens": active_tokens,
            "active_tokens_source": "checkpoint_active_token_state",
        }

    logged_step, logged_tokens = _find_latest_logged_active_tokens(
        [
            checkpoint.parent / "training_progress.jsonl",
            output_dir / "training_progress.jsonl",
        ],
        maximum_step=global_step,
    )
    if logged_step is not None and logged_tokens is not None:
        estimated_tail = round(
            (global_step - logged_step) * expected_active_tokens_per_step
        )
        source = (
            "training_progress_log"
            if logged_step == global_step
            else "training_progress_log_plus_estimate"
        )
        active_tokens = logged_tokens + estimated_tail
    else:
        active_tokens = round(global_step * expected_active_tokens_per_step)
        source = "budget_estimate"

    return {
        "global_step": global_step,
        "checkpoint_max_steps": (
            int(checkpoint_max_steps) if checkpoint_max_steps is not None else None
        ),
        "active_tokens": active_tokens,
        "active_tokens_source": source,
    }


def validate_resume_configuration(
    previous: dict[str, Any],
    current: dict[str, Any],
) -> None:
    scalar_fields = (
        "model",
        "tokenizer",
        "train_file_sha256",
        "validation_file_sha256",
        "world_size",
        "max_seq_length",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "target_global_sequences_per_step",
        "topology_label",
        "optim",
        "save_total_limit",
        "learning_rate",
        "lr_scheduler_type",
        "seed",
        "bf16",
        "load_in_4bit",
        "gradient_checkpointing",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "target_modules",
    )
    mismatches: list[str] = []
    for field in scalar_fields:
        if field in previous and previous[field] != current.get(field):
            mismatches.append(
                f"{field}: previous={previous[field]!r}, current={current.get(field)!r}"
            )

    previous_budget = previous.get("budget")
    current_budget = current.get("budget")
    if isinstance(previous_budget, dict) and isinstance(current_budget, dict):
        for field in (
            "mode",
            "target_active_tokens",
            "max_steps",
            "dataset_samples",
            "dataset_active_tokens",
            "global_sequences_per_step",
        ):
            if (
                field in previous_budget
                and previous_budget[field] != current_budget.get(field)
            ):
                mismatches.append(
                    f"budget.{field}: previous={previous_budget[field]!r}, "
                    f"current={current_budget.get(field)!r}"
                )

    if mismatches:
        details = "; ".join(mismatches)
        raise ValueError(
            "Resume configuration differs from the original run. Reuse the exact "
            f"training command and inputs. Mismatches: {details}"
        )


def read_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON file: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def _find_latest_logged_active_tokens(
    paths: list[Path],
    *,
    maximum_step: int,
) -> tuple[int | None, int | None]:
    latest_step: int | None = None
    latest_tokens: int | None = None
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("event") not in {"training_log", "checkpoint"}:
                    continue
                if "step" not in record or "active_tokens" not in record:
                    continue
                step = int(record["step"])
                active_tokens = int(record["active_tokens"])
                if (
                    0 <= step <= maximum_step
                    and active_tokens >= 0
                    and (latest_step is None or step > latest_step)
                ):
                    latest_step = step
                    latest_tokens = active_tokens
    return latest_step, latest_tokens
