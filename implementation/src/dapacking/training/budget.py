from __future__ import annotations

from dataclasses import asdict, dataclass
from math import floor


@dataclass(frozen=True)
class TrainingBudget:
    mode: str
    target_active_tokens: int | None
    max_steps: int
    dataset_samples: int
    dataset_active_tokens: int
    mean_active_tokens_per_sample: float
    global_sequences_per_step: int
    expected_active_tokens_per_step: float
    estimated_total_active_tokens: int
    estimated_budget_delta: int | None

    def to_dict(self) -> dict[str, int | float | str | None]:
        return asdict(self)


def resolve_training_budget(
    active_token_lengths: list[int],
    *,
    world_size: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    target_active_tokens: int | None = None,
    max_steps: int | None = None,
) -> TrainingBudget:
    """Resolve optimizer steps from a shared active-token target.

    The target is identical across packing methods, while max_steps may differ
    because their packed windows can have different active lengths.
    """

    if not active_token_lengths:
        raise ValueError("active_token_lengths must not be empty")
    if any(length <= 0 for length in active_token_lengths):
        raise ValueError("all active token lengths must be positive")
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if per_device_train_batch_size <= 0:
        raise ValueError("per_device_train_batch_size must be positive")
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive")
    if target_active_tokens is not None and target_active_tokens <= 0:
        raise ValueError("target_active_tokens must be positive")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if target_active_tokens is not None and max_steps is not None:
        raise ValueError("set target_active_tokens or max_steps, not both")
    if target_active_tokens is None and max_steps is None:
        raise ValueError("target_active_tokens or max_steps is required")

    dataset_active_tokens = sum(active_token_lengths)
    mean_active_tokens = dataset_active_tokens / len(active_token_lengths)
    global_sequences_per_step = (
        world_size * per_device_train_batch_size * gradient_accumulation_steps
    )
    expected_tokens_per_step = mean_active_tokens * global_sequences_per_step

    if target_active_tokens is not None:
        raw_steps = target_active_tokens / expected_tokens_per_step
        resolved_steps = max(1, floor(raw_steps + 0.5))
        mode = "target_active_tokens"
    else:
        resolved_steps = int(max_steps)
        mode = "max_steps"

    estimated_total = round(resolved_steps * expected_tokens_per_step)
    delta = estimated_total - target_active_tokens if target_active_tokens is not None else None
    return TrainingBudget(
        mode=mode,
        target_active_tokens=target_active_tokens,
        max_steps=resolved_steps,
        dataset_samples=len(active_token_lengths),
        dataset_active_tokens=dataset_active_tokens,
        mean_active_tokens_per_sample=mean_active_tokens,
        global_sequences_per_step=global_sequences_per_step,
        expected_active_tokens_per_step=expected_tokens_per_step,
        estimated_total_active_tokens=estimated_total,
        estimated_budget_delta=delta,
    )
