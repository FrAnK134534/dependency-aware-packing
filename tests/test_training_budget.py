import pytest

from dapacking.training.budget import resolve_training_budget


def test_resolve_training_budget_uses_shared_active_token_target() -> None:
    budget = resolve_training_budget(
        [100, 200],
        world_size=8,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        target_active_tokens=9_600,
    )

    assert budget.mode == "target_active_tokens"
    assert budget.global_sequences_per_step == 32
    assert budget.expected_active_tokens_per_step == 4_800
    assert budget.max_steps == 2
    assert budget.estimated_total_active_tokens == 9_600
    assert budget.estimated_budget_delta == 0


def test_resolve_training_budget_supports_explicit_smoke_steps() -> None:
    budget = resolve_training_budget(
        [128, 128],
        world_size=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=20,
    )

    assert budget.mode == "max_steps"
    assert budget.target_active_tokens is None
    assert budget.max_steps == 20
    assert budget.estimated_total_active_tokens == 2_560


def test_resolve_training_budget_rejects_ambiguous_limits() -> None:
    with pytest.raises(ValueError, match="not both"):
        resolve_training_budget(
            [128],
            world_size=8,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            target_active_tokens=100_000_000,
            max_steps=20,
        )
