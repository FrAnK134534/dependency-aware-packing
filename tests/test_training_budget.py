import pytest

from dapacking.training.budget import (
    resolve_gradient_accumulation_steps,
    resolve_training_budget,
)


@pytest.mark.parametrize(("world_size", "expected"), [(4, 6), (6, 4), (8, 3)])
def test_resolve_gradient_accumulation_keeps_global_batch_48(
    world_size: int,
    expected: int,
) -> None:
    assert resolve_gradient_accumulation_steps(
        world_size=world_size,
        micro_batch_size=2,
        target_global_sequences_per_step=48,
    ) == expected


def test_resolve_gradient_accumulation_rejects_non_divisible_topology() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        resolve_gradient_accumulation_steps(
            world_size=5,
            micro_batch_size=2,
            target_global_sequences_per_step=48,
        )


def test_resolve_gradient_accumulation_rejects_conflicting_explicit_value() -> None:
    with pytest.raises(ValueError, match="resolves to 4"):
        resolve_gradient_accumulation_steps(
            world_size=6,
            micro_batch_size=2,
            target_global_sequences_per_step=48,
            explicit_gradient_accumulation_steps=5,
        )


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


def test_resolve_training_budget_supports_target_with_max_steps_override() -> None:
    budget = resolve_training_budget(
        [100, 200],
        world_size=8,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        target_active_tokens=9_600,
        max_steps_override=3,
    )

    assert budget.mode == "target_active_tokens_with_max_steps_override"
    assert budget.target_active_tokens == 9_600
    assert budget.max_steps == 3
    assert budget.estimated_total_active_tokens == 14_400
    assert budget.estimated_budget_delta == 4_800


def test_resolve_training_budget_rejects_override_without_target() -> None:
    with pytest.raises(ValueError, match="requires target_active_tokens"):
        resolve_training_budget(
            [128],
            world_size=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            max_steps_override=20,
        )


def test_resolve_training_budget_rejects_override_with_legacy_max_steps() -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_training_budget(
            [128],
            world_size=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            max_steps=20,
            max_steps_override=21,
        )
