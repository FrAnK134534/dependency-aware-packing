from __future__ import annotations

import json
from pathlib import Path

import pytest

from dapacking.training.resume import (
    load_resume_training_state,
    resolve_resume_checkpoint,
    validate_resume_configuration,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _create_checkpoint(output_dir: Path, step: int, max_steps: int = 100) -> Path:
    checkpoint = output_dir / f"checkpoint-{step}"
    _write_json(
        checkpoint / "trainer_state.json",
        {"global_step": step, "max_steps": max_steps},
    )
    return checkpoint


def test_auto_resume_selects_highest_complete_checkpoint(
    tmp_path: Path,
) -> None:
    _create_checkpoint(tmp_path, 10)
    expected = _create_checkpoint(tmp_path, 30)
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "other-directory").mkdir()

    actual = resolve_resume_checkpoint("auto", tmp_path)

    assert actual == expected.resolve()


def test_auto_resume_reports_missing_checkpoint(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError, match="no valid checkpoint"):
        resolve_resume_checkpoint("auto", tmp_path)


def test_explicit_checkpoint_can_be_relative_to_output_dir(
    tmp_path: Path,
) -> None:
    expected = _create_checkpoint(tmp_path, 20)

    actual = resolve_resume_checkpoint("checkpoint-20", tmp_path)

    assert actual == expected.resolve()


def test_resume_uses_exact_checkpoint_active_token_state(
    tmp_path: Path,
) -> None:
    checkpoint = _create_checkpoint(tmp_path, 25, max_steps=100)
    _write_json(
        checkpoint / "active_token_state.json",
        {
            "global_step": 25,
            "total_global_active_tokens": 123_456,
        },
    )

    state = load_resume_training_state(
        checkpoint,
        tmp_path,
        expected_active_tokens_per_step=5_000.0,
    )

    assert state == {
        "global_step": 25,
        "checkpoint_max_steps": 100,
        "active_tokens": 123_456,
        "active_tokens_source": "checkpoint_active_token_state",
    }


def test_resume_uses_progress_log_then_estimates_unlogged_tail(
    tmp_path: Path,
) -> None:
    checkpoint = _create_checkpoint(tmp_path, 25, max_steps=100)
    progress = [
        {
            "event": "training_log",
            "step": 20,
            "active_tokens": 100_000,
        },
        {"event": "training_log", "step": 30, "active_tokens": 150_000},
    ]
    (tmp_path / "training_progress.jsonl").write_text(
        "\n".join(json.dumps(record) for record in progress) + "\n",
        encoding="utf-8",
    )

    state = load_resume_training_state(
        checkpoint,
        tmp_path,
        expected_active_tokens_per_step=5_000.0,
    )

    assert state is not None
    assert state["active_tokens"] == 125_000
    assert state["active_tokens_source"] == "training_progress_log_plus_estimate"


def test_launcher_exposes_resume_environment_variable() -> None:
    launcher = (
        Path(__file__).resolve().parents[1]
        / "training_server"
        / "scripts"
        / "run_7b_8k_qlora.sh"
    ).read_text(encoding="utf-8")

    assert "RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}" in launcher
    assert 'RESUME_ARGS=(--resume-from-checkpoint "${RESUME_FROM_CHECKPOINT}")' in launcher


def test_resume_configuration_validation_accepts_matching_run() -> None:
    previous = {
        "model": "model",
        "world_size": 8,
        "train_file_sha256": "abc",
        "budget": {
            "target_active_tokens": 1_000,
            "max_steps": 10,
            "dataset_samples": 4,
        },
    }

    validate_resume_configuration(previous, dict(previous))


def test_resume_configuration_validation_rejects_changed_budget() -> None:
    previous = {
        "model": "model",
        "world_size": 8,
        "budget": {"target_active_tokens": 1_000, "max_steps": 10},
    }
    current = {
        "model": "model",
        "world_size": 8,
        "budget": {"target_active_tokens": 2_000, "max_steps": 20},
    }

    with pytest.raises(ValueError, match="budget.target_active_tokens"):
        validate_resume_configuration(previous, current)
