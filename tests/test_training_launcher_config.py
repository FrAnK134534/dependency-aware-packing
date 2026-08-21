from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "training_server" / "scripts" / "run_7b_8k_qlora.sh"


def _validate_topology(
    world_size: int,
    *,
    cuda_visible_devices: str,
    explicit_accumulation: int | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT / "implementation" / "src"),
            "VALIDATE_TOPOLOGY_ONLY": "1",
            "NPROC_PER_NODE": str(world_size),
            "MICRO_BATCH_SIZE": "2",
            "TARGET_GLOBAL_SEQUENCES_PER_STEP": "48",
            "CUDA_VISIBLE_DEVICES": cuda_visible_devices,
        }
    )
    if explicit_accumulation is not None:
        env["GRADIENT_ACCUMULATION_STEPS"] = str(explicit_accumulation)
    else:
        env.pop("GRADIENT_ACCUMULATION_STEPS", None)
    return subprocess.run(
        ["bash", str(LAUNCHER)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("world_size", "gpu_ids", "accumulation"),
    [
        (4, "0,1,2,3", 6),
        (6, "0,1,2,3,4,5", 4),
        (8, "0,1,2,3,4,5,6,7", 3),
    ],
)
def test_launcher_resolves_global_48(
    world_size: int,
    gpu_ids: str,
    accumulation: int,
) -> None:
    result = _validate_topology(world_size, cuda_visible_devices=gpu_ids)
    assert result.returncode == 0, result.stderr
    assert f"gradient_accumulation={accumulation}" in result.stdout
    assert "global_sequences_per_step=48" in result.stdout


def test_launcher_rejects_unsupported_world_size() -> None:
    result = _validate_topology(5, cuda_visible_devices="0,1,2,3,4")
    assert result.returncode == 2


def test_launcher_rejects_conflicting_accumulation() -> None:
    result = _validate_topology(
        6,
        cuda_visible_devices="0,1,2,3,4,5",
        explicit_accumulation=5,
    )
    assert result.returncode == 2


def test_launcher_rejects_visible_gpu_count_mismatch() -> None:
    result = _validate_topology(6, cuda_visible_devices="0,1,2,3")
    assert result.returncode == 2
