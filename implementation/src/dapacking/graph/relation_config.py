from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


DEFAULT_HIGH_PRECISION_RELATIONS = (
    "import_relation",
    "test_source_relation",
    "hyperlink_relation",
)

DEFAULT_NOISY_RELATIONS = (
    "readme_code_relation",
    "docs_code_relation",
    "example_code_relation",
)


@dataclass(frozen=True)
class RelationConfig:
    name: str = "main_high_precision"
    allowed_relations: tuple[str, ...] = DEFAULT_HIGH_PRECISION_RELATIONS
    noisy_relations: tuple[str, ...] = DEFAULT_NOISY_RELATIONS


def load_relation_config(path: str | Path | None = None) -> RelationConfig:
    if path is None:
        return RelationConfig()

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    return RelationConfig(
        name=str(raw.get("name") or config_path.stem),
        allowed_relations=_tuple(raw.get("allowed_relations"), DEFAULT_HIGH_PRECISION_RELATIONS),
        noisy_relations=_tuple(raw.get("noisy_relations"), DEFAULT_NOISY_RELATIONS),
    )


def _tuple(value: object, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)
