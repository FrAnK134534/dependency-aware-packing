from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvaluationText:
    sample_id: str
    content: str


@dataclass
class TokenLossAccumulator:
    total_negative_log_likelihood: float = 0.0
    predicted_tokens: int = 0
    evaluated_samples: int = 0
    evaluated_batches: int = 0

    def add_batch(self, mean_loss: float, predicted_tokens: int, samples: int) -> None:
        if not math.isfinite(mean_loss):
            raise ValueError(f"mean_loss must be finite, got {mean_loss}")
        if predicted_tokens <= 0:
            raise ValueError("predicted_tokens must be positive")
        if samples <= 0:
            raise ValueError("samples must be positive")
        self.total_negative_log_likelihood += mean_loss * predicted_tokens
        self.predicted_tokens += predicted_tokens
        self.evaluated_samples += samples
        self.evaluated_batches += 1

    @property
    def token_weighted_loss(self) -> float:
        if self.predicted_tokens <= 0:
            raise ValueError("cannot calculate loss without predicted tokens")
        return self.total_negative_log_likelihood / self.predicted_tokens

    @property
    def perplexity(self) -> float:
        loss = self.token_weighted_loss
        return math.exp(loss) if loss < 709.0 else math.inf


@dataclass(frozen=True)
class ModelLossResult:
    candidate: str
    adapter: str | None
    evaluated_samples: int
    skipped_short_samples: int
    evaluated_batches: int
    predicted_tokens: int
    total_negative_log_likelihood: float
    token_weighted_loss: float
    perplexity: float
    model_load_seconds: float
    evaluation_seconds: float
    predicted_tokens_per_second: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def read_evaluation_texts(
    path: str | Path,
    *,
    limit: int | None = None,
) -> list[EvaluationText]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    input_path = Path(path)
    records: list[EvaluationText] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if limit is not None and len(records) >= limit:
                break
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {input_path} at line {line_number}: {exc}"
                ) from exc

            content = record.get("content", record.get("text"))
            if content is None:
                raise ValueError(
                    f"Record in {input_path} at line {line_number} has no "
                    "'content' or 'text' field."
                )
            text = str(content)
            if not text.strip():
                continue
            sample_id = str(
                record.get("sample_id", record.get("docid", f"record_{line_number:08d}"))
            )
            records.append(EvaluationText(sample_id=sample_id, content=text))

    if not records:
        raise ValueError(f"No non-empty evaluation records found in {input_path}")
    return records
