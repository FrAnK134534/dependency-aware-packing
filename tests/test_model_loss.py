import json
import math

import pytest

from dapacking.metrics.model_loss import TokenLossAccumulator, read_evaluation_texts


def test_read_evaluation_texts_supports_document_and_packed_records(tmp_path) -> None:
    input_path = tmp_path / "evaluation.jsonl"
    input_path.write_text(
        "\n".join(
            [
                json.dumps({"docid": "repo:a.py", "content": "print('a')"}),
                json.dumps({"sample_id": "sample_1", "text": "print('b')"}),
                json.dumps({"docid": "empty", "content": "  "}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = read_evaluation_texts(input_path)

    assert [record.sample_id for record in records] == ["repo:a.py", "sample_1"]
    assert [record.content for record in records] == ["print('a')", "print('b')"]


def test_token_loss_accumulator_uses_token_weighted_loss() -> None:
    accumulator = TokenLossAccumulator()
    accumulator.add_batch(mean_loss=2.0, predicted_tokens=10, samples=1)
    accumulator.add_batch(mean_loss=1.0, predicted_tokens=30, samples=2)

    assert accumulator.evaluated_samples == 3
    assert accumulator.evaluated_batches == 2
    assert accumulator.predicted_tokens == 40
    assert accumulator.total_negative_log_likelihood == pytest.approx(50.0)
    assert accumulator.token_weighted_loss == pytest.approx(1.25)
    assert accumulator.perplexity == pytest.approx(math.exp(1.25))


def test_token_loss_accumulator_rejects_empty_token_batch() -> None:
    accumulator = TokenLossAccumulator()

    with pytest.raises(ValueError, match="predicted_tokens"):
        accumulator.add_batch(mean_loss=1.0, predicted_tokens=0, samples=1)
