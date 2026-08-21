from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).parents[1]
    / "evaluation"
    / "scripts"
    / "run_crosscodeeval_peft.py"
)
SPEC = importlib.util.spec_from_file_location("run_crosscodeeval_peft", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeTokenizer:
    def __init__(self) -> None:
        self.truncation_side = "right"
        self._ids: dict[str, int] = {}

    def tokenize(self, text: str) -> list[str]:
        return text.replace("\n", " \n ").split()

    def __call__(
        self,
        text: str,
        *,
        truncation: bool,
        max_length: int,
        add_special_tokens: bool,
    ) -> dict[str, list[int]]:
        del add_special_tokens
        tokens = self.tokenize(text)
        if truncation and len(tokens) > max_length:
            if self.truncation_side == "left":
                tokens = tokens[-max_length:]
            else:
                tokens = tokens[:max_length]
        ids = []
        for token in tokens:
            if token not in self._ids:
                self._ids[token] = len(self._ids) + 1
            ids.append(self._ids[token])
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_baseline_left_truncates_target_prompt() -> None:
    tokenizer = FakeTokenizer()
    example = {"prompt": "zero one two three four five"}
    features = MODULE.build_features(
        example,
        tokenizer,
        language="python",
        mode="baseline",
        max_seq_length=6,
        generation_length=2,
        crossfile_seq_length=2,
    )
    expected = tokenizer("two three four five", truncation=True, max_length=4, add_special_tokens=True)
    assert features == expected


def test_retrieval_context_keeps_same_official_fragment_format() -> None:
    tokenizer = FakeTokenizer()
    example = {
        "prompt": "target tail",
        "crossfile_context": {
            "list": [
                {
                    "score": 1.0,
                    "filename": "support.py",
                    "retrieved_chunk": "def support():\n    return 1",
                }
            ]
        },
    }
    text = MODULE.compose_crossfile_text(
        example,
        tokenizer,
        "python",
        token_budget=100,
    )
    assert text.startswith("# Here are some relevant code fragments")
    assert "# the below code fragment is found in support.py" in text
    assert "# def support():" in text
    assert "#     return 1" in text


def test_retrieval_stops_at_first_fragment_that_does_not_fit() -> None:
    tokenizer = FakeTokenizer()
    example = {
        "prompt": "target",
        "crossfile_context": {
            "list": [
                {"score": 2.0, "filename": "large.py", "retrieved_chunk": "a b c d e f"},
                {"score": 1.0, "filename": "small.py", "retrieved_chunk": "x"},
            ]
        },
    }
    header_tokens = len(
        tokenizer.tokenize("# Here are some relevant code fragments from other files of the repo:\n\n")
    )
    text = MODULE.compose_crossfile_text(
        example,
        tokenizer,
        "python",
        token_budget=header_tokens + 2,
    )
    assert text == ""


def test_batches_preserve_order() -> None:
    assert list(MODULE.batches([0, 1, 2, 3, 4], 2)) == [[0, 1], [2, 3], [4]]


@pytest.mark.parametrize(
    ("mode", "filename"),
    [
        ("baseline", "line_completion.jsonl"),
        ("retrieval", "line_completion_rg1_unixcoder_cosine_sim.jsonl"),
        (
            "retrieval_with_reference",
            "line_completion_oracle_unixcoder_cosine_sim.jsonl",
        ),
    ],
)
def test_official_prompt_mode_mapping(mode: str, filename: str) -> None:
    MODULE._validate_prompt_mode(mode, Path(filename))


@pytest.mark.parametrize(
    ("mode", "filename"),
    [
        ("baseline", "line_completion_rg1_unixcoder_cosine_sim.jsonl"),
        ("retrieval", "line_completion_oracle_unixcoder_cosine_sim.jsonl"),
        (
            "retrieval_with_reference",
            "line_completion_rg1_unixcoder_cosine_sim.jsonl",
        ),
    ],
)
def test_official_prompt_mode_mapping_rejects_mislabeled_inputs(
    mode: str,
    filename: str,
) -> None:
    with pytest.raises(ValueError):
        MODULE._validate_prompt_mode(mode, Path(filename))
