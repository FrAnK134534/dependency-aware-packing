from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "scripts"
    / "verify_packed_candidate.py"
)
SPEC = importlib.util.spec_from_file_location("verify_packed_candidate", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeTokenizer:
    def encode(self, content: str, *, add_special_tokens: bool) -> list[str]:
        assert add_special_tokens is False
        return content.split()


class FakeAutoTokenizer:
    @staticmethod
    def from_pretrained(name: str, *, local_files_only: bool) -> FakeTokenizer:
        assert name == "fake-tokenizer"
        assert local_files_only is True
        return FakeTokenizer()


def test_verify_packed_candidate_accepts_complete_unique_in_budget_input(
    tmp_path: Path,
    monkeypatch,
) -> None:
    documents = tmp_path / "documents.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    output = tmp_path / "verification.json"
    documents.write_text(
        "".join(
            json.dumps({"docid": docid, "content": docid}) + "\n"
            for docid in ("a", "b")
        ),
        encoding="utf-8",
    )
    candidate.write_text(
        json.dumps(
            {
                "sample_id": "window-0",
                "docids": ["a", "b"],
                "content": "one two",
                "stats": {"tokens": 2},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(
        MODULE,
        "parse_args",
        lambda: SimpleNamespace(
            documents=documents,
            candidate=candidate,
            tokenizer="fake-tokenizer",
            max_tokens=2,
            output=output,
            local_files_only=True,
        ),
    )

    MODULE.main()

    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["valid"] is True
    assert report["observed_documents"] == 2
    assert report["overflow_windows"] == 0
    assert report["stats_token_mismatches"] == 0
