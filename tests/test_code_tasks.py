import json

import pytest

from dapacking.data.documents import Document
from dapacking.graph.edges import DependencyEdge
from dapacking.metrics.code_tasks import (
    CodeTask,
    CodeTaskBuildConfig,
    build_code_tasks,
    edit_similarity,
    identifier_f1,
    read_code_tasks,
    score_code_prediction,
    summarize_code_task_records,
)
from dapacking.utils.tokenization import configure_tokenizer


def _task(task_type: str, reference: str, answers: tuple[str, ...] = ()) -> CodeTask:
    return CodeTask(
        task_id="task_1",
        task_type=task_type,
        prompt="prompt",
        reference=reference,
        answers=answers,
        metadata={"context_length": 8192},
        max_new_tokens=32,
    )


def test_completion_metrics_report_exact_edit_and_identifier_scores() -> None:
    task = _task("cross_file_completion", "def answer(value):\n    return value\n")

    exact = score_code_prediction(task, task.reference)
    partial = score_code_prediction(task, "def answer(x):\n    return x\n")

    assert exact["exact_match"] == 1.0
    assert exact["edit_similarity"] == 1.0
    assert exact["identifier_f1"] == 1.0
    assert 0.0 < partial["edit_similarity"] < 1.0
    assert 0.0 < partial["identifier_f1"] < 1.0
    assert edit_similarity("", "") == 1.0
    assert identifier_f1("", "") == 1.0


def test_retrieval_metrics_accept_answer_inside_generated_text() -> None:
    task = _task("dependency_retrieval", "src/api.py", ("src/api.py",))

    metrics = score_code_prediction(task, "The answer is src/api.py")

    assert metrics["exact_match"] == 0.0
    assert metrics["substring_match"] == 1.0
    assert metrics["token_f1"] > 0.0


def test_read_code_tasks_rejects_duplicate_ids(tmp_path) -> None:
    path = tmp_path / "tasks.jsonl"
    record = {
        "task_id": "duplicate",
        "task_type": "code_needle",
        "prompt": "find key",
        "reference": "abc",
        "answers": ["abc"],
        "max_new_tokens": 8,
    }
    path.write_text(
        json.dumps(record) + "\n" + json.dumps(record) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        read_code_tasks(path)


def test_build_code_tasks_uses_held_out_edges_and_requested_length() -> None:
    configure_tokenizer("simple")
    source = Document(
        "repo:src/api.py",
        "def helper(value):\n    return value\n",
        {"repo": "repo", "path": "src/api.py", "source_type": "source"},
    )
    target = Document(
        "repo:src/main.py",
        "".join(f"line_{index} = {index}\n" for index in range(20)),
        {"repo": "repo", "path": "src/main.py", "source_type": "source"},
    )
    distractor = Document(
        "repo:src/other.py",
        "def unrelated():\n    return None\n",
        {"repo": "repo", "path": "src/other.py", "source_type": "source"},
    )
    edge = DependencyEdge(
        source_docid=source.docid,
        target_docid=target.docid,
        relation="import_relation+same_repo",
        weight=1.0,
        metadata={"labels": ["import_relation", "same_repo"]},
    )

    tasks = build_code_tasks(
        [source, target, distractor],
        [edge],
        task_types=("cross_file_completion", "dependency_retrieval", "code_needle"),
        config=CodeTaskBuildConfig(
            max_seq_length=8192,
            max_examples_per_relation=1,
            completion_lines=4,
            completion_max_new_tokens=32,
            retrieval_distractors=1,
            needle_examples_per_depth=1,
            needle_depths=(0.5,),
            seed=7,
        ),
    )

    assert {task.task_type for task in tasks} == {
        "cross_file_completion",
        "dependency_retrieval",
        "code_needle",
    }
    assert all(task.metadata["context_length"] == 8192 for task in tasks)
    retrieval = next(task for task in tasks if task.task_type == "dependency_retrieval")
    assert retrieval.reference == "src/api.py"
    assert "src/api.py" in retrieval.prompt


def test_code_task_summary_separates_task_types_and_depths() -> None:
    records = [
        {
            "candidate": "base",
            "task_type": "code_needle",
            "exact_match": 1.0,
            "edit_similarity": None,
            "identifier_f1": None,
            "substring_match": 1.0,
            "token_f1": 1.0,
            "metadata": {"context_length": 8192, "insertion_depth": 0.5},
        },
        {
            "candidate": "base",
            "task_type": "code_needle",
            "exact_match": 0.0,
            "edit_similarity": None,
            "identifier_f1": None,
            "substring_match": 0.0,
            "token_f1": 0.0,
            "metadata": {"context_length": 8192, "insertion_depth": 0.5},
        },
    ]

    summaries = summarize_code_task_records(records)

    assert len(summaries) == 1
    assert summaries[0]["records"] == 2
    assert summaries[0]["exact_match"] == pytest.approx(0.5)
