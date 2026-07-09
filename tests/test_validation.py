from dapacking.data.documents import Document
from dapacking.graph.edges import DependencyEdge
from dapacking.metrics.validation import (
    ControlValidationConfig,
    DependencyValidationConfig,
    build_control_validation_records,
    build_dependency_validation_records,
)


def test_build_dependency_validation_records_uses_strong_edges_by_default() -> None:
    documents = [
        Document(
            "repo:README.md",
            "Use src/model.py",
            {"repo": "repo", "path": "README.md", "source_type": "readme"},
        ),
        Document(
            "repo:src/model.py",
            "class Model: pass",
            {"repo": "repo", "path": "src/model.py", "source_type": "source"},
        ),
        Document(
            "repo:src/utils.py",
            "def helper(): pass",
            {"repo": "repo", "path": "src/utils.py", "source_type": "source"},
        ),
    ]
    edges = [
        DependencyEdge(
            source_docid="repo:README.md",
            target_docid="repo:src/model.py",
            relation="readme_code_relation+same_repo",
            weight=0.7,
            metadata={"labels": ["readme_code_relation", "same_repo"]},
        ),
        DependencyEdge(
            source_docid="repo:src/model.py",
            target_docid="repo:src/utils.py",
            relation="same_directory+same_repo",
            weight=0.35,
            metadata={"labels": ["same_directory", "same_repo"]},
        ),
    ]

    records = build_dependency_validation_records(
        documents,
        edges,
        DependencyValidationConfig(max_examples_per_relation=5),
    )

    assert len(records) == 1
    assert records[0]["primary_relation"] == "readme_code_relation"
    assert records[0]["context_with_dependency"].startswith("<doc id=\"repo:README.md\"")
    assert records[0]["context_without_dependency"].startswith("<doc id=\"repo:src/model.py\"")
    assert records[0]["target_text"] == "class Model: pass"


def test_build_dependency_validation_records_can_include_weak_edges() -> None:
    documents = [
        Document(
            "repo:src/model.py",
            "class Model: pass",
            {"repo": "repo", "path": "src/model.py", "source_type": "source"},
        ),
        Document(
            "repo:src/utils.py",
            "def helper(): pass",
            {"repo": "repo", "path": "src/utils.py", "source_type": "source"},
        ),
    ]
    edges = [
        DependencyEdge(
            source_docid="repo:src/model.py",
            target_docid="repo:src/utils.py",
            relation="same_directory+same_repo",
            weight=0.35,
            metadata={"labels": ["same_directory", "same_repo"]},
        )
    ]

    records = build_dependency_validation_records(
        documents,
        edges,
        DependencyValidationConfig(max_examples_per_relation=5, include_weak=True),
    )

    assert len(records) == 1
    assert records[0]["primary_relation"] == "same_directory"


def test_build_control_validation_records_creates_non_edge_and_cross_group_controls() -> None:
    documents = [
        Document("repo_a:a.py", "A", {"repo": "repo_a", "path": "a.py", "source_type": "source"}),
        Document("repo_a:b.py", "B", {"repo": "repo_a", "path": "b.py", "source_type": "source"}),
        Document("repo_b:c.py", "C", {"repo": "repo_b", "path": "c.py", "source_type": "source"}),
    ]
    edges = [
        DependencyEdge(
            source_docid="repo_a:a.py",
            target_docid="repo_a:b.py",
            relation="import_relation+same_repo",
            weight=1.1,
            metadata={"labels": ["import_relation", "same_repo"]},
        )
    ]

    records = build_control_validation_records(
        documents,
        edges,
        ControlValidationConfig(max_examples_per_control=2, seed=1),
    )

    relation_counts = {record["primary_relation"] for record in records}
    assert "random_cross_group" in relation_counts
    assert all(record["relation"] != "import_relation+same_repo" for record in records)
    assert all("control_type" in record["metadata"] for record in records)
