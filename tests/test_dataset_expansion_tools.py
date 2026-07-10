from pathlib import Path

from data_pipeline.scripts.report_dataset_quality import render_report
from data_pipeline.scripts.validate_external_manifest import (
    validate_header,
    validate_records,
)
from data_pipeline.scripts.validate_repo_manifest import RepoRow, validate_rows
from dapacking.data.documents import Document
from dapacking.graph.edges import DependencyEdge


def test_validate_repo_manifest_rejects_duplicate_name_and_url() -> None:
    rows = [
        RepoRow(1, "requests", "https://github.com/psf/requests.git"),
        RepoRow(2, "requests", "https://github.com/psf/requests.git"),
    ]

    errors = validate_rows(rows)

    assert any("duplicate repo name" in error for error in errors)
    assert any("duplicate repo url" in error for error in errors)


def test_validate_external_manifest_requires_schema_and_source_kind() -> None:
    header_errors = validate_header(["source_id", "source_kind"])
    assert "missing required column: location" in header_errors

    records = [
        {
            "source_id": "bad",
            "source_kind": "web",
            "location": "not-a-url",
            "collection": "docs",
            "license": "",
            "title": "Bad",
            "source_type": "technical_doc",
            "document_id": "bad",
            "term": "",
            "api_name": "",
        }
    ]

    errors = validate_records(records, Path("manifest.tsv"), require_local_exists=False)

    assert any("missing license" in error for error in errors)
    assert any("invalid source_kind" in error for error in errors)


def test_report_dataset_quality_includes_core_counts() -> None:
    documents = [
        Document(
            "repo:src/a.py",
            "def a(): pass",
            {"repo": "repo", "path": "src/a.py", "source_type": "source", "language": "python"},
        ),
        Document(
            "repo:tests/test_a.py",
            "from src.a import a",
            {"repo": "repo", "path": "tests/test_a.py", "source_type": "test", "language": "python"},
        ),
    ]
    edges = [
        DependencyEdge(
            "repo:src/a.py",
            "repo:tests/test_a.py",
            "test_source_relation+same_repo",
            1.0,
            {
                "labels": ["test_source_relation", "same_repo"],
                "source_path": "src/a.py",
                "target_path": "tests/test_a.py",
            },
        ),
        DependencyEdge(
            "repo:src/a.py",
            "repo:tests/test_a.py",
            "soft_rule_dependency",
            0.5,
            {
                "labels": ["soft_rule_dependency"],
                "soft_gate_hits": ["shared_symbol_score"],
                "soft_features": [{"shared_symbol_score": 1.0}],
            },
        )
    ]

    report = render_report(documents, edges)

    assert "num_documents: 2" in report
    assert "hard_edge_count: 1" in report
    assert "soft_edge_count: 1" in report
    assert "Soft Gate-Hit Distribution" in report
    assert "Top Hub Documents" in report
    assert "shared_symbol_score" in report
    assert "test_source_relation" in report
