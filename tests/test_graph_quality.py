from dependency_graph.scripts.report_graph_quality import render_report
from dapacking.data.documents import Document
from dapacking.graph.edges import DependencyEdge


def test_report_graph_quality_includes_core_counts() -> None:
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
        ),
    ]

    report = render_report(documents, edges)

    assert "Dependency Graph Quality Report" in report
    assert "num_documents: 2" in report
    assert "hard_edge_count: 1" in report
    assert "soft_edge_count: 1" in report
    assert "Soft Gate-Hit Distribution" in report
    assert "Top Hub Documents" in report
    assert "shared_symbol_score" in report
    assert "test_source_relation" in report
