from dependency_graph.scripts.merge_dependency_edges import merge_dependency_edges

from dapacking.graph.edges import DependencyEdge


def test_merge_dependency_edges_preserves_hard_and_soft_metadata() -> None:
    hard = [
        DependencyEdge(
            "repo:a.py",
            "repo:b.py",
            "import_relation+same_repo",
            1.1,
            {"labels": ["import_relation", "same_repo"], "repo": "repo"},
        )
    ]
    soft = [
        DependencyEdge(
            "repo:a.py",
            "repo:b.py",
            "soft_rule_dependency",
            0.4,
            {
                "labels": ["soft_rule_dependency"],
                "soft_weight": 0.4,
                "soft_features": {"bm25_score": 0.8},
            },
        )
    ]

    merged = merge_dependency_edges(hard, soft)

    assert len(merged) == 1
    edge = merged[0]
    assert edge.source_docid == "repo:a.py"
    assert edge.target_docid == "repo:b.py"
    assert "import_relation" in edge.metadata["hard_labels"]
    assert "soft_rule_dependency" in edge.metadata["soft_labels"]
    assert edge.metadata["hard_weight"] == 1.1
    assert edge.metadata["soft_weight"] == 0.4
    assert edge.metadata["soft_features"] == [{"bm25_score": 0.8}]
    assert edge.weight == 1.5
