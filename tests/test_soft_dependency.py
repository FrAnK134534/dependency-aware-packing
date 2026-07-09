from dapacking.data.documents import Document
from dapacking.graph.soft_dependency import (
    SOFT_RULE_LABEL,
    SoftDependencyConfig,
    build_soft_dependency_edges,
)


def test_build_soft_dependency_edges_uses_rule_features() -> None:
    docs = [
        Document(
            "repo:docs/trainer.md",
            "Trainer.fit runs the training loop and configures the optimizer.",
            {
                "repo": "repo",
                "path": "docs/trainer.md",
                "source_type": "api_doc",
                "api_name": "Trainer.fit",
            },
        ),
        Document(
            "repo:examples/train.py",
            "trainer = Trainer()\ntrainer.fit(dataset)",
            {"repo": "repo", "path": "examples/train.py", "source_type": "example"},
        ),
        Document(
            "repo:notes/release.md",
            "wheel packaging changelog",
            {"repo": "repo", "path": "notes/release.md", "source_type": "text_section"},
        ),
    ]

    edges = build_soft_dependency_edges(
        docs,
        SoftDependencyConfig(min_soft_score=0.05, require_positive_channels=1),
    )

    matching = [
        edge
        for edge in edges
        if edge.source_docid == "repo:docs/trainer.md"
        and edge.target_docid == "repo:examples/train.py"
    ]
    assert matching
    assert matching[0].relation == SOFT_RULE_LABEL
    assert matching[0].metadata["labels"] == [SOFT_RULE_LABEL]
    assert matching[0].metadata["soft_features"]["shared_symbol_score"] > 0


def test_soft_dependency_respects_top_k_per_target() -> None:
    docs = [
        Document(
            f"repo:doc{i}.md",
            f"shared optimizer trainer token {i}",
            {"repo": "repo", "path": f"doc{i}.md", "source_type": "technical_doc"},
        )
        for i in range(5)
    ]

    edges = build_soft_dependency_edges(
        docs,
        SoftDependencyConfig(min_soft_score=0.01, top_k_per_target=1, require_positive_channels=1),
    )

    counts_by_target: dict[str, int] = {}
    for edge in edges:
        counts_by_target[edge.target_docid] = counts_by_target.get(edge.target_docid, 0) + 1
    assert all(count <= 1 for count in counts_by_target.values())
