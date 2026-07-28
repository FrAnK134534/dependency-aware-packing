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
    assert matching[0].metadata["structure_gated"] is True
    assert matching[0].metadata["soft_gate_hits"]


def test_soft_dependency_respects_top_k_per_target() -> None:
    docs = [
        Document(
            f"repo:doc{i}.md",
            f"Trainer.fit optimizer trainer token {i}",
            {
                "repo": "repo",
                "path": f"docs/trainer_{i}.md",
                "source_type": "technical_doc",
                "api_name": "Trainer.fit",
            },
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
    assert edges
    assert all(count <= 1 for count in counts_by_target.values())


def test_soft_dependency_requires_structure_gate_by_default() -> None:
    docs = [
        Document(
            "repo:a.md",
            "optimizer scheduler gradient checkpoint batch token shared repeated",
            {"repo": "repo", "path": "alpha/a.md", "source_type": "text_section"},
        ),
        Document(
            "other:b.md",
            "optimizer scheduler gradient checkpoint batch token shared repeated",
            {"repo": "other", "path": "beta/b.md", "source_type": "text_section"},
        ),
    ]

    gated_edges = build_soft_dependency_edges(
        docs,
        SoftDependencyConfig(
            min_soft_score=0.01,
            require_positive_channels=1,
            same_group_only=False,
        ),
    )
    ungated_edges = build_soft_dependency_edges(
        docs,
        SoftDependencyConfig(
            min_soft_score=0.01,
            require_positive_channels=1,
            require_structure_gate=False,
            same_group_only=False,
        ),
    )

    assert gated_edges == []
    assert ungated_edges


def test_build_soft_dependency_edges_workers_match_serial() -> None:
    docs = [
        Document(
            "repo1:docs/trainer.md",
            "Trainer.fit optimizer training loop",
            {
                "repo": "repo1",
                "path": "docs/trainer.md",
                "source_type": "api_doc",
                "api_name": "Trainer.fit",
            },
        ),
        Document(
            "repo1:examples/train.py",
            "trainer = Trainer()\ntrainer.fit(dataset)",
            {"repo": "repo1", "path": "examples/train.py", "source_type": "example"},
        ),
        Document(
            "repo2:docs/model.md",
            "Model.forward inference loop",
            {
                "repo": "repo2",
                "path": "docs/model.md",
                "source_type": "api_doc",
                "api_name": "Model.forward",
            },
        ),
        Document(
            "repo2:examples/model.py",
            "model = Model()\nmodel.forward(batch)",
            {"repo": "repo2", "path": "examples/model.py", "source_type": "example"},
        ),
    ]
    config = SoftDependencyConfig(min_soft_score=0.01, require_positive_channels=1)

    serial = [edge.to_json() for edge in build_soft_dependency_edges(docs, config, workers=1)]
    parallel = [edge.to_json() for edge in build_soft_dependency_edges(docs, config, workers=2)]

    assert parallel == serial


def test_build_soft_dependency_edges_reports_group_progress(capsys) -> None:
    docs = [
        Document(
            "repo:docs/trainer.md",
            "Trainer.fit optimizer training loop",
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
    ]

    build_soft_dependency_edges(
        docs,
        SoftDependencyConfig(min_soft_score=0.01, require_positive_channels=1),
        show_progress=True,
    )

    assert "soft dependency groups" in capsys.readouterr().err
