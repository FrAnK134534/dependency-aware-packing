from dapacking.data.documents import Document
from dapacking.graph.edges import DependencyEdge, write_dependency_edges
import pytest

import dapacking.packing.packers as packers_module
from dapacking.packing.packers import PackingConfig, available_packing_methods, build_packer


def test_make_sample_final_fits_serialized_wrapper(monkeypatch) -> None:
    monkeypatch.setattr(packers_module, "count_tokens", len)
    monkeypatch.setattr(
        packers_module,
        "truncate_to_tokens",
        lambda text, limit: (text[:limit], max(len(text) - limit, 0)),
    )
    docs = [
        Document("repo:a.py", "a" * 30, {"repo": "repo", "path": "a.py"}),
        Document("repo:b.py", "b" * 30, {"repo": "repo", "path": "b.py"}),
    ]
    individual_tokens = sum(
        len(packers_module.format_document_for_window(document)) for document in docs
    )
    max_tokens = individual_tokens + 1
    packer = build_packer(PackingConfig(method="random", max_tokens=max_tokens))

    sample = packer._make_sample(0, docs)  # type: ignore[attr-defined]

    assert sample.docids == ["repo:a.py", "repo:b.py"]
    assert sample.stats["tokens"] <= max_tokens
    assert sample.stats["tokens"] == len(sample.content)
    assert sample.stats["wrapper_fit_truncated_tokens"] > 0


def test_dependency_aware_packer_groups_related_docs() -> None:
    docs = [
        Document("repo:src/utils.py", "def normalize(x): return x", {"repo": "repo", "path": "src/utils.py"}),
        Document(
            "repo:src/train.py",
            "from utils import normalize\nprint(normalize(1))",
            {"repo": "repo", "path": "src/train.py"},
        ),
        Document("other:README.md", "unrelated notes", {"repo": "other", "path": "README.md"}),
    ]

    packer = build_packer(PackingConfig(method="dependency_aware_full_graph", max_tokens=256))
    samples = packer.pack(docs)

    grouped_docids = [set(sample.docids) for sample in samples]
    assert {"repo:src/utils.py", "repo:src/train.py"} in grouped_docids
    assert samples[0].stats["tokenizer"] == "simple"


def test_bm25_packer_groups_lexically_related_docs() -> None:
    docs = [
        Document("repo:src/model.py", "tiny classifier hidden size predict", {"repo": "repo", "path": "src/model.py"}),
        Document(
            "repo:README.md",
            "This tiny classifier uses hidden size and predict for examples",
            {"repo": "repo", "path": "README.md"},
        ),
        Document("other:notes.md", "database migration schedule", {"repo": "other", "path": "notes.md"}),
    ]

    packer = build_packer(PackingConfig(method="bm25", max_tokens=256))
    samples = packer.pack(docs)

    grouped_docids = [set(sample.docids) for sample in samples]
    assert {"repo:src/model.py", "repo:README.md"} in grouped_docids
    assert all(sample.stats["dependency_score"] == 0.0 for sample in samples)


def test_semantic_packer_groups_related_docs() -> None:
    docs = [
        Document("repo:a.md", "optimizer learning rate warmup schedule", {"repo": "repo", "path": "a.md"}),
        Document("repo:b.md", "learning rate schedule uses warmup steps", {"repo": "repo", "path": "b.md"}),
        Document("repo:c.md", "release packaging wheel metadata", {"repo": "repo", "path": "c.md"}),
    ]

    packer = build_packer(PackingConfig(method="semantic", max_tokens=256))
    samples = packer.pack(docs)

    grouped_docids = [set(sample.docids) for sample in samples]
    assert any({"repo:a.md", "repo:b.md"}.issubset(group) for group in grouped_docids)


@pytest.mark.parametrize("method", ["random", "same_repo", "bm25", "semantic"])
def test_intra_method_parallelism_preserves_packed_output(method: str) -> None:
    docs = [
        Document(
            f"repo-{repo}:src/file_{index}.py",
            (
                f"repository {repo} shared token dependency helper {index} "
                + "implementation detail " * (index + 1)
            ),
            {"repo": f"repo-{repo}", "path": f"src/file_{index}.py"},
        )
        for repo in ("a", "b", "c")
        for index in range(4)
    ]

    serial = build_packer(
        PackingConfig(
            method=method,
            max_tokens=64,
            seed=42,
            intra_method_workers=1,
        )
    ).pack(docs)
    parallel = build_packer(
        PackingConfig(
            method=method,
            max_tokens=64,
            seed=42,
            intra_method_workers=16,
        )
    ).pack(docs)

    assert [sample.to_json() for sample in parallel] == [
        sample.to_json() for sample in serial
    ]


def test_intra_method_workers_are_capped_at_sixteen() -> None:
    with pytest.raises(ValueError, match="between 1 and 16"):
        build_packer(
            PackingConfig(
                method="random",
                max_tokens=64,
                intra_method_workers=17,
            )
        )


def test_packer_reports_document_progress(capsys) -> None:
    docs = [
        Document("repo:a.md", "alpha beta", {"repo": "repo", "path": "a.md"}),
        Document("repo:b.md", "beta gamma", {"repo": "repo", "path": "b.md"}),
    ]
    packer = build_packer(
        PackingConfig(method="semantic", max_tokens=128, show_progress=True)
    )

    packer.pack(docs)

    captured = capsys.readouterr()
    assert "semantic: prepare" in captured.err
    assert "semantic: pack" in captured.err


def test_dependency_aware_hard_then_token_fit_adds_same_repo_fillers() -> None:
    docs = [
        Document("repo:src/utils.py", "def normalize(x): return x", {"repo": "repo", "path": "src/utils.py"}),
        Document(
            "repo:tests/test_utils.py",
            "from utils import normalize\ndef test_normalize(): assert normalize(1)",
            {"repo": "repo", "path": "tests/test_utils.py", "source_type": "test"},
        ),
        Document(
            "repo:docs/notes.md",
            "release notes migration guide compatibility matrix",
            {"repo": "repo", "path": "docs/notes.md"},
        ),
        Document("other:README.md", "unrelated project", {"repo": "other", "path": "README.md"}),
    ]

    packer = build_packer(PackingConfig(method="dependency_aware_hard_then_token_fit", max_tokens=256))
    samples = packer.pack(docs)

    grouped_docids = [set(sample.docids) for sample in samples]
    assert any(
        {"repo:src/utils.py", "repo:tests/test_utils.py", "repo:docs/notes.md"}.issubset(group)
        for group in grouped_docids
    )


def test_dependency_aware_hard_then_weak_then_token_fit_adds_strong_edges_before_fillers() -> None:
    docs = [
        Document("repo:src/utils.py", "def normalize(x): return x", {"repo": "repo", "path": "src/utils.py"}),
        Document(
            "repo:tests/test_utils.py",
            "from utils import normalize\ndef test_normalize(): assert normalize(1)",
            {"repo": "repo", "path": "tests/test_utils.py", "source_type": "test"},
        ),
        Document("repo:src/peer.py", "def peer(): return 2", {"repo": "repo", "path": "src/peer.py"}),
    ]

    packer = build_packer(PackingConfig(method="dependency_aware_hard_then_weak_then_token_fit", max_tokens=256))
    samples = packer.pack(docs)

    assert samples[0].docids[:2] == ["repo:src/utils.py", "repo:tests/test_utils.py"]


def test_dependency_aware_hard_only_ignores_same_directory_only() -> None:
    docs = [
        Document("repo:src/a.py", "def alpha(): return 1", {"repo": "repo", "path": "src/a.py"}),
        Document("repo:src/b.py", "def beta(): return 2", {"repo": "repo", "path": "src/b.py"}),
    ]

    packer = build_packer(PackingConfig(method="dependency_aware_hard_only", max_tokens=256))
    samples = packer.pack(docs)

    grouped_docids = [set(sample.docids) for sample in samples]
    assert not any({"repo:src/a.py", "repo:src/b.py"}.issubset(group) for group in grouped_docids)


def test_high_precision_packer_scores_only_allowed_relations() -> None:
    packer = build_packer(PackingConfig(method="dependency_aware_high_precision_hard_only", max_tokens=256))
    edges = [
        DependencyEdge(
            "repo:src/utils.py",
            "repo:src/train.py",
            "import_relation+same_repo",
            1.1,
            {"labels": ["import_relation", "same_repo"]},
        ),
        DependencyEdge(
            "repo:README.md",
            "repo:src/model.py",
            "readme_code_relation+same_repo",
            0.75,
            {"labels": ["readme_code_relation", "same_repo"]},
        ),
    ]

    scores = packer._dependency_scores_from_edges(edges)  # type: ignore[attr-defined]

    assert scores["repo:src/utils.py"]["repo:src/train.py"] == 1.0
    assert "repo:README.md" not in scores


def test_high_precision_order_ablations_keep_same_doc_sets(tmp_path) -> None:
    docs = [
        Document(
            "repo:a.py",
            "def alpha(): return 1",
            {"repo": "repo", "path": "a.py", "source_type": "source"},
        ),
        Document(
            "repo:b.py",
            "def beta(): return alpha()",
            {"repo": "repo", "path": "b.py", "source_type": "source"},
        ),
        Document(
            "repo:c.py",
            "def gamma(): return beta()",
            {"repo": "repo", "path": "c.py", "source_type": "source"},
        ),
    ]
    edge_path = tmp_path / "edges.jsonl"
    write_dependency_edges(
        edge_path,
        [
            DependencyEdge(
                "repo:a.py",
                "repo:b.py",
                "import_relation+same_repo",
                1.1,
                {"labels": ["import_relation", "same_repo"]},
            ),
            DependencyEdge(
                "repo:b.py",
                "repo:c.py",
                "import_relation+same_repo",
                1.1,
                {"labels": ["import_relation", "same_repo"]},
            ),
        ],
    )

    base = build_packer(
        PackingConfig(
            method="dependency_aware_high_precision_hard_only",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)
    random_order = build_packer(
        PackingConfig(
            method="dependency_aware_high_precision_same_docs_random_order",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)
    reverse_order = build_packer(
        PackingConfig(
            method="dependency_aware_high_precision_same_docs_reverse_order",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)

    assert [set(sample.docids) for sample in random_order] == [set(sample.docids) for sample in base]
    assert [set(sample.docids) for sample in reverse_order] == [set(sample.docids) for sample in base]
    assert random_order[0].docids != base[0].docids
    assert reverse_order[0].docids == list(reversed(base[0].docids))


def test_target_motif_packer_keeps_support_before_target_and_background_separate(
    tmp_path,
) -> None:
    docs = [
        Document(
            "repo:src/a.py",
            "def alpha(): return 1",
            {"repo": "repo", "path": "src/a.py", "source_type": "source"},
        ),
        Document(
            "repo:src/b.py",
            "from a import alpha\ndef beta(): return alpha()",
            {"repo": "repo", "path": "src/b.py", "source_type": "source"},
        ),
        Document(
            "repo:src/c.py",
            "def unrelated(): return 3",
            {"repo": "repo", "path": "src/c.py", "source_type": "source"},
        ),
    ]
    edge_path = tmp_path / "edges.jsonl"
    write_dependency_edges(
        edge_path,
        [
            DependencyEdge(
                "repo:src/a.py",
                "repo:src/b.py",
                "import_relation+same_repo",
                1.1,
                {"labels": ["import_relation", "same_repo"]},
            ),
        ],
    )

    samples = build_packer(
        PackingConfig(
            method="dependency_aware_target_motif",
            max_tokens=256,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)

    treatment = [
        sample
        for sample in samples
        if sample.stats["window_role"] == "dependency_motif"
    ]
    background = [
        sample
        for sample in samples
        if sample.stats["window_role"] == "semantic_background"
    ]
    assert len(treatment) == 1
    assert treatment[0].docids == ["repo:src/a.py", "repo:src/b.py"]
    assert background[0].docids == ["repo:src/c.py"]
    assert sorted(docid for sample in samples for docid in sample.docids) == sorted(
        document.docid for document in docs
    )


def test_target_motif_packer_combines_complete_motifs_without_interleaving(
    tmp_path,
) -> None:
    docs = [
        Document(
            f"repo:{name}.py",
            content,
            {"repo": "repo", "path": f"{name}.py", "source_type": "source"},
        )
        for name, content in (
            ("a", "def a(): return 1"),
            ("b", "from a import a"),
            ("c", "def c(): return 3"),
            ("d", "from c import c"),
        )
    ]
    edge_path = tmp_path / "edges.jsonl"
    write_dependency_edges(
        edge_path,
        [
            DependencyEdge(
                "repo:a.py",
                "repo:b.py",
                "import_relation",
                1.0,
                {"labels": ["import_relation"]},
            ),
            DependencyEdge(
                "repo:c.py",
                "repo:d.py",
                "import_relation",
                1.0,
                {"labels": ["import_relation"]},
            ),
        ],
    )

    samples = build_packer(
        PackingConfig(
            method="dependency_aware_target_motif",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)

    assert len(samples) == 1
    assert samples[0].stats["window_role"] == "dependency_motif"
    assert samples[0].stats["motif_count"] == 2
    positions = {docid: samples[0].docids.index(docid) for docid in samples[0].docids}
    assert positions["repo:a.py"] < positions["repo:b.py"]
    assert positions["repo:c.py"] < positions["repo:d.py"]


def test_strict_hard_gate_rejects_same_parent_without_dependency(tmp_path) -> None:
    docs = [
        Document(
            "repo:src/a.py",
            "def alpha(): return 1",
            {"repo": "repo", "path": "src/a.py", "source_type": "source"},
        ),
        Document(
            "repo:src/b.py",
            "def beta(): return 2",
            {"repo": "repo", "path": "src/b.py", "source_type": "source"},
        ),
    ]
    edge_path = tmp_path / "empty_edges.jsonl"
    write_dependency_edges(edge_path, [])

    samples = build_packer(
        PackingConfig(
            method="dependency_aware_strict_hard_gate_soft_fill",
            max_tokens=256,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)

    assert [sample.docids for sample in samples] == [
        ["repo:src/a.py"],
        ["repo:src/b.py"],
    ]


def test_old_dependency_method_names_are_removed() -> None:
    old_names = {
        "_".join(["dependency", "aware"]),
        "_".join(["dependency", "aware", "v2", "token", "fit"]),
        "_".join(["dependency", "aware", "v2", "strong", "first"]),
        "_".join(["dependency", "aware", "strong", "edges", "only"]),
        "_".join(["dependency", "aware", "high", "precision", "only"]),
        "_".join(["dependency", "aware", "high", "precision", "random", "order"]),
        "_".join(["dependency", "aware", "high", "precision", "reverse", "order"]),
    }
    assert old_names.isdisjoint(set(available_packing_methods()))
    with pytest.raises(ValueError):
        build_packer(
            PackingConfig(
                method="_".join(["dependency", "aware", "v2", "token", "fit"]),
                max_tokens=256,
            )
        )


def test_hard_plus_soft_packers_use_soft_rule_edges(tmp_path) -> None:
    docs = [
        Document(
            "repo:src/model.py",
            "class Model: pass",
            {"repo": "repo", "path": "src/model.py", "source_type": "source"},
        ),
        Document(
            "repo:docs/model.md",
            "The Model API explains configuration and inference behavior.",
            {"repo": "repo", "path": "docs/model.md", "source_type": "technical_doc"},
        ),
        Document(
            "repo:examples/model_example.py",
            "from model import Model\nm = Model()",
            {"repo": "repo", "path": "examples/model_example.py", "source_type": "example"},
        ),
    ]
    edge_path = tmp_path / "hard_soft_edges.jsonl"
    write_dependency_edges(
        edge_path,
        [
            DependencyEdge(
                "repo:docs/model.md",
                "repo:examples/model_example.py",
                "soft_rule_dependency",
                0.6,
                {
                    "labels": ["soft_rule_dependency"],
                    "soft_weight": 0.6,
                    "soft_features": [{"shared_symbol_score": 1.0}],
                },
            ),
            DependencyEdge(
                "repo:src/model.py",
                "repo:examples/model_example.py",
                "import_relation+same_repo",
                1.1,
                {"labels": ["import_relation", "same_repo"]},
            ),
        ],
    )

    soft_only = build_packer(
        PackingConfig(
            method="dependency_aware_soft_rule_only",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)
    hard_soft = build_packer(
        PackingConfig(
            method="dependency_aware_hard_gate_soft_fill",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)

    assert {"repo:docs/model.md", "repo:examples/model_example.py"}.issubset(
        set(soft_only[0].docids)
    )
    assert {"repo:src/model.py", "repo:examples/model_example.py"}.issubset(
        set(hard_soft[0].docids)
    )


def test_soft_structure_only_requires_gate_metadata(tmp_path) -> None:
    docs = [
        Document("repo:a.py", "class Model: pass", {"repo": "repo", "path": "src/a.py"}),
        Document("repo:b.py", "Model usage", {"repo": "repo", "path": "examples/b.py"}),
        Document("repo:c.py", "pure lexical model usage", {"repo": "repo", "path": "other/c.py"}),
    ]
    edge_path = tmp_path / "soft_edges.jsonl"
    write_dependency_edges(
        edge_path,
        [
            DependencyEdge(
                "repo:a.py",
                "repo:b.py",
                "soft_rule_dependency",
                0.6,
                {
                    "labels": ["soft_rule_dependency"],
                    "soft_weight": 0.6,
                    "soft_gate_hits": ["shared_symbol_score"],
                    "soft_features": [
                        {
                            "shared_symbol_score": 1.0,
                            "path_module_score": 0.0,
                            "role_transition_prior": 0.0,
                            "section_or_file_proximity": 0.0,
                            "redundancy_penalty": 0.0,
                        }
                    ],
                },
            ),
            DependencyEdge(
                "repo:a.py",
                "repo:c.py",
                "soft_rule_dependency",
                0.9,
                {
                    "labels": ["soft_rule_dependency"],
                    "soft_weight": 0.9,
                    "soft_gate_hits": [],
                    "soft_features": {
                        "bm25_score": 1.0,
                        "tfidf_score": 1.0,
                        "redundancy_penalty": 0.0,
                    },
                },
            ),
        ],
    )

    samples = build_packer(
        PackingConfig(
            method="dependency_aware_soft_structure_only",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)

    assert {"repo:a.py", "repo:b.py"}.issubset(set(samples[0].docids))
    assert "repo:c.py" not in samples[0].docids


def test_hard_gate_semantic_fill_uses_semantic_fill_after_hard_edges(tmp_path) -> None:
    docs = [
        Document("repo:src/model.py", "class Model: pass", {"repo": "repo", "path": "src/model.py"}),
        Document(
            "repo:tests/test_model.py",
            "from model import Model\ndef test_model(): assert Model()",
            {"repo": "repo", "path": "tests/test_model.py"},
        ),
        Document(
            "repo:docs/model.md",
            "Model API usage guide with Model examples",
            {"repo": "repo", "path": "docs/model.md"},
        ),
    ]
    edge_path = tmp_path / "hard_edges.jsonl"
    write_dependency_edges(
        edge_path,
        [
            DependencyEdge(
                "repo:src/model.py",
                "repo:tests/test_model.py",
                "import_relation",
                1.0,
                {"labels": ["import_relation"]},
            ),
        ],
    )

    samples = build_packer(
        PackingConfig(
            method="dependency_aware_hard_gate_semantic_fill",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
            min_similarity_score=0.01,
        )
    ).pack(docs)

    assert {
        "repo:src/model.py",
        "repo:tests/test_model.py",
        "repo:docs/model.md",
    }.issubset(set(samples[0].docids))


def test_selective_hard_gate_soft_fill_filters_redundant_candidates(tmp_path) -> None:
    docs = [
        Document(
            "repo:a.md",
            "alpha beta gamma delta epsilon zeta eta theta",
            {"repo": "repo", "path": "docs/a.md"},
        ),
        Document(
            "repo:b.md",
            "implementation behavior validation scenario",
            {"repo": "repo", "path": "docs/b.md"},
        ),
        Document(
            "repo:dup.md",
            "alpha beta gamma delta epsilon zeta eta theta",
            {"repo": "repo", "path": "docs/dup.md"},
        ),
    ]
    edge_path = tmp_path / "hard_soft_edges.jsonl"
    write_dependency_edges(
        edge_path,
        [
            DependencyEdge(
                "repo:a.md",
                "repo:b.md",
                "soft_rule_dependency",
                0.6,
                {
                    "labels": ["soft_rule_dependency"],
                    "soft_weight": 0.6,
                    "soft_gate_hits": ["shared_symbol_score"],
                    "soft_features": [{"shared_symbol_score": 0.8, "redundancy_penalty": 0.0}],
                },
            ),
            DependencyEdge(
                "repo:a.md",
                "repo:dup.md",
                "soft_rule_dependency",
                0.9,
                {
                    "labels": ["soft_rule_dependency"],
                    "soft_weight": 0.9,
                    "soft_gate_hits": ["shared_symbol_score"],
                    "soft_features": [{"shared_symbol_score": 0.9, "redundancy_penalty": 1.0}],
                },
            ),
        ],
    )

    selective = build_packer(
        PackingConfig(
            method="dependency_aware_selective_hard_gate_soft_fill",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)
    no_redundancy = build_packer(
        PackingConfig(
            method="dependency_aware_selective_hard_gate_soft_fill_no_redundancy",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)

    assert "repo:b.md" in selective[0].docids
    assert "repo:dup.md" not in selective[0].docids
    assert "repo:dup.md" in no_redundancy[0].docids


def test_hard_plus_soft_order_ablations_keep_same_doc_sets(tmp_path) -> None:
    docs = [
        Document("repo:a.py", "def a(): return 1", {"repo": "repo", "path": "a.py"}),
        Document("repo:b.py", "def b(): return a()", {"repo": "repo", "path": "b.py"}),
        Document("repo:c.md", "b function guide", {"repo": "repo", "path": "c.md"}),
    ]
    edge_path = tmp_path / "hard_soft_edges.jsonl"
    write_dependency_edges(
        edge_path,
        [
            DependencyEdge(
                "repo:a.py",
                "repo:b.py",
                "import_relation",
                1.0,
                {"labels": ["import_relation"]},
            ),
            DependencyEdge(
                "repo:b.py",
                "repo:c.md",
                "soft_rule_dependency",
                0.5,
                {"labels": ["soft_rule_dependency"], "soft_weight": 0.5},
            ),
        ],
    )

    base = build_packer(
        PackingConfig(
            method="dependency_aware_hard_gate_soft_fill",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)
    random_order = build_packer(
        PackingConfig(
            method="dependency_aware_hard_plus_soft_same_docs_random_order",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)
    reverse_order = build_packer(
        PackingConfig(
            method="dependency_aware_hard_plus_soft_same_docs_reverse_order",
            max_tokens=512,
            dependency_edges_path=str(edge_path),
        )
    ).pack(docs)

    assert [set(sample.docids) for sample in random_order] == [set(sample.docids) for sample in base]
    assert [set(sample.docids) for sample in reverse_order] == [set(sample.docids) for sample in base]
    assert random_order[0].docids != base[0].docids
    assert reverse_order[0].docids == list(reversed(base[0].docids))
