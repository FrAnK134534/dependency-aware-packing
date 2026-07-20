from pathlib import Path


def test_pipeline_io_guide_covers_hard_soft_flow() -> None:
    content = Path("project_docs/pipeline_io_guide.md").read_text(encoding="utf-8")

    required_terms = [
        "create_document_dataset.py",
        "build_dependency_edges.py",
        "build_soft_dependency_edges.py",
        "merge_dependency_edges.py",
        "split_dataset.py",
        "run_packing_matrix.py",
        "train_edges.jsonl",
        "dependency_graph/generated_graphs/repo_main",
        "packing_strategies/outputs/repo_main",
        "dependency_aware_hard_gate_soft_fill",
        "train_causal_lm_qlora.py",
    ]
    for term in required_terms:
        assert term in content
