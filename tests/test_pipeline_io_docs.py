from pathlib import Path


def test_pipeline_io_guide_covers_hard_soft_flow() -> None:
    content = Path("project_docs/pipeline_io_guide.md").read_text(encoding="utf-8")

    required_terms = [
        "build_repo_corpus.py",
        "build_external_corpus.py",
        "build_dependency_edges.py",
        "build_soft_dependency_edges.py",
        "merge_dependency_edges.py",
        "run_packing_matrix.py",
        "hard_soft_edges.jsonl",
        "dependency_aware_hard_gate_soft_fill",
        "tokenization.py",
    ]
    for term in required_terms:
        assert term in content
