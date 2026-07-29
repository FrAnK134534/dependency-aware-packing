import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from dapacking.data.documents import Document
from dapacking.packing.datasculpt import (
    DataSculptConfig,
    _allocation_score,
    _initial_cluster_count,
    _isodata_clusters,
    _controlled_training_eligibility_issues,
    _paper_baseline_eligibility_issues,
    _semantic_density,
    _fit_segment_to_context,
    _segment_documents,
    build_datasculpt_samples,
)
from dapacking.packing.packers import document_window_tokens, format_document_for_window
from dapacking.utils.io import read_documents
from dapacking.utils.tokenization import configure_tokenizer, count_tokens


def test_import_datasculpt_output(tmp_path: Path) -> None:
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        json.dumps(
            {
                "docid": "repo:README.md",
                "content": "Use src/model.py.",
                "metadata": {"repo": "repo", "path": "README.md", "source_type": "readme"},
            }
        )
        + "\n"
        + json.dumps(
            {
                "docid": "repo:src/model.py",
                "content": "class Model: pass",
                "metadata": {"repo": "repo", "path": "src/model.py", "source_type": "source"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output_folder = tmp_path / "data_sculpt"
    output_folder.mkdir()
    (output_folder / "part-00000").write_text(
        json.dumps(
            {
                "total_token_num": 8,
                "docs": [
                    {"source_id": "repo:README.md", "chunk": "Use src/model.py.", "token_len": 4},
                    {
                        "source_id": "repo:src/model.py",
                        "chunk": "class Model: pass",
                        "token_len": 4,
                    },
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    packed = tmp_path / "packed.jsonl"
    summary = tmp_path / "summary.csv"
    subprocess.run(
        [
            sys.executable,
            "baseline_methods/scripts/import_datasculpt_output.py",
            "--datasculpt-output-folder",
            str(output_folder),
            "--documents",
            str(documents),
            "--output",
            str(packed),
            "--summary",
            str(summary),
            "--max-tokens",
            "128",
        ],
        check=True,
        env={**os.environ, "PYTHON_BIN": sys.executable},
    )

    sample = json.loads(packed.read_text(encoding="utf-8").splitlines()[0])
    assert sample["method"] == "datasculpt_original"
    assert sample["stats"]["datasculpt_source"] == "baseline_methods/DataSculpt"
    assert sample["stats"]["dependency_score"] == 0.0
    assert sample["docids"] == ["repo:README.md", "repo:src/model.py"]
    with summary.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["method"] == "datasculpt_original"


def test_single_node_datasculpt_builds_training_windows_without_edges(tmp_path: Path) -> None:
    configure_tokenizer("simple")
    documents = read_documents("tests/fixtures/dataset_preparation/code_documents.jsonl")
    config = DataSculptConfig(
        max_tokens=128,
        seed=7,
        embedding_backend="test_hashing",
        cluster_delta=-1.0,
        search_backend="numpy_exact",
        work_dir=tmp_path / "work",
    )

    samples, report = build_datasculpt_samples(documents, config)
    repeated_samples, repeated_report = build_datasculpt_samples(documents, config)

    assert samples
    assert report["documents"] == len(documents)
    assert report["execution"] == "controlled_single_node"
    assert report["fidelity"] == "paper_algorithms_1_and_2"
    assert report["paper_baseline_eligible"] is False
    assert report["windows"] == len(samples)
    assert (tmp_path / "work" / "run_report.json").exists()
    assert [sample.docids for sample in samples] == [sample.docids for sample in repeated_samples]
    assert report["cluster_sizes"] == repeated_report["cluster_sizes"]
    packed_docids = {docid for sample in samples for docid in sample.docids}
    assert packed_docids <= {document.docid for document in documents}
    assert (
        report["allocation"]["allocated_segments"]
        + report["allocation"]["dropped_segments"]
        == report["segments"]
    )
    assert all(sample.stats["tokens"] <= config.max_tokens for sample in samples)
    assert all(sample.stats["dependency_score"] == 0.0 for sample in samples)
    assert all(
        sample.stats["datasculpt_embedding_backend"] == "test_hashing" for sample in samples
    )


def test_datasculpt_shell_entrypoint_needs_no_edge_file(tmp_path: Path) -> None:
    output_dir = tmp_path / "packed"
    subprocess.run(
        [
            "bash",
            "baseline_methods/scripts/run_datasculpt_original.sh",
            "tests/fixtures/dataset_preparation/code_documents.jsonl",
            str(output_dir),
            "128",
        ],
        check=True,
        env={
            **os.environ,
            "PYTHON_BIN": sys.executable,
            "TOKENIZER": "simple",
            "DATASCULPT_EMBEDDING_BACKEND": "test_hashing",
            "DATASCULPT_ALLOW_TEST_BACKEND": "1",
            "DATASCULPT_CLUSTER_DELTA": "-1",
            "DATASCULPT_SEARCH_BACKEND": "numpy_exact",
            "SHOW_PROGRESS": "0",
        },
    )

    packed = output_dir / "datasculpt_original_128.jsonl"
    assert packed.exists()
    records = [json.loads(line) for line in packed.read_text(encoding="utf-8").splitlines()]
    assert records
    assert all(record["method"] == "datasculpt_original" for record in records)
    assert all(record["stats"]["tokens"] <= 128 for record in records)
    assert not (output_dir / "_empty_edges.jsonl").exists()


def test_packing_matrix_runs_datasculpt_without_edges(tmp_path: Path) -> None:
    output_dir = tmp_path / "matrix"
    summary = output_dir / "summary.csv"
    subprocess.run(
        [
            sys.executable,
            "packing_strategies/scripts/run_packing_matrix.py",
            "--input",
            "tests/fixtures/dataset_preparation/code_documents.jsonl",
            "--output-dir",
            str(output_dir),
            "--methods",
            "datasculpt_original",
            "--max-tokens",
            "128",
            "--tokenizer",
            "simple",
            "--summary",
            str(summary),
        ],
        check=True,
        env={
            **os.environ,
            "DATASCULPT_EMBEDDING_BACKEND": "test_hashing",
            "DATASCULPT_ALLOW_TEST_BACKEND": "1",
            "DATASCULPT_CLUSTER_DELTA": "-1",
            "DATASCULPT_SEARCH_BACKEND": "numpy_exact",
            "SHOW_PROGRESS": "0",
        },
    )

    assert (output_dir / "datasculpt_original_128.jsonl").exists()
    with summary.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["method"] for row in rows] == ["datasculpt_original"]


def test_semantic_density_and_initial_cluster_count_follow_equations_6_and_7() -> None:
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    density, shards = _semantic_density(vectors, shard_size=3)

    assert density == pytest.approx(1.0 / 3.0)
    assert shards == pytest.approx([1.0 / 3.0])
    assert _initial_cluster_count(len(vectors), density) == 1


def test_isodata_variant_splits_and_merges_semantic_groups() -> None:
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.995, 0.1],
            [0.0, 1.0],
            [0.1, 0.995],
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    config = DataSculptConfig(
        max_tokens=128,
        seed=3,
        embedding_backend="test_hashing",
        cluster_delta=0.8,
        cluster_epsilon=0.0,
        cluster_iterations=2,
        search_backend="numpy_exact",
    )

    labels, report = _isodata_clusters(vectors, config, initial_cluster_count=1)

    assert sorted(report["cluster_sizes"]) == [2, 2]
    assert set(labels.tolist()) == {0, 1}
    assert report["iterations"][0]["new_clusters"] >= 1
    assert report["iterations"][0]["merged_pairs"] >= 1


def test_default_config_is_the_frozen_paper_baseline_configuration() -> None:
    config = DataSculptConfig(max_tokens=8192)

    assert _paper_baseline_eligibility_issues(config) == []


def test_16k_is_an_active_controlled_context_with_8k_bge_embeddings() -> None:
    configure_tokenizer("simple")
    config = DataSculptConfig(max_tokens=16384, embedding_max_length=8192)

    issues = _controlled_training_eligibility_issues(config)

    assert not any(issue.startswith("max_tokens=") for issue in issues)
    assert not any(issue.startswith("embedding_max_length=") for issue in issues)
    assert any(issue.startswith("tokenizer=") for issue in issues)


def test_datasculpt_segmentation_preserves_all_source_tokens() -> None:
    configure_tokenizer("simple")
    document = Document(
        docid="repo:large.py",
        content=" ".join(f"token_{index}" for index in range(80)),
        metadata={"repo": "repo", "path": "large.py"},
    )
    config = DataSculptConfig(
        max_tokens=32,
        embedding_backend="test_hashing",
        search_backend="numpy_exact",
    )

    segments, report = _segment_documents([document], config)

    assert len(segments) > 1
    assert report["source_content_tokens"] == 80
    assert report["segmented_content_tokens"] == 80
    assert report["discarded_content_tokens"] == 0
    assert all(
        segment.metadata["datasculpt_source_docid"] == document.docid
        for segment in segments
    )


def test_datasculpt_recursive_subsegments_include_final_wrapper_budget() -> None:
    configure_tokenizer("simple")
    metadata = {"repo": "tqdm", "path": ".meta/.readme.rst"}
    docid = "tqdm:.meta/.readme.rst#datasculpt_segment=000000"
    wrapper_tokens = count_tokens(
        format_document_for_window(Document(docid, "", metadata))
    )
    max_tokens = 64
    content_token_count = max_tokens - wrapper_tokens + 1
    segment = Document(
        docid=docid,
        content=" ".join(f"token_{index}" for index in range(content_token_count)),
        metadata=metadata,
    )

    fitted = _fit_segment_to_context(segment, max_tokens)

    assert len(fitted) > 1
    assert sum(count_tokens(item.content) for item in fitted) == content_token_count
    assert all(document_window_tokens(item) <= max_tokens for item in fitted)
    assert all("datasculpt_subsegment_path" in item.metadata for item in fitted)


def test_paper_allocation_score_uses_all_three_published_terms() -> None:
    config = DataSculptConfig(
        max_tokens=100,
        embedding_backend="test_hashing",
        search_backend="numpy_exact",
        allocation_alpha=2.0,
        allocation_beta=3.0,
        allocation_lambda=4.0,
    )
    vector = np.asarray([1.0, 0.0], dtype=np.float32)
    bag = {
        "remaining": 40,
        "vector_sum": np.asarray([1.0, 0.0], dtype=np.float32),
        "count": 1,
        "members": [],
    }

    score = _allocation_score(vector, token_length=50, bag=bag, config=config)

    expected_penalty = 100.0 / (100.0 + 50.0 - 40.0)
    assert score == pytest.approx(2.0 + 3.0 * 0.4 + 4.0 * expected_penalty)
