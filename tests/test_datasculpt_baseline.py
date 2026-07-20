import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from dapacking.packing.datasculpt import DataSculptConfig, build_datasculpt_samples
from dapacking.utils.io import read_documents
from dapacking.utils.tokenization import configure_tokenizer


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
                    {"source_id": "repo:src/model.py", "chunk": "class Model: pass", "token_len": 4},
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
        cluster_target_documents=4,
        work_dir=tmp_path / "work",
    )

    samples, report = build_datasculpt_samples(documents, config)
    repeated_samples, repeated_report = build_datasculpt_samples(documents, config)

    assert samples
    assert report["documents"] == len(documents)
    assert report["execution"] == "single_node"
    assert report["windows"] == len(samples)
    assert (tmp_path / "work" / "run_report.json").exists()
    assert [sample.docids for sample in samples] == [sample.docids for sample in repeated_samples]
    assert report["cluster_sizes"] == repeated_report["cluster_sizes"]
    assert sorted(docid for sample in samples for docid in sample.docids) == sorted(
        document.docid for document in documents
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
            "DATASCULPT_CLUSTER_TARGET_DOCUMENTS": "4",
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
            "DATASCULPT_CLUSTER_TARGET_DOCUMENTS": "4",
        },
    )

    assert (output_dir / "datasculpt_original_128.jsonl").exists()
    with summary.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["method"] for row in rows] == ["datasculpt_original"]
