import csv
import json
import subprocess
import sys
from pathlib import Path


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
    )

    sample = json.loads(packed.read_text(encoding="utf-8").splitlines()[0])
    assert sample["method"] == "datasculpt_original"
    assert sample["docids"] == ["repo:README.md", "repo:src/model.py"]
    with summary.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["method"] == "datasculpt_original"


def test_run_datasculpt_original_uses_local_backend(tmp_path: Path) -> None:
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "docid": "repo:README.md",
                        "content": "Use src/model.py and tests/test_model.py.",
                        "metadata": {
                            "repo": "repo",
                            "path": "README.md",
                            "source_type": "readme",
                        },
                    }
                ),
                json.dumps(
                    {
                        "docid": "repo:src/model.py",
                        "content": "class Model:\n    def forward(self, x):\n        return x",
                        "metadata": {
                            "repo": "repo",
                            "path": "src/model.py",
                            "source_type": "source",
                        },
                    }
                ),
                json.dumps(
                    {
                        "docid": "repo:tests/test_model.py",
                        "content": "from src.model import Model\nassert Model().forward(1) == 1",
                        "metadata": {
                            "repo": "repo",
                            "path": "tests/test_model.py",
                            "source_type": "test",
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    edges = tmp_path / "edges.jsonl"
    edges.write_text("", encoding="utf-8")
    output_dir = tmp_path / "out"

    subprocess.run(
        [
            "bash",
            "baseline_methods/scripts/run_datasculpt_original.sh",
            str(documents),
            str(edges),
            str(output_dir),
            "baseline_methods/DataSculpt",
            "128",
        ],
        check=True,
    )

    packed = output_dir / "datasculpt_original_128.jsonl"
    summary = output_dir / "datasculpt_original_summary.csv"
    sample = json.loads(packed.read_text(encoding="utf-8").splitlines()[0])
    assert sample["method"] == "datasculpt_original"
    assert len(sample["docids"]) == 3
    assert summary.exists()


def test_run_packing_matrix_supports_datasculpt_original(tmp_path: Path) -> None:
    output_dir = tmp_path / "packed"
    summary = tmp_path / "summary.csv"

    subprocess.run(
        [
            sys.executable,
            "packing_strategies/scripts/run_packing_matrix.py",
            "--input",
            "data_pipeline/examples/code_docs.jsonl",
            "--output-dir",
            str(output_dir),
            "--methods",
            "datasculpt_original",
            "--max-tokens",
            "256",
            "--summary",
            str(summary),
        ],
        check=True,
    )

    packed = output_dir / "datasculpt_original_256.jsonl"
    sample = json.loads(packed.read_text(encoding="utf-8").splitlines()[0])
    assert sample["method"] == "datasculpt_original"
    assert summary.exists()
