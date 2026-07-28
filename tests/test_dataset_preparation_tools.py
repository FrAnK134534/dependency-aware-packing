import json
import subprocess
from pathlib import Path

from dataset_preparation.scripts.create_document_dataset import resolve_repository_roots
from dataset_preparation.scripts.check_repository_list import RepoRow, validate_rows
from dataset_preparation.scripts.download_repositories import (
    RepositorySource as DownloadRepositorySource,
    ensure_repo_with_retry,
    read_repo_specs,
)
from dataset_preparation.scripts.measure_dataset_tokens import measure_jsonl
from dataset_preparation.scripts.select_repository_sources import (
    RepositorySource,
    candidate_priority,
    candidate_is_eligible,
    distance_to_cap,
    retained_documents,
    write_combined_sources,
)


def test_check_repository_list_rejects_duplicate_name_and_url() -> None:
    rows = [
        RepoRow(1, "requests", "https://github.com/psf/requests.git"),
        RepoRow(2, "requests", "https://github.com/psf/requests.git"),
    ]

    errors = validate_rows(rows)

    assert any("duplicate repo name" in error for error in errors)
    assert any("duplicate repo url" in error for error in errors)


def test_resolve_repository_roots_uses_source_list_and_ignores_extra_dirs(tmp_path: Path) -> None:
    repositories_dir = tmp_path / "repositories"
    repositories_dir.mkdir()
    for name in ("repo_a", "repo_b", "extra_repo"):
        (repositories_dir / name).mkdir()
    source = tmp_path / "repositories.tsv"
    source.write_text(
        "repo_a https://example.com/repo_a.git\n"
        "repo_b https://example.com/repo_b.git main\n",
        encoding="utf-8",
    )

    roots = resolve_repository_roots(repositories_dir, source)

    assert roots == [repositories_dir / "repo_a", repositories_dir / "repo_b"]


def test_repository_sources_can_be_combined_and_deduplicated(tmp_path: Path) -> None:
    first = tmp_path / "first.tsv"
    second = tmp_path / "second.tsv"
    first.write_text(
        "repo_a https://example.com/repo_a.git\n"
        "repo_b https://example.com/repo_b.git\n",
        encoding="utf-8",
    )
    second.write_text(
        "repo_b https://example.com/repo_b.git\n"
        "repo_c https://example.com/repo_c.git main\n",
        encoding="utf-8",
    )

    specs = read_repo_specs([first, second])

    assert [spec.name for spec in specs] == ["repo_a", "repo_b", "repo_c"]
    assert specs[-1].ref == "main"


def test_repository_download_retries_then_succeeds(
    tmp_path: Path,
    monkeypatch,
) -> None:
    attempts = 0

    def flaky_download(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise subprocess.CalledProcessError(1, ["git", "clone"], stderr="network")
        return "cloned"

    monkeypatch.setattr(
        "dataset_preparation.scripts.download_repositories.ensure_repo",
        flaky_download,
    )
    monkeypatch.setattr(
        "dataset_preparation.scripts.download_repositories._remove_incomplete_repository",
        lambda _target: None,
    )

    status, attempt_count = ensure_repo_with_retry(
        DownloadRepositorySource("repo", "https://example.com/repo.git"),
        tmp_path / "repo",
        depth=1,
        force_fetch=False,
        max_attempts=3,
        retry_backoff_seconds=0,
    )

    assert status == "cloned"
    assert attempt_count == 3


def test_candidate_selection_requires_scale_and_structure() -> None:
    accepted_report = {
        "status": "available",
        "eligible_documents": "950",
        "documents_at_cap": "950",
        "source": "500",
        "test": "200",
        "docs": "150",
        "config": "50",
        "readme": "1",
        "example": "25",
        "script": "24",
    }
    accepted, reason = candidate_is_eligible(
        accepted_report,
        min_eligible_documents=800,
        min_code_documents=400,
        min_test_documents=20,
        min_support_documents=20,
    )

    assert accepted is True
    assert reason == "accepted"
    assert retained_documents(accepted_report, 1000) == 950
    assert distance_to_cap(accepted_report, 1000) == 50

    noisy_report = dict(accepted_report, source="50", test="0")
    accepted, reason = candidate_is_eligible(
        noisy_report,
        min_eligible_documents=800,
        min_code_documents=400,
        min_test_documents=20,
        min_support_documents=20,
    )

    assert accepted is False
    assert reason == "too_few_code_documents"


def test_candidate_priority_prefers_repositories_close_to_cap() -> None:
    close = {
        "status": "available",
        "eligible_documents": "1050",
        "documents_at_cap": "1000",
        "test": "30",
        "docs": "30",
    }
    oversized = {
        "status": "available",
        "eligible_documents": "20000",
        "documents_at_cap": "1000",
        "test": "5000",
        "docs": "5000",
    }

    close_key = candidate_priority(
        RepositorySource("close", "https://example.com/close.git"),
        close,
        1000,
    )
    oversized_key = candidate_priority(
        RepositorySource("oversized", "https://example.com/oversized.git"),
        oversized,
        1000,
    )

    assert close_key < oversized_key


def test_write_combined_sources_uses_real_tsv_delimiters(tmp_path: Path) -> None:
    output = tmp_path / "selected.tsv"
    write_combined_sources(
        output,
        [RepositorySource("base", "https://example.com/base.git", "abc123")],
        [RepositorySource("candidate", "https://example.com/candidate.git")],
        target_tokens=1_000_000_000,
        target_documents=300_000,
    )

    text = output.read_text(encoding="utf-8")
    assert "\\n" not in text
    assert "\\t" not in text
    assert "base\thttps://example.com/base.git\tabc123\n" in text
    assert "candidate\thttps://example.com/candidate.git\n" in text


def test_measure_dataset_tokens_streams_jsonl_and_groups(tmp_path: Path) -> None:
    documents = tmp_path / "documents.jsonl"
    documents.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "docid": "repo_a:a.py",
                        "content": "one two three",
                        "metadata": {"repo": "repo_a"},
                    }
                ),
                json.dumps(
                    {
                        "docid": "repo_b:b.py",
                        "content": "four five",
                        "metadata": {"repo": "repo_b"},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    class WhitespaceTokenizer:
        def __call__(self, contents, **_kwargs):
            return {"input_ids": [content.split() for content in contents]}

    summary, group_rows = measure_jsonl(
        documents,
        WhitespaceTokenizer(),
        group_key="repo",
        batch_size=1,
    )

    assert summary["documents"] == 2
    assert summary["tokens"] == 5
    assert summary["groups"] == 2
    assert {row["group"] for row in group_rows} == {"repo_a", "repo_b"}
