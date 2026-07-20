from pathlib import Path

from dataset_preparation.scripts.create_document_dataset import resolve_repository_roots
from dataset_preparation.scripts.check_repository_list import RepoRow, validate_rows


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
