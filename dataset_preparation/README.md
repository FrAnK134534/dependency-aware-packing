# Dataset Preparation

This module downloads public repositories and turns their files into standard
`Document JSONL`. It stops before dependency construction.

## Directory Layout

```text
repository_sources/          GitHub repository list committed to Git
downloaded_repositories/     downloaded Git repositories, gitignored
datasets/                    Document JSONL and document-only splits, gitignored
scripts/                     repository and Document preparation scripts
```

The old web/technical-document source lists and earlier dataset versions are
stored under `archive/dataset_preparation_legacy/`. They are optional future
generalization material, not part of the current repository-only server flow.

## Active Files

```text
repository_sources/python_repositories.tsv
downloaded_repositories/
datasets/repo_main/documents.jsonl
datasets/repo_main/splits/
```

`python_repositories.tsv` has 191 unique repository rows. An earlier filename
called it `python200_repos.tsv` because 200 repositories was the collection
target; it never contained 200 rows, so the count was removed from the name.

The source list does not yet pin immutable commits. After the first server
download, record `git rev-parse HEAD` for every repository and preserve hashes
of `documents.jsonl` and the split files. Reusing existing repository folders
without `--force-fetch` keeps the local checkout unchanged, but a commit lock is
required for cross-machine reproduction.

## Active Scripts

```text
scripts/check_repository_list.py       validate repository names and GitHub URLs
scripts/download_repositories.py        download repositories into one directory
scripts/create_document_dataset.py      convert repository files to documents.jsonl
scripts/split_dataset.py                split whole repositories across data splits
```

## Step-by-Step Example

```bash
python dataset_preparation/scripts/check_repository_list.py \
  --input dataset_preparation/repository_sources/python_repositories.tsv

python dataset_preparation/scripts/download_repositories.py \
  --input dataset_preparation/repository_sources/python_repositories.tsv \
  --repo-dir dataset_preparation/downloaded_repositories \
  --depth 1

python dataset_preparation/scripts/create_document_dataset.py \
  --repositories-dir dataset_preparation/downloaded_repositories \
  --repository-source dataset_preparation/repository_sources/python_repositories.tsv \
  --output dataset_preparation/datasets/repo_main/documents.jsonl \
  --max-docs-per-repo 500

python dataset_preparation/scripts/split_dataset.py \
  --documents dataset_preparation/datasets/repo_main/documents.jsonl \
  --output-dir dataset_preparation/datasets/repo_main/splits \
  --group-key repo
```

The generated split directory is:

```text
dataset_preparation/datasets/repo_main/splits/
  train_docs.jsonl
  validation_docs.jsonl
  test_docs.jsonl
  split_groups.json
```

Next module: `dependency_graph/`.

The current local `repo_main` snapshot contains 191 groups and 8,595 documents
and was built with an effective cap of 50 documents per repository. A server
build with `--max-docs-per-repo 500` must be treated as a new frozen dataset
version rather than silently replacing this snapshot.

Hard, soft, and merged edge files are intentionally not stored here. They live
under `dependency_graph/generated_graphs/`.
