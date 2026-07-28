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
repository_sources/python_repository_selection_audit.tsv
repository_sources/python_large_repository_candidates.tsv
repository_sources/python_large_repository_candidates_metadata.tsv
downloaded_repositories/
datasets/repo_main/documents.jsonl
datasets/repo_main/splits/
```

`python_repositories.tsv` is the 232-repository base list. It retains the
original diverse repository set and adds large, dependency-rich projects such
as CPython, NumPy, pandas, PyTorch, TensorFlow, Airflow, Ray, MLflow, Dagster,
vLLM, Sentry, Superset, Galaxy, Frappe/ERPNext and major OpenStack services.

`python_large_repository_candidates.tsv` contains 585 additional repositories
discovered from a 2026-07-28 GitHub search snapshot. The current formal build
combines this file with the 232-repository base list, deduplicates them, and
downloads all 817 repositories. The filename retains “candidates” only to
preserve the discovery provenance; these entries now participate directly in
the formal data build.

`python_repository_selection_audit.tsv` records the repository-size evidence
used for this expansion. Existing repositories were inspected at their recorded
local commits, while newly added remote repositories use GitHub recursive-tree
file counts. The authoritative build-time eligible counts must still be
regenerated with `report_repository_sizes.py` after the server download.

The source list does not yet pin immutable commits. After the first server
download, record `git rev-parse HEAD` for every repository and preserve hashes
of `documents.jsonl` and the split files. Reusing existing repository folders
without `--force-fetch` keeps the local checkout unchanged, but a commit lock is
required for cross-machine reproduction.

## Active Scripts

```text
scripts/check_repository_list.py       validate repository names and GitHub URLs
scripts/download_repositories.py        download repositories into one directory
scripts/report_repository_sizes.py      count tracked and eligible files per repository
scripts/select_repository_sources.py    optional historical subset-selection utility
scripts/create_document_dataset.py      convert repository files to documents.jsonl
scripts/measure_dataset_tokens.py        count exact target-tokenizer corpus tokens
scripts/split_dataset.py                split whole repositories across data splits
```

## Formal All-Repository Build

The formal flow downloads and builds both committed source lists directly:

```bash
python dataset_preparation/scripts/check_repository_list.py \
  --input dataset_preparation/repository_sources/python_repositories.tsv

python dataset_preparation/scripts/download_repositories.py \
  --input dataset_preparation/repository_sources/python_repositories.tsv \
  --input dataset_preparation/repository_sources/python_large_repository_candidates.tsv \
  --repo-dir dataset_preparation/downloaded_repositories \
  --depth 1 \
  --workers 8 \
  --max-attempts 3

python dataset_preparation/scripts/create_document_dataset.py \
  --repositories-dir dataset_preparation/downloaded_repositories \
  --repository-source dataset_preparation/repository_sources/python_repositories.tsv \
  --repository-source dataset_preparation/repository_sources/python_large_repository_candidates.tsv \
  --output dataset_preparation/datasets/repo_main/documents.jsonl \
  --max-docs-per-repo 1000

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

The formal server dataset combines 232 base repositories with 585 extension
repositories and uses `--max-docs-per-repo 1000`. Generated datasets with older
sources or caps are not active experiment inputs. The exact commands are
maintained in `training_server/server_step_by_step.md`.

After downloading repositories, create a per-repository size report:

```bash
python dataset_preparation/scripts/report_repository_sizes.py \
  --input dataset_preparation/repository_sources/python_repositories.tsv \
  --repo-dir dataset_preparation/downloaded_repositories \
  --output dataset_preparation/repository_sources/python_repository_file_counts.tsv \
  --target-cap 1000 \
  --sort-by-size
```

`tracked_files` counts Git-tracked files. `eligible_documents` applies the same
file-type, size, binary, and empty-content filtering used by Document JSONL
construction. `documents_at_cap` is `min(eligible_documents, 1000)`, and
`cap_fill_ratio=1.0` means the repository can fully use the cap.

At the 2026-07-28 local audit point, 192 repositories were already available.
For those repositories, cap=500 retained about 40,609 eligible documents while
cap=1000 retained about 54,334, an increase of 33.8%. The corresponding
within-repository candidate-pair estimate increased by about 2.32 times.
Twenty repositories already fill cap=1000 and 25 reach at least 80% of it.
These figures justify the larger cap but are sizing estimates, not the final
server dataset counts; the 40 remote-only repositories must be downloaded and
counted there.

Hard, soft, and merged edge files are intentionally not stored here. They live
under `dependency_graph/generated_graphs/`.
