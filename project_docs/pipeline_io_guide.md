# Pipeline IO Guide

This guide explains the active input/output flow. The project no longer relies
on large one-click wrappers as active entry points.

## 0. Validate and Freeze Repository Sources

Script:

```text
dataset_preparation/scripts/check_repository_list.py
```

It validates repository names, GitHub URLs, and duplicates. `--check-remote`
also checks remote accessibility. After the first download, record every
repository's `git rev-parse HEAD`; the current downloader does not yet create a
commit lock automatically.

## 1. Repository Source List to Local Repositories

Script:

```text
dataset_preparation/scripts/download_repositories.py
```

Input:

```text
dataset_preparation/repository_sources/python_repositories.tsv
```

Output:

```text
dataset_preparation/downloaded_repositories/
```

Purpose: clone or reuse repositories under one predictable directory. No
separate local-path list is generated.

## 2. Local Repos to Document JSONL

Script:

```text
dataset_preparation/scripts/create_document_dataset.py
```

Input:

```text
dataset_preparation/repository_sources/python_repositories.tsv
dataset_preparation/downloaded_repositories/
```

The source list selects repository names and the script resolves those names
directly under `downloaded_repositories/`. Extra directories are ignored.

Output:

```text
dataset_preparation/datasets/repo_main/documents.jsonl
```

Each line is one `Document`:

```json
{"docid": "repo:path/to/file.py", "content": "...", "metadata": {"repo": "repo", "path": "path/to/file.py", "source_type": "source"}}
```

`source_type` is assigned by path heuristics, such as source, test, config,
readme, docs, example, or script. Check the dataset card and graph-quality
report because repository path conventions are not perfectly standardized.

The current local `repo_main` snapshot has 191 groups and 8,595 documents. It
uses an effective cap of 50 documents per repository; rebuilding with cap 500
creates a different dataset version.

## 3. Document JSONL to Split Documents

Script:

```text
dataset_preparation/scripts/split_dataset.py
```

Input:

```text
documents.jsonl
```

Output:

```text
dataset_preparation/datasets/repo_main/splits/train_docs.jsonl
dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl
dataset_preparation/datasets/repo_main/splits/test_docs.jsonl
dataset_preparation/datasets/repo_main/splits/split_groups.json
```

The split is by repo or collection group. This prevents files from the same
repository from appearing in both training and validation. Dependency graph
construction should run after this step so train and validation edges are built
independently.

## 4. Split Documents to Hard Edges

Script:

```text
dependency_graph/scripts/build_dependency_edges.py
```

Input:

```text
splits/train_docs.jsonl
splits/validation_docs.jsonl
```

Output:

```text
dependency_graph/generated_graphs/repo_main/splits/train_hard_edges.jsonl
dependency_graph/generated_graphs/repo_main/splits/validation_hard_edges.jsonl
```

Hard edges are explicit structural relations such as import, test-source,
config-script, README/docs-code references, hyperlinks, API usage, definition
usage, and weak proximity labels. The script constructs edges by pairwise rule
matching, not by BFS or DFS traversal. Use `--workers` on the server to process
repo/collection groups in parallel.

## 5. Split Documents to Soft Edges

Script:

```text
dependency_graph/scripts/build_soft_dependency_edges.py
```

Input:

```text
splits/train_docs.jsonl
splits/validation_docs.jsonl
dependency_graph/configs/relations/soft_rule_default.yaml
```

Output:

```text
dependency_graph/generated_graphs/repo_main/splits/train_soft_edges.jsonl
dependency_graph/generated_graphs/repo_main/splits/validation_soft_edges.jsonl
```

Soft edges are rule-based candidates. They combine lexical matching, shared
symbols, path/module hints, role-transition priors, structural proximity, and
redundancy penalties. They do not call a base model. This script also supports
`--workers`.

## 6. Split-Level Hard and Soft Edges to Merged Graph

Script:

```text
dependency_graph/scripts/merge_dependency_edges.py
```

Input:

```text
dependency_graph/generated_graphs/repo_main/splits/train_hard_edges.jsonl
dependency_graph/generated_graphs/repo_main/splits/train_soft_edges.jsonl
```

Output:

```text
dependency_graph/generated_graphs/repo_main/splits/train_edges.jsonl
dependency_graph/generated_graphs/repo_main/splits/validation_edges.jsonl
```

The merged edge keeps separate metadata for hard and soft evidence:

```text
hard_labels
soft_labels
hard_weight
soft_weight
hard_relations
soft_relations
soft_features
```

This lets packing use both signals while metrics still report hard and soft
coverage separately.

Run `dependency_graph/scripts/report_graph_quality.py` on each formal split
graph before packing. It reports relation distributions, hard/soft/weak counts,
gate-hit evidence, hubs, and split overlap.

## 7. Split Documents and Edges to Packed Windows

Script:

```text
packing_strategies/scripts/run_packing_matrix.py
```

Input:

```text
dataset_preparation/datasets/repo_main/splits/train_docs.jsonl
dependency_graph/generated_graphs/repo_main/splits/train_edges.jsonl
```

Output:

```text
packing_strategies/outputs/repo_main/train_8192_hard_soft/<method>_8192.jsonl
packing_strategies/outputs/repo_main/train_8192_hard_soft/summary.csv
```

Each packed JSONL line is one causal-LM training window. The important fields
are:

```text
sample_id
method
docids
content
stats
```

Baseline methods such as BM25, semantic, and DataSculpt do not use edges for
window selection. An edge file may be supplied later only for post-hoc
structural metrics.

`datasculpt_original` can be generated immediately after splitting without an
edge file. Its single-node port performs BGE-M3 embedding, semantic clustering,
and semantic-driven largest-fit allocation, then writes the same PackedSample
JSONL schema as the other methods. Every sample records `datasculpt_source`,
`datasculpt_execution`, and `datasculpt_embedding_backend`.

The current primary method output is:

```text
dependency_aware_hard_gate_soft_fill_8192.jsonl
```

## 8. Packed Windows to Training

Script:

```text
training_server/scripts/run_7b_8k_qlora.sh
training_server/scripts/train_causal_lm_qlora.py
```

Input:

```text
TRAIN_FILE=packed/train_8192_hard_soft/<method>_8192.jsonl
VALIDATION_FILE=packed/validation_8192_hard_soft/<method>_8192.jsonl
MODEL=Qwen/Qwen2.5-Coder-7B
```

Output:

```text
training_server/outputs/<run_name>/
```

Every method uses the same model, tokenizer, context length, batch settings,
and token budget. Only the packed JSONL file changes.

## 9. Validation Records to Context Gain

Scripts:

```text
evaluation/scripts/build_dependency_validation.py
evaluation/scripts/build_context_gain_controls.py
evaluation/scripts/score_dependency_validation.py
```

Inputs:

```text
validation_docs.jsonl
validation_edges.jsonl
trained adapter
```

Outputs:

```text
evaluation/outputs/<dataset>/dependency_validation.jsonl
evaluation/outputs/<dataset>/context_gain_controls.jsonl
evaluation/outputs/<run_name>_context_gain.jsonl
```

Context gain checks whether adding the dependency source context lowers the
model loss on the target document. It is a post-training evaluation signal, not
a soft-dependency construction rule.
