# AGENTS.md

This file guides future coding agents and experiment runners working on this
repository. The project studies dependency-aware data packing for long-context
adaptation.

## Project Goal

The central research question is:

> Under a fixed model, tokenizer, context length, and training token budget,
> can better packing strategies help a language model learn to use long-context
> dependencies more effectively?

The current thesis line is **Hard-Soft / Graph-Guided Dependency-Aware
Packing**. The 8-GPU NVLink server is infrastructure, not the contribution.

## Current Repository Layout

```text
project_docs/          Project design, innovation plan, implementation guide, IO guide
dataset_preparation/   Repository download and Document JSONL construction
dependency_graph/      Hard/soft graph construction and generated edge files
packing_strategies/    Packing methods, matrix runner, and packed outputs
baseline_methods/      External baselines, especially DataSculpt
training_server/       Server handoff, LoRA/QLoRA scripts, training configs
evaluation/            Fairness checks, context-gain validation, post-training scoring
implementation/        Python package source; package name remains dapacking
tests/                 Unit and regression tests
archive/               Legacy material and gitignored generated-result archive
```

Do not recreate retired pre-reorganization entry points or one-click wrapper
layouts. This repository uses the research-module layout above.

## Active Entry Points

Read in this order:

```text
README.md
project_docs/experiment_design.md
project_docs/method_improvement_roadmap.md
project_docs/technical_details_guide.md
project_docs/pipeline_io_guide.md
training_server/server_step_by_step.md
```

## Important Method Names

Keep method names explicit:

```text
random
length_aware
same_repo
bm25
semantic
datasculpt_original
dependency_aware_full_graph
dependency_aware_hard_then_token_fit
dependency_aware_hard_then_weak_then_token_fit
dependency_aware_hard_only
dependency_aware_high_precision_hard_only
dependency_aware_high_precision_same_docs_random_order
dependency_aware_high_precision_same_docs_reverse_order
dependency_aware_soft_rule_only
dependency_aware_soft_structure_only
dependency_aware_hard_plus_soft_rule
dependency_aware_hard_gate_semantic_fill
dependency_aware_target_motif
dependency_aware_target_motif_same_docs_correct_order
dependency_aware_target_motif_same_docs_random_order
dependency_aware_target_motif_same_docs_reverse_order
dependency_aware_hard_gate_soft_fill
dependency_aware_hard_gate_soft_fill_no_redundancy
dependency_aware_selective_hard_gate_soft_fill
dependency_aware_selective_hard_gate_soft_fill_no_redundancy
dependency_aware_strict_hard_gate_soft_fill
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

Do not reintroduce old aliases such as `dependency_aware_v2_*`.

## Data and Artifact Rules

- Keep repository downloads and Document JSONL under
  `dataset_preparation/downloaded_repositories/` and `dataset_preparation/datasets/`.
- Keep graph edges under `dependency_graph/generated_graphs/` and packed
  windows under `packing_strategies/outputs/`.
- Keep training and evaluation outputs under `training_server/outputs/` and
  `evaluation/outputs/`. Archive superseded local outputs under
  `archive/generated_artifacts/`. These paths are gitignored except placeholders.
- Do not commit datasets, packed JSONL, model checkpoints, or large logs.
- Keep `repo`, `path`, `source_type`, `collection`, `document_id`, `url`, and
  license metadata when adding data sources.
- Split by repository or external collection group, not by individual file.

## Destructive-Action Approval

- Do not run deletion commands or remove files, directories, checkpoints,
  datasets, logs, caches, or generated artifacts without the user's explicit
  approval for the exact targets.
- This includes cleanup performed through `rm`, `find -delete`, scripts,
  Python, or other indirect mechanisms.
- Read-only inspection and creation of new experiment artifacts may proceed
  within this repository, but deletion always requires a separate approval.

## Common Commands

Run tests:

```bash
PYTHONPATH=implementation/src python -m pytest -q
```

Build tiny hard/soft edges:

```bash
python dependency_graph/scripts/build_dependency_edges.py \
  --input tests/fixtures/dataset_preparation/code_documents.jsonl \
  --output dependency_graph/generated_graphs/example/hard_edges.jsonl

python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents tests/fixtures/dataset_preparation/code_documents.jsonl \
  --output dependency_graph/generated_graphs/example/soft_edges.jsonl

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges dependency_graph/generated_graphs/example/hard_edges.jsonl \
  --soft-edges dependency_graph/generated_graphs/example/soft_edges.jsonl \
  --output dependency_graph/generated_graphs/example/edges.jsonl
```

Run a tiny dependency-aware packing smoke:

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input tests/fixtures/dataset_preparation/code_documents.jsonl \
  --edges dependency_graph/generated_graphs/example/edges.jsonl \
  --output-dir packing_strategies/outputs/example \
  --methods dependency_aware_hard_gate_soft_fill \
  --max-tokens 512 \
  --summary packing_strategies/outputs/example/summary.csv
```

Server smoke run after packed JSONL files are ready:

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=packing_strategies/outputs/repo_main/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
VALIDATION_FILE=packing_strategies/outputs/repo_main/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
OUTPUT_DIR=training_server/outputs/qwen7b_8k_hard_gate_soft_fill_smoke \
RUN_NAME=qwen7b_8k_hard_gate_soft_fill_smoke \
MAX_STEPS=20 \
MAX_TRAIN_SAMPLES=200 \
MAX_VALIDATION_SAMPLES=50 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

Complex one-click wrappers and older runbooks are archived under
`archive/legacy_scripts/`. Do not promote archived scripts back to active
entry points unless the user explicitly asks for that experiment again.

## Coding Guidelines

- Put reusable logic in `implementation/src/dapacking/`.
- Keep module scripts thin: parse CLI args, call package functions, write files.
- Keep packing deterministic under a seed.
- Add tests for new relation rules, soft scoring, packing behavior, and metrics.
- Update module README files when paths or responsibilities change.
