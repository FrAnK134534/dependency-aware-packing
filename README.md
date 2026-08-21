# Dependency-Aware Packing

Dependency-Aware Packing studies how to build better long-context training
windows from multi-file repositories and related documents.

The project keeps the core method simple:

```text
downloaded repositories
  -> Document JSONL
  -> split by repo
  -> hard dependency edges
  -> soft dependency edges
  -> merged hard-soft graph
  -> packed training windows
  -> LoRA / QLoRA training
  -> context-gain and downstream evaluation
```

The research contribution is the construction of more useful long-context
training windows. The 8-GPU server is only the execution environment.

## Repository Layout

```text
implementation/        Core Python package: data, graph, packing, metrics
dataset_preparation/   Repository download and Document JSONL preparation
dependency_graph/      Hard/soft graph construction and generated edge files
packing_strategies/    Packing matrix runner, configs, and packed outputs
baseline_methods/      DataSculpt baseline adapter
training_server/       Server step-by-step runbook and QLoRA training scripts
evaluation/            Fairness and context-gain evaluation scripts
project_docs/          Method, implementation, and IO documentation
tests/                 Unit and regression tests
archive/               Legacy material and gitignored generated-result archive
```

Core algorithms live under `implementation/src/dapacking/`. Scripts should stay
thin: parse arguments, call the package logic, and write outputs.

## Current Main Method

The primary method is:

```text
dependency_aware_hard_gate_soft_fill
```

It builds each window in three stages:

```text
1. choose an anchor document
2. add high-confidence hard dependency neighbors
3. add structure-gated soft candidates and token-fit the remaining budget
```

The main comparison methods are:

```text
random
same_repo
bm25
semantic
datasculpt_original
dependency_aware_hard_gate_soft_fill
```

Optional ablations include hard-only and same-documents random/reverse order.

## Minimal Local Smoke

Run tests:

```bash
PYTHONPATH=implementation/src python -m pytest -q
```

Build example hard and soft edges:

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

## Server Workflow

The server workflow is intentionally step-by-step rather than one-click.

Use:

```text
training_server/server_step_by_step.md
```

The high-level order is:

```text
1. download repositories
2. build repo Document JSONL
3. split by repo
4. generate and train document-only baselines when needed
5. build hard and soft edges by split
6. merge hard/soft edges by split
7. generate dependency-aware windows
8. check fairness
9. train selected packed JSONL
10. evaluate context gain
```

Training always uses packed JSONL files. DataSculpt follows the same rule:
first generate DataSculpt packed windows, then train with the same QLoRA script.
The `datasculpt_original` registry entry implements paper Algorithms 1 and 2:
tokenizer-bounded segmentation, BGE-M3 embedding, semantic-density initialization,
FAISS-HNSW ISODATA clustering, and additive semantic-driven largest-fit allocation.
It reads split documents directly and does not require dependency edges. Its
fixed reference commit and unavoidable unpublished choices are documented in
`baseline_methods/DATASCULPT_FIDELITY.md`.

## Documentation

Recommended reading:

```text
project_docs/current_100m_experiment_workflow.md
project_docs/current_method_diagnosis_and_improvement.md
project_docs/experiment_design.md
project_docs/method_improvement_roadmap.md
project_docs/technical_details_guide.md
project_docs/pipeline_io_guide.md
training_server/server_step_by_step.md
```

Legacy runbooks and one-click experiment wrappers are kept under
`archive/legacy_scripts/` for reference only.
