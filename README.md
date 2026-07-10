# Dependency-Aware Packing

Dependency-Aware Packing is a research framework for constructing long-context
language-model training samples from repositories and multi-document corpora.
It represents cross-document relationships as a typed directed graph, then
packs graph-related documents into fixed-length causal-LM windows.

The framework supports repository source code, tests, configuration files,
documentation, examples, Markdown, HTML, PDF, plain text, and manifest-listed
web pages.

## Method Overview

The main method family is **Typed Graph-Gated Dependency Subgraph Packing**.

```text
raw documents
  -> typed hard dependency graph
  -> structure-gated soft dependency graph
  -> hard/soft graph merge
  -> dependency-guided subgraph selection
  -> redundancy-aware token fitting
  -> order-aware packed windows
```

The current primary strategy, `dependency_aware_hard_gate_soft_fill`, builds
each window in three stages:

1. Select an anchor with useful outgoing dependencies.
2. Add high-precision hard-dependency targets.
3. Add structure-gated soft candidates and token-fit documents within the
   remaining context budget.

Documents are inserted in dependency direction whenever possible so that a
causal language model sees supporting context before the dependent target.

## Features

- Unified `Document` representation for repositories and external documents.
- Typed hard relations including import, test-source, config-script,
  hyperlink, citation, API usage, and definition usage.
- Rule-based soft dependencies combining lexical, symbolic, path, role, and
  proximity evidence behind a configurable structure gate.
- Explicit hard-only, soft-only, semantic-fill, redundancy, selectivity, and
  ordering ablations.
- Baselines for random, length-aware, same-repository, BM25, TF-IDF semantic,
  DataSculpt-lite, and DataSculpt-original packing.
- Construction metrics for utilization, truncation, redundancy, hard/soft edge
  coverage, weighted coverage, and order-aware dependency.
- Leakage-safe dataset splitting by repository or external collection.
- LoRA/QLoRA training and dependency-sensitive evaluation entry points.

## Repository Structure

```text
project_docs/          Method design, innovation analysis, implementation, and IO guides
data_pipeline/         Repository and external-document dataset construction
dependency_graph/      Hard/soft edge extraction, filtering, and merging
packing_strategies/    Packing algorithms, experiment matrices, and summaries
baseline_methods/      External baselines, including DataSculpt adapters
training_server/       Training configuration, scripts, and server handoff
evaluation/            Packing fairness, context gain, and post-training evaluation
implementation/        Reusable Python package source (`dapacking`)
tests/                 Unit and regression tests
paper/                 Paper draft, figures, and tables
artifacts/             Generated local/server outputs; excluded from Git
archive/               Superseded design and workflow documents
```

## Installation

The package requires Python 3.10 or later.

```bash
python -m pip install -e ".[dev]"
```

Optional dependencies:

```bash
# Hugging Face tokenizers
python -m pip install -e ".[tokenizer]"

# HTML, PDF, text, and URL collectors
python -m pip install -e ".[collectors]"

# Complete local development environment
python -m pip install -e ".[dev,tokenizer,collectors]"
```

## Quick Start

Run the test suite:

```bash
PYTHONPATH=implementation/src python -m pytest -q
```

Build hard and soft dependency edges on the bundled example:

```bash
python dependency_graph/scripts/build_dependency_edges.py \
  --input data_pipeline/examples/code_docs.jsonl \
  --output artifacts/local/outputs/example_hard_edges.jsonl

python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents data_pipeline/examples/code_docs.jsonl \
  --output artifacts/local/outputs/example_soft_edges.jsonl

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges artifacts/local/outputs/example_hard_edges.jsonl \
  --soft-edges artifacts/local/outputs/example_soft_edges.jsonl \
  --output artifacts/local/outputs/example_hard_soft_edges.jsonl
```

Generate several 512-token packing variants:

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input data_pipeline/examples/code_docs.jsonl \
  --edges artifacts/local/outputs/example_hard_soft_edges.jsonl \
  --output-dir artifacts/local/outputs/example_packed \
  --methods same_repo,bm25,semantic,datasculpt_lite,dependency_aware_hard_gate_semantic_fill,dependency_aware_hard_gate_soft_fill,dependency_aware_selective_hard_gate_soft_fill \
  --max-tokens 512 \
  --tokenizer simple \
  --summary artifacts/local/outputs/example_packed/summary.csv
```

The output directory contains one packed JSONL file per method and a shared
`summary.csv`.

## Dataset Pipelines

The repository provides two v2 dataset configurations:

```text
repo_main_v2_large
  Python repository corpus for the primary experiment.

mixed_repo_tech_web_v2
  Repository corpus augmented with technical documentation and web material.
```

Build them with:

```bash
bash data_pipeline/scripts/build_repo_main_v2_large.sh
bash data_pipeline/scripts/build_mixed_repo_tech_web_v2.sh
```

Generated datasets are written under `data_pipeline/processed/` and are not
tracked by Git. Dataset manifests, validation scripts, and quality-report tools
remain version controlled.

## Packing Methods

The main experiment matrix includes:

```text
random
length_aware
same_repo
bm25
semantic
datasculpt_lite
datasculpt_original

dependency_aware_high_precision_hard_only
dependency_aware_soft_structure_only
dependency_aware_hard_gate_semantic_fill
dependency_aware_hard_gate_soft_fill
dependency_aware_selective_hard_gate_soft_fill
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

The same-documents random/reverse variants preserve selected document sets and
change only within-window order, isolating the contribution of dependency-aware
linearization.

## Evaluation

Pre-training analysis reports:

- token utilization and truncation;
- semantic similarity and redundant-pair rate;
- hard, soft, weak, and combined edge coverage;
- weighted edge coverage;
- order-aware dependency scores;
- same-repository pair ratio and packing fairness.

Post-training entry points support validation loss, dependency-sensitive
context gain, non-edge controls, and repository-level downstream evaluation.

## Documentation

- [Experiment design](project_docs/experiment_design.md)
- [Innovation plan](project_docs/innovation_plan.md)
- [Method improvement roadmap](project_docs/method_improvement_roadmap.md)
- [Technical implementation report](project_docs/technical_details_guide.md)
- [Pipeline input/output guide](project_docs/pipeline_io_guide.md)
- [Metric definitions](evaluation/packing_metrics.md)
- [Server-ready handoff](training_server/server_ready_handoff.md)
- [Paper draft](paper/draft_v1.md)

Superseded plans and earlier project reports are retained under
[`archive/`](archive/README.md) for provenance.

## Project Status

Implemented and locally validated:

- repository and external-document corpus construction;
- hard and structure-gated soft dependency graphs;
- hard/soft graph merging and filtering;
- dependency-aware packing methods and ablations;
- DataSculpt adapters and local baseline integration;
- packing metrics, fairness checks, and context-gain data preparation;
- target-model LoRA/QLoRA training entry points.

Pending experimental results:

- target-tokenizer full-scale packing freeze;
- controlled multi-GPU training across the final method matrix;
- downstream repository and long-context benchmark evaluation.
