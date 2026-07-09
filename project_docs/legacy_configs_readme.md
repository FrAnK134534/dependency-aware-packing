# Configs

This directory contains declarative experiment choices. Core algorithm logic
should stay in `implementation/src/dapacking/`; configs should state which dataset, relation
set, method, tokenizer, and training settings are used for a run.

## Files And Directories

```text
experiment_matrix.yaml      Broad method/dataset/metric matrix.
pretraining_freeze.yaml     Current pre-server required methods and gates.

datasets/                   Repo lists and manifest examples.
evaluation/                 Evaluation defaults.
packing/                    Packing defaults.
relations/                  Relation allowlists and noisy-relation exclusions.
training/                   LoRA/QLoRA templates.
```

## Relation Configs

The current main relation config is:

```text
relations/main_high_precision.yaml
relations/soft_rule_default.yaml
```

It defines the high-precision main graph:

```text
import_relation
test_source_relation
hyperlink_relation
```

Noisy relations stay out of the main graph by default. They can still be used
for full-graph or appendix-style exploratory experiments.

`soft_rule_default.yaml` defines the rule weights for the first soft dependency
candidate generator. It uses BM25, TF-IDF, shared symbols, path/module matches,
role-transition prior, proximity, and redundancy penalty. It does not call a
base model.

## Editing Rule

When adding a new experimental condition, prefer creating or updating a config
instead of hard-coding values inside scripts. This keeps server runs
reproducible and easier to explain to an advisor.

## External Baselines

The formal DataSculpt baseline is configured in `experiment_matrix.yaml` as:

```text
datasculpt_original
```

Its default local checkout is:

```text
baseline_methods/DataSculpt
```

Use `datasculpt_original` for formal comparison when the DataSculpt
compatible local backend is enough for pre-server and first server baselines.
The runner defaults to `DATASCULPT_BACKEND=local`, which avoids upstream
FlagEmbedding / Ray / serverless requirements while preserving the
DataSculpt-style export/import contract. Use `DATASCULPT_BACKEND=upstream`
only when the original DataSculpt environment, embedding model, Ray, and GPU
resources are available.
`datasculpt_lite` remains a lightweight smoke baseline for local development.
