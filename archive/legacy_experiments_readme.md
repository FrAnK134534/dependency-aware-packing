# Experiments

This directory groups experiment-facing material in one place.

## Layout

```text
pre_server/              Dataset, dependency graph, packing, freeze, and local validation docs.
post_server/             8-GPU training, handoff, and post-training evaluation docs.
outputs/                 Generated outputs, checkpoints, and smoke artifacts.
                         This folder is gitignored except `.gitkeep`.
```

The full end-to-end method and experiment design lives at the project root:

```text
PACKING_EXPERIMENT_DESIGN.md
```

## Current Experiment Story

The current project compares packing strategies under fixed training controls:

```text
same data
same tokenizer
same context length
same token budget
same model and optimizer
different packing method
```

The next planned method line is:

```text
hard dependency skeleton
  + rule-based soft dependency expansion
  + token-fit filler
  + order-aware document arrangement
```

## Run Summary Fields

Use these fields for small run summaries under the relevant stage folder, such
as `pre_server/logs/` or a server run directory:

```text
run_name
git_commit
date
server
num_gpus
model
context_length
packing_method
token_budget
training_method
train_data_path
validation_data_path
tokens_per_second
peak_memory
validation_loss
evaluation_summary_path
```
