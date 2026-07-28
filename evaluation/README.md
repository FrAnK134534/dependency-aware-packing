# Evaluation

This module contains the active pre-training fairness and post-training
context-gain evaluation scripts.

## Active Inputs

```text
packed summary.csv
validation_docs.jsonl
validation_edges.jsonl
trained adapter / model
common test Document or packed-window JSONL
fixed code-task JSONL built from held-out test repositories
```

## Active Outputs

```text
outputs/                    post-training evaluation results, gitignored
fairness_check.csv
dependency_validation.jsonl
context_gain_controls.jsonl
context_gain result JSONL
common test loss JSON/CSV
code-task predictions JSONL and summary CSV
```

## Active Scripts

```text
scripts/check_packing_fairness.py
scripts/build_dependency_validation.py
scripts/build_context_gain_controls.py
scripts/score_dependency_validation.py
scripts/summarize_context_gain.py
scripts/score_causal_lm_loss.py
scripts/build_code_tasks.py
scripts/score_code_tasks.py
```

Cap-sensitivity summary helpers are archived under `archive/legacy_scripts/`.

## Example

```bash
python evaluation/scripts/check_packing_fairness.py \
  --summary packing_strategies/outputs/repo_main/train_8192_hard_soft/summary.csv \
  --baseline-summary packing_strategies/outputs/repo_main/train_8192_docs_only/summary.csv \
  --baseline-summary packing_strategies/outputs/repo_main/train_8192_datasculpt_original/summary.csv \
  --method dependency_aware_hard_gate_soft_fill \
  --baselines random,same_repo,bm25,semantic,datasculpt_original \
  --output evaluation/outputs/repo_main/train_8192_hard_soft_fairness_check.csv
```

The fairness check compares neutral construction metrics such as token
utilization and redundancy. Baselines do not need dependency edges to generate
their windows. Graph-based coverage is analyzed separately for dependency-aware
methods or as an optional post-hoc diagnostic.

Summarize one or more scored context-gain files with robust and relation-level
statistics:

```bash
python evaluation/scripts/summarize_context_gain.py \
  --input semantic=evaluation/outputs/qwen7b_8k_semantic_1b_seed42_context_gain.jsonl \
  --output-csv evaluation/outputs/context_gain_summary.csv \
  --output-md evaluation/outputs/context_gain_summary.md
```

Repeat `--input NAME=PATH` to compare methods. Dependency and control outputs
for the same model may use the same `NAME`; the script combines them and reports
the same-group specific margin without mixing controls into the dependency mean.

Compare the base model and multiple adapters on exactly the same common test
file:

```bash
python evaluation/scripts/score_causal_lm_loss.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --input dataset_preparation/datasets/repo_main/splits/test_docs.jsonl \
  --adapter random=training_server/outputs/qwen7b_8k_random_1b_seed42/final_adapter \
  --adapter semantic=training_server/outputs/qwen7b_8k_semantic_1b_seed42/final_adapter \
  --adapter dependency=training_server/outputs/qwen7b_8k_hard_gate_soft_fill_1b_seed42/final_adapter \
  --output-json evaluation/outputs/common_test_loss.json \
  --output-csv evaluation/outputs/common_test_loss.csv \
  --bf16
```

The base model is always included. `token_weighted_loss` and `perplexity` are
computed over the same predicted tokens for every candidate.

## Code-Domain Downstream Tasks

Build fixed 8K or 16K tasks from held-out test documents and test-only edges:

```bash
python evaluation/scripts/build_code_tasks.py \
  --documents dataset_preparation/datasets/repo_main/splits/test_docs.jsonl \
  --edges dependency_graph/generated_graphs/repo_main/splits/test_edges.jsonl \
  --output evaluation/outputs/repo_main/code_tasks_8192.jsonl \
  --task-types cross_file_completion,dependency_retrieval,code_needle \
  --max-seq-length 8192 \
  --tokenizer Qwen/Qwen2.5-Coder-7B
```

Then score the base model and same-length adapters with identical prompts and
greedy decoding:

```bash
python evaluation/scripts/score_code_tasks.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --input evaluation/outputs/repo_main/code_tasks_8192.jsonl \
  --adapter random=training_server/outputs/qwen7b_8k_random_1b_seed42/final_adapter \
  --adapter semantic=training_server/outputs/qwen7b_8k_semantic_1b_seed42/final_adapter \
  --adapter dependency=training_server/outputs/qwen7b_8k_hard_gate_soft_fill_1b_seed42/final_adapter \
  --output-jsonl evaluation/outputs/code_tasks_8k_predictions.jsonl \
  --output-summary-csv evaluation/outputs/code_tasks_8k_summary.csv \
  --max-seq-length 8192 \
  --bf16
```

Completion reports exact match, normalized Levenshtein edit similarity, and
identifier F1. Dependency retrieval and code needle report normalized exact
match, substring match, and token F1. Code-needle rows are additionally grouped
by insertion depth. Repeat with `16384` and the 16K adapters; do not merge 8K
and 16K raw records into one run.
