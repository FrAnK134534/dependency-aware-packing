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
scripts/compare_context_gain_models.py
scripts/score_causal_lm_loss.py
scripts/build_code_tasks.py
scripts/score_code_tasks.py
scripts/verify_packed_candidate.py
scripts/summarize_public_benchmarks.py
scripts/run_crosscodeeval_peft.py
scripts/prepare_repoqa_tasks.py
scripts/run_repoqa_peft.py
scripts/summarize_stage_c_external_code_benchmarks.py
scripts/run_100m_stage_c_three_seed_core_evaluation_queue.sh
scripts/run_100m_stage_c_external_code_benchmarks_queue.sh
scripts/run_100m_stage_c_external_summary_watcher.sh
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

## Official CrossCodeEval and RepoQA adapters

The public benchmark adapters load the base model or a PEFT adapter directly;
they do not merge temporary full models. Their generated artifacts and pinned
tool checkouts stay under the gitignored `evaluation/outputs/public_benchmarks/`.

The frozen Stage-C setup is:

```text
CrossCodeEval tool commit: 40c68d2b7ca2a8eae95d901ac80e6a540a84a53d
CrossCodeEval Python baseline: line_completion.jsonl
CrossCodeEval retrieval with reference: line_completion_oracle_unixcoder_cosine_sim.jsonl
RepoQA tool commit: 88480ee01180ef97a83df891e022a07df0abebd6 (v0.1.2)
RepoQA dataset: repoqa-2024-04-20.json
RepoQA main context size: 8192 CodeLlama-tokenizer tokens
```

`line_completion_rg1_unixcoder_cosine_sim.jsonl` is standard retrieval from an
in-file query. It is not the paper's retrieval-with-reference/oracle condition.
The CrossCodeEval wrapper rejects mislabeled prompt/mode combinations.

RepoQA task construction is deliberately separate from generation. Build and
hash the 500 official tasks once, then give the same task JSONL to every model:

```bash
python evaluation/scripts/prepare_repoqa_tasks.py \
  --tool-root evaluation/outputs/public_benchmarks/tools/repoqa \
  --dataset evaluation/outputs/public_benchmarks/datasets/repoqa/repoqa-2024-04-20.json \
  --context-tokenizer evaluation/outputs/public_benchmarks/models/codellama_CodeLlama-7b-Instruct-hf_tokenizer \
  --output evaluation/outputs/public_benchmarks/datasets/repoqa/repoqa_tasks_8k_2024-04-20.jsonl \
  --code-context-size 8192 \
  --languages python cpp java typescript rust \
  --local-files-only
```

For the formal three-seed Stage-C matrix, use
`run_100m_stage_c_external_code_benchmarks_queue.sh` after the core benchmark
queue. It runs CrossCodeEval baseline and oracle plus RepoQA 8K for base and all
15 adapters. `run_100m_stage_c_external_summary_watcher.sh` then reports
absolute scores, deltas from base, three-seed mean/SD, and paired
repository/project-cluster bootstrap confidence intervals. Smoke runs may use
4-bit loading and a sample limit; formal scores use BF16 and the full datasets.
