# Evaluation

This module contains the active pre-training fairness and post-training
context-gain evaluation scripts.

## Active Inputs

```text
packed summary.csv
validation_docs.jsonl
validation_edges.jsonl
trained adapter / model
```

## Active Outputs

```text
outputs/                    post-training evaluation results, gitignored
fairness_check.csv
dependency_validation.jsonl
context_gain_controls.jsonl
context_gain result JSONL
```

## Active Scripts

```text
scripts/check_packing_fairness.py
scripts/build_dependency_validation.py
scripts/build_context_gain_controls.py
scripts/score_dependency_validation.py
scripts/summarize_context_gain.py
```

Cap-sensitivity summary helpers are archived under `archive/legacy_scripts/`.

## Example

```bash
python evaluation/scripts/check_packing_fairness.py \
  --summary packing_strategies/outputs/repo_main/train_8192_hard_soft/summary.csv \
  --baseline-summary packing_strategies/outputs/repo_main/train_8192_docs_only/summary.csv \
  --baseline-summary packing_strategies/outputs/repo_main/train_8192_datasculpt_original/summary.csv \
  --method dependency_aware_hard_gate_soft_fill \
  --baselines same_repo,bm25,semantic,datasculpt_original \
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
  --input semantic=evaluation/outputs/qwen7b_8k_semantic_100m_seed42_context_gain.jsonl \
  --output-csv evaluation/outputs/context_gain_summary.csv \
  --output-md evaluation/outputs/context_gain_summary.md
```

Repeat `--input NAME=PATH` to compare methods. Dependency and control outputs
for the same model may use the same `NAME`; the script combines them and reports
the same-group specific margin without mixing controls into the dependency mean.
