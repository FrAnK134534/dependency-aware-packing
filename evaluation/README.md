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
