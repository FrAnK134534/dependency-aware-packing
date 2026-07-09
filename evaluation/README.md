# Evaluation

这个模块负责训练前后评测。

## 输入

```text
packed JSONL
dependency validation records
context gain controls
trained adapter / model
```

## 输出

```text
fairness_check.csv
context_gain results
evaluation summaries
```

## 主要脚本

```text
scripts/check_packing_fairness.py
scripts/collect_cap_summaries.py
scripts/build_dependency_validation.py
scripts/build_context_gain_controls.py
scripts/score_dependency_validation.py
```

## 常用命令

```bash
python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --adapter artifacts/server/outputs/training/qwen7b_8k_hard_gate_soft_fill_smoke/final_adapter \
  --input data_pipeline/processed/repo_main_v1/eval/dependency_validation.jsonl \
  --output artifacts/evaluation/context_gain.jsonl \
  --bf16
```
