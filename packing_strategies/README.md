# Packing Strategies

这个模块负责把 documents 和 dependency edges 打包成长上下文训练窗口。

## 输入

```text
Document JSONL
hard / soft / hard_soft edges JSONL
packing configs
```

## 输出

```text
packed JSONL
summary.csv
```

## 主要脚本

```text
scripts/run_packing.py
scripts/run_packing_matrix.py
scripts/summarize_packing.py
```

## 常用命令

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input data_pipeline/examples/code_docs.jsonl \
  --edges artifacts/local/outputs/example_hard_soft_edges.jsonl \
  --output-dir artifacts/local/outputs/example_packed \
  --methods same_repo,bm25,semantic,dependency_aware_hard_gate_semantic_fill,dependency_aware_hard_gate_soft_fill,dependency_aware_selective_hard_gate_soft_fill \
  --max-tokens 512 \
  --summary artifacts/local/outputs/example_packed/summary.csv
```

下一个模块是 `training_server/`，它读取 packed JSONL 做模型训练。
