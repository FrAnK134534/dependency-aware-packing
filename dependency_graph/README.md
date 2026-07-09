# Dependency Graph

这个模块负责把 `Document JSONL` 变成 dependency edges。

## 输入

```text
data_pipeline/processed/*/documents.jsonl
dependency_graph/configs/relations/*.yaml
```

## 输出

```text
hard_edges.jsonl
soft_edges.jsonl
hard_soft_edges.jsonl
filtered high-precision edges
```

## 主要脚本

```text
scripts/build_dependency_edges.py
scripts/build_soft_dependency_edges.py
scripts/filter_dependency_edges.py
scripts/merge_dependency_edges.py
```

## 常用命令

```bash
python dependency_graph/scripts/build_dependency_edges.py \
  --input data_pipeline/examples/code_docs.jsonl \
  --output artifacts/local/outputs/example_hard_edges.jsonl
```

下一个模块是 `packing_strategies/`，它读取 documents 和 edges 生成训练窗口。
