# Implementation

这个模块放核心 Python package。

## 包名

```text
dapacking
```

源码路径：

```text
implementation/src/dapacking/
```

## 主要内容

```text
src/dapacking/data/
  documents.py        Document 和 PackedSample 数据结构
  repository_documents.py  repo 文件到 Document 的构建逻辑
  collectors/         可选网页/PDF/技术文档采集库；不在当前 repo-only CLI 中

src/dapacking/graph/
  dependency.py       hard dependency 规则
  soft_dependency.py  rule-based soft dependency
  edges.py            DependencyEdge 构建和 IO
  edge_filter.py      可复用 high-precision edge 过滤函数

src/dapacking/packing/
  packers.py          packing 方法
  bm25.py             BM25 baseline
  semantic.py         TF-IDF semantic baseline

src/dapacking/metrics/
  stats.py            packing 指标
  validation.py       context-gain validation 数据结构

src/dapacking/training/
  budget.py           按 active-token 目标换算正式训练 steps

src/dapacking/utils/
  io.py               JSONL 读写
  tokenization.py     tokenizer 计数和截断
```

## 当前主方法

```text
dependency_aware_hard_gate_soft_fill
dependency_aware_selective_hard_gate_soft_fill
```

前者按照 high-precision hard core、structure-gated soft fill、token-fit
构建窗口；后者增加 dependency threshold 和 redundancy gate。

关键消融包括：

```text
dependency_aware_hard_gate_soft_fill_no_redundancy
dependency_aware_selective_hard_gate_soft_fill_no_redundancy
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

## 开发约束

- 命令行脚本只负责参数解析和文件 IO，可复用逻辑放在 `dapacking` 包中；
- 固定 seed 时，packing 的文档选择和顺序必须可复现；
- 修改 relation、edge、packing、tokenizer 或 metrics 时同步增加测试；
- 不在 package 内写死服务器数据路径。

## 使用方式

```bash
PYTHONPATH=implementation/src python -m pytest -q
```
