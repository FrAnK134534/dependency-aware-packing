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
  corpus.py           repo 文件到 Document 的构建逻辑
  collectors/         网页、技术文档、PDF、Markdown、HTML、Text 采集

src/dapacking/graph/
  dependency.py       hard dependency 规则
  soft_dependency.py  rule-based soft dependency
  edges.py            DependencyEdge 构建和 IO
  edge_filter.py      high-precision edge 过滤

src/dapacking/packing/
  packers.py          packing 方法
  bm25.py             BM25 baseline
  semantic.py         TF-IDF semantic baseline

src/dapacking/metrics/
  stats.py            packing 指标
  validation.py       context-gain validation 数据结构

src/dapacking/utils/
  io.py               JSONL 读写
  tokenization.py     tokenizer 计数和截断
```

## 使用方式

```bash
PYTHONPATH=implementation/src python -m pytest -q
```
