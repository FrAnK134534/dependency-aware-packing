# Dependency-Aware Packing for Long-Context Adaptation

本项目研究一个核心问题：

> 在固定模型、固定 tokenizer、固定 context length、固定训练 token budget 的条件下，只改变长上下文训练样本的 packing 策略，模型是否能更好地学习跨文档依赖？

当前主线是 **Typed Graph-Gated Dependency Subgraph Packing**：

```text
typed hard graph       = 高精度、有类型、有方向的显式结构依赖
structure-gated soft   = 必须命中结构证据的弱依赖候选
selective subgraph     = 从 dependency graph 中选出窗口子图
redundancy-aware fit   = 保证窗口利用率，同时避免重复堆叠
order-aware linearize  = 让依赖源尽量出现在依赖目标前面
```

8 卡 NVLink 服务器是实验条件，不是论文贡献。论文贡献是如何构造更有学习价值的长上下文训练窗口。

## Project Layout

项目已经按研究模块重组。现在从文件夹名字就能看出流程：

```text
project_docs/          项目总设计、创新点、代码讲解、全流程输入输出说明
data_pipeline/         原始数据、外部数据、Document JSONL 构建
dependency_graph/      hard/soft dependency 构建、过滤、合并
packing_strategies/    packing 方法、实验矩阵、summary 指标
baseline_methods/      DataSculpt 等外部 baseline
training_server/       8 卡服务器训练、handoff、训练配置
evaluation/            context gain、fairness、训练后评测
paper/                 论文草稿、图、表
implementation/        Python package 源码，包名仍为 dapacking
tests/                 单元测试和回归测试
artifacts/             本地/服务器生成物与日志，默认不进 Git
archive/               旧文档归档，不作为当前入口
```

旧的 scripts、configs、data、pre_server、post_server、third_party 入口已废弃并迁移，不保留 wrapper。

## Reading Guide

给导师或自己复习，建议按这个顺序：

```text
README.md
  -> 项目概要和新结构。

project_docs/innovation_plan.md
  -> 如何把代码仓库图结构上下文选择转化为 training-time packing 创新点。

project_docs/experiment_design.md
  -> 完整方法设计和实验设计。

project_docs/pre_server_technical_details_guide.md
  -> 第一人称代码实现报告，详细解释数据、构图、edge、packing 和指标。

project_docs/pipeline_io_guide.md
  -> 从原始数据到 packed token window 的输入输出流程。

training_server/server_ready_handoff.md
  -> 上 8 卡服务器前的正式交付入口。

paper/draft_v1.md
  -> 不含服务器结果的论文初稿。
```

## End-to-End Flow

完整实验流程现在对应这些模块：

```text
data_pipeline/
  repo manifest / external manifest
  -> raw repos or external files
  -> Document JSONL

dependency_graph/
  Document JSONL
  -> hard dependency edges
  -> soft dependency edges
  -> hard_soft_edges.jsonl

packing_strategies/
  documents + edges
  -> random / same_repo / BM25 / semantic / DataSculpt / dependency-aware windows
  -> packed JSONL + summary.csv

training_server/
  packed train/validation JSONL
  -> fixed QLoRA/LoRA training
  -> model adapter/checkpoints

evaluation/
  trained model + dependency validation/control records
  -> context gain, validation loss, fairness, downstream evaluation
```

## Quick Start

Install dependencies:

```bash
python -m pip install -e ".[dev]"
```

Run tests:

```bash
PYTHONPATH=implementation/src python -m pytest -q
```

Build hard/soft edges on the tiny example:

```bash
python dependency_graph/scripts/build_dependency_edges.py \
  --input data_pipeline/examples/code_docs.jsonl \
  --output artifacts/local/outputs/example_hard_edges.jsonl

python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents data_pipeline/examples/code_docs.jsonl \
  --output artifacts/local/outputs/example_soft_edges.jsonl

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges artifacts/local/outputs/example_hard_edges.jsonl \
  --soft-edges artifacts/local/outputs/example_soft_edges.jsonl \
  --output artifacts/local/outputs/example_hard_soft_edges.jsonl
```

Run a tiny packing matrix:

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input data_pipeline/examples/code_docs.jsonl \
  --edges artifacts/local/outputs/example_hard_soft_edges.jsonl \
  --output-dir artifacts/local/outputs/example_packed \
  --methods same_repo,bm25,semantic,datasculpt_lite,dependency_aware_hard_gate_semantic_fill,dependency_aware_hard_gate_soft_fill,dependency_aware_selective_hard_gate_soft_fill \
  --max-tokens 512 \
  --tokenizer simple \
  --summary artifacts/local/outputs/example_packed/summary.csv
```

Run a server smoke training command after data is prepared:

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=data_pipeline/processed/repo_main_v1/packed/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
VALIDATION_FILE=data_pipeline/processed/repo_main_v1/packed/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
OUTPUT_DIR=artifacts/server/outputs/training/qwen7b_8k_hard_gate_soft_fill_smoke \
MAX_TRAIN_SAMPLES=200 \
MAX_VALIDATION_SAMPLES=50 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

## Module Responsibilities

### `project_docs/`

只放当前有效的项目级文档：方法设计、创新方案、技术实现报告和全流程输入输出说明。历史方案统一放入 `archive/`。

### `data_pipeline/`

负责把 repo、网页、技术文档、PDF、Markdown、HTML、普通文本转成统一的 `Document JSONL`。大数据和生成数据放在 `data_pipeline/raw/` 和 `data_pipeline/processed/`，默认不进 Git。

### `dependency_graph/`

负责构建 typed hard dependency、rule-based soft dependency，并合并成可供 packing 使用的 `hard_soft_edges.jsonl`。

### `packing_strategies/`

负责把 documents 和 dependency edges 变成长上下文训练窗口。这里包含 random、same_repo、BM25、semantic、DataSculpt-lite、hard-only、hard-gate-soft-fill、selective hard-gate-soft-fill、redundancy ablation、order ablation 等方法。

### `baseline_methods/`

放外部 baseline 适配器。当前主要是 DataSculpt，默认使用 local backend，也保留 upstream DataSculpt 路径。

### `training_server/`

放 8 卡服务器相关内容：训练脚本、LoRA/QLoRA 配置、server handoff、训练控制清单和部署说明。

### `evaluation/`

放训练前后评测：packing fairness、cap sensitivity、dependency-sensitive validation、context gain controls 和训练后评分脚本。

### `implementation/`

放核心 Python 包源码。包名保持 `dapacking`，只移动源码根路径，不改变 import API。

## Current Status

已实现：

```text
repo corpus construction
external Markdown / HTML / PDF / text / URL corpus construction
hard dependency graph construction
rule-based soft dependency graph construction
hard + soft graph merge
random / length-aware / same-repo / BM25 / semantic / DataSculpt baselines
explicitly named dependency-aware packers
order ablations
packing metrics
context-gain validation entry
QLoRA server training entry
```

尚未完成：

```text
8-GPU formal training results
最终 downstream benchmark 对比
```
