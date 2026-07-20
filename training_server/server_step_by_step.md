# 服务器分步运行手册

本文档是服务器实验的唯一执行入口。每一步单独运行、单独检查，不使用从
下载数据一直执行到训练结束的一键脚本。

默认实验设置：

```text
数据集：repo_main
每个 repo 最多文档数：500
模型与 tokenizer：Qwen/Qwen2.5-Coder-7B
窗口长度：8192 tokens
训练方式：单节点 8 卡 QLoRA
```

## 0. 准备环境

```bash
git clone https://github.com/FrAnK134534/dependency-aware-packing.git
cd dependency-aware-packing

conda create -n dapacking python=3.10 -y
conda activate dapacking
python -m pip install -e ".[dev,tokenizer,datasculpt]"
python -m pip install accelerate peft bitsandbytes datasets

nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
PYTHONPATH=implementation/src python -m pytest -q
mkdir -p training_server/outputs evaluation/outputs
```

检查目标：

- `torch.cuda.device_count()` 返回 8；
- 测试通过；
- Qwen 模型已经下载或服务器可以访问模型缓存；
- 当前代码 commit 已记录。

## 1. 下载代码仓库

输入：

```text
dataset_preparation/repository_sources/python_repositories.tsv
```

命令：

```bash
python dataset_preparation/scripts/download_repositories.py \
  --input dataset_preparation/repository_sources/python_repositories.tsv \
  --repo-dir dataset_preparation/downloaded_repositories \
  --depth 1
```

输出：

```text
dataset_preparation/downloaded_repositories/
```

检查：

```bash
find dataset_preparation/downloaded_repositories -mindepth 1 -maxdepth 1 -type d | wc -l
```

正式实验需要额外记录每个仓库的 commit。当前下载脚本会复用已经存在的
目录，但不会自动生成 commit lock 文件。

## 2. 生成统一 Document JSONL

```bash
python dataset_preparation/scripts/create_document_dataset.py \
  --repositories-dir dataset_preparation/downloaded_repositories \
  --repository-source dataset_preparation/repository_sources/python_repositories.tsv \
  --output dataset_preparation/datasets/repo_main/documents.jsonl \
  --max-docs-per-repo 500
```

输出：

```text
dataset_preparation/datasets/repo_main/documents.jsonl
```

检查：

```bash
wc -l dataset_preparation/datasets/repo_main/documents.jsonl
head -n 1 dataset_preparation/datasets/repo_main/documents.jsonl
```

每一行应至少包含 `docid`、`content` 和 `metadata`。

## 3. 先按 repo 划分数据

必须先划分 documents，再分别构建 train、validation、test 的图。这样可以
避免 repo 泄漏，也可以避免构建大量最后会被丢弃的跨 split 边。

```bash
python dataset_preparation/scripts/split_dataset.py \
  --documents dataset_preparation/datasets/repo_main/documents.jsonl \
  --output-dir dataset_preparation/datasets/repo_main/splits \
  --group-key repo
```

输出：

```text
dataset_preparation/datasets/repo_main/splits/train_docs.jsonl
dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl
dataset_preparation/datasets/repo_main/splits/test_docs.jsonl
dataset_preparation/datasets/repo_main/splits/split_groups.json
```

检查：

```bash
wc -l dataset_preparation/datasets/repo_main/splits/{train,validation,test}_docs.jsonl
```

## 4. 生成无图 baseline

`same_repo`、`bm25` 和 `semantic` 只读取 split documents，不读取
dependency edges，因此可以在构图之前执行。

训练集：

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input dataset_preparation/datasets/repo_main/splits/train_docs.jsonl \
  --output-dir packing_strategies/outputs/repo_main/train_8192_docs_only \
  --methods same_repo,bm25,semantic \
  --max-tokens 8192 \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --summary packing_strategies/outputs/repo_main/train_8192_docs_only/summary.csv
```

验证集：

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl \
  --output-dir packing_strategies/outputs/repo_main/validation_8192_docs_only \
  --methods same_repo,bm25,semantic \
  --max-tokens 8192 \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --summary packing_strategies/outputs/repo_main/validation_8192_docs_only/summary.csv
```

检查：

```bash
cat packing_strategies/outputs/repo_main/train_8192_docs_only/summary.csv
ls packing_strategies/outputs/repo_main/train_8192_docs_only/*_8192.jsonl
```

这些 baseline 的 `dependency_score` 为 0。它们的公平性先比较 utilization、
truncation、semantic similarity 和 redundancy，不依赖构图完成。

## 5. 生成 DataSculpt 窗口

DataSculpt 已使用单节点执行端口，不再调用 Serverless 或远程 Ray 集群。它从
split documents 依次执行 BGE-M3 embedding、语义聚类和
semantic-driven largest-fit 分配，直接输出可训练的 packed JSONL。

DataSculpt 不需要 dependency edges，因此可以和第 4 步的无图 baseline 一样，
在 hard/soft edges 构建完成前执行。

训练集：

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input dataset_preparation/datasets/repo_main/splits/train_docs.jsonl \
  --output-dir packing_strategies/outputs/repo_main/train_8192_datasculpt_original \
  --methods datasculpt_original \
  --max-tokens 8192 \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --summary packing_strategies/outputs/repo_main/train_8192_datasculpt_original/summary.csv
```

验证集：

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl \
  --output-dir packing_strategies/outputs/repo_main/validation_8192_datasculpt_original \
  --methods datasculpt_original \
  --max-tokens 8192 \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --summary packing_strategies/outputs/repo_main/validation_8192_datasculpt_original/summary.csv
```

默认 `DATASCULPT_DEVICES=auto`，BGE-M3 会使用当前可见 GPU。运行配置、cluster
规模和 embedding 缓存位于输出目录的 `datasculpt_work/`。正式实验检查：

输出记录应包含本地源码标识：

```bash
head -n 1 packing_strategies/outputs/repo_main/train_8192_datasculpt_original/datasculpt_original_8192.jsonl
```

其中必须包含：

```json
"datasculpt_source": "baseline_methods/DataSculpt",
"datasculpt_execution": "single_node",
"datasculpt_embedding_backend": "bge_m3"
```

DataSculpt 的 embedding 阶段和 8 卡 QLoRA 都会使用 GPU，因此二者不要在同一
节点同时运行。推荐先生成 DataSculpt 的 train/validation 窗口，再开始 baseline
训练；CPU edge 构建可以在另一个终端继续，但应观察内存和 I/O 负载。

## 6. 分 split 构建 hard edges

服务器建议先使用 `--workers 16`，再根据 CPU 核数和内存调整。

```bash
python dependency_graph/scripts/build_dependency_edges.py \
  --input dataset_preparation/datasets/repo_main/splits/train_docs.jsonl \
  --output dependency_graph/generated_graphs/repo_main/splits/train_hard_edges.jsonl \
  --workers 16

python dependency_graph/scripts/build_dependency_edges.py \
  --input dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl \
  --output dependency_graph/generated_graphs/repo_main/splits/validation_hard_edges.jsonl \
  --workers 16
```

test edges 可以在正式测试前再构建，不阻塞训练。

## 7. 分 split 构建 soft edges

```bash
python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents dataset_preparation/datasets/repo_main/splits/train_docs.jsonl \
  --output dependency_graph/generated_graphs/repo_main/splits/train_soft_edges.jsonl \
  --workers 16

python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl \
  --output dependency_graph/generated_graphs/repo_main/splits/validation_soft_edges.jsonl \
  --workers 16
```

## 8. 合并 hard 和 soft edges

```bash
python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges dependency_graph/generated_graphs/repo_main/splits/train_hard_edges.jsonl \
  --soft-edges dependency_graph/generated_graphs/repo_main/splits/train_soft_edges.jsonl \
  --output dependency_graph/generated_graphs/repo_main/splits/train_edges.jsonl

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges dependency_graph/generated_graphs/repo_main/splits/validation_hard_edges.jsonl \
  --soft-edges dependency_graph/generated_graphs/repo_main/splits/validation_soft_edges.jsonl \
  --output dependency_graph/generated_graphs/repo_main/splits/validation_edges.jsonl
```

检查：

```bash
wc -l dependency_graph/generated_graphs/repo_main/splits/{train,validation}_edges.jsonl
```

## 9. 检查图质量

```bash
python dependency_graph/scripts/report_graph_quality.py \
  --documents dataset_preparation/datasets/repo_main/splits/train_docs.jsonl \
  --edges dependency_graph/generated_graphs/repo_main/splits/train_edges.jsonl \
  --split-dir dataset_preparation/datasets/repo_main/splits \
  --output dependency_graph/generated_graphs/repo_main/GRAPH_QUALITY.md

cat dependency_graph/generated_graphs/repo_main/GRAPH_QUALITY.md
```

重点检查 relation 分布、孤立文档比例、每个 repo 的边数量和 weak/soft 边是否
过度主导。

## 10. 生成 dependency-aware 窗口

训练集：

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input dataset_preparation/datasets/repo_main/splits/train_docs.jsonl \
  --edges dependency_graph/generated_graphs/repo_main/splits/train_edges.jsonl \
  --output-dir packing_strategies/outputs/repo_main/train_8192_hard_soft \
  --methods dependency_aware_hard_gate_soft_fill \
  --max-tokens 8192 \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --summary packing_strategies/outputs/repo_main/train_8192_hard_soft/summary.csv
```

验证集：

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl \
  --edges dependency_graph/generated_graphs/repo_main/splits/validation_edges.jsonl \
  --output-dir packing_strategies/outputs/repo_main/validation_8192_hard_soft \
  --methods dependency_aware_hard_gate_soft_fill \
  --max-tokens 8192 \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --summary packing_strategies/outputs/repo_main/validation_8192_hard_soft/summary.csv
```

## 11. 比较 packing 公平性

```bash
python evaluation/scripts/check_packing_fairness.py \
  --summary packing_strategies/outputs/repo_main/train_8192_hard_soft/summary.csv \
  --baseline-summary packing_strategies/outputs/repo_main/train_8192_docs_only/summary.csv \
  --method dependency_aware_hard_gate_soft_fill \
  --baselines same_repo,bm25,semantic \
  --output evaluation/outputs/repo_main/train_8192_fairness_check.csv
```

需要比较 DataSculpt 时，再增加对应的 `--baseline-summary`，并把
`datasculpt_original` 加入 `--baselines`。

## 12. 训练 packed JSONL

当前启动器默认就是正式主实验配置：

```text
TARGET_ACTIVE_TOKENS=100000000
MAX_TRAIN_SAMPLES=空       # 读取完整 train packed JSONL
MAX_VALIDATION_SAMPLES=空  # 读取完整 validation packed JSONL
MICRO_BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=4
NPROC_PER_NODE=8
SEED=42
```

训练器会先用 Qwen tokenizer 对完整训练文件做批量 tokenization，计算该
packing 方法的平均 active tokens/window，再根据 8 卡数、micro batch 和梯度
累积自动换算 `max_steps`。因此所有方法共用的是 100M active-token 目标，
而不是强行共用一个可能不公平的 step 数。

1 TB 主内存足以支持这种“完整读取并预先 tokenization”的做法。但 GPU
显存仍然由 `MICRO_BATCH_SIZE`、8192 上下文和 QLoRA 配置决定，不能因为
主内存是 1 TB 就盲目增大每卡 batch。

### 12.1 训练无图 baseline

`same_repo`、`bm25` 和 `semantic` 不依赖 edge。先选择一个方法：

```bash
# 可改为 same_repo 或 bm25
METHOD=semantic

MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE="packing_strategies/outputs/repo_main/train_8192_docs_only/${METHOD}_8192.jsonl" \
VALIDATION_FILE="packing_strategies/outputs/repo_main/validation_8192_docs_only/${METHOD}_8192.jsonl" \
OUTPUT_DIR="training_server/outputs/qwen7b_8k_${METHOD}_100m_seed42" \
RUN_NAME="$(date +%F)_qwen7b_8k_${METHOD}_100m_seed42" \
TARGET_ACTIVE_TOKENS=100000000 \
SEED=42 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

这条训练命令不读取 `dependency_graph/`，所以 edge 还在构建时也可以先训练这些
baseline。在单节点 8 卡上，`NPROC_PER_NODE=8` 表示这一次训练会使用全部 8 张卡，
因此 `same_repo`、`bm25` 和 `semantic` 应顺序运行，不要在同一个 8 卡节点上
同时启动三条 `NPROC_PER_NODE=8` 命令。

### 12.2 训练 DataSculpt

DataSculpt 也不依赖 edge。它在第 5 步已经把 documents 变成了可训练窗口，训练时
只读取这些 packed JSONL：

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=packing_strategies/outputs/repo_main/train_8192_datasculpt_original/datasculpt_original_8192.jsonl \
VALIDATION_FILE=packing_strategies/outputs/repo_main/validation_8192_datasculpt_original/datasculpt_original_8192.jsonl \
OUTPUT_DIR=training_server/outputs/qwen7b_8k_datasculpt_original_100m_seed42 \
RUN_NAME="$(date +%F)_qwen7b_8k_datasculpt_original_100m_seed42" \
TARGET_ACTIVE_TOKENS=100000000 \
SEED=42 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

### 12.3 训练 dependency-aware 方法

dependency-aware 只在“生成窗口”时需要 edge。第 10 步完成后，edge 信息已经体现在
packed JSONL 的文档选择和顺序中。训练阶段仍然只读 packed JSONL：

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=packing_strategies/outputs/repo_main/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
VALIDATION_FILE=packing_strategies/outputs/repo_main/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
OUTPUT_DIR=training_server/outputs/qwen7b_8k_hard_gate_soft_fill_100m_seed42 \
RUN_NAME="$(date +%F)_qwen7b_8k_hard_gate_soft_fill_100m_seed42" \
TARGET_ACTIVE_TOKENS=100000000 \
SEED=42 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

`run_7b_8k_qlora.sh` 只负责把一次训练的环境变量转换为 `torchrun`
参数；真正读取 packed JSONL、加载 Qwen、构建 QLoRA 并执行训练的是
`training_server/scripts/train_causal_lm_qlora.py`。两个脚本都不会在训练时重新构图或 packing。

每次运行会在 `OUTPUT_DIR` 生成 `training_budget.json`，其中记录：

```text
target_active_tokens
automatically resolved max_steps
estimated_total_active_tokens
actual_active_tokens
actual_budget_delta_ratio
budget_match
train/validation SHA-256
```

训练结束后必须检查：

```bash
cat training_server/outputs/qwen7b_8k_hard_gate_soft_fill_100m_seed42/training_budget.json
```

`budget_match=true` 表示实际 active tokens 与 100M 目标的偏差没有超过 0.5%。
不同方法的正式结果只能在这个检查通过后比较。

## 13. 构建并计算 context gain

```bash
mkdir -p evaluation/outputs/repo_main

python evaluation/scripts/build_dependency_validation.py \
  --documents dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl \
  --edges dependency_graph/generated_graphs/repo_main/splits/validation_edges.jsonl \
  --output evaluation/outputs/repo_main/dependency_validation.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B

python evaluation/scripts/build_context_gain_controls.py \
  --documents dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl \
  --edges dependency_graph/generated_graphs/repo_main/splits/validation_edges.jsonl \
  --output evaluation/outputs/repo_main/context_gain_controls.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --max-examples-per-control 200

python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --adapter training_server/outputs/qwen7b_8k_hard_gate_soft_fill_100m_seed42/final_adapter \
  --input evaluation/outputs/repo_main/dependency_validation.jsonl \
  --output evaluation/outputs/qwen7b_8k_hard_gate_soft_fill_100m_seed42_context_gain.jsonl \
  --bf16
```

## 最后检查

- baseline packing 不需要 edges；
- dependency-aware packing 必须使用对应 split 的 merged edges；
- 训练只读取 packed JSONL；
- train、validation、test 不能共享 repo；
- packing 和训练必须使用同一个 tokenizer；
- 正式比较必须对齐 active training tokens；
- 生成数据、packed JSONL、日志和 checkpoint 不提交 Git。
