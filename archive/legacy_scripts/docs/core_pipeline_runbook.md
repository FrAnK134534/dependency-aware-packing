# 8 卡服务器核心运行流程

本文档是服务器实验的简化入口，只保留从 cap=500 数据构建到训练后评测的核心步骤。
需要排查环境、NCCL、OOM、DataSculpt upstream 或数据异常时，再查看
`training_server/full_pipeline_runbook.md`。

默认实验设置：

```text
dataset: repo_main_v2_large
repo count: about 191
max documents per repo: 500
model/tokenizer: Qwen/Qwen2.5-Coder-7B
context length: 8192
training: single-node 8-GPU QLoRA
target active tokens: 100M
```

## 1. 获取代码与建立环境

```bash
git clone https://github.com/FrAnK134534/dependency-aware-packing.git
cd dependency-aware-packing

conda create -n dapacking python=3.10 -y
conda activate dapacking
```

先根据服务器 CUDA 版本安装匹配的 PyTorch，再安装：

```bash
python -m pip install -e ".[dev,tokenizer,collectors]"
python -m pip install accelerate peft bitsandbytes datasets
```

确认环境：

```bash
nvidia-smi
nvidia-smi topo -m
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
python -c "import transformers, accelerate, peft, bitsandbytes, yaml; print('imports ok')"
git rev-parse HEAD
```

预期能看到 8 张 GPU。建议进入 `tmux`：

```bash
tmux new -s dapacking
mkdir -p artifacts/server/logs artifacts/server/outputs/training artifacts/server/outputs/evaluation
set -o pipefail
```

## 2. 正式实验前的方法门槛

正式论文训练前，应先确认 `same_repo` 与 `same_collection` 不会对同一 pair 重复增加
proximity。若该修正尚未实现，只适合验证服务器链路，不应把生成的 soft graph 作为
论文最终版本。

修正规则或 soft 配置后，必须重新执行本文件后面的构图与 packing 步骤。

## 3. 构建 cap=500 的 repo_main_v2_large

```bash
python data_pipeline/scripts/validate_repo_manifest.py \
  --input data_pipeline/configs/datasets/python200_repos.tsv

MAX_DOCS_PER_REPO=500 \
DEPTH=1 \
REPO_DIR=artifacts/server/raw_repos/repos \
LOCAL_MANIFEST=data_pipeline/raw/python200_repos_local_manifest.txt \
bash data_pipeline/scripts/build_repo_main_v2_large.sh \
  data_pipeline/configs/datasets/python200_repos.tsv \
  data_pipeline/processed/repo_main_v2_large \
  2>&1 | tee artifacts/server/logs/build_repo_main_v2_cap500.log
```

主要输出：

```text
data_pipeline/processed/repo_main_v2_large/documents.jsonl
data_pipeline/processed/repo_main_v2_large/dependency_edges.jsonl
data_pipeline/processed/repo_main_v2_large/splits/train_docs.jsonl
data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl
data_pipeline/processed/repo_main_v2_large/splits/test_docs.jsonl
data_pipeline/processed/repo_main_v2_large/DATASET_QUALITY.md
```

检查：

```bash
wc -l data_pipeline/processed/repo_main_v2_large/documents.jsonl
wc -l data_pipeline/processed/repo_main_v2_large/splits/{train,validation,test}_docs.jsonl
cat data_pipeline/processed/repo_main_v2_large/DATASET_QUALITY.md
```

必须满足：

```text
max_docs <= 500
train/validation/test 均非空
split_group_overlap: none
```

## 4. 生成 hard-soft graph 与完整 packing matrix

先确认目标 tokenizer：

```bash
python -c "from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-Coder-7B'); print(type(t).__name__, t.vocab_size)"
```

冻结核心方法矩阵：

```bash
export PACKING_METHODS=same_repo,bm25,semantic,datasculpt_original,dependency_aware_high_precision_hard_only,dependency_aware_soft_structure_only,dependency_aware_hard_gate_semantic_fill,dependency_aware_hard_gate_soft_fill,dependency_aware_hard_plus_soft_same_docs_random_order,dependency_aware_hard_plus_soft_same_docs_reverse_order
```

使用同一数据、同一 Qwen tokenizer 构建 train 和 validation：

```bash
DATASCULPT_BACKEND=local \
DATASCULPT_GROUP_BY=group \
PACK_SPLITS="train validation" \
METHODS="$PACKING_METHODS" \
bash training_server/scripts/run_hard_soft_freeze.sh \
  data_pipeline/processed/repo_main_v2_large \
  8192 \
  Qwen/Qwen2.5-Coder-7B \
  2>&1 | tee artifacts/server/logs/packing_v2_qwen.log
```

输出：

```text
data_pipeline/processed/repo_main_v2_large/splits/train_soft_edges.jsonl
data_pipeline/processed/repo_main_v2_large/splits/train_hard_soft_edges.jsonl
data_pipeline/processed/repo_main_v2_large/splits/validation_soft_edges.jsonl
data_pipeline/processed/repo_main_v2_large/splits/validation_hard_soft_edges.jsonl
data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/*.jsonl
data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/*.jsonl
```

这里的 `datasculpt_original` 默认使用项目内的 DataSculpt-compatible local backend。
它使用相同的 train/validation docs，但不使用 dependency edges 选择文档；edges 只用于
最终统一统计。它不能表述为严格 upstream 复现。

## 5. 检查 packing 与公平性

```bash
cat data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/summary.csv
cat data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/summary.csv

python evaluation/scripts/check_packing_fairness.py \
  --summary data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/summary.csv \
  --method dependency_aware_hard_gate_soft_fill \
  --baselines same_repo,bm25,semantic,datasculpt_original \
  --output data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/fairness_check.csv
```

重点查看：

```text
avg_token_utilization
avg_redundant_pair_rate
hard/soft edge coverage
avg_hard_soft_order_dependency
same-docs random/reverse order 是否降低 order dependency
```

如果主方法 utilization 明显低于 baseline，先处理 packing 公平性，不要直接开始完整训练。

## 6. 构建 context-gain 评测输入

```bash
mkdir -p data_pipeline/processed/repo_main_v2_large/eval

python evaluation/scripts/build_dependency_validation.py \
  --documents data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v2_large/splits/validation_edges.jsonl \
  --output data_pipeline/processed/repo_main_v2_large/eval/hard_dependency_validation.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B

python evaluation/scripts/build_dependency_validation.py \
  --documents data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v2_large/splits/validation_soft_edges.jsonl \
  --output data_pipeline/processed/repo_main_v2_large/eval/soft_dependency_validation.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --include-weak
```

当前 control builder 是 `O(N^2)` pair 枚举。如果 validation 超过约 2,000 个文档，
应先改成流式采样或冻结一个按 repo 分层的确定性子集，再执行：

```bash
python evaluation/scripts/build_context_gain_controls.py \
  --documents data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v2_large/splits/validation_hard_soft_edges.jsonl \
  --output data_pipeline/processed/repo_main_v2_large/eval/context_gain_controls.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --max-examples-per-control 200
```

## 7. 冻结训练变量

所有方法固定：

```text
base model and tokenizer
context length = 8192
QLoRA/LoRA parameters
optimizer and learning rate
global batch size
seed
target active token budget
validation and evaluation records
```

默认配置：

```text
micro batch = 1/GPU
GPUs = 8
gradient accumulation = 16
global batch = 128 windows/update
target active tokens = 100,000,000
```

根据每种方法的 `avg_tokens` 计算训练步数：

```text
steps = ceil(target_active_tokens / (avg_tokens * 128))
```

不同方法可以有略微不同的 step 数，但应看到相同的 active token budget。当前 shell
脚本默认只读取 512 个训练窗口，因此正式训练必须显式传入全部窗口数。

## 8. 训练一个方法

先设置固定变量：

```bash
export MODEL=Qwen/Qwen2.5-Coder-7B
export DATASET_DIR=data_pipeline/processed/repo_main_v2_large
export TARGET_ACTIVE_TOKENS=100000000
```

以下函数会读取 `summary.csv` 中该方法的 `avg_tokens`，计算近似匹配 100M active
tokens 的训练步数：

```bash
run_method () {
  METHOD="$1"
  TRAIN_FILE="$DATASET_DIR/packed/train_8192_hard_soft/${METHOD}_8192.jsonl"
  VALIDATION_FILE="$DATASET_DIR/packed/validation_8192_hard_soft/${METHOD}_8192.jsonl"
  TRAIN_COUNT=$(wc -l < "$TRAIN_FILE")
  VALIDATION_COUNT=$(wc -l < "$VALIDATION_FILE")
  AVG_TOKENS=$(python -c "import csv; rows=list(csv.DictReader(open('$DATASET_DIR/packed/train_8192_hard_soft/summary.csv'))); print(next(float(r['avg_tokens']) for r in rows if r['method']=='$METHOD'))")
  STEPS=$(python -c "import math; print(math.ceil($TARGET_ACTIVE_TOKENS / ($AVG_TOKENS * 128)))")
  RUN_NAME="qwen7b_v2_cap500_${METHOD}_100m_seed42"

  echo "method=$METHOD train=$TRAIN_COUNT validation=$VALIDATION_COUNT avg_tokens=$AVG_TOKENS steps=$STEPS"

  MODEL="$MODEL" \
  TRAIN_FILE="$TRAIN_FILE" \
  VALIDATION_FILE="$VALIDATION_FILE" \
  OUTPUT_DIR="artifacts/server/outputs/training/$RUN_NAME" \
  RUN_NAME="$RUN_NAME" \
  MAX_TRAIN_SAMPLES="$TRAIN_COUNT" \
  MAX_VALIDATION_SAMPLES="$VALIDATION_COUNT" \
  MAX_STEPS="$STEPS" \
  NPROC_PER_NODE=8 \
  bash training_server/scripts/run_7b_8k_qlora.sh \
    2>&1 | tee "artifacts/server/logs/${RUN_NAME}.log"
}
```

先运行主方法：

```bash
run_method dependency_aware_hard_gate_soft_fill
```

运行 DataSculpt baseline：

```bash
run_method datasculpt_original
```

再按资源依次运行：

```bash
run_method bm25
run_method dependency_aware_high_precision_hard_only
run_method dependency_aware_hard_plus_soft_same_docs_random_order
run_method dependency_aware_hard_plus_soft_same_docs_reverse_order
```

不要同时启动多个 8 卡训练任务。每个方法都会输出：

```text
artifacts/server/outputs/training/<run_name>/final_adapter/
```

## 9. 训练后 context-gain 评测

设置待评测方法：

```bash
export METHOD=dependency_aware_hard_gate_soft_fill
export ADAPTER=artifacts/server/outputs/training/qwen7b_v2_cap500_${METHOD}_100m_seed42/final_adapter
```

hard dependency：

```bash
python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --adapter "$ADAPTER" \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --input data_pipeline/processed/repo_main_v2_large/eval/hard_dependency_validation.jsonl \
  --output artifacts/server/outputs/evaluation/${METHOD}_hard_context_gain.jsonl \
  --max-seq-length 8192 \
  --bf16
```

使用相同命令替换输入和输出，继续评测：

```text
soft_dependency_validation.jsonl
context_gain_controls.jsonl
```

DataSculpt 评测只需修改：

```bash
export METHOD=datasculpt_original
export ADAPTER=artifacts/server/outputs/training/qwen7b_v2_cap500_${METHOD}_100m_seed42/final_adapter
```

也可以用专用脚本直接完成 DataSculpt train/validation packing 和 QLoRA：

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
DATASCULPT_BACKEND=local \
TARGET_ACTIVE_TOKENS=100000000 \
bash training_server/scripts/run_datasculpt_original_qlora.sh \
  data_pipeline/processed/repo_main_v2_large \
  8192
```

最终比较：

```text
Trainer validation loss
hard dependency context gain
soft dependency context gain
same-group non-edge context gain
random cross-group context gain
training time and active tokens/s
```

RepoBench/CrossCodeEval 尚未在本项目中自动接入，正式论文还需要补至少一个真实跨文件
下游评测。

## 10. 需要保存的结果

```text
git commit hash
python/pip environment
GPU model and topology
dataset quality report
packing summary and fairness check
每个方法的训练日志与 final_adapter
hard/soft/control context-gain 输出
训练时间、峰值显存和 active tokens/s
```

最简执行顺序为：

```text
环境
-> cap=500 数据集
-> hard-soft graph 与 Qwen packing matrix
-> fairness 与评测集
-> 主方法/DataSculpt/关键消融训练
-> context gain
-> repo-level downstream benchmark
```
