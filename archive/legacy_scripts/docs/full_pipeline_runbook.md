# 单节点 8 卡服务器全链路运行手册

本文档给出从服务器环境准备、cap=500 仓库数据集构建、dependency graph 构建、
target-tokenizer packing、8 卡 QLoRA 到训练后 context-gain 评测的完整执行流程。

日常执行优先使用精简版 `training_server/core_pipeline_runbook.md`。本文档主要用于
查阅完整参数、验收条件和故障处理。

默认实验设置为：

```text
dataset: repo_main_v2_large
repo manifest: python200_repos.tsv
maximum documents per repo: 500
model: Qwen/Qwen2.5-Coder-7B
context length: 8192
training: single-node 8-GPU QLoRA
main method: dependency_aware_hard_gate_soft_fill
```

## 1. 运行边界

这条链路分成三个层次：

```text
基础设施 smoke
  验证环境、模型、8 卡通信和训练代码能运行。

方法 smoke
  用少量 validation/train 数据验证构图、packing 和主方法训练输入。

正式论文实验
  冻结代码、数据、tokenizer、token budget 和评测协议后运行完整矩阵。
```

当前 relation 设计仍有一个正式训练前的 P0 检查项：同一 repo 文档可能同时命中
`same_repo` 和 `same_collection`，使 proximity 重复加分。正式论文训练前，应确认
`project_docs/method_improvement_roadmap.md` 中的 proximity 修正已经实现，并重新生成
soft edges 与 packed JSONL。该问题不妨碍环境和训练代码 smoke，但未修正的 soft graph
不应作为最终论文冻结版本。

## 2. 全链路总览

```text
python200_repos.tsv
  -> clone_repo_manifest.py
  -> raw repository checkouts
  -> build_repo_corpus.py
  -> documents.jsonl
  -> build_dependency_edges.py
  -> hard dependency_edges.jsonl
  -> split_by_repo.py
  -> train / validation / test
  -> build_soft_dependency_edges.py
  -> split-level soft edges
  -> merge_dependency_edges.py
  -> split-level hard_soft edges
  -> run_packing_matrix.py
  -> target-tokenizer packed JSONL + summary.csv
  -> train_causal_lm_qlora.py
  -> LoRA adapter + Trainer logs
  -> score_dependency_validation.py
  -> context-gain results
```

数据构建和 packing 主要使用 CPU、内存与磁盘。8 张 GPU 主要在 QLoRA 训练和
模型评测阶段使用，因此构建数据时 GPU 空闲是正常现象。

## 3. 服务器前准备

需要提前确认：

```text
服务器登录方式和项目目录
单节点可见 8 张 GPU
GPU 之间存在 NVLink
可用磁盘空间不少于 30-50 GB
服务器能访问 GitHub 和 Hugging Face，或已经准备离线模型缓存
CUDA 对应的 PyTorch 安装方式
```

Git 只同步代码、配置和文档。以下目录默认被 `.gitignore` 排除：

```text
data_pipeline/raw/
data_pipeline/processed/
artifacts/
```

如果选择在服务器重新构建 cap=500 数据，只需同步代码。如果希望复用本地数据，必须
通过 `rsync` 或 `scp` 另外上传这些目录。

## 4. 获取代码并记录版本

首次使用：

```bash
git clone https://github.com/FrAnK134534/dependency-aware-packing.git
cd dependency-aware-packing
```

已有 checkout：

```bash
cd /path/to/dependency-aware-packing
git pull --ff-only
```

确认工作区和提交：

```bash
git status --short
git rev-parse HEAD
```

正式 run 必须使用已提交代码。不要在不同方法之间修改未记录的本地代码。

## 5. 建立 Python 环境

建议使用 Python 3.10 或 3.11：

```bash
conda create -n dapacking python=3.10 -y
conda activate dapacking
```

首先根据服务器 CUDA/驱动安装匹配的 PyTorch。不要直接照搬其他服务器的 PyTorch
安装命令。PyTorch 可用后安装项目和训练依赖：

```bash
python -m pip install -e ".[dev,tokenizer,collectors]"
python -m pip install accelerate peft bitsandbytes datasets
```

`flash-attn` 是可选优化，只有在 CUDA、PyTorch 和编译环境兼容时再安装。当前训练
链路不要求必须安装它。

检查环境：

```bash
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda)"
python -c "import torch; print('gpu_count=', torch.cuda.device_count())"
python -c "import transformers, accelerate, peft, bitsandbytes, yaml; print('imports ok')"
```

预期 `gpu_count=8`。

## 6. 检查 GPU、NVLink 和磁盘

```bash
nvidia-smi
nvidia-smi topo -m
df -h
free -h
```

`nvidia-smi topo -m` 应显示 GPU 间的 NVLink/NVSwitch 连接。当前训练使用
`torchrun + Hugging Face Trainer + DDP`，NCCL 会负责 GPU 间梯度同步。

## 7. 使用 tmux 和日志目录

数据构建与训练都应在 `tmux` 中运行：

```bash
tmux new -s dapacking
mkdir -p artifacts/server/logs
mkdir -p artifacts/server/outputs/training
mkdir -p artifacts/server/outputs/evaluation
set -o pipefail
```

退出但保持任务运行：按 `Ctrl+B`，再按 `D`。重新进入：

```bash
tmux attach -t dapacking
```

## 8. 验证 repo manifest

正式 manifest 是：

```text
data_pipeline/configs/datasets/python200_repos.tsv
```

执行：

```bash
python data_pipeline/scripts/validate_repo_manifest.py \
  --input data_pipeline/configs/datasets/python200_repos.tsv
```

当前 manifest 目标约为 191 个真实 Python repo。`MAX_DOCS_PER_REPO=500` 表示每个
repo 最多保留 500 个 Document，不表示下载 500 个 repo。

## 9. 构建 repo_main_v2_large（cap=500）

建议把 repo checkout 放在空间较大的磁盘。以下命令使用仓库默认 artifacts 目录：

```bash
MAX_DOCS_PER_REPO=500 \
DEPTH=1 \
REPO_DIR=artifacts/server/raw_repos/repos \
LOCAL_MANIFEST=data_pipeline/raw/python200_repos_local_manifest.txt \
bash data_pipeline/scripts/build_repo_main_v2_large.sh \
  data_pipeline/configs/datasets/python200_repos.tsv \
  data_pipeline/processed/repo_main_v2_large \
  2>&1 | tee artifacts/server/logs/build_repo_main_v2_cap500.log
```

脚本完成：

```text
manifest validation
repository clone
Document JSONL construction
hard dependency extraction
repo-grouped split
dataset card
dataset quality report
```

如果任意 repo 克隆失败，`clone_repo_manifest.py` 会列出失败项并返回非零状态。已成功
克隆的 repo 会保留；修复网络或 manifest 后重新运行即可。

主要输出：

```text
data_pipeline/processed/repo_main_v2_large/documents.jsonl
data_pipeline/processed/repo_main_v2_large/dependency_edges.jsonl
data_pipeline/processed/repo_main_v2_large/splits/train_docs.jsonl
data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl
data_pipeline/processed/repo_main_v2_large/splits/test_docs.jsonl
data_pipeline/processed/repo_main_v2_large/DATASET_CARD.md
data_pipeline/processed/repo_main_v2_large/DATASET_QUALITY.md
```

## 10. 验证 cap、split 和数据分布

```bash
wc -l data_pipeline/processed/repo_main_v2_large/documents.jsonl
wc -l data_pipeline/processed/repo_main_v2_large/splits/train_docs.jsonl
wc -l data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl
wc -l data_pipeline/processed/repo_main_v2_large/splits/test_docs.jsonl
cat data_pipeline/processed/repo_main_v2_large/DATASET_QUALITY.md
```

检查每个 repo 文档数量：

```bash
python -c "import json,collections; c=collections.Counter(json.loads(x)['metadata']['repo'] for x in open('data_pipeline/processed/repo_main_v2_large/documents.jsonl')); print('repos=',len(c),'max_docs=',max(c.values()),'top=',c.most_common(10))"
```

验收条件：

```text
repo 数量与可用 manifest 基本一致
max_docs <= 500
train / validation / test 都非空
split_group_overlap: none
source/test/docs/config/readme 不只包含单一类型
```

当前 license metadata 可能仍出现 `unknown`。正式发布数据集前应补充 provenance/license；
这不阻止内部训练 smoke，但必须写入论文局限性和 dataset card。

## 11. 构建全局 soft 与 hard-soft graph（质量检查）

这一步生成全数据图，用于 relation 分布和 evidence metadata 检查：

```bash
python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents data_pipeline/processed/repo_main_v2_large/documents.jsonl \
  --config dependency_graph/configs/relations/soft_rule_default.yaml \
  --output data_pipeline/processed/repo_main_v2_large/soft_edges.jsonl

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges data_pipeline/processed/repo_main_v2_large/dependency_edges.jsonl \
  --soft-edges data_pipeline/processed/repo_main_v2_large/soft_edges.jsonl \
  --output data_pipeline/processed/repo_main_v2_large/hard_soft_edges.jsonl

python data_pipeline/scripts/report_dataset_quality.py \
  --documents data_pipeline/processed/repo_main_v2_large/documents.jsonl \
  --edges data_pipeline/processed/repo_main_v2_large/hard_soft_edges.jsonl \
  --split-dir data_pipeline/processed/repo_main_v2_large/splits \
  --output data_pipeline/processed/repo_main_v2_large/DATASET_QUALITY_HARD_SOFT.md
```

不要把根目录的 `hard_soft_edges.jsonl` 重新传给 `split_by_repo.py` 覆盖现有
`train_edges.jsonl`。`run_hard_soft_freeze.sh` 会基于各 split 的 hard edges 独立生成
split-level soft 与 hard-soft edges。

## 12. 检查目标 tokenizer

```bash
python -c "from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-Coder-7B'); print(type(t).__name__, t.vocab_size)"
```

服务器无法联网时，将 `MODEL` 和 tokenizer 参数改为本地模型目录，并在后续命令设置：

```bash
LOCAL_FILES_ONLY=1
```

正式 packed JSONL 必须用目标 tokenizer 生成，不能使用 `simple` tokenizer 结果训练。

## 13. 先运行 validation packing smoke

先用关键方法验证完整路径：

```bash
PACK_SPLITS=validation \
METHODS=same_repo,bm25,semantic,dependency_aware_high_precision_hard_only,dependency_aware_soft_rule_only,dependency_aware_hard_gate_soft_fill \
bash training_server/scripts/run_hard_soft_freeze.sh \
  data_pipeline/processed/repo_main_v2_large \
  8192 \
  Qwen/Qwen2.5-Coder-7B \
  2>&1 | tee artifacts/server/logs/packing_v2_validation_smoke.log
```

输出：

```text
data_pipeline/processed/repo_main_v2_large/splits/validation_soft_edges.jsonl
data_pipeline/processed/repo_main_v2_large/splits/validation_hard_soft_edges.jsonl
data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/*.jsonl
data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/summary.csv
```

## 14. 运行正式 packing matrix

建议冻结的构建期矩阵：

```text
random
length_aware
same_repo
bm25
semantic
datasculpt_lite
datasculpt_original
dependency_aware_high_precision_hard_only
dependency_aware_soft_rule_only
dependency_aware_soft_structure_only
dependency_aware_hard_gate_semantic_fill
dependency_aware_hard_gate_soft_fill
dependency_aware_hard_gate_soft_fill_no_redundancy
dependency_aware_selective_hard_gate_soft_fill
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

```bash
export PACKING_METHODS=random,length_aware,same_repo,bm25,semantic,datasculpt_lite,datasculpt_original,dependency_aware_high_precision_hard_only,dependency_aware_soft_rule_only,dependency_aware_soft_structure_only,dependency_aware_hard_gate_semantic_fill,dependency_aware_hard_gate_soft_fill,dependency_aware_hard_gate_soft_fill_no_redundancy,dependency_aware_selective_hard_gate_soft_fill,dependency_aware_hard_plus_soft_same_docs_random_order,dependency_aware_hard_plus_soft_same_docs_reverse_order
```

生成 train：

```bash
PACK_SPLITS=train \
METHODS="$PACKING_METHODS" \
bash training_server/scripts/run_hard_soft_freeze.sh \
  data_pipeline/processed/repo_main_v2_large \
  8192 \
  Qwen/Qwen2.5-Coder-7B \
  2>&1 | tee artifacts/server/logs/packing_v2_train_qwen.log
```

再生成或覆盖 validation smoke：

```bash
PACK_SPLITS=validation \
METHODS="$PACKING_METHODS" \
bash training_server/scripts/run_hard_soft_freeze.sh \
  data_pipeline/processed/repo_main_v2_large \
  8192 \
  Qwen/Qwen2.5-Coder-7B \
  2>&1 | tee artifacts/server/logs/packing_v2_validation_qwen.log
```

DataSculpt 有两个 backend：

```text
DATASCULPT_BACKEND=local     项目内可复现 adapter
DATASCULPT_BACKEND=upstream  严格调用上游 pipeline，依赖更多
```

正式报告必须记录使用了哪个 backend。`local` 结果不能表述为“严格复现全部上游运行路径”。

## 15. 检查 packing 结果和公平性

```bash
cat data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/summary.csv
cat data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/summary.csv
```

```bash
python evaluation/scripts/check_packing_fairness.py \
  --summary data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/summary.csv \
  --method dependency_aware_hard_gate_soft_fill \
  --baselines same_repo,bm25,semantic,datasculpt_original \
  --output data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/fairness_check.csv

python evaluation/scripts/check_packing_fairness.py \
  --summary data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/summary.csv \
  --method dependency_aware_hard_gate_soft_fill \
  --baselines same_repo,bm25,semantic,datasculpt_original \
  --output data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/fairness_check.csv
```

重点检查：

```text
没有样本超过 8192 tokens
主方法 utilization 没有明显低于强 baseline
dependency order 高于 same-docs random/reverse order
redundancy 没有异常升高
hard/soft coverage 的提升不是单纯由更多 token 造成
```

## 16. 构建训练后评测输入

hard dependency validation：

```bash
mkdir -p data_pipeline/processed/repo_main_v2_large/eval

python evaluation/scripts/build_dependency_validation.py \
  --documents data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v2_large/splits/validation_edges.jsonl \
  --output data_pipeline/processed/repo_main_v2_large/eval/hard_dependency_validation.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B
```

soft dependency validation 使用只包含 soft candidates 的边文件，并显式允许 soft/weak 类别：

```bash
python evaluation/scripts/build_dependency_validation.py \
  --documents data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v2_large/splits/validation_soft_edges.jsonl \
  --output data_pipeline/processed/repo_main_v2_large/eval/soft_dependency_validation.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --include-weak
```

负控：

先检查 validation 文档规模：

```bash
wc -l data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl
```

当前 `build_context_gain_controls.py` 会显式构造文档对，时间和内存复杂度约为
`O(N^2)`。如果 cap=500 后 validation 明显超过约 2,000 个文档，不要直接执行下面的
全量命令；应先把 control sampler 改成流式/拒绝采样，或冻结一个按 repo 分层抽取的
确定性 validation 子集。抽取 seed、文档列表和 hash 必须对所有模型保持一致。

小规模 validation 或 sampler 优化完成后执行：

```bash
python evaluation/scripts/build_context_gain_controls.py \
  --documents data_pipeline/processed/repo_main_v2_large/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v2_large/splits/validation_hard_soft_edges.jsonl \
  --output data_pipeline/processed/repo_main_v2_large/eval/context_gain_controls.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --max-examples-per-control 200
```

```bash
wc -l data_pipeline/processed/repo_main_v2_large/eval/*.jsonl
```

## 17. 8 卡 QLoRA 极小 smoke

`run_7b_8k_qlora.sh` 当前通过环境变量接收参数。两个 YAML 配置是参考模板，修改 YAML
不会自动影响 shell 脚本。

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
VALIDATION_FILE=data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
OUTPUT_DIR=artifacts/server/outputs/training/qwen7b_v2_cap500_hard_soft_smoke10 \
RUN_NAME=qwen7b_v2_cap500_hard_soft_smoke10 \
MAX_TRAIN_SAMPLES=200 \
MAX_VALIDATION_SAMPLES=50 \
MAX_STEPS=10 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh \
  2>&1 | tee artifacts/server/logs/qwen7b_v2_cap500_hard_soft_smoke10.log
```

另开一个终端：

```bash
watch -n 1 nvidia-smi
```

成功条件：

```text
8 张 GPU 都有训练进程
没有 CUDA OOM、NCCL error 或 bitsandbytes CUDA error
loss 为有限值，不是 NaN/Inf
训练正常结束
输出目录存在 final_adapter/
```

## 18. 扩大到 100-step smoke

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
VALIDATION_FILE=data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
OUTPUT_DIR=artifacts/server/outputs/training/qwen7b_v2_cap500_hard_soft_smoke100 \
RUN_NAME=qwen7b_v2_cap500_hard_soft_smoke100 \
MAX_TRAIN_SAMPLES=1000 \
MAX_VALIDATION_SAMPLES=100 \
MAX_STEPS=100 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh \
  2>&1 | tee artifacts/server/logs/qwen7b_v2_cap500_hard_soft_smoke100.log
```

如果 validation 少于 100 个窗口，将 `MAX_VALIDATION_SAMPLES` 改为实际行数。

## 19. 冻结正式训练变量

正式比较中只能改变 packed JSONL。以下内容全部固定：

```text
base model and revision
tokenizer
context length
QLoRA quantization
LoRA rank/alpha/dropout/target modules
optimizer and learning rate
gradient accumulation
random seed
validation interval
checkpoint selection rule
active training-token budget
evaluation records and decoding protocol
```

当前默认有效 batch size：

```text
1 sequence/GPU x 8 GPUs x 16 accumulation = 128 sequences/update
```

不同 packing 方法的平均 active tokens/window 不完全相同。正式实验不能只固定
`MAX_STEPS`；应根据 `summary.csv` 的 `total_tokens`、`samples` 和 `avg_tokens` 冻结
每种方法实际看到的 active token budget。

另一个容易遗漏的默认值是：`run_7b_8k_qlora.sh` 默认只读取 512 个训练样本。
正式训练必须显式设置 `MAX_TRAIN_SAMPLES` 和 `MAX_VALIDATION_SAMPLES`。

## 20. 正式训练命令模板

```bash
export METHOD=dependency_aware_hard_gate_soft_fill
export TRAIN_FILE=data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/${METHOD}_8192.jsonl
export VALIDATION_FILE=data_pipeline/processed/repo_main_v2_large/packed/validation_8192_hard_soft/${METHOD}_8192.jsonl
export TRAIN_COUNT=$(wc -l < "$TRAIN_FILE")
export VALIDATION_COUNT=$(wc -l < "$VALIDATION_FILE")
echo "$METHOD train=$TRAIN_COUNT validation=$VALIDATION_COUNT"
```

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE="$TRAIN_FILE" \
VALIDATION_FILE="$VALIDATION_FILE" \
OUTPUT_DIR=artifacts/server/outputs/training/qwen7b_v2_cap500_${METHOD}_seed42 \
RUN_NAME=qwen7b_v2_cap500_${METHOD}_seed42 \
MAX_TRAIN_SAMPLES="$TRAIN_COUNT" \
MAX_VALIDATION_SAMPLES="$VALIDATION_COUNT" \
MAX_STEPS=<冻结后的步数> \
NPROC_PER_NODE=8 \
LEARNING_RATE=0.0002 \
MICRO_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=16 \
LORA_R=16 \
LORA_ALPHA=32 \
LORA_DROPOUT=0.05 \
bash training_server/scripts/run_7b_8k_qlora.sh \
  2>&1 | tee artifacts/server/logs/qwen7b_v2_cap500_${METHOD}_seed42.log
```

不要同时启动多个 8 卡训练。每个方法使用独立 `OUTPUT_DIR` 和日志文件。至少先完成：

```text
same_repo or bm25
datasculpt_original
dependency_aware_high_precision_hard_only
dependency_aware_hard_gate_soft_fill
same-docs random-order ablation
same-docs reverse-order ablation
```

计算资源不足时，先单 seed 跑主矩阵，再对表现最重要的 2-3 个方法补第二个 seed。

## 21. 保存 run metadata

```bash
RUN_DIR=artifacts/server/outputs/training/qwen7b_v2_cap500_${METHOD}_seed42
mkdir -p "$RUN_DIR"
git rev-parse HEAD > "$RUN_DIR/git_commit.txt"
python -m pip freeze > "$RUN_DIR/pip_freeze.txt"
nvidia-smi > "$RUN_DIR/nvidia_smi.txt"
nvidia-smi topo -m > "$RUN_DIR/nvidia_topology.txt"
sha256sum "$TRAIN_FILE" "$VALIDATION_FILE" > "$RUN_DIR/data_sha256.txt"
cp data_pipeline/processed/repo_main_v2_large/packed/train_8192_hard_soft/summary.csv "$RUN_DIR/train_packing_summary.csv"
```

还应记录 model revision、packing method、seed、active token budget、训练时间、峰值显存、
throughput 和最终 eval loss。

## 22. 训练后 context-gain 评测

先评测未适配 base model：

```bash
python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --input data_pipeline/processed/repo_main_v2_large/eval/hard_dependency_validation.jsonl \
  --output artifacts/server/outputs/evaluation/qwen7b_base_hard_context_gain.jsonl \
  --max-seq-length 8192 \
  --bf16
```

再评测 adapter：

```bash
python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --adapter artifacts/server/outputs/training/qwen7b_v2_cap500_${METHOD}_seed42/final_adapter \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --input data_pipeline/processed/repo_main_v2_large/eval/hard_dependency_validation.jsonl \
  --output artifacts/server/outputs/evaluation/qwen7b_v2_cap500_${METHOD}_hard_context_gain.jsonl \
  --max-seq-length 8192 \
  --bf16
```

使用相同命令分别替换输入，评测：

```text
soft_dependency_validation.jsonl
context_gain_controls.jsonl
```

需要比较 hard/soft dependency mean context gain、两类 control、positive gain rate，以及
base model 与每个 adapter 的差异。

RepoBench、CrossCodeEval 或其他 repo-level downstream benchmark 当前不在该仓库中自动
执行。正式论文仍需接入至少一个真实跨文件任务，不能只依赖离线 packing 指标和
context gain。

## 23. 常见错误处理

### 23.1 CUDA out of memory

优先确认：

```text
LOAD_IN_4BIT=1
BF16=1
GRADIENT_CHECKPOINTING=1
MICRO_BATCH_SIZE=1
没有其他进程占用 GPU
```

保持所有方法使用相同修正后的配置，不要只为某个方法降低 context length。

### 23.2 NCCL error 或进程卡住

```bash
nvidia-smi
ps -ef | grep torchrun
```

使用 `NCCL_DEBUG=INFO` 重跑 smoke，检查 8 张卡、残留进程和 master port。

### 23.3 bitsandbytes CUDA error

检查 PyTorch、CUDA runtime、驱动和 bitsandbytes 版本是否匹配。修复环境后统一重跑。

### 23.4 Hugging Face 无法下载

提前上传模型缓存，使用本地模型路径，并设置：

```text
LOCAL_FILES_ONLY=1
MODEL=/path/to/Qwen2.5-Coder-7B
TOKENIZER=/path/to/Qwen2.5-Coder-7B
```

### 23.5 GitHub repo 克隆失败

检查 `build_repo_main_v2_cap500.log`。修复 manifest 或网络后重新运行；脚本会复用已经
存在的 checkout。

### 23.6 磁盘不足

```bash
du -sh artifacts/server/raw_repos/repos
du -sh data_pipeline/processed/repo_main_v2_large
du -sh data_pipeline/processed/repo_main_v2_large/packed/*
du -sh artifacts/server/outputs/training/*
```

## 24. 最终验收清单

开始正式训练前：

```text
[ ] proximity 重复加分问题已决定并记录；正式 run 使用修正版 graph
[ ] git commit 已冻结
[ ] repo_main_v2_large 使用 cap=500 构建
[ ] split_group_overlap 为 none
[ ] target tokenizer 为 Qwen/Qwen2.5-Coder-7B
[ ] train/validation packing summary 和 fairness check 已生成
[ ] hard/soft dependency validation 和 controls 已冻结
[ ] 大规模 context-gain control sampler 不再进行不可控的 O(N^2) 物化
[ ] 10-step 与 100-step smoke 都成功
[ ] 所有方法使用相同 base model、QLoRA 配置和评测输入
[ ] active token budget 已冻结
[ ] 每个 run 都有独立输出目录、日志、commit 和数据 hash
```

训练完成后：

```text
[ ] final_adapter 存在
[ ] Trainer validation loss 已保存
[ ] hard/soft/control context gain 已运行
[ ] baseline 和主方法结果使用同一统计口径
[ ] GPU memory、throughput 和训练时间已记录
[ ] 至少计划或完成一个 repo-level downstream benchmark
```

## 25. 最短执行顺序

```text
1. clone/pull 代码并创建 conda 环境
2. 检查 8 GPU、NVLink、磁盘和模型访问
3. cap=500 构建 repo_main_v2_large
4. 检查 DATASET_QUALITY 和 split
5. 构建 validation target-tokenizer packing smoke
6. 构建正式 train/validation packing matrix
7. 生成 fairness、hard/soft validation 和 controls
8. 跑 10-step 主方法 QLoRA smoke
9. 跑 100-step smoke
10. 冻结 token budget 和训练矩阵
11. 逐个训练 baseline、主方法和顺序消融
12. 对 base model 和每个 adapter 跑 context gain
13. 接入 repo-level downstream benchmark
14. 汇总性能、效率、显存和吞吐结果
```
