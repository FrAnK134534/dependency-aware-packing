# 训练控制变量清单

这份清单用于正式 LoRA/QLoRA 对比实验。核心原则是：除 packing 方法外，
模型、数据划分、训练 token 数和评测方式都保持一致。

## 1. 数据集与 Packing

每次实验记录：

```text
git_commit:
repo_source_file:
repository_commit_lock:
dataset_dir:
documents_sha256:
split_groups_sha256:
packing_method:
packed_train_file:
packed_validation_file:
max_context_tokens:
max_docs_per_repo: 1000
tokenizer:
train_documents:
validation_documents:
test_documents:
train_edges:                 # 无图 baseline 可留空
validation_edges:            # 无图 baseline 可留空
dependency_validation_path:
```

训练前检查：

- 每个方法都有 train 和 validation packed JSONL；
- 没有窗口超过 `max_context_tokens`；
- packing 使用目标模型 tokenizer，而不是 `simple`；
- 所有方法使用相同 repo split；
- 所有方法最终看到相同数量的 active training tokens；
- `DATASET_CARD.md` 记录 repo 来源、cap、split 和 commit 状态；
- dependency-aware 方法已经生成对应 split 的 hard、soft、merged edges；
- 无图 baseline 不需要等待 edges；
- context-gain validation 只使用 validation repo 构建。

建议主实验方法：

```text
random
same_repo
semantic
datasculpt_original
dependency_aware_hard_gate_semantic_fill
dependency_aware_hard_gate_soft_fill
dependency_aware_selective_hard_gate_soft_fill
```

DataSculpt 使用论文 Algorithms 1、2 的受控单节点实现，从 split documents
生成窗口，不读取 edges。正式运行必须核对固定参考 commit、`BAAI/bge-m3`、
`faiss_hnsw`、`paper_additive`、`controlled_single_node`，并保存
`run_report.json`。

## 2. 模型与 Tokenizer

记录：

```text
base_model_name_or_path:
model_revision_or_commit:
tokenizer_name_or_path:
context_length: 8192 or 16384
precision:
gradient_checkpointing:
```

必须固定：

- 相同基础模型和 revision；
- 相同 tokenizer；
- 相同 special token 和 padding 方式；
- 同一比较块使用相同 context length；8K 与 16K 分开汇总；
- 相同精度与量化方式。

## 3. LoRA / QLoRA

记录：

```text
training_type: qlora
lora_rank:
lora_alpha:
lora_dropout:
target_modules:
quantization:
bnb_4bit_compute_dtype:
```

所有 packing 方法使用完全相同的 LoRA/QLoRA 配置，不针对某个方法单独调参。

## 4. 优化器与训练预算

记录：

```text
max_steps:
active_tokens_per_method:
learning_rate:
lr_scheduler:
warmup_ratio_or_steps:
optimizer:
weight_decay:
global_batch_size:
micro_batch_size_per_gpu:
gradient_accumulation_steps:
seed:
```

控制要求：

- 使用相同 active-token budget，而不仅是相同 step；
- 同一 context length 内使用相同 global sequence batch；
- 8K/16K 跨长度比较时尽量对齐 maximum tokens/update，并记录实际 active tokens/update；
- 使用相同 optimizer、学习率和 scheduler；
- 使用相同验证、保存和日志间隔；
- 主实验固定 seed，top 方法再增加第二个 seed。

当前 `run_7b_8k_qlora.sh` 默认值是正式配置：

```text
TARGET_ACTIVE_TOKENS=1000000000
MAX_STEPS=空
MAX_TRAIN_SAMPLES=空
MAX_VALIDATION_SAMPLES=空
MICRO_BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=4
SEED=42
```

中断恢复时必须复用同一个 `OUTPUT_DIR` 并设置
`RESUME_FROM_CHECKPOINT=auto`（或具体 checkpoint 路径）。续训时不得改变
token budget、数据文件、world size、micro batch、梯度累积、模型或 seed。

训练器会对完整 packed JSONL 做预 tokenization，根据每种 packing 的平均
active tokens/window 自动换算 `max_steps`。每个运行目录的
`training_budget.json` 会记录目标值、估算值、实际值和偏差。正式比较前确认
`budget_match=true`，默认允许的离散 optimizer-step 偏差为 0.5%。

smoke run 需要显式传入：

```text
MAX_STEPS=20
MAX_TRAIN_SAMPLES=200
MAX_VALIDATION_SAMPLES=50
```

## 5. 8 卡硬件环境

记录：

```text
gpu_count: 8
gpu_type:
nvlink_available:
cuda_version:
driver_version:
pytorch_version:
transformers_version:
peft_version:
bitsandbytes_version:
tokens_per_second:
peak_gpu_memory:
```

检查：

- 所有对比方法在相同节点类型上运行；
- `NPROC_PER_NODE=8`；
- 记录吞吐和显存峰值；
- smoke 验证 checkpoint 保存与恢复；
- 不在正式计时区间临时下载模型。

## 6. 训练后评测

最低评测集合：

```text
validation_loss
long_context_validation_loss
dependency_sensitive_context_gain
same_group_non_edge_context_gain
random_cross_group_context_gain
cross_file_completion_exact_match
cross_file_completion_edit_similarity
cross_file_completion_identifier_f1
dependency_retrieval_exact_match
code_needle_accuracy_by_depth
```

所有模型使用相同验证记录、prompt、解码参数和 checkpoint 选择规则。

## 7. Run 命名与可复现信息

推荐命名：

```text
{date}_{model}_{context}_{packing_method}_{token_budget}_{seed}
```

示例：

```text
2026-07-20_qwen2.5coder7b_8k_hard_gate_soft_fill_1b_seed42
```

输出目录至少保存：

```text
git commit
完整命令
环境版本
packing summary 路径
训练参数
训练日志
final adapter
评测结果
```

## 8. 启动正式训练前

- 当前代码已经 commit，或完整 diff 已保存；
- repo commit lock 已记录；
- split 无 repo 重叠；
- packed JSONL 使用目标 tokenizer；
- summary 的 utilization 和 redundancy 合理；
- dependency 方法的 graph quality 已检查；
- baseline 与主方法使用相同 active-token budget；
- 8K 与 16K 分别至少完成一次 20-step 8 卡 smoke；
- 第一轮正式运行包含 baseline，而不是只运行提出的方法。
