# 服务器训练模块

本目录只负责模型训练，不负责下载仓库、构建 dependency graph 或生成
packing 窗口。完整流程按步骤写在 `server_step_by_step.md` 中，不提供一键
执行全部实验的脚本。

## 当前文件

```text
server_step_by_step.md              服务器全流程分步操作说明
training_control_checklist.md       正式对比实验的控制变量清单
configs/formal_stage_c_100m_8k.env  Stage-C 三种子 100M 固定优化配置
configs/topology_6gpu_global48.env  六卡 global-48 执行拓扑
scripts/resolve_training_topology.py 跨 4/6/8 卡解析等价梯度累积
scripts/run_7b_8k_qlora.sh          单次 4/6/8 卡、8K/16K QLoRA 启动器
scripts/train_causal_lm_qlora.py    QLoRA 训练实现
scripts/run_100m_stage_c_three_seed_queue.sh Stage-C 六卡训练接力队列
outputs/                            adapter、checkpoint 和日志，默认不提交 Git
```

两个训练脚本都只负责“训练一个已经准备好的 packed JSONL”这一件事：

- `run_7b_8k_qlora.sh` 读取环境变量，验证 global batch 可比性，并调用
  `torchrun` 启动 4、6 或 8 个进程；
- `train_causal_lm_qlora.py` 加载模型、读取 packed JSONL、执行 QLoRA 并保存 adapter。

它们不是一键全流程脚本，因此需要保留。历史上的数据集构建、cap
sensitivity、packing freeze 等整合脚本已经移出当前目录，保存在
`archive/legacy_scripts/` 中，仅供参考。

当前 Stage-C 使用 `6 x micro-batch 2 x gradient-accumulation 4 = 48`
sequences/update。启动器在 4/6/8 卡之间自动解析梯度累积并拒绝不能整除或与
显式配置冲突的拓扑；卡数变化不能改变 global sequences/update。

## 训练输入

训练只读取 packed JSONL，不直接读取 dependency edges：

```text
TRAIN_FILE=packing_strategies/outputs/<dataset>/<train_output>/<method>_<8192-or-16384>.jsonl
VALIDATION_FILE=packing_strategies/outputs/<dataset>/<validation_output>/<method>_<8192-or-16384>.jsonl
```

普通 baseline 的窗口直接从 split documents 构建；dependency-aware 方法的
窗口由 split documents 和对应 edges 共同构建。两者生成 packed JSONL 后，
使用完全相同的训练脚本。

因此不需要等待 dependency graph 全部完成：`random`、`same_repo`、`bm25`、
`semantic` 和 `datasculpt_original` 的 train/validation 窗口准备好后即可先
训练。edges 完成后再生成并训练 dependency-aware 方法。不同方法不要求同时
启动，只要求最终训练控制变量和 active-token budget 一致。

DataSculpt 的严格窗口生成会使用 BGE-M3 和 GPU，随后在 CPU 上执行
FAISS-HNSW/ISODATA；不能和占用同一组 8 卡的 QLoRA 同时运行。应先生成并验收
DataSculpt 的 `run_report.json`，再启动对应训练。

## 最小训练命令

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=packing_strategies/outputs/repo_main/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
VALIDATION_FILE=packing_strategies/outputs/repo_main/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
OUTPUT_DIR=training_server/outputs/qwen7b_8k_hard_gate_soft_fill_1b_seed42 \
RUN_NAME="$(date +%F)_qwen7b_8k_hard_gate_soft_fill_1b_seed42" \
TARGET_ACTIVE_TOKENS=1000000000 \
MAX_SEQ_LENGTH=8192 \
SEED=42 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

默认为正式 1B active-token 配置：完整读取 train/validation packed
JSONL，根据实际 tokenized 长度自动换算每种方法的 `max_steps`，并在
`OUTPUT_DIR/training_budget.json` 中记录实际 active tokens。如果只做 smoke，
必须显式设置 `MAX_STEPS`、`MAX_TRAIN_SAMPLES` 和 `MAX_VALIDATION_SAMPLES`。

训练日志会同时写入终端和 `OUTPUT_DIR/training.log`。数据读取和 tokenization
显示进度条；正式训练每隔 `LOGGING_STEPS` 输出 `step/max_steps`、完成百分比、
active tokens、tokens/s、ETA、loss 和显存峰值。机器重连后可执行
`tail -f OUTPUT_DIR/training.log` 查看后台进度。

## 断点续训

训练默认每 `SAVE_STEPS=1000` 个 optimizer steps 保存一次
`OUTPUT_DIR/checkpoint-<step>/`，并在 checkpoint 内记录
`active_token_state.json`。中断后使用完全相同的训练命令和原
`OUTPUT_DIR`，额外设置：

```bash
RESUME_FROM_CHECKPOINT=auto \
bash training_server/scripts/run_7b_8k_qlora.sh
```

`auto` 会选择数字最大的、含 `trainer_state.json` 的 checkpoint。也可以将
变量设为具体 checkpoint 目录。恢复时必须保持 packed JSONL、模型、token
budget、GPU 数量、micro batch 和梯度累积不变；脚本会拒绝续接到不同的
`max_steps`。

活动实验只接受 `MAX_SEQ_LENGTH=8192` 或 `16384`。未显式设置梯度累积时，
启动器分别使用 4 和 2，使满窗口条件下两种长度的最大 tokens/update 对齐。
16K 输入必须读取对应的 `_16384.jsonl`，并使用独立的 `qwen7b_16k_*`
输出目录。
