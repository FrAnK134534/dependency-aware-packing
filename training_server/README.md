# 服务器训练模块

本目录只负责模型训练，不负责下载仓库、构建 dependency graph 或生成
packing 窗口。完整流程按步骤写在 `server_step_by_step.md` 中，不提供一键
执行全部实验的脚本。

## 当前文件

```text
server_step_by_step.md              服务器全流程分步操作说明
training_control_checklist.md       正式对比实验的控制变量清单
scripts/run_7b_8k_qlora.sh          单次 8 卡 QLoRA 启动器
scripts/train_causal_lm_qlora.py    QLoRA 训练实现
outputs/                            adapter、checkpoint 和日志，默认不提交 Git
```

两个训练脚本都只负责“训练一个已经准备好的 packed JSONL”这一件事：

- `run_7b_8k_qlora.sh` 读取环境变量，并调用 `torchrun` 启动 8 个进程；
- `train_causal_lm_qlora.py` 加载模型、读取 packed JSONL、执行 QLoRA 并保存 adapter。

它们不是一键全流程脚本，因此需要保留。历史上的数据集构建、cap
sensitivity、packing freeze 等整合脚本已经移出当前目录，保存在
`archive/legacy_scripts/` 中，仅供参考。

## 训练输入

训练只读取 packed JSONL，不直接读取 dependency edges：

```text
TRAIN_FILE=packing_strategies/outputs/<dataset>/<train_output>/<method>_8192.jsonl
VALIDATION_FILE=packing_strategies/outputs/<dataset>/<validation_output>/<method>_8192.jsonl
```

普通 baseline 的窗口直接从 split documents 构建；dependency-aware 方法的
窗口由 split documents 和对应 edges 共同构建。两者生成 packed JSONL 后，
使用完全相同的训练脚本。

因此不需要等待 dependency graph 全部完成：`same_repo`、`bm25`、`semantic`
和 `datasculpt_original` 的 train/validation 窗口准备好后即可先训练。edges
完成后再生成并训练 dependency-aware 方法。不同方法不要求同时启动，只要求
最终训练控制变量和 active-token budget 一致。

DataSculpt 的窗口生成会使用 BGE-M3 和 GPU，不能和占用同一组 8 卡的 QLoRA
同时运行；应先生成 DataSculpt 窗口，再启动对应训练。

## 最小训练命令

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

默认为正式 100M active-token 配置：完整读取 train/validation packed
JSONL，根据实际 tokenized 长度自动换算每种方法的 `max_steps`，并在
`OUTPUT_DIR/training_budget.json` 中记录实际 active tokens。如果只做 smoke，
必须显式设置 `MAX_STEPS`、`MAX_TRAIN_SAMPLES` 和 `MAX_VALIDATION_SAMPLES`。
