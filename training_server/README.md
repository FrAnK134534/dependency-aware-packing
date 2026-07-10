# Training Server

这个模块放 8 卡服务器训练相关内容。

## 输入

```text
packed train JSONL
packed validation JSONL
model / tokenizer
LoRA 或 QLoRA config
```

## 输出

```text
artifacts/server/outputs/training/*
model adapters
training logs
validation loss
```

## 主要文件

```text
server_ready_handoff.md          当前唯一服务器交付与执行入口
training_control_checklist.md    固定训练变量和运行前检查
scripts/README.md                训练脚本职责与参数说明
configs/training/*.yaml
scripts/run_7b_8k_qlora.sh
scripts/train_causal_lm_qlora.py
```

旧的 deployment plan、training handoff 和 v1 freeze protocol 已移动到
`archive/`。服务器执行时以 `server_ready_handoff.md` 为准。

## 常用命令

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=data_pipeline/processed/repo_main_v1/packed/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
VALIDATION_FILE=data_pipeline/processed/repo_main_v1/packed/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
OUTPUT_DIR=artifacts/server/outputs/training/qwen7b_8k_hard_gate_soft_fill_smoke \
bash training_server/scripts/run_7b_8k_qlora.sh
```

下一个模块是 `evaluation/`。
