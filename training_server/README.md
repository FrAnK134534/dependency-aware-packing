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
server_ready_handoff.md
server_deployment_plan.md
server_training_handoff.md
training_control_checklist.md
configs/training/*.yaml
scripts/run_7b_8k_qlora.sh
scripts/train_causal_lm_qlora.py
```

## 常用命令

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=data_pipeline/processed/repo_main_v1/packed/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
VALIDATION_FILE=data_pipeline/processed/repo_main_v1/packed/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
OUTPUT_DIR=artifacts/server/outputs/training/qwen7b_8k_hard_gate_soft_fill_smoke \
bash training_server/scripts/run_7b_8k_qlora.sh
```

下一个模块是 `evaluation/`。
