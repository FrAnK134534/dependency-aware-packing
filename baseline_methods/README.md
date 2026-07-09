# Baseline Methods

这个模块放外部 baseline 适配器。

## 当前 baseline

```text
DataSculpt
```

## 输入

```text
Document JSONL
dependency edge JSONL
max context length
```

## 输出

```text
datasculpt_original_*.jsonl
datasculpt_original_summary.csv
```

## 主要脚本

```text
scripts/run_datasculpt_original.sh
scripts/run_datasculpt_local.py
scripts/export_datasculpt_input.py
scripts/import_datasculpt_output.py
```

默认使用 local backend。若服务器具备原版 DataSculpt 环境，可以设置：

```bash
DATASCULPT_BACKEND=upstream
```
