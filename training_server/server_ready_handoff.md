# Server-Ready Handoff for Repo-Main Training

本文档是交给导师或服务器执行者的主入口。它说明当前项目在上 8 卡 NVLink 服务器前已经准备好的内容、正式训练数据在哪里、服务器上该怎么继续训练和评测，以及哪些内容仍然不能提前写成结论。

## 1. 当前状态

当前正式主实验数据集是：

```text
data_pipeline/processed/repo_main_v1/
```

下一版大规模数据集入口已经预留：

```text
data_pipeline/processed/repo_main_v2_large/
data_pipeline/processed/mixed_repo_tech_web_v2/
```

`repo_main_v2_large` 用于后续正式主实验；`mixed_repo_tech_web_v2` 用于泛化实验。两者需要在服务器或本地联网环境完成构建后，再生成 target-tokenizer packing。

本轮已经完成：

```text
repo_main_v1 train / validation split
hard dependency edges
rule-based soft dependency edges
merged hard-soft dependency edges
Qwen/Qwen2.5-Coder-7B tokenizer packing freeze
hard-soft packing matrix
dependency-sensitive validation records
same_group_non_edge / random_cross_group context-gain controls
```

本轮没有完成，也不能伪造成已完成：

```text
8 卡训练
训练后 benchmark
RepoBench / LongBench 结果
DataSculpt-original 正式 baseline
```

`mixed repo + tech/web` 暂时只作为泛化 smoke / 后续扩展，不作为本轮主训练结论。

v2 数据构建命令：

```bash
bash data_pipeline/scripts/build_repo_main_v2_large.sh

bash data_pipeline/scripts/build_mixed_repo_tech_web_v2.sh
```

## 2. 正式数据产物

### 2.1 Dependency Edges

```text
data_pipeline/processed/repo_main_v1/splits/train_soft_edges.jsonl
data_pipeline/processed/repo_main_v1/splits/train_hard_soft_edges.jsonl
data_pipeline/processed/repo_main_v1/splits/validation_soft_edges.jsonl
data_pipeline/processed/repo_main_v1/splits/validation_hard_soft_edges.jsonl
```

当前规模：

```text
train_soft_edges:              46,741
train_hard_soft_edges:        198,000
validation_soft_edges:          5,884
validation_hard_soft_edges:    13,512
```

其中：

```text
hard edges = 显式结构依赖，例如 import / test-source / docs-code / hyperlink
soft edges = 规则生成的弱依赖候选，例如 BM25、TF-IDF、共享符号、路径模块、角色先验、结构邻近
hard_soft_edges = hard 和 soft 合并后的统一 dependency graph
```

### 2.2 Packed Training Files

正式 packed 文件使用 `Qwen/Qwen2.5-Coder-7B` tokenizer 生成，路径为：

```text
data_pipeline/processed/repo_main_v1/packed/train_8192_hard_soft/
data_pipeline/processed/repo_main_v1/packed/validation_8192_hard_soft/
```

主方法训练文件：

```text
data_pipeline/processed/repo_main_v1/packed/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl
data_pipeline/processed/repo_main_v1/packed/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl
```

summary 文件：

```text
data_pipeline/processed/repo_main_v1/packed/train_8192_hard_soft/summary.csv
data_pipeline/processed/repo_main_v1/packed/validation_8192_hard_soft/summary.csv
```

fairness check 文件：

```text
data_pipeline/processed/repo_main_v1/packed/train_8192_hard_soft/fairness_check.csv
data_pipeline/processed/repo_main_v1/packed/validation_8192_hard_soft/fairness_check.csv
```

### 2.3 Evaluation Records

训练后 context-gain 评测输入：

```text
data_pipeline/processed/repo_main_v1/eval/dependency_validation.jsonl
data_pipeline/processed/repo_main_v1/eval/context_gain_controls.jsonl
```

当前规模：

```text
dependency_validation_records: 901
context_gain_controls:        400
```

`context_gain_controls.jsonl` 包含：

```text
same_group_non_edge: 200
random_cross_group: 200
```

## 3. Packing Matrix

本轮已经为 train / validation 生成以下方法：

```text
same_repo
bm25
semantic
datasculpt_lite
dependency_aware_high_precision_hard_only
dependency_aware_soft_rule_only
dependency_aware_hard_plus_soft_rule
dependency_aware_hard_gate_soft_fill
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

正式训练建议至少跑：

```text
same_repo
bm25
datasculpt_lite
dependency_aware_high_precision_hard_only
dependency_aware_soft_rule_only
dependency_aware_hard_gate_soft_fill
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

如果服务器能修好并运行原版 DataSculpt，则加入：

```text
datasculpt_original
```

其中最核心的方法是：

```text
dependency_aware_hard_gate_soft_fill
```

它的窗口构造逻辑是：

```text
先用 hard dependency 形成高置信依赖核心
再用 soft dependency 补充可能相关的隐式上下文
最后用 token-fit 补齐窗口
并尽量让依赖源出现在依赖目标前面
```

## 4. 当前 Packing 结果摘要

以下结果来自 `Qwen/Qwen2.5-Coder-7B` tokenizer 的 8192-token packing freeze。

### 4.1 Train Split

```text
same_repo:
  samples: 1922
  avg_token_utilization: 0.7866
  avg_order_dependency: 0.0749
  hard_soft_edge_coverage: 0.0316

bm25:
  samples: 1617
  avg_token_utilization: 0.9349
  avg_order_dependency: 0.2342
  hard_soft_edge_coverage: 0.1125

datasculpt_lite:
  samples: 1638
  avg_token_utilization: 0.9230
  avg_order_dependency: 0.2637
  hard_soft_edge_coverage: 0.1180

dependency_aware_high_precision_hard_only:
  samples: 1657
  avg_token_utilization: 0.9124
  avg_order_dependency: 0.3754
  hard_edge_coverage: 0.0875

dependency_aware_soft_rule_only:
  samples: 1627
  avg_token_utilization: 0.9292
  avg_order_dependency: 0.3153
  soft_edge_coverage: 0.2648

dependency_aware_hard_gate_soft_fill:
  samples: 1620
  avg_token_utilization: 0.9332
  avg_order_dependency: 0.3817
  hard_edge_coverage: 0.0831
  soft_edge_coverage: 0.2198
  hard_soft_edge_coverage: 0.1711
```

Order ablation 显示同一组选中文档在改乱顺序后，order dependency 下降：

```text
dependency order: 0.3817
random order:     0.2731
reverse order:    0.2090
```

这说明当前窗口排序确实在制造更符合 causal LM 的依赖方向，而不是只把同一批文档放在一起。

### 4.2 Validation Split

```text
same_repo:
  samples: 99
  avg_token_utilization: 0.7799
  avg_order_dependency: 0.1461
  hard_soft_edge_coverage: 0.0568

bm25:
  samples: 85
  avg_token_utilization: 0.9083
  avg_order_dependency: 0.3409
  hard_soft_edge_coverage: 0.2003

datasculpt_lite:
  samples: 81
  avg_token_utilization: 0.9532
  avg_order_dependency: 0.3712
  hard_soft_edge_coverage: 0.2114

dependency_aware_high_precision_hard_only:
  samples: 86
  avg_token_utilization: 0.8978
  avg_order_dependency: 0.4754
  hard_edge_coverage: 0.0508

dependency_aware_soft_rule_only:
  samples: 82
  avg_token_utilization: 0.9416
  avg_order_dependency: 0.4613
  soft_edge_coverage: 0.4879

dependency_aware_hard_gate_soft_fill:
  samples: 81
  avg_token_utilization: 0.9532
  avg_order_dependency: 0.5181
  hard_edge_coverage: 0.0561
  soft_edge_coverage: 0.4410
  hard_soft_edge_coverage: 0.3043
```

Validation order ablation：

```text
dependency order: 0.5181
random order:     0.4084
reverse order:    0.3553
```

这说明 validation split 上也能看到顺序敏感收益。

### 4.3 Fairness Check

`dependency_aware_hard_gate_soft_fill` 相对 BM25、semantic、DataSculpt-lite 的 token utilization 是匹配的：

```text
train vs bm25:           utilization_delta = -0.0017
train vs semantic:        utilization_delta =  0.0263
train vs datasculpt_lite: utilization_delta =  0.0102

validation vs bm25:           utilization_delta = 0.0449
validation vs semantic:        utilization_delta = 0.0116
validation vs datasculpt_lite: utilization_delta = 0.0000
```

因此当前离线优势不能简单解释为“主方法只是塞了更多 token”。正式训练仍要按相同 active token budget 控制。

## 5. 服务器环境

建议环境：

```text
Python 3.10 或 3.11
PyTorch + CUDA
Transformers
Datasets
Accelerate
PEFT
bitsandbytes
flash-attn, if compatible
DeepSpeed or torchrun/FSDP
```

模型：

```text
Qwen/Qwen2.5-Coder-7B
```

默认训练设置：

```text
context length: 8192
training mode: QLoRA first
GPUs: 8
packing variable: only packed JSONL changes
```

正式训练前，服务器上应确认：

```bash
python -c "from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-Coder-7B'); print(type(t).__name__, t.vocab_size)"
```

如果服务器不能联网，需要提前缓存 tokenizer 和 model。

## 6. 服务器训练命令

第一轮 smoke run 建议先跑主方法：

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

如果 smoke run 正常，再扩大 token budget，并对每个 baseline 替换 `TRAIN_FILE` 和 `VALIDATION_FILE`。

推荐正式单 seed 矩阵：

```text
same_repo
bm25
datasculpt_lite
dependency_aware_high_precision_hard_only
dependency_aware_soft_rule_only
dependency_aware_hard_gate_soft_fill
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

如果 DataSculpt-original 修复成功，则加入正式矩阵。

训练公平性要求：

```text
base model 相同
tokenizer 相同
context length 相同
训练 token budget 相同
LoRA/QLoRA config 相同
optimizer 和 lr schedule 相同
validation/evaluation protocol 相同
只改变 packed JSONL
```

## 7. 训练后 Context-Gain 评测

训练完成后，对每个 trained adapter 跑：

```bash
python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --adapter artifacts/server/outputs/training/qwen7b_8k_hard_gate_soft_fill_smoke/final_adapter \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --input data_pipeline/processed/repo_main_v1/eval/dependency_validation.jsonl \
  --output artifacts/server/outputs/evaluation/qwen7b_8k_hard_gate_soft_fill_context_gain.jsonl \
  --max-seq-length 8192 \
  --bf16
```

负控也要跑：

```bash
python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --adapter artifacts/server/outputs/training/qwen7b_8k_hard_gate_soft_fill_smoke/final_adapter \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --input data_pipeline/processed/repo_main_v1/eval/context_gain_controls.jsonl \
  --output artifacts/server/outputs/evaluation/qwen7b_8k_hard_gate_soft_fill_context_gain_controls.jsonl \
  --max-seq-length 8192 \
  --bf16
```

理想结果不是只看平均 loss，而是看：

```text
hard/soft dependency pairs 的 context gain
same_group_non_edge 的 context gain
random_cross_group 的 context gain
```

如果 dependency pair 的 context gain 明显高于负控，说明模型更会利用依赖上下文。

## 8. DataSculpt-original 状态

DataSculpt baseline 现在已经分成两个可控 backend：

```text
DATASCULPT_BACKEND=local    默认，当前项目内可直接运行
DATASCULPT_BACKEND=upstream 可选，调用 baseline_methods/DataSculpt 原始 pipeline
```

默认 `local` backend 会保持 DataSculpt 的输入输出契约：

```text
Document JSONL
-> baseline_methods/scripts/export_datasculpt_input.py
-> DataSculpt-style semantic partition / token-fit / integrity packing
-> baseline_methods/scripts/import_datasculpt_output.py
-> datasculpt_original_8192.jsonl + summary.csv
```

它不依赖 `FlagEmbedding`、`Ray`、`serverless` 或 `FAISS`，因此可以在本机和服务器上作为正式
`datasculpt_original` baseline 的可复现版本先跑通。

已修复：

```text
baseline_methods/scripts/run_datasculpt_original.sh
baseline_methods/scripts/run_datasculpt_local.py
baseline_methods/DataSculpt/src/semantic_clustering/node_num_decision.py 的冲突标记
baseline_methods/DataSculpt/src/semantic_clustering/sample_initial_center.py 的冲突标记
baseline_methods/DataSculpt/docker/requirements.txt 增加 faiss-cpu
```

默认命令：

```bash
bash baseline_methods/scripts/run_datasculpt_original.sh \
  data_pipeline/processed/repo_main_v1/splits/train_docs.jsonl \
  data_pipeline/processed/repo_main_v1/splits/train_hard_soft_edges.jsonl \
  data_pipeline/processed/repo_main_v1/packed/train_8192_datasculpt_original \
  baseline_methods/DataSculpt \
  8192
```

本地已验证输出：

```text
artifacts/local/outputs/datasculpt_original_train_fixed/datasculpt_original_8192.jsonl
artifacts/local/outputs/datasculpt_original_train_fixed/datasculpt_original_summary.csv
artifacts/local/outputs/datasculpt_original_validation_fixed/datasculpt_original_8192.jsonl
artifacts/local/outputs/datasculpt_original_validation_fixed/datasculpt_original_summary.csv
```

也可以直接放进 matrix 命令：

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input data_pipeline/processed/repo_main_v1/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v1/splits/validation_hard_soft_edges.jsonl \
  --output-dir artifacts/local/outputs/datasculpt_original_validation_matrix \
  --methods datasculpt_original \
  --max-tokens 8192 \
  --summary artifacts/local/outputs/datasculpt_original_validation_matrix/summary.csv
```

如果服务器上确实装齐原版 DataSculpt 依赖，可以切到上游模式：

```bash
DATASCULPT_BACKEND=upstream bash baseline_methods/scripts/run_datasculpt_original.sh ...
```

上游模式仍可能需要处理这些公开原版依赖：

```text
ModuleNotFoundError: No module named 'FlagEmbedding'
ModuleNotFoundError: No module named 'serverless'
ModuleNotFoundError: No module named 'faiss'
ModuleNotFoundError: No module named 'ray'
```

此外，原版 DataSculpt pipeline 仍带有公开代码中的 serverless / 路径假设：

```text
ray_serverless.py 使用 VolcEngine serverless SDK 和占位 ak/sk/image/queue
部分原版脚本仍假设 embedding / clustering / output 目录由 DataSculpt 环境管理
```

因此，上游模式只作为增强项；默认交付和第一轮服务器对比可以使用 local backend 产出的
`datasculpt_original` 文件。若要声称“严格复现上游 DataSculpt 代码路径”，服务器上还需要：

```text
安装 DataSculpt 所需依赖，优先使用 baseline_methods/DataSculpt/docker/requirements.txt
确认 BAAI/bge-m3 / FlagEmbedding 可加载
确认 faiss / ray 可运行
决定使用本地 Ray 还是原版 serverless 路径
确认 embedding / clustering / MOCO 输出能导回本项目 summary 口径
```

`datasculpt_lite` 仍只作为更快的开发 smoke baseline；正式矩阵优先使用
`run_datasculpt_original.sh` 生成的 `datasculpt_original`。

## 9. 已知注意事项

Qwen tokenizer freeze 时 Transformers 会提示某些单文档长度超过模型默认最大长度，例如：

```text
Token indices sequence length is longer than the specified maximum sequence length
```

这是因为部分 repo 文件本身很长。当前 packing 会按 8192-token window 生成训练样本，训练时仍以 packed JSONL 为输入。该提示需要记录，但不是本轮 packing 失败。

当前 generated data 不应提交 Git：

```text
data_pipeline/processed/*
artifacts/local/outputs/*
artifacts/server/outputs/*
model checkpoints
large logs
```

应提交的是：

```text
代码
configs
scripts
README / design docs / this handoff
```

## 10. 服务器执行顺序

推荐执行顺序：

```text
1. git pull 当前项目代码
2. 安装训练依赖
3. 确认 Qwen tokenizer / model 可加载
4. 确认 data_pipeline/processed/repo_main_v1/packed/*_8192_hard_soft/ 已存在
5. 先跑 dependency_aware_hard_gate_soft_fill smoke
6. smoke 正常后跑 baseline matrix
7. 每个方法训练后跑 context gain 和 controls
8. 再跑 RepoBench / cross-file retrieval or completion
9. 汇总 validation loss、context gain、RepoBench、训练成本
```

如果服务器上需要重新生成 Qwen packing，可运行：

```bash
LOCAL_FILES_ONLY=1 PACK_SPLITS="train validation" \
bash training_server/scripts/run_hard_soft_freeze.sh \
  data_pipeline/processed/repo_main_v1 \
  8192 \
  Qwen/Qwen2.5-Coder-7B
```

如果 tokenizer 没有提前缓存，去掉 `LOCAL_FILES_ONLY=1` 并保证服务器能访问 Hugging Face。
