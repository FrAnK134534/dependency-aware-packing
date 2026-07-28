# 服务器分步运行手册

本文档是服务器实验的唯一执行入口。每一步单独运行、单独检查，不使用从
下载数据一直执行到训练结束的一键脚本。

默认实验设置：

```text
数据集：repo_main
基础 repository source 数：232
扩展 repository source 数：585
最终来源：两个 source 文件合并、去重后的全部 817 个仓库
每个 repo 最多文档数：1000
唯一语料规模：构建后使用 Qwen tokenizer 实测
模型与 tokenizer：Qwen/Qwen2.5-Coder-7B
窗口长度：8192 tokens
训练方式：单节点 8 卡 QLoRA
正式主实验预算：每种方法 1B active tokens
```

这组设置定义新的正式数据版本。两个 source 文件中的仓库全部参与数据
构建，不再先按文件数筛成另一个来源清单。此前使用较少仓库和 cap=500
生成的 packing 与训练输出只能作为 pilot，不能与本轮 cap=1000 的结果
直接放在同一张主表中。正式对比时，所有 baseline 和 dependency-aware
方法都必须从同一份 `documents.jsonl` 和 split 重新生成窗口并训练。

所有长步骤统一使用以下状态提示：

```text
[START]  开始执行
[STAGE]  进入一个新阶段
进度条   显示已处理数量、速率和预计剩余时间
[DONE]   当前步骤完整成功
[ERROR]  当前步骤失败，并给出失败对象或报告路径
```

只有看到 `[DONE]` 后才进入下一步。出现 `[ERROR]` 时先查看终端最后一条
错误和对应 failure report；不要把临时文件或部分输出当成完整数据继续运行。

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

## 1. 下载全部代码仓库

正式数据来源由两个清单共同组成：

```text
dataset_preparation/repository_sources/python_repositories.tsv
dataset_preparation/repository_sources/python_large_repository_candidates.tsv
```

同一条命令重复传入 `--input`。脚本会先合并两个清单、按仓库名和 URL
去重，然后并行下载全部仓库：

```bash
python dataset_preparation/scripts/download_repositories.py \
  --input dataset_preparation/repository_sources/python_repositories.tsv \
  --input dataset_preparation/repository_sources/python_large_repository_candidates.tsv \
  --repo-dir dataset_preparation/downloaded_repositories \
  --depth 1 \
  --workers 8 \
  --max-attempts 3 \
  --retry-backoff-seconds 5
```

运行时会显示一个覆盖全部仓库的进度条。单个仓库失败时，脚本按
`5 秒 -> 10 秒` 的退避间隔最多尝试 3 次；其他仓库不会因为一个失败项
而停止。若重试后仍有失败，脚本会：

```text
在终端输出 [ERROR]
返回非零退出码
写入 dataset_preparation/downloaded_repositories/download_failures.tsv
```

查看失败项：

```bash
column -ts $'\t' \
  dataset_preparation/downloaded_repositories/download_failures.tsv | less -S
```

网络或 GitHub 状态恢复后，直接重跑同一条下载命令。已经完整下载的仓库
会被校验后复用；不完整目录会先清理再重试。只有看到：

```text
[DONE] all repositories are available
```

后才进入 Document 构建。正式实验还应保存每个仓库实际下载到的 commit，
保证之后所有方法可以复用完全相同的仓库版本。

输出仓库目录仍为：

```text
dataset_preparation/downloaded_repositories/
```

## 2. 生成统一 Document JSONL

```bash
python dataset_preparation/scripts/create_document_dataset.py \
  --repositories-dir dataset_preparation/downloaded_repositories \
  --repository-source dataset_preparation/repository_sources/python_repositories.tsv \
  --repository-source dataset_preparation/repository_sources/python_large_repository_candidates.tsv \
  --output dataset_preparation/datasets/repo_main/documents.jsonl \
  --max-docs-per-repo 1000
```

脚本按仓库逐个构建 Document，并显示仓库级进度条。若某个仓库缺失或
解析失败，它会写入：

```text
dataset_preparation/datasets/repo_main/documents.jsonl.failures.tsv
```

并返回非零退出码。完整成功前，新内容只写在临时文件中，不会覆盖已有的
正式 `documents.jsonl`。修复失败仓库后重跑即可。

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

使用目标 tokenizer 计算真实唯一语料规模：

```bash
python dataset_preparation/scripts/measure_dataset_tokens.py \
  --documents dataset_preparation/datasets/repo_main/documents.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --output dataset_preparation/datasets/repo_main/TOKEN_COUNT.json \
  --per-group-output dataset_preparation/datasets/repo_main/TOKEN_COUNT_BY_REPO.tsv \
  --group-key repo \
  --batch-size 128

cat dataset_preparation/datasets/repo_main/TOKEN_COUNT.json
```

这里得到的是数据集的真实、去重前提下的唯一语料 token 数。全部仓库都已
纳入，因此不再用估算值反向筛选来源。若结果低于 1B，需要继续扩充 source
清单；若高于 1B，则记录准确数字并直接冻结。不能通过重复训练同一份小数据
来宣称原始数据集达到了 1B。

注意：`TOKEN_COUNT.json` 中的语料 token 数描述“数据集有多大”，
`TARGET_ACTIVE_TOKENS` 描述“每个模型训练时实际看到多少 token”。两者不需要
相等，但所有 packing 方法必须使用完全相同的 `TARGET_ACTIVE_TOKENS`。

## 3. 先按 repo 划分数据

必须先划分 documents，再分别构建 train、validation、test 的图。这样可以
避免 repo 泄漏，也可以避免构建大量最后会被丢弃的跨 split 边。

```bash
python dataset_preparation/scripts/split_dataset.py \
  --documents dataset_preparation/datasets/repo_main/documents.jsonl \
  --output-dir dataset_preparation/datasets/repo_main/splits \
  --group-key repo
```

脚本先扫描全部 Document 得到 repo groups，再进行第二遍流式写入，两个阶段
都会显示进度条。正式 split 文件同样先写入临时路径，任何异常都不会留下
可被误认为完整 split 的半成品。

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

## 4. 生成 8K 无图 baseline

`random`、`same_repo`、`bm25` 和 `semantic` 只读取 split documents，不读取
dependency edges，因此可以在构图之前执行。

这里的 `random` 是随机打乱 documents 后顺序填充训练窗口的 packing
baseline，用作低下界。它不同于 context-gain 中的 `random_cross_group`
负对照，也不同于 dependency-aware 方法的 same-documents random-order 消融。

以下命令为 train 与 validation 生成 8192-token 窗口：

```bash
CONTEXT_TOKENS=8192
for SPLIT in train validation; do
  python packing_strategies/scripts/run_packing_matrix.py \
    --input "dataset_preparation/datasets/repo_main/splits/${SPLIT}_docs.jsonl" \
    --output-dir "packing_strategies/outputs/repo_main/${SPLIT}_${CONTEXT_TOKENS}_docs_only" \
    --methods random,same_repo,bm25,semantic \
    --method-workers 4 \
    --progress-heartbeat-seconds 60 \
    --max-tokens "${CONTEXT_TOKENS}" \
    --tokenizer Qwen/Qwen2.5-Coder-7B \
    --summary "packing_strategies/outputs/repo_main/${SPLIT}_${CONTEXT_TOKENS}_docs_only/summary.csv"
done
```

四种 baseline 会并行执行。外层进度条显示完成方法数；若 60 秒内没有方法
结束，脚本会输出 `[PROGRESS]`，列出仍在运行的方法和累计时间。某个方法
失败时会明确输出方法名、输入和输出路径，并保留其他已成功方法的结果以及
`summary.partial.csv`，但整个命令返回非零状态。

检查：

```bash
cat packing_strategies/outputs/repo_main/train_8192_docs_only/summary.csv
ls packing_strategies/outputs/repo_main/train_8192_docs_only/*.jsonl
```

这些 baseline 的 `dependency_score` 为 0。它们的公平性先比较 utilization、
truncation、semantic similarity 和 redundancy，不依赖构图完成。

## 5. 生成 8K DataSculpt 窗口

DataSculpt 已使用受控单节点实现，不再调用 Serverless 或远程 Ray 集群。它从
split documents 依次执行训练 tokenizer 分段、BGE-M3、Equations (6)(7)
semantic-density 初始化、FAISS-HNSW ISODATA variant 和论文 Algorithm 2 的
additive semantic-driven largest-fit，直接输出可训练的 packed JSONL。

DataSculpt 不需要 dependency edges，因此可以和第 4 步的无图 baseline 一样，
在 hard/soft edges 构建完成前执行。

### 5.1 公共环境

先确认 8 张卡均可见。第一次正式运行建议从每卡 embedding batch size 1 开始，
确认显存后再统一提高到 2 或 4：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DATASCULPT_DEVICES=cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7
export DATASCULPT_EMBEDDING_BATCH_SIZE=1
export DATASCULPT_EMBEDDING_MAX_LENGTH=8192
```

不要并发构建不同 split。BGE-M3 阶段会使用 8 张 GPU，
FAISS/ISODATA 阶段主要使用 CPU 和主内存，进入后者时 GPU 利用率降低是正常现象。

### 5.2 构建 8K DataSculpt

8K 是一个独立比较 block，train 和 validation 分开构建：

```bash
CONTEXT_TOKENS=8192
for SPLIT in train validation; do
  python packing_strategies/scripts/run_packing_matrix.py \
    --input "dataset_preparation/datasets/repo_main/splits/${SPLIT}_docs.jsonl" \
    --output-dir "packing_strategies/outputs/repo_main/${SPLIT}_${CONTEXT_TOKENS}_datasculpt_original" \
    --methods datasculpt_original \
    --method-workers 1 \
    --max-tokens "${CONTEXT_TOKENS}" \
    --tokenizer Qwen/Qwen2.5-Coder-7B \
    --summary "packing_strategies/outputs/repo_main/${SPLIT}_${CONTEXT_TOKENS}_datasculpt_original/summary.csv"
done
```

DataSculpt 会依次显示 `read documents`、`segment`、`embedding`、
`semantic density`、`isodata`、`allocation`、`write windows` 和
`summarize`。GPU 利用率在 embedding 后下降不代表卡住；此时应观察
`isodata` 或 `allocation` 进度。失败时终端会显示 `[ERROR]` 和具体阶段。

### 5.3 验收 8K

```bash
CONTEXT_TOKENS=8192
head -n 1 "packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_datasculpt_original/datasculpt_original_${CONTEXT_TOKENS}.jsonl"
cat "packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_datasculpt_original/datasculpt_original_summary.csv"
```

`datasculpt_work/run_report.json` 必须满足：

```json
"datasculpt_source": "baseline_methods/DataSculpt",
"datasculpt_execution": "controlled_single_node",
"datasculpt_fidelity": "paper_algorithms_1_and_2",
"datasculpt_paper_baseline_eligible": true,
"datasculpt_controlled_training_eligible": true,
"datasculpt_embedding_backend": "bge_m3",
"datasculpt_embedding_max_length": 8192,
"datasculpt_search_backend": "faiss_hnsw",
"datasculpt_allocation_objective": "paper_additive"
```

8K record 的 `datasculpt_context_length` 必须是 `8192`。报告中的
`segmentation.discarded_content_tokens` 必须为 `0`，`windows` 必须大于
`0`。不要把 `test_hashing`、`numpy_exact` 或 `released_product` 产生的
结果登记为正式 `datasculpt_original`。

默认 `delta=0.5`、`epsilon=0.5`、`T=5`；
`alpha=beta=lambda=1.0` 是论文未公布权重的受控等权选择。完整边界见
`baseline_methods/DATASCULPT_FIDELITY.md`。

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

## 10. 生成 8K dependency-aware 窗口

Hard-only 与 Hard-Soft 必须从相同的 split documents 和 merged edges 生成，
这样二者的差异只来自 packing 策略。Hard-only 虽然读取 merged edge 文件，
但 `dependency_aware_high_precision_hard_only` 只允许
`import_relation`、`test_source_relation` 和 `hyperlink_relation`，不会使用
soft edge。

### 10.1 生成 High-Precision Hard-only 窗口

```bash
CONTEXT_TOKENS=8192
for SPLIT in train validation; do
  python packing_strategies/scripts/run_packing_matrix.py \
    --input "dataset_preparation/datasets/repo_main/splits/${SPLIT}_docs.jsonl" \
    --edges "dependency_graph/generated_graphs/repo_main/splits/${SPLIT}_edges.jsonl" \
    --output-dir "packing_strategies/outputs/repo_main/${SPLIT}_${CONTEXT_TOKENS}_high_precision_hard_only" \
    --methods dependency_aware_high_precision_hard_only \
    --method-workers 1 \
    --max-tokens "${CONTEXT_TOKENS}" \
    --tokenizer Qwen/Qwen2.5-Coder-7B \
    --summary "packing_strategies/outputs/repo_main/${SPLIT}_${CONTEXT_TOKENS}_high_precision_hard_only/summary.csv"
done
```

### 10.2 生成 Hard-Gate Soft-Fill 窗口

```bash
CONTEXT_TOKENS=8192
for SPLIT in train validation; do
  python packing_strategies/scripts/run_packing_matrix.py \
    --input "dataset_preparation/datasets/repo_main/splits/${SPLIT}_docs.jsonl" \
    --edges "dependency_graph/generated_graphs/repo_main/splits/${SPLIT}_edges.jsonl" \
    --output-dir "packing_strategies/outputs/repo_main/${SPLIT}_${CONTEXT_TOKENS}_hard_soft" \
    --methods dependency_aware_hard_gate_soft_fill \
    --method-workers 1 \
    --max-tokens "${CONTEXT_TOKENS}" \
    --tokenizer Qwen/Qwen2.5-Coder-7B \
    --summary "packing_strategies/outputs/repo_main/${SPLIT}_${CONTEXT_TOKENS}_hard_soft/summary.csv"
done
```

## 11. 比较 packing 公平性

```bash
CONTEXT_TOKENS=8192
python evaluation/scripts/check_packing_fairness.py \
  --summary "packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_high_precision_hard_only/summary.csv" \
  --baseline-summary "packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_docs_only/summary.csv" \
  --baseline-summary "packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_datasculpt_original/summary.csv" \
  --method dependency_aware_high_precision_hard_only \
  --baselines random,same_repo,bm25,semantic,datasculpt_original \
  --output "evaluation/outputs/repo_main/train_${CONTEXT_TOKENS}_high_precision_hard_only_fairness_check.csv"

python evaluation/scripts/check_packing_fairness.py \
  --summary "packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_hard_soft/summary.csv" \
  --baseline-summary "packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_docs_only/summary.csv" \
  --baseline-summary "packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_datasculpt_original/summary.csv" \
  --method dependency_aware_hard_gate_soft_fill \
  --baselines random,same_repo,bm25,semantic,datasculpt_original \
  --output "evaluation/outputs/repo_main/train_${CONTEXT_TOKENS}_hard_gate_soft_fill_fairness_check.csv"
```

Hard-only 与 Hard-Soft 必须分别通过公平性检查；不要把不同方法的
utilization 直接混成一个平均值。

## 12. 训练 packed JSONL

先在当前终端统一设置一次预算。后续训练和评测命令复用这两个变量：

```bash
export TARGET_ACTIVE_TOKENS=1000000000
export BUDGET_LABEL=1b
```

以后若改成 300M，只需把这两行改为
`TARGET_ACTIVE_TOKENS=300000000` 和 `BUDGET_LABEL=300m`。

当前启动器默认就是正式主实验配置：

```text
TARGET_ACTIVE_TOKENS=1000000000
MAX_TRAIN_SAMPLES=空       # 读取完整 train packed JSONL
MAX_VALIDATION_SAMPLES=空  # 读取完整 validation packed JSONL
MICRO_BATCH_SIZE=1
MAX_SEQ_LENGTH=8192
GRADIENT_ACCUMULATION_STEPS=4
NPROC_PER_NODE=8
SEED=42
```

训练器会先用 Qwen tokenizer 对完整训练文件做批量 tokenization，计算该
packing 方法的平均 active tokens/window，再根据 8 卡数、micro batch 和梯度
累积自动换算 `max_steps`。因此所有方法共用的是 1B active-token 目标，
而不是强行共用一个可能不公平的 step 数。

当前启动器按要求把正式默认值设为 1B。训练 token 预算和唯一语料规模不是
同一个概念：即使语料接近 1B，窗口抽样后仍可能重复经过部分文档；预算的
作用是确保每种 packing 方法获得相同训练计算量。推荐分级执行：

```text
100M 或 300M active tokens：可选的短运行，必须显式覆盖默认值
1B active tokens：所有正式主表方法的默认单 seed 比较
```

若要临时改回较短预算，只需在训练命令中设置
`TARGET_ACTIVE_TOKENS=100000000` 或 `300000000`，并同步修改
`BUDGET_LABEL`，避免把不同预算的结果混在一起。

当前活动实验固定 `MAX_SEQ_LENGTH=8192` 和
`GRADIENT_ACCUMULATION_STEPS=4`，满窗口条件下每次 optimizer update 的最大
token 数约为 262,144。不要为某一个 packing 方法单独修改 batch 设置。

1 TB 主内存足以支持这种“完整读取并预先 tokenization”的做法。但 GPU
显存仍然由 `MICRO_BATCH_SIZE`、上下文长度和 QLoRA 配置决定，不能因为
主内存是 1 TB 就盲目增大每卡 batch。

### 12.1 训练无图 baseline

`random`、`same_repo`、`bm25` 和 `semantic` 不依赖 edge。先选择一个方法：

```bash
# 可改为 random、same_repo 或 bm25
METHOD=semantic
CONTEXT_TOKENS=8192
CONTEXT_LABEL="$((CONTEXT_TOKENS / 1024))k"

MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE="packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_docs_only/${METHOD}_${CONTEXT_TOKENS}.jsonl" \
VALIDATION_FILE="packing_strategies/outputs/repo_main/validation_${CONTEXT_TOKENS}_docs_only/${METHOD}_${CONTEXT_TOKENS}.jsonl" \
OUTPUT_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_${METHOD}_${BUDGET_LABEL}_seed42" \
RUN_NAME="$(date +%F)_qwen7b_${CONTEXT_LABEL}_${METHOD}_${BUDGET_LABEL}_seed42" \
MAX_SEQ_LENGTH="${CONTEXT_TOKENS}" \
TARGET_ACTIVE_TOKENS="${TARGET_ACTIVE_TOKENS}" \
SEED=42 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

这条训练命令不读取 `dependency_graph/`，所以 edge 还在构建时也可以先训练这些
baseline。在单节点 8 卡上，`NPROC_PER_NODE=8` 表示这一次训练会使用全部 8 张卡，
因此 `random`、`same_repo`、`bm25` 和 `semantic` 应顺序运行，不要在同一个
8 卡节点上同时启动多条 `NPROC_PER_NODE=8` 命令。

### 12.2 训练 DataSculpt

DataSculpt 也不依赖 edge。它在第 5 步已经把 documents 变成了可训练窗口，训练时
只读取这些 packed JSONL。

```bash
CONTEXT_TOKENS=8192
CONTEXT_LABEL="$((CONTEXT_TOKENS / 1024))k"

MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE="packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_datasculpt_original/datasculpt_original_${CONTEXT_TOKENS}.jsonl" \
VALIDATION_FILE="packing_strategies/outputs/repo_main/validation_${CONTEXT_TOKENS}_datasculpt_original/datasculpt_original_${CONTEXT_TOKENS}.jsonl" \
OUTPUT_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_datasculpt_original_${BUDGET_LABEL}_seed42" \
RUN_NAME="$(date +%F)_qwen7b_${CONTEXT_LABEL}_datasculpt_original_${BUDGET_LABEL}_seed42" \
MAX_SEQ_LENGTH="${CONTEXT_TOKENS}" \
TARGET_ACTIVE_TOKENS="${TARGET_ACTIVE_TOKENS}" \
SEED=42 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

### 12.3 训练 dependency-aware 方法

dependency-aware 只在“生成窗口”时需要 edge。第 10 步完成后，edge 信息已经体现在
packed JSONL 的文档选择和顺序中。训练阶段仍然只读 packed JSONL：

#### 12.3.1 训练 High-Precision Hard-only

```bash
CONTEXT_TOKENS=8192
CONTEXT_LABEL="$((CONTEXT_TOKENS / 1024))k"

MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE="packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_high_precision_hard_only/dependency_aware_high_precision_hard_only_${CONTEXT_TOKENS}.jsonl" \
VALIDATION_FILE="packing_strategies/outputs/repo_main/validation_${CONTEXT_TOKENS}_high_precision_hard_only/dependency_aware_high_precision_hard_only_${CONTEXT_TOKENS}.jsonl" \
OUTPUT_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_high_precision_hard_only_${BUDGET_LABEL}_seed42" \
RUN_NAME="$(date +%F)_qwen7b_${CONTEXT_LABEL}_high_precision_hard_only_${BUDGET_LABEL}_seed42" \
MAX_SEQ_LENGTH="${CONTEXT_TOKENS}" \
TARGET_ACTIVE_TOKENS="${TARGET_ACTIVE_TOKENS}" \
SEED=42 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

#### 12.3.2 训练 Hard-Gate Soft-Fill

```bash
CONTEXT_TOKENS=8192
CONTEXT_LABEL="$((CONTEXT_TOKENS / 1024))k"

MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE="packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_hard_soft/dependency_aware_hard_gate_soft_fill_${CONTEXT_TOKENS}.jsonl" \
VALIDATION_FILE="packing_strategies/outputs/repo_main/validation_${CONTEXT_TOKENS}_hard_soft/dependency_aware_hard_gate_soft_fill_${CONTEXT_TOKENS}.jsonl" \
OUTPUT_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_hard_gate_soft_fill_${BUDGET_LABEL}_seed42" \
RUN_NAME="$(date +%F)_qwen7b_${CONTEXT_LABEL}_hard_gate_soft_fill_${BUDGET_LABEL}_seed42" \
MAX_SEQ_LENGTH="${CONTEXT_TOKENS}" \
TARGET_ACTIVE_TOKENS="${TARGET_ACTIVE_TOKENS}" \
SEED=42 \
NPROC_PER_NODE=8 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

`run_7b_8k_qlora.sh` 负责把一次 8K 训练的环境变量转换为 `torchrun`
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

两个 dependency-aware 训练结束后都必须检查：

```bash
cat "training_server/outputs/qwen7b_${CONTEXT_LABEL}_high_precision_hard_only_${BUDGET_LABEL}_seed42/training_budget.json"
cat "training_server/outputs/qwen7b_${CONTEXT_LABEL}_hard_gate_soft_fill_${BUDGET_LABEL}_seed42/training_budget.json"
```

`budget_match=true` 表示实际 active tokens 与 1B 目标的偏差没有超过 0.5%。
不同方法的正式结果只能在这个检查通过后比较。

### 12.4 查看训练实时进度

启动器会把完整 stdout/stderr 同时写入：

```text
training_server/outputs/qwen7b_<context>_<method>_<budget>_seed42/training.log
```

另有机器可读进度文件：

```text
training_server/outputs/qwen7b_<context>_<method>_<budget>_seed42/training_progress.jsonl
```

训练过程依次显示：

```text
[START] 环境、模型、输入文件和预算
[STAGE] tokenizer 加载
进度条 读取 train/validation packed JSONL
进度条 批量 tokenization
[STAGE] 模型和 QLoRA adapter 加载
[TRAIN] step/max_steps、百分比、active tokens、tokens/s、ETA、loss
[EVAL] validation loss
[CHECKPOINT] checkpoint 路径
[DONE] 实际 token 数、总时间和输出路径
[ERROR]/[FATAL] 失败 rank、异常类型和日志路径
```

若训练在 `tmux`、`screen` 或后台运行，可另开终端查看：

```bash
RUN_DIR="training_server/outputs/qwen7b_8k_hard_gate_soft_fill_${BUDGET_LABEL}_seed42"
tail -f "${RUN_DIR}/training.log"
```

查看最近的结构化进度：

```bash
tail -n 20 "${RUN_DIR}/training_progress.jsonl"
```

查看 8 张卡是否都在工作：

```bash
watch -n 2 nvidia-smi
```

如果终端没有新行，先检查 `training.log` 是否增长，再检查 GPU 利用率和
`training_progress.jsonl` 的最后时间戳。启动器退出时一定会写 `[DONE]`
或 `[ERROR]`；不要只根据 GPU 利用率猜测任务状态。

## 13. 公开 benchmark 主测评：通用能力

主结果不再以本项目的 `test_docs.jsonl`、packing matrix 或统一
causal-LM loss 为中心，而是让原始基模和所有 adapter 完成同一组公开
benchmark。这样比较的是训练后模型的公开任务能力，不会把“测试窗口如何
packing”再次混入评价过程。

### 13.1 任务范围与可比性边界

DataSculpt 原论文的通用能力组包括 MMLU、TyDiQA、BBH 和 TREC。本项目采用：

| 任务 | 本项目协议 | 主要指标 | 所在章节 |
|---|---|---|---|
| MMLU | zero-shot | accuracy | 本节 |
| BBH | zero-shot | exact-match/任务组平均 | 本节 |
| TyDiQA | zero-shot，11 个语言的 secondary task validation | macro F1、macro EM | 本节单独协议 |
| TREC | LongBench 内置 few-shot prompt | classification score | 第 15 节 |

这里的“同一组 benchmark”表示 benchmark 名称和任务族与 DataSculpt
保持重合。由于公开论文没有给出所有 prompt、数据 revision 和预处理脚本，
而且本项目只评 8K，因此本项目结果应标为：

```text
DataSculpt-overlap public benchmark suite, standardized 8K protocol
```

不能把本项目分数声称为原论文评测代码的逐位复现，也不能直接把本项目的
8K 长上下文分数与原论文 32K/64K 结果做数值归因。

所有候选统一使用：

```text
base model: Qwen/Qwen2.5-Coder-7B
tokenizer: Qwen/Qwen2.5-Coder-7B
context limit: 8192
dtype: bfloat16
decoding: benchmark task config 的 deterministic decoding
chat template: 不启用
checkpoint: 每个训练 run 的 final_adapter
```

这里使用的是 base coder model，不是 instruct/chat model，所以不要加
`--apply_chat_template`。公开 test 只在方法、训练预算和 checkpoint
选择规则全部冻结后正式运行，所有正式命令均覆盖完整 benchmark。

### 13.2 固定公开评测工具

使用独立虚拟环境，避免评测依赖修改训练环境。下面固定到已经核对过的
`lm-evaluation-harness` commit：

```bash
BENCH_ROOT=evaluation/outputs/public_benchmarks
HARNESS_DIR="${BENCH_ROOT}/tools/lm-evaluation-harness"
HARNESS_VENV="${BENCH_ROOT}/venvs/lm_eval"
HARNESS_COMMIT=f4d4b3de3ee6741a7151a9fe74945ee515262f4c

mkdir -p "${BENCH_ROOT}/tools" "${BENCH_ROOT}/venvs" \
  "${BENCH_ROOT}/cache" "${BENCH_ROOT}/results"
python3 -m venv "${HARNESS_VENV}"
"${HARNESS_VENV}/bin/python" -m pip install --upgrade pip
git clone https://github.com/EleutherAI/lm-evaluation-harness.git \
  "${HARNESS_DIR}"
git -C "${HARNESS_DIR}" checkout "${HARNESS_COMMIT}"
"${HARNESS_VENV}/bin/python" -m pip install -e "${HARNESS_DIR}[hf]"

git -C "${HARNESS_DIR}" rev-parse HEAD
"${HARNESS_VENV}/bin/lm-eval" validate \
  --tasks mmlu,bbh_zeroshot
```

如果目录已经存在，不要再次 clone；直接检查 `rev-parse HEAD` 是否等于
`HARNESS_COMMIT`。第一次正式运行会下载公开数据；运行后保留 Hugging Face
cache、harness commit、完整结果 JSON 和 sample log。不同方法不得更换
harness commit、dataset cache 或 task YAML。

### 13.3 MMLU 与 BBH：base 和所有 adapter

顺序正式评测 base 和全部 adapter：

```bash
bash <<'BASH'
set -euo pipefail

BENCH_ROOT=evaluation/outputs/public_benchmarks
LM_EVAL="${BENCH_ROOT}/venvs/lm_eval/bin/lm-eval"
MODEL=Qwen/Qwen2.5-Coder-7B
export HF_HOME="${BENCH_ROOT}/cache/huggingface"

declare -A ADAPTERS=(
  [random]=training_server/outputs/qwen7b_8k_random_${BUDGET_LABEL}_seed42/final_adapter
  [semantic]=training_server/outputs/qwen7b_8k_semantic_${BUDGET_LABEL}_seed42/final_adapter
  [datasculpt_original]=training_server/outputs/qwen7b_8k_datasculpt_original_${BUDGET_LABEL}_seed42/final_adapter
  [high_precision_hard_only]=training_server/outputs/qwen7b_8k_high_precision_hard_only_${BUDGET_LABEL}_seed42/final_adapter
  [hard_gate_soft_fill]=training_server/outputs/qwen7b_8k_hard_gate_soft_fill_${BUDGET_LABEL}_seed42/final_adapter
)

for CANDIDATE in \
  base random semantic datasculpt_original \
  high_precision_hard_only hard_gate_soft_fill
do
  MODEL_ARGS="pretrained=${MODEL},tokenizer=${MODEL},dtype=bfloat16,max_length=8192,truncation=True,parallelize=True"
  if [[ "${CANDIDATE}" != base ]]; then
    test -f "${ADAPTERS[$CANDIDATE]}/adapter_config.json"
    MODEL_ARGS="${MODEL_ARGS},peft=${ADAPTERS[$CANDIDATE]}"
  fi

  "${LM_EVAL}" run \
    --model hf \
    --model_args "${MODEL_ARGS}" \
    --tasks mmlu bbh_zeroshot \
    --num_fewshot 0 \
    --batch_size 1 \
    --seed 42 \
    --check_integrity \
    --cache_requests \
    --log_samples \
    --output_path "${BENCH_ROOT}/results/${CANDIDATE}/general"
done
BASH
```

### 13.4 TyDiQA：固定 LightEval 子协议

当前固定的 `lm-evaluation-harness` 不含 TyDiQA，因此不能用一个名字相近
但数据或 prompt 不同的任务代替。另建一个 LightEval v0.6.0 环境：

```bash
BENCH_ROOT=evaluation/outputs/public_benchmarks
LIGHTEVAL_DIR="${BENCH_ROOT}/tools/lighteval"
LIGHTEVAL_VENV="${BENCH_ROOT}/venvs/lighteval"
LIGHTEVAL_COMMIT=a11a1b24dc340b220a88c8f96ffbc068cdc24c1d

python3 -m venv "${LIGHTEVAL_VENV}"
"${LIGHTEVAL_VENV}/bin/python" -m pip install --upgrade pip
git clone https://github.com/huggingface/lighteval.git "${LIGHTEVAL_DIR}"
git -C "${LIGHTEVAL_DIR}" checkout "${LIGHTEVAL_COMMIT}"
"${LIGHTEVAL_VENV}/bin/python" -m pip install \
  -e "${LIGHTEVAL_DIR}[accelerate,multilingual]"
"${LIGHTEVAL_VENV}/bin/python" -m pip install "peft>=0.14,<0.19"

git -C "${LIGHTEVAL_DIR}" rev-parse HEAD
"${LIGHTEVAL_VENV}/bin/lighteval" tasks --list | rg tydiqa_
```

固定任务为公开 `google-research-datasets/tydiqa` 的 `secondary_task`
validation split；对 English、Arabic、Bengali、Finnish、Indonesian、
Japanese、Korean、Swahili、Russian、Telugu、Thai 共 11 个语言做
zero-shot：

```bash
TYDI_TASKS=lighteval\|tydiqa_eng\|0\|0,lighteval\|tydiqa_ara\|0\|0,lighteval\|tydiqa_ben\|0\|0,lighteval\|tydiqa_fin\|0\|0,lighteval\|tydiqa_ind\|0\|0,lighteval\|tydiqa_jpn\|0\|0,lighteval\|tydiqa_kor\|0\|0,lighteval\|tydiqa_swa\|0\|0,lighteval\|tydiqa_rus\|0\|0,lighteval\|tydiqa_tel\|0\|0,lighteval\|tydiqa_tha\|0\|0

"${LIGHTEVAL_VENV}/bin/lighteval" accelerate \
  --model_args pretrained=Qwen/Qwen2.5-Coder-7B,tokenizer=Qwen/Qwen2.5-Coder-7B,dtype=bfloat16,max_length=8192 \
  --tasks "${TYDI_TASKS}" \
  --override_batch_size 1 \
  --cache_dir "${BENCH_ROOT}/cache/huggingface" \
  --output_dir "${BENCH_ROOT}/results/base/tydiqa" \
  --save_details
```

LightEval v0.6.0 的 adapter 需要 YAML。以 hard-soft 为例，新建
`evaluation/outputs/public_benchmarks/configs/tydiqa_hard_gate_soft_fill.yaml`：

```yaml
model:
  type: base
  base_params:
    model_args: "pretrained=training_server/outputs/qwen7b_8k_hard_gate_soft_fill_1b_seed42/final_adapter,tokenizer=Qwen/Qwen2.5-Coder-7B,max_length=8192"
    dtype: "bfloat16"
    compile: false
  merged_weights:
    delta_weights: false
    adapter_weights: true
    base_model: "Qwen/Qwen2.5-Coder-7B"
  generation:
    multichoice_continuations_start_space: null
```

YAML 不会自动展开 shell 中的 `BUDGET_LABEL`。如果训练预算不是默认的
1B，需要把 `model_args` 中 adapter 目录的 `1b` 手动改成实际预算标签。

然后运行：

```bash
"${LIGHTEVAL_VENV}/bin/lighteval" accelerate \
  --model_config_path evaluation/outputs/public_benchmarks/configs/tydiqa_hard_gate_soft_fill.yaml \
  --tasks "${TYDI_TASKS}" \
  --override_batch_size 1 \
  --cache_dir "${BENCH_ROOT}/cache/huggingface" \
  --output_dir "${BENCH_ROOT}/results/hard_gate_soft_fill/tydiqa" \
  --save_details
```

为 random、semantic、DataSculpt 和 hard-only 各复制一份 YAML，只替换
`pretrained` adapter 路径和 `output_dir`，其余字段不得变化，然后分别运行
完整 TyDiQA 任务。

最终报告每个语言的 F1/EM，以及 11-language macro F1、macro EM。并在
`evaluation/outputs/public_benchmarks/tydiqa_protocol.json` 冻结 LightEval
commit、dataset fingerprint、task names、prompt 样例、metric 版本和
`max_length=8192`。只有 manifest 完整且所有候选均完成正式评测后，才能汇总
TyDiQA 结果；不能用部分候选结果求平均。

### 13.5 结果表与判断顺序

每个任务先保留原始指标，再统一换算到 0–100 仅用于展示。不要把 MMLU、
BBH、TyDiQA 和后面的 ROUGE-L、F1、EditSim 不加说明地求一个总平均。

论文通用能力表建议使用：

| Candidate | MMLU 0-shot | BBH 0-shot | TyDiQA macro F1 | TyDiQA macro EM | TREC few-shot | Seed |
|---|---:|---:|---:|---:|---:|---:|
| base / random / semantic / DataSculpt / hard-only / hard-soft | 待测 | 待测 | 待测 | 待测 | 待测 | 42 |

判断顺序：

1. 检查 base 与所有 adapter 的 task 数、sample 数、prompt 和 harness
   commit 是否一致。
2. 报告每个 adapter 相对 base、random 和 DataSculpt 的绝对分数差。
3. 多个训练 seed 分别完成同一公开评测，再报告 mean ± standard deviation。
4. 公开 benchmark 是主要外部效果证据；第 14 节 context gain 是机制证据。
5. 原来的 `score_causal_lm_loss.py` 只保留为 held-out code
   建模诊断，不再进入公开 benchmark 主结果，也不需要先构建 test packing
   matrix。

## 14. 构建、计算并汇总 context gain

### 14.1 构建公用评测输入

下面两个文件只需要构建一次。后续所有训练方法都必须使用这两个
完全相同的评测输入，否则 context gain 不能公平比较。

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
```

`dependency_validation.jsonl` 保存真实 dependency pair；
`context_gain_controls.jsonl` 保存 `same_group_non_edge` 和
`random_cross_group` 两类负控。

### 14.2 对一个训练后模型计算 context gain

先设置方法名和 adapter 路径。下面以 semantic baseline 为例：

```bash
CONTEXT_TOKENS=8192
CONTEXT_LABEL="$((CONTEXT_TOKENS / 1024))k"
METHOD=semantic
ADAPTER_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_semantic_${BUDGET_LABEL}_seed42/final_adapter"

python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --adapter "$ADAPTER_DIR" \
  --input evaluation/outputs/repo_main/dependency_validation.jsonl \
  --output "evaluation/outputs/qwen7b_${CONTEXT_LABEL}_${METHOD}_${BUDGET_LABEL}_seed42_context_gain.jsonl" \
  --max-seq-length "${CONTEXT_TOKENS}" \
  --bf16

python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --adapter "$ADAPTER_DIR" \
  --input evaluation/outputs/repo_main/context_gain_controls.jsonl \
  --output "evaluation/outputs/qwen7b_${CONTEXT_LABEL}_${METHOD}_${BUDGET_LABEL}_seed42_control_gain.jsonl" \
  --max-seq-length "${CONTEXT_TOKENS}" \
  --bf16

python evaluation/scripts/summarize_context_gain.py \
  --input "${METHOD}=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_${METHOD}_${BUDGET_LABEL}_seed42_context_gain.jsonl" \
  --input "${METHOD}=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_${METHOD}_${BUDGET_LABEL}_seed42_control_gain.jsonl" \
  --output-csv "evaluation/outputs/qwen7b_${CONTEXT_LABEL}_${METHOD}_${BUDGET_LABEL}_seed42_context_gain_summary.csv" \
  --output-md "evaluation/outputs/qwen7b_${CONTEXT_LABEL}_${METHOD}_${BUDGET_LABEL}_seed42_context_gain_summary.md"

cat "evaluation/outputs/qwen7b_${CONTEXT_LABEL}_${METHOD}_${BUDGET_LABEL}_seed42_context_gain_summary.md"
```

这四步使用同一个 `METHOD`，因此不需要手工重复修改输入和输出
文件名。对每个样本，基础计算是：

```text
context_gain = loss_without_dependency - loss_with_dependency
```

`context_gain > 0` 表示加入候选上下文后，模型预测目标文档的
token-level loss 降低；数值越大，该上下文对这个样本的帮助越大。

基模也应对同一 dependency/control 文件各运行一次：使用相同命令但删除
`--adapter "$ADAPTER_DIR"`，并把输出方法名改为 `base`。这样可以区分“基模
本来就能利用 dependency”与“某种 packing 继续训练带来的额外提升”。

```bash
python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --input evaluation/outputs/repo_main/dependency_validation.jsonl \
  --output "evaluation/outputs/qwen7b_${CONTEXT_LABEL}_base_context_gain.jsonl" \
  --max-seq-length "${CONTEXT_TOKENS}" \
  --bf16

python evaluation/scripts/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --input evaluation/outputs/repo_main/context_gain_controls.jsonl \
  --output "evaluation/outputs/qwen7b_${CONTEXT_LABEL}_base_control_gain.jsonl" \
  --max-seq-length "${CONTEXT_TOKENS}" \
  --bf16
```

汇总报告的主要指标如下：

| 指标 | 计算与含义 | 如何解读 |
|---|---|---|
| `N` | 参与统计的样本数 | 太少时结论不稳定，分 relation 结果尤其要检查 |
| `Mean` | 所有样本 context gain 的算术平均 | 越高越好，但容易被少数极端样本拉高 |
| `95% CI` | 对 mean 做 2000 次 bootstrap 重采样得到的 95% 置信区间 | 整个区间高于 0 说明该方法在当前样本上有稳定正增益；这不等于方法间的配对显著性检验 |
| `Median` | context gain 的中位数 | 表示“典型样本”的效果，对极端值不敏感 |
| `Trimmed mean` | 去掉最高和最低各 5% 样本后的平均值 | 若它远低于 mean，说明平均增益主要来自少数大增益样本 |
| `Token-weighted` | 按每个目标文档的有效 token 数对 gain 加权 | 避免极短样本和长样本在整体 token 效果上拥有完全相同的权重 |
| `Positive rate` | `context_gain > 0` 的样本比例 | 越高说明改善覆盖的样本越广，而不是只改善少数样本 |
| `Macro relation mean` | 先分别计算每种 relation 的 mean，再对 relation 等权平均 | 避免样本数多的 relation 完全主导总体结论 |
| `Relation breakdown` | 分 `import`、`test_source`、`hyperlink` 等关系单独统计 | 用于找出哪些 dependency 真正有效，哪些关系噪声较大 |
| `Specific margin` | dependency mean 减去 `same_group_non_edge` mean | 大于 0 才更能说明优势来自具体 dependency，而不只是同 repo 上下文 |
| `same_group_non_edge` | 与目标同 repo/group，但图中没有 dependency edge 的对照样本 | 控制“只要来自同一 repo 就有帮助”的混淆因素 |
| `random_cross_group` | 从其他 repo/group 随机选取的对照样本 | 表示几乎没有结构关系时的 context-gain 底线 |

在 CSV 中还会保存 `mean_loss_without_dependency`、
`mean_loss_with_dependency`、标准差、P05/P95、最小/最大值和目标 token 总数，
便于后续做更细的误差分析。不能只看一个 mean 就判定方法有效；
至少应同时检查 CI、median、trimmed mean、positive rate 和
specific margin。

评测其他训练方法时，只替换这两行，然后重复上面两条打分命令和汇总命令。

评测 random packing baseline 时使用：

```bash
METHOD=random
ADAPTER_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_random_${BUDGET_LABEL}_seed42/final_adapter"
```

评测 High-Precision Hard-only 时使用：

```bash
METHOD=high_precision_hard_only
ADAPTER_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_high_precision_hard_only_${BUDGET_LABEL}_seed42/final_adapter"
```

或者评测 Hard-Soft：

```bash
METHOD=hard_gate_soft_fill
ADAPTER_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_hard_gate_soft_fill_${BUDGET_LABEL}_seed42/final_adapter"
```

DataSculpt 同理：

```bash
METHOD=datasculpt_original
ADAPTER_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_datasculpt_original_${BUDGET_LABEL}_seed42/final_adapter"
```

每个方法都会产生两个原始打分结果和两个汇总文件：

```text
qwen7b_8k_<method>_<budget>_seed42_context_gain.jsonl
qwen7b_8k_<method>_<budget>_seed42_control_gain.jsonl
qwen7b_8k_<method>_<budget>_seed42_context_gain_summary.csv
qwen7b_8k_<method>_<budget>_seed42_context_gain_summary.md
```

### 14.3 生成多方法对比报告

当 random、semantic、DataSculpt 和 dependency-aware 都完成两类打分后，执行：

```bash
CONTEXT_LABEL=8k

python evaluation/scripts/summarize_context_gain.py \
  --input "base=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_base_context_gain.jsonl" \
  --input "base=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_base_control_gain.jsonl" \
  --input "random=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_random_${BUDGET_LABEL}_seed42_context_gain.jsonl" \
  --input "random=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_random_${BUDGET_LABEL}_seed42_control_gain.jsonl" \
  --input "semantic=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_semantic_${BUDGET_LABEL}_seed42_context_gain.jsonl" \
  --input "semantic=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_semantic_${BUDGET_LABEL}_seed42_control_gain.jsonl" \
  --input "datasculpt=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_datasculpt_original_${BUDGET_LABEL}_seed42_context_gain.jsonl" \
  --input "datasculpt=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_datasculpt_original_${BUDGET_LABEL}_seed42_control_gain.jsonl" \
  --input "high_precision_hard_only=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_high_precision_hard_only_${BUDGET_LABEL}_seed42_context_gain.jsonl" \
  --input "high_precision_hard_only=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_high_precision_hard_only_${BUDGET_LABEL}_seed42_control_gain.jsonl" \
  --input "hard_gate_soft_fill=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_hard_gate_soft_fill_${BUDGET_LABEL}_seed42_context_gain.jsonl" \
  --input "hard_gate_soft_fill=evaluation/outputs/qwen7b_${CONTEXT_LABEL}_hard_gate_soft_fill_${BUDGET_LABEL}_seed42_control_gain.jsonl" \
  --output-csv "evaluation/outputs/context_gain_${CONTEXT_LABEL}_method_comparison.csv" \
  --output-md "evaluation/outputs/context_gain_${CONTEXT_LABEL}_method_comparison.md"

cat "evaluation/outputs/context_gain_${CONTEXT_LABEL}_method_comparison.md"
```

同一方法的 dependency 文件和 control 文件使用相同 `NAME=PATH` 中的
`NAME`，汇总脚本会将它们组合，但不会把 control 记录混入 dependency
均值。正式比较前还必须确认各方法使用相同的评测 sample IDs、
base model、tokenizer、训练 active-token budget 和 seed。

## 15. 公开长上下文与代码 benchmark：8K 主测评与长度外推

本节不再从 `test_docs.jsonl` 构建自定义代码任务作为主结果，而是使用公开
LongBench 任务评测所有候选。`test_docs.jsonl`、test edges 和
`build_code_tasks.py` 仍可用于本项目内部机制分析，但不能与公开 benchmark
分数混在同一张主表中。

### 15.1 与 DataSculpt 重合的任务矩阵

| 类别 | 公开任务 | 本项目指标 |
|---|---|---|
| Few-shot classification | TREC | classification score |
| Retrieval QA | TriviaQA | QA F1 |
| Summarization | GovReport、QMSum、SAMSum | ROUGE-L |
| Reading comprehension | NarrativeQA、Qasper、HotPotQA、2WikiMultihopQA | QA F1 |
| Code completion | LCC、RepoBench-P | EditSim/code similarity |
| 8K synthetic retrieval | PassageRetrieval-en | retrieval score |
| 长度外推 | 140/300 K-V、Needle-in-a-Haystack | retrieval accuracy |

前五行与 DataSculpt 原论文公开 benchmark 名称重合。
`PassageRetrieval-en` 是 8K 主测评中的公开 synthetic retrieval；
K-V 和 Needle 单独测试训练长度以外的信息定位能力。

DataSculpt 原论文还评测：

```text
140 K-V pairs，约 11.2K
300 K-V pairs，约 24K
Needle-in-a-Haystack，最长 64K
HumanEval Pass@1
```

虽然训练窗口是 8K，Qwen2.5-Coder-7B 及其 LoRA adapter 仍可在模型原生
上下文范围内运行更长测试。因此 11.2K、24K 和 64K 测试保留，但必须标为
`length extrapolation`，与 8K 主测评分表报告。它们可以公平比较所有本地
8K 训练方法，却不能被描述成 DataSculpt 论文 16K/32K/64K 训练设置的严格
复现，也不能与 8K `PassageRetrieval-en` 混成一个平均分。

HumanEval 会执行模型生成的任意代码，必须在隔离容器内完成；在安全 runner
和 adapter 加载协议冻结前，HumanEval 标为 `pending_safe_runner`，不进入
当前主表。

### 15.2 冻结 LongBench 任务和 8K 截断规则

继续使用第 13 节固定的 `lm-evaluation-harness` 环境。先验证全部任务名：

```bash
BENCH_ROOT=evaluation/outputs/public_benchmarks
LONG_TASKS=longbench_trec,longbench_triviaqa,longbench_gov_report,longbench_qmsum,longbench_samsum,longbench_narrativeqa,longbench_qasper,longbench_hotpotqa,longbench_2wikimqa,longbench_lcc,longbench_repobench-p,longbench_passage_retrieval_en

"${BENCH_ROOT}/venvs/lm_eval/bin/lm-eval" validate \
  --tasks "${LONG_TASKS}"
```

本协议固定 `max_length=8192`。当前 harness 在生成时会先为任务配置中的
`max_gen_toks` 预留空间，再从左侧截断过长 prompt。因此这里的 8K 表示
“prompt + generation 的总 token 上限为 8192”，不是每个样本都有完整
8192-token 输入。这个截断规则必须写入论文和结果 manifest；不要把它描述为
LongBench 官方脚本的 middle truncation，也不要在某个模型上单独修改。

LongBench task config 当前读取公开数据镜像 `Xnhyacinth/LongBench`。正式运行
第一次下载完成后，保留 Hugging Face cache，并在
`evaluation/outputs/public_benchmarks/longbench_protocol.txt` 记录：

```text
lm-evaluation-harness commit
12 个 task name
dataset repo 与本地 cache fingerprint
max_length=8192
每个任务的 max_gen_toks
left truncation
不使用 chat template
batch_size=1
seed=42
```

### 15.3 正式评测全部候选

一次性运行完整 LongBench 任务：

```bash
bash <<'BASH'
set -euo pipefail

BENCH_ROOT=evaluation/outputs/public_benchmarks
LM_EVAL="${BENCH_ROOT}/venvs/lm_eval/bin/lm-eval"
MODEL=Qwen/Qwen2.5-Coder-7B
export HF_HOME="${BENCH_ROOT}/cache/huggingface"

TASKS=(
  longbench_trec
  longbench_triviaqa
  longbench_gov_report
  longbench_qmsum
  longbench_samsum
  longbench_narrativeqa
  longbench_qasper
  longbench_hotpotqa
  longbench_2wikimqa
  longbench_lcc
  longbench_repobench-p
  longbench_passage_retrieval_en
)

declare -A ADAPTERS=(
  [random]=training_server/outputs/qwen7b_8k_random_${BUDGET_LABEL}_seed42/final_adapter
  [semantic]=training_server/outputs/qwen7b_8k_semantic_${BUDGET_LABEL}_seed42/final_adapter
  [datasculpt_original]=training_server/outputs/qwen7b_8k_datasculpt_original_${BUDGET_LABEL}_seed42/final_adapter
  [high_precision_hard_only]=training_server/outputs/qwen7b_8k_high_precision_hard_only_${BUDGET_LABEL}_seed42/final_adapter
  [hard_gate_soft_fill]=training_server/outputs/qwen7b_8k_hard_gate_soft_fill_${BUDGET_LABEL}_seed42/final_adapter
)

for CANDIDATE in \
  base random semantic datasculpt_original \
  high_precision_hard_only hard_gate_soft_fill
do
  MODEL_ARGS="pretrained=${MODEL},tokenizer=${MODEL},dtype=bfloat16,max_length=8192,truncation=True,parallelize=True"
  if [[ "${CANDIDATE}" != base ]]; then
    test -f "${ADAPTERS[$CANDIDATE]}/adapter_config.json"
    MODEL_ARGS="${MODEL_ARGS},peft=${ADAPTERS[$CANDIDATE]}"
  fi

  "${LM_EVAL}" run \
    --model hf \
    --model_args "${MODEL_ARGS}" \
    --tasks "${TASKS[@]}" \
    --num_fewshot 0 \
    --batch_size 1 \
    --seed 42 \
    --check_integrity \
    --cache_requests \
    --log_samples \
    --output_path "${BENCH_ROOT}/results/${CANDIDATE}/longbench_8k"
done
BASH
```

这里的 `--num_fewshot 0` 不会删除 LongBench TREC/SAMSum task config
已经写入 prompt 的示例；它只防止 harness 在任务外再额外注入 few-shot
样本。任何候选都不能单独改变 task YAML、prompt、stop sequence、
`max_gen_toks` 或截断规则。

### 15.4 长度外推正式流程

K-V 和 Needle 不与 LongBench 8K 命令混跑。正式流程只有四步：

1. 固定公开生成器版本、tokenizer、seed、查询位置和 Needle depth。
2. 一次性生成 140 K-V、300 K-V 和最长 64K Needle 测试文件，记录
   dataset manifest 与 SHA-256。
3. base 和所有 adapter 读取完全相同的测试文件；分别设置足够容纳完整
   prompt 与生成结果的推理长度，禁止截断到 8K。
4. 分别报告 11.2K、24K、64K accuracy 及相对 base、random、DataSculpt
   的差值，不与 8K LongBench 指标求平均。

### 15.5 结果组织与论文表

不要只报告一个混合平均。先按单任务报告，再给出类别 macro average：

| Candidate | TREC | TriviaQA | GovReport | QMSum | SAMSum | NarrativeQA | Qasper | HotPotQA | 2WikiMQA | LCC | RepoBench-P | Passage Retrieval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base / random / semantic / DataSculpt / hard-only / hard-soft | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 | 待测 |

类别汇总分为：

```text
retrieval/classification: TREC、TriviaQA
summarization: GovReport、QMSum、SAMSum
reading: NarrativeQA、Qasper、HotPotQA、2WikiMQA
code: LCC、RepoBench-P
synthetic retrieval: PassageRetrieval-en 单独报告
```

同一类别内先把所有指标统一到 0–100，再对任务等权平均。不同类别不默认再求
一个总平均，因为 ROUGE-L、QA F1、classification score 和 EditSim 的含义
不同。每个方法同时报告：

```text
absolute score
delta vs base
delta vs random
delta vs DataSculpt baseline
mean ± standard deviation over training seeds
```

最终论文证据分为三层：

1. 公开通用 benchmark：第 13 节；
2. 公开 8K 长上下文与代码 benchmark，以及单列的长度外推结果：本节；
3. dependency-specific context gain：第 14 节。

自建 held-out code loss、cross-file completion、dependency retrieval 和
code needle 只作为补充机制实验，必须放在单独的 appendix 表，并明确标注
`project-constructed diagnostic set`；它们不能代替公开 benchmark，也不能
与 LongBench 分数直接求平均。

## 最后检查

- baseline packing 不需要 edges；
- dependency-aware packing 必须使用对应 split 的 merged edges；
- 训练只读取 packed JSONL；
- train、validation、test 不能共享 repo；
- packing 和训练必须使用同一个 tokenizer；
- 正式比较必须对齐 active training tokens；
- 公开 benchmark 的 harness commit、task config、dataset cache、prompt、
  截断规则和 sample 数必须对所有候选完全一致；
- MMLU、BBH、TyDiQA、TREC 的 zero/few-shot 设置必须与文档协议一致；
- LongBench 使用统一 8K 协议；11.2K/24K K-V 和 64K Needle 作为单独的
  length-extrapolation 表，不与 8K 指标混合；
- context gain 必须使用相同的 dependency/control 样本；
- HumanEval 在隔离 runner 冻结前标 `pending_safe_runner`，不能直接在训练
  服务器宿主环境执行模型生成代码；
- 自建 test loss 和代码任务只作补充诊断，不能混入公开 benchmark 主表；
- packing 和训练固定为 8K；评测包括 8K 主测评与 11.2K/24K/64K
  长度外推；
- 不只看 mean，还要同时看 CI、median、trimmed mean、positive rate 和
  specific margin；
- 生成数据、packed JSONL、日志和 checkpoint 不提交 Git。
