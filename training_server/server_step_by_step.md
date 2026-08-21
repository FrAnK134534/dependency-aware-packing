# 服务器分步运行手册

> 当前 Stage-C 覆盖配置（2026-08-22）：100M active tokens、8K、六卡、
> micro-batch 2、gradient accumulation 4、global sequences/update 48、
> seeds 42/43/44。本文较早的 1B/固定八卡示例是总实验设计参考，不能覆盖
> `configs/formal_stage_c_100m_8k.env` 和
> `configs/topology_6gpu_global48.env` 中的本轮冻结值。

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

这一步不能仅靠增加 CUDA 显存加速。当前四种方法分别由随机排序、repo
分桶、BM25 和 TF-IDF 构成，Qwen tokenizer 也由 CPU 上的 Hugging Face fast
tokenizer 执行。把 `semantic` 临时替换成 BGE-M3 dense embedding 会改变
baseline 定义，不能作为同一个方法的“GPU 版本”。正式提速方式是保留
`--method-workers 4`，让四个方法按 CPU 进程并行，同时设置
`--intra-method-workers 16`：四种方法的 document 截断与 token counting
使用保持输入顺序的线程；BM25 和 TF-IDF semantic 还会按 repo 分给最多 16
个进程，再按原始全局 anchor 顺序确定性合并。`random` 和 `same_repo` 的
全局排序/装箱仍保持串行，避免改变 baseline 定义。不要为这一步占用 GPU。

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
    --intra-method-workers 16 \
    --progress-heartbeat-seconds 60 \
    --max-tokens "${CONTEXT_TOKENS}" \
    --tokenizer Qwen/Qwen2.5-Coder-7B \
    --summary "packing_strategies/outputs/repo_main/${SPLIT}_${CONTEXT_TOKENS}_docs_only/summary.csv"
done
```

四种 baseline 会并行执行，每个方法内部最多使用 16 workers；实际进程数还受
repo 数量限制。缺少 repo metadata 或只有一个 repo 时，BM25/semantic 会安全
回退为原串行装箱，但 document 预处理仍使用线程。终端会为 `random`、
`same_repo`、`bm25`、`semantic` 各保留一行进度条，并在同一行切换
`read documents`、`prepare`、`BM25/TF-IDF index`、`repo pack`、`pack`、
`write windows` 和 `summarize` 阶段，不再只显示长期停在 `0/4` 的方法级
总进度。若 60 秒内没有方法结束，脚本仍会输出 `[PROGRESS]`，列出仍在运行的
方法和累计时间。某个方法失败时会明确输出方法名、输入和输出路径，并保留
其他已成功方法的结果以及 `summary.partial.csv`，但整个命令返回非零状态。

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

先确认 8 张卡均可见。本服务器显存充足，先把 FlagEmbedding 调用的
embedding batch size 设为 4；如果监控显示每张卡的峰值显存仍低于约 60%，
可以在正式生成前单独试 8。确定后 train 与 validation 必须使用相同 batch
size，不能在生成过程中改变：

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export DATASCULPT_DEVICES=cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7
export DATASCULPT_EMBEDDING_BATCH_SIZE=4
export DATASCULPT_EMBEDDING_MAX_LENGTH=8192
```

不要并发构建不同 split。BGE-M3 阶段会使用 8 张 GPU，
FAISS-HNSW/ISODATA 阶段主要使用 CPU 和主内存，进入后者时 GPU 利用率降低是
正常现象。正式 DataSculpt 固定使用 HNSW；将它替换为 GPU Flat/IVF 会改变
近邻搜索与聚类结果，因此不作为透明加速选项。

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

这两种方法的主要工作是读取 edge、CPU token counting、图邻接查找和确定性
贪心选点，不包含神经网络前向计算。它们保持 CPU 执行；将 edge score 搬到
GPU 的传输与调度开销通常大于计算收益，也没有必要占用训练 GPU。显存空闲是
预期现象，不代表命令没有运行。下面的 `--intra-method-workers 16` 会并行
document 预处理；dependency-aware 的图贪心装箱本身仍保持确定性串行执行。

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
    --intra-method-workers 16 \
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
    --intra-method-workers 16 \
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

### 12.5 训练中断或服务器断电后继续训练

训练默认每 `SAVE_STEPS=1000` 个 optimizer steps 保存一次 checkpoint：

```text
training_server/outputs/<run>/checkpoint-1000/
training_server/outputs/<run>/checkpoint-2000/
...
```

首先查看现有 checkpoint：

```bash
RUN_DIR="training_server/outputs/qwen7b_8k_hard_gate_soft_fill_${BUDGET_LABEL}_seed42"
find "${RUN_DIR}" -maxdepth 1 -type d -name 'checkpoint-*' -print | sort -V
```

如果使用 Hard-Gate Soft-Fill，断电或中断后直接重新进入项目目录，重新设置原来
的预算和上下文变量，然后执行：

```bash
export TARGET_ACTIVE_TOKENS=1000000000
export BUDGET_LABEL=1b
export CONTEXT_TOKENS=8192
export CONTEXT_LABEL=8k

MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE="packing_strategies/outputs/repo_main/train_${CONTEXT_TOKENS}_hard_soft/dependency_aware_hard_gate_soft_fill_${CONTEXT_TOKENS}.jsonl" \
VALIDATION_FILE="packing_strategies/outputs/repo_main/validation_${CONTEXT_TOKENS}_hard_soft/dependency_aware_hard_gate_soft_fill_${CONTEXT_TOKENS}.jsonl" \
OUTPUT_DIR="training_server/outputs/qwen7b_${CONTEXT_LABEL}_hard_gate_soft_fill_${BUDGET_LABEL}_seed42" \
RUN_NAME="qwen7b_${CONTEXT_LABEL}_hard_gate_soft_fill_${BUDGET_LABEL}_seed42" \
MAX_SEQ_LENGTH="${CONTEXT_TOKENS}" \
TARGET_ACTIVE_TOKENS="${TARGET_ACTIVE_TOKENS}" \
SEED=42 \
NPROC_PER_NODE=8 \
RESUME_FROM_CHECKPOINT=auto \
bash training_server/scripts/run_7b_8k_qlora.sh
```

其中：

```text
OUTPUT_DIR
```

必须和中断前完全相同。`RESUME_FROM_CHECKPOINT=auto` 会在该目录中寻找数字最大
且包含 `trainer_state.json` 的 checkpoint，然后恢复 LoRA 权重、优化器、
学习率调度器、训练 step、数据位置、随机状态和累计 active-token 数量。

如果不想自动选择，也可以把完整命令中的变量改成：

```bash
RESUME_FROM_CHECKPOINT="training_server/outputs/qwen7b_8k_hard_gate_soft_fill_1b_seed42/checkpoint-3000"
```

恢复成功时日志会出现：

```text
[RESUME] checkpoint=.../checkpoint-3000 step=3000/... active_tokens=...
[RESUME] configuration validated against .../training_budget.json
[TRAIN] begin step=3000/...
```

恢复时必须保持以下内容不变：

```text
MODEL
TRAIN_FILE
VALIDATION_FILE
OUTPUT_DIR
TARGET_ACTIVE_TOKENS
MAX_SEQ_LENGTH
NPROC_PER_NODE
MICRO_BATCH_SIZE
GRADIENT_ACCUMULATION_STEPS
LoRA 配置
SEED
```

如果这些设置导致新的 `max_steps` 或配置与原运行不同，脚本会报错退出，防止把
两次不同实验错误地拼接起来。checkpoint 之后、下一次保存之前完成的 steps 会
丢失；希望减少断电损失时可以在原始命令和恢复命令中都设置
`SAVE_STEPS=500`。

这里的断点续训与 `GRADIENT_CHECKPOINTING=1` 不同：前者用于服务器中断后的
恢复，后者只是用额外计算换取更低 GPU 显存。

## 13. 公开 benchmark：唯一通用能力护栏

公开主结果不再以本项目的 `test_docs.jsonl`、packing matrix 或统一
causal-LM loss 为中心。通用任务只保留 **MMLU zero-shot**，用于检查继续
训练是否明显破坏基模的一般知识与推理能力；它不是本项目方法有效性的主要
证据，也不与代码 benchmark 求混合平均。

### 13.1 固定协议与可比性边界

| 任务 | 协议 | 主要指标 | 角色 |
|---|---|---|---|
| MMLU | zero-shot | accuracy | 通用能力护栏 |

移除 BBH、TyDiQA、TREC 以及其他非代码任务，可以避免有限计算预算被与
“跨文件代码依赖学习”关系较弱的任务分散。DataSculpt 原论文中的通用任务
结果只作背景参照；本项目不会把这一套精简协议声称为原论文评测代码的严格
复现。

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
`--apply_chat_template`。MMLU 只在方法、训练预算和 checkpoint 选择规则
全部冻结后正式运行；不设置 `--limit` 或 `max_samples`。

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
  --tasks mmlu
```

如果目录已经存在，不要再次 clone；直接检查 `rev-parse HEAD` 是否等于
`HARNESS_COMMIT`。第一次正式运行会下载公开数据；运行后保留 Hugging Face
cache、harness commit、完整结果 JSON 和 sample log。不同方法不得更换
harness commit、dataset cache 或 task YAML。

### 13.3 MMLU：base 和所有 adapter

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
    --tasks mmlu \
    --num_fewshot 0 \
    --batch_size 1 \
    --seed 42 \
    --check_integrity \
    --cache_requests \
    --log_samples \
    --output_path "${BENCH_ROOT}/results/${CANDIDATE}/mmlu"
done
BASH
```

### 13.4 结果表与判断顺序

论文通用能力表只保留：

| Candidate | MMLU 0-shot | Δ vs base | Δ vs random | Δ vs DataSculpt | Seed |
|---|---:|---:|---:|---:|---:|
| base / random / semantic / DataSculpt / hard-only / hard-soft | 待测 | 待测 | 待测 | 待测 | 42 |

判断顺序：

1. 检查 base 与所有 adapter 的 task 数、sample 数、prompt 和 harness
   commit 是否一致。
2. 报告每个 adapter 相对 base、random 和 DataSculpt 的绝对分数差。
3. 多个训练 seed 分别完成同一公开评测，再报告 mean ± standard deviation。
4. 第 14 节代码 benchmark 是主要外部效果证据；第 15 节 context gain
   是最后的机制验证。
5. 原来的 `score_causal_lm_loss.py` 只保留为 held-out code
   建模诊断，不再进入公开 benchmark 主结果，也不需要先构建 test packing
   matrix。

## 14. 公开代码 benchmark：主要外部效果证据

本节只使用公开代码任务。所有候选必须使用相同的公开数据 revision、prompt、
截断规则、生成参数和官方 metric；`test_docs.jsonl`、packing matrix 与自建
代码题不能混入公开主表。

### 14.1 任务矩阵与证据角色

| 任务 | 主要能力 | 主要指标 | 结果角色 |
|---|---|---|---|
| RepoBench-P | 仓库级跨文件代码补全 | EditSim | 主结果 |
| CrossCodeEval | 跨文件代码上下文利用 | EM、EditSim、Identifier F1 | 主结果 |
| RepoQA | 长仓库中的目标函数定位与理解 | SNF accuracy | 主结果与长度外推 |
| LCC | 长代码补全 | EditSim | 支持结果 |
| HumanEval+ | 单函数代码功能正确性 | Pass@1 | 功能护栏 |

主结论优先看 RepoBench-P、CrossCodeEval 和 RepoQA，因为它们最直接检验
仓库级或跨文件上下文；LCC 检验长代码续写；HumanEval+ 只检查继续训练是否
破坏短程代码生成能力。五项指标逐项报告，不求一个混合总分。

### 14.2 LCC 与 RepoBench-P：本仓库可直接执行

两项任务继续使用第 13 节固定的 `lm-evaluation-harness`，总输入与生成长度
固定为 8192。先验证任务名：

```bash
BENCH_ROOT=evaluation/outputs/public_benchmarks
"${BENCH_ROOT}/venvs/lm_eval/bin/lm-eval" validate \
  --tasks longbench_lcc,longbench_repobench-p
```

再对 base 和全部 adapter 运行完整任务：

```bash
bash <<'BASH'
set -euo pipefail

BENCH_ROOT=evaluation/outputs/public_benchmarks
LM_EVAL="${BENCH_ROOT}/venvs/lm_eval/bin/lm-eval"
MODEL=Qwen/Qwen2.5-Coder-7B
export HF_HOME="${BENCH_ROOT}/cache/huggingface"

TASKS=(longbench_lcc longbench_repobench-p)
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
    --output_path "${BENCH_ROOT}/results/${CANDIDATE}/code_completion_8k"
done
BASH
```

当前 harness 会为 `max_gen_toks` 预留空间后从左侧截断过长 prompt，所以
manifest 必须记录 harness commit、数据 fingerprint、任务 YAML、
`max_length=8192`、各任务 `max_gen_toks` 和截断方向。

### 14.3 CrossCodeEval：跨文件补全主测评

使用 `amazon-science/cceval` 官方数据、prompt 构建和 metric，冻结官方
repository commit 与四种语言数据 revision。正式流程为：

1. 对每个候选分别生成官方 `baseline`（无跨文件上下文）和
   `retrieval w/ ref.`（带跨文件上下文）两套预测，prompt 与 retrieved
   files 对所有候选完全相同。
2. 生成统一使用 greedy decoding、相同 stop sequence、相同 8K 上限；不得
   为某个方法单独调 retrieval 数量或 prompt 模板。
3. 用官方脚本计算 EM、EditSim 和 Identifier F1，并额外报告
   `retrieval w/ ref. - baseline`，但不把该差值与第 15 节的
   loss-based context gain 混为同一个指标。
4. Python 作为主表；只有对应语言进入了训练语料时，Java、TypeScript 和 C#
   才进入扩展表。

当前 PEFT 生成入口为 `evaluation/scripts/run_crosscodeeval_peft.py`。Stage-C
冻结 `amazon-science/cceval` commit
`40c68d2b7ca2a8eae95d901ac80e6a540a84a53d`，Python baseline 文件为
`line_completion.jsonl`，`retrieval w/ ref.` 必须使用
`line_completion_oracle_unixcoder_cosine_sim.jsonl`。`rg1` 文件是用当前文件
内容查询的普通 retrieval，不能标成 `w/ ref.`。脚本会验证文件名、工具
commit、prompt hash、adapter hash、tree-sitter library hash 和预测覆盖率。
base 与 PEFT 的单样本 schema/metric 冒烟均已通过；单样本分数只证明链路可
运行，不能进入结果表。正式运行不传 `--load-in-4bit`，即使用 BF16。

### 14.4 RepoQA：代码长上下文与长度外推

使用 EvalPlus 官方 RepoQA 的 `searching needle function` 任务。所有方法
共用相同 repository snapshot、needle target、prompt 和 metric。分别在
8K、16K、32K、64K code-context size 上运行：

- 8K 是与训练长度对齐的主结果；
- 16K、32K、64K 单列为代码长度外推；
- 超过 8K 的测试不截断回 8K，也不与 8K 分数求平均；
- PEFT adapter 若需先合并为临时完整模型，所有候选使用同一合并脚本和
  dtype，合并产物只放在 gitignored 的 `evaluation/outputs/`。

RepoQA 的价值在于它仍是代码仓库任务，同时可以回答“8K 训练后的 adapter
能否在模型原生上下文范围内外推”这一问题，因此原来的通用 K-V、Needle 和
PassageRetrieval-en 全部删除。

当前 RepoQA 入口分为两步：

1. `evaluation/scripts/prepare_repoqa_tasks.py` 调用官方
   `make_code_context`，使用冻结的 CodeLlama tokenizer 只构建一次任务；
2. `evaluation/scripts/run_repoqa_peft.py` 让 base 和所有 PEFT adapter 读取
   同一任务 JSONL，再调用官方 `compute_score`。

Stage-C 冻结 EvalPlus RepoQA v0.1.2 commit
`88480ee01180ef97a83df891e022a07df0abebd6`、数据版本 `2024-04-20` 和 500
条五语言任务。正式 8K 任务文件必须由 completed manifest 证明
`task_count=500`、`code_context_size=8192` 且 SHA-256 一致。这里的 8192 是
官方 CodeLlama tokenizer 的 code-context budget；Qwen 聊天模板后的真实
输入 token 数另记在每条预测和 manifest 中，不把两者混称为同一个长度。

三种子正式入口为：

```bash
CORE_QUEUE_PID=<core-evaluation-pid> \
REPOQA_TASK_PID=<repoqa-task-builder-pid> \
bash evaluation/scripts/run_100m_stage_c_external_code_benchmarks_queue.sh
```

该队列只使用 GPU 0–5，等待现有 core benchmark 完成后再启动，支持按不可变
manifest 恢复。汇总由
`evaluation/scripts/run_100m_stage_c_external_summary_watcher.sh` 接力，输出
absolute score、delta vs base、三种子 mean±SD 和 paired cluster-bootstrap
CI。8K 主结果完成并通过 100M 总门控前，不启动 16K/32K 扩展；Qwen 当前
原生上限为 32K，64K 必须先冻结统一 RoPE 策略，不能静默外推。

### 14.5 HumanEval+：功能正确性护栏

使用 EvalPlus 的 HumanEval+ 完整测试和官方 Pass@1。固定 greedy decoding、
prompt、stop sequence、EvalPlus version、dataset hash 和生成数。模型生成
代码只能在官方 Docker/隔离 runner 中执行，不能直接在训练服务器宿主环境
运行。安全 runner 与 PEFT/合并模型协议冻结前记为
`pending_safe_runner`，不得用 HumanEval 原版或少量样本临时替代。

### 14.6 汇总与判断顺序

| Candidate | RepoBench-P | CrossCodeEval | RepoQA 8K | LCC | HumanEval+ | Seed |
|---|---:|---:|---:|---:|---:|---:|
| base / random / semantic / DataSculpt / hard-only / hard-soft | 待测 | 待测 | 待测 | 待测 | 待测 | 42 |

另建 RepoQA 16K/32K/64K 长度外推表。每个任务都报告 absolute score、
delta vs base、delta vs random、delta vs DataSculpt，以及多训练 seed 的
mean ± standard deviation。判断顺序是：

1. 先确认候选使用完全相同的样本、prompt、工具 commit 和生成配置；
2. 先看三个跨文件/仓库级主任务，再看 LCC 与 HumanEval+ 护栏；
3. 不跨指标求总平均，也不把长度外推与 8K 主结果混合；
4. 公共代码 benchmark 证明外部任务效果，第 15 节再验证提升是否确实来自
   对 dependency context 的利用。

## 15. 最终机制测评：dependency context gain

公开 benchmark 完成后，最后再用本项目冻结的 dependency/control 样本回答：
代码 benchmark 的变化是否伴随模型对真实依赖上下文的利用增强。该测评是
机制证据，不替代第 14 节的公开代码任务，也不与公开指标求平均。

### 15.1 一次性构建公用输入

下面两个文件只构建一次，所有候选必须读取完全相同的 sample IDs：

```bash
mkdir -p evaluation/outputs/repo_main

python evaluation/scripts/build_dependency_validation.py \
  --documents dataset_preparation/datasets/repo_main/splits/test_docs.jsonl \
  --edges dependency_graph/generated_graphs/repo_main/splits/test_edges.jsonl \
  --output evaluation/outputs/repo_main/dependency_test.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B

python evaluation/scripts/build_context_gain_controls.py \
  --documents dataset_preparation/datasets/repo_main/splits/test_docs.jsonl \
  --edges dependency_graph/generated_graphs/repo_main/splits/test_edges.jsonl \
  --output evaluation/outputs/repo_main/context_gain_test_controls.jsonl \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --max-examples-per-control 200
```

`dependency_test.jsonl` 保存真实 dependency pair；
`context_gain_test_controls.jsonl` 保存 `same_group_non_edge` 和
`random_cross_group` 两类负控。构建完成后记录两个文件的 SHA-256、样本数、
relation 分布和 tokenizer revision；正式比较期间不得重建。test split 不得
参与训练、checkpoint 选择、阈值调节或方法筛选。

### 15.2 对 base 和全部 adapter 打分

```bash
bash <<'BASH'
set -euo pipefail

MODEL=Qwen/Qwen2.5-Coder-7B
CONTEXT_TOKENS=8192
CONTEXT_LABEL=8k
BUDGET_LABEL=${BUDGET_LABEL:-1b}
DEP_INPUT=evaluation/outputs/repo_main/dependency_test.jsonl
CTRL_INPUT=evaluation/outputs/repo_main/context_gain_test_controls.jsonl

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
  if [[ "${CANDIDATE}" == base ]]; then
    OUTPUT_STEM="evaluation/outputs/qwen7b_${CONTEXT_LABEL}_base_seed42"
    SCORE_ARGS=(
      python evaluation/scripts/score_dependency_validation.py
      --model "${MODEL}"
    )
  else
    test -f "${ADAPTERS[$CANDIDATE]}/adapter_config.json"
    OUTPUT_STEM="evaluation/outputs/qwen7b_${CONTEXT_LABEL}_${CANDIDATE}_${BUDGET_LABEL}_seed42"
    SCORE_ARGS=(
      python evaluation/scripts/score_dependency_validation.py
      --model "${MODEL}"
      --adapter "${ADAPTERS[$CANDIDATE]}"
    )
  fi

  "${SCORE_ARGS[@]}" \
    --input "${DEP_INPUT}" \
    --output "${OUTPUT_STEM}_context_gain.jsonl" \
    --max-seq-length "${CONTEXT_TOKENS}" \
    --bf16

  "${SCORE_ARGS[@]}" \
    --input "${CTRL_INPUT}" \
    --output "${OUTPUT_STEM}_control_gain.jsonl" \
    --max-seq-length "${CONTEXT_TOKENS}" \
    --bf16
done
BASH
```

每个样本计算：

```text
context_gain = loss_without_dependency - loss_with_dependency
```

正值表示加入候选上下文后目标文档的 token-level loss 降低。base 也必须运行，
从而区分基模已有能力与继续训练带来的变化。

### 15.3 汇总全部候选

```bash
bash <<'BASH'
set -euo pipefail

CONTEXT_LABEL=8k
BUDGET_LABEL=${BUDGET_LABEL:-1b}
SUMMARY_ARGS=()

for CANDIDATE in \
  base random semantic datasculpt_original \
  high_precision_hard_only hard_gate_soft_fill
do
  if [[ "${CANDIDATE}" == base ]]; then
    OUTPUT_STEM="evaluation/outputs/qwen7b_${CONTEXT_LABEL}_base_seed42"
  else
    OUTPUT_STEM="evaluation/outputs/qwen7b_${CONTEXT_LABEL}_${CANDIDATE}_${BUDGET_LABEL}_seed42"
  fi
  SUMMARY_ARGS+=(
    --input "${CANDIDATE}=${OUTPUT_STEM}_context_gain.jsonl"
    --input "${CANDIDATE}=${OUTPUT_STEM}_control_gain.jsonl"
  )
done

python evaluation/scripts/summarize_context_gain.py \
  "${SUMMARY_ARGS[@]}" \
  --output-csv "evaluation/outputs/context_gain_${CONTEXT_LABEL}_method_comparison.csv" \
  --output-md "evaluation/outputs/context_gain_${CONTEXT_LABEL}_method_comparison.md"

cat "evaluation/outputs/context_gain_${CONTEXT_LABEL}_method_comparison.md"
BASH
```

同一候选的 dependency 与 control 文件使用相同 `NAME=PATH` 中的 `NAME`；
汇总脚本会组合展示，但不会把 control 样本混入 dependency 均值。

### 15.4 判定规则

至少同时检查：

| 指标 | 作用 |
|---|---|
| Mean 与 bootstrap 95% CI | 平均增益及其稳定性 |
| Median、5% trimmed mean | 排除少数极端样本主导 |
| Positive rate | 改善覆盖面 |
| Relation breakdown、macro relation mean | 哪些 dependency 类型有效 |
| Specific margin | dependency mean 减 `same_group_non_edge` mean |
| Random-control margin | dependency mean 减 `random_cross_group` mean |

表中的 bootstrap CI 是“单个候选的 mean 是否稳定高于 0”，不是候选之间的
显著性检验。只有 hard-only 或 hard-soft 在相同 sample IDs 上相对 base、
random 和 DataSculpt 的**配对 gain 差值**也做 bootstrap，且差值 CI 高于
0，同时 positive rate 与 specific margin 的方向一致，才能把结果解释为
“更会利用具体 dependency context”。当前汇总脚本尚未输出配对差值 CI；
补齐该统计前只能写“描述性均值更高”，不能写“显著优于”。如果公开代码
benchmark 提高而 specific margin 没有提高，也只能说代码任务效果改善，
不能把原因归为 dependency-aware packing。

最终论文证据顺序固定为：

1. 第 13 节 MMLU：通用能力是否退化；
2. 第 14 节公开代码 benchmark：外部任务是否改善；
3. 第 15 节 context gain：改善是否与 dependency 利用机制一致。

自建 held-out code loss 或自建代码任务只能进入 appendix，并标注
`project-constructed diagnostic set`。

## 最后检查

- baseline packing 不需要 edges；
- dependency-aware packing 必须使用对应 split 的 merged edges；
- 训练只读取 packed JSONL；
- train、validation、test 不能共享 repo；
- packing 和训练必须使用同一个 tokenizer；
- 正式比较必须对齐 active training tokens；
- 公开 benchmark 的 harness commit、task config、dataset cache、prompt、
  截断规则和 sample 数必须对所有候选完全一致；
- 唯一通用任务是 MMLU zero-shot，不与代码指标求平均；
- 代码主结果使用 RepoBench-P、CrossCodeEval、RepoQA、LCC 和
  HumanEval+，不再运行其他非代码 benchmark；
- LCC 与 RepoBench-P 使用统一 8K 协议；RepoQA 的 16K/32K/64K
  length-extrapolation 单独报告，不与 8K 指标混合；
- HumanEval+ 在隔离 runner 冻结前标 `pending_safe_runner`，不能直接在训练
  服务器宿主环境执行模型生成代码；
- context gain 放在公开 benchmark 之后，并且所有候选必须使用相同的
  dependency/control 样本；
- 自建 test loss 和代码任务只作补充诊断，不能混入公开 benchmark 主表；
- packing 和训练固定为 8K；更长评测只作为 RepoQA 代码长度外推；
- 不只看 mean，还要同时看 CI、median、trimmed mean、positive rate 和
  specific margin；
- 生成数据、packed JSONL、日志和 checkpoint 不提交 Git。
