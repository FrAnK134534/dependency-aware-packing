# 当前 100M 实验完整流程与结果快照

> 状态日期：2026-08-22
>
> 角色：当前已执行实验的事实记录、复现实验入口和结果边界
>
> 适用范围：`Qwen/Qwen2.5-Coder-7B`、8K context、20M 筛选与
> 100M active-token Stage-C、seeds 42/43/44

## 1. 这份文档回答什么

本项目要回答的问题是：在模型、tokenizer、上下文长度、训练 token
预算和优化设置固定时，改变训练文档的 packing 方法，能否提升模型使用跨文件
依赖上下文的能力。

当前实验已经跑通从仓库文档到公开 benchmark 的完整链路：

```text
固定仓库数据
  -> Document JSONL
  -> 按 repository 切分 train / validation / test
  -> 构建 hard / soft dependency graph
  -> 为每种方法生成独立 8K packed JSONL
  -> packing 公平性检查
  -> 固定 100M active-token 的 6-GPU QLoRA
  -> 固定公开 benchmark
  -> dependency context-gain 与负对照
  -> 汇总、诊断和下一轮方法筛选
```

当前阶段的准确结论是：**实验工程框架已经能够产生可信的受控比较；原
`dependency_aware_hard_gate_soft_fill` 没有超过 BM25 和 semantic，不能直接
扩展到 300M。20M 筛选中只有 target-motif 正确顺序候选通过进入 100M 的门槛，
但它是否真正有效仍必须等待 full-corpus、三随机种子 Stage-C 结果。**

## 2. 事实来源与复现边界

当前最终结果来自服务器：

```text
host: lab-server
workspace: /home/jingqi/temp/dependency-aware-packing
conda environment: packing
server HEAD: f79b85e
```

服务器工作树在实验期间仍以 `f79b85e` 为基线并包含未提交实验产物；当前
Stage-C 的必要实现、配置、队列、官方 benchmark 适配器和测试已审计并同步到
GitHub 分支 `codex/experiment-workflow-report`。因此：

- 本文记录实际使用的配置、输入输出和结果；
- GitHub 当前分支可复现 target-motif 窗口、same-documents 顺序消融、六卡
  global-48 QLoRA、核心评测以及 CrossCodeEval/RepoQA 正式评测；
- 服务器结果的 provenance 仍以输入 hash、脚本 hash、工具 commit、模型
  revision 和各输出 manifest 为准，不能只引用服务器的 dirty HEAD；
- 生成数据、模型 checkpoint、benchmark cache 和结果文件保持 gitignored，
  不上传 GitHub。

不要把历史 1B/固定 8 卡计划与本轮已经完成的 100M/global-48 结果混在一起。

## 3. 固定实验对象

### 3.1 数据

本轮服务器冻结后的 split 规模为：

| split | Document 数量 |
|---|---:|
| train | 326,262 |
| validation | 40,091 |
| test | 44,984 |

切分单位是 repository，而不是单个文件，目的是避免同一仓库同时进入训练集和
测试集。核心路径：

```text
dataset_preparation/datasets/repo_main/splits/train_docs.jsonl
dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl
dataset_preparation/datasets/repo_main/splits/test_docs.jsonl
```

每个 Document 应保留 `repo`、`path`、`source_type`、`collection`、
`document_id`、URL 和 license 等 provenance。正式运行前需保存源列表、仓库
revision、split 文件和 packed JSONL 的 SHA-256。

### 3.2 模型与训练控制

本轮实际冻结配置：

```text
model/tokenizer: Qwen/Qwen2.5-Coder-7B
context length: 8192
training budget: 100,000,000 active tokens per method
seed: 42
world size: 6
per-device micro batch: 2
gradient accumulation: 4
global sequences per optimizer step: 6 x 2 x 4 = 48
optimizer: adamw_torch
learning rate: 2e-4
scheduler: linear
LoRA rank/alpha/dropout: 16 / 32 / 0.05
LoRA modules: q/k/v/o/gate/up/down projections
base weights: 4-bit QLoRA; compute: BF16
```

卡数只属于执行拓扑，不属于实验变量。跨卡数比较必须保持：

```text
global_sequences_per_step
active-token budget
model and tokenizer
optimizer and LR schedule
LoRA configuration
seed and data hashes
```

本轮使用的 global-48 拓扑可写成：

```text
4 GPUs x micro 2 x accumulation 6 = 48
6 GPUs x micro 2 x accumulation 4 = 48
8 GPUs x micro 2 x accumulation 3 = 48
```

恢复 checkpoint 时不能更换 world size、micro batch、accumulation、数据路径或
训练预算。

## 4. 完整执行流程

### 步骤 0：工作区与 provenance 检查

进入服务器唯一允许的实验目录并激活环境：

```bash
cd /home/jingqi/temp/dependency-aware-packing
conda activate packing
pwd
python -c 'import sys; print(sys.executable)'
git status --short --branch
git rev-parse --short HEAD
```

记录仓库状态而不是自动清理。所有删除操作必须单独获得用户批准。

### 步骤 1：下载并冻结仓库

活动脚本位于：

```text
dataset_preparation/scripts/download_repositories.py
dataset_preparation/scripts/create_document_dataset.py
dataset_preparation/scripts/measure_dataset_tokens.py
dataset_preparation/scripts/split_dataset.py
```

必须先冻结 repository revision，再生成 `documents.jsonl`。token 数量使用目标
Qwen tokenizer 测量，不能用字符数或其他 tokenizer 代替。

### 步骤 2：按 repository 切分

输入是完整 Document JSONL，输出是固定的 train/validation/test 文件。切分
完成后至少检查：

- 三个 split 都非空；
- repository group 互不重叠；
- 文档字段和 license provenance 没有丢失；
- split 文件的 hash 已记录。

### 步骤 3：先构建不依赖 graph 的 baseline

以下方法可以直接从 split Document 生成窗口：

```text
random
same_repo
bm25
semantic
datasculpt_original
```

普通 baseline 使用：

```text
packing_strategies/scripts/run_packing_matrix.py
```

DataSculpt 先完成 tokenizer segmentation、BGE-M3 embedding、FAISS-HNSW、
ISODATA 和 additive allocation，再输出普通 packed JSONL。当前正式构建状态：

| split | windows | controlled training eligible |
|---|---:|:---:|
| train | 126,472 | true |
| validation | 14,849 | true |

它已经具备训练输入，但本轮还没有 DataSculpt 100M checkpoint，因此不能出现在
本轮公开 benchmark 主表。

### 步骤 4：按 split 构建 dependency graph

活动入口：

```text
dependency_graph/scripts/build_dependency_edges.py
dependency_graph/scripts/build_soft_dependency_edges.py
dependency_graph/scripts/merge_dependency_edges.py
dependency_graph/scripts/report_graph_quality.py
```

流程必须是：

```text
train docs -> train hard/soft/merged edges
validation docs -> validation hard/soft/merged edges
test docs -> test hard/soft/merged edges
```

不能在完整数据上先构图再切分，否则 graph 可能跨 split 泄漏。

### 步骤 5：构建 dependency-aware 窗口

本轮主方法：

```text
dependency_aware_hard_gate_soft_fill
```

当前实现过程：

```text
选择 hard out-degree 较高的 anchor
  -> 添加 hard neighbor
  -> 添加 soft neighbor
  -> token-fit 填充到目标利用率
  -> 尽量让 source 出现在 target 之前
```

训练与 validation 必须读取各自 split 的 merged edges。输出路径示例：

```text
packing_strategies/outputs/repo_main/train_8192_hard_soft/
packing_strategies/outputs/repo_main/validation_8192_hard_soft/
```

### 步骤 6：训练前公平性检查

运行 `evaluation/scripts/check_packing_fairness.py`，至少比较：

```text
total tokens
average active tokens/window
token utilization
truncation
average documents/window
semantic similarity
redundancy
same-repo ratio
hard/soft coverage and ordering
```

本轮 train packing 的关键数据：

| method | windows | avg tokens | utilization | avg docs |
|---|---:|---:|---:|---:|
| random | 84,150 | 6,491.6 | 0.7924 | 3.877 |
| same_repo | 83,595 | 6,534.7 | 0.7977 | 3.903 |
| BM25 | 68,632 | 7,959.4 | 0.9716 | 4.754 |
| semantic | 68,982 | 7,919.0 | 0.9667 | 4.730 |
| dependency-aware | 68,603 | 7,962.8 | 0.9720 | 4.756 |

BM25、semantic 和 dependency-aware 的窗口长度和利用率接近，适合作为本轮
最重要的强基线比较。random/same_repo 窗口更短，必须额外检查 optimizer
steps，不能只看总 active tokens。

### 步骤 7：100M QLoRA 训练

每个方法使用独立的 `TRAIN_FILE`、`VALIDATION_FILE` 和 `OUTPUT_DIR`，其他设置
保持一致。启动器入口：

```text
training_server/scripts/run_7b_8k_qlora.sh
```

启动前必须确认 output 目录不会与其他实验混用；训练后检查：

```text
training_budget.json
final_adapter/
training.log
```

`training_budget.json` 的验收字段：

```text
status = completed
world_size = 6
per_device_train_batch_size = 2
gradient_accumulation_steps = 4
budget.global_sequences_per_step = 48
budget.target_active_tokens = 100000000
actual_active_tokens
actual_budget_delta_ratio
budget_match = true
```

最终有效 active-token 结果：

| method | optimizer steps | actual active tokens | budget match |
|---|---:|---:|:---:|
| random | 321 | 100,369,765 | true |
| same_repo corrected | 321 | 99,968,772 | true |
| BM25 | 262 | 100,189,855 | true |
| semantic | 263 | 99,992,536 | true |
| dependency-aware | 262 | 100,137,982 | true |

这里暴露了一个次要混杂：random/same_repo 因窗口更短，在相同 active-token
预算下得到更多 optimizer updates。它不影响 BM25、semantic 与
dependency-aware 三者之间的主要结论，但下一轮需同时冻结 optimizer token
batch 或按 active-token 进度驱动 scheduler。

### 步骤 8：公开 benchmark

有效公开评测 manifest：

```text
evaluation/outputs/public_benchmarks/manifests/100m_seed42_generationfix.json
```

固定协议：

```text
harness commit: f4d4b3de3ee6741a7151a9fe74945ee515262f4c
tasks: MMLU, LongBench LCC, LongBench RepoBench-P
zero-shot
batch size: 1
seed: 42
code generation max_new_tokens: 64
chat template: disabled
```

旧结果标签 `100m_seed42_integrityfix` 作废，因为模型的
`generation_config.max_new_tokens=2048` 覆盖了任务的 64-token 上限。有效结果
只使用 `100m_seed42_generationfix`。

当前公开结果：

| method | MMLU | LCC | RepoBench-P |
|---|---:|---:|---:|
| base | 0.672625 | 0.431400 | 0.170780 |
| random | 0.670845 | **0.507780** | 0.258060 |
| same_repo | 0.671486 | 0.443400 | 0.199500 |
| BM25 | 0.671058 | 0.474080 | 0.249780 |
| semantic | **0.672625** | 0.486280 | **0.264160** |
| dependency-aware | 0.670845 | 0.440420 | 0.208820 |

dependency-aware 相对 base：

```text
MMLU: -0.001780
LCC: +0.009020
RepoBench-P: +0.038040
```

但相对 semantic：

```text
MMLU: -0.001780
LCC: -0.045860
RepoBench-P: -0.055340
```

因此只能说 continued training 有效果，不能说 dependency-aware 优于强 packing
baseline。

### 步骤 9：dependency context-gain 与负对照

所有候选在相同的 dependency/control sample IDs 上评分。`context_gain` 定义：

```text
loss_without_dependency - loss_with_dependency
```

本轮 1,387 条 dependency records、77 个 repository 的均值：

| method | context gain |
|---|---:|
| base | 0.037752 |
| random | 0.021460 |
| same_repo | 0.023687 |
| BM25 | 0.024456 |
| semantic | 0.024838 |
| dependency-aware | 0.025383 |

dependency-aware 相对 semantic 的配对 repo-cluster delta 为 `+0.001345`，CI 为
`[+0.000329, +0.002745]`。但是 dependency-aware 的 same-group non-edge gain
为 `0.033807`，高于真实 dependency gain `0.025383`。这表示微小的 context
gain 优势缺乏 dependency specificity，不能单独证明模型学会了依赖机制。

### 步骤 10：结果归档与判定

每轮必须保留：

```text
dataset and packed-input hashes
training_budget.json
adapter path and checkpoint status
evaluation manifest
raw per-sample predictions/scores
summary CSV/Markdown
invalid/superseded run reason
```

主结论必须区分：

1. 训练是否完成；
2. 是否优于 base；
3. 是否优于 BM25/semantic/DataSculpt；
4. 改善是否能归因于 dependency-aware packing。

本轮只满足前两项的一部分，不满足第三、第四项。

## 5. 当前完成与未完成状态

### 已完成

- repository-level split；
- random、same_repo、BM25、semantic、dependency-aware 8K packing；
- DataSculpt train/validation 正式窗口；
- 五种 packing 方法的 100M/seed42 训练；
- base 加五个 adapter 的 MMLU、LCC、RepoBench-P；
- 六个模型的 dependency context-gain 与负对照；
- 公开评测 generation-length 修复后的最终重跑。
- 两轮 20M 方法筛选与相同样本评测：high-precision 顺序假设未通过，
  target-motif 正确顺序是唯一获准进入 100M 的候选；
- CrossCodeEval 官方 baseline/oracle 和 RepoQA 8K/500-task 数据冻结、哈希记录、
  base/PEFT 单样本冒烟；
- Stage-C full-corpus 构建、六卡三随机种子训练、核心评测、外部正式评测和汇总
  的接力队列；
- 上述 Stage-C 队列引用的 packer、关系配置、完整性验证、跨卡拓扑解析、统计
  汇总脚本和回归测试已同步到 GitHub 分支。

### 运行中或尚未完成

- full-corpus target-motif 正确/随机/反向窗口的构建和逐候选完整性验证；
- Stage-C 的 15 个 100M checkpoint：五种方法乘 seeds 42/43/44，其中已验证的
  semantic/BM25 seed42 会复用，其余按六卡 global-48 拓扑运行；
- CrossCodeEval、RepoQA 正式全量分数（当前等待 Stage-C checkpoints）；
- HumanEval+ 隔离安全 runner；
- 100M 总门控后的最终机制判定；
- DataSculpt 被用户明确排除在当前这轮 Stage-C 之外，不属于当前队列的缺失项。

## 6. 当前决策

当前实验框架保留，不推倒重来。20M 筛选已经完成：high-precision 候选没有
满足正确顺序优于相同文件随机/反向顺序的门槛；target-motif 正确顺序是唯一
进入正式 100M 的候选。当前 Stage-C 固定矩阵为：

```text
semantic
bm25
target_motif_correct
target_motif_random
target_motif_reverse
seeds: 42, 43, 44
```

只有 `target_motif_correct` 在三随机种子上稳定优于相同文件的随机/反向顺序，
同时优于 semantic/BM25，并在公开代码任务和 dependency-specific control 上
给出一致证据，才进入 300M；否则回到方法设计，不用更大预算放大不确定结果。

## 7. 相关文档

- [实验设计](experiment_design.md)
- [方法改进路线](method_improvement_roadmap.md)
- [技术细节](technical_details_guide.md)
- [Pipeline I/O](pipeline_io_guide.md)
- [服务器逐步手册](../training_server/server_step_by_step.md)
- [通俗方法诊断](current_method_diagnosis_and_improvement.md)
