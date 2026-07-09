# 隐式 Dependency 构建方案与当前项目状态汇报

## 1. 汇报结论

当前项目已经不是单纯的初始设想，已经实现了从真实代码仓库构建文档、构建显式 dependency graph、运行多种 packing baseline、统计 packing 指标、构建 context-gain validation、以及预留服务器训练入口的完整本地流程。

但是，目前项目中的 `loss(B alone) - loss(A + B)` 主要用于**训练后或验证阶段的 context-gain 测评**，还没有被用于**训练数据构建阶段的大规模隐式 dependency 发现**。

下一步如果希望增强方法创新性，可以把 dependency graph 从当前的“显式规则图”扩展为三层图：

```text
Layer 1: high-precision explicit dependency
Layer 2: semantic / metadata / weak-structure candidate dependency
Layer 3: model-verified implicit dependency by loss reduction
```

其中第三层就是本报告重点：先用便宜方法召回候选文档对，再用模型计算 `loss(B alone) - loss(A + B)`，只把真正能降低 B 预测 loss 的候选对转成隐式 dependency edge。

这会把项目从“规则 dependency-aware packing”进一步推进到：

> 使用结构证据和模型 loss 共同验证上下文依赖的 dependency-aware packing。

## 2. 当前项目已经完成的内容

### 2.1 数据集构建已经完成

当前主数据集是：

```text
data/processed/repo_main_v1/
```

根据 `DATASET_CARD.md`，它包含：

```text
50 个真实 Python repo
7374 个 documents
215877 条 dependency edges
32578 条 strong edges
183299 条 weak edges
```

文档类型包括：

```text
source
test
docs
config
example
readme
script
```

数据已经按 repo 划分为：

```text
train
validation
test
```

这一步很重要，因为如果按单文件切分，会让同一个 repo 的高度相关文件同时出现在训练集和验证集，导致评测泄漏。当前项目已经使用 repo-level split，适合作为后续训练和评测的基础。

### 2.2 显式 dependency graph 已经实现

当前代码已经支持多种显式和弱结构边。

显式 strong relations 包括：

```text
import_relation
test_source_relation
readme_code_relation
docs_code_relation
config_script_relation
example_code_relation
hyperlink_relation
```

弱结构 relations 包括：

```text
same_directory
same_repo
same_document
same_collection
section_neighbor
same_domain
```

核心实现位置：

```text
src/dapacking/dependency.py
src/dapacking/edges.py
src/dapacking/edge_filter.py
src/dapacking/relation_config.py
scripts/data/build_dependency_edges.py
scripts/data/filter_dependency_edges.py
```

目前主论文 setting 已经收缩到高精度显式依赖：

```text
configs/relations/main_high_precision.yaml
```

默认主关系是：

```text
import_relation
test_source_relation
hyperlink_relation
```

这一步的意义是：先保证主实验依赖边足够可解释、可审计、低噪声，再把 README/docs/example 这类容易误判的关系放到 full graph 或附录实验中。

### 2.3 Packing 方法和消融已经实现

项目已经实现了以下 packing baseline：

```text
random
length_aware
same_repo
bm25
semantic
datasculpt_lite
dependency_aware_v2_token_fit
dependency_aware_v2_strong_first
dependency_aware_strong_edges_only
dependency_aware_high_precision_only
dependency_aware_high_precision_random_order
dependency_aware_high_precision_reverse_order
```

核心实现位置：

```text
src/dapacking/packers.py
scripts/run_packing.py
scripts/run_packing_matrix.py
```

其中当前最重要的方法是：

```text
dependency_aware_high_precision_only
```

它只使用高精度 relation 进行 dependency scoring，再用同 repo / collection 的文档做 token-fit filler，避免窗口利用率过低。

顺序消融也已经实现：

```text
dependency_aware_high_precision_only
dependency_aware_high_precision_random_order
dependency_aware_high_precision_reverse_order
```

这三个方法选择同一组 docids，只改变窗口内部顺序，用来回答：

> 收益到底来自“把相关文档放在一起”，还是来自“把依赖文档按 causal LM 更容易学习的顺序放好”？

### 2.4 Packing 指标已经实现

当前指标统计包括：

```text
token_utilization
truncation_rate
avg_docs_per_window
semantic_similarity
redundant_pair_rate
dependency_score
avg_order_dependency
edge_coverage
weighted_edge_coverage
strong_edge_coverage
weighted_strong_edge_coverage
weak_edge_coverage
weighted_weak_edge_coverage
same_repo_pair_ratio
```

核心实现位置：

```text
src/dapacking/stats.py
scripts/summarize_packing.py
scripts/analysis/check_packing_fairness.py
```

本地 validation 结果已经显示：

```text
dependency_aware_v2_strong_first
```

在 matched utilization 的情况下，strong edge coverage 相比 BM25、semantic、DataSculpt-lite 更高。

high-precision validation 结果也显示：

```text
dependency_aware_high_precision_only:
  strong_edge_coverage = 0.3432
  avg_order_dependency = 0.2293

bm25:
  strong_edge_coverage = 0.1686
  avg_order_dependency = 0.0369

datasculpt_lite:
  strong_edge_coverage = 0.1450
  avg_order_dependency = 0.0233
```

并且同样 doc 集合下：

```text
dependency order avg_order_dependency = 0.2293
random order avg_order_dependency     = 0.0770
reverse order avg_order_dependency    = 0.0050
```

这说明目前至少在离线 packing 结构指标上，dependency-aware ordering 是有效的。

### 2.5 Context-gain 测评工具已经实现

项目已经实现了：

```text
dependency(A -> B) = loss(B alone) - loss(A + B)
```

对应文件：

```text
scripts/evaluation/build_dependency_validation.py
scripts/evaluation/score_dependency_validation.py
src/dapacking/validation.py
```

当前流程是：

1. 从已有 dependency edges 中抽样。
2. 构造 validation record。
3. 对每条边构造两个输入：

```text
context_without_dependency = B 的 header
context_with_dependency    = A 的内容 + bridge text + B 的 header
target_text                = B 的正文
```

4. 模型 forward 两次。
5. 只计算 B 正文部分的 loss。
6. 输出：

```text
loss_without_dependency
loss_with_dependency
context_gain = loss_without_dependency - loss_with_dependency
```

实现中 context 部分会被 mask 成 `-100`，不参与 loss：

```text
labels = [-100] * len(context_ids) + target_ids
```

所以它量化的是：

> 给定 A 作为前文后，模型预测 B 是否变得更容易。

### 2.6 当前尚未完成的部分

目前还没有完成：

```text
1. 用 Qwen/Qwen2.5-Coder-7B tokenizer 做最终 packing freeze。
2. 用 high-precision relation filtering 控制主实验边质量。
3. 用 DataSculpt-original 做正式 baseline。
4. 在 8 卡 NVLink 服务器上完成 QLoRA smoke run 和正式训练。
5. 用训练后的模型正式计算 context gain / RepoBench / long-context validation loss。
6. 用 loss reduction 反向参与 dependency graph 构建。
```

第 6 点就是本报告提出的下一步方法增强方向。

## 3. 为什么需要隐式 dependency 构建

当前显式规则 dependency 的优点是：

```text
可解释
便宜
可审计
实现稳定
适合代码仓库主实验
```

但它也有明显限制：

```text
1. 只能捕捉显式结构关系。
2. 对普通技术文档、网页、论文、说明文档不一定有足够结构信号。
3. README/docs/example 这类规则容易有噪声。
4. 很多真正有帮助的上下文关系不是 import 或 hyperlink，而是概念、定义、背景、前置知识、实现细节之间的隐性依赖。
```

例如：

```text
A: 文档解释了 retry policy 的设计原则
B: 源码实现了 RetryConfig 和 backoff logic
```

它们之间可能没有 import，也没有明确 hyperlink，但 A 可能明显帮助模型理解 B。

再例如：

```text
A: 技术文档中的 API 参数解释
B: tutorial 中的调用示例
```

这可能没有强结构边，但 A 能帮助 B 的预测。

因此，隐式 dependency 的意义是：

> 不只依赖显式结构线索，而是用模型本身的预测难度变化来验证 A 是否真的能帮助 B。

这会让方法更接近“上下文是否有用”的核心问题，而不是停留在“文本是否相似”或“路径是否相近”。

## 4. 隐式 dependency 的核心定义

对两个文档片段 A 和 B，定义：

```text
gain(A -> B) = loss(B alone) - loss(A + B)
```

其中：

```text
loss(B alone)
```

表示模型只看到 B 的 header 或少量元信息时，对 B 正文的平均 token loss。

```text
loss(A + B)
```

表示模型先看到 A，再看到 B 的 header，对 B 正文的平均 token loss。

如果：

```text
gain(A -> B) > 0
```

说明 A 降低了模型预测 B 的难度。

如果：

```text
gain(A -> B) ~= 0
```

说明 A 对 B 没有明显帮助。

如果：

```text
gain(A -> B) < 0
```

说明 A 可能是噪声，甚至干扰模型预测 B。

这个定义有三个重要性质：

### 4.1 它是有方向的

通常：

```text
gain(A -> B) != gain(B -> A)
```

例如 README 可能帮助理解 source，但 source 不一定帮助预测 README。

这正好符合 causal LM 的训练机制：前文影响后文，而不是无序共现。

### 4.2 它是模型相关的

不同模型可能得到不同的 gain。

所以构建隐式 dependency 时必须明确：

```text
使用哪个 base model
使用哪个 tokenizer
使用哪个 max_seq_length
使用哪个 prompt/template
```

为了避免训练后模型反过来污染训练数据构建，建议：

```text
构建隐式边：使用训练前 base model
评测 context gain：使用训练后 fine-tuned model
```

这样可以避免循环论证。

### 4.3 它不能全量两两计算

如果有 7374 个文档，全量有向文档对数量大约是：

```text
7374 * 7373 ~= 5436 万
```

每一对都要做两次 forward，计算成本不可接受。

所以隐式 dependency 不能直接全量计算，必须采用：

```text
candidate recall -> loss-reduction scoring -> filtering -> edge merge
```

## 5. 建议的三层 dependency graph

后续方法可以整理为三层图。

### 5.1 Layer 1: 高精度显式依赖

来源：

```text
import_relation
test_source_relation
hyperlink_relation
config_script_relation, if enabled in an expanded relation config
```

特点：

```text
高精度
可解释
成本低
适合作为主论文 setting
```

用途：

```text
主实验 dependency-aware packing
context-gain validation
context-gain validation
```

### 5.2 Layer 2: 候选依赖

来源：

```text
BM25 top-k
semantic top-k
same repo / same collection
same directory
same document / neighboring section
shared symbols / shared API names
docs mention target path or target symbol
```

特点：

```text
召回率高
精度不稳定
成本低
适合作为隐式 dependency 的候选池
```

这层本身不直接作为强 dependency 结论，只是问：

> 哪些 A-B pair 值得进一步用模型 loss 验证？

### 5.3 Layer 3: 模型验证的隐式依赖

来源：

```text
对 Layer 2 候选计算 gain(A -> B)
```

保留条件可以是：

```text
gain(A -> B) > threshold
positive_gain_rate reliable
target_tokens >= min_target_tokens
not too redundant
not same file duplicate
```

输出 relation：

```text
implicit_loss_reduction_relation
```

这层是后续方法创新的重点，因为它把 dependency 从“结构猜测”推进到“模型验证的上下文收益”。

## 6. 具体实现方案

### 6.1 新增模块

建议新增：

```text
src/dapacking/implicit.py
```

负责隐式 dependency 的核心逻辑：

```text
CandidatePair
ImplicitDependencyConfig
build_implicit_candidates
score_context_gain
normalize_context_gain
make_implicit_edge
```

也可以拆成两个模块：

```text
src/dapacking/implicit_candidates.py
src/dapacking/loss_dependency.py
```

第一版为了简单，可以先放在一个 `implicit.py`。

### 6.2 新增脚本

建议新增：

```text
scripts/data/build_implicit_dependency_edges.py
```

它的输入：

```text
--documents data/processed/repo_main_v1/splits/train_docs.jsonl
--explicit-edges data/processed/repo_main_v1/splits/train_edges_high_precision.jsonl
--model Qwen/Qwen2.5-Coder-7B
--tokenizer Qwen/Qwen2.5-Coder-7B
--output data/processed/repo_main_v1/splits/train_edges_implicit.jsonl
--candidate-output data/processed/repo_main_v1/splits/train_implicit_candidates.jsonl
--max-candidates-per-target 20
--max-source-tokens 1024
--max-target-tokens 1024
--max-seq-length 8192
--min-gain 0.02
```

它的输出：

```text
train_implicit_candidates.jsonl
train_edges_implicit.jsonl
```

候选格式：

```json
{
  "source_docid": "repo:docs/retry.md",
  "target_docid": "repo:src/retry.py",
  "candidate_source": "bm25+same_repo",
  "candidate_score": 0.73,
  "metadata": {
    "repo": "repo",
    "source_type": "docs",
    "target_type": "source"
  }
}
```

隐式边格式：

```json
{
  "source_docid": "repo:docs/retry.md",
  "target_docid": "repo:src/retry.py",
  "relation": "implicit_loss_reduction_relation",
  "weight": 0.18,
  "metadata": {
    "labels": ["implicit_loss_reduction_relation"],
    "loss_without_dependency": 2.41,
    "loss_with_dependency": 2.23,
    "context_gain": 0.18,
    "normalized_gain": 0.18,
    "candidate_source": "bm25+same_repo",
    "model": "Qwen/Qwen2.5-Coder-7B",
    "tokenizer": "Qwen/Qwen2.5-Coder-7B",
    "max_source_tokens": 1024,
    "max_target_tokens": 1024,
    "prompt_template_version": "implicit_dep_v1"
  }
}
```

### 6.3 候选召回实现

不能全量两两计算，所以第一步要生成候选。

建议第一版候选来源如下：

```text
1. same_repo 内的 BM25 top-k
2. same_repo 内的 semantic top-k
3. explicit high-precision edges 的 one-hop neighbors
4. docs/readme/config/example 到 source/test 的 metadata candidates
5. same_document / section_neighbor for non-code documents
```

为了避免候选爆炸，设置硬限制：

```text
max_candidates_per_target = 20
max_candidates_per_source = 50
max_documents_per_group = cap
```

候选召回应该按 target 组织：

```text
for target B:
    retrieve top-k possible sources A
```

因为最终问题是：

> 哪些 A 可以帮助预测 B？

而不是单纯“哪些文档相似”。

### 6.4 Loss-reduction scoring 实现

现有 `score_dependency_validation.py` 已经有 `_target_loss()`，可以复用思想，但需要改造成可批量处理候选 pair 的构边脚本。

核心逻辑：

```python
loss_without = target_loss(
    context=target_header(B),
    target=target_text(B),
)

loss_with = target_loss(
    context=document_block(A) + bridge_text + target_header(B),
    target=target_text(B),
)

gain = loss_without - loss_with
```

为了节省计算：

```text
loss(B alone)
```

可以对每个 target B 只计算一次，然后缓存。

如果 B 有 20 个候选 A，不应该重复算 20 次 `loss(B alone)`。

缓存格式：

```text
target_docid -> loss_without_dependency
```

然后只对每个候选 A 计算 `loss(A + B)`。

### 6.5 Score 归一化

原始 gain 是平均 token loss 的差值，可能有正有负。建议转成稳定的边权。

第一版可以用：

```text
normalized_gain = max(0, gain)
```

再做截断：

```text
weight = min(normalized_gain, max_gain_cap)
```

比如：

```text
max_gain_cap = 1.0
```

也可以用 sigmoid：

```text
weight = sigmoid(gain / temperature)
```

但第一版不建议复杂化。最清晰的是：

```text
if gain <= min_gain:
    discard
else:
    weight = min(gain, 1.0)
```

为了论文解释更稳定，建议同时记录原始 gain，不只记录归一化 weight。

### 6.6 与显式 dependency graph 合并

新增脚本：

```text
scripts/data/merge_dependency_edges.py
```

或者在 `build_implicit_dependency_edges.py` 里提供：

```text
--merge-with-explicit
--merged-output
```

合并后的图可以有三种版本：

```text
train_edges_high_precision.jsonl
train_edges_implicit.jsonl
train_edges_explicit_plus_implicit.jsonl
```

这样后续实验可以直接比较：

```text
explicit-only
implicit-only
explicit+implicit
```

### 6.7 Packing 方法扩展

新增 packing methods：

```text
dependency_aware_implicit_loss_only
dependency_aware_explicit_plus_implicit
semantic_loss_rerank
bm25_loss_rerank
```

其中：

```text
dependency_aware_implicit_loss_only
```

只使用 `implicit_loss_reduction_relation`。

```text
dependency_aware_explicit_plus_implicit
```

同时使用 high-precision explicit relations 和 implicit loss-reduction relations。

```text
semantic_loss_rerank
```

先用 semantic 找候选，再用 loss reduction 边重新排序。

```text
bm25_loss_rerank
```

先用 BM25 找候选，再用 loss reduction 边重新排序。

这几个方法能回答非常关键的问题：

> 隐式 dependency 是不是比纯 semantic 相似度更能指导 packing？

## 7. 推荐实验设计

### 7.1 离线 packing 对比

先不训练模型，只看 packing 结构指标。

比较方法：

```text
same_repo
bm25
semantic
datasculpt_lite
dependency_aware_high_precision_only
dependency_aware_implicit_loss_only
dependency_aware_explicit_plus_implicit
```

主要指标：

```text
token_utilization
truncation_rate
semantic_similarity
redundant_pair_rate
explicit strong_edge_coverage
implicit_edge_coverage
avg_order_dependency
same_repo_pair_ratio
```

预期：

```text
explicit_plus_implicit
```

应该在不明显牺牲 utilization 的情况下，提高 dependency coverage 和 order dependency。

### 7.2 Context-gain 验证

构建三组 validation：

```text
explicit dependency edges
implicit loss-reduction edges
same_group_non_edge controls
random_cross_group controls
```

预期顺序：

```text
explicit dependency gain
或 implicit dependency gain
  > same_group_non_edge gain
  > random_cross_group gain
```

这可以避免导师或审稿人质疑：

> 你是不是只是把同 repo 文档放在一起？

### 7.3 训练后验证

服务器训练时，建议主表不要一下子铺太大。可以先做：

```text
same_repo
datasculpt_lite 或 DataSculpt-original
dependency_aware_high_precision_only
dependency_aware_explicit_plus_implicit
```

如果算力允许，再加：

```text
dependency_aware_implicit_loss_only
dependency_aware_high_precision_random_order
dependency_aware_high_precision_reverse_order
```

训练后评测：

```text
long-context validation loss
dependency-sensitive context gain
RepoBench / cross-file retrieval-completion
passkey / needle as probes
```

核心比较：

> explicit_plus_implicit 是否比 explicit-only 和 semantic/DataSculpt baseline 更好。

## 8. 工程实现路线

### Phase A: 本地实现候选生成

目标：

```text
不跑大模型，只生成候选 A-B pairs。
```

新增：

```text
src/dapacking/implicit.py
scripts/data/build_implicit_dependency_candidates.py
tests/test_implicit_candidates.py
```

验收：

```text
1. 每个 target 最多 top-k 个 candidate source。
2. 不生成 self pair。
3. 不跨 validation/test 泄漏。
4. BM25 / semantic / metadata candidate_source 被记录。
5. 输出 JSONL 可复现，seed 固定。
```

### Phase B: 实现 loss-reduction scorer

目标：

```text
把现有 score_dependency_validation.py 的 target-loss 逻辑扩展到候选边构建。
```

新增：

```text
scripts/data/build_implicit_dependency_edges.py
```

功能：

```text
1. 读取 candidates。
2. 加载 base model 和 tokenizer。
3. 缓存 loss(B alone)。
4. 计算 loss(A + B)。
5. 输出 implicit edges。
```

验收：

```text
1. toy model / tiny fixture 可以跑通。
2. target loss 只计算 B，不计算 A。
3. gain <= threshold 的候选被丢弃。
4. 输出 edge metadata 包含 model、tokenizer、loss、gain、candidate_source。
```

### Phase C: 小规模真实数据 smoke

目标：

```text
在 repo_main_v1 validation 或一个小 split 上跑 100-500 个 candidate pairs。
```

命令示例：

```bash
python scripts/data/build_implicit_dependency_edges.py \
  --documents data/processed/repo_main_v1/splits/validation_docs.jsonl \
  --candidates data/processed/repo_main_v1/splits/validation_implicit_candidates.jsonl \
  --model Qwen/Qwen2.5-Coder-7B \
  --tokenizer Qwen/Qwen2.5-Coder-7B \
  --output data/processed/repo_main_v1/splits/validation_edges_implicit.jsonl \
  --max-pairs 500 \
  --max-source-tokens 1024 \
  --max-target-tokens 1024 \
  --max-seq-length 8192 \
  --min-gain 0.02
```

如果本地没有 GPU，可以把这一步放到服务器上做。

### Phase D: 合并 graph 并跑 packing

生成：

```text
validation_edges_explicit_plus_implicit.jsonl
train_edges_explicit_plus_implicit.jsonl
```

然后跑：

```bash
python scripts/run_packing_matrix.py \
  --input data/processed/repo_main_v1/splits/validation_docs.jsonl \
  --edges data/processed/repo_main_v1/splits/validation_edges_explicit_plus_implicit.jsonl \
  --output-dir data/processed/repo_main_v1/packed/validation_8192_explicit_plus_implicit \
  --methods bm25,semantic,datasculpt_lite,dependency_aware_high_precision_only,dependency_aware_explicit_plus_implicit \
  --max-tokens 8192 \
  --tokenizer simple \
  --summary data/processed/repo_main_v1/packed/validation_8192_explicit_plus_implicit/summary.csv
```

### Phase E: 服务器训练

上服务器前，必须固定：

```text
base model
tokenizer
candidate generation config
loss scoring model
min_gain threshold
max_source_tokens
max_target_tokens
implicit edge file hash
packing output hash
```

正式训练只改变 packing method，不改变模型、tokenizer、context length、token budget、LoRA/QLoRA 配置。

## 9. 需要注意的风险

### 9.1 计算成本

loss-reduction scoring 成本高，不能全量两两算。

应对：

```text
top-k candidate recall
cache loss(B alone)
限制 max_source_tokens / max_target_tokens
先 validation smoke，再 train full
优先服务器 GPU 执行
```

### 9.2 模型偏置

隐式 dependency 是模型相关的。某个 base model 认为 A 帮助 B，不一定代表所有模型都这样。

应对：

```text
明确记录 scoring model
主实验使用同一个 base model
不要用训练后的模型构建训练图
可以用另一个模型做 robustness check
```

### 9.3 循环论证

如果先训练一个 dependency-aware 模型，再用它计算 dependency，再证明 dependency-aware 好，就会有循环问题。

应对：

```text
构图使用训练前 base model
评测使用训练后 model
train/validation/test graph 分开构建
不要用 validation/test 的 gain 反向调 train packing
```

### 9.4 语义相似伪依赖

semantic 相似不等于 dependency。两个文档可能都讲 authentication，但互相没有帮助。

应对：

```text
loss-reduction threshold
negative controls
negative controls
redundancy penalty
same_group_non_edge comparison
```

### 9.5 B 太短或太长

target B 如果太短，loss 不稳定；如果太长，计算成本太高且可能截断关键信息。

应对：

```text
min_target_tokens
max_target_tokens
记录 truncation metadata
按 source_type 分析 gain
```

## 10. 方法层面的论文价值

加入隐式 dependency 后，论文故事可以升级为：

```text
1. 显式 dependency:
   使用代码/文档/网页中的结构证据构建可审计 dependency graph。

2. 隐式 dependency:
   使用 model loss reduction 验证候选上下文是否真的能帮助预测目标文档。

3. Packing objective:
   在固定 context length 和 token budget 下，优先把高收益、有方向的 dependency 放进训练窗口，并保持较高 utilization。

4. Empirical validation:
   通过 context gain、negative controls、order ablation、RepoBench 和训练后 validation loss 验证方法收益。
```

这比单纯说“我用 dependency 规则做 packing”更强，因为它把 dependency 从显式规则扩展为：

> 可解释结构证据 + 模型可验证上下文收益。

## 11. 向导师汇报时的建议说法

可以这样讲：

> 目前项目已经实现了基于显式结构关系的 dependency-aware packing，包括真实 repo 数据集构建、dependency graph、packing baseline、指标统计和 context-gain 测评入口。现在 `loss(B alone) - loss(A+B)` 已经能作为验证工具计算某条依赖边是否真的带来上下文收益。

然后说明下一步：

> 下一步我想把这个 loss reduction 从“评测工具”进一步扩展成“隐式 dependency 构建工具”。具体做法不是全量两两计算，而是先用 BM25、semantic、metadata、same-repo 等便宜方法召回候选 A-B pair，再用 base model 计算 `loss(B alone) - loss(A+B)`，只保留正收益且超过阈值的 pair 作为 `implicit_loss_reduction_relation`。

最后强调实验价值：

> 这样可以形成三层 dependency graph：高精度显式依赖、弱结构/语义候选、模型验证的隐式依赖。后续训练时可以比较 explicit-only、implicit-only、explicit+implicit、semantic/DataSculpt baseline，验证模型验证过的 dependency 是否比单纯语义相似更能指导 long-context packing。

## 12. 建议的下一步交付物

优先级从高到低：

```text
P0: 新增 implicit candidate builder
P0: 新增 loss-reduction implicit edge builder
P0: 在 toy fixture 上写单元测试
P1: 在 repo_main_v1 validation 上跑 100-500 对 smoke
P1: 合并 explicit+implicit graph，跑 packing matrix
P1: 在 validation split 上生成 implicit edge smoke 结果
P2: 上服务器用 Qwen tokenizer/base model 跑 train split implicit scoring
P2: 用 explicit+implicit packing 进入 8 卡 QLoRA smoke run
```

如果时间有限，建议先完成：

```text
candidate builder + 500 pair validation smoke + implicit edge summary
```

这已经足够向导师证明：

> 隐式 dependency 不是停留在概念上，而是可以被候选召回、模型 loss 验证、JSONL 边输出、packing matrix 对比和负控验证的一整套可执行方法。
