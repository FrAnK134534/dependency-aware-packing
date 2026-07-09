# Dependency-Aware Packing 当前方法、实验设计与服务器执行报告

## 0. 报告目的

这份报告用于说明当前项目已经做到哪里、核心方法到底是什么、为什么要设计 dependency、hard / soft dependency 如何定义和得到、实验如何设计、数据集是否具有代表性、隐式 dependency 后续如何补齐，以及如何在 8 卡 NVLink 服务器上继续训练和评测。

本文不是单纯的初始设想。当前项目已经完成了本地 pre-training freeze 前的大部分工程闭环：

```text
真实 repo 数据集
-> Document JSONL
-> dependency_edges.jsonl
-> high-precision edge filtering
-> packing baseline matrix
-> packing metrics
-> context-gain validation 入口
-> 服务器 QLoRA 训练入口
```

但是，目前还没有完成正式 8 卡训练，也还没有把 `loss(B alone) - loss(A+B)` 前移为训练数据构建阶段的隐式 dependency 发现工具。这两点是后续最关键的工作。

## 1. 理论部分：为什么设计 Dependency

### 1.1 研究问题

本项目研究的问题是：

> 在固定模型、固定 tokenizer、固定 context length、固定训练 token budget 的条件下，只改变长上下文训练样本的 packing 策略，模型是否能更好地学习跨文档依赖？

这里的重点不是“训练一个更大的模型”，也不是“让窗口更长”。真正的研究对象是：

```text
训练样本里的文档应该如何组合和排序。
```

普通 long-context adaptation 往往只关心：

```text
窗口够不够长
token 有没有填满
文档是否同 topic
文本是否语义相似
```

但这些问题没有直接回答：

> 前文 A 是否真的能帮助模型理解或预测后文 B？

Dependency-aware packing 的核心想法就是把这个问题显式化。

### 1.2 为什么仅靠长窗口不够

长上下文窗口变长，不代表模型一定能学会利用上下文。

例如一个 8192-token 训练窗口可以有两种构造方式：

```text
窗口 1:
随机文件 A
随机文件 B
随机 README
随机 config

窗口 2:
README
config
train.py
model.py
test_model.py
```

两个窗口都可能很长，也都能把 token 填满，但训练信号完全不同。

第二个窗口更有价值，因为其中存在可学习的跨文档关系：

```text
README 解释项目功能
config 定义训练参数
train.py 读取 config
model.py 定义模型
test_model.py 验证 model.py
```

对于 causal language model 来说，训练时模型总是用前文预测后文。如果前文中存在对后文有帮助的信息，那么这个训练窗口就更可能让模型学习到长上下文利用能力。

因此，本项目把 packing 目标从：

```text
把窗口填满
```

推进到：

```text
把有依赖关系的文档按合适顺序放进窗口，并尽量保持窗口利用率。
```

### 1.3 Dependency 的直观定义

项目中 dependency 的含义是：

```text
A -> B 表示 A 可能帮助模型理解或预测 B。
```

它有三个关键特点。

第一，它是有方向的：

```text
README -> source code
source code -> test
API doc -> usage example
paper definition section -> later method section
```

方向很重要，因为 causal LM 只能利用当前位置之前的上下文。A 能帮助 B，不代表 B 也能帮助 A。

第二，它是跨文档或跨片段的：

```text
file -> file
section -> section
doc page -> linked page
config -> script
```

这正好对应长上下文训练最应该学习的能力。

第三，它应该可量化：

```text
不是口头说“有关”，而是能变成 edge、weight、coverage、context gain。
```

## 2. Hard Dependency 与 Soft Dependency

为了让方法既可解释又可扩展，建议把 dependency 分成两类：

```text
hard dependency
soft dependency
```

这里的 hard / soft 不是说“绝对正确 / 绝对不确定”，而是表示证据来源不同。

### 2.1 Hard Dependency

Hard dependency 指有显式结构证据支持的依赖关系。

在代码仓库中，典型 hard dependency 包括：

```text
import_relation:
  A import B 或 B import A，说明文件之间存在代码依赖。

test_source_relation:
  test 文件测试 source 文件，例如 tests/test_model.py -> src/model.py。

hyperlink_relation:
  文档或网页显式链接到目标文件、页面或 anchor。

config_script_relation:
  script 显式读取 config，或 workflow/config 显式调用 script。
```

在技术文档、论文、网页中，hard dependency 可以包括：

```text
citation_relation:
  论文或文档显式引用另一篇论文、DOI、标题或 bibkey。

api_doc_usage_relation:
  API 文档和 usage/example/tutorial 之间有显式 API 调用关系。

definition_usage_relation:
  前面定义了术语，后面显式使用该术语。

equation_or_figure_reference_relation:
  正文显式引用公式、图、表。
```

Hard dependency 的特点：

```text
可解释
可规则化
计算成本低
适合作为主论文 setting
```

当前主实验为了降低噪声，只使用 high-precision hard dependency：

```text
import_relation
test_source_relation
hyperlink_relation
```

配置文件是：

```text
configs/relations/main_high_precision.yaml
```

README/docs/example 相关规则虽然已经实现，但因为噪声可能更高，目前不作为主结论关系，而是放到 full graph / appendix / case study 中。

### 2.2 Hard Dependency 如何得到

当前项目中的 hard dependency 主要通过规则和元数据得到。

数据先被处理成统一的 `Document`：

```json
{
  "docid": "repo:src/model.py",
  "content": "...",
  "metadata": {
    "repo": "repo",
    "path": "src/model.py",
    "source_type": "source",
    "language": "python"
  }
}
```

然后在文档之间构建有向边：

```json
{
  "source_docid": "repo:src/model.py",
  "target_docid": "repo:tests/test_model.py",
  "relation": "test_source_relation",
  "weight": 0.9,
  "metadata": {
    "labels": ["test_source_relation"],
    "evidence": "..."
  }
}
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

最终边权可以写成：

```text
\hat{w}_hard(A -> B)
= sum_{r in R_hard} w_r * I_r(A, B)
```

其中：

```text
w_r:
  relation 本身的先验重要性。

I_r(A, B):
  如果 A 和 B 之间存在 relation r，则为 1，否则为 0。
```

### 2.3 Soft Dependency

Soft dependency 指没有稳定显式结构证据，但有可能存在上下文帮助关系的依赖。

它可能来自：

```text
BM25 词法相关
semantic embedding / TF-IDF cosine 相似
同 repo / 同目录 / 同章节
共享 symbol / API / concept
loss reduction 验证
```

Soft dependency 的核心不是“两个文档像不像”，而是：

> A 是否真的帮助模型预测 B？

最关键的定义是：

```text
gain(A -> B) = loss(B alone) - loss(A + B)
```

其中：

```text
loss(B alone):
  模型只看到 B 的 header 或极少元信息时，对 B 正文的平均 token loss。

loss(A + B):
  模型先看到 A，再看到 B 的 header 时，对 B 正文的平均 token loss。
```

如果：

```text
gain(A -> B) > 0
```

说明 A 让模型预测 B 更容易，A 对 B 有上下文帮助。

如果：

```text
gain(A -> B) <= 0
```

说明 A 没有帮助，甚至可能是噪声。

当前项目已经实现了这个计算作为评测工具：

```text
scripts/evaluation/build_dependency_validation.py
scripts/evaluation/score_dependency_validation.py
src/dapacking/validation.py
```

但它还没有用于训练数据构建阶段的 soft dependency graph 构建。后续需要把它前移。

### 2.4 Soft Dependency 如何得到

不能对所有文档两两计算 loss reduction，因为成本太高。

以当前 `repo_main_v1` 为例，它有 7374 个文档，全量有向文档对大约是：

```text
7374 * 7373 ~= 5436 万
```

每个 pair 至少需要计算 `loss(A+B)`，成本不可接受。

所以 soft dependency 应采用两阶段构建：

```text
cheap candidate recall
-> expensive loss-reduction verification
```

第一阶段用便宜方法召回候选：

```text
same_repo + BM25 top-k
same_repo + semantic top-k
same_directory / same_parent
docs/readme/config/example -> source/test
已有 hard edge 的 one-hop neighbor
```

第二阶段只对候选 pair 计算：

```text
gain(A -> B) = loss(B alone) - loss(A + B)
```

然后保留：

```text
gain(A -> B) > threshold
```

的 pair，输出为：

```text
implicit_loss_reduction_relation
```

这就是后续真正要实现的 soft dependency 构建方法。

## 3. 核心方法与论文公式

### 3.1 方法名称

当前主方法可以命名为：

```text
High-Precision Dependency-Aware Packing
```

如果加入 soft dependency 后，可以升级为：

```text
Verified Dependency-Aware Packing
```

二者区别是：

```text
High-Precision Dependency-Aware Packing:
  hard dependency graph
  + order-aware packing
  + token-fit filler

Verified Dependency-Aware Packing:
  hard dependency graph
  + model-verified soft dependency graph
  + order-aware packing
  + token-fit filler
```

### 3.2 优化目标

设：

```text
D = {d_1, d_2, ..., d_n}
```

是文档集合。

一个 packed training window 是一个有序文档序列：

```text
S = [d_1, d_2, ..., d_k]
```

最大 context length 为：

```text
L
```

可行解集合为：

```text
X = {S | tokens(S) <= L}
```

核心目标可以写成：

```text
max_{S in X} J(S)
= alpha * D_hard(S)
+ beta  * D_soft(S)
+ gamma * U(S)
- lambda * R(S)
- mu     * T(S)
```

其中：

```text
D_hard(S):
  窗口内部 hard dependency 的 order-aware utility。

D_soft(S):
  窗口内部 soft dependency 的 order-aware utility。

U(S):
  token utilization，窗口是否被充分利用。

R(S):
  redundancy penalty，窗口内部是否过度重复。

T(S):
  truncation penalty，是否因为塞窗口导致大量截断。
```

直观解释：

> 我们希望窗口里有更多有方向、有证据、可学习的依赖；同时窗口不能太空，不能过度重复，也不能大量截断。

### 3.3 Order-Aware Dependency Utility

由于 causal LM 只能用前文预测后文，所以 dependency 不能只看“是否共现”，还要看“顺序是否正确”。

当前项目中的实现更接近下面这个形式：

```text
D_order(S)
= 1 / (|S|-1) * sum_{j=2..|S|} max_{i<j} \hat{w}(d_i -> d_j)
```

含义是：

```text
对每个后文档 d_j，看它前面是否存在某个 d_i 能帮助它。
如果有，且边权高，则该位置得到更高 dependency utility。
```

如果要在论文里写得更“优化目标”一些，也可以使用饱和覆盖形式：

```text
C(d_j | S)
= 1 - exp(- sum_{i<j} \hat{w}(d_i -> d_j))
```

然后：

```text
D_order(S)
= 1 / (|S|-1) * sum_{j=2..|S|} C(d_j | S)
```

这个形式的好处是：

```text
多条前置依赖可以共同提供帮助；
但帮助会饱和，避免重复塞很多相似文档刷分。
```

当前代码是 greedy approximation，不是精确求全局最优。论文中可以诚实表述为：

> We define a multi-objective packing objective and implement a deterministic greedy approximation.

### 3.4 Hard 和 Soft 的边权

Hard edge 权重：

```text
\hat{w}_hard(A -> B)
= sum_{r in R_hard} w_r * q_r * I_r(A, B)
```

Soft edge 权重：

```text
\hat{w}_soft(A -> B)
= norm(max(0, gain(A -> B)))
```

其中：

```text
gain(A -> B)
= loss(B alone) - loss(A + B)
```

如果希望把 semantic candidate 也放进 soft score，可以写成：

```text
\hat{w}_soft(A -> B)
= eta * semantic_score(A, B)
+ zeta * norm(max(0, gain(A -> B)))
```

但是建议主方法不要直接把 semantic score 当 dependency 结论。更稳妥的做法是：

```text
semantic / BM25 只负责召回候选；
loss reduction 负责验证候选是否真的有上下文收益。
```

这样可以清楚地区分：

```text
semantic similarity:
  文档是否相似。

implicit dependency:
  A 是否真的降低 B 的预测 loss。
```

## 4. 实验设计

### 4.1 实验总流程

完整实验流程如下：

```text
Step 1: 选择 repo / external manifest
Step 2: 克隆或同步 repo
Step 3: 构建 Document JSONL
Step 4: 构建 hard dependency graph
Step 5: 过滤 high-precision edges
Step 6: 后续加入 soft dependency candidates 和 loss-reduction edges
Step 7: 按 repo / collection 划分 train / validation / test
Step 8: 运行 packing matrix
Step 9: 统计 packing 指标
Step 10: 做 context-gain validation 和 negative controls
Step 11: 在 8 卡服务器上用固定训练配置训练不同 packing 方法
Step 12: 训练后评测 long-context validation loss、context gain、RepoBench 等
```

最重要的控制原则是：

```text
固定模型、tokenizer、context length、训练 token budget、optimizer、LoRA/QLoRA 配置；
只改变 packing method。
```

### 4.2 Baseline 与对照组

当前项目已经实现的 baseline 可以分成三类。

基础控制组：

```text
random:
  随机打包，最低级对照。

length_aware:
  按长度打包，控制 token utilization。

same_repo:
  同 repo 打包，控制 repository locality。
```

检索和语义组：

```text
bm25:
  词法检索 baseline。

semantic:
  当前使用 TF-IDF cosine 的轻量语义 baseline。

datasculpt_lite:
  DataSculpt-style 轻量 baseline，综合 semantic coherence、token-fit efficiency、same-repo integrity 和 redundancy penalty。
```

核心方法和消融组：

```text
dependency_aware_high_precision_only:
  当前主方法，只用 high-precision hard dependency。

dependency_aware_high_precision_random_order:
  选同一组文档，但随机顺序。

dependency_aware_high_precision_reverse_order:
  选同一组文档，但反向顺序。

dependency_aware_v2_strong_first:
  full graph 强边优先版本。

dependency_aware_v2_token_fit:
  dependency 优先，再 token-fit 补齐。

dependency_aware_strong_edges_only:
  只用 strong edge，排除 weak proximity。
```

后续加入 soft dependency 后，应新增：

```text
dependency_aware_implicit_loss_only:
  只用 loss-reduction soft edge。

dependency_aware_explicit_plus_implicit:
  hard edge + model-verified soft edge。

bm25_loss_rerank:
  BM25 召回候选，再用 loss reduction rerank。

semantic_loss_rerank:
  semantic 召回候选，再用 loss reduction rerank。
```

### 4.3 关键消融实验

#### 消融 1：顺序是否重要

比较：

```text
dependency_aware_high_precision_only
dependency_aware_high_precision_random_order
dependency_aware_high_precision_reverse_order
```

这三者选中的文档集合相同，只改变顺序。

如果结果是：

```text
dependency order > random order > reverse order
```

说明收益不只是“把文档放在一起”，而是 dependency direction 对 causal LM 有意义。

#### 消融 2：显式结构边是否重要

比较：

```text
same_repo
dependency_aware_strong_edges_only
dependency_aware_high_precision_only
```

这回答：

> 方法是否只是更复杂的 same-repo packing？

#### 消融 3：full graph 是否受噪声影响

比较：

```text
dependency_aware_high_precision_only
dependency_aware_v2_strong_first
```

如果 full graph 结果更高但训练后 context gain 或负控结果更差，说明 README/docs/example 关系可能提高召回但引入噪声。

#### 消融 4：soft dependency 是否有效

后续比较：

```text
semantic
dependency_aware_implicit_loss_only
dependency_aware_explicit_plus_implicit
```

核心问题是：

> loss-reduction 验证出来的 soft dependency 是否比普通语义相似更适合指导 packing？

### 4.4 指标设计

离线 packing 指标：

```text
token_utilization:
  窗口是否被充分利用。

truncation_rate:
  文档是否大量截断。

avg_docs_per_window:
  每个窗口平均包含多少文档。

semantic_similarity:
  窗口内文档语义是否接近。

redundant_pair_rate:
  是否重复堆叠高度相似内容。

strong_edge_coverage:
  显式强依赖边覆盖率。

weighted_strong_edge_coverage:
  加权强依赖边覆盖率。

avg_order_dependency:
  dependency 是否按 causal order 出现在窗口中。

same_repo_pair_ratio:
  是否只是同 repo 文档堆叠。
```

训练后指标：

```text
long-context validation loss
dependency-sensitive context gain
same_group_non_edge context gain
random_cross_group context gain
RepoBench / cross-file retrieval-completion
passkey / needle as sanity probes
```

其中最重要的是：

```text
dependency edge context gain
  > same_group_non_edge context gain
  > random_cross_group context gain
```

如果这个顺序成立，说明 dependency graph 确实捕捉到了比“同 repo”更强的上下文帮助关系。

## 5. 数据集构建与代表性

### 5.1 当前主数据集

当前主数据集是：

```text
data/processed/repo_main_v1/
```

数据来源：

```text
data/raw/python50_repos_local_manifest.txt
```

根据 dataset card，当前数据规模是：

```text
documents: 7374
groups / repos: 50
edges: 215877
strong_edges: 32578
weak_edges: 183299
```

文档类型包括：

```text
source: 2575
test: 2305
docs: 1197
config: 873
example: 206
readme: 153
script: 65
```

这说明数据不是单一源代码文件，而是多源 repo context，比较符合项目的研究对象。

### 5.2 为什么代码仓库适合作为主实验场景

代码仓库有几个优点：

```text
1. 依赖关系天然存在。
2. 很多关系可以用规则提取。
3. 关系可以用 context gain 和负控进行验证。
4. 适合做跨文件 / 跨文档 long-context evaluation。
5. 和 Qwen2.5-Coder 这类 code model 训练目标匹配。
```

例如：

```text
source -> test
README -> source
config -> script
docs -> implementation
API example -> source
```

这些都比普通网页文本更容易建立清晰的 dependency graph。

因此，当前论文主线建议仍然以代码仓库为主。

### 5.3 数据处理流程

当前数据处理流程是：

```text
1. configs/datasets/python50_repos.tsv
   记录 repo 列表。

2. scripts/data/clone_repo_manifest.py
   克隆 repo，并生成本地 manifest。

3. scripts/data/build_repo_corpus.py
   从 repo 中抽取 source、test、docs、config、readme、example 等文档。

4. scripts/data/build_dependency_edges.py
   构建 dependency_edges.jsonl。

5. scripts/data/split_by_repo.py
   按 repo 切分 train / validation / test。

6. scripts/data/write_dataset_card.py
   生成 dataset card。
```

按 repo 切分非常重要，因为它避免同一个 repo 的相关文件同时出现在训练集和验证集。

### 5.4 数据是否具有代表性

当前数据具有一定代表性：

```text
50 个真实 Python repo；
覆盖 source、tests、docs、config、README、example；
包含常见开源项目，如 fastapi、pytest、pydantic、flask、requests 等；
文档和代码混合，符合多源代码仓库上下文场景。
```

但也有局限：

```text
1. 主要是 Python repo，语言范围有限。
2. license 当前大多记录为 unknown，需要后续完善。
3. README/docs/example 规则边噪声较高，暂不作为主实验关系。
4. 非代码网页/论文/技术文档目前只是泛化入口，不是主结论数据。
5. 当前本地结果多基于 simple tokenizer，正式训练前必须用目标 tokenizer 重跑。
```

因此，合理表述应该是：

> 当前数据足以支持代码仓库场景下的 dependency-aware packing 研究，但不能直接声称已经覆盖所有长文本场景。

## 6. 尚未完全实现的隐式 Dependency 构建

### 6.1 当前状态

当前项目已经实现：

```text
loss(B alone) - loss(A+B)
```

作为 context-gain validation 工具。

也就是说，训练后可以验证：

```text
给定 A 后，模型预测 B 的 loss 是否下降。
```

但它还没有用于：

```text
训练前自动发现 soft dependency edge。
```

这正是下一步要补的。

### 6.2 为什么要做隐式 dependency

Hard dependency 的问题是：

```text
它依赖显式结构证据。
```

但是很多有用上下文没有显式关系。

例如：

```text
A: docs/retry_policy.md 解释 retry 的设计思想
B: src/retry.py 实现 retry logic
```

二者可能没有 import，也没有 hyperlink，但 A 可能明显帮助模型理解 B。

如果只用 hard dependency，这类关系会被漏掉。

所以需要 soft dependency：

```text
先召回可能相关的候选；
再用模型 loss 验证 A 是否真的帮助 B。
```

### 6.3 具体构建方案

新增流程：

```text
documents
-> hard dependency edges
-> implicit candidate pairs
-> loss-reduction scoring
-> implicit_loss_reduction_relation edges
-> explicit + implicit merged edges
-> packing
```

建议新增文件：

```text
src/dapacking/implicit.py
scripts/data/build_implicit_dependency_candidates.py
scripts/data/build_implicit_dependency_edges.py
configs/relations/explicit_plus_implicit.yaml
tests/test_implicit_dependency.py
```

候选生成：

```text
for each target B:
  从 same_repo 内用 BM25 / semantic / metadata 找 top-k source A
```

候选格式：

```json
{
  "source_docid": "repo:docs/retry.md",
  "target_docid": "repo:src/retry.py",
  "candidate_source": "bm25_same_repo",
  "candidate_score": 0.73
}
```

loss-reduction scoring：

```text
loss_without = loss(B alone)
loss_with    = loss(A + B)
gain         = loss_without - loss_with
```

保留条件：

```text
gain > min_gain
target_tokens >= min_target_tokens
source_docid != target_docid
```

输出 edge：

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
    "candidate_source": "bm25_same_repo",
    "model": "Qwen/Qwen2.5-Coder-7B",
    "tokenizer": "Qwen/Qwen2.5-Coder-7B"
  }
}
```

为了避免重复计算，应缓存：

```text
target_docid -> loss(B alone)
```

### 6.4 避免循环论证

隐式 dependency 构建必须使用训练前 base model：

```text
base model:
  用来构建 soft dependency edges。

fine-tuned model:
  用来评测训练后 context gain。
```

不能用训练后的 dependency-aware 模型回过头构建训练数据，否则会形成循环论证。

### 6.5 隐式 dependency 的实验价值

加入 soft dependency 后，可以比较：

```text
dependency_aware_high_precision_only
dependency_aware_implicit_loss_only
dependency_aware_explicit_plus_implicit
semantic
datasculpt_lite
```

关键问题是：

> explicit+implicit 是否比 explicit-only 更好？
> implicit loss edge 是否比 semantic similarity 更能指导 packing？
```

如果成立，项目的方法贡献会从“显式规则 dependency-aware packing”升级为：

> 结构证据 + 模型验证上下文收益的 dependency-aware packing。

## 7. 现有实验内容与结果

### 7.1 已完成的本地实验

当前已经完成：

```text
1. repo_main_v1 数据集构建。
2. dependency_edges.jsonl 构建。
3. train / validation / test repo-level split。
4. packing baseline matrix。
5. high-precision edge filtering。
6. high-precision order ablation。
7. packing fairness check。
8. cap sensitivity。
9. context-gain controls 文件生成。
10. context-gain validation 入口。
```

测试状态：

```text
PYTHONPATH=src python -m pytest -q
48 passed
```

### 7.2 Validation split 的主要结果

在 `repo_main_v1` validation split 上，普通 full graph packing matrix 的结果显示：

```text
bm25:
  avg_token_utilization = 0.9253
  strong_edge_coverage = 0.0356
  avg_order_dependency = 0.1886

datasculpt_lite:
  avg_token_utilization = 0.9253
  strong_edge_coverage = 0.0415
  avg_order_dependency = 0.1594

dependency_aware_v2_strong_first:
  avg_token_utilization = 0.9253
  strong_edge_coverage = 0.0669
  avg_order_dependency = 0.3612

dependency_aware_v2_token_fit:
  avg_token_utilization = 0.9373
  strong_edge_coverage = 0.0638
  avg_order_dependency = 0.3474
```

这说明 dependency-aware 方法在 token utilization 与 BM25 / DataSculpt-lite 接近的情况下，提高了 strong edge coverage 和 order dependency。

### 7.3 High-Precision 结果

在 high-precision edge setting 下：

```text
dependency_aware_high_precision_only:
  avg_token_utilization = 0.8801
  strong_edge_coverage = 0.3432
  weighted_strong_edge_coverage = 0.3372
  avg_order_dependency = 0.2293

bm25:
  avg_token_utilization = 0.9253
  strong_edge_coverage = 0.1686
  weighted_strong_edge_coverage = 0.1529
  avg_order_dependency = 0.0369

datasculpt_lite:
  avg_token_utilization = 0.9253
  strong_edge_coverage = 0.1450
  weighted_strong_edge_coverage = 0.1313
  avg_order_dependency = 0.0233
```

解释：

```text
high-precision 主方法 utilization 略低于 BM25 / DataSculpt-lite，
但 dependency coverage 和 order dependency 明显更高。
```

这对后续训练的意义是：

> 现在已经有足够的离线信号支持上服务器做 smoke run，但还不能直接声称训练后一定更好。

### 7.4 顺序消融结果

同一组选中文档，只改变顺序：

```text
dependency order:
  avg_order_dependency = 0.2293

random order:
  avg_order_dependency = 0.0770

reverse order:
  avg_order_dependency = 0.0050
```

这说明：

```text
同样的文档集合，顺序不同会显著影响 order dependency。
```

这对论文很关键，因为它证明项目不是只在做“把相关文档放在一起”，而是在研究：

```text
依赖方向是否适合 causal LM 训练。
```

### 7.5 现有结果对后续实验的影响

当前结果支持下一步：

```text
1. 可以进入 8 卡 smoke run。
2. 主方法应优先使用 dependency_aware_high_precision_only。
3. 必须保留 random / reverse order 消融。
4. 必须用目标 tokenizer 重跑 packing。
5. 必须构建 context-gain controls。
6. 训练后必须用 context gain 和 RepoBench 等指标验证。
```

当前结果还不能支持：

```text
1. 不能声称模型训练后一定提升。
2. 不能声称适用于所有非代码文本。
3. 不能把 simple tokenizer 结果当作正式训练结果。
4. 不能声称 DataSculpt-original 已经正式比较完成。
```

## 8. 如何在 8 卡 NVLink 服务器上跑实验

### 8.1 服务器准备

建议环境：

```text
Python >= 3.10
PyTorch + CUDA
transformers
datasets
accelerate
peft
bitsandbytes
flash-attn, if supported
```

安装项目：

```bash
python -m pip install -e ".[dev,tokenizer,collectors]"
python -m pip install torch transformers datasets accelerate peft bitsandbytes
```

如果服务器没有外网，需要提前缓存：

```text
Qwen/Qwen2.5-Coder-7B
Qwen/Qwen2.5-Coder-7B tokenizer
```

### 8.2 Step 0: 基础检查

```bash
git rev-parse HEAD
PYTHONPATH=src python -m pytest -q
python -m compileall -q src scripts
```

每次实验都要记录：

```text
git commit
dataset version
packing method
model
tokenizer
context length
token budget
seed
GPU 数量
LoRA/QLoRA config
```

### 8.3 Step 1: 构建数据集

如果服务器重新构建：

```bash
python scripts/data/clone_repo_manifest.py \
  --input configs/datasets/python50_repos.tsv \
  --repo-dir data/raw/repos \
  --output-manifest data/raw/python50_repos_local_manifest.txt
```

然后：

```bash
MAX_DOCS_PER_REPO=300 \
bash scripts/server/build_dataset_pipeline.sh \
  data/raw/python50_repos_local_manifest.txt \
  data/processed/repo_main_v1
```

如果复用本地数据，需要同步：

```text
data/raw/repos/
data/raw/python50_repos_local_manifest.txt
data/processed/repo_main_v1/
```

### 8.4 Step 2: 用目标 tokenizer 重跑 packing

正式训练前必须用目标 tokenizer：

```bash
PACK_SPLITS="train validation" \
bash scripts/server/run_high_precision_freeze.sh \
  data/processed/repo_main_v1 \
  8192 \
  Qwen/Qwen2.5-Coder-7B
```

如果离线：

```bash
LOCAL_FILES_ONLY=1 PACK_SPLITS="train validation" \
bash scripts/server/run_high_precision_freeze.sh \
  data/processed/repo_main_v1 \
  8192 \
  Qwen/Qwen2.5-Coder-7B
```

输出应包括：

```text
data/processed/repo_main_v1/packed/train_8192_high_precision/
data/processed/repo_main_v1/packed/validation_8192_high_precision/
```

### 8.5 Step 3: 构建 dependency-sensitive validation

```bash
python scripts/evaluation/build_dependency_validation.py \
  --documents data/processed/repo_main_v1/splits/validation_docs.jsonl \
  --edges data/processed/repo_main_v1/splits/validation_edges_high_precision.jsonl \
  --output data/processed/repo_main_v1/eval/dependency_validation.jsonl
```

构建负控：

```bash
python scripts/evaluation/build_context_gain_controls.py \
  --documents data/processed/repo_main_v1/splits/validation_docs.jsonl \
  --edges data/processed/repo_main_v1/splits/validation_edges_high_precision.jsonl \
  --output data/processed/repo_main_v1/eval/context_gain_controls.jsonl
```

### 8.6 Step 4: 先跑 Smoke Run

不要直接全矩阵训练。先跑：

```text
same_repo
datasculpt_lite
dependency_aware_high_precision_only
```

示例：

```bash
MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=data/processed/repo_main_v1/packed/train_8192_high_precision/dependency_aware_high_precision_only_8192.jsonl \
VALIDATION_FILE=data/processed/repo_main_v1/packed/validation_8192_high_precision/dependency_aware_high_precision_only_8192.jsonl \
OUTPUT_DIR=outputs/training/qwen7b_8k_high_precision_smoke \
RUN_NAME=qwen7b_8k_high_precision_smoke \
MAX_STEPS=100 \
MAX_TRAIN_SAMPLES=512 \
MAX_VALIDATION_SAMPLES=128 \
bash scripts/server/run_7b_8k_qlora.sh
```

Smoke run 检查：

```text
显存是否稳定
tokens/sec 是否正常
loss 是否下降
checkpoint 是否保存
validation 是否能跑
```

### 8.7 Step 5: 主实验训练矩阵

第一轮主实验建议：

```text
same_repo
bm25
datasculpt_lite
dependency_aware_high_precision_only
dependency_aware_high_precision_random_order
dependency_aware_high_precision_reverse_order
```

如果算力允许，再加入：

```text
dependency_aware_v2_strong_first
DataSculpt-original
dependency_aware_explicit_plus_implicit, after implicit edges are implemented
```

训练必须按 active token budget 对齐，不能只按 steps 对齐。否则不同 packing utilization 差异会影响公平性。

### 8.8 Step 6: 训练后评测

计算 context gain：

```bash
python scripts/evaluation/score_dependency_validation.py \
  --model Qwen/Qwen2.5-Coder-7B \
  --adapter outputs/training/qwen7b_8k_high_precision_smoke/final_adapter \
  --input data/processed/repo_main_v1/eval/dependency_validation.jsonl \
  --output outputs/evaluation/qwen7b_8k_high_precision_context_gain.jsonl \
  --bf16
```

同时评测：

```text
long-context validation loss
same_group_non_edge context gain
random_cross_group context gain
RepoBench / cross-file retrieval-completion
passkey / needle sanity probes
```
