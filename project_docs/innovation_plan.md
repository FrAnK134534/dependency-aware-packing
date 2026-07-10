# Graph-Guided Dependency-Aware Packing Innovation Plan

这份文档说明：如何把代码仓库里的图结构上下文选择思想，转化成本项目的 packing 策略创新点。它面向导师汇报和后续实现，不假设读者已经完全理解所有代码细节。

当前项目已经实现了 hard dependency、rule-based soft dependency、hard-gate-soft-fill packing、order ablation 和服务器训练入口。下一步如果要进一步提高创新度，最自然的方向不是继续堆更多 semantic feature，而是把项目主线升级为：

```text
Typed Graph-Gated Dependency Subgraph Packing for Repository-Level Long-Context Adaptation
```

更通俗地说：

```text
把代码仓库看成一张有类型、有方向的依赖图。
每个训练窗口不是随机拼文件，也不是只拼语义相似文件，
而是从这张依赖图中选出一个小的、有学习价值的子图，
再按适合 causal LM 的顺序排成 long-context training sample。
```

当前实现已经把这条主线进一步收紧为：

```text
Typed Dependency Graph
  -> Structure-Gated Soft Dependency
  -> Selective Subgraph Packing
  -> Order-Aware Linearization
```

其中 soft dependency 不再允许 BM25 / TF-IDF 单独建边。BM25 / TF-IDF 只能给已经命中共享符号、路径/模块、角色转移或 section/file proximity 的候选加分。这一步的目的，是避免 soft dependency 被解释成普通 semantic packing 的加权版本。

当前已经进一步落地了三项低成本增强：

```text
relation-wise / gate-wise stats:
  数据质量报告会输出 hard/soft/weak relation 分布、soft gate-hit 分布和 hub documents。

selective gate threshold:
  dependency_aware_selective_hard_gate_soft_fill 要求候选有足够 dependency gain，并过滤高冗余候选。

redundancy on/off ablation:
  *_no_redundancy 方法用于验证去重约束是否真的带来收益。
```

## 1. 为什么这能成为创新点

很多代码上下文相关论文已经说明：代码仓库不是一堆独立文本。源码、测试、配置、文档、示例之间有真实结构关系。

例如：

```text
DraCo / GraphCoder:
  推理时构建 repo-specific context graph，用 dataflow、control-flow、symbol usage 等关系找上下文。

Repoformer:
  推理时不是所有检索上下文都要加入，有些上下文会产生噪声，所以需要 selective retrieval。

GraphCodeBERT:
  预训练代码模型时，data flow 这种结构信息可以帮助模型学习代码语义。
```

这些工作的共同点是：

```text
代码模型不应该只看文本相似度，还应该看代码结构和依赖关系。
```

但它们主要解决的是：

```text
推理阶段如何找上下文
表示学习阶段如何建模代码结构
```

本项目可以转化成另一个问题：

```text
训练阶段如何组织上下文
```

也就是：

```text
已有工作：给定一个 query，在推理时从 repo 里找上下文。
本项目：在训练前，把 repo 依赖图转成更有学习价值的训练窗口。
```

这个转化很重要。因为长上下文继续训练的核心不是只让模型“看到更多 token”，而是让模型在训练时反复看到有方向、有帮助、不过度重复的跨文档上下文。

## 2. 从 Context Selection 到 Training-Time Packing

代码补全或代码问答中的 context selection 通常是：

```text
当前 query / 当前文件
  -> 检索 repo 中相关文件
  -> 拼进 prompt
  -> 模型生成答案
```

本项目的 packing 可以变成：

```text
整个 repo 文档集合
  -> 构建 typed dependency graph
  -> 选择一个 dependency subgraph
  -> 按依赖方向线性化成训练窗口
  -> 用这个窗口继续训练模型
```

两者的区别可以这样理解：

```text
推理时 context selection:
  临时帮模型找资料。

训练时 dependency-aware packing:
  让模型在训练过程中反复学习“哪些资料天然应该一起出现，以及谁应该在谁前面”。
```

这就是项目创新的核心转化。

## 3. 核心创新点一：Typed Repository Dependency Graph

当前项目已经有 dependency edge。下一步应该进一步强调“typed dependency graph”，也就是不同依赖边有不同含义，而不是混成一个普通相关性分数。

节点是 Document：

```text
src/model.py
tests/test_model.py
configs/train.yaml
scripts/train.py
docs/model.md
examples/use_model.py
README.md
```

边是带类型、方向和权重的 dependency：

```text
import_relation:
  A import B，说明 B 可能帮助理解 A。

test_source_relation:
  test 文件测试 source 文件，source 应该出现在 test 之前。

config_script_relation:
  script 读取 config，config 应该出现在 script 之前。

api_doc_usage_relation:
  API 文档解释 usage example 中调用的 API。

definition_usage_relation:
  A 定义 symbol，B 使用 symbol。

soft_symbol_relation:
  两个文件共享函数名、类名、API 名、配置键。

soft_path_role_relation:
  两个文件路径或角色相关，例如 source / test / example / docs。
```

这样做的意义是：

```text
BM25 / semantic 只能说“文本像不像”。
Typed dependency graph 能说“它们为什么有关，以及方向是什么”。
```

这可以成为论文贡献之一：

```text
We model repository context as a typed dependency graph for training-time packing.
```

## 4. 核心创新点二：Dependency Subgraph Packing

普通 packing 是把文档塞进窗口：

```text
random:
  随机塞。

same_repo:
  同 repo 的文件塞一起。

BM25 / semantic:
  找相似文件塞一起。

DataSculpt:
  按语义相关性、一致性、完整性和效率做多目标组织。
```

你的方法应该说成：

```text
从 dependency graph 中选一个有结构意义的小子图，然后把这个子图变成训练窗口。
```

例如 anchor 是：

```text
tests/test_model.py
```

窗口可以这样构造：

```text
docs/model.md
src/model.py
src/layers.py
configs/model.yaml
tests/test_model.py
```

这个窗口不是“刚好文字相似”，而是有结构含义：

```text
docs/model.md      解释模型设计
src/model.py       定义核心类
src/layers.py      被模型调用
configs/model.yaml 控制模型参数
tests/test_model.py验证模型行为
```

对 causal LM 来说，这种顺序也更自然：

```text
先看到定义、说明、配置
再看到使用、测试、验证
```

这可以称为：

```text
Typed Dependency Subgraph Packing
```

## 5. 核心创新点三：Selective Dependency Packing

Repoformer 的启发是：不是所有上下文都有用，错误上下文甚至可能干扰模型。

转化到本项目，就是：

```text
不是有一点相似就塞进窗口。
不是同 repo 就塞进窗口。
不是有一条很弱的边就塞进窗口。
```

而是设计一个 gate：

```text
候选文档进入窗口，需要满足至少一种条件：

1. 有 high-precision hard dependency。
2. 有多个 soft signals 同时支持。
3. 与 anchor 或当前窗口有明确角色关系。
4. 与已有文档不高度重复。
5. 能提高窗口利用率但不破坏 dependency 结构。
```

通俗说：

```text
窗口空间很贵，每个文档都要有进入窗口的理由。
```

这能把 soft dependency 和普通 semantic similarity 区分开：

```text
普通 semantic:
  文本相似就加入。

structure-gated soft dependency:
  文本相似只是一个信号，还需要 symbol、path、role、proximity 或低冗余等结构证据支持。
```

## 6. 核心创新点四：Order-Aware Linearization

dependency graph 本身不是模型能直接训练的形式。Causal LM 看到的是一串 token，所以必须把 graph 线性化成顺序窗口。

关键问题是：

```text
同一批文档，应该按什么顺序放？
```

本项目的答案是：

```text
让 dependency source 尽量出现在 dependency target 前面。
```

例如：

```text
source -> test
config -> script
API doc -> example
definition -> usage
```

这和 causal LM 的训练方向一致。因为 causal LM 是用前文预测后文，如果 A 能帮助理解 B，那么 A 放在 B 前面更有意义。

因此，窗口不只是覆盖 dependency edge，还要关注顺序：

```text
同窗覆盖:
  A 和 B 在同一个窗口里。

order-aware 覆盖:
  A 和 B 在同一个窗口里，并且 A 出现在 B 前面。
```

这就是为什么项目需要 order ablation：

```text
dependency order:
  按依赖方向排序。

same docs random order:
  同一批文档随机排序。

same docs reverse order:
  同一批文档反向排序。
```

如果 dependency order 的训练后效果更好，就能证明创新不仅是“选了哪些文档”，还包括“怎么排顺序”。

## 7. 新的核心目标函数

可以把方法写成下面的目标：

```text
max J(S)
= alpha * D_typed_hard(S)
+ beta  * D_structure_soft(S)
+ gamma * U(S)
- lambda * R(S)
- mu     * T(S)
```

其中：

```text
S:
  一个训练窗口，也就是按顺序排列的文档列表。

D_typed_hard(S):
  窗口内部有多少高精度 typed hard dependency，并且方向是否正确。

D_structure_soft(S):
  窗口内部有多少 structure-gated soft dependency，不是普通纯语义相似。

U(S):
  token utilization，窗口是否被充分利用。

R(S):
  redundancy penalty，窗口里是否塞了过多重复内容。

T(S):
  truncation penalty，是否因为塞太多文档导致大量截断。
```

其中 hard dependency 可以进一步拆成不同类型：

```text
D_typed_hard(S)
= sum over relation type r: eta_r * D_r(S)
```

例如：

```text
D_import(S)
D_test_source(S)
D_config_script(S)
D_doc_api(S)
D_definition_usage(S)
```

这样论文里可以说：

```text
不同代码依赖关系对训练窗口的贡献不同，本方法显式建模这些关系类型。
```

## 8. 如何落到现有项目代码

现有项目已经有一条可运行流水线：

```text
raw repos / external manifest
  -> Document JSONL
  -> hard dependency edges
  -> soft dependency edges
  -> hard_soft_edges
  -> packed windows
  -> training JSONL
  -> post-training evaluation
```

所以这个创新不是推倒重来，而是在现有模块上增强。

### 8.1 数据节点层

相关文件：

```text
implementation/src/dapacking/data/documents.py
data_pipeline/scripts/build_repo_corpus.py
data_pipeline/scripts/build_external_corpus.py
```

需要保证每个 Document 保留足够 metadata：

```text
repo
path
source_type
language
collection
document_id
section_index
url
license
```

这些 metadata 是图结构关系的基础。

### 8.2 typed hard dependency 层

相关文件：

```text
implementation/src/dapacking/graph/dependency.py
implementation/src/dapacking/graph/edges.py
dependency_graph/scripts/build_dependency_edges.py
dependency_graph/configs/relations/main_high_precision.yaml
```

当前 hard dependency 可以继续保留：

```text
import_relation
test_source_relation
config_script_relation
hyperlink_relation
api_doc_usage_relation
definition_usage_relation
```

下一步建议增强：

```text
definition_usage_relation:
  从函数名、类名、配置键、CLI 参数中抽取 definition -> usage。

fixture_test_relation:
  pytest fixture -> test case。

cli_argument_relation:
  argparse / click / typer 参数定义 -> README 或 script usage。

example_api_relation:
  example 文件调用 API -> API definition 或 API docs。

config_key_usage_relation:
  yaml/json/toml key -> script 中读取该 key 的位置。
```

实现原则：

```text
先做可解释、高精度规则。
不要一开始引入过重静态分析。
每条边都保留 relation type 和 evidence metadata。
```

### 8.3 structure-gated soft dependency 层

相关文件：

```text
implementation/src/dapacking/graph/soft_dependency.py
dependency_graph/scripts/build_soft_dependency_edges.py
dependency_graph/configs/relations/soft_rule_default.yaml
```

当前 soft dependency 已经有：

```text
bm25_score
tfidf_score
shared_symbol_score
path_module_score
role_transition_prior
section_or_file_proximity
redundancy_penalty
```

为了和 semantic baseline 拉开差异，建议改成 structure-gated：

```text
候选边不能只靠 bm25 / tfidf 通过。
必须至少满足一个结构信号：

shared_symbol_score > threshold
path_module_score > threshold
role_transition_prior > threshold
section_or_file_proximity > threshold
```

可以新增两个 ablation：

```text
dependency_aware_hard_gate_semantic_fill:
  hard skeleton + 普通 semantic fill。

dependency_aware_soft_structure_only:
  soft dependency 去掉 BM25 / TF-IDF，只保留 symbol / path / role / proximity。
```

如果 hard-gate-soft-fill 比 hard-gate-semantic-fill 更好，就能证明 soft dependency 不是 semantic 换皮。

### 8.4 graph-guided packing 层

相关文件：

```text
implementation/src/dapacking/packing/packers.py
packing_strategies/scripts/run_packing.py
packing_strategies/scripts/run_packing_matrix.py
packing_strategies/configs/experiment_matrix.yaml
```

建议新增或重命名出更清楚的方法组：

```text
dependency_aware_typed_hard_subgraph:
  只使用 typed hard dependency 构造子图。

dependency_aware_structure_gated_soft_fill:
  hard dependency 定骨架，structure-gated soft dependency 扩展。

dependency_aware_hard_gate_semantic_fill:
  hard dependency 定骨架，semantic similarity 扩展，作为强对照。

dependency_aware_typed_subgraph_random_order:
  同一批文档随机排序。

dependency_aware_typed_subgraph_reverse_order:
  同一批文档反向排序。
```

packing 的核心过程可以保持 anchor-based greedy expansion：

```text
1. 选择 anchor 文档。
2. 根据 typed hard edge 找高精度 dependency skeleton。
3. 根据 structure-gated soft edge 扩展候选。
4. 用 token-fit 补齐窗口。
5. 按 dependency 方向排序。
6. 输出 packed JSONL。
```

这里不需要把 packing 实现成复杂 BFS / DFS。更适合当前项目的是：

```text
anchor-based weighted greedy subgraph expansion
```

也就是从 anchor 出发，每一步挑一个对当前窗口最有帮助、且不超 token budget 的候选文档。

## 9. 实验如何证明这个创新

为了让论文故事成立，需要让实验直接回答四个问题。

### 9.1 结构依赖是否比语义相似更有效？

对比：

```text
semantic
datasculpt_lite / datasculpt_original
dependency_aware_typed_hard_subgraph
dependency_aware_structure_gated_soft_fill
```

如果 dependency-aware 方法在 token utilization 接近时，有更高 context gain 或 RepoBench 表现，就说明结构依赖有价值。

### 9.2 soft dependency 是否只是 semantic 换皮？

对比：

```text
dependency_aware_hard_gate_semantic_fill
dependency_aware_structure_gated_soft_fill
dependency_aware_soft_structure_only
```

预期解释：

```text
如果 structure-gated soft-fill 比 semantic-fill 更好，
说明 soft dependency 不是简单语义相似。

如果 soft_structure_only 仍有不错效果，
说明 symbol/path/role/proximity 这些结构信号本身有价值。
```

### 9.3 顺序是否重要？

对比：

```text
dependency order
same docs random order
same docs reverse order
```

这组实验回答：

```text
模型收益来自“选中了相关文档”，还是也来自“按正确依赖方向排序”？
```

### 9.4 是否只是同 repo 局部性在起作用？

对比：

```text
same_repo
hard_only
hard_plus_soft
same_group_non_edge context gain
random_cross_group context gain
```

这组实验回答：

```text
是不是只要把同一个 repo 的文件放一起就够了？
```

如果 dependency pair 的 context gain 明显高于 same_group_non_edge，就说明 dependency graph 捕获了比 repo 局部性更具体的信息。

## 10. 可以写进论文的贡献表述

推荐把贡献写成三条：

```text
1. We propose a typed repository dependency graph for training-time long-context packing, where source code, tests, configs, docs, and examples are connected by explicit and structure-gated dependency relations.

2. We introduce dependency subgraph packing, which constructs each long-context training window as an ordered repository subgraph rather than a random, same-repo, lexical, or semantic cluster.

3. We design controlled packing comparisons and order ablations to isolate whether gains come from dependency-aware document selection, dependency-aware ordering, or merely higher token utilization.
```

中文汇报可以说：

```text
我的方法不是单纯把相似文件放一起，而是把代码仓库建成有类型、有方向的依赖图。
每个训练窗口相当于从这个图里切出一个小子图，再按依赖方向排成 causal LM 可以学习的长上下文样本。
这样把 DraCo、GraphCoder、Repoformer 这类推理时上下文选择思想，前移到了训练数据构造阶段。
```

## 11. 和现有项目的关系

现有项目不需要推倒。

已经有的内容：

```text
Document JSONL
hard dependency construction
rule-based soft dependency construction
hard + soft edge merge
hard-gate-soft-fill packing
order ablation
DataSculpt baseline
server handoff
context-gain validation input
```

需要增强的内容：

```text
1. 把 dependency 文档表述升级成 typed repository dependency graph。
2. 增加更多代码结构 hard edge，例如 definition-usage、fixture-test、config-key-usage。
3. 把 soft dependency 改成 structure-gated，不允许纯 BM25 / TF-IDF 单独通过。
4. 增加 hard_gate_semantic_fill 作为关键对照。
5. 增加 soft_structure_only ablation，证明 soft 不只是语义相似。
6. 在实验结果中分开汇报 typed hard coverage、soft structural coverage、order dependency、context gain。
```

## 12. 建议实施顺序

### Batch A：先改论文故事和实验矩阵

不大改代码，先把命名和实验矩阵定下来：

```text
dependency_aware_typed_hard_subgraph
dependency_aware_structure_gated_soft_fill
dependency_aware_hard_gate_semantic_fill
dependency_aware_soft_structure_only
dependency_aware_typed_subgraph_random_order
dependency_aware_typed_subgraph_reverse_order
```

交付物：

```text
project_docs/experiment_design.md 更新
packing_strategies/configs/experiment_matrix.yaml 更新
paper/draft_v1.md 方法章节更新
```

### Batch B：增强 hard dependency

优先实现高价值、低复杂度的结构边：

```text
definition_usage_relation
config_key_usage_relation
example_api_relation
fixture_test_relation
```

交付物：

```text
implementation/src/dapacking/graph/dependency.py
tests/test_dependency.py
dependency edge summary
```

### Batch C：改造 soft dependency gate

把 soft dependency 从“加权相似度”改成“结构门控候选”：

```text
BM25 / TF-IDF 可以加分，但不能单独决定边存在。
shared symbol / path / role / proximity 至少命中一种。
高冗余候选降权或过滤。
```

交付物：

```text
implementation/src/dapacking/graph/soft_dependency.py
dependency_graph/configs/relations/soft_rule_default.yaml
tests/test_soft_dependency.py
```

### Batch D：新增关键 baseline

新增两个对照：

```text
dependency_aware_hard_gate_semantic_fill
dependency_aware_soft_structure_only
```

交付物：

```text
implementation/src/dapacking/packing/packers.py
packing_strategies/scripts/run_packing_matrix.py 可调用
summary.csv 对比结果
```

### Batch E：服务器前重新生成 packing matrix

重新跑：

```text
same_repo
bm25
semantic
datasculpt_original
dependency_aware_typed_hard_subgraph
dependency_aware_hard_gate_semantic_fill
dependency_aware_structure_gated_soft_fill
dependency_aware_soft_structure_only
random order ablation
reverse order ablation
```

看三类指标：

```text
token utilization 是否匹配
typed hard edge coverage 是否提高
order dependency 是否高于 random/reverse
```

## 13. 最终导师汇报口径

可以用这段话：

```text
现在项目的创新点可以从 dependency-aware packing 进一步收敛成 graph-guided dependency-aware packing。

DraCo、GraphCoder、Repoformer 等工作说明，代码仓库上下文不能只靠文本相似度，而要用 repo graph、dataflow、symbol usage 等结构信息。但这些工作主要是在推理阶段做 context selection。

我的项目把这个思想前移到训练阶段：先把 repo 构造成 typed dependency graph，再从图中选择 dependency subgraph，按依赖方向线性化成 long-context training window。

这样每个训练窗口不是随机文档，也不是普通语义相似文档，而是 source、test、config、docs、example 等围绕同一功能形成的结构化上下文。实验上我会用 semantic / DataSculpt / same-repo / BM25 作为对照，并用 hard-gate-semantic-fill、soft-structure-only、same-docs random order、reverse order 等消融证明收益来自结构依赖和顺序，而不是窗口更满或文本更相似。
```

这段话能比较清楚地回答：

```text
你和 semantic packing 有什么不同？
你和 DataSculpt 有什么不同？
你为什么要做 dependency graph？
你的 packing 策略到底创新在哪里？
```
