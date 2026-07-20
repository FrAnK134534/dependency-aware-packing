# Hard-Soft Dependency-Aware Packing for Long-Context Adaptation

> 初版论文草稿。本版本用于方法设计和服务器前实验汇报，暂不包含 8 卡服务器训练结果和最终 benchmark 对比。

## 摘要

长上下文语言模型的继续训练通常需要把许多短文档拼接成固定长度窗口。常见 packing 策略主要关注 token 利用率、同一仓库或同一主题的局部性、词面检索相关性，或者语义相似性。然而，对 causal language model 来说，窗口内文档是否存在“前文能够帮助预测后文”的依赖关系同样重要。本文提出 Hard-Soft Dependency-Aware Packing：在固定模型、tokenizer、context length 和训练 token budget 的条件下，只改变训练样本的 packing 策略，通过显式结构依赖和规则生成的软依赖候选构造更有学习价值的长上下文窗口。

方法上，本文把依赖分为两类。Hard dependency 表示高精度显式结构依赖，例如代码 import、source-test、hyperlink、API 文档到 usage/example 的调用关系。Soft dependency 表示低成本、可解释的规则候选，由 BM25、TF-IDF、共享符号、路径模块、文件角色转移、section/file proximity 和冗余惩罚共同计算。最终 packing 目标是在保证窗口 token utilization 的同时，提高窗口内部 hard/soft dependency 的 order-aware utility，并控制冗余和截断。本文已经实现从原始 repo、技术文档和网页来源清单到 Document JSONL、hard/soft dependency graph、packing matrix、summary metrics 的本地 pipeline。服务器训练和最终 benchmark 评测作为下一阶段工作。

## 1. 引言

长上下文模型训练面临一个容易被忽视的问题：当原始语料由大量短文件、文档 section、README、测试、配置和示例组成时，训练窗口不是自然存在的，而是由 packing 策略构造出来的。不同 packing 方法会决定模型在训练时看到什么上下文组合。

如果 packing 只追求“把窗口填满”，模型可能看到许多彼此无关的文档；如果 packing 只追求语义相似，窗口可能堆叠大量重复内容；如果 packing 只按仓库或目录聚合，又可能只是学习局部共现，而不一定学习真正有方向的跨文档依赖。

本文研究的问题是：

```text
在固定模型、固定 tokenizer、固定 context length、固定训练 token budget 的条件下，
只改变 packing strategy，能否让模型更好地学习长上下文依赖？
```

该问题适合作为硕士论文课题，因为它把变量边界收窄到数据组织方式，而不是同时改变模型结构、训练目标和数据规模。

## 2. 相关工作

DataSculpt 类方法强调训练数据的语义组织和窗口效率，通常关注 semantic coherence、density、packing efficiency 等目标。这类方法适合作为强语义 packing baseline。

BM25 和 semantic retrieval 类方法从 anchor 文档出发，寻找词面或语义相似文档。它们能提高主题一致性，但不一定能区分“相似”与“有用依赖”。

代码仓库长上下文相关工作通常强调跨文件补全、repo-level retrieval、上下文选择和噪声控制。这说明结构化上下文对代码任务很重要，但很多方法主要用于推理期上下文选择。本文关注的是 training-time packing：在训练数据构造阶段组织上下文窗口。

本文与这些工作的区别在于：

```text
DataSculpt: semantic/data construction baseline
BM25/semantic: lexical or semantic relatedness baseline
This work: hard-soft dependency graph + order-aware training window construction
```

## 3. 方法

### 3.1 Document、Window 与 Packing

Document 是 packing 的最小单元，可以是一个代码文件、测试文件、README、配置文件、技术文档 section、网页 section 或 PDF 页/段落。

Window 是模型训练时看到的一个长上下文样本，由多个 Document 拼接而成。

Packing 是从 Document 集合中选择若干文档、决定顺序、拼接成窗口的过程。

### 3.2 Hard Dependency

Hard dependency 表示有显式证据支持的结构依赖：

```text
A -> B
```

含义是：A 作为前文，可能帮助模型理解或预测 B。

当前实现的 hard relations 包括：

```text
import_relation
test_source_relation
hyperlink_relation
citation_relation
api_doc_usage_relation
definition_usage_relation
equation_or_figure_reference_relation
config_script_relation
```

例如：

```text
src/model.py -> tests/test_model.py
```

因为测试文件显式 import 或调用了源文件中的对象。

### 3.3 Soft Dependency

Hard dependency 精度高，但覆盖率有限。很多真实依赖没有显式 import 或 hyperlink，例如教程段落和示例代码之间、相邻技术文档 section 之间、API 名称相同但没有链接的文档之间。

因此本文加入 rule-based soft dependency。Soft dependency 不调用 base model，也不使用训练前 loss reduction 构图，而是作为低成本候选生成器。

soft edge 权重定义为：

```text
w_soft(A -> B)
= norm(
  theta1 * bm25_score(A, B)
+ theta2 * tfidf_score(A, B)
+ theta3 * shared_symbol_score(A, B)
+ theta4 * path_module_score(A, B)
+ theta5 * role_transition_prior(A -> B)
+ theta6 * section_or_file_proximity(A, B)
- theta7 * redundancy_penalty(A, B)
)
```

其中：

```text
bm25_score:
  词面检索相关性。

tfidf_score:
  轻量语义/主题相似性。

shared_symbol_score:
  共享 API、函数、类名、配置键、术语。

path_module_score:
  路径、模块名、文件 stem 是否相关。

role_transition_prior:
  文件角色方向先验，例如 api_doc -> example，source -> test。

section_or_file_proximity:
  同 repo、同 collection、同 document、相邻 section、同目录、同域名。

redundancy_penalty:
  内容过度重复时扣分，避免堆叠重复文本。
```

### 3.4 Packing Objective

本文的整体目标函数写作：

```text
max J(S)
= alpha * D_hard(S)
+ beta * D_soft(S)
+ gamma * U(S)
- lambda * R(S)
- mu * T(S)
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

由于 causal LM 只能用前文预测后文，dependency 不只看共现，还要看顺序。当前实现使用 order-aware dependency：

```text
D_order(S)
= 1 / (|S|-1) * sum_{j=2..|S|} max_{i<j} w(d_i -> d_j)
```

也就是说，对每个后文档，看它前面是否存在一个能帮助它的前文档。

### 3.5 Hard-Gated Soft-Fill

主方法是：

```text
dependency_aware_hard_gate_soft_fill
```

窗口构建过程：

```text
1. 选择 anchor 文档。
2. 用 hard dependency 加入高置信依赖文档，形成窗口 skeleton。
3. 用 soft dependency 补充没有显式边但规则上相关的文档。
4. 用 token-fit 在同 repo / collection 内补齐窗口。
5. 让 dependency source 尽量排在 dependency target 前面。
```

这个设计比“hard 和 soft 直接混合打分”更保守：hard dependency 决定窗口核心，soft dependency 只负责扩展覆盖率。

## 4. 数据集构建

主数据集是 repo-main，包含真实代码仓库中的多源上下文：

```text
source code
tests
README
docs
configs
examples
```

泛化数据集是 mixed repo + tech/web，额外加入：

```text
local_markdown
local_html
local_pdf
local_text
url_html
```

数据构建统一产物是：

```text
Document JSONL
```

之后所有 hard/soft dependency、split、packing 都基于 Document JSONL 执行。

## 5. 实验设计

### 5.1 Baselines

必须比较的方法：

```text
random:
  随机打包。

length_aware:
  长度/token-fit 控制。

same_repo:
  repo 或 collection 局部性控制。

bm25:
  词面检索控制。

semantic:
  TF-IDF 语义相似控制。

datasculpt_lite:
  本地轻量 DataSculpt-style baseline。

datasculpt_original:
  原版 DataSculpt pipeline，作为正式强 baseline。
```

### 5.2 Dependency Methods

本文方法组：

```text
dependency_aware_high_precision_hard_only:
  只使用高精度 hard relations。

dependency_aware_soft_rule_only:
  只使用 rule-based soft dependency。

dependency_aware_hard_plus_soft_rule:
  hard 和 soft 共同参与打分。

dependency_aware_hard_gate_soft_fill:
  hard 定 skeleton，soft 扩展，token-fit 补齐。
```

顺序消融：

```text
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

它们选中的 docid 集合与主方法相同，只改变窗口内顺序，用于验证 order-aware 是否真的重要。

## 6. 本地 Pre-Server 实验

当前已实现的本地 pipeline：

```text
repository list / external source list
-> Document JSONL
-> hard_edges.jsonl
-> soft_edges.jsonl
-> hard_soft_edges.jsonl
-> train / validation / test split
-> packing matrix
-> summary.csv
```

本地 summary 重点看：

```text
avg_token_utilization
avg_num_docs
avg_truncation_rate
weighted_hard_edge_coverage
weighted_soft_edge_coverage
avg_hard_order_dependency
avg_soft_order_dependency
avg_redundant_pair_rate
```

本版本尚未包含服务器训练结果，因此不能声称模型能力已经提升。当前本地实验的意义是确认：

```text
1. hard-soft dependency graph 可构建。
2. hard-soft packing 方法可运行。
3. 指标能够区分 hard-only、soft-only、hard+soft、order ablation。
4. mixed repo + tech/web 数据流可以接入同一套框架。
```

## 7. 服务器训练计划

服务器训练应固定：

```text
base model
tokenizer
context length
training token budget
optimizer
LoRA / QLoRA config
effective batch size
validation set
evaluation protocol
```

只改变 packing method。

建议第一轮服务器方法：

```text
same_repo
bm25
semantic
datasculpt_original
dependency_aware_high_precision_hard_only
dependency_aware_hard_gate_soft_fill
dependency_aware_hard_plus_soft_same_docs_random_order
```

训练后评测：

```text
long-context validation loss
dependency-sensitive validation loss
hard-edge context gain
soft-edge context gain
RepoBench / cross-file retrieval or completion
needle / passkey sanity probes
```

## 8. 局限性

第一，soft dependency 是规则候选，不等于真实语义因果依赖。它的价值必须通过训练后结果验证。

第二，hard dependency 在代码仓库中最自然，扩展到网页和普通文本时，dependency 的定义会更依赖文档结构和 metadata。

第三，packing 指标是 construction-time 指标，不能直接替代训练后评测。

第四，当前版本尚未包含正式 target tokenizer packing 和 8 卡训练结果。

## 9. 结论

本文提出 Hard-Soft Dependency-Aware Packing，将长上下文训练样本构造从“相似文档放一起”推进到“显式结构依赖和规则弱依赖共同组织窗口”。当前项目已经实现本地前三批 pipeline：hard dependency、rule-based soft dependency、hard-soft merge、hard-soft packing、指标统计、mixed repo + tech/web 数据入口以及论文初稿。下一阶段应完成目标 tokenizer packing、8 卡 smoke run、正式训练和训练后评测。
