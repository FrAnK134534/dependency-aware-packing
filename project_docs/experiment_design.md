# Typed Graph-Gated Dependency Subgraph Packing Experiment Design

本文件是当前项目的核心实验设计入口。它描述论文主线、方法定义、数据集构建、packing 方法矩阵、指标体系、本地服务器前实验和后续 8 卡训练计划。

当前项目主线是：

```text
Typed Dependency Graph -> Structure-Gated Soft Dependency -> Selective Subgraph Packing -> Order-Aware Linearization
```

核心问题是：

```text
在固定模型、固定 tokenizer、固定 context length、固定训练 token budget 的条件下，
只改变训练数据的 packing 方法，能否让模型更好地学习长上下文中的跨文档依赖？
```

当前边界如下：

```text
代码仓库仍是主实验场景。
网页、技术文档、PDF、Markdown、HTML、普通文本作为 mixed generalization 数据流。
soft dependency 第一版完全 rule-based，不使用 base model forward pass 构图。
soft dependency 默认采用 structure gate：BM25 / TF-IDF 只能加分，不能单独建边。
loss(B alone) - loss(A + B) 只作为训练后 context-gain 验证指标。
当前不恢复人工 edge review / relation reliability 流程。
服务器训练和最终 benchmark 结果尚未完成，不能提前写成结论。
```

## 1. 研究问题与论文主线

长上下文继续训练通常要把许多短文档拼接成固定长度窗口。同样是 8192 个 token，可以随机塞入无关文件，也可以把 source、test、config、README、API 文档、usage example 等互相有帮助的材料放在一起。本文研究的不是“文本是否相似”，而是“窗口内部是否存在前文能帮助后文的依赖结构”。

本文希望验证的假设是：

```text
如果训练窗口中包含更多有方向、有用、不过度重复的跨文档依赖，
并且依赖源尽量位于依赖目标之前，
那么模型在固定训练预算下可能更有效地学习长上下文依赖。
```

为了让实验公平，服务器训练阶段必须固定：

```text
base model
tokenizer
context length
training token budget
optimizer
learning rate schedule
LoRA / QLoRA config
effective batch size
train / validation / test split
evaluation protocol
```

唯一变化变量是：

```text
packing method
```

## 2. 核心对象

### 2.1 Document

Document 是 packing 的最小输入单元，统一写成：

```text
d = (docid, content, metadata)
```

在代码仓库中，一个 Document 通常是一个源码文件、测试文件、README、配置文件、示例文件或文档文件。在网页和技术文档中，一个 Document 可以是一个页面、一个 section、一个 PDF 页或一个文本段落。

项目中的 JSONL 格式是：

```json
{
  "docid": "repo_a:src/model.py",
  "content": "...",
  "metadata": {
    "repo": "repo_a",
    "path": "src/model.py",
    "language": "python",
    "source_type": "source"
  }
}
```

非代码数据会保留更多来源信息：

```json
{
  "docid": "python_docs:python_import:0003",
  "content": "...",
  "metadata": {
    "collection": "python_docs",
    "document_id": "python_import",
    "section_id": "0003",
    "section_title": "The import system",
    "section_index": 3,
    "source_kind": "url_html",
    "source_type": "technical_doc",
    "url": "https://docs.python.org/3/reference/import.html",
    "license": "PSF-2.0"
  }
}
```

这些 metadata 不是装饰信息。`repo`、`collection`、`document_id`、`path`、`source_type` 会直接影响 dependency 构建、数据划分和 packing 候选选择。

### 2.2 Window 与 Packing

一个训练窗口是按顺序排列的 Document 列表：

```text
S = [d_1, d_2, ..., d_k]
tokens(S) <= L
```

`L` 是最大上下文长度，例如 8192。Packing 的任务就是从候选 Document 中选出若干个，决定顺序，并拼接成不超过 `L` 的训练样本。

项目中的 packed sample 格式是：

```json
{
  "sample_id": "dependency_aware_hard_gate_soft_fill_000001",
  "method": "dependency_aware_hard_gate_soft_fill",
  "docids": ["repo:src/model.py", "repo:tests/test_model.py"],
  "content": "<doc id=\"repo:src/model.py\" ...>...</doc>...",
  "stats": {
    "tokens": 7812,
    "num_docs": 2,
    "dependency_score": 0.72,
    "token_utilization": 0.9536,
    "truncation_rate": 0.0
  }
}
```

### 2.3 Dependency Edge

Dependency edge 是有向边：

```text
e = (A -> B, relation, weight, metadata)
```

`A -> B` 表示 A 可能帮助理解或预测 B。方向非常重要，因为 causal LM 训练时只能用前文预测后文。如果 B 出现在 A 前面，模型在预测 B 时无法利用 A。

边文件统一为 JSONL：

```json
{
  "source_docid": "repo:src/model.py",
  "target_docid": "repo:tests/test_model.py",
  "relation": "test_source_relation+same_repo",
  "weight": 1.0,
  "metadata": {
    "labels": ["test_source_relation", "same_repo"],
    "source_path": "src/model.py",
    "target_path": "tests/test_model.py"
  }
}
```

当前项目把 dependency 分成三类：

```text
hard dependency:
  显式结构证据支持的高精度依赖。

soft dependency:
  rule-based 生成的弱依赖候选。

weak proximity:
  same_repo、same_directory、same_document、section_neighbor 等邻近背景。
```

## 3. Hard Dependency

Hard dependency 由显式结构证据构建。它不是“看起来相似”，而是能在代码、文档链接、引用或 API usage 中找到明确关系。

当前 hard relations 包括：

```text
import_relation
test_source_relation
hyperlink_relation
citation_relation
api_doc_usage_relation
definition_usage_relation
equation_or_figure_reference_relation
config_script_relation
readme_code_relation
docs_code_relation
example_code_relation
```

论文主线中的 high-precision hard relations 是：

```text
import_relation
test_source_relation
hyperlink_relation
```

这三类边比较稳：代码 import 能说明模块依赖，source-test 关系能说明测试依赖源文件，hyperlink 能说明文档显式引用目标页面或目标 section。

一些关系覆盖面更广但噪声更高，例如：

```text
readme_code_relation
docs_code_relation
example_code_relation
```

这些关系可以用于 full-graph 或附录实验，但不作为第一版主结论的最强证据。

hard dependency 的代码入口是：

```text
implementation/src/dapacking/graph/dependency.py
implementation/src/dapacking/graph/edges.py
dependency_graph/scripts/build_dependency_edges.py
```

输入：

```text
documents.jsonl
```

输出：

```text
hard_edges.jsonl
```

## 4. Rule-Based Soft Dependency

Hard dependency 精度高，但覆盖率有限。真实数据中有很多“有帮助但没有显式边”的关系，例如：

```text
API 文档和示例代码没有显式 hyperlink，但共享 API 名。
教程段落和配置文件没有 import，但讲的是同一个模块。
同一技术文档的相邻 section 没有 citation，但上下文连续。
README 讲某个功能，source file 实现这个功能，但没有精确路径引用。
```

Soft dependency 用规则生成这些候选边。它不声称 A 一定依赖 B，只表示“从多个可解释信号看，A 可能是 B 的有用上下文”。

soft edge 的统一 relation 是：

```text
soft_rule_dependency
```

soft score 公式是：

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

默认实现还有一个重要限制：soft edge 必须命中至少一种结构门控信号，才会被保留下来。结构门控包括共享符号、路径/模块关系、明确角色转移、足够强的 section/file proximity 等。BM25 和 TF-IDF 只负责给已经通过结构门控的候选加权排序，不能单独让两个文档形成 dependency。

各项含义如下。

`bm25_score(A, B)` 衡量词面检索相关性。如果 B 里频繁出现的关键词在 A 里也出现，A 可能能补充 B 的上下文。

`tfidf_score(A, B)` 衡量轻量语义/主题相似性。第一版使用 TF-IDF cosine，优点是本地可复现，不依赖 GPU 和 embedding model。

`shared_symbol_score(A, B)` 衡量共享符号，例如函数名、类名、API 名、配置键、术语。对代码和技术文档尤其重要，因为共享符号往往比普通自然语言相似度更能说明关系。

`path_module_score(A, B)` 衡量路径、模块名、文件 stem 是否相关。例如 `src/model.py`、`tests/test_model.py`、`docs/model.md` 在路径上可能属于同一功能。

`role_transition_prior(A -> B)` 给不同文件角色的方向关系一个先验。例如：

```text
source -> test
config -> script
api_doc -> example
technical_doc -> tutorial
```

`section_or_file_proximity(A, B)` 利用 repo、collection、document_id、section_index、目录和域名等结构信息。它不是强证据，但有助于 soft candidate recall。

`redundancy_penalty(A, B)` 用于惩罚过度重复。窗口里堆叠几乎一样的文档会提高相似度，但不一定提供更多训练信号。

soft dependency 的代码入口是：

```text
implementation/src/dapacking/graph/soft_dependency.py
dependency_graph/configs/relations/soft_rule_default.yaml
dependency_graph/scripts/build_soft_dependency_edges.py
```

输入：

```text
documents.jsonl
dependency_graph/configs/relations/soft_rule_default.yaml
```

输出：

```text
soft_edges.jsonl
```

soft edge 会把每个 feature 的分数写入 metadata：

```json
{
  "relation": "soft_rule_dependency",
  "weight": 0.43,
  "metadata": {
    "labels": ["soft_rule_dependency"],
    "soft_features": {
      "bm25_score": 0.61,
      "tfidf_score": 0.48,
      "shared_symbol_score": 1.0,
      "path_module_score": 0.25,
      "role_transition_prior": 0.9,
      "section_or_file_proximity": 0.4,
      "redundancy_penalty": 0.08
    }
  }
}
```

这使得 soft dependency 不是黑盒相似度，而是可解释的候选生成机制。

## 5. Hard + Soft Graph Merge

hard edge 和 soft edge 会合并成统一图：

```text
hard_edges.jsonl
soft_edges.jsonl
  -> hard_soft_edges.jsonl
```

代码入口：

```text
dependency_graph/scripts/merge_dependency_edges.py
```

合并后，如果同一对文档同时存在 hard 和 soft 关系，metadata 会保留：

```text
hard_labels
soft_labels
hard_weight
soft_weight
hard_relations
soft_relations
soft_features
```

这样做的目的不是把 hard 和 soft 混成一个不可解释的总分，而是让下游 packing 能同时利用二者，并让 stats 分开统计 hard/soft coverage。

## 6. Packing Objective

本文的核心目标函数写成：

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
  truncation penalty，窗口是否因为塞入过多文档导致大量截断。
```

当前实现中的 order-aware dependency 形式是：

```text
D_order(S)
= 1 / (|S|-1) * sum_{j=2..|S|} max_{i<j} w(d_i -> d_j)
```

含义是：对每个后文档 `d_j`，看它前面是否存在某个文档 `d_i` 能帮助它。如果存在高权重前驱，窗口在这个位置获得更高 utility。

后续论文中也可以把它写成饱和覆盖形式：

```text
C(d_j | S)
= 1 - exp(- sum_{i<j} w(d_i -> d_j))

D_order(S)
= 1 / (|S|-1) * sum_{j=2..|S|} C(d_j | S)
```

饱和形式能表达“多个中等强度前驱共同提供支持”，也能避免重复堆叠相似文档无限加分。

## 7. Hard-Gated Soft-Fill Packing

当前主方法是：

```text
dependency_aware_hard_gate_soft_fill
```

窗口构造流程：

```text
1. 从剩余文档中选择 anchor。
2. 在同 repo / collection 内，优先加入 hard dependency 文档，形成高置信 skeleton。
3. 再加入 soft dependency 文档，补充没有显式边但规则上相关的上下文。
4. 如果窗口仍未达到目标 utilization，用 token-fit 在同组内补齐。
5. 输出窗口时保持依赖源尽量位于依赖目标之前。
```

这个方法的设计逻辑是：hard dependency 负责保证窗口核心可靠，soft dependency 负责提升覆盖率，token-fit 负责避免窗口利用率太低。

它和其他 dependency 方法的区别如下：

```text
dependency_aware_high_precision_hard_only:
  只使用最高精度 hard relations，适合做最稳的主线对照。

dependency_aware_soft_rule_only:
  只使用 soft dependency，验证 soft 规则本身是否有信息量。

dependency_aware_hard_plus_soft_rule:
  hard 和 soft 同时参与 scoring，验证直接混合是否有效。

dependency_aware_hard_gate_soft_fill:
  hard 先定 skeleton，soft 再扩展，token-fit 最后补齐，是当前推荐主方法。
```

顺序消融：

```text
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

这两个方法复用主方法选出的同一组 docids，只改变窗口内部顺序。它们用于区分两件事：

```text
相关文档被放在一起是否有用？
依赖源出现在依赖目标前面是否额外有用？
```

## 8. 数据集构建

### 8.1 Repo-Main 主数据集

主实验使用真实代码仓库集合。每个 repo 中抽取：

```text
source code
tests
README
docs
configs
examples
```

后续可以继续扩展：

```text
issues
pull requests
commit messages
benchmark logs
API usage examples
```

repo 数据流：

```text
repo manifest
  -> clone_repo_manifest.py
  -> raw repos
  -> build_repo_corpus.py
  -> documents.jsonl
  -> build_dependency_edges.py
  -> hard_edges.jsonl
  -> build_soft_dependency_edges.py
  -> soft_edges.jsonl
  -> merge_dependency_edges.py
  -> hard_soft_edges.jsonl
  -> split_by_repo.py
  -> train / validation / test split
```

### 8.2 Mixed Repo + Tech/Web 泛化数据集

mixed 数据集使用 manifest-driven 采集，不做无限制网页爬取。支持：

```text
local_markdown
local_html
local_pdf
local_text
url_html
```

配置入口：

```text
data_pipeline/configs/datasets/tech_web_seed_manifest.tsv
data_pipeline/configs/datasets/mixed_repo_tech_web_v1.yaml
data_pipeline/configs/datasets/tech_web_large_manifest.tsv
data_pipeline/configs/datasets/mixed_repo_tech_web_v2.yaml
```

一键 pipeline：

```text
data_pipeline/scripts/build_mixed_hard_soft_dataset_pipeline.sh
```

mixed 数据流：

```text
external manifest
  -> build_external_corpus.py
  -> external_documents.jsonl
  -> build_mixed_corpus.py
  -> mixed documents.jsonl
  -> build_dependency_edges.py
  -> hard_edges.jsonl
  -> build_soft_dependency_edges.py
  -> soft_edges.jsonl
  -> merge_dependency_edges.py
  -> hard_soft_edges.jsonl
```

mixed 数据用于证明方法不是只能作用在代码文件上，但第一版论文主结论仍应锚定 repo-main。

### 8.2.1 v2 数据集角色

当前数据集分为三个层次：

```text
repo_main_v1
  已完成的基准版本，用于调试、回溯和小规模实验。

repo_main_v2_large
  后续正式主实验版本，目标 150-200 个 Python repo。

mixed_repo_tech_web_v2
  泛化版本，在 repo_main_v2_large 上加入技术文档、API 文档和教程网页。
```

v2 的目标不是简单扩大文本量，而是增加能产生 dependency 的材料类型：source、test、docs、readme、config、example、script、api_doc、tutorial、technical_doc。`repo_main_v2_large` 承担论文主结论，`mixed_repo_tech_web_v2` 用来证明方法可以迁移到代码仓库之外的技术材料组织。

### 8.3 Split 原则

数据划分必须按 group 进行，而不是按单文件随机切分。

代码仓库中按 repo 划分：

```text
train repos
validation repos
test repos
```

外部数据中按 collection 或 document_id 划分：

```text
train collections
validation collections
test collections
```

这样可以避免同一 repo 或同一技术文档的相邻 section 同时出现在训练和验证中，造成数据泄漏。

## 9. 实验矩阵

### 9.1 基础 Baselines

```text
random:
  随机打包，证明方法不是只比随机好。

length_aware:
  按长度或 token-fit 组织窗口，控制 utilization 因素。

same_repo:
  同 repo / collection 打包，控制局部性因素。

bm25:
  词面检索 baseline，控制 keyword overlap 因素。

semantic:
  TF-IDF 语义相似 baseline，控制主题相似因素。

datasculpt_lite:
  本地轻量 DataSculpt-style baseline，用于 smoke 和开发调试。

datasculpt_original:
  DataSculpt-compatible 正式 baseline。默认通过本项目的 local backend
  复用 DataSculpt 的 semantic partition / efficiency / integrity 思路，
  并保持原版 DataSculpt 的 export/import 输出格式。服务器若具备
  FlagEmbedding、Ray、FAISS 和上游 serverless/local Ray 环境，可以设置
  DATASCULPT_BACKEND=upstream 调用第三方原始 pipeline。
```

### 9.2 Dependency 方法组

```text
dependency_aware_full_graph:
  使用完整 hard graph 和 weak proximity。

dependency_aware_hard_then_token_fit:
  先加 dependency-linked 文档，再用 token-fit 补齐。

dependency_aware_hard_then_weak_then_token_fit:
  先 hard，再 weak proximity，再 token-fit。

dependency_aware_hard_only:
  只使用显式 hard relations，排除 weak proximity 和 soft edge。

dependency_aware_high_precision_hard_only:
  只使用 import/test-source/hyperlink 等最高精度 hard relations。

dependency_aware_soft_rule_only:
  只使用 rule-based soft dependency。

dependency_aware_soft_structure_only:
  只使用 soft edge 中的结构特征，不使用 BM25 / TF-IDF 分数。

dependency_aware_hard_plus_soft_rule:
  hard 和 soft 一起参与 scoring。

dependency_aware_hard_gate_semantic_fill:
  hard skeleton -> pure semantic fill -> token-fit filler。它是证明 soft dependency 不只是 semantic fill 的关键对照。

dependency_aware_hard_gate_soft_fill:
  hard skeleton -> structure-gated soft expansion -> token-fit filler。

dependency_aware_hard_gate_soft_fill_no_redundancy:
  和 hard_gate_soft_fill 相同，但关闭 redundancy penalty，用来验证去重约束是否真的有帮助。

dependency_aware_selective_hard_gate_soft_fill:
  hard skeleton -> structure-gated soft expansion -> selective token-fit。候选必须有足够 dependency gain，并默认过滤高冗余文档。

dependency_aware_selective_hard_gate_soft_fill_no_redundancy:
  selective 版本的 no-redundancy 消融，用来区分“选择性阈值”和“冗余过滤”分别带来的影响。
```

### 9.3 顺序消融

```text
dependency_aware_high_precision_same_docs_random_order
dependency_aware_high_precision_same_docs_reverse_order
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

这些方法不改变选中的文档集合，只改变窗口内顺序。它们是验证 order-aware claim 的关键。

## 10. 指标体系

### 10.1 Construction Metrics

这些指标不需要训练模型，用于检查 packing 是否按预期构造出了不同类型的窗口。

```text
token_utilization:
  tokens(S) / L，窗口是否被充分利用。

avg_docs_per_window:
  平均每个窗口包含多少 Document。

truncation_rate:
  文档是否因为超过窗口长度被大量截断。

semantic_similarity:
  窗口内部文档的语义/词项相似度。

redundant_pair_rate:
  窗口内部是否过度堆叠重复内容。

edge_coverage:
  所有 dependency edge 中，有多少被同窗覆盖。

weighted_edge_coverage:
  按边权加权后的 edge coverage。

hard_edge_coverage / weighted_hard_edge_coverage:
  hard dependency 的覆盖率。

soft_edge_coverage / weighted_soft_edge_coverage:
  soft dependency 的覆盖率。

avg_hard_order_dependency:
  hard edge 是否按正确方向出现在窗口中。

avg_soft_order_dependency:
  soft edge 是否按正确方向出现在窗口中。
```

### 10.2 Fairness Metrics

这些指标用于防止方法只是靠“看了更多 token”或“塞了更多同 repo 文件”获胜：

```text
matched utilization comparison
same_group_non_edge context gain
random_cross_group context gain
redundancy comparison
same_repo_pair_ratio
```

### 10.3 Post-Training Metrics

最终证明必须依赖训练后指标：

```text
long-context validation loss
dependency-sensitive validation loss
context gain
RepoBench / cross-file retrieval or completion
passkey / needle sanity probes
LongBench code-relevant subset
```

context gain 定义为：

```text
context_gain(A -> B) = loss(B alone) - loss(A + B)
```

这个指标不用于第一版 soft dependency 构图，而是在训练后验证模型是否真的更会利用依赖上下文。如果 `loss(A+B)` 比 `loss(B alone)` 更低，说明 A 对预测 B 有帮助。

## 11. 本地 Pre-Server 验证

本地阶段要完成：

```text
1. repo-main documents 和 edges 能稳定构建。
2. mixed repo + tech/web documents 和 edges 能跑通。
3. hard_edges.jsonl、soft_edges.jsonl、hard_soft_edges.jsonl 都能生成。
4. packing matrix 能输出每个方法的 packed JSONL。
5. summary.csv 包含 hard/soft coverage 和 order dependency 指标。
6. simple tokenizer smoke 通过。
7. 目标 tokenizer packing 在服务器前完成或明确记录阻塞原因。
```

推荐本地 smoke：

```bash
python dependency_graph/scripts/build_dependency_edges.py \
  --input data_pipeline/examples/code_docs.jsonl \
  --output artifacts/local/outputs/hard_soft_smoke/hard_edges.jsonl

python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents data_pipeline/examples/code_docs.jsonl \
  --output artifacts/local/outputs/hard_soft_smoke/soft_edges.jsonl

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges artifacts/local/outputs/hard_soft_smoke/hard_edges.jsonl \
  --soft-edges artifacts/local/outputs/hard_soft_smoke/soft_edges.jsonl \
  --output artifacts/local/outputs/hard_soft_smoke/hard_soft_edges.jsonl
```

然后运行 hard-soft packing matrix：

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input data_pipeline/examples/code_docs.jsonl \
  --edges artifacts/local/outputs/hard_soft_smoke/hard_soft_edges.jsonl \
  --output-dir artifacts/local/outputs/hard_soft_smoke/packed \
  --methods same_repo,bm25,semantic,datasculpt_lite,dependency_aware_high_precision_hard_only,dependency_aware_soft_rule_only,dependency_aware_soft_structure_only,dependency_aware_hard_plus_soft_rule,dependency_aware_hard_gate_semantic_fill,dependency_aware_hard_gate_soft_fill,dependency_aware_hard_gate_soft_fill_no_redundancy,dependency_aware_selective_hard_gate_soft_fill,dependency_aware_selective_hard_gate_soft_fill_no_redundancy,dependency_aware_hard_plus_soft_same_docs_random_order,dependency_aware_hard_plus_soft_same_docs_reverse_order \
  --max-tokens 512 \
  --tokenizer simple \
  --summary artifacts/local/outputs/hard_soft_smoke/packed/summary.csv
```

## 12. 8 卡服务器训练计划

服务器环境是单节点 8 GPU + NVLink。训练阶段建议先从 7B + 8K + LoRA/QLoRA 开始，不要一开始做 full-parameter fine-tuning。

推荐阶段：

```text
Stage A: 8K smoke run
  跑 same_repo、datasculpt_original 或 datasculpt_lite、dependency_aware_hard_gate_soft_fill。

Stage B: 8K main run
  跑主表方法，固定模型、tokenizer、训练 token budget。

Stage C: order ablation
  跑 same-docs random/reverse order。

Stage D: selected second seed
  只对 top methods 做第二 seed。

Stage E: optional 16K stretch
  如果 8K 结果有正信号，再做更长上下文。
```

训练日志必须记录：

```text
git commit
dataset version
packing method
model path
tokenizer
context length
active training tokens
micro batch size
gradient accumulation
number of GPUs
precision
LoRA/QLoRA config
optimizer
learning rate
tokens/sec
peak memory
validation loss
evaluation metrics
```

## 13. 当前项目状态

已经实现：

```text
repo corpus construction
external Markdown / HTML / PDF / text / URL corpus construction
hard dependency graph construction
rule-based soft dependency graph construction
hard + soft graph merge
high-precision edge filtering
random / length-aware / same-repo / BM25 / semantic / DataSculpt-lite baselines
DataSculpt-original adapter, local backend, and optional upstream checkout
explicitly named dependency-aware packers
hard-soft dependency-aware packers
hard/soft edge coverage metrics
order ablations
context-gain validation data and scoring entry
QLoRA server training entry
pipeline IO guide
paper draft workspace
```

尚未完成：

```text
repo_main_v1 target-tokenizer hard-soft final packing
mixed_repo_tech_web_v1 full data rebuild and inspection
8-GPU smoke run
formal training results
RepoBench / long-context benchmark comparison
final thesis/paper result tables
```
