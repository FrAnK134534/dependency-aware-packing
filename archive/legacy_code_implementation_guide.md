# Code Implementation Guide: 导师追问时如何讲清楚代码实现

这份文档专门回答一个问题：

```text
这个项目不是只有 dependency-aware packing 的想法，代码里到底是怎么实现的？
```

它和 `project_docs/pipeline_io_guide.md` 的区别是：

```text
project_docs/pipeline_io_guide.md:
  重点讲脚本输入输出，例如 documents.jsonl -> edges.jsonl -> packed.jsonl。

project_docs/code_implementation_guide.md:
  重点讲代码内部怎么做，例如 Document 怎么表示、dependency edge 怎么抽、
  soft score 怎么算、packing 怎么选文档、训练脚本怎么读 packed JSONL。
```

如果导师问“你具体怎么实现的”，优先看这份文档。

## 1. 总体代码结构

这个项目可以按三层理解：

```text
scripts/        负责把流程串起来，是命令行入口。
implementation/src/dapacking/  负责核心算法和数据结构，是项目主体实现。
configs/        负责实验参数和方法列表，避免把实验条件写死在代码里。
```

更具体地说：

```text
数据准备:
  data_pipeline/scripts/*.py
  implementation/src/dapacking/data/corpus.py
  implementation/src/dapacking/data/collectors/

dependency 构建:
  dependency_graph/scripts/build_dependency_edges.py
  dependency_graph/scripts/build_soft_dependency_edges.py
  dependency_graph/scripts/merge_dependency_edges.py
  implementation/src/dapacking/graph/dependency.py
  implementation/src/dapacking/graph/soft_dependency.py
  implementation/src/dapacking/graph/edges.py

packing:
  packing_strategies/scripts/run_packing.py
  packing_strategies/scripts/run_packing_matrix.py
  implementation/src/dapacking/packing/packers.py

指标统计:
  packing_strategies/scripts/summarize_packing.py
  implementation/src/dapacking/metrics/stats.py

训练和评测:
  training_server/scripts/run_7b_8k_qlora.sh
  training_server/scripts/train_causal_lm_qlora.py
  evaluation/scripts/*.py

DataSculpt baseline:
  baseline_methods/scripts/run_datasculpt_original.sh
  baseline_methods/scripts/run_datasculpt_local.py
  baseline_methods/scripts/export_datasculpt_input.py
  baseline_methods/scripts/import_datasculpt_output.py
```

可以给导师的简短回答：

> 项目把“数据构建、dependency 构图、packing、统计、训练”拆成独立模块。脚本只负责串流程，真正的算法逻辑在 `implementation/src/dapacking/` 里。这样后续改 dependency 规则、改 soft score、改 packing 策略时，不需要推翻整个工程。

## 2. 数据结构层

核心文件：

```text
implementation/src/dapacking/data/documents.py
implementation/src/dapacking/graph/edges.py
implementation/src/dapacking/utils/io.py
```

### 2.1 Document

这个模块解决什么问题：

```text
把代码文件、README、技术文档 section、网页 section 等不同来源统一成一种格式。
```

核心输入是什么：

```json
{
  "docid": "repo_a:src/model.py",
  "content": "...",
  "metadata": {
    "repo": "repo_a",
    "path": "src/model.py",
    "source_type": "source",
    "language": "python"
  }
}
```

核心输出是什么：

```text
Document 对象。
```

关键代码逻辑是什么：

`Document` 是一个 dataclass，只有三个核心字段：

```text
docid     唯一 ID，例如 repo:src/model.py
content   文档正文
metadata  repo、path、source_type、collection、section_index 等信息
```

同时它提供一些常用属性：

```text
repo           从 metadata["repo"] 取仓库名
collection    外部文档集合名，默认也可以等于 repo
path          文件路径或文档内部路径
suffix        文件后缀，例如 .py / .md
parent        父目录
filename      文件名
source_type   source / test / readme / docs / config / example 等
```

为什么这样做：

```text
dependency 规则和 packing 策略都需要知道“这个文档是什么角色”。
例如 source_type=test 时，它可能和 source 文件形成 test_source_relation；
path=src/model.py 时，README 或 docs 里显式提到 src/model.py 才能建边。
```

导师可能问的问题：

```text
为什么不直接用字符串列表，而要封装 Document？
```

可以怎么回答：

> 因为 packing 不只是拼接文本，还要用 repo、path、source_type、section_index 等结构信息。Document 把文本和元数据绑在一起，后续 hard dependency、soft dependency、split、metrics 都可以复用同一个表示。

### 2.2 DependencyEdge

这个模块解决什么问题：

```text
把“文档 A 对文档 B 有帮助”表示成有向边。
```

核心输入是什么：

```text
source Document
target Document
relation label
weight
metadata
```

核心输出是什么：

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

关键代码逻辑是什么：

`DependencyEdge` 也是 dataclass，核心是：

```text
source_docid -> target_docid
relation     关系名称，可以是多个 label 拼起来
weight       边权
metadata     记录 labels、路径、repo、soft feature 等解释信息
```

为什么是有向边：

```text
因为 causal LM 训练时只能用前文预测后文。
如果 A 能帮助理解 B，窗口里更理想的顺序是 A 在前，B 在后。
```

导师可能问的问题：

```text
你的 dependency 图是 BFS 还是 DFS？
```

可以怎么回答：

> 构图不是 BFS/DFS，而是 pairwise rule extraction。也就是对同一 repo 或 collection 内的文档对做规则判断，满足 import/test/hyperlink/soft-rule 等条件就生成 A -> B 的有向边。BFS/DFS 是图遍历方法，而这里首先要解决的是“哪些文档之间有边”。

### 2.3 PackedSample

这个模块解决什么问题：

```text
把一个最终训练窗口表示成统一 JSONL。
```

核心输入是什么：

```text
一组被选中的 Document
packing method name
窗口文本 content
统计信息 stats
```

核心输出是什么：

```json
{
  "sample_id": "dependency_aware_hard_gate_soft_fill_000001",
  "method": "dependency_aware_hard_gate_soft_fill",
  "docids": ["repo:src/model.py", "repo:tests/test_model.py"],
  "content": "<doc ...>...</doc>\n\n<doc ...>...</doc>",
  "stats": {
    "tokens": 8192,
    "num_docs": 2,
    "token_utilization": 1.0
  }
}
```

关键代码逻辑是什么：

`PackedSample` 是训练脚本真正读取的单位。`packers.py` 会把选中的 documents 用：

```text
<doc id="..." path="...">
...
</doc>
```

包起来，再拼成一个 long-context training sample。

导师可能问的问题：

```text
训练时模型看到的是 docid 和 path 吗？
```

可以怎么回答：

> 会看到。每个文档被包在 `<doc id=... path=...>` 里，这样模型不仅看到正文，也看到基本边界和路径信息。这个格式对所有 packing 方法一致，所以不同方法的差异主要来自窗口里选了哪些文档和顺序如何。

## 3. 数据构建层

核心文件：

```text
data_pipeline/scripts/build_repo_corpus.py
data_pipeline/scripts/build_external_corpus.py
data_pipeline/scripts/build_mixed_corpus.py
implementation/src/dapacking/data/corpus.py
implementation/src/dapacking/data/collectors/
```

这个模块解决什么问题：

```text
把真实代码仓库、网页、PDF、Markdown、HTML、普通文本统一变成 Document JSONL。
```

核心输入是什么：

代码仓库输入：

```text
data_pipeline/raw/python50_repos_local_manifest.txt
artifacts/local/raw_repos/repos/<repo_name>/
```

外部文档输入：

```text
data_pipeline/configs/datasets/tech_web_seed_manifest.tsv
```

核心输出是什么：

```text
documents.jsonl
external_documents.jsonl
mixed_documents.jsonl
```

关键代码逻辑是什么：

代码仓库数据流：

```text
repo manifest
-> clone_repo_manifest.py
-> artifacts/local/raw_repos/repos/
-> build_repo_corpus.py
-> Document JSONL
```

`build_repo_corpus.py` 会遍历 repo 文件，识别：

```text
source code
tests
README
docs
configs
examples
```

然后给每个文件生成 `Document`。

外部文档数据流：

```text
external manifest
-> build_external_corpus.py
-> collectors
-> section-level Document JSONL
```

外部文档会保留：

```text
collection
document_id
section_id
section_title
section_index
source_kind
url
license
```

为什么要统一成 Document JSONL：

```text
后面的 dependency 构图和 packing 不关心原始数据来自代码仓库还是网页。
只要都变成 Document，就能走同一套 graph -> packing -> training 流程。
```

导师可能问的问题：

```text
代码和技术文档这么不一样，怎么能放进同一套方法？
```

可以怎么回答：

> 原始数据不同，但中间表示统一成 Document。代码依赖可以用 import/test/config 等规则，技术文档可以用 hyperlink/citation/API usage/section neighbor 等规则。方法不是依赖某一种文件格式，而是依赖“文档之间是否存在可解释关系”。

## 4. hard dependency 构建层

核心文件：

```text
implementation/src/dapacking/graph/dependency.py
implementation/src/dapacking/graph/edges.py
dependency_graph/scripts/build_dependency_edges.py
dependency_graph/configs/relations/main_high_precision.yaml
```

这个模块解决什么问题：

```text
从 Document 列表中抽取显式、可解释、高置信的结构依赖边。
```

核心输入是什么：

```text
documents.jsonl
```

核心输出是什么：

```text
dependency_edges.jsonl
hard_edges.jsonl
```

关键代码逻辑是什么：

hard dependency 的核心是规则判断，而不是模型打分。主要规则包括：

```text
import_relation:
  A 是被 import 的源文件，B 是 import 它的代码文件。

test_source_relation:
  A 是 source/script，B 是测试文件，并且 B import 或显式提到 A。

config_script_relation:
  config 显式调用 script，或者 script 显式读取 config。

readme_code_relation / docs_code_relation:
  README/docs 显式提到目标 path、module、class/function/API symbol。

hyperlink_relation:
  文档 A 显式链接到文档 B 的 URL / path / anchor。

citation_relation:
  论文或技术文档显式引用 DOI、标题、bibkey、URL。

api_doc_usage_relation:
  API 文档和 usage/example/tutorial 中的 API 调用形成关系。
```

`edges.py` 不是对所有文档做无脑全局两两比较，而是先按 repo / collection / document_set 分组，再在组内做规则抽边。这样可以减少跨 repo 噪声，也能防止训练/验证数据混在一起。

边权来自 `DEFAULT_WEIGHTS`：

```text
import_relation        1.0
test_source_relation   0.9
hyperlink_relation     0.75
same_directory         0.25
same_repo              0.1
soft_rule_dependency   0.45
```

权重的含义不是“真实概率”，而是 packing 时的优先级。越可靠、越可能帮助后文档的关系，权重越高。

导师可能问的问题：

```text
为什么不用 BFS/DFS 构图？
```

可以怎么回答：

> BFS/DFS 要先有图才能遍历。我们这里的难点是怎么从文档内容和元数据中构建边，所以构图阶段是 pairwise rule extraction。等图建好以后，packing 阶段也不是遍历整个图，而是在 token budget 下做 weighted greedy selection。

导师可能继续问：

```text
hard dependency 为什么可信？
```

可以怎么回答：

> 因为 hard dependency 必须有显式证据，例如 import、测试文件引用源文件、README/docs 显式提到路径或 symbol、文档显式 hyperlink。它不是只看语义相似，所以比纯 embedding similarity 更可解释。

## 5. soft dependency 构建层

核心文件：

```text
implementation/src/dapacking/graph/soft_dependency.py
dependency_graph/scripts/build_soft_dependency_edges.py
dependency_graph/configs/relations/soft_rule_default.yaml
```

这个模块解决什么问题：

```text
hard dependency 精度高但召回有限。soft dependency 用规则生成“可能有关”的弱依赖候选，补充 hard edge 覆盖不到的隐性关系。
```

核心输入是什么：

```text
documents.jsonl
soft_rule_default.yaml
```

核心输出是什么：

```text
soft_edges.jsonl
```

关键代码逻辑是什么：

soft dependency 不使用 base model，也不使用 `loss(B alone) - loss(A + B)` 构图。当前实现是 structure-gated rule-based scoring：先判断候选是否有结构证据，再用多个 feature 计算分数。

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

每个 feature 的作用：

```text
bm25_score:
  看 A 和 B 是否共享关键词，偏词面检索。

tfidf_score:
  看 A 和 B 是否主题相似，偏轻量语义。

shared_symbol_score:
  看是否共享函数名、类名、API 名、配置键、术语。
  这对代码和技术文档特别重要，因为符号往往比普通词更有指向性。

path_module_score:
  看路径、模块名、文件 stem 是否相关。
  例如 model.py、test_model.py、model.md 可能围绕同一功能。

role_transition_prior:
  给不同文件角色之间的方向关系一个先验。
  例如 source -> test、config -> script、api_doc -> example。

section_or_file_proximity:
  利用 repo、collection、document_id、section_index、目录、域名等结构邻近信息。

redundancy_penalty:
  如果 A 和 B 太重复，就降低分数，避免窗口里堆一堆几乎一样的文本。
```

这里最关键的一点是：`bm25_score` 和 `tfidf_score` 只能加分，不能单独让一条 soft edge 成立。候选必须至少命中一种结构门控信号，例如：

```text
shared_symbol_score:
  共享函数名、类名、API 名、配置键或术语。

path_module_score:
  路径、模块、文件 stem 有明显关系。

role_transition_prior:
  文件角色方向有意义，例如 source -> test、api_doc -> example。

section_or_file_proximity:
  同一 document 的相邻 section、同一 parent、同一域名等足够强的结构邻近。
```

这样做是为了避免 soft dependency 退化成普通 BM25/semantic packing。BM25/TF-IDF 仍然有用，但它们只负责在已经有结构证据的候选中做排序加权。

代码上会先构建候选集合，而不是对大组内所有文档两两精算。候选来源包括：

```text
token postings
symbol postings
path postings
parent directory
document_id
source_type prior
```

然后只对候选计算 feature 和最终 score。

输出的 soft edge 统一使用：

```text
relation = soft_rule_dependency
```

metadata 里会保留：

```text
soft_features:
  bm25_score
  tfidf_score
  shared_symbol_score
  path_module_score
  role_transition_prior
  section_or_file_proximity
  redundancy_penalty
soft_gate_hits:
  命中的结构门控特征
structure_gated:
  是否通过结构门控
```

导师可能问的问题：

```text
soft dependency 会不会很主观？
```

可以怎么回答：

> 它确实比 hard dependency 弱，所以我没有把它当强证据，而是作为候选扩展层。当前版本还加了 structure gate：BM25/TF-IDF 只能加分，不能单独建边；每条 soft edge 会记录 feature breakdown 和 soft_gate_hits。最终是否有用，不靠口头证明，而是通过 packing metrics、semantic-fill 对照、order ablation、训练后 context gain 和 downstream evaluation 比较。

导师可能继续问：

```text
为什么不直接用 base model 算 loss reduction 来构图？
```

可以怎么回答：

> 第一版不用 base model，是为了避免构图成本过高，也避免 dependency graph 依赖某个特定模型。loss reduction 更适合作为训练后验证指标或后续增强版，而不是第一版数据构建流程的必要条件。

## 6. hard + soft 合并层

核心文件：

```text
dependency_graph/scripts/merge_dependency_edges.py
implementation/src/dapacking/graph/edges.py
```

这个模块解决什么问题：

```text
把 hard_edges.jsonl 和 soft_edges.jsonl 合成一个 hard_soft_edges.jsonl，供 packing 统一使用。
```

核心输入是什么：

```text
hard_edges.jsonl
soft_edges.jsonl
```

核心输出是什么：

```text
hard_soft_edges.jsonl
```

关键代码逻辑是什么：

如果一对文档只有 hard edge：

```text
保留 hard relation 和 hard weight。
```

如果一对文档只有 soft edge：

```text
保留 soft_rule_dependency 和 soft feature breakdown。
```

如果同一对文档同时有 hard 和 soft：

```text
metadata 里同时保留：
  hard_labels
  soft_labels
  hard_weight
  soft_weight
  hard_relations
  soft_relations
  soft_features
```

为什么不直接混成一个不可解释总分：

```text
因为后续分析要分别回答：
  hard dependency 覆盖率有没有提高？
  soft dependency 覆盖率有没有提高？
  hard + soft 一起是否提升 order dependency？
```

导师可能问的问题：

```text
hard 和 soft 合并后会不会看不出来窗口是靠谁提升的？
```

可以怎么回答：

> 不会。合并文件只是给 packing 一个统一入口，但 metadata 里保留 hard/soft 的来源和权重。`stats.py` 也会分开统计 hard_edge_coverage、soft_edge_coverage 和 hard_soft_edge_coverage。

## 7. packing 实现层

核心文件：

```text
implementation/src/dapacking/packing/packers.py
packing_strategies/scripts/run_packing.py
packing_strategies/scripts/run_packing_matrix.py
```

这个模块解决什么问题：

```text
在固定 max_tokens 下，把 Document 组织成 long-context training windows。
```

核心输入是什么：

```text
split_docs.jsonl
dependency_edges.jsonl 或 hard_soft_edges.jsonl
method name
max_tokens
tokenizer
```

核心输出是什么：

```text
<method>_8192.jsonl
summary.csv
```

### 7.1 普通 baseline

`random`：

```text
随机打乱文档，然后顺序填窗口。
```

它验证：

```text
你的方法是否至少比无结构随机组织更好。
```

`length_aware`：

```text
按长度排序，让窗口尽量填满。
```

它验证：

```text
你的方法不是只因为 token utilization 高才好。
```

`same_repo`：

```text
按 repo / collection 分组，在同组内填窗口。
```

它验证：

```text
你的方法是否超过简单局部性。
```

`bm25`：

```text
选一个 anchor，用 BM25 找关键词相关文档。
```

它验证：

```text
dependency-aware 是否超过词面检索。
```

`semantic`：

```text
用 TF-IDF cosine 找轻量语义相似文档。
```

它验证：

```text
dependency-aware 是否超过主题相似 packing。
```

`datasculpt_lite`：

```text
用 TF-IDF coherence、token-fit efficiency、repo integrity、redundancy penalty 做本地轻量 DataSculpt-style baseline。
```

它验证：

```text
你的方法是否超过一个更强的语义/效率混合 baseline。
```

### 7.2 dependency-aware baseline

通用 dependency packer 的核心过程：

```text
1. 读取或构建 dependency_edges。
2. 把边转成 source -> target -> score 的查找表。
3. 从剩余文档中选 anchor。
4. 找和当前窗口已有文档有依赖边的候选。
5. 选分数最高且能放进 max_tokens 的文档。
6. 重复直到没有合适候选。
7. 如果启用 token-fit，再用同 repo / collection 文档补齐窗口。
8. 写出 PackedSample。
```

这不是 BFS，也不是 DFS。

更准确的说法是：

```text
anchor-based weighted greedy expansion
```

导师可能问的问题：

```text
为什么不用 BFS？
```

可以怎么回答：

> BFS 只关心层数，不关心边权、窗口剩余 token、冗余、hard/soft 优先级。packing 的目标不是遍历图，而是在 8192 token 内选最有价值的文档组合，所以用 weighted greedy expansion 更合适。

导师可能问：

```text
为什么不用 DFS？
```

可以怎么回答：

> DFS 会沿着一条链走很深，但训练窗口不一定需要一条很长依赖链。我们更关心当前窗口中每个后文档是否有前文档支持，所以用贪心选择高权重、可放入窗口的文档。

### 7.3 hard-gate-soft-fill 主方法

主方法：

```text
dependency_aware_hard_gate_soft_fill
dependency_aware_selective_hard_gate_soft_fill
```

它的窗口填充逻辑是：

```text
1. 选择 anchor。
2. 先用 high-precision hard dependency 扩展窗口。
3. 再用 structure-gated soft dependency 扩展窗口。
4. 最后用 token-fit filler 提升 utilization。
5. 保持 dependency-aware ordering，让可能有帮助的文档尽量出现在目标文档前面。
```

为什么叫 hard-gate-soft-fill：

```text
hard-gate:
  窗口核心优先由可靠显式依赖构成。

soft-fill:
  hard edge 不够时，用 soft candidates 扩展上下文。

token-fit:
  最后补齐窗口，避免利用率过低导致训练不公平。
```

当前还实现了一个更严格的 selective 版本：

```text
dependency_aware_selective_hard_gate_soft_fill
```

它不是每个候选都加入，而是增加两个低成本 gate：

```text
dependency gain threshold:
  候选文档必须和当前窗口已有文档之间有足够强的 hard/soft dependency。

redundancy threshold:
  候选文档不能和当前窗口里已有文档过度重复。
```

这一步暂时不是 saturated marginal gain，只是选择性阈值版本。它的作用是先验证“不是所有同 repo / soft candidate 都应该进入窗口”这个想法，成本比完整子图优化低很多。

为了验证 redundancy 是否真的有用，还实现了 no-redundancy 消融：

```text
dependency_aware_hard_gate_soft_fill_no_redundancy
dependency_aware_selective_hard_gate_soft_fill_no_redundancy
```

导师可能问的问题：

```text
hard 和 soft 可以同时加入吗？和“先强依赖再弱依赖”有什么差别？
```

可以怎么回答：

> 可以同时加入，但主方法不是简单相加，而是分阶段使用。hard dependency 先构成窗口骨架，soft dependency 再补充隐性相关文档，最后 token-fit 保证窗口利用率。这样既保留 high precision，又提高 recall。

### 7.4 order ablation

相关方法：

```text
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
dependency_aware_high_precision_same_docs_random_order
dependency_aware_high_precision_same_docs_reverse_order
```

关键代码逻辑：

```text
先用主方法选出同一组 docids。
然后只改变窗口内部顺序。
```

这样能回答：

```text
收益是来自“选中了同一批相关文档”，还是来自“dependency-aware ordering”？
```

导师可能问的问题：

```text
为什么上服务器前就能做 order ablation？
```

可以怎么回答：

> 因为 order ablation 先不需要训练模型，它检查的是 packing 结构本身。同一批文档如果按 dependency 顺序排列，order_dependency 更高；随机或反向排列后下降，就说明排序确实改变了 causal LM 能看到的依赖方向。

## 8. DataSculpt baseline 实现层

核心文件：

```text
baseline_methods/scripts/run_datasculpt_original.sh
baseline_methods/scripts/run_datasculpt_local.py
baseline_methods/scripts/export_datasculpt_input.py
baseline_methods/scripts/import_datasculpt_output.py
baseline_methods/DataSculpt/
```

这个模块解决什么问题：

```text
把 DataSculpt 作为外部 semantic/data-construction baseline 纳入实验矩阵。
```

核心输入是什么：

```text
split_docs.jsonl
edges.jsonl
max_tokens
```

核心输出是什么：

```text
datasculpt_original_8192.jsonl
datasculpt_original_summary.csv
```

关键代码逻辑是什么：

默认路径：

```text
DATASCULPT_BACKEND=local
```

流程是：

```text
export_datasculpt_input.py
  把本项目 Document JSONL 转成 DataSculpt-style input。

run_datasculpt_local.py
  用本地可复现的 semantic partition / token-fit / integrity packing 生成窗口。

import_datasculpt_output.py
  把 DataSculpt-style output 转回本项目 PackedSample JSONL，并计算 summary。
```

如果设置：

```text
DATASCULPT_BACKEND=upstream
```

则会尝试调用 `baseline_methods/DataSculpt` 原始 pipeline。这个路径需要上游依赖，例如 FlagEmbedding、Ray、FAISS、serverless 或本地 Ray 环境。

导师可能问的问题：

```text
你现在的 datasculpt_original 是不是严格原版？
```

可以怎么回答：

> 当前默认是 DataSculpt-compatible local backend，保持 DataSculpt 的输入输出契约和核心 semantic/data-construction baseline 角色，不依赖上游 serverless/Ray 环境。严格 upstream 路径保留为可选增强，如果服务器环境装齐，可以切到 `DATASCULPT_BACKEND=upstream`。

导师可能继续问：

```text
那 datasculpt_lite 和 datasculpt_original 有什么区别？
```

可以怎么回答：

> `datasculpt_lite` 是项目内快速 baseline，直接在 `packers.py` 里实现，适合 smoke。`datasculpt_original` 走外部 adapter，输出独立 packed JSONL 和 summary，更适合作为正式 semantic/data-construction baseline。

## 9. 指标统计层

核心文件：

```text
implementation/src/dapacking/metrics/stats.py
packing_strategies/scripts/summarize_packing.py
evaluation/scripts/check_packing_fairness.py
```

这个模块解决什么问题：

```text
把 packed JSONL 转成可比较的 summary.csv。
```

核心输入是什么：

```text
packed JSONL
dependency edges JSONL
```

核心输出是什么：

```text
summary.csv
fairness_check.csv
```

关键代码逻辑是什么：

基础 packing 指标：

```text
avg_token_utilization:
  平均每个窗口用了多少比例的 max_tokens。

avg_num_docs:
  每个窗口平均有多少文档。

avg_truncation_rate:
  文档被截断的比例。

avg_semantic_similarity:
  窗口内部文档平均相似度。

avg_redundant_pair_rate:
  窗口里高度重复文档对的比例。
```

dependency 指标：

```text
edge_coverage:
  所有候选 dependency edge 中，有多少边被同一个窗口覆盖。

weighted_edge_coverage:
  按边权加权后的覆盖率。

avg_order_dependency:
  只计算 source 在 target 前面的有向依赖贡献。
```

hard/soft 分开统计：

```text
hard_edge_coverage
soft_edge_coverage
hard_soft_edge_coverage

weighted_hard_edge_coverage
weighted_soft_edge_coverage
weighted_hard_soft_edge_coverage
```

order dependency 的核心形式：

```text
D_order(S)
= 1 / (|S|-1) * sum_{j=2..|S|} max_{i<j} w(d_i -> d_j)
```

含义是：

```text
对每个后文档 d_j，看它前面是否有某个 d_i 能帮助它。
如果有高权重前驱，这个位置得分高。
如果依赖文档放反了，得分就低。
```

导师可能问的问题：

```text
你是不是用自己定义的指标证明自己好？
```

可以怎么回答：

> 所以项目不只看 dependency coverage，也看 token utilization、truncation、redundancy、same_repo_pair_ratio、matched utilization，以及训练后的 validation loss、context gain 和 RepoBench 等外部任务。dependency 指标主要用于解释 packing 结构，最终效果还要看训练后评测。

## 10. context gain 评测层

核心文件：

```text
evaluation/scripts/build_dependency_validation.py
evaluation/scripts/build_context_gain_controls.py
evaluation/scripts/score_dependency_validation.py
implementation/src/dapacking/metrics/validation.py
```

这个模块解决什么问题：

```text
训练后验证模型是否真的更会利用 dependency context。
```

核心输入是什么：

```text
dependency edges
validation documents
训练后的模型或 adapter
```

核心输出是什么：

```text
dependency_validation.jsonl
context_gain_controls.jsonl
context gain score file
```

关键代码逻辑是什么：

构造 dependency validation 时，项目会从 dependency edges 中抽取：

```text
A -> B
```

其中 A 是可能帮助 B 的上下文。训练后比较：

```text
loss(B alone)
loss(A + B)
```

context gain 定义为：

```text
context_gain(A -> B) = loss(B alone) - loss(A + B)
```

如果加上 A 后 B 的 loss 下降，说明模型能从 A 中获得帮助。

负控包括：

```text
same_group_non_edge:
  同 repo / collection，但没有 dependency edge 的文档对。

random_cross_group:
  随机跨 repo / collection 文档对。
```

导师可能问的问题：

```text
context gain 是否用于构建 soft dependency？
```

可以怎么回答：

> 当前第一版不用。context gain 是训练后验证指标，不参与构图。这样可以避免用模型评测结果反过来定义训练数据，保持构图方法轻量、可解释、可复现。

## 11. 训练实现层

核心文件：

```text
training_server/scripts/run_7b_8k_qlora.sh
training_server/scripts/train_causal_lm_qlora.py
```

这个模块解决什么问题：

```text
把 packed JSONL 作为 long-context continued training 数据，跑 LoRA/QLoRA。
```

核心输入是什么：

```text
MODEL
TOKENIZER
TRAIN_FILE
VALIDATION_FILE
OUTPUT_DIR
MAX_SEQ_LENGTH
NPROC_PER_NODE
```

典型命令：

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

核心输出是什么：

```text
训练日志
checkpoint
final_adapter
validation loss
```

关键代码逻辑是什么：

`run_7b_8k_qlora.sh` 负责设置参数并调用：

```text
torchrun --nproc_per_node=8 training_server/scripts/train_causal_lm_qlora.py
```

`train_causal_lm_qlora.py` 负责：

```text
1. 加载 tokenizer。
2. 加载 causal LM。
3. 如果启用 load_in_4bit，就用 BitsAndBytesConfig 做 QLoRA。
4. 用 PEFT 注入 LoRA。
5. 读取 packed JSONL 的 content 字段。
6. tokenizer 截断到 max_seq_length。
7. 用 DataCollatorForLanguageModeling 做 causal LM 训练。
8. 保存 final_adapter。
```

训练时模型读到的是：

```text
PackedSample["content"]
```

也就是已经拼好的长上下文窗口，而不是重新在训练时做 packing。

导师可能问的问题：

```text
不同方法训练时除了 packing 是否还有别的变量？
```

可以怎么回答：

> 正式实验要求只改变 `TRAIN_FILE` 和 `VALIDATION_FILE`，也就是 packed JSONL。模型、tokenizer、context length、LoRA/QLoRA 参数、优化器、训练 token budget 都保持一致。

导师可能问：

```text
为什么用 QLoRA？
```

可以怎么回答：

> 因为需要跑多个 packing baseline 和 ablation，全参训练成本太高。QLoRA 能在 8 卡环境下更现实地完成对比实验。关键不是 QLoRA 本身，而是所有方法都用同一训练配置。

## 12. 一条完整代码链路怎么讲

如果导师让你从头讲，可以按这条线：

```text
1. 原始 repo / external manifest
2. build_repo_corpus.py / build_external_corpus.py
3. 得到 Document JSONL
4. build_dependency_edges.py 构建 hard edges
5. build_soft_dependency_edges.py 构建 soft edges
6. merge_dependency_edges.py 合并 hard_soft_edges
7. split_by_repo.py 按 repo / collection 划分 train / validation / test
8. run_packing_matrix.py 对不同 packing 方法生成 packed JSONL
9. stats.py 生成 summary.csv
10. run_7b_8k_qlora.sh 读取 packed JSONL 训练模型
11. score_dependency_validation.py 做训练后 context gain 评测
```

对应一句话：

> 我不是直接把 repo 文本塞给模型，而是先把原始数据统一成 Document，再构建 hard/soft dependency graph，然后用不同 packing 策略在固定 token budget 下生成训练窗口，最后用同一个模型和训练配置比较这些窗口是否带来更好的长上下文学习效果。

## 13. 导师高频追问速答

### Q1: dependency 图是怎么来的？

不是 BFS/DFS，而是规则抽边：

```text
同组文档 A/B
-> 检查 import/test/config/docs/hyperlink/citation 等关系
-> 满足规则就生成 A -> B
```

### Q2: soft dependency 是不是拍脑袋？

不是单一拍脑袋规则，而是多个可解释 feature 加权：

```text
structure gate(shared symbol / path-module / role / proximity)
+ BM25 + TF-IDF + shared symbol + path/module + role prior + proximity - redundancy
```

而且每条边都会记录 feature breakdown 和 gate hits。也就是说，它不是只看“文本像不像”，而是要求至少有一点结构证据。

### Q3: packing 是怎么选窗口的？

不是遍历图，而是：

```text
anchor-based weighted greedy expansion
```

主方法顺序是：

```text
hard dependency -> soft dependency -> token-fit
```

### Q4: 为什么需要 order-aware？

因为 causal LM 只能用前文预测后文。如果 A 帮助 B，窗口里最好是：

```text
A before B
```

而不是只要 A 和 B 共现就算好。

### Q5: DataSculpt 是否已经能对比？

能。当前 `datasculpt_original` 默认走 local backend，能产出 packed JSONL 和 summary。严格上游 DataSculpt pipeline 保留为可选 `DATASCULPT_BACKEND=upstream`。

### Q6: 训练前这些指标能证明方法一定有效吗？

不能。训练前 packing 指标只能说明窗口结构更符合设计目标。真正有效性还要看服务器训练后的：

```text
validation loss
context gain
RepoBench / cross-file tasks
needle/passkey 等 probe
```

### Q7: 项目现在最核心的实现贡献是什么？

可以这样说：

> 核心实现贡献是把长上下文训练样本构造拆成了可执行流水线：Document 统一表示、hard/soft dependency graph 构建、hard-gate-soft-fill packing、order ablation、fairness/coverage metrics、QLoRA training entry。它不是只提出 dependency-aware 的口头想法，而是已经能生成可训练的 packed JSONL 并接入服务器训练流程。

## 14. 后续如果要改进，应该改哪里

如果要改 hard dependency：

```text
implementation/src/dapacking/graph/dependency.py
implementation/src/dapacking/graph/edges.py
dependency_graph/configs/relations/main_high_precision.yaml
```

如果要改 soft dependency：

```text
implementation/src/dapacking/graph/soft_dependency.py
dependency_graph/configs/relations/soft_rule_default.yaml
dependency_graph/scripts/build_soft_dependency_edges.py
```

如果要改 packing 策略：

```text
implementation/src/dapacking/packing/packers.py
packing_strategies/scripts/run_packing_matrix.py
packing_strategies/configs/experiment_matrix.yaml
```

如果要改指标：

```text
implementation/src/dapacking/metrics/stats.py
evaluation/scripts/check_packing_fairness.py
```

如果要改训练：

```text
training_server/scripts/run_7b_8k_qlora.sh
training_server/scripts/train_causal_lm_qlora.py
training_server/configs/training/
```

如果要改 DataSculpt baseline：

```text
baseline_methods/scripts/run_datasculpt_original.sh
baseline_methods/scripts/run_datasculpt_local.py
baseline_methods/scripts/export_datasculpt_input.py
baseline_methods/scripts/import_datasculpt_output.py
```

最建议的后续改进顺序：

```text
1. 服务器 smoke run。
2. 固定训练预算跑 same_repo / bm25 / semantic / datasculpt_original / hard-soft 主方法。
3. 做 context gain 和 RepoBench 类评测。
4. 再根据结果决定是否调 soft dependency 权重。
```
