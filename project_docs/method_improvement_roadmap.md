# Dependency Relation 与 Packing 方法改进路线

本文档集中记录当前 dependency relation、soft scoring、packing strategy、数据与指标体系中已经发现的问题，以及可以继续形成方法贡献的改进方向。

内容分为三类：

```text
设计修正：
  修复重复计分、门控过宽、指标失去区分度等问题。

严谨性增强：
  提高 relation 的准确性、可解释性、稳定性和实验公平性。

方法创新：
  在 typed graph、subgraph selection、marginal gain 和 position-aware
  linearization 上形成超出普通 semantic packing 的贡献。
```

设计修正本身不能单独作为论文创新，但它是后续创新成立的前提。

## 1. 当前最重要的问题

### 1.1 Same-repo 与 same-collection 重复计分

`Document.collection` 在缺少显式 collection 时会退化为 repo：

```text
collection = metadata.collection or repo
```

当前 proximity 同时累加：

```text
same repo        +0.20
same collection  +0.20
```

因此，对普通 repo 文档：

```text
same_repo(A,B) = true
same_collection(A,B) = true

section_or_file_proximity(A,B) >= 0.40
```

而当前 proximity gate 阈值是 `0.35`，导致同一 repo 内的文档对几乎自动通过 structure gate。

这会使 soft dependency 退化为：

```text
same-repo candidate
+ BM25 / TF-IDF similarity
+ 少量结构启发式
```

从而削弱它与 semantic packing 的区别。

### 1.2 `positive channel > 0` 条件过宽

当前只要一个 feature 大于零就算 active channel。极小的 BM25、TF-IDF 或路径重合也会被计数。

例如：

```text
bm25 = 0.01
tfidf = 0.01
proximity = 0.40
```

已经满足两个正向 channel，并命中 proximity gate。虽然最终还需要通过 `min_soft_score`，但候选过滤仍然过于宽松。

### 1.3 Shared symbol 与 path/module 存在重复信息

当前 `shared_symbol_score` 会把路径片段加入 symbol 集合，而 `path_module_score` 又单独计算路径重合。

例如：

```text
src/model.py
tests/test_model.py
```

`model` 可能同时贡献：

```text
shared_symbol_score
path_module_score
```

这会对路径同名进行重复奖励。

### 1.4 Same-repo pair ratio 区分度有限

Same-repo、BM25、semantic 和 dependency-aware 方法大多只在同一 repo 内选择候选，所以：

```text
same_repo_pair_ratio ~= 1.0
```

该指标适合检查数据约束和 locality confound，但不适合作为主方法优劣指标。

### 1.5 Hard relation 仍以正则和路径规则为主

当前 import、test、docs、config 等关系可解释且低成本，但尚未解析：

```text
AST-resolved imports
cross-file symbol definitions and usages
function/class calls
pytest fixtures
config key reads
data-flow dependencies
```

因此 typed graph 目前主要是 typed relation labels，还不是完整的 repository program graph。

### 1.6 Packing 仍是分阶段贪心近似

当前主方法执行：

```text
anchor
-> hard fill
-> soft fill
-> token-fit
```

它没有直接计算：

```text
gain(d | S) = J(S + d) - J(S)
```

也没有在文档集合选定后进行完整的图线性化，因此论文目标函数与代码之间仍存在近似层。

## 2. Proximity 计算修正

### 2.1 Repo 与 collection 互斥计分

推荐将 group proximity 改成互斥逻辑：

```text
if both documents have explicit repo:
    same repo -> +0.20
else if both documents have explicit collection:
    same collection -> +0.20
```

而不是同时累加。

也可以先定义统一 group：

```text
group(d) = repo(d) if repo exists else collection(d)

group_proximity(A,B)
= 0.20 * I[group(A) = group(B)]
```

这样同一信息只贡献一次。

### 2.2 拆分 repo 与 external proximity

代码仓库和外部技术文档具有不同结构，应使用不同公式。

Repo 场景：

```text
P_repo(A,B)
= 0.20 * same_repo
+ 0.25 * same_parent_directory
+ 0.15 * nearby_directory
```

External 场景：

```text
P_external(A,B)
= 0.20 * same_collection
+ 0.25 * same_document_id
+ 0.20 * adjacent_section
+ 0.10 * section_distance_le_3
+ 0.15 * same_domain
```

避免把 repo 和 document section 的结构混在同一公式中。

### 2.3 Proximity 不再单独充当 structure gate

建议把 proximity 保留为排序和补齐信号，但不允许它单独证明结构依赖。

Repo soft gate 改为：

```text
shared_symbol_score >= tau_symbol
OR path_module_score >= tau_path
OR role_transition_prior >= tau_role
```

External soft gate 可以加入：

```text
explicit same_document + ordered section evidence
```

单纯 same-repo、same-collection 或 same-domain 不应通过 gate。

## 3. Soft Dependency 评分改进

### 3.1 从 `> 0` 改为 feature-specific threshold

定义每个 channel 的 active threshold：

```text
bm25_active        = bm25_score >= tau_bm25
tfidf_active       = tfidf_score >= tau_tfidf
symbol_active      = shared_symbol_score >= tau_symbol
path_active        = path_module_score >= tau_path
role_active        = role_transition_prior >= tau_role
proximity_active   = proximity >= tau_proximity
```

初始实验值可以从以下范围开始搜索：

```text
tau_bm25       0.10 / 0.20 / 0.30
tau_tfidf      0.05 / 0.10 / 0.20
tau_symbol     0.05 / 0.10 / 0.20
tau_path       0.05 / 0.10 / 0.20
tau_role       0.50 / 0.65 / 0.80
```

最终阈值应通过 relation distribution、coverage、redundancy 和训练后结果选择，而不是只凭直觉固定。

### 3.2 Structure-first soft score

把 soft score 拆成结构核心和语义补充：

```text
S_structure(A -> B)
= alpha_s * shared_symbol
+ alpha_p * path_module
+ alpha_r * role_transition
+ alpha_l * explicit_locality

S_semantic(A,B)
= beta_b * bm25
+ beta_t * tfidf

w_soft(A -> B)
= gate(S_structure)
  * normalize(S_structure + S_semantic - redundancy)
```

语义信号只能在结构 gate 通过后提高排序，不能独立创建 edge。

### 3.3 分离 content symbol 与 path symbol

`shared_symbol_score` 只保留：

```text
class/function/API/config-key/technical-term
```

路径片段只进入 `path_module_score`，避免重复奖励。

可额外统计：

```text
shared_defined_symbol
definition_usage_symbol
shared_called_api
shared_config_key
```

这些 typed symbol feature 比普通字符串重合更接近 dependency。

### 3.4 Relation-specific Soft Score

不同 target role 需要不同 feature 权重。

例如：

```text
source -> test:
  symbol、path、fixture evidence 权重更高。

config -> script:
  config key、path、role 权重更高。

api_doc -> example:
  API symbol、usage pattern 权重更高。

definition -> tutorial:
  term definition、section order 权重更高。
```

可以写成：

```text
w_soft^r(A -> B)
= normalize(sum_k theta[r,k] * feature_k(A,B))
```

第一版不需要训练模型，只需要在 YAML 中为 relation family 配置不同权重。

### 3.5 方向性增强

目前 shared symbol、path 和 proximity 基本对称，方向主要来自 role prior。

可以增加有向 feature：

```text
defines_symbol(A) and uses_symbol(B)
declares_config_key(A) and reads_key(B)
defines_fixture(A) and requests_fixture(B)
defines_API(A) and calls_API(B)
definition_section(A) before usage_section(B)
```

这样 soft edge 的方向不再主要依赖人工角色表。

### 3.6 Selective Soft Gate

并非每个 anchor 都需要 soft fill。可以定义：

```text
use_soft(anchor, S)
= hard coverage 不足
  AND remaining token budget 足够
  AND best soft score >= threshold
```

若没有足够可靠的 soft candidate，则直接 token-fit 或结束窗口，避免为了填满窗口引入噪声。

## 4. Weak Relation 的重新定位

Weak relation 包括：

```text
same_repo
same_directory
same_document
section_neighbor
same_collection
same_domain
```

建议明确其职责：

```text
候选召回：可以使用
token-fit filler：可以使用
主 dependency score：默认不使用
hard/soft coverage：分开统计
structure gate：不能单独通过
```

Weak edge 不是低分 soft edge。区别在于：

```text
weak:
  单一邻近事实，无多特征推断。

soft:
  多项证据经过门控、评分和 top-k 后形成的有向候选依赖。
```

## 5. Hard Dependency 增强

### 5.1 AST-resolved Import Graph

使用 Python AST 提取：

```text
import package.module
from package.module import Symbol
relative imports
package __init__ re-export
```

再将 module 解析到实际 repo 文件，替代只依赖正则和路径 stem 的 import edge。

### 5.2 Definition-Usage Graph

构建跨文件 symbol index：

```text
symbol -> defining document
symbol -> using documents
```

生成：

```text
definition_file -> usage_file
```

可覆盖 class、function、constant、decorator 和 exported API。

### 5.3 Fixture-Test Relation

解析 `pytest` fixture：

```python
@pytest.fixture
def client(): ...

def test_api(client): ...
```

生成：

```text
fixture definition -> requesting test
```

该关系比单纯 test/source stem 匹配更精确。

### 5.4 Config-Key Usage Relation

提取 YAML/TOML/JSON 中的 key，并在 script/source 中检测读取：

```text
training.batch_size
model.hidden_size
optimizer.learning_rate
```

生成：

```text
config definition -> config-key usage
```

### 5.5 Typed Edge Schema

将 edge metadata 统一为：

```json
{
  "source_docid": "...",
  "target_docid": "...",
  "relation_type": "import_symbol",
  "relation_family": "hard",
  "direction": "context_to_target",
  "weight": 1.0,
  "evidence": {
    "module": "package.model",
    "symbol": "Model",
    "source_span": [10, 20],
    "target_span": [5, 8]
  }
}
```

Typed schema 本身不是最终创新，但它为 relation-specific packing 和可解释实验提供基础。

## 6. Packing Strategy 创新

### 6.1 Saturated Marginal-Gain Subgraph Packing

当前 greedy fill 主要看候选与当前窗口的最高边权。可改为每次计算候选带来的目标增量：

```text
gain(d | S)
= J(S union {d}) - J(S)
```

其中：

```text
J(S)
= alpha * D_hard(S)
+ beta  * D_soft(S)
+ gamma * U(S)
- lambda * R(S)
- mu * T(S)
```

Dependency coverage 使用饱和形式：

```text
C(t | S)
= 1 - exp(-sum_{s before t} w(s -> t))
```

前几个有价值的依赖贡献较大，重复加入相似前驱的边际收益逐渐降低。

### 6.2 Connected Subgraph Packing

把窗口约束为以 anchor 为根的连通子图：

```text
每个新文档必须与当前子图存在 hard/soft edge
或满足显式 token-fit fallback 条件
```

这样可以区分 dependency subgraph packing 与简单 same-repo filling。

### 6.3 Position-Aware Linearization

文档集合选定后，单独优化顺序：

```text
优先满足 hard edge direction
最小化 source-target token distance
避免重要 target 位于长窗口中间弱位置
处理 cycle 与多前驱
```

可比较：

```text
dependency order
topological order
distance-aware order
random order
reverse order
```

### 6.4 Controlled Hub Reuse

当前每个 Document 只进入一个窗口，核心文件无法支持多个 target。

可以允许高价值 hub 在固定额外 token budget 内重复：

```text
reuse_budget <= rho * total_training_tokens
```

候选 hub 必须满足高 hard out-degree 或高 reviewed/automatic reliability，并通过 redundancy 控制。

该方向可以研究“有限上下文重复是否比一次性 corpus partition 更有利于学习跨文件依赖”。

### 6.5 Selective No-Context Decision

借鉴 selective retrieval：当候选 dependency 质量不足时，不强行加入相关文档。

```text
if best_dependency_gain < threshold:
    use length-aware token fit
    or close current window
```

这可以减少 noisy context 对训练信号的伤害。

## 7. 指标改进

### 7.1 Same-repo Pair Ratio 降级为控制指标

该指标用于确认 locality 是否匹配，不作为主方法优劣结论。

主表重点比较：

```text
hard edge coverage
weighted hard edge coverage
hard order dependency
cross-directory hard edge coverage
redundancy
matched utilization
```

### 7.2 Within-Repo Edge Lift

在相同 same-repo ratio 下，比较 dependency-aware 相对 same-repo random 的提升：

```text
edge_lift
= coverage(method)
  / coverage(same_repo_random)
```

或使用差值：

```text
edge_coverage_delta
= coverage(method) - coverage(same_repo_random)
```

它比直接报告 same-repo ratio 更能体现图结构选择的价值。

### 7.3 Cross-Directory Dependency Coverage

排除同目录 pair，只统计跨目录 hard edge：

```text
src/model.py -> tests/test_model.py
config/train.yaml -> scripts/train.py
```

如果方法仍然提高 coverage，说明收益不只是目录局部性。

### 7.4 Relation Diversity

统计窗口覆盖的 relation 类型分布和熵：

```text
import
test-source
config-script
definition-usage
api-usage
```

避免方法只优化数量最多的一种 relation。

### 7.5 Position-Weighted Dependency Utility

除了判断 source 是否在 target 前面，还考虑 token 距离和位置：

```text
utility(s -> t)
= w(s -> t)
  * direction_correct
  * distance_decay(delta_tokens)
  * position_weight(position_t)
```

用于验证 position-aware linearization 是否真正改善依赖可见性。

## 8. 数据构建改进

### 8.1 Source-Type Confidence

给分类结果增加：

```text
source_type_confidence
source_type_evidence
role_labels
```

使用路径、后缀、AST、内容模式共同判断 source/test/config/script/docs，而不是只依赖单一优先级规则。

### 8.2 Function/Class-Level Chunking

对超长源文件按 AST 中的 class/function 边界切分，保留：

```text
parent_file
symbol_name
start_line
end_line
```

减少整文件截断，并允许 dependency 指向更精确的代码区域。

### 8.3 Cap Sensitivity 与 Graph Completeness

比较：

```text
cap = 50 / 100 / 200 / 500
```

除文档数外，还应报告：

```text
hard edge retention
relation distribution stability
connected-component size
source/test/docs/config coverage
```

### 8.4 License 与 Provenance

正式数据冻结需要记录 repo license、commit/ref、抓取时间、URL 和过滤原因，避免 dataset card 中全部显示 `unknown`。

## 9. 实验验证矩阵

### 9.1 Soft Relation 修正消融

```text
soft_current
soft_no_duplicate_proximity
soft_no_proximity_gate
soft_structure_only
soft_relation_specific
soft_without_redundancy
```

比较：

```text
soft edge count
gate-hit distribution
relation/source-type distribution
hard/soft coverage
redundancy
utilization
```

### 9.2 Packing 创新消融

```text
hard_gate_soft_fill
saturated_marginal_gain
connected_subgraph
position_aware_linearization
selective_no_context
```

同一组文档继续比较 dependency/random/reverse order，隔离选择与排序贡献。

### 9.3 训练后验证

所有正式方法固定：

```text
base model
tokenizer
context length
active token budget
LoRA/QLoRA config
optimizer
seed
evaluation set
```

训练后重点看：

```text
dependency-sensitive context gain
same-group non-edge control
random cross-group control
long-context validation loss
RepoBench / cross-file completion
```

## 10. 实施优先级

### P0：正式训练前必须完成

```text
1. 取消 same-repo / same-collection 重复 proximity。
2. 禁止 proximity 单独通过 repo soft structure gate。
3. 把 positive channel > 0 改为 feature-specific threshold。
4. 新增对应单元测试和 soft gate-hit 统计。
5. 使用修正后的配置重新构建 soft edges 和 packing matrix。
6. 使用目标 tokenizer 重新 freeze 正式 packed JSONL。
```

这些工作主要修改：

```text
implementation/src/dapacking/graph/soft_dependency.py
dependency_graph/configs/relations/soft_rule_default.yaml
tests/test_soft_dependency.py
```

### P1：第一轮服务器 smoke 后优先实现

```text
1. AST-resolved import relation。
2. definition-usage / fixture-test / config-key relation。
3. cross-directory edge coverage 与 within-repo edge lift。
4. position-aware linearization。
5. relation-specific soft score。
```

### P2：形成更强方法贡献

```text
1. Saturated marginal-gain subgraph packing。
2. Controlled hub reuse。
3. Selective no-context decision。
4. Function/class-level dependency graph。
5. 多 seed 和 downstream 训练验证。
```

## 11. 验收条件

P0 修正完成后至少满足：

```text
同 repo 本身不能单独创建 soft edge；
BM25 + TF-IDF 且无结构证据时不能通过 gate；
BM25 + shared symbol 或 role transition 可以通过 gate；
same_repo 与 same_collection 不重复计分；
soft edge metadata 保留 feature 和 gate evidence；
hard / soft / weak coverage 继续分开统计；
依赖顺序相对 random/reverse 仍有稳定提升；
utilization 不因收紧 soft gate 明显崩溃。
```

## 12. 代码修改入口

```text
Soft feature、gate、proximity：
  implementation/src/dapacking/graph/soft_dependency.py
  dependency_graph/configs/relations/soft_rule_default.yaml

Hard relation：
  implementation/src/dapacking/graph/dependency.py
  implementation/src/dapacking/graph/edges.py

Packing selection 与 order：
  implementation/src/dapacking/packing/packers.py

Packing metrics：
  implementation/src/dapacking/metrics/stats.py

实验矩阵：
  packing_strategies/configs/experiment_matrix.yaml
  packing_strategies/scripts/run_packing_matrix.py

Tests：
  tests/test_dependency.py
  tests/test_edges.py
  tests/test_soft_dependency.py
  tests/test_packers.py
  tests/test_stats.py
```

该路线的核心顺序是：先让 soft dependency 与 semantic/locality 真正分离，再增强 hard graph，最后把图结构转化为 saturated subgraph selection 和 position-aware packing。这样每一步都能通过独立消融验证，论文贡献也不会依赖单一自定义指标。
