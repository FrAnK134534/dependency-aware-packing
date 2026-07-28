# 技术实现报告

本文集中说明服务器训练之前的四个核心环节：

```text
数据集构建
-> Document 构建
-> hard / soft dependency edge 构建
-> dependency-aware packing
-> packing 质量统计
```

## 1. 完整流程

整个服务器前流程可以概括为：

```text
repository source list
          |
          v
下载后的 Git repository
          |
          v
Document JSONL：把不同来源统一成文档节点
          |
          v
按 repo / collection 划分 train / validation / test
          |
          +------------------------+
          |                        |
          v                        v
hard dependency edges       soft dependency edges
显式结构证据                 结构约束下的弱候选
          |                        |
          +-----------+------------+
                      v
          split-level train_edges.jsonl
                      |
                      v
     anchor-based weighted greedy packing
                      |
                      v
     PackedSample JSONL + summary.csv
```

需要先记住四个核心对象：

```text
Document:
  一个可以参与 dependency 构建和 packing 的文档节点。

DependencyEdge:
  一条有方向、有关系类型、有权重的 A -> B 边。

Dependency graph:
  一组 Document 节点和 DependencyEdge 边。

PackedSample:
  一个最终可以交给 causal LM 训练的长上下文窗口。
```

## 2. 原始数据与 Document 数据集构建

### 2.1 仓库来源清单是什么

仓库来源清单不直接保存代码正文。每一行主要记录：

```text
仓库名称
Git URL
可选 commit / branch / tag
```

`download_repositories.py` 根据清单把仓库下载到统一目录。`create_document_dataset.py` 再读取同一份仓库来源清单，并直接在下载目录中查找同名仓库，不再生成中间路径列表。

因此可以把二者理解成：

```text
repository source list:
  既告诉下载脚本“数据从哪里下载”，也限定文档构建器“哪些仓库应进入数据集”。

downloaded repositories directory:
  统一保存下载后的仓库；文档构建器按来源清单中的名称直接查找目录。
```

### 2.2 哪些文件会进入数据集

核心实现在：

```text
implementation/src/dapacking/data/repository_documents.py
```

代码会递归扫描仓库，但跳过：

```text
.git
node_modules
.venv / venv
__pycache__
.pytest_cache
dist / build / target
IDE 缓存目录
```

还会排除：

- 空文件；
- 包含空字节的二进制文件；
- 默认超过 1 MB 的文件；
- 无法按 UTF-8 或 Latin-1 解码的文件；
- 未识别且没有显式要求保留的文件类型。

这一步的目的不是把整个 Git 仓库原样复制进数据集，而是保留有训练价值、能够被解析为文本的主要材料。

### 2.3 source_type 如何分类

系统根据文件名、后缀和路径做启发式分类：

```text
README*                    -> readme
tests/、test_*.py          -> test
docs/、*.md、*.rst         -> docs
examples/                  -> example
scripts/、*.sh、train.py   -> script
*.yaml、*.toml、*.json     -> config
*.py、*.js、*.java 等      -> source
```

`source_type` 很重要，因为很多 dependency 规则依赖文档角色。例如只有 `source -> test` 才符合测试关系的基本方向，`config -> script` 才符合配置到执行脚本的角色先验。

这套分类是启发式规则，不是 AST 或机器学习分类器。路径不规范的仓库可能出现误分类，因此需要检查 `DATASET_CARD.md` 中的类型分布，并在构图后运行 `report_graph_quality.py` 检查关系分布。

#### 2.3.1 分类合理性检查

需要明确区分“分类结果可复现”和“分类结果一定正确”。当前规则是确定性的，所以同一路径每次都会得到相同分类；但这并不等于每个文件的语义角色都被准确识别。

当前实现使用三层自动检查：

```text
第一层：规则优先级
  README -> test -> docs -> example -> script -> config -> source -> unknown

第二层：单元测试
  检查 README.md、tests/test_model.py、docs/usage.md、
  configs/train.yaml、examples/demo.py、src/model.py 等典型路径。

第三层：数据卡和 graph quality report
  检查 source_type、语言、repo、unknown 和 relation 分布。
```

这三层能够发现代码回归和明显异常，例如所有 `.py` 突然都被分成 config；但数据卡和 graph quality report 只能检查整体分布，不能证明每个文件分类正确。

当前规则存在以下具体误分类风险：

```text
contest.py:
  因文件名包含 test，可能被归为 test。

scripts/default.yaml:
  因 scripts 目录判断早于 config 后缀，可能被归为 script。

data/records.json:
  因所有 .json 都属于 CONFIG_SUFFIXES，可能被归为 config。

notes.txt:
  因 .txt 属于 DOC_SUFFIXES，可能被归为 docs。

examples/model.py:
  会被归为 example；它同时也是代码，但当前 source_type 只能保存一个主角色。
```

因此，当前分类不能被描述为完全准确。更准确的结论是：

> 当前实现使用确定性的高覆盖路径规则构建 source type，并通过单元测试和数据分布报告检查异常；正式数据冻结前仍应增加内容证据、冲突检测和分类置信度。

后续可为每个 Document 增加：

```json
{
  "source_type": "test",
  "source_type_confidence": 0.9,
  "source_type_evidence": [
    "tests_directory",
    "test_filename",
    "pytest_import"
  ],
  "role_labels": ["test", "python_code"]
}
```

内容证据可以包括：

```text
test:
  ^test_*.py、*_test.py、pytest/unittest import、test function。

config:
  YAML/TOML/JSON 可解析，并出现 workflow、dependency、model、training 等配置键。

script:
  shebang、命令行入口、if __name__ == "__main__"、shell command。

source:
  Python AST 或其他语言 parser 能成功解析。

docs:
  Markdown/reST 标题、段落和文档标记明显，而不是只看 .txt 后缀。
```

这样可以在不依赖人工逐文件检查的情况下，把简单路径分类升级为“路径规则 + 内容证据 + 置信度”的自动分类。

### 2.4 一个 repo 文件怎样表示为 Document

代码仓库中默认一个文件对应一个 `Document`：

```json
{
  "docid": "requests:src/requests/api.py",
  "content": "文件正文……",
  "metadata": {
    "repo": "requests",
    "path": "src/requests/api.py",
    "language": "python",
    "source_type": "source",
    "bytes": 12345
  }
}
```

其中：

```text
docid:
  全局唯一标识，一般是 repo:path。

content:
  实际进入窗口的正文。

repo:
  用于构图分组、数据划分和同仓库候选约束。

path:
  用于模块名、文件 stem、目录关系和路径证据。

source_type:
  用于 test/source/config/docs 等角色判断。
```

### 2.5 可选的网页、技术文档和 PDF 接口

当前服务器主流程只构建代码仓库数据。`implementation/src/dapacking/data/collectors/`
仍保留并有单元测试覆盖，但没有活动的外部数据构建 CLI；旧 source list 和 wrapper
已经归档。因此下面的内容是可选泛化接口，不是当前 `repo_main` 的输入。

外部资料由 source list 显式列出，支持：

```text
local_markdown
local_html
local_pdf
local_text
url_html
```

repo 代码默认按文件形成节点；长技术文档则按标题、段落或 PDF 页切成 section-level Document。例如：

```json
{
  "docid": "pytorch_docs:autograd#backward",
  "metadata": {
    "collection": "pytorch_docs",
    "document_id": "autograd",
    "section_id": "backward",
    "section_index": 4,
    "source_type": "api_doc",
    "url": "https://..."
  }
}
```

这样才能表达章节顺序、同一文档、超链接、API 定义到示例等非代码 dependency。

### 2.6 每个 repo 的文档上限会带来什么影响

`MAX_DOCS_PER_REPO` 用来防止少数大仓库支配整个数据集。当仓库文档超过上限时，当前优先级大致是：

```text
readme
-> config
-> source
-> test
-> docs
-> example
-> script
```

好处是不同 repo 的规模更均衡，构图和 packing 也更容易运行。代价是可能截掉一个仓库中较深的 source、test 或 docs 文件，导致部分真实 dependency 消失。

正式 `repo_main` 以服务器分步手册为准：

```text
232 个基础 repository source
585 个大型 repository 候选
服务器审计后生成约 1B-token 的最终 source list
每个 repo 最多 1000 个有效 Document
先按 repo 划分 split，再分别构建 graph
```

实际 Document、edge 和 token 数量必须从服务器当次生成的 size report、
dataset report、graph report 和 packing summary 读取，不能沿用旧本地快照。

### 2.7 当前数据层必须诚实说明的限制

- repo 代码还是文件粒度，没有按函数或类切分；
- 超长代码文件不会自动切成多个 chunk，而是在 packing 前按窗口长度截断；
- source type 是路径启发式分类；
- 当前 dataset card 中 license metadata 仍为 `unknown`，正式论文数据卡需要补齐；
- cap=1000 用于保留更完整的 repo 内 source/test/docs 关系；
- 大 cap 构图较慢，主要瓶颈来自同组文档对上的规则判断。

## 3. 按 repo / collection 分组划分数据

数据划分脚本不会随机拆单个文件，而是先取出所有 repo 或 external collection，再按固定 seed 划分 group：

```text
80% group -> train
10% group -> validation
10% group -> test
```

假设 `requests` 仓库进入 train，那么它的 source、test、README、config 全部进入 train，不允许其中部分文件跑到 validation。

这样做是为了避免泄漏。如果同一个 repo 的 `src/model.py` 在 train，而 `tests/test_model.py` 在 validation，模型可能已经在训练阶段见过几乎相同的符号、注释和实现，validation 就不能真实反映跨仓库泛化。

当前活动流程在 split 之后才分别构建 train、validation 和 test graph，因此不会先
产生跨 split edge。因此当前 `split_dataset.py` 只切分 Document，不再接受
edge 输入；hard/soft graph 必须在 train、validation 和 test 文档上分别构建。

## 4. Hard dependency 构建

### 4.1 dependency 规则和 edge builder 的区别

两个模块的职责不同：

```text
dependency.py:
  定义什么情况算 import、test-source、config-script 等关系。

edges.py:
  在同一 repo / collection 的文档上执行这些规则，生成 JSONL 边。
```

可以把它们类比为：

```text
dependency rule = 判定题的评分标准
edge builder     = 用评分标准检查所有候选文档对
```

### 4.2 A -> B 的方向是什么意思

项目中的边方向统一定义为：

```text
A -> B
= A 适合作为帮助理解或预测 B 的前文
= packing 时理想顺序是 A 在前、B 在后
```

例如：

```text
src/model.py -> tests/test_model.py
```

因为测试代码使用模型实现，所以先看到实现，再预测测试代码，通常更符合 causal LM 的训练方向。

需要注意，图中的方向不是“谁在文本中引用谁”的机械复制，而是“谁应该作为谁的上下文”。例如 B import A 时，dependency edge 是 A -> B。

### 4.3 当前主要 hard relation

```text
import_relation:
  target 显式 import source 对应的模块或文件。

test_source_relation:
  source 是实现，target 是测试，并且存在 import、路径或明确 stem 证据。

config_script_relation:
  config 显式调用 script，或 script 显式读取 config。

hyperlink_relation:
  source 中存在指向 target URL、anchor 或路径的显式链接。

readme_code_relation / docs_code_relation / example_code_relation:
  文档显式提到目标路径、模块名、文件名、类、函数或 API。

api_doc_usage_relation:
  API 定义文档中的 API 被 example/tutorial/usage 片段显式使用。

citation_relation:
  文档显式引用目标 DOI、标题、bibkey 或 URL。

definition_usage_relation:
  前面章节定义术语，后续章节显式使用该术语。

equation_or_figure_reference_relation:
  正文显式引用目标 equation、figure 或 table。
```

另外还有：

```text
same_repo
same_directory
same_document
section_neighbor
same_collection
same_domain
```

这些只表示位置或归属接近，属于 weak proximity，不能单独视为高置信 dependency。

#### 4.3.1 `import_relation` 识别

假设候选 source 是：

```text
src/models/encoder.py
```

系统先从路径生成三类别名：

```text
source_stem:
  encoder

source_module:
  models.encoder
  生成时会移除 src、lib 等常见源码根目录。

raw_module:
  src.models.encoder
  保留完整相对路径。
```

然后在候选 target 内容中检查类似模式：

```python
import models.encoder
from models.encoder import Encoder
import src.models.encoder
from src.models.encoder import Encoder
require("./encoder")
```

只有 source 和 target 都属于代码后缀，并且属于相同 repo 时，规则才可能通过。

对 `config`、`utils`、`base`、`main` 等泛化 stem，不会仅凭短文件名匹配，因为这些名字在一个仓库中可能出现很多次。它们必须匹配更完整的模块路径或 import 形式。

批量构图时会先检查 target 文本中是否出现 source stem 或 module hint，只有出现 hint 才执行完整正则。这一步不会改变判断标准，只是减少无效文档对上的正则计算。

最终方向是：

```text
被导入模块 source -> 执行 import 的 target
```

#### 4.3.2 `test_source_relation` 识别

首先要求：

```text
source.source_type 属于 source 或 script
target 是 test document
source 和 target 属于同一个 repo
```

然后把 source 文件 stem 规范化：

```text
test_config.py -> config
config_test.py -> config
```

如果 stem 长度小于 3，或者是 `__init__`、`conftest`，则直接拒绝这条候选边。

对普通 stem，例如 `encoder`，下面任一证据可以通过：

```text
target 显式 import source；
target 正文出现 source 完整路径或模块路径；
target 文件名明确包含 encoder，例如 test_encoder.py。
```

对泛化 stem，例如：

```text
base
common
config
core
main
manager
schema
utils
```

此时只接受 import 或路径证据，不接受“测试文件名碰巧也包含该词”。这样可以减少 `src/config.py` 和大量不相关测试之间的误边。

最终方向是：

```text
被测试的 source -> test document
```

#### 4.3.3 README/docs/example 到代码的关系识别

README 和代码处于同一仓库并不足以建立 strong edge。候选文档必须显式提到代码 target 的至少一种别名：

```text
完整路径：src/models/encoder.py
文件名：encoder.py
模块路径：models.encoder 或 src.models.encoder
metadata 中的 module/module_path
代码中抽取的 class/function/exported symbol
```

符号抽取目前使用正则寻找：

```python
class Encoder
def forward(...)
function encode(...)
func Encode(...)
const MODEL = ...
export class Encoder
```

长度小于 3 或命中 generic blacklist 的符号不会作为有效证据。

当前方向按实现分别是：

```text
README -> code target
docs -> code target
example -> code target
```

这表达“说明材料作为前文帮助模型预测相关实现”的假设。由于自然语言提及比 import 更容易误判，README/docs/example relation 不进入最高精度主 relation 集合，而是保留在 full graph 和消融中。

#### 4.3.4 `config_script_relation` 识别

该规则先限制角色：source 必须是 config，target 必须是 script。然后检查两种显式方向证据。

第一种是 config/workflow 调用 script：

```yaml
run: python scripts/train.py --config configs/train.yaml
```

系统检查 script 完整路径，或检查 script 文件名是否出现在 `python`、`bash`、`sh`、`make`、`command`、`entrypoint` 等调用上下文中。

第二种是 script 读取 config：

```python
open("configs/train.yaml")
yaml.safe_load(...)
json.load(...)
load_config("train.yaml")
```

系统匹配 config 路径、文件名，或 `open/load/read/parse/yaml.safe_load/json.load` 与 config stem 的共同出现。

仅仅一个文件叫 config、另一个叫 train 并不足以建边。最终统一方向是：

```text
config -> script
```

#### 4.3.5 网页和技术文档 Hard relation 识别

`hyperlink_relation` 会读取 HTML collector 保存的 `links/out_links/hrefs/references` metadata，并把链接标准化：

```text
统一小写；
移除末尾 /；
移除 URL fragment；
与 target 的 URL、canonical URL、anchor、path 和 docid 比较。
```

`citation_relation` 会检查 source 中是否出现 target 的：

```text
DOI
citation key
bibkey
paper id
完整标题
```

`definition_usage_relation` 要求 source 是 definition/concept/glossary section，提取明确 term，再检查 target 是否在同一 document/collection 中显式使用该 term；若 section index 都存在，还要求定义位置不晚于使用位置。

`api_doc_usage_relation` 从 API 文档 metadata 和标题中读取 API name、symbol 或 term，再检查 example/tutorial/usage 是否出现该 API，或者以函数调用形式出现：

```text
APIName(...)
module.APIName
```

`equation_or_figure_reference_relation` 从 `figure_id/table_id/equation_id/label` 等 metadata 或 section title 中提取 `Figure 2`、`Table 1`、`Eq. (3)`，再检查 target 正文是否显式引用。

这些规则要求 external collector 保存稳定的 `document_id`、`section_index`、URL、title 和 API metadata。采集阶段 metadata 不完整时，对应 hard relation 的召回率会直接下降。

这里存在一个方向性边界：当前 `hyperlink_relation` 和 `citation_relation` 按“source 中出现 target 的链接或引用”输出 `source -> target`。这更接近网页导航/引用方向，不一定等同于“target 应作为 source 的前文支持”。import 和 test 的方向与 causal context 假设较清楚，网页链接和论文引用则需要在正式非代码实验前做 relation-specific direction 设计，例如比较：

```text
reference direction:
  citing page -> cited page

context-support direction:
  cited page -> citing page
```

因此，当前主结论以代码仓库关系为主，网页/论文关系作为泛化接口和后续方向；在方向尚未冻结前，不将其混入最强实验结论。

#### 4.3.6 从关系判定到 edge JSONL

对每个 repo/collection，先按角色建立候选桶，再执行对应规则：

```text
code -> code       检查 import
source -> test     检查 test-source
readme/docs/example -> code
config -> script
api_doc -> usage/tutorial/example
all relevant sections -> hyperlink/citation/definition/reference
```

同一 `(source_docid, target_docid)` 命中多个关系时，不输出多条重复记录，而是先把 label 放进 set，最后按照固定 relation order 合并成一条 `DependencyEdge`。

edge metadata 同时保存 source/target path、repo、collection、document_id 和 URL，方便下游过滤、统计和定位构图问题。

### 4.4 Hard edge 权重怎样计算

每个 relation 有固定先验权重，例如：

```text
import_relation              1.00
test_source_relation         0.90
citation_relation            0.85
api_doc_usage_relation       0.80
hyperlink_relation           0.75
config_script_relation       0.75
same_directory               0.25
same_repo                    0.10
```

如果同一对文档触发多个关系，edge builder 会把这些 relation label 放进同一条边，并将权重相加。

例如：

```text
A -> B 同时命中：
  import_relation = 1.0
  same_repo       = 0.1
  same_directory  = 0.25

原始 full-graph edge weight = 1.35
```

主方法不一定使用全部标签。`high_precision` setting 默认只允许：

```text
import_relation
test_source_relation
hyperlink_relation
```

所以同一条合并边在不同 packer 中可以得到不同的有效分数。

### 4.5 构图为什么不是 BFS 或 DFS

BFS 和 DFS 是“已经有图以后怎样遍历图”。Hard graph 构建首先解决“哪些节点之间应该有边”，因此采用 pairwise rule extraction：

```text
1. 按 repo / collection 分组；
2. 按 source/test/docs/config 等类型建立候选集合；
3. 对候选 source、target 执行 relation rule；
4. 满足规则就记录 A -> B；
5. 同一对文档的多个 label 合并成一条 edge。
```

import relation 会先用文件 stem 和模块路径做 hint 预筛选，减少无意义的正则检查；但不少规则仍需要文档对比较，因此大 group 下接近二次复杂度：

```text
O(sum_g |D_g|^2)
```

这也意味着正式设置从 cap=500 提高到 cap=1000 后，hard-edge 构建会
明显变慢。因此服务器流程必须先按 repo 划分 documents，再对各 split
使用 `--workers` 并行构图。

### 4.6 当前 hard graph 不是 AST/dataflow 图

当前 import、test、path、symbol 主要通过路径、metadata 和正则证据抽取。它不是：

- 完整 Python AST import resolver；
- 跨文件 symbol table；
- control-flow graph；
- data-flow graph；
- call graph。

因此，“typed graph”目前主要指 relation label 有类型，并不表示已经实现完整的异构程序图或 GNN。

## 5. Soft dependency 构建

### 5.1 Soft edge 的角色

Hard edge 精度较高，但召回率有限。例如两个文件没有显式 import，却共享同一 API、路径模块和角色关系。Soft dependency 用于发现这类“可能有帮助，但证据还不足以算 hard”的候选。

第一版 soft dependency 不调用 base model，也不使用 `loss(B)-loss(A+B)` 构图，而是使用可解释规则。

### 5.2 对每个 target 寻找 source

Soft builder 把每个 Document 依次作为 target B，再为它寻找候选 source A：

```text
for each target B:
  生成候选 A
  计算 feature(A, B)
  通过 structure gate
  计算 soft score
  保留 top-k A -> B
```

默认 `same_group_only=true`，所以代码仓库数据通常只在同一 repo 内寻找 soft source；外部数据通常只在同一 collection 内寻找。

当 group 较小时，扫描组内全部文档。当 group 较大时，通过 token postings、symbol postings、path postings、parent、document_id 和 source_type 先缩小候选集合，而不是无条件比较所有 pair。

#### 5.2.1 小 group 和大 group 的候选召回不同

默认参数是：

```text
candidate_scan_limit = 320
candidate_pool_size = 120
top_k_per_target = 8
```

如果一个 repo/collection 不超过 320 个 Document，则对当前 target 之外的所有文档计算 soft feature。这样在小 group 中不会因为预筛选漏掉候选。

如果 group 超过 320 个 Document，则先构建多个倒排表：

```text
token_postings:
  token -> 哪些文档包含该 token

symbol_postings:
  class/function/API symbol -> 哪些文档包含该 symbol

path_postings:
  路径片段 -> 哪些文档路径包含该片段

parent_postings:
  parent directory -> 该目录下的文档

document_id_postings:
  external document_id -> 该文档的所有 section

source_type_postings:
  source/test/config/api_doc 等角色 -> 对应文档
```

对于 target B，使用 `B.path + B.content` 的 token 作为 query，并为候选 source A 累积召回分：

```text
共享高排名 query token:
  + 1 / (token_rank + 1)

共享 symbol:
  + 3.0

共享 path symbol:
  + 1.5

同 parent metadata:
  + 1.0

同 external document_id:
  + 2.0

符合可能的 source_type transition:
  + 0.75
```

如果某个 token 出现在组内超过一半文档中，则将其视为过于常见的词，不用它召回候选。目标 query 最多查看频率最高的 96 个 token。

这个召回分只用于决定“哪些 A 值得进一步计算完整 soft score”，不会直接成为最终 edge weight。默认参数下，大 group 最多保留大约：

```text
max(320, 120 * 4, 8 * 12) = 480
```

个候选进入完整 feature 计算。

正式 `repo_main` 使用 `cap=1000`。大 repo 会触发倒排召回分支，先将候选压缩到有限集合，再进行完整 feature 计算；小 repo 仍可能执行组内全候选扫描。

另外，当前 repository document metadata 没有显式写入 `parent` 字段，父目录是由 `Document.parent` 属性从 path 动态计算的；而候选召回中的 `parent_postings` 读取 metadata。因此在当前 repo 数据上，这一条倒排召回通道通常为空，真正的同目录信息仍会在后续 `section_or_file_proximity` feature 中计算。正式扩大数据前需要统一这两个数据接口。

#### 5.2.2 候选方向怎样确定

Soft edge 不是先计算无方向的 similarity 再随意决定方向，而是固定：

```text
source A = 可能作为前文的候选
target B = 当前需要被支持的文档
edge      = A -> B
```

BM25 和 TF-IDF 本身接近对称或无方向，但 `role_transition_prior(A->B)`、section index 和 source/target role 会引入方向信息。例如：

```text
source -> test = 1.0
test -> source = 0.0
```

因此 A、B 调换位置后，最终 soft score 不一定相同。

### 5.3 七个 soft feature

当前公式是：

```text
w_soft(A -> B)
= norm(
    0.22 * bm25_score
  + 0.20 * tfidf_score
  + 0.22 * shared_symbol_score
  + 0.14 * path_module_score
  + 0.10 * role_transition_prior
  + 0.12 * section_or_file_proximity
  - 0.18 * redundancy_penalty
)
```

各项含义如下。

`bm25_score`：

```text
看 B 中的重要关键词是否能在 A 中找到。
它偏向词法匹配，适合路径名、API 名、专有术语。
```

将 `B.path + B.content` 分词后作为 BM25 query，对所有候选 A 得到原始分数。然后在当前 target B 的候选集合内归一化：

```text
bm25_score(A,B)
= raw_bm25(A,B) / max_A' raw_bm25(A',B)
```

所以 BM25 分数表示“对同一个 target，A 相对其他候选有多强”，不是跨 target 可以直接比较的全局绝对分数。

`tfidf_score`：

```text
把 A、B 表示成稀疏词向量后计算 cosine similarity。
它衡量整体词汇主题是否接近。
```

每个 group 内建立独立的 TF-IDF index。每个文档的 TF-IDF 文本同时包含经过 `/`、`_`、`-` 拆分的 path hint 和正文，并只保留权重最高的 256 个 term，然后计算：

```text
tfidf_score(A,B)
= dot(v_A, v_B) / (||v_A|| * ||v_B||)
```

`shared_symbol_score`：

```text
抽取类名、函数名、点号 API、变量定义、路径词和 metadata symbol，
再计算共享符号比例。
```

Symbol 从以下位置抽取：

```text
metadata: symbols、api_names、api_name、term
path:     目录名、stem、下划线/点号/连字符分词
content:  class、def、function、func、const/let/var、module.API
text:     首字母大写的技术术语
```

`api/base/common/config/core/data/helper/main/test/utils` 等泛化词会被过滤。分数计算为：

```text
shared_symbol_score(A,B)
= |symbols(A) intersect symbols(B)|
  / min(|symbols(A)|, |symbols(B)|)
```

分母使用较小集合，是为了表达“较小文档中的 symbol 是否大部分能在较大文档中得到对应”。

`path_module_score`：

```text
拆分目录、文件名和 module metadata，查看路径组成部分是否重叠；
stem 或 module 完全相同时再增加奖励。
```

具体计算近似为：

```text
base = |path_parts(A) intersect path_parts(B)|
       / |path_parts(A) union path_parts(B)|

同 stem:   +0.25
同 module: +0.25
最终截断到 1.0
```

路径词重合只是 soft 证据。例如 `src/model.py` 和 `docs/model.md` 共享 `model`，说明它们值得进一步考虑，但不自动证明它们属于同一功能模块。

`role_transition_prior`：

```text
给有方向的文档角色组合固定先验，例如：
source -> test = 1.0
config -> script = 0.9
api_doc -> example = 0.9
technical_doc -> tutorial = 0.75
```

完整的主要先验还包括：

```text
script -> test                0.85
api_doc -> tutorial          0.90
technical_doc -> example     0.70
readme/docs -> source        0.65
source -> example            0.60
paper_section -> paper_section 0.45
同类型非 unknown             0.25
```

这些值是人工先验，不是从训练数据学习得到，因此必须通过 role-prior on/off、soft-structure-only 和最终训练结果验证其有效性。

`section_or_file_proximity`：

```text
同 repo、同 collection、同目录、同 document_id、相邻 section、同域名
会得到少量分数。它只提高召回，不应单独证明真实 dependency。
```

Proximity 采用累加式计算：

```text
同 repo                    +0.20
同 collection              +0.20
同 parent directory        +0.25
同 document_id             +0.25
同 document 且 section 距离 1  +0.20
同 document 且 section 距离 <=3 +0.10
同 URL domain              +0.15
最终不超过 1.0
```

因为 repo Document 的 `collection` 默认可能等于 repo，同 repo 有时会同时得到 repo 和 collection 两项。这是当前 proximity 偏强的一个实现细节，需要通过 selective gate 和 proximity ablation 检查。

`redundancy_penalty`：

```text
使用 A、B token 集合的 Jaccard overlap。
文本过度重复时扣分，避免把近乎复制的材料误当成高价值上下文。
```

计算方式是：

```text
redundancy(A,B)
= |tokens(A) intersect tokens(B)|
  / |tokens(A) union tokens(B)|
```

它使用去重后的 token set，因此衡量词汇覆盖重合，不考虑词频和词序。

### 5.4 Structure gate 为什么必要

只使用 BM25 或 TF-IDF，很容易退化成普通 semantic packing。因此 soft builder 默认要求：

```text
至少两个正向 channel > 0
并且至少命中一个结构 gate
```

结构 gate 默认包括：

```text
shared_symbol_score >= 0.05
path_module_score >= 0.05
role_transition_prior >= 0.50
section_or_file_proximity >= 0.35
```

因此“文字相似但没有任何结构联系”的文档对不会仅靠 BM25/TF-IDF 进入 soft graph。

具体判断顺序是：

```text
1. 计算 6 个正向 feature 和 1 个 redundancy penalty；
2. 统计有多少正向 feature 大于 0；
3. 少于 2 个正向 channel，直接拒绝；
4. 检查四个 structure threshold；
5. 没有任何 gate hit，直接拒绝；
6. 计算加权 soft score；
7. 分数低于 min_soft_score，再次拒绝。
```

这里的 structure gate 是“弱结构门控”，不是 hard evidence。尤其 `section_or_file_proximity >= 0.35` 可能由同 repo、同 collection 等局部性累积得到，所以它比纯 semantic 更受结构约束，但仍不能等价为 import/test 级 dependency。

### 5.5 阈值和 top-k

六个正向权重之和当前正好是：

```text
0.22 + 0.20 + 0.22 + 0.14 + 0.10 + 0.12 = 1.00
```

所以当前配置下，soft score 实际上近似是加权和减去冗余惩罚，再裁剪到 `[0,1]`：

```text
raw
= 0.22 * bm25
+ 0.20 * tfidf
+ 0.22 * shared_symbol
+ 0.14 * path_module
+ 0.10 * role_transition
+ 0.12 * proximity
- 0.18 * redundancy

soft_score = clip(raw / positive_weight_sum, 0, 1)
```

随后执行：

```text
min_soft_score = 0.18
top_k_per_target = 8
candidate_pool_size = 120
candidate_scan_limit = 320
```

对每个 target，先按 soft score 从高到低排序，最多经过 `candidate_pool_size=120` 的中间截取，最后只保留前 8 个 source，输出最多 8 条 `A -> target` soft edge。

`top_k_per_target=8` 控制的是每个 target 的入边数量，能够防止每个 target 连接过多 source；但它不限制同一个热门 source 指向多少个不同 target，所以高频核心文件仍可能成为高 out-degree hub。这一点会影响 anchor 选择，需要结合 hub document report 检查。

#### 5.5.1 一个 Soft edge 的完整计算例子

假设需要判断：

```text
A = src/model.py
B = tests/test_model.py
```

得到 feature：

```text
bm25_score                 = 0.70
tfidf_score                = 0.40
shared_symbol_score        = 0.60
path_module_score          = 0.30
role_transition_prior      = 1.00
section_or_file_proximity  = 0.20
redundancy_penalty         = 0.15
```

正向 channel 数为 6，并且：

```text
shared_symbol_score >= 0.05
path_module_score >= 0.05
role_transition_prior >= 0.50
```

所以通过 structure gate。最终：

```text
score
= 0.22*0.70
+ 0.20*0.40
+ 0.22*0.60
+ 0.14*0.30
+ 0.10*1.00
+ 0.12*0.20
- 0.18*0.15
= 0.505
```

因为 `0.505 >= 0.18`，它可以进入 B 的候选排序。如果它仍位于 B 的前 8 名，则输出：

```text
src/model.py -> tests/test_model.py
relation = soft_rule_dependency
weight = 0.505
```

### 5.6 Soft edge 为什么可解释

每条 soft edge 都保存 feature breakdown：

```json
{
  "source_docid": "A",
  "target_docid": "B",
  "relation": "soft_rule_dependency",
  "weight": 0.43,
  "metadata": {
    "soft_features": {
      "bm25_score": 0.62,
      "tfidf_score": 0.31,
      "shared_symbol_score": 0.50,
      "path_module_score": 0.20,
      "role_transition_prior": 1.00,
      "section_or_file_proximity": 0.20,
      "redundancy_penalty": 0.12
    },
    "soft_gate_hits": ["shared_symbol_score", "role_transition_prior"]
  }
}
```

因此可以追溯“为什么 A 被认为可能帮助 B”，而不是只得到一个无法解释的 embedding cosine。

## 6. Hard 和 Soft edge 合并

hard builder 和 soft builder 分别输出：

```text
hard_edges.jsonl
soft_edges.jsonl
```

合并脚本按 `(source_docid, target_docid)` 聚合。同一对文档同时存在 hard 和 soft 关系时，输出一条合并边，但 metadata 保留两类证据：

```json
{
  "source_docid": "A",
  "target_docid": "B",
  "relation": "import_relation+soft_rule_dependency+same_repo",
  "weight": 1.53,
  "metadata": {
    "hard_weight": 1.10,
    "soft_weight": 0.43,
    "hard_labels": ["import_relation", "same_repo"],
    "soft_labels": ["soft_rule_dependency"],
    "hard_relations": ["import_relation+same_repo"],
    "soft_relations": ["soft_rule_dependency"],
    "soft_features": [{"...": "..."}]
  }
}
```

合并权重默认是：

```text
merged_weight = min(hard_weight + soft_weight, 2.0)
```

保留 hard/soft 分项的原因是：

- packing 可以只使用 hard、只使用 soft 或同时使用；
- stats 可以分别计算 hard coverage 和 soft coverage；
- 消融实验可以准确删除某一类证据；
- 发生异常时可以追踪边来自哪个规则。

## 7. 从 dependency graph 到长上下文窗口

### 7.1 Packing 的输入和输出

输入是：

```text
split_docs.jsonl
split_edges.jsonl
max_tokens，例如 8192
packing method
tokenizer
seed
```

输出是多个 `PackedSample`：

```json
{
  "sample_id": "dependency_aware_hard_gate_soft_fill_000001",
  "method": "dependency_aware_hard_gate_soft_fill",
  "docids": ["A", "B", "C"],
  "content": "<doc ...>...</doc>\n\n<doc ...>...</doc>",
  "stats": {
    "tokens": 7650,
    "num_docs": 3,
    "token_utilization": 0.9338,
    "truncation_rate": 0.0,
    "semantic_similarity": 0.21,
    "redundant_pair_rate": 0.0
  }
}
```

### 7.2 Packing 前先处理超长单文档

每个文档会先加上边界标签：

```text
<doc id="..." path="...">
文档正文
</doc>
```

如果单个文档连同标签已经超过 `max_tokens`，当前实现会截断正文，使这个文档单独能够放入一个窗口。

当前实现没有把一个超长文件切成多个 Document，而是保留前半部分并记录 overflow token。这会丢失超长文件后部内容，是当前数据粒度上的限制。

### 7.3 anchor 实际不是随机选择

dependency packer 会维护所有尚未使用的文档 `remaining`。每个新窗口开始时，选择：

```text
outgoing dependency 数量最多的文档
若数量相同，选择 token 数更多的文档
```

所以 anchor 更接近“当前剩余图中连接能力最强的源节点”，不是随机文件。

如果 hard graph 中存在可用边，主方法优先用 hard outgoing degree 选择 anchor；否则才退回 hard+soft combined score。

### 7.4 主方法的三个填充阶段

`dependency_aware_hard_gate_soft_fill` 的实际流程是：

```text
1. 选择 anchor
2. hard dependency fill
3. soft dependency fill
4. token-fit fill
5. 输出窗口并从 remaining 删除这些文档
6. 对剩余文档继续构建下一个窗口
```

每个阶段只考虑和 anchor 相同 repo/collection 的候选。因此代码仓库主实验中，一个 dependency-aware 窗口通常只包含一个 repo 的文件。

### 7.5 Hard fill 怎样选择下一个文档

假设当前窗口是：

```text
S = [A, B]
```

对候选 C，packer 查看：

```text
max(w(A -> C), w(B -> C))
```

如果最高 dependency score 不低于阈值，并且 C 能完整放进剩余 token 空间，就可以加入。

候选得分近似为：

```text
score(C)
= max dependency(existing -> C)
+ 0.05 * capacity_bonus
```

其中 capacity bonus 略微偏好较容易放入窗口的文档，但 dependency 仍是主导项。

因为每次新加入的文档也成为 `current` 的一部分，所以算法可以形成：

```text
A -> B -> C -> D
```

但它不是 BFS 或 DFS，而是每一步选择当前窗口能够连接到的最高分候选，因此更准确的名字是：

```text
anchor-based weighted greedy expansion
```

### 7.6 Soft fill 做什么

hard fill 结束通常意味着没有更多高精度边能加入，或者剩余 hard target 放不进窗口。接下来 soft fill 使用相同的 greedy expansion，但只读取 `soft_rule_dependency` 分数。

它的作用是扩大 dependency recall。例如：

```text
src/model.py -> tests/test_model.py       hard
tests/test_model.py -> docs/testing.md    可能是 soft
```

主方法先确保 hard core，再用 soft candidate 扩充，而不是一开始把 hard 和 soft 完全混在一个排序里。

### 7.7 Token-fit 为什么还需要

hard 和 soft 候选都结束后，窗口可能只有 5000/8192 tokens。token-fit 会在同一 repo/collection 内寻找能够填充剩余空间的文档。

它考虑：

```text
fit_score:
  候选 token 数占剩余预算的比例，越接近填满越好。

dependency_bonus:
  候选和当前窗口是否仍有弱依赖。

same_parent_bonus:
  是否和当前文档位于同一目录。

same_repo_bonus:
  是否仍属于 anchor group。

redundancy_penalty:
  是否和当前文档过度重复。
```

当前基础 token-fit 得分为：

```text
0.65 * fit_score
+ 0.20 * dependency_bonus
+ 0.10 * same_parent_bonus
+ 0.08 * same_repo_bonus
- 0.18 * redundancy_penalty
```

token-fit 默认目标 utilization 是 `0.9`。达到约 90% 后即可停止，不一定强行塞到 100%。

### 7.8 每个 Document 默认只使用一次

文档加入某个窗口后会从 `remaining` 删除。因此当前 packing 会对文档集合做一次性划分：

```text
每个 Document -> 恰好进入一个 PackedSample
```

这意味着一个中心文件如果依赖很多其他文件，也不能复制到多个窗口反复充当上下文。好处是不同方法看到的原始文档总量容易保持一致；代价是无法覆盖所有互相冲突的 dependency edge。

因此 edge coverage 不可能自然达到 100%，它反映的是“在每个文档只能使用一次的预算下，多少边被共同放入窗口”。

### 7.9 当前顺序不是完整 topological sort

窗口顺序就是 greedy insertion order：

```text
anchor
-> hard target
-> soft target
-> token-fit filler
```

当使用 A -> B 选择 B 时，A 已在窗口前面，所以方向通常正确。但代码没有对最终子图再运行完整拓扑排序，也没有专门处理环、多前驱和位置距离。

因此当前方法实现的是“dependency-aware insertion order”，还不是严格的 position-aware graph linearization。

random/reverse order 消融会先复用主方法选出的同一组 docids，然后只改变顺序。这样可以区分：

```text
收益来自把相关文档放在一起
还是来自把 source 放在 target 前面
```

### 7.10 目标函数和代码实现的关系

论文设计可以写成：

```text
max J(S)
= alpha * D_hard(S)
+ beta  * D_soft(S)
+ gamma * U(S)
- lambda * R(S)
- mu * T(S)
```

但当前代码没有枚举所有可能窗口并直接求这个全局最优值，也没有在每次加文档时完整计算 `J(S+d)-J(S)`。

目前实现的是该目标的分阶段贪心近似：

```text
D_hard  -> hard fill
D_soft  -> soft fill
U       -> token-fit
R       -> redundancy penalty
T       -> 单文档预截断和容量约束
```

这一点必须诚实说明。未来的 saturated marginal-gain subgraph packing 才会更直接地优化统一目标函数。

## 8. Tokenizer 与窗口长度

项目中区分两套“token”用途：

```text
词法 tokenizer:
  用于 BM25、TF-IDF、Jaccard 等特征。

model tokenizer:
  用于计算窗口长度、截断位置和训练输入 token 数。
```

本地 `--tokenizer simple` 使用正则把单词和标点切开，适合快速 smoke，但它与 Qwen tokenizer 的 token 边界不同。

正式训练前必须使用：

```text
Qwen/Qwen2.5-Coder-7B
```

重新生成 packed JSONL。否则以下内容都可能变化：

- 一个文件是否放得进当前窗口；
- 每个窗口包含多少文档；
- truncation 位置；
- utilization；
- docids 分组和窗口数量。

BM25/TF-IDF 仍然可以继续使用轻量词法 token；需要重新 freeze 的是窗口 token counting 和 truncation。

## 9. Packing 指标计算

### 9.1 Token utilization

```text
U(S) = packed token count / max_tokens
```

8192 token 窗口实际使用 7373 tokens：

```text
U(S) = 7373 / 8192 ~= 0.90
```

它只表示窗口是否充分利用，不表示窗口内容有价值。

### 9.2 Truncation rate

当前统计的是：

```text
truncated_tokens
/
(packed_tokens + truncated_tokens)
```

这里的 `truncated_tokens` 主要来自“单个 Document 自身超过 max_tokens”。普通候选因为剩余空间不够而未被加入，不会计为 truncation，而是留到后续窗口。

所以当前 truncation 指标不是“为了把窗口塞满而切掉了多少候选文档”，而是“超长单文档预处理时丢掉了多少 token”。

### 9.3 Semantic similarity 与 redundancy

窗口中的 Document 两两计算 token Jaccard：

```text
J(A,B) = |tokens(A) intersect tokens(B)| / |tokens(A) union tokens(B)|
```

所有 pair 的平均值是 `semantic_similarity`。当某一 pair 的 Jaccard 不低于 `0.72`，计为 redundant pair：

```text
redundant_pair_rate
= redundant pairs / all document pairs
```

它是轻量词法重复度，不是 embedding 级语义冗余。

### 9.4 Edge coverage

一条 A -> B 边的两个端点进入同一个窗口，就视为 covered；这里暂时不要求方向正确：

```text
edge_coverage
= covered edge count / total edge count
```

它回答：

```text
原图中多少 dependency 被 packing 保留在同一个上下文窗口？
```

### 9.5 Weighted edge coverage

不同 edge 价值不同，所以还计算：

```text
weighted_edge_coverage
= sum(weight of covered edges)
 / sum(weight of all edges)
```

覆盖十条 `same_repo=0.1` 的边，不一定比覆盖一条 `import=1.0` 更有价值。weighted coverage 用来体现这种区别。

### 9.6 Hard、soft、weak 分开统计

summary 会分别输出：

```text
hard_edge_coverage
weighted_hard_edge_coverage

soft_edge_coverage
weighted_soft_edge_coverage

weak_edge_coverage
weighted_weak_edge_coverage

hard_soft_edge_coverage
weighted_hard_soft_edge_coverage
```

这样可以防止方法只通过大量 `same_repo/same_directory` 弱边把总 coverage 做高。

### 9.7 Order dependency

对窗口：

```text
S = [d1, d2, ..., dk]
```

每个后文档 `d_j` 只查看它前面的文档：

```text
best_j = max_{i<j} w(d_i -> d_j)
```

再求平均：

```text
D_order(S)
= 1 / (k-1) * sum_{j=2..k} best_j
```

例如：

```text
窗口 [A, B, C]
A -> B = 1.0
A -> C = 0.3
B -> C = 0.8

B 的前驱最高分 = 1.0
C 的前驱最高分 = max(0.3, 0.8) = 0.8
D_order = (1.0 + 0.8) / 2 = 0.9
```

如果窗口反过来变成 `[C,B,A]`，原来的 A -> B、B -> C 都不能作为前文支持，order dependency 会下降。

当前指标只取每个 target 的最高前驱，不会累加多个中等强度前驱。这也是未来 saturated coverage 公式可以改进的地方。

### 9.8 `avg_dependency_score` 为什么不是最权威指标

每个 `PackedSample.stats` 中的 `dependency_score` 会重新对窗口内文档执行基础 dependency rules。它不会完整复用已经构建并合并的 hard/soft edge metadata。

因此分析 hard-soft 方法时，更应该看基于传入 edge file 计算的：

```text
hard_edge_coverage
soft_edge_coverage
weighted_hard_soft_edge_coverage
avg_hard_soft_order_dependency
```

不要只拿 `avg_dependency_score` 作为论文主结论。

### 9.9 Same-repo pair ratio

窗口内所有 Document pair 中，同 repo pair 所占比例：

```text
same_repo_pair_ratio
= same-repo pairs / all pairs
```

它用于判断某方法是否只是把同仓库文件集中起来。dependency-aware 方法默认同 group 填充，因此该比例通常较高；对比 `same_repo` baseline 才能判断 dependency graph 是否提供了超出普通局部性的收益。

## 10. 完整流程示例

假设 repo 中有：

```text
A = src/model.py
B = tests/test_model.py
C = docs/model.md
D = configs/train.yaml
E = scripts/train.py
F = src/unrelated.py
```

hard builder 可能生成：

```text
A -> B  test_source_relation       0.9
C -> A  docs_code_relation         0.65
D -> E  config_script_relation     0.75
```

soft builder 可能发现：

```text
A -> E  soft_rule_dependency       0.41
```

原因可能是 A、E 共享 `Model`、`forward` 等符号，并符合 `source -> script` 的部分结构信号。

hard-gate-soft-fill 可能这样构建窗口：

```text
1. A 的 outgoing dependency 较多，因此选择 A 为 anchor。
2. hard fill 加入 B，得到 [A,B]。
3. soft fill 加入 E，得到 [A,B,E]。
4. token-fit 发现 D 能放入且与 E 同目录/有 dependency，加入 D。
5. 输出窗口 [A,B,E,D]。
```

但这里也能看出当前顺序的不足：真实 hard edge 是 D -> E，而 D 在 E 后面。因为 D 可能是在 token-fit 阶段加入，当前 insertion order 并不保证所有边都方向正确。

这正是 order metric、reverse/random ablation 和未来 graph linearization 要解决的问题。

## 11. Baseline 与控制变量

```text
random:
  随机顺序后顺次填充，提供最低结构基线。

length_aware:
  按长度组织，验证收益是否只是 token fit 更好。

same_repo:
  同仓库集中但不看 dependency，控制 locality confound。

bm25:
  使用词法相关性选择上下文。

semantic:
  使用 TF-IDF cosine 选择语义相似文档。

datasculpt_original:
  DataSculpt 外部基线的论文 Algorithms 1、2 受控单节点实现。从 split
  documents 执行 tokenizer 分段、BGE-M3、semantic-density 初始化、
  FAISS-HNSW ISODATA variant 和 additive semantic-driven largest-fit。
  不读取 dependency edges；论文未公布的权重使用显式等权值并写入报告。

dependency_aware_high_precision_hard_only:
  只看高精度 hard relation，验证显式结构依赖本身。

dependency_aware_soft_structure_only:
  只看 soft 中的结构 feature，去掉 BM25/TF-IDF 的影响。

dependency_aware_hard_gate_semantic_fill:
  hard core 后用 semantic 补齐，判断 soft-rule 是否真的优于普通语义补齐。

dependency_aware_hard_gate_soft_fill:
  当前主方法，hard -> soft -> token-fit。

dependency_aware_hard_plus_soft_same_docs_random_order / reverse_order:
  选中文档完全相同，只改变顺序，验证 order-aware claim。
```

## 12. 当前实现边界

### 12.1 方法层边界

- hard dependency 是显式规则边，不是完整程序分析图；
- soft dependency 是结构 gate 约束下的弱候选，不等同于已验证因果依赖；
- relation weight 和 feature weight 目前是人工先验；
- 当前 staged greedy packing 是论文联合目标的近似实现；
- 当前没有 saturated marginal gain，也没有完整 topological linearization；
- 每个 Document 默认只使用一次，中心节点不能复制到多个窗口。

### 12.2 数据层边界

- 正式 `repo_main` 使用服务器审计生成的约 1B-token source list 和 cap=1000；
- repo 文件仍是 file-level Document；
- license metadata 还需要正式补齐；
- Python repo 是主场景，mixed tech/web 仍应作为泛化实验；
- group split 无重叠，但 repo 选择本身仍可能存在生态相似性。

### 12.3 指标层边界

- packing 指标只证明窗口结构改变了，不能证明模型能力提升；
- dependency coverage 与方法目标接近，必须配合 same_repo、BM25、semantic、DataSculpt 和训练后任务；
- order dependency 当前取最高前驱，不表示完整多依赖支持；
- redundancy 使用词法 Jaccard，不等价于真实语义重复；
- simple tokenizer 结果只能做本地趋势验证。

## 13. 常见实现问题

### 构图是 BFS 还是 DFS？

> 都不是。构图阶段先在同 repo/collection 内用 import、test、path、symbol 等规则抽取有向边。packing 阶段才在图上进行 anchor-based weighted greedy expansion，它也不是标准 BFS/DFS。

### Anchor 是随机挑的吗？

> dependency packer 不是随机挑。它优先选剩余图中 outgoing dependency 数最多的文档，连接数相同再选 token 更长的文档。

### 一个窗口会全是同一个 repo 吗？

> 当前 dependency 主方法默认是的，因为候选限制在 anchor 所在 group。这是为了模拟 repo-level 长上下文并避免跨项目噪声，同时必须用 same_repo baseline 排除“只是同仓库集中”的解释。

### Hard 和 soft 为什么不直接相加排序？

> 主方法希望先用高精度 hard edge 建立窗口核心，再用 soft edge提高召回，最后 token-fit。直接混合会让数量更多的 soft edge淹没 hard edge，因此另设 hard-plus-soft-rule 作为消融。

### Soft 和 semantic 到底有什么区别？

> Soft 中确实包含 BM25/TF-IDF，但默认必须命中 shared symbol、path/module、role transition 或 proximity 等结构 gate。当前 repo 数据中 `collection` 会回退为 `repo`，因此 same-repo 和 same-collection proximity 会重复加分；正式训练前需要收紧这一项。hard-gate-semantic-fill 和 soft-structure-only 是验证 soft 是否超出普通语义相似的关键对照。

### 为什么 edge coverage 不会很高？

> 因为每个文档默认只能进入一个窗口，而一个文档可能同时连接很多放不进同一窗口的邻居。coverage 衡量的是固定窗口和不复制文档约束下保留了多少边。

### 论文公式是否已经原样实现？

> 当前实现是分阶段贪心近似：hard fill、soft fill、token-fit 和 redundancy penalty 分别对应目标函数各项。完整 marginal-gain 联合优化尚未实现。

### 本地结果现在能证明什么？

> 能证明数据、构图、packing、消融和指标流水线可运行，也能证明主方法在离线结构指标上产生预期变化；不能替代目标 tokenizer packing、服务器训练和下游能力评测。

## 14. 核心代码入口

```text
Document / PackedSample:
  implementation/src/dapacking/data/documents.py

repository documents:
  implementation/src/dapacking/data/repository_documents.py

optional external document library (not in the active repo-only CLI):
  implementation/src/dapacking/data/collectors/

hard relation rules:
  implementation/src/dapacking/graph/dependency.py

hard edge materialization:
  implementation/src/dapacking/graph/edges.py

soft dependency:
  implementation/src/dapacking/graph/soft_dependency.py

hard-soft merge:
  dependency_graph/scripts/merge_dependency_edges.py

packing methods:
  implementation/src/dapacking/packing/packers.py

packing matrix CLI:
  packing_strategies/scripts/run_packing_matrix.py

token counting / truncation:
  implementation/src/dapacking/utils/tokenization.py

packing metrics:
  implementation/src/dapacking/metrics/stats.py

group split:
  dataset_preparation/scripts/split_dataset.py
```
