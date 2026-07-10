# Pipeline IO Guide: 从原始数据到 packed token window

这份文档只从“代码执行的输入和输出”角度解释项目全流程。它回答一个很实际的问题：

```text
原始 repo / 网页 / 技术文档
  -> 如何变成 Document JSONL
  -> 如何构建 hard dependency 和 soft dependency
  -> 如何合并成 hard_soft_edges
  -> packing 如何选窗口
  -> 最终训练脚本读到的窗口 token 是什么
```

## 0. 原始数据是什么

项目支持两类原始数据。

第一类是代码仓库：

```text
GitHub repo URL / local repo path
  -> source code
  -> tests
  -> README
  -> docs
  -> configs
  -> examples
```

第二类是外部文本：

```text
local_markdown
local_html
local_pdf
local_text
url_html
```

外部文本通过 manifest 显式列出，不做无限网页爬取。典型 manifest 是：

```text
data_pipeline/configs/datasets/tech_web_seed_manifest.tsv
```

## 1. clone_repo_manifest.py

脚本：

```text
data_pipeline/scripts/clone_repo_manifest.py
```

解决的问题：

```text
把 repo manifest 中列出的远程仓库克隆到 artifacts/local/raw_repos/repos。
```

输入：

```text
data_pipeline/configs/datasets/python50_repos.tsv
```

输出：

```text
artifacts/local/raw_repos/repos/<repo_name>/
data_pipeline/raw/python50_repos_local_manifest.txt
```

下一步：

```text
build_repo_corpus.py 会读取 local manifest，从本地 repo 中抽取文件。
```

常见误解：

```text
这个脚本不构建训练样本，也不构建 dependency。它只负责把真实 repo 准备到本地。
```

## 2. build_repo_corpus.py

脚本：

```text
data_pipeline/scripts/build_repo_corpus.py
```

解决的问题：

```text
把一个 repo 中的源代码、测试、README、docs、configs、examples 等文件变成统一的 Document JSONL。
```

输入：

```text
data_pipeline/raw/python50_repos_local_manifest.txt
artifacts/local/raw_repos/repos/<repo_name>/
```

输出：

```text
data_pipeline/processed/repo_main_v1/documents.jsonl
```

每一行的核心结构：

```json
{
  "docid": "repo_a:src/model.py",
  "content": "...file text...",
  "metadata": {
    "repo": "repo_a",
    "path": "src/model.py",
    "source_type": "source",
    "language": "python"
  }
}
```

下一步：

```text
build_dependency_edges.py 用它构建 hard dependency。
build_soft_dependency_edges.py 用它构建 soft dependency。
run_packing_matrix.py 最终也会读取 split 后的 Document JSONL。
```

常见误解：

```text
Document 不是一个完整 repo，也不是一个训练窗口。Document 是最小可打包单元，通常是一个文件或一个外部文档 section。
```

## 3. build_external_corpus.py

脚本：

```text
data_pipeline/scripts/build_external_corpus.py
```

解决的问题：

```text
把网页、技术文档、PDF、Markdown、HTML、普通文本切成 section-level Document。
```

输入：

```text
data_pipeline/configs/datasets/tech_web_seed_manifest.tsv
```

输出：

```text
data_pipeline/processed/mixed_repo_tech_web_v1/external_documents.jsonl
```

输出 Document 会带更多非代码 metadata：

```json
{
  "docid": "python_docs:python_import:0003",
  "content": "...section text...",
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

下一步：

```text
build_mixed_corpus.py 可以把 repo documents 和 external documents 合并。
```

常见误解：

```text
url_html 默认不自动抓取，必须显式传 --fetch-urls。这样做是为了可控、可复现，也避免无限爬虫。
```

## 4. build_mixed_corpus.py

脚本：

```text
data_pipeline/scripts/build_mixed_corpus.py
```

解决的问题：

```text
把多个 Document JSONL 合并成一个统一语料。
```

输入：

```text
data_pipeline/processed/repo_main_v1/documents.jsonl
data_pipeline/processed/mixed_repo_tech_web_v1/external_documents.jsonl
```

输出：

```text
data_pipeline/processed/mixed_repo_tech_web_v1/documents.jsonl
```

下一步：

```text
在 mixed documents 上同时构建 hard_edges、soft_edges 和 hard_soft_edges。
```

常见误解：

```text
混合语料不代表一个窗口会跨 repo 乱塞。packing 默认仍优先在 repo / collection / document_set 内选候选，避免数据语义混乱。
```

## 5. build_dependency_edges.py: hard dependency

脚本：

```text
dependency_graph/scripts/build_dependency_edges.py
```

核心模块：

```text
implementation/src/dapacking/graph/dependency.py
implementation/src/dapacking/graph/edges.py
```

解决的问题：

```text
用显式结构证据构建 hard dependency graph。
```

输入：

```text
documents.jsonl
```

输出：

```text
hard_edges.jsonl
```

hard edge 例子：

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

典型 hard relations：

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

下一步：

```text
merge_dependency_edges.py 会把 hard_edges 和 soft_edges 合成 hard_soft_edges。
```

常见误解：

```text
same_repo、same_directory、same_document、section_neighbor 不是 hard 主证据，它们只是弱结构背景。
```

## 6. build_soft_dependency_edges.py: soft dependency

脚本：

```text
dependency_graph/scripts/build_soft_dependency_edges.py
```

核心模块：

```text
implementation/src/dapacking/graph/soft_dependency.py
dependency_graph/configs/relations/soft_rule_default.yaml
```

解决的问题：

```text
用可解释规则构建 soft dependency candidate，不调用 base model。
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

soft edge 例子：

```json
{
  "source_docid": "repo:docs/trainer.md",
  "target_docid": "repo:examples/train.py",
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

soft score 公式：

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

下一步：

```text
merge_dependency_edges.py 会把 soft edge 与 hard edge 合并。
```

常见误解：

```text
soft dependency 不是人工标注，也不是大模型验证。它是规则候选，最终是否有效要靠 packing 指标和训练后评测验证。
```

## 7. merge_dependency_edges.py

脚本：

```text
dependency_graph/scripts/merge_dependency_edges.py
```

解决的问题：

```text
把同一批 documents 上的 hard edge 和 soft edge 合并成统一 graph。
```

输入：

```text
hard_edges.jsonl
soft_edges.jsonl
```

输出：

```text
hard_soft_edges.jsonl
```

同一对文档如果同时有 hard 和 soft：

```text
metadata.hard_labels 记录 hard relation
metadata.soft_labels 记录 soft relation
metadata.hard_weight 记录 hard 总分
metadata.soft_weight 记录 soft 总分
metadata.soft_features 记录 soft 分量
```

下一步：

```text
run_packing_matrix.py 用 hard_soft_edges 运行 hard-soft packing 方法。
```

常见误解：

```text
合并不是把 hard 和 soft 混成一个不可解释分数。hard/soft 会继续分开统计。
```

## 8. split_by_repo.py

脚本：

```text
data_pipeline/scripts/split_by_repo.py
```

解决的问题：

```text
按 repo / collection / document_id 分组切分 train、validation、test，避免同一 repo 或同一文档泄漏到不同 split。
```

输入：

```text
documents.jsonl
hard_soft_edges.jsonl
```

输出：

```text
splits/train_docs.jsonl
splits/validation_docs.jsonl
splits/test_docs.jsonl
splits/train_edges.jsonl
splits/validation_edges.jsonl
splits/test_edges.jsonl
splits/split_groups.json
```

下一步：

```text
run_packing_matrix.py 对每个 split 单独 packing。
```

常见误解：

```text
不能按单文件随机切分。否则同一 repo 的相似文件可能同时出现在训练和验证，导致评测泄漏。
```

## 9. run_packing_matrix.py

脚本：

```text
packing_strategies/scripts/run_packing_matrix.py
```

核心模块：

```text
implementation/src/dapacking/packing/packers.py
```

解决的问题：

```text
在同一批 documents 和 edges 上运行多个 packing 方法，产出可比较的窗口 JSONL。
```

输入：

```text
train_docs.jsonl / validation_docs.jsonl
train_edges.jsonl / validation_edges.jsonl
packing method list
max_tokens
tokenizer
```

输出：

```text
<output_dir>/<method>_<max_tokens>.jsonl
<output_dir>/summary.csv
```

packed sample 例子：

```json
{
  "sample_id": "dependency_aware_hard_gate_soft_fill_000001",
  "method": "dependency_aware_hard_gate_soft_fill",
  "docids": [
    "repo:src/model.py",
    "repo:tests/test_model.py",
    "repo:docs/model.md"
  ],
  "content": "<doc id=\"repo:src/model.py\" ...>...</doc>...",
  "stats": {
    "tokens": 7812,
    "num_docs": 3,
    "dependency_score": 0.72,
    "token_utilization": 0.9536,
    "truncation_rate": 0.0
  }
}
```

当前显式 packing 方法：

```text
dependency_aware_high_precision_hard_only
dependency_aware_soft_rule_only
dependency_aware_soft_structure_only
dependency_aware_hard_plus_soft_rule
dependency_aware_hard_gate_semantic_fill
dependency_aware_hard_gate_soft_fill
dependency_aware_hard_gate_soft_fill_no_redundancy
dependency_aware_selective_hard_gate_soft_fill
dependency_aware_selective_hard_gate_soft_fill_no_redundancy
dependency_aware_hard_plus_soft_same_docs_random_order
dependency_aware_hard_plus_soft_same_docs_reverse_order
```

窗口选取流程，以 `dependency_aware_selective_hard_gate_soft_fill` 为例：

```text
1. 从剩余 documents 中选 anchor。
2. 在同 repo / collection 内找 anchor 相关 hard dependency 文档。
3. hard 文档加入窗口，形成高置信 skeleton。
4. 再找 soft dependency 文档，补充没有显式边但规则上相关的上下文。
5. 每个候选必须有足够 dependency gain，且默认不能与已有窗口内容过度重复。
6. 如果窗口还不够满，用 selective token-fit 在同组内补齐。
7. 输出时保持依赖源尽量在依赖目标前面。
```

常见误解：

```text
packing 不是训练。packing 只是构造训练样本窗口，训练脚本之后才会读取这些窗口。
```

## 10. summarize_packing.py / stats.py

脚本：

```text
packing_strategies/scripts/summarize_packing.py
```

核心模块：

```text
implementation/src/dapacking/metrics/stats.py
```

解决的问题：

```text
统计每种 packing 方法构造出的窗口质量。
```

输入：

```text
packed JSONL
hard_soft_edges.jsonl
```

输出：

```text
summary.csv
```

核心指标：

```text
avg_token_utilization
avg_num_docs
avg_truncation_rate
weighted_edge_coverage
weighted_hard_edge_coverage
weighted_soft_edge_coverage
avg_hard_order_dependency
avg_soft_order_dependency
avg_redundant_pair_rate
```

常见误解：

```text
packing 指标只能说明构造出来的窗口更像预期；最终是否提升模型能力，还需要服务器训练和训练后评测。
```

## 11. tokenization.py

模块：

```text
implementation/src/dapacking/utils/tokenization.py
```

解决的问题：

```text
把窗口文本转换为 token 计数，并控制 max_tokens。
```

两种 tokenizer 模式：

```text
simple:
  本地快速 smoke，用正则近似 token。

Qwen/Qwen2.5-Coder-7B:
  服务器前 final packing 必须使用的目标 tokenizer。
```

下一步：

```text
训练脚本读取 packed JSONL 中的 content，再用同一个目标 tokenizer 变成 input_ids。
```

常见误解：

```text
simple tokenizer 的结果只能用于开发验证，不能作为正式训练结论。
```

## 12. train_causal_lm_qlora.py

脚本：

```text
training_server/scripts/train_causal_lm_qlora.py
```

解决的问题：

```text
读取 packed JSONL，使用固定模型、tokenizer、context length、LoRA/QLoRA 配置做继续训练。
```

输入：

```text
TRAIN_FILE=<packed train JSONL>
VALIDATION_FILE=<packed validation JSONL>
MODEL_NAME_OR_PATH=Qwen/Qwen2.5-Coder-7B
```

输出：

```text
checkpoints
training logs
validation loss
```

常见误解：

```text
服务器训练阶段只改变 packing method，不改变模型、tokenizer、context length、token budget 和优化器配置。
```

## 13. 推荐执行顺序

代码仓库主实验：

```bash
python dependency_graph/scripts/build_dependency_edges.py \
  --input data_pipeline/processed/repo_main_v1/documents.jsonl \
  --output data_pipeline/processed/repo_main_v1/hard_edges.jsonl

python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents data_pipeline/processed/repo_main_v1/documents.jsonl \
  --output data_pipeline/processed/repo_main_v1/soft_edges.jsonl

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges data_pipeline/processed/repo_main_v1/hard_edges.jsonl \
  --soft-edges data_pipeline/processed/repo_main_v1/soft_edges.jsonl \
  --output data_pipeline/processed/repo_main_v1/hard_soft_edges.jsonl
```

mixed repo + tech/web 扩展：

```bash
FETCH_URLS=1 bash data_pipeline/scripts/build_mixed_hard_soft_dataset_pipeline.sh \
  data_pipeline/processed/repo_main_v1/documents.jsonl \
  data_pipeline/configs/datasets/tech_web_seed_manifest.tsv \
  data_pipeline/processed/mixed_repo_tech_web_v1 \
  mixed_repo_tech_web_v1
```

v2 大规模数据集：

```bash
bash data_pipeline/scripts/build_repo_main_v2_large.sh

bash data_pipeline/scripts/build_mixed_repo_tech_web_v2.sh
```

v2 会额外输出：

```text
data_pipeline/processed/repo_main_v2_large/DATASET_QUALITY.md
data_pipeline/processed/mixed_repo_tech_web_v2/DATASET_QUALITY.md
```

`DATASET_QUALITY.md` 用来快速检查文档数量、repo/collection 数量、source type 分布、hard/soft edge 数量、relation 分布和 split group 是否泄漏。

packing matrix：

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input data_pipeline/processed/repo_main_v1/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v1/splits/validation_edges.jsonl \
  --output-dir artifacts/local/outputs/hard_soft_repo_main_v1/validation_8192 \
  --methods same_repo,bm25,semantic,datasculpt_lite,dependency_aware_high_precision_hard_only,dependency_aware_soft_rule_only,dependency_aware_soft_structure_only,dependency_aware_hard_plus_soft_rule,dependency_aware_hard_gate_semantic_fill,dependency_aware_hard_gate_soft_fill,dependency_aware_hard_gate_soft_fill_no_redundancy,dependency_aware_selective_hard_gate_soft_fill,dependency_aware_selective_hard_gate_soft_fill_no_redundancy,dependency_aware_hard_plus_soft_same_docs_random_order,dependency_aware_hard_plus_soft_same_docs_reverse_order \
  --max-tokens 8192 \
  --tokenizer simple \
  --summary artifacts/local/outputs/hard_soft_repo_main_v1/validation_8192/summary.csv
```
