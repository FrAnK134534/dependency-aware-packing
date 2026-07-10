# Data Pipeline

这个模块负责把原始材料变成统一的 `Document JSONL`。

## 输入

```text
data_pipeline/configs/datasets/*.tsv 或 *.yaml
data_pipeline/raw/ 中的本地 manifest、PDF、HTML、Markdown、Text
artifacts/local/raw_repos/repos/ 中的本地 repo checkout
可选 URL manifest
```

## 输出

```text
data_pipeline/processed/*/documents.jsonl
data_pipeline/processed/*/splits/*_docs.jsonl
data_pipeline/processed/*/DATASET_CARD.md
```

## 主要脚本

```text
scripts/clone_repo_manifest.py
scripts/build_repo_corpus.py
scripts/build_external_corpus.py
scripts/build_mixed_corpus.py
scripts/split_by_repo.py
scripts/write_dataset_card.py
scripts/validate_repo_manifest.py
scripts/validate_external_manifest.py
scripts/report_dataset_quality.py
scripts/build_repo_main_v2_large.sh
scripts/build_mixed_repo_tech_web_v2.sh
```

注意：克隆下来的完整 repo 默认放在 `artifacts/local/raw_repos/repos/`，这样项目代码检查不会递归编译第三方仓库源码。

## 常用命令

```bash
python data_pipeline/scripts/build_repo_corpus.py \
  --manifest data_pipeline/raw/python50_repos_local_manifest.txt \
  --output data_pipeline/processed/repo_main_v1/documents.jsonl
```

下一个模块是 `dependency_graph/`，它读取这里生成的 `documents.jsonl`。

## v2 大规模数据集

新增两个正式扩充版本：

```text
repo_main_v2_large
  150-200 个真实 Python repo，作为正式主实验数据。

mixed_repo_tech_web_v2
  repo_main_v2_large + 80-120 个技术文档/API 文档/教程网页，作为泛化数据。
```

配置入口：

```text
data_pipeline/configs/datasets/python200_repos.tsv
data_pipeline/configs/datasets/tech_web_large_manifest.tsv
data_pipeline/configs/datasets/mixed_repo_tech_web_v2.yaml
```

构建主 repo 数据：

```bash
bash data_pipeline/scripts/build_repo_main_v2_large.sh
```

构建 mixed 泛化数据：

```bash
bash data_pipeline/scripts/build_mixed_repo_tech_web_v2.sh
```

两个一键脚本都会生成 `DATASET_CARD.md` 和 `DATASET_QUALITY.md`。前者说明数据来源和分布，后者重点检查 source type、relation、split group、license 和 hard/soft edge 是否合理。

`DATASET_QUALITY.md` 现在还会输出：

```text
hard / soft / weak relation distribution
soft gate-hit distribution
source_type -> target_type pair distribution
top hub documents
evidence metadata checks
```

这些表用于判断 dependency graph 是否健康：例如 soft edge 是否主要由结构 gate 支撑，README/index/utils 这类 hub 是否过度主导，以及某些 relation 是否缺少可解释 evidence metadata。
