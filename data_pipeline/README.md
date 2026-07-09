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
```

注意：克隆下来的完整 repo 默认放在 `artifacts/local/raw_repos/repos/`，这样项目代码检查不会递归编译第三方仓库源码。

## 常用命令

```bash
python data_pipeline/scripts/build_repo_corpus.py \
  --manifest data_pipeline/raw/python50_repos_local_manifest.txt \
  --output data_pipeline/processed/repo_main_v1/documents.jsonl
```

下一个模块是 `dependency_graph/`，它读取这里生成的 `documents.jsonl`。
