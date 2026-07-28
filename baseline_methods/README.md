# Baseline 方法

本模块保存 DataSculpt 官方源码快照和本项目的受控单节点严格 baseline。项目中
只保留一个正式方法名：

```text
datasculpt_original
```

## 当前实现

默认实现以论文 arXiv:2409.00997v2 的 Algorithms 1、2 为准：

```text
Document JSONL
  -> 使用训练 tokenizer 完整分段
  -> BAAI/bge-m3 dense embedding
  -> Equations (6)(7) semantic-density 初始化
  -> FAISS HNSW + ISODATA variant
  -> paper additive semantic-driven largest-fit
  -> datasculpt_original_<max_tokens>.jsonl
```

它不再使用此前的 fixed-K 近似聚类。初始 cluster 数由论文 Equations (6)(7)
得到，随后执行阈值分裂、质心更新和 cluster 合并；窗口分配显式实现论文中的
语义相似度、剩余容量和截断惩罚三项。

严格对应关系、官方 commit、公开材料无法恢复的参数以及论文与发布代码之间的
差异见 [DATASCULPT_FIDELITY.md](DATASCULPT_FIDELITY.md)。

DataSculpt **不读取 dependency edges**。可选 edge 文件只用于窗口生成后的
coverage 统计，不参与 embedding、聚类或文档选择。

## 安装

正式服务器环境安装：

```bash
python -m pip install -e ".[dev,tokenizer,datasculpt]"
```

默认 embedding 模型是 `BAAI/bge-m3`。`DATASCULPT_DEVICES=auto` 会使用当前
进程可见的 CUDA 设备。embedding 会缓存到输出目录的
`datasculpt_work/embeddings/`，命令中断后重新执行可以复用。

正式默认参数与官方 README 示例一致：`delta=0.5`、`epsilon=0.5`、`T=5`。
论文未公布的 `alpha/beta/lambda` 固定为等权 `1.0/1.0/1.0`，每次运行都会写入
报告，不能描述为作者公开的取值。

## 直接生成训练窗口

训练集：

```bash
TOKENIZER=Qwen/Qwen2.5-Coder-7B \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
DATASCULPT_DEVICES=cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7 \
DATASCULPT_EMBEDDING_BATCH_SIZE=4 \
bash baseline_methods/scripts/run_datasculpt_original.sh \
  dataset_preparation/datasets/repo_main/splits/train_docs.jsonl \
  packing_strategies/outputs/repo_main/train_8192_datasculpt_original \
  8192
```

验证集同样执行一次，只需要将输入和输出目录改成 validation：

```bash
TOKENIZER=Qwen/Qwen2.5-Coder-7B \
DATASCULPT_DEVICES=auto \
DATASCULPT_EMBEDDING_BATCH_SIZE=4 \
bash baseline_methods/scripts/run_datasculpt_original.sh \
  dataset_preparation/datasets/repo_main/splits/validation_docs.jsonl \
  packing_strategies/outputs/repo_main/validation_8192_datasculpt_original \
  8192
```

输出：

```text
datasculpt_original_8192.jsonl       可直接训练的窗口
datasculpt_original_summary.csv      packing 统计
datasculpt_work/run_report.json      DataSculpt 运行配置和 cluster 统计
datasculpt_work/embeddings/           可复用的 embedding 缓存
```

也可以通过统一矩阵入口使用 `--methods datasculpt_original`。它仍然只读取
documents，不需要 `--edges`。

## 实现文件

```text
scripts/run_datasculpt_original.sh       简单 shell 入口
scripts/build_datasculpt_windows.py      参数解析、输出和 summary
../implementation/src/dapacking/packing/datasculpt.py  embedding、聚类和窗口分配实现
DataSculpt/                              保存的 DataSculpt 发布源码与论文说明
```

`test_hashing` embedding 后端只用于无 GPU 单元测试。正式结果必须保留默认
`bge_m3`、`faiss_hnsw` 和 `paper_additive`，并检查 packed record 中：

```json
"datasculpt_embedding_backend": "bge_m3",
"datasculpt_search_backend": "faiss_hnsw",
"datasculpt_allocation_objective": "paper_additive"
```

正式论文中应将其描述为 “paper-faithful DataSculpt Algorithms 1 and 2 under
the same tokenizer, context length, and token budget”。这不是对作者 112×H800
训练结果或云集群执行环境的逐字节复现。
