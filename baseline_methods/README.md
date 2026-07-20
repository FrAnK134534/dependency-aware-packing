# Baseline 方法

本模块保存 DataSculpt 源码和本项目使用的单节点执行入口。项目中只保留一个
DataSculpt 方法名：

```text
datasculpt_original
```

## 当前实现

DataSculpt 已改造成普通单节点服务器可以运行的窗口构建流程：

```text
Document JSONL
  -> BAAI/bge-m3 dense embedding
  -> single-node semantic clustering
  -> semantic-driven largest-fit allocation
  -> datasculpt_original_<max_tokens>.jsonl
```

本地化端口保留 DataSculpt 的 coarse-to-fine 核心结构：先按语义聚类，再在
每个 cluster 中综合语义一致性和剩余容量分配文档。改造只替换了原始发布代码
中的云端 Serverless 调度、硬编码路径和超大集群 worker 设置。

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

## 直接生成训练窗口

训练集：

```bash
TOKENIZER=Qwen/Qwen2.5-Coder-7B \
DATASCULPT_DEVICES=auto \
bash baseline_methods/scripts/run_datasculpt_original.sh \
  dataset_preparation/datasets/repo_main/splits/train_docs.jsonl \
  packing_strategies/outputs/repo_main/train_8192_datasculpt_original \
  8192
```

验证集同样执行一次，只需要将输入和输出目录改成 validation：

```bash
TOKENIZER=Qwen/Qwen2.5-Coder-7B \
DATASCULPT_DEVICES=auto \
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
`bge_m3`，并检查 packed record 中：

```json
"datasculpt_embedding_backend": "bge_m3"
```

单节点端口忠实保留发布方法的两阶段结构，但修复了发布源码中无法独立运行的
云端调度和路径假设；它不是对原云集群执行环境的逐字节复现。正式论文中应将
其描述为 bundled DataSculpt 的 reproducible single-node port。
