# DataSculpt baseline fidelity contract

本项目的 `datasculpt_original` 是一个面向受控训练比较的 **论文算法严格实现**，
参考：

- 论文：DataSculpt, arXiv:2409.00997v2；
- 官方仓库：`https://github.com/8023looker/DataSculpt`；
- 固定参考快照：`99fbf7f428f08b53e7d043ba3652e8e601a4cfa0`。

“严格”指 packing 方法语义遵循论文，而不是复刻作者的云基础设施或重新声称复现
论文中的最终模型分数。

## 逐项对应

| DataSculpt 定义 | 本项目实现 |
|---|---|
| 按上下文长度切分文档，不丢弃尾部 | 使用当前训练 tokenizer 切成受限 segment |
| BGE-M3 生成 1024 维 dense embedding | `BAAI/bge-m3`，正式运行禁止测试 hashing 后端 |
| Equation (6) 计算 subset semantic density | 对归一化向量精确计算平均 pairwise cosine |
| Equation (7) 初始化 cluster 数 | `floor(segment_count * mean_density)` |
| Algorithm 1 ISODATA variant | 随机初始中心、阈值分裂、质心更新、相似 cluster 合并 |
| FAISS HNSW 搜索 | `IndexHNSWFlat(M=32, inner product)` |
| Algorithm 2 largest-fit | 长度降序、可用窗口、语义/余量/截断惩罚加权打分 |
| 超长窗口尾部截断 | 使用同一个训练 tokenizer 严格限制到 `L` |

固定 `seed` 控制初始中心。默认 `DATASCULPT_HNSW_THREADS=1`，避免并行 HNSW
构建引入不可控顺序差异。

本项目的受控比较包含彼此独立的 8K 和 16K block。16K 时，Qwen tokenizer
负责把文档切成不超过 16384 tokens 的 segment，但 BGE-M3 embedding 仍固定
`max_length=8192`。这是 BGE-M3 的输入上限，也与官方发布
`text_embedding.py` 在 16K chunk 上调用 `encode(..., max_length=8192)` 一致；
因此 16K segment 的后半部分不会影响其聚类向量，必须作为方法限制披露。

## 有意替换的执行细节

以下内容不改变算法目标：

- Ray Serverless 和作者集群路径改为单节点执行；
- 对象存储分片改为项目 Document JSONL；
- embedding 缓存改为本地 `.npy`；
- 输出改为本项目统一的 packed JSONL schema；
- 文档包装开销计入同一个 `MAX_TOKENS`，以保证所有方法的训练输入上限一致。

DataSculpt 不读取 dependency edges。若传入 edge 文件，它只用于输出后的统一指标，
不会参与 embedding、聚类或选择。

## 无法从公开材料恢复的参数

论文定义了 `alpha`、`beta`、`lambda`，但没有公布实验取值；Equation (6) 使用
subsets，但没有公布 subset 边界。受控 baseline 因而固定并记录：

```text
allocation_objective=paper_additive
alpha=1.0
beta=1.0
lambda=1.0
density_shard_size=5000
delta=0.5
epsilon=0.5
T=5
HNSW_M=32
HNSW_efConstruction=40
HNSW_efSearch=16
HNSW_threads=1
```

前三个权重是透明的等权受控选择，不能表述为“作者公布的超参数”。`delta`、
`epsilon`、`T` 来自官方 README 示例命令；`M=32` 来自发布源码，两个 `ef`
值显式冻结为发布代码所依赖的 FAISS 默认值。单线程是本项目的确定性约束。

## 论文算法与发布代码的差异

论文 Algorithm 2 使用：

```text
alpha * semantic_similarity
+ beta * remaining_capacity_ratio
+ lambda * truncation_penalty
```

官方发布源码 `construct_datasculpt.py` 实际使用：

```text
semantic_similarity * remaining_capacity
```

正式 baseline 默认以论文 Algorithm 2 为准。只有做实现敏感性检查时才设置：

```bash
DATASCULPT_ALLOCATION_OBJECTIVE=released_product
```

该模式必须另命名为兼容性消融，不能替换正式 `datasculpt_original` 结果。

## 正式结果验收

正式运行的 `datasculpt_work/run_report.json` 必须满足：

```text
method=datasculpt_original
fidelity=paper_algorithms_1_and_2
paper_baseline_eligible=true
controlled_training_eligible=true
embedding_backend=bge_m3
search_backend=faiss_hnsw
allocation_objective=paper_additive
tokenizer=Qwen/Qwen2.5-Coder-7B
max_tokens=8192 or 16384
embedding_max_length=8192
```

同时检查 `segmentation.discarded_content_tokens == 0`、输出窗口均不超过
`max_tokens`，并保存报告随实验结果归档。
