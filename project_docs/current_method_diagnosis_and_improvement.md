# 现有方法的问题与潜在改进：通俗说明

> 状态日期：2026-08-21
>
> 对应实验：[当前 100M 实验完整流程与结果快照](current_100m_experiment_workflow.md)

## 1. 一句话结论

可以把当前状态理解为：**实验流水线基本可用，但现在这个
dependency-aware packing 方法还没有把“真正的依赖关系”足够集中地放进训练
窗口，所以效果没有超过 BM25 和 semantic。**

这不是实验白做了。相反，现有框架已经成功告诉我们：问题主要在方法，而不是
GPU、训练脚本或 benchmark。

## 2. 用“装行李箱”理解 packing

一个 8K 训练窗口像一个容量固定的行李箱。每个文件是一件物品。

- `random`：随机拿文件往箱子里放；
- `same_repo`：优先放来自同一仓库的文件；
- `BM25`：优先放词语重合较多的文件；
- `semantic`：优先放语义相似的文件；
- `dependency-aware`：希望把“被依赖的文件”放在“使用它的文件”前面。

dependency-aware 的理想例子是：

```text
被 import 的模块
  -> 调用它的业务代码
  -> 对应测试
```

模型从左到右预测，因此前面的实现或定义理论上可以帮助它预测后面的使用代码。

## 3. 当前方法实际上做了什么

当前 `dependency_aware_hard_gate_soft_fill` 分三步装箱：

```text
先放 hard dependency 文件
  -> 再放 soft relation 文件
  -> 最后按长度尽量填满 8K
```

问题在最后一步。当前 token-fit 打分会奖励：

- 文件大小刚好能填满剩余空间；
- 同仓库；
- 同目录；
- 一点 dependency bonus。

候选文件即使没有 dependency，也可能因为“大小合适、同仓库”而进入窗口。
因此代码里的 hard gate 更接近“优先级”，而不是真正的“准入门”。

## 4. 为什么它没有超过 semantic/BM25

### 问题一：依赖信号被填充文件稀释

对实际 train packing 的只读扫描发现：

```text
包含 hard edge 的 dependency 窗口：27.03%
完全没有 hard/soft edge 的窗口：41.35%
窗口内参与任意图关系的文档：平均约 53.72%
最大窗口文档数：146
```

这意味着一部分窗口确实包含正确依赖，但同时混入了大量只因长度合适而被选中
的小文件。模型看到的“依赖训练信号”并不集中。

### 问题二：graph 覆盖和精度还不够

train split 中约 46.75% 的文档不参与当前允许的高精度 hard edge。现有主关系
主要是 import、test-source 和 hyperlink：

- import 的因果方向比较清楚；
- test-source 有一定合理性，但当前 context-gain 没有稳定优于 semantic；
- hyperlink 包含 docs、README、config 等广泛链接，不一定能帮助代码补全。

也就是说，graph 中既有覆盖不到的文件，也有“结构上相关但对当前 benchmark
帮助有限”的边。

### 问题三：训练 loss 没有突出 dependency target

训练仍然对窗口内所有 token 使用普通 causal-LM loss。模型不会被明确告知：

```text
这个是 support 文件
这个是需要利用 support 来预测的 target 文件
```

因此 dependency 只改变了一部分文件的共现和顺序，大部分梯度仍来自普通的
单文件 next-token prediction。

### 问题四：公开任务更容易奖励检索相似性

RepoBench-P 和 LCC 中，大量样本可以从词法或语义相似的上下文获益。BM25 和
semantic 正好直接优化“找相似文件”，而当前 dependency graph 优化的是更
间接的结构关系。

dependency-aware 相对 base 有提高，但相对 semantic 的结果为：

```text
LCC: -0.045860
RepoBench-P: -0.055340
```

下降同时出现在多种语言，不像单一语言解析 bug，更像方法与训练目标、benchmark
之间的系统性错位。

### 问题五：context gain 看起来略高，但不是特异性证据

dependency-aware 的平均 context gain 是 `0.025383`，semantic 是
`0.024838`，前者略高。但加入上下文后的绝对 target loss 几乎相同：

```text
semantic with-context loss:   0.800956
dependency with-context loss: 0.800974
```

dependency-aware 的 same-group non-edge gain 还是 `0.033807`，反而高于真实
dependency gain。这说明当前模型更可能学到了“同仓库内容通常有帮助”，尚未
证明它专门学会了某种依赖关系。

## 5. 哪些部分基本可以排除

### 不是主要由训练 token 不公平造成

BM25、semantic 和 dependency-aware 都使用 global batch 48、约 262–263 个
optimizer steps 和约 100M active tokens。因此 dependency-aware 输给这两个
强基线，不能归因于训练少跑了很多 token。

random 因平均窗口较短跑了 321 steps，确实是一个次要混杂，但它解释不了
dependency-aware 同时输给步数相同的 BM25 和 semantic。

### 不是旧的生成长度错误造成

旧公开结果确实曾被 `max_new_tokens=2048` 污染，但最终
`100m_seed42_generationfix` 已将 LCC/RepoBench-P 固定为 64-token generation。
当前结论来自修复后的结果。

### 不是“训练完全无效”

dependency-aware 相对 base：

```text
LCC: +0.009020
RepoBench-P: +0.038040
```

所以 adapter 确实学到了东西；问题是它没有比更简单的 packing 方法学得更好。

## 6. 最值得优先尝试的改进

### 改进一：真正的 strict gate

候选文件必须满足以下至少一个条件才能进入 dependency treatment window：

```text
存在高置信 hard edge
存在连接到同一 target 的高置信 soft/semantic evidence
属于已经选中的 dependency motif
```

“同仓库”“同目录”“长度刚好”只能影响排序，不能单独获得准入资格。没有合适
候选时允许提前停止，不要为了 97% 利用率强塞无关文件。

已有 `dependency_aware_selective_hard_gate_soft_fill` 可以先做低成本筛选，但它
仍允许 same-parent 候选绕过 dependency threshold，因此最终还需要更严格版本。

### 改进二：把 dependency motif 当作 packing 单位

不要先选一个文件，再不断找文件填空。先构造小型关系单元：

```text
1–3 个 support -> 1 个 target
```

完整保留单元内部顺序，再把多个完整单元做 best-fit packing。这样可以同时兼顾：

- 依赖关系完整；
- support 在 target 前；
- 8K 利用率；
- 不让热门 hub 文件无限主导窗口。

### 改进三：先缩小关系集合

第一轮建议：

```text
主实验：AST-resolved import
独立消融：test-source
暂时移出主图：hyperlink
后续新增：definition-usage、fixture-test、config-key usage
```

每增加一种 relation，都要独立报告覆盖、正确方向、position 和下游效果，不能只
看一个混合总分。

### 改进四：soft fill 改为“围绕同一 target 的 semantic fill”

semantic 本身是当前最强基线之一，因此可以保留其优势，但必须被 hard target
约束：

```text
先确定 hard source -> target 核心
再为这个 target 寻找 semantic support
禁止仅凭 same-repo 做 soft gate
```

这比当前“hard、soft、任意 token-fit”更容易解释。

### 改进五：position-aware ordering

只保证 source 在 target 前还不够。一个 source 如果在 8K 窗口最开头、target
在最后，作用可能很弱。排序应同时考虑：

- edge 方向；
- relation priority；
- source-target token distance；
- 一个 target 是否已经得到足够 support；
- hub saturation。

### 改进六：第二阶段再测试 target-focused loss

如果严格 packing 已经有正向结果，再构造所有方法共享的 target 集合，并主要对
target continuation 计算 loss。这样可以更直接训练“利用前文预测依赖目标”。

这个改动必须作为独立实验，因为它改变了训练目标，不能和首次 packing 改动一起
上线，否则无法判断效果来自哪里。

## 7. 如何用最少算力判断改进是否值得

### 阶段 A：只构建窗口，不训练

先比较：

```text
dependency_aware_high_precision_hard_only
dependency_aware_high_precision_same_docs_random_order
dependency_aware_high_precision_same_docs_reverse_order
dependency_aware_hard_gate_semantic_fill
dependency_aware_selective_hard_gate_soft_fill
semantic
```

建议的 treatment-window 准入线：

- 每个窗口至少有一条允许的 hard edge；
- 至少 80% 的文档属于某个选中 dependency motif；
- 正确顺序的 position-aware score 明显高于随机/反向顺序；
- 不再出现上百个小文件的极端窗口；
- relation-specific 分布和 hub 文档占比可解释。

### 阶段 B：20M–30M、单种子筛选

只用于淘汰，不用于论文结论。重点运行 RepoBench-P、LCC 和 context-gain。进入
100M 的最低条件：

- 正确顺序优于相同文件随机/反向顺序；
- dependency gain 高于 same-group non-edge control；
- with-context 绝对 loss 优于 semantic；
- 至少一个公开代码 benchmark 不低于 semantic。

### 阶段 C：100M、多种子正式验证

保留 semantic、BM25、最好的 dependency v2 和其顺序对照，使用至少三个种子。
完成 RepoBench-P、LCC、CrossCodeEval、RepoQA 和 MMLU guardrail，报告 paired
bootstrap CI、长度区间、语言和 relation breakdown。

### 阶段 D：满足条件后才上 300M

只有同时满足以下条件才扩大：

- 至少两个公开代码 benchmark 优于 semantic/BM25；
- 多个种子方向一致；
- 正确顺序优于随机和反向；
- dependency-specific margin 为正；
- MMLU 没有明显退化。

如果方法、数据分布或 loss 已经改变，不能继续使用当前旧方法的 100M checkpoint。
新版方法通过 100M 后，才可以从它自己的 100M checkpoint 继续验证 300M。

## 8. 最简单的研究判断

当前框架已经完成了一次有价值的证伪：

> 把 hard、soft 和 token-fit 依次叠加，并不能自然地超过 semantic packing。

下一轮真正要验证的不是“图越复杂越好”，而是：

> 对相同 target，选择高精度 support，并把它放在正确且足够接近的位置，是否比
> 语义相似文件、相同文件随机顺序和反向顺序更有帮助。

如果这个更小、更清楚的假设成立，才值得继续扩大 graph 和训练预算。
