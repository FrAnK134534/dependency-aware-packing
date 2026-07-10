# Project Docs

这个文件夹放当前有效的项目说明文档。

## 输入

项目当前实现、实验设计、服务器 handoff 和论文草稿。

## 输出

面向项目使用者、实验执行者和后续开发者的说明文档。

## 主要文件

```text
experiment_design.md          完整方法和实验设计。
innovation_plan.md            图结构上下文选择如何转化为 packing 创新。
method_improvement_roadmap.md 当前 relation、soft scoring、packing 和指标改进路线。
technical_details_guide.md
                              技术实现报告，详细解释数据、构图、edge、packing 和指标。
pipeline_io_guide.md          从原始数据到 packed window 的输入输出流程。
```

当前职责划分：

```text
experiment_design.md
  说明研究问题、方法公式、baseline、消融和实验矩阵。

innovation_plan.md
  说明论文创新性如何从图结构上下文选择转化为 training-time packing。

method_improvement_roadmap.md
  区分必须修正的问题、严谨性增强和可形成论文贡献的方法创新。

technical_details_guide.md
  说明当前代码怎样构建 Document、hard/soft edge 和 packed window。

pipeline_io_guide.md
  说明每个脚本的输入文件、输出文件以及上下游关系。
```

被替代、重复或仍引用旧流程的文档统一移动到 `archive/`，不再作为当前实现依据。

## 下一步

需要修改实验假设或论文主线时，先改这里，再同步脚本和配置。
