# Archive

这个目录保存已经被当前设计替代、内容重复或仍引用旧流程的文档。

归档文件只用于追溯项目演进，不是当前代码、实验或服务器操作的执行依据。

## 当前有效入口

```text
README.md
project_docs/experiment_design.md
project_docs/innovation_plan.md
project_docs/pre_server_technical_details_guide.md
project_docs/pipeline_io_guide.md
evaluation/packing_metrics.md
training_server/server_ready_handoff.md
training_server/training_control_checklist.md
paper/draft_v1.md
```

## 归档类别

### 旧项目报告与早期方法

```text
legacy_project_report.md
legacy_current_method_experiment_report.md
legacy_implicit_dependency_construction_report.md
legacy_design_rationale.md
legacy_low_resource_experiment_plan.md
legacy_experiments_readme.md
```

这些文档记录早期 dependency-aware、implicit loss-reduction、低资源实验和旧项目结构。

### 被新技术报告替代的实现说明

```text
legacy_code_implementation_guide.md
legacy_dapacking_package_readme.md
legacy_configs_readme.md
legacy_scripts_readme.md
```

当前实现细节统一查看：

```text
project_docs/pre_server_technical_details_guide.md
project_docs/pipeline_io_guide.md
```

### 旧服务器与 pre-server 流程

```text
legacy_pre_server_readme.md
legacy_pre_server_optimization_runbook.md
legacy_pretraining_freeze_protocol.md
legacy_server_deployment_plan.md
legacy_server_training_handoff.md
```

这些文档主要围绕 `repo_main_v1`、旧 high-precision freeze 或重复 handoff。当前服务器入口统一为：

```text
training_server/server_ready_handoff.md
```

### 旧泛化数据计划

```text
legacy_tech_web_generalization_plan.md
```

当前 mixed 数据集设计由以下文件接管：

```text
project_docs/experiment_design.md
data_pipeline/configs/datasets/mixed_repo_tech_web_v2.yaml
data_pipeline/configs/datasets/tech_web_large_manifest.tsv
data_pipeline/scripts/build_mixed_repo_tech_web_v2.sh
```

## 使用规则

- 不从 archive 复制旧命令直接运行；
- 不把 archive 中的方法名重新加入当前实验矩阵；
- 需要恢复旧思路时，先与当前代码和配置逐项核对；
- 新的过时文档应移动到这里，并同步更新本 README。
