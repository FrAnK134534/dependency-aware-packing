# Tests

Tests cover the reusable research logic under `implementation/src/dapacking/`.

## Main Coverage

```text
test_dependency.py          Relation detection rules.
test_edges.py               Dependency edge construction.
test_edge_filter.py         High-precision edge filtering/reweighting.
test_relation_config.py     Relation config loading.
test_soft_dependency.py     Rule-based soft dependency construction.
test_soft_edge_merge.py     Hard/soft edge merge behavior.
test_packers.py             Packing methods and order ablations.
test_method_names.py        Explicit method-name registry/config checks.
test_stats.py               Packing summary metrics.
test_dataset_card.py        Dataset-card rendering and leakage policy.
test_dataset_preparation_tools.py Repository source and path resolution.
test_repository_documents.py Repository-file filtering and role classification.
test_graph_quality.py       Dependency graph quality reporting.
test_pipeline_io_docs.py    Pipeline IO guide coverage.
test_validation.py          Dependency-sensitive validation records.
test_context_gain_summary.py Robust context-gain aggregation and controls.
test_model_loss.py          Common-test input and token-weighted loss aggregation.
test_code_tasks.py          Code-task construction, metrics, and summaries.
test_collectors.py          External document collectors.
test_datasculpt_baseline.py DataSculpt equations, segmentation, Algorithm 2 score,
and single-node/matrix entrypoint behavior.
test_tokenization.py        Simple/HF tokenizer policy.
```

## Standard Check

```bash
PYTHONPATH=implementation/src python -m pytest -q
python -m compileall -q implementation/src dataset_preparation dependency_graph packing_strategies baseline_methods training_server evaluation
git diff --check
```

Add or update tests whenever changing relation rules, edge filtering, packing
selection/order, tokenizer counting, or metrics.
