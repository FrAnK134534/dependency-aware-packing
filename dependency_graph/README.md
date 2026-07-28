# Dependency Graph

This module turns `Document JSONL` into hard, soft, and merged dependency edges.

## Active Inputs

```text
dataset_preparation/datasets/<dataset>/splits/train_docs.jsonl
dataset_preparation/datasets/<dataset>/splits/validation_docs.jsonl
dependency_graph/configs/relations/soft_rule_default.yaml
```

## Active Outputs

```text
generated_graphs/<dataset>/splits/train_hard_edges.jsonl
generated_graphs/<dataset>/splits/train_soft_edges.jsonl
generated_graphs/<dataset>/splits/train_edges.jsonl
```

`train_edges.jsonl` is the merged hard-soft graph consumed by packing. The
validation and test splits use the same naming pattern.

## Active Scripts

```text
scripts/build_dependency_edges.py       build explicit hard dependency edges
scripts/build_soft_dependency_edges.py  build rule-based soft dependency edges
scripts/merge_dependency_edges.py       merge hard and soft evidence
scripts/report_graph_quality.py         summarize relation and graph quality
```

High-precision filtering and mixed-edge helpers are archived under
`archive/legacy_scripts/`.

The pre-split full graph and its old quality report are archived under
`archive/generated_artifacts/legacy_dependency_graph/`. They are not inputs to
the active split-first workflow.

## Example

```bash
python dependency_graph/scripts/build_dependency_edges.py \
  --input tests/fixtures/dataset_preparation/code_documents.jsonl \
  --output dependency_graph/generated_graphs/example/hard_edges.jsonl \
  --workers 1

python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents tests/fixtures/dataset_preparation/code_documents.jsonl \
  --output dependency_graph/generated_graphs/example/soft_edges.jsonl \
  --workers 1

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges dependency_graph/generated_graphs/example/hard_edges.jsonl \
  --soft-edges dependency_graph/generated_graphs/example/soft_edges.jsonl \
  --output dependency_graph/generated_graphs/example/edges.jsonl
```

Hard and soft builders show one progress unit per completed repository or
collection group. With multiple workers, the bar advances as workers finish
while edge output remains deterministic. Add `--no-progress` when clean batch
logs are preferred.

Next module: `packing_strategies/`.
