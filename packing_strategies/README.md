# Packing Strategies

This module turns split documents into fixed-length packed windows. Dependency
edges are required only by dependency-aware methods; docs-only baselines run
without them.

## Active Inputs

```text
dataset_preparation/datasets/<dataset>/splits/*_docs.jsonl        always required
dependency_graph/generated_graphs/<dataset>/splits/*_edges.jsonl dependency methods only
```

## Active Outputs

```text
outputs/<dataset>/<split>_<max_tokens>/<method>_<max_tokens>.jsonl
outputs/<dataset>/<split>_<max_tokens>/summary.csv
```

## Active Script

```text
scripts/run_packing_matrix.py
```

## Active Configs

```text
configs/experiment_matrix.yaml   dataset, graph, method, baseline, and metric matrix
```

`experiment_matrix.yaml` describes what should be compared. It is the main
experiment inventory. Commands are executed explicitly with
`run_packing_matrix.py`; the YAML file does not launch experiments by itself.

The superseded `pretraining_freeze.yaml` was not read by any active script and
used old dataset names, so it is archived under
`archive/legacy_scripts/packing_strategies/`.

The old single-method `default.yaml` belonged to an archived runner and now
lives under `archive/legacy_scripts/packing_strategies/`.

Single-method and standalone summary wrappers are archived under
`archive/legacy_scripts/`.

## Example

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input tests/fixtures/dataset_preparation/code_documents.jsonl \
  --output-dir packing_strategies/outputs/example \
  --methods random,same_repo,bm25,semantic \
  --max-tokens 512 \
  --summary packing_strategies/outputs/example/summary.csv
```

Progress bars are enabled by default. The outer bar tracks completed methods,
ordinary packers report processed documents, and DataSculpt reports its
preparation, embedding, clustering, allocation, and output stages. Use
`--no-progress` to disable all bars, including the DataSculpt subprocess.

Next module: `training_server/`.
