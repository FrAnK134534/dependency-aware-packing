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

## Active Scripts

```text
scripts/run_packing_matrix.py
scripts/build_motif_order_ablations.py
scripts/run_full_target_motif_order_controls.sh
```

The Stage-C target-motif wrapper first creates the full-corpus base windows,
then derives correct/random/reverse variants with identical document sets and
identical truncated document contents. Each candidate is independently checked
for document coverage, uniqueness, declared-token consistency, and real
tokenizer overflow before the completion marker is written.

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
  --method-workers 4 \
  --intra-method-workers 16 \
  --max-tokens 512 \
  --summary packing_strategies/outputs/example/summary.csv
```

Progress bars are enabled by default. When ordinary methods run concurrently,
each method keeps a separate terminal row and changes its stage label while it
reads documents, prepares tokens, builds an index where applicable, packs,
writes, and summarizes windows. DataSculpt reports its preparation, embedding,
clustering, allocation, and output stages. Use `--no-progress` to disable all
bars, including the DataSculpt subprocess.

`--method-workers` controls how many methods run concurrently.
`--intra-method-workers` controls each ordinary method internally and accepts
`1` through `16`. Document truncation/counting uses order-preserving threads;
BM25 and TF-IDF semantic packing additionally distribute independent
repositories across worker processes, then deterministically merge the
windows. `random` and `same_repo` keep their global ordering logic serial but
share the same threaded document-preparation path. Parallel and serial runs
therefore produce identical JSONL for the same input, tokenizer, and seed.

Next module: `training_server/`.
