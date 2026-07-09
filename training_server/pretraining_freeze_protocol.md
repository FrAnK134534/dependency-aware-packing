# Pre-Training Freeze Protocol

Use this protocol before launching formal 8-GPU LoRA/QLoRA runs.

## 1. Freeze Dataset

Build the main repository dataset:

```bash
MAX_DOCS_PER_REPO=300 \
  bash training_server/scripts/build_dataset_pipeline.sh \
  data_pipeline/raw/python50_local_manifest.txt \
  data_pipeline/processed/repo_main_v1
```

For mixed generalization data, first build external documents and then merge:

```bash
python data_pipeline/scripts/build_external_corpus.py \
  --manifest data_pipeline/configs/datasets/external_manifest.example.tsv \
  --output data_pipeline/processed/mixed_generalization_v1/external_documents.jsonl

python data_pipeline/scripts/build_mixed_corpus.py \
  --input data_pipeline/processed/repo_main_v1/documents.jsonl \
  --input data_pipeline/processed/mixed_generalization_v1/external_documents.jsonl \
  --output data_pipeline/processed/mixed_generalization_v1/documents.jsonl
```

For a standalone technical-doc/web generalization set:

```bash
FETCH_URLS=1 \
  bash data_pipeline/scripts/build_external_dataset_pipeline.sh \
  data_pipeline/configs/datasets/tech_web_seed_manifest.tsv \
  data_pipeline/processed/tech_web_generalization_v1 \
  tech-web-generalization-v1
```

The external pipeline defaults to `GROUP_KEY=document_id`, so sections from the
same web page or document do not leak across splits.

Write a dataset card:

```bash
python data_pipeline/scripts/write_dataset_card.py \
  --documents data_pipeline/processed/repo_main_v1/documents.jsonl \
  --edges data_pipeline/processed/repo_main_v1/dependency_edges.jsonl \
  --split-dir data_pipeline/processed/repo_main_v1/splits \
  --name repo-main-v1 \
  --source-manifest data_pipeline/raw/python50_local_manifest.txt \
  --output data_pipeline/processed/repo_main_v1/DATASET_CARD.md
```

## 2. Freeze High-Precision Dependency Edges

Filter the split-specific edge files used by the main dependency-aware setting:

```bash
python dependency_graph/scripts/filter_dependency_edges.py \
  --input data_pipeline/processed/repo_main_v1/splits/train_edges.jsonl \
  --relation-config dependency_graph/configs/relations/main_high_precision.yaml \
  --output data_pipeline/processed/repo_main_v1/splits/train_edges_high_precision.jsonl

python dependency_graph/scripts/filter_dependency_edges.py \
  --input data_pipeline/processed/repo_main_v1/splits/validation_edges.jsonl \
  --relation-config dependency_graph/configs/relations/main_high_precision.yaml \
  --output data_pipeline/processed/repo_main_v1/splits/validation_edges_high_precision.jsonl
```

## 3. Build Context-Gain Validation

Build positive dependency records from the filtered edge file:

```bash
python evaluation/scripts/build_dependency_validation.py \
  --documents data_pipeline/processed/repo_main_v1/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v1/splits/validation_edges_high_precision.jsonl \
  --output data_pipeline/processed/repo_main_v1/dependency_validation.jsonl
```

Build anti-bias controls:

```bash
python evaluation/scripts/build_context_gain_controls.py \
  --documents data_pipeline/processed/repo_main_v1/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v1/splits/validation_edges_high_precision.jsonl \
  --output data_pipeline/processed/repo_main_v1/context_gain_controls.jsonl
```

## 4. Run Packing Matrix

Use the target tokenizer before training:

```bash
bash training_server/scripts/run_packing_only_experiment.sh \
  data_pipeline/configs/datasets/python50_repos.tsv \
  data_pipeline/processed/repo_main_v1 \
  8192 \
  Qwen/Qwen2.5-Coder-7B
```

Before the target-tokenizer run, use a fast local pass to verify the
high-precision method and order ablations:

```bash
python packing_strategies/scripts/run_packing_matrix.py \
  --input data_pipeline/processed/repo_main_v1/splits/validation_docs.jsonl \
  --edges data_pipeline/processed/repo_main_v1/splits/validation_edges_high_precision.jsonl \
  --relation-config dependency_graph/configs/relations/main_high_precision.yaml \
  --output-dir data_pipeline/processed/repo_main_v1/packed/validation_8192_high_precision \
  --methods dependency_aware_high_precision_hard_only,dependency_aware_high_precision_same_docs_random_order,dependency_aware_high_precision_same_docs_reverse_order,dependency_aware_hard_then_weak_then_token_fit,datasculpt_lite,bm25 \
  --max-tokens 8192 \
  --tokenizer simple \
  --summary data_pipeline/processed/repo_main_v1/packed/validation_8192_high_precision/summary.csv
```

To run the DataSculpt-compatible external baseline:

```bash
bash baseline_methods/scripts/run_datasculpt_original.sh \
  data_pipeline/processed/repo_main_v1/splits/train_docs.jsonl \
  data_pipeline/processed/repo_main_v1/splits/train_edges.jsonl \
  data_pipeline/processed/repo_main_v1/packed/train_8192_datasculpt_original \
  baseline_methods/DataSculpt \
  8192
```

With the default `DATASCULPT_BACKEND=local`, this baseline is reproducible in
this repository and should be used for pre-server matrix checks. Set
`DATASCULPT_BACKEND=upstream` only if the server has the original DataSculpt
environment, embedding model, Ray, and GPU resources. The local backend is
stronger than `datasculpt_lite` as a formal external-style pipeline baseline.

Check fairness gates:

```bash
python evaluation/scripts/check_packing_fairness.py \
  --summary data_pipeline/processed/repo_main_v1/packed/train_8192/summary.csv \
  --method dependency_aware_high_precision_hard_only \
  --output data_pipeline/processed/repo_main_v1/packed/train_8192/fairness_check.csv
```

## 5. Go / No-Go Criteria

Proceed to 8-GPU smoke run only if:

```text
unit tests pass
dataset card exists
dependency validation exists
context-gain controls exist
target-tokenizer packing summary exists
high-precision dependency-aware utilization is within 0.05 of strong baselines
high-precision dependency-aware weighted strong-edge coverage is higher than BM25/DataSculpt-original
if DataSculpt-original has not run yet, use DataSculpt-lite only as a temporary smoke substitute
same-docs random/reverse order ablations are generated for order-sensitivity checks
```

Proceed to formal training only after the 8-GPU smoke run succeeds.
