# Scripts

Scripts are workflow entry points. They should orchestrate reusable code in
`implementation/src/dapacking/` and keep command-line behavior stable.

## Top-Level CLIs

```text
run_packing.py          Run one packing method.
run_packing_matrix.py   Run several packing methods and write summary.csv.
summarize_packing.py    Summarize existing packed JSONL files.
```

## Workflow Directories

```text
data/                   Corpus, dependency edge, split, and dataset
                        card builders.
analysis/               Packing fairness and cap-sensitivity summaries.
baselines/              External baseline adapters, especially DataSculpt.
evaluation/             Dependency validation and context-gain scoring.
server/                 Server-facing pipeline and QLoRA launch scripts.
training/               Model training entry points.
```

## Current Main Server Path

Build hard/soft dependency edges for an existing repo dataset:

```bash
python dependency_graph/scripts/build_dependency_edges.py \
  --input data_pipeline/processed/repo_main_v1/documents.jsonl \
  --output data_pipeline/processed/repo_main_v1/hard_edges.jsonl

python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents data_pipeline/processed/repo_main_v1/documents.jsonl \
  --output data_pipeline/processed/repo_main_v1/soft_edges.jsonl

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges data_pipeline/processed/repo_main_v1/hard_edges.jsonl \
  --soft-edges data_pipeline/processed/repo_main_v1/soft_edges.jsonl \
  --output data_pipeline/processed/repo_main_v1/hard_soft_edges.jsonl
```

Build mixed repo + tech/web data:

```bash
FETCH_URLS=1 bash data_pipeline/scripts/build_mixed_hard_soft_dataset_pipeline.sh \
  data_pipeline/processed/repo_main_v1/documents.jsonl \
  data_pipeline/configs/datasets/tech_web_seed_manifest.tsv \
  data_pipeline/processed/mixed_repo_tech_web_v1 \
  mixed_repo_tech_web_v1
```

```bash
MAX_DOCS_PER_REPO=300 \
bash training_server/scripts/build_dataset_pipeline.sh \
  data_pipeline/raw/python50_repos_local_manifest.txt \
  data_pipeline/processed/repo_main_v1

PACK_SPLITS="train validation" \
bash training_server/scripts/run_high_precision_freeze.sh \
  data_pipeline/processed/repo_main_v1 \
  8192 \
  Qwen/Qwen2.5-Coder-7B

MODEL=Qwen/Qwen2.5-Coder-7B \
TRAIN_FILE=data_pipeline/processed/repo_main_v1/packed/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
VALIDATION_FILE=data_pipeline/processed/repo_main_v1/packed/validation_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl \
OUTPUT_DIR=artifacts/server/outputs/training/qwen7b_8k_hard_soft_smoke \
MAX_STEPS=100 \
bash training_server/scripts/run_7b_8k_qlora.sh
```

## Boundary

If a script grows complex, move the reusable logic into `implementation/src/dapacking/` and
leave the script as a thin CLI wrapper.
