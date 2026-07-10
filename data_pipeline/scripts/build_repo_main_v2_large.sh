#!/usr/bin/env bash
set -euo pipefail

REPO_SET=${1:-data_pipeline/configs/datasets/python200_repos.tsv}
OUTPUT_DIR=${2:-data_pipeline/processed/repo_main_v2_large}
LOCAL_MANIFEST=${LOCAL_MANIFEST:-data_pipeline/raw/python200_repos_local_manifest.txt}
REPO_DIR=${REPO_DIR:-artifacts/local/raw_repos/repos}
DEPTH=${DEPTH:-1}
MAX_DOCS_PER_REPO=${MAX_DOCS_PER_REPO:-500}

python data_pipeline/scripts/validate_repo_manifest.py \
  --input "${REPO_SET}"

python data_pipeline/scripts/clone_repo_manifest.py \
  --input "${REPO_SET}" \
  --repo-dir "${REPO_DIR}" \
  --output-manifest "${LOCAL_MANIFEST}" \
  --depth "${DEPTH}"

MAX_DOCS_PER_REPO="${MAX_DOCS_PER_REPO}" \
bash training_server/scripts/build_dataset_pipeline.sh \
  "${LOCAL_MANIFEST}" \
  "${OUTPUT_DIR}"

python data_pipeline/scripts/write_dataset_card.py \
  --documents "${OUTPUT_DIR}/documents.jsonl" \
  --edges "${OUTPUT_DIR}/dependency_edges.jsonl" \
  --split-dir "${OUTPUT_DIR}/splits" \
  --name repo_main_v2_large \
  --source-manifest "${REPO_SET}" \
  --output "${OUTPUT_DIR}/DATASET_CARD.md"

python data_pipeline/scripts/report_dataset_quality.py \
  --documents "${OUTPUT_DIR}/documents.jsonl" \
  --edges "${OUTPUT_DIR}/dependency_edges.jsonl" \
  --split-dir "${OUTPUT_DIR}/splits" \
  --output "${OUTPUT_DIR}/DATASET_QUALITY.md"

echo "repo_main_v2_large complete: ${OUTPUT_DIR}"
