#!/usr/bin/env bash
set -euo pipefail

REPO_DOCUMENTS=${1:?Usage: bash data_pipeline/scripts/build_mixed_hard_soft_dataset_pipeline.sh REPO_DOCUMENTS EXTERNAL_MANIFEST OUTPUT_DIR [DATASET_NAME]}
EXTERNAL_MANIFEST=${2:?Usage: bash data_pipeline/scripts/build_mixed_hard_soft_dataset_pipeline.sh REPO_DOCUMENTS EXTERNAL_MANIFEST OUTPUT_DIR [DATASET_NAME]}
OUTPUT_DIR=${3:?Usage: bash data_pipeline/scripts/build_mixed_hard_soft_dataset_pipeline.sh REPO_DOCUMENTS EXTERNAL_MANIFEST OUTPUT_DIR [DATASET_NAME]}
DATASET_NAME=${4:-mixed_repo_tech_web_v1}

FETCH_URLS=${FETCH_URLS:-0}
FOLLOW_SAME_DOMAIN_ONCE=${FOLLOW_SAME_DOMAIN_ONCE:-0}
MAX_FOLLOW_LINKS=${MAX_FOLLOW_LINKS:-10}
GROUP_KEY=${GROUP_KEY:-collection}

mkdir -p "${OUTPUT_DIR}"

EXTERNAL_ARGS=(
  --manifest "${EXTERNAL_MANIFEST}"
  --output "${OUTPUT_DIR}/external_documents.jsonl"
)

if [[ "${FETCH_URLS}" == "1" ]]; then
  EXTERNAL_ARGS+=(--fetch-urls)
fi
if [[ "${FOLLOW_SAME_DOMAIN_ONCE}" == "1" ]]; then
  EXTERNAL_ARGS+=(--follow-same-domain-once --max-follow-links "${MAX_FOLLOW_LINKS}")
fi

python data_pipeline/scripts/build_external_corpus.py "${EXTERNAL_ARGS[@]}"

python data_pipeline/scripts/build_mixed_corpus.py \
  --input "${REPO_DOCUMENTS}" \
  --input "${OUTPUT_DIR}/external_documents.jsonl" \
  --output "${OUTPUT_DIR}/documents.jsonl"

python dependency_graph/scripts/build_dependency_edges.py \
  --input "${OUTPUT_DIR}/documents.jsonl" \
  --output "${OUTPUT_DIR}/hard_edges.jsonl"

python dependency_graph/scripts/build_soft_dependency_edges.py \
  --documents "${OUTPUT_DIR}/documents.jsonl" \
  --output "${OUTPUT_DIR}/soft_edges.jsonl"

python dependency_graph/scripts/merge_dependency_edges.py \
  --hard-edges "${OUTPUT_DIR}/hard_edges.jsonl" \
  --soft-edges "${OUTPUT_DIR}/soft_edges.jsonl" \
  --output "${OUTPUT_DIR}/hard_soft_edges.jsonl"

python data_pipeline/scripts/split_by_repo.py \
  --documents "${OUTPUT_DIR}/documents.jsonl" \
  --edges "${OUTPUT_DIR}/hard_soft_edges.jsonl" \
  --output-dir "${OUTPUT_DIR}/splits" \
  --group-key "${GROUP_KEY}"

python data_pipeline/scripts/write_dataset_card.py \
  --documents "${OUTPUT_DIR}/documents.jsonl" \
  --edges "${OUTPUT_DIR}/hard_soft_edges.jsonl" \
  --split-dir "${OUTPUT_DIR}/splits" \
  --name "${DATASET_NAME}" \
  --source-manifest "${EXTERNAL_MANIFEST}" \
  --output "${OUTPUT_DIR}/DATASET_CARD.md"

echo "Mixed hard-soft dataset pipeline complete: ${OUTPUT_DIR}"
