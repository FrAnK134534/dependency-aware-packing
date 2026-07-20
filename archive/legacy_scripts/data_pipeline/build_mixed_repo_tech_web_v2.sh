#!/usr/bin/env bash
set -euo pipefail

REPO_DOCUMENTS=${1:-data_pipeline/processed/repo_main_v2_large/documents.jsonl}
EXTERNAL_MANIFEST=${2:-data_pipeline/configs/datasets/tech_web_large_manifest.tsv}
OUTPUT_DIR=${3:-data_pipeline/processed/mixed_repo_tech_web_v2}
FETCH_URLS=${FETCH_URLS:-1}
FOLLOW_SAME_DOMAIN_ONCE=${FOLLOW_SAME_DOMAIN_ONCE:-0}
GROUP_KEY=${GROUP_KEY:-collection}

python data_pipeline/scripts/validate_external_manifest.py \
  --input "${EXTERNAL_MANIFEST}"

FETCH_URLS="${FETCH_URLS}" \
FOLLOW_SAME_DOMAIN_ONCE="${FOLLOW_SAME_DOMAIN_ONCE}" \
GROUP_KEY="${GROUP_KEY}" \
bash data_pipeline/scripts/build_mixed_hard_soft_dataset_pipeline.sh \
  "${REPO_DOCUMENTS}" \
  "${EXTERNAL_MANIFEST}" \
  "${OUTPUT_DIR}" \
  mixed_repo_tech_web_v2

python data_pipeline/scripts/report_dataset_quality.py \
  --documents "${OUTPUT_DIR}/documents.jsonl" \
  --edges "${OUTPUT_DIR}/hard_soft_edges.jsonl" \
  --split-dir "${OUTPUT_DIR}/splits" \
  --output "${OUTPUT_DIR}/DATASET_QUALITY.md"

echo "mixed_repo_tech_web_v2 complete: ${OUTPUT_DIR}"
