#!/usr/bin/env bash
set -euo pipefail

REPO_SET=${1:-data_pipeline/configs/datasets/python50_repos.tsv}
OUTPUT_DIR=${2:-data_pipeline/processed/python50}
MAX_TOKENS=${3:-8192}
TOKENIZER=${4:-simple}
METHODS=${5:-random,bm25,semantic,datasculpt_lite,dependency_aware_hard_then_token_fit,dependency_aware_hard_then_weak_then_token_fit,dependency_aware_hard_only,dependency_aware_hard_gate_soft_fill}

RAW_REPO_DIR=${RAW_REPO_DIR:-artifacts/local/raw_repos/repos}
MAX_DOCS_PER_REPO=${MAX_DOCS_PER_REPO:-300}
MANIFEST_STEM=$(basename "${REPO_SET%.*}")
LOCAL_MANIFEST=${LOCAL_MANIFEST:-data_pipeline/raw/${MANIFEST_STEM}_local_manifest.txt}
PACK_SPLITS=${PACK_SPLITS:-train}

python data_pipeline/scripts/clone_repo_manifest.py \
  --input "${REPO_SET}" \
  --repo-dir "${RAW_REPO_DIR}" \
  --output-manifest "${LOCAL_MANIFEST}"

MAX_DOCS_PER_REPO="${MAX_DOCS_PER_REPO}" \
  bash training_server/scripts/build_dataset_pipeline.sh "${LOCAL_MANIFEST}" "${OUTPUT_DIR}"

for SPLIT in ${PACK_SPLITS}; do
  PACKED_DIR="${OUTPUT_DIR}/packed/${SPLIT}_${MAX_TOKENS}"
  python packing_strategies/scripts/run_packing_matrix.py \
    --input "${OUTPUT_DIR}/splits/${SPLIT}_docs.jsonl" \
    --output-dir "${PACKED_DIR}" \
    --methods "${METHODS}" \
    --max-tokens "${MAX_TOKENS}" \
    --tokenizer "${TOKENIZER}" \
    --edges "${OUTPUT_DIR}/splits/${SPLIT}_edges.jsonl" \
    --summary "${PACKED_DIR}/summary.csv"
done

echo "Packing-only experiment complete: ${OUTPUT_DIR}/packed"
