#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: bash baseline_methods/scripts/run_datasculpt_original.sh DOCUMENTS OUTPUT_DIR [MAX_TOKENS] [EDGES]" >&2
  exit 2
fi

DOCUMENTS=$1
OUTPUT_DIR=$2
MAX_TOKENS=${3:-8192}
EDGES=${4:-}

PYTHON_BIN=${PYTHON_BIN:-python3}
TOKENIZER=${TOKENIZER:-Qwen/Qwen2.5-Coder-7B}
TOKENIZER_LOCAL_FILES_ONLY=${TOKENIZER_LOCAL_FILES_ONLY:-0}
TOKENIZER_TRUST_REMOTE_CODE=${TOKENIZER_TRUST_REMOTE_CODE:-0}
SEED=${SEED:-42}

DATASCULPT_EMBEDDING_BACKEND=${DATASCULPT_EMBEDDING_BACKEND:-bge_m3}
DATASCULPT_ALLOW_TEST_BACKEND=${DATASCULPT_ALLOW_TEST_BACKEND:-0}
DATASCULPT_EMBEDDING_MODEL=${DATASCULPT_EMBEDDING_MODEL:-BAAI/bge-m3}
DATASCULPT_EMBEDDING_BATCH_SIZE=${DATASCULPT_EMBEDDING_BATCH_SIZE:-4}
DATASCULPT_EMBEDDING_MAX_LENGTH=${DATASCULPT_EMBEDDING_MAX_LENGTH:-8192}
DATASCULPT_DEVICES=${DATASCULPT_DEVICES:-auto}
DATASCULPT_CLUSTER_TARGET_DOCUMENTS=${DATASCULPT_CLUSTER_TARGET_DOCUMENTS:-256}
DATASCULPT_CLUSTER_ITERATIONS=${DATASCULPT_CLUSTER_ITERATIONS:-5}
DATASCULPT_CLUSTER_EPSILON=${DATASCULPT_CLUSTER_EPSILON:-0.01}

mkdir -p "${OUTPUT_DIR}"
PACKED_OUTPUT="${OUTPUT_DIR}/datasculpt_original_${MAX_TOKENS}.jsonl"
SUMMARY_OUTPUT="${OUTPUT_DIR}/datasculpt_original_summary.csv"
WORK_DIR="${OUTPUT_DIR}/datasculpt_work"

CMD=(
  "${PYTHON_BIN}" baseline_methods/scripts/build_datasculpt_windows.py
  --documents "${DOCUMENTS}"
  --output "${PACKED_OUTPUT}"
  --work-dir "${WORK_DIR}"
  --summary "${SUMMARY_OUTPUT}"
  --max-tokens "${MAX_TOKENS}"
  --seed "${SEED}"
  --tokenizer "${TOKENIZER}"
  --embedding-backend "${DATASCULPT_EMBEDDING_BACKEND}"
  --embedding-model "${DATASCULPT_EMBEDDING_MODEL}"
  --embedding-batch-size "${DATASCULPT_EMBEDDING_BATCH_SIZE}"
  --embedding-max-length "${DATASCULPT_EMBEDDING_MAX_LENGTH}"
  --devices "${DATASCULPT_DEVICES}"
  --cluster-target-documents "${DATASCULPT_CLUSTER_TARGET_DOCUMENTS}"
  --cluster-iterations "${DATASCULPT_CLUSTER_ITERATIONS}"
  --cluster-epsilon "${DATASCULPT_CLUSTER_EPSILON}"
)

if [[ -n "${EDGES}" ]]; then
  CMD+=(--edges "${EDGES}")
fi
if [[ "${TOKENIZER_LOCAL_FILES_ONLY}" == "1" ]]; then
  CMD+=(--tokenizer-local-files-only)
fi
if [[ "${TOKENIZER_TRUST_REMOTE_CODE}" == "1" ]]; then
  CMD+=(--tokenizer-trust-remote-code)
fi
if [[ "${DATASCULPT_ALLOW_TEST_BACKEND}" == "1" ]]; then
  CMD+=(--allow-test-embedding-backend)
fi

"${CMD[@]}"

echo "DataSculpt windows ready:"
echo "  packed:  ${PACKED_OUTPUT}"
echo "  summary: ${SUMMARY_OUTPUT}"
echo "  report:  ${WORK_DIR}/run_report.json"
