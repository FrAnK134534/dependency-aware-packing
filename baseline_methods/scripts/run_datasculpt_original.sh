#!/usr/bin/env bash
set -euo pipefail

STARTED_EPOCH=$(date +%s)

finish_run() {
  status=$?
  elapsed=$(($(date +%s) - STARTED_EPOCH))
  if [[ ${status} -eq 0 ]]; then
    echo "[DONE] stage=datasculpt_original elapsed_seconds=${elapsed} output_dir=${OUTPUT_DIR:-unknown}"
  else
    echo "[ERROR] stage=datasculpt_original exit_code=${status} elapsed_seconds=${elapsed} output_dir=${OUTPUT_DIR:-unknown}" >&2
  fi
}
trap finish_run EXIT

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
DATASCULPT_DENSITY_SHARD_SIZE=${DATASCULPT_DENSITY_SHARD_SIZE:-5000}
DATASCULPT_CLUSTER_DELTA=${DATASCULPT_CLUSTER_DELTA:-0.5}
DATASCULPT_CLUSTER_ITERATIONS=${DATASCULPT_CLUSTER_ITERATIONS:-5}
DATASCULPT_CLUSTER_EPSILON=${DATASCULPT_CLUSTER_EPSILON:-0.5}
DATASCULPT_SEARCH_BACKEND=${DATASCULPT_SEARCH_BACKEND:-faiss_hnsw}
DATASCULPT_HNSW_M=${DATASCULPT_HNSW_M:-32}
DATASCULPT_HNSW_EF_CONSTRUCTION=${DATASCULPT_HNSW_EF_CONSTRUCTION:-40}
DATASCULPT_HNSW_EF_SEARCH=${DATASCULPT_HNSW_EF_SEARCH:-16}
DATASCULPT_HNSW_THREADS=${DATASCULPT_HNSW_THREADS:-1}
DATASCULPT_ALLOCATION_OBJECTIVE=${DATASCULPT_ALLOCATION_OBJECTIVE:-paper_additive}
DATASCULPT_ALLOCATION_ALPHA=${DATASCULPT_ALLOCATION_ALPHA:-1.0}
DATASCULPT_ALLOCATION_BETA=${DATASCULPT_ALLOCATION_BETA:-1.0}
DATASCULPT_ALLOCATION_LAMBDA=${DATASCULPT_ALLOCATION_LAMBDA:-1.0}
SHOW_PROGRESS=${SHOW_PROGRESS:-1}

if [[ ! -f "${DOCUMENTS}" ]]; then
  echo "[ERROR] DataSculpt Document JSONL does not exist: ${DOCUMENTS}" >&2
  exit 2
fi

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
  --density-shard-size "${DATASCULPT_DENSITY_SHARD_SIZE}"
  --cluster-delta "${DATASCULPT_CLUSTER_DELTA}"
  --cluster-iterations "${DATASCULPT_CLUSTER_ITERATIONS}"
  --cluster-epsilon "${DATASCULPT_CLUSTER_EPSILON}"
  --search-backend "${DATASCULPT_SEARCH_BACKEND}"
  --hnsw-m "${DATASCULPT_HNSW_M}"
  --hnsw-ef-construction "${DATASCULPT_HNSW_EF_CONSTRUCTION}"
  --hnsw-ef-search "${DATASCULPT_HNSW_EF_SEARCH}"
  --hnsw-threads "${DATASCULPT_HNSW_THREADS}"
  --allocation-objective "${DATASCULPT_ALLOCATION_OBJECTIVE}"
  --allocation-alpha "${DATASCULPT_ALLOCATION_ALPHA}"
  --allocation-beta "${DATASCULPT_ALLOCATION_BETA}"
  --allocation-lambda "${DATASCULPT_ALLOCATION_LAMBDA}"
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
else
  CMD+=(--require-controlled-training-eligible)
fi
if [[ "${SHOW_PROGRESS}" == "0" ]]; then
  CMD+=(--no-progress)
fi

echo "[START] stage=datasculpt_original documents=${DOCUMENTS} output=${PACKED_OUTPUT}"
echo "[STAGE] embedding_backend=${DATASCULPT_EMBEDDING_BACKEND} embedding_model=${DATASCULPT_EMBEDDING_MODEL} devices=${DATASCULPT_DEVICES}"
echo "[STAGE] search_backend=${DATASCULPT_SEARCH_BACKEND} hnsw_threads=${DATASCULPT_HNSW_THREADS}"
"${CMD[@]}"

echo "[DONE] packed=${PACKED_OUTPUT}"
echo "[DONE] summary=${SUMMARY_OUTPUT}"
echo "[DONE] report=${WORK_DIR}/run_report.json"
