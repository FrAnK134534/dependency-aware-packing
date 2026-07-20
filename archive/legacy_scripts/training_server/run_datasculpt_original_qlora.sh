#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR=${1:-data_pipeline/processed/repo_main_v2_large}
MAX_TOKENS=${2:-8192}

MODEL=${MODEL:-}
TOKENIZER=${TOKENIZER:-${MODEL}}
DATASCULPT_ROOT=${DATASCULPT_ROOT:-baseline_methods/DataSculpt}
DATASCULPT_BACKEND=${DATASCULPT_BACKEND:-local}
DATASCULPT_GROUP_BY=${DATASCULPT_GROUP_BY:-group}
TARGET_ACTIVE_TOKENS=${TARGET_ACTIVE_TOKENS:-100000000}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-16}
MAX_STEPS=${MAX_STEPS:-}
PACK_ONLY=${PACK_ONLY:-0}
SKIP_PACKING=${SKIP_PACKING:-0}

if [[ -z "${MODEL}" ]]; then
  echo "MODEL is required, for example MODEL=Qwen/Qwen2.5-Coder-7B" >&2
  exit 2
fi

if [[ "${DATASCULPT_BACKEND}" != "local" && "${DATASCULPT_BACKEND}" != "upstream" ]]; then
  echo "DATASCULPT_BACKEND must be 'local' or 'upstream'." >&2
  exit 2
fi

if [[ "${DATASCULPT_BACKEND}" == "local" ]]; then
  echo "backend=local: running the DataSculpt-compatible local implementation."
  echo "Use DATASCULPT_BACKEND=upstream only for a configured strict upstream pipeline."
else
  echo "backend=upstream: strict upstream dependencies, paths, and credentials must be configured."
fi

TRAIN_DOCS="${DATASET_DIR}/splits/train_docs.jsonl"
VALIDATION_DOCS="${DATASET_DIR}/splits/validation_docs.jsonl"
TRAIN_PACK_DIR="${DATASET_DIR}/packed/train_${MAX_TOKENS}_datasculpt_original_${DATASCULPT_BACKEND}"
VALIDATION_PACK_DIR="${DATASET_DIR}/packed/validation_${MAX_TOKENS}_datasculpt_original_${DATASCULPT_BACKEND}"
TRAIN_FILE="${TRAIN_PACK_DIR}/datasculpt_original_${MAX_TOKENS}.jsonl"
VALIDATION_FILE="${VALIDATION_PACK_DIR}/datasculpt_original_${MAX_TOKENS}.jsonl"
TRAIN_SUMMARY="${TRAIN_PACK_DIR}/datasculpt_original_summary.csv"

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing required file: $1" >&2
    exit 2
  fi
}

edge_file_for_split() {
  local split=$1
  local hard_soft="${DATASET_DIR}/splits/${split}_hard_soft_edges.jsonl"
  local hard="${DATASET_DIR}/splits/${split}_edges.jsonl"
  local empty="${DATASET_DIR}/splits/${split}_empty_edges.jsonl"

  if [[ -f "${hard_soft}" ]]; then
    printf '%s\n' "${hard_soft}"
    return
  fi
  if [[ -f "${hard}" ]]; then
    echo "Warning: ${hard_soft} is missing; summary will use hard edges only." >&2
    printf '%s\n' "${hard}"
    return
  fi

  echo "Warning: no edge file for ${split}; dependency metrics will be empty." >&2
  : > "${empty}"
  printf '%s\n' "${empty}"
}

require_file "${TRAIN_DOCS}"
require_file "${VALIDATION_DOCS}"

TRAIN_EDGES=$(edge_file_for_split train)
VALIDATION_EDGES=$(edge_file_for_split validation)

run_packing() {
  local documents=$1
  local edges=$2
  local output_dir=$3

  TOKENIZER="${TOKENIZER}" \
  TOKENIZER_LOCAL_FILES_ONLY="${TOKENIZER_LOCAL_FILES_ONLY:-${LOCAL_FILES_ONLY:-0}}" \
  DATASCULPT_BACKEND="${DATASCULPT_BACKEND}" \
  DATASCULPT_GROUP_BY="${DATASCULPT_GROUP_BY}" \
  DATASCULPT_CANDIDATE_POOL_SIZE="${DATASCULPT_CANDIDATE_POOL_SIZE:-96}" \
  DATASCULPT_SEED="${DATASCULPT_SEED:-42}" \
  DELTA="${DELTA:-0.5}" \
  EPSILON="${EPSILON:-0.5}" \
  ITER_T="${ITER_T:-2}" \
  SHARD_SIZE="${SHARD_SIZE:-5000}" \
  bash baseline_methods/scripts/run_datasculpt_original.sh \
    "${documents}" \
    "${edges}" \
    "${output_dir}" \
    "${DATASCULPT_ROOT}" \
    "${MAX_TOKENS}"
}

if [[ "${SKIP_PACKING}" != "1" ]]; then
  run_packing "${TRAIN_DOCS}" "${TRAIN_EDGES}" "${TRAIN_PACK_DIR}"
  run_packing "${VALIDATION_DOCS}" "${VALIDATION_EDGES}" "${VALIDATION_PACK_DIR}"
fi

require_file "${TRAIN_FILE}"
require_file "${VALIDATION_FILE}"
require_file "${TRAIN_SUMMARY}"

TRAIN_COUNT=$(wc -l < "${TRAIN_FILE}" | tr -d ' ')
VALIDATION_COUNT=$(wc -l < "${VALIDATION_FILE}" | tr -d ' ')
AVG_TOKENS=$(python -c "import csv; rows=list(csv.DictReader(open('${TRAIN_SUMMARY}', encoding='utf-8'))); print(next(float(r['avg_tokens']) for r in rows if r['method']=='datasculpt_original'))")

if [[ "${TRAIN_COUNT}" -le 0 || "${VALIDATION_COUNT}" -le 0 ]]; then
  echo "DataSculpt produced an empty train or validation file." >&2
  exit 2
fi

if [[ -z "${MAX_STEPS}" ]]; then
  MAX_STEPS=$(python -c "import math; avg=float('${AVG_TOKENS}'); denom=avg*int('${NPROC_PER_NODE}')*int('${MICRO_BATCH_SIZE}')*int('${GRADIENT_ACCUMULATION_STEPS}'); print(max(1, math.ceil(int('${TARGET_ACTIVE_TOKENS}')/denom)))")
fi

RUN_NAME=${RUN_NAME:-qwen7b_repo_main_v2_datasculpt_${DATASCULPT_BACKEND}_${TARGET_ACTIVE_TOKENS}tokens_seed42}
OUTPUT_DIR=${OUTPUT_DIR:-artifacts/server/outputs/training/${RUN_NAME}}

echo "documents.train=${TRAIN_DOCS}"
echo "documents.validation=${VALIDATION_DOCS}"
echo "edges.train=${TRAIN_EDGES}"
echo "edges.validation=${VALIDATION_EDGES}"
echo "packed.train=${TRAIN_FILE}"
echo "packed.validation=${VALIDATION_FILE}"
echo "windows.train=${TRAIN_COUNT}"
echo "windows.validation=${VALIDATION_COUNT}"
echo "avg_tokens=${AVG_TOKENS}"
echo "target_active_tokens=${TARGET_ACTIVE_TOKENS}"
echo "max_steps=${MAX_STEPS}"

if [[ "${PACK_ONLY}" == "1" ]]; then
  echo "PACK_ONLY=1; skipping QLoRA training."
  exit 0
fi

mkdir -p "${OUTPUT_DIR}"
git rev-parse HEAD > "${OUTPUT_DIR}/git_commit.txt"
sha256sum "${TRAIN_FILE}" "${VALIDATION_FILE}" > "${OUTPUT_DIR}/data_sha256.txt"

MODEL="${MODEL}" \
TOKENIZER="${TOKENIZER}" \
TRAIN_FILE="${TRAIN_FILE}" \
VALIDATION_FILE="${VALIDATION_FILE}" \
OUTPUT_DIR="${OUTPUT_DIR}" \
RUN_NAME="${RUN_NAME}" \
MAX_SEQ_LENGTH="${MAX_TOKENS}" \
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-${TRAIN_COUNT}}" \
MAX_VALIDATION_SAMPLES="${MAX_VALIDATION_SAMPLES:-${VALIDATION_COUNT}}" \
MAX_STEPS="${MAX_STEPS}" \
NPROC_PER_NODE="${NPROC_PER_NODE}" \
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE}" \
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS}" \
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-0}" \
bash training_server/scripts/run_7b_8k_qlora.sh

echo "DataSculpt packing and QLoRA training complete:"
echo "  adapter: ${OUTPUT_DIR}/final_adapter"
