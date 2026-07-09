#!/usr/bin/env bash
set -euo pipefail

DOCUMENTS=${1:?Usage: bash baseline_methods/scripts/run_datasculpt_original.sh DOCUMENTS EDGES OUTPUT_DIR [DATASCULPT_ROOT] [MAX_TOKENS]}
EDGES=${2:?Usage: bash baseline_methods/scripts/run_datasculpt_original.sh DOCUMENTS EDGES OUTPUT_DIR [DATASCULPT_ROOT] [MAX_TOKENS]}
OUTPUT_DIR=${3:?Usage: bash baseline_methods/scripts/run_datasculpt_original.sh DOCUMENTS EDGES OUTPUT_DIR [DATASCULPT_ROOT] [MAX_TOKENS]}
DATASCULPT_ROOT=${4:-baseline_methods/DataSculpt}
MAX_TOKENS=${5:-8192}

if [[ "${DATASCULPT_ROOT}" =~ ^[0-9]+$ ]]; then
  MAX_TOKENS="${DATASCULPT_ROOT}"
  DATASCULPT_ROOT="baseline_methods/DataSculpt"
fi

if [ ! -f "${DATASCULPT_ROOT}/src/run_datasculpt_pipeline.sh" ]; then
  echo "DataSculpt pipeline not found at: ${DATASCULPT_ROOT}" >&2
  echo "Expected: ${DATASCULPT_ROOT}/src/run_datasculpt_pipeline.sh" >&2
  exit 1
fi

PROJECT_ROOT=$(pwd)
abs_path() {
  case "$1" in
    /*) printf "%s\n" "$1" ;;
    *) printf "%s/%s\n" "${PROJECT_ROOT}" "$1" ;;
  esac
}

TOKENIZER=${TOKENIZER:-simple}
TOKENIZER_LOCAL_FILES_ONLY=${TOKENIZER_LOCAL_FILES_ONLY:-0}
DELTA=${DELTA:-0.5}
EPSILON=${EPSILON:-0.5}
ITER_T=${ITER_T:-2}
SHARD_SIZE=${SHARD_SIZE:-5000}
DATASCULPT_BACKEND=${DATASCULPT_BACKEND:-local}
DATASCULPT_GROUP_BY=${DATASCULPT_GROUP_BY:-group}
DATASCULPT_CANDIDATE_POOL_SIZE=${DATASCULPT_CANDIDATE_POOL_SIZE:-96}
DATASCULPT_SEED=${DATASCULPT_SEED:-42}

INPUT_DIR="${OUTPUT_DIR}/datasculpt_input"
WORK_DIR="${OUTPUT_DIR}/datasculpt_work"
PACKED_OUTPUT="${OUTPUT_DIR}/datasculpt_original_${MAX_TOKENS}.jsonl"
SUMMARY_OUTPUT="${OUTPUT_DIR}/datasculpt_original_summary.csv"
INPUT_DIR_ABS=$(abs_path "${INPUT_DIR}")
WORK_DIR_ABS=$(abs_path "${WORK_DIR}")
DATASCULPT_SRC_ABS="$(abs_path "${DATASCULPT_ROOT}")/src"

EXPORT_CMD=(
  python baseline_methods/scripts/export_datasculpt_input.py
  --documents "${DOCUMENTS}"
  --output-folder "${INPUT_DIR}"
  --shard-size "${SHARD_SIZE}"
  --tokenizer "${TOKENIZER}"
)
if [ "${TOKENIZER_LOCAL_FILES_ONLY}" = "1" ]; then
  EXPORT_CMD+=(--tokenizer-local-files-only)
fi
"${EXPORT_CMD[@]}"

case "${DATASCULPT_BACKEND}" in
  local)
    LOCAL_CMD=(
      python baseline_methods/scripts/run_datasculpt_local.py
      --input-folder "${INPUT_DIR}"
      --output-folder "${WORK_DIR}/output/data_sculpt"
      --max-tokens "${MAX_TOKENS}"
      --tokenizer "${TOKENIZER}"
      --seed "${DATASCULPT_SEED}"
      --candidate-pool-size "${DATASCULPT_CANDIDATE_POOL_SIZE}"
      --group-by "${DATASCULPT_GROUP_BY}"
    )
    if [ "${TOKENIZER_LOCAL_FILES_ONLY}" = "1" ]; then
      LOCAL_CMD+=(--tokenizer-local-files-only)
    fi
    "${LOCAL_CMD[@]}"
    ;;
  upstream)
    (
      cd "${DATASCULPT_SRC_ABS}"
      PYTHON_BIN="${PYTHON_BIN:-python}" \
        bash ./run_datasculpt_pipeline.sh \
        "${MAX_TOKENS}" \
        "${DELTA}" \
        "${EPSILON}" \
        "${ITER_T}" \
        "${INPUT_DIR_ABS}" \
        "${WORK_DIR_ABS}"
    )
    ;;
  *)
    echo "Unknown DATASCULPT_BACKEND='${DATASCULPT_BACKEND}'. Use 'local' or 'upstream'." >&2
    exit 1
    ;;
esac

IMPORT_CMD=(
  python baseline_methods/scripts/import_datasculpt_output.py
  --datasculpt-output-folder "${WORK_DIR}/output/data_sculpt"
  --documents "${DOCUMENTS}"
  --output "${PACKED_OUTPUT}"
  --max-tokens "${MAX_TOKENS}"
  --tokenizer "${TOKENIZER}"
  --edges "${EDGES}"
  --summary "${SUMMARY_OUTPUT}"
)
if [ "${TOKENIZER_LOCAL_FILES_ONLY}" = "1" ]; then
  IMPORT_CMD+=(--tokenizer-local-files-only)
fi
"${IMPORT_CMD[@]}"

echo "DataSculpt original baseline complete:"
echo "  packed:  ${PACKED_OUTPUT}"
echo "  summary: ${SUMMARY_OUTPUT}"
