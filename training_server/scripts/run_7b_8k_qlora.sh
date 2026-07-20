#!/usr/bin/env bash
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-Coder-7B}
TOKENIZER=${TOKENIZER:-${MODEL}}
TRAIN_FILE=${TRAIN_FILE:-}
VALIDATION_FILE=${VALIDATION_FILE:-}
OUTPUT_DIR=${OUTPUT_DIR:-}
RUN_NAME=${RUN_NAME:-}

NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-29500}
MAX_SEQ_LENGTH=${MAX_SEQ_LENGTH:-8192}
TARGET_ACTIVE_TOKENS=${TARGET_ACTIVE_TOKENS:-100000000}
MAX_STEPS=${MAX_STEPS:-}
MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-}
MAX_VALIDATION_SAMPLES=${MAX_VALIDATION_SAMPLES:-}
TOKENIZATION_BATCH_SIZE=${TOKENIZATION_BATCH_SIZE:-64}
ACTIVE_TOKEN_TOLERANCE=${ACTIVE_TOKEN_TOLERANCE:-0.005}
LEARNING_RATE=${LEARNING_RATE:-0.0002}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-linear}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-4}
LOGGING_STEPS=${LOGGING_STEPS:-10}
EVAL_STEPS=${EVAL_STEPS:-50}
SAVE_STEPS=${SAVE_STEPS:-100}
SEED=${SEED:-42}
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
TARGET_MODULES=${TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}
REPORT_TO=${REPORT_TO:-none}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}

if [[ -z "${TRAIN_FILE}" ]]; then
  echo "TRAIN_FILE is required, for example TRAIN_FILE=packing_strategies/outputs/repo_main/train_8192_hard_soft/dependency_aware_hard_gate_soft_fill_8192.jsonl" >&2
  exit 2
fi

if [[ ! -f "${TRAIN_FILE}" ]]; then
  echo "TRAIN_FILE does not exist: ${TRAIN_FILE}" >&2
  exit 2
fi

if [[ -z "${VALIDATION_FILE}" ]]; then
  echo "VALIDATION_FILE is required for a formal run" >&2
  exit 2
fi

if [[ ! -f "${VALIDATION_FILE}" ]]; then
  echo "VALIDATION_FILE does not exist: ${VALIDATION_FILE}" >&2
  exit 2
fi

if [[ -z "${OUTPUT_DIR}" ]]; then
  echo "OUTPUT_DIR is required to prevent different methods from overwriting each other" >&2
  exit 2
fi

if [[ -z "${RUN_NAME}" ]]; then
  echo "RUN_NAME is required for a formal run" >&2
  exit 2
fi

if [[ -d "${OUTPUT_DIR}" ]] && [[ -n "$(find "${OUTPUT_DIR}" -mindepth 1 -print -quit)" ]]; then
  echo "OUTPUT_DIR is not empty: ${OUTPUT_DIR}" >&2
  echo "Use a new run directory so checkpoints and budget reports are not overwritten." >&2
  exit 2
fi

if [[ -n "${MAX_STEPS}" ]]; then
  BUDGET_ARGS=(--max-steps "${MAX_STEPS}")
else
  BUDGET_ARGS=(--target-active-tokens "${TARGET_ACTIVE_TOKENS}")
fi

TRAIN_LIMIT_ARGS=()
if [[ -n "${MAX_TRAIN_SAMPLES}" ]]; then
  TRAIN_LIMIT_ARGS=(--max-train-samples "${MAX_TRAIN_SAMPLES}")
fi

VALIDATION_LIMIT_ARGS=()
if [[ -n "${MAX_VALIDATION_SAMPLES}" ]]; then
  VALIDATION_LIMIT_ARGS=(--max-validation-samples "${MAX_VALIDATION_SAMPLES}")
fi

LOCAL_FILES_ARGS=()
if [[ "${LOCAL_FILES_ONLY:-0}" == "1" ]]; then
  LOCAL_FILES_ARGS=(--local-files-only)
fi

TRUST_REMOTE_ARGS=()
if [[ "${TRUST_REMOTE_CODE:-0}" == "1" ]]; then
  TRUST_REMOTE_ARGS=(--trust-remote-code)
fi

BF16_ARGS=()
if [[ "${BF16:-1}" == "1" ]]; then
  BF16_ARGS=(--bf16)
fi

LOAD_4BIT_ARGS=()
if [[ "${LOAD_IN_4BIT:-1}" == "1" ]]; then
  LOAD_4BIT_ARGS=(--load-in-4bit)
fi

GRADIENT_CHECKPOINTING_ARGS=()
if [[ "${GRADIENT_CHECKPOINTING:-1}" == "1" ]]; then
  GRADIENT_CHECKPOINTING_ARGS=(--gradient-checkpointing)
fi

torchrun \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  training_server/scripts/train_causal_lm_qlora.py \
  --model "${MODEL}" \
  --tokenizer "${TOKENIZER}" \
  --train-file "${TRAIN_FILE}" \
  --validation-file "${VALIDATION_FILE}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-name "${RUN_NAME}" \
  --max-seq-length "${MAX_SEQ_LENGTH}" \
  "${BUDGET_ARGS[@]}" \
  "${TRAIN_LIMIT_ARGS[@]}" \
  "${VALIDATION_LIMIT_ARGS[@]}" \
  --tokenization-batch-size "${TOKENIZATION_BATCH_SIZE}" \
  --active-token-tolerance "${ACTIVE_TOKEN_TOLERANCE}" \
  --learning-rate "${LEARNING_RATE}" \
  --lr-scheduler-type "${LR_SCHEDULER_TYPE}" \
  --per-device-train-batch-size "${MICRO_BATCH_SIZE}" \
  --per-device-eval-batch-size "${EVAL_BATCH_SIZE}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --logging-steps "${LOGGING_STEPS}" \
  --eval-steps "${EVAL_STEPS}" \
  --save-steps "${SAVE_STEPS}" \
  --seed "${SEED}" \
  --lora-r "${LORA_R}" \
  --lora-alpha "${LORA_ALPHA}" \
  --lora-dropout "${LORA_DROPOUT}" \
  --target-modules "${TARGET_MODULES}" \
  --report-to "${REPORT_TO}" \
  "${BF16_ARGS[@]}" \
  "${LOAD_4BIT_ARGS[@]}" \
  "${GRADIENT_CHECKPOINTING_ARGS[@]}" \
  "${LOCAL_FILES_ARGS[@]}" \
  "${TRUST_REMOTE_ARGS[@]}"
