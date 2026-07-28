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
# Formal main comparison budget. Override this one variable for a shorter run.
TARGET_ACTIVE_TOKENS=${TARGET_ACTIVE_TOKENS:-1000000000}
MAX_STEPS=${MAX_STEPS:-}
MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-}
MAX_VALIDATION_SAMPLES=${MAX_VALIDATION_SAMPLES:-}
TOKENIZATION_BATCH_SIZE=${TOKENIZATION_BATCH_SIZE:-64}
ACTIVE_TOKEN_TOLERANCE=${ACTIVE_TOKEN_TOLERANCE:-0.005}
LEARNING_RATE=${LEARNING_RATE:-0.0002}
LR_SCHEDULER_TYPE=${LR_SCHEDULER_TYPE:-linear}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-}
LOGGING_STEPS=${LOGGING_STEPS:-10}
EVAL_STEPS=${EVAL_STEPS:-1000}
SAVE_STEPS=${SAVE_STEPS:-1000}
WARMUP_RATIO=${WARMUP_RATIO:-0.03}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}
SEED=${SEED:-42}
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
LORA_DROPOUT=${LORA_DROPOUT:-0.05}
TARGET_MODULES=${TARGET_MODULES:-q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}
REPORT_TO=${REPORT_TO:-none}
LOG_FILE=${LOG_FILE:-}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTHONUNBUFFERED=1

case "${MAX_SEQ_LENGTH}" in
  8192)
    CONTEXT_LABEL=8k
    DEFAULT_GRADIENT_ACCUMULATION_STEPS=4
    ;;
  16384)
    CONTEXT_LABEL=16k
    DEFAULT_GRADIENT_ACCUMULATION_STEPS=2
    ;;
  *)
    echo "MAX_SEQ_LENGTH must be 8192 or 16384 for the active experiment, got ${MAX_SEQ_LENGTH}" >&2
    exit 2
    ;;
esac
if [[ -z "${GRADIENT_ACCUMULATION_STEPS}" ]]; then
  GRADIENT_ACCUMULATION_STEPS=${DEFAULT_GRADIENT_ACCUMULATION_STEPS}
fi

if [[ -z "${TRAIN_FILE}" ]]; then
  echo "TRAIN_FILE is required; use the packed JSONL matching MAX_SEQ_LENGTH" >&2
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

if [[ -d "${OUTPUT_DIR}" ]] \
  && [[ -n "$(find "${OUTPUT_DIR}" -mindepth 1 -print -quit)" ]] \
  && [[ -z "${RESUME_FROM_CHECKPOINT}" ]]; then
  echo "OUTPUT_DIR is not empty: ${OUTPUT_DIR}" >&2
  echo "Use a new run directory, or set RESUME_FROM_CHECKPOINT=auto to continue this run." >&2
  exit 2
fi

if [[ "${RESUME_FROM_CHECKPOINT}" == "auto" ]] && [[ ! -d "${OUTPUT_DIR}" ]]; then
  echo "RESUME_FROM_CHECKPOINT=auto requires an existing OUTPUT_DIR: ${OUTPUT_DIR}" >&2
  exit 2
fi

mkdir -p "${OUTPUT_DIR}"
if [[ -z "${LOG_FILE}" ]]; then
  LOG_FILE="${OUTPUT_DIR}/training.log"
fi
mkdir -p "$(dirname "${LOG_FILE}")"

RUN_STARTED_EPOCH=$(date +%s)
exec > >(tee -a "${LOG_FILE}") 2>&1

finish_run() {
  status=$?
  finished_epoch=$(date +%s)
  elapsed=$((finished_epoch - RUN_STARTED_EPOCH))
  if [[ ${status} -eq 0 ]]; then
    echo "[$(date --iso-8601=seconds 2>/dev/null || date)] [DONE] training launcher completed elapsed_seconds=${elapsed} output=${OUTPUT_DIR}"
  else
    echo "[$(date --iso-8601=seconds 2>/dev/null || date)] [ERROR] training launcher failed exit_code=${status} elapsed_seconds=${elapsed} log=${LOG_FILE}" >&2
  fi
}
trap finish_run EXIT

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

RESUME_ARGS=()
if [[ -n "${RESUME_FROM_CHECKPOINT}" ]]; then
  RESUME_ARGS=(--resume-from-checkpoint "${RESUME_FROM_CHECKPOINT}")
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

GLOBAL_BATCH_SIZE=$((NPROC_PER_NODE * MICRO_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
MAX_TOKENS_PER_UPDATE=$((GLOBAL_BATCH_SIZE * MAX_SEQ_LENGTH))
echo "============================================================"
echo "[$(date --iso-8601=seconds 2>/dev/null || date)] [START] QLoRA training"
echo "[RUN] host=$(hostname) pwd=$(pwd) git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "[RUN] model=${MODEL} tokenizer=${TOKENIZER}"
echo "[RUN] train_file=${TRAIN_FILE} records=$(wc -l < "${TRAIN_FILE}") bytes=$(wc -c < "${TRAIN_FILE}")"
echo "[RUN] validation_file=${VALIDATION_FILE} records=$(wc -l < "${VALIDATION_FILE}") bytes=$(wc -c < "${VALIDATION_FILE}")"
echo "[RUN] output_dir=${OUTPUT_DIR} run_name=${RUN_NAME} log_file=${LOG_FILE}"
echo "[RUN] resume_from_checkpoint=${RESUME_FROM_CHECKPOINT:-none}"
echo "[RUN] context=${CONTEXT_LABEL} GPUs=${NPROC_PER_NODE} max_seq_length=${MAX_SEQ_LENGTH} micro_batch=${MICRO_BATCH_SIZE} gradient_accumulation=${GRADIENT_ACCUMULATION_STEPS} global_sequences_per_step=${GLOBAL_BATCH_SIZE} max_tokens_per_update=${MAX_TOKENS_PER_UPDATE}"
echo "[RUN] target_active_tokens=${TARGET_ACTIVE_TOKENS} max_steps=${MAX_STEPS:-auto} seed=${SEED}"
echo "[RUN] learning_rate=${LEARNING_RATE} scheduler=${LR_SCHEDULER_TYPE} logging_steps=${LOGGING_STEPS} eval_steps=${EVAL_STEPS} save_steps=${SAVE_STEPS}"
echo "[RUN] bf16=${BF16:-1} load_in_4bit=${LOAD_IN_4BIT:-1} gradient_checkpointing=${GRADIENT_CHECKPOINTING:-1}"
python -c 'import sys; print("[ENV] python=" + sys.version.replace("\n", " "))' || true
python -c 'import torch; print(f"[ENV] torch={torch.__version__} cuda={torch.version.cuda} cuda_available={torch.cuda.is_available()} devices={torch.cuda.device_count()}")' || true
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ENV] GPU inventory:"
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
fi
echo "============================================================"

TRAIN_COMMAND=(torchrun \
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
  --warmup-ratio "${WARMUP_RATIO}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --seed "${SEED}" \
  --lora-r "${LORA_R}" \
  --lora-alpha "${LORA_ALPHA}" \
  --lora-dropout "${LORA_DROPOUT}" \
  --target-modules "${TARGET_MODULES}" \
  --report-to "${REPORT_TO}" \
  "${RESUME_ARGS[@]}" \
  "${BF16_ARGS[@]}" \
  "${LOAD_4BIT_ARGS[@]}" \
  "${GRADIENT_CHECKPOINTING_ARGS[@]}" \
  "${LOCAL_FILES_ARGS[@]}" \
  "${TRUST_REMOTE_ARGS[@]}")

printf '[RUN] command='
printf ' %q' "${TRAIN_COMMAND[@]}"
printf '\n'
"${TRAIN_COMMAND[@]}"
