#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jingqi/temp/dependency-aware-packing
CORE_QUEUE_PID=${CORE_QUEUE_PID:?set CORE_QUEUE_PID to the Stage-C core evaluation queue PID}
REPOQA_TASK_PID=${REPOQA_TASK_PID:?set REPOQA_TASK_PID to the RepoQA task builder PID}
CORE_DONE=evaluation/outputs/formal_stage_c_100m_20260822/core_existing_benchmarks.done
QUEUE_DONE=evaluation/outputs/public_benchmarks/stage_c_100m_external_code_20260822.done
MODEL=/home/jingqi/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B/snapshots/0396a76181e127dfc13e5c5ec48a8cee09938b02
BENCH_ROOT=evaluation/outputs/public_benchmarks
RESULT_ROOT="$BENCH_ROOT/results/100m_stage_c_external_code_20260822"
DEPS_ROOT="$BENCH_ROOT/runtime-deps/code_bench_metrics_v1"
TREE_SITTER_LIBRARY="$DEPS_ROOT/tree_sitter_languages/languages.so"
CCEVAL_ROOT="$BENCH_ROOT/tools/cceval"
CCEVAL_COMMIT=40c68d2b7ca2a8eae95d901ac80e6a540a84a53d
CCEVAL_BASELINE="$CCEVAL_ROOT/data/crosscodeeval_data/python/line_completion.jsonl"
CCEVAL_ORACLE="$CCEVAL_ROOT/data/crosscodeeval_data/python/line_completion_oracle_unixcoder_cosine_sim.jsonl"
CCEVAL_BASELINE_SHA256=83bf1c627fa8b91d78425aa679417ed9ec02f9731ec1db54f585c65f61fa509c
CCEVAL_ORACLE_SHA256=358b6f868cbadca3890ad59da6c7eabc98125a471737cee75e441356d78776f3
REPOQA_ROOT="$BENCH_ROOT/tools/repoqa"
REPOQA_COMMIT=88480ee01180ef97a83df891e022a07df0abebd6
REPOQA_DATA="$BENCH_ROOT/datasets/repoqa/repoqa-2024-04-20.json"
REPOQA_DATA_SHA256=74ef2ad24f5741faf4f7c2280831b9b03a0d9eb5bd66e5c109b9eaacd48b6cd3
REPOQA_TASKS="$BENCH_ROOT/datasets/repoqa/repoqa_tasks_8k_2024-04-20.jsonl"
REPOQA_TASK_MANIFEST="$REPOQA_TASKS.manifest.json"

cd "$ROOT"
source /home/jingqi/miniconda3/etc/profile.d/conda.sh
conda activate packing
export PYTHONPATH="$ROOT/$DEPS_ROOT:$ROOT/implementation/src"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

resolve_run_dir() {
  local method="$1"
  local seed="$2"
  case "$method" in
    semantic|bm25)
      RUN_DIR="training_server/outputs/qwen7b_8k_${method}_100m_g48_seed${seed}"
      ;;
    target_motif_*)
      RUN_DIR="training_server/outputs/qwen7b_8k_${method}_full_import_only_100m_g48_seed${seed}"
      ;;
    *)
      echo "unknown Stage-C method: $method" >&2
      exit 2
      ;;
  esac
}

six_gpus_free() {
  local used
  mapfile -t used < <(
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 6
  )
  [[ "${#used[@]}" -eq 6 ]] || return 1
  for value in "${used[@]}"; do
    (( value <= 1000 )) || return 1
  done
}

wait_for_six_gpus() {
  while ! six_gpus_free; do
    echo "[$(date --iso-8601=seconds)] [WAIT] GPUs 0-5 are not all free"
    sleep 60
  done
}

wait_all() {
  local rc=0
  local pid
  for pid in "$@"; do
    if ! wait "$pid"; then
      rc=1
    fi
  done
  return "$rc"
}

repoqa_tasks_ready() {
  [[ -s "$REPOQA_TASKS" ]] || return 1
  [[ -s "$REPOQA_TASK_MANIFEST" ]] || return 1
  python - "$REPOQA_TASKS" "$REPOQA_TASK_MANIFEST" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

tasks = Path(sys.argv[1])
manifest = json.loads(Path(sys.argv[2]).read_text())
digest = hashlib.sha256(tasks.read_bytes()).hexdigest()
assert manifest["status"] == "completed"
assert manifest["task_count"] == 500
assert manifest["code_context_size"] == 8192
assert manifest["tasks_sha256"] == digest
PY
}

run_crosscodeeval_model() {
  local label="$1"
  local adapter="$2"
  local gpu="$3"
  local mode
  local prompt
  local out
  local adapter_args=()
  local resume_args=()
  if [[ -n "$adapter" ]]; then
    adapter_args=(--adapter "$adapter")
  fi
  for mode in baseline retrieval_with_reference; do
    case "$mode" in
      baseline) prompt="$CCEVAL_BASELINE" ;;
      retrieval_with_reference) prompt="$CCEVAL_ORACLE" ;;
    esac
    out="$RESULT_ROOT/crosscodeeval/$label/$mode"
    mkdir -p "$(dirname "$out")"
    resume_args=()
    if [[ -d "$out" ]]; then
      resume_args=(--resume)
    fi
    CUDA_VISIBLE_DEVICES="$gpu" python evaluation/scripts/run_crosscodeeval_peft.py \
      --tool-root "$CCEVAL_ROOT" \
      --model "$MODEL" \
      "${adapter_args[@]}" \
      --prompt-file "$prompt" \
      --output-dir "$out" \
      --language python \
      --mode "$mode" \
      --max-seq-length 8192 \
      --crossfile-seq-length 4096 \
      --generation-length 50 \
      --batch-size 1 \
      --seed 42 \
      --metric-workers 4 \
      --local-files-only \
      "${resume_args[@]}" \
      --tree-sitter-library "$TREE_SITTER_LIBRARY" \
      >> "$out.queue.log" 2>&1
    test -s "$out/manifest.json"
    test -s "$out/results.json"
  done
}

run_repoqa_model() {
  local label="$1"
  local adapter="$2"
  local gpu="$3"
  local out="$RESULT_ROOT/repoqa/$label"
  local adapter_args=()
  local resume_args=()
  if [[ -n "$adapter" ]]; then
    adapter_args=(--adapter "$adapter")
  fi
  if [[ -d "$out" ]]; then
    resume_args=(--resume)
  fi
  CUDA_VISIBLE_DEVICES="$gpu" python evaluation/scripts/run_repoqa_peft.py \
    --tool-root "$REPOQA_ROOT" \
    --dataset "$REPOQA_DATA" \
    --tasks-file "$REPOQA_TASKS" \
    --tasks-manifest "$REPOQA_TASK_MANIFEST" \
    --model "$MODEL" \
    "${adapter_args[@]}" \
    --run-label "repoqa_${label}" \
    --output-dir "$out" \
    --languages python cpp java typescript rust \
    --max-new-tokens 1024 \
    --seed 42 \
    --local-files-only \
    "${resume_args[@]}" \
    --tree-sitter-library "$TREE_SITTER_LIBRARY" \
    >> "$out.queue.log" 2>&1
  test -s "$out/manifest.json"
  test -s "$out/scores.json"
}

run_batched() {
  local function_name="$1"
  shift
  local jobs=()
  local gpu=0
  local entry
  local label
  local adapter
  for entry in "$@"; do
    IFS='|' read -r label adapter <<< "$entry"
    "$function_name" "$label" "$adapter" "$gpu" &
    jobs+=("$!")
    gpu=$((gpu + 1))
    if (( gpu == 6 )); then
      wait_all "${jobs[@]}"
      jobs=()
      gpu=0
    fi
  done
  if (( ${#jobs[@]} > 0 )); then
    wait_all "${jobs[@]}"
  fi
}

while [[ ! -f "$CORE_DONE" ]]; do
  if ! kill -0 "$CORE_QUEUE_PID" 2>/dev/null; then
    echo "[ERROR] Stage-C core evaluation queue exited before completion marker" >&2
    exit 2
  fi
  echo "[$(date --iso-8601=seconds)] [WAIT] Stage-C core evaluation pid=$CORE_QUEUE_PID"
  sleep 60
done

while ! repoqa_tasks_ready; do
  if ! kill -0 "$REPOQA_TASK_PID" 2>/dev/null; then
    echo "[ERROR] RepoQA task builder exited before producing a valid task manifest" >&2
    exit 2
  fi
  echo "[$(date --iso-8601=seconds)] [WAIT] RepoQA formal tasks are not ready"
  sleep 60
done

test -d "$MODEL"
test "$(git -C "$CCEVAL_ROOT" rev-parse HEAD)" = "$CCEVAL_COMMIT"
test "$(git -C "$REPOQA_ROOT" rev-parse HEAD)" = "$REPOQA_COMMIT"
test "$(sha256sum "$CCEVAL_BASELINE" | cut -d " " -f 1)" = "$CCEVAL_BASELINE_SHA256"
test "$(sha256sum "$CCEVAL_ORACLE" | cut -d " " -f 1)" = "$CCEVAL_ORACLE_SHA256"
test "$(sha256sum "$REPOQA_DATA" | cut -d " " -f 1)" = "$REPOQA_DATA_SHA256"
test -s "$TREE_SITTER_LIBRARY"
test ! -e "$QUEUE_DONE"

entries=("base|")
for seed in 42 43 44; do
  for method in semantic bm25 target_motif_correct target_motif_random target_motif_reverse; do
    resolve_run_dir "$method" "$seed"
    test -s "$RUN_DIR/final_adapter/adapter_config.json"
    test -s "$RUN_DIR/final_adapter/adapter_model.safetensors"
    entries+=("seed${seed}_${method}|$RUN_DIR/final_adapter")
  done
done

wait_for_six_gpus
mkdir -p "$RESULT_ROOT/crosscodeeval" "$RESULT_ROOT/repoqa"
echo "[$(date --iso-8601=seconds)] [START] CrossCodeEval base plus 15 Stage-C adapters"
run_batched run_crosscodeeval_model "${entries[@]}"

wait_for_six_gpus
echo "[$(date --iso-8601=seconds)] [START] RepoQA base plus 15 Stage-C adapters"
run_batched run_repoqa_model "${entries[@]}"

touch "$QUEUE_DONE"
echo "[$(date --iso-8601=seconds)] [DONE] Stage-C external code benchmark queue completed"
