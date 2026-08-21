#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jingqi/temp/dependency-aware-packing
TRAIN_QUEUE_PID=${TRAIN_QUEUE_PID:?set TRAIN_QUEUE_PID to the Stage-C training queue PID}
TRAIN_DONE=training_server/outputs/stage_c_100m_three_seed_20260822.done
MODEL=/home/jingqi/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B/snapshots/0396a76181e127dfc13e5c5ec48a8cee09938b02
EVAL_ROOT=evaluation/outputs/formal_stage_c_100m_20260822
CG_ROOT="$EVAL_ROOT/context_gain"
CODE_ROOT="$EVAL_ROOT/code_tasks"
BENCH_ROOT="$ROOT/evaluation/outputs/public_benchmarks"
BENCH_TAG=100m_stage_c_three_seed_20260822_generationfix
RESULT_ROOT="$BENCH_ROOT/results/$BENCH_TAG"
HARNESS_DIR="$BENCH_ROOT/tools/lm-evaluation-harness"
HARNESS_VENV="$BENCH_ROOT/venvs/lm_eval_cu128"
HARNESS_COMMIT=f4d4b3de3ee6741a7151a9fe74945ee515262f4c
HARNESS_MODEL_FILE="$HARNESS_DIR/lm_eval/models/huggingface.py"
HARNESS_PATCH_SHA256=643e3de1c2a8b803e0a4a1b2b385fa8e217d34788e56293f504d322369cf0961
BASE_RESULT="$BENCH_ROOT/results/100m_seed42_generationfix/formal/base"

cd "$ROOT"
source /home/jingqi/miniconda3/etc/profile.d/conda.sh
conda activate packing
export PYTHONPATH="$ROOT/implementation/src"
export HF_HOME="$BENCH_ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$BENCH_ROOT/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$BENCH_ROOT/cache/huggingface/transformers"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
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

verify_training_run() {
  local method="$1"
  local seed="$2"
  resolve_run_dir "$method" "$seed"
  test -s "$RUN_DIR/final_adapter/adapter_config.json" || return 1
  test -s "$RUN_DIR/final_adapter/adapter_model.safetensors" || return 1
  test -s "$RUN_DIR/training_budget.json" || return 1
  python - "$RUN_DIR" "$seed" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
seed = int(sys.argv[2])
manifest = json.loads((root / "training_budget.json").read_text())
assert manifest["status"] == "completed"
assert manifest["budget"]["target_active_tokens"] == 100_000_000
assert manifest["budget"]["global_sequences_per_step"] == 48
assert manifest["budget_match"] is True
assert abs(manifest["actual_budget_delta_ratio"]) <= 0.005
assert manifest["world_size"] == 6
assert manifest["per_device_train_batch_size"] == 2
assert manifest["gradient_accumulation_steps"] == 4
assert manifest["topology_label"] == "ws6_mb2_ga4_g48"
assert manifest["optim"] == "adamw_torch"
assert manifest["seed"] == seed
print("[VERIFY]", root, f"seed={seed}", f"active_tokens={manifest['actual_active_tokens']}")
PY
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

adapter_for() {
  local method="$1"
  local seed="$2"
  resolve_run_dir "$method" "$seed"
  ADAPTER="$RUN_DIR/final_adapter"
}

run_context_gain() {
  local seed="$1"
  local method="$2"
  local gpu="$3"
  local out="$CG_ROOT/seed${seed}/${method}"
  adapter_for "$method" "$seed"
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES="$gpu" python evaluation/scripts/score_dependency_validation.py \
    --model "$MODEL" \
    --tokenizer "$MODEL" \
    --adapter "$ADAPTER" \
    --input evaluation/outputs/method_screen_20260821/dev_dependency_all.jsonl \
    --output "$out/dependency.jsonl" \
    --max-seq-length 8192 \
    --bf16 \
    --local-files-only > "$out/dependency.log" 2>&1
  CUDA_VISIBLE_DEVICES="$gpu" python evaluation/scripts/score_dependency_validation.py \
    --model "$MODEL" \
    --tokenizer "$MODEL" \
    --adapter "$ADAPTER" \
    --input evaluation/outputs/method_screen_20260821/dev_controls.jsonl \
    --output "$out/controls.jsonl" \
    --max-seq-length 8192 \
    --bf16 \
    --local-files-only > "$out/controls.log" 2>&1
  test -s "$out/dependency.jsonl"
  test -s "$out/controls.jsonl"
}

run_code_tasks() {
  local seed="$1"
  local out="$CODE_ROOT/seed${seed}"
  local method
  local adapters=()
  mkdir -p "$out"
  for method in semantic bm25 target_motif_correct target_motif_random target_motif_reverse; do
    adapter_for "$method" "$seed"
    adapters+=(--adapter "${method}=${ADAPTER}")
  done
  CUDA_VISIBLE_DEVICES=5 python evaluation/scripts/score_code_tasks.py \
    --model "$MODEL" \
    --tokenizer "$MODEL" \
    --input evaluation/outputs/method_screen_20260821/dev_code_tasks_8192.jsonl \
    "${adapters[@]}" \
    --output-jsonl "$out/predictions.jsonl" \
    --output-summary-csv "$out/summary.csv" \
    --output-manifest "$out/manifest.json" \
    --max-seq-length 8192 \
    --max-new-tokens 64 \
    --bf16 \
    --load-in-4bit \
    --local-files-only > "$out/run.log" 2>&1
  test -s "$out/predictions.jsonl"
  test -s "$out/summary.csv"
}

summarize_context_gain_seed() {
  local seed="$1"
  local root="$CG_ROOT/seed${seed}"
  local inputs=()
  local method
  for method in semantic bm25 target_motif_correct target_motif_random target_motif_reverse; do
    inputs+=(--input "${method}_dependency=$root/${method}/dependency.jsonl")
    inputs+=(--input "${method}_controls=$root/${method}/controls.jsonl")
  done
  python evaluation/scripts/summarize_context_gain.py \
    "${inputs[@]}" \
    --cluster-field repo \
    --bootstrap-samples 10000 \
    --seed 42 \
    --output-csv "$root/summary.csv" \
    --output-md "$root/summary.md"

  local split
  for split in dependency controls; do
    python evaluation/scripts/compare_context_gain_models.py \
      --input "semantic=$root/semantic/${split}.jsonl" \
      --input "bm25=$root/bm25/${split}.jsonl" \
      --input "target_motif_correct=$root/target_motif_correct/${split}.jsonl" \
      --input "target_motif_random=$root/target_motif_random/${split}.jsonl" \
      --input "target_motif_reverse=$root/target_motif_reverse/${split}.jsonl" \
      --candidate target_motif_correct \
      --reference semantic \
      --reference bm25 \
      --reference target_motif_random \
      --reference target_motif_reverse \
      --cluster-field repo \
      --bootstrap-samples 10000 \
      --seed 42 \
      --output-csv "$root/paired_${split}.csv" \
      --output-md "$root/paired_${split}.md"
  done
}

run_public_model() {
  local seed="$1"
  local phase="$2"
  local method="$3"
  local gpu="$4"
  local limit="${5:-}"
  local out="$RESULT_ROOT/seed${seed}/${phase}/${method}"
  local cache="$BENCH_ROOT/cache/responses/$BENCH_TAG/seed${seed}/${phase}/${method}"
  adapter_for "$method" "$seed"
  mkdir -p "$out" "$(dirname "$cache")"
  local command=(
    "$HARNESS_VENV/bin/lm-eval" run
    --model hf
    --model_args "pretrained=$MODEL,dtype=bfloat16,max_length=8192,truncation=True,peft=$ADAPTER"
    --tasks mmlu,longbench_lcc,longbench_repobench-p
    --num_fewshot 0
    --batch_size 1
    --device cuda:0
    --seed 42
    --cache_requests true
    --use_cache "$cache"
    --log_samples
    --output_path "$out"
  )
  if [[ -n "$limit" ]]; then
    command+=(--limit "$limit")
  fi
  CUDA_VISIBLE_DEVICES="$gpu" "${command[@]}" > "$out/run.log" 2>&1
  find "$out" -type f -name 'results_*.json' -size +0c | grep -q .
}

run_public_phase() {
  local seed="$1"
  local phase="$2"
  local limit="${3:-}"
  wait_for_six_gpus
  echo "[$(date --iso-8601=seconds)] [START] Stage-C public benchmark seed=$seed phase=$phase"
  run_public_model "$seed" "$phase" semantic 0 "$limit" & p0=$!
  run_public_model "$seed" "$phase" bm25 1 "$limit" & p1=$!
  run_public_model "$seed" "$phase" target_motif_correct 2 "$limit" & p2=$!
  run_public_model "$seed" "$phase" target_motif_random 3 "$limit" & p3=$!
  run_public_model "$seed" "$phase" target_motif_reverse 4 "$limit" & p4=$!
  wait_all "$p0" "$p1" "$p2" "$p3" "$p4"
}

while [[ ! -f "$TRAIN_DONE" ]]; do
  if ! kill -0 "$TRAIN_QUEUE_PID" 2>/dev/null; then
    echo "[ERROR] Stage-C training queue exited before completion marker" >&2
    exit 2
  fi
  echo "[$(date --iso-8601=seconds)] [WAIT] Stage-C training queue pid=$TRAIN_QUEUE_PID"
  sleep 60
done

for seed in 42 43 44; do
  for method in semantic bm25 target_motif_correct target_motif_random target_motif_reverse; do
    verify_training_run "$method" "$seed"
  done
done

test -s evaluation/outputs/method_screen_20260821/dev_dependency_all.jsonl
test -s evaluation/outputs/method_screen_20260821/dev_controls.jsonl
test -s evaluation/outputs/method_screen_20260821/dev_code_tasks_8192.jsonl
test -d "$MODEL"
test "$(git -C "$HARNESS_DIR" rev-parse HEAD)" = "$HARNESS_COMMIT"
test "$(sha256sum "$HARNESS_MODEL_FILE" | cut -d " " -f 1)" = "$HARNESS_PATCH_SHA256"
test -x "$HARNESS_VENV/bin/lm-eval"
find "$BASE_RESULT" -type f -name 'results_*.json' -size +0c | grep -q .
test ! -e "$EVAL_ROOT"
test ! -e "$RESULT_ROOT"
mkdir -p "$CG_ROOT" "$CODE_ROOT" "$RESULT_ROOT"

"$HARNESS_VENV/bin/lm-eval" validate \
  --tasks mmlu,longbench_lcc,longbench_repobench-p

for seed in 42 43 44; do
  wait_for_six_gpus
  echo "[$(date --iso-8601=seconds)] [START] Stage-C context/code evaluation seed=$seed"
  run_context_gain "$seed" semantic 0 & c0=$!
  run_context_gain "$seed" bm25 1 & c1=$!
  run_context_gain "$seed" target_motif_correct 2 & c2=$!
  run_context_gain "$seed" target_motif_random 3 & c3=$!
  run_context_gain "$seed" target_motif_reverse 4 & c4=$!
  run_code_tasks "$seed" & c5=$!
  wait_all "$c0" "$c1" "$c2" "$c3" "$c4" "$c5"
  summarize_context_gain_seed "$seed"

  run_public_phase "$seed" smoke 2
  run_public_phase "$seed" formal
  python evaluation/scripts/summarize_public_benchmarks.py \
    --result "base=$BASE_RESULT" \
    --result "semantic=$RESULT_ROOT/seed${seed}/formal/semantic" \
    --result "bm25=$RESULT_ROOT/seed${seed}/formal/bm25" \
    --result "target_motif_correct=$RESULT_ROOT/seed${seed}/formal/target_motif_correct" \
    --result "target_motif_random=$RESULT_ROOT/seed${seed}/formal/target_motif_random" \
    --result "target_motif_reverse=$RESULT_ROOT/seed${seed}/formal/target_motif_reverse" \
    --candidate target_motif_correct \
    --output-csv "$RESULT_ROOT/seed${seed}/formal_summary.csv" \
    --output-md "$RESULT_ROOT/seed${seed}/formal_summary.md"
done

touch "$EVAL_ROOT/core_existing_benchmarks.done"
echo "[$(date --iso-8601=seconds)] [DONE] Stage-C core existing benchmark queue completed"
