#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jingqi/temp/dependency-aware-packing
PACK_ROOT=packing_strategies/outputs/repo_main/target_motif_import_only_full_20260822
VERIFY_ROOT="$PACK_ROOT/verification"
BUILD_DONE="$PACK_ROOT/full_motif_order_controls.done"
QUEUE_DONE=training_server/outputs/stage_c_100m_three_seed_20260822.done

cd "$ROOT"
source /home/jingqi/miniconda3/etc/profile.d/conda.sh
conda activate packing
export PYTHONPATH="$ROOT/.runtime-deps:$ROOT/implementation/src"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export LOCAL_FILES_ONLY=1
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5

set -a
source training_server/configs/formal_stage_c_100m_8k.env
source training_server/configs/topology_6gpu_global48.env
set +a

verify_integrity() {
  local report="$1"
  python - "$report" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
report = json.loads(path.read_text())
assert report["valid"] is True
assert report["overflow_windows"] == 0
assert report["stats_token_mismatches"] == 0
assert report["missing_documents"] == 0
assert report["duplicate_documents"] == 0
print(
    "[VERIFY] integrity",
    path,
    f"sha256={report['candidate_sha256']}",
    f"windows={report['windows']}",
    f"active_tokens={report['active_tokens']}",
)
PY
}

verify_run() {
  local output_dir="$1"
  local expected_seed="$2"
  local expected_train_file="$3"
  local expected_validation_file="$4"
  test -s "$output_dir/final_adapter/adapter_config.json" || return 1
  test -s "$output_dir/final_adapter/adapter_model.safetensors" || return 1
  test -s "$output_dir/training_budget.json" || return 1
  python - "$output_dir" "$expected_seed" "$expected_train_file" "$expected_validation_file" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected_seed = int(sys.argv[2])
expected_train_file = Path(sys.argv[3])
expected_validation_file = Path(sys.argv[4])
manifest = json.loads((root / "training_budget.json").read_text())

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

assert manifest["status"] == "completed"
assert manifest["model"] == "Qwen/Qwen2.5-Coder-7B"
assert manifest["tokenizer"] == "Qwen/Qwen2.5-Coder-7B"
assert manifest["train_file"] == str(expected_train_file)
assert manifest["validation_file"] == str(expected_validation_file)
assert manifest["train_file_sha256"] == sha256(expected_train_file)
assert manifest["validation_file_sha256"] == sha256(expected_validation_file)
assert manifest["budget"]["target_active_tokens"] == 100_000_000
assert manifest["budget"]["global_sequences_per_step"] == 48
assert manifest["budget_match"] is True
assert abs(manifest["actual_budget_delta_ratio"]) <= 0.005
assert manifest["world_size"] == 6
assert manifest["max_seq_length"] == 8192
assert manifest["per_device_train_batch_size"] == 2
assert manifest["gradient_accumulation_steps"] == 4
assert manifest["target_global_sequences_per_step"] == 48
assert manifest["topology_label"] == "ws6_mb2_ga4_g48"
assert manifest["optim"] == "adamw_torch"
assert manifest["save_total_limit"] is None
assert manifest["learning_rate"] == 0.0002
assert manifest["lr_scheduler_type"] == "linear"
assert manifest["seed"] == expected_seed
assert manifest["bf16"] is True
assert manifest["load_in_4bit"] is True
assert manifest["gradient_checkpointing"] is True
assert manifest["lora_r"] == 16
assert manifest["lora_alpha"] == 32
assert manifest["lora_dropout"] == 0.05
print(
    "[VERIFY] training",
    root,
    f"seed={expected_seed}",
    f"steps={manifest['completed_optimizer_steps']}",
    f"active_tokens={manifest['actual_active_tokens']}",
    f"budget_delta_ratio={manifest['actual_budget_delta_ratio']}",
)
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

resolve_files() {
  local method="$1"
  case "$method" in
    semantic|bm25)
      TRAIN_FILE="packing_strategies/outputs/repo_main/train_8192_docs_only/${method}_8192.jsonl"
      VALIDATION_FILE="packing_strategies/outputs/repo_main/validation_8192_docs_only/${method}_8192.jsonl"
      ;;
    target_motif_correct)
      TRAIN_FILE="$PACK_ROOT/order/train/dependency_aware_target_motif_same_docs_correct_order_8192.jsonl"
      VALIDATION_FILE="$PACK_ROOT/order/validation/dependency_aware_target_motif_same_docs_correct_order_8192.jsonl"
      ;;
    target_motif_random)
      TRAIN_FILE="$PACK_ROOT/order/train/dependency_aware_target_motif_same_docs_random_order_8192.jsonl"
      VALIDATION_FILE="$PACK_ROOT/order/validation/dependency_aware_target_motif_same_docs_random_order_8192.jsonl"
      ;;
    target_motif_reverse)
      TRAIN_FILE="$PACK_ROOT/order/train/dependency_aware_target_motif_same_docs_reverse_order_8192.jsonl"
      VALIDATION_FILE="$PACK_ROOT/order/validation/dependency_aware_target_motif_same_docs_reverse_order_8192.jsonl"
      ;;
    *)
      echo "unknown Stage-C method: $method" >&2
      exit 2
      ;;
  esac
}

resolve_output_dir() {
  local method="$1"
  local seed="$2"
  case "$method" in
    semantic|bm25)
      OUTPUT_DIR="training_server/outputs/qwen7b_8k_${method}_100m_g48_seed${seed}"
      ;;
    target_motif_*)
      OUTPUT_DIR="training_server/outputs/qwen7b_8k_${method}_full_import_only_100m_g48_seed${seed}"
      ;;
  esac
}

run_method() {
  local method="$1"
  local seed="$2"
  local master_port="$3"
  resolve_files "$method"
  resolve_output_dir "$method" "$seed"
  test -s "$TRAIN_FILE"
  test -s "$VALIDATION_FILE"

  if [[ -d "$OUTPUT_DIR" ]] && [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -print -quit)" ]]; then
    if verify_run "$OUTPUT_DIR" "$seed" "$TRAIN_FILE" "$VALIDATION_FILE"; then
      echo "[$(date --iso-8601=seconds)] [SKIP] verified completed method=$method seed=$seed output=$OUTPUT_DIR"
      return 0
    fi
    echo "[ERROR] refusing incomplete or mismatched non-empty output: $OUTPUT_DIR" >&2
    exit 2
  fi

  wait_for_six_gpus
  echo "[$(date --iso-8601=seconds)] [START] method=$method seed=$seed output=$OUTPUT_DIR"
  MASTER_PORT="$master_port" \
  SEED="$seed" \
  TRAIN_FILE="$TRAIN_FILE" \
  VALIDATION_FILE="$VALIDATION_FILE" \
  OUTPUT_DIR="$OUTPUT_DIR" \
  RUN_NAME="qwen7b_8k_${method}_full_stage_c_100m_g48_seed${seed}" \
    bash training_server/scripts/run_7b_8k_qlora.sh
  verify_run "$OUTPUT_DIR" "$seed" "$TRAIN_FILE" "$VALIDATION_FILE"
}

while [[ ! -f "$BUILD_DONE" ]]; do
  echo "[$(date --iso-8601=seconds)] [WAIT] full target-motif order controls are not verified yet"
  sleep 60
done

for split in train validation; do
  for mode in correct random reverse; do
    verify_integrity "$VERIFY_ROOT/${split}_${mode}.json"
  done
done

# Reuse only the two already-completed seed-42 baselines after strict provenance checks.
for method in semantic bm25; do
  resolve_files "$method"
  resolve_output_dir "$method" 42
  verify_run "$OUTPUT_DIR" 42 "$TRAIN_FILE" "$VALIDATION_FILE"
done

# Run the mechanism controls first so the multi-seed ordering claim is resolved early.
port=29700
for seed in 42 43 44; do
  for method in target_motif_correct target_motif_random target_motif_reverse; do
    port=$((port + 1))
    run_method "$method" "$seed" "$port"
  done
done

# Finish the formal three-seed baseline matrix. Seed 42 is verified and skipped.
for seed in 42 43 44; do
  for method in semantic bm25; do
    port=$((port + 1))
    run_method "$method" "$seed" "$port"
  done
done

touch "$QUEUE_DONE"
echo "[$(date --iso-8601=seconds)] [DONE] Stage-C 100M three-seed training queue completed"
