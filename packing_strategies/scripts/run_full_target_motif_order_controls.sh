#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jingqi/temp/dependency-aware-packing
OUTPUT_ROOT=${OUTPUT_ROOT:-packing_strategies/outputs/repo_main/target_motif_import_only_full_20260822}
TOKENIZER_PATH=${TOKENIZER_PATH:-/home/jingqi/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B/snapshots/0396a76181e127dfc13e5c5ec48a8cee09938b02}
WORKERS=${WORKERS:-16}

cd "$ROOT"
source /home/jingqi/miniconda3/etc/profile.d/conda.sh
conda activate packing
export PYTHONPATH="$ROOT/implementation/src"

if [[ -d "$OUTPUT_ROOT" ]] && [[ -n "$(find "$OUTPUT_ROOT" -mindepth 1 -print -quit)" ]]; then
  echo "[ERROR] refusing non-empty output directory: $OUTPUT_ROOT" >&2
  exit 2
fi
if [[ -e "$OUTPUT_ROOT" ]] && [[ ! -d "$OUTPUT_ROOT" ]]; then
  echo "[ERROR] output path exists and is not a directory: $OUTPUT_ROOT" >&2
  exit 2
fi
test -f "$TOKENIZER_PATH/tokenizer_config.json"

mkdir -p \
  "$OUTPUT_ROOT/base/train" \
  "$OUTPUT_ROOT/base/validation" \
  "$OUTPUT_ROOT/order/train" \
  "$OUTPUT_ROOT/order/validation" \
  "$OUTPUT_ROOT/verification"

build_base() {
  local split="$1"
  echo "[$(date --iso-8601=seconds)] [START] base split=$split"
  python packing_strategies/scripts/run_packing_matrix.py \
    --input "dataset_preparation/datasets/repo_main/splits/${split}_docs.jsonl" \
    --edges "dependency_graph/generated_graphs/repo_main/splits/${split}_edges.jsonl" \
    --relation-config dependency_graph/configs/relations/ablation_import_only.yaml \
    --output-dir "$OUTPUT_ROOT/base/$split" \
    --methods dependency_aware_target_motif \
    --max-tokens 8192 \
    --seed 42 \
    --tokenizer "$TOKENIZER_PATH" \
    --tokenizer-local-files-only \
    --method-workers 1 \
    --intra-method-workers "$WORKERS" \
    --summary "$OUTPUT_ROOT/base/$split/summary.csv"
  echo "[$(date --iso-8601=seconds)] [DONE] base split=$split"
}

build_orders() {
  local split="$1"
  echo "[$(date --iso-8601=seconds)] [START] orders split=$split"
  python packing_strategies/scripts/build_motif_order_ablations.py \
    --documents "dataset_preparation/datasets/repo_main/splits/${split}_docs.jsonl" \
    --input "$OUTPUT_ROOT/base/$split/dependency_aware_target_motif_8192.jsonl" \
    --output-dir "$OUTPUT_ROOT/order/$split" \
    --modes correct,random,reverse \
    --max-tokens 8192 \
    --seed 42 \
    --tokenizer "$TOKENIZER_PATH" \
    --tokenizer-local-files-only \
    --intra-method-workers "$WORKERS"
  echo "[$(date --iso-8601=seconds)] [DONE] orders split=$split"
}

verify_orders() {
  local split="$1"
  local mode method candidate report
  for mode in correct random reverse; do
    method="dependency_aware_target_motif_same_docs_${mode}_order"
    candidate="$OUTPUT_ROOT/order/$split/${method}_8192.jsonl"
    report="$OUTPUT_ROOT/verification/${split}_${mode}.json"
    echo "[$(date --iso-8601=seconds)] [START] verify split=$split mode=$mode"
    python evaluation/scripts/verify_packed_candidate.py \
      --documents "dataset_preparation/datasets/repo_main/splits/${split}_docs.jsonl" \
      --candidate "$candidate" \
      --tokenizer "$TOKENIZER_PATH" \
      --max-tokens 8192 \
      --output "$report" \
      --local-files-only
    jq -e '.valid == true' "$report" >/dev/null
    echo "[$(date --iso-8601=seconds)] [DONE] verify split=$split mode=$mode"
  done
}

build_base train
build_base validation
build_orders train
build_orders validation
verify_orders train
verify_orders validation

sha256sum \
  "$OUTPUT_ROOT"/order/train/*.jsonl \
  "$OUTPUT_ROOT"/order/validation/*.jsonl \
  > "$OUTPUT_ROOT/order_input_sha256.txt"

touch "$OUTPUT_ROOT/full_motif_order_controls.done"
echo "[$(date --iso-8601=seconds)] [DONE] full target-motif order controls"
