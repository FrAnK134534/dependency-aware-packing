#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/jingqi/temp/dependency-aware-packing
EXTERNAL_QUEUE_PID=${EXTERNAL_QUEUE_PID:?set EXTERNAL_QUEUE_PID to the external benchmark queue PID}
QUEUE_DONE=evaluation/outputs/public_benchmarks/stage_c_100m_external_code_20260822.done
RESULT_ROOT=evaluation/outputs/public_benchmarks/results/100m_stage_c_external_code_20260822
SUMMARY_DONE="$RESULT_ROOT/summary.done"

cd "$ROOT"
source /home/jingqi/miniconda3/etc/profile.d/conda.sh
conda activate packing

while [[ ! -f "$QUEUE_DONE" ]]; do
  if ! kill -0 "$EXTERNAL_QUEUE_PID" 2>/dev/null; then
    echo "[ERROR] external benchmark queue exited before completion marker" >&2
    exit 2
  fi
  echo "[$(date --iso-8601=seconds)] [WAIT] external benchmark queue pid=$EXTERNAL_QUEUE_PID"
  sleep 60
done

test ! -e "$SUMMARY_DONE"
python evaluation/scripts/summarize_stage_c_external_code_benchmarks.py \
  --root "$RESULT_ROOT" \
  --output-long-csv "$RESULT_ROOT/summary_long.csv" \
  --output-seed-summary-csv "$RESULT_ROOT/summary_three_seed.csv" \
  --output-paired-csv "$RESULT_ROOT/paired_cluster_bootstrap.csv" \
  --output-md "$RESULT_ROOT/summary.md" \
  --bootstrap-samples 10000 \
  --seed 42

touch "$SUMMARY_DONE"
echo "[$(date --iso-8601=seconds)] [DONE] external benchmark summary completed"
