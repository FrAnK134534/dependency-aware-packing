#!/usr/bin/env bash
set -euo pipefail

REPO_SET=${1:-data_pipeline/configs/datasets/python50_repos.tsv}
OUTPUT_ROOT=${2:-data_pipeline/processed/cap_sensitivity}
MAX_TOKENS=${3:-8192}
TOKENIZER=${4:-simple}
METHODS=${5:-random,bm25,datasculpt_lite,dependency_aware_hard_then_weak_then_token_fit}

CAP_VALUES=${CAP_VALUES:-"100 300 500"}
COMBINED_SUMMARY="${OUTPUT_ROOT}/cap_sensitivity_summary.csv"

for CAP in ${CAP_VALUES}; do
  echo "== Running cap sensitivity: MAX_DOCS_PER_REPO=${CAP} =="
  MAX_DOCS_PER_REPO="${CAP}" bash training_server/scripts/run_packing_only_experiment.sh \
    "${REPO_SET}" \
    "${OUTPUT_ROOT}/cap_${CAP}" \
    "${MAX_TOKENS}" \
    "${TOKENIZER}" \
    "${METHODS}"
done

python evaluation/scripts/collect_cap_summaries.py \
  --input-root "${OUTPUT_ROOT}" \
  --max-tokens "${MAX_TOKENS}" \
  --output "${COMBINED_SUMMARY}"

echo "Cap sensitivity complete: ${COMBINED_SUMMARY}"
