#!/usr/bin/env bash
set -euo pipefail

DATASET_DIR=${1:-data_pipeline/processed/repo_main_v1}
MAX_TOKENS=${2:-8192}
TOKENIZER=${3:-simple}

SOFT_CONFIG=${SOFT_CONFIG:-dependency_graph/configs/relations/soft_rule_default.yaml}
PACK_SPLITS=${PACK_SPLITS:-"train validation"}
METHODS=${METHODS:-same_repo,bm25,semantic,datasculpt_lite,dependency_aware_high_precision_hard_only,dependency_aware_soft_rule_only,dependency_aware_hard_plus_soft_rule,dependency_aware_hard_gate_soft_fill,dependency_aware_hard_plus_soft_same_docs_random_order,dependency_aware_hard_plus_soft_same_docs_reverse_order}

TOKENIZER_ARGS=()
if [[ "${LOCAL_FILES_ONLY:-0}" == "1" ]]; then
  TOKENIZER_ARGS+=(--tokenizer-local-files-only)
fi
if [[ "${TRUST_REMOTE_CODE:-0}" == "1" ]]; then
  TOKENIZER_ARGS+=(--tokenizer-trust-remote-code)
fi

for SPLIT in ${PACK_SPLITS}; do
  DOCS="${DATASET_DIR}/splits/${SPLIT}_docs.jsonl"
  HARD_EDGES="${DATASET_DIR}/splits/${SPLIT}_edges.jsonl"
  SOFT_EDGES="${DATASET_DIR}/splits/${SPLIT}_soft_edges.jsonl"
  HARD_SOFT_EDGES="${DATASET_DIR}/splits/${SPLIT}_hard_soft_edges.jsonl"
  PACKED_DIR="${DATASET_DIR}/packed/${SPLIT}_${MAX_TOKENS}_hard_soft"

  if [[ ! -f "${DOCS}" ]]; then
    echo "Missing documents: ${DOCS}" >&2
    exit 2
  fi
  if [[ ! -f "${HARD_EDGES}" ]]; then
    echo "Missing hard edges: ${HARD_EDGES}" >&2
    exit 2
  fi

  python dependency_graph/scripts/build_soft_dependency_edges.py \
    --documents "${DOCS}" \
    --config "${SOFT_CONFIG}" \
    --output "${SOFT_EDGES}"

  python dependency_graph/scripts/merge_dependency_edges.py \
    --hard-edges "${HARD_EDGES}" \
    --soft-edges "${SOFT_EDGES}" \
    --output "${HARD_SOFT_EDGES}"

  PACKING_CMD=(
    python packing_strategies/scripts/run_packing_matrix.py
    --input "${DOCS}"
    --edges "${HARD_SOFT_EDGES}"
    --output-dir "${PACKED_DIR}"
    --methods "${METHODS}"
    --max-tokens "${MAX_TOKENS}"
    --tokenizer "${TOKENIZER}"
  )
  if [[ ${#TOKENIZER_ARGS[@]} -gt 0 ]]; then
    PACKING_CMD+=("${TOKENIZER_ARGS[@]}")
  fi
  PACKING_CMD+=(--summary "${PACKED_DIR}/summary.csv")
  "${PACKING_CMD[@]}"
done

echo "Hard-soft freeze complete: ${DATASET_DIR}/packed"
