#!/usr/bin/env bash
set -euo pipefail

REPO_MANIFEST=${1:-data_pipeline/raw/repo_manifest.txt}
OUTPUT_DIR=${2:-data_pipeline/processed}
MAX_DOCS_PER_REPO=${MAX_DOCS_PER_REPO:-}

mkdir -p "${OUTPUT_DIR}"

BUILD_ARGS=(
  --manifest "${REPO_MANIFEST}"
  --output "${OUTPUT_DIR}/documents.jsonl"
)

if [[ -n "${MAX_DOCS_PER_REPO}" ]]; then
  BUILD_ARGS+=(--max-docs-per-repo "${MAX_DOCS_PER_REPO}")
fi

python data_pipeline/scripts/build_repo_corpus.py \
  "${BUILD_ARGS[@]}"

python dependency_graph/scripts/build_dependency_edges.py \
  --input "${OUTPUT_DIR}/documents.jsonl" \
  --output "${OUTPUT_DIR}/dependency_edges.jsonl"

python data_pipeline/scripts/split_by_repo.py \
  --documents "${OUTPUT_DIR}/documents.jsonl" \
  --edges "${OUTPUT_DIR}/dependency_edges.jsonl" \
  --output-dir "${OUTPUT_DIR}/splits"

echo "Dataset pipeline complete: ${OUTPUT_DIR}"
