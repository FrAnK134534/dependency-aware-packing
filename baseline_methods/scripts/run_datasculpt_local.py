#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.utils.tokenization import configure_tokenizer, count_tokens, tokenize, truncate_to_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a local DataSculpt-compatible semantic partitioner. "
            "This keeps the DataSculpt input/output contract while avoiding "
            "the upstream serverless/Ray/FlagEmbedding assumptions."
        )
    )
    parser.add_argument("--input-folder", required=True, type=Path)
    parser.add_argument("--output-folder", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--tokenizer", default="simple")
    parser.add_argument("--tokenizer-local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidate-pool-size", type=int, default=96)
    parser.add_argument("--target-utilization", type=float, default=0.92)
    parser.add_argument("--redundancy-threshold", type=float, default=0.72)
    parser.add_argument(
        "--group-by",
        choices=("group", "global"),
        default="group",
        help=(
            "Use repo/collection groups as an integrity prior, or pack globally. "
            "The upstream paper optimizes integrity; group is the safer default "
            "for repo split experiments."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_tokenizer(args.tokenizer, local_files_only=args.tokenizer_local_files_only)
    rows = _load_rows(args.input_folder, args.max_tokens)
    output_rows = run_datasculpt_partition(rows, args)
    _write_output(args.output_folder, output_rows)
    print(f"backend=datasculpt_local")
    print(f"documents={len(rows)}")
    print(f"windows={len(output_rows)}")
    print(f"output_folder={args.output_folder}")


def run_datasculpt_partition(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    vectors, norms, term_sets = _build_tfidf_vectors(rows)
    groups = _group_rows(rows, args.group_by)
    windows: list[dict[str, Any]] = []

    for group_key in sorted(groups):
        indices = groups[group_key]
        remaining = set(indices)
        token_lengths = {index: int(rows[index]["token_len"]) for index in indices}

        while remaining:
            anchor = max(
                remaining,
                key=lambda index: (
                    token_lengths[index],
                    len(term_sets[index]),
                    str(rows[index].get("source_id", "")),
                ),
            )
            remaining.remove(anchor)
            current = [anchor]
            current_tokens = token_lengths[anchor]

            while remaining and current_tokens / max(args.max_tokens, 1) < args.target_utilization:
                candidate = _best_candidate(
                    current=current,
                    remaining=remaining,
                    rows=rows,
                    token_lengths=token_lengths,
                    vectors=vectors,
                    norms=norms,
                    term_sets=term_sets,
                    current_tokens=current_tokens,
                    args=args,
                    rng=rng,
                )
                if candidate is None:
                    break

                remaining.remove(candidate)
                current.append(candidate)
                current_tokens += token_lengths[candidate]

            windows.append(
                {
                    "total_token_num": current_tokens,
                    "docs": [rows[index] for index in current],
                    "backend": "datasculpt_local",
                    "group": group_key,
                }
            )

    return windows


def _best_candidate(
    current: list[int],
    remaining: set[int],
    rows: list[dict[str, Any]],
    token_lengths: dict[int, int],
    vectors: list[dict[str, float]],
    norms: list[float],
    term_sets: list[set[str]],
    current_tokens: int,
    args: argparse.Namespace,
    rng: random.Random,
) -> int | None:
    remaining_budget = args.max_tokens - current_tokens
    if remaining_budget <= 0:
        return None

    candidates = [index for index in remaining if token_lengths[index] <= remaining_budget]
    if not candidates:
        return None

    anchor = current[0]
    if args.candidate_pool_size > 0 and len(candidates) > args.candidate_pool_size:
        candidates = sorted(
            candidates,
            key=lambda index: _cosine(vectors[anchor], vectors[index], norms[anchor], norms[index]),
            reverse=True,
        )[: args.candidate_pool_size]

    best_index: int | None = None
    best_score = -1e9
    rng.shuffle(candidates)

    for candidate in candidates:
        similarities = [
            _cosine(vectors[existing], vectors[candidate], norms[existing], norms[candidate])
            for existing in current
        ]
        avg_similarity = sum(similarities) / max(len(similarities), 1)
        max_similarity = max(similarities) if similarities else 0.0
        utilization_after = (current_tokens + token_lengths[candidate]) / max(args.max_tokens, 1)
        fit_bonus = 1.0 - abs(args.target_utilization - min(utilization_after, 1.0))
        redundancy_penalty = max(0.0, _max_jaccard(current, candidate, term_sets) - args.redundancy_threshold)
        source_mix_bonus = _source_mix_bonus(current, candidate, rows)

        score = (
            0.70 * avg_similarity
            + 0.18 * fit_bonus
            + 0.08 * source_mix_bonus
            - 0.32 * redundancy_penalty
            - 0.05 * max_similarity
        )

        if score > best_score:
            best_index = candidate
            best_score = score

    return best_index


def _load_rows(input_folder: Path, max_tokens: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(input_folder.rglob("*")):
        if path.is_dir():
            continue
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                content = str(row.get("content") or row.get("chunk") or row.get("text") or "")
                if not content:
                    continue

                truncated_content, overflow = truncate_to_tokens(content, max_tokens)
                source_id = str(row.get("source_id") or row.get("docid") or row.get("id") or "")
                normalized = {
                    "source_id": source_id,
                    "docid": source_id,
                    "chunk": truncated_content,
                    "content": truncated_content,
                    "metadata": row.get("metadata", {}),
                    "token_len": count_tokens(truncated_content),
                    "datasculpt_truncated_tokens": overflow,
                }
                if normalized["token_len"] > 0:
                    rows.append(normalized)
    return rows


def _build_tfidf_vectors(rows: list[dict[str, Any]]) -> tuple[list[dict[str, float]], list[float], list[set[str]]]:
    term_counts: list[Counter[str]] = []
    document_frequency: Counter[str] = Counter()
    term_sets: list[set[str]] = []
    for row in rows:
        metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
        path_hint = str(metadata.get("path", "")).replace("/", " ").replace("_", " ").replace("-", " ")
        terms = [term for term in tokenize(f"{path_hint} {row.get('chunk', '')}") if _is_term(term)]
        counts = Counter(terms)
        term_counts.append(counts)
        term_set = set(counts)
        term_sets.append(term_set)
        document_frequency.update(term_set)

    n_docs = max(len(rows), 1)
    vectors: list[dict[str, float]] = []
    norms: list[float] = []
    for counts in term_counts:
        vector: dict[str, float] = {}
        for term, count in counts.items():
            idf = math.log((n_docs + 1) / (document_frequency[term] + 1)) + 1
            vector[term] = (1 + math.log(count)) * idf
        if len(vector) > 256:
            vector = dict(sorted(vector.items(), key=lambda item: item[1], reverse=True)[:256])
        vectors.append(vector)
        norms.append(math.sqrt(sum(value * value for value in vector.values())))
    return vectors, norms, term_sets


def _group_rows(rows: list[dict[str, Any]], group_by: str) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        key = "global" if group_by == "global" else _row_group(row)
        groups.setdefault(key, []).append(index)
    return groups


def _row_group(row: dict[str, Any]) -> str:
    metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
    for key in ("repo", "collection", "document_set", "dataset"):
        value = str(metadata.get(key, "")).strip()
        if value:
            return value
    source_id = str(row.get("source_id", ""))
    return source_id.split(":", 1)[0] if ":" in source_id else "unknown"


def _cosine(left: dict[str, float], right: dict[str, float], left_norm: float, right_norm: float) -> float:
    if not left or not right or left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(term, 0.0) for term, value in left.items()) / (left_norm * right_norm)


def _max_jaccard(current: list[int], candidate: int, term_sets: list[set[str]]) -> float:
    candidate_terms = term_sets[candidate]
    if not candidate_terms:
        return 0.0
    best = 0.0
    for existing in current:
        existing_terms = term_sets[existing]
        if not existing_terms:
            continue
        best = max(best, len(existing_terms & candidate_terms) / len(existing_terms | candidate_terms))
    return best


def _source_mix_bonus(current: list[int], candidate: int, rows: list[dict[str, Any]]) -> float:
    candidate_type = _source_type(rows[candidate])
    existing_types = {_source_type(rows[index]) for index in current}
    if not candidate_type:
        return 0.0
    return 1.0 if candidate_type not in existing_types else 0.25


def _source_type(row: dict[str, Any]) -> str:
    metadata = row.get("metadata", {}) if isinstance(row.get("metadata"), dict) else {}
    return str(metadata.get("source_type", "") or metadata.get("source_kind", "")).strip()


def _write_output(output_folder: Path, windows: list[dict[str, Any]]) -> None:
    output_folder.mkdir(parents=True, exist_ok=True)
    for stale in output_folder.glob("*"):
        if stale.is_file():
            stale.unlink()

    output_path = output_folder / "part-00000"
    with output_path.open("w", encoding="utf-8") as handle:
        for window in windows:
            handle.write(json.dumps(window, ensure_ascii=False) + "\n")


def _is_term(term: str) -> bool:
    return len(term) >= 2 and any(char.isalnum() for char in term)


if __name__ == "__main__":
    main()
