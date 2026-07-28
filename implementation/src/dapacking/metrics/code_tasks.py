from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from dapacking.data.documents import Document
from dapacking.graph.dependency import has_strong_dependency
from dapacking.graph.edges import DependencyEdge
from dapacking.utils.io import read_jsonl
from dapacking.utils.tokenization import (
    count_tokens,
    truncate_to_tokens,
    truncate_to_tokens_from_end,
)

IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
WORD_PATTERN = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class CodeTask:
    task_id: str
    task_type: str
    prompt: str
    reference: str
    answers: tuple[str, ...]
    metadata: dict[str, Any]
    max_new_tokens: int

    def to_json(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "prompt": self.prompt,
            "reference": self.reference,
            "answers": list(self.answers),
            "max_new_tokens": self.max_new_tokens,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class CodeTaskBuildConfig:
    max_seq_length: int
    max_examples_per_relation: int = 50
    completion_lines: int = 8
    completion_max_new_tokens: int = 256
    retrieval_distractors: int = 3
    needle_examples_per_depth: int = 20
    needle_depths: tuple[float, ...] = (0.1, 0.5, 0.9)
    seed: int = 42


def read_code_tasks(path: str | Path, limit: int | None = None) -> list[CodeTask]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    tasks: list[CodeTask] = []
    seen: set[str] = set()
    for record in read_jsonl(path):
        if limit is not None and len(tasks) >= limit:
            break
        task_id = str(record.get("task_id", "")).strip()
        task_type = str(record.get("task_type", "")).strip()
        prompt = str(record.get("prompt", ""))
        if not task_id or not task_type or not prompt:
            raise ValueError("Each code task requires task_id, task_type, and prompt.")
        if task_id in seen:
            raise ValueError(f"Duplicate task_id: {task_id}")
        seen.add(task_id)
        reference = str(record.get("reference", ""))
        raw_answers = record.get("answers", [])
        if isinstance(raw_answers, str):
            raw_answers = [raw_answers]
        answers = tuple(str(answer) for answer in raw_answers if str(answer))
        if task_type == "cross_file_completion" and not reference:
            raise ValueError(f"Completion task has no reference: {task_id}")
        if task_type != "cross_file_completion" and not answers:
            answers = (reference,) if reference else ()
        if not answers and not reference:
            raise ValueError(f"Task has no reference or answers: {task_id}")
        max_new_tokens = int(record.get("max_new_tokens", 256))
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive for {task_id}")
        tasks.append(
            CodeTask(
                task_id=task_id,
                task_type=task_type,
                prompt=prompt,
                reference=reference,
                answers=answers,
                metadata=dict(record.get("metadata", {})),
                max_new_tokens=max_new_tokens,
            )
        )
    if not tasks:
        raise ValueError(f"No code tasks found in {path}")
    return tasks


def build_code_tasks(
    documents: list[Document],
    edges: list[DependencyEdge],
    *,
    task_types: Iterable[str],
    config: CodeTaskBuildConfig,
) -> list[CodeTask]:
    requested = tuple(dict.fromkeys(task_types))
    supported = {"cross_file_completion", "dependency_retrieval", "code_needle"}
    unknown = sorted(set(requested) - supported)
    if unknown:
        raise ValueError(f"Unsupported code task types: {unknown}")
    if config.max_seq_length < 512:
        raise ValueError("max_seq_length must be at least 512")
    if config.max_examples_per_relation <= 0:
        raise ValueError("max_examples_per_relation must be positive")
    if config.completion_lines <= 0:
        raise ValueError("completion_lines must be positive")
    if config.completion_max_new_tokens <= 0:
        raise ValueError("completion_max_new_tokens must be positive")
    if config.completion_max_new_tokens >= config.max_seq_length:
        raise ValueError("completion_max_new_tokens must be smaller than max_seq_length")
    if config.retrieval_distractors <= 0:
        raise ValueError("retrieval_distractors must be positive")
    if config.needle_examples_per_depth <= 0:
        raise ValueError("needle_examples_per_depth must be positive")
    if not config.needle_depths:
        raise ValueError("at least one needle depth is required")
    if any(depth < 0.0 or depth > 1.0 for depth in config.needle_depths):
        raise ValueError("needle depths must be within [0, 1]")

    tasks: list[CodeTask] = []
    if "cross_file_completion" in requested:
        tasks.extend(_build_completion_tasks(documents, edges, config))
    if "dependency_retrieval" in requested:
        tasks.extend(_build_retrieval_tasks(documents, edges, config))
    if "code_needle" in requested:
        tasks.extend(_build_needle_tasks(documents, config))
    return tasks


def score_code_prediction(task: CodeTask, prediction: str) -> dict[str, float | None]:
    if task.task_type == "cross_file_completion":
        return {
            "exact_match": float(prediction.strip() == task.reference.strip()),
            "edit_similarity": edit_similarity(prediction, task.reference),
            "identifier_f1": identifier_f1(prediction, task.reference),
            "substring_match": None,
            "token_f1": None,
        }

    answers = task.answers or ((task.reference,) if task.reference else ())
    normalized_prediction = normalize_answer(prediction)
    exact = max(
        (float(normalized_prediction == normalize_answer(answer)) for answer in answers),
        default=0.0,
    )
    substring = max(
        (
            float(
                bool(normalize_answer(answer))
                and normalize_answer(answer) in normalized_prediction
            )
            for answer in answers
        ),
        default=0.0,
    )
    return {
        "exact_match": exact,
        "edit_similarity": None,
        "identifier_f1": None,
        "substring_match": substring,
        "token_f1": max((token_f1(prediction, answer) for answer in answers), default=0.0),
    }


def summarize_code_task_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        metadata = record.get("metadata") or {}
        context_length = str(metadata.get("context_length", ""))
        insertion_depth = str(metadata.get("insertion_depth", ""))
        key = (
            str(record["candidate"]),
            str(record["task_type"]),
            context_length,
            insertion_depth,
        )
        groups[key].append(record)

    summaries: list[dict[str, Any]] = []
    for (candidate, task_type, context_length, insertion_depth), rows in sorted(groups.items()):
        summary: dict[str, Any] = {
            "candidate": candidate,
            "task_type": task_type,
            "context_length": context_length,
            "insertion_depth": insertion_depth,
            "records": len(rows),
        }
        for metric in (
            "exact_match",
            "edit_similarity",
            "identifier_f1",
            "substring_match",
            "token_f1",
        ):
            values = [float(row[metric]) for row in rows if row.get(metric) is not None]
            summary[metric] = sum(values) / len(values) if values else None
        summaries.append(summary)
    return summaries


def edit_similarity(prediction: str, reference: str) -> float:
    maximum = max(len(prediction), len(reference))
    if maximum == 0:
        return 1.0
    return 1.0 - _levenshtein_distance(prediction, reference) / maximum


def identifier_f1(prediction: str, reference: str) -> float:
    predicted = IDENTIFIER_PATTERN.findall(prediction)
    expected = IDENTIFIER_PATTERN.findall(reference)
    return _multiset_f1(predicted, expected)


def token_f1(prediction: str, reference: str) -> float:
    predicted = WORD_PATTERN.findall(normalize_answer(prediction))
    expected = WORD_PATTERN.findall(normalize_answer(reference))
    return _multiset_f1(predicted, expected)


def normalize_answer(value: str) -> str:
    return " ".join(value.strip().lower().split())


def _build_completion_tasks(
    documents: list[Document],
    edges: list[DependencyEdge],
    config: CodeTaskBuildConfig,
) -> list[CodeTask]:
    document_by_id = {document.docid: document for document in documents}
    grouped = _strong_edges_by_relation(edges, document_by_id)
    rng = random.Random(config.seed)
    tasks: list[CodeTask] = []
    for relation in sorted(grouped):
        relation_edges = list(grouped[relation])
        rng.shuffle(relation_edges)
        accepted = 0
        for edge in relation_edges:
            if accepted >= config.max_examples_per_relation:
                break
            source = document_by_id[edge.source_docid]
            target = document_by_id[edge.target_docid]
            split = _completion_split(target.content, config.completion_lines)
            if split is None:
                continue
            prefix, reference = split
            reference, _ = truncate_to_tokens(reference, config.completion_max_new_tokens)
            if not reference.strip():
                continue
            prompt_budget = config.max_seq_length - config.completion_max_new_tokens
            content_budget = max(prompt_budget - 256, 128)
            source_text, _ = truncate_to_tokens(source.content, content_budget // 2)
            prefix_text, _ = truncate_to_tokens_from_end(prefix, content_budget // 2)
            prompt = (
                f"<dependency_context path=\"{source.path}\">\n{source_text}\n"
                f"</dependency_context>\n"
                f"<target_file path=\"{target.path}\">\n{prefix_text}"
            )
            tasks.append(
                CodeTask(
                    task_id=(
                        f"completion_{config.max_seq_length}_{relation}_{accepted:04d}"
                    ),
                    task_type="cross_file_completion",
                    prompt=prompt,
                    reference=reference,
                    answers=(),
                    max_new_tokens=config.completion_max_new_tokens,
                    metadata={
                        "context_length": config.max_seq_length,
                        "relation": relation,
                        "source_docid": source.docid,
                        "target_docid": target.docid,
                        "source_path": source.path,
                        "target_path": target.path,
                        "actual_prompt_tokens": count_tokens(prompt),
                    },
                )
            )
            accepted += 1
    return tasks


def _build_retrieval_tasks(
    documents: list[Document],
    edges: list[DependencyEdge],
    config: CodeTaskBuildConfig,
) -> list[CodeTask]:
    document_by_id = {document.docid: document for document in documents}
    grouped = _strong_edges_by_relation(edges, document_by_id)
    documents_by_group: dict[str, list[Document]] = defaultdict(list)
    for document in documents:
        documents_by_group[document.collection or document.repo].append(document)
    rng = random.Random(config.seed + 1)
    tasks: list[CodeTask] = []
    for relation in sorted(grouped):
        relation_edges = list(grouped[relation])
        rng.shuffle(relation_edges)
        accepted = 0
        for edge in relation_edges:
            if accepted >= config.max_examples_per_relation:
                break
            source = document_by_id[edge.source_docid]
            target = document_by_id[edge.target_docid]
            pool = [
                document
                for document in documents_by_group[target.collection or target.repo]
                if document.docid not in {source.docid, target.docid}
            ]
            if not pool:
                continue
            rng.shuffle(pool)
            candidates = [source, *pool[: config.retrieval_distractors]]
            rng.shuffle(candidates)
            per_document_budget = max(
                (config.max_seq_length - 512) // (len(candidates) + 1),
                128,
            )
            target_excerpt, _ = truncate_to_tokens(target.content, per_document_budget)
            candidate_blocks = []
            for candidate in candidates:
                excerpt, _ = truncate_to_tokens(candidate.content, per_document_budget)
                candidate_blocks.append(
                    f"<candidate path=\"{candidate.path}\">\n{excerpt}\n</candidate>"
                )
            prompt = (
                f"<target path=\"{target.path}\">\n{target_excerpt}\n</target>\n\n"
                + "\n\n".join(candidate_blocks)
                + "\n\nWhich candidate file provides the true dependency context for "
                "the target? Answer with exactly one candidate path.\nAnswer:"
            )
            tasks.append(
                CodeTask(
                    task_id=f"retrieval_{config.max_seq_length}_{relation}_{accepted:04d}",
                    task_type="dependency_retrieval",
                    prompt=prompt,
                    reference=source.path,
                    answers=(source.path,),
                    max_new_tokens=64,
                    metadata={
                        "context_length": config.max_seq_length,
                        "relation": relation,
                        "source_docid": source.docid,
                        "target_docid": target.docid,
                        "candidate_paths": [candidate.path for candidate in candidates],
                        "actual_prompt_tokens": count_tokens(prompt),
                    },
                )
            )
            accepted += 1
    return tasks


def _build_needle_tasks(
    documents: list[Document],
    config: CodeTaskBuildConfig,
) -> list[CodeTask]:
    if not documents:
        return []
    rng = random.Random(config.seed + 2)
    tasks: list[CodeTask] = []
    prompt_overhead = 256
    context_budget = max(config.max_seq_length - prompt_overhead, 256)
    for depth in config.needle_depths:
        for index in range(config.needle_examples_per_depth):
            shuffled = list(documents)
            rng.shuffle(shuffled)
            pieces: list[str] = []
            accumulated_tokens = 0
            for document in shuffled:
                piece = f"# file: {document.path}\n{document.content}"
                pieces.append(piece)
                accumulated_tokens += count_tokens(piece)
                if accumulated_tokens >= context_budget:
                    break
            distractor = "\n\n".join(pieces)
            distractor, _ = truncate_to_tokens(distractor, context_budget)
            key = f"CODE_NEEDLE_{config.max_seq_length}_{int(depth * 100):03d}_{index:04d}"
            value = f"{rng.getrandbits(48):012x}"
            needle = f'\n# {key} = "{value}"\n'
            insertion = int(len(distractor) * depth)
            context = distractor[:insertion] + needle + distractor[insertion:]
            prompt = (
                f"{context}\n\n# Retrieve the exact string assigned to {key} above.\n"
                "# Answer:"
            )
            tasks.append(
                CodeTask(
                    task_id=f"needle_{config.max_seq_length}_{int(depth * 100):03d}_{index:04d}",
                    task_type="code_needle",
                    prompt=prompt,
                    reference=value,
                    answers=(value,),
                    max_new_tokens=32,
                    metadata={
                        "context_length": config.max_seq_length,
                        "insertion_depth": depth,
                        "needle_key": key,
                        "distractor_documents": len(pieces),
                        "actual_prompt_tokens": count_tokens(prompt),
                    },
                )
            )
    return tasks


def _strong_edges_by_relation(
    edges: list[DependencyEdge],
    document_by_id: dict[str, Document],
) -> dict[str, list[DependencyEdge]]:
    grouped: dict[str, list[DependencyEdge]] = defaultdict(list)
    for edge in edges:
        if edge.source_docid not in document_by_id or edge.target_docid not in document_by_id:
            continue
        labels = _edge_labels(edge)
        if not has_strong_dependency(labels):
            continue
        relation = next((label for label in labels if has_strong_dependency([label])), labels[0])
        grouped[relation].append(edge)
    return grouped


def _edge_labels(edge: DependencyEdge) -> list[str]:
    labels = edge.metadata.get("labels")
    if isinstance(labels, list):
        return [str(label) for label in labels]
    return [label for label in edge.relation.split("+") if label]


def _completion_split(content: str, completion_lines: int) -> tuple[str, str] | None:
    lines = content.splitlines(keepends=True)
    if len(lines) < max(completion_lines + 2, 4):
        return None
    split_index = max(2, min(int(len(lines) * 0.7), len(lines) - completion_lines))
    prefix = "".join(lines[:split_index])
    reference = "".join(lines[split_index : split_index + completion_lines])
    return prefix, reference


def _multiset_f1(predicted: list[str], expected: list[str]) -> float:
    if not predicted and not expected:
        return 1.0
    if not predicted or not expected:
        return 0.0
    counts: dict[str, int] = defaultdict(int)
    for token in expected:
        counts[token] += 1
    overlap = 0
    for token in predicted:
        if counts[token] > 0:
            overlap += 1
            counts[token] -= 1
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _levenshtein_distance(left: str, right: str) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_char in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]
