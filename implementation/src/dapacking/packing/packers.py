from __future__ import annotations

import heapq
import multiprocessing
import random
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import repeat
from typing import Iterable

from tqdm.auto import tqdm

from dapacking.packing.bm25 import BM25Index
from dapacking.graph.dependency import (
    DEFAULT_WEIGHTS,
    SOFT_DEPENDENCY_LABELS,
    WEAK_DEPENDENCY_LABELS,
    dependency_score,
)
from dapacking.data.documents import Document, PackedSample
from dapacking.graph.edges import DependencyEdge, build_dependency_edges, read_dependency_edges
from dapacking.graph.relation_config import DEFAULT_HIGH_PRECISION_RELATIONS
from dapacking.packing.semantic import TfidfIndex, token_jaccard
from dapacking.utils.tokenization import active_tokenizer_name, configure_tokenizer, count_tokens, truncate_to_tokens


@dataclass
class PackingConfig:
    method: str
    max_tokens: int
    seed: int = 42
    dependency_weights: dict[str, float] | None = None
    min_dependency_score: float = 0.11
    min_similarity_score: float = 0.01
    candidate_pool_size: int = 80
    redundancy_threshold: float = 0.72
    tokenizer_name: str = "simple"
    tokenizer_local_files_only: bool = False
    tokenizer_trust_remote_code: bool = False
    dependency_edges_path: str | None = None
    allowed_dependency_labels: tuple[str, ...] | None = None
    show_progress: bool = False
    progress_position: int = 1
    intra_method_workers: int = 1


class BasePacker(ABC):
    def __init__(self, config: PackingConfig) -> None:
        if not 1 <= config.intra_method_workers <= 16:
            raise ValueError(
                "intra_method_workers must be between 1 and 16, got "
                f"{config.intra_method_workers}"
            )
        self.config = config
        self.rng = random.Random(config.seed)
        self._prepared_token_counts: dict[str, int] = {}
        configure_tokenizer(
            config.tokenizer_name,
            local_files_only=config.tokenizer_local_files_only,
            trust_remote_code=config.tokenizer_trust_remote_code,
        )

    @abstractmethod
    def pack(self, documents: list[Document]) -> list[PackedSample]:
        raise NotImplementedError

    def _make_sample(
        self,
        index: int,
        documents: list[Document],
        truncated_tokens: int = 0,
    ) -> PackedSample:
        documents, wrapper_fit_truncated_tokens = _fit_documents_to_context(
            documents,
            self.config.max_tokens,
        )
        truncated_tokens += wrapper_fit_truncated_tokens
        content = "\n\n".join(format_document_for_window(doc) for doc in documents)
        token_count = count_tokens(content)
        if token_count > self.config.max_tokens:
            raise RuntimeError(
                f"packed sample exceeds context after final fit: "
                f"tokens={token_count} max_tokens={self.config.max_tokens}"
            )
        dep_score = (
            average_dependency_score(documents, self.config.dependency_weights)
            if self.config.method.startswith("dependency_aware_")
            else 0.0
        )
        semantic_similarity, redundant_pair_rate = average_semantic_metrics(documents)
        return PackedSample(
            sample_id=f"{self.config.method}_{index:06d}",
            method=self.config.method,
            docids=[doc.docid for doc in documents],
            content=content,
            stats={
                "tokens": token_count,
                "num_docs": len(documents),
                "dependency_score": round(dep_score, 4),
                "token_utilization": round(token_count / self.config.max_tokens, 4),
                "truncated_tokens": truncated_tokens,
                "wrapper_fit_truncated_tokens": wrapper_fit_truncated_tokens,
                "truncation_rate": round(truncated_tokens / max(token_count + truncated_tokens, 1), 4),
                "semantic_similarity": round(semantic_similarity, 4),
                "redundant_pair_rate": round(redundant_pair_rate, 4),
                "tokenizer": active_tokenizer_name(),
            },
        )

    def _prepare_documents(self, documents: list[Document]) -> tuple[list[Document], dict[str, int]]:
        prepared: list[Document] = []
        truncated_by_docid: dict[str, int] = {}
        self._prepared_token_counts = {}
        workers = min(self.config.intra_method_workers, len(documents))
        if workers <= 1:
            results = (
                _prepare_document_for_window(document, self.config.max_tokens)
                for document in documents
            )
            for prepared_document, overflow, token_count in self._progress(
                results,
                "prepare",
                total=len(documents),
            ):
                prepared.append(prepared_document)
                truncated_by_docid[prepared_document.docid] = overflow
                self._prepared_token_counts[prepared_document.docid] = token_count
            return prepared, truncated_by_docid

        # Hugging Face fast tokenizers perform their heavy work in Rust and can
        # safely share the read-only tokenizer within threads. executor.map
        # preserves document order, so worker count cannot change packing ties.
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = executor.map(
                _prepare_document_for_window,
                documents,
                repeat(self.config.max_tokens),
            )
            for prepared_document, overflow, token_count in self._progress(
                results,
                "prepare",
                total=len(documents),
            ):
                prepared.append(prepared_document)
                truncated_by_docid[prepared_document.docid] = overflow
                self._prepared_token_counts[prepared_document.docid] = token_count
        return prepared, truncated_by_docid

    def _progress(
        self,
        values: Iterable,
        stage: str,
        unit: str = "doc",
        total: int | None = None,
    ):
        return tqdm(
            values,
            total=total,
            desc=f"{self.config.method}: {stage}",
            unit=unit,
            disable=not self.config.show_progress,
            dynamic_ncols=True,
            leave=False,
            position=self.config.progress_position,
            mininterval=1.0,
        )

    def _progress_bar(self, total: int, stage: str, unit: str = "doc"):
        return tqdm(
            total=total,
            desc=f"{self.config.method}: {stage}",
            unit=unit,
            disable=not self.config.show_progress,
            dynamic_ncols=True,
            leave=False,
            position=self.config.progress_position,
            mininterval=1.0,
        )

    def _sample_truncated_tokens(
        self,
        documents: list[Document],
        truncated_by_docid: dict[str, int],
    ) -> int:
        return sum(truncated_by_docid.get(document.docid, 0) for document in documents)

    def _run_parallel_repo_payloads(
        self,
        documents: list[Document],
        truncated_by_docid: dict[str, int],
        payloads: list[_RepoPackingPayload],
    ) -> list[PackedSample]:
        workers = min(self.config.intra_method_workers, len(payloads))
        windows_by_repo: dict[int, list[tuple[int, int, tuple[str, ...]]]] = {}
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            futures = {
                executor.submit(_pack_repo_payload, payload): payload.repo_order
                for payload in payloads
            }
            with self._progress_bar(len(futures), "repo pack", unit="repo") as progress:
                for future in as_completed(futures):
                    repo_order, windows = future.result()
                    windows_by_repo[repo_order] = windows
                    progress.update()

        doc_by_id = {document.docid: document for document in documents}
        merged_windows = _merge_repo_windows(windows_by_repo)
        samples: list[PackedSample] = []
        for docids in self._progress(merged_windows, "pack", unit="window"):
            window_documents = [doc_by_id[docid] for docid in docids]
            samples.append(
                self._make_sample(
                    len(samples),
                    window_documents,
                    self._sample_truncated_tokens(window_documents, truncated_by_docid),
                )
            )
        return samples


class SequentialFillMixin:
    config: PackingConfig

    def _pack_in_order(self, documents: Iterable[Document]) -> list[PackedSample]:
        documents, truncated_by_docid = self._prepare_documents(list(documents))
        samples: list[PackedSample] = []
        current: list[Document] = []
        current_tokens = 0

        for document in self._progress(documents, "pack"):
            doc_tokens = self._prepared_token_counts[document.docid]

            if current and current_tokens + doc_tokens > self.config.max_tokens:
                samples.append(
                    self._make_sample(
                        len(samples),
                        current,
                        self._sample_truncated_tokens(current, truncated_by_docid),
                    )
                )
                current = []
                current_tokens = 0

            current.append(document)
            current_tokens += doc_tokens

        if current:
            samples.append(
                self._make_sample(
                    len(samples),
                    current,
                    self._sample_truncated_tokens(current, truncated_by_docid),
                )
            )

        return samples


class RandomPacker(SequentialFillMixin, BasePacker):
    def pack(self, documents: list[Document]) -> list[PackedSample]:
        ordered = list(documents)
        self.rng.shuffle(ordered)
        return self._pack_in_order(ordered)


class LengthAwarePacker(SequentialFillMixin, BasePacker):
    def pack(self, documents: list[Document]) -> list[PackedSample]:
        ordered = sorted(documents, key=lambda doc: count_tokens(doc.content), reverse=True)
        return self._pack_in_order(ordered)


class SameRepoPacker(SequentialFillMixin, BasePacker):
    def pack(self, documents: list[Document]) -> list[PackedSample]:
        buckets: dict[str, list[Document]] = defaultdict(list)
        for document in documents:
            buckets[document_group(document)].append(document)

        ordered: list[Document] = []
        for repo in sorted(buckets):
            repo_docs = buckets[repo]
            self.rng.shuffle(repo_docs)
            ordered.extend(repo_docs)
        return self._pack_in_order(ordered)


@dataclass(frozen=True)
class _RepoPackingPayload:
    kind: str
    repo_order: int
    docids: tuple[str, ...]
    original_positions: tuple[int, ...]
    token_counts: tuple[int, ...]
    max_tokens: int
    candidate_pool_size: int
    min_similarity_score: float = 0.0
    term_freqs: tuple[dict[str, int], ...] = ()
    doc_lengths: tuple[int, ...] = ()
    idf_by_term: dict[str, float] | None = None
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_avg_doc_length: float = 0.0
    vectors: tuple[dict[str, float], ...] = ()
    norms: tuple[float, ...] = ()


def _pack_repo_payload(
    payload: _RepoPackingPayload,
) -> tuple[int, list[tuple[int, int, tuple[str, ...]]]]:
    """Pack one repository without model/tokenizer state.

    Repositories are independent for BM25 and TF-IDF because both packers only
    rank same-repository candidates. The returned anchor keys allow the parent
    process to reproduce the original global max-anchor order exactly.
    """

    remaining = {index: True for index in range(len(payload.docids))}
    windows: list[tuple[int, int, tuple[str, ...]]] = []

    while remaining:
        anchor_index = max(
            remaining,
            key=lambda index: payload.token_counts[index],
        )
        del remaining[anchor_index]
        current = [anchor_index]
        current_tokens = payload.token_counts[anchor_index]

        ranked = [
            (candidate_index, _repo_similarity(payload, anchor_index, candidate_index))
            for candidate_index in remaining
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        if payload.candidate_pool_size > 0:
            ranked = ranked[: payload.candidate_pool_size]

        for candidate_index, score in ranked:
            if payload.kind == "bm25":
                if score <= 0:
                    break
            elif score < payload.min_similarity_score:
                break
            if candidate_index not in remaining:
                continue
            candidate_tokens = payload.token_counts[candidate_index]
            if current_tokens + candidate_tokens > payload.max_tokens:
                continue
            current.append(candidate_index)
            current_tokens += candidate_tokens
            del remaining[candidate_index]

        windows.append(
            (
                payload.token_counts[anchor_index],
                payload.original_positions[anchor_index],
                tuple(payload.docids[index] for index in current),
            )
        )

    return payload.repo_order, windows


def _repo_similarity(
    payload: _RepoPackingPayload,
    anchor_index: int,
    candidate_index: int,
) -> float:
    if payload.kind == "bm25":
        query_terms = payload.term_freqs[anchor_index]
        candidate_terms = payload.term_freqs[candidate_index]
        candidate_length = payload.doc_lengths[candidate_index]
        idf_by_term = payload.idf_by_term or {}
        score = 0.0
        for term, query_count in query_terms.items():
            term_frequency = candidate_terms.get(term, 0)
            if term_frequency == 0:
                continue
            denominator = term_frequency + payload.bm25_k1 * (
                1
                - payload.bm25_b
                + payload.bm25_b
                * candidate_length
                / max(payload.bm25_avg_doc_length, 1)
            )
            score += (
                query_count
                * idf_by_term[term]
                * (term_frequency * (payload.bm25_k1 + 1))
                / denominator
            )
        return score

    left = payload.vectors[anchor_index]
    right = payload.vectors[candidate_index]
    left_norm = payload.norms[anchor_index]
    right_norm = payload.norms[candidate_index]
    if not left or not right or left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = sum(value * right.get(term, 0.0) for term, value in left.items())
    return dot / (left_norm * right_norm)


def _merge_repo_windows(
    windows_by_repo: dict[int, list[tuple[int, int, tuple[str, ...]]]],
) -> list[tuple[str, ...]]:
    heap: list[tuple[int, int, int, int]] = []
    for repo_order, windows in windows_by_repo.items():
        if not windows:
            continue
        anchor_tokens, anchor_position, _ = windows[0]
        heapq.heappush(
            heap,
            (-anchor_tokens, anchor_position, repo_order, 0),
        )

    merged: list[tuple[str, ...]] = []
    while heap:
        _, _, repo_order, window_index = heapq.heappop(heap)
        windows = windows_by_repo[repo_order]
        merged.append(windows[window_index][2])
        next_index = window_index + 1
        if next_index < len(windows):
            anchor_tokens, anchor_position, _ = windows[next_index]
            heapq.heappush(
                heap,
                (-anchor_tokens, anchor_position, repo_order, next_index),
            )
    return merged


class BM25Packer(BasePacker):
    def pack(self, documents: list[Document]) -> list[PackedSample]:
        documents, truncated_by_docid = self._prepare_documents(documents)
        remaining = {document.docid: document for document in documents}
        index = BM25Index(
            documents,
            show_progress=self.config.show_progress,
            progress_desc=f"{self.config.method}: BM25 index",
            progress_position=self.config.progress_position,
        )
        doc_indices = {document.docid: idx for idx, document in enumerate(documents)}
        token_counts = dict(self._prepared_token_counts)
        if self._can_pack_repositories_in_parallel(documents):
            return self._pack_repositories_in_parallel(
                documents,
                truncated_by_docid,
                token_counts,
                index,
            )
        samples: list[PackedSample] = []

        with self._progress_bar(len(documents), "pack") as progress:
            while remaining:
                anchor = self._select_anchor(list(remaining.values()), token_counts)
                del remaining[anchor.docid]
                current = [anchor]
                current_tokens = token_counts[anchor.docid]

                candidates = same_repo_candidates(anchor, remaining.values())
                ranked_candidates = self._rank_candidates(anchor, candidates, index, doc_indices)
                for candidate, score in ranked_candidates:
                    if score <= 0:
                        break
                    if candidate.docid not in remaining:
                        continue
                    candidate_tokens = token_counts[candidate.docid]
                    if current_tokens + candidate_tokens > self.config.max_tokens:
                        continue

                    current.append(candidate)
                    current_tokens += candidate_tokens
                    del remaining[candidate.docid]

                samples.append(
                    self._make_sample(
                        len(samples),
                        current,
                        self._sample_truncated_tokens(current, truncated_by_docid),
                    )
                )
                progress.update(len(current))

        return samples

    def _can_pack_repositories_in_parallel(self, documents: list[Document]) -> bool:
        groups = {document_group(document) for document in documents}
        return (
            self.config.intra_method_workers > 1
            and "" not in groups
            and len(groups) > 1
        )

    def _pack_repositories_in_parallel(
        self,
        documents: list[Document],
        truncated_by_docid: dict[str, int],
        token_counts: dict[str, int],
        index: BM25Index,
    ) -> list[PackedSample]:
        grouped_indices: dict[str, list[int]] = defaultdict(list)
        for index_position, document in enumerate(documents):
            grouped_indices[document_group(document)].append(index_position)

        payloads: list[_RepoPackingPayload] = []
        for repo_order, indices in enumerate(grouped_indices.values()):
            terms = {
                term
                for index_position in indices
                for term in index.term_freqs[index_position]
            }
            payloads.append(
                _RepoPackingPayload(
                    kind="bm25",
                    repo_order=repo_order,
                    docids=tuple(documents[position].docid for position in indices),
                    original_positions=tuple(indices),
                    token_counts=tuple(
                        token_counts[documents[position].docid] for position in indices
                    ),
                    max_tokens=self.config.max_tokens,
                    candidate_pool_size=self.config.candidate_pool_size,
                    term_freqs=tuple(dict(index.term_freqs[position]) for position in indices),
                    doc_lengths=tuple(index.doc_lengths[position] for position in indices),
                    idf_by_term={term: index._idf(term) for term in terms},
                    bm25_k1=index.k1,
                    bm25_b=index.b,
                    bm25_avg_doc_length=index.avg_doc_length,
                )
            )
        return self._run_parallel_repo_payloads(documents, truncated_by_docid, payloads)

    def _select_anchor(self, documents: list[Document], token_counts: dict[str, int]) -> Document:
        return max(documents, key=lambda doc: token_counts[doc.docid])

    def _rank_candidates(
        self,
        anchor: Document,
        candidates: list[Document],
        index: BM25Index,
        doc_indices: dict[str, int],
    ) -> list[tuple[Document, float]]:
        query_terms = Counter(index.doc_tokens[doc_indices[anchor.docid]])
        ranked = [
            (candidate, index.score_terms(query_terms, doc_indices[candidate.docid]))
            for candidate in candidates
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        if self.config.candidate_pool_size > 0:
            return ranked[: self.config.candidate_pool_size]
        return ranked


class SemanticPacker(BasePacker):
    def pack(self, documents: list[Document]) -> list[PackedSample]:
        documents, truncated_by_docid = self._prepare_documents(documents)
        remaining = {document.docid: document for document in documents}
        index = TfidfIndex(
            documents,
            show_progress=self.config.show_progress,
            progress_desc=f"{self.config.method}: TF-IDF index",
            progress_position=self.config.progress_position,
        )
        doc_indices = {document.docid: idx for idx, document in enumerate(documents)}
        token_counts = dict(self._prepared_token_counts)
        if self._can_pack_repositories_in_parallel(documents):
            return self._pack_repositories_in_parallel(
                documents,
                truncated_by_docid,
                token_counts,
                index,
            )
        samples: list[PackedSample] = []

        with self._progress_bar(len(documents), "pack") as progress:
            while remaining:
                anchor = self._select_anchor(list(remaining.values()), token_counts)
                del remaining[anchor.docid]
                current = [anchor]
                current_tokens = token_counts[anchor.docid]

                candidates = same_repo_candidates(anchor, remaining.values())
                ranked_candidates = self._rank_candidates(anchor, candidates, index, doc_indices)
                for candidate, score in ranked_candidates:
                    if score < self.config.min_similarity_score:
                        break
                    if candidate.docid not in remaining:
                        continue
                    candidate_tokens = token_counts[candidate.docid]
                    if current_tokens + candidate_tokens > self.config.max_tokens:
                        continue

                    current.append(candidate)
                    current_tokens += candidate_tokens
                    del remaining[candidate.docid]

                samples.append(
                    self._make_sample(
                        len(samples),
                        current,
                        self._sample_truncated_tokens(current, truncated_by_docid),
                    )
                )
                progress.update(len(current))

        return samples

    def _can_pack_repositories_in_parallel(self, documents: list[Document]) -> bool:
        groups = {document_group(document) for document in documents}
        return (
            self.config.intra_method_workers > 1
            and "" not in groups
            and len(groups) > 1
        )

    def _pack_repositories_in_parallel(
        self,
        documents: list[Document],
        truncated_by_docid: dict[str, int],
        token_counts: dict[str, int],
        index: TfidfIndex,
    ) -> list[PackedSample]:
        grouped_indices: dict[str, list[int]] = defaultdict(list)
        for index_position, document in enumerate(documents):
            grouped_indices[document_group(document)].append(index_position)

        payloads = [
            _RepoPackingPayload(
                kind="semantic",
                repo_order=repo_order,
                docids=tuple(documents[position].docid for position in indices),
                original_positions=tuple(indices),
                token_counts=tuple(
                    token_counts[documents[position].docid] for position in indices
                ),
                max_tokens=self.config.max_tokens,
                candidate_pool_size=self.config.candidate_pool_size,
                min_similarity_score=self.config.min_similarity_score,
                vectors=tuple(dict(index.vectors[position]) for position in indices),
                norms=tuple(index.norms[position] for position in indices),
            )
            for repo_order, indices in enumerate(grouped_indices.values())
        ]
        return self._run_parallel_repo_payloads(documents, truncated_by_docid, payloads)

    def _select_anchor(self, documents: list[Document], token_counts: dict[str, int]) -> Document:
        return max(documents, key=lambda doc: token_counts[doc.docid])

    def _rank_candidates(
        self,
        anchor: Document,
        candidates: list[Document],
        index: TfidfIndex,
        doc_indices: dict[str, int],
    ) -> list[tuple[Document, float]]:
        anchor_index = doc_indices[anchor.docid]
        ranked = [
            (candidate, index.cosine(anchor_index, doc_indices[candidate.docid]))
            for candidate in candidates
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        if self.config.candidate_pool_size > 0:
            return ranked[: self.config.candidate_pool_size]
        return ranked


class DependencyAwarePacker(BasePacker):
    excluded_dependency_labels: frozenset[str] = frozenset()
    allowed_dependency_labels: frozenset[str] | None = None
    token_fit_fill: bool = False
    token_fit_target_utilization: float = 0.9
    strong_first: bool = False
    soft_score_mode: str = "edge_weight"
    use_redundancy_penalty: bool = True

    def pack(self, documents: list[Document]) -> list[PackedSample]:
        documents, truncated_by_docid = self._prepare_documents(documents)
        remaining = {document.docid: document for document in documents}
        token_counts = dict(self._prepared_token_counts)
        dependency_edges = self._load_or_build_dependency_edges(documents)
        dependency_scores = self._dependency_scores_from_edges(dependency_edges)
        strong_dependency_scores = (
            self._dependency_scores_from_edges(
                dependency_edges,
                excluded_labels=WEAK_DEPENDENCY_LABELS | SOFT_DEPENDENCY_LABELS,
            )
            if self.strong_first
            else dependency_scores
        )
        samples: list[PackedSample] = []

        with self._progress_bar(len(documents), "pack") as progress:
            while remaining:
                anchor_scores = strong_dependency_scores if self.strong_first else dependency_scores
                anchor = self._select_anchor(list(remaining.values()), token_counts, anchor_scores)
                del remaining[anchor.docid]
                current = [anchor]
                current_tokens = token_counts[anchor.docid]
                current_group = document_group(anchor)

                phase_scores = (
                    [strong_dependency_scores, dependency_scores]
                    if self.strong_first
                    else [dependency_scores]
                )
                for scores in phase_scores:
                    current, current_tokens = self._fill_by_dependency(
                        current,
                        current_tokens,
                        remaining,
                        current_group,
                        token_counts,
                        scores,
                    )

                if self.token_fit_fill:
                    current, current_tokens = self._fill_by_token_fit(
                        current,
                        current_tokens,
                        remaining,
                        token_counts,
                        dependency_scores,
                    )

                samples.append(
                    self._make_sample(
                        len(samples),
                        current,
                        self._sample_truncated_tokens(current, truncated_by_docid),
                    )
                )
                progress.update(len(current))

        return samples

    def _build_dependency_scores(
        self,
        documents: list[Document],
        excluded_labels: frozenset[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        edges = self._load_or_build_dependency_edges(documents)
        return self._dependency_scores_from_edges(edges, excluded_labels)

    def _load_or_build_dependency_edges(self, documents: list[Document]) -> list[DependencyEdge]:
        if not self.config.dependency_edges_path:
            return build_dependency_edges(
                documents,
                weights=self.config.dependency_weights or DEFAULT_WEIGHTS,
                min_score=self.config.min_dependency_score,
                show_progress=self.config.show_progress,
                progress_desc=f"{self.config.method}: hard dependency groups",
            )

        docids = {document.docid for document in documents}
        return [
            edge
            for edge in read_dependency_edges(self.config.dependency_edges_path)
            if edge.source_docid in docids and edge.target_docid in docids
        ]

    def _dependency_scores_from_edges(
        self,
        edges: list[DependencyEdge],
        excluded_labels: frozenset[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        scores: dict[str, dict[str, float]] = defaultdict(dict)
        for edge in edges:
            labels = tuple(str(label) for label in edge.metadata.get("labels", []))
            if not labels:
                labels = tuple(label for label in edge.relation.split("+") if label)
            score = self._filtered_dependency_score(edge, labels, excluded_labels)
            if score >= self.config.min_dependency_score:
                scores[edge.source_docid][edge.target_docid] = score
        return scores

    def _filtered_dependency_score(
        self,
        edge: DependencyEdge,
        labels: tuple[str, ...],
        excluded_labels: frozenset[str] | None = None,
    ) -> float:
        weights = self.config.dependency_weights or DEFAULT_WEIGHTS
        excluded_labels = self.excluded_dependency_labels | (excluded_labels or frozenset())
        allowed_labels = self._allowed_dependency_labels()
        filtered_labels = [
            label
            for label in labels
            if label not in excluded_labels
            and (allowed_labels is None or label in allowed_labels)
        ]
        score = 0.0
        for label in filtered_labels:
            if label in SOFT_DEPENDENCY_LABELS:
                score += self._soft_edge_score(edge)
            else:
                score += weights.get(label, 0.0)
        return score

    def _soft_edge_score(self, edge: DependencyEdge) -> float:
        if self.soft_score_mode == "structure_only":
            return _soft_structure_only_score(edge)
        return float(edge.metadata.get("soft_weight", edge.weight))

    def _allowed_dependency_labels(self) -> frozenset[str] | None:
        if self.config.allowed_dependency_labels is not None:
            return frozenset(self.config.allowed_dependency_labels)
        return self.allowed_dependency_labels

    def _select_anchor(
        self,
        documents: list[Document],
        token_counts: dict[str, int],
        dependency_scores: dict[str, dict[str, float]],
    ) -> Document:
        return max(
            documents,
            key=lambda doc: (len(dependency_scores.get(doc.docid, {})), token_counts[doc.docid]),
        )

    def _fill_by_dependency(
        self,
        current: list[Document],
        current_tokens: int,
        remaining: dict[str, Document],
        current_group: str,
        token_counts: dict[str, int],
        dependency_scores: dict[str, dict[str, float]],
    ) -> tuple[list[Document], int]:
        while remaining:
            candidates = [
                document
                for document in remaining.values()
                if not current_group or document_group(document) == current_group
            ]
            if not candidates:
                break

            candidate, score = self._best_candidate(
                current,
                candidates,
                current_tokens,
                token_counts,
                dependency_scores,
            )
            if candidate is None or score <= 0:
                break

            current.append(candidate)
            current_tokens += token_counts[candidate.docid]
            del remaining[candidate.docid]

        return current, current_tokens

    def _best_candidate(
        self,
        current: list[Document],
        candidates: list[Document],
        current_tokens: int,
        token_counts: dict[str, int],
        dependency_scores: dict[str, dict[str, float]],
    ) -> tuple[Document | None, float]:
        best_doc: Document | None = None
        best_score = -1.0

        for candidate in candidates:
            candidate_tokens = token_counts[candidate.docid]
            if current_tokens + candidate_tokens > self.config.max_tokens:
                continue

            dep = max(
                dependency_scores.get(existing.docid, {}).get(candidate.docid, 0.0)
                for existing in current
            )
            if dep < self.config.min_dependency_score:
                continue
            capacity_bonus = 1.0 - min(
                candidate_tokens / max(self.config.max_tokens, 1),
                1.0,
            )
            score = dep + 0.05 * capacity_bonus
            if score > best_score:
                best_doc = candidate
                best_score = score

        return best_doc, best_score

    def _fill_by_token_fit(
        self,
        current: list[Document],
        current_tokens: int,
        remaining: dict[str, Document],
        token_counts: dict[str, int],
        dependency_scores: dict[str, dict[str, float]],
    ) -> tuple[list[Document], int]:
        anchor_group = document_group(current[0])

        while (
            remaining
            and current_tokens / max(self.config.max_tokens, 1) < self.token_fit_target_utilization
        ):
            candidates = [
                document
                for document in remaining.values()
                if not anchor_group or document_group(document) == anchor_group
            ]
            if not candidates:
                break

            candidate, score = self._best_token_fit_candidate(
                current,
                candidates,
                current_tokens,
                token_counts,
                dependency_scores,
            )
            if candidate is None or score <= 0:
                break

            current.append(candidate)
            current_tokens += token_counts[candidate.docid]
            del remaining[candidate.docid]

        return current, current_tokens

    def _best_token_fit_candidate(
        self,
        current: list[Document],
        candidates: list[Document],
        current_tokens: int,
        token_counts: dict[str, int],
        dependency_scores: dict[str, dict[str, float]],
    ) -> tuple[Document | None, float]:
        remaining_budget = self.config.max_tokens - current_tokens
        if remaining_budget <= 0:
            return None, -1.0

        anchor_group = document_group(current[0])
        best_doc: Document | None = None
        best_score = -1.0

        for candidate in candidates:
            candidate_tokens = token_counts[candidate.docid]
            if candidate_tokens > remaining_budget:
                continue

            dependency_bonus = max(
                dependency_scores.get(existing.docid, {}).get(candidate.docid, 0.0)
                for existing in current
            )
            same_parent_bonus = (
                1.0 if any(_same_parent(existing, candidate) for existing in current) else 0.0
            )
            same_repo_bonus = 1.0 if anchor_group and anchor_group == document_group(candidate) else 0.0
            fit_score = candidate_tokens / max(remaining_budget, 1)
            redundancy_penalty = (
                max(token_jaccard(existing, candidate) for existing in current)
                if self.use_redundancy_penalty
                else 0.0
            )
            score = (
                0.65 * fit_score
                + 0.20 * dependency_bonus
                + 0.10 * same_parent_bonus
                + 0.08 * same_repo_bonus
                - 0.18 * redundancy_penalty
            )

            if score > best_score:
                best_doc = candidate
                best_score = score

        return best_doc, best_score


class DependencyAwareFullGraphPacker(DependencyAwarePacker):
    pass


class DependencyAwareHardThenTokenFitPacker(DependencyAwarePacker):
    token_fit_fill = True


class DependencyAwareHardThenWeakThenTokenFitPacker(DependencyAwarePacker):
    token_fit_fill = True
    strong_first = True


class DependencyAwareNoSameDirectoryPacker(DependencyAwarePacker):
    excluded_dependency_labels = frozenset({"same_directory"})


class DependencyAwareNoSameRepoPacker(DependencyAwarePacker):
    excluded_dependency_labels = frozenset({"same_repo"})


class DependencyAwareHardOnlyPacker(DependencyAwarePacker):
    excluded_dependency_labels = WEAK_DEPENDENCY_LABELS | SOFT_DEPENDENCY_LABELS


class DependencyAwareHighPrecisionHardOnlyPacker(DependencyAwarePacker):
    allowed_dependency_labels = frozenset(DEFAULT_HIGH_PRECISION_RELATIONS)
    token_fit_fill = True
    strong_first = True


class DependencyAwareHighPrecisionOrderAblationPacker(DependencyAwareHighPrecisionHardOnlyPacker):
    order_mode: str = "dependency"

    def pack(self, documents: list[Document]) -> list[PackedSample]:
        base_samples = DependencyAwareHighPrecisionHardOnlyPacker.pack(self, documents)
        prepared, truncated_by_docid = self._prepare_documents(documents)
        doc_by_id = {document.docid: document for document in prepared}
        samples: list[PackedSample] = []

        for index, sample in enumerate(base_samples):
            ordered_docids = self._reorder_docids(sample.docids, index)
            ordered_documents = [doc_by_id[docid] for docid in ordered_docids if docid in doc_by_id]
            samples.append(
                self._make_sample(
                    index,
                    ordered_documents,
                    self._sample_truncated_tokens(ordered_documents, truncated_by_docid),
                )
            )

        return samples

    def _reorder_docids(self, docids: list[str], sample_index: int) -> list[str]:
        ordered = list(docids)
        if self.order_mode == "reverse":
            return list(reversed(ordered))
        if self.order_mode == "random":
            rng = random.Random(self.config.seed + sample_index)
            rng.shuffle(ordered)
            if len(ordered) > 1 and ordered == docids:
                ordered = ordered[1:] + ordered[:1]
            return ordered
        return ordered


class DependencyAwareHighPrecisionSameDocsRandomOrderPacker(DependencyAwareHighPrecisionOrderAblationPacker):
    order_mode = "random"


class DependencyAwareHighPrecisionSameDocsReverseOrderPacker(DependencyAwareHighPrecisionOrderAblationPacker):
    order_mode = "reverse"


class DependencyAwareSoftRuleOnlyPacker(DependencyAwarePacker):
    allowed_dependency_labels = SOFT_DEPENDENCY_LABELS
    token_fit_fill = True


class DependencyAwareSoftStructureOnlyPacker(DependencyAwareSoftRuleOnlyPacker):
    token_fit_fill = False
    soft_score_mode = "structure_only"


class DependencyAwareHardPlusSoftRulePacker(DependencyAwarePacker):
    allowed_dependency_labels = frozenset(DEFAULT_HIGH_PRECISION_RELATIONS) | SOFT_DEPENDENCY_LABELS
    token_fit_fill = True


class DependencyAwareHardGateSoftFillPacker(DependencyAwarePacker):
    token_fit_fill = True
    hard_labels = frozenset(DEFAULT_HIGH_PRECISION_RELATIONS)
    soft_labels = SOFT_DEPENDENCY_LABELS

    def pack(self, documents: list[Document]) -> list[PackedSample]:
        documents, truncated_by_docid = self._prepare_documents(documents)
        remaining = {document.docid: document for document in documents}
        token_counts = dict(self._prepared_token_counts)
        dependency_edges = self._load_or_build_dependency_edges(documents)
        hard_scores = self._dependency_scores_from_edges_with_allowed(
            dependency_edges,
            self.hard_labels,
        )
        soft_scores = self._dependency_scores_from_edges_with_allowed(
            dependency_edges,
            self.soft_labels,
        )
        combined_scores = self._dependency_scores_from_edges_with_allowed(
            dependency_edges,
            self.hard_labels | self.soft_labels,
        )
        samples: list[PackedSample] = []

        with self._progress_bar(len(documents), "pack") as progress:
            while remaining:
                anchor_scores = hard_scores if any(hard_scores.values()) else combined_scores
                anchor = self._select_anchor(list(remaining.values()), token_counts, anchor_scores)
                del remaining[anchor.docid]
                current = [anchor]
                current_tokens = token_counts[anchor.docid]
                current_group = document_group(anchor)

                current, current_tokens = self._fill_by_dependency(
                    current,
                    current_tokens,
                    remaining,
                    current_group,
                    token_counts,
                    hard_scores,
                )
                current, current_tokens = self._fill_by_dependency(
                    current,
                    current_tokens,
                    remaining,
                    current_group,
                    token_counts,
                    soft_scores,
                )
                current, current_tokens = self._fill_by_token_fit(
                    current,
                    current_tokens,
                    remaining,
                    token_counts,
                    combined_scores,
                )

                samples.append(
                    self._make_sample(
                        len(samples),
                        current,
                        self._sample_truncated_tokens(current, truncated_by_docid),
                    )
                )
                progress.update(len(current))

        return samples

    def _dependency_scores_from_edges_with_allowed(
        self,
        edges: list[DependencyEdge],
        allowed_labels: frozenset[str],
    ) -> dict[str, dict[str, float]]:
        previous = self.config.allowed_dependency_labels
        self.config.allowed_dependency_labels = tuple(allowed_labels)
        try:
            return self._dependency_scores_from_edges(edges)
        finally:
            self.config.allowed_dependency_labels = previous


class DependencyAwareHardGateSoftFillNoRedundancyPacker(DependencyAwareHardGateSoftFillPacker):
    use_redundancy_penalty = False


class DependencyAwareSelectiveHardGateSoftFillPacker(DependencyAwareHardGateSoftFillPacker):
    selective_dependency_threshold: float = 0.18
    token_fit_dependency_threshold: float = 0.05

    def _best_candidate(
        self,
        current: list[Document],
        candidates: list[Document],
        current_tokens: int,
        token_counts: dict[str, int],
        dependency_scores: dict[str, dict[str, float]],
    ) -> tuple[Document | None, float]:
        best_doc: Document | None = None
        best_score = -1.0
        threshold = max(self.config.min_dependency_score, self.selective_dependency_threshold)

        for candidate in candidates:
            candidate_tokens = token_counts[candidate.docid]
            if current_tokens + candidate_tokens > self.config.max_tokens:
                continue

            dep = max(
                dependency_scores.get(existing.docid, {}).get(candidate.docid, 0.0)
                for existing in current
            )
            if dep < threshold:
                continue

            redundancy_penalty = (
                max(token_jaccard(existing, candidate) for existing in current)
                if self.use_redundancy_penalty
                else 0.0
            )
            if self.use_redundancy_penalty and redundancy_penalty >= self.config.redundancy_threshold:
                continue

            capacity_bonus = 1.0 - min(
                candidate_tokens / max(self.config.max_tokens, 1),
                1.0,
            )
            score = dep + 0.05 * capacity_bonus - 0.22 * redundancy_penalty
            if score > best_score:
                best_doc = candidate
                best_score = score

        return best_doc, best_score

    def _best_token_fit_candidate(
        self,
        current: list[Document],
        candidates: list[Document],
        current_tokens: int,
        token_counts: dict[str, int],
        dependency_scores: dict[str, dict[str, float]],
    ) -> tuple[Document | None, float]:
        remaining_budget = self.config.max_tokens - current_tokens
        if remaining_budget <= 0:
            return None, -1.0

        anchor_group = document_group(current[0])
        best_doc: Document | None = None
        best_score = -1.0

        for candidate in candidates:
            candidate_tokens = token_counts[candidate.docid]
            if candidate_tokens > remaining_budget:
                continue

            dependency_bonus = max(
                dependency_scores.get(existing.docid, {}).get(candidate.docid, 0.0)
                for existing in current
            )
            same_parent_bonus = (
                1.0 if any(_same_parent(existing, candidate) for existing in current) else 0.0
            )
            if (
                dependency_bonus < self.token_fit_dependency_threshold
                and same_parent_bonus <= 0.0
            ):
                continue

            redundancy_penalty = (
                max(token_jaccard(existing, candidate) for existing in current)
                if self.use_redundancy_penalty
                else 0.0
            )
            if self.use_redundancy_penalty and redundancy_penalty >= self.config.redundancy_threshold:
                continue

            same_repo_bonus = 1.0 if anchor_group and anchor_group == document_group(candidate) else 0.0
            fit_score = candidate_tokens / max(remaining_budget, 1)
            score = (
                0.52 * fit_score
                + 0.32 * dependency_bonus
                + 0.12 * same_parent_bonus
                + 0.06 * same_repo_bonus
                - 0.25 * redundancy_penalty
            )

            if score > best_score:
                best_doc = candidate
                best_score = score

        return best_doc, best_score


class DependencyAwareSelectiveHardGateSoftFillNoRedundancyPacker(
    DependencyAwareSelectiveHardGateSoftFillPacker
):
    use_redundancy_penalty = False


class DependencyAwareStrictHardGateSoftFillPacker(
    DependencyAwareSelectiveHardGateSoftFillPacker
):
    """Selective hard/soft packing without same-directory gate bypasses."""

    def _best_token_fit_candidate(
        self,
        current: list[Document],
        candidates: list[Document],
        current_tokens: int,
        token_counts: dict[str, int],
        dependency_scores: dict[str, dict[str, float]],
    ) -> tuple[Document | None, float]:
        remaining_budget = self.config.max_tokens - current_tokens
        if remaining_budget <= 0:
            return None, -1.0

        best_doc: Document | None = None
        best_score = -1.0
        for candidate in candidates:
            candidate_tokens = token_counts[candidate.docid]
            if candidate_tokens > remaining_budget:
                continue
            dependency_bonus = max(
                dependency_scores.get(existing.docid, {}).get(candidate.docid, 0.0)
                for existing in current
            )
            if dependency_bonus < self.token_fit_dependency_threshold:
                continue
            redundancy_penalty = (
                max(token_jaccard(existing, candidate) for existing in current)
                if self.use_redundancy_penalty
                else 0.0
            )
            if self.use_redundancy_penalty and redundancy_penalty >= self.config.redundancy_threshold:
                continue
            fit_score = candidate_tokens / max(remaining_budget, 1)
            score = (
                0.62 * fit_score
                + 0.38 * dependency_bonus
                - 0.25 * redundancy_penalty
            )
            if score > best_score:
                best_doc = candidate
                best_score = score
        return best_doc, best_score


class DependencyAwareHardGateSemanticFillPacker(DependencyAwarePacker):
    token_fit_fill = True
    hard_labels = frozenset(DEFAULT_HIGH_PRECISION_RELATIONS)

    def pack(self, documents: list[Document]) -> list[PackedSample]:
        documents, truncated_by_docid = self._prepare_documents(documents)
        remaining = {document.docid: document for document in documents}
        token_counts = dict(self._prepared_token_counts)
        dependency_edges = self._load_or_build_dependency_edges(documents)
        hard_scores = self._dependency_scores_from_edges_with_allowed(
            dependency_edges,
            self.hard_labels,
        )
        semantic_index = TfidfIndex(
            documents,
            show_progress=self.config.show_progress,
            progress_desc=f"{self.config.method}: TF-IDF index",
            progress_position=self.config.progress_position,
        )
        doc_indices = {document.docid: index for index, document in enumerate(documents)}
        samples: list[PackedSample] = []

        with self._progress_bar(len(documents), "pack") as progress:
            while remaining:
                anchor = self._select_anchor(list(remaining.values()), token_counts, hard_scores)
                del remaining[anchor.docid]
                current = [anchor]
                current_tokens = token_counts[anchor.docid]
                current_group = document_group(anchor)

                current, current_tokens = self._fill_by_dependency(
                    current,
                    current_tokens,
                    remaining,
                    current_group,
                    token_counts,
                    hard_scores,
                )
                current, current_tokens = self._fill_by_semantic(
                    current,
                    current_tokens,
                    remaining,
                    current_group,
                    token_counts,
                    semantic_index,
                    doc_indices,
                )
                current, current_tokens = self._fill_by_token_fit(
                    current,
                    current_tokens,
                    remaining,
                    token_counts,
                    hard_scores,
                )

                samples.append(
                    self._make_sample(
                        len(samples),
                        current,
                        self._sample_truncated_tokens(current, truncated_by_docid),
                    )
                )
                progress.update(len(current))

        return samples

    def _dependency_scores_from_edges_with_allowed(
        self,
        edges: list[DependencyEdge],
        allowed_labels: frozenset[str],
    ) -> dict[str, dict[str, float]]:
        previous = self.config.allowed_dependency_labels
        self.config.allowed_dependency_labels = tuple(allowed_labels)
        try:
            return self._dependency_scores_from_edges(edges)
        finally:
            self.config.allowed_dependency_labels = previous

    def _fill_by_semantic(
        self,
        current: list[Document],
        current_tokens: int,
        remaining: dict[str, Document],
        current_group: str,
        token_counts: dict[str, int],
        semantic_index: TfidfIndex,
        doc_indices: dict[str, int],
    ) -> tuple[list[Document], int]:
        while remaining:
            candidates = [
                document
                for document in remaining.values()
                if not current_group or document_group(document) == current_group
            ]
            if not candidates:
                break

            candidate, score = self._best_semantic_candidate(
                current,
                candidates,
                current_tokens,
                token_counts,
                semantic_index,
                doc_indices,
            )
            if candidate is None or score < self.config.min_similarity_score:
                break

            current.append(candidate)
            current_tokens += token_counts[candidate.docid]
            del remaining[candidate.docid]

        return current, current_tokens

    def _best_semantic_candidate(
        self,
        current: list[Document],
        candidates: list[Document],
        current_tokens: int,
        token_counts: dict[str, int],
        semantic_index: TfidfIndex,
        doc_indices: dict[str, int],
    ) -> tuple[Document | None, float]:
        best_doc: Document | None = None
        best_score = -1.0
        current_indices = [doc_indices[document.docid] for document in current]

        if self.config.candidate_pool_size > 0 and len(candidates) > self.config.candidate_pool_size:
            anchor_index = current_indices[0]
            candidates = sorted(
                candidates,
                key=lambda candidate: semantic_index.cosine(
                    anchor_index,
                    doc_indices[candidate.docid],
                ),
                reverse=True,
            )[: self.config.candidate_pool_size]

        for candidate in candidates:
            candidate_tokens = token_counts[candidate.docid]
            if current_tokens + candidate_tokens > self.config.max_tokens:
                continue

            candidate_index = doc_indices[candidate.docid]
            similarities = [
                semantic_index.cosine(candidate_index, existing_index)
                for existing_index in current_indices
            ]
            anchor_similarity = similarities[0] if similarities else 0.0
            avg_similarity = sum(similarities) / max(len(similarities), 1)
            max_similarity = max(similarities) if similarities else 0.0
            fit_after = (current_tokens + candidate_tokens) / max(self.config.max_tokens, 1)
            fit_bonus = 1.0 - abs(0.9 - min(fit_after, 1.0))
            redundancy_penalty = max(0.0, max_similarity - self.config.redundancy_threshold)
            score = (
                0.72 * anchor_similarity
                + 0.28 * avg_similarity
                + 0.04 * fit_bonus
                - 0.30 * redundancy_penalty
            )
            if score > best_score:
                best_doc = candidate
                best_score = score

        return best_doc, best_score


class DependencyAwareTargetMotifPacker(DependencyAwarePacker):
    """Pack target-centred dependency motifs plus a shared semantic background.

    Every treatment motif contains one to three directed predecessors followed
    by their target.  Motifs are kept intact while best-fit packing combines
    multiple motifs from the same repository.  Documents that cannot enter a
    high-confidence motif are packed separately with the semantic baseline;
    unrelated background documents are therefore never inserted into a motif.
    """

    allowed_dependency_labels = frozenset(
        {
            "import_relation",
            "test_source_relation",
        }
    )
    max_supports_per_target: int = 3

    def pack(self, documents: list[Document]) -> list[PackedSample]:
        documents, truncated_by_docid = self._prepare_documents(documents)
        token_counts = dict(self._prepared_token_counts)
        doc_by_id = {document.docid: document for document in documents}
        edges = self._load_or_build_dependency_edges(documents)
        dependency_scores = self._dependency_scores_from_edges(edges)
        motifs = self._build_target_motifs(
            documents,
            token_counts,
            dependency_scores,
        )
        motif_docids = {
            docid
            for motif in motifs
            for docid in motif
        }
        motif_windows = self._pack_motifs_by_group(
            motifs,
            doc_by_id,
            token_counts,
        )

        samples: list[PackedSample] = []
        for docids, motif_count in motif_windows:
            window_documents = [doc_by_id[docid] for docid in docids]
            sample = self._make_sample(
                len(samples),
                window_documents,
                self._sample_truncated_tokens(window_documents, truncated_by_docid),
            )
            sample.stats.update(
                {
                    "window_role": "dependency_motif",
                    "motif_count": motif_count,
                    "motif_doc_ratio": 1.0,
                }
            )
            samples.append(sample)

        residual_documents = [
            document
            for document in documents
            if document.docid not in motif_docids
        ]
        if residual_documents:
            background_config = PackingConfig(
                method="semantic",
                max_tokens=self.config.max_tokens,
                seed=self.config.seed,
                min_similarity_score=self.config.min_similarity_score,
                candidate_pool_size=self.config.candidate_pool_size,
                redundancy_threshold=self.config.redundancy_threshold,
                tokenizer_name=self.config.tokenizer_name,
                tokenizer_local_files_only=self.config.tokenizer_local_files_only,
                tokenizer_trust_remote_code=self.config.tokenizer_trust_remote_code,
                show_progress=self.config.show_progress,
                progress_position=self.config.progress_position,
                intra_method_workers=self.config.intra_method_workers,
            )
            background_samples = SemanticPacker(background_config).pack(residual_documents)
            for background in background_samples:
                window_documents = [doc_by_id[docid] for docid in background.docids]
                sample = self._make_sample(
                    len(samples),
                    window_documents,
                    self._sample_truncated_tokens(window_documents, truncated_by_docid),
                )
                sample.stats.update(
                    {
                        "window_role": "semantic_background",
                        "motif_count": 0,
                        "motif_doc_ratio": 0.0,
                    }
                )
                samples.append(sample)

        packed_docids = [docid for sample in samples for docid in sample.docids]
        if len(packed_docids) != len(documents) or len(set(packed_docids)) != len(documents):
            raise RuntimeError(
                "target motif packing must preserve every prepared document exactly once"
            )
        return samples

    def _build_target_motifs(
        self,
        documents: list[Document],
        token_counts: dict[str, int],
        dependency_scores: dict[str, dict[str, float]],
    ) -> list[tuple[str, ...]]:
        doc_by_id = {document.docid: document for document in documents}
        incoming: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for source_docid, targets in dependency_scores.items():
            source = doc_by_id.get(source_docid)
            if source is None:
                continue
            for target_docid, score in targets.items():
                target = doc_by_id.get(target_docid)
                if target is None or source_docid == target_docid:
                    continue
                if document_group(source) != document_group(target):
                    continue
                incoming[target_docid].append((source_docid, score))

        target_order = sorted(
            incoming,
            key=lambda target_docid: (
                len(incoming[target_docid]),
                sum(score for _, score in incoming[target_docid]),
                token_counts[target_docid],
                target_docid,
            ),
            reverse=True,
        )
        remaining = {document.docid for document in documents}
        motifs: list[tuple[str, ...]] = []

        for target_docid in target_order:
            if target_docid not in remaining:
                continue
            target_tokens = token_counts[target_docid]
            ranked_sources = sorted(
                (
                    (source_docid, score)
                    for source_docid, score in incoming[target_docid]
                    if source_docid in remaining
                ),
                key=lambda item: (
                    item[1] / max(token_counts[item[0]], 1),
                    item[1],
                    -token_counts[item[0]],
                    item[0],
                ),
                reverse=True,
            )
            supports: list[str] = []
            motif_tokens = target_tokens
            for source_docid, _ in ranked_sources:
                source_tokens = token_counts[source_docid]
                if motif_tokens + source_tokens > self.config.max_tokens:
                    continue
                supports.append(source_docid)
                motif_tokens += source_tokens
                if len(supports) >= self.max_supports_per_target:
                    break

            if not supports:
                continue
            motif = tuple([*supports, target_docid])
            motifs.append(motif)
            remaining.difference_update(motif)

        return motifs

    def _pack_motifs_by_group(
        self,
        motifs: list[tuple[str, ...]],
        doc_by_id: dict[str, Document],
        token_counts: dict[str, int],
    ) -> list[tuple[tuple[str, ...], int]]:
        motifs_by_group: dict[str, list[tuple[tuple[str, ...], int]]] = defaultdict(list)
        for motif in motifs:
            target = doc_by_id[motif[-1]]
            motif_tokens = sum(token_counts[docid] for docid in motif) + 2 * max(
                len(motif) - 1,
                0,
            )
            motifs_by_group[document_group(target)].append((motif, motif_tokens))

        packed: list[tuple[tuple[str, ...], int]] = []
        for group in sorted(motifs_by_group):
            group_motifs = sorted(
                motifs_by_group[group],
                key=lambda item: (item[1], item[0]),
                reverse=True,
            )
            bins: list[tuple[int, list[str], int]] = []
            for motif, motif_tokens in group_motifs:
                best_index: int | None = None
                best_used = -1
                for index, (used_tokens, _, _) in enumerate(bins):
                    combined_tokens = used_tokens + motif_tokens + 2
                    if combined_tokens <= self.config.max_tokens and used_tokens > best_used:
                        best_index = index
                        best_used = used_tokens
                if best_index is None:
                    bins.append((motif_tokens, list(motif), 1))
                    continue
                used_tokens, docids, motif_count = bins[best_index]
                docids.extend(motif)
                bins[best_index] = (
                    used_tokens + motif_tokens + 2,
                    docids,
                    motif_count + 1,
                )

            packed.extend((tuple(docids), motif_count) for _, docids, motif_count in bins)

        return packed


class DependencyAwareHardPlusSoftOrderAblationPacker(DependencyAwareHardGateSoftFillPacker):
    order_mode: str = "dependency"

    def pack(self, documents: list[Document]) -> list[PackedSample]:
        base_samples = DependencyAwareHardGateSoftFillPacker.pack(self, documents)
        prepared, truncated_by_docid = self._prepare_documents(documents)
        doc_by_id = {document.docid: document for document in prepared}
        samples: list[PackedSample] = []

        for index, sample in enumerate(base_samples):
            ordered_docids = self._reorder_docids(sample.docids, index)
            ordered_documents = [doc_by_id[docid] for docid in ordered_docids if docid in doc_by_id]
            samples.append(
                self._make_sample(
                    index,
                    ordered_documents,
                    self._sample_truncated_tokens(ordered_documents, truncated_by_docid),
                )
            )

        return samples

    def _reorder_docids(self, docids: list[str], sample_index: int) -> list[str]:
        ordered = list(docids)
        if self.order_mode == "reverse":
            return list(reversed(ordered))
        if self.order_mode == "random":
            rng = random.Random(self.config.seed + sample_index)
            rng.shuffle(ordered)
            if len(ordered) > 1 and ordered == docids:
                ordered = ordered[1:] + ordered[:1]
            return ordered
        return ordered


class DependencyAwareHardPlusSoftSameDocsRandomOrderPacker(
    DependencyAwareHardPlusSoftOrderAblationPacker
):
    order_mode = "random"


class DependencyAwareHardPlusSoftSameDocsReverseOrderPacker(
    DependencyAwareHardPlusSoftOrderAblationPacker
):
    order_mode = "reverse"


def _same_parent(left: Document, right: Document) -> bool:
    left_group = document_group(left)
    return bool(left_group and left_group == document_group(right) and left.parent == right.parent)


def same_repo_candidates(anchor: Document, candidates: Iterable[Document]) -> list[Document]:
    anchor_group = document_group(anchor)
    if not anchor_group:
        return list(candidates)
    return [candidate for candidate in candidates if document_group(candidate) == anchor_group]


def document_group(document: Document) -> str:
    for key in ("repo", "collection", "document_set", "dataset"):
        value = str(document.metadata.get(key, "")).strip()
        if value:
            return value
    return ""


def average_dependency_score(
    documents: list[Document],
    weights: dict[str, float] | None = None,
) -> float:
    if len(documents) < 2:
        return 0.0

    total = 0.0
    count = 0
    for i, source in enumerate(documents):
        for j, target in enumerate(documents):
            if i == j:
                continue
            total += dependency_score(source, target, weights or DEFAULT_WEIGHTS).score
            count += 1
    return total / max(count, 1)


def format_document_for_window(document: Document) -> str:
    return f"<doc id=\"{document.docid}\" path=\"{document.path}\">\n{document.content}\n</doc>"


def _fit_documents_to_context(
    documents: list[Document],
    max_tokens: int,
) -> tuple[list[Document], int]:
    """Apply a final real-tokenizer fit after document wrappers are joined.

    Packing heuristics use cached per-document token counts for speed. BPE
    boundaries can nevertheless add a few tokens when wrapped documents are
    concatenated. Trim the longest document minimally so the serialized sample
    itself, rather than the estimate, is guaranteed to fit.
    """

    fitted = list(documents)
    truncated_total = 0
    for _ in range(32):
        content = "\n\n".join(format_document_for_window(doc) for doc in fitted)
        token_count = count_tokens(content)
        if token_count <= max_tokens:
            return fitted, truncated_total

        overflow = token_count - max_tokens
        longest_index = max(
            range(len(fitted)),
            key=lambda index: count_tokens(fitted[index].content),
        )
        longest = fitted[longest_index]
        content_tokens = count_tokens(longest.content)
        keep_tokens = content_tokens - overflow - 4
        if keep_tokens < 1:
            raise RuntimeError(
                f"cannot fit wrapped documents without removing document {longest.docid}"
            )
        content, truncated = truncate_to_tokens(longest.content, keep_tokens)
        if truncated <= 0:
            raise RuntimeError(
                f"failed to reduce wrapped document {longest.docid}"
            )
        fitted[longest_index] = Document(longest.docid, content, longest.metadata)
        truncated_total += truncated

    raise RuntimeError("failed to fit wrapped documents after 32 truncation attempts")


def document_window_tokens(document: Document) -> int:
    return count_tokens(format_document_for_window(document))


def truncate_document_for_window(document: Document, max_tokens: int) -> tuple[Document, int]:
    prepared, overflow, _ = _prepare_document_for_window(document, max_tokens)
    return prepared, overflow


def _prepare_document_for_window(
    document: Document,
    max_tokens: int,
) -> tuple[Document, int, int]:
    original_tokens = document_window_tokens(document)
    if original_tokens <= max_tokens:
        return document, 0, original_tokens

    empty_document = Document(document.docid, "", document.metadata)
    wrapper_tokens = count_tokens(format_document_for_window(empty_document))
    content_budget = max(max_tokens - wrapper_tokens, 1)
    content, overflow = truncate_to_tokens(document.content, content_budget)
    prepared = Document(document.docid, content, document.metadata)
    return prepared, overflow, document_window_tokens(prepared)


def average_semantic_metrics(documents: list[Document]) -> tuple[float, float]:
    if len(documents) < 2:
        return 0.0, 0.0

    total = 0.0
    redundant = 0
    count = 0
    for i, source in enumerate(documents):
        for target in documents[i + 1 :]:
            similarity = token_jaccard(source, target)
            total += similarity
            if similarity >= 0.72:
                redundant += 1
            count += 1
    return total / max(count, 1), redundant / max(count, 1)


def _soft_structure_only_score(edge: DependencyEdge) -> float:
    features = _merged_soft_features(edge.metadata.get("soft_features", {}))
    if not features:
        return 0.0
    gate_hits = edge.metadata.get("soft_gate_hits", [])
    if not isinstance(gate_hits, list) or not gate_hits:
        gate_hits = [
            key
            for key in (
                "shared_symbol_score",
                "path_module_score",
                "role_transition_prior",
                "section_or_file_proximity",
            )
            if float(features.get(key, 0.0)) > 0.0
        ]
        if not gate_hits:
            return 0.0

    shared_symbol = float(features.get("shared_symbol_score", 0.0))
    path_module = float(features.get("path_module_score", 0.0))
    role_transition = float(features.get("role_transition_prior", 0.0))
    proximity = float(features.get("section_or_file_proximity", 0.0))
    redundancy = float(features.get("redundancy_penalty", 0.0))
    score = (
        0.34 * shared_symbol
        + 0.26 * path_module
        + 0.22 * role_transition
        + 0.18 * proximity
        - 0.18 * redundancy
    )
    return max(0.0, min(1.0, score))


def _merged_soft_features(raw_features: object) -> dict[str, float]:
    if isinstance(raw_features, dict):
        return {
            str(key): float(value)
            for key, value in raw_features.items()
            if isinstance(value, (int, float))
        }
    if not isinstance(raw_features, list):
        return {}

    merged: dict[str, float] = {}
    for item in raw_features:
        if not isinstance(item, dict):
            continue
        for key, value in item.items():
            if not isinstance(value, (int, float)):
                continue
            feature = str(key)
            merged[feature] = max(merged.get(feature, 0.0), float(value))
    return merged


def available_packing_methods() -> tuple[str, ...]:
    return tuple(sorted(_packer_registry()))


def build_packer(config: PackingConfig) -> BasePacker:
    packers = _packer_registry()
    try:
        return packers[config.method](config)
    except KeyError as exc:
        available = ", ".join(sorted(packers))
        raise ValueError(f"Unknown packing method '{config.method}'. Available: {available}") from exc


def _packer_registry() -> dict[str, type[BasePacker]]:
    return {
        "random": RandomPacker,
        "length_aware": LengthAwarePacker,
        "same_repo": SameRepoPacker,
        "bm25": BM25Packer,
        "semantic": SemanticPacker,
        "dependency_aware_full_graph": DependencyAwareFullGraphPacker,
        "dependency_aware_hard_then_token_fit": DependencyAwareHardThenTokenFitPacker,
        "dependency_aware_hard_then_weak_then_token_fit": DependencyAwareHardThenWeakThenTokenFitPacker,
        "dependency_aware_hard_only": DependencyAwareHardOnlyPacker,
        "dependency_aware_high_precision_hard_only": DependencyAwareHighPrecisionHardOnlyPacker,
        "dependency_aware_high_precision_same_docs_random_order": (
            DependencyAwareHighPrecisionSameDocsRandomOrderPacker
        ),
        "dependency_aware_high_precision_same_docs_reverse_order": (
            DependencyAwareHighPrecisionSameDocsReverseOrderPacker
        ),
        "dependency_aware_soft_rule_only": DependencyAwareSoftRuleOnlyPacker,
        "dependency_aware_soft_structure_only": DependencyAwareSoftStructureOnlyPacker,
        "dependency_aware_hard_plus_soft_rule": DependencyAwareHardPlusSoftRulePacker,
        "dependency_aware_hard_gate_semantic_fill": DependencyAwareHardGateSemanticFillPacker,
        "dependency_aware_target_motif": DependencyAwareTargetMotifPacker,
        "dependency_aware_hard_gate_soft_fill": DependencyAwareHardGateSoftFillPacker,
        "dependency_aware_hard_gate_soft_fill_no_redundancy": (
            DependencyAwareHardGateSoftFillNoRedundancyPacker
        ),
        "dependency_aware_selective_hard_gate_soft_fill": (
            DependencyAwareSelectiveHardGateSoftFillPacker
        ),
        "dependency_aware_selective_hard_gate_soft_fill_no_redundancy": (
            DependencyAwareSelectiveHardGateSoftFillNoRedundancyPacker
        ),
        "dependency_aware_strict_hard_gate_soft_fill": (
            DependencyAwareStrictHardGateSoftFillPacker
        ),
        "dependency_aware_hard_plus_soft_same_docs_random_order": (
            DependencyAwareHardPlusSoftSameDocsRandomOrderPacker
        ),
        "dependency_aware_hard_plus_soft_same_docs_reverse_order": (
            DependencyAwareHardPlusSoftSameDocsReverseOrderPacker
        ),
    }
