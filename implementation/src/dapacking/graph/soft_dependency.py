from __future__ import annotations

import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlparse

from tqdm.auto import tqdm

from dapacking.packing.bm25 import BM25Index
from dapacking.data.documents import Document
from dapacking.graph.edges import DependencyEdge
from dapacking.packing.semantic import TfidfIndex
from dapacking.utils.tokenization import tokenize


SOFT_RULE_LABEL = "soft_rule_dependency"
DEFAULT_STRUCTURE_GATE_THRESHOLDS = {
    "shared_symbol_score": 0.05,
    "path_module_score": 0.05,
    "role_transition_prior": 0.50,
    "section_or_file_proximity": 0.35,
}


@dataclass(frozen=True)
class SoftDependencyConfig:
    bm25_weight: float = 0.22
    tfidf_weight: float = 0.2
    shared_symbol_weight: float = 0.22
    path_module_weight: float = 0.14
    role_transition_weight: float = 0.1
    proximity_weight: float = 0.12
    redundancy_weight: float = 0.18
    min_soft_score: float = 0.18
    top_k_per_target: int = 8
    candidate_pool_size: int = 120
    candidate_scan_limit: int = 320
    same_group_only: bool = True
    require_positive_channels: int = 2
    require_structure_gate: bool = True
    structure_gate_thresholds: dict[str, float] | None = None

    @classmethod
    def from_mapping(cls, values: dict[str, object] | None) -> "SoftDependencyConfig":
        if not values:
            return cls()
        field_names = cls.__dataclass_fields__.keys()
        kwargs = {key: values[key] for key in field_names if key in values}
        return cls(**kwargs)  # type: ignore[arg-type]

    @property
    def positive_weight_sum(self) -> float:
        return (
            self.bm25_weight
            + self.tfidf_weight
            + self.shared_symbol_weight
            + self.path_module_weight
            + self.role_transition_weight
            + self.proximity_weight
        )


def build_soft_dependency_edges(
    documents: list[Document],
    config: SoftDependencyConfig | None = None,
    workers: int = 1,
    show_progress: bool = False,
    progress_desc: str = "soft dependency groups",
) -> list[DependencyEdge]:
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")

    config = config or SoftDependencyConfig()
    edges: list[DependencyEdge] = []
    group_documents_list = list(_group_documents(documents, config).values())
    if workers > 1 and len(group_documents_list) > 1:
        jobs = [(group_documents, config) for group_documents in group_documents_list]
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
            futures = {
                executor.submit(_group_soft_edges_job, job): (
                    index,
                    _group_job_label(job[0]),
                    len(job[0]),
                )
                for index, job in enumerate(jobs)
            }
            ordered_results: list[list[DependencyEdge] | None] = [None] * len(jobs)
            with tqdm(
                total=len(jobs),
                desc=progress_desc,
                unit="group",
                disable=not show_progress,
                dynamic_ncols=True,
                mininterval=1.0,
            ) as progress:
                for future in as_completed(futures):
                    index, group_label, document_count = futures[future]
                    try:
                        ordered_results[index] = future.result()
                    except Exception as exc:
                        for pending in futures:
                            pending.cancel()
                        raise RuntimeError(
                            "soft dependency construction failed for "
                            f"group={group_label!r} documents={document_count}"
                        ) from exc
                    progress.update()
            for group_edges in ordered_results:
                if group_edges:
                    edges.extend(group_edges)
        return edges

    for group_documents in tqdm(
        group_documents_list,
        desc=progress_desc,
        unit="group",
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
    ):
        if len(group_documents) < 2:
            continue
        group_label = _group_job_label(group_documents)
        try:
            edges.extend(_group_soft_edges(group_documents, config))
        except Exception as exc:
            raise RuntimeError(
                "soft dependency construction failed for "
                f"group={group_label!r} documents={len(group_documents)}"
            ) from exc
    return edges


def _group_soft_edges_job(
    job: tuple[list[Document], SoftDependencyConfig],
) -> list[DependencyEdge]:
    documents, config = job
    if len(documents) < 2:
        return []
    return _group_soft_edges(documents, config)


def _group_soft_edges(
    documents: list[Document],
    config: SoftDependencyConfig,
) -> list[DependencyEdge]:
    bm25 = BM25Index(documents)
    tfidf = TfidfIndex(documents)
    doc_indices = {document.docid: index for index, document in enumerate(documents)}
    symbols = {document.docid: _document_symbols(document) for document in documents}
    semantic_terms = {document.docid: _semantic_terms(document) for document in documents}
    token_postings = _token_postings(bm25.term_freqs)
    symbol_postings = _set_postings(symbols)
    path_symbols = {document.docid: _path_symbols(document.path) for document in documents}
    path_postings = _set_postings(path_symbols)
    parent_postings = _metadata_postings(documents, "parent")
    document_id_postings = _document_id_postings(documents)
    source_type_postings = _metadata_postings(documents, "source_type")
    edges: list[DependencyEdge] = []

    for target in documents:
        ranked: list[tuple[float, Document, dict[str, float]]] = []
        target_index = doc_indices[target.docid]
        target_query_terms = Counter(tokenize(f"{target.path} {target.content}"))
        candidate_indices = _candidate_source_indices(
            documents,
            target,
            target_index,
            target_query_terms,
            token_postings,
            symbols[target.docid],
            symbol_postings,
            path_symbols[target.docid],
            path_postings,
            parent_postings,
            document_id_postings,
            source_type_postings,
            config,
        )
        bm25_raw_by_source = {
            source_index: bm25.score_terms(target_query_terms, source_index)
            for source_index in candidate_indices
        }
        max_bm25 = max(bm25_raw_by_source.values(), default=0.0)

        for source_index in candidate_indices:
            source = documents[source_index]
            bm25_raw = bm25_raw_by_source[source_index]
            features = {
                "bm25_score": _safe_ratio(bm25_raw, max_bm25),
                "tfidf_score": tfidf.cosine(source_index, target_index),
                "shared_symbol_score": _shared_symbol_score(
                    symbols[source.docid],
                    symbols[target.docid],
                ),
                "path_module_score": _path_module_score(source, target),
                "role_transition_prior": _role_transition_prior(source, target),
                "section_or_file_proximity": _section_or_file_proximity(source, target),
                "redundancy_penalty": _cached_token_jaccard(
                    semantic_terms[source.docid],
                    semantic_terms[target.docid],
                ),
            }
            positive_channels = sum(
                1
                for key, value in features.items()
                if key != "redundancy_penalty" and value > 0.0
            )
            if positive_channels < config.require_positive_channels:
                continue
            gate_hits = _structure_gate_hits(features, config)
            if config.require_structure_gate and not gate_hits:
                continue
            score = _soft_score(features, config)
            if score < config.min_soft_score:
                continue
            ranked.append((score, source, features | {"structure_gate_count": float(len(gate_hits))}))

        ranked.sort(key=lambda item: item[0], reverse=True)
        if config.candidate_pool_size > 0:
            ranked = ranked[: config.candidate_pool_size]
        if config.top_k_per_target > 0:
            ranked = ranked[: config.top_k_per_target]

        for score, source, features in ranked:
            gate_hits = _structure_gate_hits(features, config)
            edges.append(_make_soft_edge(source, target, score, features, gate_hits))

    return edges


def _candidate_source_indices(
    documents: list[Document],
    target: Document,
    target_index: int,
    target_query_terms: Counter[str],
    token_postings: dict[str, list[int]],
    target_symbols: set[str],
    symbol_postings: dict[str, list[int]],
    target_path_symbols: set[str],
    path_postings: dict[str, list[int]],
    parent_postings: dict[str, list[int]],
    document_id_postings: dict[str, list[int]],
    source_type_postings: dict[str, list[int]],
    config: SoftDependencyConfig,
) -> list[int]:
    if len(documents) <= config.candidate_scan_limit:
        return [index for index in range(len(documents)) if index != target_index]

    scores: Counter[int] = Counter()
    for rank, (term, _count) in enumerate(target_query_terms.most_common(96)):
        postings = token_postings.get(term, [])
        if len(postings) > max(len(documents) // 2, 1):
            continue
        for source_index in postings:
            if source_index != target_index:
                scores[source_index] += 1.0 / (rank + 1)

    for symbol in target_symbols:
        for source_index in symbol_postings.get(symbol, []):
            if source_index != target_index:
                scores[source_index] += 3.0

    for symbol in target_path_symbols:
        for source_index in path_postings.get(symbol, []):
            if source_index != target_index:
                scores[source_index] += 1.5

    parent = target.metadata.get("parent")
    if parent:
        for source_index in parent_postings.get(str(parent), []):
            if source_index != target_index:
                scores[source_index] += 1.0

    document_id = _document_id(target)
    if document_id:
        for source_index in document_id_postings.get(document_id, []):
            if source_index != target_index:
                scores[source_index] += 2.0

    for source_type in _likely_source_types_for_target(target.source_type):
        for source_index in source_type_postings.get(source_type, []):
            if source_index != target_index:
                scores[source_index] += 0.75

    limit = max(config.candidate_scan_limit, config.candidate_pool_size * 4, config.top_k_per_target * 12)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return [source_index for source_index, _score in ranked]


def _soft_score(features: dict[str, float], config: SoftDependencyConfig) -> float:
    raw = (
        config.bm25_weight * features["bm25_score"]
        + config.tfidf_weight * features["tfidf_score"]
        + config.shared_symbol_weight * features["shared_symbol_score"]
        + config.path_module_weight * features["path_module_score"]
        + config.role_transition_weight * features["role_transition_prior"]
        + config.proximity_weight * features["section_or_file_proximity"]
        - config.redundancy_weight * features["redundancy_penalty"]
    )
    return round(max(0.0, min(1.0, raw / max(config.positive_weight_sum, 1e-12))), 6)


def _structure_gate_hits(
    features: dict[str, float],
    config: SoftDependencyConfig,
) -> list[str]:
    thresholds = config.structure_gate_thresholds or DEFAULT_STRUCTURE_GATE_THRESHOLDS
    return [
        feature
        for feature, threshold in thresholds.items()
        if features.get(feature, 0.0) >= float(threshold)
    ]


def _make_soft_edge(
    source: Document,
    target: Document,
    score: float,
    features: dict[str, float],
    gate_hits: list[str],
) -> DependencyEdge:
    return DependencyEdge(
        source_docid=source.docid,
        target_docid=target.docid,
        relation=SOFT_RULE_LABEL,
        weight=score,
        metadata={
            "repo": source.repo or target.repo,
            "collection": source.collection or target.collection,
            "source_path": source.path,
            "target_path": target.path,
            "source_document_id": source.metadata.get("document_id", ""),
            "target_document_id": target.metadata.get("document_id", ""),
            "source_url": source.metadata.get("url", ""),
            "target_url": target.metadata.get("url", ""),
            "labels": [SOFT_RULE_LABEL],
            "soft_features": {key: round(value, 6) for key, value in features.items()},
            "soft_gate_hits": gate_hits,
            "structure_gated": bool(gate_hits),
        },
    )


def _group_documents(
    documents: list[Document],
    config: SoftDependencyConfig,
) -> dict[str, list[Document]]:
    groups: dict[str, list[Document]] = defaultdict(list)
    if not config.same_group_only:
        groups["__all__"] = list(documents)
        return groups
    for document in documents:
        groups[_document_group_key(document)].append(document)
    return groups


def _document_group_key(document: Document) -> str:
    for key in ("repo", "collection", "document_set", "dataset"):
        value = str(document.metadata.get(key, "")).strip()
        if value:
            return value
    return "__unknown__"


def _group_job_label(documents: list[Document]) -> str:
    if not documents:
        return "__empty__"
    return _document_group_key(documents[0])


def _token_postings(term_freqs: list[Counter[str]]) -> dict[str, list[int]]:
    postings: dict[str, list[int]] = defaultdict(list)
    for index, freqs in enumerate(term_freqs):
        for term in freqs:
            postings[term].append(index)
    return postings


def _set_postings(values_by_docid: dict[str, set[str]]) -> dict[str, list[int]]:
    postings: dict[str, list[int]] = defaultdict(list)
    for index, values in enumerate(values_by_docid.values()):
        for value in values:
            postings[value.lower()].append(index)
    return postings


def _metadata_postings(documents: list[Document], key: str) -> dict[str, list[int]]:
    postings: dict[str, list[int]] = defaultdict(list)
    for index, document in enumerate(documents):
        value = document.metadata.get(key)
        if value:
            postings[str(value)].append(index)
    return postings


def _document_id_postings(documents: list[Document]) -> dict[str, list[int]]:
    postings: dict[str, list[int]] = defaultdict(list)
    for index, document in enumerate(documents):
        document_id = _document_id(document)
        if document_id:
            postings[document_id].append(index)
    return postings


def _likely_source_types_for_target(target_type: str) -> set[str]:
    return {
        "test": {"source", "script"},
        "script": {"config", "source"},
        "example": {"source", "api_doc", "technical_doc"},
        "tutorial": {"api_doc", "technical_doc"},
        "source": {"readme", "docs", "technical_doc"},
    }.get(target_type, set())


def _document_symbols(document: Document) -> set[str]:
    symbols = set(_metadata_values(document, "symbols", "api_names", "api_name", "term"))
    symbols.update(_path_symbols(document.path))
    symbols.update(_code_symbols(document.content))
    symbols.update(_capitalized_terms(document.content))
    return {symbol.lower() for symbol in symbols if len(symbol) >= 3 and not _is_generic(symbol)}


def _semantic_terms(document: Document) -> set[str]:
    return {term for term in tokenize(document.content) if len(term) >= 2 and any(char.isalnum() for char in term)}


def _cached_token_jaccard(left_terms: set[str], right_terms: set[str]) -> float:
    if not left_terms or not right_terms:
        return 0.0
    return len(left_terms & right_terms) / len(left_terms | right_terms)


def _path_symbols(path: str) -> set[str]:
    pure = PurePosixPath(path)
    pieces: set[str] = set()
    for part in pure.with_suffix("").parts:
        pieces.update(piece for piece in re.split(r"[_\-.]+", part) if piece)
        if part:
            pieces.add(part)
    return pieces


def _code_symbols(text: str) -> set[str]:
    patterns = [
        r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)",
        r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        r"\bfunction\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(",
        r"\bfunc\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        r"\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*[=:]",
        r"\b([A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)\b",
    ]
    symbols: set[str] = set()
    for pattern in patterns:
        symbols.update(re.findall(pattern, text))
    return symbols


def _capitalized_terms(text: str) -> set[str]:
    return set(re.findall(r"\b[A-Z][A-Za-z0-9_]{2,}(?:\.[A-Za-z0-9_]{2,})?\b", text))


def _shared_symbol_score(source_symbols: set[str], target_symbols: set[str]) -> float:
    if not source_symbols or not target_symbols:
        return 0.0
    overlap = source_symbols & target_symbols
    return len(overlap) / max(min(len(source_symbols), len(target_symbols)), 1)


def _path_module_score(source: Document, target: Document) -> float:
    source_parts = _path_symbols(source.path)
    target_parts = _path_symbols(target.path)
    if not source_parts or not target_parts:
        return 0.0
    overlap = {part.lower() for part in source_parts} & {part.lower() for part in target_parts}
    stem_match = PurePosixPath(source.path).stem.lower() == PurePosixPath(target.path).stem.lower()
    module_match = _metadata_values(source, "module", "module_path") and (
        set(_metadata_values(source, "module", "module_path"))
        & set(_metadata_values(target, "module", "module_path"))
    )
    score = len(overlap) / max(len(source_parts | target_parts), 1)
    if stem_match:
        score += 0.25
    if module_match:
        score += 0.25
    return min(score, 1.0)


def _role_transition_prior(source: Document, target: Document) -> float:
    source_type = source.source_type
    target_type = target.source_type
    pairs = {
        ("source", "test"): 1.0,
        ("script", "test"): 0.85,
        ("config", "script"): 0.9,
        ("api_doc", "example"): 0.9,
        ("api_doc", "tutorial"): 0.9,
        ("technical_doc", "tutorial"): 0.75,
        ("technical_doc", "example"): 0.7,
        ("readme", "source"): 0.65,
        ("docs", "source"): 0.65,
        ("source", "example"): 0.6,
        ("paper_section", "paper_section"): 0.45,
        ("web_page", "web_page"): 0.35,
        ("text_section", "text_section"): 0.3,
    }
    if (source_type, target_type) in pairs:
        return pairs[(source_type, target_type)]
    if source_type == target_type and source_type != "unknown":
        return 0.25
    return 0.0


def _section_or_file_proximity(source: Document, target: Document) -> float:
    score = 0.0
    if source.repo and source.repo == target.repo:
        score += 0.2
    if source.collection and source.collection == target.collection:
        score += 0.2
    if source.parent and source.parent == target.parent:
        score += 0.25
    if _document_id(source) and _document_id(source) == _document_id(target):
        score += 0.25
        source_index = _section_index(source)
        target_index = _section_index(target)
        if source_index is not None and target_index is not None:
            distance = abs(source_index - target_index)
            if distance == 1:
                score += 0.2
            elif distance <= 3:
                score += 0.1
    if _domain(source) and _domain(source) == _domain(target):
        score += 0.15
    return min(score, 1.0)


def _metadata_values(document: Document, *keys: str) -> list[str]:
    values: list[str] = []
    for key in keys:
        value = document.metadata.get(key)
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            values.extend(str(item) for item in value if item is not None)
        else:
            values.append(str(value))
    return [value for value in values if value]


def _document_id(document: Document) -> str:
    return str(document.metadata.get("document_id", ""))


def _section_index(document: Document) -> int | None:
    try:
        return int(document.metadata.get("section_index"))
    except (TypeError, ValueError):
        return None


def _domain(document: Document) -> str:
    url = str(document.metadata.get("url", document.metadata.get("source_url", "")))
    return urlparse(url).netloc.lower()


def _safe_ratio(value: float, denominator: float) -> float:
    if denominator <= 0.0:
        return 0.0
    return max(0.0, min(1.0, value / denominator))


def _is_generic(value: str) -> bool:
    return value.lower() in {
        "api",
        "base",
        "common",
        "config",
        "core",
        "data",
        "docs",
        "helper",
        "index",
        "main",
        "test",
        "tests",
        "util",
        "utils",
    }
