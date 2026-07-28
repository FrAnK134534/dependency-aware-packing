from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

from tqdm.auto import tqdm

from dapacking.graph.dependency import WEAK_DEPENDENCY_LABELS, has_strong_dependency
from dapacking.data.documents import Document
from dapacking.graph.edges import DependencyEdge
from dapacking.utils.tokenization import truncate_to_tokens


@dataclass(frozen=True)
class DependencyValidationConfig:
    max_examples_per_relation: int = 200
    seed: int = 42
    include_weak: bool = False
    max_source_tokens: int = 2048
    max_target_tokens: int = 2048


@dataclass(frozen=True)
class ControlValidationConfig:
    max_examples_per_control: int = 200
    seed: int = 42
    max_source_tokens: int = 2048
    max_target_tokens: int = 2048


def build_dependency_validation_records(
    documents: list[Document],
    edges: list[DependencyEdge],
    config: DependencyValidationConfig | None = None,
    *,
    show_progress: bool = False,
) -> list[dict[str, object]]:
    config = config or DependencyValidationConfig()
    document_by_id = {document.docid: document for document in documents}
    grouped_edges: dict[str, list[DependencyEdge]] = defaultdict(list)

    for edge in tqdm(
        edges,
        desc="dependency validation: filter edges",
        unit="edge",
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
        leave=False,
    ):
        if edge.source_docid not in document_by_id or edge.target_docid not in document_by_id:
            continue
        labels = _edge_labels(edge)
        if not config.include_weak and not has_strong_dependency(labels):
            continue
        grouped_edges[_primary_relation(labels)].append(edge)

    rng = random.Random(config.seed)
    records: list[dict[str, object]] = []
    selected_edges: list[DependencyEdge] = []
    for relation in sorted(grouped_edges):
        relation_edges = list(grouped_edges[relation])
        rng.shuffle(relation_edges)
        if config.max_examples_per_relation > 0:
            relation_edges = relation_edges[: config.max_examples_per_relation]
        selected_edges.extend(relation_edges)

    for edge in tqdm(
        selected_edges,
        desc="dependency validation: build records",
        unit="pair",
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
        leave=False,
    ):
        source = document_by_id[edge.source_docid]
        target = document_by_id[edge.target_docid]
        records.append(_make_validation_record(len(records), edge, source, target, config))

    return records


def build_control_validation_records(
    documents: list[Document],
    edges: list[DependencyEdge],
    config: ControlValidationConfig | None = None,
    *,
    show_progress: bool = False,
) -> list[dict[str, object]]:
    config = config or ControlValidationConfig()
    rng = random.Random(config.seed)
    edge_pairs = _edge_pair_set(edges)
    grouped_documents: dict[str, list[Document]] = defaultdict(list)
    eligible_documents: list[Document] = []
    for document in documents:
        group = _document_group(document)
        if not group:
            continue
        grouped_documents[group].append(document)
        eligible_documents.append(document)

    same_group_pairs = _sample_same_group_non_edges(
        grouped_documents,
        edge_pairs,
        config.max_examples_per_control,
        rng,
        show_progress,
    )
    cross_group_pairs = _sample_cross_group_pairs(
        eligible_documents,
        config.max_examples_per_control,
        rng,
        show_progress,
    )

    records: list[dict[str, object]] = []
    records.extend(
        _sample_control_records(
            same_group_pairs,
            "same_group_non_edge",
            len(records),
            rng,
            config,
        )
    )
    records.extend(
        _sample_control_records(
            cross_group_pairs,
            "random_cross_group",
            len(records),
            rng,
            config,
        )
    )
    return records


def _sample_same_group_non_edges(
    grouped_documents: dict[str, list[Document]],
    edge_pairs: set[tuple[str, str]],
    limit: int,
    rng: random.Random,
    show_progress: bool,
) -> list[tuple[Document, Document]]:
    groups = [group for group in grouped_documents.values() if len(group) >= 2]
    if limit <= 0:
        return [
            (source, target)
            for group in groups
            for source in group
            for target in group
            if source.docid != target.docid
            and (source.docid, target.docid) not in edge_pairs
            and (target.docid, source.docid) not in edge_pairs
        ]
    if not groups:
        return []

    weights = [len(group) * (len(group) - 1) for group in groups]
    sampled: list[tuple[Document, Document]] = []
    seen: set[tuple[str, str]] = set()
    max_attempts = max(1000, limit * 100)
    with tqdm(
        total=limit,
        desc="context-gain controls: same-group non-edges",
        unit="pair",
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
        leave=False,
    ) as progress:
        for _ in range(max_attempts):
            group = rng.choices(groups, weights=weights, k=1)[0]
            source, target = rng.sample(group, 2)
            pair = (source.docid, target.docid)
            if pair in seen:
                continue
            if pair in edge_pairs or (pair[1], pair[0]) in edge_pairs:
                continue
            seen.add(pair)
            sampled.append((source, target))
            progress.update()
            if len(sampled) >= limit:
                break
    return sampled


def _sample_cross_group_pairs(
    documents: list[Document],
    limit: int,
    rng: random.Random,
    show_progress: bool,
) -> list[tuple[Document, Document]]:
    if limit <= 0:
        return [
            (source, target)
            for source in documents
            for target in documents
            if source.docid != target.docid
            and _document_group(source) != _document_group(target)
        ]
    if len({_document_group(document) for document in documents}) < 2:
        return []

    sampled: list[tuple[Document, Document]] = []
    seen: set[tuple[str, str]] = set()
    max_attempts = max(1000, limit * 100)
    with tqdm(
        total=limit,
        desc="context-gain controls: cross-group pairs",
        unit="pair",
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
        leave=False,
    ) as progress:
        for _ in range(max_attempts):
            source, target = rng.sample(documents, 2)
            if _document_group(source) == _document_group(target):
                continue
            pair = (source.docid, target.docid)
            if pair in seen:
                continue
            seen.add(pair)
            sampled.append((source, target))
            progress.update()
            if len(sampled) >= limit:
                break
    return sampled


def _make_validation_record(
    index: int,
    edge: DependencyEdge,
    source: Document,
    target: Document,
    config: DependencyValidationConfig,
    bridge_text: str = "The next document depends on the context above.",
) -> dict[str, object]:
    labels = _edge_labels(edge)
    source_text, source_overflow = truncate_to_tokens(source.content, config.max_source_tokens)
    target_text, target_overflow = truncate_to_tokens(target.content, config.max_target_tokens)
    target_header = _target_header(target)
    source_block = _document_block(source, source_text)

    return {
        "sample_id": f"depval_{index:06d}",
        "relation": edge.relation,
        "primary_relation": _primary_relation(labels),
        "labels": labels,
        "weight": edge.weight,
        "source_docid": source.docid,
        "target_docid": target.docid,
        "source_path": source.path,
        "target_path": target.path,
        "source_type": source.source_type,
        "target_type": target.source_type,
        "context_with_dependency": (
            f"{source_block}\n\n"
            f"{bridge_text}\n"
            f"{target_header}"
        ),
        "context_without_dependency": target_header,
        "target_text": target_text,
        "metadata": {
            "repo": source.repo or target.repo,
            "source_truncated_tokens": source_overflow,
            "target_truncated_tokens": target_overflow,
            "evidence_relation": _primary_relation(labels),
        },
    }


def _sample_control_records(
    pairs: list[tuple[Document, Document]],
    control_type: str,
    start_index: int,
    rng: random.Random,
    config: ControlValidationConfig,
) -> list[dict[str, object]]:
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    if config.max_examples_per_control > 0:
        shuffled = shuffled[: config.max_examples_per_control]

    records: list[dict[str, object]] = []
    for offset, (source, target) in enumerate(shuffled):
        edge = DependencyEdge(
            source_docid=source.docid,
            target_docid=target.docid,
            relation=control_type,
            weight=0.0,
            metadata={"labels": [control_type]},
        )
        record = _make_validation_record(
            start_index + offset,
            edge,
            source,
            target,
            DependencyValidationConfig(
                max_source_tokens=config.max_source_tokens,
                max_target_tokens=config.max_target_tokens,
            ),
            bridge_text="The next document is paired as a context-gain control.",
        )
        record["metadata"]["control_type"] = control_type
        record["primary_relation"] = control_type
        records.append(record)
    return records


def _document_block(document: Document, content: str) -> str:
    return f"<doc id=\"{document.docid}\" path=\"{document.path}\">\n{content}\n</doc>"


def _target_header(document: Document) -> str:
    return f"<doc id=\"{document.docid}\" path=\"{document.path}\">\n"


def _edge_labels(edge: DependencyEdge) -> list[str]:
    labels = edge.metadata.get("labels")
    if isinstance(labels, list):
        return [str(label) for label in labels]
    return [label for label in edge.relation.split("+") if label]


def _primary_relation(labels: list[str]) -> str:
    for label in labels:
        if label not in WEAK_DEPENDENCY_LABELS:
            return label
    return labels[0] if labels else "unknown"


def _edge_pair_set(edges: list[DependencyEdge]) -> set[tuple[str, str]]:
    return {(edge.source_docid, edge.target_docid) for edge in edges}


def _document_group(document: Document) -> str:
    for key in ("repo", "collection", "document_set", "dataset"):
        value = str(document.metadata.get(key, "")).strip()
        if value:
            return value
    return ""
