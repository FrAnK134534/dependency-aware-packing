from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dapacking.data.documents import Document, PackedSample
from dapacking.packing.packers import (
    average_semantic_metrics,
    document_window_tokens,
    format_document_for_window,
    truncate_document_for_window,
)
from dapacking.utils.tokenization import active_tokenizer_name, count_tokens, tokenize


@dataclass(frozen=True)
class DataSculptConfig:
    """Single-node execution settings for the bundled DataSculpt baseline."""

    max_tokens: int
    seed: int = 42
    embedding_backend: str = "bge_m3"
    embedding_model: str = "BAAI/bge-m3"
    embedding_batch_size: int = 4
    embedding_max_length: int = 8192
    devices: str = "auto"
    cluster_target_documents: int = 256
    cluster_iterations: int = 5
    cluster_epsilon: float = 0.01
    work_dir: Path | None = None
    reuse_embeddings: bool = True


def build_datasculpt_samples(
    documents: list[Document],
    config: DataSculptConfig,
) -> tuple[list[PackedSample], dict[str, Any]]:
    """Build DataSculpt windows with local embedding, clustering, and greedy allocation.

    The released DataSculpt code separates the method into a semantic-clustering
    phase and a semantic-driven largest-fit phase. This implementation keeps
    those algorithmic stages while replacing cloud-specific Ray orchestration
    and hard-coded storage paths with deterministic single-node execution.
    """

    if config.max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if config.cluster_target_documents <= 0:
        raise ValueError("cluster_target_documents must be positive")
    if not documents:
        return [], _empty_report(config)

    prepared, truncated_by_docid = _prepare_documents(documents, config.max_tokens)
    embeddings = _load_or_compute_embeddings(prepared, config)
    labels = _semantic_clusters(embeddings, config)
    cluster_count = int(labels.max()) + 1 if len(labels) else 0

    windows: list[tuple[int, list[int]]] = []
    token_lengths = [document_window_tokens(document) for document in prepared]
    for cluster_id in range(cluster_count):
        member_indices = np.flatnonzero(labels == cluster_id).tolist()
        if not member_indices:
            continue
        for window in _semantic_largest_fit(
            member_indices,
            token_lengths,
            embeddings,
            config.max_tokens,
        ):
            windows.append((cluster_id, window))

    samples = [
        _make_sample(
            index,
            cluster_id,
            member_indices,
            prepared,
            truncated_by_docid,
            config,
            cluster_count,
        )
        for index, (cluster_id, member_indices) in enumerate(windows)
    ]
    report = _build_report(prepared, samples, labels, config)
    _write_report(report, config.work_dir)
    return samples, report


def _prepare_documents(
    documents: list[Document],
    max_tokens: int,
) -> tuple[list[Document], dict[str, int]]:
    prepared: list[Document] = []
    truncated_by_docid: dict[str, int] = {}
    for document in documents:
        prepared_document, overflow = truncate_document_for_window(document, max_tokens)
        prepared.append(prepared_document)
        truncated_by_docid[prepared_document.docid] = overflow
    return prepared, truncated_by_docid


def _load_or_compute_embeddings(
    documents: list[Document],
    config: DataSculptConfig,
) -> np.ndarray:
    fingerprint = _embedding_fingerprint(documents, config)
    cache_dir = config.work_dir / "embeddings" if config.work_dir else None
    matrix_path = cache_dir / "dense_vectors.npy" if cache_dir else None
    metadata_path = cache_dir / "metadata.json" if cache_dir else None

    if (
        config.reuse_embeddings
        and matrix_path
        and metadata_path
        and matrix_path.exists()
        and metadata_path.exists()
    ):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("fingerprint") == fingerprint:
            matrix = np.load(matrix_path)
            if matrix.shape[0] == len(documents):
                return _normalize_rows(matrix.astype(np.float32, copy=False))

    texts = [document.content for document in documents]
    if config.embedding_backend == "bge_m3":
        matrix = _encode_with_bge_m3(texts, config)
    elif config.embedding_backend == "test_hashing":
        matrix = _encode_with_test_hashing(texts)
    else:
        raise ValueError(
            f"Unsupported DataSculpt embedding backend: {config.embedding_backend}. "
            "Use 'bge_m3' for formal experiments."
        )

    matrix = _normalize_rows(np.asarray(matrix, dtype=np.float32))
    if matrix.ndim != 2 or matrix.shape[0] != len(documents):
        raise RuntimeError(
            "Embedding output shape does not match the document count: "
            f"shape={matrix.shape}, documents={len(documents)}"
        )

    if cache_dir and matrix_path and metadata_path:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(matrix_path, matrix)
        metadata_path.write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "documents": len(documents),
                    "dimension": int(matrix.shape[1]),
                    "embedding_backend": config.embedding_backend,
                    "embedding_model": config.embedding_model,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return matrix


def _encode_with_bge_m3(texts: list[str], config: DataSculptConfig) -> np.ndarray:
    try:
        from FlagEmbedding import BGEM3FlagModel
    except ImportError:
        BGEM3FlagModel = None

    if BGEM3FlagModel is None:
        try:
            from FlagEmbedding import FlagAutoModel
        except ImportError as exc:
            raise RuntimeError(
                "DataSculpt formal packing requires FlagEmbedding and BAAI/bge-m3. "
                "Install the project with `pip install -e '.[datasculpt,tokenizer]'`."
            ) from exc

    devices = _resolve_devices(config.devices)
    use_fp16 = any(device.startswith("cuda") for device in devices)
    model_kwargs: dict[str, Any] = {"use_fp16": use_fp16}
    if devices:
        model_kwargs["devices"] = devices

    if BGEM3FlagModel is not None:
        try:
            model = BGEM3FlagModel(config.embedding_model, **model_kwargs)
        except TypeError:
            # Older FlagEmbedding releases discover visible CUDA devices themselves.
            model_kwargs.pop("devices", None)
            model = BGEM3FlagModel(config.embedding_model, **model_kwargs)
    else:
        try:
            model = FlagAutoModel.from_finetuned(config.embedding_model, **model_kwargs)
        except TypeError:
            model_kwargs.pop("devices", None)
            model = FlagAutoModel.from_finetuned(config.embedding_model, **model_kwargs)

    encoded = model.encode(
        texts,
        batch_size=config.embedding_batch_size,
        max_length=config.embedding_max_length,
    )
    if isinstance(encoded, dict):
        dense_vectors = encoded.get("dense_vecs")
    else:
        dense_vectors = encoded
    if dense_vectors is None:
        raise RuntimeError("BGE-M3 did not return dense_vecs")
    return np.asarray(dense_vectors, dtype=np.float32)


def _resolve_devices(value: str) -> list[str]:
    if value != "auto":
        return [part.strip() for part in value.split(",") if part.strip()]
    try:
        import torch
    except ImportError:
        return ["cpu"]
    if not torch.cuda.is_available():
        return ["cpu"]
    return [f"cuda:{index}" for index in range(torch.cuda.device_count())]


def _encode_with_test_hashing(texts: list[str], dimension: int = 256) -> np.ndarray:
    """Dependency-free deterministic vectors for tests, never for formal results."""

    matrix = np.zeros((len(texts), dimension), dtype=np.float32)
    for row, text in enumerate(texts):
        for term in tokenize(text):
            digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, byteorder="little", signed=False)
            column = value % dimension
            sign = 1.0 if value & 1 else -1.0
            matrix[row, column] += sign
    return matrix


def _semantic_clusters(embeddings: np.ndarray, config: DataSculptConfig) -> np.ndarray:
    document_count = embeddings.shape[0]
    cluster_count = max(
        1,
        min(
            document_count,
            math.ceil(document_count / config.cluster_target_documents),
        ),
    )
    if cluster_count == 1:
        return np.zeros(document_count, dtype=np.int32)

    rng = random.Random(config.seed)
    initial_indices = rng.sample(range(document_count), cluster_count)
    centers = embeddings[initial_indices].copy()
    assignments = np.zeros(document_count, dtype=np.int32)

    for _ in range(max(config.cluster_iterations, 1)):
        assignments = _assign_to_centers(embeddings, centers)
        updated = centers.copy()
        for cluster_id in range(cluster_count):
            members = embeddings[assignments == cluster_id]
            if len(members):
                updated[cluster_id] = members.mean(axis=0)
        updated = _normalize_rows(updated)
        center_shift = 1.0 - np.sum(centers * updated, axis=1)
        centers = updated
        if float(np.max(center_shift)) <= config.cluster_epsilon:
            break

    assignments = _assign_to_centers(embeddings, centers)
    return _compact_cluster_labels(assignments)


def _assign_to_centers(
    embeddings: np.ndarray,
    centers: np.ndarray,
    batch_size: int = 4096,
) -> np.ndarray:
    assignments = np.empty(embeddings.shape[0], dtype=np.int32)
    for start in range(0, embeddings.shape[0], batch_size):
        stop = min(start + batch_size, embeddings.shape[0])
        similarities = embeddings[start:stop] @ centers.T
        assignments[start:stop] = np.argmax(similarities, axis=1)
    return assignments


def _compact_cluster_labels(assignments: np.ndarray) -> np.ndarray:
    unique = sorted(int(value) for value in np.unique(assignments))
    remap = {old: new for new, old in enumerate(unique)}
    return np.asarray([remap[int(value)] for value in assignments], dtype=np.int32)


def _semantic_largest_fit(
    member_indices: list[int],
    token_lengths: list[int],
    embeddings: np.ndarray,
    max_tokens: int,
) -> list[list[int]]:
    total_tokens = sum(token_lengths[index] for index in member_indices)
    initial_bag_count = max(1, math.ceil(total_tokens / max_tokens))
    dimension = embeddings.shape[1]
    bags = [
        {
            "remaining": max_tokens,
            "vector_sum": np.zeros(dimension, dtype=np.float32),
            "count": 0,
            "members": [],
        }
        for _ in range(initial_bag_count)
    ]

    ordered = sorted(member_indices, key=lambda index: (-token_lengths[index], index))
    for document_index in ordered:
        token_length = token_lengths[document_index]
        candidates = [
            (bag_index, bag)
            for bag_index, bag in enumerate(bags)
            if int(bag["remaining"]) >= token_length
        ]
        if not candidates:
            bags.append(
                {
                    "remaining": max_tokens,
                    "vector_sum": np.zeros(dimension, dtype=np.float32),
                    "count": 0,
                    "members": [],
                }
            )
            candidates = [(len(bags) - 1, bags[-1])]

        bag_index, bag = max(
            candidates,
            key=lambda item: (
                _allocation_score(embeddings[document_index], item[1], max_tokens),
                -item[0],
            ),
        )
        selected = bags[bag_index]
        selected["members"].append(document_index)
        selected["remaining"] = int(selected["remaining"]) - token_length
        selected["vector_sum"] = selected["vector_sum"] + embeddings[document_index]
        selected["count"] = int(selected["count"]) + 1

    windows: list[list[int]] = []
    for bag in bags:
        members = sorted(int(index) for index in bag["members"])
        if members:
            windows.append(members)
    return windows


def _allocation_score(vector: np.ndarray, bag: dict[str, Any], max_tokens: int) -> float:
    remaining_ratio = float(bag["remaining"]) / max(max_tokens, 1)
    if int(bag["count"]) == 0:
        semantic_score = 1.0
    else:
        center = np.asarray(bag["vector_sum"], dtype=np.float32)
        center_norm = float(np.linalg.norm(center))
        semantic_score = float(np.dot(vector, center) / center_norm) if center_norm else 0.0
        semantic_score = max(semantic_score, 0.0)
    return semantic_score * remaining_ratio


def _make_sample(
    sample_index: int,
    cluster_id: int,
    member_indices: list[int],
    documents: list[Document],
    truncated_by_docid: dict[str, int],
    config: DataSculptConfig,
    cluster_count: int,
) -> PackedSample:
    selected = [documents[index] for index in member_indices]
    content = "\n\n".join(format_document_for_window(document) for document in selected)
    tokens = count_tokens(content)
    if tokens > config.max_tokens:
        raise RuntimeError(
            f"DataSculpt produced an oversized window: {tokens} > {config.max_tokens}"
        )
    semantic_similarity, redundant_pair_rate = average_semantic_metrics(selected)
    truncated_tokens = sum(truncated_by_docid.get(document.docid, 0) for document in selected)
    return PackedSample(
        sample_id=f"datasculpt_original_{sample_index:06d}",
        method="datasculpt_original",
        docids=[document.docid for document in selected],
        content=content,
        stats={
            "tokens": tokens,
            "num_docs": len(selected),
            "dependency_score": 0.0,
            "token_utilization": round(tokens / config.max_tokens, 4),
            "truncated_tokens": truncated_tokens,
            "truncation_rate": round(truncated_tokens / max(tokens + truncated_tokens, 1), 4),
            "semantic_similarity": round(semantic_similarity, 4),
            "redundant_pair_rate": round(redundant_pair_rate, 4),
            "tokenizer": active_tokenizer_name(),
            "datasculpt_source": "baseline_methods/DataSculpt",
            "datasculpt_implementation": "implementation/src/dapacking/packing/datasculpt.py",
            "datasculpt_execution": "single_node",
            "datasculpt_algorithm": "semantic_clustering_then_semantic_largest_fit",
            "datasculpt_embedding_backend": config.embedding_backend,
            "datasculpt_embedding_model": config.embedding_model,
            "datasculpt_cluster_id": cluster_id,
            "datasculpt_cluster_count": cluster_count,
        },
    )


def _embedding_fingerprint(documents: list[Document], config: DataSculptConfig) -> str:
    digest = hashlib.sha256()
    digest.update(config.embedding_backend.encode("utf-8"))
    digest.update(config.embedding_model.encode("utf-8"))
    digest.update(str(config.embedding_max_length).encode("ascii"))
    for document in documents:
        digest.update(document.docid.encode("utf-8"))
        digest.update(b"\0")
        digest.update(document.content.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape={matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def _build_report(
    documents: list[Document],
    samples: list[PackedSample],
    labels: np.ndarray,
    config: DataSculptConfig,
) -> dict[str, Any]:
    cluster_sizes = [int(np.sum(labels == value)) for value in np.unique(labels)]
    total_tokens = sum(int(sample.stats["tokens"]) for sample in samples)
    return {
        "method": "datasculpt_original",
        "execution": "single_node",
        "documents": len(documents),
        "windows": len(samples),
        "total_tokens": total_tokens,
        "average_utilization": round(
            total_tokens / max(len(samples) * config.max_tokens, 1),
            6,
        ),
        "clusters": len(cluster_sizes),
        "cluster_sizes": cluster_sizes,
        "config": {
            **asdict(config),
            "work_dir": str(config.work_dir) if config.work_dir else None,
        },
    }


def _empty_report(config: DataSculptConfig) -> dict[str, Any]:
    return {
        "method": "datasculpt_original",
        "execution": "single_node",
        "documents": 0,
        "windows": 0,
        "total_tokens": 0,
        "average_utilization": 0.0,
        "clusters": 0,
        "cluster_sizes": [],
        "config": {
            **asdict(config),
            "work_dir": str(config.work_dir) if config.work_dir else None,
        },
    }


def _write_report(report: dict[str, Any], work_dir: Path | None) -> None:
    if work_dir is None:
        return
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
