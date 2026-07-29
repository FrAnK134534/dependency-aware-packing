from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from tqdm.auto import tqdm

from dapacking.data.documents import Document, PackedSample
from dapacking.packing.packers import (
    average_semantic_metrics,
    document_window_tokens,
    format_document_for_window,
)
from dapacking.utils.tokenization import (
    active_tokenizer_name,
    count_tokens,
    split_to_token_chunks,
    truncate_to_tokens,
)


DATASCULPT_PAPER = "arXiv:2409.00997v2"
DATASCULPT_OFFICIAL_REPOSITORY = "https://github.com/8023looker/DataSculpt"
DATASCULPT_REFERENCE_COMMIT = "99fbf7f428f08b53e7d043ba3652e8e601a4cfa0"
CONTROLLED_TRAINING_TOKENIZER = "Qwen/Qwen2.5-Coder-7B"
CONTROLLED_TRAINING_CONTEXT_LENGTHS = (8192, 16384)


@dataclass(frozen=True)
class DataSculptConfig:
    """Controlled single-node settings for a paper-faithful DataSculpt baseline.

    The execution backend is adapted to one server, while preprocessing,
    semantic-density initialization, Algorithm 1 clustering, and Algorithm 2
    allocation follow the published method. The paper does not publish the
    values of alpha, beta, and lambda, so they remain explicit, recorded
    parameters rather than hidden constants.
    """

    max_tokens: int
    seed: int = 42
    embedding_backend: str = "bge_m3"
    embedding_model: str = "BAAI/bge-m3"
    embedding_batch_size: int = 4
    embedding_max_length: int = 8192
    devices: str = "auto"
    density_shard_size: int = 5000
    cluster_delta: float = 0.5
    cluster_epsilon: float = 0.5
    cluster_iterations: int = 5
    search_backend: str = "faiss_hnsw"
    hnsw_m: int = 32
    hnsw_ef_construction: int = 40
    hnsw_ef_search: int = 16
    hnsw_threads: int = 1
    allocation_objective: str = "paper_additive"
    allocation_alpha: float = 1.0
    allocation_beta: float = 1.0
    allocation_lambda: float = 1.0
    work_dir: Path | None = None
    reuse_embeddings: bool = True
    show_progress: bool = False


@dataclass
class _AllocationResult:
    cluster_id: int
    member_indices: list[int]
    remaining_tokens: int


def build_datasculpt_samples(
    documents: list[Document],
    config: DataSculptConfig,
) -> tuple[list[PackedSample], dict[str, Any]]:
    """Build a controlled, paper-faithful DataSculpt packing baseline.

    Method semantics:
      1. split every source document into context-bounded segments;
      2. embed segments with BGE-M3;
      3. estimate initial cluster count with Equations 6 and 7;
      4. run the thresholded, split/merge ISODATA variant in Algorithm 1;
      5. run semantic-driven largest-fit allocation in Algorithm 2.

    Ray Serverless, cloud object storage, and hard-coded paths from the public
    artifact are execution details and are intentionally replaced by
    deterministic single-node code.
    """

    _validate_config(config)
    if not documents:
        return [], _empty_report(config)

    stages = _progress_bar(config, total=5, desc="datasculpt_original: stages", position=1)
    try:
        stages.set_postfix_str("segment", refresh=config.show_progress)
        segments, segmentation = _segment_documents(documents, config)
        stages.update()

        stages.set_postfix_str("embedding", refresh=config.show_progress)
        embeddings = _load_or_compute_embeddings(segments, config)
        stages.update()

        stages.set_postfix_str("semantic density", refresh=config.show_progress)
        density, shard_densities = _semantic_density(embeddings, config.density_shard_size)
        initial_cluster_count = _initial_cluster_count(len(segments), density)
        stages.update()

        stages.set_postfix_str("isodata", refresh=config.show_progress)
        labels, clustering = _isodata_clusters(
            embeddings,
            config,
            initial_cluster_count=initial_cluster_count,
        )
        stages.update()

        stages.set_postfix_str("allocation", refresh=config.show_progress)
        allocations, allocation = _allocate_all_clusters(segments, embeddings, labels, config)
        samples = [
            _make_sample(sample_index, result, segments, config, clustering["cluster_count"])
            for sample_index, result in enumerate(
                _progress(
                    config,
                    allocations,
                    desc="datasculpt_original: windows",
                    unit="window",
                    position=2,
                )
            )
        ]
        stages.update()
    finally:
        stages.close()

    report = _build_report(
        source_documents=documents,
        segments=segments,
        samples=samples,
        density=density,
        shard_densities=shard_densities,
        segmentation=segmentation,
        clustering=clustering,
        allocation=allocation,
        config=config,
    )
    _write_report(report, config.work_dir)
    return samples, report


def _validate_config(config: DataSculptConfig) -> None:
    if config.max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if config.density_shard_size <= 1:
        raise ValueError("density_shard_size must be greater than one")
    if not -1.0 <= config.cluster_delta <= 1.0:
        raise ValueError("cluster_delta must be between -1 and 1")
    if config.cluster_epsilon < 0:
        raise ValueError("cluster_epsilon must be non-negative")
    if config.cluster_iterations <= 0:
        raise ValueError("cluster_iterations must be positive")
    if config.search_backend not in {"faiss_hnsw", "numpy_exact"}:
        raise ValueError("search_backend must be 'faiss_hnsw' or 'numpy_exact'")
    if config.hnsw_m <= 0 or config.hnsw_ef_construction <= 0 or config.hnsw_ef_search <= 0:
        raise ValueError("HNSW parameters must be positive")
    if config.hnsw_threads <= 0:
        raise ValueError("hnsw_threads must be positive")
    if config.allocation_objective not in {"paper_additive", "released_product"}:
        raise ValueError(
            "allocation_objective must be 'paper_additive' or 'released_product'"
        )
    for name, value in (
        ("allocation_alpha", config.allocation_alpha),
        ("allocation_beta", config.allocation_beta),
        ("allocation_lambda", config.allocation_lambda),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative")


def _segment_documents(
    documents: list[Document],
    config: DataSculptConfig,
) -> tuple[list[Document], dict[str, int]]:
    segments: list[Document] = []
    source_tokens = 0

    for document in _progress(
        config,
        documents,
        desc="datasculpt_original: segment",
        unit="doc",
        position=2,
    ):
        source_tokens += count_tokens(document.content)
        representative = Document(
            docid=f"{document.docid}#datasculpt_segment=000000",
            content="",
            metadata=document.metadata,
        )
        wrapper_tokens = count_tokens(format_document_for_window(representative))
        content_budget = max(config.max_tokens - wrapper_tokens, 1)
        chunks = split_to_token_chunks(document.content, content_budget)

        for segment_index, chunk in enumerate(chunks):
            metadata = dict(document.metadata)
            metadata.update(
                {
                    "datasculpt_source_docid": document.docid,
                    "datasculpt_segment_index": segment_index,
                    "datasculpt_segment_count": len(chunks),
                }
            )
            segment = Document(
                docid=f"{document.docid}#datasculpt_segment={segment_index:06d}",
                content=chunk,
                metadata=metadata,
            )
            segments.extend(_fit_segment_to_context(segment, config.max_tokens))

    segmented_tokens = sum(count_tokens(segment.content) for segment in segments)
    for segment in segments:
        token_count = document_window_tokens(segment)
        if token_count > config.max_tokens:
            raise RuntimeError(
                "DataSculpt segmentation could not fit a document wrapper within the "
                f"context budget: docid={segment.docid}, tokens={token_count}, "
                f"max_tokens={config.max_tokens}"
            )
    return segments, {
        "source_documents": len(documents),
        "segments": len(segments),
        "source_content_tokens": source_tokens,
        "segmented_content_tokens": segmented_tokens,
        "discarded_content_tokens": max(source_tokens - segmented_tokens, 0),
    }


def _fit_segment_to_context(
    segment: Document,
    max_tokens: int,
    *,
    depth: int = 0,
    root_docid: str | None = None,
    subsegment_counter: list[int] | None = None,
) -> list[Document]:
    """Split a segment until its final wrapped representation fits.

    Subsegment suffixes can add tokenizer tokens to the document wrapper. Each
    child is therefore validated with its final docid and split again when
    necessary instead of assuming the parent wrapper budget still applies.
    """

    wrapped_tokens = document_window_tokens(segment)
    if wrapped_tokens <= max_tokens:
        return [segment]

    empty_segment = Document(segment.docid, "", segment.metadata)
    wrapper_tokens = document_window_tokens(empty_segment)
    content_tokens = count_tokens(segment.content)
    if wrapper_tokens >= max_tokens or content_tokens <= 1:
        raise RuntimeError(
            "DataSculpt cannot preserve this segment within the context budget: "
            f"docid={segment.docid}, wrapper_tokens={wrapper_tokens}, "
            f"content_tokens={content_tokens}, max_tokens={max_tokens}"
        )

    overflow = wrapped_tokens - max_tokens
    next_budget = min(
        max_tokens - wrapper_tokens,
        content_tokens - overflow - 1,
        content_tokens - 1,
    )
    next_budget = max(next_budget, 1)
    subchunks = split_to_token_chunks(segment.content, next_budget)
    if len(subchunks) <= 1:
        raise RuntimeError(
            "DataSculpt could not make progress while splitting an oversized segment: "
            f"docid={segment.docid}, tokens={wrapped_tokens}, "
            f"content_budget={next_budget}, max_tokens={max_tokens}"
        )

    if root_docid is None:
        root_docid = segment.docid
    if subsegment_counter is None:
        subsegment_counter = [0]

    existing_path = segment.metadata.get("datasculpt_subsegment_path", [])
    if not isinstance(existing_path, list):
        existing_path = []

    fitted: list[Document] = []
    for sub_index, subchunk in enumerate(subchunks):
        serial = subsegment_counter[0]
        subsegment_counter[0] += 1
        sub_metadata = dict(segment.metadata)
        sub_metadata["datasculpt_subsegment_index"] = sub_index
        sub_metadata["datasculpt_subsegment_serial"] = serial
        sub_metadata["datasculpt_subsegment_depth"] = depth + 1
        sub_metadata["datasculpt_subsegment_path"] = [*existing_path, sub_index]
        child = Document(
            docid=f"{root_docid}.{serial:06d}",
            content=subchunk,
            metadata=sub_metadata,
        )
        fitted.extend(
            _fit_segment_to_context(
                child,
                max_tokens,
                depth=depth + 1,
                root_docid=root_docid,
                subsegment_counter=subsegment_counter,
            )
        )
    return fitted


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
            "Embedding output shape does not match the segment count: "
            f"shape={matrix.shape}, segments={len(documents)}"
        )

    if cache_dir and matrix_path and metadata_path:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(matrix_path, matrix)
        metadata_path.write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "segments": len(documents),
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
    devices = _resolve_devices(config.devices)
    use_fp16 = any(device.startswith("cuda") for device in devices)
    try:
        from FlagEmbedding import FlagAutoModel
    except ImportError:
        FlagAutoModel = None

    if FlagAutoModel is not None:
        model = FlagAutoModel.from_finetuned(
            config.embedding_model,
            use_fp16=use_fp16,
            devices=devices,
        )
    else:
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise RuntimeError(
                "Formal DataSculpt packing requires FlagEmbedding and BAAI/bge-m3. "
                "Install the project with `pip install -e '.[datasculpt,tokenizer]'`."
            ) from exc
        try:
            model = BGEM3FlagModel(
                config.embedding_model,
                use_fp16=use_fp16,
                devices=devices,
            )
        except TypeError as exc:
            if len(devices) > 1:
                raise RuntimeError(
                    "This FlagEmbedding version cannot distribute BGE-M3 over multiple "
                    "devices. Upgrade FlagEmbedding or set DATASCULPT_DEVICES to one GPU."
                ) from exc
            model = BGEM3FlagModel(
                config.embedding_model,
                use_fp16=use_fp16,
            )

    encoded = model.encode(
        texts,
        batch_size=config.embedding_batch_size,
        max_length=config.embedding_max_length,
    )
    dense_vectors = encoded.get("dense_vecs") if isinstance(encoded, dict) else encoded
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
    """Dependency-free deterministic vectors for tests, never formal results."""

    matrix = np.zeros((len(texts), dimension), dtype=np.float32)
    for row, text in enumerate(texts):
        for term in text.lower().split():
            digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, byteorder="little", signed=False)
            column = value % dimension
            sign = 1.0 if value & 1 else -1.0
            matrix[row, column] += sign
    return matrix


def _semantic_density(
    embeddings: np.ndarray,
    shard_size: int,
) -> tuple[float, list[float]]:
    """Compute Equation 6 exactly without materializing pairwise matrices.

    For normalized vectors, the ordered-pair cosine sum is
    ``||sum(v_i)||^2 - n``. The public artifact averages each input shard's
    density and then averages those shard values, which is preserved here.
    """

    shard_densities: list[float] = []
    for start in range(0, len(embeddings), shard_size):
        shard = embeddings[start : start + shard_size]
        count = len(shard)
        if count < 2:
            shard_densities.append(0.0)
            continue
        shard_float = shard.astype(np.float64, copy=False)
        vector_sum = shard_float.sum(axis=0)
        diagonal_sum = float(np.einsum("ij,ij->", shard_float, shard_float))
        ordered_pair_sum = float(np.dot(vector_sum, vector_sum)) - diagonal_sum
        density = ordered_pair_sum / float(count * (count - 1))
        shard_densities.append(float(np.clip(density, -1.0, 1.0)))
    density = float(np.mean(shard_densities)) if shard_densities else 0.0
    return density, shard_densities


def _initial_cluster_count(document_count: int, density: float) -> int:
    if document_count <= 0:
        return 0
    return max(1, min(document_count, math.floor(document_count * max(density, 0.0))))


def _isodata_clusters(
    embeddings: np.ndarray,
    config: DataSculptConfig,
    *,
    initial_cluster_count: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Implement the thresholded split/merge procedure in paper Algorithm 1."""

    document_count = len(embeddings)
    if document_count == 0:
        return np.asarray([], dtype=np.int32), {
            "initial_cluster_count": 0,
            "cluster_count": 0,
            "iterations": [],
        }

    rng = random.Random(config.seed)
    initial_indices = rng.sample(range(document_count), initial_cluster_count)
    centers = embeddings[initial_indices].copy()
    final_members: list[list[int]] = []
    iteration_reports: list[dict[str, Any]] = []

    for iteration in _progress(
        config,
        range(1, config.cluster_iterations + 1),
        desc="datasculpt_original: isodata",
        unit="iteration",
        position=2,
    ):
        similarities, nearest = _nearest_centers(embeddings, centers, config)
        force_assignment = iteration == config.cluster_iterations
        accepted = similarities > config.cluster_delta
        if force_assignment:
            accepted[:] = True

        members: list[list[int]] = [[] for _ in range(len(centers))]
        for document_index in np.flatnonzero(accepted):
            members[int(nearest[document_index])].append(int(document_index))

        unclustered = np.flatnonzero(~accepted).tolist()
        for document_index in unclustered:
            members.append([int(document_index)])
            centers = np.vstack((centers, embeddings[document_index]))

        nonempty_members = [member_indices for member_indices in members if member_indices]
        updated_centers = _centers_from_members(embeddings, nonempty_members)

        previous_nonempty_centers = [
            centers[center_index]
            for center_index, member_indices in enumerate(members)
            if member_indices
        ]
        shifts = [
            float(np.linalg.norm(updated - previous))
            for updated, previous in zip(updated_centers, previous_nonempty_centers)
        ]
        alteration_distance = float(sum(shifts))

        merged_members, merged_centers, merge_count = _merge_similar_clusters(
            embeddings,
            nonempty_members,
            updated_centers,
            config,
        )
        final_members = merged_members
        centers = merged_centers
        iteration_reports.append(
            {
                "iteration": iteration,
                "input_clusters": len(members) - len(unclustered),
                "new_clusters": len(unclustered),
                "nonempty_clusters": len(nonempty_members),
                "merged_pairs": merge_count,
                "output_clusters": len(merged_members),
                "alteration_distance": alteration_distance,
                "forced_final_assignment": force_assignment,
            }
        )

        if not unclustered and alteration_distance < config.cluster_epsilon:
            break

    labels = np.full(document_count, -1, dtype=np.int32)
    for cluster_id, member_indices in enumerate(final_members):
        labels[np.asarray(member_indices, dtype=np.int64)] = cluster_id

    if len(final_members) == 0 or np.any(labels < 0):
        raise RuntimeError("DataSculpt ISODATA did not assign every segment")

    return labels, {
        "algorithm": "paper_algorithm_1_isodata_variant",
        "initial_cluster_count": initial_cluster_count,
        "cluster_count": len(final_members),
        "cluster_sizes": [len(member_indices) for member_indices in final_members],
        "iterations": iteration_reports,
        "search_backend": config.search_backend,
        "merge_search": (
            "faiss_hnsw_nearest_pair"
            if config.search_backend == "faiss_hnsw"
            else "numpy_exact_all_pairs"
        ),
    }


def _nearest_centers(
    embeddings: np.ndarray,
    centers: np.ndarray,
    config: DataSculptConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if config.search_backend == "numpy_exact":
        return _nearest_centers_numpy(embeddings, centers)
    return _nearest_centers_faiss(embeddings, centers, config)


def _nearest_centers_numpy(
    embeddings: np.ndarray,
    centers: np.ndarray,
    batch_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    best_similarities = np.empty(len(embeddings), dtype=np.float32)
    best_indices = np.empty(len(embeddings), dtype=np.int32)
    for start in range(0, len(embeddings), batch_size):
        stop = min(start + batch_size, len(embeddings))
        similarities = embeddings[start:stop] @ centers.T
        nearest = np.argmax(similarities, axis=1)
        best_indices[start:stop] = nearest
        best_similarities[start:stop] = similarities[np.arange(stop - start), nearest]
    return best_similarities, best_indices


def _nearest_centers_faiss(
    embeddings: np.ndarray,
    centers: np.ndarray,
    config: DataSculptConfig,
) -> tuple[np.ndarray, np.ndarray]:
    index = _build_faiss_hnsw(centers, config)
    distances, indices = index.search(np.ascontiguousarray(embeddings, dtype=np.float32), 1)
    return distances[:, 0].astype(np.float32), indices[:, 0].astype(np.int32)


def _build_faiss_hnsw(vectors: np.ndarray, config: DataSculptConfig):
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "Formal DataSculpt clustering requires FAISS HNSW. "
            "Install the project with `pip install -e '.[datasculpt,tokenizer]'`, "
            "or use --search-backend numpy_exact only for a controlled parity test."
        ) from exc

    faiss.omp_set_num_threads(config.hnsw_threads)
    index = faiss.IndexHNSWFlat(
        int(vectors.shape[1]),
        config.hnsw_m,
        faiss.METRIC_INNER_PRODUCT,
    )
    index.hnsw.efConstruction = config.hnsw_ef_construction
    index.hnsw.efSearch = config.hnsw_ef_search
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


def _centers_from_members(
    embeddings: np.ndarray,
    members: list[list[int]],
) -> np.ndarray:
    centers = np.vstack([
        embeddings[np.asarray(member_indices, dtype=np.int64)].mean(axis=0)
        for member_indices in members
    ])
    return _normalize_rows(centers.astype(np.float32, copy=False))


def _merge_similar_clusters(
    embeddings: np.ndarray,
    members: list[list[int]],
    centers: np.ndarray,
    config: DataSculptConfig,
    batch_size: int = 1024,
) -> tuple[list[list[int]], np.ndarray, int]:
    cluster_count = len(members)
    if cluster_count <= 1:
        return members, centers, 0

    parents = list(range(cluster_count))

    def find(value: int) -> int:
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def union(left: int, right: int) -> bool:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return False
        if left_root < right_root:
            parents[right_root] = left_root
        else:
            parents[left_root] = right_root
        return True

    merge_count = 0
    if config.search_backend == "faiss_hnsw":
        # The released implementation queries self + one nearest center. This
        # keeps Algorithm 1 practical when density creates very many centers;
        # repeated iterations complete transitive merges.
        index = _build_faiss_hnsw(centers, config)
        distances, indices = index.search(
            np.ascontiguousarray(centers, dtype=np.float32),
            2,
        )
        for center_index in range(cluster_count):
            for neighbor_rank in range(indices.shape[1]):
                candidate_index = int(indices[center_index, neighbor_rank])
                if candidate_index < 0 or candidate_index == center_index:
                    continue
                if float(distances[center_index, neighbor_rank]) <= config.cluster_delta:
                    continue
                if union(center_index, candidate_index):
                    merge_count += 1
                break
    else:
        for start in range(0, cluster_count, batch_size):
            stop = min(start + batch_size, cluster_count)
            similarities = centers[start:stop] @ centers.T
            for local_index, center_index in enumerate(range(start, stop)):
                candidates = np.flatnonzero(
                    similarities[local_index] > config.cluster_delta
                )
                for candidate in candidates:
                    candidate_index = int(candidate)
                    if candidate_index <= center_index:
                        continue
                    if union(center_index, candidate_index):
                        merge_count += 1

    grouped: dict[int, list[int]] = {}
    for cluster_id, member_indices in enumerate(members):
        grouped.setdefault(find(cluster_id), []).extend(member_indices)
    merged_members = [sorted(grouped[root]) for root in sorted(grouped)]
    merged_centers = _centers_from_members(embeddings, merged_members)
    return merged_members, merged_centers, merge_count


def _allocate_all_clusters(
    documents: list[Document],
    embeddings: np.ndarray,
    labels: np.ndarray,
    config: DataSculptConfig,
) -> tuple[list[_AllocationResult], dict[str, Any]]:
    allocations: list[_AllocationResult] = []
    token_lengths = [document_window_tokens(document) for document in documents]
    cluster_count = int(labels.max()) + 1 if len(labels) else 0
    allocated_indices: set[int] = set()

    for cluster_id in _progress(
        config,
        range(cluster_count),
        desc="datasculpt_original: allocate clusters",
        unit="cluster",
        position=2,
    ):
        member_indices = np.flatnonzero(labels == cluster_id).tolist()
        cluster_allocations = _semantic_largest_fit(
            cluster_id,
            member_indices,
            token_lengths,
            embeddings,
            config,
        )
        allocations.extend(cluster_allocations)
        for allocation in cluster_allocations:
            allocated_indices.update(allocation.member_indices)

    all_indices = set(range(len(documents)))
    dropped_indices = sorted(all_indices - allocated_indices)
    return allocations, {
        "algorithm": "paper_algorithm_2_semantic_driven_largest_fit",
        "objective": config.allocation_objective,
        "windows": len(allocations),
        "allocated_segments": len(allocated_indices),
        "dropped_segments": len(dropped_indices),
        "allocated_segment_tokens": sum(token_lengths[index] for index in allocated_indices),
        "dropped_segment_tokens": sum(token_lengths[index] for index in dropped_indices),
    }


def _semantic_largest_fit(
    cluster_id: int,
    member_indices: list[int],
    token_lengths: list[int],
    embeddings: np.ndarray,
    config: DataSculptConfig,
) -> list[_AllocationResult]:
    total_tokens = sum(token_lengths[index] for index in member_indices)
    window_count = total_tokens // config.max_tokens
    if window_count < 1:
        return []

    dimension = embeddings.shape[1]
    bags: list[dict[str, Any]] = [
        {
            "remaining": config.max_tokens,
            "vector_sum": np.zeros(dimension, dtype=np.float32),
            "count": 0,
            "members": [],
        }
        for _ in range(window_count)
    ]

    ordered = sorted(member_indices, key=lambda index: (-token_lengths[index], index))
    for document_index in ordered:
        available = [
            (bag_index, bag)
            for bag_index, bag in enumerate(bags)
            if int(bag["remaining"]) >= 0
        ]
        if not available:
            break

        bag_index, _ = max(
            available,
            key=lambda item: (
                _allocation_score(
                    embeddings[document_index],
                    token_lengths[document_index],
                    item[1],
                    config,
                ),
                -item[0],
            ),
        )
        selected = bags[bag_index]
        selected["members"].append(document_index)
        selected["remaining"] = int(selected["remaining"]) - token_lengths[document_index]
        selected["vector_sum"] = selected["vector_sum"] + embeddings[document_index]
        selected["count"] = int(selected["count"]) + 1

    return [
        _AllocationResult(
            cluster_id=cluster_id,
            member_indices=[int(index) for index in bag["members"]],
            remaining_tokens=int(bag["remaining"]),
        )
        for bag in bags
        if bag["members"]
    ]


def _allocation_score(
    vector: np.ndarray,
    token_length: int,
    bag: dict[str, Any],
    config: DataSculptConfig,
) -> float:
    remaining = int(bag["remaining"])
    remaining_ratio = float(remaining) / config.max_tokens
    semantic_score = _bag_semantic_score(vector, bag)

    if config.allocation_objective == "released_product":
        return semantic_score * float(remaining)

    truncation_penalty = (
        1.0
        if token_length <= remaining
        else config.max_tokens / float(config.max_tokens + token_length - remaining)
    )
    return (
        config.allocation_alpha * semantic_score
        + config.allocation_beta * remaining_ratio
        + config.allocation_lambda * truncation_penalty
    )


def _bag_semantic_score(vector: np.ndarray, bag: dict[str, Any]) -> float:
    if int(bag["count"]) == 0:
        # The public implementation defines cosine with a zero-vector bag as 1.
        return 1.0
    center = np.asarray(bag["vector_sum"], dtype=np.float32)
    center_norm = float(np.linalg.norm(center))
    return float(np.dot(vector, center) / center_norm) if center_norm else 1.0


def _make_sample(
    sample_index: int,
    allocation: _AllocationResult,
    documents: list[Document],
    config: DataSculptConfig,
    cluster_count: int,
) -> PackedSample:
    selected = [documents[index] for index in allocation.member_indices]
    untruncated_content = "\n\n".join(format_document_for_window(document) for document in selected)
    content, truncated_tokens = truncate_to_tokens(untruncated_content, config.max_tokens)
    tokens = count_tokens(content)
    if tokens > config.max_tokens:
        raise RuntimeError(
            f"DataSculpt produced an oversized window after truncation: "
            f"{tokens} > {config.max_tokens}"
        )

    source_docids = [
        str(document.metadata.get("datasculpt_source_docid", document.docid))
        for document in selected
    ]
    semantic_similarity, redundant_pair_rate = average_semantic_metrics(selected)
    eligibility_issues = _paper_baseline_eligibility_issues(config)
    controlled_issues = _controlled_training_eligibility_issues(config)
    return PackedSample(
        sample_id=f"datasculpt_original_{sample_index:06d}",
        method="datasculpt_original",
        docids=source_docids,
        content=content,
        stats={
            "tokens": tokens,
            "num_docs": len(selected),
            "num_source_docs": len(set(source_docids)),
            "dependency_score": 0.0,
            "token_utilization": round(tokens / config.max_tokens, 4),
            "truncated_tokens": truncated_tokens,
            "truncation_rate": round(truncated_tokens / max(tokens + truncated_tokens, 1), 4),
            "semantic_similarity": round(semantic_similarity, 4),
            "redundant_pair_rate": round(redundant_pair_rate, 4),
            "tokenizer": active_tokenizer_name(),
            "datasculpt_source": "baseline_methods/DataSculpt",
            "datasculpt_reference_paper": DATASCULPT_PAPER,
            "datasculpt_reference_repository": DATASCULPT_OFFICIAL_REPOSITORY,
            "datasculpt_reference_commit": DATASCULPT_REFERENCE_COMMIT,
            "datasculpt_implementation": "implementation/src/dapacking/packing/datasculpt.py",
            "datasculpt_execution": "controlled_single_node",
            "datasculpt_fidelity": "paper_algorithms_1_and_2",
            "datasculpt_paper_baseline_eligible": not eligibility_issues,
            "datasculpt_controlled_training_eligible": not controlled_issues,
            "datasculpt_algorithm": "semantic_density_isodata_then_semantic_largest_fit",
            "datasculpt_allocation_objective": config.allocation_objective,
            "datasculpt_allocation_alpha": config.allocation_alpha,
            "datasculpt_allocation_beta": config.allocation_beta,
            "datasculpt_allocation_lambda": config.allocation_lambda,
            "datasculpt_embedding_backend": config.embedding_backend,
            "datasculpt_embedding_model": config.embedding_model,
            "datasculpt_embedding_max_length": config.embedding_max_length,
            "datasculpt_context_length": config.max_tokens,
            "datasculpt_density_shard_size": config.density_shard_size,
            "datasculpt_cluster_delta": config.cluster_delta,
            "datasculpt_cluster_epsilon": config.cluster_epsilon,
            "datasculpt_cluster_iterations": config.cluster_iterations,
            "datasculpt_search_backend": config.search_backend,
            "datasculpt_cluster_id": allocation.cluster_id,
            "datasculpt_cluster_count": cluster_count,
            "datasculpt_segment_ids": [document.docid for document in selected],
            "datasculpt_pre_truncation_remaining_tokens": allocation.remaining_tokens,
        },
    )


def _embedding_fingerprint(documents: list[Document], config: DataSculptConfig) -> str:
    digest = hashlib.sha256()
    digest.update(config.embedding_backend.encode("utf-8"))
    digest.update(config.embedding_model.encode("utf-8"))
    digest.update(str(config.embedding_max_length).encode("ascii"))
    digest.update(active_tokenizer_name().encode("utf-8"))
    digest.update(str(config.max_tokens).encode("ascii"))
    for document in documents:
        digest.update(document.docid.encode("utf-8"))
        digest.update(b"\0")
        digest.update(document.content.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _paper_baseline_eligibility_issues(config: DataSculptConfig) -> list[str]:
    issues: list[str] = []
    expected_values = {
        "embedding_backend": (config.embedding_backend, "bge_m3"),
        "embedding_model": (config.embedding_model, "BAAI/bge-m3"),
        "embedding_max_length": (config.embedding_max_length, 8192),
        "search_backend": (config.search_backend, "faiss_hnsw"),
        "allocation_objective": (config.allocation_objective, "paper_additive"),
        "density_shard_size": (config.density_shard_size, 5000),
        "cluster_delta": (config.cluster_delta, 0.5),
        "cluster_epsilon": (config.cluster_epsilon, 0.5),
        "cluster_iterations": (config.cluster_iterations, 5),
        "hnsw_m": (config.hnsw_m, 32),
        "hnsw_ef_construction": (config.hnsw_ef_construction, 40),
        "hnsw_ef_search": (config.hnsw_ef_search, 16),
        "hnsw_threads": (config.hnsw_threads, 1),
        "allocation_alpha": (config.allocation_alpha, 1.0),
        "allocation_beta": (config.allocation_beta, 1.0),
        "allocation_lambda": (config.allocation_lambda, 1.0),
    }
    for name, (actual, expected) in expected_values.items():
        if actual != expected:
            issues.append(f"{name}={actual!r}, expected controlled baseline value {expected!r}")
    return issues


def _controlled_training_eligibility_issues(config: DataSculptConfig) -> list[str]:
    issues = _paper_baseline_eligibility_issues(config)
    if config.max_tokens not in CONTROLLED_TRAINING_CONTEXT_LENGTHS:
        issues.append(
            f"max_tokens={config.max_tokens!r}, expected one of "
            f"{CONTROLLED_TRAINING_CONTEXT_LENGTHS!r}"
        )
    if config.seed != 42:
        issues.append(f"seed={config.seed!r}, expected controlled training value 42")
    tokenizer = active_tokenizer_name()
    if tokenizer != CONTROLLED_TRAINING_TOKENIZER:
        issues.append(
            f"tokenizer={tokenizer!r}, expected {CONTROLLED_TRAINING_TOKENIZER!r}"
        )
    return issues


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape={matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def _build_report(
    *,
    source_documents: list[Document],
    segments: list[Document],
    samples: list[PackedSample],
    density: float,
    shard_densities: list[float],
    segmentation: dict[str, int],
    clustering: dict[str, Any],
    allocation: dict[str, Any],
    config: DataSculptConfig,
) -> dict[str, Any]:
    total_tokens = sum(int(sample.stats["tokens"]) for sample in samples)
    truncated_tokens = sum(int(sample.stats["truncated_tokens"]) for sample in samples)
    eligibility_issues = _paper_baseline_eligibility_issues(config)
    controlled_issues = _controlled_training_eligibility_issues(config)
    return {
        "method": "datasculpt_original",
        "execution": "controlled_single_node",
        "fidelity": "paper_algorithms_1_and_2",
        "paper_baseline_eligible": not eligibility_issues,
        "paper_baseline_eligibility_issues": eligibility_issues,
        "controlled_training_eligible": not controlled_issues,
        "controlled_training_eligibility_issues": controlled_issues,
        "software_versions": _software_versions(),
        "reference": {
            "paper": DATASCULPT_PAPER,
            "repository": DATASCULPT_OFFICIAL_REPOSITORY,
            "commit": DATASCULPT_REFERENCE_COMMIT,
            "compatibility_note": (
                "Paper Algorithms 1 and 2 are authoritative. "
                "Cloud orchestration and broken hard-coded paths are replaced. "
                "Published alpha/beta/lambda values are unavailable and are recorded explicitly."
            ),
            "unpublished_choices": [
                "The paper does not publish alpha, beta, or lambda; controlled defaults are 1.0.",
                "The paper does not publish semantic-density subset boundaries; "
                "density_shard_size fixes them deterministically.",
            ],
        },
        "documents": len(source_documents),
        "segments": len(segments),
        "windows": len(samples),
        "total_tokens": total_tokens,
        "truncated_tokens": truncated_tokens,
        "average_utilization": round(
            total_tokens / max(len(samples) * config.max_tokens, 1),
            6,
        ),
        "semantic_density": density,
        "semantic_density_shards": shard_densities,
        "segmentation": segmentation,
        "clustering": clustering,
        "allocation": allocation,
        # Retain the old top-level report fields for downstream compatibility.
        "clusters": int(clustering["cluster_count"]),
        "cluster_sizes": list(clustering["cluster_sizes"]),
        "config": {
            **asdict(config),
            "work_dir": str(config.work_dir) if config.work_dir else None,
            "tokenizer": active_tokenizer_name(),
        },
    }


def _empty_report(config: DataSculptConfig) -> dict[str, Any]:
    eligibility_issues = _paper_baseline_eligibility_issues(config)
    controlled_issues = _controlled_training_eligibility_issues(config)
    return {
        "method": "datasculpt_original",
        "execution": "controlled_single_node",
        "fidelity": "paper_algorithms_1_and_2",
        "paper_baseline_eligible": not eligibility_issues,
        "paper_baseline_eligibility_issues": eligibility_issues,
        "controlled_training_eligible": not controlled_issues,
        "controlled_training_eligibility_issues": controlled_issues,
        "software_versions": _software_versions(),
        "documents": 0,
        "segments": 0,
        "windows": 0,
        "total_tokens": 0,
        "truncated_tokens": 0,
        "average_utilization": 0.0,
        "semantic_density": 0.0,
        "semantic_density_shards": [],
        "segmentation": {
            "source_documents": 0,
            "segments": 0,
            "source_content_tokens": 0,
            "segmented_content_tokens": 0,
            "discarded_content_tokens": 0,
        },
        "clustering": {
            "algorithm": "paper_algorithm_1_isodata_variant",
            "initial_cluster_count": 0,
            "cluster_count": 0,
            "cluster_sizes": [],
            "iterations": [],
            "search_backend": config.search_backend,
        },
        "allocation": {
            "algorithm": "paper_algorithm_2_semantic_driven_largest_fit",
            "objective": config.allocation_objective,
            "windows": 0,
            "allocated_segments": 0,
            "dropped_segments": 0,
            "allocated_segment_tokens": 0,
            "dropped_segment_tokens": 0,
        },
        "clusters": 0,
        "cluster_sizes": [],
        "config": {
            **asdict(config),
            "work_dir": str(config.work_dir) if config.work_dir else None,
            "tokenizer": active_tokenizer_name(),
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


def _software_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    for distribution in ("FlagEmbedding", "faiss-cpu", "transformers"):
        try:
            versions[distribution] = version(distribution)
        except PackageNotFoundError:
            versions[distribution] = None
    return versions


def _progress(
    config: DataSculptConfig,
    values: Iterable,
    *,
    desc: str,
    unit: str,
    position: int,
) -> Iterable:
    return tqdm(
        values,
        desc=desc,
        unit=unit,
        disable=not config.show_progress,
        dynamic_ncols=True,
        leave=False,
        position=position,
        mininterval=1.0,
    )


def _progress_bar(
    config: DataSculptConfig,
    *,
    total: int,
    desc: str,
    position: int,
):
    return tqdm(
        total=total,
        desc=desc,
        unit="stage",
        disable=not config.show_progress,
        dynamic_ncols=True,
        leave=False,
        position=position,
        mininterval=1.0,
    )
