from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


CONTROL_RELATIONS = frozenset({"same_group_non_edge", "random_cross_group"})


@dataclass(frozen=True)
class ContextGainSummary:
    run: str
    source_files: str
    scope: str
    relation: str
    records: int
    cluster_count: int
    cluster_mean_context_gain: float | None
    cluster_ci95_low: float | None
    cluster_ci95_high: float | None
    mean_context_gain: float
    median_context_gain: float
    trimmed_mean_context_gain: float
    token_weighted_context_gain: float
    std_context_gain: float
    ci95_low: float
    ci95_high: float
    positive_context_gain_rate: float
    negative_context_gain_rate: float
    mean_loss_without_dependency: float
    mean_loss_with_dependency: float
    p05_context_gain: float
    p95_context_gain: float
    min_context_gain: float
    max_context_gain: float
    target_tokens: int

    def to_row(self) -> dict[str, Any]:
        return asdict(self)


def read_context_gain_records(path: str | Path) -> list[dict[str, Any]]:
    input_path = Path(path)
    records: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {input_path} at line {line_number}: {exc}"
                ) from exc
            _validate_record(record, input_path, line_number)
            records.append(record)
    if not records:
        raise ValueError(f"No context-gain records found in {input_path}")
    return records


def summarize_context_gain_records(
    records: list[dict[str, Any]],
    *,
    run: str,
    source_files: Iterable[str | Path],
    bootstrap_samples: int = 2000,
    seed: int = 42,
    trim_fraction: float = 0.05,
    cluster_field: str | None = None,
) -> list[ContextGainSummary]:
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative")
    if not 0.0 <= trim_fraction < 0.5:
        raise ValueError("trim_fraction must be in [0, 0.5)")
    if not records:
        raise ValueError("records must not be empty")

    source_label = ";".join(str(Path(path)) for path in source_files)
    by_relation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_relation[str(record.get("primary_relation", "unknown"))].append(record)

    summaries: list[ContextGainSummary] = []
    dependency_records = [
        record
        for relation, relation_records in by_relation.items()
        if relation not in CONTROL_RELATIONS
        for record in relation_records
    ]
    if dependency_records:
        summaries.append(
            _summarize_group(
                dependency_records,
                run=run,
                source_files=source_label,
                scope="overall_dependency",
                relation="ALL_DEPENDENCY",
                bootstrap_samples=bootstrap_samples,
                seed=_derived_seed(seed, run, "ALL_DEPENDENCY"),
                trim_fraction=trim_fraction,
                cluster_field=cluster_field,
            )
        )

    for relation in sorted(by_relation):
        summaries.append(
            _summarize_group(
                by_relation[relation],
                run=run,
                source_files=source_label,
                scope="control" if relation in CONTROL_RELATIONS else "relation",
                relation=relation,
                bootstrap_samples=bootstrap_samples,
                seed=_derived_seed(seed, run, relation),
                trim_fraction=trim_fraction,
                cluster_field=cluster_field,
            )
        )
    return summaries


def macro_relation_metrics(
    summaries: Iterable[ContextGainSummary],
) -> tuple[float | None, float | None]:
    relation_summaries = [summary for summary in summaries if summary.scope == "relation"]
    if not relation_summaries:
        return None, None
    return (
        statistics.fmean(summary.mean_context_gain for summary in relation_summaries),
        statistics.fmean(
            summary.positive_context_gain_rate for summary in relation_summaries
        ),
    )


def _summarize_group(
    records: list[dict[str, Any]],
    *,
    run: str,
    source_files: str,
    scope: str,
    relation: str,
    bootstrap_samples: int,
    seed: int,
    trim_fraction: float,
    cluster_field: str | None,
) -> ContextGainSummary:
    gains = [float(record["context_gain"]) for record in records]
    losses_without = [float(record["loss_without_dependency"]) for record in records]
    losses_with = [float(record["loss_with_dependency"]) for record in records]
    token_counts = [
        int(
            record.get(
                "target_tokens_with_dependency",
                record.get("target_tokens_without_dependency", 0),
            )
        )
        for record in records
    ]
    sorted_gains = sorted(gains)
    trim_count = int(len(sorted_gains) * trim_fraction)
    trimmed = (
        sorted_gains[trim_count : len(sorted_gains) - trim_count]
        if trim_count and 2 * trim_count < len(sorted_gains)
        else sorted_gains
    )
    ci_low, ci_high = _bootstrap_mean_ci(gains, bootstrap_samples, seed)
    total_tokens = sum(token_counts)
    weighted_gain = (
        sum(gain * tokens for gain, tokens in zip(gains, token_counts, strict=True))
        / total_tokens
        if total_tokens > 0
        else statistics.fmean(gains)
    )
    cluster_count = 0
    cluster_mean: float | None = None
    cluster_ci_low: float | None = None
    cluster_ci_high: float | None = None
    if cluster_field is not None:
        gains_by_cluster: dict[str, list[float]] = defaultdict(list)
        for record, gain in zip(records, gains, strict=True):
            raw_cluster = record.get(cluster_field)
            if raw_cluster is None and isinstance(record.get("metadata"), dict):
                raw_cluster = record["metadata"].get(cluster_field)
            cluster = str(raw_cluster or "").strip()
            if not cluster:
                raise ValueError(
                    f"record is missing non-empty cluster field {cluster_field!r}"
                )
            gains_by_cluster[cluster].append(gain)
        cluster_means = [
            statistics.fmean(gains_by_cluster[key])
            for key in sorted(gains_by_cluster)
        ]
        cluster_count = len(cluster_means)
        cluster_mean = statistics.fmean(cluster_means)
        cluster_ci_low, cluster_ci_high = _bootstrap_mean_ci(
            cluster_means,
            bootstrap_samples,
            _derived_seed(seed, run, f"{relation}:{cluster_field}"),
        )
    return ContextGainSummary(
        run=run,
        source_files=source_files,
        scope=scope,
        relation=relation,
        records=len(records),
        cluster_count=cluster_count,
        cluster_mean_context_gain=cluster_mean,
        cluster_ci95_low=cluster_ci_low,
        cluster_ci95_high=cluster_ci_high,
        mean_context_gain=statistics.fmean(gains),
        median_context_gain=statistics.median(gains),
        trimmed_mean_context_gain=statistics.fmean(trimmed),
        token_weighted_context_gain=weighted_gain,
        std_context_gain=statistics.stdev(gains) if len(gains) > 1 else 0.0,
        ci95_low=ci_low,
        ci95_high=ci_high,
        positive_context_gain_rate=sum(gain > 0 for gain in gains) / len(gains),
        negative_context_gain_rate=sum(gain < 0 for gain in gains) / len(gains),
        mean_loss_without_dependency=statistics.fmean(losses_without),
        mean_loss_with_dependency=statistics.fmean(losses_with),
        p05_context_gain=_quantile(sorted_gains, 0.05),
        p95_context_gain=_quantile(sorted_gains, 0.95),
        min_context_gain=min(gains),
        max_context_gain=max(gains),
        target_tokens=total_tokens,
    )


def _bootstrap_mean_ci(values: list[float], samples: int, seed: int) -> tuple[float, float]:
    if samples == 0 or len(values) == 1:
        mean = statistics.fmean(values)
        return mean, mean
    rng = random.Random(seed)
    count = len(values)
    means = [
        statistics.fmean(values[rng.randrange(count)] for _ in range(count))
        for _ in range(samples)
    ]
    means.sort()
    return _quantile(means, 0.025), _quantile(means, 0.975)


def _quantile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("quantile input must not be empty")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _derived_seed(seed: int, run: str, relation: str) -> int:
    payload = f"{seed}:{run}:{relation}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _validate_record(record: dict[str, Any], path: Path, line_number: int) -> None:
    required = {
        "context_gain",
        "loss_without_dependency",
        "loss_with_dependency",
        "primary_relation",
    }
    missing = sorted(required - record.keys())
    if missing:
        raise ValueError(f"Missing fields {missing} in {path} at line {line_number}")
    for key in ("context_gain", "loss_without_dependency", "loss_with_dependency"):
        value = float(record[key])
        if not math.isfinite(value):
            raise ValueError(f"Non-finite {key} in {path} at line {line_number}: {value}")
