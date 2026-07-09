#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.graph.dependency import SOFT_DEPENDENCY_LABELS, WEAK_DEPENDENCY_LABELS
from dapacking.graph.edges import DependencyEdge, read_dependency_edges, write_dependency_edges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge hard dependency edges and rule-based soft dependency edges."
    )
    parser.add_argument("--hard-edges", required=True, type=Path)
    parser.add_argument("--soft-edges", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-weight", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hard_edges = read_dependency_edges(args.hard_edges)
    soft_edges = read_dependency_edges(args.soft_edges)
    merged = merge_dependency_edges(hard_edges, soft_edges, max_weight=args.max_weight)
    write_dependency_edges(args.output, merged)
    print(f"hard_edges={len(hard_edges)}")
    print(f"soft_edges={len(soft_edges)}")
    print(f"merged_edges={len(merged)}")
    print(f"output={args.output}")


def merge_dependency_edges(
    hard_edges: list[DependencyEdge],
    soft_edges: list[DependencyEdge],
    max_weight: float = 2.0,
) -> list[DependencyEdge]:
    by_pair: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
    for edge in hard_edges:
        item = by_pair.setdefault(
            (edge.source_docid, edge.target_docid),
            _empty_item(edge.source_docid, edge.target_docid),
        )
        item["hard_weight"] += edge.weight
        item["metadata"].update(edge.metadata)
        item["hard_labels"].extend(_edge_labels(edge))
        item["hard_relations"].append(edge.relation)

    for edge in soft_edges:
        item = by_pair.setdefault(
            (edge.source_docid, edge.target_docid),
            _empty_item(edge.source_docid, edge.target_docid),
        )
        item["soft_weight"] += edge.weight
        item["soft_features"].append(edge.metadata.get("soft_features", {}))
        item["soft_labels"].extend(_edge_labels(edge))
        item["soft_relations"].append(edge.relation)
        for key, value in edge.metadata.items():
            item["metadata"].setdefault(key, value)

    merged: list[DependencyEdge] = []
    for item in by_pair.values():
        labels = _ordered_labels(item["hard_labels"], item["soft_labels"])
        weight = min(float(item["hard_weight"] + item["soft_weight"]), max_weight)
        metadata = dict(item["metadata"])
        metadata.update(
            {
                "labels": labels,
                "hard_labels": _dedupe(item["hard_labels"]),
                "soft_labels": _dedupe(item["soft_labels"]),
                "hard_weight": round(float(item["hard_weight"]), 6),
                "soft_weight": round(float(item["soft_weight"]), 6),
                "hard_relations": _dedupe(item["hard_relations"]),
                "soft_relations": _dedupe(item["soft_relations"]),
                "soft_features": item["soft_features"],
            }
        )
        merged.append(
            DependencyEdge(
                source_docid=item["source_docid"],
                target_docid=item["target_docid"],
                relation="+".join(labels),
                weight=round(weight, 6),
                metadata=metadata,
            )
        )
    return merged


def _empty_item(source_docid: str, target_docid: str) -> dict[str, Any]:
    return {
        "source_docid": source_docid,
        "target_docid": target_docid,
        "metadata": {},
        "hard_weight": 0.0,
        "soft_weight": 0.0,
        "hard_labels": [],
        "soft_labels": [],
        "hard_relations": [],
        "soft_relations": [],
        "soft_features": [],
    }


def _edge_labels(edge: DependencyEdge) -> list[str]:
    labels = edge.metadata.get("labels")
    if isinstance(labels, list):
        return [str(label) for label in labels]
    return [label for label in edge.relation.split("+") if label]


def _ordered_labels(hard_labels: list[str], soft_labels: list[str]) -> list[str]:
    hard = [label for label in hard_labels if label not in WEAK_DEPENDENCY_LABELS]
    weak = [label for label in hard_labels if label in WEAK_DEPENDENCY_LABELS]
    soft = [label for label in soft_labels if label in SOFT_DEPENDENCY_LABELS]
    other_soft = [label for label in soft_labels if label not in SOFT_DEPENDENCY_LABELS]
    return _dedupe(hard + soft + other_soft + weak)


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


if __name__ == "__main__":
    main()
