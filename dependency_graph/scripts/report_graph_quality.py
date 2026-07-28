#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.graph.dependency import SOFT_DEPENDENCY_LABELS, WEAK_DEPENDENCY_LABELS
from dapacking.graph.edges import read_dependency_edges
from dapacking.utils.io import read_documents


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a dependency graph quality report.")
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--edges", required=True, type=Path)
    parser.add_argument("--split-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    if not args.documents.is_file():
        raise FileNotFoundError(f"Document JSONL does not exist: {args.documents}")
    if not args.edges.is_file():
        raise FileNotFoundError(f"dependency edge JSONL does not exist: {args.edges}")
    print(
        f"[START] stage=report_graph_quality documents={args.documents} "
        f"edges={args.edges}",
        flush=True,
    )
    documents = read_documents(
        args.documents,
        show_progress=not args.no_progress,
        progress_desc="graph quality: read documents",
    )
    edges = read_dependency_edges(
        args.edges,
        show_progress=not args.no_progress,
        progress_desc="graph quality: read edges",
    )
    print(
        f"[STAGE] analyze graph documents={len(documents)} edges={len(edges)}",
        flush=True,
    )
    report = render_report(
        documents,
        edges,
        args.split_dir,
        show_progress=not args.no_progress,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"[DONE] documents={len(documents)}")
    print(f"[DONE] edges={len(edges)}")
    print(f"[DONE] elapsed_seconds={time.monotonic() - started:.1f}")
    print(f"[DONE] output={args.output}")


def render_report(
    documents,
    edges,
    split_dir: Path | None = None,
    *,
    show_progress: bool = False,
) -> str:
    doc_by_id = {document.docid: document for document in documents}
    groups = [_group_value(document) for document in documents]
    source_types = Counter(document.source_type for document in documents)
    languages = Counter(str(document.metadata.get("language", "unknown")) for document in documents)
    licenses = Counter(str(document.metadata.get("license", "unknown")) or "unknown" for document in documents)
    group_counts = Counter(groups)
    relation_counts: Counter[str] = Counter()
    hard_relation_counts: Counter[str] = Counter()
    soft_relation_counts: Counter[str] = Counter()
    weak_relation_counts: Counter[str] = Counter()
    soft_gate_counts: Counter[str] = Counter()
    source_type_pair_counts: Counter[str] = Counter()
    in_degree: Counter[str] = Counter()
    out_degree: Counter[str] = Counter()
    weighted_degree: Counter[str] = Counter()
    missing_evidence: Counter[str] = Counter()
    hard_edges = 0
    soft_edges = 0
    weak_edges = 0
    for edge in tqdm(
        edges,
        desc="graph quality: analyze edges",
        unit="edge",
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
    ):
        labels = edge.metadata.get("labels") or edge.relation.split("+")
        label_set = {str(label) for label in labels}
        source_doc = doc_by_id.get(edge.source_docid)
        target_doc = doc_by_id.get(edge.target_docid)
        source_type = source_doc.source_type if source_doc else "missing_source"
        target_type = target_doc.source_type if target_doc else "missing_target"
        in_degree[edge.target_docid] += 1
        out_degree[edge.source_docid] += 1
        weighted_degree[edge.source_docid] += edge.weight
        weighted_degree[edge.target_docid] += edge.weight
        source_type_pair_counts[f"{source_type} -> {target_type}"] += 1

        for label in label_set:
            relation_counts[label] += 1
            if label in SOFT_DEPENDENCY_LABELS:
                soft_relation_counts[label] += 1
            elif label in WEAK_DEPENDENCY_LABELS:
                weak_relation_counts[label] += 1
            else:
                hard_relation_counts[label] += 1
                if not edge.metadata.get("source_path") or not edge.metadata.get("target_path"):
                    missing_evidence[label] += 1

        gate_hits = edge.metadata.get("soft_gate_hits", [])
        if isinstance(gate_hits, list):
            for gate in gate_hits:
                soft_gate_counts[str(gate)] += 1
        if label_set & SOFT_DEPENDENCY_LABELS and not gate_hits:
            missing_evidence["soft_gate_hits"] += 1

        if label_set & SOFT_DEPENDENCY_LABELS:
            soft_edges += 1
        elif label_set and label_set <= WEAK_DEPENDENCY_LABELS:
            weak_edges += 1
        else:
            hard_edges += 1

    split_audit = _split_audit(split_dir) if split_dir else ("not_provided", {})

    lines = [
        "# Dependency Graph Quality Report",
        "",
        "## Summary",
        "",
        f"- num_documents: {len(documents)}",
        f"- num_groups: {len(set(groups))}",
        f"- num_edges: {len(edges)}",
        f"- hard_edge_count: {hard_edges}",
        f"- soft_edge_count: {soft_edges}",
        f"- weak_edge_count: {weak_edges}",
        f"- split_group_overlap: {split_audit[0]}",
        "",
        "## Source Type Distribution",
        "",
        _markdown_table(source_types),
        "",
        "## Language Distribution",
        "",
        _markdown_table(languages),
        "",
        "## License Distribution",
        "",
        _markdown_table(licenses),
        "",
        "## Collection Or Repo Distribution",
        "",
        _markdown_table(group_counts, limit=80),
        "",
        "## Relation Distribution",
        "",
        _markdown_table(relation_counts, limit=80),
        "",
        "## Hard Relation Distribution",
        "",
        _markdown_table(hard_relation_counts, limit=80),
        "",
        "## Soft Relation Distribution",
        "",
        _markdown_table(soft_relation_counts, limit=80),
        "",
        "## Weak Relation Distribution",
        "",
        _markdown_table(weak_relation_counts, limit=80),
        "",
        "## Soft Gate-Hit Distribution",
        "",
        _markdown_table(soft_gate_counts, limit=80),
        "",
        "## Source Type Pair Distribution",
        "",
        _markdown_table(source_type_pair_counts, limit=80),
        "",
        "## Top Hub Documents",
        "",
        _hub_table(doc_by_id, in_degree, out_degree, weighted_degree, limit=30),
        "",
        "## Evidence Metadata Checks",
        "",
        _markdown_table(missing_evidence, limit=80),
        "",
        "## Coverage Checks",
        "",
    ]
    for source_type in ("source", "test", "docs", "config", "example", "readme"):
        lines.append(f"- has_{source_type}: {source_types[source_type] > 0}")
    for source_type in ("api_doc", "tutorial", "technical_doc"):
        lines.append(f"- has_{source_type}: {source_types[source_type] > 0}")
    lines.extend(
        [
            f"- same_directory_edges: {relation_counts['same_directory']}",
            f"- same_collection_edges: {relation_counts['same_collection']}",
            f"- hyperlink_edges: {relation_counts['hyperlink_relation']}",
            f"- api_doc_usage_edges: {relation_counts['api_doc_usage_relation']}",
            f"- definition_usage_edges: {relation_counts['definition_usage_relation']}",
            "",
            "## Split Groups",
            "",
            "```json",
            json.dumps(split_audit[1], ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _group_value(document) -> str:
    return document.repo or document.collection or document.document_id or "__unknown__"


def _markdown_table(counter: Counter[str], limit: int | None = None) -> str:
    rows = counter.most_common(limit)
    if not rows:
        return "| value | count |\n| --- | ---: |\n"
    lines = ["| value | count |", "| --- | ---: |"]
    for value, count in rows:
        lines.append(f"| `{value}` | {count} |")
    return "\n".join(lines)


def _hub_table(
    doc_by_id: dict[str, object],
    in_degree: Counter[str],
    out_degree: Counter[str],
    weighted_degree: Counter[str],
    limit: int = 30,
) -> str:
    docids = set(in_degree) | set(out_degree) | set(weighted_degree)
    ranked = sorted(
        docids,
        key=lambda docid: (
            in_degree[docid] + out_degree[docid],
            weighted_degree[docid],
            docid,
        ),
        reverse=True,
    )[:limit]
    if not ranked:
        return "| docid | group | source_type | in_edges | out_edges | weighted_degree |\n| --- | --- | --- | ---: | ---: | ---: |\n"

    lines = [
        "| docid | group | source_type | in_edges | out_edges | weighted_degree |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for docid in ranked:
        document = doc_by_id.get(docid)
        group = _group_value(document) if document else "missing"
        source_type = document.source_type if document else "missing"
        lines.append(
            "| `{}` | `{}` | `{}` | {} | {} | {:.4f} |".format(
                docid,
                group,
                source_type,
                in_degree[docid],
                out_degree[docid],
                weighted_degree[docid],
            )
        )
    return "\n".join(lines)


def _split_audit(split_dir: Path | None) -> tuple[str, dict[str, object]]:
    if not split_dir:
        return "not_provided", {}
    split_path = split_dir / "split_groups.json"
    if not split_path.exists():
        return "missing_split_groups_json", {}
    split_groups = json.loads(split_path.read_text(encoding="utf-8"))
    sets = {split: set(groups) for split, groups in split_groups.items()}
    overlaps: dict[str, list[str]] = {}
    names = sorted(sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = sorted(sets[left] & sets[right])
            if overlap:
                overlaps[f"{left}_vs_{right}"] = overlap
    if overlaps:
        return "overlap_found", {"splits": split_groups, "overlaps": overlaps}
    counts = {split: len(groups) for split, groups in split_groups.items()}
    return "none", {"counts": counts}


def _entrypoint() -> None:
    try:
        main()
    except Exception as exc:
        print(
            f"[ERROR] stage=report_graph_quality "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise


if __name__ == "__main__":
    _entrypoint()
