#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure Document JSONL size with the target model tokenizer."
    )
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-group-output", type=Path)
    parser.add_argument("--group-key", default="repo")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    return args


def main() -> None:
    args = parse_args()
    started = time.monotonic()
    print(
        f"[START] stage=measure_dataset_tokens documents={args.documents} "
        f"tokenizer={args.tokenizer} batch_size={args.batch_size}",
        flush=True,
    )
    try:
        if not args.documents.is_file():
            raise FileNotFoundError(f"documents file does not exist: {args.documents}")
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required. Install the tokenizer extra first."
            ) from exc

        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer,
            local_files_only=args.local_files_only,
            use_fast=True,
        )
        summary, group_rows = measure_jsonl(
            args.documents,
            tokenizer,
            group_key=args.group_key,
            batch_size=args.batch_size,
            show_progress=not args.no_progress,
        )
        summary["tokenizer"] = args.tokenizer
        summary["group_key"] = args.group_key

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if args.per_group_output:
            write_group_rows(args.per_group_output, group_rows)
    except Exception as exc:
        print(
            f"[ERROR] stage=measure_dataset_tokens error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise

    print(f"[DONE] documents={summary['documents']}")
    print(f"[DONE] tokens={summary['tokens']}")
    print(
        f"[DONE] average_tokens_per_document="
        f"{summary['average_tokens_per_document']:.2f}"
    )
    print(f"[DONE] groups={summary['groups']}")
    print(f"[DONE] input_sha256={summary['input_sha256']}")
    print(f"[DONE] elapsed_seconds={time.monotonic() - started:.1f}")
    print(f"[DONE] output={args.output}")


def measure_jsonl(
    path: Path,
    tokenizer: Any,
    *,
    group_key: str,
    batch_size: int,
    show_progress: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    digest = hashlib.sha256()
    total_documents = 0
    total_tokens = 0
    total_chars = 0
    group_totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"documents": 0, "tokens": 0, "chars": 0}
    )
    batch: list[tuple[str, str]] = []

    with tqdm(
        desc="measure Qwen tokens",
        unit="doc",
        disable=not show_progress,
        dynamic_ncols=True,
        mininterval=1.0,
    ) as progress:
        with path.open("rb") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                digest.update(raw_line)
                if not raw_line.strip():
                    continue
                try:
                    record = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}: {path}") from exc
                content = str(record["content"])
                metadata = dict(record.get("metadata", {}))
                group = str(metadata.get(group_key, ""))
                batch.append((content, group))
                if len(batch) >= batch_size:
                    documents, tokens, chars = measure_batch(batch, tokenizer, group_totals)
                    total_documents += documents
                    total_tokens += tokens
                    total_chars += chars
                    progress.update(documents)
                    progress.set_postfix(tokens=total_tokens, refresh=False)
                    batch.clear()

        if batch:
            documents, tokens, chars = measure_batch(batch, tokenizer, group_totals)
            total_documents += documents
            total_tokens += tokens
            total_chars += chars
            progress.update(documents)

    group_rows = [
        {
            "group": group,
            **totals,
            "average_tokens_per_document": (
                totals["tokens"] / totals["documents"] if totals["documents"] else 0.0
            ),
        }
        for group, totals in group_totals.items()
    ]
    group_rows.sort(key=lambda row: (-int(row["tokens"]), str(row["group"])))

    summary = {
        "documents": total_documents,
        "tokens": total_tokens,
        "characters": total_chars,
        "average_tokens_per_document": (
            total_tokens / total_documents if total_documents else 0.0
        ),
        "groups": len(group_rows),
        "input_sha256": digest.hexdigest(),
    }
    return summary, group_rows


def measure_batch(
    batch: list[tuple[str, str]],
    tokenizer: Any,
    group_totals: dict[str, dict[str, int]],
) -> tuple[int, int, int]:
    contents = [content for content, _ in batch]
    encoded = tokenizer(
        contents,
        add_special_tokens=False,
        padding=False,
        truncation=False,
        verbose=False,
    )
    token_lengths = [len(token_ids) for token_ids in encoded["input_ids"]]
    for (content, group), token_count in zip(batch, token_lengths, strict=True):
        group_totals[group]["documents"] += 1
        group_totals[group]["tokens"] += token_count
        group_totals[group]["chars"] += len(content)
    return len(batch), sum(token_lengths), sum(len(content) for content in contents)


def write_group_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group",
        "documents",
        "tokens",
        "chars",
        "average_tokens_per_document",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
