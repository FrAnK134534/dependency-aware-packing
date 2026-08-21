#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify packed-window coverage, uniqueness, and real tokenizer length."
    )
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.documents.is_file() or not args.candidate.is_file():
        raise FileNotFoundError("documents and candidate JSONL must exist")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.output}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer,
        local_files_only=args.local_files_only,
    )
    expected = Counter(_read_document_ids(args.documents))
    observed: Counter[str] = Counter()
    sample_ids: set[str] = set()
    duplicate_sample_ids = 0
    windows = 0
    active_tokens = 0
    max_observed_tokens = 0
    stats_token_mismatches = 0
    overflow_windows = 0
    hasher = hashlib.sha256()

    with args.candidate.open("rb") as handle:
        for raw_line in handle:
            hasher.update(raw_line)
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            windows += 1
            sample_id = str(record.get("sample_id", ""))
            if not sample_id or sample_id in sample_ids:
                duplicate_sample_ids += 1
            sample_ids.add(sample_id)
            observed.update(str(docid) for docid in record.get("docids", []))
            content = str(record.get("content", ""))
            token_count = len(tokenizer.encode(content, add_special_tokens=False))
            active_tokens += token_count
            max_observed_tokens = max(max_observed_tokens, token_count)
            if token_count > args.max_tokens:
                overflow_windows += 1
            declared = int(record.get("stats", {}).get("tokens", -1))
            if declared != token_count:
                stats_token_mismatches += 1

    missing = expected - observed
    unexpected = observed - expected
    duplicate_documents = sum(max(count - expected.get(docid, 0), 0) for docid, count in observed.items())
    report = {
        "documents": str(args.documents),
        "candidate": str(args.candidate),
        "candidate_sha256": hasher.hexdigest(),
        "tokenizer": args.tokenizer,
        "max_tokens": args.max_tokens,
        "expected_documents": sum(expected.values()),
        "observed_documents": sum(observed.values()),
        "unique_expected_documents": len(expected),
        "unique_observed_documents": len(observed),
        "missing_documents": sum(missing.values()),
        "unexpected_documents": sum(unexpected.values()),
        "duplicate_documents": duplicate_documents,
        "windows": windows,
        "duplicate_sample_ids": duplicate_sample_ids,
        "active_tokens": active_tokens,
        "max_observed_tokens": max_observed_tokens,
        "overflow_windows": overflow_windows,
        "stats_token_mismatches": stats_token_mismatches,
    }
    report["valid"] = all(
        report[key] == 0
        for key in (
            "missing_documents",
            "unexpected_documents",
            "duplicate_documents",
            "duplicate_sample_ids",
            "overflow_windows",
            "stats_token_mismatches",
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False))
    if not report["valid"]:
        raise SystemExit(1)


def _read_document_ids(path: Path) -> list[str]:
    docids: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            docid = str(record.get("docid", ""))
            if not docid:
                raise ValueError(f"document without docid in {path}")
            docids.append(docid)
    return docids


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
