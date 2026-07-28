#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split documents by repository/collection group to avoid leakage."
    )
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument(
        "--group-key",
        choices=("auto", "repo", "collection", "document_id"),
        default="auto",
        help="Group key used for leakage-safe splitting. 'auto' prefers repo, then collection.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    total_ratio = args.train_ratio + args.validation_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise SystemExit("Split ratios must sum to 1.0.")

    if not args.documents.is_file():
        raise SystemExit(f"[ERROR] documents file does not exist: {args.documents}")

    started = time.monotonic()
    print(
        f"[START] stage=split_dataset input={args.documents} "
        f"group_key={args.group_key} seed={args.seed}",
        flush=True,
    )
    groups, document_count = scan_groups(
        args.documents,
        args.group_key,
        show_progress=not args.no_progress,
    )
    groups = sorted(groups)
    if not groups:
        raise SystemExit("[ERROR] no groups were found in the Document JSONL")
    rng = random.Random(args.seed)
    rng.shuffle(groups)

    train_count, validation_count, _test_count = _split_counts(
        len(groups),
        args.train_ratio,
        args.validation_ratio,
        args.test_ratio,
    )
    train_end = train_count
    validation_end = train_end + validation_count
    split_groups = {
        "train": set(groups[:train_end]),
        "validation": set(groups[train_end:validation_end]),
        "test": set(groups[validation_end:]),
    }

    split_counts = write_split_files(
        args.documents,
        args.output_dir,
        split_groups,
        args.group_key,
        document_count=document_count,
        show_progress=not args.no_progress,
    )

    split_group_record = {
        split: sorted(group_set) for split, group_set in split_groups.items()
    }
    (args.output_dir / "split_groups.json").write_text(
        json.dumps(split_group_record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    for split, group_set in split_groups.items():
        print(
            f"[DONE] {split}_groups={len(group_set)} "
            f"{split}_documents={split_counts[split]}"
        )
    print(f"[DONE] documents={document_count}")
    print(f"[DONE] elapsed_seconds={time.monotonic() - started:.1f}")
    print(f"[DONE] output_dir={args.output_dir}")


def scan_groups(
    documents_path: Path,
    group_key: str,
    *,
    show_progress: bool,
) -> tuple[set[str], int]:
    groups: set[str] = set()
    document_count = 0
    with documents_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(
            tqdm(
                handle,
                desc="scan dataset groups",
                unit="doc",
                disable=not show_progress,
                dynamic_ncols=True,
                mininterval=1.0,
            ),
            start=1,
        ):
            if not line.strip():
                continue
            record = _parse_record(line, documents_path, line_number)
            groups.add(_group_value_from_record(record, group_key))
            document_count += 1
    return groups, document_count


def write_split_files(
    documents_path: Path,
    output_dir: Path,
    split_groups: dict[str, set[str]],
    group_key: str,
    *,
    document_count: int,
    show_progress: bool,
) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    group_to_split = {
        group: split for split, groups in split_groups.items() for group in groups
    }
    temporary_paths = {
        split: output_dir / f".{split}_docs.jsonl.tmp" for split in split_groups
    }
    final_paths = {
        split: output_dir / f"{split}_docs.jsonl" for split in split_groups
    }
    counts = {split: 0 for split in split_groups}
    handles = {}
    try:
        handles = {
            split: path.open("w", encoding="utf-8")
            for split, path in temporary_paths.items()
        }
        with documents_path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(
                tqdm(
                    source,
                    total=document_count,
                    desc="write dataset splits",
                    unit="doc",
                    disable=not show_progress,
                    dynamic_ncols=True,
                    mininterval=1.0,
                ),
                start=1,
            ):
                if not line.strip():
                    continue
                record = _parse_record(line, documents_path, line_number)
                group = _group_value_from_record(record, group_key)
                split = group_to_split.get(group)
                if split is None:
                    raise ValueError(f"Group was not assigned to a split: {group}")
                handles[split].write(line if line.endswith("\n") else line + "\n")
                counts[split] += 1
    except Exception:
        for handle in handles.values():
            handle.close()
        for path in temporary_paths.values():
            path.unlink(missing_ok=True)
        raise
    else:
        for handle in handles.values():
            handle.close()
        for split, temporary_path in temporary_paths.items():
            temporary_path.replace(final_paths[split])
    return counts


def _parse_record(line: str, path: Path, line_number: int) -> dict:
    try:
        return json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path} at line {line_number}") from exc


def _group_value_from_record(record: dict, group_key: str) -> str:
    metadata = dict(record.get("metadata", {}))
    docid = str(record.get("docid", ""))
    if group_key == "repo":
        return str(metadata.get("repo") or "__missing_repo__")
    if group_key == "collection":
        return str(metadata.get("collection") or "__missing_collection__")
    if group_key == "document_id":
        return str(metadata.get("document_id") or docid)
    return str(
        metadata.get("repo")
        or metadata.get("collection")
        or metadata.get("document_id")
        or "__unknown__"
    )


def _group_value(document, group_key: str) -> str:
    if group_key == "repo":
        return document.repo or "__missing_repo__"
    if group_key == "collection":
        return document.collection or "__missing_collection__"
    if group_key == "document_id":
        return document.document_id or document.docid
    return document.repo or document.collection or document.document_id or "__unknown__"


def _split_counts(
    total: int,
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
) -> tuple[int, int, int]:
    if total <= 0:
        return 0, 0, 0
    train_count = int(total * train_ratio)
    validation_count = int(total * validation_ratio)

    if train_ratio > 0 and train_count == 0:
        train_count = 1
    if validation_ratio > 0 and total - train_count > 1 and validation_count == 0:
        validation_count = 1

    test_count = total - train_count - validation_count
    if test_ratio > 0 and test_count == 0 and total >= 3:
        if train_count >= validation_count and train_count > 1:
            train_count -= 1
        elif validation_count > 1:
            validation_count -= 1
        test_count = total - train_count - validation_count

    if test_count < 0:
        overflow = -test_count
        validation_reduction = min(validation_count, overflow)
        validation_count -= validation_reduction
        overflow -= validation_reduction
        train_count = max(train_count - overflow, 0)
        test_count = total - train_count - validation_count
    return train_count, validation_count, test_count


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(
            f"[ERROR] stage=split_dataset "
            f"error={type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise
