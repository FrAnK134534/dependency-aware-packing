#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "implementation" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dapacking.packing.packers import PackingConfig, build_packer, format_document_for_window
from dapacking.data.documents import Document
from dapacking.utils.io import read_documents
from dapacking.utils.tokenization import count_tokens, truncate_to_tokens


DEFAULT_METHOD_PREFIX = "dependency_aware_target_motif_same_docs"
ORDER_MODES = frozenset({"correct", "random", "reverse"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build same-document order controls from an existing packed JSONL."
    )
    parser.add_argument("--documents", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--modes", default="correct,random,reverse")
    parser.add_argument(
        "--method-prefix",
        default=DEFAULT_METHOD_PREFIX,
        help="Output method prefix; mode and _order are appended automatically.",
    )
    parser.add_argument(
        "--method-name",
        action="append",
        default=[],
        metavar="MODE=NAME",
        help="Override one output method name; may be repeated.",
    )
    parser.add_argument(
        "--reorder-all-windows",
        action="store_true",
        help=(
            "Apply random/reverse controls to every window. By default only "
            "windows tagged window_role=dependency_motif are reordered."
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", default="simple")
    parser.add_argument("--tokenizer-local-files-only", action="store_true")
    parser.add_argument("--intra-method-workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = sorted(set(modes) - ORDER_MODES)
    if unknown:
        raise ValueError(f"unknown modes: {', '.join(unknown)}")
    if not args.documents.is_file() or not args.input.is_file():
        raise FileNotFoundError("documents and input packed JSONL must exist")
    if not args.method_prefix.strip():
        raise ValueError("method prefix must not be empty")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    method_by_mode = _resolve_method_names(
        modes,
        prefix=args.method_prefix.strip(),
        overrides=args.method_name,
    )

    packer = build_packer(
        PackingConfig(
            method="dependency_aware_target_motif",
            max_tokens=args.max_tokens,
            seed=args.seed,
            tokenizer_name=args.tokenizer,
            tokenizer_local_files_only=args.tokenizer_local_files_only,
            intra_method_workers=args.intra_method_workers,
            show_progress=True,
        )
    )
    documents = read_documents(
        args.documents,
        show_progress=True,
        progress_desc="motif order ablation: read documents",
    )
    prepared, truncated_by_docid = packer._prepare_documents(documents)  # type: ignore[attr-defined]
    doc_by_id = {document.docid: document for document in prepared}
    outputs = {
        mode: (
            args.output_dir
                / f"{method_by_mode[mode]}_{args.max_tokens}.jsonl"
        ).open("w", encoding="utf-8")
        for mode in modes
    }
    counts = {mode: 0 for mode in modes}
    order_fit_truncated = {mode: 0 for mode in modes}

    try:
        with args.input.open("r", encoding="utf-8") as source:
            for sample_index, line in enumerate(source):
                if not line.strip():
                    continue
                record = json.loads(line)
                base_docids = [str(docid) for docid in record.get("docids", [])]
                role = str(record.get("stats", {}).get("window_role", ""))
                ordered_by_mode = {
                    mode: _reorder_docids(
                        base_docids,
                        role=role,
                        mode=mode,
                        seed=args.seed + sample_index,
                        reorder_all_windows=args.reorder_all_windows,
                    )
                    for mode in modes
                }
                for ordered_docids in ordered_by_mode.values():
                    if sorted(ordered_docids) != sorted(base_docids):
                        raise RuntimeError("order ablation changed the selected document set")

                shared_docs, extra_truncated = _fit_shared_content_for_all_orders(
                    ordered_by_mode,
                    doc_by_id,
                    max_tokens=args.max_tokens,
                )
                for mode in modes:
                    ordered_docids = ordered_by_mode[mode]
                    window_documents = [shared_docs[docid] for docid in ordered_docids]
                    sample = packer._make_sample(  # type: ignore[attr-defined]
                        sample_index,
                        window_documents,
                        packer._sample_truncated_tokens(  # type: ignore[attr-defined]
                            window_documents,
                            truncated_by_docid,
                        )
                        + extra_truncated,
                    )
                    method = method_by_mode[mode]
                    sample.sample_id = f"{method}_{sample_index:06d}"
                    sample.method = method
                    sample.stats.update(
                        {
                            "window_role": role,
                            "motif_count": int(record.get("stats", {}).get("motif_count", 0)),
                            "motif_doc_ratio": float(
                                record.get("stats", {}).get("motif_doc_ratio", 0.0)
                            ),
                            "order_ablation": (
                                mode
                                if args.reorder_all_windows or role == "dependency_motif"
                                else "unchanged"
                            ),
                            "order_fit_truncated_tokens": extra_truncated,
                        }
                    )
                    if int(sample.stats["tokens"]) > args.max_tokens:
                        raise RuntimeError(
                            f"reordered sample exceeds max tokens: {sample.sample_id} "
                            f"tokens={sample.stats['tokens']}"
                        )
                    outputs[mode].write(
                        json.dumps(sample.to_json(), ensure_ascii=False) + "\n"
                    )
                    counts[mode] += 1
                    order_fit_truncated[mode] += extra_truncated
                if (sample_index + 1) % 10_000 == 0:
                    print(f"[PROGRESS] windows={sample_index + 1}", flush=True)
    finally:
        for handle in outputs.values():
            handle.close()

    for mode in modes:
        path = args.output_dir / f"{method_by_mode[mode]}_{args.max_tokens}.jsonl"
        print(
            f"[DONE] mode={mode} windows={counts[mode]} "
            f"order_fit_truncated_tokens={order_fit_truncated[mode]} output={path}"
        )


def _fit_shared_content_for_all_orders(
    ordered_by_mode: dict[str, list[str]],
    doc_by_id: dict[str, Document],
    *,
    max_tokens: int,
) -> tuple[dict[str, Document], int]:
    """Make every requested order fit using one identical adjusted document set.

    BPE token counts can change by a few tokens when the exact same document
    wrappers are reordered. When that happens, trim the longest document once
    and apply that identical content to every order. This keeps the document
    selection and content controlled across correct/random/reverse variants.
    """

    unique_docids = list(dict.fromkeys(
        docid for ordered in ordered_by_mode.values() for docid in ordered
    ))
    shared_docs = {docid: doc_by_id[docid] for docid in unique_docids}
    extra_truncated = 0

    for _ in range(32):
        unique_orders = set(tuple(ordered) for ordered in ordered_by_mode.values())
        max_observed = max(
            count_tokens(
                "\n\n".join(
                    format_document_for_window(shared_docs[docid]) for docid in ordered
                )
            )
            for ordered in unique_orders
        )
        if max_observed <= max_tokens:
            return shared_docs, extra_truncated

        overflow = max_observed - max_tokens
        longest = max(shared_docs.values(), key=lambda document: count_tokens(document.content))
        content_tokens = count_tokens(longest.content)
        keep_tokens = content_tokens - overflow - 8
        if keep_tokens < 1:
            raise RuntimeError(
                f"cannot fit reordered window without removing document {longest.docid}"
            )
        content, truncated = truncate_to_tokens(longest.content, keep_tokens)
        if truncated <= 0:
            raise RuntimeError(f"failed to reduce reordered window containing {longest.docid}")
        shared_docs[longest.docid] = Document(longest.docid, content, longest.metadata)
        extra_truncated += truncated

    raise RuntimeError("failed to fit reordered window after 32 truncation attempts")


def _resolve_method_names(
    modes: list[str],
    *,
    prefix: str,
    overrides: list[str],
) -> dict[str, str]:
    names = {mode: f"{prefix}_{mode}_order" for mode in modes}
    seen: set[str] = set()
    for value in overrides:
        if "=" not in value:
            raise ValueError(f"method name override must be MODE=NAME, got {value!r}")
        mode, name = (part.strip() for part in value.split("=", 1))
        if mode not in names:
            raise ValueError(f"method name override has inactive mode {mode!r}")
        if mode in seen:
            raise ValueError(f"duplicate method name override for mode {mode!r}")
        if not name:
            raise ValueError(f"method name override is empty for mode {mode!r}")
        names[mode] = name
        seen.add(mode)
    if len(set(names.values())) != len(names):
        raise ValueError("output method names must be unique")
    return names


def _reorder_docids(
    docids: list[str],
    *,
    role: str,
    mode: str,
    seed: int,
    reorder_all_windows: bool = False,
) -> list[str]:
    ordered = list(docids)
    should_reorder = reorder_all_windows or role == "dependency_motif"
    if mode == "correct" or not should_reorder or len(ordered) < 2:
        return ordered
    if mode == "reverse":
        return list(reversed(ordered))
    rng = random.Random(seed)
    rng.shuffle(ordered)
    if ordered == docids:
        ordered = ordered[1:] + ordered[:1]
    return ordered


if __name__ == "__main__":
    main()
