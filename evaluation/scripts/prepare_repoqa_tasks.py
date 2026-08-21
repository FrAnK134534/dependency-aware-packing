#!/usr/bin/env python
"""Freeze RepoQA tasks by calling the pinned official context constructor."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any


CONTEXT_TOKENIZER_REPO = "codellama/CodeLlama-7b-Instruct-hf"
OFFICIAL_LANGUAGES = ("python", "cpp", "java", "typescript", "rust")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a reusable, provenance-frozen RepoQA task JSONL."
    )
    parser.add_argument("--tool-root", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--context-tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--code-context-size", type=int, default=8192)
    parser.add_argument(
        "--languages",
        nargs="+",
        choices=OFFICIAL_LANGUAGES,
        default=list(OFFICIAL_LANGUAGES),
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tokenizer_hashes(root: Path) -> dict[str, str]:
    names = (
        "config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
    )
    result = {}
    for name in names:
        path = root / name
        if path.is_file():
            result[name] = sha256(path)
    if not result:
        raise FileNotFoundError(f"no tokenizer files found under {root}")
    return result


def tokenizer_revision(root: Path) -> str | None:
    metadata = root / ".cache" / "huggingface" / "download" / "tokenizer.model.metadata"
    if not metadata.is_file():
        return None
    first_line = metadata.read_text(encoding="utf-8").splitlines()[0].strip()
    return first_line or None


def task_key(task: dict[str, Any]) -> str:
    return f"{task['language']}::{task['repo']}::{task['name']}"


def iter_repoqa_tasks(
    dataset: dict[str, list[dict[str, Any]]],
    *,
    languages: list[str],
    code_context_size: int,
    make_code_context: Callable[..., dict[str, Any]],
    topological_sort: Callable[[dict[str, list[str]]], list[str]],
    instruction: str,
    template: str,
) -> Iterator[dict[str, Any]]:
    """Yield tasks in the same language/repository/needle order as RepoQA v0.1.2."""

    for language in languages:
        for repo in dataset[language]:
            needles = repo.get("needles", [])
            if not needles:
                continue
            ordered_paths = topological_sort(repo["dependency"])
            file_content_list = [(path, repo["content"][path]) for path in ordered_paths]
            for index, needle in enumerate(needles):
                position_ratio = (index + 0.5) / len(needles)
                task = {
                    "repo": repo["repo"],
                    "name": needle["name"],
                    "language": language,
                    "path": needle["path"],
                    "position_ratio": position_ratio,
                    "description": f"\nFunction Description:{needle['description']}\n",
                    "instruction": instruction,
                    "template": template,
                }
                task.update(
                    make_code_context(
                        needle,
                        file_content_list,
                        position_ratio=position_ratio,
                        code_context_size=code_context_size,
                        language=language,
                    )
                )
                yield task


def _import_official_modules(tool_root: Path) -> tuple[Any, Any]:
    sys.path.insert(0, str(tool_root.resolve()))
    import repoqa.search_needle_function as search_needle_function
    from repoqa.utility import topological_sort

    module_path = Path(search_needle_function.__file__).resolve()
    if tool_root.resolve() not in module_path.parents:
        raise RuntimeError(f"RepoQA imported from unexpected path: {module_path}")
    return search_needle_function, topological_sort


def _manifest_payload(args: argparse.Namespace, tool_commit: str) -> dict[str, Any]:
    official_script = args.tool_root / "repoqa" / "search_needle_function.py"
    return {
        "status": "running",
        "tool_root": str(args.tool_root),
        "tool_commit": tool_commit,
        "official_builder_sha256": sha256(official_script),
        "wrapper_sha256": sha256(Path(__file__)),
        "dataset": str(args.dataset),
        "dataset_sha256": sha256(args.dataset),
        "context_tokenizer": str(args.context_tokenizer),
        "context_tokenizer_repo": CONTEXT_TOKENIZER_REPO,
        "context_tokenizer_revision": tokenizer_revision(args.context_tokenizer),
        "context_tokenizer_files": tokenizer_hashes(args.context_tokenizer),
        "code_context_size": args.code_context_size,
        "languages": args.languages,
        "limit": args.limit,
    }


def _verify_resume_manifest(existing: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in expected.items():
        if key == "status":
            continue
        if existing.get(key) != value:
            raise RuntimeError(
                f"resume manifest mismatch for {key}: {existing.get(key)!r} != {value!r}"
            )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    if args.code_context_size <= 0:
        raise ValueError("code-context-size must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    for path in (args.tool_root, args.context_tokenizer):
        if not path.is_dir():
            raise FileNotFoundError(path)
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)

    tool_commit = subprocess.check_output(
        ["git", "-C", str(args.tool_root), "rev-parse", "HEAD"], text=True
    ).strip()
    expected_manifest = _manifest_payload(args, tool_commit)

    completed_keys: set[str] = set()
    if args.output.exists() or manifest_path.exists():
        if not args.resume or not args.output.is_file() or not manifest_path.is_file():
            raise FileExistsError(
                f"refusing existing output without a complete --resume pair: {args.output}"
            )
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _verify_resume_manifest(existing_manifest, expected_manifest)
        with args.output.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    key = task_key(json.loads(line))
                    if key in completed_keys:
                        raise RuntimeError(f"duplicate task in existing output: {key}")
                    completed_keys.add(key)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(manifest_path, expected_manifest)

    from transformers import AutoTokenizer

    frozen_tokenizer = AutoTokenizer.from_pretrained(
        args.context_tokenizer,
        local_files_only=args.local_files_only,
    )
    official, topological_sort = _import_official_modules(args.tool_root)
    original_factory = official.AutoTokenizer

    class FrozenTokenizerFactory:
        @staticmethod
        def from_pretrained(name: str, *_args: Any, **_kwargs: Any) -> Any:
            if name != CONTEXT_TOKENIZER_REPO:
                raise RuntimeError(f"unexpected RepoQA context tokenizer request: {name}")
            return frozen_tokenizer

    official.AutoTokenizer = FrozenTokenizerFactory
    try:
        dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
        tasks = iter_repoqa_tasks(
            dataset,
            languages=args.languages,
            code_context_size=args.code_context_size,
            make_code_context=official.make_code_context,
            topological_sort=topological_sort,
            instruction=official.INSTRUCTION,
            template=official.TEMPLATE,
        )
        seen = 0
        with args.output.open("a", encoding="utf-8") as handle:
            for task in tasks:
                if args.limit is not None and seen >= args.limit:
                    break
                seen += 1
                if task_key(task) in completed_keys:
                    continue
                handle.write(json.dumps(task) + "\n")
                handle.flush()
                completed_keys.add(task_key(task))
    finally:
        official.AutoTokenizer = original_factory

    if len(completed_keys) != seen:
        raise RuntimeError(f"task count mismatch: file={len(completed_keys)} expected={seen}")
    completed_manifest = {
        **expected_manifest,
        "status": "completed",
        "task_count": len(completed_keys),
        "tasks_sha256": sha256(args.output),
    }
    _write_json(manifest_path, completed_manifest)
    print(json.dumps(completed_manifest, indent=2))


if __name__ == "__main__":
    main()
