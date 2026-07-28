from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from tqdm.auto import tqdm

from dapacking.data.documents import Document, PackedSample


def read_jsonl(
    path: str | Path,
    *,
    show_progress: bool = False,
    progress_desc: str = "read JSONL",
    progress_position: int | None = None,
    progress_leave: bool = True,
) -> list[dict]:
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        lines = tqdm(
            handle,
            desc=progress_desc,
            unit="line",
            disable=not show_progress,
            dynamic_ncols=True,
            position=progress_position,
            leave=progress_leave,
            mininterval=1.0,
        )
        for line_no, line in enumerate(lines, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} in {path}") from exc
    return records


def read_documents(
    path: str | Path,
    *,
    show_progress: bool = False,
    progress_desc: str = "read documents",
    progress_position: int | None = None,
    progress_leave: bool = True,
) -> list[Document]:
    documents: list[Document] = []
    for record in read_jsonl(
        path,
        show_progress=show_progress,
        progress_desc=progress_desc,
        progress_position=progress_position,
        progress_leave=progress_leave,
    ):
        documents.append(
            Document(
                docid=str(record["docid"]),
                content=str(record["content"]),
                metadata=dict(record.get("metadata", {})),
            )
        )
    return documents


def write_jsonl(path: str | Path, records: Iterable[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_documents(path: str | Path, documents: Iterable[Document]) -> None:
    write_jsonl(path, (document.to_json() for document in documents))


def write_samples(path: str | Path, samples: Iterable[PackedSample]) -> None:
    write_jsonl(path, (sample.to_json() for sample in samples))
