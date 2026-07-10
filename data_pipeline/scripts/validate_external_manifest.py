#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from urllib.parse import urlparse


REQUIRED_FIELDS = (
    "source_id",
    "source_kind",
    "location",
    "collection",
    "license",
    "title",
    "source_type",
    "document_id",
    "term",
    "api_name",
)
ALLOWED_SOURCE_KINDS = {
    "local_markdown",
    "local_html",
    "local_pdf",
    "local_text",
    "url_html",
}
ALLOWED_SOURCE_TYPES = {
    "api_doc",
    "tutorial",
    "technical_doc",
    "paper_section",
    "text_section",
    "web_page",
    "usage",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate an external source manifest.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--require-local-exists",
        action="store_true",
        help="Check local_* locations exist relative to the manifest directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input)
    errors = validate_header(rows.fieldnames or [])
    records = list(rows)
    errors.extend(validate_records(records, args.input, args.require_local_exists))

    print(f"external_sources={len(records)}")
    print(f"collections={len({record.get('collection', '') for record in records})}")
    print(f"source_types={','.join(sorted({record.get('source_type', '') for record in records}))}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    print("external_manifest_valid=true")


def read_rows(path: Path) -> csv.DictReader:
    if path.suffix.lower() not in {".tsv", ".csv"}:
        raise SystemExit("External manifest must be .tsv or .csv")
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    handle = path.open("r", encoding="utf-8", newline="")
    return csv.DictReader(handle, delimiter=delimiter)


def validate_header(fieldnames: list[str]) -> list[str]:
    missing = [field for field in REQUIRED_FIELDS if field not in fieldnames]
    return [f"missing required column: {field}" for field in missing]


def validate_records(
    records: list[dict[str, str]],
    manifest_path: Path,
    require_local_exists: bool,
) -> list[str]:
    errors: list[str] = []
    seen_source_ids: dict[str, int] = {}
    for index, record in enumerate(records, start=2):
        source_id = (record.get("source_id") or "").strip()
        source_kind = (record.get("source_kind") or "").strip()
        location = (record.get("location") or "").strip()
        collection = (record.get("collection") or "").strip()
        license_name = (record.get("license") or "").strip()
        title = (record.get("title") or "").strip()
        source_type = (record.get("source_type") or "").strip()
        document_id = (record.get("document_id") or "").strip()

        for field, value in (
            ("source_id", source_id),
            ("source_kind", source_kind),
            ("location", location),
            ("collection", collection),
            ("license", license_name),
            ("title", title),
            ("source_type", source_type),
            ("document_id", document_id),
        ):
            if not value:
                errors.append(f"line {index}: missing {field}")
        if source_id in seen_source_ids:
            errors.append(
                f"line {index}: duplicate source_id {source_id} "
                f"(first seen line {seen_source_ids[source_id]})"
            )
        seen_source_ids.setdefault(source_id, index)
        if source_kind and source_kind not in ALLOWED_SOURCE_KINDS:
            errors.append(f"line {index}: invalid source_kind {source_kind}")
        if source_type and source_type not in ALLOWED_SOURCE_TYPES:
            errors.append(f"line {index}: unexpected source_type {source_type}")
        if source_kind == "url_html":
            parsed = urlparse(location)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                errors.append(f"line {index}: url_html location must be an absolute URL")
        elif require_local_exists and location:
            local_path = Path(location)
            if not local_path.is_absolute():
                local_path = manifest_path.parent / local_path
            if not local_path.exists():
                errors.append(f"line {index}: local file not found: {local_path}")
    return errors


if __name__ == "__main__":
    main()
