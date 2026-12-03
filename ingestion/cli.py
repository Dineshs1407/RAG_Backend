"""Parse a file from the command line and print a summary.

    python -m ingestion.cli path/to/file.pdf [--kb <knowledge-base-id>]

Output goes to LOCAL_STORAGE_DIR (default ./storage) unless STORAGE_BACKEND=s3.
"""

import argparse
import sys
import uuid
from pathlib import Path

from ingestion.pipeline import accept_upload, load_parsed, parse_document
from ingestion.validation import ValidationError


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest one document")
    parser.add_argument("file", type=Path)
    parser.add_argument("--kb", default=str(uuid.UUID(int=0)), help="knowledge base id")
    args = parser.parse_args()

    if not args.file.is_file():
        print(f"REJECTED: file not found: {args.file}")
        return 2
    try:
        manifest = accept_upload(args.kb, args.file.name, args.file.read_bytes())
    except ValidationError as exc:
        print(f"REJECTED: {exc}")
        return 2

    manifest = parse_document(args.kb, manifest.document_id)
    print(f"document_id : {manifest.document_id}")
    print(f"status      : {manifest.status}")
    if manifest.status != "parsed":
        print(f"error       : {manifest.error}")
        return 1

    parsed = load_parsed(args.kb, manifest.document_id)
    print(f"pages       : {parsed.page_count} (original says {parsed.source_page_count})")
    print(f"text blocks : {len(parsed.text_blocks)}")
    print(f"tables      : {[(t.table_no, f'p{t.page}') for t in parsed.tables]}")
    print(f"images      : {[(i.image_no, f'p{i.page}') for i in parsed.images]}")
    print(f"markdown    : {parsed.markdown_s3_key}")
    for warning in parsed.warnings:
        print(f"WARNING     : {warning}")
    print(f"files under : {args.kb}/{manifest.document_id}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
