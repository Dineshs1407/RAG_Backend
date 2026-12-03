"""The whole ingestion flow for one document.

    accept_upload()  (fast, inside the HTTP request)
        validate -> save original -> manifest.status = "processing"
    parse_document() (slow, in the background)
        normalize -> Docling / TXT parser -> page check
        -> save text pages, tables, images -> document.md -> parsed.json
        -> manifest.status = "parsed" (or "failed" + error)
"""

import logging
import uuid
from datetime import UTC, datetime

from ingestion import normalize
from ingestion.config import get_settings
from ingestion.contract import (
    ImageInfo,
    Manifest,
    PageInfo,
    ParsedDocument,
    TableInfo,
    TextBlock,
)
from ingestion.extraction import Extraction
from ingestion.image_describer import describe_image
from ingestion.markdown import PAGE_MARKER, build_markdown
from ingestion.storage import DocumentKeys, Storage, get_storage
from ingestion.validation import ValidationError, decode_text, validate_upload

logger = logging.getLogger(__name__)

CONTENT_TYPES = {
    "pdf": "application/pdf",
    "doc": "application/msword",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain; charset=utf-8",
}


class PageCountError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _save_json(storage: Storage, key: str, model) -> None:
    storage.put(key, model.model_dump_json(indent=2).encode("utf-8"), "application/json")


def load_manifest(knowledge_base_id: str, document_id: str, storage: Storage | None = None) -> Manifest:
    storage = storage or get_storage()
    raw = storage.get(DocumentKeys(knowledge_base_id, document_id).manifest)
    return Manifest.model_validate_json(raw)


def load_parsed(knowledge_base_id: str, document_id: str, storage: Storage | None = None) -> ParsedDocument:
    storage = storage or get_storage()
    raw = storage.get(DocumentKeys(knowledge_base_id, document_id).parsed)
    return ParsedDocument.model_validate_json(raw)


# ---------------------------------------------------------------- fast part


def accept_upload(
    knowledge_base_id: str,
    filename: str,
    content: bytes,
    storage: Storage | None = None,
) -> Manifest:
    """Validate and store the original. Raises ValidationError for bad files."""
    storage = storage or get_storage()
    settings = get_settings()
    source_type = validate_upload(filename, content, settings.max_upload_bytes)

    document_id = str(uuid.uuid4())
    keys = DocumentKeys(knowledge_base_id, document_id)
    original_key = storage.put(keys.original(filename), content, CONTENT_TYPES[source_type])

    manifest = Manifest(
        knowledge_base_id=knowledge_base_id,
        document_id=document_id,
        filename=filename,
        source_type=source_type,
        size_bytes=len(content),
        status="processing",
        original_s3_key=original_key,
        started_at=_now(),
    )
    _save_json(storage, keys.manifest, manifest)
    return manifest


# ---------------------------------------------------------------- slow part


def parse_document(knowledge_base_id: str, document_id: str, storage: Storage | None = None) -> Manifest:
    """Run the heavy parsing. Never raises: failures end up in manifest.error."""
    storage = storage or get_storage()
    keys = DocumentKeys(knowledge_base_id, document_id)
    manifest = load_manifest(knowledge_base_id, document_id, storage)

    try:
        original = storage.get(manifest.original_s3_key)
        parsed = _parse(manifest, original, keys, storage)
        manifest.status = "parsed"
        manifest.page_count = parsed.page_count
        manifest.source_page_count = parsed.source_page_count
        manifest.text_block_count = len(parsed.text_blocks)
        manifest.table_count = len(parsed.tables)
        manifest.image_count = len(parsed.images)
        manifest.parsed_s3_key = keys.parsed
        manifest.markdown_s3_key = parsed.markdown_s3_key
        manifest.normalized_s3_key = keys.normalized if parsed.source_type != "txt" else None
        manifest.warnings = parsed.warnings
    except Exception as exc:  # noqa: BLE001
        logger.exception("Parsing failed for %s/%s", knowledge_base_id, document_id)
        manifest.status = "failed"
        manifest.error = str(exc)

    manifest.finished_at = _now()
    _save_json(storage, keys.manifest, manifest)
    return manifest


def _check_page_limit(page_count: int) -> None:
    max_pages = get_settings().max_pages
    if max_pages and page_count > max_pages:
        raise ValidationError(f"Document has {page_count} pages; the limit is {max_pages}")


def _parse(manifest: Manifest, original: bytes, keys: DocumentKeys, storage: Storage) -> ParsedDocument:
    settings = get_settings()
    source_type = manifest.source_type

    # ---- Step 2: normalize + step 3: extract
    if source_type == "txt":
        from ingestion.txt_parser import parse_txt

        pages = normalize.split_txt_pages(decode_text(original), settings.txt_lines_per_page)
        _check_page_limit(len(pages))
        source_page_count = len(pages)
        extraction = parse_txt(pages)
    else:
        from ingestion.docling_parser import convert_pdf, extract_from_docling

        if source_type == "pdf":
            pdf_bytes = original
            source_page_count = normalize.pdf_page_count(original)
        else:  # doc / docx
            pdf_bytes = normalize.office_to_pdf(original, source_type)
            source_page_count = (
                normalize.docx_declared_page_count(original) if source_type == "docx" else None
            )

        normalized_page_count = normalize.pdf_page_count(pdf_bytes)
        _check_page_limit(normalized_page_count)
        storage.put(keys.normalized, pdf_bytes, "application/pdf")

        doc = convert_pdf(pdf_bytes, name=f"{manifest.document_id}.pdf")
        extraction = extract_from_docling(doc)

        # ---- Step 4: page check. Docling must see every page of the PDF,
        # otherwise every page number after the gap would be wrong.
        if extraction.page_count != normalized_page_count:
            raise PageCountError(
                f"Docling found {extraction.page_count} pages but the PDF has "
                f"{normalized_page_count}; refusing to index with wrong page numbers"
            )

    # Original vs converted (only DOCX can differ: Word and LibreOffice lay out
    # text slightly differently). Keep going, but tell the user.
    if source_page_count is not None and source_page_count != extraction.page_count:
        extraction.warnings.append(
            f"Original declares {source_page_count} pages, converted document has "
            f"{extraction.page_count}. Page numbers follow the converted PDF."
        )

    # ---- Step 5/6: save the three streams as separate files
    pages_info = _save_page_texts(extraction, keys, storage)
    tables = _save_tables(extraction, keys, storage, pages_info)
    images = _save_images(extraction, keys, storage, pages_info)
    markdown_key = _save_markdown(extraction, images, keys, storage)

    text_blocks = [
        TextBlock(order=i, page=b.page, type=b.type, level=b.level, text=b.text,
                  section_path=b.section_path, ref_no=b.ref_no)
        for i, b in enumerate(extraction.blocks, start=1)
    ]

    parsed = ParsedDocument(
        knowledge_base_id=manifest.knowledge_base_id,
        document_id=manifest.document_id,
        filename=manifest.filename,
        source_type=source_type,
        page_count=extraction.page_count,
        source_page_count=source_page_count,
        pages=pages_info,
        text_blocks=text_blocks,
        tables=tables,
        images=images,
        markdown_s3_key=markdown_key,
        warnings=extraction.warnings,
    )
    _save_json(storage, keys.parsed, parsed)
    return parsed


def _save_page_texts(extraction: Extraction, keys: DocumentKeys, storage: Storage) -> list[PageInfo]:
    """One text file per page, for EVERY page 1..page_count (also empty ones),
    so a 5-page upload always shows 5 pages."""
    by_page: dict[int, list[str]] = {p: [] for p in range(1, extraction.page_count + 1)}
    for block in extraction.blocks:
        prefix = "#" * block.level + " " if block.type == "heading" and block.level else ""
        by_page.setdefault(block.page, []).append(prefix + block.text)

    pages: list[PageInfo] = []
    for page_no in range(1, extraction.page_count + 1):
        text = "\n\n".join(by_page[page_no])
        key = storage.put(keys.page_text(page_no), text.encode("utf-8"), "text/plain; charset=utf-8")
        width, height = extraction.page_sizes.get(page_no, (None, None))
        pages.append(PageInfo(page_no=page_no, width=width, height=height,
                              char_count=len(text), text_s3_key=key))
    return pages


def _save_tables(extraction: Extraction, keys: DocumentKeys, storage: Storage,
                 pages: list[PageInfo]) -> list[TableInfo]:
    out: list[TableInfo] = []
    for t in extraction.tables:
        header = f"Table {t.table_no} (page {t.page})" + (f": {t.caption}" if t.caption else "")
        md_key = storage.put(keys.table(t.table_no, t.page, "md"),
                             f"{header}\n\n{t.markdown}\n".encode("utf-8"), "text/markdown; charset=utf-8")
        csv_key = None
        if t.csv:
            csv_key = storage.put(keys.table(t.table_no, t.page, "csv"), t.csv.encode("utf-8"),
                                  "text/csv; charset=utf-8")
        pages[t.page - 1].table_nos.append(t.table_no)
        out.append(TableInfo(table_no=t.table_no, page=t.page, caption=t.caption, markdown=t.markdown,
                             num_rows=t.num_rows, num_cols=t.num_cols, section_path=t.section_path,
                             s3_key=md_key, csv_s3_key=csv_key))
    return out


def _save_images(extraction: Extraction, keys: DocumentKeys, storage: Storage,
                 pages: list[PageInfo]) -> list[ImageInfo]:
    out: list[ImageInfo] = []
    for img in extraction.images:
        png_key = None
        if img.png:
            png_key = storage.put(keys.image(img.image_no, img.page, "png"), img.png, "image/png")
            img.description = describe_image(img.png, img.caption)

        lines = [f"Image {img.image_no} (page {img.page})"]
        if img.section_path:
            lines.append("Section: " + " > ".join(img.section_path))
        if img.caption:
            lines.append(f"Caption: {img.caption}")
        if img.description:
            lines.append(f"Description: {img.description}")
        if img.text:
            lines.append(f"Text in image:\n{img.text}")
        txt_key = storage.put(keys.image(img.image_no, img.page, "txt"),
                              "\n".join(lines).encode("utf-8"), "text/plain; charset=utf-8")

        pages[img.page - 1].image_nos.append(img.image_no)
        out.append(ImageInfo(image_no=img.image_no, page=img.page, caption=img.caption,
                             description=img.description, text=img.text, section_path=img.section_path,
                             s3_key=png_key, text_s3_key=txt_key))
    return out


def _save_markdown(extraction: Extraction, images: list[ImageInfo], keys: DocumentKeys,
                   storage: Storage) -> str:
    """The whole document as one Markdown file, one section per page."""
    links = {i.image_no: keys.relative(i.s3_key) for i in images if i.s3_key}
    markdown = build_markdown(extraction, links)
    # Same rule as the text pages: N pages in -> N page sections out.
    sections = sum(
        PAGE_MARKER.format(page=p, total=extraction.page_count) in markdown
        for p in range(1, extraction.page_count + 1)
    )
    if sections != extraction.page_count:
        raise PageCountError(
            f"Markdown has {sections} page sections, expected {extraction.page_count}"
        )
    return storage.put(keys.markdown, markdown.encode("utf-8"), "text/markdown; charset=utf-8")


def ingest_file(knowledge_base_id: str, filename: str, content: bytes) -> Manifest:
    """Both parts in one go (used by the CLI and tests)."""
    manifest = accept_upload(knowledge_base_id, filename, content)
    return parse_document(knowledge_base_id, manifest.document_id)
