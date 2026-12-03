import io
from dataclasses import dataclass
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/octet-stream",
}


@dataclass
class PageText:
    page: int | None
    text: str
    source_type: str


def is_allowed_filename(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def source_type_for(filename: str) -> str:
    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix in {"pdf", "txt", "md", "docx"}:
        return suffix
    return "txt"


def extract_pages(filename: str, content: bytes) -> list[PageText]:
    suffix = Path(filename).suffix.lower()
    source_type = source_type_for(filename)

    if suffix == ".md":
        text = content.decode("utf-8", errors="ignore")
        return [PageText(page=None, text=text, source_type=source_type)]

    if suffix not in {".pdf", ".docx", ".txt"}:
        raise ValueError(f"Unsupported file type: {suffix}")

    converter = DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.DOCX, InputFormat.MD],
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=PdfPipelineOptions(do_ocr=True)
            )
        },
    )
    with io.BytesIO(content) as stream:
        result = converter.convert(DocumentStream(name=f"upload{suffix}", stream=stream))
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError(f"Docling conversion did not complete for {filename}: {result.status.value}")

    document = result.document
    if suffix == ".pdf":
        return [
            PageText(
                page=page,
                text=document.export_to_markdown(
                    page_no=page, traverse_pictures=True, image_placeholder=""
                ),
                source_type=source_type,
            )
            for page in sorted(document.pages)
        ]
    text = document.export_to_markdown(image_placeholder="")
    return [PageText(page=None, text=text, source_type=source_type)]


def extract_text(filename: str, content: bytes) -> str:
    pages = extract_pages(filename, content)
    return "\n".join(page.text for page in pages)
