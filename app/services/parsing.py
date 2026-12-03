import io
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader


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

    if suffix in {".txt", ".md"}:
        text = content.decode("utf-8", errors="ignore")
        return [PageText(page=None, text=text, source_type=source_type)]

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages: list[PageText] = []
        for index, page in enumerate(reader.pages, start=1):
            pages.append(
                PageText(
                    page=index,
                    text=page.extract_text() or "",
                    source_type=source_type,
                )
            )
        return pages

    if suffix == ".docx":
        document = DocxDocument(io.BytesIO(content))
        text = "\n".join(paragraph.text for paragraph in document.paragraphs)
        return [PageText(page=None, text=text, source_type=source_type)]

    raise ValueError(f"Unsupported file type: {suffix}")


def extract_text(filename: str, content: bytes) -> str:
    pages = extract_pages(filename, content)
    return "\n".join(page.text for page in pages)
