"""Step 1: reject bad uploads before doing any heavy work.

Checks, in order:
1. extension is one of .pdf .doc .docx .txt
2. size <= MAX_UPLOAD_MB (10 MB). The API reads the stream in pieces and stops
   at limit+1 bytes, so a 2 GB upload is never fully loaded into memory.
3. magic bytes match the extension (a renamed .exe -> .pdf is rejected)
4. PDF is not encrypted / corrupt
"""

import io
import zipfile
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

ALLOWED_EXTENSIONS = {".pdf": "pdf", ".doc": "doc", ".docx": "docx", ".txt": "txt"}

PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"                      # .docx is a zip file
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # old binary .doc
UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")


class ValidationError(ValueError):
    """Raised for any upload we refuse. `status_code` is what the API returns."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def source_type_for(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"File type '{suffix or 'none'}' not allowed. Allowed: PDF, DOC, DOCX, TXT"
        )
    return ALLOWED_EXTENSIONS[suffix]


def check_size(size_bytes: int, max_bytes: int) -> None:
    if size_bytes == 0:
        raise ValidationError("File is empty")
    if size_bytes > max_bytes:
        raise ValidationError(
            f"File is larger than {max_bytes // (1024 * 1024)} MB", status_code=413
        )


def check_content(source_type: str, content: bytes) -> None:
    """Make sure the bytes really are the type the extension says."""
    if source_type == "pdf":
        if not content.startswith(PDF_MAGIC):
            raise ValidationError("File has .pdf extension but is not a PDF")
        try:
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                raise ValidationError("Password-protected PDFs are not supported")
            if len(reader.pages) == 0:
                raise ValidationError("PDF has no pages")
        except PdfReadError as exc:
            raise ValidationError(f"PDF is damaged: {exc}") from exc

    elif source_type == "docx":
        if not content.startswith(ZIP_MAGIC):
            raise ValidationError("File has .docx extension but is not a DOCX")
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise ValidationError("DOCX is missing word/document.xml")
        except zipfile.BadZipFile as exc:
            raise ValidationError("DOCX is damaged") from exc

    elif source_type == "doc":
        if not content.startswith(OLE_MAGIC):
            raise ValidationError("File has .doc extension but is not a Word 97-2003 file")

    elif source_type == "txt":
        # UTF-16 text is full of zero bytes, so only check files without a UTF-16 BOM.
        if not content.startswith(UTF16_BOMS) and b"\x00" in content[:8192]:
            raise ValidationError("File has .txt extension but contains binary data")
        decode_text(content)  # raises if it is not readable text


def decode_text(content: bytes) -> str:
    """Decode TXT: UTF-8 (with or without BOM), then UTF-16 if it has a BOM."""
    if content.startswith(UTF16_BOMS):
        try:
            return content.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise ValidationError("TXT file has a UTF-16 marker but is not UTF-16 text") from exc
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        return content.decode("cp1252")
    except UnicodeDecodeError as exc:
        raise ValidationError("TXT file is not UTF-8 / Windows-1252 text") from exc


def validate_upload(filename: str, content: bytes, max_bytes: int) -> str:
    """Run every check. Returns the source type ('pdf', 'doc', 'docx', 'txt')."""
    source_type = source_type_for(filename)
    check_size(len(content), max_bytes)
    check_content(source_type, content)
    return source_type
