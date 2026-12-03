"""Step 2: turn every upload into something with real, stable page numbers.

- PDF  -> used as is.
- DOC / DOCX -> PDF with LibreOffice (headless). Why not feed DOCX straight to
  Docling? A .docx file has no pages; Word computes them when it renders.
  Docling's DOCX reader therefore reports no page numbers. Rendering to PDF
  first gives every paragraph, table and image a real page.
- TXT -> no PDF. Split into logical pages: a form feed (\f) is a page break;
  without one, every TXT_LINES_PER_PAGE lines is one page.

Also: how many pages does the ORIGINAL say it has? We compare that against
the normalized PDF (step 4) so "5 pages in = 5 pages out" is checked, not hoped.
"""

import io
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from pypdf import PdfReader

from ingestion.config import get_settings

MAC_SOFFICE = "/Applications/LibreOffice.app/Contents/MacOS/soffice"


class NormalizationError(RuntimeError):
    pass


def pdf_page_count(pdf_bytes: bytes) -> int:
    return len(PdfReader(io.BytesIO(pdf_bytes)).pages)


def docx_declared_page_count(content: bytes) -> int | None:
    """Word saves its own page count in docProps/app.xml as <Pages>N</Pages>.
    Not every tool writes it (e.g. Google Docs export), so it may be None."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            xml = zf.read("docProps/app.xml").decode("utf-8", errors="ignore")
    except (KeyError, zipfile.BadZipFile):
        return None
    match = re.search(r"<Pages>(\d+)</Pages>", xml)
    return int(match.group(1)) if match else None


def find_soffice() -> str:
    settings = get_settings()
    candidates = [settings.soffice_path, shutil.which("soffice"), shutil.which("libreoffice"), MAC_SOFFICE]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    raise NormalizationError(
        "LibreOffice not found. Install it (macOS: `brew install --cask libreoffice`) "
        "or set SOFFICE_PATH in .env"
    )


def office_to_pdf(content: bytes, source_type: str) -> bytes:
    """Convert DOC/DOCX bytes to PDF bytes with LibreOffice headless."""
    settings = get_settings()
    soffice = find_soffice()

    with tempfile.TemporaryDirectory(prefix="ingest_") as tmp:
        tmp_dir = Path(tmp)
        src = tmp_dir / f"input.{source_type}"
        src.write_bytes(content)
        # A private LibreOffice profile per call, so two conversions running at
        # the same time do not fight over one shared profile (a common hang).
        profile = (tmp_dir / "lo_profile").as_uri()
        cmd = [
            soffice,
            f"-env:UserInstallation={profile}",
            "--headless",
            "--norestore",
            "--convert-to",
            "pdf",
            "--outdir",
            str(tmp_dir),
            str(src),
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=settings.soffice_timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise NormalizationError("LibreOffice conversion timed out") from exc

        out = tmp_dir / "input.pdf"
        if proc.returncode != 0 or not out.exists():
            stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
            raise NormalizationError(f"LibreOffice could not convert the file: {stderr or 'no output'}")
        return out.read_bytes()


def split_txt_pages(text: str, lines_per_page: int) -> list[str]:
    """TXT -> list of page strings (index 0 = page 1). Always at least 1 page."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\f" in text:
        pages = text.split("\f")
        # a trailing \f at the very end should not create an empty last page
        if len(pages) > 1 and not pages[-1].strip():
            pages = pages[:-1]
        return pages or [""]

    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines:
        return [""]
    return [
        "\n".join(lines[i : i + lines_per_page]) for i in range(0, len(lines), lines_per_page)
    ]
