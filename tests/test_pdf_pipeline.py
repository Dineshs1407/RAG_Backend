"""End-to-end through Docling (slow: loads models, ~30-90 s the first time).

The requirement under test: a 5-page PDF with 2 tables and 1 image comes out as
5 pages, with tables and images as separate files on their real pages.
"""

import pytest

from ingestion.normalize import find_soffice
from ingestion.pipeline import ingest_file, load_parsed
from tests.make_samples import make_docx, make_pdf


@pytest.fixture(scope="module")
def sample_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("samples") / "sample_5pages.pdf"
    make_pdf(path)
    return path.read_bytes()


def test_pdf_5_pages_2_tables_1_image(sample_pdf, local_storage):
    manifest = ingest_file("kb1", "report.pdf", sample_pdf)
    assert manifest.status == "parsed", manifest.error

    parsed = load_parsed("kb1", manifest.document_id)

    # 5 pages in -> 5 pages out, each with its own text file
    assert parsed.page_count == 5
    assert parsed.source_page_count == 5
    assert [p.page_no for p in parsed.pages] == [1, 2, 3, 4, 5]
    for page in parsed.pages:
        assert (local_storage / page.text_s3_key).is_file()

    # tables: separate files, real pages
    assert [(t.table_no, t.page) for t in parsed.tables] == [(1, 2), (2, 3)]
    for t in parsed.tables:
        assert (local_storage / t.s3_key).is_file()
        assert "Q3" in t.markdown or "Engineering" in t.markdown
    assert parsed.tables[0].caption == "Table 1: Revenue by quarter"
    assert parsed.tables[1].caption == "Table 2: Headcount by team"

    # image: separate PNG + TXT on page 4
    assert [(i.image_no, i.page) for i in parsed.images] == [(1, 4)]
    image = parsed.images[0]
    assert image.s3_key and (local_storage / image.s3_key).is_file()
    assert (local_storage / image.text_s3_key).is_file()
    assert image.caption == "Figure 1: Revenue per quarter"

    # the text stream keeps a placeholder where each table / image was
    refs = [(b.type, b.ref_no, b.page) for b in parsed.text_blocks if b.type.endswith("_ref")]
    assert refs == [("table_ref", 1, 2), ("table_ref", 2, 3), ("image_ref", 1, 4)]

    # headings build a NESTED section path: title > 1. Introduction > 1.1 Scope
    headings = [(b.type, b.level, b.text) for b in parsed.text_blocks if b.type in ("title", "heading")]
    assert headings[0] == ("title", 0, "Annual Report 2026")
    scope = next(b for b in parsed.text_blocks if b.text == "1.1 Scope")
    assert scope.level == 2
    assert scope.section_path == ["Annual Report 2026", "1. Introduction", "1.1 Scope"]
    assert parsed.tables[0].section_path == ["Annual Report 2026", "2. Finance"]

    # ONE Markdown file: 5 page sections, tables inline, image linked to a real file
    md_path = local_storage / parsed.markdown_s3_key
    md = md_path.read_text()
    assert [md.count(f"<!-- page {p} of 5 -->") for p in range(1, 6)] == [1, 1, 1, 1, 1]
    assert "| Q3" in md
    assert "![Figure 1: Revenue per quarter](images/image_01_p4.png)" in md
    assert (md_path.parent / "images/image_01_p4.png").is_file()
    assert md.index("<!-- page 4 of 5 -->") < md.index("![Figure 1") < md.index("<!-- page 5 of 5 -->")
    assert manifest.markdown_s3_key == parsed.markdown_s3_key


def test_table_drawn_as_picture_keeps_its_text(local_storage):
    """Docling may label a plain grid table as a picture; its cells must not be lost."""
    import io

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Table, TableStyle

    rows = [["Row", "Value", "Note"]] + [[f"r{i}", str(i * 10), "ok"] for i in range(10)]
    table = Table(rows)
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4).build([Paragraph("Data", getSampleStyleSheet()["Heading1"]), table])

    manifest = ingest_file("kb1", "grid.pdf", buf.getvalue())
    assert manifest.status == "parsed", manifest.error
    parsed = load_parsed("kb1", manifest.document_id)
    found = " ".join(t.markdown for t in parsed.tables) + " ".join(i.text or "" for i in parsed.images)
    assert "r7" in found and "70" in found


def _has_libreoffice() -> bool:
    try:
        find_soffice()
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _has_libreoffice(), reason="LibreOffice not installed")
def test_docx_goes_through_pdf(tmp_path, local_storage):
    path = tmp_path / "handbook.docx"
    make_docx(path)
    manifest = ingest_file("kb1", "handbook.docx", path.read_bytes())
    assert manifest.status == "parsed", manifest.error
    parsed = load_parsed("kb1", manifest.document_id)
    assert parsed.page_count == 3
    assert len(parsed.tables) == 1
    assert manifest.normalized_s3_key is not None
    # Word heading "2. Allowances" (comes back as a one-item numbered list)
    assert parsed.tables[0].section_path == ["Policy Handbook", "2. Allowances"]
    md = (local_storage / parsed.markdown_s3_key).read_text()
    assert md.count("<!-- page ") == 3


@pytest.mark.skipif(not _has_libreoffice(), reason="LibreOffice not installed")
def test_old_doc_goes_through_pdf(tmp_path, local_storage):
    import subprocess

    docx = tmp_path / "handbook.docx"
    make_docx(docx)
    # Make a real Word 97-2003 .doc from the .docx with LibreOffice
    subprocess.run(
        [find_soffice(), f"-env:UserInstallation={(tmp_path / 'lo').as_uri()}", "--headless",
         "--convert-to", "doc", "--outdir", str(tmp_path), str(docx)],
        check=True, capture_output=True, timeout=180,
    )
    manifest = ingest_file("kb1", "handbook.doc", (tmp_path / "handbook.doc").read_bytes())
    assert manifest.status == "parsed", manifest.error
    parsed = load_parsed("kb1", manifest.document_id)
    assert parsed.source_type == "doc"
    assert parsed.page_count == 3
    assert len(parsed.tables) == 1


def test_docx_without_libreoffice_fails_cleanly(tmp_path, local_storage, monkeypatch):
    monkeypatch.setenv("SOFFICE_PATH", "/nonexistent/soffice")
    monkeypatch.setattr("ingestion.normalize.MAC_SOFFICE", "/nonexistent")
    monkeypatch.setattr("shutil.which", lambda _: None)
    from ingestion.config import get_settings

    get_settings.cache_clear()
    path = tmp_path / "handbook.docx"
    make_docx(path)
    manifest = ingest_file("kb1", "handbook.docx", path.read_bytes())
    assert manifest.status == "failed"
    assert "LibreOffice not found" in manifest.error
