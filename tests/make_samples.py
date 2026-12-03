"""Build sample documents for tests and manual runs.

    python tests/make_samples.py   -> writes into samples/

sample_5pages.pdf : 5 pages, headings, 2 tables (p2, p3), 1 image (p4)
sample.docx       : headings, 1 table, page breaks (3 pages)
sample.txt        : 3 pages separated by form feeds
"""

import io
from pathlib import Path

from PIL import Image, ImageDraw

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def _chart_png() -> bytes:
    img = Image.new("RGB", (600, 360), "white")
    draw = ImageDraw.Draw(img)
    for i, (h, color) in enumerate([(120, "#4472c4"), (200, "#ed7d31"), (280, "#70ad47"), (160, "#ffc000")]):
        x = 60 + i * 130
        draw.rectangle([x, 320 - h, x + 80, 320], fill=color)
        draw.text((x + 25, 330), f"Q{i + 1}", fill="black")
    draw.line([40, 320, 580, 320], fill="black", width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_pdf(path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image as RLImage
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    body = (
        "This paragraph explains the business context in plain language. It is long enough "
        "to look like a real paragraph so the layout model treats it as body text. "
    ) * 4

    def table(rows):
        t = Table(rows)
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ]))
        return t

    story = [
        Paragraph("Annual Report 2026", styles["Title"]),
        Paragraph("1. Introduction", styles["Heading1"]),
        Paragraph(body, styles["BodyText"]),
        Paragraph("1.1 Scope", styles["Heading2"]),
        Paragraph(body, styles["BodyText"]),
        PageBreak(),
        Paragraph("2. Finance", styles["Heading1"]),
        Paragraph(body, styles["BodyText"]),
        Paragraph("Table 1: Revenue by quarter", styles["BodyText"]),
        table([["Quarter", "Revenue", "Cost"], ["Q1", "1.2M", "0.8M"], ["Q2", "2.0M", "1.1M"],
               ["Q3", "2.8M", "1.3M"], ["Q4", "1.6M", "0.9M"]]),
        PageBreak(),
        Paragraph("3. Staffing", styles["Heading1"]),
        Paragraph(body, styles["BodyText"]),
        Paragraph("Table 2: Headcount by team", styles["BodyText"]),
        table([["Team", "2025", "2026"], ["Sales", "12", "15"], ["Engineering", "30", "38"],
               ["Support", "8", "9"]]),
        PageBreak(),
        Paragraph("4. Charts", styles["Heading1"]),
        Paragraph(body, styles["BodyText"]),
        RLImage(io.BytesIO(_chart_png()), width=12 * cm, height=7.2 * cm),
        Paragraph("Figure 1: Revenue per quarter", styles["BodyText"]),
        PageBreak(),
        Paragraph("5. Conclusion", styles["Heading1"]),
        Paragraph(body, styles["BodyText"]),
        Spacer(1, 12),
        Paragraph(body, styles["BodyText"]),
    ]
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


def make_docx(path: Path) -> None:
    from docx import Document
    from docx.enum.text import WD_BREAK

    doc = Document()
    doc.add_heading("Policy Handbook", level=0)
    doc.add_heading("1. Leave policy", level=1)
    doc.add_paragraph("Employees get 20 days of paid leave per year. " * 5)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.add_heading("2. Allowances", level=1)
    table = doc.add_table(rows=3, cols=2)
    table.style = "Table Grid"
    for r, (a, b) in enumerate([("Item", "Amount"), ("Travel", "500"), ("Meals", "200")]):
        table.cell(r, 0).text, table.cell(r, 1).text = a, b
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.add_heading("3. Contacts", level=1)
    doc.add_paragraph("Contact HR for any questions. " * 5)
    doc.save(str(path))


def make_txt(path: Path) -> None:
    pages = [
        "1. Overview\nThis is page one of the text file.\n\nIt has two paragraphs.",
        "2. Details\nPage two has the details.\n\n2.1 Sub detail\nMore text here.",
        "3. Summary\nPage three ends the file.",
    ]
    path.write_text("\f".join(pages), encoding="utf-8")


if __name__ == "__main__":
    SAMPLES.mkdir(exist_ok=True)
    make_pdf(SAMPLES / "sample_5pages.pdf")
    make_docx(SAMPLES / "sample.docx")
    make_txt(SAMPLES / "sample.txt")
    print(f"Samples written to {SAMPLES}")
