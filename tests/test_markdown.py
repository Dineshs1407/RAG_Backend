from ingestion.extraction import Extraction, RawBlock, RawImage, RawTable, numbering_level
from ingestion.markdown import build_markdown


def test_numbering_level():
    assert numbering_level("1. Introduction") == 1
    assert numbering_level("1.1 Scope") == 2
    assert numbering_level("4.1.2. Detail") == 3
    assert numbering_level("Annual Report 2026") is None


def _extraction() -> Extraction:
    ex = Extraction(page_count=3)
    ex.blocks = [
        RawBlock(page=1, type="title", level=0, text="Report"),
        RawBlock(page=1, type="heading", level=2, text="1.1 Scope"),
        RawBlock(page=1, type="table_ref", text="[Table 1]", ref_no=1),
        RawBlock(page=3, type="image_ref", text="[Image 1]", ref_no=1),
    ]
    ex.tables = [RawTable(table_no=1, page=1, markdown="| a |\n|---|\n| 1 |", csv=None, num_rows=2,
                          num_cols=1, caption="Table 1: Totals", section_path=[])]
    ex.images = [RawImage(image_no=1, page=3, png=b"x", caption="Figure 1: Chart", section_path=[],
                          text="Q1 | Q2")]
    return ex


def test_one_section_per_page_even_empty_ones():
    md = build_markdown(_extraction(), {1: "images/image_01_p3.png"})
    assert [f"<!-- page {p} of 3 -->" in md for p in (1, 2, 3)] == [True, True, True]
    assert md.count("<!-- page ") == 3
    assert "*Page 2 of 3*" in md and "no text on this page" in md


def test_tables_inline_and_images_linked():
    md = build_markdown(_extraction(), {1: "images/image_01_p3.png"})
    assert "# Report" in md and "### 1.1 Scope" in md
    assert "**Table 1: Totals**" in md and "Table 1: Table 1" not in md
    assert "| a |" in md
    assert "![Figure 1: Chart](images/image_01_p3.png)" in md
    assert "> Q1 | Q2" in md
    # the image is on page 3, after the page 3 marker
    assert md.index("<!-- page 3 of 3 -->") < md.index("![Figure 1")
