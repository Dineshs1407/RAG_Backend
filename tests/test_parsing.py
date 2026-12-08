import io
import os

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter

from app.services import parsing


def test_allowed_filename_checks_extension_case_insensitively() -> None:
    assert parsing.is_allowed_filename("notes.PDF")
    assert parsing.is_allowed_filename("readme.md")
    assert parsing.is_allowed_filename("brief.DOC")
    assert not parsing.is_allowed_filename("image.png")
    assert not parsing.is_allowed_filename("sheet.csv")


def test_source_type_for_known_and_unknown_extensions() -> None:
    assert parsing.source_type_for("a.docx") == "docx"
    assert parsing.source_type_for("a.doc") == "doc"
    assert parsing.source_type_for("a.weird") == "txt"


def test_extract_pages_plain_text() -> None:
    pages = parsing.extract_pages("notes.txt", b"hello world")
    assert len(pages) == 1
    assert pages[0].page is None
    assert pages[0].text == "hello world"
    assert pages[0].source_type == "txt"


def test_extract_pages_text_and_markdown_skip_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_converter(parser: str) -> None:
        raise AssertionError(f"Docling should not run for plain text ({parser})")

    monkeypatch.setattr(parsing, "_converter", fail_converter)

    text_pages = parsing.extract_pages("notes.txt", "café".encode())
    assert text_pages[0].text == "café"
    assert text_pages[0].page is None
    assert text_pages[0].source_type == "txt"

    markdown_pages = parsing.extract_pages("readme.md", b"# Title")
    assert markdown_pages[0].text == "# Title"
    assert markdown_pages[0].source_type == "md"


def test_extract_pages_pdf_numbers_each_page() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)

    pages = parsing.extract_pages("doc.pdf", buffer.getvalue())
    assert [page.page for page in pages] == [1, 2]
    assert all(page.source_type == "pdf" for page in pages)


def test_extract_pages_docx_joins_paragraphs() -> None:
    document = DocxDocument()
    document.add_paragraph("First paragraph")
    document.add_paragraph("Second paragraph")
    buffer = io.BytesIO()
    document.save(buffer)

    pages = parsing.extract_pages("report.docx", buffer.getvalue())
    assert pages[0].text == "First paragraph\n\nSecond paragraph"
    assert pages[0].source_type == "docx"


def test_doc_requires_libreoffice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parsing, "_enable_libreoffice", lambda: None)
    with pytest.raises(ValueError, match="LibreOffice"):
        parsing.extract_pages("notes.doc", b"not a real doc")


def test_extract_pages_rejects_unsupported_type() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        parsing.extract_pages("image.png", b"\x89PNG")


def test_extract_text_joins_all_pages() -> None:
    assert parsing.extract_text("notes.txt", b"alpha") == "alpha"


def test_layout_ocr_describes_pictures() -> None:
    options = parsing._picture_description("cpu")
    assert options.prompt.startswith("Describe this image")
    assert options.generation_config["max_new_tokens"] == 512
    assert options.picture_area_threshold == 0.0


def test_smol_docling_describes_pictures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parsing, "_inference_device", lambda: "cpu")
    converter = parsing._converter("smol_docling")
    options = converter.format_to_options[parsing.InputFormat.PDF].pipeline_options
    assert options.do_picture_description is True
    assert options.generate_page_images is True
    assert options.generate_picture_images is True
    assert options.picture_description_options.prompt.startswith("Describe this image")


def test_picture_caption_is_kept_when_markdown_drops_it() -> None:
    picture = type(
        "Picture",
        (),
        {
            "meta": type(
                "Meta",
                (),
                {
                    "description": type(
                        "Description",
                        (),
                        {"text": "A bar chart of quarterly revenue."},
                    )()
                },
            )(),
            "annotations": (),
            "prov": (type("Provenance", (), {"page_no": 1})(),),
        },
    )()
    document = type("Document", (), {"pictures": (picture,)})()

    text = parsing._with_picture_descriptions(document, "", page_no=1)
    assert text == "A bar chart of quarterly revenue."
    unchanged = parsing._with_picture_descriptions(
        document, "A bar chart of quarterly revenue.", page_no=1
    )
    assert unchanged == "A bar chart of quarterly revenue."


def test_inference_device_is_gpu_or_cpu() -> None:
    device = parsing._inference_device()
    assert device == "cpu" or device == "mps" or device.startswith("cuda")


def test_missing_triton_disables_hub_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)

    real_import = __import__

    def import_without_triton(name: str, *args: object, **kwargs: object) -> object:
        if name == "triton":
            raise ImportError("No module named 'triton'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_triton)
    parsing._disable_hub_kernels_without_triton()
    assert os.environ["USE_HUB_KERNELS"] == "0"
