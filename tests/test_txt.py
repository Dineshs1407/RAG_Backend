from ingestion.normalize import split_txt_pages
from ingestion.pipeline import ingest_file, load_parsed
from ingestion.txt_parser import heading_level, parse_txt


def test_form_feed_splits_pages():
    assert split_txt_pages("a\fb\fc", 50) == ["a", "b", "c"]


def test_trailing_form_feed_adds_no_page():
    assert split_txt_pages("a\fb\f", 50) == ["a", "b"]


def test_lines_per_page_when_no_form_feed():
    text = "\n".join(f"line {i}" for i in range(120))
    pages = split_txt_pages(text, 50)
    assert len(pages) == 3
    assert pages[2].startswith("line 100")


def test_empty_text_is_one_page():
    assert split_txt_pages("", 50) == [""]


def test_heading_detection():
    assert heading_level("1. Introduction") == 1
    assert heading_level("2.3 Scope of work") == 2
    assert heading_level("## Setup") == 2
    assert heading_level("SUMMARY") == 1
    assert heading_level("This is a normal sentence.") is None


def test_section_path_follows_headings():
    ex = parse_txt(["1. Intro\ntext a", "1.1 Scope\ntext b\n\n2. Next\ntext c"])
    paths = [(b.page, b.type, b.section_path) for b in ex.blocks if b.type == "paragraph"]
    assert paths == [
        (1, "paragraph", ["1. Intro"]),
        (2, "paragraph", ["1. Intro", "1.1 Scope"]),
        (2, "paragraph", ["2. Next"]),
    ]


def test_txt_end_to_end(local_storage):
    content = "1. A\nfirst\f2. B\nsecond\f3. C\nthird".encode()
    manifest = ingest_file("kb1", "notes.txt", content)
    assert manifest.status == "parsed", manifest.error
    assert manifest.page_count == 3

    parsed = load_parsed("kb1", manifest.document_id)
    assert [p.page_no for p in parsed.pages] == [1, 2, 3]
    assert [b.order for b in parsed.text_blocks] == list(range(1, len(parsed.text_blocks) + 1))
    for page in parsed.pages:
        assert (local_storage / page.text_s3_key).is_file()

    md = (local_storage / parsed.markdown_s3_key).read_text()
    assert md.count("<!-- page ") == 3


def test_utf16_txt_end_to_end(local_storage):
    manifest = ingest_file("kb1", "notes.txt", "1. Intro\nhello\f2. Next\nbye".encode("utf-16"))
    assert manifest.status == "parsed", manifest.error
    assert manifest.page_count == 2
    parsed = load_parsed("kb1", manifest.document_id)
    assert [b.text for b in parsed.text_blocks] == ["1. Intro", "hello", "2. Next", "bye"]
