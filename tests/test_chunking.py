from app.services import chunking
from app.services.parsing import PageText


def test_fixed_chunk_text_empty_returns_no_chunks() -> None:
    assert chunking.fixed_chunk_text("   \n\t  ", chunk_size=10, chunk_overlap=2) == []


def test_fixed_chunk_text_short_text_is_one_chunk() -> None:
    assert chunking.fixed_chunk_text("short   text", chunk_size=50, chunk_overlap=5) == [
        "short text"
    ]


def test_fixed_chunk_text_splits_with_overlap() -> None:
    chunks = chunking.fixed_chunk_text("a" * 25, chunk_size=10, chunk_overlap=2)
    assert len(chunks) == 3
    assert all(len(chunk) <= 10 for chunk in chunks)


def test_fixed_chunk_text_overlap_larger_than_size_still_progresses() -> None:
    chunks = chunking.fixed_chunk_text("abcdefghij", chunk_size=5, chunk_overlap=10)
    assert len(chunks) > 0


def test_fixed_chunk_text_skips_whitespace_only_slices() -> None:
    chunks = chunking.fixed_chunk_text("a   b", chunk_size=1, chunk_overlap=0)
    assert chunks == ["a", "b"]


def test_chunk_pages_never_spans_pages_and_numbers_globally() -> None:
    pages = [
        PageText(page=1, text="x" * 30, source_type="pdf"),
        PageText(page=2, text="y" * 5, source_type="pdf"),
    ]
    chunks = chunking.chunk_pages(pages, chunk_size=10, chunk_overlap=0)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert chunks[-1].page == 2
    assert chunks[-1].text == "y" * 5


def test_make_chunk_id_uses_zero_for_missing_page() -> None:
    assert chunking.make_chunk_id(document_id="doc", page=None, chunk_index=3) == "doc:0:3"
    assert chunking.make_chunk_id(document_id="doc", page=4, chunk_index=3) == "doc:4:3"
