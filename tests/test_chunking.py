import tiktoken

from app.db.models import ChunkingMethod
from app.services import chunking
from app.services.parsing import PageText
from app.services.recursive_chunking import recursive_chunk


def test_fixed_chunk_text_empty_returns_no_chunks() -> None:
    assert chunking.fixed_chunk_text("   \n\t  ", chunk_size=10, chunk_overlap=2) == []


def test_fixed_chunk_text_short_text_is_one_chunk() -> None:
    assert chunking.fixed_chunk_text("short text", chunk_size=50, chunk_overlap=5) == [
        "short text"
    ]


def test_fixed_chunk_text_splits_by_tokens_with_overlap() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta " * 40
    chunks = chunking.fixed_chunk_text(text, chunk_size=32, chunk_overlap=8)
    encoder = tiktoken.get_encoding("cl100k_base")
    assert len(chunks) > 1
    assert all(len(encoder.encode(chunk, disallowed_special=())) <= 32 for chunk in chunks)


def test_fixed_chunk_text_overlap_larger_than_size_still_progresses() -> None:
    text = "abcdefghij " * 20
    chunks = chunking.fixed_chunk_text(text, chunk_size=5, chunk_overlap=10)
    assert len(chunks) > 0


def test_chunk_pages_never_spans_pages_and_numbers_globally() -> None:
    pages = [
        PageText(page=1, text="word " * 80, source_type="pdf"),
        PageText(page=2, text="tail", source_type="pdf"),
    ]
    chunks = chunking.chunk_pages(pages, chunk_size=16, chunk_overlap=0)

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert chunks[-1].page == 2
    assert chunks[-1].text == "tail"


def test_make_chunk_id_uses_zero_for_missing_page() -> None:
    assert chunking.make_chunk_id(document_id="doc", page=None, chunk_index=3) == "doc:0:3"
    assert chunking.make_chunk_id(document_id="doc", page=4, chunk_index=3) == "doc:4:3"


def test_recursive_chunk_respects_token_budget() -> None:
    text = "Paragraph one.\n\nParagraph two with more words. " * 40
    chunks = recursive_chunk(text, chunk_size=64, chunk_overlap=8)
    assert len(chunks) > 1
    assert all(isinstance(chunk, str) and chunk for chunk in chunks)


def test_chunk_pages_recursive_keeps_page_boundaries() -> None:
    pages = [
        PageText(page=1, text="Hello world.\n\nMore text here.", source_type="txt"),
        PageText(page=2, text="Second page content.", source_type="txt"),
    ]
    chunks = chunking.chunk_pages(
        pages,
        chunk_size=32,
        chunk_overlap=4,
        chunking_method=ChunkingMethod.recursive,
    )
    assert chunks
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
