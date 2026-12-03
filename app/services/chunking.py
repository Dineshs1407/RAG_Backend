from dataclasses import dataclass

import tiktoken

from app.db.models import ChunkingMethod
from app.services.parsing import PageText
from app.services.recursive_chunking import recursive_chunk


@dataclass
class TextChunk:
    text: str
    page: int | None
    chunk_index: int
    source_type: str
    # Position of the chunk in its page's text, when it can be located there
    # (tiktoken decoding can, rarely, change a character at a chunk edge).
    char_start: int | None = None
    char_end: int | None = None


def fixed_chunk_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into token windows. Overlap larger than size still advances."""
    if not text.strip():
        return []

    encoder = tiktoken.get_encoding("cl100k_base")
    tokens = encoder.encode(text, disallowed_special=())
    if len(tokens) <= chunk_size:
        return [text]

    step = chunk_size - chunk_overlap
    if step <= 0:
        step = 1

    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        piece = encoder.decode(tokens[start:end]).strip()
        if piece:
            chunks.append(piece)
        if end >= len(tokens):
            break
        start += step

    return chunks


def chunk_pages(
    pages: list[PageText],
    *,
    chunk_size: int,
    chunk_overlap: int,
    chunking_method: ChunkingMethod = ChunkingMethod.fixed,
    document_id: str | None = None,
) -> list[TextChunk]:
    """Chunk each page separately so chunks never span pages."""
    del document_id
    results: list[TextChunk] = []
    global_index = 0

    for page in pages:
        if chunking_method == ChunkingMethod.recursive:
            page_chunks = recursive_chunk(
                page.text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        else:
            page_chunks = fixed_chunk_text(
                page.text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        cursor = 0
        for text in page_chunks:
            start = page.text.find(text, cursor)
            if start == -1:
                start = page.text.find(text)
            end = start + len(text) if start != -1 else None
            if start != -1:
                # Overlapping chunks begin before the previous one ends.
                cursor = start + 1
            results.append(
                TextChunk(
                    text=text,
                    page=page.page,
                    chunk_index=global_index,
                    source_type=page.source_type,
                    char_start=start if start != -1 else None,
                    char_end=end,
                )
            )
            global_index += 1

    return results


def make_chunk_id(*, document_id: str, page: int | None, chunk_index: int) -> str:
    page_part = page if page is not None else 0
    return f"{document_id}:{page_part}:{chunk_index}"
