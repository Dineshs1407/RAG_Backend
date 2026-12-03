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


def fixed_chunk_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    encoding: str = "cl100k_base",
) -> list[str]:
    """Split text into overlapping chunks of at most chunk_size tokens."""
    if not text or not text.strip():
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")

    encoder = tiktoken.get_encoding(encoding)
    tokens = encoder.encode(text, disallowed_special=())
    if not tokens:
        return []
    if len(tokens) <= chunk_size:
        return [text]

    step = max(chunk_size - chunk_overlap, 1)
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = encoder.decode(tokens[start:end]).strip()
        if chunk:
            chunks.append(chunk)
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
) -> list[TextChunk]:
    """Chunk each page/segment separately so PDF chunks never span pages."""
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
        for text in page_chunks:
            results.append(
                TextChunk(
                    text=text,
                    page=page.page,
                    chunk_index=global_index,
                    source_type=page.source_type,
                )
            )
            global_index += 1

    return results


def make_chunk_id(*, document_id: str, page: int | None, chunk_index: int) -> str:
    page_part = page if page is not None else 0
    return f"{document_id}:{page_part}:{chunk_index}"
