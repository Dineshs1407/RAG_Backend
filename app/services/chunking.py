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

def snapped_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")

    n = len(text)
    spans = []
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            floor = start + size // 2
            cut = text.rfind("\n", floor, end)
            if cut == -1:
                cut = text.rfind(" ", floor, end)
            if cut != -1:
                end = cut + 1
        spans.append((start, end))
        if end == n:
            break

        next_start = max(end - overlap, start + 1)
        snap = text.find("\n", next_start, end - 1)
        if snap == -1:
            snap = text.find(" ", next_start, end - 1)
        if snap != -1:
            next_start = snap + 1
        start = next_start
    return spans


def fixed_chunk_text(text: str, *,doc_id: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    chunks = []
    for i, (start, end) in enumerate(snapped_spans(text, chunk_size, chunk_overlap)):
        chunks.append({
            "chunk_id": f"{doc_id}-{i}",
            "doc_id": doc_id,
            "chunk_index": i,
            "start": start,
            "end": end,
            "text": text[start:end],
        })
    return chunks

def chunk_pages(
    pages: list[PageText],
    *,
    document_id: str,
    chunk_size: int,
    chunk_overlap: int,
    chunking_method: ChunkingMethod = ChunkingMethod.fixed,
) -> list[TextChunk]:
    """Chunk each page/segment separately so PDF chunks never span pages."""
    results: list[TextChunk] = []
    global_index = 0

    for page in pages:
        page_chunks = fixed_chunk_text(
            page.text,
            doc_id=document_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text in page_chunks:
            results.append(
                TextChunk(
                    text=text["text"],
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
