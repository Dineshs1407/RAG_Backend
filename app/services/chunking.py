from dataclasses import dataclass

from app.services.parsing import PageText


@dataclass
class TextChunk:
    text: str
    page: int | None
    chunk_index: int
    source_type: str


def fixed_chunk_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(chunk_size - chunk_overlap, 1)

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step

    return chunks


def chunk_pages(
    pages: list[PageText],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    """Chunk each page/segment separately so PDF chunks never span pages."""
    results: list[TextChunk] = []
    global_index = 0

    for page in pages:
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
