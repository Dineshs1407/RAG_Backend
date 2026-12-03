"""Semantic chunking for documents already parsed by the backend."""

from app.services.chunking import TextChunk
from app.services.parsing import PageText
from app.services.semantic.chunker import create_chunks
from app.services.semantic.embeddings import embed_texts
from app.services.semantic.sentences import build_context_windows, split_sentences
from app.services.semantic.similarity import calculate_distances

__all__ = ["chunk_pages", "chunk_text"]


def chunk_text(
    text: str,
    *,
    percentile: float = 90.0,
    min_sentences: int = 2,
    max_sentences: int = 12,
    max_words: int = 350,
) -> list[str]:
    """Split one document body at topic changes, capped by sentence and word counts."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    distances: list[float] = []
    if len(sentences) > 1:
        windows = build_context_windows(sentences)
        distances = calculate_distances(embed_texts(windows))

    chunks = create_chunks(
        sentences,
        distances,
        percentile=percentile,
        min_sentences=min_sentences,
        max_sentences=max_sentences,
        max_words=max_words,
    )
    return [chunk.text for chunk in chunks]


def chunk_pages(
    pages: list[PageText],
    *,
    percentile: float = 90.0,
    max_words: int = 350,
    min_sentences: int = 2,
    max_sentences: int = 12,
) -> list[TextChunk]:
    """Chunk each page separately so a PDF chunk stays on the page it came from."""
    results: list[TextChunk] = []
    global_index = 0

    for page in pages:
        page_chunks = chunk_text(
            page.text,
            percentile=percentile,
            max_words=max_words,
            min_sentences=min_sentences,
            max_sentences=max_sentences,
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
