from app.services.semantic.models import SemanticChunk, Sentence
from app.services.semantic.similarity import find_breakpoints


def create_chunks(
    sentences: list[Sentence],
    distances: list[float],
    percentile: float = 90.0,
    min_sentences: int = 2,
    max_sentences: int = 12,
    max_words: int = 350,
) -> list[SemanticChunk]:
    """Group sentences at semantic breaks, bounded by sentence and word limits."""
    if not 1 <= min_sentences <= max_sentences or max_words < 1:
        raise ValueError("Invalid chunk size limits")

    if len(distances) != max(0, len(sentences) - 1):
        raise ValueError("Expected one distance for each neighboring sentence pair")

    breakpoints, _ = find_breakpoints(distances, percentile)
    candidates = set(breakpoints)
    word_counts = [len(sentence.text.split()) for sentence in sentences]

    spans: list[tuple[int, int, int]] = []
    start = words = 0
    pending_split = False

    for index, sentence_words in enumerate(word_counts):
        count = index - start
        exceeds_limit = count >= max_sentences or words + sentence_words > max_words
        if count and (exceeds_limit or (pending_split and count >= min_sentences)):
            spans.append((start, index, words))
            start, words, pending_split = index, 0, False
        words += sentence_words
        pending_split = pending_split or index in candidates

    end = len(sentences)
    if start < end:
        if spans and end - start < min_sentences:
            previous_start, _, previous_words = spans[-1]
            if end - previous_start <= max_sentences and previous_words + words <= max_words:
                spans.pop()
                start, words = previous_start, previous_words + words
        spans.append((start, end, words))

    return [
        SemanticChunk(
            chunk_index=index,
            text=" ".join(sentence.text for sentence in sentences[start:end]),
            sentence_start=sentences[start].index,
            sentence_end=sentences[end - 1].index,
            word_count=words,
            boundary_score=distances[end - 1] if end < len(sentences) else None,
        )
        for index, (start, end, words) in enumerate(spans)
    ]
