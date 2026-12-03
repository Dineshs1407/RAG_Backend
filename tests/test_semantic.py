import numpy as np
import pytest
from pydantic import ValidationError

from app.schemas.training import RetrainRequest
from app.services.parsing import PageText
from app.services.semantic import chunk_pages, chunk_text
from app.services.semantic.chunker import create_chunks
from app.services.semantic.embeddings import embed_texts
from app.services.semantic.models import Sentence
from app.services.semantic.sentences import build_context_windows, split_sentences
from app.services.semantic.similarity import calculate_distances, find_breakpoints


def test_split_sentences_keeps_heading_and_list_marker() -> None:
    sentences = split_sentences("# Title\n\n- First item. Second item.\n\n## Only heading")

    assert sentences[0].text.startswith("# Title\n- First item.")
    assert any(sentence.text == "## Only heading" for sentence in sentences)
    assert [sentence.index for sentence in sentences] == list(range(len(sentences)))


def test_split_sentences_ignores_blank_blocks() -> None:
    assert split_sentences("   \n\n  ") == []


def test_build_context_windows_rejects_negative_size() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        build_context_windows([Sentence(0, "Alpha.")], window_size=-1)


def test_build_context_windows_includes_neighbors() -> None:
    sentences = [Sentence(0, "Alpha."), Sentence(1, "Beta.")]
    assert build_context_windows(sentences, window_size=0) == ["Alpha.", "Beta."]
    assert build_context_windows(sentences)[1] == "Alpha. Beta."


def test_calculate_distances_from_unit_vectors() -> None:
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    assert calculate_distances(embeddings) == pytest.approx([1.0, 0.0])


def test_find_breakpoints_handles_empty_flat_and_invalid_input() -> None:
    assert find_breakpoints([], 90) == ([], None)
    assert find_breakpoints([0.4, 0.4], 50)[0] == []
    with pytest.raises(ValueError, match="percentile"):
        find_breakpoints([0.2], 101)


def test_find_breakpoints_keeps_scores_at_or_above_threshold() -> None:
    indexes, threshold = find_breakpoints([0.1, 0.9], 90)
    assert indexes == [1]
    assert threshold == pytest.approx(0.82)


def test_create_chunks_rejects_bad_limits_and_distance_counts() -> None:
    sentence = Sentence(0, "Alpha.")
    with pytest.raises(ValueError, match="Invalid chunk size limits"):
        create_chunks([sentence], [], min_sentences=0)
    with pytest.raises(ValueError, match="neighboring sentence pair"):
        create_chunks([sentence, Sentence(1, "Beta.")], [])


def test_create_chunks_splits_when_word_limit_is_exceeded() -> None:
    sentences = [
        Sentence(0, "one two three"),
        Sentence(1, "four five six"),
        Sentence(2, "seven eight"),
    ]
    chunks = create_chunks(sentences, [0.1, 0.1], max_words=3, min_sentences=1, max_sentences=12)
    assert [chunk.word_count for chunk in chunks] == [3, 3, 2]
    assert chunks[0].boundary_score == pytest.approx(0.1)
    assert chunks[-1].boundary_score is None


def test_create_chunks_merges_a_short_tail() -> None:
    sentences = [Sentence(index, f"word{index}") for index in range(3)]
    chunks = create_chunks(
        sentences,
        [0.9, 0.1],
        percentile=50,
        min_sentences=2,
        max_sentences=12,
        max_words=20,
    )
    assert len(chunks) == 1
    assert chunks[0].word_count == 3


def test_chunk_text_returns_nothing_for_blank_input() -> None:
    assert chunk_text("  \n") == []


def test_chunk_pages_keeps_each_page(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_embed(texts: list[str]) -> np.ndarray:
        return np.zeros((len(texts), 3))

    monkeypatch.setattr("app.services.semantic.embed_texts", fake_embed)
    pages = [
        PageText(page=1, text="Alpha is here. Alpha continues.", source_type="pdf"),
        PageText(page=2, text="Beta is there.", source_type="pdf"),
    ]
    chunks = chunk_pages(pages, max_words=50, percentile=90)
    assert [chunk.page for chunk in chunks] == [1, 2]
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1


def test_embed_texts_empty_skips_the_model() -> None:
    assert embed_texts([]).shape == (0, 0)


def test_embed_texts_encodes_with_the_loaded_model(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeModel:
        def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
            assert normalize_embeddings is True
            return np.ones((len(texts), 2))

    monkeypatch.setattr("app.services.semantic.embeddings._load_model", lambda: FakeModel())
    assert embed_texts(["hello"]).shape == (1, 2)


def test_semantic_retrain_accepts_word_and_percentile_limits() -> None:
    request = RetrainRequest(chunking_method="semantic", chunk_size=350, chunk_overlap=90)
    assert request.chunk_size == 350
    assert request.chunk_overlap == 90


def test_semantic_retrain_rejects_out_of_range_limits() -> None:
    with pytest.raises(ValidationError):
        RetrainRequest(chunking_method="semantic", chunk_size=350, chunk_overlap=200)
    with pytest.raises(ValidationError):
        RetrainRequest(chunking_method="semantic", chunk_size=5000, chunk_overlap=90)


def test_fixed_retrain_rejects_overlap_that_is_not_smaller_than_size() -> None:
    RetrainRequest(chunking_method="fixed", chunk_size=100, chunk_overlap=10)
    with pytest.raises(ValidationError):
        RetrainRequest(chunking_method="fixed", chunk_size=100, chunk_overlap=100)
