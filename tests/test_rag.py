from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.services import bedrock_embeddings, bedrock_llm, qdrant_store, rag
from app.services.bedrock_llm import ChatCompletionResult


def test_section_numbers_extracts_all_mentions() -> None:
    assert rag._section_numbers("Compare Section 2 and section 10") == [2, 10]
    assert rag._section_numbers("no numbers here") == []


def test_section_match_score_rewards_heading_and_subsection() -> None:
    assert rag._section_match_score("Section 3 intro and 3.2 detail", [3]) == 2.5
    assert rag._section_match_score("unrelated", [3]) == 0.0
    assert rag._section_match_score("", [3]) == 0.0
    assert rag._section_match_score("Section 3", []) == 0.0


def test_format_source_label_with_and_without_page() -> None:
    assert rag._format_source_label({"filename": "a.pdf", "page": 4}) == "a.pdf (p. 4)"
    assert rag._format_source_label({}) == "document"


def test_point_to_source_truncates_snippet_and_fills_kb_id() -> None:
    kb_id = uuid4()
    source = rag._point_to_source({"text": "x" * 500}, knowledge_base_id=kb_id, score=0.7)

    assert source["knowledge_base_id"] == str(kb_id)
    assert len(source["snippet"]) == 280
    assert source["score"] == 0.7


def test_build_prompts_with_sources_includes_excerpts() -> None:
    system, user = rag.build_prompts(
        question="What is it?",
        sources=[{"filename": "a.txt", "chunk_id": "c1", "text": "The answer."}],
    )
    assert "Knowledge Chat" in system
    assert "[a.txt | c1]" in user
    assert "Question: What is it?" in user


def test_build_prompts_without_sources_says_nothing_indexed() -> None:
    _, user = rag.build_prompts(question="Anything?", sources=[])
    assert "No excerpts were retrieved" in user


@pytest.fixture
def fake_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bedrock_embeddings, "embed_query", lambda text: [0.1, 0.2])


def test_retrieve_sources_reranks_and_force_includes_section_matches(
    monkeypatch: pytest.MonkeyPatch, fake_embed: None
) -> None:
    hits = [
        SimpleNamespace(
            id="p1",
            score=0.9,
            payload={"chunk_id": "c1", "text": "Section 2 overview", "filename": "a.pdf"},
        ),
        SimpleNamespace(id="p2", score=None, payload=None),
    ]
    monkeypatch.setattr(qdrant_store, "search", lambda **kwargs: hits)
    monkeypatch.setattr(
        qdrant_store,
        "scroll_payloads",
        lambda **kwargs: [
            {"chunk_id": "c1", "text": "Section 2 again"},
            {"text": "Section 2 orphan", "_point_id": "p9"},
            {"chunk_id": "c4", "text": "unrelated text"},
        ],
    )

    sources, scores = rag.retrieve_sources(knowledge_base_id=uuid4(), question="Section 2?")

    assert sources[0]["chunk_id"] == "c1"
    assert len(sources) == 3
    assert scores == sorted(scores, reverse=True)
    assert all(source["chunk_id"] != "c4" for source in sources)


def test_retrieve_sources_plain_question_skips_scroll(
    monkeypatch: pytest.MonkeyPatch, fake_embed: None
) -> None:
    monkeypatch.setattr(qdrant_store, "search", lambda **kwargs: [])

    def _fail_scroll(**kwargs: object) -> list:
        raise AssertionError("scroll should not run without section numbers")

    monkeypatch.setattr(qdrant_store, "scroll_payloads", _fail_scroll)

    sources, scores = rag.retrieve_sources(knowledge_base_id=uuid4(), question="hello")
    assert sources == []
    assert scores == []


def test_answer_question_assembles_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    source = {"chunk_id": "c1", "text": "t", "filename": "a.txt"}
    monkeypatch.setattr(rag, "retrieve_sources", lambda **kwargs: ([source], [0.6]))
    monkeypatch.setattr(
        bedrock_llm,
        "generate_answer",
        lambda **kwargs: ChatCompletionResult(
            content="Answer", prompt_tokens=10, completion_tokens=5, total_tokens=15
        ),
    )

    answer = rag.answer_question(knowledge_base_id=uuid4(), question="q")

    assert answer["content"] == "Answer"
    assert answer["retrieved_count"] == 1
    assert answer["top_score"] == 0.6
    assert answer["avg_score"] == 0.6
    assert answer["total_tokens"] == 15


def test_answer_question_without_sources_has_no_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rag, "retrieve_sources", lambda **kwargs: ([], []))
    monkeypatch.setattr(
        bedrock_llm,
        "generate_answer",
        lambda **kwargs: ChatCompletionResult(
            content="none", prompt_tokens=None, completion_tokens=None, total_tokens=None
        ),
    )

    answer = rag.answer_question(knowledge_base_id=uuid4(), question="q")
    assert answer["top_score"] is None
    assert answer["avg_score"] is None
