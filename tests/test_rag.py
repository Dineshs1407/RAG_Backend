from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Chunk,
    ChunkingMethod,
    ChunkLevel,
    KnowledgeBase,
    TrainingRun,
    TrainingStatus,
)
from app.services import bedrock_embeddings, bedrock_llm, qdrant_store, rag
from app.services.bedrock_llm import ChatCompletionResult
from tests.conftest import make_document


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
    assert rag._format_source_label({"filename": "a.pdf", "page": 4, "page_end": 4}) == (
        "a.pdf (p. 4)"
    )
    assert rag._format_source_label({}) == "document"


def test_format_source_label_with_page_range_and_section() -> None:
    label = rag._format_source_label(
        {"filename": "a.pdf", "page": 3, "page_end": 4, "section": "2 Refunds"}
    )
    assert label == "a.pdf (pp. 3-4) | 2 Refunds"


def test_legacy_point_to_source_truncates_snippet_and_fills_kb_id() -> None:
    kb_id = uuid4()
    source = rag._legacy_point_to_source({"text": "x" * 500}, knowledge_base_id=kb_id, score=0.7)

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


async def _indexed_kb(
    session: AsyncSession,
    texts: list[str],
    *,
    method: ChunkingMethod = ChunkingMethod.fixed,
) -> tuple[KnowledgeBase, list[Chunk]]:
    """A knowledge base whose active run holds one leaf chunk per text."""
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    session.add(kb)
    await session.flush()
    run = TrainingRun(
        knowledge_base_id=kb.id,
        status=TrainingStatus.succeeded,
        chunking_method=method,
        chunk_size=100,
        chunk_overlap=10,
        embedding_model="embed",
        qdrant_collection="kb_x_run_1",
    )
    document = make_document(
        knowledge_base_id=kb.id,
        filename="a.pdf",
        content=b"x",
        content_type="application/pdf",
        s3_key="p/a.pdf",
    )
    session.add_all([run, document])
    await session.flush()
    kb.active_training_run_id = run.id
    version_id = document.current_version.id
    chunks = [
        Chunk(
            training_run_id=run.id,
            knowledge_base_id=kb.id,
            document_id=document.id,
            version_id=version_id,
            level=ChunkLevel.leaf,
            page=index + 1,
            page_end=index + 1,
            chunk_index=index,
            char_start=0,
            char_end=len(text),
            text=text,
            char_count=len(text),
            token_count=1,
        )
        for index, text in enumerate(texts)
    ]
    session.add_all(chunks)
    await session.commit()
    return kb, chunks


def _hit(chunk: Chunk, score: float) -> SimpleNamespace:
    return SimpleNamespace(id=str(chunk.id), score=score, payload={"chunk_id": str(chunk.id)})


async def test_retrieve_sources_loads_text_from_postgres(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch, fake_embed: None
) -> None:
    kb, chunks = await _indexed_kb(
        db_session, ["refunds take 30 days", "shipping is free"], method=ChunkingMethod.recursive
    )
    monkeypatch.setattr(
        qdrant_store, "search", lambda **kwargs: [_hit(chunks[1], 0.4), _hit(chunks[0], 0.9)]
    )

    sources, scores = await rag.retrieve_sources(
        db_session, knowledge_base_id=kb.id, question="how long do refunds take?"
    )

    assert [source["text"] for source in sources] == ["refunds take 30 days", "shipping is free"]
    assert scores == [0.9, 0.4]
    assert sources[0]["filename"] == "a.pdf"
    assert sources[0]["level"] == "leaf"
    assert sources[0]["chunking_method"] == "recursive"


async def test_retrieve_sources_force_includes_section_matches(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch, fake_embed: None
) -> None:
    kb, chunks = await _indexed_kb(
        db_session, ["general intro", "Section 2 covers refunds", "unrelated text"]
    )
    # The vector search only finds the intro; the Section 2 chunk comes from the text scan.
    monkeypatch.setattr(qdrant_store, "search", lambda **kwargs: [_hit(chunks[0], 0.9)])

    sources, scores = await rag.retrieve_sources(
        db_session, knowledge_base_id=kb.id, question="What does Section 2 say?"
    )

    assert sources[0]["chunk_id"] == str(chunks[1].id)
    assert scores == sorted(scores, reverse=True)
    assert all(source["chunk_id"] != str(chunks[2].id) for source in sources)


async def test_retrieve_sources_skips_hits_without_chunk_rows(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch, fake_embed: None
) -> None:
    kb, chunks = await _indexed_kb(db_session, ["kept"])
    stale = SimpleNamespace(id=str(uuid4()), score=0.99, payload={})
    monkeypatch.setattr(qdrant_store, "search", lambda **kwargs: [stale, _hit(chunks[0], 0.5)])

    sources, _ = await rag.retrieve_sources(db_session, knowledge_base_id=kb.id, question="q")

    assert [source["text"] for source in sources] == ["kept"]


async def test_retrieve_sources_without_hits_is_empty(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch, fake_embed: None
) -> None:
    monkeypatch.setattr(qdrant_store, "search", lambda **kwargs: [])

    sources, scores = await rag.retrieve_sources(
        db_session, knowledge_base_id=uuid4(), question="hello"
    )
    assert sources == []
    assert scores == []


async def test_retrieve_sources_legacy_index_reranks_with_section_scan(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch, fake_embed: None
) -> None:
    """Indexes built before chunks moved to Postgres keep text in the payload."""
    hits = [
        SimpleNamespace(
            id="p1",
            score=0.9,
            payload={"chunk_id": "c1", "text": "Section 2 overview", "filename": "a.pdf"},
        ),
        SimpleNamespace(id="p2", score=None, payload={"text": ""}),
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

    sources, scores = await rag.retrieve_sources(
        db_session, knowledge_base_id=uuid4(), question="Section 2?"
    )

    assert sources[0]["chunk_id"] == "c1"
    assert len(sources) == 3
    assert scores == sorted(scores, reverse=True)
    assert all(source["chunk_id"] != "c4" for source in sources)


async def test_answer_question_assembles_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    source = {"chunk_id": "c1", "text": "t", "filename": "a.txt"}

    async def _retrieve(db, **kwargs):
        return [source], [0.6]

    monkeypatch.setattr(rag, "retrieve_sources", _retrieve)
    monkeypatch.setattr(
        bedrock_llm,
        "generate_answer",
        lambda **kwargs: ChatCompletionResult(
            content="Answer", prompt_tokens=10, completion_tokens=5, total_tokens=15
        ),
    )

    answer = await rag.answer_question(None, knowledge_base_id=uuid4(), question="q")

    assert answer["content"] == "Answer"
    assert answer["retrieved_count"] == 1
    assert answer["top_score"] == 0.6
    assert answer["avg_score"] == 0.6
    assert answer["total_tokens"] == 15


async def test_answer_question_without_sources_has_no_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _retrieve(db, **kwargs):
        return [], []

    monkeypatch.setattr(rag, "retrieve_sources", _retrieve)
    monkeypatch.setattr(
        bedrock_llm,
        "generate_answer",
        lambda **kwargs: ChatCompletionResult(
            content="none", prompt_tokens=None, completion_tokens=None, total_tokens=None
        ),
    )

    answer = await rag.answer_question(None, knowledge_base_id=uuid4(), question="q")
    assert answer["top_score"] is None
    assert answer["avg_score"] is None


async def test_active_training_run_follows_the_knowledge_base(db_session: AsyncSession) -> None:
    kb, chunks = await _indexed_kb(db_session, ["x"])
    run = await rag.active_training_run(db_session, kb.id)
    assert run is not None and run.id == chunks[0].training_run_id
    assert await rag.active_training_run(db_session, uuid4()) is None
