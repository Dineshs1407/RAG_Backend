from datetime import UTC, datetime
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    ChatMessage,
    ChatThread,
    KnowledgeBase,
    TrainingRun,
    TrainingStatus,
)
from app.services import bedrock_llm, rag
from app.services.bedrock_llm import StreamChunk


async def _kb(session: AsyncSession) -> KnowledgeBase:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    session.add(kb)
    await session.commit()
    await session.refresh(kb)
    return kb


async def _thread(session: AsyncSession, kb: KnowledgeBase, title: str = "New chat") -> ChatThread:
    thread = ChatThread(knowledge_base_id=kb.id, title=title)
    session.add(thread)
    await session.commit()
    await session.refresh(thread)
    return thread


async def _succeeded_run(session: AsyncSession, kb: KnowledgeBase) -> TrainingRun:
    run = TrainingRun(
        knowledge_base_id=kb.id,
        status=TrainingStatus.succeeded,
        chunk_size=100,
        chunk_overlap=10,
        embedding_model="embed",
        qdrant_collection="kb_x",
        finished_at=datetime.now(UTC),
    )
    session.add(run)
    await session.flush()
    kb.active_training_run_id = run.id  # chat uses the knowledge base's active run
    await session.commit()
    await session.refresh(run)
    return run


def _returning(value):
    """An async stand-in for rag.answer_question / rag.retrieve_sources."""

    async def _fake(db, **kwargs):
        return value

    return _fake


def _raising(message: str):
    async def _fake(db, **kwargs):
        raise RuntimeError(message)

    return _fake


def _answer(**overrides) -> dict:
    base = {
        "content": "Answer",
        "model_id": "chat-model",
        "embedding_model": "embed",
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
        "retrieved_count": 1,
        "top_score": 0.9,
        "avg_score": 0.9,
        "sources": [{"chunk_id": "c1", "filename": "a.txt"}],
    }
    base.update(overrides)
    return base


# --- thread CRUD -----------------------------------------------------------


async def test_create_thread_unknown_kb_is_404(client: AsyncClient) -> None:
    response = await client.post(f"/knowledge-bases/{uuid4()}/chats", json={"title": "Hi"})
    assert response.status_code == 404


async def test_create_thread_defaults_blank_title(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    response = await client.post(f"/knowledge-bases/{kb.id}/chats", json={"title": "   "})

    assert response.status_code == 201
    assert response.json()["title"] == "New chat"


async def test_list_threads_unknown_kb_and_success(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    missing = await client.get(f"/knowledge-bases/{uuid4()}/chats")
    assert missing.status_code == 404

    kb = await _kb(db_session)
    await _thread(db_session, kb, "First")
    response = await client.get(f"/knowledge-bases/{kb.id}/chats")
    assert response.status_code == 200
    assert response.json()[0]["title"] == "First"


async def test_delete_thread_success_and_missing(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    thread = await _thread(db_session, kb)

    deleted = await client.delete(f"/chats/{thread.id}")
    assert deleted.status_code == 204

    again = await client.delete(f"/chats/{thread.id}")
    assert again.status_code == 404


# --- message history -------------------------------------------------------


async def test_list_messages_unknown_thread_is_404(client: AsyncClient) -> None:
    response = await client.get(f"/chats/{uuid4()}/messages")
    assert response.status_code == 404


async def test_list_messages_empty_thread_returns_empty(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    thread = await _thread(db_session, kb)

    response = await client.get(f"/chats/{thread.id}/messages")
    assert response.status_code == 200
    assert response.json() == []


# --- non-streaming send ----------------------------------------------------


async def test_post_message_unknown_thread_is_404(client: AsyncClient) -> None:
    response = await client.post(f"/chats/{uuid4()}/messages", json={"content": "hi"})
    assert response.status_code == 404


async def test_post_message_without_training_run(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "answer_question", _returning(_answer()))
    kb = await _kb(db_session)
    thread = await _thread(db_session, kb)

    response = await client.post(f"/chats/{thread.id}/messages", json={"content": "What is it?"})

    assert response.status_code == 201
    roles = [message["role"] for message in response.json()]
    assert roles == ["user", "assistant"]
    assert response.json()[1]["metrics"]["retrieved_count"] == 1
    assert response.json()[1]["metrics"]["chunking_run_id"] is None


async def test_post_message_links_latest_training_run(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "answer_question", _returning(_answer()))
    kb = await _kb(db_session)
    run = await _succeeded_run(db_session, kb)
    thread = await _thread(db_session, kb)

    response = await client.post(f"/chats/{thread.id}/messages", json={"content": "Question"})

    assert response.status_code == 201
    assert response.json()[1]["metrics"]["chunking_run_id"] == str(run.id)

    await db_session.refresh(thread)
    assert thread.title == "Question"


async def test_post_message_reports_generation_failure(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "answer_question", _raising("model unavailable"))
    kb = await _kb(db_session)
    thread = await _thread(db_session, kb)

    response = await client.post(f"/chats/{thread.id}/messages", json={"content": "hi"})

    assert response.status_code == 502
    assert "model unavailable" in response.json()["detail"]


# --- streaming send --------------------------------------------------------


async def test_stream_unknown_thread_is_404(client: AsyncClient) -> None:
    response = await client.post(f"/chats/{uuid4()}/messages/stream", json={"content": "hi"})
    assert response.status_code == 404


async def test_stream_rejects_blank_content(client: AsyncClient, db_session: AsyncSession) -> None:
    kb = await _kb(db_session)
    thread = await _thread(db_session, kb)

    response = await client.post(f"/chats/{thread.id}/messages/stream", json={"content": "   "})
    assert response.status_code == 400


async def test_stream_emits_full_event_sequence(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = {"chunk_id": "c1", "filename": "a.txt", "page": None, "text": "t", "score": 0.8}
    monkeypatch.setattr(rag, "retrieve_sources", _returning(([source], [0.8])))
    monkeypatch.setattr(
        bedrock_llm,
        "stream_answer",
        lambda **kwargs: iter(
            [
                StreamChunk(text="Hi"),
                StreamChunk(text=" there"),
                StreamChunk(done=True, prompt_tokens=1, completion_tokens=2, total_tokens=3),
            ]
        ),
    )
    kb = await _kb(db_session)
    await _succeeded_run(db_session, kb)
    thread = await _thread(db_session, kb)

    response = await client.post(f"/chats/{thread.id}/messages/stream", json={"content": "hello"})

    assert response.status_code == 200
    text = response.text
    for event in ("user_message", "sources", "token", "done"):
        assert f"event: {event}" in text
    assert "event: error" not in text

    rows = (
        (await db_session.execute(select(ChatMessage).where(ChatMessage.thread_id == thread.id)))
        .scalars()
        .all()
    )
    assert sorted(message.role.value for message in rows) == ["assistant", "user"]


async def test_stream_reports_retrieval_error(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "retrieve_sources", _raising("vector store down"))
    kb = await _kb(db_session)
    thread = await _thread(db_session, kb)

    response = await client.post(f"/chats/{thread.id}/messages/stream", json={"content": "hello"})

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "vector store down" in response.text


async def test_stream_reports_llm_error_mid_stream(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rag, "retrieve_sources", _returning(([], [])))

    def _partial(**kwargs):
        yield StreamChunk(text="partial")
        raise RuntimeError("llm dropped connection")

    monkeypatch.setattr(bedrock_llm, "stream_answer", _partial)
    kb = await _kb(db_session)
    thread = await _thread(db_session, kb, title="Keep me")

    response = await client.post(f"/chats/{thread.id}/messages/stream", json={"content": "hello"})

    assert "llm dropped connection" in response.text
    await db_session.refresh(thread)
    assert thread.title == "Keep me"
