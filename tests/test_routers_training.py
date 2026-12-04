from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Chunk,
    ChunkingMethod,
    ChunkLevel,
    DocumentStatus,
    KnowledgeBase,
    TrainingRun,
    TrainingStatus,
)
from app.services import qdrant_store
from app.services import training as training_service
from tests.conftest import make_document

RETRAIN_BODY = {
    "chunking_method": "fixed",
    "chunk_size": 500,
    "chunk_overlap": 50,
    "vector_store": "qdrant",
}


@pytest.fixture
def job_mock(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    job = AsyncMock()
    monkeypatch.setattr(training_service, "run_training_job", job)
    return job


async def test_retrain_unknown_kb_is_404(
    client: AsyncClient, mock_s3: MagicMock, job_mock: AsyncMock
) -> None:
    response = await client.post(f"/knowledge-bases/{uuid4()}/retrain", json=RETRAIN_BODY)
    assert response.status_code == 404
    job_mock.assert_not_called()


async def _kb_with_untrained(session: AsyncSession) -> KnowledgeBase:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    session.add(kb)
    await session.flush()
    session.add(make_document(knowledge_base_id=kb.id, filename="a.txt", content=b"hello"))
    await session.commit()
    await session.refresh(kb)
    return kb


async def test_retrain_queues_background_job(
    client: AsyncClient,
    mock_s3: MagicMock,
    job_mock: AsyncMock,
    db_session: AsyncSession,
) -> None:
    kb = await _kb_with_untrained(db_session)

    response = await client.post(f"/knowledge-bases/{kb.id}/retrain", json=RETRAIN_BODY)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "pending"
    # Each run gets its own collection; the knowledge base alias moves to it on success.
    assert body["qdrant_collection"] == qdrant_store.run_collection_name(kb.id, UUID(body["id"]))
    assert body["chunking_config"]["method"] == "fixed"
    job_mock.assert_awaited_once()


async def test_retrain_rejects_when_all_documents_are_trained(
    client: AsyncClient,
    mock_s3: MagicMock,
    job_mock: AsyncMock,
    db_session: AsyncSession,
) -> None:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    db_session.add(kb)
    await db_session.flush()
    document = make_document(knowledge_base_id=kb.id, filename="a.txt", content=b"hello")
    document.status = DocumentStatus.indexed
    run = TrainingRun(
        knowledge_base_id=kb.id,
        status=TrainingStatus.succeeded,
        chunk_size=100,
        chunk_overlap=10,
        embedding_model="m",
        qdrant_collection="kb_x",
    )
    db_session.add_all([document, run])
    await db_session.flush()
    kb.active_training_run_id = run.id
    await db_session.commit()

    response = await client.post(f"/knowledge-bases/{kb.id}/retrain", json=RETRAIN_BODY)
    assert response.status_code == 409
    assert "already trained" in response.json()["detail"]
    job_mock.assert_not_called()


async def test_retrain_allows_incremental_when_untrained_docs_exist(
    client: AsyncClient,
    mock_s3: MagicMock,
    job_mock: AsyncMock,
    db_session: AsyncSession,
) -> None:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    db_session.add(kb)
    await db_session.flush()
    trained = make_document(knowledge_base_id=kb.id, filename="old.txt", content=b"old")
    trained.status = DocumentStatus.indexed
    untrained = make_document(knowledge_base_id=kb.id, filename="new.txt", content=b"new")
    active = TrainingRun(
        knowledge_base_id=kb.id,
        status=TrainingStatus.succeeded,
        chunking_method=ChunkingMethod.recursive,
        chunk_size=600,
        chunk_overlap=50,
        chunking_config={
            "method": "recursive",
            "unit": "tokens",
            "chunk_size": 600,
            "chunk_overlap": 50,
        },
        embedding_model="m",
        qdrant_collection="kb_live",
    )
    db_session.add_all([trained, untrained, active])
    await db_session.flush()
    kb.active_training_run_id = active.id
    await db_session.commit()

    response = await client.post(f"/knowledge-bases/{kb.id}/retrain", json=RETRAIN_BODY)
    assert response.status_code == 202
    body = response.json()
    assert body["chunking_method"] == "recursive"
    assert body["chunk_size"] == 600
    assert body["qdrant_collection"] == "kb_live"
    job_mock.assert_awaited_once()


async def test_retrain_allows_recursive_chunking(
    client: AsyncClient,
    mock_s3: MagicMock,
    job_mock: AsyncMock,
    db_session: AsyncSession,
) -> None:
    kb = await _kb_with_untrained(db_session)

    response = await client.post(
        f"/knowledge-bases/{kb.id}/retrain",
        json={
            **RETRAIN_BODY,
            "chunking_method": "recursive",
            "chunk_size": 512,
            "chunk_overlap": 50,
        },
    )
    assert response.status_code == 202
    assert response.json()["chunking_method"] == "recursive"
    job_mock.assert_awaited_once()


async def test_retrain_allows_semantic_chunking(
    client: AsyncClient,
    mock_s3: MagicMock,
    job_mock: AsyncMock,
    db_session: AsyncSession,
) -> None:
    kb = await _kb_with_untrained(db_session)

    response = await client.post(
        f"/knowledge-bases/{kb.id}/retrain",
        json={
            **RETRAIN_BODY,
            "chunking_method": "semantic",
            "chunk_size": 350,
            "chunk_overlap": 90,
        },
    )
    assert response.status_code == 202
    assert response.json()["chunking_method"] == "semantic"
    assert response.json()["chunking_config"] == {
        "method": "semantic",
        "unit": "words",
        "max_words": 350,
        "percentile": 90,
        "parser": "layout_ocr",
    }
    job_mock.assert_awaited_once()


async def test_get_latest_training_run(
    client: AsyncClient,
    mock_s3: MagicMock,
    db_session: AsyncSession,
) -> None:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    db_session.add(kb)
    await db_session.flush()
    run = TrainingRun(
        knowledge_base_id=kb.id,
        chunk_size=100,
        chunk_overlap=10,
        embedding_model="m",
        qdrant_collection="kb_x",
    )
    db_session.add(run)
    await db_session.commit()

    found = await client.get(f"/knowledge-bases/{kb.id}/training-runs/latest")
    assert found.status_code == 200
    assert found.json()["id"] == str(run.id)

    missing_kb = await client.get(f"/knowledge-bases/{uuid4()}/training-runs/latest")
    assert missing_kb.status_code == 404


async def test_get_training_run_found_and_missing(
    client: AsyncClient,
    mock_s3: MagicMock,
    db_session: AsyncSession,
) -> None:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    db_session.add(kb)
    await db_session.flush()
    run = TrainingRun(
        knowledge_base_id=kb.id,
        chunk_size=100,
        chunk_overlap=10,
        embedding_model="m",
        qdrant_collection="kb_x",
    )
    db_session.add(run)
    await db_session.commit()

    found = await client.get(f"/training-runs/{run.id}")
    assert found.status_code == 200
    assert found.json()["status"] == "pending"

    missing = await client.get(f"/training-runs/{uuid4()}")
    assert missing.status_code == 404


async def _kb(session: AsyncSession) -> KnowledgeBase:
    return await _kb_with_untrained(session)


async def test_retrain_hierarchical_records_settings(
    client: AsyncClient, mock_s3: MagicMock, job_mock: AsyncMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)

    response = await client.post(
        f"/knowledge-bases/{kb.id}/retrain",
        json={
            "chunking_method": "hierarchical",
            "parent_chunk_tokens": 1200,
            "child_chunk_tokens": 250,
            "child_overlap_tokens": 40,
        },
    )

    assert response.status_code == 202
    body = response.json()
    assert body["chunking_method"] == "hierarchical"
    assert body["chunk_size"] is None and body["chunk_overlap"] is None
    config = body["chunking_config"]
    assert (config["parent_tokens"], config["child_tokens"], config["child_overlap_tokens"]) == (
        1200,
        250,
        40,
    )
    assert config["unit"] == "tokens"


@pytest.mark.parametrize(
    "body",
    [
        {"chunking_method": "hierarchical", "parent_chunk_tokens": 300, "child_chunk_tokens": 300},
        {
            "chunking_method": "hierarchical",
            "child_chunk_tokens": 100,
            "child_overlap_tokens": 100,
        },
        {"chunking_method": "fixed", "chunk_size": 100, "chunk_overlap": 100},
        {"chunking_method": "recursive", "chunk_size": 10},
        {"chunking_method": "semantic", "chunk_size": 350, "chunk_overlap": 101},
    ],
)
async def test_retrain_rejects_invalid_settings(
    client: AsyncClient,
    mock_s3: MagicMock,
    job_mock: AsyncMock,
    db_session: AsyncSession,
    body: dict,
) -> None:
    kb = await _kb(db_session)
    response = await client.post(f"/knowledge-bases/{kb.id}/retrain", json=body)
    assert response.status_code == 422
    job_mock.assert_not_called()


async def test_retrain_rejects_while_a_run_is_in_progress(
    client: AsyncClient, mock_s3: MagicMock, job_mock: AsyncMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    first = await client.post(f"/knowledge-bases/{kb.id}/retrain", json=RETRAIN_BODY)
    assert first.status_code == 202

    second = await client.post(f"/knowledge-bases/{kb.id}/retrain", json=RETRAIN_BODY)
    assert second.status_code == 409
    assert "in progress" in second.json()["detail"]


async def test_list_training_runs_newest_first(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    for status in (TrainingStatus.failed, TrainingStatus.failed):
        db_session.add(
            TrainingRun(
                knowledge_base_id=kb.id,
                status=status,
                chunk_size=100,
                chunk_overlap=10,
                embedding_model="m",
                qdrant_collection="kb_x",
            )
        )
    await db_session.commit()

    response = await client.get(f"/knowledge-bases/{kb.id}/training-runs?limit=1")
    assert response.status_code == 200
    assert len(response.json()) == 1

    missing = await client.get(f"/knowledge-bases/{uuid4()}/training-runs")
    assert missing.status_code == 404


async def test_training_run_chunks_and_counts(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    run = TrainingRun(
        knowledge_base_id=kb.id,
        status=TrainingStatus.succeeded,
        embedding_model="m",
        qdrant_collection="kb_x",
    )
    document = make_document(
        knowledge_base_id=kb.id,
        filename="a.pdf",
        content=b"x",
        content_type="application/pdf",
        s3_key="p/a.pdf",
    )
    db_session.add_all([run, document])
    await db_session.flush()
    common = {
        "training_run_id": run.id,
        "knowledge_base_id": kb.id,
        "document_id": document.id,
        "version_id": document.current_version.id,
    }
    parent = Chunk(
        level=ChunkLevel.parent,
        page=1,
        page_end=2,
        section="1 Intro",
        chunk_index=0,
        char_start=0,
        char_end=20,
        text="parent text spanning",
        char_count=20,
        token_count=4,
        **common,
    )
    db_session.add(parent)
    await db_session.flush()
    db_session.add(
        Chunk(
            level=ChunkLevel.child,
            parent_id=parent.id,
            page=1,
            page_end=1,
            section="1 Intro",
            chunk_index=0,
            char_start=0,
            char_end=11,
            text="parent text",
            char_count=11,
            token_count=2,
            **common,
        )
    )
    await db_session.commit()

    parents = await client.get(f"/training-runs/{run.id}/chunks?level=parent")
    assert parents.status_code == 200
    assert [c["page_end"] for c in parents.json()] == [2]
    assert parents.json()[0]["section"] == "1 Intro"

    counts = await client.get(f"/training-runs/{run.id}/chunk-counts")
    assert counts.json() == {"parent": 1, "child": 1}

    for path in ("chunks", "chunk-counts"):
        missing = await client.get(f"/training-runs/{uuid4()}/{path}")
        assert missing.status_code == 404
