from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeBase, TrainingRun, TrainingStatus
from app.services import qdrant_store
from app.services import training as training_service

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


async def test_retrain_queues_background_job(
    client: AsyncClient,
    mock_s3: MagicMock,
    job_mock: AsyncMock,
    db_session: AsyncSession,
) -> None:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    db_session.add(kb)
    await db_session.commit()

    response = await client.post(f"/knowledge-bases/{kb.id}/retrain", json=RETRAIN_BODY)

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "pending"
    assert body["qdrant_collection"] == qdrant_store.collection_name_for(kb.id)
    job_mock.assert_awaited_once()


async def test_retrain_rejects_when_already_succeeded(
    client: AsyncClient,
    mock_s3: MagicMock,
    job_mock: AsyncMock,
    db_session: AsyncSession,
) -> None:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    db_session.add(kb)
    await db_session.flush()
    db_session.add(
        TrainingRun(
            knowledge_base_id=kb.id,
            status=TrainingStatus.succeeded,
            chunk_size=100,
            chunk_overlap=10,
            embedding_model="m",
            qdrant_collection="kb_x",
        )
    )
    await db_session.commit()

    response = await client.post(f"/knowledge-bases/{kb.id}/retrain", json=RETRAIN_BODY)
    assert response.status_code == 409
    job_mock.assert_not_called()


async def test_retrain_allows_recursive_chunking(
    client: AsyncClient,
    mock_s3: MagicMock,
    job_mock: AsyncMock,
    db_session: AsyncSession,
) -> None:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    db_session.add(kb)
    await db_session.commit()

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
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    db_session.add(kb)
    await db_session.commit()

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
