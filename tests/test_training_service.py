from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Document, KnowledgeBase, TrainingRun, TrainingStatus
from app.services import bedrock_embeddings, qdrant_store, s3, training


@pytest.fixture
def session_factory(db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch):
    factory = async_sessionmaker(db_session.bind, expire_on_commit=False)
    monkeypatch.setattr(training, "SessionLocal", factory)
    return factory


@pytest.fixture
def upsert(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    recreate = MagicMock()
    upsert_mock = MagicMock()
    monkeypatch.setattr(qdrant_store, "recreate_collection", recreate)
    monkeypatch.setattr(qdrant_store, "upsert_chunks", upsert_mock)
    monkeypatch.setattr(
        bedrock_embeddings, "embed_texts", lambda texts: [[0.1, 0.2] for _ in texts]
    )
    return upsert_mock


async def _seed(session: AsyncSession, filenames: list[str]) -> tuple[KnowledgeBase, TrainingRun]:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    session.add(kb)
    await session.flush()

    run = TrainingRun(
        knowledge_base_id=kb.id,
        chunk_size=50,
        chunk_overlap=5,
        embedding_model="model",
        qdrant_collection=qdrant_store.collection_name_for(kb.id),
    )
    session.add(run)
    for filename in filenames:
        session.add(
            Document(
                knowledge_base_id=kb.id,
                filename=filename,
                content_type="text/plain",
                size_bytes=1,
                s3_key=f"{kb.id}/{filename}",
            )
        )
    await session.commit()
    return kb, run


async def test_training_succeeds_and_indexes_chunks(
    db_session: AsyncSession,
    session_factory,
    upsert: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(s3, "download_object", lambda key: b"Some real document text here")
    _, run = await _seed(db_session, ["a.txt"])

    await training.run_training_job(run.id)

    await db_session.refresh(run)
    assert run.status == TrainingStatus.succeeded
    assert run.chunk_count >= 1
    assert run.doc_count == 1
    assert run.error is None
    upsert.assert_called_once()


async def test_training_fails_without_documents(
    db_session: AsyncSession, session_factory, upsert: MagicMock
) -> None:
    _, run = await _seed(db_session, [])

    await training.run_training_job(run.id)

    await db_session.refresh(run)
    assert run.status == TrainingStatus.failed
    assert "No documents uploaded" in run.error


async def test_training_marks_empty_document_failed_and_fails_run(
    db_session: AsyncSession,
    session_factory,
    upsert: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(s3, "download_object", lambda key: b"   ")
    _, run = await _seed(db_session, ["blank.txt"])

    await training.run_training_job(run.id)

    await db_session.refresh(run)
    assert run.status == TrainingStatus.failed
    assert "No chunks were produced" in run.error


async def test_training_continues_past_bad_document(
    db_session: AsyncSession,
    session_factory,
    upsert: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _download(key: str) -> bytes:
        if key.endswith("blank.txt"):
            return b"  "
        if key.endswith("broken.txt"):
            raise RuntimeError("s3 unavailable")
        return b"Good content"

    monkeypatch.setattr(s3, "download_object", _download)
    _, run = await _seed(db_session, ["blank.txt", "broken.txt", "good.txt"])

    await training.run_training_job(run.id)

    await db_session.refresh(run)
    assert run.status == TrainingStatus.succeeded
    assert run.doc_count == 3
    assert run.error is None
    upsert.assert_called_once()


async def test_training_run_not_found_is_noop(session_factory, upsert: MagicMock) -> None:
    await training.run_training_job(uuid4())
    upsert.assert_not_called()
