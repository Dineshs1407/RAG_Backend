from unittest.mock import MagicMock
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import (
    Chunk,
    ChunkingMethod,
    ChunkLevel,
    Document,
    DocumentStatus,
    KnowledgeBase,
    TrainingRun,
    TrainingStatus,
)
from app.services import bedrock_embeddings, qdrant_store, s3, training
from tests.conftest import make_document


@pytest.fixture
def session_factory(db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch):
    factory = async_sessionmaker(db_session.bind, expire_on_commit=False)
    monkeypatch.setattr(training, "SessionLocal", factory)
    monkeypatch.setattr(training, "OLD_INDEX_GRACE_SECONDS", 0)
    return factory


@pytest.fixture
def qdrant(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    mocks = {
        "create_collection": MagicMock(),
        "ensure_collection": MagicMock(),
        "upsert_points": MagicMock(),
        "point_alias_to": MagicMock(return_value=None),
        "alias_target": MagicMock(return_value="kb_live"),
        "delete_collection": MagicMock(),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(qdrant_store, name, mock)
    monkeypatch.setattr(
        bedrock_embeddings, "embed_texts", lambda texts: [[0.1, 0.2] for _ in texts]
    )
    return mocks


async def _seed(
    session: AsyncSession,
    filenames: list[str],
    *,
    method: ChunkingMethod = ChunkingMethod.fixed,
    config: dict | None = None,
) -> tuple[KnowledgeBase, TrainingRun]:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    session.add(kb)
    await session.flush()

    run_id = uuid4()
    sized = method != ChunkingMethod.hierarchical
    run = TrainingRun(
        id=run_id,
        knowledge_base_id=kb.id,
        chunking_method=method,
        chunk_size=50 if sized else None,
        chunk_overlap=5 if sized else None,
        chunking_config=config,
        embedding_model="model",
        qdrant_collection=qdrant_store.run_collection_name(kb.id, run_id),
    )
    session.add(run)
    for filename in filenames:
        session.add(
            make_document(
                knowledge_base_id=kb.id,
                filename=filename,
                content=b"x",
                s3_key=f"{kb.id}/{filename}",
            )
        )
    await session.commit()
    return kb, run


async def _chunks(session: AsyncSession, run: TrainingRun) -> list[Chunk]:
    rows = await session.execute(select(Chunk).where(Chunk.training_run_id == run.id))
    return list(rows.scalars())


async def test_training_succeeds_and_activates_the_new_index(
    db_session: AsyncSession,
    session_factory,
    qdrant: dict[str, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(s3, "download_object", lambda key: b"Some real document text here")
    kb, run = await _seed(db_session, ["a.txt"])

    await training.run_training_job(run.id)

    await db_session.refresh(run)
    await db_session.refresh(kb)
    assert run.status == TrainingStatus.succeeded
    assert run.chunk_count >= 1
    assert run.doc_count == 1
    assert run.error is None
    assert kb.active_training_run_id == run.id
    qdrant["create_collection"].assert_called_once()
    qdrant["point_alias_to"].assert_called_once_with(
        qdrant_store.collection_name_for(kb.id), run.qdrant_collection
    )

    # Text lives in Postgres; Qdrant gets ids and a small payload only.
    chunks = await _chunks(db_session, run)
    assert {chunk.level for chunk in chunks} == {ChunkLevel.leaf}
    upsert = qdrant["upsert_points"].call_args.kwargs
    assert upsert["ids"] == [str(chunk.id) for chunk in sorted(chunks, key=lambda c: c.chunk_index)]
    assert all("text" not in payload for payload in upsert["payloads"])
    assert all(payload.get("version_id") for payload in upsert["payloads"])
    assert all(chunk.version_id is not None for chunk in chunks)


async def test_hierarchical_training_stores_parents_and_embeds_children(
    db_session: AsyncSession,
    session_factory,
    qdrant: dict[str, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Text files go through Docling as markdown, where a heading line needs a
    # blank line after it (a single line break joins it to the paragraph).
    text = ("1 Overview\n\n" + "Customers may return items. " * 120).encode()
    monkeypatch.setattr(s3, "download_object", lambda key: text)
    config = {"parent_tokens": 400, "child_tokens": 100, "child_overlap_tokens": 20}
    _, run = await _seed(db_session, ["a.txt"], method=ChunkingMethod.hierarchical, config=config)

    await training.run_training_job(run.id)

    await db_session.refresh(run)
    assert run.status == TrainingStatus.succeeded
    chunks = await _chunks(db_session, run)
    parents = [chunk for chunk in chunks if chunk.level == ChunkLevel.parent]
    children = [chunk for chunk in chunks if chunk.level == ChunkLevel.child]
    assert run.parent_count == len(parents) > 1
    assert run.chunk_count == len(children)
    assert {child.parent_id for child in children} == {parent.id for parent in parents}
    assert all(parent.section == "1 Overview" for parent in parents)
    # Only children are embedded and searched.
    assert set(qdrant["upsert_points"].call_args.kwargs["ids"]) == {str(c.id) for c in children}


async def test_semantic_training_stores_leaf_chunks(
    db_session: AsyncSession,
    session_factory,
    qdrant: dict[str, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = b"Returns are free. Refunds take five days. Shipping is quick. Support is open daily."
    monkeypatch.setattr(s3, "download_object", lambda key: text)
    # The MiniLM model only finds topic breaks; flat vectors mean "no break".
    monkeypatch.setattr(
        "app.services.semantic.embed_texts", lambda texts: np.zeros((len(texts), 3))
    )
    _, run = await _seed(db_session, ["a.txt"], method=ChunkingMethod.semantic)

    await training.run_training_job(run.id)

    await db_session.refresh(run)
    assert run.status == TrainingStatus.succeeded
    chunks = await _chunks(db_session, run)
    assert chunks
    assert {chunk.level for chunk in chunks} == {ChunkLevel.leaf}
    assert run.chunk_count == len(chunks)
    assert all(chunk.token_count and chunk.token_count > 0 for chunk in chunks)
    assert set(qdrant["upsert_points"].call_args.kwargs["ids"]) == {str(c.id) for c in chunks}


async def test_training_fails_without_documents(
    db_session: AsyncSession, session_factory, qdrant: dict[str, MagicMock]
) -> None:
    _, run = await _seed(db_session, [])

    await training.run_training_job(run.id)

    await db_session.refresh(run)
    assert run.status == TrainingStatus.failed
    assert "No documents uploaded" in run.error
    qdrant["point_alias_to"].assert_not_called()


async def test_training_marks_empty_document_failed_and_fails_run(
    db_session: AsyncSession,
    session_factory,
    qdrant: dict[str, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(s3, "download_object", lambda key: b"   ")
    kb, run = await _seed(db_session, ["blank.txt"])

    await training.run_training_job(run.id)

    await db_session.refresh(run)
    await db_session.refresh(kb)
    assert run.status == TrainingStatus.failed
    assert "No chunks were produced" in run.error
    # The failed run's collection and rows are discarded; nothing was activated.
    qdrant["delete_collection"].assert_called_once_with(run.qdrant_collection)
    assert await _chunks(db_session, run) == []
    assert kb.active_training_run_id is None


async def test_training_continues_past_bad_document(
    db_session: AsyncSession,
    session_factory,
    qdrant: dict[str, MagicMock],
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
    # The run succeeds, and the error lists the documents that were skipped.
    assert "blank.txt" in run.error and "broken.txt" in run.error
    qdrant["upsert_points"].assert_called_once()

    # Training commits in another session that shares this bind; drop the local
    # identity map so status reads come from the database.
    db_session.expire_all()
    statuses = {
        document.filename: document.status
        for document in (await db_session.execute(select(Document))).scalars()
    }
    assert statuses == {
        "blank.txt": DocumentStatus.failed,
        "broken.txt": DocumentStatus.failed,
        "good.txt": DocumentStatus.indexed,
    }


async def test_incremental_training_indexes_only_untrained_docs(
    db_session: AsyncSession,
    session_factory,
    qdrant: dict[str, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(s3, "download_object", lambda key: b"Some text")
    kb, first = await _seed(db_session, ["a.txt"])
    await training.run_training_job(first.id)
    first_chunks = await _chunks(db_session, first)
    assert first_chunks

    db_session.add(
        make_document(knowledge_base_id=kb.id, filename="b.txt", content=b"more text here")
    )
    second_id = uuid4()
    second = TrainingRun(
        id=second_id,
        knowledge_base_id=kb.id,
        chunk_size=50,
        chunk_overlap=5,
        embedding_model="model",
        qdrant_collection=first.qdrant_collection,
    )
    db_session.add(second)
    await db_session.commit()
    qdrant["create_collection"].reset_mock()
    qdrant["ensure_collection"].reset_mock()
    qdrant["point_alias_to"].reset_mock()
    qdrant["delete_collection"].reset_mock()
    qdrant["upsert_points"].reset_mock()

    await training.run_training_job(second.id)

    await db_session.refresh(kb)
    await db_session.refresh(second)
    assert kb.active_training_run_id == second.id
    assert second.status == TrainingStatus.succeeded
    assert second.doc_count == 1
    # Live collection is reused; previous chunks stay searchable.
    qdrant["create_collection"].assert_not_called()
    qdrant["ensure_collection"].assert_called_once()
    qdrant["point_alias_to"].assert_not_called()
    qdrant["delete_collection"].assert_not_called()
    qdrant["upsert_points"].assert_called_once()
    assert await _chunks(db_session, first) == first_chunks
    assert await _chunks(db_session, second)


async def test_training_run_not_found_is_noop(
    session_factory, qdrant: dict[str, MagicMock]
) -> None:
    await training.run_training_job(uuid4())
    qdrant["upsert_points"].assert_not_called()


async def test_fail_interrupted_runs_closes_unfinished_runs(
    db_session: AsyncSession, session_factory, qdrant: dict[str, MagicMock]
) -> None:
    _, run = await _seed(db_session, ["a.txt"])
    run.status = TrainingStatus.running
    await db_session.commit()

    assert await training.fail_interrupted_runs() == 1

    await db_session.refresh(run)
    assert run.status == TrainingStatus.failed
    assert "Interrupted" in run.error
    qdrant["delete_collection"].assert_called_once_with(run.qdrant_collection)
