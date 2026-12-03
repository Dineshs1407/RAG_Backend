from unittest.mock import MagicMock
from uuid import uuid4

from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeBase


async def test_list_knowledge_bases_empty(client: AsyncClient, mock_s3: MagicMock) -> None:
    response = await client.get("/knowledge-bases")
    assert response.status_code == 200
    assert response.json() == []


async def test_create_knowledge_base_success(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    response = await client.post(
        "/knowledge-bases", json={"name": "  Product docs  ", "description": "Specs"}
    )

    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "Product docs"
    assert body["s3_prefix"] == f"{body['id']}/"
    assert body["tab_color"] == "#b45309"
    mock_s3.put_object.assert_called_once()


async def test_create_knowledge_base_rotates_tab_colors(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    for index in range(2):
        await client.post("/knowledge-bases", json={"name": f"KB {index}", "description": "d"})

    response = await client.get("/knowledge-bases")
    colors = {item["tab_color"] for item in response.json()}
    assert colors == {"#b45309", "#0f766e"}


async def test_create_knowledge_base_rejects_blank_fields(
    client: AsyncClient, mock_s3: MagicMock
) -> None:
    response = await client.post("/knowledge-bases", json={"name": "   ", "description": "x"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Name and description are required"


async def test_create_knowledge_base_reports_s3_failure(
    client: AsyncClient, mock_s3: MagicMock
) -> None:
    mock_s3.put_object.side_effect = RuntimeError("bucket offline")

    response = await client.post("/knowledge-bases", json={"name": "A", "description": "B"})

    assert response.status_code == 502
    assert "bucket offline" in response.json()["detail"]


async def test_get_knowledge_base_found_and_missing(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = KnowledgeBase(name="Found", description="d", s3_prefix="x/")
    db_session.add(kb)
    await db_session.commit()

    found = await client.get(f"/knowledge-bases/{kb.id}")
    assert found.status_code == 200
    assert found.json()["name"] == "Found"

    missing = await client.get(f"/knowledge-bases/{uuid4()}")
    assert missing.status_code == 404


async def test_delete_knowledge_base(
    client: AsyncClient,
    mock_s3: MagicMock,
    mock_qdrant: MagicMock,
    db_session: AsyncSession,
    monkeypatch,
) -> None:
    from app.db.models import ChatThread, Document, DocumentStatus, TrainingRun
    from app.services import qdrant_store, s3

    delete_prefix = MagicMock()
    delete_collection = MagicMock()
    monkeypatch.setattr(s3, "delete_prefix", delete_prefix)
    monkeypatch.setattr(qdrant_store, "delete_collection", delete_collection)

    kb = KnowledgeBase(name="Gone", description="d", s3_prefix="gone-prefix/")
    db_session.add(kb)
    await db_session.flush()
    db_session.add(
        Document(
            knowledge_base_id=kb.id,
            filename="a.txt",
            content_type="text/plain",
            size_bytes=1,
            s3_key="gone-prefix/a.txt",
            status=DocumentStatus.uploaded,
        )
    )
    db_session.add(
        TrainingRun(
            knowledge_base_id=kb.id,
            chunk_size=100,
            chunk_overlap=10,
            embedding_model="m",
            qdrant_collection="kb_gone",
        )
    )
    db_session.add(ChatThread(knowledge_base_id=kb.id, title="Chat"))
    await db_session.commit()
    kb_id = kb.id

    response = await client.delete(f"/knowledge-bases/{kb_id}")
    assert response.status_code == 204
    assert await db_session.get(KnowledgeBase, kb_id) is None
    delete_prefix.assert_called_once_with("gone-prefix/")
    delete_collection.assert_called_once_with(qdrant_store.collection_name_for(kb_id))

    missing = await client.delete(f"/knowledge-bases/{uuid4()}")
    assert missing.status_code == 404
