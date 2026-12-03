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
