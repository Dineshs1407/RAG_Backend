from unittest.mock import MagicMock
from uuid import uuid4

from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, KnowledgeBase


async def _kb(session: AsyncSession) -> KnowledgeBase:
    kb = KnowledgeBase(name="KB", description="d", s3_prefix="p/")
    session.add(kb)
    await session.commit()
    await session.refresh(kb)
    return kb


async def test_list_documents_unknown_kb_is_404(client: AsyncClient, mock_s3: MagicMock) -> None:
    response = await client.get(f"/knowledge-bases/{uuid4()}/documents")
    assert response.status_code == 404


async def test_list_documents_returns_uploaded_files(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    db_session.add(
        Document(
            knowledge_base_id=kb.id,
            filename="a.txt",
            content_type="text/plain",
            size_bytes=3,
            s3_key="k/a.txt",
        )
    )
    await db_session.commit()

    response = await client.get(f"/knowledge-bases/{kb.id}/documents")
    assert response.status_code == 200
    assert response.json()[0]["filename"] == "a.txt"


async def test_upload_document_success(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)

    response = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "notes.txt"
    assert body["size_bytes"] == 5
    assert body["status"] == "uploaded"
    mock_s3.put_object.assert_called_once()


async def test_upload_document_unknown_kb_is_404(client: AsyncClient, mock_s3: MagicMock) -> None:
    response = await client.post(
        f"/knowledge-bases/{uuid4()}/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 404


async def test_upload_document_rejects_unsupported_type(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    response = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("image.png", b"\x89PNG", "image/png")},
    )
    assert response.status_code == 400
    assert "Allowed file types" in response.json()["detail"]


async def test_upload_document_rejects_empty_file(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    response = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Empty file"


async def test_upload_document_reports_s3_failure(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    mock_s3.put_object.side_effect = RuntimeError("s3 timeout")

    response = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 502
    assert "s3 timeout" in response.json()["detail"]
