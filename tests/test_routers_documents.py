from unittest.mock import MagicMock
from uuid import uuid4

from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import KnowledgeBase
from app.services.content_hash import sha256_hex
from tests.conftest import make_document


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
    db_session.add(make_document(knowledge_base_id=kb.id, filename="a.txt", content=b"abc"))
    await db_session.commit()

    response = await client.get(f"/knowledge-bases/{kb.id}/documents")
    assert response.status_code == 200
    body = response.json()[0]
    assert body["filename"] == "a.txt"
    assert body["content_hash"] == sha256_hex(b"abc")
    assert body["version_id"]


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
    assert body["content_hash"] == sha256_hex(b"hello")
    assert body["version_id"]
    mock_s3.put_object.assert_called_once()


async def test_upload_document_rejects_duplicate_filename_and_hash(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    first = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert first.status_code == 201

    second = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert second.status_code == 409
    detail = second.json()["detail"]
    assert detail["document_id"] == first.json()["id"]
    assert detail["content_hash"] == sha256_hex(b"hello")
    assert mock_s3.put_object.call_count == 1


async def test_upload_document_accepts_same_hash_different_filename(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    first = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("a.txt", b"same", "text/plain")},
    )
    second = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("b.txt", b"same", "text/plain")},
    )
    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["id"] != second.json()["id"]
    assert first.json()["content_hash"] == second.json()["content_hash"]
    assert mock_s3.put_object.call_count == 2


async def test_upload_document_accepts_same_filename_different_hash(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    first = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("notes.txt", b"one", "text/plain")},
    )
    second = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("notes.txt", b"two", "text/plain")},
    )
    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["id"] != second.json()["id"]
    assert first.json()["content_hash"] != second.json()["content_hash"]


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
    assert response.json()["detail"] == "Allowed file types: PDF, DOC, DOCX, TXT, MD"


async def test_upload_document_accepts_doc(
    client: AsyncClient, mock_s3: MagicMock, db_session: AsyncSession
) -> None:
    kb = await _kb(db_session)
    response = await client.post(
        f"/knowledge-bases/{kb.id}/documents",
        files={"file": ("brief.doc", b"legacy", "application/msword")},
    )
    assert response.status_code == 201
    assert response.json()["filename"] == "brief.doc"
    assert response.json()["status"] == "uploaded"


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
