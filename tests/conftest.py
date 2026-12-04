# Imports below must run after the environment setup at the top, hence E402 is ignored here.
# ruff: noqa: E402
import os
from collections.abc import AsyncGenerator
from unittest.mock import MagicMock

# The tests DROP every table after each test, so they must only ever run against a
# dedicated test database. TEST_DATABASE_URL is required; there is no fallback to the
# app's DATABASE_URL (which may point at a real database in your shell or .env).
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "")
if "test" not in TEST_DATABASE_URL.rsplit("/", 1)[-1]:
    raise RuntimeError(
        "Set TEST_DATABASE_URL to a dedicated test database whose name contains 'test', "
        "e.g. postgresql+asyncpg://postgres:postgres@localhost:5432/test_rag"
    )

# Point the app at the test database before importing any app modules
# (session.py creates its engine on import). Forced, not setdefault, so a real
# DATABASE_URL in the environment can never leak into the tests.
os.environ["DATABASE_URL"] = TEST_DATABASE_URL
os.environ.setdefault("AWS_ENDPOINT_URL_S3", "http://localhost:9000")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "test-access-key")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "test-secret-key")
os.environ.setdefault("AWS_REGION", "us-east-1")
os.environ.setdefault("S3_BUCKET", "test-bucket")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
os.environ.setdefault("QDRANT_API_KEY", "test-qdrant-key")
os.environ.setdefault("BEDROCK_API_KEY", "test-bedrock-key")

from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.db.base import Base
from app.db.models import Document, DocumentVersion
from app.db.session import get_db
from app.main import app
from app.services.content_hash import sha256_hex


def make_document(
    *,
    knowledge_base_id,
    filename: str,
    content: bytes = b"x",
    content_type: str = "text/plain",
    s3_key: str | None = None,
    content_hash: str | None = None,
) -> Document:
    """Build a Document with its current DocumentVersion (not yet flushed).

    ``current_version`` uses post_update so the circular FK is written after
    both rows exist.
    """
    document_id = uuid4()
    version_id = uuid4()
    document = Document(
        id=document_id,
        knowledge_base_id=knowledge_base_id,
        filename=filename,
        content_type=content_type,
        size_bytes=len(content),
        s3_key=s3_key or f"{knowledge_base_id}/{document_id}/{filename}",
    )
    version = DocumentVersion(
        id=version_id,
        document_id=document_id,
        content_hash=content_hash or sha256_hex(content),
        filename=filename,
    )
    document.versions.append(version)
    document.current_version = version
    return document


@pytest.fixture(autouse=True)
def _clear_caches() -> None:
    get_settings.cache_clear()


@pytest.fixture
def mock_s3(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr("app.services.s3.get_s3_client", lambda: client)
    return client


@pytest.fixture
def mock_qdrant(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr("app.services.qdrant_store.get_qdrant_client", lambda: client)
    return client


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession]:
    engine = create_async_engine(TEST_DATABASE_URL, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text("ALTER TYPE chunking_method ADD VALUE IF NOT EXISTS 'recursive'"))

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest.fixture
async def client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient]:
    async def _override_get_db() -> AsyncGenerator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    app.dependency_overrides.clear()
