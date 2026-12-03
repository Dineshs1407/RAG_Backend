from unittest.mock import MagicMock

import pytest
from fastapi.middleware.cors import CORSMiddleware
from httpx import ASGITransport, AsyncClient

from app import main as main_module
from app.main import app, create_app, lifespan


async def test_health_endpoint() -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        response = await ac.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_app_registers_cors_and_routers() -> None:
    built = create_app()
    assert any(middleware.cls is CORSMiddleware for middleware in built.user_middleware)
    paths = set(built.openapi()["paths"])
    assert "/knowledge-bases" in paths
    assert "/chats/{thread_id}/messages/stream" in paths


async def test_lifespan_creates_tables_and_bucket(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_module, "engine", db_session.bind)
    ensure_bucket = MagicMock()
    monkeypatch.setattr(main_module.s3, "ensure_bucket", ensure_bucket)

    async with lifespan(app):
        pass

    ensure_bucket.assert_called_once()


async def test_lifespan_survives_bucket_failure(
    db_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_module, "engine", db_session.bind)
    monkeypatch.setattr(
        main_module.s3, "ensure_bucket", MagicMock(side_effect=RuntimeError("s3 down"))
    )

    async with lifespan(app):
        pass


def test_run_starts_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    fake_run = MagicMock()
    monkeypatch.setattr(uvicorn, "run", fake_run)

    main_module.run()

    fake_run.assert_called_once()
    assert fake_run.call_args.args == ("app.main:app",)
