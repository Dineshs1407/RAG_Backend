from unittest.mock import AsyncMock, MagicMock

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


@pytest.fixture
def startup_mocks(db_session, monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    monkeypatch.setattr(main_module, "engine", db_session.bind)
    mocks = {
        "run_migrations": MagicMock(),
        "fail_interrupted_runs": AsyncMock(return_value=0),
        "ensure_bucket": MagicMock(),
    }
    monkeypatch.setattr(main_module, "run_migrations", mocks["run_migrations"])
    monkeypatch.setattr(main_module, "fail_interrupted_runs", mocks["fail_interrupted_runs"])
    monkeypatch.setattr(main_module.s3, "ensure_bucket", mocks["ensure_bucket"])
    return mocks


async def test_lifespan_migrates_closes_stale_runs_and_ensures_bucket(
    startup_mocks: dict[str, MagicMock],
) -> None:
    async with lifespan(app):
        pass

    startup_mocks["run_migrations"].assert_called_once()
    startup_mocks["fail_interrupted_runs"].assert_awaited_once()
    startup_mocks["ensure_bucket"].assert_called_once()


async def test_lifespan_skips_migrations_when_disabled(
    startup_mocks: dict[str, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTO_MIGRATE", "false")
    main_module.get_settings.cache_clear()

    async with lifespan(app):
        pass

    startup_mocks["run_migrations"].assert_not_called()


async def test_lifespan_survives_bucket_failure(startup_mocks: dict[str, MagicMock]) -> None:
    startup_mocks["ensure_bucket"].side_effect = RuntimeError("s3 down")
    startup_mocks["fail_interrupted_runs"].return_value = 2

    async with lifespan(app):
        pass


def test_run_starts_uvicorn(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn

    fake_run = MagicMock()
    monkeypatch.setattr(uvicorn, "run", fake_run)

    main_module.run()

    fake_run.assert_called_once()
    assert fake_run.call_args.args == ("app.main:app",)
