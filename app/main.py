import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import BACKEND_ROOT, get_settings
from app.db.session import engine
from app.routers import chats, documents, knowledge_bases, training
from app.services import s3
from app.services.training import fail_interrupted_runs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_migrations() -> None:
    """Apply Alembic migrations (same as `uv run alembic upgrade head`)."""
    from alembic import command
    from alembic.config import Config

    config = Config(str(BACKEND_ROOT / "alembic.ini"))
    config.attributes["configure_logger"] = False
    command.upgrade(config, "head")


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    if settings.auto_migrate:
        # env.py runs its own event loop, so it needs a separate thread.
        await asyncio.to_thread(run_migrations)

    interrupted = await fail_interrupted_runs()
    if interrupted:
        logger.warning("Marked %d interrupted training run(s) as failed", interrupted)

    try:
        s3.ensure_bucket()
        logger.info("S3 bucket ready: %s", settings.s3_bucket)
    except Exception:
        logger.exception("Failed to ensure S3 bucket on startup")

    yield
    await engine.dispose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Knowledge Chat API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(knowledge_bases.router)
    app.include_router(documents.router)
    app.include_router(training.router)
    app.include_router(chats.router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
