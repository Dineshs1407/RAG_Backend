import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.core.config import get_settings
from app.db.base import Base
from app.db.session import engine
from app.routers import chats, documents, knowledge_bases, training
from app.services import s3

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text("ALTER TYPE chunking_method ADD VALUE IF NOT EXISTS 'recursive'"))

    # create_all does not add values to an enum that already exists.
    try:
        async with engine.connect() as conn:
            conn = await conn.execution_options(isolation_level="AUTOCOMMIT")
            await conn.execute(
                text(
                    """
                    DO $$
                    BEGIN
                        IF EXISTS (SELECT 1 FROM pg_type WHERE typname = 'chunking_method')
                           AND NOT EXISTS (
                                SELECT 1
                                FROM pg_enum AS enum_value
                                JOIN pg_type AS enum_type ON enum_value.enumtypid = enum_type.oid
                                WHERE enum_type.typname = 'chunking_method'
                                  AND enum_value.enumlabel = 'semantic'
                           ) THEN
                            ALTER TYPE chunking_method ADD VALUE 'semantic';
                        END IF;
                    END
                    $$;
                    """
                )
            )
    except Exception:  # noqa: BLE001
        logger.exception("Could not add semantic to the chunking_method enum")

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
