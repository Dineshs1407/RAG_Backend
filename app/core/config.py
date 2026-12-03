import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = BACKEND_ROOT / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(alias="DATABASE_URL")
    aws_endpoint_url_s3: str = Field(alias="AWS_ENDPOINT_URL_S3")
    aws_access_key_id: str = Field(alias="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str = Field(alias="AWS_SECRET_ACCESS_KEY")
    aws_region: str = Field(default="us-east-1", alias="AWS_REGION")
    s3_bucket: str = Field(default="archive-kb", alias="S3_BUCKET")
    qdrant_url: str = Field(alias="QDRANT_URL")
    qdrant_api_key: str = Field(alias="QDRANT_API_KEY")
    bedrock_api_key: str = Field(default="", alias="BEDROCK_API_KEY")
    bedrock_region: str = Field(default="us-east-1", alias="BEDROCK_REGION")
    bedrock_embedding_model: str = Field(
        default="amazon.titan-embed-text-v2:0",
        alias="BEDROCK_EMBEDDING_MODEL",
    )
    bedrock_chat_model: str = Field(
        default="global.amazon.ergo-1.0",
        alias="BEDROCK_CHAT_MODEL",
    )
    cors_origins: str = Field(
        default="http://127.0.0.1:5173,http://localhost:5173",
        alias="CORS_ORIGINS",
    )
    rag_top_k: int = Field(default=5, alias="RAG_TOP_K")
    embedding_dimensions: int = Field(default=1024, alias="EMBEDDING_DIMENSIONS")
    # Apply database migrations on startup. Set false where migrations run as a
    # separate deploy step (`uv run alembic upgrade head`).
    auto_migrate: bool = Field(default=True, alias="AUTO_MIGRATE")

    @model_validator(mode="after")
    def resolve_bedrock_api_key(self) -> "Settings":
        if not self.bedrock_api_key:
            self.bedrock_api_key = os.getenv("AWS_BEARER_TOKEN_BEDROCK", "")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
