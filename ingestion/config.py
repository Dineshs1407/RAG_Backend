from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    storage_backend: str = Field(default="local", alias="STORAGE_BACKEND")
    local_storage_dir: Path = Field(default=PROJECT_ROOT / "storage", alias="LOCAL_STORAGE_DIR")

    aws_endpoint_url_s3: str | None = Field(default=None, alias="AWS_ENDPOINT_URL_S3")
    aws_access_key_id: str | None = Field(default=None, alias="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str | None = Field(default=None, alias="AWS_SECRET_ACCESS_KEY")
    aws_region: str = Field(default="us-east-1", alias="AWS_REGION")
    s3_bucket: str = Field(default="archive-kb", alias="S3_BUCKET")

    # Uploads are capped at 10 MB: MAX_UPLOAD_MB may lower it, never raise it.
    max_upload_mb: int = Field(default=10, ge=1, le=10, alias="MAX_UPLOAD_MB")
    max_pages: int = Field(default=0, ge=0, alias="MAX_PAGES")
    txt_lines_per_page: int = Field(default=50, ge=1, alias="TXT_LINES_PER_PAGE")

    soffice_path: str | None = Field(default=None, alias="SOFFICE_PATH")
    soffice_timeout_seconds: int = Field(default=180, alias="SOFFICE_TIMEOUT_SECONDS")

    docling_do_ocr: bool = Field(default=True, alias="DOCLING_DO_OCR")
    docling_images_scale: float = Field(default=2.0, alias="DOCLING_IMAGES_SCALE")
    drop_page_headers_footers: bool = Field(default=True, alias="DROP_PAGE_HEADERS_FOOTERS")

    image_description_model: str | None = Field(default=None, alias="IMAGE_DESCRIPTION_MODEL")
    bedrock_region: str = Field(default="us-east-1", alias="BEDROCK_REGION")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
