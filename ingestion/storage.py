"""Where artifacts are saved. Same keys for local disk and S3, so switching
STORAGE_BACKEND from "local" to "s3" changes nothing else.

Key layout for one document:
    {kb_id}/{doc_id}/original/<filename>
    {kb_id}/{doc_id}/normalized.pdf
    {kb_id}/{doc_id}/parsed.json
    {kb_id}/{doc_id}/document.md          (links images/... relative to itself)
    {kb_id}/{doc_id}/manifest.json
    {kb_id}/{doc_id}/text/page_001.txt
    {kb_id}/{doc_id}/tables/table_01_p2.md (+ .csv)
    {kb_id}/{doc_id}/images/image_01_p4.png (+ .txt)
"""

from functools import lru_cache
from pathlib import Path
from typing import Protocol

from ingestion.config import get_settings


class Storage(Protocol):
    def put(self, key: str, data: bytes, content_type: str) -> str: ...
    def get(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...


class LocalStorage:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):  # block "../" tricks in keys
            raise ValueError(f"Invalid storage key: {key}")
        return path

    def put(self, key: str, data: bytes, content_type: str) -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()


class S3Storage:
    def __init__(self) -> None:
        import boto3
        from botocore.client import Config

        settings = get_settings()
        self.bucket = settings.s3_bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.aws_endpoint_url_s3 or None,
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_region,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )

    def put(self, key: str, data: bytes, content_type: str) -> str:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        return key

    def get(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False


@lru_cache
def get_storage() -> Storage:
    settings = get_settings()
    if settings.storage_backend == "s3":
        return S3Storage()
    return LocalStorage(settings.local_storage_dir)


def safe_filename(filename: str) -> str:
    name = Path(filename.replace("\\", "/")).name
    return name.strip() or "upload"


class DocumentKeys:
    """All storage keys for one document, built in one place."""

    def __init__(self, knowledge_base_id: str, document_id: str) -> None:
        self.prefix = f"{knowledge_base_id}/{document_id}"

    def original(self, filename: str) -> str:
        return f"{self.prefix}/original/{safe_filename(filename)}"

    @property
    def normalized(self) -> str:
        return f"{self.prefix}/normalized.pdf"

    @property
    def parsed(self) -> str:
        return f"{self.prefix}/parsed.json"

    @property
    def markdown(self) -> str:
        return f"{self.prefix}/document.md"

    def relative(self, key: str) -> str:
        """Key as seen from document.md, e.g. "images/image_01_p4.png"."""
        return key.removeprefix(self.prefix + "/")

    @property
    def manifest(self) -> str:
        return f"{self.prefix}/manifest.json"

    def page_text(self, page_no: int) -> str:
        return f"{self.prefix}/text/page_{page_no:03d}.txt"

    def table(self, table_no: int, page: int, ext: str) -> str:
        return f"{self.prefix}/tables/table_{table_no:02d}_p{page}.{ext}"

    def image(self, image_no: int, page: int, ext: str) -> str:
        return f"{self.prefix}/images/image_{image_no:02d}_p{page}.{ext}"
