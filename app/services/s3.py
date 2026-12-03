from functools import lru_cache
from uuid import UUID

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from app.core.config import get_settings


@lru_cache
def get_s3_client():
    settings = get_settings()
    return boto3.client(
        "s3",
        endpoint_url=settings.aws_endpoint_url_s3,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        region_name=settings.aws_region,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def ensure_bucket() -> None:
    settings = get_settings()
    client = get_s3_client()
    try:
        client.head_bucket(Bucket=settings.s3_bucket)
    except ClientError:
        client.create_bucket(Bucket=settings.s3_bucket)


def create_knowledge_base_prefix(knowledge_base_id: UUID) -> str:
    settings = get_settings()
    prefix = f"{knowledge_base_id}/"
    key = f"{prefix}.keep"
    get_s3_client().put_object(
        Bucket=settings.s3_bucket,
        Key=key,
        Body=b"",
        ContentType="application/octet-stream",
    )
    return prefix


def upload_document(
    *,
    knowledge_base_id: UUID,
    document_id: UUID,
    filename: str,
    content: bytes,
    content_type: str,
) -> str:
    settings = get_settings()
    safe_name = filename.replace("/", "_").replace("\\", "_")
    key = f"{knowledge_base_id}/{document_id}/{safe_name}"
    get_s3_client().put_object(
        Bucket=settings.s3_bucket,
        Key=key,
        Body=content,
        ContentType=content_type or "application/octet-stream",
    )
    return key


def download_object(s3_key: str) -> bytes:
    settings = get_settings()
    response = get_s3_client().get_object(Bucket=settings.s3_bucket, Key=s3_key)
    return response["Body"].read()


def delete_prefix(prefix: str) -> None:
    """Delete all objects under an S3 prefix (best-effort)."""
    if not prefix:
        return
    settings = get_settings()
    client = get_s3_client()
    continuation: str | None = None
    while True:
        kwargs: dict = {"Bucket": settings.s3_bucket, "Prefix": prefix}
        if continuation:
            kwargs["ContinuationToken"] = continuation
        response = client.list_objects_v2(**kwargs)
        objects = [{"Key": item["Key"]} for item in response.get("Contents") or []]
        if objects:
            client.delete_objects(
                Bucket=settings.s3_bucket,
                Delete={"Objects": objects, "Quiet": True},
            )
        if not response.get("IsTruncated"):
            break
        continuation = response.get("NextContinuationToken")
