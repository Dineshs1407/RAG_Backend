from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from botocore.exceptions import ClientError

from app.services import s3


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr(s3, "get_s3_client", lambda: client)
    return client


def test_get_s3_client_builds_boto3_client(monkeypatch: pytest.MonkeyPatch) -> None:
    created = MagicMock()
    monkeypatch.setattr(s3.boto3, "client", created)
    s3.get_s3_client.cache_clear()

    s3.get_s3_client()

    created.assert_called_once()
    assert created.call_args.args == ("s3",)
    assert created.call_args.kwargs["endpoint_url"] == "http://localhost:9000"
    s3.get_s3_client.cache_clear()


def test_ensure_bucket_skips_create_when_bucket_exists(fake_client: MagicMock) -> None:
    s3.ensure_bucket()
    fake_client.head_bucket.assert_called_once()
    fake_client.create_bucket.assert_not_called()


def test_ensure_bucket_creates_missing_bucket(fake_client: MagicMock) -> None:
    fake_client.head_bucket.side_effect = ClientError(
        {"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket"
    )
    s3.ensure_bucket()
    fake_client.create_bucket.assert_called_once()


def test_create_knowledge_base_prefix_writes_placeholder(fake_client: MagicMock) -> None:
    kb_id = uuid4()
    prefix = s3.create_knowledge_base_prefix(kb_id)

    assert prefix == f"{kb_id}/"
    key = fake_client.put_object.call_args.kwargs["Key"]
    assert key == f"{kb_id}/.keep"


def test_upload_document_sanitises_filename(fake_client: MagicMock) -> None:
    kb_id, doc_id = uuid4(), uuid4()
    key = s3.upload_document(
        knowledge_base_id=kb_id,
        document_id=doc_id,
        filename="folder/sub\\report.txt",
        content=b"data",
        content_type="",
    )

    assert key == f"{kb_id}/{doc_id}/folder_sub_report.txt"
    assert fake_client.put_object.call_args.kwargs["ContentType"] == "application/octet-stream"


def test_download_object_returns_bytes(fake_client: MagicMock) -> None:
    fake_client.get_object.return_value = {"Body": MagicMock(read=MagicMock(return_value=b"hi"))}
    assert s3.download_object("some/key") == b"hi"
