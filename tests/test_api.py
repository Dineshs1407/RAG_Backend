import uuid

from fastapi.testclient import TestClient

from ingestion.api import app

KB = str(uuid.uuid4())
client = TestClient(app)


def test_upload_txt_then_read_manifest_and_parsed():
    res = client.post(
        f"/knowledge-bases/{KB}/documents",
        files={"file": ("notes.txt", b"1. A\nfirst\f2. B\nsecond", "text/plain")},
    )
    assert res.status_code == 202
    doc_id = res.json()["document_id"]
    assert res.json()["status"] == "processing"

    # TestClient runs background tasks before returning, so parsing is done.
    manifest = client.get(f"/knowledge-bases/{KB}/documents/{doc_id}").json()
    assert manifest["status"] == "parsed"
    assert manifest["page_count"] == 2

    parsed = client.get(f"/knowledge-bases/{KB}/documents/{doc_id}/parsed").json()
    assert [p["page_no"] for p in parsed["pages"]] == [1, 2]


def test_too_large_is_413():
    big = b"a" * (10 * 1024 * 1024 + 1)
    res = client.post(f"/knowledge-bases/{KB}/documents", files={"file": ("big.txt", big, "text/plain")})
    assert res.status_code == 413


def test_wrong_type_is_400():
    res = client.post(f"/knowledge-bases/{KB}/documents", files={"file": ("x.png", b"\x89PNG", "image/png")})
    assert res.status_code == 400


def test_unknown_document_is_404():
    assert client.get(f"/knowledge-bases/{KB}/documents/{uuid.uuid4()}").status_code == 404
