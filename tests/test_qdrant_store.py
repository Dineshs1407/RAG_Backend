from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from app.services import qdrant_store


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr(qdrant_store, "get_qdrant_client", lambda: client)
    return client


def test_get_qdrant_client_is_constructed_with_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    created = MagicMock()
    monkeypatch.setattr(qdrant_store, "QdrantClient", created)
    qdrant_store.get_qdrant_client.cache_clear()

    qdrant_store.get_qdrant_client()

    assert created.call_args.kwargs["url"] == "http://localhost:6333"
    qdrant_store.get_qdrant_client.cache_clear()


def test_collection_name_strips_dashes() -> None:
    kb_id = uuid4()
    assert qdrant_store.collection_name_for(kb_id) == f"kb_{kb_id.hex}"


def test_recreate_collection_deletes_existing_first(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = True
    qdrant_store.recreate_collection("kb_x", 1024)

    fake_client.delete_collection.assert_called_once_with("kb_x")
    fake_client.create_collection.assert_called_once()


def test_recreate_collection_creates_when_missing(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = False
    qdrant_store.recreate_collection("kb_x", 1024)

    fake_client.delete_collection.assert_not_called()
    fake_client.create_collection.assert_called_once()


def test_upsert_chunks_noop_on_empty(fake_client: MagicMock) -> None:
    qdrant_store.upsert_chunks(collection_name="kb_x", vectors=[], payloads=[])
    fake_client.upsert.assert_not_called()


def test_upsert_chunks_sends_points(fake_client: MagicMock) -> None:
    qdrant_store.upsert_chunks(
        collection_name="kb_x",
        vectors=[[0.1, 0.2]],
        payloads=[{"text": "hello"}],
    )
    kwargs = fake_client.upsert.call_args.kwargs
    assert kwargs["collection_name"] == "kb_x"
    assert kwargs["points"][0].payload == {"text": "hello"}


def test_search_returns_empty_when_collection_missing(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = False
    assert qdrant_store.search(collection_name="kb_x", query_vector=[0.1], top_k=3) == []


def test_search_returns_points(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = True
    fake_client.query_points.return_value = SimpleNamespace(points=["p1", "p2"])

    result = qdrant_store.search(collection_name="kb_x", query_vector=[0.1], top_k=2)
    assert result == ["p1", "p2"]


def test_scroll_payloads_empty_when_collection_missing(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = False
    assert qdrant_store.scroll_payloads(collection_name="kb_x") == []


def test_scroll_payloads_paginates_and_tags_point_ids(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = True
    fake_client.scroll.side_effect = [
        ([SimpleNamespace(id="a", payload={"text": "one"})], "next"),
        ([SimpleNamespace(id="b", payload=None)], None),
    ]

    payloads = qdrant_store.scroll_payloads(collection_name="kb_x")
    assert payloads == [{"text": "one", "_point_id": "a"}, {"_point_id": "b"}]


def test_scroll_payloads_stops_at_limit(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = True
    fake_client.scroll.return_value = (
        [SimpleNamespace(id="a", payload={}), SimpleNamespace(id="b", payload={})],
        "more",
    )

    payloads = qdrant_store.scroll_payloads(collection_name="kb_x", limit=1)
    assert len(payloads) == 1
