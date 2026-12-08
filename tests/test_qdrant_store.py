from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from httpx import Headers
from qdrant_client.http.exceptions import UnexpectedResponse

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


def _collections(fake_client: MagicMock, *names: str) -> None:
    fake_client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name=name) for name in names]
    )


def _aliases(fake_client: MagicMock, **aliases: str) -> None:
    fake_client.get_aliases.return_value = SimpleNamespace(
        aliases=[
            SimpleNamespace(alias_name=alias, collection_name=target)
            for alias, target in aliases.items()
        ]
    )


def _qdrant_error(status_code: int) -> UnexpectedResponse:
    return UnexpectedResponse(
        status_code=status_code, reason_phrase="error", content=b"", headers=Headers()
    )


def test_run_collection_name_is_under_the_kb_prefix() -> None:
    kb_id, run_id = uuid4(), uuid4()
    name = qdrant_store.run_collection_name(kb_id, run_id)
    assert name == f"kb_{kb_id.hex}_run_{run_id.hex}"


def test_create_collection_replaces_existing(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = True
    qdrant_store.create_collection("kb_x_run_1", 1024)

    fake_client.delete_collection.assert_called_once_with("kb_x_run_1")
    assert fake_client.create_collection.call_args.kwargs["collection_name"] == "kb_x_run_1"


def test_ensure_collection_recreates_when_vector_size_differs(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = True
    fake_client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=10247)))
    )

    qdrant_store.ensure_collection("kb_x_run_1", 1024)

    fake_client.delete_collection.assert_called_once_with("kb_x_run_1")
    vectors = fake_client.create_collection.call_args.kwargs["vectors_config"]
    assert vectors.size == 1024


def test_ensure_collection_keeps_a_matching_collection(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = True
    fake_client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=1024)))
    )

    qdrant_store.ensure_collection("kb_x_run_1", 1024)

    fake_client.delete_collection.assert_not_called()
    fake_client.create_collection.assert_not_called()


def test_create_collection_creates_when_missing(fake_client: MagicMock) -> None:
    fake_client.collection_exists.return_value = False
    qdrant_store.create_collection("kb_x_run_1", 1024)

    fake_client.delete_collection.assert_not_called()
    fake_client.create_collection.assert_called_once()


def test_delete_collection_ignores_missing_and_aliases(fake_client: MagicMock) -> None:
    _collections(fake_client, "kb_x_run_1")
    qdrant_store.delete_collection("kb_x")  # an alias name, not a collection
    fake_client.delete_collection.assert_not_called()

    qdrant_store.delete_collection("kb_x_run_1")
    fake_client.delete_collection.assert_called_once_with("kb_x_run_1")


def test_point_alias_to_swaps_atomically_and_returns_previous(fake_client: MagicMock) -> None:
    _aliases(fake_client, kb_x="kb_x_run_old")
    _collections(fake_client, "kb_x_run_old", "kb_x_run_new")

    previous = qdrant_store.point_alias_to("kb_x", "kb_x_run_new")

    assert previous == "kb_x_run_old"
    operations = fake_client.update_collection_aliases.call_args.kwargs["change_aliases_operations"]
    assert len(operations) == 2  # delete + create in one request
    assert operations[1].create_alias.collection_name == "kb_x_run_new"
    fake_client.delete_collection.assert_not_called()


def test_point_alias_to_replaces_legacy_collection_with_alias_name(
    fake_client: MagicMock,
) -> None:
    _aliases(fake_client)
    _collections(fake_client, "kb_x", "kb_x_run_new")

    previous = qdrant_store.point_alias_to("kb_x", "kb_x_run_new")

    assert previous is None
    fake_client.delete_collection.assert_called_once_with("kb_x")
    operations = fake_client.update_collection_aliases.call_args.kwargs["change_aliases_operations"]
    assert len(operations) == 1


def test_upsert_points_batches(fake_client: MagicMock) -> None:
    count = qdrant_store.UPSERT_BATCH_SIZE + 1
    qdrant_store.upsert_points(
        collection_name="kb_x_run_1",
        ids=[str(uuid4()) for _ in range(count)],
        vectors=[[0.1, 0.2]] * count,
        payloads=[{"level": "leaf"}] * count,
    )
    assert fake_client.upsert.call_count == 2
    first = fake_client.upsert.call_args_list[0].kwargs
    assert first["collection_name"] == "kb_x_run_1"
    assert first["points"][0].payload == {"level": "leaf"}


def test_upsert_points_noop_on_empty(fake_client: MagicMock) -> None:
    qdrant_store.upsert_points(collection_name="kb_x", ids=[], vectors=[], payloads=[])
    fake_client.upsert.assert_not_called()


def test_delete_knowledge_base_index_removes_alias_and_all_collections(
    fake_client: MagicMock,
) -> None:
    kb_id = uuid4()
    alias = qdrant_store.collection_name_for(kb_id)
    _aliases(fake_client, **{alias: f"{alias}_run_a"})
    _collections(fake_client, f"{alias}_run_a", f"{alias}_run_b", "kb_other")

    qdrant_store.delete_knowledge_base_index(kb_id)

    fake_client.update_collection_aliases.assert_called_once()
    deleted = {call.args[0] for call in fake_client.delete_collection.call_args_list}
    assert deleted == {f"{alias}_run_a", f"{alias}_run_b"}


def test_search_returns_empty_when_index_missing(fake_client: MagicMock) -> None:
    fake_client.query_points.side_effect = _qdrant_error(404)
    assert qdrant_store.search(collection_name="kb_x", query_vector=[0.1], top_k=3) == []


def test_search_reraises_other_errors(fake_client: MagicMock) -> None:
    fake_client.query_points.side_effect = _qdrant_error(500)
    with pytest.raises(UnexpectedResponse):
        qdrant_store.search(collection_name="kb_x", query_vector=[0.1], top_k=3)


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
