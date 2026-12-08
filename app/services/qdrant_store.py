"""Qdrant access: one physical collection per training run, one alias per KB.

Chat always searches the knowledge base's alias (``kb_<id>``). A training run
writes into its own collection (``kb_<id>_run_<run id>``); only when the run
succeeds is the alias moved to it, in a single atomic Qdrant operation. The
old collection keeps serving chat until that moment and is deleted afterwards.
"""

from collections.abc import Iterable
from functools import lru_cache
from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.config import get_settings

UPSERT_BATCH_SIZE = 256


@lru_cache
def get_qdrant_client() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)


def collection_name_for(knowledge_base_id: UUID) -> str:
    """The alias chat searches. (Before versioned indexes this was a real collection.)"""
    return f"kb_{knowledge_base_id.hex}"


def run_collection_name(knowledge_base_id: UUID, training_run_id: UUID) -> str:
    return f"{collection_name_for(knowledge_base_id)}_run_{training_run_id.hex}"


def create_collection(collection_name: str, vector_size: int) -> None:
    client = get_qdrant_client()
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(size=vector_size, distance=qmodels.Distance.COSINE),
    )


def _collection_vector_size(collection_name: str) -> int | None:
    vectors = get_qdrant_client().get_collection(collection_name).config.params.vectors
    size = getattr(vectors, "size", None)
    if isinstance(size, int):
        return size
    return None


def ensure_collection(collection_name: str, vector_size: int) -> None:
    """Create the collection when it is missing or its vector size does not match.

    Incremental trains reuse the live collection. A collection built at the old
    10247 size cannot take the 1024-dimension vectors Titan returns.
    """
    client = get_qdrant_client()
    if client.collection_exists(collection_name):
        if _collection_vector_size(collection_name) == vector_size:
            return
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(size=vector_size, distance=qmodels.Distance.COSINE),
    )


def delete_collection(collection_name: str) -> None:
    client = get_qdrant_client()
    if _is_real_collection(collection_name):
        client.delete_collection(collection_name)


def alias_target(alias: str) -> str | None:
    for item in get_qdrant_client().get_aliases().aliases:
        if item.alias_name == alias:
            return item.collection_name
    return None


def _alias_target(alias: str) -> str | None:
    return alias_target(alias)


def _is_real_collection(name: str) -> bool:
    names = {item.name for item in get_qdrant_client().get_collections().collections}
    return name in names


def point_alias_to(alias: str, collection_name: str) -> str | None:
    """Atomically point ``alias`` at ``collection_name``.

    Returns the collection the alias pointed to before (to clean up), if any.
    A knowledge base indexed before versioned indexes has a real collection
    with the alias's name; it is deleted first, since an alias and a
    collection cannot share a name.
    """
    client = get_qdrant_client()
    previous = _alias_target(alias)

    if previous is None and _is_real_collection(alias):
        client.delete_collection(alias)

    operations: list = []
    if previous is not None:
        operations.append(
            qmodels.DeleteAliasOperation(delete_alias=qmodels.DeleteAlias(alias_name=alias))
        )
    operations.append(
        qmodels.CreateAliasOperation(
            create_alias=qmodels.CreateAlias(collection_name=collection_name, alias_name=alias)
        )
    )
    client.update_collection_aliases(change_aliases_operations=operations)
    return previous


def upsert_points(
    *,
    collection_name: str,
    ids: list[str],
    vectors: list[list[float]],
    payloads: list[dict],
) -> None:
    client = get_qdrant_client()
    for start in range(0, len(ids), UPSERT_BATCH_SIZE):
        end = start + UPSERT_BATCH_SIZE
        points = [
            qmodels.PointStruct(id=point_id, vector=vector, payload=payload)
            for point_id, vector, payload in zip(
                ids[start:end], vectors[start:end], payloads[start:end], strict=True
            )
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)


def search(
    *,
    collection_name: str,
    query_vector: list[float],
    top_k: int,
) -> list:
    try:
        result = get_qdrant_client().query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
    except UnexpectedResponse as exc:
        if exc.status_code == 404:  # knowledge base never indexed
            return []
        raise
    return list(result.points)


def scroll_payloads(*, collection_name: str, limit: int = 256) -> list[dict]:
    """Return payload dicts for points in a collection (legacy indexes only)."""
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        return []

    payloads: list[dict] = []
    next_offset = None
    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=min(limit, 64),
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = dict(point.payload or {})
            payload["_point_id"] = str(point.id)
            payloads.append(payload)
        if next_offset is None or len(payloads) >= limit:
            break
    return payloads[:limit]


def collections_with_prefix(prefix: str) -> Iterable[str]:
    for item in get_qdrant_client().get_collections().collections:
        if item.name.startswith(prefix):
            yield item.name


def delete_knowledge_base_index(knowledge_base_id: UUID) -> None:
    """Delete a knowledge base's alias and every collection it owns.

    That covers the active run's collection, any left over by interrupted runs,
    and a legacy collection named like the alias.
    """
    client = get_qdrant_client()
    alias = collection_name_for(knowledge_base_id)
    if _alias_target(alias) is not None:
        client.update_collection_aliases(
            change_aliases_operations=[
                qmodels.DeleteAliasOperation(delete_alias=qmodels.DeleteAlias(alias_name=alias))
            ]
        )
    for name in list(collections_with_prefix(alias)):
        client.delete_collection(name)
