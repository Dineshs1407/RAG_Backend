from functools import lru_cache
from uuid import UUID, uuid4

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.core.config import get_settings


@lru_cache
def get_qdrant_client() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def collection_name_for(knowledge_base_id: UUID) -> str:
    return f"kb_{str(knowledge_base_id).replace('-', '')}"


def delete_collection(collection_name: str) -> None:
    client = get_qdrant_client()
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)


def recreate_collection(collection_name: str, vector_size: int) -> None:
    delete_collection(collection_name)
    get_qdrant_client().create_collection(
        collection_name=collection_name,
        vectors_config=qmodels.VectorParams(
            size=vector_size,
            distance=qmodels.Distance.COSINE,
        ),
    )


def upsert_chunks(
    *,
    collection_name: str,
    vectors: list[list[float]],
    payloads: list[dict],
) -> None:
    if not vectors:
        return

    points = [
        qmodels.PointStruct(
            id=str(uuid4()),
            vector=vector,
            payload=payload,
        )
        for vector, payload in zip(vectors, payloads, strict=True)
    ]
    get_qdrant_client().upsert(collection_name=collection_name, points=points)


def search(
    *,
    collection_name: str,
    query_vector: list[float],
    top_k: int,
) -> list:
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        return []

    result = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )
    return list(result.points)


def scroll_payloads(*, collection_name: str, limit: int = 256) -> list[dict]:
    """Return payload dicts for points in a collection (small KB-friendly)."""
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
        if next_offset is None:
            break
        if len(payloads) >= limit:
            break
    return payloads[:limit]
