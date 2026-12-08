import json
import logging
import os
from functools import lru_cache

import boto3
from botocore.config import Config

from app.core.config import get_settings

logger = logging.getLogger(__name__)

# Titan Text Embeddings V2 accepts only these output sizes. Any other value
# fails InvokeModel with "only 1 subschema matches out of 2".
TITAN_V2_DIMENSIONS = {256, 512, 1024}


def titan_dimensions(configured: int) -> int:
    """Return a Titan size. Unsupported values, such as 10247, become 1024.
    Qdrant still had an index built for 10,247-dimension vectors, and Titan is returning 1,024. Those cannot be stored together."""
    
    if configured in TITAN_V2_DIMENSIONS:
        return configured
    logger.warning(
        "EMBEDDING_DIMENSIONS=%s is not supported by Titan Text Embeddings V2; using 1024",
        configured,
    )
    return 1024


def _titan_body(text: str, dimensions: int) -> dict[str, str | int | bool]:
    """Build a Titan V2 request for a normalized vector of a supported size."""
    size = titan_dimensions(dimensions)
    return {"inputText": text[:8000], "dimensions": size, "normalize": True}


@lru_cache
def get_bedrock_runtime():
    settings = get_settings()
    if settings.bedrock_api_key:
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = settings.bedrock_api_key

    return boto3.client(
        "bedrock-runtime",
        region_name=settings.bedrock_region,
        config=Config(retries={"max_attempts": 3, "mode": "standard"}),
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    settings = get_settings()
    client = get_bedrock_runtime()
    dimensions = titan_dimensions(settings.embedding_dimensions)
    vectors: list[list[float]] = []

    for text in texts:
        body = _titan_body(text, dimensions)
        response = client.invoke_model(
            modelId=settings.bedrock_embedding_model,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(body),
        )
        payload = json.loads(response["body"].read())
        embedding = payload.get("embedding")
        if not embedding:
            raise RuntimeError("Bedrock embedding response missing embedding field")
        vectors.append(embedding)

    return vectors


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
