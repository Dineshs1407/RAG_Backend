import json
import os
from functools import lru_cache

import boto3
from botocore.config import Config

from app.core.config import get_settings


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
    vectors: list[list[float]] = []

    for text in texts:
        body = {
            "inputText": text[:8000],
            "dimensions": settings.embedding_dimensions,
            "normalize": True,
        }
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
