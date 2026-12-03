"""Optional: describe each extracted image with a Bedrock vision model.

An image chunk with only a caption ("Figure 2") is nearly useless for search.
A short description ("bar chart of Q1-Q4 revenue, Q3 highest at $4.2M") makes
images findable. Turned off unless IMAGE_DESCRIPTION_MODEL is set in .env.
"""

import logging
from functools import lru_cache

from ingestion.config import get_settings

logger = logging.getLogger(__name__)

PROMPT = (
    "Describe this image from a business document for a search index. "
    "If it is a chart or diagram, state what it shows, the labels and the key numbers. "
    "If it contains text, transcribe the important text. Max 120 words, no preamble."
)


@lru_cache
def _client():
    import boto3

    return boto3.client("bedrock-runtime", region_name=get_settings().bedrock_region)


def describe_image(png: bytes, caption: str | None) -> str | None:
    model_id = get_settings().image_description_model
    if not model_id or not png:
        return None
    prompt = PROMPT + (f"\nThe document caption is: {caption}" if caption else "")
    try:
        response = _client().converse(
            modelId=model_id,
            messages=[{
                "role": "user",
                "content": [
                    {"image": {"format": "png", "source": {"bytes": png}}},
                    {"text": prompt},
                ],
            }],
            inferenceConfig={"maxTokens": 300, "temperature": 0},
        )
        parts = response["output"]["message"]["content"]
        return " ".join(p["text"] for p in parts if "text" in p).strip() or None
    except Exception:  # noqa: BLE001 - a failed description must not fail the upload
        logger.warning("Image description failed", exc_info=True)
        return None
