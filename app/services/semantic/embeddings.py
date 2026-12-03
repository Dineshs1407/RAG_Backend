from functools import cache

import numpy as np


@cache
def _load_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed texts with MiniLM. Used only to find topic breaks, not for retrieval."""
    if not texts:
        return np.empty((0, 0))
    return _load_model().encode(texts, normalize_embeddings=True)
