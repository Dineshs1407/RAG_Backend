import itertools

import numpy as np


def calculate_distances(embeddings: np.ndarray) -> list[float]:
    """Turn neighboring unit vectors into cosine distances."""
    distances: list[float] = []
    for left, right in itertools.pairwise(embeddings):
        similarity = float(np.clip(np.dot(left, right), -1, 1))
        distances.append(1 - similarity)
    return distances


def find_breakpoints(
    distances: list[float], percentile: float = 90.0
) -> tuple[list[int], float | None]:
    """Return indexes where the topic shift is at or above the percentile threshold."""
    if not 0 <= percentile <= 100:
        raise ValueError("percentile must be between 0 and 100")
    if not distances:
        return [], None
    threshold = float(np.percentile(distances, percentile))
    # A relative threshold alone cannot distinguish ties from topic changes.
    if max(distances) - min(distances) <= 1e-6 and len(distances) > 1:
        return [], threshold
    return [index for index, score in enumerate(distances) if score >= threshold], threshold
