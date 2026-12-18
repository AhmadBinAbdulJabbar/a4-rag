"""Pure NumPy cosine retrieval over an in-memory index."""

import numpy as np

from rag.schemas import Chunk


def search(query_vector: np.ndarray, vectors: np.ndarray, chunks: list[Chunk], k: int = 5) -> list[tuple[Chunk, float]]:
    """Return the closest normalized chunks in descending score order."""

    if len(chunks) == 0:
        return []
    if k <= 0:
        return []

    query_norm = np.linalg.norm(query_vector)
    if query_norm == 0:
        return [(chunk, 0.0) for chunk in chunks[:k]]

    normalized_query = query_vector / query_norm
    scores = vectors @ normalized_query
    count = min(k, len(chunks))
    indices = np.argsort(scores)[::-1][:count]
    return [(chunks[int(index)], float(scores[index])) for index in indices]
