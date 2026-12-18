"""Tests for cosine-style top-k retrieval."""

import numpy as np

from rag.retriever import search
from rag.schemas import Chunk


def test_nearest_vector_wins_and_scores_are_sorted():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]])
    chunks = [Chunk(chunk_id="a#000", source_file="a.md", index=0, text="a"), Chunk(chunk_id="b#000", source_file="b.md", index=0, text="b"), Chunk(chunk_id="c#000", source_file="c.md", index=0, text="c")]
    results = search(np.array([1.0, 0.0]), vectors, chunks, k=3)
    assert results[0][0].chunk_id == "a#000"
    assert results[0][1] >= results[1][1] >= results[2][1]


def test_k_larger_than_chunks_is_handled():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
    chunks = [Chunk(chunk_id="a#000", source_file="a.md", index=0, text="a"), Chunk(chunk_id="b#000", source_file="b.md", index=0, text="b")]
    assert len(search(np.array([1.0, 0.0]), vectors, chunks, k=10)) == 2
