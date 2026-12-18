"""Tests for chunk text splitting and stable IDs."""

import pytest

from rag.chunker import chunk_documents, chunk_text


def test_short_text_gives_one_chunk():
    assert chunk_text("short document") == ["short document"]


def test_overlap_is_correct_without_snapping():
    text = "abcdefghij" * 100
    chunks = chunk_text(text, size=20, overlap=5)
    assert chunks[0][-5:] == chunks[1][:5]


def test_word_boundary_snapping_does_not_skip_text():
    text = "a" * 400 + " " + "b" * 800
    chunks = chunk_text(text, size=800, overlap=150)
    assert chunks[0][-150:] == chunks[1][:150]
    assert chunks[1].startswith("a" * 150)


def test_small_chunk_size_with_overlap_makes_progress():
    assert chunk_text("a b c d", size=2, overlap=1)


def test_chunk_ids_are_unique_and_stable():
    docs = [("fees.md", "A" * 900), ("grading.md", "B" * 900)]
    chunks = chunk_documents(docs)
    ids = [chunk.chunk_id for chunk in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "fees.md#000"


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("text", size=10, overlap=10)
