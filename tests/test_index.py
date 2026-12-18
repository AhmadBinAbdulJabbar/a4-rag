"""Tests for index persistence and re-embedding behavior."""

import numpy as np

from rag.index import ensure_index, is_stale


def test_index_is_reused_until_documents_change(tmp_path, monkeypatch):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "policy.md").write_text("A university policy.", encoding="utf-8")
    index_dir = tmp_path / ".index"
    embedding_calls = []

    def fake_embed_texts(texts, kind):
        embedding_calls.append((texts, kind))
        return np.tile(np.array([[0.6, 0.8]], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr("rag.index.embed_texts", fake_embed_texts)

    chunks, vectors = ensure_index(folder=docs_dir, index_dir=index_dir)
    loaded_chunks, loaded_vectors = ensure_index(folder=docs_dir, index_dir=index_dir)

    assert len(embedding_calls) == 1
    assert embedding_calls[0][1] == "document"
    assert loaded_chunks == chunks
    np.testing.assert_array_equal(loaded_vectors, vectors)
    assert not is_stale(folder=docs_dir, index_dir=index_dir)

    (docs_dir / "policy.md").write_text("Updated university policy.", encoding="utf-8")
    assert is_stale(folder=docs_dir, index_dir=index_dir)
