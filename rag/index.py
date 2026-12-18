"""Build, load, and stale-check the local chunk and vector index."""

import hashlib
import json
from pathlib import Path

import numpy as np

from rag.chunker import chunk_documents
from rag.config import CHUNKER_VERSION, CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR, INDEX_DIR
from rag.llm import embed_texts, get_embed_model
from rag.loader import load_documents
from rag.schemas import Chunk


def docs_hash(folder: Path = DOCS_DIR) -> str:
    """Hash document paths and UTF-8 contents for staleness detection."""

    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            digest.update(path.relative_to(folder).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def current_meta(folder: Path = DOCS_DIR) -> dict:
    """Return index settings used to determine whether rebuilding is needed."""

    return {
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunker_version": CHUNKER_VERSION,
        "embed_model": get_embed_model(),
        "docs_hash": docs_hash(folder),
    }


def build_index(folder: Path = DOCS_DIR, index_dir: Path = INDEX_DIR) -> tuple[list[Chunk], np.ndarray]:
    """Embed all chunks once and persist the local index files."""

    documents = load_documents(folder)
    chunks = chunk_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP)
    if not chunks:
        raise RuntimeError("No documents or non-empty chunks found in docs/")

    vectors = embed_texts([chunk.text for chunk in chunks], kind="document")
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "vectors.npy", vectors)
    (index_dir / "chunks.json").write_text(
        json.dumps([chunk.model_dump() for chunk in chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (index_dir / "meta.json").write_text(
        json.dumps(current_meta(folder), indent=2),
        encoding="utf-8",
    )
    return chunks, vectors


def load_index(index_dir: Path = INDEX_DIR) -> tuple[list[Chunk], np.ndarray]:
    """Load persisted chunks and vectors from disk."""

    chunks_data = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    chunks = [Chunk.model_validate(item) for item in chunks_data]
    vectors = np.load(index_dir / "vectors.npy")
    return chunks, vectors


def is_stale(folder: Path = DOCS_DIR, index_dir: Path = INDEX_DIR) -> bool:
    """Check whether the index is missing or differs from current settings."""

    required = [index_dir / "chunks.json", index_dir / "vectors.npy", index_dir / "meta.json"]
    if not all(path.exists() for path in required):
        return True
    meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
    return meta != current_meta(folder)


def ensure_index(reindex: bool = False, folder: Path = DOCS_DIR, index_dir: Path = INDEX_DIR) -> tuple[list[Chunk], np.ndarray]:
    """Load a current index or rebuild it when missing, stale, or forced."""

    if reindex or is_stale(folder, index_dir):
        return build_index(folder, index_dir)
    return load_index(index_dir)
