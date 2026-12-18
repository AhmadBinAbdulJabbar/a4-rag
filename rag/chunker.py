"""Character-window chunking with stable human-readable IDs."""

from rag.schemas import Chunk


def chunk_text(text: str, size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping windows without producing empty chunks."""

    if size <= 0:
        raise ValueError("Chunk size must be positive")
    if overlap < 0:
        raise ValueError("Chunk overlap cannot be negative")
    if overlap >= size:
        raise ValueError("Chunk overlap must be smaller than chunk size")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + size, len(cleaned))
        window = cleaned[start:end]
        if end < len(cleaned):
            snapped = window.rfind(" ")
            if snapped > overlap and snapped >= size // 2:
                window = window[:snapped]
                end = start + snapped
        stripped = window.strip()
        if stripped:
            chunks.append(stripped)
        if end >= len(cleaned):
            break
        start = end - overlap
    return chunks


def chunk_documents(documents: list[tuple[str, str]], size: int = 800, overlap: int = 150) -> list[Chunk]:
    """Assign stable chunk IDs across all loaded documents."""

    chunks: list[Chunk] = []
    for source_file, text in documents:
        for index, chunk_text_value in enumerate(chunk_text(text, size, overlap)):
            chunks.append(Chunk(chunk_id=f"{source_file}#{index:03d}", source_file=source_file, index=index, text=chunk_text_value))
    return chunks
