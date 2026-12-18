"""Document discovery and UTF-8 text loading."""

from pathlib import Path


def load_documents(folder: Path) -> list[tuple[str, str]]:
    """Load recursive Markdown and text files without empty documents."""

    if not folder.exists():
        raise FileNotFoundError(f"Missing docs folder: {folder}")

    documents: list[tuple[str, str]] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append((path.relative_to(folder).as_posix(), text))
    return documents
