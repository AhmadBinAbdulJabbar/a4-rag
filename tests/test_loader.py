"""Tests for recursive Markdown and text document loading."""

from pathlib import Path

from rag.loader import load_documents


def test_loads_recursive_text_files_and_skips_empty_or_unsupported_files(tmp_path: Path):
    (tmp_path / "top.md").write_text("Top document", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "inner.TXT").write_text("Nested document", encoding="utf-8")
    (nested / "empty.md").write_text("  \n", encoding="utf-8")
    (nested / "ignore.csv").write_text("Not a document", encoding="utf-8")

    assert load_documents(tmp_path) == [
        ("nested/inner.TXT", "Nested document"),
        ("top.md", "Top document"),
    ]
