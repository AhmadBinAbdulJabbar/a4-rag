"""Central configuration values for the RAG pipeline."""

from pathlib import Path

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5
MIN_SCORE = 0.60

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash"
GROQ_CHAT_MODEL = "openai/gpt-oss-20b"

DOCS_DIR = Path("docs")
INDEX_DIR = Path(".index")
BATCH_SIZE = 100
MAX_RETRIES = 4
CHUNKER_VERSION = 1
