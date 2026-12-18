"""Google GenAI SDK calls for embeddings and structured answers."""

import os
import time

import numpy as np
from google import genai
from google.genai import types

from rag.config import BATCH_SIZE, EMBED_MODEL, CHAT_MODEL, MAX_RETRIES
from rag.schemas import Answer


def _client():
    """Create a configured client from environment variables only."""

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GOOGLE_API_KEY. Copy .env.example to .env and add a key.")
    return genai.Client(api_key=api_key)


def _is_retryable_service_error(error: Exception) -> bool:
    """Identify rate-limit and temporary provider errors suitable for retry."""

    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    return status in {429, 500, 502, 503, 504}


def get_embed_model() -> str:
    """Read the embedding model override without hard-coding environment names twice."""

    return os.getenv("EMBED_MODEL", EMBED_MODEL).strip() or EMBED_MODEL


def get_chat_model() -> str:
    """Read the chat model override without hard-coding environment names twice."""

    return os.getenv("CHAT_MODEL", CHAT_MODEL).strip() or CHAT_MODEL


def embed_texts(texts: list[str], kind: str = "document") -> np.ndarray:
    """Embed text batches with document or query task instructions."""

    if kind not in {"document", "query"}:
        raise ValueError("Embedding kind must be document or query")

    client = _client()
    task_type = "RETRIEVAL_DOCUMENT" if kind == "document" else "RETRIEVAL_QUERY"
    all_vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        for attempt in range(MAX_RETRIES):
            try:
                response = client.models.embed_content(
                    model=get_embed_model(),
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                break
            except Exception as error:
                if not _is_retryable_service_error(error) or attempt == MAX_RETRIES - 1:
                    raise RuntimeError("Embedding request failed") from error
                time.sleep(2 ** attempt)
        for embedding in response.embeddings:
            all_vectors.append(list(embedding.values))
        if start + BATCH_SIZE < len(texts):
            time.sleep(0.2)

    if not all_vectors:
        return np.empty((0, 0), dtype=np.float32)
    vectors = np.asarray(all_vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def generate_answer(prompt: str) -> Answer:
    """Generate an Answer using the provider's Pydantic JSON schema mode."""

    client = _client()
    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=get_chat_model(),
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=Answer,
                ),
            )
            break
        except Exception as error:
            if not _is_retryable_service_error(error) or attempt == MAX_RETRIES - 1:
                raise RuntimeError("Answer request failed") from error
            time.sleep(2 ** attempt)

    if response.parsed is not None:
        return Answer.model_validate(response.parsed)
    if response.text:
        return Answer.model_validate_json(response.text)
    raise RuntimeError("The answer model returned no structured result")
