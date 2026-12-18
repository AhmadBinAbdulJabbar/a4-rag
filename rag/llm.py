"""Google GenAI SDK calls for embeddings and structured answers."""

import json
import logging
import os
import time

import numpy as np
from google import genai
from google.genai import types
from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq
from pydantic import ValidationError

from rag.config import BATCH_SIZE, CHAT_MODEL, EMBED_MODEL, GROQ_CHAT_MODEL, MAX_RETRIES
from rag.schemas import Answer

logger = logging.getLogger(__name__)


def _client():
    """Create a configured client from environment variables only."""

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GOOGLE_API_KEY. Copy .env.example to .env and add a key.")
    return genai.Client(api_key=api_key)


def _is_retryable_service_error(error: Exception) -> bool:
    """Identify rate-limit and temporary provider errors suitable for retry."""

    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    try:
        return int(status) in {429, 500, 502, 503, 504}
    except (TypeError, ValueError):
        return False


def _provider_error_message(
    operation: str,
    error: Exception,
    api_key_name: str = "GOOGLE_API_KEY",
) -> str:
    """Describe common provider failures without exposing raw response content."""

    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    try:
        status_code = int(status)
    except (TypeError, ValueError):
        return f"{operation} request failed because the provider could not be reached. Check your connection and try again."

    messages = {
        400: "the provider rejected the request. Check the configured model and request settings.",
        401: f"the provider rejected the API credentials. Check {api_key_name} in .env.",
        403: "the provider denied access. Check the key's permissions, account access, and model availability.",
        404: "the configured model was not found or is unavailable. Check EMBED_MODEL or CHAT_MODEL.",
        429: "the provider rate limit or quota was reached. Check project quota and try again later.",
        500: "the provider had a temporary internal error. Try again shortly.",
        502: "the provider gateway had a temporary error. Try again shortly.",
        503: "the provider is temporarily unavailable after retries. Try again shortly.",
        504: "the provider timed out after retries. Try again shortly.",
    }
    detail = messages.get(status_code, "the provider returned an unexpected error.")
    provider_detail = _provider_response_detail(error)
    if provider_detail:
        detail = f"{detail} Provider says: {provider_detail}"
    return f"{operation} request failed (HTTP {status_code}): {detail}"


def _provider_response_detail(error: Exception) -> str:
    """Extract and sanitize the provider's JSON error message, if present."""

    body = getattr(error, "body", None)
    if body is None:
        response = getattr(error, "response", None)
        body_text = getattr(response, "text", None)
        if isinstance(body_text, str):
            try:
                body = json.loads(body_text)
            except json.JSONDecodeError:
                return ""

    error_body = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error_body, dict):
        return ""
    message = error_body.get("message")
    if not isinstance(message, str):
        return ""

    api_key = os.getenv("GROQ_API_KEY", "")
    if api_key:
        message = message.replace(api_key, "[redacted]")
    message = message.replace("Bearer ", "Bearer [redacted] ")
    if "gsk_" in message:
        message = message.split("gsk_", maxsplit=1)[0] + "[redacted]"
    return " ".join(message.split())[:300]


def get_embed_model() -> str:
    """Read the embedding model override without hard-coding environment names twice."""

    return os.getenv("EMBED_MODEL", EMBED_MODEL).strip() or EMBED_MODEL


def get_chat_model() -> str:
    """Read the chat model override without hard-coding environment names twice."""

    return os.getenv("CHAT_MODEL", CHAT_MODEL).strip() or CHAT_MODEL


def get_groq_chat_model() -> str:
    """Read the Groq chat model override or use the configured default."""

    return os.getenv("GROQ_CHAT_MODEL", GROQ_CHAT_MODEL).strip() or GROQ_CHAT_MODEL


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
                    raise RuntimeError(_provider_error_message("Embedding", error)) from error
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


def _generate_google_answer(prompt: str) -> Answer:
    """Generate a structured answer using the primary Gemini provider."""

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
                raise RuntimeError(_provider_error_message("Answer", error)) from error
            time.sleep(2 ** attempt)

    if response.parsed is not None:
        try:
            return Answer.model_validate(response.parsed)
        except ValidationError as error:
            raise RuntimeError("Gemini returned an invalid structured answer") from error
    if response.text:
        try:
            return Answer.model_validate_json(response.text)
        except ValidationError as error:
            raise RuntimeError("Gemini returned an invalid structured answer") from error
    raise RuntimeError("The answer model returned no structured result")


def _generate_groq_answer(prompt: str) -> Answer:
    """Generate a schema-constrained answer through Groq's official SDK."""

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY. Add it to .env to enable the Groq fallback.")

    client = Groq(api_key=api_key, max_retries=0, timeout=60)

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=get_groq_chat_model(),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "rag_answer",
                        "strict": False,
                        "schema": Answer.model_json_schema(),
                    },
                },
            )
            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("Groq returned an empty structured answer")
            return Answer.model_validate_json(content)
        except APIStatusError as error:
            if not _is_retryable_service_error(error) or attempt == MAX_RETRIES - 1:
                raise RuntimeError(
                    _provider_error_message(
                        "Groq answer", error, api_key_name="GROQ_API_KEY"
                    )
                ) from error
            time.sleep(2 ** attempt)
        except (APIConnectionError, APITimeoutError) as error:
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(
                    _provider_error_message(
                        "Groq answer", error, api_key_name="GROQ_API_KEY"
                    )
                ) from error
            time.sleep(2 ** attempt)
        except ValidationError as error:
            raise RuntimeError("Groq returned an invalid structured answer") from error

    raise RuntimeError("Groq answer request failed after retries")


def generate_answer(prompt: str) -> Answer:
    """Try Gemini first, then use Groq when its fallback key is configured."""

    try:
        return _generate_google_answer(prompt)
    except RuntimeError as google_error:
        if not os.getenv("GROQ_API_KEY"):
            raise

        logger.warning("Gemini answer request failed; trying the configured Groq fallback.")
        try:
            return _generate_groq_answer(prompt)
        except RuntimeError as groq_error:
            raise RuntimeError(
                f"{google_error} Groq fallback also failed: {groq_error}"
            ) from groq_error
