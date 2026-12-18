"""Tests for provider retry classification."""

from types import SimpleNamespace
import json

import pytest

from rag.llm import (
    _generate_groq_answer,
    _is_retryable_service_error,
    _provider_error_message,
    _provider_response_detail,
    generate_answer,
)
from rag.schemas import Answer


def test_rate_limit_and_temporary_server_errors_are_retryable():
    for code in (429, 500, 502, 503, 504):
        assert _is_retryable_service_error(SimpleNamespace(code=code))


def test_client_errors_are_not_retryable():
    assert not _is_retryable_service_error(SimpleNamespace(code=400))
    assert not _is_retryable_service_error(SimpleNamespace(status_code=401))


def test_provider_failure_message_explains_temporary_unavailability():
    error = SimpleNamespace(code=503, message="response may contain sensitive details")
    message = _provider_error_message("Answer", error)
    assert "HTTP 503" in message
    assert "temporarily unavailable" in message
    assert "sensitive details" not in message


def test_provider_failure_message_explains_credential_errors():
    message = _provider_error_message("Embedding", SimpleNamespace(status_code=401))
    assert "GOOGLE_API_KEY" in message


def test_provider_failure_without_status_has_network_guidance():
    message = _provider_error_message("Answer", RuntimeError("network failure"))
    assert "Check your connection" in message


def test_provider_error_includes_sanitized_detail_without_leaking_key(monkeypatch):
    api_key = "gsk_test_secret_value"
    monkeypatch.setenv("GROQ_API_KEY", api_key)
    error = SimpleNamespace(
        status_code=403,
        body={"error": {"message": f"Key {api_key} cannot access this model"}},
    )

    message = _provider_error_message(
        "Groq answer", error, api_key_name="GROQ_API_KEY"
    )
    assert "HTTP 403" in message
    assert "cannot access this model" in message
    assert api_key not in message


def test_provider_response_detail_ignores_non_error_payload():
    error = SimpleNamespace(body={"detail": "not the standard error shape"})
    assert _provider_response_detail(error) == ""


def test_groq_is_used_after_gemini_failure_when_key_is_configured(monkeypatch):
    expected = Answer(can_answer=True, answer="Supported.", citations=[])
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(
        "rag.llm._generate_google_answer",
        lambda _prompt: (_ for _ in ()).throw(RuntimeError("Gemini unavailable")),
    )
    monkeypatch.setattr("rag.llm._generate_groq_answer", lambda _prompt: expected)

    assert generate_answer("test prompt") == expected


def test_groq_fallback_is_not_attempted_without_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(
        "rag.llm._generate_google_answer",
        lambda _prompt: (_ for _ in ()).throw(RuntimeError("Gemini unavailable")),
    )
    monkeypatch.setattr(
        "rag.llm._generate_groq_answer",
        lambda _prompt: (_ for _ in ()).throw(AssertionError("Groq should not run")),
    )

    with pytest.raises(RuntimeError, match="Gemini unavailable"):
        generate_answer("test prompt")


def test_groq_answer_uses_structured_json_response(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    payload = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "can_answer": True,
                            "answer": "Students need 75 percent attendance.",
                            "citations": [
                                {
                                    "source_file": "attendance_policy.md",
                                    "chunk_id": "attendance_policy.md#000",
                                    "quote": "at least 75 percent",
                                }
                            ],
                        }
                    )
                }
            }
        ]
    }

    captured = {}

    class FakeCompletions:
        def create(self, **kwargs):
            captured["body"] = kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=payload["choices"][0]["message"]["content"]
                        )
                    )
                ]
            )

    class FakeGroq:
        def __init__(self, **kwargs):
            captured["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("rag.llm.Groq", FakeGroq)
    answer = _generate_groq_answer("Use only the supplied chunk.")

    assert answer.can_answer
    assert answer.citations[0].chunk_id == "attendance_policy.md#000"
    assert captured["body"]["response_format"]["type"] == "json_schema"
    assert captured["body"]["model"] == "openai/gpt-oss-20b"
    assert captured["client"] == {
        "api_key": "test-key",
        "max_retries": 0,
        "timeout": 60,
    }
