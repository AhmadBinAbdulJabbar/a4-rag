"""Tests for provider retry classification."""

from types import SimpleNamespace

from rag.llm import _is_retryable_service_error


def test_rate_limit_and_temporary_server_errors_are_retryable():
    for code in (429, 500, 502, 503, 504):
        assert _is_retryable_service_error(SimpleNamespace(code=code))


def test_client_errors_are_not_retryable():
    assert not _is_retryable_service_error(SimpleNamespace(code=400))
    assert not _is_retryable_service_error(SimpleNamespace(status_code=401))
