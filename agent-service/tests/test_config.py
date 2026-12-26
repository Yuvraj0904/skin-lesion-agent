"""Tests for centralized settings validation, strict origins, and log redaction."""

from __future__ import annotations

import json
import logging

import pytest

from app.config.logging import RedactingJsonFormatter
from app.config.settings import ConfigurationError, load_settings
from app.utils.redaction import (
    REDACTED_VALUE,
    redact_string,
    redact_value,
    sanitize_request_path,
)

VALID_ENV = {
    "ENVIRONMENT": "development",
    "GEMINI_API_KEY": "your_gemini_api_key_here",
    "GEMINI_MODEL": "gemini-2.5-flash",
    "ALLOWED_ORIGINS": "http://localhost:5000",
    "STORAGE_TYPE": "local",
    "STORAGE_LOCAL_DIR": "./storage",
}


def test_load_valid_settings() -> None:
    settings = load_settings(VALID_ENV)
    assert settings.environment == "development"
    assert settings.gemini_model == "gemini-2.5-flash"
    assert settings.allowed_origins == ("http://localhost:5000",)
    assert settings.is_gemini_configured is False


def test_missing_mandatory_gemini_key_fails_without_leaking_secrets() -> None:
    incomplete = dict(VALID_ENV)
    del incomplete["GEMINI_API_KEY"]

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        load_settings(incomplete)


def test_placeholder_gemini_key_rejected_in_production() -> None:
    prod_env = dict(VALID_ENV, ENVIRONMENT="production")

    with pytest.raises(ConfigurationError, match="production"):
        load_settings(prod_env)


@pytest.mark.parametrize(
    "bad_origin",
    [
        "not-a-url",
        "ftp://localhost:5000",
        "http://localhost:5000/",
        "http://localhost:5000/api",
        "http://localhost:5000?key=1",
        "http://localhost:5000#frag",
        "http://user:pass@localhost:5000",
    ],
)
def test_strict_allowed_origins_validation(bad_origin: str) -> None:
    bad_env = dict(VALID_ENV, ALLOWED_ORIGINS=bad_origin)

    with pytest.raises(ConfigurationError):
        load_settings(bad_env)


def test_redaction_masks_headers_cookies_jwts_api_keys_and_db_credentials() -> None:
    raw_text = (
        "Failed mongodb+srv://admin:DbPass99@cluster0.mongodb.net/app "
        "Bearer secretJwt123 Basic dXNlcjpwYXNz "
        "AIzaSyDummySecretValue1234567890 "
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.sigPart"
    )
    masked = redact_string(raw_text)

    for leaked in ("DbPass99", "secretJwt123", "dXNlcjpwYXNz", "AIzaSyDummySecretValue1234567890", "sigPart"):
        assert leaked not in masked
    assert REDACTED_VALUE in masked

    nested = redact_value(
        {
            "gemini_api_key": "real-key",
            "password": "my-password",
            "headers": {
                "authorization": "Bearer abc",
                "cookie": "sid=secret",
                "set-cookie": "sid=secret; HttpOnly",
            },
            "safe": "ok",
        }
    )
    assert nested["gemini_api_key"] == REDACTED_VALUE
    assert nested["password"] == REDACTED_VALUE
    assert nested["headers"]["authorization"] == REDACTED_VALUE
    assert nested["headers"]["cookie"] == REDACTED_VALUE
    assert nested["headers"]["set-cookie"] == REDACTED_VALUE
    assert nested["safe"] == "ok"


def test_sanitize_request_path_and_json_formatter() -> None:
    assert sanitize_request_path("/health?token=secret123#frag\r\nInject") == "/health"

    formatter = RedactingJsonFormatter()
    record = logging.LogRecord(
        name="agent_service.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Request failed with Bearer secretToken123",
        args=(),
        exc_info=None,
    )
    record.context = {"cookie": "secretCookie", "path": "/health"}
    formatted = formatter.format(record)
    parsed = json.loads(formatted)

    assert "secretToken123" not in formatted
    assert "secretCookie" not in formatted
    assert parsed["context"]["cookie"] == REDACTED_VALUE


def test_timeout_and_retry_settings_defaults_and_bounds() -> None:
    defaults = load_settings(VALID_ENV)
    assert defaults.request_timeout_seconds == 30
    assert defaults.agent_request_timeout_seconds == 90
    assert defaults.gemini_timeout_seconds == 35.0
    assert defaults.gemini_max_retries == 2
    assert defaults.gemini_retry_base_delay_seconds == 1.0
    assert defaults.gemini_retry_max_delay_seconds == 8.0

    custom = load_settings(
        dict(
            VALID_ENV,
            REQUEST_TIMEOUT_SECONDS="25",
            AGENT_REQUEST_TIMEOUT_SECONDS="120",
            GEMINI_TIMEOUT_SECONDS="40",
            GEMINI_MAX_RETRIES="3",
            GEMINI_RETRY_BASE_DELAY_SECONDS="0.5",
            GEMINI_RETRY_MAX_DELAY_SECONDS="6.0",
        )
    )
    assert custom.request_timeout_seconds == 25
    assert custom.agent_request_timeout_seconds == 120
    assert custom.gemini_timeout_seconds == 40.0
    assert custom.gemini_max_retries == 3
    assert custom.gemini_retry_base_delay_seconds == 0.5
    assert custom.gemini_retry_max_delay_seconds == 6.0

    with pytest.raises(Exception):
        load_settings(dict(VALID_ENV, AGENT_REQUEST_TIMEOUT_SECONDS="999"))
