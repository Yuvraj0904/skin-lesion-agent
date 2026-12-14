"""Sensitive data redaction and path sanitization utilities for structured logging."""

from __future__ import annotations

import re
from typing import Any

REDACTED_VALUE = "[REDACTED]"
MAX_LOGGED_PATH_LENGTH = 256

SENSITIVE_KEY_FRAGMENTS = (
    "password",
    "passwd",
    "passphrase",
    "secret",
    "token",
    "jwt",
    "api_key",
    "apikey",
    "x-api-key",
    "authorization",
    "cookie",
    "set-cookie",
    "credential",
    "gemini_api_key",
    "connection_string",
    "mongodb_uri",
    "session",
)

_URI_CREDENTIAL_PATTERN = re.compile(
    r"((?:mongodb(?:\+srv)?|https?)://[^:\s/@]+:)([^@\s]+)(@)",
    re.IGNORECASE,
)
_AUTH_SCHEME_PATTERN = re.compile(
    r"((?:Bearer|Basic)\s+)[A-Za-z0-9\-._~+/]+=*",
    re.IGNORECASE,
)
_GOOGLE_API_KEY_PATTERN = re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")
_JWT_PATTERN = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b")
_KV_SECRET_PATTERN = re.compile(
    r"((?:password|passwd|secret|token|api_key|apikey|authorization|cookie|set-cookie)\s*[=:]\s*)([^\s,;]+)",
    re.IGNORECASE,
)
_CONTROL_CHARS_PATTERN = re.compile(r"[\r\n\t\x00-\x1f\x7f]")


def is_sensitive_key(key: str) -> bool:
    """Return True when a dictionary key name indicates secret data."""
    normalized = key.lower()
    return any(fragment in normalized for fragment in SENSITIVE_KEY_FRAGMENTS)


def redact_string(value: str) -> str:
    """Mask common secret patterns (URI credentials, auth headers, API keys, JWTs) in text."""
    masked = _URI_CREDENTIAL_PATTERN.sub(rf"\1{REDACTED_VALUE}\3", value)
    masked = _AUTH_SCHEME_PATTERN.sub(rf"\1{REDACTED_VALUE}", masked)
    masked = _GOOGLE_API_KEY_PATTERN.sub(REDACTED_VALUE, masked)
    masked = _JWT_PATTERN.sub(REDACTED_VALUE, masked)
    masked = _KV_SECRET_PATTERN.sub(rf"\1{REDACTED_VALUE}", masked)
    return masked


def sanitize_request_path(raw_path: str) -> str:
    """Strip query strings, fragments, control chars, and secrets from logged paths."""
    if not raw_path:
        return "/"
    without_query = raw_path.split("?", 1)[0].split("#", 1)[0]
    cleaned = _CONTROL_CHARS_PATTERN.sub("", without_query)
    redacted = redact_string(cleaned)
    if len(redacted) > MAX_LOGGED_PATH_LENGTH:
        return f"{redacted[:MAX_LOGGED_PATH_LENGTH]}..."
    return redacted or "/"


def redact_value(value: Any, _seen: set[int] | None = None) -> Any:
    """Recursively redact sensitive keys and string patterns in nested structures."""
    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, str):
        return redact_string(value)

    if _seen is None:
        _seen = set()

    obj_id = id(value)
    if obj_id in _seen:
        return "[Circular]"
    _seen.add(obj_id)

    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, entry in value.items():
            key_str = str(key)
            if is_sensitive_key(key_str):
                sanitized[key_str] = REDACTED_VALUE
            else:
                sanitized[key_str] = redact_value(entry, _seen)
        return sanitized

    if isinstance(value, (list, tuple, set)):
        return [redact_value(item, _seen) for item in value]

    return redact_string(str(value))
