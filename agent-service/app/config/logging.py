"""Structured JSON logging configuration with automatic secret redaction."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

from app.utils.redaction import redact_string, redact_value


class RedactingJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with redacted sensitive values."""

    def __init__(self, service_name: str = "agent-service") -> None:
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname.lower(),
            "service": self.service_name,
            "logger": record.name,
            "message": redact_string(record.getMessage()),
        }

        extra_context = getattr(record, "context", None)
        if extra_context is not None:
            payload["context"] = redact_value(extra_context)

        if record.exc_info and record.exc_info[0] is not None:
            exc_value = record.exc_info[1]
            payload["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": redact_string(str(exc_value)) if exc_value is not None else "",
            }

        return json.dumps(payload, default=str)


def configure_logging(log_level: str = "INFO") -> logging.Logger:
    """Configure root application logging to stdout with JSON formatting."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(RedactingJsonFormatter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    for noisy_logger in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lib_logger = logging.getLogger(noisy_logger)
        lib_logger.handlers.clear()
        lib_logger.addHandler(handler)
        lib_logger.setLevel(level)
        lib_logger.propagate = False

    return logging.getLogger("agent_service")
