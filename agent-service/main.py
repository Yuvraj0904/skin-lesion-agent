"""ASGI and CLI entrypoint for the Python Agentic AI Service."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import uvicorn

from app.config.settings import ConfigurationError, get_settings
from app.factory import create_app


def _build_entrypoint_app():
    try:
        settings = get_settings()
        return create_app(settings)
    except ConfigurationError as exc:
        print(
            json.dumps(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "level": "error",
                    "service": "agent-service",
                    "message": str(exc),
                }
            ),
            file=sys.stderr,
        )
        sys.exit(1)


app = _build_entrypoint_app()

if __name__ == "__main__":
    settings = app.state.settings
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_config=None,
    )
