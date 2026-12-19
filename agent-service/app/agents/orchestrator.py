"""Central Gemini orchestrator model configuration and safe error mapping."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config.settings import Settings
from app.tools.image_exceptions import ImageProcessingError


def create_gemini_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """Create the single central Gemini chat model from validated settings."""
    if not settings.is_gemini_configured:
        raise ImageProcessingError(
            code="GEMINI_NOT_CONFIGURED",
            message="Gemini API key is not configured for the agent service.",
            status_code=503,
        )

    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        api_key=settings.gemini_api_key.get_secret_value(),
        temperature=0,
        timeout=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )


def bind_orchestrator_tools(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
) -> Any:
    """Bind the seven registered tools to the central Gemini model."""
    return model.bind_tools(list(tools))


def classify_gemini_error(exc: Exception) -> ImageProcessingError:
    """Map external Gemini/provider failures to safe, non-leaking structured API errors."""
    exc_name = type(exc).__name__.lower()
    raw_msg = str(exc).lower()

    if isinstance(exc, ImageProcessingError):
        return exc

    if isinstance(exc, TimeoutError) or "timeout" in exc_name or "deadline" in raw_msg:
        return ImageProcessingError(
            code="MODEL_TIMEOUT",
            message="The AI orchestration model timed out while processing the request.",
            status_code=504,
        )

    if any(
        token in raw_msg
        for token in (
            "api key not valid",
            "api_key_invalid",
            "invalid api key",
            "unauthenticated",
            "permission_denied",
            "401",
            "403",
        )
    ):
        return ImageProcessingError(
            code="MODEL_AUTH_FAILED",
            message="AI model authentication failed. Check server configuration.",
            status_code=502,
        )

    if any(
        token in raw_msg
        for token in ("quota", "rate limit", "resource_exhausted", "429")
    ):
        return ImageProcessingError(
            code="MODEL_QUOTA_EXCEEDED",
            message="AI model quota or rate limit was exceeded. Please retry later.",
            status_code=429,
        )

    if any(
        token in raw_msg or token in exc_name
        for token in ("connection", "network", "dns", "connecterror", "unavailable", "503")
    ):
        return ImageProcessingError(
            code="MODEL_UNAVAILABLE",
            message="The AI orchestration model is temporarily unreachable.",
            status_code=503,
        )

    return ImageProcessingError(
        code="MODEL_EXECUTION_FAILED",
        message="The AI orchestration model encountered an unexpected failure.",
        status_code=502,
    )
