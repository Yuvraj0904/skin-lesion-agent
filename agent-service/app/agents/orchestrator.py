"""Central Gemini orchestrator model configuration, bounded retry, and safe error mapping."""

from __future__ import annotations

import asyncio
import email.utils
import logging
import math
import random
import re
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config.settings import Settings
from app.tools.image_exceptions import ImageProcessingError

logger = logging.getLogger("agent_service.orchestrator")

_NON_RETRYABLE_QUOTA_MARKERS = (
    "exceeded your current quota",
    "insufficient quota",
    "quota exceeded",
    "daily limit",
    "per day",
    "billing",
    "check your plan",
)
_NON_RETRYABLE_ERROR_MARKERS = (
    "api key not valid",
    "api_key_invalid",
    "invalid api key",
    "unauthenticated",
    "permission_denied",
    "invalid argument",
    "invalid_argument",
    "model not found",
    "not_found",
    "malformed",
    "bad request",
)
_AUTH_ERROR_MARKERS = (
    "api key not valid",
    "api_key_invalid",
    "invalid api key",
    "unauthenticated",
    "permission_denied",
)
_NON_RETRYABLE_GRPC_STATUSES = frozenset(
    {
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "INVALID_ARGUMENT",
        "NOT_FOUND",
        "FAILED_PRECONDITION",
    }
)
_RETRYABLE_UNAVAILABLE_PHRASES = (
    "service unavailable",
    "temporarily unavailable",
    "server unavailable",
    "upstream unavailable",
    "model unavailable",
    "currently unavailable",
    "overloaded",
)
_RETRYABLE_RATE_LIMIT_PHRASES = (
    "rate limit",
    "rate_limit",
    "too many requests",
    "resource_exhausted",
)
_RETRYABLE_STATUS_CODES = frozenset({429, 503, 529})
_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})


def _model_uses_fixed_sampling(model_name: str) -> bool:
    """Detect Gemini models that ignore custom temperature without mutating model choice."""
    try:
        from langchain_google_genai.chat_models import (  # type: ignore[import-untyped]
            _uses_fixed_sampling_and_disallows_prefill,
        )

        return bool(_uses_fixed_sampling_and_disallows_prefill(model_name))
    except Exception:
        normalized = (model_name or "").strip().lower().removeprefix("models/")
        return normalized.startswith("gemini-3.5-flash-lite")


def create_gemini_chat_model(settings: Settings) -> ChatGoogleGenerativeAI:
    """Create the single central Gemini chat model from validated settings.

    Note on SDK retries: ``langchain-google-genai`` passes ``max_retries`` as
    ``HttpRetryOptions(attempts=max_retries)`` where ``0`` or ``1`` disables
    SDK-level retries. We explicitly pass ``max_retries=1`` so the single
    bounded retry loop in ``invoke_model_with_retry()`` owns attempt count,
    backoff, jitter, ``Retry-After``, deadline awareness, and cancellation.
    """
    if not settings.is_gemini_configured:
        raise ImageProcessingError(
            code="GEMINI_NOT_CONFIGURED",
            message="Gemini API key is not configured for the agent service.",
            status_code=503,
        )

    kwargs: dict[str, Any] = {
        "model": settings.gemini_model,
        "api_key": settings.gemini_api_key.get_secret_value(),
        "timeout": settings.gemini_timeout_seconds,
        "max_retries": 1,
    }
    if not _model_uses_fixed_sampling(settings.gemini_model):
        kwargs["temperature"] = 0

    return ChatGoogleGenerativeAI(**kwargs)


def bind_orchestrator_tools(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
) -> Any:
    """Bind the seven registered tools to the central Gemini model."""
    return model.bind_tools(list(tools))


def _extract_http_status(exc: BaseException) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and 100 <= val <= 599:
            return val
    response = getattr(exc, "response", None)
    if response is not None:
        val = getattr(response, "status_code", None)
        if isinstance(val, int) and not isinstance(val, bool) and 100 <= val <= 599:
            return val
    return None


def _extract_structured_status_name(exc: BaseException) -> str | None:
    raw = getattr(exc, "status", None)
    if isinstance(raw, str):
        cleaned = raw.strip().upper()
        if cleaned:
            return cleaned
    return None


def _has_status_code_token(text: str, codes: frozenset[int]) -> bool:
    """Match HTTP status codes as standalone tokens, never inside IDs like ``req-404`` or ``404123``."""
    code_alt = "|".join(str(code) for code in sorted(codes))
    pattern = rf"(?<![A-Za-z0-9_-])(?:{code_alt})(?![A-Za-z0-9_-])"
    return bool(re.search(pattern, text))


def extract_retry_after_seconds(
    exc: BaseException,
    *,
    max_delay_seconds: float | None = None,
) -> float | None:
    """Extract a validated, non-negative, finite ``Retry-After`` delay (seconds or HTTP-date).

    Returns ``None`` for missing, empty, malformed, negative, or non-finite values.
    Does **not** clamp valid server-requested delays to a shorter duration so callers
    can skip retrying instead of retrying earlier than requested.
    """
    _ = max_delay_seconds  # Retained for backwards compatibility; callers enforce upper bounds.
    headers = getattr(exc, "headers", None)
    if headers is None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
    if not headers or not hasattr(headers, "get"):
        return None

    raw_val: Any = None
    for key in ("retry-after", "Retry-After"):
        candidate = headers.get(key)
        if candidate is not None:
            raw_val = candidate
            break
    if raw_val is None and hasattr(headers, "items"):
        for header_key, header_val in headers.items():
            if isinstance(header_key, str) and header_key.lower() == "retry-after" and header_val is not None:
                raw_val = header_val
                break

    if raw_val is None or isinstance(raw_val, (bool, list, tuple, dict, set)):
        return None

    text = str(raw_val).strip()
    if not text:
        return None

    delay: float | None = None
    if "_" not in text:
        try:
            delay = float(text)
        except ValueError:
            delay = None

    if delay is None:
        try:
            dt = email.utils.parsedate_to_datetime(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delay = (dt - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None

    if not math.isfinite(delay) or delay < 0.0:
        return None

    return 0.0 if delay == 0.0 else delay


def is_retryable_gemini_error(exc: BaseException) -> bool:
    """Return True strictly for transient provider/network failures safe to retry.

    Prefers structured HTTP/gRPC status metadata over message matching and never
    treats unrelated numeric IDs or generic phrases (e.g. ``feature unavailable``)
    as transient upstream failures. Never retries auth failures (401/403), invalid
    requests/models (400/404/422), domain ``ImageProcessingError``s, timeouts,
    cancellation, or exhausted/daily/billing 429 quotas.
    """
    if isinstance(exc, (ImageProcessingError, asyncio.CancelledError, TimeoutError)):
        return False

    status_code = _extract_http_status(exc)
    grpc_status = _extract_structured_status_name(exc)
    raw_msg = str(exc).lower()
    exc_name = type(exc).__name__.lower()

    # Always reject permanent/daily/billing quota exhaustion even when status_code == 429.
    if any(marker in raw_msg for marker in _NON_RETRYABLE_QUOTA_MARKERS):
        return False

    if any(marker in raw_msg for marker in _NON_RETRYABLE_ERROR_MARKERS):
        return False

    if status_code is not None:
        if status_code in _NON_RETRYABLE_STATUS_CODES:
            return False
        if status_code in _RETRYABLE_STATUS_CODES:
            return True
        return False

    if grpc_status is not None:
        if grpc_status in _NON_RETRYABLE_GRPC_STATUSES:
            return False
        if grpc_status in ("UNAVAILABLE", "RESOURCE_EXHAUSTED"):
            return True

    if _has_status_code_token(raw_msg, _NON_RETRYABLE_STATUS_CODES):
        return False

    if _has_status_code_token(raw_msg, _RETRYABLE_STATUS_CODES):
        return True

    if any(phrase in raw_msg for phrase in _RETRYABLE_UNAVAILABLE_PHRASES):
        return True

    if any(phrase in raw_msg for phrase in _RETRYABLE_RATE_LIMIT_PHRASES):
        return True

    if isinstance(exc, ConnectionError):
        return True

    if any(token in exc_name for token in ("connecterror", "connecttimeout", "readtimeout", "networkerror")):
        return True

    return False


def classify_gemini_error(exc: Exception) -> ImageProcessingError:
    """Map external Gemini/provider failures to safe, non-leaking structured API errors."""
    exc_name = type(exc).__name__.lower()
    raw_msg = str(exc).lower()
    status_code = _extract_http_status(exc)
    grpc_status = _extract_structured_status_name(exc)

    if isinstance(exc, ImageProcessingError):
        return exc

    if isinstance(exc, TimeoutError) or "timeout" in exc_name or "deadline" in raw_msg:
        return ImageProcessingError(
            code="MODEL_TIMEOUT",
            message="The AI orchestration model timed out while processing the request.",
            status_code=504,
        )

    if (
        status_code in (401, 403)
        or (
            status_code is None
            and (
                grpc_status in ("UNAUTHENTICATED", "PERMISSION_DENIED")
                or _has_status_code_token(raw_msg, frozenset({401, 403}))
            )
        )
        or any(token in raw_msg for token in _AUTH_ERROR_MARKERS)
    ):
        return ImageProcessingError(
            code="MODEL_AUTH_FAILED",
            message="AI model authentication failed. Check server configuration.",
            status_code=502,
        )

    if (
        status_code == 429
        or (
            status_code is None
            and (
                grpc_status == "RESOURCE_EXHAUSTED"
                or _has_status_code_token(raw_msg, frozenset({429}))
            )
        )
        or any(token in raw_msg for token in ("quota", "rate limit", "rate_limit", "resource_exhausted"))
    ):
        return ImageProcessingError(
            code="MODEL_QUOTA_EXCEEDED",
            message="AI model quota or rate limit was exceeded. Please retry later.",
            status_code=429,
        )

    if status_code in _NON_RETRYABLE_STATUS_CODES:
        return ImageProcessingError(
            code="MODEL_EXECUTION_FAILED",
            message="The AI orchestration model encountered an unexpected failure.",
            status_code=502,
        )

    if (
        status_code in (503, 529)
        or (
            status_code is None
            and (
                grpc_status == "UNAVAILABLE"
                or _has_status_code_token(raw_msg, frozenset({503, 529}))
            )
        )
        or isinstance(exc, ConnectionError)
        or any(phrase in raw_msg for phrase in _RETRYABLE_UNAVAILABLE_PHRASES)
        or any(token in raw_msg or token in exc_name for token in ("connection", "network", "dns", "connecterror"))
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


async def invoke_model_with_retry(
    bound_model: Any,
    messages: list[Any],
    *,
    config: Any,
    request_id: str,
    per_call_timeout_seconds: float,
    max_retries: int,
    base_delay_seconds: float = 1.0,
    max_delay_seconds: float = 8.0,
    workflow_deadline: float | None = None,
    sleep_fn: Callable[[float], Any] = asyncio.sleep,
    jitter_fn: Callable[[float], float] | None = None,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> tuple[Any, int]:
    """Invoke a single LLM turn with bounded, deadline-aware transient retries.

    Returns ``(response, retry_count)``. Propagates ``asyncio.CancelledError`` immediately
    and never sleeps past ``workflow_deadline``.
    """
    bounded_retries = max(0, int(max_retries))
    parsed_base = float(base_delay_seconds)
    parsed_max = float(max_delay_seconds)
    safe_base = parsed_base if math.isfinite(parsed_base) and parsed_base >= 0.0 else 0.0
    safe_max = parsed_max if math.isfinite(parsed_max) and parsed_max >= 0.0 else 0.0
    compute_jitter = jitter_fn or (lambda cap: random.uniform(0.0, cap))

    for attempt in range(bounded_retries + 1):
        call_timeout = float(per_call_timeout_seconds)
        if workflow_deadline is not None:
            remaining = workflow_deadline - monotonic_fn()
            if remaining <= 0.0:
                raise TimeoutError("Workflow execution deadline reached before model call.")
            call_timeout = min(call_timeout, remaining)

        try:
            response = await asyncio.wait_for(
                bound_model.ainvoke(messages, config=config),
                timeout=call_timeout,
            )
            return response, attempt
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            can_retry = attempt < bounded_retries and is_retryable_gemini_error(exc)
            if not can_retry:
                raise

            retry_after = extract_retry_after_seconds(exc)
            if retry_after is not None:
                if retry_after > safe_max:
                    logger.warning(
                        "Skipping Gemini retry; Retry-After exceeds configured maximum delay",
                        extra={
                            "context": {
                                "request_id": request_id,
                                "attempt": attempt + 1,
                                "max_retries": bounded_retries,
                                "retry_after_seconds": round(retry_after, 3),
                                "max_delay_seconds": round(safe_max, 3),
                            }
                        },
                    )
                    raise
                delay = retry_after
            else:
                exp_cap = min(safe_max, safe_base * (2 ** attempt))
                jitter_val = float(compute_jitter(exp_cap * 0.5))
                if not math.isfinite(jitter_val):
                    jitter_val = 0.0
                # Equal jitter guarantees bounded spacing without synchronized retry storms.
                delay = (exp_cap * 0.5) + max(0.0, min(exp_cap * 0.5, jitter_val))

            if workflow_deadline is not None:
                remaining_after_err = workflow_deadline - monotonic_fn()
                if remaining_after_err <= 0.0:
                    logger.warning(
                        "Skipping Gemini retry; workflow deadline already reached",
                        extra={
                            "context": {
                                "request_id": request_id,
                                "attempt": attempt + 1,
                                "max_retries": bounded_retries,
                                "delay_seconds": round(delay, 3),
                                "remaining_seconds": 0.0,
                            }
                        },
                    )
                    raise TimeoutError("Workflow deadline reached during retry backoff.") from exc
                if delay >= remaining_after_err:
                    logger.warning(
                        "Skipping Gemini retry; workflow deadline would be exceeded",
                        extra={
                            "context": {
                                "request_id": request_id,
                                "attempt": attempt + 1,
                                "max_retries": bounded_retries,
                                "delay_seconds": round(delay, 3),
                                "remaining_seconds": round(remaining_after_err, 3),
                            }
                        },
                    )
                    if retry_after is not None:
                        raise
                    raise TimeoutError("Workflow deadline reached during retry backoff.") from exc

            logger.warning(
                "Retrying transient Gemini failure",
                extra={
                    "context": {
                        "request_id": request_id,
                        "attempt": attempt + 1,
                        "max_retries": bounded_retries,
                        "error_code": classify_gemini_error(exc).code,
                        "delay_seconds": round(delay, 3),
                    }
                },
            )
            await sleep_fn(delay)

    raise RuntimeError("Unreachable retry loop termination.")
