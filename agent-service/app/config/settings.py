"""Centralized, validated environment configuration for the agent service."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

PLACEHOLDER_GEMINI_KEYS = frozenset({"your_gemini_api_key_here", "changeme", "placeholder"})
ALLOWED_ENVIRONMENTS = frozenset({"development", "test", "production"})
ALLOWED_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR"})


class ConfigurationError(RuntimeError):
    """Raised when mandatory configuration variables are missing or invalid."""


def _validate_strict_origin(raw_origin: str) -> str:
    """Validate that an allowed CORS origin has scheme+host(+port) only."""
    origin = raw_origin.strip()
    parsed = urlparse(origin)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid origin URL in ALLOWED_ORIGINS: {origin}")
    if parsed.username or parsed.password:
        raise ValueError("ALLOWED_ORIGINS entries must not contain credentials.")
    if parsed.query or "?" in origin:
        raise ValueError("ALLOWED_ORIGINS entries must not contain query strings.")
    if parsed.fragment or "#" in origin:
        raise ValueError("ALLOWED_ORIGINS entries must not contain URL fragments.")
    if parsed.path not in ("", "/") or origin.endswith("/"):
        raise ValueError("ALLOWED_ORIGINS entries must not contain a path or trailing slash.")

    return f"{parsed.scheme}://{parsed.netloc}"


class Settings(BaseModel):
    """Validated service settings loaded from environment variables."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    environment: Literal["development", "test", "production"] = "development"
    host: str = Field(default="0.0.0.0", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)

    gemini_api_key: SecretStr = Field(..., min_length=1)
    gemini_model: str = Field(..., min_length=1)

    allowed_origins: tuple[str, ...] = Field(..., min_length=1)

    storage_type: Literal["local"] = "local"
    storage_local_dir: str = Field(..., min_length=1)

    max_upload_size_mb: int = Field(default=10, ge=1, le=50)
    max_multipart_overhead_bytes: int = Field(default=65536, ge=0, le=1048576)
    # Ordinary and image-processing / direct-comparison endpoint timeout (30s)
    request_timeout_seconds: int = Field(default=30, ge=1, le=300)
    # Dedicated total workflow timeout for multi-step LangGraph /agent/analyze calls
    agent_request_timeout_seconds: int = Field(default=90, ge=1, le=300)
    rate_limit_requests_per_minute: int = Field(default=60, ge=1, le=10000)
    rate_limit_max_clients: int = Field(default=10000, ge=10, le=100000)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Centralized image-processing limits and bounded worker pool
    image_min_dimension: int = Field(default=16, ge=1, le=512)
    image_max_dimension: int = Field(default=4096, ge=64, le=16384)
    image_max_pixels: int = Field(default=16_000_000, ge=4096, le=100_000_000)
    image_preprocess_max_dimension: int = Field(default=1024, ge=64, le=4096)
    image_processing_max_workers: int = Field(default=2, ge=1, le=16)
    image_processing_max_queue: int = Field(default=4, ge=0, le=64)

    # Phase 4 Agentic AI orchestration settings
    internal_service_token: SecretStr | None = None
    ml_artifact_dir: str | None = None
    ml_gemini_explanations: bool = False
    ml_metadata_sha256: str | None = None
    agent_max_tool_iterations: int = Field(default=8, ge=1, le=20)
    agent_recursion_limit: int = Field(default=24, ge=4, le=60)
    # Per-invocation Gemini timeout (clamped against remaining agent_request_timeout_seconds)
    gemini_timeout_seconds: float = Field(default=35.0, ge=1.0, le=120.0)
    # Number of bounded retries AFTER the initial attempt for transient 503/429/network errors
    # (SDK internal retries are explicitly disabled via max_retries=1 to prevent stacking).
    gemini_max_retries: int = Field(default=2, ge=0, le=3)
    gemini_retry_base_delay_seconds: float = Field(default=1.0, ge=0.0, le=15.0)
    gemini_retry_max_delay_seconds: float = Field(default=8.0, ge=0.0, le=30.0)

    # Configurable computational quality heuristics (not clinically validated thresholds)
    image_blur_threshold: float = Field(default=100.0, gt=0)
    image_blur_warning_threshold: float = Field(default=200.0, gt=0)
    image_brightness_dark_threshold: float = Field(default=55.0, ge=0, lt=255)
    image_brightness_bright_threshold: float = Field(default=205.0, gt=0, le=255)
    image_underexposed_ratio_threshold: float = Field(default=0.15, gt=0, le=1.0)
    image_overexposed_ratio_threshold: float = Field(default=0.15, gt=0, le=1.0)
    image_illumination_std_threshold: float = Field(default=35.0, gt=0)
    image_illumination_range_threshold: float = Field(default=85.0, gt=0)

    @field_validator("gemini_api_key")
    @classmethod
    def validate_gemini_key_not_blank(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if not raw:
            raise ValueError("GEMINI_API_KEY must not be empty.")
        return SecretStr(raw)

    @field_validator("gemini_model")
    @classmethod
    def validate_gemini_model(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("GEMINI_MODEL must not be empty.")
        return cleaned

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def parse_allowed_origins(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, str):
            items = [origin.strip() for origin in value.split(",") if origin.strip()]
        elif isinstance(value, (list, tuple)):
            items = [str(origin).strip() for origin in value if str(origin).strip()]
        else:
            raise ValueError("ALLOWED_ORIGINS must be a comma-separated list of URLs.")

        if not items:
            raise ValueError("ALLOWED_ORIGINS must contain at least one origin URL.")

        return tuple(_validate_strict_origin(origin) for origin in items)

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> str:
        normalized = str(value).strip().upper()
        if normalized not in ALLOWED_LOG_LEVELS:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(ALLOWED_LOG_LEVELS)}.")
        return normalized

    @field_validator("environment", mode="before")
    @classmethod
    def normalize_environment(cls, value: object) -> str:
        normalized = str(value).strip().lower()
        if normalized not in ALLOWED_ENVIRONMENTS:
            raise ValueError(f"ENVIRONMENT must be one of {sorted(ALLOWED_ENVIRONMENTS)}.")
        return normalized

    @model_validator(mode="after")
    def validate_image_setting_invariants(self) -> Settings:
        if self.image_min_dimension > self.image_max_dimension:
            raise ValueError("IMAGE_MIN_DIMENSION must be less than or equal to IMAGE_MAX_DIMENSION.")
        if self.image_blur_threshold > self.image_blur_warning_threshold:
            raise ValueError(
                "IMAGE_BLUR_THRESHOLD must be less than or equal to IMAGE_BLUR_WARNING_THRESHOLD."
            )
        if self.image_brightness_dark_threshold >= self.image_brightness_bright_threshold:
            raise ValueError(
                "IMAGE_BRIGHTNESS_DARK_THRESHOLD must be strictly less than "
                "IMAGE_BRIGHTNESS_BRIGHT_THRESHOLD."
            )
        return self

    @field_validator("internal_service_token", mode="before")
    @classmethod
    def normalize_internal_service_token(cls, value: object) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    @property
    def is_internal_auth_configured(self) -> bool:
        if self.internal_service_token is None:
            return False
        raw = self.internal_service_token.get_secret_value().strip()
        return bool(raw)

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_gemini_configured(self) -> bool:
        raw_key = self.gemini_api_key.get_secret_value().strip().lower()
        return bool(raw_key) and raw_key not in PLACEHOLDER_GEMINI_KEYS

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def max_request_bytes(self) -> int:
        return self.max_upload_bytes + self.max_multipart_overhead_bytes


def load_settings(
    env_mapping: dict[str, str] | None = None,
    *,
    env_file: Path | str | None = ".env",
) -> Settings:
    """Load and validate service settings, failing cleanly when mandatory vars are missing."""
    merged_env: dict[str, str] = {}

    if env_mapping is not None:
        merged_env = dict(env_mapping)
    else:
        if env_file is not None and Path(env_file).is_file():
            file_values = dotenv_values(env_file)
            for key, value in file_values.items():
                if value is not None:
                    merged_env[key] = value
        # Real process environment variables override .env file entries
        merged_env.update(os.environ)

    mandatory_keys = (
        "ENVIRONMENT",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "ALLOWED_ORIGINS",
        "STORAGE_TYPE",
        "STORAGE_LOCAL_DIR",
    )
    missing = [key for key in mandatory_keys if not merged_env.get(key, "").strip()]
    if missing:
        raise ConfigurationError(
            f"Missing mandatory environment variable(s): {', '.join(missing)}"
        )

    normalized_input = {
        key.lower(): value for key, value in merged_env.items() if key is not None
    }

    try:
        settings = Settings.model_validate(normalized_input)
    except ValidationError as exc:
        # Format validation issues cleanly without exposing secret field values
        field_errors = []
        for err in exc.errors():
            location = ".".join(str(part) for part in err["loc"])
            field_errors.append(f"{location}: {err['msg']}")
        raise ConfigurationError(
            f"Invalid agent-service configuration: {' | '.join(field_errors)}"
        ) from exc

    if settings.is_production and not settings.is_gemini_configured:
        raise ConfigurationError(
            "GEMINI_API_KEY must be set to a real API key (not a placeholder) in production."
        )

    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor for runtime use."""
    return load_settings()
