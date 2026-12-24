"""Application configuration, loaded exclusively from environment variables.

Fails fast (at import time) with a clear error if a required variable is missing,
rather than letting the app start in a half-configured state.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Final

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# chunks.embedding's pgvector width. Changing this is a breaking schema change for
# existing embeddings - it requires a new migration that adds a new vector column
# (or table) and bumps chunks.index_version, never an in-place ALTER of this one.
EMBEDDING_DIMENSIONS: Final[int] = 1536


class Settings(BaseSettings):
    """All runtime configuration for the API server and Celery workers."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    env: str = Field(default="development", alias="ENV")
    app_name: str = Field(default="rag-platform", alias="APP_NAME")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Required: no defaults. Missing values raise a validation error at startup.
    database_url: str = Field(alias="DATABASE_URL")
    migration_database_url: str = Field(alias="MIGRATION_DATABASE_URL")
    redis_url: str = Field(alias="REDIS_URL")

    cors_origins: str = Field(default="", alias="CORS_ORIGINS")

    # The dashboard's exact origin. Doubles as the CORS allowlist (credentialed)
    # and the only Origin accepted on state-changing requests (see app.core.csrf).
    dashboard_origin: str = Field(default="http://localhost:5173", alias="DASHBOARD_ORIGIN")

    # Secure cookies require HTTPS, which local dev does not have. Only ever set
    # this false for local development.
    session_cookie_secure: bool = Field(default=True, alias="SESSION_COOKIE_SECURE")

    @property
    def cors_origins_list(self) -> list[str]:
        """CORS_ORIGINS as a parsed list, splitting the comma-separated env value."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Cached Settings instance. pydantic-settings raises ValidationError (fail fast)
    if a required env var is missing, with a message naming the missing field(s).
    """
    return Settings()  # type: ignore[call-arg]
