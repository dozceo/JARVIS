"""Runtime configuration, loaded from environment / .env.

All secrets and tunables live here so nothing is hard-coded in logic modules.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings.

    Note on the model name: there is no public "Gemini 3.5 Flash". The default
    below is a real, current Flash model and is fully overridable via the
    ``GEMINI_MODEL`` env var — swap it the day a newer Flash ships.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- LLM ---
    gemini_api_key: str = Field(default="", description="Google GenAI API key.")
    gemini_model: str = Field(default="gemini-1.5-flash")
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_timeout_s: float = Field(default=30.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    # --- Firestore ---
    gcp_project_id: str = Field(default="")
    firestore_emulator_host: str | None = Field(default=None)

    # --- Resilience ---
    io_max_retries: int = Field(default=3, ge=0)
    io_backoff_base_s: float = Field(default=0.5, gt=0)
    io_timeout_s: float = Field(default=10.0, gt=0)
    cache_ttl_s: int = Field(default=300, ge=0)
    breaker_fail_threshold: int = Field(default=5, ge=1)
    breaker_reset_s: float = Field(default=30.0, gt=0)

    # --- Safety ---
    sandbox_docker_enabled: bool = Field(default=False)
    sandbox_docker_image: str = Field(default="python:3.12-slim")
    sandbox_wall_timeout_s: float = Field(default=5.0, gt=0)
    sandbox_mem_limit: str = Field(default="128m")
    sandbox_cpus: str = Field(default="0.5")


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
