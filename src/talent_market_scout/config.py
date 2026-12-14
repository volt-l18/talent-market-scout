"""Runtime configuration loaded from environment / .env."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings for the Talent Market Scout Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM configuration
    llm_provider: str | None = Field(default=None, alias="LLM_PROVIDER")
    llm_model: str | None = Field(default=None, alias="LLM_MODEL")
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")

    # Adzuna API
    adzuna_app_id: str | None = Field(default=None, alias="ADZUNA_APP_ID")
    adzuna_app_key: str | None = Field(default=None, alias="ADZUNA_APP_KEY")
    adzuna_default_country: str = Field(default="in", alias="ADZUNA_DEFAULT_COUNTRY")

    # Agent tuning
    min_postings_threshold: int = Field(default=15, alias="MIN_POSTINGS_THRESHOLD", ge=1)
    max_search_retries: int = Field(default=2, alias="MAX_SEARCH_RETRIES", ge=0, le=5)
    analysis_batch_size: int = Field(default=50, alias="ANALYSIS_BATCH_SIZE", ge=10, le=200)
    request_timeout_seconds: float = Field(default=15.0, alias="REQUEST_TIMEOUT_SECONDS", gt=1.0)

    def resolve_provider(self) -> str:
        """Pick explicitly configured provider, otherwise first key present."""
        if self.llm_provider:
            return self.llm_provider.strip().lower()
        if self.google_api_key:
            return "gemini"
        if self.openai_api_key:
            return "openai"
        if self.anthropic_api_key:
            return "anthropic"
        raise ValueError(
            "No LLM API key configured. Set GOOGLE_API_KEY, OPENAI_API_KEY, or "
            "ANTHROPIC_API_KEY in your .env file."
        )


def load_settings() -> Settings:
    return Settings()
