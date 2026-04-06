"""Application-wide configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(default="IntelliChat")
    app_env: str = Field(default="development")
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    database_url: str = Field(default="sqlite:///./intellichat.db")

    model_artifacts_dir: str = Field(default="app/ml/artifacts")
    confidence_high_threshold: float = Field(default=0.75)
    confidence_mid_threshold: float = Field(default=0.45)
    max_sequence_length: int = Field(default=50)
    vocab_size: int = Field(default=3000)

    api_host: str = Field(default="0.0.0.0")  # nosec B104 — configurable via env in production
    api_port: int = Field(default=8000)


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()
