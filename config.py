"""
Application configuration via pydantic-settings.

All settings are loaded from environment variables or .env file.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
import os
import dotenv


class Settings(BaseSettings):
    """Global application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Data layer ──────────────────────────────────────────────
    DATA_CACHE_DIR: str = ".cache/data"
    CACHE_EXPIRY_HOURS: int = 24
    DEFAULT_START_DATE: str = "2020-01-01"

    # ── OpenAI ──────────────────────────────────────────────────
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL: str = "gpt-4.1-mini"

    # ── GS Quant (optional) ────────────────────────────────────
    GS_QUANT_CLIENT_ID: str | None = os.getenv("GS_QUANT_CLIENT_ID")
    GS_QUANT_CLIENT_SECRET: str | None = os.getenv("GS_QUANT_CLIENT_SECRET")
    GS_QUANT_ENV: str = os.getenv("GS_QUANT_ENV", "prod")

    # ── FRED (optional) ────────────────────────────────────────
    FRED_API_KEY: str = os.getenv("FRED_API_KEY")

    # ── Logging ────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"

    # ── Server ─────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    @property
    def cache_path(self) -> Path:
        p = Path(self.DATA_CACHE_DIR)
        p.mkdir(parents=True, exist_ok=True)
        return p


settings = Settings()
