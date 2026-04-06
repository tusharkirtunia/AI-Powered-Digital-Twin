"""Application settings loaded from environment variables."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Digital Twin Health"
    environment: str = "development"
    database_url: str = Field(
        default="postgresql+asyncpg://dtuser:dtpass123@localhost:5432/digitaltwin",
        alias="DATABASE_URL",
    )
    redis_url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")
    secret_key: str = Field(default="change-me-in-production-32-chars-min", alias="SECRET_KEY")
    algorithm: str = Field(default="HS256", alias="ALGORITHM")
    access_token_expire_minutes: int = Field(default=60, alias="ACCESS_TOKEN_EXPIRE_MINUTES")
    ml_models_path: str = Field(default="ml/models", alias="ML_MODELS_PATH")
    frontend_url: str = Field(default="http://localhost:3000", alias="FRONTEND_URL")
    max_vitals_batch: int = Field(default=1000, alias="MAX_VITALS_BATCH")
    anomaly_zscore_threshold: float = Field(default=2.5, alias="ANOMALY_ZSCORE_THRESHOLD")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    @property
    def async_database_url(self) -> str:
        return self.database_url


settings = Settings()
