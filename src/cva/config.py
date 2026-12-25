"""Application configuration loaded from environment variables / .env."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Data paths
    raw_data_dir: Path = Path("data/raw")
    reviews_file: str = "Grocery_and_Gourmet_Food.jsonl.gz"
    meta_file: str = "meta_Grocery_and_Gourmet_Food.jsonl.gz"
    cache_dir: Path = Path("data/cache")

    # Privacy / hashing (salt for one-way user_id hashing during dedup; raw user_id is never stored)
    user_hash_salt: str = Field(default="dev-only-change-me-in-env")

    # PostgreSQL + pgvector
    postgres_host: str = "localhost"
    postgres_port: int = 5433
    postgres_db: str = "consumer_voice"
    postgres_user: str = "cva_user"
    postgres_password: str = "cva_local_dev_password"

    # Product selection (Phase 1)
    target_product_count: int = Field(default=30, ge=1, le=500)
    min_review_months: int = Field(default=24, ge=1)
    min_total_reviews: int = Field(default=150, ge=1)
    min_negative_reviews: int = Field(default=15, ge=0)
    max_per_brand: int = Field(default=2, ge=1)

    # LLM & embedding providers (Phase 2+)
    llm_provider: str = "gemini"
    embedding_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    gemini_api_key: str = ""
    openai_api_key: str = ""

    # openFDA (Phase 5)
    openfda_api_key: str = ""

    # Detection thresholds (Phase 4)
    alert_min_count: int = Field(default=5, ge=1)
    alert_min_relative_rise: float = Field(default=0.50, ge=0.0)
    alert_min_share_delta: float = Field(default=0.05, ge=0.0)
    alert_baseline_months: int = Field(default=3, ge=1)

    # API / Auth / UI (Phase 8)
    api_base_url: str = "http://localhost:8000"
    jwt_secret: str = Field(default="")
    jwt_expire_minutes: int = Field(default=480, ge=5)
    viewer_email: str = "viewer@example.com"
    viewer_password: str = ""
    approver_email: str = "approver@example.com"
    approver_password: str = ""

    @property
    def sqlalchemy_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def reviews_path(self) -> Path:
        return self.raw_data_dir / self.reviews_file

    @property
    def meta_path(self) -> Path:
        return self.raw_data_dir / self.meta_file

    @property
    def database_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


def get_settings() -> Settings:
    return Settings()
