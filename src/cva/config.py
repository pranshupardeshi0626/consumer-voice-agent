"""Application configuration loaded from environment variables / .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import quote

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DbRole = Literal["api", "worker", "mcp"]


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
    postgres_password: str = ""
    # Limited logins used at runtime. The postgres_user above is only for migrations and admin.
    api_db_password: str = ""
    worker_db_password: str = ""
    mcp_db_password: str = ""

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
    # Hard stop on estimated paid-rate spend per UTC day, across every AI feature
    llm_daily_budget_usd: float = Field(default=1.0, ge=0.0)

    # openFDA (Phase 5)
    openfda_api_key: str = ""

    # Detection thresholds (Phase 4)
    alert_min_count: int = Field(default=5, ge=1)
    alert_min_relative_rise: float = Field(default=0.50, ge=0.0)
    alert_min_share_delta: float = Field(default=0.05, ge=0.0)
    alert_baseline_months: int = Field(default=3, ge=1)
    alert_safety_min_count: int = Field(default=1, ge=1)
    alert_min_tag_coverage: float = Field(default=0.95, ge=0.0, le=1.0)

    # Customer photos are only downloaded from these hosts (comma-separated)
    photo_allowed_hosts: str = "m.media-amazon.com,images-na.ssl-images-amazon.com"

    # Integrations. Each stays off until its values are set.
    webhook_secret: str = ""
    slack_webhook_url: str = ""
    app_url: str = ""

    # API / Auth / UI (Phase 8)
    api_base_url: str = "http://localhost:8000"
    jwt_secret: str = Field(default="")
    jwt_expire_minutes: int = Field(default=480, ge=5)
    viewer_email: str = "viewer@example.com"
    viewer_password: str = ""
    approver_email: str = "approver@example.com"
    approver_password: str = ""

    def as_role(self, role: DbRole) -> Settings:
        """Return settings that connect as a limited database role (cva_api, cva_worker, cva_mcp)."""
        password = getattr(self, f"{role}_db_password")
        if not password:
            raise RuntimeError(
                f"{role.upper()}_DB_PASSWORD is not set. "
                "Run scripts/setup_env.py, then scripts/migrate.py."
            )
        return self.model_copy(
            update={"postgres_user": f"cva_{role}", "postgres_password": password}
        )

    @model_validator(mode="after")
    def _check_integrations(self) -> Settings:
        if self.webhook_secret and len(self.webhook_secret) < 32:
            raise ValueError("WEBHOOK_SECRET must be at least 32 characters")
        if self.slack_webhook_url and not self.slack_webhook_url.startswith("https://"):
            raise ValueError("SLACK_WEBHOOK_URL must start with https://")
        return self

    @property
    def _db_location(self) -> str:
        return (
            f"{quote(self.postgres_user, safe='')}:{quote(self.postgres_password, safe='')}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sqlalchemy_url(self) -> str:
        return f"postgresql+psycopg://{self._db_location}"

    @property
    def reviews_path(self) -> Path:
        return self.raw_data_dir / self.reviews_file

    @property
    def meta_path(self) -> Path:
        return self.raw_data_dir / self.meta_file

    @property
    def database_url(self) -> str:
        return f"postgresql://{self._db_location}"


def get_settings() -> Settings:
    return Settings()
