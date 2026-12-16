import logging
from functools import lru_cache

from pydantic import (
    AliasChoices,
    Field,
    NonNegativeInt,
    PositiveInt,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: SecretStr = SecretStr(
        "postgresql+psycopg://postgres:postgres@localhost:5432/sales_assist_bravo"
    )
    embedding_base_url: str = "http://127.0.0.1:1234/v1"
    embedding_api_key: SecretStr = SecretStr("lm-studio")
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: PositiveInt = 1536
    supabase_url: str = ""
    supabase_anon_key: SecretStr = SecretStr("")
    supabase_service_role_key: SecretStr = SecretStr("")
    supabase_pdf_bucket: str = "filings"

    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = Field(
        default="http://127.0.0.1:1234/v1",
        validation_alias=AliasChoices("openai_base_url", "base_url"),
    )
    openai_model: str = Field(
        default="qwen/qwen3-1.7b",
        validation_alias=AliasChoices("openai_model", "primary_model"),
    )
    fallback_model: str = Field(default_factory=lambda data: data["openai_model"])
    analysis_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    sec_user_agent: str = "Bravo Capital Document Copilot research"

    # LangSmith
    langchain_tracing_v2: bool = Field(
        default=True,
        validation_alias=AliasChoices("langsmith_tracing_v2", "langsmith_tracing", "langchain_tracing_v2"),
    )
    langchain_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("langsmith_api_key", "langchain_api_key"),
    )
    langchain_project: str = Field(
        default="sales-assist-bravo",
        validation_alias=AliasChoices("langsmith_project", "langchain_project"),
    )

    # Application
    app_env: str = "development"
    log_level: str = "INFO"
    rate_limit: str = "20/minute"
    cache_ttl_seconds: PositiveInt = 300
    max_retries: NonNegativeInt = 3

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("database_url")
    @classmethod
    def normalize_database_url(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        if raw.startswith("postgresql://"):
            return SecretStr("postgresql+psycopg://" + raw[len("postgresql://") :])
        if raw.startswith("postgres://"):
            return SecretStr("postgresql+psycopg://" + raw[len("postgres://") :])
        return value

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in logging.getLevelNamesMapping():
            raise ValueError("Unknown logging level")
        return level

    @model_validator(mode="after")
    def validate_production_configuration(self) -> "Settings":
        if not self.is_production:
            return self

        missing: list[str] = []
        database_url = self.database_url.get_secret_value().strip()
        if not database_url or database_url == (
            "postgresql+psycopg://postgres:postgres@localhost:5432/sales_assist_bravo"
        ):
            missing.append("DATABASE_URL")
        if not self.supabase_url.strip():
            missing.append("SUPABASE_URL")
        if not self.supabase_anon_key.get_secret_value().strip():
            missing.append("SUPABASE_ANON_KEY")
        if not self.supabase_service_role_key.get_secret_value().strip():
            missing.append("SUPABASE_SERVICE_ROLE_KEY")
        if not self.supabase_pdf_bucket.strip():
            missing.append("SUPABASE_PDF_BUCKET")

        if missing:
            raise ValueError(
                "Missing required production configuration: " + ", ".join(missing)
            )
        return self

    @property
    def base_url(self) -> str:
        return self.openai_base_url

    @property
    def primary_model(self) -> str:
        return self.openai_model

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    """Load settings once per process."""
    return Settings()
