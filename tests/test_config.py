import pytest
from pydantic import ValidationError

from app.config import get_settings


def test_settings_load_from_environment(monkeypatch, clean_settings_env) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "lm-studio")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("CACHE_TTL_SECONDS", "300")
    get_settings.cache_clear()

    settings = get_settings()

    assert settings.openai_base_url == "http://localhost:1234/v1"
    assert settings.openai_model == "test-model"
    assert settings.openai_api_key.get_secret_value() == "lm-studio"


def test_invalid_cache_ttl_is_rejected(monkeypatch, clean_settings_env) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("CACHE_TTL_SECONDS", "0")
    get_settings.cache_clear()

    with pytest.raises(ValidationError):
        get_settings()


def test_legacy_settings_and_secret_display(monkeypatch, clean_settings_env):
    from app.config import Settings

    monkeypatch.setenv("BASE_URL", "http://localhost:2222/v1")
    monkeypatch.setenv("PRIMARY_MODEL", "local-model")
    settings = Settings(openai_api_key="sample-secret", langchain_api_key="other-secret")
    assert settings.base_url == settings.openai_base_url == "http://localhost:2222/v1"
    assert settings.primary_model == settings.openai_model == "local-model"
    assert "sample-secret" not in repr(settings)
    assert "other-secret" not in repr(settings)


def test_local_defaults_and_secret_masking(clean_settings_env) -> None:
    from app.config import Settings

    settings = Settings(embedding_api_key="embed-secret")

    assert settings.database_url.get_secret_value().endswith("/sales_assist_bravo")
    assert settings.embedding_base_url == "http://127.0.0.1:1234/v1"
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_dimensions == 1536
    assert settings.supabase_pdf_bucket == "filings"
    assert settings.supabase_service_role_key.get_secret_value() == ""
    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.rate_limit == "20/minute"
    assert settings.cache_ttl_seconds == 300
    assert settings.max_retries == 3
    assert "postgres:postgres" not in repr(settings)
    assert "embed-secret" not in repr(settings)


def test_embedding_dimensions_must_be_positive(clean_settings_env) -> None:
    from app.config import Settings

    with pytest.raises(ValidationError):
        Settings(embedding_dimensions=0)


def test_production_settings_require_database_and_supabase_configuration(
    clean_settings_env,
) -> None:
    from app.config import Settings

    with pytest.raises(
        ValidationError,
        match=(
            "DATABASE_URL.*SUPABASE_URL.*SUPABASE_ANON_KEY.*SUPABASE_SERVICE_ROLE_KEY"
        ),
    ):
        Settings(app_env="production")

    with pytest.raises(
        ValidationError,
        match=(
            "DATABASE_URL.*SUPABASE_URL.*SUPABASE_ANON_KEY.*"
            "SUPABASE_SERVICE_ROLE_KEY.*SUPABASE_PDF_BUCKET"
        ),
    ):
        Settings(
            app_env="production",
            database_url="   ",
            supabase_url="",
            supabase_anon_key="",
            supabase_service_role_key="",
            supabase_pdf_bucket=" ",
        )


def test_application_startup_fails_without_production_configuration(
    monkeypatch, clean_settings_env
) -> None:
    from fastapi.testclient import TestClient

    from app import main
    from app.config import Settings

    monkeypatch.setattr(main, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        main,
        "get_settings",
        lambda: Settings(app_env="production"),
    )

    with (
        pytest.raises(ValidationError, match="Missing required production configuration"),
        TestClient(main.app),
    ):
        pass
