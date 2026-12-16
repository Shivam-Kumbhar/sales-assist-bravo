import os

import pytest
from langsmith import tracing_context

from app.config import get_settings
from app.database.session import engine

_ENV_KEYS_USED_BY_SETTINGS = (
    "DATABASE_URL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMENSIONS",
    "SUPABASE_URL",
    "SUPABASE_ANON_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_PDF_BUCKET",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "BASE_URL",
    "OPENAI_MODEL",
    "PRIMARY_MODEL",
    "FALLBACK_MODEL",
    "ANALYSIS_MODEL",
    "SEC_USER_AGENT",
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_API_KEY",
    "LANGCHAIN_PROJECT",
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "APP_ENV",
    "LOG_LEVEL",
    "RATE_LIMIT",
    "CACHE_TTL_SECONDS",
    "MAX_RETRIES",
)


@pytest.fixture(autouse=True)
def isolate_tracing_and_caches(monkeypatch: pytest.MonkeyPatch):
    """Disable external LangSmith tracing and reset cached settings/engines around each test."""
    snapshot = dict(os.environ)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGSMITH_TRACING_V2", "false")
    get_settings.cache_clear()
    engine.cache_clear()
    try:
        with tracing_context(enabled=False):
            yield
    finally:
        for key in list(os.environ):
            if key not in snapshot:
                os.environ.pop(key, None)
        for key, value in snapshot.items():
            os.environ[key] = value
        get_settings.cache_clear()
        engine.cache_clear()


@pytest.fixture
def clean_settings_env(monkeypatch: pytest.MonkeyPatch):
    """Isolate Settings and get_settings() from .env files and host environment variables."""
    from app.config import Settings

    for key in _ENV_KEYS_USED_BY_SETTINGS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
