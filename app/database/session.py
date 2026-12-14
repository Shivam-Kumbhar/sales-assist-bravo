from functools import lru_cache

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config import get_settings


@lru_cache
def engine() -> AsyncEngine:
    return create_async_engine(
        get_settings().database_url.get_secret_value(), pool_pre_ping=True
    )


def session() -> AsyncSession:
    return async_sessionmaker(engine(), expire_on_commit=False)()
