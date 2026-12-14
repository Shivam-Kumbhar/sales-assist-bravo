import asyncio

from alembic import context
from sqlalchemy.engine import Connection

from app.config import get_settings
from app.database.models import metadata
from app.database.session import engine


def migrate(connection: Connection | None = None) -> None:
    context.configure(
        connection=connection,
        url=get_settings().database_url.get_secret_value(),
        target_metadata=metadata,
        literal_binds=connection is None,
    )
    with context.begin_transaction():
        context.run_migrations()


async def online() -> None:
    db = engine()
    try:
        async with db.connect() as connection:
            await connection.run_sync(migrate)
    finally:
        await db.dispose()


if context.is_offline_mode():
    migrate()
else:
    asyncio.run(online())
