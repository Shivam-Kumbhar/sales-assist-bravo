from alembic import op

from app.config import get_settings
from app.database.schema_v1 import schema

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    tables = schema(get_settings().embedding_dimensions)
    tables.create_all(op.get_bind(), checkfirst=False)
    # Direct Supabase client roles have no policies. The trusted backend scopes its queries.
    for table in tables.sorted_tables:
        op.execute(f"ALTER TABLE {table.name} ENABLE ROW LEVEL SECURITY")


def downgrade() -> None:
    schema(get_settings().embedding_dimensions).drop_all(
        op.get_bind(), checkfirst=False
    )
    # The database-wide vector extension can be shared by other applications.
