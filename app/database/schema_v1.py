"""Initial schema snapshot shared with revision 0001. Keep immutable after deployment."""

import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import TSVECTOR


def schema(dimensions: int) -> sa.MetaData:
    md = sa.MetaData()

    def col(name, type_, *args, **options):
        return sa.Column(name, type_, *args, nullable=False, **options)

    def pk():
        return col(
            "id", sa.Uuid, primary_key=True, server_default=sa.text("gen_random_uuid()")
        )

    def timestamp(name="created_at"):
        return col(
            name, sa.DateTime(timezone=True), server_default=sa.func.clock_timestamp()
        )

    def fk(name, target, action):
        return col(
            name, sa.Uuid, sa.ForeignKey(target + ".id", ondelete=action), index=True
        )

    def digest(name, **options):
        return col(
            name,
            sa.String(64),
            sa.CheckConstraint(f"{name} ~ '^[0-9a-f]{{64}}$'"),
            **options,
        )

    def text(name):
        return col(name, sa.Text, sa.CheckConstraint(f"{name} ~ '[^[:space:]]'"))

    def page():
        return col("pdf_page", sa.Integer, sa.CheckConstraint("pdf_page >= 1"))

    sa.Table(
        "users",
        md,
        col("id", sa.Uuid, primary_key=True),
        col("email", sa.Text, unique=True, index=True),
        timestamp(),
    )
    sa.Table(
        "source_documents",
        md,
        pk(),
        text("company"),
        text("ticker"),
        text("form_type"),
        col("fiscal_year", sa.Integer),
        text("fiscal_period"),
        col("document_date", sa.Date),
        text("file_path"),
        digest("sha256", unique=True),
        text("embedding_model"),
        col(
            "embedding_dimensions",
            sa.Integer,
            sa.CheckConstraint(f"embedding_dimensions = {dimensions}"),
        ),
        text("index_version"),
        col("is_published", sa.Boolean, server_default=sa.false()),
        timestamp(),
        sa.UniqueConstraint("id", "sha256"),
    )
    passages = sa.Table(
        "document_passages",
        md,
        pk(),
        fk("document_id", "source_documents", "CASCADE"),
        col("passage_index", sa.Integer),
        page(),
        sa.Column("printed_page_label", sa.Text),
        sa.Column("section", sa.Text),
        text("content"),
        digest("checksum"),
        col("embedding", Vector(dimensions)),
        col(
            "search_vector",
            TSVECTOR,
            sa.Computed("to_tsvector('english'::regconfig, content)", persisted=True),
        ),
        sa.UniqueConstraint("document_id", "passage_index"),
        sa.UniqueConstraint("id", "document_id", "pdf_page"),
    )
    sa.Index("ix_passages_search", passages.c.search_vector, postgresql_using="gin")
    sa.Index(
        "ix_passages_embedding",
        passages.c.embedding,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    sa.Table(
        "chat_threads",
        md,
        pk(),
        fk("user_id", "users", "CASCADE"),
        text("title"),
        timestamp(),
        timestamp("updated_at"),
    )
    sa.Table(
        "chat_messages",
        md,
        pk(),
        fk("thread_id", "chat_threads", "CASCADE"),
        text("role"),
        text("content"),
        timestamp(),
    )
    sa.Table(
        "message_citations",
        md,
        pk(),
        fk("message_id", "chat_messages", "CASCADE"),
        fk("passage_id", "document_passages", "RESTRICT"),
        fk("document_id", "source_documents", "RESTRICT"),
        digest("document_version"),
        page(),
        sa.Column("printed_page_label", sa.Text),
        text("citation_label"),
        text("excerpt"),
        timestamp(),
        sa.ForeignKeyConstraint(
            ["document_id", "document_version"],
            ["source_documents.id", "source_documents.sha256"],
        ),
        sa.ForeignKeyConstraint(
            ["passage_id", "document_id", "pdf_page"],
            [
                "document_passages.id",
                "document_passages.document_id",
                "document_passages.pdf_page",
            ],
        ),
        sa.UniqueConstraint("message_id", "citation_label", "passage_id"),
    )
    return md
