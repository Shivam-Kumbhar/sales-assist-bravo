import asyncio
import io
import os
from datetime import date
from typing import Any
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import CheckConstraint, Table, delete, insert, text
from sqlalchemy.exc import IntegrityError, NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.sql.dml import Insert

from app.database import models, repository
from app.database.citations import CitationError, resolve_citation, validate_citation
from app.database.schema_v1 import schema
from app.database.session import engine
from app.models import Citation
from app.storage import signed_citation_pdf


@pytest.fixture
def evidence():
    return {
        "id": uuid4(),
        "document_id": uuid4(),
        "document_version": "a" * 64,
        "company": "Apple",
        "form_type": "10-K",
        "fiscal_year": 2022,
        "pdf_page": 24,
        "printed_page_label": "21",
        "content": "Higher net sales from new models.",
    }


def claim_for(evidence):
    return Citation(
        **{
            **evidence,
            "passage_id": evidence["id"],
            "citation_label": "[1]",
            "excerpt": "new models",
        }
    )


def test_schema_constraints_and_citation_foreign_keys() -> None:
    metadata = schema(8)
    documents = metadata.tables["source_documents"]
    passages = metadata.tables["document_passages"]
    citations = metadata.tables["message_citations"]

    def checks(table: Table) -> set[str]:
        constraints = list(table.constraints)
        constraints.extend(
            constraint
            for column in table.columns
            for constraint in column.constraints
        )
        return {
            str(constraint.sqltext)
            for constraint in constraints
            if isinstance(constraint, CheckConstraint)
        }

    assert "embedding_dimensions = 8" in checks(documents)
    assert any("sha256 ~" in constraint for constraint in checks(documents))
    assert "pdf_page >= 1" in checks(passages)
    assert "pdf_page >= 1" in checks(citations)

    foreign_keys = {
        tuple(element.parent.name for element in constraint.elements): tuple(
            element.target_fullname for element in constraint.elements
        )
        for constraint in citations.foreign_key_constraints
    }
    assert foreign_keys[("document_id", "document_version")] == (
        "source_documents.id",
        "source_documents.sha256",
    )
    assert foreign_keys[("passage_id", "document_id", "pdf_page")] == (
        "document_passages.id",
        "document_passages.document_id",
        "document_passages.pdf_page",
    )
    assert passages.c.embedding.type.dim == 8


def test_resolved_passage(evidence):
    resolved = validate_citation(claim_for(evidence), evidence)
    assert (
        resolved.pdf_page,
        resolved.printed_page_label,
        resolved.source.company,
    ) == (24, "21", "Apple")


@pytest.mark.parametrize(
    "field,value",
    [
        ("document_id", uuid4()),
        ("passage_id", uuid4()),
        ("document_version", "b" * 64),
        ("pdf_page", 25),
        ("printed_page_label", "24"),
        ("citation_label", " "),
        ("excerpt", "New models"),
        ("excerpt", " "),
    ],
)
def test_citation_mismatch(evidence, field, value):
    with pytest.raises(CitationError):
        validate_citation(
            claim_for(evidence).model_copy(update={field: value}), evidence
        )


def test_citation_model_rejects_blank_label_and_excerpt(evidence) -> None:
    from pydantic import ValidationError

    for field in ("citation_label", "excerpt"):
        with pytest.raises(ValidationError):
            Citation(**{**claim_for(evidence).model_dump(), field: "   "})


def test_citation_populates_printed_page_label_when_omitted(evidence) -> None:
    claim = claim_for(evidence).model_copy(update={"printed_page_label": None})
    resolved = validate_citation(claim, evidence)
    assert resolved.printed_page_label == "21"


def test_missing_passage(evidence):
    with pytest.raises(CitationError, match="Unknown passage"):
        validate_citation(claim_for(evidence), None)


def test_resolve_citation_queries_evidence_and_validates(evidence) -> None:
    class FakeResult:
        def __init__(self, row: dict[str, Any] | None) -> None:
            self._row = row

        def mappings(self) -> "FakeResult":
            return self

        def __iter__(self):
            return iter([] if self._row is None else [self._row])

    class FakeDB:
        def __init__(self, row: dict[str, Any] | None) -> None:
            self._row = row

        async def execute(self, query: Any) -> FakeResult:
            return FakeResult(self._row)

    resolved = asyncio.run(resolve_citation(FakeDB(evidence), claim_for(evidence)))
    assert resolved.source.company == "Apple"
    assert resolved.pdf_page == 24

    with pytest.raises(CitationError, match="Unknown passage"):
        asyncio.run(resolve_citation(FakeDB(None), claim_for(evidence)))

    with pytest.raises(CitationError, match="Mismatched pdf_page"):
        asyncio.run(
            resolve_citation(
                FakeDB(evidence), claim_for(evidence).model_copy(update={"pdf_page": 25})
            )
        )


@pytest.mark.parametrize(
    "bad_path", ["/etc/passwd", "../secret.pdf", "dir/../secret.pdf", "dir\\..\\secret.pdf", "   "]
)
def test_signed_citation_pdf_rejects_unsafe_paths(bad_path: str) -> None:
    class FakeResult:
        def one(self) -> tuple[str, int]:
            return bad_path, 24

    class FakeDB:
        async def execute(self, query: Any) -> FakeResult:
            return FakeResult()

    with pytest.raises(ValueError, match="private bucket object key"):
        asyncio.run(signed_citation_pdf(FakeDB(), uuid4(), uuid4()))


def test_signed_citation_pdf_rejects_empty_signed_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeResult:
        def one(self) -> tuple[str, int]:
            return "2022/APPLE_2022_10K.pdf", 24

    class FakeDB:
        async def execute(self, query: Any) -> FakeResult:
            return FakeResult()

    class FakeStorage:
        def from_(self, bucket: str) -> "FakeStorage":
            return self

        async def create_signed_url(self, path: str, expires_in: int) -> dict[str, str]:
            return {"signedURL": ""}

    class FakeSupabaseClient:
        storage = FakeStorage()

    async def fake_client(url: str, key: str) -> FakeSupabaseClient:
        return FakeSupabaseClient()

    monkeypatch.setattr("app.storage.acreate_client", fake_client)

    with pytest.raises(ValueError, match="empty signed URL"):
        asyncio.run(signed_citation_pdf(FakeDB(), uuid4(), uuid4()))


def test_list_thread_messages_with_citations_single_citation_query(evidence) -> None:
    user_id, thread_id, message_id, citation_id = uuid4(), uuid4(), uuid4(), uuid4()
    executed_queries = 0

    class FakeResult:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def mappings(self) -> "FakeResult":
            return self

        def one(self) -> dict[str, Any]:
            return self._rows[0]

        def __iter__(self):
            return iter(self._rows)

    class FakeDB:
        async def execute(self, query: Any) -> FakeResult:
            nonlocal executed_queries
            executed_queries += 1
            if executed_queries == 1:
                return FakeResult([{"id": thread_id, "user_id": user_id}])
            if executed_queries == 2:
                return FakeResult(
                    [{"id": message_id, "thread_id": thread_id, "role": "assistant", "content": "A"}]
                )
            return FakeResult(
                [
                    {
                        "citation_id": citation_id,
                        "message_id": message_id,
                        "passage_id": evidence["id"],
                        "document_id": evidence["document_id"],
                        "document_version": evidence["document_version"],
                        "pdf_page": evidence["pdf_page"],
                        "printed_page_label": evidence["printed_page_label"],
                        "citation_label": "[1]",
                        "excerpt": "new models",
                        "evidence_id": evidence["id"],
                        "evidence_content": evidence["content"],
                        "evidence_document_id": evidence["document_id"],
                        "evidence_pdf_page": evidence["pdf_page"],
                        "evidence_printed_page_label": evidence["printed_page_label"],
                        "evidence_document_version": evidence["document_version"],
                        "evidence_company": evidence["company"],
                        "evidence_form_type": evidence["form_type"],
                        "evidence_fiscal_year": evidence["fiscal_year"],
                    }
                ]
            )

    history = asyncio.run(
        repository.list_thread_messages_with_citations(FakeDB(), user_id, thread_id)
    )
    assert executed_queries == 3
    assert len(history) == 1
    assert history[0]["citations"][0].citation_id == citation_id
    assert history[0]["citations"][0].source.company == "Apple"


def test_offline_migration():
    output = io.StringIO()
    cfg = Config("backend/alembic.ini", output_buffer=output)
    command.upgrade(cfg, "head", sql=True)
    sql = output.getvalue()
    for fragment in (
        "CREATE EXTENSION IF NOT EXISTS vector",
        "CHECK (pdf_page >= 1)",
        "^[0-9a-f]{64}$",
        "UNIQUE (document_id, passage_index)",
        "USING gin",
        "USING hnsw",
        "vector_cosine_ops",
        "ON DELETE RESTRICT",
        "REFERENCES chat_messages (id) ON DELETE CASCADE",
        "UNIQUE (message_id, citation_label, passage_id)",
        "GENERATED ALWAYS AS",
    ):
        assert fragment in sql
    from app.config import get_settings

    assert models.passages.c.embedding.type.dim == get_settings().embedding_dimensions
    assert f"VECTOR({get_settings().embedding_dimensions})" in sql
    for name in models.metadata.tables:
        assert f"ALTER TABLE {name} ENABLE ROW LEVEL SECURITY" in sql
    command.downgrade(cfg, "0001:base", sql=True)
    for name in models.metadata.tables:
        assert f"DROP TABLE {name}" in output.getvalue()


def test_persisted_history_and_isolation(
    evidence: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    url = os.getenv("BRAVO_TEST_DATABASE_URL")
    if not url:
        pytest.skip(
            "Set BRAVO_TEST_DATABASE_URL to a disposable PostgreSQL + pgvector database"
        )
    from app.config import get_settings

    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("SUPABASE_PDF_BUCKET", "filings")
    get_settings.cache_clear()
    engine.cache_clear()
    signed_requests: list[tuple[str, str, int]] = []

    class FakeStorage:
        def __init__(self) -> None:
            self.bucket = ""

        def from_(self, bucket: str) -> "FakeStorage":
            self.bucket = bucket
            return self

        async def create_signed_url(
            self, path: str, expires_in: int
        ) -> dict[str, str]:
            signed_requests.append((self.bucket, path, expires_in))
            return {"signedURL": "https://storage.example/signed/file.pdf"}

    class FakeSupabaseClient:
        def __init__(self) -> None:
            self.storage = FakeStorage()

    async def create_fake_supabase_client(url: str, key: str) -> FakeSupabaseClient:
        return FakeSupabaseClient()

    monkeypatch.setattr(
        "app.storage.acreate_client", create_fake_supabase_client
    )
    try:
        cfg = Config("backend/alembic.ini")
        command.upgrade(cfg, "head")
        command.upgrade(cfg, "head")
        asyncio.run(check_migration_version(url))
        asyncio.run(check_history(url, evidence, signed_requests))
    finally:
        get_settings.cache_clear()
        engine.cache_clear()


async def check_migration_version(url: str) -> None:
    db = create_async_engine(url)
    try:
        async with db.connect() as connection:
            revisions = await connection.scalars(text("SELECT version_num FROM alembic_version"))
            assert list(revisions) == ["0001"]
            vector_enabled = await connection.scalar(
                text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            )
            assert vector_enabled
            indexes = await connection.scalars(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE schemaname = 'public' "
                    "AND indexname IN ('ix_passages_search', 'ix_passages_embedding')"
                )
            )
            assert set(indexes) == {"ix_passages_search", "ix_passages_embedding"}
    finally:
        await db.dispose()


async def assert_constraint_rejects(
    session: AsyncSession, statement: Insert
) -> None:
    with pytest.raises(IntegrityError):
        async with session.begin_nested():
            await session.execute(statement)


async def check_history(
    url: str,
    evidence: dict[str, Any],
    signed_requests: list[tuple[str, str, int]],
) -> None:
    db = create_async_engine(url)
    sessions = async_sessionmaker(db)
    user, other = uuid4(), uuid4()
    evidence["document_version"] = uuid4().hex + uuid4().hex
    dims = models.passages.c.embedding.type.dim
    try:
        async with sessions.begin() as session:
            await session.execute(
                insert(models.users),
                [{"id": u, "email": f"{u}@example.test"} for u in (user, other)],
            )
            await session.execute(
                insert(models.documents).values(
                    id=evidence["document_id"],
                    company="Apple",
                    ticker="AAPL",
                    form_type="10-K",
                    fiscal_year=2022,
                    fiscal_period="FY",
                    document_date=date(2022, 10, 28),
                    file_path="file.pdf",
                    embedding_model="test",
                    embedding_dimensions=dims,
                    sha256=evidence["document_version"],
                    index_version="test",
                )
            )
            await session.execute(
                insert(models.passages).values(
                    id=evidence["id"],
                    document_id=evidence["document_id"],
                    passage_index=0,
                    pdf_page=24,
                    printed_page_label="21",
                    content=evidence["content"],
                    checksum="b" * 64,
                    embedding=[1] * dims,
                )
            )
            await assert_constraint_rejects(
                session,
                insert(models.passages).values(
                    document_id=evidence["document_id"],
                    passage_index=1,
                    pdf_page=0,
                    content="invalid page",
                    checksum="c" * 64,
                    embedding=[1] * dims,
                ),
            )
            thread = await repository.create_thread(session, user, "Sales")
            await repository.save_cited_turn(
                session,
                user,
                thread["id"],
                "Why?",
                "New models.",
                [claim_for(evidence)],
            )
        await db.dispose()
        async with sessions.begin() as session:
            history = await repository.list_thread_messages_with_citations(
                session, user, thread["id"]
            )
            citation = history[-1]["citations"][0]
            assert citation.excerpt == "new models"
            assert citation.citation_id is not None
            signed_url = await signed_citation_pdf(
                session, user, citation.citation_id
            )
            assert signed_url == "https://storage.example/signed/file.pdf#page=24"
            with pytest.raises(IntegrityError):
                async with session.begin_nested():
                    await session.execute(
                        insert(models.citations).values(
                            message_id=history[-1]["id"],
                            passage_id=evidence["id"],
                            document_id=evidence["document_id"],
                            document_version="b" * 64,
                            pdf_page=24,
                            citation_label="[bad-version]",
                            excerpt="new models",
                        )
                    )
            with pytest.raises(IntegrityError):
                async with session.begin_nested():
                    await session.execute(
                        insert(models.citations).values(
                            message_id=history[-1]["id"],
                            passage_id=evidence["id"],
                            document_id=evidence["document_id"],
                            document_version=evidence["document_version"],
                            pdf_page=25,
                            citation_label="[bad-page]",
                            excerpt="new models",
                        )
                    )
            assert signed_requests == [("filings", "file.pdf", 60)]
            with pytest.raises(NoResultFound):
                await signed_citation_pdf(session, other, citation.citation_id)
            assert len(signed_requests) == 1
            assert thread["id"] not in [
                t.id for t in await repository.list_threads(session, other)
            ]
            with pytest.raises(NoResultFound):
                await repository.list_thread_messages_with_citations(
                    session, other, thread["id"]
                )
            with pytest.raises(NoResultFound):
                await repository.save_cited_turn(
                    session, other, thread["id"], "Q", "A", []
                )
    finally:
        async with sessions.begin() as session:
            await session.execute(
                delete(models.users).where(models.users.c.id.in_((user, other)))
            )
            await session.execute(
                delete(models.documents).where(
                    models.documents.c.id == evidence["document_id"]
                )
            )
        await db.dispose()
