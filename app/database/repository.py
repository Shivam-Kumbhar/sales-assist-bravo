"""Operations use the caller's transaction. Pass the authenticated user ID."""

from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import RowMapping, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.citations import resolve_citation, validate_citation
from app.database.models import citations, documents, messages, passages, threads
from app.models import Citation, ResolvedCitation


async def create_thread(db: AsyncSession, user_id: UUID, title: str) -> RowMapping:
    query = insert(threads).values(user_id=user_id, title=title).returning(threads)
    return (await db.execute(query)).mappings().one()


def owned_threads(user_id: UUID):
    return select(threads).where(threads.c.user_id == user_id)


async def get_owned_thread(
    db: AsyncSession, user_id: UUID, thread_id: UUID
) -> RowMapping:
    query = owned_threads(user_id).where(threads.c.id == thread_id)
    return (await db.execute(query)).mappings().one()


async def list_threads(db: AsyncSession, user_id: UUID) -> Sequence[RowMapping]:
    query = owned_threads(user_id).order_by(threads.c.updated_at.desc(), threads.c.id)
    return (await db.execute(query)).mappings().all()


async def list_thread_messages_with_citations(
    db: AsyncSession, user_id: UUID, thread_id: UUID
) -> list[dict[str, Any]]:
    await get_owned_thread(db, user_id, thread_id)
    query = (
        select(messages)
        .select_from(messages.join(threads))
        .where(threads.c.user_id == user_id, threads.c.id == thread_id)
        .order_by(messages.c.created_at, messages.c.id)
    )
    history = {
        row["id"]: dict(row, citations=[])
        for row in (await db.execute(query)).mappings()
    }
    if not history:
        return []
    query = (
        select(
            citations.c.id.label("citation_id"),
            citations.c.message_id,
            citations.c.passage_id,
            citations.c.document_id,
            citations.c.document_version,
            citations.c.pdf_page,
            citations.c.printed_page_label,
            citations.c.citation_label,
            citations.c.excerpt,
            passages.c.id.label("evidence_id"),
            passages.c.content.label("evidence_content"),
            passages.c.document_id.label("evidence_document_id"),
            passages.c.pdf_page.label("evidence_pdf_page"),
            passages.c.printed_page_label.label("evidence_printed_page_label"),
            documents.c.sha256.label("evidence_document_version"),
            documents.c.company.label("evidence_company"),
            documents.c.form_type.label("evidence_form_type"),
            documents.c.fiscal_year.label("evidence_fiscal_year"),
        )
        .select_from(
            citations.join(passages, passages.c.id == citations.c.passage_id).join(
                documents, documents.c.id == passages.c.document_id
            )
        )
        .where(citations.c.message_id.in_(history))
        .order_by(citations.c.created_at, citations.c.id)
    )
    for row in (await db.execute(query)).mappings():
        evidence = {
            "id": row["evidence_id"],
            "content": row["evidence_content"],
            "document_id": row["evidence_document_id"],
            "pdf_page": row["evidence_pdf_page"],
            "printed_page_label": row["evidence_printed_page_label"],
            "document_version": row["evidence_document_version"],
            "company": row["evidence_company"],
            "form_type": row["evidence_form_type"],
            "fiscal_year": row["evidence_fiscal_year"],
        }
        citation = validate_citation(Citation.model_validate(row), evidence)
        citation.citation_id = row["citation_id"]
        history[row["message_id"]]["citations"].append(citation)
    return list(history.values())


async def save_cited_turn(
    db: AsyncSession,
    user_id: UUID,
    thread_id: UUID,
    question: str,
    answer: str,
    claims: Sequence[Citation],
) -> list[ResolvedCitation]:
    async with db.begin_nested():
        lock = owned_threads(user_id).where(threads.c.id == thread_id).with_for_update()
        (await db.execute(lock)).one()
        resolved = [await resolve_citation(db, claim) for claim in claims]
        await db.execute(
            insert(messages).values(thread_id=thread_id, role="user", content=question)
        )
        message_id = await db.scalar(
            insert(messages)
            .values(thread_id=thread_id, role="assistant", content=answer)
            .returning(messages.c.id)
        )
        for citation in resolved:
            citation.citation_id = uuid4()
        if resolved:
            await db.execute(
                insert(citations),
                [
                    dict(
                        c.model_dump(exclude={"source", "citation_id"}),
                        id=c.citation_id,
                        message_id=message_id,
                    )
                    for c in resolved
                ],
            )
        await db.execute(
            update(threads)
            .where(threads.c.id == thread_id, threads.c.user_id == user_id)
            .values(updated_at=func.clock_timestamp())
        )
    return resolved
