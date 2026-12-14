"""Operations use the caller's transaction. Pass the authenticated user ID."""

from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import RowMapping, func, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.citations import resolve_citation
from app.database.models import citations, messages, threads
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
    query = (
        select(citations)
        .select_from(citations.join(messages).join(threads))
        .where(threads.c.user_id == user_id, threads.c.id == thread_id)
        .order_by(citations.c.created_at, citations.c.id)
    )
    for row in (await db.execute(query)).mappings():
        citation = await resolve_citation(db, Citation.model_validate(row))
        citation.citation_id = row["id"]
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
            .values(updated_at=func.now())
        )
    return resolved
