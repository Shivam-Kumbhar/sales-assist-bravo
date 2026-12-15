"""Idempotent, resumable PostgreSQL + pgvector ingestion pipeline for SEC filings."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.database.models import documents, passages
from app.database.session import engine as default_engine
from app.ingestion.chunker import PassageChunk, chunk_pages
from app.ingestion.embedder import BatchEmbedder
from app.ingestion.extractor import DEFAULT_MARKDOWNS_DIR, extract_pdf_pages
from app.ingestion.inventory import (
    DEFAULT_RAW_FILES_DIR,
    FilingMetadata,
    discover_filings,
)

logger = logging.getLogger(__name__)

DEFAULT_INDEX_VERSION = "v1"


class EmbeddingBackend(Protocol):
    model: str
    dimensions: int

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        input_type: str = "passage",
        batch_size: int = 32,
    ) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class IngestResult:
    file_path: str
    status: str  # "skipped" | "dry-run" | "extracted" | "published" | "failed"
    pages: int = 0
    chunks: int = 0
    embedded_chunks: int = 0
    error: str | None = None


async def _upsert_document_unpublished(
    session: AsyncSession,
    meta: FilingMetadata,
    *,
    embedding_model: str,
    embedding_dimensions: int,
    index_version: str,
) -> UUID:
    stmt = (
        pg_insert(documents)
        .values(
            company=meta.company,
            ticker=meta.ticker,
            form_type=meta.form_type,
            fiscal_year=meta.fiscal_year,
            fiscal_period=meta.fiscal_period,
            document_date=meta.document_date,
            file_path=meta.file_path,
            sha256=meta.sha256,
            embedding_model=embedding_model,
            embedding_dimensions=embedding_dimensions,
            index_version=index_version,
            is_published=False,
        )
        .on_conflict_do_update(
            index_elements=[documents.c.sha256],
            set_={
                "company": meta.company,
                "ticker": meta.ticker,
                "form_type": meta.form_type,
                "fiscal_year": meta.fiscal_year,
                "fiscal_period": meta.fiscal_period,
                "document_date": meta.document_date,
                "file_path": meta.file_path,
                "embedding_model": embedding_model,
                "embedding_dimensions": embedding_dimensions,
                "index_version": index_version,
                "is_published": False,
            },
        )
        .returning(documents.c.id)
    )
    return (await session.execute(stmt)).scalar_one()


async def _upsert_passage_batch(
    session: AsyncSession,
    document_id: UUID,
    batch: Sequence[PassageChunk],
    vectors: Sequence[list[float]],
) -> None:
    rows = [
        {
            "document_id": document_id,
            "passage_index": chunk.passage_index,
            "pdf_page": chunk.pdf_page,
            "printed_page_label": chunk.printed_page_label,
            "section": chunk.section,
            "content": chunk.content,
            "checksum": chunk.checksum,
            "embedding": vector,
        }
        for chunk, vector in zip(batch, vectors, strict=True)
    ]
    stmt = pg_insert(passages).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=[passages.c.document_id, passages.c.passage_index],
        set_={
            "pdf_page": stmt.excluded.pdf_page,
            "printed_page_label": stmt.excluded.printed_page_label,
            "section": stmt.excluded.section,
            "content": stmt.excluded.content,
            "checksum": stmt.excluded.checksum,
            "embedding": stmt.excluded.embedding,
        },
    )
    await session.execute(stmt)


async def ingest_filing(
    meta: FilingMetadata,
    *,
    sessions: async_sessionmaker[AsyncSession] | None = None,
    embedder: EmbeddingBackend | None = None,
    settings: Settings | None = None,
    markdowns_dir: Path = DEFAULT_MARKDOWNS_DIR,
    index_version: str = DEFAULT_INDEX_VERSION,
    batch_size: int = 32,
    force: bool = False,
    extract_only: bool = False,
    dry_run: bool = False,
) -> IngestResult:
    """Extract, chunk, embed, and atomically publish a single filing."""
    cfg = settings or get_settings()
    markdown_path = markdowns_dir / Path(meta.file_path).with_suffix(".md")

    if not extract_only and not dry_run and not force and sessions is not None:
        async with sessions() as session:
            existing = (
                await session.execute(
                    select(
                        documents.c.id,
                        documents.c.is_published,
                        documents.c.embedding_model,
                        documents.c.embedding_dimensions,
                        documents.c.index_version,
                    ).where(documents.c.sha256 == meta.sha256)
                )
            ).mappings().one_or_none()
            if (
                existing is not None
                and existing["is_published"]
                and existing["embedding_model"] == cfg.embedding_model
                and existing["embedding_dimensions"] == cfg.embedding_dimensions
                and existing["index_version"] == index_version
            ):
                return IngestResult(file_path=meta.file_path, status="skipped")

    pages = extract_pdf_pages(
        meta.source_path,
        markdown_output_path=None if dry_run else markdown_path,
    )
    chunks = chunk_pages(pages)

    if extract_only or dry_run:
        return IngestResult(
            file_path=meta.file_path,
            status="dry-run" if dry_run else "extracted",
            pages=len(pages),
            chunks=len(chunks),
        )

    if sessions is None or embedder is None:
        raise ValueError("Database sessions and embedder are required for full ingestion")

    async with sessions.begin() as session:
        document_id = await _upsert_document_unpublished(
            session,
            meta,
            embedding_model=embedder.model,
            embedding_dimensions=embedder.dimensions,
            index_version=index_version,
        )
        existing_rows = (
            await session.execute(
                select(passages.c.passage_index, passages.c.checksum).where(
                    passages.c.document_id == document_id
                )
            )
        ).all()
        existing_checksums = {row.passage_index: row.checksum for row in existing_rows}

    pending = [
        chunk
        for chunk in chunks
        if force or existing_checksums.get(chunk.passage_index) != chunk.checksum
    ]

    embedded_count = 0
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        vectors = await embedder.embed_texts(
            [c.content for c in batch],
            input_type="passage",
            batch_size=len(batch),
        )
        async with sessions.begin() as session:
            await _upsert_passage_batch(session, document_id, batch, vectors)
        embedded_count += len(batch)

    async with sessions.begin() as session:
        await session.execute(
            delete(passages).where(
                passages.c.document_id == document_id,
                passages.c.passage_index >= len(chunks),
            )
        )
        await session.execute(
            update(documents)
            .where(documents.c.id == document_id)
            .values(is_published=True)
        )

    return IngestResult(
        file_path=meta.file_path,
        status="published",
        pages=len(pages),
        chunks=len(chunks),
        embedded_chunks=embedded_count,
    )


async def run_ingestion(
    *,
    raw_root: Path = DEFAULT_RAW_FILES_DIR,
    markdowns_dir: Path = DEFAULT_MARKDOWNS_DIR,
    eligible_only: bool = True,
    years: set[int] | None = None,
    files: set[str] | None = None,
    limit: int | None = None,
    batch_size: int = 32,
    index_version: str = DEFAULT_INDEX_VERSION,
    force: bool = False,
    extract_only: bool = False,
    dry_run: bool = False,
    db_engine: AsyncEngine | None = None,
    embedder: EmbeddingBackend | None = None,
) -> list[IngestResult]:
    """Discover and ingest matching filings, logging per-file failures without aborting."""
    cfg = get_settings()
    filings = discover_filings(
        raw_root=raw_root,
        eligible_only=eligible_only,
        years=years,
        files=files,
    )
    if limit is not None:
        filings = filings[:limit]

    results: list[IngestResult] = []
    if extract_only or dry_run:
        for meta in filings:
            try:
                results.append(
                    await ingest_filing(
                        meta,
                        settings=cfg,
                        markdowns_dir=markdowns_dir,
                        index_version=index_version,
                        extract_only=extract_only,
                        dry_run=dry_run,
                    )
                )
            except Exception as exc:
                logger.exception("Ingestion failed", extra={"extra_data": {"file": meta.file_path}})
                results.append(IngestResult(file_path=meta.file_path, status="failed", error=str(exc)))
        return results

    own_engine = db_engine is None
    active_engine = db_engine or default_engine()
    sessions = async_sessionmaker(active_engine, expire_on_commit=False)
    own_embedder = embedder is None
    active_embedder: EmbeddingBackend = embedder or BatchEmbedder(cfg)

    try:
        for meta in filings:
            try:
                result = await ingest_filing(
                    meta,
                    sessions=sessions,
                    embedder=active_embedder,
                    settings=cfg,
                    markdowns_dir=markdowns_dir,
                    index_version=index_version,
                    batch_size=batch_size,
                    force=force,
                )
                results.append(result)
            except Exception as exc:
                logger.exception("Ingestion failed", extra={"extra_data": {"file": meta.file_path}})
                results.append(IngestResult(file_path=meta.file_path, status="failed", error=str(exc)))
    finally:
        if own_embedder and isinstance(active_embedder, BatchEmbedder):
            await active_embedder.aclose()
        if own_engine:
            await active_engine.dispose()

    return results
