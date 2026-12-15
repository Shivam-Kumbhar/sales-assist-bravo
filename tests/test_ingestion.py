import asyncio
import hashlib
import os
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from openai import BadRequestError, RateLimitError
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import Settings, get_settings
from app.database import models
from app.database.session import engine
from app.ingestion.chunker import chunk_pages
from app.ingestion.embedder import BatchEmbedder
from app.ingestion.extractor import ExtractedPage, PageBlock, extract_pdf_pages
from app.ingestion.inventory import (
    FilingMetadata,
    discover_filings,
    parse_filing_metadata,
)
from app.ingestion.pipeline import ingest_filing


def test_inventory_discovers_53_total_and_37_eligible_filings() -> None:
    all_filings = discover_filings(eligible_only=False)
    eligible = discover_filings(eligible_only=True)

    assert len(all_filings) == 53
    assert len(eligible) == 37
    assert sum(1 for f in eligible if f.form_type == "10-K") == 31
    assert sum(1 for f in eligible if f.form_type == "10-Q") == 6

    activision = next(f for f in eligible if "ACTIVSIONBLIZZARD" in f.file_path)
    assert activision.company == "Activision Blizzard"
    assert activision.ticker == "ATVI"
    assert activision.file_path == "2023/ACTIVSIONBLIZZARD_2023Q2_10Q.pdf"

    walmart_q1 = next(f for f in eligible if f.file_path == "2024/WALMART_2024Q1_10Q.pdf")
    assert walmart_q1.fiscal_year == 2024
    assert walmart_q1.fiscal_period == "Q1"
    assert walmart_q1.document_date == date(2023, 4, 30)


def test_extract_and_chunk_preserves_page_boundaries_and_tables(tmp_path: Path) -> None:
    pdf_path = Path("backend/database/raw-files/2023/APPLE_2023Q3_10Q.pdf")
    md_path = tmp_path / "APPLE_2023Q3_10Q.md"
    pages = extract_pdf_pages(pdf_path, markdown_output_path=md_path)

    assert len(pages) == 29
    assert [p.pdf_page for p in pages] == list(range(1, 30))

    markdown = md_path.read_text(encoding="utf-8")
    for page_no in (1, 15, 29):
        assert f"<!-- pdf_page: {page_no} |" in markdown

    chunks = chunk_pages(pages, max_chars=1200, overlap_chars=150)
    assert chunks
    assert [c.passage_index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.pdf_page >= 1
        assert chunk.content.strip()
        assert chunk.checksum == hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()


def test_apple_2022_page_24_revenue_table_stays_atomic() -> None:
    pages = [
        p
        for p in extract_pdf_pages(Path("backend/database/raw-files/2022/APPLE_2022_10K.pdf"))
        if p.pdf_page == 24
    ]
    assert len(pages) == 1
    p24 = pages[0]
    assert p24.printed_page_label == "21"

    chunks = chunk_pages(p24 and [p24], max_chars=800, overlap_chars=100)
    table_chunks = [c for c in chunks if "Total net sales" in c.content]
    assert len(table_chunks) == 1
    table = table_chunks[0]
    assert table.pdf_page == 24
    assert table.printed_page_label == "21"
    for expected in ("2022", "2021", "2020", "iPhone", "205,489", "Services", "78,129", "394,328"):
        assert expected in table.content


def test_chunk_pages_never_crosses_pages_and_repeats_oversized_table_headers() -> None:
    rows = "\n".join(f"| Row {i} | ${i * 100} |" for i in range(60))
    pages = [
        ExtractedPage(
            pdf_page=1,
            printed_page_label="i",
            section="Item 1",
            blocks=(PageBlock(kind="narrative", text="Page one sentence. " * 40, section="Item 1"),),
        ),
        ExtractedPage(
            pdf_page=2,
            printed_page_label="1",
            section="Item 7",
            blocks=(
                PageBlock(
                    kind="table",
                    text=f"| Metric | 2022 |\n| --- | --- |\n{rows}",
                    section="Item 7",
                ),
            ),
        ),
    ]
    chunks = chunk_pages(pages, max_chars=300, overlap_chars=50, max_table_chars=450)
    p1_chunks = [c for c in chunks if c.pdf_page == 1]
    p2_chunks = [c for c in chunks if c.pdf_page == 2]
    assert len(p1_chunks) >= 2
    assert all("Row " not in c.content for c in p1_chunks)
    assert len(p2_chunks) >= 2
    assert all(c.content.startswith("| Metric | 2022 |\n| --- | --- |") for c in p2_chunks)


def test_batch_embedder_fallback_retry_and_dimension_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(
        _env_file=None,
        embedding_base_url="https://integrate.api.nvidia.com/v1",
        embedding_api_key="test-key",
        embedding_model="nvidia/nemotron-3.5-embed-1b",
        embedding_dimensions=4,
        max_retries=1,
    )
    embedder = BatchEmbedder(cfg)
    calls: list[dict[str, object]] = []
    req = httpx.Request("POST", "https://integrate.api.nvidia.com/v1/embeddings")

    async def fake_create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)
        if len(calls) == 2 and "extra_body" in kwargs:
            raise BadRequestError(
                "Unknown field: input_type",
                response=httpx.Response(400, request=req),
                body=None,
            )
        return SimpleNamespace(
            data=[
                SimpleNamespace(index=1, embedding=[0.2, 0.2, 0.2, 0.2]),
                SimpleNamespace(index=0, embedding=[0.1, 0.1, 0.1, 0.1]),
            ]
        )

    monkeypatch.setattr(embedder._client.embeddings, "create", AsyncMock(side_effect=fake_create))
    monkeypatch.setattr("app.ingestion.embedder.asyncio.sleep", AsyncMock())

    vectors = asyncio.run(embedder.embed_texts(["first", "second"], batch_size=2))
    assert vectors == [[0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.2, 0.2]]
    assert "extra_body" in calls[0]
    assert "extra_body" not in calls[-1]

    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        BatchEmbedder(
            Settings(
                _env_file=None,
                embedding_base_url="https://integrate.api.nvidia.com/v1",
                embedding_api_key="",
            )
        )
    with pytest.raises(ValueError, match="input_type"):
        asyncio.run(embedder.embed_texts(["first"], input_type="search"))
    with pytest.raises(ValueError, match="non-whitespace"):
        asyncio.run(embedder.embed_texts(["  "]))

    async def bad_dim(**kwargs):
        return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[0.1, 0.2])])

    monkeypatch.setattr(embedder._client.embeddings, "create", AsyncMock(side_effect=bad_dim))
    with pytest.raises(ValueError, match="dimension mismatch"):
        asyncio.run(embedder.embed_texts(["oops"], batch_size=1))

    asyncio.run(embedder.aclose())


def test_live_ingestion_idempotency_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = os.getenv("BRAVO_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set BRAVO_TEST_DATABASE_URL to test live ingestion idempotency")

    pdf_path = Path("backend/database/raw-files/2023/APPLE_2023Q3_10Q.pdf")
    raw_meta = parse_filing_metadata(pdf_path)
    unique_sha = uuid4().hex + uuid4().hex
    meta = FilingMetadata(
        source_path=raw_meta.source_path,
        file_path=f"test/{unique_sha[:8]}_{raw_meta.source_path.name}",
        company=raw_meta.company,
        ticker=raw_meta.ticker,
        form_type=raw_meta.form_type,
        fiscal_year=raw_meta.fiscal_year,
        fiscal_period=raw_meta.fiscal_period,
        document_date=raw_meta.document_date,
        sha256=unique_sha,
        is_eligible=True,
    )

    dims = models.passages.c.embedding.type.dim
    cfg = Settings(
        _env_file=None,
        database_url=url,
        embedding_model="test-embed",
        embedding_dimensions=dims,
    )

    class FlakyEmbedder:
        model = "test-embed"
        dimensions = dims

        def __init__(self) -> None:
            self.fail_on_call = 2
            self.calls = 0
            self.embedded_texts = 0

        async def embed_texts(self, texts, *, input_type="passage", batch_size=32):
            self.calls += 1
            if self.calls == self.fail_on_call:
                raise RuntimeError("Simulated mid-run interruption")
            self.embedded_texts += len(texts)
            return [[0.1] * dims for _ in texts]

    async def exercise() -> None:
        monkeypatch.setenv("DATABASE_URL", url)
        get_settings.cache_clear()
        engine.cache_clear()
        db = create_async_engine(url)
        sessions = async_sessionmaker(db, expire_on_commit=False)
        embedder = FlakyEmbedder()

        try:
            with pytest.raises(RuntimeError, match="Simulated mid-run interruption"):
                await ingest_filing(
                    meta,
                    sessions=sessions,
                    embedder=embedder,
                    settings=cfg,
                    markdowns_dir=tmp_path,
                    batch_size=10,
                )

            async with sessions() as session:
                doc_row = (
                    await session.execute(
                        select(models.documents.c.id, models.documents.c.is_published).where(
                            models.documents.c.sha256 == unique_sha
                        )
                    )
                ).one()
                assert doc_row.is_published is False
                partial_count = await session.scalar(
                    select(func.count()).select_from(models.passages).where(
                        models.passages.c.document_id == doc_row.id
                    )
                )
                assert partial_count == 10

            embedder.fail_on_call = -1
            resumed = await ingest_filing(
                meta,
                sessions=sessions,
                embedder=embedder,
                settings=cfg,
                markdowns_dir=tmp_path,
                batch_size=10,
            )
            assert resumed.status == "published"
            assert resumed.embedded_chunks == resumed.chunks - 10

            rerun = await ingest_filing(
                meta,
                sessions=sessions,
                embedder=embedder,
                settings=cfg,
                markdowns_dir=tmp_path,
                batch_size=10,
            )
            assert rerun.status == "skipped"

            async with sessions() as session:
                total_rows = await session.scalar(
                    select(func.count()).select_from(models.passages).where(
                        models.passages.c.document_id == doc_row.id
                    )
                )
                assert total_rows == resumed.chunks
        finally:
            async with sessions.begin() as session:
                await session.execute(
                    delete(models.documents).where(models.documents.c.sha256 == unique_sha)
                )
            await db.dispose()

    asyncio.run(exercise())
