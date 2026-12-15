"""Hybrid retrieval using pgvector cosine search, PostgreSQL FTS, and Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any
from uuid import UUID

from sqlalchemy import Select, func, or_, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import documents, passages
from app.ingestion.embedder import BatchEmbedder
from app.ingestion.inventory import ELIGIBLE_FORMS
from app.models import CompanyCoverage, CoverageResponse
from app.retrieval.filters import (
    CoverageGap,
    RetrievalFilters,
    extract_filters_from_query,
    normalize_form_types,
    resolve_company_alias,
    summarize_coverage_gap,
)


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    """Ranked passage hit with provenance and optional neighbor context."""

    passage_id: UUID
    document_id: UUID
    document_version: str
    company: str
    ticker: str
    form_type: str
    fiscal_year: int
    fiscal_period: str
    pdf_page: int
    printed_page_label: str | None
    section: str | None
    passage_index: int
    content: str
    rrf_score: float
    semantic_rank: int | None = None
    lexical_rank: int | None = None
    neighbors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Hybrid search output including hits, normalized filters, and coverage gaps."""

    filters: RetrievalFilters
    hits: tuple[RetrievedPassage, ...]
    gaps: CoverageGap


def rrf_fuse(
    semantic_rows: Sequence[dict[str, Any]],
    lexical_rows: Sequence[dict[str, Any]],
    *,
    rrf_k: int = 60,
    semantic_weight: float = 1.0,
    lexical_weight: float = 1.0,
    top_k: int = 8,
) -> list[RetrievedPassage]:
    """Combine semantic and lexical candidate rankings using Reciprocal Rank Fusion."""
    scored: dict[UUID, dict[str, Any]] = {}

    for rank, row in enumerate(semantic_rows, start=1):
        pid = row["passage_id"]
        entry = scored.setdefault(pid, {"row": row, "score": 0.0, "sem": None, "lex": None})
        entry["score"] += semantic_weight / (rrf_k + rank)
        entry["sem"] = rank

    for rank, row in enumerate(lexical_rows, start=1):
        pid = row["passage_id"]
        entry = scored.setdefault(pid, {"row": row, "score": 0.0, "sem": None, "lex": None})
        entry["score"] += lexical_weight / (rrf_k + rank)
        entry["lex"] = rank

    ranked = sorted(
        scored.values(),
        key=lambda item: (
            -item["score"],
            min(r for r in (item["sem"], item["lex"]) if r is not None),
            str(item["row"]["passage_id"]),
        ),
    )[:top_k]

    return [
        RetrievedPassage(
            passage_id=item["row"]["passage_id"],
            document_id=item["row"]["document_id"],
            document_version=item["row"]["document_version"],
            company=item["row"]["company"],
            ticker=item["row"]["ticker"],
            form_type=item["row"]["form_type"],
            fiscal_year=item["row"]["fiscal_year"],
            fiscal_period=item["row"]["fiscal_period"],
            pdf_page=item["row"]["pdf_page"],
            printed_page_label=item["row"]["printed_page_label"],
            section=item["row"]["section"],
            passage_index=item["row"]["passage_index"],
            content=item["row"]["content"],
            rrf_score=item["score"],
            semantic_rank=item["sem"],
            lexical_rank=item["lex"],
        )
        for item in ranked
    ]


def _base_passage_select() -> Select[Any]:
    return select(
        passages.c.id.label("passage_id"),
        passages.c.document_id,
        documents.c.sha256.label("document_version"),
        documents.c.company,
        documents.c.ticker,
        documents.c.form_type,
        documents.c.fiscal_year,
        documents.c.fiscal_period,
        passages.c.pdf_page,
        passages.c.printed_page_label,
        passages.c.section,
        passages.c.passage_index,
        passages.c.content,
    ).select_from(passages.join(documents, documents.c.id == passages.c.document_id))


def _metadata_conditions(
    *,
    companies: Sequence[str],
    fiscal_years: Sequence[int],
    form_types: Sequence[str],
    sections: Sequence[str],
) -> list[Any]:
    eligible = [f for f in form_types if f in ELIGIBLE_FORMS] or list(ELIGIBLE_FORMS)
    clauses: list[Any] = [
        documents.c.is_published.is_(True),
        documents.c.form_type.in_(eligible),
    ]
    if companies:
        clauses.append(documents.c.company.in_(companies))
    if fiscal_years:
        clauses.append(documents.c.fiscal_year.in_(fiscal_years))
    if sections:
        section_clauses = [passages.c.section.ilike(f"%{sec}%") for sec in sections]
        clauses.append(section_clauses[0] if len(section_clauses) == 1 else or_(*section_clauses))
    return clauses


async def fetch_published_coverage(db: Any) -> CoverageResponse:
    """Return published companies, fiscal years, and form types currently in the database."""
    if not hasattr(db, "execute"):
        return CoverageResponse(
            available=False,
            summary="Database filing coverage is currently unavailable.",
        )
    stmt = (
        select(
            documents.c.company,
            documents.c.ticker,
            documents.c.fiscal_year,
            documents.c.form_type,
            documents.c.fiscal_period,
        )
        .where(
            documents.c.is_published.is_(True),
            documents.c.form_type.in_(ELIGIBLE_FORMS),
        )
        .order_by(
            documents.c.company,
            documents.c.fiscal_year,
            documents.c.form_type,
            documents.c.fiscal_period,
        )
    )
    rows = (await db.execute(stmt)).all()
    if not rows:
        return CoverageResponse(
            available=True,
            summary="No published SEC filings are currently available in the database.",
        )

    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = grouped.setdefault(
            row.company,
            {"ticker": row.ticker, "years": set(), "forms": set(), "filings": []},
        )
        entry["years"].add(row.fiscal_year)
        entry["forms"].add(row.form_type)
        label = (
            f"{row.fiscal_year} {row.form_type}"
            if row.fiscal_period == "FY"
            else f"{row.fiscal_year} {row.fiscal_period} {row.form_type}"
        )
        if label not in entry["filings"]:
            entry["filings"].append(label)

    companies = [
        CompanyCoverage(
            company=company,
            ticker=data["ticker"],
            years=sorted(data["years"]),
            forms=sorted(data["forms"]),
            filings=data["filings"],
        )
        for company, data in grouped.items()
    ]
    noun = "company" if len(companies) == 1 else "companies"
    details = "; ".join(f"{c.company} ({c.ticker}): {', '.join(c.filings)}" for c in companies)
    return CoverageResponse(
        available=True,
        total_filings=len(rows),
        companies=companies,
        summary=f"Indexed filings ({len(rows)} across {len(companies)} {noun}): {details}.",
    )


class HybridRetriever:
    """Metadata-filtered pgvector + PostgreSQL FTS retriever with RRF and neighbor expansion."""

    def __init__(self, embedder: BatchEmbedder | None = None, *, rrf_k: int = 60) -> None:
        self._embedder = embedder
        self.rrf_k = rrf_k

    async def _get_embedder(self) -> tuple[BatchEmbedder, bool]:
        if self._embedder is not None:
            return self._embedder, False
        return BatchEmbedder(), True

    async def _search_slice(
        self,
        db: AsyncSession,
        query_text: str,
        query_vector: list[float],
        *,
        companies: Sequence[str],
        fiscal_years: Sequence[int],
        form_types: Sequence[str],
        sections: Sequence[str],
        candidate_k: int,
        top_k: int,
    ) -> list[RetrievedPassage]:
        conditions = _metadata_conditions(
            companies=companies,
            fiscal_years=fiscal_years,
            form_types=form_types,
            sections=sections,
        )
        sem_stmt = (
            _base_passage_select()
            .where(*conditions)
            .order_by(passages.c.embedding.cosine_distance(query_vector))
            .limit(candidate_k)
        )
        ts_query = func.websearch_to_tsquery("english", query_text)
        lex_stmt = (
            _base_passage_select()
            .where(*conditions, passages.c.search_vector.op("@@")(ts_query))
            .order_by(func.ts_rank_cd(passages.c.search_vector, ts_query).desc())
            .limit(candidate_k)
        )
        sem_rows = [dict(r) for r in (await db.execute(sem_stmt)).mappings()]
        lex_rows = [dict(r) for r in (await db.execute(lex_stmt)).mappings()]
        return rrf_fuse(sem_rows, lex_rows, rrf_k=self.rrf_k, top_k=top_k)

    async def _attach_neighbors(
        self, db: AsyncSession, hits: list[RetrievedPassage]
    ) -> list[RetrievedPassage]:
        if not hits:
            return []
        targets: set[tuple[UUID, int]] = set()
        for hit in hits:
            if hit.passage_index > 0:
                targets.add((hit.document_id, hit.passage_index - 1))
            targets.add((hit.document_id, hit.passage_index + 1))
        if not targets:
            return hits

        stmt = select(
            passages.c.document_id, passages.c.passage_index, passages.c.content
        ).where(tuple_(passages.c.document_id, passages.c.passage_index).in_(targets))
        neighbor_map = {
            (r.document_id, r.passage_index): r.content for r in (await db.execute(stmt)).all()
        }
        return [
            replace(
                hit,
                neighbors=tuple(
                    neighbor_map[key]
                    for key in (
                        (hit.document_id, hit.passage_index - 1),
                        (hit.document_id, hit.passage_index + 1),
                    )
                    if key in neighbor_map
                ),
            )
            for hit in hits
        ]

    async def retrieve(
        self,
        db: AsyncSession,
        question: str,
        *,
        filters: RetrievalFilters | None = None,
        top_k: int = 8,
        candidate_k: int = 24,
        expand_neighbors: bool = True,
    ) -> RetrievalResult:
        """Run strict-filtered hybrid retrieval across one or more companies/periods."""
        active = filters or extract_filters_from_query(question)
        canonical_companies = tuple(dict.fromkeys(resolve_company_alias(c) for c in active.companies))
        active = RetrievalFilters(
            query=active.query or question.strip(),
            companies=canonical_companies,
            fiscal_years=active.fiscal_years,
            form_types=normalize_form_types(active.form_types),
            sections=active.sections,
        )

        coverage_rows = (
            await db.execute(
                select(
                    documents.c.company,
                    documents.c.fiscal_year,
                    documents.c.form_type,
                ).where(
                    documents.c.is_published.is_(True),
                    documents.c.form_type.in_(ELIGIBLE_FORMS),
                )
            )
        ).all()
        available_pairs = {(r.company, r.fiscal_year, r.form_type) for r in coverage_rows}
        gaps = summarize_coverage_gap(active, available_pairs)

        eligible_requested_forms = [f for f in active.form_types if f in ELIGIBLE_FORMS]
        matching_pairs = {
            (c, y, f)
            for c, y, f in available_pairs
            if (not active.companies or c in active.companies)
            and (not active.fiscal_years or y in active.fiscal_years)
            and (not active.form_types or f in eligible_requested_forms)
        }
        if not matching_pairs:
            return RetrievalResult(filters=active, hits=(), gaps=gaps)

        embedder, owns_embedder = await self._get_embedder()
        try:
            vectors = await embedder.embed_texts([active.query], input_type="query", batch_size=1)
        finally:
            if owns_embedder:
                await embedder.aclose()
        query_vector = vectors[0]

        search_companies = [c for c in active.companies if c not in gaps.missing_companies]
        slices: list[tuple[Sequence[str], Sequence[int]]] = []
        if len(search_companies) > 1 or len(active.fiscal_years) > 1:
            comp_list = search_companies or [c for c in {p[0] for p in available_pairs}]
            year_list = list(active.fiscal_years)
            for comp in comp_list:
                if year_list:
                    for yr in year_list:
                        if any(c == comp and y == yr for c, y, _ in available_pairs):
                            slices.append(([comp], [yr]))
                else:
                    slices.append(([comp], []))
        if not slices:
            slices.append((search_companies, active.fiscal_years))

        per_slice_k = max(2, (top_k + len(slices) - 1) // len(slices))
        combined: list[RetrievedPassage] = []
        seen_ids: set[UUID] = set()
        for slice_companies, slice_years in slices:
            slice_hits = await self._search_slice(
                db,
                active.query,
                query_vector,
                companies=slice_companies,
                fiscal_years=slice_years,
                form_types=eligible_requested_forms,
                sections=active.sections,
                candidate_k=candidate_k,
                top_k=per_slice_k,
            )
            for hit in slice_hits:
                if hit.passage_id not in seen_ids:
                    seen_ids.add(hit.passage_id)
                    combined.append(hit)

        combined.sort(key=lambda h: (-h.rrf_score, str(h.passage_id)))
        top_hits = combined[:top_k]
        if expand_neighbors and top_hits:
            top_hits = await self._attach_neighbors(db, top_hits)

        return RetrievalResult(filters=active, hits=tuple(top_hits), gaps=gaps)
