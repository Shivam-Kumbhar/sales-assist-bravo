"""Hybrid retrieval using pgvector cosine search, PostgreSQL FTS, and Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any
from uuid import UUID

from sqlalchemy import Select, func, literal, or_, select, tuple_, union_all
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import documents, passages
from app.ingestion.embedder import BatchEmbedder
from app.ingestion.inventory import ELIGIBLE_FORMS
from app.models import CompanyCoverage, CoverageResponse
from app.retrieval.filters import (
    CoverageGap,
    RetrievalFilters,
    extract_filters_from_query,
    merge_coverage_gaps,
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
    neighbors: tuple[RetrievedPassage, ...] = ()


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Hybrid search output including hits, normalized filters, and coverage gaps."""

    filters: RetrievalFilters
    hits: tuple[RetrievedPassage, ...]
    gaps: CoverageGap

    def evidence(self, neighbor_budget: int = 8000) -> tuple[RetrievedPassage, ...]:
        """Number extra context after ranked hits so every displayed fact is citable."""
        evidence = list(self.hits)
        seen = {h.passage_id for h in evidence}
        for hit in self.hits:
            for neighbor in hit.neighbors:
                if neighbor.passage_id in seen or len(neighbor.content) > neighbor_budget:
                    continue
                evidence.append(neighbor)
                seen.add(neighbor.passage_id)
                neighbor_budget -= len(neighbor.content)
        return tuple(evidence)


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
        available_pairs={(r.company, r.fiscal_year, r.form_type) for r in rows},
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

    async def _attach_neighbors(
        self, db: AsyncSession, hits: list[RetrievedPassage]
    ) -> list[RetrievedPassage]:
        if not hits:
            return []
        targets = {
            (h.document_id, h.passage_index + offset)
            for h in hits for offset in (-1, 1) if h.passage_index + offset >= 0
        }
        # Financial statement headings and units can be several chunks above
        # a row on the same PDF page. Keep their actual passage IDs and pages.
        pages = {(h.document_id, h.pdf_page) for h in hits}
        header = passages.c.content.op("~*")(r"(year[s]? ended|in millions|in thousands)")
        stmt = _base_passage_select().where(
            documents.c.is_published.is_(True),
            passages.c.id.not_in([h.passage_id for h in hits]),
            or_(
                tuple_(passages.c.document_id, passages.c.passage_index).in_(targets),
                tuple_(passages.c.document_id, passages.c.pdf_page).in_(pages) & header,
            ),
        ).order_by(header.desc(), passages.c.passage_index)
        extras = [RetrievedPassage(**row, rrf_score=0.0) for row in (await db.execute(stmt)).mappings()]
        return [
            replace(hit, neighbors=tuple(
                extra for extra in extras
                if extra.document_id == hit.document_id and (
                    abs(extra.passage_index - hit.passage_index) == 1
                    or extra.pdf_page == hit.pdf_page
                )
            ))
            for hit in hits
        ]

    @staticmethod
    def _normalize(filters: RetrievalFilters, fallback_query: str = "") -> RetrievalFilters:
        canonical_companies = tuple(dict.fromkeys(resolve_company_alias(c) for c in filters.companies))
        return RetrievalFilters(
            query=filters.query.strip() or fallback_query.strip(),
            companies=canonical_companies,
            fiscal_years=filters.fiscal_years,
            form_types=normalize_form_types(filters.form_types),
            sections=filters.sections,
        )

    @staticmethod
    async def _load_available_pairs(db: AsyncSession) -> set[tuple[str, int, str]]:
        rows = (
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
        return {(r.company, r.fiscal_year, r.form_type) for r in rows}

    @staticmethod
    def _has_matching_coverage(
        active: RetrievalFilters,
        available_pairs: set[tuple[str, int, str]],
    ) -> bool:
        eligible_requested = [f for f in active.form_types if f in ELIGIBLE_FORMS]
        return any(
            (not active.companies or c in active.companies)
            and (not active.fiscal_years or y in active.fiscal_years)
            and (not active.form_types or f in eligible_requested)
            for c, y, f in available_pairs
        )

    async def _embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        embedder, owns_embedder = await self._get_embedder()
        try:
            return await embedder.embed_texts(
                list(texts), input_type="query", batch_size=len(texts)
            )
        finally:
            if owns_embedder:
                await embedder.aclose()

    async def _search_with_vector(
        self,
        db: AsyncSession,
        active: RetrievalFilters,
        query_vector: list[float],
        available_pairs: set[tuple[str, int, str]],
        gaps: CoverageGap,
        *,
        top_k: int,
        candidate_k: int,
    ) -> list[RetrievedPassage]:
        eligible_requested_forms = [f for f in active.form_types if f in ELIGIBLE_FORMS]
        search_companies = [c for c in active.companies if c not in gaps.missing_companies]
        slices: list[tuple[Sequence[str], Sequence[int]]] = []
        if len(search_companies) > 1 or len(active.fiscal_years) > 1:
            comp_list = search_companies or sorted({p[0] for p in available_pairs})
            year_list = list(active.fiscal_years)
            # Cycle companies before taking another year of the same company.
            for yr in year_list or [None]:
                for comp in comp_list:
                    if any(
                        c == comp and (yr is None or y == yr)
                        and (not eligible_requested_forms or form in eligible_requested_forms)
                        for c, y, form in available_pairs
                    ):
                        slices.append(([comp], [yr] if yr is not None else []))
        if not slices:
            slices.append((search_companies, active.fiscal_years))

        per_slice_k = max(2, (top_k + len(slices) - 1) // len(slices))
        # Fetch both rankings for all slices in one round trip per query.
        distance = passages.c.embedding.cosine_distance(query_vector)
        ts_query = func.websearch_to_tsquery("english", active.query)
        lexical = -func.ts_rank_cd(passages.c.search_vector, ts_query)
        branches = []
        for index, (companies, years) in enumerate(slices):
            conditions = _metadata_conditions(
                companies=companies, fiscal_years=years,
                form_types=eligible_requested_forms, sections=active.sections,
            )
            base = _base_passage_select().add_columns(literal(index).label("bucket")).where(*conditions)
            branches.extend([
                base.add_columns(literal(False).label("lexical"), distance.label("score"))
                .order_by(distance).limit(candidate_k),
                base.add_columns(literal(True), lexical)
                .where(passages.c.search_vector.op("@@")(ts_query))
                .order_by(lexical).limit(candidate_k),
            ])
        candidates = union_all(*branches).subquery()
        stmt = select(candidates).order_by(candidates.c.score, candidates.c.passage_id)
        rankings = [([], []) for _ in slices]
        for row in (await db.execute(stmt)).mappings():
            semantic_rows, lexical_rows = rankings[row["bucket"]]
            (lexical_rows if row["lexical"] else semantic_rows).append(dict(row))
        buckets = [
            rrf_fuse(sem, lex, rrf_k=self.rrf_k, top_k=per_slice_k)
            for sem, lex in rankings
        ]
        return interleave_passages(buckets, top_k=top_k)

    async def retrieve(
        self,
        db: AsyncSession,
        question: str,
        *,
        filters: RetrievalFilters | None = None,
        top_k: int = 8,
        candidate_k: int = 24,
        expand_neighbors: bool = True,
        available_pairs: set[tuple[str, int, str]] | None = None,
    ) -> RetrievalResult:
        """Run strict-filtered hybrid retrieval across one or more companies/periods."""
        active = self._normalize(filters or extract_filters_from_query(question), question)
        if available_pairs is None:
            available_pairs = await self._load_available_pairs(db)
        gaps = summarize_coverage_gap(active, available_pairs)
        if not self._has_matching_coverage(active, available_pairs):
            return RetrievalResult(filters=active, hits=(), gaps=gaps)

        query_vector = (await self._embed_queries([active.query]))[0]
        top_hits = await self._search_with_vector(
            db,
            active,
            query_vector,
            available_pairs,
            gaps,
            top_k=top_k,
            candidate_k=candidate_k,
        )
        if expand_neighbors and top_hits:
            top_hits = await self._attach_neighbors(db, top_hits)
        return RetrievalResult(filters=active, hits=tuple(top_hits), gaps=gaps)

    async def retrieve_many(
        self,
        db: AsyncSession,
        queries: Sequence[RetrievalFilters],
        *,
        top_k: int = 12,
        candidate_k: int = 24,
        expand_neighbors: bool = True,
        available_pairs: set[tuple[str, int, str]] | None = None,
    ) -> RetrievalResult:
        """Run multiple sub-queries in a single embedding batch and interleave balanced hits."""
        if not queries:
            raise ValueError("At least one RetrievalFilters query is required.")
        if len(queries) == 1:
            return await self.retrieve(
                db,
                queries[0].query,
                filters=queries[0],
                top_k=top_k,
                candidate_k=candidate_k,
                expand_neighbors=expand_neighbors,
                available_pairs=available_pairs,
            )

        normalized = [self._normalize(q) for q in queries]
        if available_pairs is None:
            available_pairs = await self._load_available_pairs(db)
        gap_list = [summarize_coverage_gap(q, available_pairs) for q in normalized]
        merged_gaps = merge_coverage_gaps(gap_list)
        matched = [
            (q, g)
            for q, g in zip(normalized, gap_list, strict=True)
            if self._has_matching_coverage(q, available_pairs)
        ]
        if not matched:
            return RetrievalResult(filters=normalized[0], hits=(), gaps=merged_gaps)

        vectors = await self._embed_queries([q.query for q, _ in matched])
        buckets = [
            await self._search_with_vector(
                db,
                query,
                vec,
                available_pairs,
                gap,
                top_k=top_k,
                candidate_k=candidate_k,
            )
            for (query, gap), vec in zip(matched, vectors, strict=True)
        ]

        # Interleave sub-query hits round-robin so no sub-question starves the others.
        merged_hits = interleave_passages(buckets, top_k=top_k)

        if expand_neighbors and merged_hits:
            merged_hits = await self._attach_neighbors(db, merged_hits)
        return RetrievalResult(filters=normalized[0], hits=tuple(merged_hits), gaps=merged_gaps)


def interleave_passages(
    buckets: Sequence[Sequence[RetrievedPassage]],
    *,
    top_k: int,
) -> list[RetrievedPassage]:
    """Balance hits round-robin across sub-query result buckets without duplicates."""
    merged: list[RetrievedPassage] = []
    seen_ids: set[UUID] = set()
    depth = max((len(b) for b in buckets), default=0)
    for idx in range(depth):
        for bucket in buckets:
            if idx >= len(bucket):
                continue
            hit = bucket[idx]
            if hit.passage_id not in seen_ids:
                seen_ids.add(hit.passage_id)
                merged.append(hit)
                if len(merged) >= top_k:
                    return merged
    return merged
