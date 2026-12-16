from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import documents, passages
from app.models import Citation, ResolvedCitation, Source


class CitationError(ValueError):
    """The claimed evidence does not match the stored filing."""


def validate_citation(
    claim: Citation, evidence: Mapping[str, Any] | None
) -> ResolvedCitation:
    if evidence is None or claim.passage_id != evidence["id"]:
        raise CitationError("Unknown passage")
    for field in ("document_id", "document_version", "pdf_page"):
        if getattr(claim, field) != evidence[field]:
            raise CitationError(f"Mismatched {field}")
    if (
        claim.printed_page_label is not None
        and claim.printed_page_label != evidence["printed_page_label"]
    ):
        raise CitationError("Mismatched printed page label")
    if not claim.citation_label.strip():
        raise CitationError("Citation label must not be blank")
    if not claim.excerpt.strip() or claim.excerpt not in evidence["content"]:
        raise CitationError("Excerpt must be a verbatim passage substring")
    data = claim.model_dump()
    data["printed_page_label"] = evidence["printed_page_label"]
    return ResolvedCitation(**data, source=Source.model_validate(evidence))


async def resolve_citations(db: AsyncSession, claims: Sequence[Citation]) -> list[ResolvedCitation]:
    if not claims:
        return []
    query = (
        select(
            passages.c.id,
            passages.c.content,
            passages.c.document_id,
            passages.c.pdf_page,
            passages.c.printed_page_label,
            documents.c.sha256.label("document_version"),
            documents.c.company,
            documents.c.form_type,
            documents.c.fiscal_year,
        )
        .select_from(passages.join(documents))
        .where(passages.c.id.in_({claim.passage_id for claim in claims}))
    )
    evidence = {row["id"]: row for row in (await db.execute(query)).mappings()}
    return [validate_citation(claim, evidence.get(claim.passage_id)) for claim in claims]


async def resolve_citation(db: AsyncSession, claim: Citation) -> ResolvedCitation:
    return (await resolve_citations(db, [claim]))[0]
