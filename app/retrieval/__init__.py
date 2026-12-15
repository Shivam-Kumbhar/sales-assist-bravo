"""Hybrid retrieval package combining pgvector semantic search, FTS, and RRF."""

from app.retrieval.filters import (
    ELIGIBLE_FORMS,
    EXCLUDED_FORMS,
    CoverageGap,
    RetrievalFilters,
    extract_filters_from_query,
    resolve_company_alias,
)
from app.retrieval.search import (
    HybridRetriever,
    RetrievalResult,
    RetrievedPassage,
    rrf_fuse,
)

__all__ = [
    "ELIGIBLE_FORMS",
    "EXCLUDED_FORMS",
    "CoverageGap",
    "HybridRetriever",
    "RetrievalFilters",
    "RetrievalResult",
    "RetrievedPassage",
    "extract_filters_from_query",
    "resolve_company_alias",
    "rrf_fuse",
]
