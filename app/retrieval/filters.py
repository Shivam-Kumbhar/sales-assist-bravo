"""Query filter normalization, company/ticker resolution, and pilot coverage gaps."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.ingestion.inventory import COMPANY_ALIASES, ELIGIBLE_FORMS

EXCLUDED_FORMS = frozenset({"8-K", "EARNINGS", "ANNUAL_REPORT"})

# Extend corpus aliases with common tickers, abbreviations, and out-of-corpus issuers from the brief.
_EXTRA_COMPANY_ALIASES: dict[str, str] = {
    "AAPL": "Apple",
    "APPLE INC": "Apple",
    "MSFT": "Microsoft",
    "MICROSOFT CORP": "Microsoft",
    "ATVI": "Activision Blizzard",
    "ACTIVISION": "Activision Blizzard",
    "ACTIVSION": "Activision Blizzard",
    "ADBE": "Adobe",
    "BA": "Boeing",
    "KO": "Coca-Cola",
    "COCA COLA": "Coca-Cola",
    "COST": "Costco",
    "INTC": "Intel",
    "NFLX": "Netflix",
    "ORCL": "Oracle",
    "VZ": "Verizon",
    "VERIZON COMMUNICATIONS": "Verizon",
    "COSTCO WHOLESALE": "Costco",
    "ADVANCED MICRO DEVICES": "AMD",
    "WMT": "Walmart",
    # Mentioned in client brief benchmarks, absent from pilot corpus:
    "AMZN": "Amazon",
    "AMAZON": "Amazon",
    "AMAZON COM": "Amazon",
    "GOOGL": "Alphabet",
    "GOOG": "Alphabet",
    "ALPHABET": "Alphabet",
    "GOOGLE": "Alphabet",
    "NVDA": "NVIDIA",
    "NVIDIA": "NVIDIA",
    "TSLA": "Tesla",
    "TESLA": "Tesla",
    "META": "Meta",
    "META PLATFORMS": "Meta",
}

_CORP_SUFFIXES = frozenset(
    {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "HOLDINGS", "GROUP", "LTD", "LIMITED", "PLC", "COM"}
)
_IGNORED_FILTER_VALUES = frozenset({"", "NONE", "NULL", "N/A", "NA", "ALL", "ANY"})

_COMPANY_LOOKUP: dict[str, str] = {
    **{k: v[0] for k, v in COMPANY_ALIASES.items()},
    **{v[0].upper(): v[0] for v in COMPANY_ALIASES.values()},
    **{v[1].upper(): v[0] for v in COMPANY_ALIASES.values()},
    **_EXTRA_COMPANY_ALIASES,
}
_COMPANY_TO_TICKER: dict[str, str] = {
    **{company: ticker for company, ticker in COMPANY_ALIASES.values()},
    "Amazon": "AMZN",
    "Alphabet": "GOOGL",
    "NVIDIA": "NVDA",
    "Tesla": "TSLA",
    "Meta": "META",
}

_COMPANY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{re.escape(alias)}\b", re.IGNORECASE), canonical)
    for alias, canonical in sorted(_COMPANY_LOOKUP.items(), key=lambda kv: -len(kv[0]))
)

_YEAR_RANGE_RE = re.compile(r"\b(?:FY|fiscal\s+)?(20\d{2})\s*(?:[-–—]|to|through)\s*(?:FY|fiscal\s+)?(20\d{2})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:FY)?(20\d{2})\b", re.IGNORECASE)
_FORM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b10-?Ks?\b", re.IGNORECASE), "10-K"),
    (re.compile(r"\b10-?Qs?\b", re.IGNORECASE), "10-Q"),
    (re.compile(r"\b8-?Ks?\b", re.IGNORECASE), "8-K"),
    (re.compile(r"\bearnings\s+releases?\b", re.IGNORECASE), "EARNINGS"),
    (re.compile(r"\bannual\s+reports?\b", re.IGNORECASE), "ANNUAL_REPORT"),
)
_SECTION_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:item\s*1a|risk\s+factors?)\b", re.IGNORECASE), "Risk Factors"),
    (re.compile(r"\b(?:item\s*7|md&a|management'?s\s+discussion)\b", re.IGNORECASE), "MD&A"),
    (re.compile(r"\bitem\s*1\b", re.IGNORECASE), "Business"),
)


def resolve_company_alias(name_or_ticker: str) -> str:
    """Resolve a company name, misspelling, or ticker to its canonical company name."""
    base = re.sub(r"\([^)]*\)", " ", name_or_ticker)
    cleaned = re.sub(r"[^A-Za-z0-9]+", " ", base).strip().upper()
    if not cleaned:
        return name_or_ticker.strip()
    tokens = cleaned.split()
    if tokens[0] == "THE" and len(tokens) > 1:
        tokens = tokens[1:]
    candidates = [cleaned, " ".join(tokens)]
    while len(tokens) > 1 and tokens[-1] in _CORP_SUFFIXES:
        tokens = tokens[:-1]
        candidates.append(" ".join(tokens))
    for cand in candidates:
        if cand in _COMPANY_LOOKUP:
            return _COMPANY_LOOKUP[cand]
        compact = cand.replace(" ", "")
        if compact in _COMPANY_LOOKUP:
            return _COMPANY_LOOKUP[compact]
    return name_or_ticker.strip()


def resolve_company_ticker(name_or_ticker: str) -> str:
    """Resolve a company name or alias to its canonical uppercase US stock ticker."""
    canonical = resolve_company_alias(name_or_ticker)
    if ticker := _COMPANY_TO_TICKER.get(canonical):
        return ticker
    cleaned = re.sub(r"[^A-Za-z.-]+", "", name_or_ticker).upper()
    return cleaned or name_or_ticker.strip().upper()


def normalize_form_types(forms: Sequence[str]) -> tuple[str, ...]:
    """Normalize SEC form labels (e.g. '10k' -> '10-K') and drop placeholder values."""
    normalized: list[str] = []
    for raw in forms:
        cleaned = raw.strip()
        if cleaned.upper() in _IGNORED_FILTER_VALUES:
            continue
        matched = next((form for pat, form in _FORM_PATTERNS if pat.search(cleaned)), None)
        normalized.append(matched or cleaned.upper())
    return tuple(dict.fromkeys(normalized))


@dataclass(frozen=True, slots=True)
class RetrievalFilters:
    """Normalized metadata filters applied symmetrically to semantic and lexical search."""

    query: str
    companies: tuple[str, ...] = ()
    fiscal_years: tuple[int, ...] = ()
    form_types: tuple[str, ...] = ()
    sections: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CoverageGap:
    """Structured report of requested companies, years, or excluded forms absent from pilot data."""

    excluded_forms: tuple[str, ...] = ()
    missing_companies: tuple[str, ...] = ()
    missing_periods: tuple[tuple[str | None, int], ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def has_gaps(self) -> bool:
        return bool(self.excluded_forms or self.missing_companies or self.missing_periods)


def extract_filters_from_query(question: str) -> RetrievalFilters:
    """Deterministically extract companies/tickers, years, forms, and section hints from text."""
    company_hits: list[tuple[int, str]] = []
    for pattern, canonical in _COMPANY_PATTERNS:
        if match := pattern.search(question):
            company_hits.append((match.start(), canonical))
    company_hits.sort(key=lambda item: item[0])
    companies = list(dict.fromkeys(canonical for _, canonical in company_hits))

    years: set[int] = set()
    for start_s, end_s in _YEAR_RANGE_RE.findall(question):
        start, end = int(start_s), int(end_s)
        if 2000 <= start <= end <= 2100 and (end - start) <= 15:
            years.update(range(start, end + 1))
    for year_s in _YEAR_RE.findall(question):
        years.add(int(year_s))

    forms: list[str] = []
    for pattern, form in _FORM_PATTERNS:
        if pattern.search(question) and form not in forms:
            forms.append(form)

    sections: list[str] = []
    for pattern, section in _SECTION_HINTS:
        if pattern.search(question) and section not in sections:
            sections.append(section)

    return RetrievalFilters(
        query=question.strip(),
        companies=tuple(companies),
        fiscal_years=tuple(sorted(years)),
        form_types=tuple(forms),
        sections=tuple(sections),
    )


def summarize_coverage_gap(
    filters: RetrievalFilters,
    available_pairs: set[tuple[str, int, str]],
) -> CoverageGap:
    """Compare requested filters against published (company, fiscal_year, form_type) coverage."""
    excluded = tuple(f for f in filters.form_types if f in EXCLUDED_FORMS)
    eligible_forms = {f for f in filters.form_types if f in ELIGIBLE_FORMS}

    available_companies = {c for c, _, _ in available_pairs}
    missing_companies = tuple(c for c in filters.companies if c not in available_companies)
    present_companies = [c for c in filters.companies if c in available_companies]

    missing_periods: list[tuple[str | None, int]] = []
    if filters.fiscal_years:
        if present_companies:
            for company in present_companies:
                for year in filters.fiscal_years:
                    matched = any(
                        c == company and y == year and (not eligible_forms or ft in eligible_forms)
                        for c, y, ft in available_pairs
                    )
                    if not matched:
                        missing_periods.append((company, year))
        elif not filters.companies:
            for year in filters.fiscal_years:
                matched = any(
                    y == year and (not eligible_forms or ft in eligible_forms)
                    for _, y, ft in available_pairs
                )
                if not matched:
                    missing_periods.append((None, year))

    warnings: list[str] = []
    if excluded:
        warnings.append(
            f"Form(s) {', '.join(excluded)} are outside pilot coverage (eligible forms: 10-K, 10-Q)."
        )
    if missing_companies:
        warnings.append(
            f"Company coverage missing from published corpus: {', '.join(missing_companies)}."
        )
    if missing_periods:
        labels = [f"{c} FY{y}" if c else f"FY{y}" for c, y in missing_periods]
        warnings.append(f"Filing period(s) unavailable in published corpus: {', '.join(labels)}.")

    return CoverageGap(
        excluded_forms=excluded,
        missing_companies=missing_companies,
        missing_periods=tuple(missing_periods),
        warnings=tuple(warnings),
    )


def merge_coverage_gaps(gaps: Sequence[CoverageGap]) -> CoverageGap:
    """Combine multiple CoverageGap reports into one deduplicated summary."""
    return CoverageGap(
        excluded_forms=tuple(dict.fromkeys(f for g in gaps for f in g.excluded_forms)),
        missing_companies=tuple(dict.fromkeys(c for g in gaps for c in g.missing_companies)),
        missing_periods=tuple(dict.fromkeys(p for g in gaps for p in g.missing_periods)),
        warnings=tuple(dict.fromkeys(w for g in gaps for w in g.warnings)),
    )
